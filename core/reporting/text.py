# -*- coding: utf-8 -*-
"""学生练习与考试评定结果的纯文本报告：问题说明全文、单项正侧融合说明及考试纯文本摘要。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from core.evaluation.action_catalog import SEGMENT_LABELS
from core.evaluation.rules.sanda_v5 import ACTIONS, PHASES, STANCES, STATE_LABELS
from core.media import VIEW_LABELS
from core.reporting.exam_model import build_exam_report_model
from core.reporting.practice_types import (
    REVIEW_LABELS,
    ActionReportSection,
    NormalizedCheck,
    NormalizedReportModel,
    audit_log_parts,
)
from core.reporting.saved_results import (
    MISSING_CHECKS_NOTE,
    custom_threshold_summary,
    saved_checks,
    skipped_checks_note,
)
from core.reporting.timing_diagnostics import format_timing_diagnostics


def format_fusion(check: dict) -> str:
    fusion = check.get("fusion")
    if not fusion:
        return ""
    base = " / ".join(f"{VIEW_LABELS[v]}{w:.0%}" for v, w in fusion["baseWeights"].items())
    lines = [f"视角基础权重：{base}（工程初值，待标定）"]
    for m in check.get("measurements", []):
        ratio = "不可用" if m["violationRatio"] is None else f"{m['violationRatio']:.0%}"
        lines.append(
            f"{VIEW_LABELS[m['view']]}：有效帧{m['validFrames']}/{m['totalFrames']}，问题帧占比{ratio}"
        )
        for value in m.get("values", []):
            lines.append(
                f"  {value['name']}：中位{value['median']:.2f}，范围{value['min']:.2f}～{value['max']:.2f} {value['unit']}"
            )
    if fusion["effectiveWeights"]:
        actual = " / ".join(
            f"{VIEW_LABELS[v]}{w:.0%}" for v, w in fusion["effectiveWeights"].items()
        )
        lines.append(f"实际权重：{actual}；问题支持度{fusion['support']:.0%}（非成绩、非准确率）")
    if fusion["method"] == "primary_view":
        lines.append("本项只使用指定画面的检查结果，不要求另一面也单独判一次；不能称为双视角一致。")
    return "\n".join(lines)


def _diagnostic_lines(result: dict) -> list[str]:
    """格式化录像采集、身体可见程度与动作时段的诊断说明。"""
    lines: list[str] = []
    lines += [
        "",
        f"采集与分段诊断（离线分析模型：{result.get('poseVariant', '未知')} / CPU）：",
    ]
    joints = {
        0: "鼻",
        9: "左口角",
        10: "右口角",
        11: "左肩",
        12: "右肩",
        13: "左肘",
        14: "右肘",
        15: "左腕",
        16: "右腕",
        23: "左髋",
        24: "右髋",
        25: "左膝",
        26: "右膝",
        27: "左踝",
        28: "右踝",
        29: "左跟",
        30: "右跟",
        31: "左脚尖",
        32: "右脚尖",
    }
    for view, label in VIEW_LABELS.items():
        diagnostic = result["diagnostics"].get(view)
        if not diagnostic:
            lines.append(label + "：缺少录像")
            continue
        capture = result.get("capture", {}).get(view, {})
        if capture:
            lines.append(
                f"{label}：录像{capture['width']}×{capture['height']} / {capture['sourceFps']:.2f}fps（文件标称帧率），"
                f"分析{capture['analyzedFrames']}/{capture['sourceFrames']}帧，推理输入{capture['inferenceWidth']}×{capture['inferenceHeight']}，"
                f"耗时{capture['analysisSeconds']:.1f}秒"
            )
        source = diagnostic.get("phaseSource", "own_view")
        if source == "own_view":
            source_label = "本视角检测"
        else:
            source_view = "正面" if source.startswith("front") else "侧面"
            source_label = f"{source_view}提供同步时间段，各自测量"
        lines.append(
            f"{label}：可见肩髋链{diagnostic['bodyValidFrames']}/{diagnostic['totalFrames']}帧；{source_label}；本路检测：{diagnostic['reason']}"
        )
        ratios = diagnostic["jointValidRatios"]
        lines.append(
            "关键点有效比例："
            + "、".join(f"{name}{ratios[index]:.0%}" for index, name in joints.items())
        )
        for phase in result.get("phaseWindows", {}).get(view, []):
            spans = "、".join(f"{lo:.2f}～{hi:.2f}s" for lo, hi in phase["ranges"])
            lines.append(
                f"  {SEGMENT_LABELS.get(phase['segment'], phase['segment'])}/{PHASES[phase['phase']]}：{spans}"
            )
    lines.extend(format_timing_diagnostics(result["diagnostics"], result.get("alignment", {})))
    return lines


def _effective_status(check: dict) -> str:
    """将不在当前三态标签中的历史旧状态统一归入 ``unable``。"""
    status = check.get("status")
    return status if status in STATE_LABELS else "unable"


def _check_name(check: dict) -> str:
    return str(check.get("name") or "未命名检查项").removesuffix("（试用）")


def _check_labels(check: dict) -> tuple[str, str, str]:
    parts = str(check.get("id") or "").split(":")
    seg = check.get("segment") or (parts[0] if parts else "")
    phase = check.get("phase") or (parts[1] if len(parts) > 1 else "")
    seg_label = check.get("segmentLabel") or SEGMENT_LABELS.get(seg) or ACTIONS.get(seg, seg)
    phase_label = check.get("phaseLabel") or PHASES.get(phase, phase)
    body_part = check.get("bodyPart") or "全身"
    return seg_label, phase_label, body_part


def _append_custom_threshold_lines(lines: list[str], note: str, items: tuple[str, ...]) -> None:
    if not note:
        return
    lines.append(note)
    lines.extend(f"  - {item}" for item in items)


def format_report(record: dict) -> str:
    result = record.get("result") or {}
    checks = saved_checks(result)
    action = result.get("action", record.get("action", ""))
    stance = result.get("stance", record.get("stance", ""))
    method = (
        "MediaPipe关键点规则检查；二维投影与工程阈值仍需教师标定，不作为正式成绩。"
        if result.get("backend") == "mediapipe"
        else "旧版结果；可重新分析生成MediaPipe规则检查结果。"
    )
    lines = [
        "散打动作问题说明（不打分）",
        f"学生：{record.get('studentId', '未登记学号')} {record.get('studentName', '')}",
        f"动作：{ACTIONS.get(action, action)}；{STANCES.get(stance, stance)}",
        f"记录时间：{record.get('createdAt', '未记录')}；保存至：{record.get('expiresAt', '未记录')}",
        f"规则版本：{result.get('ruleVersion', '未记录')}",
        method,
    ]
    threshold_note, threshold_items = custom_threshold_summary(
        result.get("config") if isinstance(result, Mapping) else None
    )
    _append_custom_threshold_lines(lines, threshold_note, threshold_items)
    lines.extend(["", result.get("summary", "")])
    if not checks:
        lines.append(MISSING_CHECKS_NOTE)
    enabled_n = len({c["id"] for c in checks if c.get("id")})
    skipped_note = skipped_checks_note(result, enabled_n)
    if skipped_note:
        lines.append(f"检查项范围：{skipped_note}")
    if result.get("fusionMethod"):
        lines += [
            "分析方式：正侧面按动作/检查项及有效帧比例加权；仅适用单视角公式的项目单独注明。",
            "；".join(
                f"{label}：{sum(_effective_status(c) == status for c in checks)}项"
                for status, label in STATE_LABELS.items()
            ),
        ]
    if result.get("diagnostics"):
        lines += _diagnostic_lines(result)
    lines += ["", "动作问题："]
    issues = [
        c for c in checks if _effective_status(c) == "candidate" and c.get("review") != "revoked"
    ]
    for i, c in enumerate(issues, 1):
        state = REVIEW_LABELS["confirmed"] if c.get("review") == "confirmed" else "待教师确认"
        seg_label, phase_label, body_part = _check_labels(c)
        lines.append(f"{i}. {seg_label} / {phase_label} / {body_part}：{_check_name(c)}（{state}）")
        if c.get("fusion"):
            lines.append(format_fusion(c))
    if not issues:
        lines.append("当前没有未撤销的候选问题；不代表所有项目均合格。")
    incomplete = [c for c in checks if _effective_status(c) == "unable"]
    if incomplete:
        lines += ["", "未完成判断的项目："]
        for c in incomplete:
            reason = c.get("reason") or c.get("blockedReason") or "暂无法判断"
            seg_label, phase_label, body_part = _check_labels(c)
            lines.append(f"- {seg_label} / {phase_label} / {body_part}：{_check_name(c)}；{reason}")
            if c.get("measurements"):
                lines.append(format_fusion(c))
    if result.get("needsRerecord"):
        lines += [
            "",
            "请重新录制：全身及拳脚入画、光线充足、减少遮挡，保留开始和结束实战式。",
        ]
    if result.get("fusionMethod"):
        lines += ["", "已检查未发现的问题项（不代表全部动作合格）："]
        for c in checks:
            if _effective_status(c) == "not_observed":
                seg_label, phase_label, _ = _check_labels(c)
                lines += [
                    f"- {seg_label} / {phase_label}：{_check_name(c)}",
                    format_fusion(c),
                ]
    return "\n".join(lines) + "\n"


def _fmt_pts(points: float) -> str:
    return f"{points:.1f}".rstrip("0").rstrip(".")


def _fmt_opt_score(score: float | None, *, fallback: str) -> str:
    return fallback if score is None else f"{score:.1f} 分"


def _append_exam_audit_lines(
    lines: list[str], audit_logs: list[dict[str, Any]], *, indent: str = "    "
) -> None:
    for audit in audit_logs:
        when, teacher, decision, reason = audit_log_parts(audit)
        lines.append(f"{indent}复核记录：{when} 由 {teacher} 复核为「{decision}」；原因：{reason}")


def _append_exam_action_lines(lines: list[str], index: int, sec: ActionReportSection) -> None:
    sim_str = _fmt_opt_score(sec.similarity_percent, fallback="免模板")
    rule_str = _fmt_opt_score(sec.rule_percent, fallback="—")
    lines.append(
        f"\n【动作 {index}】{sec.action_label} | 综合 {sec.final_percent:.1f} 分 | "
        f"相似度 {sim_str} | 规则 {rule_str} | 扣分 -{_fmt_pts(sec.total_deduction_points)} 分"
    )
    lines.append(
        f"  检查统计：违规 {sec.violation_count} 项；通过 {sec.pass_count} 项；"
        f"暂无法判断 {sec.unable_count} 项；待复核 {sec.needs_review_count} 项"
    )
    violations = [c for c in sec.checks if c.status == "violation"]
    unable = [c for c in sec.checks if c.status == "unable"]
    revoked = [c for c in sec.checks if c.status == "pass" and c.review == "revoked"]
    passed = [c for c in sec.checks if c.status == "pass" and c.review != "revoked"]

    for c in violations:
        rev_note = f"；{c.review_display}" if c.review_display else ""
        lines.append(
            f"  - [违规 -{_fmt_pts(c.applied_deduction)}分{rev_note}] "
            f"{c.segment_label} / {c.phase_label} / {c.body_part}：{c.name}；依据：{c.reason}"
        )
        if c.measurements_summary:
            lines.extend(f"    {m}" for m in c.measurements_summary.split("\n"))
        _append_exam_audit_lines(lines, c.audit_logs)
    for c in unable:
        review_tag = " · 待复核" if c.needs_review else ""
        lines.append(
            f"  - [暂无法判断{review_tag}] "
            f"{c.segment_label} / {c.phase_label} / {c.body_part}：{c.name}；原因：{c.reason}"
        )
        if c.measurements_summary:
            lines.extend(f"    {m}" for m in c.measurements_summary.split("\n"))
        _append_exam_audit_lines(lines, c.audit_logs)
    for c in revoked:
        lines.append(
            f"  - [已撤销（原扣 -{_fmt_pts(c.deduction_points)}分 → 0分）] "
            f"{c.segment_label} / {c.phase_label}：{c.name}"
        )
        _append_exam_audit_lines(lines, c.audit_logs)
    if passed:
        adjudicated = [c for c in passed if c.review_display]
        lines.append(
            f"  - [通过] 共 {len(passed)} 项"
            + (f"（含考官判通过 {len(adjudicated)} 项）" if adjudicated else "")
        )
        for c in passed:
            if not c.review_display and not c.audit_logs:
                continue
            tag = f"（{c.review_display}）" if c.review_display else ""
            lines.append(f"    · {c.segment_label} / {c.phase_label}：{c.name}{tag}")
            _append_exam_audit_lines(lines, c.audit_logs, indent="      ")
    if sec.timing_diagnostics:
        lines.append("  动作时序诊断：")
        lines.extend(f"    {line}" for line in sec.timing_diagnostics)


def _format_exam_model_text(model: NormalizedReportModel) -> str:
    h = model.header
    student_line = f"考生：{h.student_id}" + (f" {h.student_name}" if h.student_name else "")
    if h.student_class:
        student_line += f"（{h.student_class}）"
    time_line = f"考试时间：{h.created_at_local}；第 {h.attempt_index} 次"
    if h.exam_run_id:
        time_line += f"；场次：{h.exam_run_id}"

    lines = [
        "武术散打考试评定报告",
        student_line,
        f"考项动作：{h.action_label}；{h.stance_label}",
        time_line,
        f"规则版本：{h.rule_version}",
        h.backend_description,
    ]
    _append_custom_threshold_lines(lines, h.custom_threshold_note, h.custom_threshold_items)
    summary = model.exam_score_summary
    if summary is not None:
        sim_str = _fmt_opt_score(summary.similarity_percent, fallback="免模板（不计）")
        rule_str = _fmt_opt_score(summary.rule_percent, fallback="—")
        lines.extend(
            [
                "",
                f"计分模式：{summary.scoring_mode_label}",
                f"综合得分：{summary.combined_percent} 分",
                f"相似度分：{sim_str}；规则规范分：{rule_str}；规则总扣分：-{_fmt_pts(summary.total_deduction_points)} 分",
                f"统计汇总：违规扣分 {summary.violation_count} 项；通过 {summary.pass_count} 项；"
                f"暂无法判断 {summary.unable_count} 项；待复核 {summary.needs_review_count} 项",
            ]
        )
    lines.extend(["", f"评定结论：{model.headline.title}", model.headline.subtitle])

    if model.action_sections:
        for idx, sec in enumerate(model.action_sections, 1):
            _append_exam_action_lines(lines, idx, sec)
    elif model.all_checks:
        _append_synthetic_exam_checks(lines, model.all_checks)
    return "\n".join(lines) + "\n"


def _append_synthetic_exam_checks(lines: list[str], checks: list[NormalizedCheck]) -> None:
    lines.append("")
    for c in checks:
        lines.append(
            f"- [{c.status_display}] {c.segment_label} / {c.phase_label}：{c.name}；{c.reason}"
        )


def _format_practice_model_text(model: NormalizedReportModel) -> str:
    h = model.header
    c = model.counts
    lines = [
        "散打动作问题说明（不打分）",
        f"学生：{h.student_id} {h.student_name}".strip(),
        f"动作：{h.action_label}；{h.stance_label}",
        f"记录时间：{h.created_at_local}；记录版本：Rev {h.revision}",
        f"规则版本：{h.rule_version}",
        h.backend_description,
    ]
    _append_custom_threshold_lines(lines, h.custom_threshold_note, h.custom_threshold_items)
    lines.extend(
        [
            "",
            model.headline.title,
            model.headline.subtitle,
            f"统计：疑似问题 {c.candidate_count} 项；未见异常 {c.not_observed_count} 项；"
            f"暂无法判断 {c.unable_count} 项；已撤销 {c.revoked_count} 项",
        ]
    )
    if model.candidate_checks:
        lines += ["", "动作问题："]
        for i, item in enumerate(model.candidate_checks, 1):
            state = item.review_display or "待教师确认"
            lines.append(
                f"{i}. {item.segment_label} / {item.phase_label} / {item.body_part}：{item.name}（{state}）"
            )
            if item.measurements_summary:
                lines.append(item.measurements_summary)
    if model.unable_checks:
        lines += ["", "未完成判断的项目："]
        for item in model.unable_checks:
            lines.append(
                f"- {item.segment_label} / {item.phase_label} / {item.body_part}：{item.name}；{item.reason}"
            )
    return "\n".join(lines) + "\n"


def render_report_text(source: NormalizedReportModel | Mapping[str, Any]) -> str:
    """统一纯文本报告入口：支持练习记录字典、考试评分字典或共享 ``NormalizedReportModel``。"""
    if isinstance(source, NormalizedReportModel):
        return (
            _format_exam_model_text(source)
            if source.report_mode == "exam"
            else _format_practice_model_text(source)
        )
    if isinstance(source, Mapping):
        if "actions" in source or "scoring_mode" in source:
            return _format_exam_model_text(build_exam_report_model(source))
        return format_report(dict(source))
    raise TypeError("source 必须是 NormalizedReportModel 或 Mapping 类型")
