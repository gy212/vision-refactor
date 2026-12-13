# -*- coding: utf-8 -*-
"""学生练习与考试评定结果的纯文本报告：问题说明全文、单项正侧融合说明及考试纯文本摘要。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from core.evaluation.action_catalog import SEGMENT_LABELS
from core.evaluation.rules.instance_coverage import (
    has_unmeasured_instances,
    reconcile_measurement_instances,
)
from core.evaluation.rules.sanda_v5 import ACTIONS, PHASES, STANCES, STATE_LABELS
from core.evaluation.rules.verdict_summary import summarize_check_verdict
from core.media import VIEW_LABELS
from core.reporting.exam_model import build_exam_report_model
from core.reporting.measurement_display import format_check_detail_text
from core.reporting.practice_types import (
    REVIEW_LABELS,
    ActionReportSection,
    NormalizedCheck,
    NormalizedReportModel,
)
from core.reporting.saved_results import (
    MISSING_CHECKS_NOTE,
    custom_threshold_summary,
    saved_checks,
    skipped_checks_note,
)
from core.reporting.timing_diagnostics import format_timing_diagnostics


def format_fusion(check: Mapping[str, Any] | NormalizedCheck) -> str:
    """单条检查项测量数据与复核信息格式化（统一委托 ``measurement_display``）。"""
    return format_check_detail_text(check)


def _append_check_entry(
    lines: list[str],
    header: str,
    *,
    standard: str,
    reason: str,
    check: Mapping[str, Any] | NormalizedCheck,
    indent: str = "  ",
) -> None:
    lines.append(header)
    if standard:
        lines.append(f"{indent}标准：{standard}")
    if reason:
        lines.append(f"{indent}依据：{reason}")
    detail_text = format_check_detail_text(check)
    if detail_text:
        lines.extend(f"{indent}{sub_line}" for sub_line in detail_text.splitlines())


def _reconcile_practice_check(check: dict, result: Mapping[str, Any]) -> dict:
    status = _effective_status(check)
    measurements = check.get("measurements")
    shared = result.get("sharedActionRecord")
    raw_phases = shared.get("phaseInstances") if isinstance(shared, Mapping) else None
    if status == "unable" or not isinstance(measurements, list) or not isinstance(raw_phases, list):
        return check
    parts = str(check.get("id") or "").split(":")
    segment = str(check.get("segment") or (parts[0] if parts else ""))
    phase = str(check.get("phase") or (parts[1] if len(parts) > 1 else ""))
    reconciled_m, changed = reconcile_measurement_instances(
        measurements, raw_phases, segment=segment, phase=phase
    )
    if not changed:
        return check
    fusion = check.get("fusion") if isinstance(check.get("fusion"), Mapping) else None
    return {
        **check,
        "measurements": reconciled_m,
        "reason": summarize_check_verdict(status=status, measurements=reconciled_m, fusion=fusion),
    }


def _append_practice_dict_sections(
    lines: list[str], checks: list[dict], result: Mapping[str, Any]
) -> None:
    checks = [_reconcile_practice_check(c, result) for c in checks]
    issues = [
        c for c in checks if _effective_status(c) == "candidate" and c.get("review") != "revoked"
    ]
    lines += ["", "动作问题："]
    for i, c in enumerate(issues, 1):
        state = REVIEW_LABELS["confirmed"] if c.get("review") == "confirmed" else "待教师确认"
        seg_label, phase_label, body_part = _check_labels(c)
        _append_check_entry(
            lines,
            f"{i}. {seg_label} / {phase_label} / {body_part}：{_check_name(c)}（{state}）",
            standard=str(c.get("standard") or "").strip(),
            reason=str(c.get("reason") or c.get("blockedReason") or "").strip(),
            check=_attach_audit_logs(c, result),
        )
    if not issues:
        lines.append("当前没有未撤销的候选问题；不代表所有项目均合格。")

    bucket_specs = (
        (
            "未完成判断的项目：",
            [c for c in checks if _effective_status(c) == "unable"],
            "",
            "暂无法判断",
        ),
        (
            "已撤销的候选项目：",
            [
                c
                for c in checks
                if _effective_status(c) == "candidate" and c.get("review") == "revoked"
            ],
            "[已撤销] ",
            "",
        ),
    )
    for title, bucket, prefix, default_reason in bucket_specs:
        if not bucket:
            continue
        lines += ["", title]
        for c in bucket:
            seg_label, phase_label, body_part = _check_labels(c)
            _append_check_entry(
                lines,
                f"- {prefix}{seg_label} / {phase_label} / {body_part}：{_check_name(c)}",
                standard=str(c.get("standard") or "").strip(),
                reason=str(c.get("reason") or c.get("blockedReason") or default_reason).strip(),
                check=_attach_audit_logs(c, result),
            )

    if result.get("needsRerecord"):
        lines += [
            "",
            "请重新录制：全身及拳脚入画、光线充足、减少遮挡，保留开始和结束实战式。",
        ]
    not_observed = [c for c in checks if _effective_status(c) == "not_observed"]
    if result.get("fusionMethod") or not_observed:
        lines += ["", "已检查未发现的问题项（不代表全部动作合格）："]
        for c in not_observed:
            seg_label, phase_label, _ = _check_labels(c)
            _append_check_entry(
                lines,
                f"- {seg_label} / {phase_label}：{_check_name(c)}",
                standard=str(c.get("standard") or "").strip(),
                reason=str(c.get("reason") or "").strip(),
                check=_attach_audit_logs(c, result),
            )


def _attach_audit_logs(check: dict, result: Mapping[str, Any]) -> Mapping[str, Any]:
    cid = check.get("id")
    history = result.get("reviewHistory")
    if not cid or not isinstance(history, list):
        return check
    logs = [e for e in history if isinstance(e, Mapping) and e.get("checkId") == cid]
    return {**check, "audit_logs": logs} if logs else check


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
    _append_practice_dict_sections(lines, checks, result)
    return "\n".join(lines) + "\n"


def _fmt_pts(points: float) -> str:
    return f"{points:.1f}".rstrip("0").rstrip(".")


def _fmt_opt_score(score: float | None, *, fallback: str) -> str:
    return fallback if score is None else f"{score:.1f} 分"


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
        _append_check_entry(
            lines,
            f"  - [违规 -{_fmt_pts(c.applied_deduction)}分{rev_note}] "
            f"{c.segment_label} / {c.phase_label} / {c.body_part}：{c.name}",
            standard=c.standard,
            reason=c.reason,
            check=c,
            indent="    ",
        )
    for c in unable:
        review_tag = " · 待复核" if c.needs_review else ""
        _append_check_entry(
            lines,
            f"  - [暂无法判断{review_tag}] "
            f"{c.segment_label} / {c.phase_label} / {c.body_part}：{c.name}",
            standard=c.standard,
            reason=c.reason,
            check=c,
            indent="    ",
        )
    for c in revoked:
        _append_check_entry(
            lines,
            f"  - [已撤销（原扣 -{_fmt_pts(c.deduction_points)}分 → 0分）] "
            f"{c.segment_label} / {c.phase_label}：{c.name}",
            standard=c.standard,
            reason=c.reason,
            check=c,
            indent="    ",
        )
    if passed:
        adjudicated = [c for c in passed if c.review_display]
        lines.append(
            f"  - [通过] 共 {len(passed)} 项"
            + (f"（含考官判通过 {len(adjudicated)} 项）" if adjudicated else "")
        )
        for c in passed:
            if (
                not c.review_display
                and not c.audit_logs
                and not has_unmeasured_instances(c.measurements)
            ):
                continue
            tag = f"（{c.review_display}）" if c.review_display else ""
            _append_check_entry(
                lines,
                f"    · {c.segment_label} / {c.phase_label}：{c.name}{tag}",
                standard=c.standard,
                reason=c.reason,
                check=c,
                indent="      ",
            )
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
        _append_check_entry(
            lines,
            f"- [{c.status_display}] {c.segment_label} / {c.phase_label}：{c.name}",
            standard=c.standard,
            reason=c.reason,
            check=c,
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
            _append_check_entry(
                lines,
                f"{i}. {item.segment_label} / {item.phase_label} / {item.body_part}：{item.name}（{state}）",
                standard=item.standard,
                reason=item.reason,
                check=item,
            )
    for title, bucket, prefix, with_part in (
        ("未完成判断的项目：", model.unable_checks, "", True),
        ("已撤销的候选项目：", model.revoked_checks, "[已撤销] ", True),
        ("已检查未发现的问题项（不代表全部动作合格）：", model.not_observed_checks, "", False),
    ):
        if not bucket:
            continue
        lines += ["", title]
        for item in bucket:
            part = f" / {item.body_part}" if with_part else ""
            _append_check_entry(
                lines,
                f"- {prefix}{item.segment_label} / {item.phase_label}{part}：{item.name}",
                standard=item.standard,
                reason=item.reason,
                check=item,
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
