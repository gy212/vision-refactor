# -*- coding: utf-8 -*-
"""学生练习与考试评定结果的纯文本报告：问题说明全文、单项正侧融合说明及考试纯文本摘要。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

from core.evaluation.action_catalog import SEGMENT_LABELS
from core.evaluation.rules.instance_coverage import has_unmeasured_instances
from core.evaluation.rules.sanda_v5 import PHASES
from core.media import VIEW_LABELS
from core.reporting import practice_model
from core.reporting.exam_model import build_exam_report_model
from core.reporting.measurement_display import format_check_detail_text
from core.reporting.practice_types import (
    AUDIT_LABELS,
    PRACTICE_REVIEW_PENDING_LABEL,
    REPORT_SECTION_TITLES,
    STATUS_LABELS,
    ActionReportSection,
    NormalizedCheck,
    NormalizedReportModel,
    clean_text,
    finite_float,
    format_revision_label,
    parse_nonneg_int,
)
from core.reporting.timing_diagnostics import format_timing_diagnostics

_DIAGNOSTIC_JOINTS = {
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
    use_attached_summary: bool = False,
) -> None:
    lines.append(header)
    if standard:
        lines.append(f"{indent}标准：{standard}")
    if reason:
        lines.append(f"{indent}依据：{reason}")
    if use_attached_summary and isinstance(check, NormalizedCheck):
        detail_text = check.measurements_summary
    else:
        detail_text = format_check_detail_text(check)
    if detail_text:
        lines.extend(f"{indent}{sub_line}" for sub_line in detail_text.splitlines())


def _format_capture_line(label: str, capture: Any) -> str | None:
    if not isinstance(capture, Mapping) or not capture:
        return None
    head_parts: list[str] = []
    width = parse_nonneg_int(capture.get("width"))
    height = parse_nonneg_int(capture.get("height"))
    if width is not None and height is not None:
        head_parts.append(f"录像{width}×{height}")
    fps = finite_float(capture.get("sourceFps"), allow_str=True)
    if fps is not None:
        head_parts.append(f"{fps:.2f}fps（文件标称帧率）")
    segments: list[str] = []
    if head_parts:
        segments.append(" / ".join(head_parts))
    analyzed = parse_nonneg_int(capture.get("analyzedFrames"))
    source_frames = parse_nonneg_int(capture.get("sourceFrames"))
    if analyzed is not None and source_frames is not None:
        segments.append(f"分析{analyzed}/{source_frames}帧")
    inf_w = parse_nonneg_int(capture.get("inferenceWidth"))
    inf_h = parse_nonneg_int(capture.get("inferenceHeight"))
    if inf_w is not None and inf_h is not None:
        segments.append(f"推理输入{inf_w}×{inf_h}")
    seconds = finite_float(capture.get("analysisSeconds"), allow_str=True)
    if seconds is not None:
        segments.append(f"耗时{seconds:.1f}秒")
    return f"{label}：{'，'.join(segments)}" if segments else None


def _format_phase_window_lines(raw_windows: Any) -> list[str]:
    if not isinstance(raw_windows, Sequence) or isinstance(raw_windows, (str, bytes)):
        return []
    lines: list[str] = []
    for item in raw_windows:
        if not isinstance(item, Mapping):
            continue
        raw_ranges = item.get("ranges")
        if not isinstance(raw_ranges, Sequence) or isinstance(raw_ranges, (str, bytes)):
            continue
        spans: list[str] = []
        for pair in raw_ranges:
            if isinstance(pair, Sequence) and not isinstance(pair, (str, bytes)) and len(pair) >= 2:
                lo = finite_float(pair[0])
                hi = finite_float(pair[1])
                if lo is not None and hi is not None:
                    spans.append(f"{lo:.2f}～{hi:.2f}s")
        if not spans:
            continue
        seg = clean_text(item.get("segment"))
        phase = clean_text(item.get("phase"))
        seg_label = SEGMENT_LABELS.get(seg, seg)
        phase_label = PHASES.get(phase, phase)
        lines.append(f"  {seg_label}/{phase_label}：{'、'.join(spans)}")
    return lines


def _diagnostic_lines(model: NormalizedReportModel) -> list[str]:
    """格式化录像采集、身体可见程度与动作时段的诊断说明（缺失或脏子键安全降级）。"""
    lines = [
        "",
        f"采集与分段诊断（离线分析模型：{model.pose_variant or '未知'} / CPU）：",
    ]
    for view, label in VIEW_LABELS.items():
        diagnostic = model.diagnostics.get(view)
        if not isinstance(diagnostic, Mapping) or not diagnostic:
            lines.append(label + "：缺少录像")
            continue
        cap_line = _format_capture_line(label, model.capture.get(view))
        if cap_line:
            lines.append(cap_line)
        source = clean_text(diagnostic.get("phaseSource"), "own_view")
        if source == "own_view":
            source_label = "本视角检测"
        else:
            source_view = "正面" if source.startswith("front") else "侧面"
            source_label = f"{source_view}提供同步时间段，各自测量"
        diag_parts: list[str] = []
        body_valid = parse_nonneg_int(diagnostic.get("bodyValidFrames"))
        total_frames = parse_nonneg_int(diagnostic.get("totalFrames"))
        if body_valid is not None and total_frames is not None:
            diag_parts.append(f"可见肩髋链{body_valid}/{total_frames}帧")
        reason = clean_text(diagnostic.get("reason"), "未记录")
        diag_parts.extend([source_label, f"本路检测：{reason}"])
        lines.append(f"{label}：{'；'.join(diag_parts)}")
        ratios = diagnostic.get("jointValidRatios")
        if isinstance(ratios, Sequence) and not isinstance(ratios, (str, bytes)):
            ratio_items = [
                f"{name}{val:.0%}"
                for index, name in _DIAGNOSTIC_JOINTS.items()
                if index < len(ratios) and (val := finite_float(ratios[index])) is not None
            ]
            if ratio_items:
                lines.append("关键点有效比例：" + "、".join(ratio_items))
        lines.extend(_format_phase_window_lines(model.phase_windows.get(view)))
    lines.extend(format_timing_diagnostics(model.diagnostics, model.alignment))
    return lines


def _append_custom_threshold_lines(lines: list[str], note: str, items: tuple[str, ...]) -> None:
    if not note:
        return
    lines.append(note)
    lines.extend(f"  - {item}" for item in items)


def _fmt_pts(points: float) -> str:
    return f"{points:.1f}".rstrip("0").rstrip(".")


def _fmt_opt_score(score: float | None, *, fallback: str) -> str:
    return fallback if score is None else f"{score:.1f} 分"


def _append_exam_action_lines(
    lines: list[str], index: int, sec: ActionReportSection, *, use_attached_summary: bool
) -> None:
    sim_fallback = "不可用（无法判定）" if sec.similarity_unavailable else "免模板"
    sim_str = _fmt_opt_score(sec.similarity_percent, fallback=sim_fallback)
    rule_str = _fmt_opt_score(sec.rule_percent, fallback="—")
    final_str = _fmt_opt_score(sec.final_percent, fallback="暂无法评定")
    lines.append(
        f"\n【动作 {index}】{sec.action_label} | 综合 {final_str} | "
        f"相似度 {sim_str} | 规则 {rule_str} | 扣分 -{_fmt_pts(sec.total_deduction_points)} 分"
    )
    if sec.similarity_unavailable_reason:
        lines.append(f"  模板相似度说明：{sec.similarity_unavailable_reason}")
    elif sec.similarity_note:
        lines.append(f"  模板相似度说明：{sec.similarity_note}")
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
            use_attached_summary=use_attached_summary,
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
            use_attached_summary=use_attached_summary,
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
            use_attached_summary=use_attached_summary,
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
                use_attached_summary=use_attached_summary,
            )
    if sec.timing_diagnostics:
        lines.append("  动作时序诊断：")
        lines.extend(f"    {line}" for line in sec.timing_diagnostics)


def _format_exam_model_text(
    model: NormalizedReportModel, *, use_attached_summary: bool = False
) -> str:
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
        sim_fallback = "不可用（无法判定）" if summary.similarity_unavailable else "免模板（不计）"
        sim_str = _fmt_opt_score(summary.similarity_percent, fallback=sim_fallback)
        rule_str = _fmt_opt_score(summary.rule_percent, fallback="—")
        combined_str = (
            "暂无法评定" if summary.combined_percent is None else f"{summary.combined_percent} 分"
        )
        lines.extend(
            [
                "",
                f"计分模式：{summary.scoring_mode_label}",
                f"综合得分：{combined_str}",
                f"相似度分：{sim_str}；规则规范分：{rule_str}；规则总扣分：-{_fmt_pts(summary.total_deduction_points)} 分",
                f"统计汇总：违规扣分 {summary.violation_count} 项；通过 {summary.pass_count} 项；"
                f"暂无法判断 {summary.unable_count} 项；待复核 {summary.needs_review_count} 项",
            ]
        )
        if summary.similarity_unavailable_reason:
            lines.append(f"模板相似度说明：{summary.similarity_unavailable_reason}")
        elif summary.similarity_note:
            lines.append(f"模板相似度说明：{summary.similarity_note}")
    lines.extend(["", f"评定结论：{model.headline.title}", model.headline.subtitle])

    if model.action_sections:
        for idx, sec in enumerate(model.action_sections, 1):
            _append_exam_action_lines(lines, idx, sec, use_attached_summary=use_attached_summary)
    elif model.all_checks:
        _append_synthetic_exam_checks(
            lines, model.all_checks, use_attached_summary=use_attached_summary
        )
    return "\n".join(lines) + "\n"


def _append_synthetic_exam_checks(
    lines: list[str], checks: list[NormalizedCheck], *, use_attached_summary: bool
) -> None:
    lines.append("")
    for c in checks:
        _append_check_entry(
            lines,
            f"- [{c.status_display}] {c.segment_label} / {c.phase_label}：{c.name}",
            standard=c.standard,
            reason=c.reason,
            check=c,
            use_attached_summary=use_attached_summary,
        )


_REP_MISMATCH_RE = re.compile(r"检测到 [^。\s]+ 次动作，应做 [^。\s]+ 次")


def _dedup_practice_subtitle(model: NormalizedReportModel, *, saved_summary: str) -> str:
    """剔除已在保存摘要或检查项范围行中展示的重复提示，保留 HTML/结果页原副标题口径。"""
    subtitle = model.headline.subtitle
    if model.skipped_checks_note and model.skipped_checks_note in subtitle:
        subtitle = subtitle.replace(model.skipped_checks_note, "")
    if saved_summary:
        for match in _REP_MISMATCH_RE.findall(subtitle):
            if match in saved_summary:
                subtitle = subtitle.replace(f"{match}。", "").replace(match, "")
        inc_text = practice_model.INCOMPLETE_RECOVERY_TEXT
        if inc_text in saved_summary:
            subtitle = subtitle.replace(f"{inc_text}。", "").replace(inc_text, "")
    return re.sub(r"\s{2,}", " ", subtitle).strip()


def _format_practice_model_text(
    model: NormalizedReportModel, *, use_attached_summary: bool = False
) -> str:
    h = model.header
    c = model.counts
    lines = [
        "散打动作问题说明（不打分）",
        f"学生：{h.student_id} {h.student_name}".strip(),
        f"动作：{h.action_label}；{h.stance_label}",
        f"记录时间：{h.created_at_local}；保存至：{h.expires_at_local}；记录版本：{format_revision_label(h.revision)}",
        f"规则版本：{h.rule_version}",
        h.backend_description,
    ]
    _append_custom_threshold_lines(lines, h.custom_threshold_note, h.custom_threshold_items)
    lines.append("")
    saved_summary = model.saved_summary if model.all_checks else ""
    if saved_summary:
        lines.append(saved_summary)
    subtitle = _dedup_practice_subtitle(model, saved_summary=saved_summary)
    lines.append(model.headline.title)
    if subtitle:
        lines.append(subtitle)
    if model.skipped_checks_note:
        lines.append(f"检查项范围：{model.skipped_checks_note}")
    if model.fusion_method:
        lines.append(
            "分析方式：正侧面按动作/检查项及有效帧比例加权；仅适用单视角公式的项目单独注明。"
        )
    lines.append(
        f"统计：{STATUS_LABELS['candidate']} {c.candidate_count} 项；"
        f"{STATUS_LABELS['not_observed']} {c.not_observed_count} 项；"
        f"{STATUS_LABELS['unable']} {c.unable_count} 项；"
        f"{AUDIT_LABELS['revoked']} {c.revoked_count} 项"
    )
    if model.diagnostics:
        lines.extend(_diagnostic_lines(model))
    lines += ["", "动作问题："]
    for i, item in enumerate(model.candidate_checks, 1):
        state = item.review_display or PRACTICE_REVIEW_PENDING_LABEL
        _append_check_entry(
            lines,
            f"{i}. {item.segment_label} / {item.phase_label} / {item.body_part}：{item.name}（{state}）",
            standard=item.standard,
            reason=item.reason,
            check=item,
            use_attached_summary=use_attached_summary,
        )
    if not model.candidate_checks:
        lines.append(REPORT_SECTION_TITLES["practice_no_candidates"])
    for title, bucket, prefix in (
        (f"{REPORT_SECTION_TITLES['practice_unable']}：", model.unable_checks, ""),
        (
            f"{REPORT_SECTION_TITLES['practice_revoked']}：",
            model.revoked_checks,
            f"[{AUDIT_LABELS['revoked']}] ",
        ),
    ):
        if not bucket:
            continue
        lines += ["", title]
        for item in bucket:
            _append_check_entry(
                lines,
                f"- {prefix}{item.segment_label} / {item.phase_label} / {item.body_part}：{item.name}",
                standard=item.standard,
                reason=item.reason,
                check=item,
                use_attached_summary=use_attached_summary,
            )
    if model.needs_rerecord and practice_model.RERECORD_HINT not in subtitle:
        lines += ["", practice_model.RERECORD_HINT]
    if model.fusion_method or model.not_observed_checks:
        lines += ["", f"{REPORT_SECTION_TITLES['practice_not_observed']}（不代表全部动作合格）："]
        for item in model.not_observed_checks:
            _append_check_entry(
                lines,
                f"- {item.segment_label} / {item.phase_label}：{item.name}",
                standard=item.standard,
                reason=item.reason,
                check=item,
                use_attached_summary=use_attached_summary,
            )
    return "\n".join(lines) + "\n"


def build_and_format_report(record: Mapping[str, Any]) -> tuple[NormalizedReportModel, str]:
    """单次构建练习报告模型并复用预构测量摘要生成纯文本报告，供多入口共享。"""
    model = practice_model.build_report_model(dict(record))
    return model, _format_practice_model_text(model, use_attached_summary=True)


def format_report(
    record: Mapping[str, Any] | NormalizedReportModel,
    *,
    use_attached_summary: bool = False,
) -> str:
    """格式化练习纯文本报告；默认不复用缓存摘要以兼容外部 ``replace`` 更新。"""
    if isinstance(record, NormalizedReportModel):
        return _format_practice_model_text(record, use_attached_summary=use_attached_summary)
    return build_and_format_report(record)[1]


def render_report_text(source: NormalizedReportModel | Mapping[str, Any]) -> str:
    """统一纯文本报告入口：支持练习记录字典、考试评分字典或共享 ``NormalizedReportModel``。"""
    if isinstance(source, NormalizedReportModel):
        return (
            _format_exam_model_text(source, use_attached_summary=False)
            if source.report_mode == "exam"
            else _format_practice_model_text(source, use_attached_summary=False)
        )
    if isinstance(source, Mapping):
        if "actions" in source or "scoring_mode" in source:
            return _format_exam_model_text(
                build_exam_report_model(source), use_attached_summary=True
            )
        return format_report(source)
    raise TypeError("source 必须是 NormalizedReportModel 或 Mapping 类型")
