"""把保存的动作计数、时间对应记录与相位时间线转换为各报告入口共用的说明与模型。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from core.evaluation.action_catalog import ACTION_SEGMENTS, DERIVED_SEGMENTS, PHASES, SEGMENT_LABELS
from core.media import VIEW_LABELS
from core.reporting.practice_types import NormalizedCheck, PhaseTimelineItem, finite_float


def _count_text(counts: dict) -> str:
    return "、".join(
        f"{SEGMENT_LABELS.get(action, action)}{count}次" for action, count in counts.items()
    )


def _event_text(event: dict) -> str:
    name = SEGMENT_LABELS.get(event.get("segment", ""), event.get("segment", "动作未记录"))
    times = []
    for key, label in (("start", "开始"), ("peak", "峰值"), ("end", "结束")):
        numeric = finite_float(event.get(key))
        times.append(f"{label}{numeric:.3f}秒" if numeric is not None else f"{label}时刻未记录")
    ending = "；未观察到收回" if event.get("ending") == "held" else ""
    return f"{name}；{'，'.join(times)}{ending}"


def _view_lines(view: str, diagnostic: dict, counts: dict) -> list[str]:
    label = VIEW_LABELS[view]
    source = diagnostic.get("timingSource")
    borrowed = source in VIEW_LABELS and source != view
    events = diagnostic.get("eventDetails")
    projected = diagnostic.get("projectedEventDetails")
    lines = []
    if borrowed:
        lines.append(f"{label}阶段时间来自{VIEW_LABELS[source]}，本路未独立计次。")
        for number, event in enumerate(projected or [], 1):
            lines.append(f"{label}共用事件{number}：{_event_text(event)}")
    elif events is not None or view in counts:
        saved_counts = counts.get(view)
        if saved_counts is None:
            saved_counts = dict(Counter(event["segment"] for event in events))
        summary = _count_text(saved_counts) or "0次"
        lines.append(f"{label}独立检测：{summary}。")
        for number, event in enumerate(events or [], 1):
            lines.append(f"{label}事件{number}：{_event_text(event)}")
        if events is None and saved_counts:
            lines.append(f"{label}未保存逐次动作时间。")
    return lines


def _correspondence_lines(diagnostics: dict, alignment: dict) -> list[str]:
    lines = []
    for pair in alignment.get("eventPairs", []):
        action = SEGMENT_LABELS.get(pair["segment"], pair["segment"])
        lines.append(
            f"已对应：{action}，正面事件{pair['frontIndex'] + 1}与侧面事件{pair['sideIndex'] + 1}。"
        )
    for event in alignment.get("unmatchedEvents", []):
        view = event["view"]
        borrowing = [
            VIEW_LABELS[name]
            for name, diagnostic in diagnostics.items()
            if name in VIEW_LABELS
            and isinstance(diagnostic, Mapping)
            and diagnostic.get("timingSource") == view
            and name != view
        ]
        reason = (
            f"供{'、'.join(borrowing)}共用阶段时间，未作独立事件配对"
            if borrowing
            else event.get("reason") or alignment.get("reason") or "未找到唯一对应事件"
        )
        lines.append(
            f"未独立对应：{VIEW_LABELS.get(view, view)}事件{event['index'] + 1}，"
            f"{_event_text(event)}；原因：{reason}。"
        )
    for scope, phase in alignment.get("phases", {}).items():
        if phase.get("reliable") or not phase.get("reason"):
            continue
        segment, _, moment = scope.partition(":")
        lines.append(
            f"阶段对应受限：{SEGMENT_LABELS.get(segment, segment)}/{PHASES.get(moment, moment)}；"
            f"{phase['reason']}。"
        )
    return lines


def _shared_timeline_lines(diagnostics: dict, alignment: dict) -> list[str]:
    """新结果只显示来源机位的一份动作记录，各检查共用它的时间。"""
    source = alignment["timingSource"]
    label = VIEW_LABELS[source]
    raw_data = diagnostics.get(source)
    data = raw_data if isinstance(raw_data, Mapping) else {}
    events = data.get("eventDetails")
    lines = [f"动作次数和阶段时间统一来自{label}，各机位共用同一份识别结果。"]
    raw_selection = alignment.get("sourceSelection")
    selection = raw_selection if isinstance(raw_selection, Mapping) else {}
    if selection.get("reason"):
        lines.append(f"来源选择：{selection['reason']}。")
    raw_counts = alignment.get("eventCounts")
    event_counts = raw_counts if isinstance(raw_counts, Mapping) else {}
    counts = event_counts.get(source)
    if isinstance(counts, Mapping):
        lines.append(f"共用动作记录：{_count_text(counts) or '0次'}。")
    for number, event in enumerate(events or [], 1):
        lines.append(f"共用事件{number}：{_event_text(event)}")
    if events is None:
        lines.append("未保存逐次动作时间。")
    return lines


def format_timing_diagnostics(diagnostics: dict, alignment: dict) -> list[str]:
    """只解释保存的数据；未记录事件的旧结果不会被补写为零次。"""
    lines = []
    if alignment:
        method = {
            "video_timestamps": "录像时间",
            "shared_clock": "共同采集时钟",
            "action_peaks": "出拳峰值",
        }.get(alignment.get("method"), "对应方法未记录")
        parts = [f"时间对应：{method}"]
        offset = finite_float(alignment.get("sideOffsetSeconds"))
        if offset is not None:
            parts.append(f"侧面时间偏移{offset:.3f}秒")
        if "reliable" in alignment:
            parts.append("可对应" if alignment["reliable"] else "存在对应限制")
        if alignment.get("reason"):
            parts.append(str(alignment["reason"]))
        lines.append("；".join(parts) + "。")
    if alignment.get("timingSource") in VIEW_LABELS and "sourceSelection" in alignment:
        lines.extend(_shared_timeline_lines(diagnostics, alignment))
    else:
        # 历史记录仍按当时保存的独立观测解释，不用当前识别策略改写它。
        raw_counts = alignment.get("eventCounts")
        counts = raw_counts if isinstance(raw_counts, Mapping) else {}
        for view in VIEW_LABELS:
            raw_view = diagnostics.get(view)
            view_diag = raw_view if isinstance(raw_view, Mapping) else {}
            lines.extend(_view_lines(view, view_diag, counts))
    lines.extend(_correspondence_lines(diagnostics, alignment))
    return lines


def timing_payload_from_shared_record(
    shared_record: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """从 ``sharedActionRecord`` 还原 ``format_timing_diagnostics`` 所需的 ``(diagnostics, alignment)``。"""
    if not isinstance(shared_record, Mapping):
        return {}, {}
    raw_views = shared_record.get("views")
    diagnostics: dict[str, Any] = {}
    if isinstance(raw_views, Mapping):
        for key, value in raw_views.items():
            if isinstance(value, Mapping):
                diagnostics[str(key)] = dict(value)
    source = shared_record.get("timingSource")
    if isinstance(source, str) and source in VIEW_LABELS:
        if source not in diagnostics and (
            "eventDetails" in shared_record or "events" in shared_record
        ):
            diagnostics[source] = {}
        if source in diagnostics:
            if "eventDetails" not in diagnostics[source] and "eventDetails" in shared_record:
                diagnostics[source]["eventDetails"] = shared_record["eventDetails"]
            if "events" not in diagnostics[source] and "events" in shared_record:
                diagnostics[source]["events"] = shared_record["events"]
    return diagnostics, dict(shared_record)


def _valid_time_pairs(raw_ranges: Any) -> list[list[float]]:
    pairs: list[list[float]] = []
    if not isinstance(raw_ranges, (list, tuple)):
        return pairs
    for span in raw_ranges:
        if isinstance(span, (list, tuple)) and len(span) >= 2:
            lo = finite_float(span[0], allow_str=True)
            hi = finite_float(span[1], allow_str=True)
            if lo is not None and hi is not None:
                pairs.append([lo, hi])
    return pairs


def _append_phase_span(
    by_view: dict[str, dict[tuple[str, str], list[list[float]]]],
    view: str,
    segment: str,
    phase: str,
    span: list[float],
) -> None:
    if not segment or not phase:
        return
    bucket = by_view.setdefault(view, {}).setdefault((segment, phase), [])
    if span not in bucket:
        bucket.append(span)


def phase_windows_from_shared_record(
    shared_record: Mapping[str, Any] | None,
) -> dict[str, list[dict[str, Any]]]:
    """从 ``sharedActionRecord`` 提取可供 ``build_phase_timeline`` 消费的 ``phaseWindows`` 结构。"""
    if not isinstance(shared_record, Mapping):
        return {}
    raw_source = shared_record.get("timingSource")
    source = raw_source if isinstance(raw_source, str) and raw_source else "front"
    by_view: dict[str, dict[tuple[str, str], list[list[float]]]] = {}

    raw_phases = shared_record.get("phases")
    if isinstance(raw_phases, Mapping):
        for scope, entry in raw_phases.items():
            if not isinstance(entry, Mapping) or ":" not in str(scope):
                continue
            segment, _, phase = str(scope).partition(":")
            ranges = entry.get("ranges")
            if isinstance(ranges, Mapping):
                for view_name, view_ranges in ranges.items():
                    for pair in _valid_time_pairs(view_ranges):
                        _append_phase_span(by_view, str(view_name), segment, phase, pair)
            else:
                for pair in _valid_time_pairs(ranges):
                    _append_phase_span(by_view, source, segment, phase, pair)

    instances = shared_record.get("phaseInstances")
    if isinstance(instances, (list, tuple)):
        for inst in instances:
            if not isinstance(inst, Mapping):
                continue
            lo = finite_float(inst.get("start"), allow_str=True)
            hi = finite_float(inst.get("end"), allow_str=True)
            if lo is not None and hi is not None:
                _append_phase_span(
                    by_view,
                    source,
                    str(inst.get("segment") or ""),
                    str(inst.get("phase") or ""),
                    [lo, hi],
                )

    return {
        view: [
            {"segment": seg, "phase": phase, "ranges": pairs}
            for (seg, phase), pairs in entries.items()
        ]
        for view, entries in by_view.items()
        if entries
    }


def _ordered_stages(action: str) -> list[tuple[str, str, str]]:
    """时间线的阶段顺序：开始实战式 →（各动作段）→ 结束实战式。"""
    if action == "stance":
        return [("stance", "start", "开始实战式"), ("stance", "end", "结束实战式")]
    stages = [("stance", "start", "开始实战式")]
    for seg in ACTION_SEGMENTS.get(action, (action,)):
        stages.append((seg, "segment", SEGMENT_LABELS.get(seg, seg)))
    stages.append(("stance", "end", "结束实战式"))
    return stages


def _phase_times(phase_windows: Mapping[str, Any]) -> dict[tuple[str, str], list[float]]:
    phase_times: dict[tuple[str, str], list[float]] = {}
    for view_phases in phase_windows.values():
        if isinstance(view_phases, (list, tuple)):
            for pw in view_phases:
                if not isinstance(pw, Mapping):
                    continue
                key = (str(pw.get("segment", "")), str(pw.get("phase", "")))
                for r in pw.get("ranges", []):
                    if isinstance(r, (list, tuple)) and len(r) >= 2:
                        lo = finite_float(r[0], allow_str=True)
                        hi = finite_float(r[1], allow_str=True)
                        if lo is not None and hi is not None:
                            phase_times.setdefault(key, []).extend([lo, hi])
    return phase_times


# 动作段核心阶段：拳法为 motion/finish，低鞭腿另含 retract；排除前后缓冲 prepare/recovered（纯 prepare 段仍可回退）。
_CORE_SEGMENT_PHASES = frozenset({"motion", "finish", "retract"})


def build_phase_timeline(
    action: str,
    all_checks: list[NormalizedCheck],
    phase_windows: Mapping[str, Any],
    *,
    issue_statuses: Collection[str] = ("candidate",),
    pass_statuses: Collection[str] = ("not_observed",),
    title_prefix: str = "",
) -> list[PhaseTimelineItem]:
    """相位时间线数据：各阶段的起止时间与按状态计数的检查项。"""
    phase_times = _phase_times(phase_windows)
    items: list[PhaseTimelineItem] = []
    issue_set = set(issue_statuses)
    pass_set = set(pass_statuses)
    for seg, p_kind, stage_title in _ordered_stages(action):
        if p_kind == "segment":
            stage_checks = [
                c for c in all_checks if c.segment == seg and c.phase not in {"start", "end"}
            ]
            core_times: list[float] = []
            fallback_times: list[float] = []
            for (segment, phase), stamps in phase_times.items():
                if segment == seg and phase not in {"start", "end"}:
                    fallback_times.extend(stamps)
                    if phase in _CORE_SEGMENT_PHASES:
                        core_times.extend(stamps)
            times_list = core_times or fallback_times
        else:
            stage_checks = [c for c in all_checks if c.segment == seg and c.phase == p_kind]
            times_list = phase_times.get((seg, p_kind), [])
        if p_kind == "segment" and seg in DERIVED_SEGMENTS and not stage_checks and not times_list:
            continue
        if times_list:
            t_min, t_max = min(times_list), max(times_list)
            time_text = f"{t_min:.2f}s ～ {t_max:.2f}s"
        else:
            t_min, t_max = 0.0, 0.0
            time_text = "时间段未记录"
        items.append(
            PhaseTimelineItem(
                segment=seg,
                phase=p_kind,
                title=f"{title_prefix}{stage_title}",
                time_range_text=time_text,
                start_seconds=t_min,
                end_seconds=t_max,
                candidate_count=sum(
                    1 for c in stage_checks if c.status in issue_set and c.review != "revoked"
                ),
                unable_count=sum(1 for c in stage_checks if c.status == "unable"),
                not_observed_count=sum(
                    1
                    for c in stage_checks
                    if c.status in pass_set and ("pass" in pass_set or c.review != "revoked")
                ),
                checks=stage_checks,
            )
        )
    return items


def resolve_exam_timing_lines(
    action_item: Mapping[str, Any], shared_record: dict[str, Any] | None
) -> tuple[str, ...]:
    """从单动作记录或共享动作记录提取可读时序诊断行。"""
    raw_td = action_item.get("timing_diagnostics")
    if isinstance(raw_td, Sequence) and not isinstance(raw_td, (str, bytes)):
        lines = tuple(str(line) for line in raw_td if line is not None and str(line).strip())
        if lines:
            return lines
    if shared_record:
        diag_p, align_p = timing_payload_from_shared_record(shared_record)
        return tuple(format_timing_diagnostics(diag_p, align_p))
    if isinstance(raw_td, Mapping):
        if "diagnostics" in raw_td or "alignment" in raw_td:
            diag = raw_td.get("diagnostics")
            align = raw_td.get("alignment")
            return tuple(
                format_timing_diagnostics(
                    dict(diag) if isinstance(diag, Mapping) else {},
                    dict(align) if isinstance(align, Mapping) else {},
                )
            )
        if "views" in raw_td or (
            "timingSource" in raw_td and "front" not in raw_td and "side" not in raw_td
        ):
            diag_p, align_p = timing_payload_from_shared_record(raw_td)
            return tuple(format_timing_diagnostics(diag_p, align_p))
        return tuple(format_timing_diagnostics(dict(raw_td), {}))
    return ()
