# -*- coding: utf-8 -*-
"""结果页右栏证据区的纯展示模型：检查项元数据与分层测量文案拼装，以及同次同阶段正侧代表帧配对。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.reporting import (
    EvidenceSelection,
    NormalizedCheck,
    RawFrameKey,
    VideoIdentity,
    build_check_measurement_view,
)

from apps.tk.views.practice_result.exam_view_types import (
    EXAM_REVIEW_LABELS,
    ExamCheckViewInfo,
    format_points,
    read_check_exam_info,
)

PhotoCacheKey = tuple[str, VideoIdentity, str, int, str, tuple[int, ...]]


def build_photo_cache_key(
    view: str, raw_key: RawFrameKey, selected: EvidenceSelection
) -> PhotoCacheKey:
    """生成带记录、视频身份、视角、帧号、引用与高亮部位的缩略图缓存键。"""
    record_identity, video_identity, frame_idx = raw_key
    return (
        record_identity,
        video_identity,
        view,
        frame_idx,
        selected.ref,
        selected.highlight_joints,
    )


_UNIT_LEGEND = "注：报告中“1 倍上身长”指肩到胯的躯干长度。"
_STATUS_TEXT = {
    "violation": "违规扣分",
    "pass": "通过",
    "unable": "暂无法判断",
}


@dataclass(frozen=True)
class EvidenceZoomTarget:
    """当前展示画面的高清放大描述符：按需复用只读原帧现绘，不跨项囤积全分辨率标注图。"""

    caption: str
    video_path: Path
    raw_key: RawFrameKey
    landmarks: Any
    valid_mask: list | None
    highlight_joints: tuple[int, ...]
    fallback_bgr: Any = None


def prioritize_visible_prefetch_checks(
    checks: Sequence[NormalizedCheck],
    *,
    exam_mode: bool = False,
    check_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[NormalizedCheck]:
    """优先预读当前可见的疑似问题/违规与无法判断项；考试模式按改判后有效状态筛选。"""
    if exam_mode:
        infos = [(c, read_check_exam_info(c, check_meta)) for c in checks]
        priority = [c for c, info in infos if info.effective_status == "violation"]
        unable = [c for c, info in infos if info.effective_status == "unable"]
    else:
        priority = [
            c for c in checks if c.status in {"candidate", "violation"} and c.review != "revoked"
        ]
        unable = [c for c in checks if c.status == "unable"]
    actionable = [*priority, *unable]
    return actionable if actionable else list(checks)


@dataclass(frozen=True)
class EvidenceDisplayContent:
    """右栏证据区文字的分层视图模型（标准、依据、必要测量、按需详细与复核日志）。"""

    standard_text: str
    reason_text: str
    essential_text: str
    detail_text: str
    unit_note: str
    has_details: bool


def build_evidence_display_content(check: NormalizedCheck) -> EvidenceDisplayContent:
    """将检查项规整为标准、依据、默认可见必要测量与折叠区详细/复核文本。"""
    standard = str(check.standard or "").strip() or "未提供"
    source = str(check.source or "").strip()
    source_suffix = f"（出处：{source}）" if source else ""
    standard_text = f"动作标准：{standard}{source_suffix}"
    reason_text = f"判定依据：{str(check.reason or '').strip() or '未记录'}"

    mview = build_check_measurement_view(check)
    essential_text = (
        "必要测量数据：\n" + "\n".join(f"  {line}" for line in mview.essential_lines)
        if mview.essential_lines
        else ""
    )
    detail_blocks: list[str] = []
    if mview.detail_lines:
        detail_blocks.append("详细数据：\n" + "\n".join(f"  {line}" for line in mview.detail_lines))
    if mview.audit_lines:
        detail_blocks.append("复核记录：\n" + "\n".join(f"  {line}" for line in mview.audit_lines))
    detail_text = "\n".join(detail_blocks)
    combined = "\n".join((standard_text, reason_text, essential_text, detail_text))
    unit_note = _UNIT_LEGEND if "倍上身长" in combined else ""
    return EvidenceDisplayContent(
        standard_text=standard_text,
        reason_text=reason_text,
        essential_text=essential_text,
        detail_text=detail_text,
        unit_note=unit_note,
        has_details=bool(detail_text),
    )


def format_practice_check_meta(check: NormalizedCheck) -> str:
    """格式化练习检查项的阶段、部位、判定状态与复核摘要行。"""
    rev_tag = f"【{check.review_display}】" if check.review_display else ""
    return (
        f"阶段：{check.segment_label} / {check.phase_label} · 部位：{check.body_part} · "
        f"状态：{check.status_display} {rev_tag}"
    )


def format_exam_check_meta(check: NormalizedCheck, info: ExamCheckViewInfo) -> str:
    """格式化考试检查项的动作、阶段、部位、扣分状态与复核摘要行。"""
    action_part = f"动作：{info.action_label} · " if info.action_label else ""
    status_text = _STATUS_TEXT.get(info.effective_status, check.status_display)
    if info.effective_status == "violation":
        ded_text = f"（扣 {format_points(info.applied_deduction)} 分）"
    elif info.effective_status == "unable":
        ded_text = "（待复核·不扣分）"
    else:
        ded_text = ""
    rev_label = EXAM_REVIEW_LABELS.get(info.review, "")
    rev_tag = f"【{rev_label}】" if rev_label else ""
    return (
        f"{action_part}阶段：{check.segment_label} / {check.phase_label} · "
        f"部位：{check.body_part} · 状态：{status_text}{ded_text} {rev_tag}"
    )


def _is_primary_selection(sel: EvidenceSelection) -> bool:
    return sel.purpose != "reference" and not sel.reference_for


def _group_priority(items: Sequence[EvidenceSelection]) -> int:
    primaries = [sel for sel in items if _is_primary_selection(sel)]
    if any(sel.purpose == "violation" for sel in primaries):
        return 0
    has_measured = any(sel.purpose != "diagnostic" for sel in primaries)
    has_diagnostic = any(sel.purpose == "diagnostic" for sel in primaries)
    if has_measured and not has_diagnostic:
        return 1
    if has_measured:
        return 2
    return 3


def pair_view_selections(
    selections: Sequence[EvidenceSelection],
    catalog: Mapping[str, Mapping[str, Any]],
    views: Sequence[str] = ("front", "side"),
) -> tuple[dict[str, EvidenceSelection], dict[str, int]]:
    """从单次 ``select_evidence`` 结果中按同 ``(repetition, phase_label)`` 组配对正侧帧。

    同组同阶段既有正面又有侧面时成对展示，杜绝把不同次或不同阶段的画面拼在一起；
    分组优先级仅由独立主图（不含测量参照或伴随观测）决定：违规 > 实测 > 诊断回退，
    同时统计各视角在其余选图中的总张数。
    """
    view_set = set(views)
    valid = [s for s in selections if s.view in view_set and catalog.get(s.ref) is not None]
    view_counts = {view: sum(1 for s in valid if s.view == view) for view in views}
    if not valid:
        return {}, view_counts
    groups: dict[tuple[int | None, str], dict[str, EvidenceSelection]] = {}
    group_items: dict[tuple[int | None, str], list[EvidenceSelection]] = {}
    for sel in valid:
        key = (sel.repetition, sel.phase_label)
        group_items.setdefault(key, []).append(sel)
        view_map = groups.setdefault(key, {})
        existing = view_map.get(sel.view)
        if existing is None or (not _is_primary_selection(existing) and _is_primary_selection(sel)):
            view_map[sel.view] = sel
    chosen_key = min(group_items, key=lambda key: _group_priority(group_items[key]))
    return groups[chosen_key], view_counts
