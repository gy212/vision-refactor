"""从保存的检查依据中选择报告与结果页共用的代表画面。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from core.evaluation.action_catalog import PHASES, SEGMENT_LABELS
from core.media import VIEW_LABELS
from core.reporting.practice_types import NormalizedCheck, finite_float

_PURPOSE_RANK = {
    "violation": 0,
    "diagnostic": 0,
    "reference": 1,
    "observation": 2,
    "unknown": 3,
}
_PHASE_ORDER = {phase: idx for idx, phase in enumerate(PHASES)}
_VIEW_ORDER = {view: idx for idx, view in enumerate(VIEW_LABELS)}


@dataclass(frozen=True)
class EvidenceSelection:
    """某条原始检查所使用的画面及其展示依据。"""

    ref: str
    check_id: str
    phase_label: str
    view: str
    highlight_joints: tuple[int, ...]
    purpose: str
    weight: float
    metadata_recorded: bool
    repetition: int | None = None
    timing_source: str = ""
    reference_for: str = ""
    representative: bool = False
    phase: str = ""
    segment: str = ""
    segment_label: str = ""


def _saved_selection(check: NormalizedCheck, detail: dict, catalog: dict) -> EvidenceSelection:
    ref = detail["ref"]
    weight = finite_float(detail.get("weight", 0.0), allow_str=True)
    segment = str(detail.get("segment") or check.segment)
    segment_label = str(
        detail.get("segmentLabel") or SEGMENT_LABELS.get(segment) or check.segment_label
    )
    return EvidenceSelection(
        ref=ref,
        check_id=str(detail.get("checkId") or check.id),
        phase_label=str(detail.get("phaseLabel") or check.phase_label),
        view=str(catalog.get(ref, {}).get("view") or detail.get("view") or ""),
        highlight_joints=tuple(detail.get("highlightJoints", [])),
        purpose=str(detail.get("purpose", "unknown")),
        weight=0.0 if weight is None else weight,
        metadata_recorded="highlightJoints" in detail,
        repetition=detail.get("repetition"),
        timing_source=str(detail.get("timingSource", "")),
        reference_for=str(detail.get("referenceFor", "")),
        representative=bool(detail.get("representative", False)),
        phase=str(detail.get("phase") or check.phase),
        segment=segment,
        segment_label=segment_label,
    )


def _legacy_selection(check: NormalizedCheck, ref: str, catalog: dict) -> EvidenceSelection:
    """旧记录仅使用当时保存的观测与权重，不调用当前规则补造部位。"""
    view = str(catalog.get(ref, {}).get("view", ref.partition(":")[0]))
    measurement = next((m for m in check.measurements if m.get("view") == view), {})
    observed = measurement.get("issueObserved")
    if observed is True:
        purpose = "violation"
    elif observed is False:
        purpose = "observation"
    else:
        purpose = "unknown"
    fusion = check.fusion or {}
    weights = fusion.get("effectiveWeights") or fusion.get("baseWeights") or {}
    raw_weight = finite_float(weights.get(view, measurement.get("baseWeight", 0.0)), allow_str=True)
    return EvidenceSelection(
        ref,
        check.id,
        check.phase_label,
        view,
        (),
        purpose,
        0.0 if raw_weight is None else raw_weight,
        False,
        phase=check.phase,
        segment=check.segment,
        segment_label=check.segment_label,
    )


def _member_candidates(check: NormalizedCheck, catalog: dict) -> list[EvidenceSelection]:
    refs = set(check.evidence_refs)
    saved = [d for d in check.evidence_details if isinstance(d, dict) and d.get("ref") in refs]
    result = [_saved_selection(check, detail, catalog) for detail in saved]
    saved_refs = {detail["ref"] for detail in saved}
    result.extend(
        _legacy_selection(check, ref, catalog)
        for ref in dict.fromkeys(check.evidence_refs)
        if ref not in saved_refs
    )
    # 支持结论的画面优先；共同测量的参照面保留；主观测先于伴随观测；同级优先规则标记的最典型代表帧。
    return sorted(
        result,
        key=lambda item: (
            _PURPOSE_RANK.get(item.purpose, 3),
            bool(item.reference_for),
            -item.weight,
            not item.representative,
        ),
    )


def _reference_matches(
    reference: EvidenceSelection, source: EvidenceSelection, catalog: dict[str, dict]
) -> bool:
    """新证据按已保存的主图引用匹配，旧证据只接受已保存的相同采样时刻。"""
    if reference.reference_for:
        return reference.reference_for == source.ref
    source_frame = catalog.get(source.ref, {})
    return (
        "timeSeconds" in source_frame
        and catalog.get(reference.ref, {}).get("timeSeconds") == source_frame["timeSeconds"]
    )


def _instance_representatives(
    group: list[EvidenceSelection], catalog: dict[str, dict]
) -> list[EvidenceSelection]:
    """每个机位取一张；同级主图优先选有测量参照配对的采样，其次选伴随观测配对，参照或伴随只配已选主图。"""
    primary = [candidate for candidate in group if candidate.purpose != "reference"]
    ref_views_by_source: dict[str, set[str]] = {}
    paired_by_source: dict[str, set[str]] = {}
    for candidate in group:
        if candidate.reference_for:
            paired_by_source.setdefault(candidate.reference_for, set()).add(candidate.view)
            if candidate.purpose == "reference":
                ref_views_by_source.setdefault(candidate.reference_for, set()).add(candidate.view)
    views = dict.fromkeys(candidate.view for candidate in primary)
    selected: list[EvidenceSelection] = []
    for name in views:
        view_candidates = [candidate for candidate in primary if candidate.view == name]
        if selected:
            matched = next(
                (
                    candidate
                    for candidate in view_candidates
                    if candidate.reference_for
                    and any(candidate.reference_for == item.ref for item in selected)
                ),
                None,
            )
            if matched is not None:
                selected.append(matched)
                continue
            independent = next(
                (candidate for candidate in view_candidates if not candidate.reference_for),
                None,
            )
            if independent is not None:
                selected.append(independent)
            continue
        top = view_candidates[0]
        same_tier = [
            candidate
            for candidate in view_candidates
            if candidate.purpose == top.purpose
            and candidate.weight == top.weight
            and bool(candidate.reference_for) == bool(top.reference_for)
            and candidate.representative == top.representative
        ]
        chosen = next(
            (c for c in same_tier if ref_views_by_source.get(c.ref, set()) - {c.view}),
            next(
                (c for c in same_tier if paired_by_source.get(c.ref, set()) - {c.view}),
                top,
            ),
        )
        selected.append(chosen)
    selected_views = {item.view for item in selected}
    for candidate in group:
        if candidate.purpose != "reference" or candidate.view in selected_views:
            continue
        source = next(
            (
                item
                for item in selected
                if item.purpose != "reference" and _reference_matches(candidate, item, catalog)
            ),
            None,
        )
        if source is not None:
            selected.append(replace(candidate, reference_for=source.ref))
            selected_views.add(candidate.view)
    return selected


def _has_violation_evidence(picks: Sequence[EvidenceSelection]) -> bool:
    """判定单次选图是否包含违规依据（不把纯正常观测的测量参照算作违规）。"""
    primary_purposes = {item.ref: item.purpose for item in picks if item.purpose != "reference"}
    for item in picks:
        if item.purpose == "violation":
            return True
        if item.purpose == "reference" and (
            not item.reference_for or primary_purposes.get(item.reference_for) == "violation"
        ):
            return True
    return False


def _has_diagnostic_evidence(picks: Sequence[EvidenceSelection]) -> bool:
    """判定单次选图是否包含缺测/无法判定的诊断取帧。"""
    return any(item.purpose == "diagnostic" for item in picks)


def _select_member_picks(
    member: NormalizedCheck,
    catalog: dict[str, dict],
    *,
    filter_normal_reps: bool,
    view: str | None,
) -> list[EvidenceSelection]:
    candidates = _member_candidates(member, catalog)
    rep_picks: list[tuple[bool, bool, list[EvidenceSelection]]] = []
    for repetition in dict.fromkeys(candidate.repetition for candidate in candidates):
        group = [candidate for candidate in candidates if candidate.repetition == repetition]
        picks = _instance_representatives(group, catalog)
        has_violation = _has_violation_evidence(picks)
        has_diagnostic = _has_diagnostic_evidence(picks)
        if view is not None:
            picks = [candidate for candidate in picks if candidate.view == view]
        elif len(picks) == 1:
            extras = [c for c in group if c.view == picks[0].view and c not in picks]
            picks.extend(extras[:1])
        rep_picks.append((has_violation, has_diagnostic, picks))
    if filter_normal_reps and any(has_violation for has_violation, _, _ in rep_picks):
        rep_picks = [
            (has_violation, has_diagnostic, picks)
            for has_violation, has_diagnostic, picks in rep_picks
            if has_violation or has_diagnostic
        ]
    return [item for _, _, picks in rep_picks for item in picks]


def _semantic_rank(item: EvidenceSelection) -> tuple[int, bool, float, int]:
    return (
        _PURPOSE_RANK.get(item.purpose, 3),
        not item.representative,
        -item.weight,
        _PHASE_ORDER.get(item.phase, len(_PHASE_ORDER)),
    )


def _reading_order_key(item: EvidenceSelection) -> tuple[bool, int, int, int]:
    rep = item.repetition
    if isinstance(rep, int) and not isinstance(rep, bool):
        return (
            False,
            rep,
            _PHASE_ORDER.get(item.phase, len(_PHASE_ORDER)),
            _VIEW_ORDER.get(item.view, len(_VIEW_ORDER)),
        )
    return (
        True,
        0,
        _PHASE_ORDER.get(item.phase, len(_PHASE_ORDER)),
        _VIEW_ORDER.get(item.view, len(_VIEW_ORDER)),
    )


def _dedup_and_order_evidence(selections: Sequence[EvidenceSelection]) -> list[EvidenceSelection]:
    """跨成员按 (次号, 画面引用, 等价高亮部位) 去重，再按自然阅读序排列。"""
    deduped: dict[tuple[int | None, str, frozenset[int]], EvidenceSelection] = {}
    for item in selections:
        key = (item.repetition, item.ref, frozenset(item.highlight_joints))
        existing = deduped.get(key)
        if existing is None or _semantic_rank(item) < _semantic_rank(existing):
            deduped[key] = item
    return sorted(deduped.values(), key=_reading_order_key)


def select_evidence(
    check: NormalizedCheck, catalog: dict[str, dict], *, view: str | None = None
) -> list[EvidenceSelection]:
    """各成员和次数保留依据及必要参照，过滤正常次并跨成员去重后按自然阅读序返回。"""
    filter_normal_reps = check.status in {"candidate", "violation"}
    selected: list[EvidenceSelection] = []
    for member in check.members or (check,):
        selected.extend(
            _select_member_picks(
                member,
                catalog,
                filter_normal_reps=filter_normal_reps,
                view=view,
            )
        )
    return _dedup_and_order_evidence(selected)


def _instance_primary_picks(
    selections: Sequence[EvidenceSelection],
) -> dict[tuple[str, int | None], EvidenceSelection]:
    """每个检查次优先把最高权重（其次代表帧）的违规/诊断主图作为首选预算代表。"""
    best: dict[tuple[str, int | None], EvidenceSelection] = {}
    for item in selections:
        if item.purpose not in {"violation", "diagnostic"}:
            continue
        instance = (item.check_id, item.repetition)
        current = best.get(instance)
        if current is None or (-item.weight, not item.representative) < (
            -current.weight,
            not current.representative,
        ):
            best[instance] = item
    return best


def prioritize_evidence(selections: Sequence[EvidenceSelection]) -> list[EvidenceSelection]:
    """先覆盖各阶段的问题或诊断主图，再放其余主图、参照、对照和补图。"""
    representatives = set()
    covered_stages = set()
    primary_picks = _instance_primary_picks(selections)
    purposes = {
        (item.check_id, item.repetition, item.ref): item.purpose
        for item in selections
        if item.purpose != "reference"
    }
    ranked = []
    for selected in selections:
        identity = (selected.check_id, selected.repetition, selected.view)
        instance = (selected.check_id, selected.repetition)
        source_purpose = (
            purposes.get((*instance, selected.reference_for), "reference")
            if selected.purpose == "reference"
            else selected.purpose
        )
        if identity in representatives:
            priority = 4
        else:
            representatives.add(identity)
            if selected.purpose == "reference":
                priority = 2 if source_purpose in {"violation", "diagnostic"} else 3
            elif selected.purpose in {"violation", "diagnostic"}:
                if primary_picks.get(instance) is not selected:
                    priority = 2
                else:
                    stage = (
                        selected.segment,
                        selected.phase_label,
                        selected.repetition,
                        selected.purpose,
                    )
                    priority = 1 if stage in covered_stages else 0
                    covered_stages.add(stage)
            else:
                priority = 3
        purpose_rank = {"violation": 0, "diagnostic": 1}.get(source_purpose, 2)
        phase_rank = {"finish": 0, "motion": 1}.get(selected.phase, 0)
        ranked.append(((priority, purpose_rank, phase_rank), selected))
    return [selected for _, selected in sorted(ranked, key=lambda item: item[0])]


def _has_distinct_segment_label(selection: EvidenceSelection) -> bool:
    label = selection.segment_label.strip()
    if not label or selection.segment == "stance" or label == "实战式":
        return False
    if selection.phase in {"start", "end"} or selection.phase_label in {"开始实战式", "结束实战式"}:
        return False
    return label not in selection.phase_label


def evidence_caption(selection: EvidenceSelection, evidence: dict) -> str:
    """解释画面对应的原始阶段和用途，不把参照面描述成独立发现问题。"""
    view = VIEW_LABELS.get(selection.view, selection.view)
    purpose = {
        "violation": "问题依据",
        "diagnostic": "未能判定的取帧",
        "reference": "测量参照",
        "observation": "观测画面",
        "unknown": "历史画面",
    }.get(selection.purpose, "历史画面")
    phase = selection.phase_label
    if selection.repetition is not None:
        phase = f"第{selection.repetition}次 · {phase}"
    if _has_distinct_segment_label(selection):
        phase = f"{selection.segment_label.strip()} · {phase}"
    ts = finite_float(evidence.get("timeSeconds", 0.0), allow_str=True)
    caption = (
        f"{phase} · {view}{purpose} · "
        f"{0.0 if ts is None else ts:.3f}s · 第{evidence.get('frame', 0)}帧"
    )
    if not selection.metadata_recorded:
        caption += "（旧记录未保存测量部位，未加问题标记）"
    if selection.timing_source and selection.timing_source != "own_view":
        caption += "（阶段时间来自同步机位）"
    return caption
