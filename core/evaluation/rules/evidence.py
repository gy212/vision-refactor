"""从规则结果构建各入口共用的证据记录与同步测量参照。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np

from core.evaluation.phase_alignment import TIME_BOUNDARY_TOLERANCE_SECONDS
from core.evaluation.rules.spec import (
    RULE_STATE_UNABLE,
    RULE_STATE_VIOLATION,
    RuleEvidence,
    RuleOutcome,
)


@dataclass(frozen=True)
class EvidenceBundle:
    """检查含义与原画面分开保存，同一帧可支撑不同检查或动作次数。"""

    details: tuple[dict, ...]
    frames: dict[str, dict]


def _frame(view: str, series: Mapping, index: int) -> dict:
    frame = int(series["frames"][index])
    return {
        "id": f"{view}:{frame}",
        "view": view,
        "frame": frame,
        "timeSeconds": float(series["times"][index]),
        "landmarks": np.round(series["landmarks"][index], 5).tolist(),
        "validMask": series["valid_mask"][index].tolist(),
    }


def _detail(
    check: dict,
    outcome: RuleOutcome,
    instance: RuleEvidence,
    frame: dict,
    weight: float,
    timing_source: str,
) -> dict:
    spec = outcome.spec
    view = frame["view"]
    detail = {
        "ref": frame["id"],
        "frame": frame["frame"],
        "timeSeconds": frame["timeSeconds"],
        "checkId": check["id"],
        "segment": check["segment"],
        "phase": check["phase"],
        "phaseLabel": check.get("phaseLabel", check["phase"]),
        "role": check.get("role", ""),
        "view": view,
        "highlightJoints": list(spec.evidence_joints_by_view.get(view, spec.highlight_joints)),
        "purpose": "diagnostic" if outcome.state == RULE_STATE_UNABLE else instance.purpose,
        "repetition": instance.repetition,
        "weight": weight,
        "strategy": spec.strategy,
        "requiredViews": list(spec.required_views),
        "timingSource": timing_source,
    }
    if instance.representative:
        detail["representative"] = True
    return detail


def _nearest_frame_index(raw_times, target_time: float, *, tolerance_factor: float) -> int | None:
    """在有效时间戳中按允许采样间隔倍数就近查找对应帧下标，防止微帧率差或浮点误差丢帧。"""
    if not math.isfinite(target_time):
        return None
    times = np.asarray(raw_times, dtype=float)
    finite_times = times[np.isfinite(times)]
    if not len(finite_times):
        return None
    steps = np.diff(times)
    valid_steps = steps[np.isfinite(steps) & (steps > 0)]
    interval = float(np.median(valid_steps)) if len(valid_steps) else 0.0
    if (
        target_time < float(finite_times.min()) - 0.5 * interval - TIME_BOUNDARY_TOLERANCE_SECONDS
        or target_time
        > float(finite_times.max()) + 0.5 * interval + TIME_BOUNDARY_TOLERANCE_SECONDS
    ):
        return None
    diffs = np.abs(times - target_time)
    index = int(np.nanargmin(diffs))
    max_diff = tolerance_factor * interval + TIME_BOUNDARY_TOLERANCE_SECONDS
    if not (diffs[index] <= max_diff):
        return None
    return index


def _paired_references(
    detail: dict, outcome: RuleOutcome, views: Mapping[str, dict], diagnostics: Mapping[str, dict]
) -> list[tuple[dict, dict]]:
    """按公式使用的同采集时刻补充参照；允许亚帧微帧率差就近匹配，无对应画面或所需点时不补造。"""
    result = []
    spec = outcome.spec
    target_time = float(detail["timeSeconds"])
    for view in spec.required_views:
        if view == detail["view"] or view not in views:
            continue
        series = views[view]
        index = _nearest_frame_index(series["times"], target_time, tolerance_factor=0.45)
        if index is None:
            continue
        joints = spec.evidence_joints_by_view.get(view, spec.highlight_joints)
        if not series["valid_mask"][index, list(joints)].all():
            continue
        frame = _frame(view, series, index)
        reference = {
            **detail,
            "ref": frame["id"],
            "frame": frame["frame"],
            "timeSeconds": frame["timeSeconds"],
            "view": view,
            "purpose": "reference",
            "referenceFor": detail["ref"],
            "highlightJoints": list(joints),
            "timingSource": diagnostics.get(view, {}).get("timingSource", "own_view"),
        }
        reference.pop("representative", None)
        result.append((reference, frame))
    return result


def _companion_observations(
    detail: dict,
    outcome: RuleOutcome,
    views: Mapping[str, dict],
    diagnostics: Mapping[str, dict],
    *,
    excluded_views: set[str],
) -> list[tuple[dict, dict]]:
    """双摄场景下为非 any 规则补充同采集时刻的另一视角观测画面（已有测量参照的视角跳过），不影响主判定。"""
    if outcome.spec.view == "any":
        return []
    target_time = float(detail["timeSeconds"])
    if not math.isfinite(target_time):
        return []
    result = []
    for view in ("front", "side"):
        if view in excluded_views or view not in views:
            continue
        series = views[view]
        index = _nearest_frame_index(series["times"], target_time, tolerance_factor=1.0)
        if index is None:
            continue
        if not bool(series["valid_mask"][index].any()):
            continue
        frame = _frame(view, series, index)
        observation = {
            **detail,
            "ref": frame["id"],
            "frame": frame["frame"],
            "timeSeconds": frame["timeSeconds"],
            "view": view,
            "purpose": "observation",
            "referenceFor": detail["ref"],
            "highlightJoints": [],
            "weight": 0.0,
            "timingSource": diagnostics.get(view, {}).get("timingSource", "own_view"),
        }
        observation.pop("representative", None)
        result.append((observation, frame))
    return result


def build_rule_evidence(
    check: dict,
    view: str,
    outcome: RuleOutcome,
    views: Mapping[str, dict],
    diagnostics: Mapping[str, dict],
    *,
    weight: float = 1.0,
) -> EvidenceBundle:
    """练习、考试及批量共用的完整证据，来源只取本次判定与原始序列。"""
    instances = outcome.evidence_instances
    if not instances:
        purpose = "violation" if outcome.state == RULE_STATE_VIOLATION else "observation"
        instances = tuple(RuleEvidence(i, purpose=purpose) for i in outcome.evidence_frames)
    details, frames = [], {}
    for instance in instances:
        frame = _frame(view, views[view], instance.frame)
        detail = _detail(
            check,
            outcome,
            instance,
            frame,
            weight,
            diagnostics.get(view, {}).get("timingSource", "own_view"),
        )
        details.append(detail)
        frames[frame["id"]] = frame
        paired = _paired_references(detail, outcome, views, diagnostics)
        for reference, paired_frame in paired:
            details.append(reference)
            frames[paired_frame["id"]] = paired_frame
        excluded_views = {detail["view"], *(reference["view"] for reference, _ in paired)}
        for observation, companion_frame in _companion_observations(
            detail,
            outcome,
            views,
            diagnostics,
            excluded_views=excluded_views,
        ):
            details.append(observation)
            frames[companion_frame["id"]] = companion_frame
    return EvidenceBundle(tuple(details), frames)
