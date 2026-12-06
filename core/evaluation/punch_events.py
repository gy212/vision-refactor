"""按机位可观测的直拳位移定位事件，区分回收、保持与向下放手。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.evaluation.body_sides import sides_for_stance
from core.evaluation.measures.motion import normalized_motion
from core.evaluation.motion_events import (
    PEAK_LEADING_SECONDS,
    EventPolicy,
    MotionEvent,
    excursion_events,
    is_nested_overlap_event,
    nearest_valid_index,
    point_to_segment_ratio,
    trim_event_before_peak,
)
from core.evaluation.rules.feedback_config import FeedbackConfig
from core.foundation.signal import contiguous_runs

REAR_REACH = 0.30
FRONT_REACH = 0.25
RETURN_REACH = 0.12
PUNCH_ONSET_MAX_SECONDS = 0.20
_SIDE_WRIST_OVERLAP_RATIO = 0.25
_SIDE_FOREARM_OVERLAP_RATIO = 0.16
_SIDE_SWAP_SEP_RATIO = 0.22
_SIDE_SWAP_COST_RATIO = 0.55
_SIDE_SWAP_MAX_SECONDS = 0.25


@dataclass(frozen=True)
class PunchObservation:
    """一路手臂的可观测位移、护位参照与独立观测事件。"""

    reach: np.ndarray
    baseline: float
    events: list[MotionEvent]
    reason: str = ""


@dataclass(frozen=True)
class ArmMotionReference:
    """手臂动作（直拳/摆拳）观测使用的动作点与起始参照条件。"""

    motion_landmarks: tuple[int, int]
    motion_frames: int
    direction_frames: int
    facing: float
    reason: str = ""


StraightReference = ArmMotionReference


def arm_motion_landmarks(role: str, stance: str) -> tuple[int, int]:
    """手臂动作位移的固定点与运动点（肩、腕），供直拳与摆拳共用。"""
    shoulder, _, wrist, *_ = sides_for_stance(role, stance)
    return shoulder, wrist


straight_motion_landmarks = arm_motion_landmarks


def baseline_facing(
    lm: np.ndarray,
    mask: np.ndarray,
    torso: np.ndarray,
    baseline: np.ndarray,
    cfg: FeedbackConfig,
) -> tuple[int, float, str]:
    """从起始护位有效鼻髋点计算侧面面朝方向（+1/-1），供直拳与摆拳共用。"""
    hip_mask = mask[baseline][:, [23, 24]]
    hip_count = hip_mask.sum(axis=1)
    valid = mask[baseline, 0] & (hip_count > 0) & (torso[baseline] > 1e-4)
    direction_frames = int(valid.sum())
    if direction_frames < cfg.min_valid:
        return direction_frames, 0.0, "起始护位的鼻点或髋点不足，无法确定出拳方向"
    hips = np.where(hip_mask, lm[baseline][:, [23, 24], 0], 0).sum(axis=1)
    hips /= np.maximum(hip_count, 1)
    facing = float(np.sign(np.median((lm[baseline, 0, 0] - hips)[valid])))
    reason = "" if facing else "起始护位无法确定出拳方向"
    return direction_frames, facing, reason


def arm_motion_reference(
    lm: np.ndarray,
    mask: np.ndarray,
    torso: np.ndarray,
    baseline: np.ndarray,
    role: str,
    stance: str,
    view: str,
    cfg: FeedbackConfig,
    *,
    action_label: str = "出拳",
) -> ArmMotionReference:
    """选源与识别共用必要输入契约：基线仅统计有效肩腕帧，侧面复用统一鼻髋朝向。"""
    points = arm_motion_landmarks(role, stance)
    visible = mask[baseline][:, points].all(axis=1) & (torso[baseline] > 1e-4)
    motion_frames = int(visible.sum())
    minimum = cfg.min_valid if view == "front" else 1
    if motion_frames < minimum:
        return ArmMotionReference(
            points, motion_frames, 0, 0.0, f"起始护位肩腕点不足，无法确定{action_label}位移"
        )
    if view == "front":
        return ArmMotionReference(points, motion_frames, 0, 0.0)
    direction_frames, facing, reason = baseline_facing(lm, mask, torso, baseline, cfg)
    return ArmMotionReference(points, motion_frames, direction_frames, facing, reason)


def straight_reference(
    lm: np.ndarray,
    mask: np.ndarray,
    torso: np.ndarray,
    baseline: np.ndarray,
    role: str,
    stance: str,
    view: str,
    cfg: FeedbackConfig,
) -> StraightReference:
    """选源与识别共用必要输入契约，侧面方向只从有效鼻髋参照计算。"""
    return arm_motion_reference(
        lm, mask, torso, baseline, role, stance, view, cfg, action_label="出拳"
    )


def observe_straight(
    lm: np.ndarray,
    mask: np.ndarray,
    times: np.ndarray,
    torso: np.ndarray,
    baseline: np.ndarray,
    stable: list[np.ndarray],
    role: str,
    stance: str,
    cfg,
    view: str = "side",
) -> PunchObservation:
    """按机位可观测投影定位直拳，单拳与组合共用同一规则。"""
    reference = straight_reference(lm, mask, torso, baseline, role, stance, view, cfg)
    if reference.reason:
        return PunchObservation(np.full(len(times), np.nan), float("nan"), [], reference.reason)
    if view == "front":
        relative = normalized_motion(lm, mask, torso, *reference.motion_landmarks)
        return observe_projected_punch(relative, times, baseline, stable, role, cfg)
    return observe_side_punch(
        lm,
        mask,
        times,
        torso,
        baseline,
        stable,
        role,
        stance,
        cfg,
        facing=reference.facing,
        front_rise=FRONT_REACH,
        rear_rise=REAR_REACH,
        fall=RETURN_REACH,
    )


def observe_projected_punch(
    relative: np.ndarray,
    times: np.ndarray,
    baseline: np.ndarray,
    stable: list[np.ndarray],
    role: str,
    cfg,
    *,
    rise: float | None = None,
    fall: float = RETURN_REACH,
    leading_peak_seconds: float | None = PEAK_LEADING_SECONDS,
) -> PunchObservation:
    """正面无法量向前距离，按肩腕投影离开护位识别；向下放手仍排除。"""
    visible = np.isfinite(relative[baseline]).all(axis=1)
    displacement = relative - np.median(relative[baseline][visible], axis=0)
    distance = np.linalg.norm(displacement, axis=1)
    default_rise = FRONT_REACH if role == "front" else REAR_REACH
    effective_rise = default_rise if rise is None else rise
    events = excursion_events(
        distance,
        times,
        baseline,
        cfg,
        rise=effective_rise,
        fall=fall,
        policy=EventPolicy(
            start_at_rest=True,
            max_gap_seconds=0.25,
            rearm_after_gap=True,
            max_onset_seconds=PUNCH_ONSET_MAX_SECONDS,
            leading_peak_seconds=leading_peak_seconds,
        ),
        forward=np.abs(displacement[:, 0]),
        downward=displacement[:, 1],
        base=0.0,
    )
    events = settled_returns(events, distance, times, stable, cfg, rise=effective_rise, fall=fall)
    return PunchObservation(distance, 0.0, events)


@dataclass(frozen=True)
class _SideArm:
    el: int
    wr: int
    rise: float
    fall: float
    downward: np.ndarray
    reach: np.ndarray
    initial: float
    ext: np.ndarray
    mid_aligned: np.ndarray | None


def _build_side_arm(
    lm: np.ndarray,
    mask: np.ndarray,
    torso: np.ndarray,
    baseline: np.ndarray,
    role: str,
    opp_role: str,
    stance: str,
    facing: float,
    rise: float,
    fall: float,
) -> _SideArm:
    sh, el, wr = sides_for_stance(role, stance)[:3]
    opp_sh = sides_for_stance(opp_role, stance)[0]
    relative = normalized_motion(lm, mask, torso, sh, wr)
    reach = relative[:, 0] * facing
    if np.isnan(reach[baseline]).all():
        return _SideArm(el, wr, rise, fall, relative[:, 1], reach, float("nan"), reach, None)
    initial = float(np.nanmedian(reach[baseline]))
    valid = mask[:, [sh, opp_sh, wr]].all(axis=1) & (torso > 1e-4)
    sh_mid_x = 0.5 * (lm[:, sh, 0] + lm[:, opp_sh, 0])
    mid = np.where(valid, (lm[:, wr, 0] - sh_mid_x) * facing / np.maximum(torso, 1e-4), np.nan)
    fin = mid[baseline][np.isfinite(mid[baseline])]
    mid_aligned = None if fin.size == 0 else mid - float(np.median(fin)) + initial
    return _SideArm(
        el, wr, rise, fall, relative[:, 1], reach, initial, reach - initial, mid_aligned
    )


def _swap_label_mask(
    lm: np.ndarray,
    times: np.ndarray,
    this: _SideArm,
    opp: _SideArm,
    wr_dist: np.ndarray,
    both_valid: np.ndarray,
) -> np.ndarray:
    """识别侧面左右手腕在短暂帧段内的标签纯互换，输出须屏蔽互换帧。"""
    swap_mask = np.zeros(len(times), dtype=bool)
    seen: set[tuple[int, int]] = set()
    for cond in (
        both_valid & (this.ext > this.fall),
        both_valid & (opp.ext > opp.fall),
        both_valid & (this.ext <= this.fall),
        both_valid & (opp.ext <= opp.fall),
    ):
        for run in contiguous_runs(np.flatnonzero(cond)):
            a, b = int(run[0]), int(run[-1])
            if (a, b) in seen or float(times[b]) - float(times[a]) > _SIDE_SWAP_MAX_SECONDS:
                continue
            seen.add((a, b))
            a_prev = nearest_valid_index(both_valid, a, -1, times)
            b_next = nearest_valid_index(both_valid, b, 1, times)
            if (
                a_prev is None
                or b_next is None
                or wr_dist[a_prev] < _SIDE_SWAP_SEP_RATIO
                or wr_dist[b_next] < _SIDE_SWAP_SEP_RATIO
            ):
                continue
            sub = np.arange(a, b + 1)[both_valid[a : b + 1]]
            w_pts, o_pts = lm[sub, this.wr, :2], lm[sub, opp.wr, :2]
            if all(
                bool(
                    (
                        np.linalg.norm(w_pts - lm[ref, opp.wr, :2], axis=1)
                        + np.linalg.norm(o_pts - lm[ref, this.wr, :2], axis=1)
                        < _SIDE_SWAP_COST_RATIO
                        * (
                            np.linalg.norm(w_pts - lm[ref, this.wr, :2], axis=1)
                            + np.linalg.norm(o_pts - lm[ref, opp.wr, :2], axis=1)
                        )
                    ).all()
                )
                for ref in (a_prev, b_next)
            ):
                swap_mask[a : b + 1] = True
    return swap_mask


def _arm_near_opposite(
    lm: np.ndarray,
    mask: np.ndarray,
    torso: np.ndarray,
    both_valid: np.ndarray,
    wr_dist: np.ndarray,
    this: _SideArm,
    opp: _SideArm,
) -> np.ndarray:
    seg_valid = mask[:, [this.wr, opp.el, opp.wr]].all(axis=1) & (torso > 1e-4)
    seg_valid &= np.isfinite(lm[:, [this.wr, opp.el, opp.wr], :2]).all(axis=(1, 2))
    forearm_dist = point_to_segment_ratio(
        lm[:, this.wr, :2], lm[:, opp.el, :2], lm[:, opp.wr, :2], torso, seg_valid
    )
    return both_valid & (
        (wr_dist <= _SIDE_WRIST_OVERLAP_RATIO)
        | ((forearm_dist <= _SIDE_FOREARM_OVERLAP_RATIO) & (opp.ext >= opp.rise))
    )


def _occlusion_drift_mask(
    times: np.ndarray,
    both_valid: np.ndarray,
    this: _SideArm,
    opp: _SideArm,
    near_opp: np.ndarray,
    swap_mask: np.ndarray,
) -> np.ndarray:
    """屏蔽遮挡臂短时漂移粘连到已伸出对侧臂上的虚高帧，不误伤正常主出拳臂。"""
    drift = swap_mask.copy()
    overlap = both_valid & (this.ext > this.fall) & (opp.ext > opp.fall) & near_opp
    for run in contiguous_runs(np.flatnonzero(overlap)):
        a, b = int(run[0]), int(run[-1])
        a_prev = nearest_valid_index(both_valid, a, -1, times)
        b_next = nearest_valid_index(both_valid, b, 1, times)
        if a_prev is None or opp.ext[a_prev] <= opp.fall:
            continue
        if b_next is None:
            if this.ext[a_prev] <= this.fall and opp.ext[a_prev] >= opp.rise:
                drift[a : b + 1] = True
            continue
        if (
            opp.ext[b_next] <= opp.fall
            or this.ext[a_prev] >= this.rise
            or this.ext[b_next] >= this.rise
        ):
            continue
        if (
            this.ext[a_prev] <= this.fall
            or this.ext[b_next] <= this.fall
            or opp.ext[a_prev] >= opp.rise
            or opp.ext[b_next] >= opp.rise
        ):
            drift[a : b + 1] = True
    return drift


def _mask_arm_signals(
    arm: _SideArm, drift_mask: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    if drift_mask is None:
        return arm.reach, arm.mid_aligned
    masked_reach = np.where(drift_mask, np.nan, arm.reach)
    masked_mid = None if arm.mid_aligned is None else np.where(drift_mask, np.nan, arm.mid_aligned)
    return masked_reach, masked_mid


def _side_arm_events(
    arm: _SideArm,
    drift_mask: np.ndarray | None,
    times: np.ndarray,
    baseline: np.ndarray,
    stable: list[np.ndarray],
    cfg,
    *,
    reach: np.ndarray | None = None,
    return_signal: np.ndarray | None = None,
) -> list[MotionEvent]:
    if reach is None:
        reach, mid_signal = _mask_arm_signals(arm, drift_mask)
    else:
        mid_signal = arm.mid_aligned if return_signal is None else return_signal
    rise, fall = arm.initial + arm.rise, arm.initial + arm.fall
    events = reach_events(
        reach,
        arm.downward,
        times,
        baseline,
        cfg,
        rise=rise,
        fall=fall,
        return_signal=mid_signal,
        drift_mask=drift_mask,
    )
    return settled_returns(events, reach, times, stable, cfg, rise=rise, fall=fall)


def observe_side_punch(
    lm: np.ndarray,
    mask: np.ndarray,
    times: np.ndarray,
    torso: np.ndarray,
    baseline: np.ndarray,
    stable: list[np.ndarray],
    role: str,
    stance: str,
    cfg,
    *,
    facing: float,
    front_rise: float,
    rear_rise: float,
    fall: float,
) -> PunchObservation:
    """侧视前后手拳法共用识别：含前沿定峰、双肩中点防转肩拖尾、遮挡互换屏蔽与跨手嵌套过滤。"""
    opp_role = "rear" if role == "front" else "front"
    rise = front_rise if role == "front" else rear_rise
    opp_rise = front_rise if opp_role == "front" else rear_rise
    this = _build_side_arm(lm, mask, torso, baseline, role, opp_role, stance, facing, rise, fall)
    if not np.isfinite(this.initial):
        return PunchObservation(this.reach, float("nan"), [])
    opp = _build_side_arm(lm, mask, torso, baseline, opp_role, role, stance, facing, opp_rise, fall)
    if not np.isfinite(opp.initial):
        return PunchObservation(
            this.reach, this.initial, _side_arm_events(this, None, times, baseline, stable, cfg)
        )
    both_valid = np.isfinite(this.ext) & np.isfinite(opp.ext) & (torso > 1e-4)
    wr_dist = np.full(len(lm), np.inf, dtype=float)
    if both_valid.any():
        wr_dist[both_valid] = (
            np.linalg.norm(lm[both_valid, this.wr, :2] - lm[both_valid, opp.wr, :2], axis=1)
            / torso[both_valid]
        )
    near_opp = _arm_near_opposite(lm, mask, torso, both_valid, wr_dist, this, opp)
    near_this = _arm_near_opposite(lm, mask, torso, both_valid, wr_dist, opp, this)
    swap_mask = _swap_label_mask(lm, times, this, opp, wr_dist, both_valid)
    this_drift = _occlusion_drift_mask(times, both_valid, this, opp, near_opp, swap_mask)
    opp_drift = _occlusion_drift_mask(times, both_valid, opp, this, near_this, swap_mask)
    masked_reach, masked_mid = _mask_arm_signals(this, this_drift)
    opp_reach, opp_mid = _mask_arm_signals(opp, opp_drift)
    this_events = _side_arm_events(
        this, this_drift, times, baseline, stable, cfg, reach=masked_reach, return_signal=masked_mid
    )
    opp_events = _side_arm_events(
        opp, opp_drift, times, baseline, stable, cfg, reach=opp_reach, return_signal=opp_mid
    )
    overlap_any = near_opp | near_this | this_drift
    filtered = [
        trim_event_before_peak(
            ev,
            opp_events,
            masked_reach,
            this.initial,
            masked_mid,
            times,
            cfg,
            rise=rise,
            fall=fall,
        )
        for ev in this_events
        if not is_nested_overlap_event(
            ev,
            opp_events,
            this.ext,
            opp.ext,
            rise=rise,
            fall=fall,
            near_opp=near_opp,
            overlap_any=overlap_any,
            drift=this_drift,
        )
    ]
    return PunchObservation(masked_reach, this.initial, filtered)


def preceding_punch(
    events: list[MotionEvent],
    floor: int,
    before: int,
    *,
    rear_peak: int | None = None,
) -> MotionEvent | None:
    """配对本次后手之前唯一闭合的前手事件；传入 rear_peak 时支持边收边出重叠。"""
    if rear_peak is None:
        candidates = [
            event
            for event in events
            if event.ending == "returned"
            and floor <= event.start <= event.peak < event.end <= before
        ]
    else:
        candidates = [
            event
            for event in events
            if event.ending == "returned"
            and floor <= event.start <= before
            and event.peak < rear_peak
        ]
    return candidates[0] if len(candidates) == 1 else None


def reach_events(
    reach: np.ndarray,
    downward: np.ndarray,
    times: np.ndarray,
    baseline: np.ndarray,
    cfg,
    *,
    rise: float,
    fall: float,
    return_signal: np.ndarray | None = None,
    drift_mask: np.ndarray | None = None,
) -> list[MotionEvent]:
    """完整往返沿用原边界；未回落但持续停住的事件保留为 held。

    向下位移大于向前位移的放手不作为直拳事件；此处不检查肘角、
    拳肩是否齐平或收回位置是否正确，质量交给各自的规则判断。
    """
    base_valid = np.isfinite(reach[baseline])
    initial = float(np.nanmedian(reach[baseline])) if base_valid.any() else 0.0
    down_valid = np.isfinite(downward[baseline])
    down_initial = float(np.nanmedian(downward[baseline])) if down_valid.any() else 0.0
    forward = reach - initial
    descent = downward - down_initial
    return excursion_events(
        reach,
        times,
        baseline,
        cfg,
        rise=rise,
        fall=fall,
        policy=EventPolicy(
            start_at_rest=True,
            max_gap_seconds=0.25,
            rearm_after_gap=True,
            max_onset_seconds=PUNCH_ONSET_MAX_SECONDS,
            leading_peak_seconds=PEAK_LEADING_SECONDS,
        ),
        forward=forward,
        downward=descent,
        return_signal=return_signal,
        base=initial,
        drift_mask=drift_mask,
    )


def settled_returns(
    events: list[MotionEvent],
    reach: np.ndarray,
    times: np.ndarray,
    stable: list[np.ndarray],
    cfg,
    *,
    rise: float,
    fall: float | None = None,
) -> list[MotionEvent]:
    """已充分回撤并停稳时提前结束事件，避免半收回微顿误判结束或等待退场才越过旧基线。"""
    settle_cap = 0.5 * (rise + fall) if fall is not None else rise
    result = []
    for event in events:
        end = event.end
        if event.ending == "returned":
            for window in stable:
                if window[0] <= event.peak or window[-1] >= event.end:
                    continue
                candidate = int(window[0])
                observed = np.isfinite(reach[event.start : candidate + 1])
                if (
                    observed.sum() < cfg.min_valid
                    or times[candidate] - times[event.start] < cfg.min_motion_seconds
                    or (reach[window[-1] + 1 : event.end + 1] > rise).any()
                ):
                    continue
                values = reach[window]
                below_cap = (
                    (values <= settle_cap).all() if fall is not None else (values < rise).all()
                )
                settled_drift = float(values[0] - values[-1]) <= cfg.return_distance / 2
                if (
                    np.isfinite(values).all()
                    and below_cap
                    and settled_drift
                    and reach[event.peak] - values.max() > cfg.return_distance
                ):
                    end = candidate
                    break
        result.append(MotionEvent(event.start, event.peak, end, event.ending))
    return result
