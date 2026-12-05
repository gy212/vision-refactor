"""引用已观测的前后拳事件组成上步直拳/摆拳组合的逐次切分、衔接与步法窗口。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from core.evaluation.action_catalog import SEGMENT_LABELS, motion_segments
from core.evaluation.action_events import ActionEvent
from core.evaluation.body_sides import sides_for_stance
from core.evaluation.event_phases import (
    combo_transition_windows,
    combo_unpaired_event_ids,
    filter_combo_events,
    final_stance_window,
    observed_phase_windows,
)
from core.evaluation.hook_events import observe_hook
from core.evaluation.measures.feet import foot_forward_progression
from core.evaluation.motion_events import MotionEvent
from core.evaluation.motion_input import MotionInput, prepare_motion_input
from core.evaluation.phase_instances import phase_instance
from core.evaluation.punch_events import baseline_facing, observe_straight, preceding_punch
from core.evaluation.stance_windows import select_settled_window

EXPECTED_REPETITIONS = 2  # 考试每个动作做 2 次（#32 汇总一）
STEP_PRE_LEAD_SECONDS = 0.35
STEP_POST_TAIL_SECONDS = 0.50
_STEP_CONTEXT_S = 1.5
_STEP_ONSET_MIN_DISP = 0.15
_STEP_ONSET_CLIMB_MAX = 0.05
_STEP_ONSET_PLATEAU_S = 0.10
_STEP_ONSET_PLATEAU_DELTA = 0.025
_STEP_ONSET_PLATEAU_PTP = 0.04


def _pre_step_plateau_onset(
    rx: np.ndarray,
    fin: np.ndarray,
    local_times: np.ndarray,
    peak_pos: int,
    peak_val: float,
    lo: int,
) -> int | None:
    """在首次出拳前推进序列中逆扫首个落回上步前水平的平台，返回其后首个离台帧下标。"""
    for pos in range(peak_pos, -1, -1):
        cur_idx = int(fin[pos])
        if peak_val - float(rx[cur_idx]) < _STEP_ONSET_MIN_DISP:
            continue
        if pos < 2:
            break
        prev_pos = pos - 2
        while (
            prev_pos > 0
            and float(local_times[cur_idx] - local_times[int(fin[prev_pos])])
            < _STEP_ONSET_PLATEAU_S - 1e-9
        ):
            prev_pos -= 1
        seg = rx[fin[prev_pos : pos + 1]]
        if (
            float(rx[cur_idx] - rx[int(fin[prev_pos])]) <= _STEP_ONSET_PLATEAU_DELTA
            and float(np.max(seg) - np.min(seg)) <= _STEP_ONSET_PLATEAU_PTP
        ):
            if pos + 1 < fin.size:
                return lo + int(fin[pos + 1])
            break
    return None


def _filter_pre_step_stable(
    pre_stable: Sequence[np.ndarray],
    rx: np.ndarray,
    lo: int,
    hi: int,
    peak_val: float,
) -> list[np.ndarray]:
    """按重叠聚成连续稳态段并追踪最低基线，剔除迈脚后的预摆/停顿稳态窗。"""
    filtered: list[np.ndarray] = []
    cur_end: int | None = None
    grp_base: float | None = None
    for ix in pre_stable:
        if cur_end is None or int(ix[0]) > cur_end:
            cur_end = int(ix[-1])
            grp_base = None
        else:
            cur_end = max(cur_end, int(ix[-1]))
        sub = ix[(ix >= lo) & (ix < hi)] - lo
        if sub.size == 0:
            continue
        vals = rx[sub]
        fin_vals = vals[np.isfinite(vals)]
        if not fin_vals.size:
            continue
        med_val = float(np.median(fin_vals))
        grp_base = med_val if grp_base is None else min(grp_base, med_val)
        if (
            peak_val - med_val >= _STEP_ONSET_MIN_DISP
            and med_val <= grp_base + _STEP_ONSET_CLIMB_MAX
        ):
            filtered.append(ix)
    return filtered


def _ankle_step_onset(
    lm: np.ndarray,
    mask: np.ndarray,
    times: np.ndarray,
    pre_stable: Sequence[np.ndarray],
    ankle: int,
    facing: float | None,
    lo: int,
    hi: int,
    first_start_idx: int,
    first_stable_end: int,
) -> float | None:
    prog = foot_forward_progression(lm[lo:hi], mask[lo:hi], times[lo:hi], ankle, facing)
    if not prog.ok or prog.displacement < _STEP_ONSET_MIN_DISP:
        return None
    rx = prog.smoothed_x
    fin = np.flatnonzero(np.isfinite(rx))
    if fin.size < 2:
        return None
    peak_pos = int(np.searchsorted(fin, prog.peak_idx))
    if peak_pos >= fin.size or int(fin[peak_pos]) != prog.peak_idx:
        peak_pos = int(np.argmax(rx[fin]))
    peak_val = float(rx[fin[peak_pos]])
    plateau_onset = _pre_step_plateau_onset(rx, fin, prog.times, peak_pos, peak_val, lo)
    pre_step_stable = _filter_pre_step_stable(pre_stable, rx, lo, hi, peak_val)
    if (
        plateau_onset is not None
        and plateau_onset > first_stable_end
        and not any(int(ix[0]) >= plateau_onset for ix in pre_step_stable)
    ):
        return float(times[plateau_onset])
    if pre_step_stable:
        last_win = max(pre_step_stable, key=lambda ix: int(ix[-1]))
        stable_onset = min(first_start_idx, int(last_win[-1]) + 1)
        if (
            plateau_onset is not None
            and int(last_win[0]) < plateau_onset <= stable_onset
            and plateau_onset > first_stable_end
        ):
            return float(times[plateau_onset])
        return float(times[stable_onset]) if stable_onset > first_stable_end else None
    fallback_idx = lo + int(fin[0])
    return float(times[fallback_idx]) if fallback_idx > first_stable_end else None


def _detect_step_onset_time(
    series: dict,
    stance: str,
    times: np.ndarray,
    torso: np.ndarray,
    baseline: np.ndarray,
    stable: Sequence[np.ndarray],
    cfg,
    first_start_idx: int,
) -> float | None:
    """在首次出拳前回看区间检测迈脚上步起动时刻，防止 stance:start 滑入迈脚后的停顿期。"""
    pre_stable = sorted(
        (ix for ix in stable if len(ix) > 0 and int(ix[-1]) < first_start_idx),
        key=lambda ix: (int(ix[0]), int(ix[-1])),
    )
    if not pre_stable:
        return None
    first_stable_start, first_stable_end = int(pre_stable[0][0]), int(pre_stable[0][-1])
    context_lo = int(
        np.searchsorted(times, float(times[first_start_idx]) - _STEP_CONTEXT_S, side="left")
    )
    lo, hi = max(first_stable_start, context_lo), first_start_idx + 1
    if hi - lo < 5:
        return None
    lm = np.asarray(series["landmarks"], dtype=float)
    mask = np.asarray(series["valid_mask"], dtype=bool)
    _, facing, _ = baseline_facing(lm, mask, torso, baseline, cfg)
    step_facing = facing if facing else None
    onsets = [
        onset
        for role in ("front", "rear")
        if (
            onset := _ankle_step_onset(
                lm,
                mask,
                times,
                pre_stable,
                sides_for_stance(role, stance)[5],
                step_facing,
                lo,
                hi,
                first_start_idx,
                first_stable_end,
            )
        )
        is not None
    ]
    return min(onsets) if onsets else None


def _combination_records(
    punches: list[MotionEvent],
    front_events: list[MotionEvent],
    baseline: np.ndarray,
    times: np.ndarray,
    event_records: list[dict],
    front_seg: str,
    rear_seg: str,
) -> list[dict]:
    """后手为组合计次锚，仅引用实际事件；缺前手不推造阶段或评分起点。"""
    records = []
    identities = {
        (record["segment"], record["start"]): record["eventId"] for record in event_records
    }
    previous_end = int(baseline[-1])
    for index, punch in enumerate(punches, 1):
        paired = preceding_punch(front_events, previous_end + 1, punch.start, rear_peak=punch.peak)
        front_id = None if paired is None else identities[(front_seg, float(times[paired.start]))]
        records.append(
            {
                "index": index,
                "start": float(times[paired.start if paired is not None else punch.start]),
                "frontPeak": None if paired is None else float(times[paired.peak]),
                "rearPeak": float(times[punch.peak]),
                "end": float(times[punch.end]),
                "ending": punch.ending,
                "frontEventId": front_id,
                "rearEventId": identities[(rear_seg, float(times[punch.start]))],
                "missingSegments": [front_seg] if paired is None else [],
            }
        )
        previous_end = punch.end
    return records


def step_footwork_windows(
    repetitions: list[dict],
    times: np.ndarray,
    diagnostics: dict,
    *,
    start_bound: int | None = None,
    end_bound: int | None = None,
    first_step_start: float | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """为每次上步组合生成共享步法窗口，相邻两次按中点截断并保证帧区间严格不相交。"""
    if not repetitions or len(times) == 0:
        return {}
    last_idx = len(times) - 1
    spans: list[tuple[int, int]] = []
    for rep_i, rep in enumerate(repetitions):
        start_t = max(float(times[0]), float(rep["start"]) - STEP_PRE_LEAD_SECONDS)
        if rep_i == 0 and first_step_start is not None:
            start_t = min(start_t, float(first_step_start))
        end_t = min(
            float(times[-1]),
            max(float(rep["end"]), float(rep["rearPeak"]) + STEP_POST_TAIL_SECONDS),
        )
        lo = min(last_idx, max(0, int(np.searchsorted(times, start_t, side="left"))))
        hi = min(last_idx, max(lo, int(np.searchsorted(times, end_t, side="right")) - 1))
        if start_bound is not None:
            lo = max(lo, int(start_bound))
        if end_bound is not None:
            hi = min(hi, int(end_bound))
        spans.append((lo, hi))
    for idx in range(1, len(spans)):
        prev_lo, prev_hi = spans[idx - 1]
        cur_lo, cur_hi = spans[idx]
        mid_t = 0.5 * (float(repetitions[idx - 1]["end"]) + float(repetitions[idx]["start"]))
        # 中点帧只归后一次（-1e-9 消浮点误差），严格保证相邻两次步法帧区间互不相交。
        boundary = int(np.searchsorted(times, mid_t - 1e-9, side="left"))
        if prev_lo < cur_hi:
            boundary = min(max(boundary, prev_lo + 1), cur_hi)
        spans[idx - 1] = (prev_lo, min(prev_hi, boundary - 1))
        spans[idx] = (max(cur_lo, boundary), cur_hi)
    parts: list[np.ndarray] = []
    instances = diagnostics["phaseInstances"]
    for rep, (lo, hi) in zip(repetitions, spans):
        if hi < lo:
            continue
        indices = np.arange(lo, hi + 1)
        parts.append(indices)
        instances.append(
            phase_instance("step_footwork", "motion", int(rep["index"]), indices, times)
        )
    if not parts:
        return {}
    return {("step_footwork", "motion"): np.unique(np.concatenate(parts))}


def _apply_combo_stance_bounds(
    series: dict,
    stance: str,
    times: np.ndarray,
    torso: np.ndarray,
    baseline: np.ndarray,
    stable: Sequence[np.ndarray],
    cfg,
    observed: list[ActionEvent],
    windows: dict,
    diagnostics: dict,
) -> tuple[int | None, int | None, float | None]:
    """按实际起止动作与迈脚起动时刻收缩起止实战式，返回步法窗允许的上下界。"""
    if not observed:
        return None, None, None
    first_start = min(ev.motion.start for ev in observed)
    first_start_t = float(times[first_start])
    step_onset_t = _detect_step_onset_time(
        series, stance, times, torso, baseline, stable, cfg, first_start
    )
    start_ceiling_t = (
        min(first_start_t, step_onset_t) if step_onset_t is not None else first_start_t
    )
    ceiling = int(np.searchsorted(times, start_ceiling_t))
    start_win = select_settled_window([ix for ix in stable if int(ix[-1]) < ceiling])
    windows[("stance", "start")] = start_win if start_win is not None else baseline
    start_bound = int(windows[("stance", "start")][-1]) + 1
    if step_onset_t is not None:
        diagnostics["stanceStartBefore"] = float(start_ceiling_t)
    after = final_stance_window(observed, stable)
    end_bound: int | None = None
    if after is not None:
        windows[("stance", "end")] = after
        end_bound = int(after[0]) - 1
    else:
        windows.pop(("stance", "end"), None)
    return start_bound, end_bound, step_onset_t


def _set_combo_reason(
    diagnostics: dict,
    rear_reason: str,
    punches: list[MotionEvent],
    front_events: list[MotionEvent],
    front_seg: str,
    rear_seg: str,
) -> None:
    """生成上步组合检测状态摘要，保留缺失成员与未收回提示。"""
    count = len(punches)
    front_label = SEGMENT_LABELS.get(front_seg, "前手拳")
    rear_label = SEGMENT_LABELS.get(rear_seg, "后手拳")
    if not punches:
        diagnostics["reason"] = rear_reason or f"未检测到{rear_label}"
        if front_events:
            diagnostics["reason"] += "；已观察到的前手仍独立检查"
    else:
        diagnostics["reason"] = (
            "已检测到完整动作"
            if count == EXPECTED_REPETITIONS
            else f"检测到 {count} 次动作（应为 {EXPECTED_REPETITIONS} 次），按检测到的次数判定"
        )
    if any(record["missingSegments"] for record in diagnostics["repetitions"]):
        diagnostics["reason"] += f"；组合缺少可配对的{front_label}，已观察到的动作段仍独立检查"
    if diagnostics["incompleteRecovery"]:
        diagnostics["reason"] += "；存在打出后保持、未观察到收回的动作"


def step_combo_windows(
    series: dict,
    stance: str,
    cfg,
    diagnostics: dict,
    prepared: MotionInput | None = None,
    *,
    action: str = "step_straight_combo",
) -> dict:
    """组合事件先配对并剔除重叠伪影，再产生检查阶段、衔接窗口与共享步法窗口。"""
    diagnostics.update(
        reason="没有找到持续稳定的起始护位",
        events=[],
        eventDetails=[],
        phaseInstances=[],
        comboPairs=[],
        repetitions=[],
        unpairedEventIds=[],
        discardedOverlapEventIds=[],
        expectedRepetitions=EXPECTED_REPETITIONS,
    )
    lm, mask = series["landmarks"], series["valid_mask"]
    prepared = prepared or prepare_motion_input(series, cfg)
    times, torso, stable = prepared.times, prepared.torso, prepared.stable
    if not stable:
        return {}
    baseline = stable[0]
    settled = select_settled_window(stable)
    assert settled is not None
    windows = {("stance", "start"): settled, ("stance", "end"): settled}
    front_seg, rear_seg = motion_segments(action)
    observer = observe_hook if front_seg.endswith("_hook") else observe_straight
    rear = observer(lm, mask, times, torso, baseline, stable, "rear", stance, cfg)
    front = observer(lm, mask, times, torso, baseline, stable, "front", stance, cfg)
    punches = [event for event in rear.events if event.start > baseline[-1]]
    front_events = [event for event in front.events if event.start > baseline[-1]]
    raw_observed = [ActionEvent(rear_seg, event) for event in punches]
    raw_observed += [ActionEvent(front_seg, event) for event in front_events]
    observed = filter_combo_events(raw_observed, baseline, times, front_seg, rear_seg, diagnostics)
    front_events = [
        ev.motion
        for ev in sorted(observed, key=lambda item: item.motion.peak)
        if ev.segment == front_seg
    ]
    start_bound, end_bound, step_onset_t = _apply_combo_stance_bounds(
        series, stance, times, torso, baseline, stable, cfg, observed, windows, diagnostics
    )
    windows.update(observed_phase_windows(observed, times, stable, cfg, diagnostics))
    windows.update(
        combo_transition_windows(observed, baseline, times, front_seg, rear_seg, cfg, diagnostics)
    )
    diagnostics["repetitions"] = _combination_records(
        punches, front_events, baseline, times, diagnostics["eventDetails"], front_seg, rear_seg
    )
    windows.update(
        step_footwork_windows(
            diagnostics["repetitions"],
            times,
            diagnostics,
            start_bound=start_bound,
            end_bound=end_bound,
            first_step_start=step_onset_t,
        )
    )
    diagnostics["unpairedEventIds"] = combo_unpaired_event_ids(
        diagnostics, rear_seg, references=diagnostics["repetitions"]
    )
    _set_combo_reason(diagnostics, rear.reason, punches, front_events, front_seg, rear_seg)
    return windows
