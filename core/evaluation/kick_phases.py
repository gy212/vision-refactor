# -*- coding: utf-8 -*-
"""侧视角低鞭腿组合动作相位窗口切分。"""

from __future__ import annotations

import numpy as np

from core.evaluation.action_catalog import (
    SEGMENT_LABELS,
    action_definition,
    action_segments,
)
from core.evaluation.body_sides import sides_for_stance
from core.evaluation.kick_events import segment_kick_events
from core.evaluation.measures.feet import foot_forward_progression
from core.evaluation.motion_input import MotionInput, prepare_motion_input
from core.evaluation.phase_instances import PhaseInstance, phase_instance
from core.evaluation.stance_windows import select_settled_window

_EXPECTED_REPETITIONS = 2
_PAD_CONTEXT_S = 1.5
_PAD_POST_SETTLE_S = 0.15
_PAD_ONSET_MIN_DISP = 0.15
_PAD_ONSET_CLIMB_MAX = 0.05
_PAD_ONSET_PLATEAU_S = 0.10
_PAD_ONSET_PLATEAU_DELTA = 0.025
_PAD_ONSET_PLATEAU_PTP = 0.04
_FINISH_PAD_S = 0.06
_RETRACT_TAIL_TRIM_S = 0.03


def _span_indices(
    times: np.ndarray,
    t_lo: float,
    t_hi: float,
    bound_lo: int,
    bound_hi: int,
    min_frames: int,
) -> np.ndarray:
    """将时间窗映射为帧索引，并在事件允许边界内对称扩足至 min_frames。"""
    if bound_hi < bound_lo or len(times) == 0:
        return np.array([], dtype=int)
    lo = max(bound_lo, int(np.searchsorted(times, t_lo, side="left")))
    hi = min(bound_hi, int(np.searchsorted(times, t_hi, side="right")) - 1)
    if hi < lo:
        mid = int(np.searchsorted(times, 0.5 * (t_lo + t_hi)))
        lo = hi = max(bound_lo, min(bound_hi, mid))
    while (hi - lo + 1) < min_frames and (lo > bound_lo or hi < bound_hi):
        if lo > bound_lo:
            lo -= 1
        if (hi - lo + 1) < min_frames and hi < bound_hi:
            hi += 1
    return np.arange(lo, hi + 1, dtype=int)


def _pre_pad_plateau_onset(
    rx: np.ndarray,
    fin: np.ndarray,
    local_times: np.ndarray,
    peak_pos: int,
    peak_val: float,
    lo: int,
) -> int | None:
    """在有效前推序列中自峰值逆扫首个落回垫步前水平的平台，返回其后首个离台帧下标。"""
    for pos in range(peak_pos, -1, -1):
        cur_idx = int(fin[pos])
        if peak_val - float(rx[cur_idx]) < _PAD_ONSET_MIN_DISP:
            continue
        if pos < 2:
            break
        prev_pos = pos - 2
        while (
            prev_pos > 0
            and float(local_times[cur_idx] - local_times[int(fin[prev_pos])])
            < _PAD_ONSET_PLATEAU_S - 1e-9
        ):
            prev_pos -= 1
        seg = rx[fin[prev_pos : pos + 1]]
        if (
            float(rx[cur_idx] - rx[int(fin[prev_pos])]) <= _PAD_ONSET_PLATEAU_DELTA
            and float(np.max(seg) - np.min(seg)) <= _PAD_ONSET_PLATEAU_PTP
        ):
            if pos + 1 < fin.size:
                return lo + int(fin[pos + 1])
            break
    return None


def _filter_pre_pad_stable(
    pre_stable: list[np.ndarray],
    rx: np.ndarray,
    lo: int,
    hi: int,
    peak_val: float,
) -> list[np.ndarray]:
    """按时间重叠将垫步前稳定窗聚为连续段，追踪各段最低基线以过滤相对基线明显前移的攀升窗。"""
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
        if peak_val - med_val >= _PAD_ONSET_MIN_DISP and med_val <= grp_base + _PAD_ONSET_CLIMB_MAX:
            filtered.append(ix)
    return filtered


def _detect_pad_onset_time(
    series: dict,
    stance: str,
    times: np.ndarray,
    motion_in: MotionInput,
    first_start_idx: int,
) -> float | None:
    """在首次起脚前回看区间内复用公共前推序列定位实质垫步起动时刻，排除进框走动并避开垫步后停顿。"""
    first_start_t = float(times[first_start_idx])
    pre_stable = sorted(
        (ix for ix in motion_in.stable if len(ix) > 0 and float(times[ix[-1]]) < first_start_t),
        key=lambda ix: (int(ix[0]), int(ix[-1])),
    )
    if not pre_stable:
        return None
    first_stable_start = int(pre_stable[0][0])
    first_stable_end = int(pre_stable[0][-1])
    context_lo = int(np.searchsorted(times, first_start_t - _PAD_CONTEXT_S, side="left"))
    lo = max(first_stable_start, context_lo)
    hi = first_start_idx + 1
    if hi - lo < 5:
        return None
    lm = np.asarray(series["landmarks"], dtype=float)
    mask = np.asarray(series["valid_mask"], dtype=bool)
    rear_ankle = sides_for_stance("rear", stance)[5]
    prog = foot_forward_progression(lm[lo:hi], mask[lo:hi], times[lo:hi], rear_ankle, facing=None)
    if not prog.ok or prog.displacement < _PAD_ONSET_MIN_DISP:
        return None
    rx = prog.smoothed_x
    fin = np.flatnonzero(np.isfinite(rx))
    if fin.size < 2:
        return None
    peak_pos = int(np.searchsorted(fin, prog.peak_idx))
    if peak_pos >= fin.size or int(fin[peak_pos]) != prog.peak_idx:
        peak_pos = int(np.argmax(rx[fin]))
    peak_val = float(rx[fin[peak_pos]])
    plateau_onset = _pre_pad_plateau_onset(rx, fin, prog.times, peak_pos, peak_val, lo)
    pre_pad_stable = _filter_pre_pad_stable(pre_stable, rx, lo, hi, peak_val)
    if (
        plateau_onset is not None
        and plateau_onset > first_stable_end
        and not any(int(ix[0]) >= plateau_onset for ix in pre_pad_stable)
    ):
        return float(times[plateau_onset])
    if pre_pad_stable:
        last_win = max(pre_pad_stable, key=lambda ix: int(ix[-1]))
        stable_onset = min(first_start_idx, int(last_win[-1]) + 1)
        if (
            plateau_onset is not None
            and int(last_win[0]) < plateau_onset <= stable_onset
            and plateau_onset > first_stable_end
        ):
            return float(times[plateau_onset])
        return float(times[stable_onset])
    fallback_idx = lo + int(fin[0])
    if fallback_idx > first_stable_end:
        return float(times[fallback_idx])
    return None


def _select_start_stance(
    times: np.ndarray,
    motion_in: MotionInput,
    first_start_t: float,
) -> np.ndarray | None:
    """选取起腿前收敛后的最终完整稳定护位窗口，不截断滑窗、不拿垂手帧充数。"""
    candidates = [
        idx for idx in motion_in.stable if len(idx) > 0 and float(times[idx[-1]]) < first_start_t
    ]
    return select_settled_window(candidates)


def _select_end_stance(
    times: np.ndarray,
    motion_in: MotionInput,
    last_event: dict,
) -> np.ndarray | None:
    """仅在末次踢腿闭合落地后选取收敛后的完整稳定护位窗口。"""
    if not last_event.get("closed"):
        return None
    last_end_t = float(last_event["t_end"])
    candidates = [
        idx for idx in motion_in.stable if len(idx) > 0 and float(times[idx[0]]) >= last_end_t
    ]
    return select_settled_window(candidates)


def _kick_segment_name(action: str) -> str:
    segments = action_segments(action)
    if "front_low_kick" in segments:
        return "front_low_kick"
    if "rear_low_kick" in segments:
        return "rear_low_kick"
    raise ValueError(f"动作 {action!r} 不包含低鞭腿段")


def _append_rep_phases(
    parts: dict[tuple[str, str], list[np.ndarray]],
    instances: list[PhaseInstance],
    times: np.ndarray,
    events: list[dict],
    rep_idx: int,
    kick_seg: str,
    has_pad: bool,
    min_frames: int,
    start_stance_end: int | None = None,
) -> None:
    ev = events[rep_idx - 1]
    s_idx, b_idx = ev["start_idx"], ev["end_idx"]
    t_start, t_peak, t_ext, t_end = (
        ev["t_start"],
        ev["t_peak"],
        ev["t_ext"],
        ev["t_end"],
    )
    hi_peak = max(t_ext, t_peak)

    if has_pad:
        if rep_idx > 1:
            prev_ev = events[rep_idx - 2]
            prev_bound = prev_ev["end_idx"]
            pad_t0 = min(
                t_start,
                max(prev_ev["t_end"] + _PAD_POST_SETTLE_S, t_start - _PAD_CONTEXT_S),
            )
        else:
            prev_bound = (
                int(start_stance_end)
                if start_stance_end is not None and start_stance_end < s_idx
                else 0
            )
            pad_t0 = max(float(times[prev_bound]), t_start - _PAD_CONTEXT_S)
        pad_idx = _span_indices(times, pad_t0, t_start, prev_bound, s_idx, min_frames)
        parts.setdefault(("pad_step", "prepare"), []).append(pad_idx)
        instances.append(phase_instance("pad_step", "prepare", rep_idx, pad_idx, times))

    mot_idx = _span_indices(times, t_start, hi_peak, s_idx, b_idx, min_frames)
    fin_lo = max(t_start, t_ext - _FINISH_PAD_S)
    fin_hi = min(t_end, t_ext + _FINISH_PAD_S)
    fin_idx = _span_indices(times, fin_lo, fin_hi, s_idx, b_idx, min_frames)
    ret_idx = _span_indices(
        times, t_ext, max(t_ext, t_end - _RETRACT_TAIL_TRIM_S), s_idx, b_idx, min_frames
    )

    for phase, idx in (("motion", mot_idx), ("finish", fin_idx), ("retract", ret_idx)):
        parts.setdefault((kick_seg, phase), []).append(idx)
        instances.append(phase_instance(kick_seg, phase, rep_idx, idx, times))


def _collect_rep_outputs(
    events: list[dict],
    kick_seg: str,
    has_pad: bool,
    times: np.ndarray,
    min_frames: int,
    start_stance_end: int | None = None,
) -> tuple[dict[tuple[str, str], np.ndarray], dict[str, list]]:
    parts: dict[tuple[str, str], list[np.ndarray]] = {}
    instances: list[PhaseInstance] = []
    event_texts: list[str] = []
    event_details: list[dict] = []
    repetitions: list[dict] = []
    incomplete: list[int] = []
    label = SEGMENT_LABELS.get(kick_seg, kick_seg)

    for rep_idx, ev in enumerate(events, 1):
        _append_rep_phases(
            parts,
            instances,
            times,
            events,
            rep_idx,
            kick_seg,
            has_pad,
            min_frames,
            start_stance_end=start_stance_end,
        )
        ending = "recovered" if ev["closed"] else "unrecovered"
        if not ev["closed"]:
            incomplete.append(rep_idx)
        event_texts.append(f"第{rep_idx}次{label} {ev['t_start']:.2f}～{ev['t_end']:.2f}s")
        item = {
            "id": f"{kick_seg}_{rep_idx}",
            "segment": kick_seg,
            "repetition": rep_idx,
            "start": ev["t_start"],
            "peak": ev["t_peak"],
            "ext": ev["t_ext"],
            "end": ev["t_end"],
        }
        event_details.append({**item, "ending": ending, "recovered": bool(ev["closed"])})
        repetitions.append(
            {**{k: item[k] for k in item if k != "id"}, "closed": bool(ev["closed"])}
        )

    rep_windows = {
        key: np.unique(np.concatenate(chunks)) for key, chunks in parts.items() if chunks
    }
    records = {
        "events": event_texts,
        "eventDetails": event_details,
        "phaseInstances": instances,
        "repetitions": repetitions,
        "incomplete": incomplete,
    }
    return rep_windows, records


def kick_combo_windows(
    series: dict,
    action: str,
    stance: str,
    cfg,
    data: dict | None = None,
    prepared: MotionInput | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """切分侧视角低鞭腿组合动作的相位窗口，并填充重复次数与诊断信息。"""
    diagnostics = data if data is not None else {}
    motion_in = prepared if prepared is not None else prepare_motion_input(series, cfg)
    times = motion_in.times
    per_rep = action_definition(action).scoring == "per_repetition"
    events = segment_kick_events(series, action, stance, prepared=motion_in)

    if not events:
        diagnostics.update(
            {
                "reason": (
                    "未检测到完整的低鞭腿动作事件"
                    if motion_in.stable
                    else "没有找到持续稳定的起始护位"
                ),
                "events": [],
                "eventDetails": [],
                "phaseInstances": [],
                "repetitions": [],
                "unpairedEventIds": [],
            }
        )
        if per_rep:
            diagnostics["expectedRepetitions"] = _EXPECTED_REPETITIONS
        if motion_in.stable:
            settled = select_settled_window(motion_in.stable)
            if settled is not None:
                return {
                    ("stance", "start"): settled,
                    ("stance", "end"): settled,
                }
        return {}

    kick_seg = _kick_segment_name(action)
    has_pad = "pad_step" in action_segments(action)
    min_frames = max(1, int(getattr(cfg, "min_valid", 3)))

    windows: dict[tuple[str, str], np.ndarray] = {}
    first_start_t = float(events[0]["t_start"])
    pad_onset_t = (
        _detect_pad_onset_time(series, stance, times, motion_in, int(events[0]["start_idx"]))
        if has_pad
        else None
    )
    start_ceiling_t = min(first_start_t, pad_onset_t) if pad_onset_t is not None else first_start_t
    start_win = _select_start_stance(times, motion_in, start_ceiling_t)
    if start_win is not None:
        windows[("stance", "start")] = start_win
    end_win = _select_end_stance(times, motion_in, events[-1])
    if end_win is not None:
        windows[("stance", "end")] = end_win

    start_stance_end = int(start_win[-1]) if start_win is not None else None
    rep_windows, records = _collect_rep_outputs(
        events, kick_seg, has_pad, times, min_frames, start_stance_end=start_stance_end
    )
    windows.update(rep_windows)
    incomplete = records.pop("incomplete")
    diagnostics.update(records)
    if pad_onset_t is not None:
        diagnostics["stanceStartBefore"] = float(start_ceiling_t)
    diagnostics["unpairedEventIds"] = []
    if incomplete:
        diagnostics["incompleteRecovery"] = incomplete
    if per_rep:
        diagnostics["expectedRepetitions"] = _EXPECTED_REPETITIONS
        diagnostics["reason"] = (
            ""
            if len(events) >= _EXPECTED_REPETITIONS
            else f"侧面只检测到 {len(events)} 次（预期 {_EXPECTED_REPETITIONS} 次）"
        )
    else:
        diagnostics["reason"] = "已检测到完整动作"
    return windows
