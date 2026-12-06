# -*- coding: utf-8 -*-
"""步法与垫步共用的动作前脚踝起动时刻检测原语。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from core.evaluation.body_sides import sides_for_stance
from core.evaluation.measures.feet import foot_forward_progression
from core.evaluation.punch_events import baseline_facing
from core.evaluation.rules.feedback_config import FeedbackConfig

_ONSET_CONTEXT_S = 1.5
_ONSET_MIN_DISP = 0.15
_ONSET_CLIMB_MAX = 0.05
_ONSET_PLATEAU_S = 0.10
_ONSET_PLATEAU_DELTA = 0.025
_ONSET_PLATEAU_PTP = 0.04


def _pre_onset_plateau(
    rx: np.ndarray,
    fin: np.ndarray,
    local_times: np.ndarray,
    peak_pos: int,
    peak_val: float,
    lo: int,
) -> int | None:
    """在首次动作前推进序列中逆扫首个落回起动前水平的平台，返回其后首个离台帧下标。"""
    for pos in range(peak_pos, -1, -1):
        cur_idx = int(fin[pos])
        if peak_val - float(rx[cur_idx]) < _ONSET_MIN_DISP:
            continue
        if pos < 2:
            break
        prev_pos = pos - 2
        while (
            prev_pos > 0
            and float(local_times[cur_idx] - local_times[int(fin[prev_pos])])
            < _ONSET_PLATEAU_S - 1e-9
        ):
            prev_pos -= 1
        seg = rx[fin[prev_pos : pos + 1]]
        if (
            float(rx[cur_idx] - rx[int(fin[prev_pos])]) <= _ONSET_PLATEAU_DELTA
            and float(np.max(seg) - np.min(seg)) <= _ONSET_PLATEAU_PTP
        ):
            if pos + 1 < fin.size:
                return lo + int(fin[pos + 1])
            break
    return None


def _filter_pre_onset_stable(
    pre_stable: Sequence[np.ndarray],
    rx: np.ndarray,
    lo: int,
    hi: int,
    peak_val: float,
) -> list[np.ndarray]:
    """按重叠聚成连续稳态段并追踪最低基线，剔除迈脚/垫步后的停顿稳态窗。"""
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
        if peak_val - med_val >= _ONSET_MIN_DISP and med_val <= grp_base + _ONSET_CLIMB_MAX:
            filtered.append(ix)
    return filtered


def _ankle_onset_time(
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
    if not prog.ok or prog.displacement < _ONSET_MIN_DISP:
        return None
    rx = prog.smoothed_x
    fin = np.flatnonzero(np.isfinite(rx))
    if fin.size < 2:
        return None
    peak_pos = int(np.searchsorted(fin, prog.peak_idx))
    if peak_pos >= fin.size or int(fin[peak_pos]) != prog.peak_idx:
        peak_pos = int(np.argmax(rx[fin]))
    peak_val = float(rx[fin[peak_pos]])
    plateau_onset = _pre_onset_plateau(rx, fin, prog.times, peak_pos, peak_val, lo)
    pre_step_stable = _filter_pre_onset_stable(pre_stable, rx, lo, hi, peak_val)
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


def detect_foot_onset_time(
    series: dict,
    stance: str,
    times: np.ndarray,
    torso: np.ndarray,
    stable: Sequence[np.ndarray],
    first_start_idx: int,
    *,
    roles: Sequence[str],
    facing: float | None = None,
    cfg: FeedbackConfig | None = None,
) -> float | None:
    """在首次动作前回看区间检测迈步/垫步起动时刻，排除进框走动并避开动作前停顿。"""
    if first_start_idx <= 0 or first_start_idx >= len(times):
        return None
    pre_stable = sorted(
        (ix for ix in stable if len(ix) > 0 and int(ix[-1]) < first_start_idx),
        key=lambda ix: (int(ix[0]), int(ix[-1])),
    )
    if not pre_stable:
        return None
    first_stable_start, first_stable_end = int(pre_stable[0][0]), int(pre_stable[0][-1])
    context_lo = int(
        np.searchsorted(times, float(times[first_start_idx]) - _ONSET_CONTEXT_S, side="left")
    )
    lo, hi = max(first_stable_start, context_lo), first_start_idx + 1
    if hi - lo < 5:
        return None
    lm = np.asarray(series["landmarks"], dtype=float)
    mask = np.asarray(series["valid_mask"], dtype=bool)
    active_cfg = FeedbackConfig() if cfg is None else cfg
    step_facing: float | None = float(facing) if facing else None
    if step_facing is None:
        _, raw_facing, _ = baseline_facing(lm, mask, torso, pre_stable[0], active_cfg)
        step_facing = float(raw_facing) if raw_facing else None
    onsets = [
        onset
        for role in roles
        if (
            onset := _ankle_onset_time(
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
