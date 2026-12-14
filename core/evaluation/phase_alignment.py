"""将一份动作阶段投影到同步时间轴，并逐实例核对各机位的实际覆盖。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import math
from typing import Any

import numpy as np

from core.evaluation.phase_instances import PhaseInstance
from core.foundation.signal import contiguous_runs
from core.media.segment_layout import VIEW_LABELS as _VIEW_LABELS

_PHASE_LABELS = {
    "start": "起始护位",
    "end": "结束护位",
    "motion": "动作过程",
    "finish": "击出",
    "retract": "收腿",
    "prepare": "准备",
    "recovered": "收回",
}
TIME_BOUNDARY_TOLERANCE_SECONDS = 1e-6


def _unique_match_in_sorted(src: np.ndarray, dst: np.ndarray, tol: float) -> np.ndarray:
    """在升序有限数组 dst 中查找距 src 各元素 ≤ tol 的唯一目标下标；无或有多候选时返回 -1。"""
    n_src = len(src)
    n_dst = len(dst)
    pos = np.searchsorted(dst, src, side="left")
    match = np.full(n_src, -1, dtype=int)
    count = np.zeros(n_src, dtype=int)
    with np.errstate(over="ignore"):
        for offset in (-2, -1, 0, 1):
            cand = pos + offset
            in_bounds = (cand >= 0) & (cand < n_dst)
            if not in_bounds.any():
                continue
            safe_cand = np.where(in_bounds, cand, 0)
            hit = in_bounds & (np.abs(src - dst[safe_cand]) <= tol)
            count += hit
            match = np.where(hit, safe_cand, match)
    return np.where(count == 1, match, -1)


def match_synchronized_timestamps(
    left_times,
    right_times,
    *,
    tolerance: float = TIME_BOUNDARY_TOLERANCE_SECONDS,
) -> tuple[np.ndarray, np.ndarray]:
    """在同源时钟容差内建立唯一且双向唯一的 1 对 1 帧下标对应，保留原始索引并拒绝多候选歧义。"""
    tol = float(tolerance)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tolerance 必须为有限非负数，收到 {tolerance!r}")
    left = np.asarray(left_times, dtype=float)
    right = np.asarray(right_times, dtype=float)
    if left.ndim != 1 or right.ndim != 1:
        raise ValueError("时间戳序列必须为一维数组")
    left_valid = np.flatnonzero(np.isfinite(left))
    right_valid = np.flatnonzero(np.isfinite(right))
    if left_valid.size == 0 or right_valid.size == 0:
        empty = np.empty(0, dtype=int)
        return empty, empty.copy()
    left_orig = left_valid[np.argsort(left[left_valid], kind="mergesort")]
    right_orig = right_valid[np.argsort(right[right_valid], kind="mergesort")]
    left_sorted = left[left_orig]
    right_sorted = right[right_orig]
    l_to_r = _unique_match_in_sorted(left_sorted, right_sorted, tol)
    r_to_l = _unique_match_in_sorted(right_sorted, left_sorted, tol)
    matched_l = np.flatnonzero(l_to_r >= 0)
    if matched_l.size == 0:
        empty = np.empty(0, dtype=int)
        return empty, empty.copy()
    matched_r = l_to_r[matched_l]
    mutual = r_to_l[matched_r] == matched_l
    return left_orig[matched_l[mutual]], right_orig[matched_r[mutual]]


def indices_in_time_range(times, start: float, end: float) -> np.ndarray:
    """按统一边界容差返回落入 ``[start, end]`` 时段内的帧下标，确保投影与实例切片一致。"""
    arr = np.asarray(times, dtype=float)
    return np.flatnonzero(
        (arr >= float(start) - TIME_BOUNDARY_TOLERANCE_SECONDS)
        & (arr <= float(end) + TIME_BOUNDARY_TOLERANCE_SECONDS)
    )


def _expected_instances(windows: dict, source_times, instances: Sequence[PhaseInstance]) -> dict:
    """保留识别来源的动作身份；无动作次数的站姿窗口按自己的时间范围登记。"""
    grouped = {key: [] for key in windows}
    for instance in instances:
        key = (instance["segment"], instance["phase"])
        grouped.setdefault(key, []).append(instance)
    times = np.asarray(source_times)
    for key, indices in windows.items():
        if not grouped[key]:
            grouped[key] = [
                {
                    "segment": key[0],
                    "phase": key[1],
                    "repetition": None,
                    "start": float(times[run[0]]),
                    "end": float(times[run[-1]]),
                }
                for run in contiguous_runs(indices)
            ]
    return grouped


def _instance_coverage(instance: dict, times: np.ndarray, interval: float) -> dict:
    """只使用本实例时间范围内的样本，采样误差不能代替缺失的一帧或另一整次。"""
    start, end = instance["start"], instance["end"]
    samples = times[indices_in_time_range(times, start, end)]
    covered = bool(len(samples))
    if covered:
        # 差一个完整采样周期，意味着该机位本应有的帧缺失；不足一个周期才是边界取样误差。
        edge = max(interval - TIME_BOUNDARY_TOLERANCE_SECONDS, TIME_BOUNDARY_TOLERANCE_SECONDS)
        covered = bool(
            samples[0] - start <= edge
            and end - samples[-1] <= edge
            and np.all(np.diff(samples) <= interval + TIME_BOUNDARY_TOLERANCE_SECONDS)
        )
    return {
        **instance,
        "covered": covered,
        "observedFrames": len(samples),
        "observedStart": float(samples[0]) if len(samples) else None,
        "observedEnd": float(samples[-1]) if len(samples) else None,
    }


def _view_coverage(view: str, times: np.ndarray, instances: list[dict]) -> dict:
    interval = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    records = [_instance_coverage(instance, times, interval) for instance in instances]
    missing = [record for record in records if not record["covered"]]
    descriptions = []
    for record in missing:
        repetition = record["repetition"]
        identity = f"第 {repetition} 次动作的" if repetition is not None else ""
        phase = _PHASE_LABELS[record["phase"]]
        descriptions.append(
            f"{identity}{phase}阶段（{record['start']:.3f}–{record['end']:.3f} 秒）"
        )
    return {
        "complete": not missing,
        "samplingIntervalSeconds": interval,
        "instances": records,
        "reason": _VIEW_LABELS[view] + "录像未完整覆盖" + "、".join(descriptions)
        if missing
        else "",
    }


def phase_correspondence(
    views: dict,
    windows: dict,
    source: str,
    source_windows: dict,
    instances: Sequence[PhaseInstance],
) -> dict:
    """按唯一来源的同一次阶段检查录像覆盖；所有规则入口共用这些事实。"""
    expected = _expected_instances(source_windows, views[source]["times"], instances)
    result = {}
    for (segment, phase), phases in sorted(expected.items()):
        coverage = {
            view: _view_coverage(view, np.asarray(series["times"]), phases)
            for view, series in views.items()
        }
        ranges = {
            view: [
                (float(series["times"][run[0]]), float(series["times"][run[-1]]))
                for run in contiguous_runs(windows[view][(segment, phase)])
            ]
            for view, series in views.items()
            if (segment, phase) in windows[view]
        }
        reasons = [item["reason"] for item in coverage.values() if not item["complete"]]
        reliable = set(coverage) == {"front", "side"} and not reasons
        result[f"{segment}:{phase}"] = {
            "reliable": reliable,
            "ranges": ranges,
            "views": coverage,
            "reason": "；".join(reasons)
            or ("同步机位覆盖同一动作阶段" if reliable else "同步机位缺少该阶段的时间覆盖"),
        }
    return result


def missing_phase_coverage(coverage: dict, scope: str, views: Sequence[str]) -> str:
    """返回规则实际依赖机位的缺失阶段；未识别出的阶段仍由规则引擎说明。"""
    if scope not in coverage:
        return ""
    per_view = coverage[scope]["views"]
    return "；".join(
        per_view[view]["reason"] if view in per_view else f"缺少{_VIEW_LABELS[view]}视频"
        for view in views
        if view not in per_view or not per_view[view]["complete"]
    )


def _positive_rep(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return int(value)
    return None


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def _coverage_rep_note(view: str, record: Mapping[str, Any]) -> str:
    view_label = _VIEW_LABELS.get(view, view)
    obs = record.get("observedFrames")
    if isinstance(obs, int) and not isinstance(obs, bool):
        if obs <= 0:
            return f"{view_label}录像未覆盖该次阶段（0 帧）"
        return f"{view_label}录像未完整覆盖该次阶段（仅 {obs} 帧）"
    return f"{view_label}录像未完整覆盖该次阶段"


def _nonneg_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return int(value)
    return None


def _merge_coverage_slot(existing: dict[str, Any] | None, rec: Mapping[str, Any]) -> dict[str, Any]:
    if existing is None:
        return dict(rec)
    merged = dict(existing)
    prev_cov = bool(merged.get("covered", True))
    cur_cov = bool(rec.get("covered", True))
    merged["covered"] = prev_cov and cur_cov
    prev_s, cur_s = _finite_float(merged.get("start")), _finite_float(rec.get("start"))
    prev_e, cur_e = _finite_float(merged.get("end")), _finite_float(rec.get("end"))
    if prev_s is not None and cur_s is not None:
        merged["start"] = min(prev_s, cur_s)
    elif cur_s is not None:
        merged["start"] = cur_s
    if prev_e is not None and cur_e is not None:
        merged["end"] = max(prev_e, cur_e)
    elif cur_e is not None:
        merged["end"] = cur_e
    prev_obs = _nonneg_int(merged.get("observedFrames"))
    cur_obs = _nonneg_int(rec.get("observedFrames"))
    if not prev_cov and not cur_cov:
        if prev_obs is not None and cur_obs is not None:
            merged["observedFrames"] = min(prev_obs, cur_obs)
        elif cur_obs is not None:
            merged["observedFrames"] = cur_obs
    elif not cur_cov:
        merged["observedFrames"] = cur_obs
    return merged


def _collect_coverage_slots(
    coverage: Mapping[str, Any], scope: str, views: Sequence[str]
) -> tuple[dict[int, dict[str, Any]], dict[int, list[str]], list[str]]:
    per_view = coverage.get(scope, {}).get("views", {}) if isinstance(coverage, Mapping) else {}
    if not isinstance(per_view, Mapping):
        return {}, {}, []
    expected_slots: dict[int, dict[str, Any]] = {}
    rep_notes: dict[int, list[str]] = {}
    phase_notes: list[str] = []
    for view in views:
        v_cov = per_view.get(view)
        if not isinstance(v_cov, Mapping):
            phase_notes.append(f"缺少{_VIEW_LABELS.get(view, view)}视频")
            continue
        if v_cov.get("complete", True):
            continue
        v_insts = v_cov.get("instances")
        if isinstance(v_insts, list) and v_insts:
            for rec in v_insts:
                if not isinstance(rec, Mapping):
                    continue
                rep = _positive_rep(rec.get("repetition"))
                if rep is None:
                    continue
                expected_slots[rep] = _merge_coverage_slot(expected_slots.get(rep), rec)
                if not rec.get("covered", True):
                    rep_notes.setdefault(rep, []).append(_coverage_rep_note(view, rec))
        elif reason := str(v_cov.get("reason") or "").strip():
            phase_notes.append(reason)
    return expected_slots, rep_notes, phase_notes


def _append_reason(existing: str, additions: Sequence[str]) -> str:
    note = "；".join(dict.fromkeys(part for part in additions if part))
    if not note:
        return existing
    if not existing:
        return note
    if note in existing:
        return existing
    return f"{existing}；{note}"


def sanitize_coverage_instances(
    instances: Sequence[Mapping[str, Any]],
    coverage: Mapping[str, Any],
    scope: str,
    views: Sequence[str],
    *,
    has_observed_frames: bool = False,
) -> tuple[dict[str, Any], ...]:
    """录像覆盖不足覆写为 unable 时保留逐次时段、实测与缺测原因，清空判定标记并归因录像缺帧。"""
    expected_slots, rep_notes, phase_notes = _collect_coverage_slots(coverage, scope, views)
    if not instances and not expected_slots:
        return ()
    merged: list[dict[str, Any]] = []
    seen_reps: set[int] = set()
    for inst in instances:
        item = deepcopy(dict(inst))
        item["passed"] = None
        for val in item.get("values") or ():
            if isinstance(val, dict):
                val["exceeded"] = None
        rep = _positive_rep(item.get("repetition"))
        if rep is not None:
            seen_reps.add(rep)
            slot = expected_slots.get(rep)
            if slot is not None and not slot.get("covered", True):
                s_start = _finite_float(slot.get("start"))
                s_end = _finite_float(slot.get("end"))
                if s_start is not None and s_end is not None:
                    cur_s = _finite_float(item.get("startTime"))
                    cur_e = _finite_float(item.get("endTime"))
                    item["startTime"] = min(cur_s, s_start) if cur_s is not None else s_start
                    item["endTime"] = max(cur_e, s_end) if cur_e is not None else s_end
            notes = rep_notes.get(rep) or phase_notes
        else:
            notes = phase_notes
        if notes:
            item["reason"] = _append_reason(str(item.get("reason") or "").strip(), notes)
        merged.append(item)
    for rep, slot in sorted(expected_slots.items()):
        if rep in seen_reps or slot.get("covered", True):
            continue
        obs_count = _nonneg_int(slot.get("observedFrames")) or 0
        if not seen_reps and obs_count > 0 and has_observed_frames:
            continue
        entry: dict[str, Any] = {
            "repetition": rep,
            "passed": None,
            "measured": False,
            "validFrames": 0,
            "totalFrames": obs_count,
            "values": [],
            "reason": _append_reason("", rep_notes.get(rep) or phase_notes),
        }
        s_start = _finite_float(slot.get("start"))
        s_end = _finite_float(slot.get("end"))
        if s_start is not None and s_end is not None:
            entry["startTime"] = s_start
            entry["endTime"] = s_end
        merged.append(entry)
    merged.sort(
        key=lambda it: (
            _positive_rep(it.get("repetition")) is None,
            _positive_rep(it.get("repetition")) or 0,
        )
    )
    return tuple(merged)


def project_windows(
    windows: dict, source_times, target_times, instances: Sequence[PhaseInstance] = ()
) -> dict:
    """逐来源阶段读取目标机位同一时段的帧；保留已有画面，完整性另按同次阶段检查。"""
    target_times = np.asarray(target_times, dtype=float)
    projected = {}
    for key, phases in _expected_instances(windows, source_times, instances).items():
        chunks = [
            indices_in_time_range(target_times, instance["start"], instance["end"])
            for instance in phases
        ]
        indices = np.unique(np.concatenate(chunks)) if chunks else np.array([], dtype=int)
        if len(indices):
            projected[key] = indices
    return projected
