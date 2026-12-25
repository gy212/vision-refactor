# -*- coding: utf-8 -*-
"""子序列 DTW 动态规划内核调度：优先调用 C99 扩展 ``_dtw_native``，缺失或覆写时回退纯 Python。"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from threading import Event
from types import ModuleType

import numpy as np

CancelSignal = Event | Callable[[], bool]

_DP_CANCEL_ROW_BLOCK: int = 16
_NATIVE_UNSET = object()
_native_dtw_cache: ModuleType | None | object = _NATIVE_UNSET


def _raise_if_cancelled(stop_evt: CancelSignal | None) -> None:
    if stop_evt is None:
        return
    should_stop = stop_evt if callable(stop_evt) else stop_evt.is_set
    if should_stop():
        raise InterruptedError("DTW 评分已取消")


def _load_native_dtw() -> ModuleType | None:
    global _native_dtw_cache
    if _native_dtw_cache is _NATIVE_UNSET:
        try:
            _native_dtw_cache = importlib.import_module("core.evaluation.matching._dtw_native")
        except ImportError:
            _native_dtw_cache = None
    return _native_dtw_cache if isinstance(_native_dtw_cache, ModuleType) else None


def active_dtw_backend() -> str:
    """返回当前生效的 DTW DP 后端（``"native"`` 或 ``"python"``），支持 ``VISION_DTW_BACKEND`` 覆写。"""
    raw = os.environ.get("VISION_DTW_BACKEND", "").strip().lower()
    if raw in ("", "auto"):
        return "native" if _load_native_dtw() is not None else "python"
    if raw == "python":
        return "python"
    if raw in ("native", "c"):
        if _load_native_dtw() is None:
            raise RuntimeError(
                "VISION_DTW_BACKEND=native 但未编译加载 core.evaluation.matching._dtw_native"
            )
        return "native"
    raise ValueError(f"不支持的 VISION_DTW_BACKEND={raw!r}，仅支持 auto / native / python")


def run_subsequence_dp_python(
    local_cost: np.ndarray,
    *,
    stop_evt: CancelSignal | None = None,
) -> tuple[float, int, int, list[tuple[int, int]]]:
    """纯 Python 子序列 DTW DP 与回溯参考实现（无 C 扩展时的自动回退）。"""
    n, m = int(local_cost.shape[0]), int(local_cost.shape[1])
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    prev = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0 diag, 1 up, 2 left
    dp[0, :] = 0.0

    _raise_if_cancelled(stop_evt)
    for i in range(1, n + 1):
        _raise_if_cancelled(stop_evt)
        for j in range(1, m + 1):
            cost = float(local_cost[i - 1, j - 1])
            a = dp[i - 1, j - 1]
            b = dp[i - 1, j]
            c = dp[i, j - 1]
            if a <= b and a <= c:
                dp[i, j] = cost + a
                prev[i, j] = 0
            elif b <= c:
                dp[i, j] = cost + b
                prev[i, j] = 1
            else:
                dp[i, j] = cost + c
                prev[i, j] = 2

    _raise_if_cancelled(stop_evt)
    end = int(np.argmin(dp[n, 1:]) + 1)
    best_cost = float(dp[n, end])

    path_rev: list[tuple[int, int]] = []
    i, j = n, end
    while i > 0 and j > 0:
        _raise_if_cancelled(stop_evt)
        path_rev.append((int(i - 1), int(j - 1)))
        p = int(prev[i, j])
        if p == 0:
            i -= 1
            j -= 1
        elif p == 1:
            i -= 1
        else:
            j -= 1

    start = max(1, int(j))
    path = list(reversed(path_rev))
    _raise_if_cancelled(stop_evt)
    return best_cost, start - 1, end - 1, path


def run_subsequence_dp(
    local_cost: np.ndarray,
    *,
    stop_evt: CancelSignal | None = None,
) -> tuple[float, int, int, list[tuple[int, int]]]:
    """执行子序列 DTW DP 与回溯，优先走释放 GIL 的 C99 内核，必要时自动回退纯 Python。"""
    if active_dtw_backend() == "native":
        native = _load_native_dtw()
        if native is not None:
            _raise_if_cancelled(stop_evt)
            arr = np.ascontiguousarray(local_cost, dtype=np.float32)
            cancel_cb = (
                None if stop_evt is None else (stop_evt if callable(stop_evt) else stop_evt.is_set)
            )
            return native.run_subsequence_dp(arr, cancel_cb, _DP_CANCEL_ROW_BLOCK)
    return run_subsequence_dp_python(local_cost, stop_evt=stop_evt)
