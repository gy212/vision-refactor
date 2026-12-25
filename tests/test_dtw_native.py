# -*- coding: utf-8 -*-
"""C99 子序列 DTW 扩展内核与纯 Python 回退的一致性、取消与打包契约测试。"""

from __future__ import annotations

import importlib
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from core.evaluation.matching import dtw, dtw_dp
from core.evaluation.matching.dtw import (
    active_dtw_backend,
    dtw_local_cost_and_comparable,
    evaluate_masked_query,
    subsequence_dtw,
    subsequence_dtw_masked,
    subsequence_dtw_with_path,
)
from core.evaluation.matching.dtw_dp import run_subsequence_dp
from core.evaluation.matching.repetition import multi_subsequence_matches

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_dp_parity(local_cost: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VISION_DTW_BACKEND", "native")
    assert active_dtw_backend() == "native"
    native_res = run_subsequence_dp(local_cost)

    monkeypatch.setenv("VISION_DTW_BACKEND", "python")
    assert active_dtw_backend() == "python"
    py_res = run_subsequence_dp(local_cost)

    assert native_res[0] == py_res[0]
    assert native_res[1] == py_res[1]
    assert native_res[2] == py_res[2]
    assert native_res[3] == py_res[3]


def test_backend_selection_and_invalid_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VISION_DTW_BACKEND", raising=False)
    assert active_dtw_backend() == "native"

    monkeypatch.setenv("VISION_DTW_BACKEND", "auto")
    assert active_dtw_backend() == "native"

    monkeypatch.setenv("VISION_DTW_BACKEND", "python")
    assert active_dtw_backend() == "python"

    monkeypatch.setenv("VISION_DTW_BACKEND", "native")
    assert active_dtw_backend() == "native"

    monkeypatch.setenv("VISION_DTW_BACKEND", "invalid_backend")
    with pytest.raises(ValueError, match="VISION_DTW_BACKEND"):
        active_dtw_backend()


def test_missing_native_extension_falls_back_to_python(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VISION_DTW_BACKEND", raising=False)
    monkeypatch.setitem(sys.modules, "core.evaluation.matching._dtw_native", None)
    try:
        reloaded = importlib.reload(dtw_dp)
        assert reloaded.active_dtw_backend() == "python"

        cost_mat = np.array([[0.5, 0.1, 0.4], [0.2, 0.0, 0.3]], dtype=np.float32)
        got = reloaded.run_subsequence_dp(cost_mat)
        expected = reloaded.run_subsequence_dp_python(cost_mat)
        assert got == expected

        monkeypatch.setenv("VISION_DTW_BACKEND", "native")
        with pytest.raises(RuntimeError, match="_dtw_native"):
            reloaded.active_dtw_backend()
    finally:
        monkeypatch.undo()
        importlib.reload(dtw_dp)
        importlib.reload(dtw)


@pytest.mark.parametrize(
    ("n", "m", "seed"),
    [
        (1, 1, 1),
        (1, 17, 2),
        (17, 1, 3),
        (5, 12, 4),
        (32, 80, 5),
        (90, 200, 6),
    ],
)
def test_dp_parity_random_and_edge_shapes(
    n: int, m: int, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(seed)
    local_cost = rng.uniform(0.0, 3.5, size=(n, m)).astype(np.float32)
    _assert_dp_parity(local_cost, monkeypatch)


def test_dp_parity_tied_costs_and_inf_and_empty_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) 全零矩阵（三向完全平局：检验 diag <= up <= left）
    _assert_dp_parity(np.zeros((12, 25), dtype=np.float32), monkeypatch)
    # 2) 常数矩阵
    _assert_dp_parity(np.full((15, 30), 0.75, dtype=np.float32), monkeypatch)
    # 3) 棋盘格与局部平局矩阵
    grid = np.fromfunction(lambda i, j: ((i + j) % 3) * 0.5, (18, 40), dtype=np.float32)
    _assert_dp_parity(grid, monkeypatch)
    # 4) 全 +inf 矩阵（所有候选路径均为 +inf 时，选首个最小索引）
    _assert_dp_parity(np.full((4, 6), np.inf, dtype=np.float32), monkeypatch)
    # 5) 0xM 空行边界
    _assert_dp_parity(np.empty((0, 5), dtype=np.float32), monkeypatch)

    # 6) Nx0 空列边界在两套后端均抛 ValueError
    empty_cols = np.empty((4, 0), dtype=np.float32)
    for backend in ("native", "python"):
        monkeypatch.setenv("VISION_DTW_BACKEND", backend)
        with pytest.raises(ValueError):
            run_subsequence_dp(empty_cols)


def test_dp_parity_non_contiguous_slices_and_float64(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(101)
    full = rng.uniform(0.0, 2.0, size=(35, 120)).astype(np.float32)

    # 模拟 _evaluate_candidate_span 的列切片（非 C 连续）
    col_slice = full[:, 17:83]
    assert not col_slice.flags["C_CONTIGUOUS"]
    _assert_dp_parity(col_slice, monkeypatch)

    # 步长切片与转置（非 C 连续）
    strided = full[::2, 5:105:3]
    assert not strided.flags["C_CONTIGUOUS"]
    _assert_dp_parity(strided, monkeypatch)

    # float64 输入（经 ascontiguousarray(..., dtype=float32) 转换）
    f64 = rng.uniform(0.0, 2.0, size=(12, 24)).astype(np.float64)
    _assert_dp_parity(f64, monkeypatch)


def test_dp_parity_masked_and_public_matching_apis(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2026)
    query = rng.standard_normal((24, 22, 2)).astype(np.float32)
    seq = rng.standard_normal((140, 22, 2)).astype(np.float32)
    seq[30:54] = query + rng.normal(0.0, 0.03, size=query.shape).astype(np.float32)
    seq[90:114] = query + rng.normal(0.0, 0.04, size=query.shape).astype(np.float32)

    q_mask = np.ones((24, 22), dtype=bool)
    q_mask[:, 0:3] = False
    s_mask = np.ones((140, 22), dtype=bool)
    s_mask[60:75, :] = False  # 制造不可观测遮挡带，触发多候选段列切片

    local_cost, _comp = dtw_local_cost_and_comparable(
        query, seq, query_mask=q_mask, seq_mask=s_mask
    )
    _assert_dp_parity(local_cost, monkeypatch)

    results = {}
    for backend in ("native", "python"):
        monkeypatch.setenv("VISION_DTW_BACKEND", backend)
        results[backend] = (
            subsequence_dtw(query, seq),
            subsequence_dtw_with_path(query, seq),
            subsequence_dtw_masked(query, seq, query_mask=q_mask, seq_mask=s_mask)[:4],
            evaluate_masked_query(query, seq, query_mask=q_mask, seq_mask=s_mask),
            multi_subsequence_matches(query, seq, query_mask=q_mask, seq_mask=s_mask),
        )
    assert results["native"] == results["python"]


@pytest.mark.parametrize("backend", ["native", "python"])
def test_dp_cancellation_with_event_and_callable(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VISION_DTW_BACKEND", backend)
    cost = np.ones((160, 200), dtype=np.float32)

    # 1) 预置 Event 立即中止
    preset = threading.Event()
    preset.set()
    with pytest.raises(InterruptedError):
        run_subsequence_dp(cost, stop_evt=preset)

    # 2) 运行中途由回调触发取消
    calls = 0

    def cancel_after_three() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 3

    with pytest.raises(InterruptedError):
        run_subsequence_dp(cost, stop_evt=cancel_after_three)
    assert calls >= 3


def test_native_dp_releases_gil_and_aborts_on_concurrent_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VISION_DTW_BACKEND", "native")
    # 足够大的矩阵，使后台线程能够在 DP 执行期间触发 stop_evt
    big_cost = np.ones((2000, 3000), dtype=np.float32)
    stop_evt = threading.Event()

    def trigger_cancel() -> None:
        time.sleep(0.01)
        stop_evt.set()

    worker = threading.Thread(target=trigger_cancel, daemon=True)
    worker.start()
    try:
        with pytest.raises(InterruptedError):
            run_subsequence_dp(big_cost, stop_evt=stop_evt)
    finally:
        worker.join(timeout=2.0)


def test_pyinstaller_spec_includes_native_dtw_hiddenimport() -> None:
    spec_text = (REPO_ROOT / "packaging" / "pyinstaller" / "app_ui_onefile.spec").read_text(
        encoding="utf-8"
    )
    assert '"core.evaluation.matching._dtw_native"' in spec_text
    assert '"torch"' in spec_text
    assert '"ultralytics"' in spec_text


def test_clean_tree_check_ignores_compiled_native_dtw_binary() -> None:
    build_info_path = REPO_ROOT / "packaging" / "pyinstaller" / "build_info.py"
    spec = importlib.util.spec_from_file_location("test_dtw_build_info", build_info_path)
    assert spec is not None and spec.loader is not None
    build_info = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_info)

    compiled = list((REPO_ROOT / "core" / "evaluation" / "matching").glob("_dtw_native*.*"))
    binaries = [p for p in compiled if p.suffix in (".so", ".pyd")]
    assert binaries, "应先通过 setup.py build_ext --inplace 编译 _dtw_native 扩展"
    dirty = build_info.dirty_entries(REPO_ROOT)
    assert not any(
        "_dtw_native" in entry and (".so" in entry or ".pyd" in entry) for entry in dirty
    )
