# -*- coding: utf-8 -*-
"""批处理有界在途队列、统一资源预算集成、前台录像保护与跨平台产物一致性单测（Issue #94）。"""

from __future__ import annotations

import csv
import json
import sys
import threading
import time
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import numpy as np
import pytest

from batch import batch_dual_compare, body_core_compare
from batch.backend_options import resolve_batch_budget, run_in_order
from core.evaluation import DualCompareResult, RepetitionMatch
from tests import golden_harness as H

FIX_DIR = Path(__file__).resolve().parent / "fixtures" / "pose33_v3"


def _load_raw(name: str) -> np.ndarray:
    return np.asarray(np.load(FIX_DIR / name, allow_pickle=True)["landmarks"], dtype=np.float32)


def _fake_template_pair(_videos, *, out_paths, pose_variant: str, **_kw):
    created = []
    for view, target in out_paths.items():
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            features=np.zeros((2, 22, 2), dtype=np.float32),
            meta=np.array(
                {"pose_variant": pose_variant, "feature_layout": "pose33_v3"}, dtype=object
            ),
        )
        created.append(SimpleNamespace(view=view, path=Path(target)))
    return created


def _normalize_jsonl(path: Path, out_dir: Path | str) -> list[dict]:
    root_text = str(out_dir)
    records: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        for key in ("front_template_path", "side_template_path"):
            raw = str(rec[key])
            is_win = (
                "\\" in raw or "\\" in root_text or (len(root_text) >= 2 and root_text[1] == ":")
            )
            if is_win:
                rec[key] = PureWindowsPath(raw).relative_to(PureWindowsPath(root_text)).as_posix()
            else:
                rec[key] = PurePosixPath(raw).relative_to(PurePosixPath(root_text)).as_posix()
        records.append(rec)
    return records


# --------------------------------------------------------------------------- #
# 1) run_in_order 有界在途队列：23 项逆序连续跑两次无泄漏 + 异常/取消立即停止补交
# --------------------------------------------------------------------------- #


def test_run_in_order_bounded_inflight_23_reverse_twice_no_thread_leak() -> None:
    assert run_in_order([], lambda x: x, workers=4) == []
    base_threads = threading.active_count()

    for _round in range(2):
        lock = threading.Lock()
        active = max_active = 0
        completed = 0
        started_indices: list[int] = []

        def reverse_work(idx: int) -> int:
            nonlocal active, max_active, completed
            with lock:
                started_indices.append(idx)
                active += 1
                max_active = max(max_active, active)
                # 严格验证在途不超限且不会一次性把 23 项全部提交
                assert active <= 4
                assert len(started_indices) <= completed + 4
            try:
                # 逆序耗时：前面的项更慢，后面的项更快完成
                time.sleep(0.002 * (23 - idx))
                return idx * 100 + 7
            finally:
                with lock:
                    active -= 1
                    completed += 1

        out = run_in_order(list(range(23)), reverse_work, workers=4)
        assert out == [i * 100 + 7 for i in range(23)]
        assert max_active == 4
        assert threading.active_count() <= base_threads


def test_run_in_order_error_and_cancel_stop_pulling_new_items_and_preserve_error() -> None:
    base_threads = threading.active_count()

    # 1) 异常注入：仅首批 2 项被接收，原始异常透传不被取消异常掩盖
    started: list[int] = []
    lock = threading.Lock()
    both_started = threading.Barrier(2, timeout=10.0)
    stop_evt = threading.Event()

    def boom_work(idx: int) -> int:
        with lock:
            started.append(idx)
        both_started.wait()
        if idx == 0:
            raise ValueError("root-cause-item-0")
        stop_evt.wait(timeout=10.0)
        raise InterruptedError("sibling-cancelled")

    with pytest.raises(ValueError, match="root-cause-item-0"):
        run_in_order(list(range(10)), boom_work, workers=2, stop_evt=stop_evt)
    assert sorted(started) == [0, 1]
    assert stop_evt.is_set()
    assert threading.active_count() <= base_threads

    # 2) 外部取消：进行中触发 stop_evt 后立即停止补交新项
    cancel_started: list[int] = []
    cancel_evt = threading.Event()
    cancel_barrier = threading.Barrier(2, timeout=10.0)

    def cancel_work(idx: int) -> int:
        with lock:
            cancel_started.append(idx)
        cancel_barrier.wait()
        if idx == 0:
            cancel_evt.set()
            return idx
        time.sleep(0.03)
        return idx

    with pytest.raises(InterruptedError, match="已取消"):
        run_in_order(list(range(10)), cancel_work, workers=2, stop_evt=cancel_evt)
    assert sorted(cancel_started) == [0, 1]
    assert threading.active_count() <= base_threads

    # 3) 预先取消：零任务启动（并发与串行均生效）
    pre_stop = threading.Event()
    pre_stop.set()
    with pytest.raises(InterruptedError, match="已取消"):
        run_in_order(
            [1, 2, 3], lambda _x: pytest.fail("预取消不应执行任务"), workers=3, stop_evt=pre_stop
        )
    with pytest.raises(InterruptedError, match="已取消"):
        run_in_order(
            [1, 2, 3], lambda _x: pytest.fail("预取消不应执行任务"), workers=1, stop_evt=pre_stop
        )


# --------------------------------------------------------------------------- #
# 2) batch_dual_compare 统一资源预算与前台录像保护集成
# --------------------------------------------------------------------------- #


def _prepare_paired_stubs(tmp_path: Path, count: int) -> tuple[Path, Path, Path]:
    front = tmp_path / "std_front.mp4"
    side = tmp_path / "std_side.mp4"
    front.write_bytes(b"std-f")
    side.write_bytes(b"std-s")
    sdir = tmp_path / "students"
    sdir.mkdir()
    for i in range(1, count + 1):
        (sdir / f"S{i:02d}_front.mp4").write_bytes(b"f")
        (sdir / f"S{i:02d}_side.mp4").write_bytes(b"s")
    return front, side, sdir


def _dummy_dual_result(
    front_tpl: Path, side_tpl: Path, video: Path, score: float
) -> DualCompareResult:
    m = (RepetitionMatch(0, 5, 0.1, score),)
    return DualCompareResult(
        front_template_path=Path(front_tpl),
        side_template_path=Path(side_tpl),
        video_path=Path(video),
        pose_variant="full",
        fps=30.0,
        front_score=score,
        side_score=score,
        combined_score=score,
        combined_percent=int(round(score * 100)),
        front_matches=m,
        side_matches=m,
        front_segment=(0, 9),
        side_segment=(0, 9),
    )


def test_batch_paired_default_workers1_workers8_4cpu_low_resource_and_foreground_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    front, side, sdir = _prepare_paired_stubs(tmp_path, count=8)
    monkeypatch.setattr(batch_dual_compare, "create_template_pair", _fake_template_pair)

    def run_case(
        name: str,
        *,
        cpus: int,
        mem_gb: float,
        cli_extra: list[str],
        expect_concurrency_barrier: int = 0,
    ) -> tuple[int, list[dict], list[str]]:
        monkeypatch.setattr("core.foundation.resources.process_available_cpus", lambda: cpus)
        monkeypatch.setattr("core.pose.pair_extract.process_available_cpus", lambda: cpus)
        monkeypatch.setattr("core.foundation.memory.available_memory_gb", lambda: mem_gb)
        monkeypatch.setattr("core.pose.pair_extract.available_memory_gb", lambda: mem_gb)

        lock = threading.Lock()
        active = max_active = 0
        seen: list[dict] = []
        barrier = (
            threading.Barrier(expect_concurrency_barrier, timeout=10.0)
            if expect_concurrency_barrier >= 2
            else None
        )
        barrier_hits = [0]

        def fake_compare(_scheme, f_tpl, s_tpl, *videos, **kw):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
                hit_idx = barrier_hits[0]
                barrier_hits[0] += 1
                seen.append(
                    {
                        "name": Path(videos[0]).name,
                        "workers": kw.get("workers"),
                        "decode_threads": kw.get("decode_threads"),
                        "parallel": kw.get("parallel"),
                    }
                )
            try:
                if barrier is not None and hit_idx < expect_concurrency_barrier:
                    barrier.wait()
                else:
                    time.sleep(0.005)
                sid_num = int(Path(videos[0]).name[1:3])
                return _dummy_dual_result(f_tpl, s_tpl, Path(videos[0]), 0.70 + sid_num * 0.01)
            finally:
                with lock:
                    active -= 1

        out_dir = tmp_path / f"out_{name}"
        monkeypatch.setattr(batch_dual_compare, "compare_dual", fake_compare)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "batch_dual_compare.py",
                "--front",
                str(front),
                "--side",
                str(side),
                "--student_dir",
                str(sdir),
                "--out_dir",
                str(out_dir),
                "--paired",
                *cli_extra,
            ],
        )
        batch_dual_compare.main()
        rows = list(csv.DictReader((out_dir / "compare_results.csv").open(encoding="utf-8-sig")))
        return max_active, seen, [r["video"] for r in rows]

    expected_order = [f"S{i:02d}" for i in range(1, 9)]

    # 1) 未传 --workers（自动离线预算，22 核 15 GiB）：4 学员并发、每路 2 解码线程、双视角并行
    max_auto, seen_auto, order_auto = run_case(
        "auto22", cpus=22, mem_gb=15.0, cli_extra=[], expect_concurrency_barrier=4
    )
    assert max_auto == 4 and order_auto == expected_order
    assert all(
        s["workers"] == 1 and s["decode_threads"] == 2 and s["parallel"] is True for s in seen_auto
    )

    # 2) 显式 --workers 8 受统一预算约束为 <= 4 学员（防止 8×2×16 爆炸）
    max_w8, seen_w8, order_w8 = run_case(
        "w8_22", cpus=22, mem_gb=15.0, cli_extra=["--workers", "8"], expect_concurrency_barrier=4
    )
    assert max_w8 == 4 and order_w8 == expected_order
    assert all(s["decode_threads"] == 2 and s["parallel"] is True for s in seen_w8)

    # 3) 显式 --workers 1 严格保持单学员上限
    max_w1, seen_w1, order_w1 = run_case(
        "w1_22", cpus=22, mem_gb=15.0, cli_extra=["--workers", "1"]
    )
    assert max_w1 == 1 and order_w1 == expected_order
    assert all(s["decode_threads"] == 2 and s["parallel"] is True for s in seen_w1)

    # 4) 4 核机器（即使 --workers 8）：自动收敛为 2 学员 × 2 视角、decode_threads=1
    max_4c, seen_4c, order_4c = run_case(
        "w8_4c", cpus=4, mem_gb=15.0, cli_extra=["--workers", "8"], expect_concurrency_barrier=2
    )
    assert max_4c == 2 and order_4c == expected_order
    assert all(s["decode_threads"] == 1 and s["parallel"] is True for s in seen_4c)

    # 5) 低内存（0.5 GiB）退回 1 学员、单视角串行（parallel=False）、decode_threads=1
    max_lm, seen_lm, order_lm = run_case(
        "low_mem", cpus=22, mem_gb=0.5, cli_extra=["--workers", "8"]
    )
    assert max_lm == 1 and order_lm == expected_order
    assert all(s["decode_threads"] == 1 and s["parallel"] is False for s in seen_lm)

    # 6) 前台录制保护（22 核 + --workers 8 + --foreground-recording）：禁止离线高并发档
    max_fg22, seen_fg22, order_fg22 = run_case(
        "fg22", cpus=22, mem_gb=15.0, cli_extra=["--workers", "8", "--foreground-recording"]
    )
    assert max_fg22 == 1 and order_fg22 == expected_order
    assert all(s["decode_threads"] == 1 and s["parallel"] is True for s in seen_fg22)

    # 7) 前台录制 + 4 核：单学员、单视角、单解码线程
    max_fg4, seen_fg4, order_fg4 = run_case(
        "fg4", cpus=4, mem_gb=15.0, cli_extra=["--workers", "8", "--foreground-recording"]
    )
    assert max_fg4 == 1 and order_fg4 == expected_order
    assert all(s["decode_threads"] == 1 and s["parallel"] is False for s in seen_fg4)


def test_batch_paired_lossless_parity_between_workers1_and_auto_budget_with_jsonl_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """真实回放对比 --workers 1 与默认自动预算产物（CSV/JSONL/模板），含 Windows 路径归一化检验。"""
    H.clear_registry()
    std_dir = tmp_path / "std"
    stu_dir = tmp_path / "stu"
    std_dir.mkdir()
    stu_dir.mkdir()
    f_raw = _load_raw("front_src_raw.npz")
    s_raw = _load_raw("side_src_raw.npz")

    std_f, std_s = std_dir / "front.mp4", std_dir / "side.mp4"
    for p, raw in ((std_f, f_raw), (std_s, s_raw)):
        p.write_bytes(p.name.encode("ascii"))
        H.register_video(p, raw, fps=30.0)
    for idx in range(1, 5):
        pf = stu_dir / f"S0{idx}_front.mp4"
        ps = stu_dir / f"S0{idx}_side.mp4"
        pf.write_bytes(pf.name.encode("ascii"))
        ps.write_bytes(ps.name.encode("ascii"))
        H.register_video(pf, f_raw, fps=30.0)
        H.register_video(ps, s_raw, fps=30.0)

    out_w1 = tmp_path / "out_w1"
    out_auto = tmp_path / "out_auto"
    try:
        with H.replay_context():
            monkeypatch.setattr("core.foundation.resources.process_available_cpus", lambda: 16)
            monkeypatch.setattr("core.pose.pair_extract.process_available_cpus", lambda: 16)
            monkeypatch.setattr("core.foundation.memory.available_memory_gb", lambda: 12.0)
            monkeypatch.setattr("core.pose.pair_extract.available_memory_gb", lambda: 12.0)

            for out_dir, extra in ((out_w1, ["--workers", "1"]), (out_auto, [])):
                monkeypatch.setattr(
                    sys,
                    "argv",
                    [
                        "batch_dual_compare.py",
                        "--standard_dir",
                        str(std_dir),
                        "--student_dir",
                        str(stu_dir),
                        "--out_dir",
                        str(out_dir),
                        "--paired",
                        "--pose",
                        "full",
                        "--rules",
                        "--rule-action",
                        "stance",
                        "--error-analysis",
                        *extra,
                    ],
                )
                batch_dual_compare.main()

            for fname in ("compare_results.csv", "error_rules.csv", "error_joints.csv"):
                assert (out_w1 / fname).read_bytes() == (out_auto / fname).read_bytes()
            assert _normalize_jsonl(out_w1 / "compare_results.jsonl", out_w1) == _normalize_jsonl(
                out_auto / "compare_results.jsonl", out_auto
            )
    finally:
        H.clear_registry()

    # Windows 反斜杠路径 JSONL 归一化（绝不依赖脆弱 .replace(str(out_dir))）
    win_a = tmp_path / "win_a.jsonl"
    win_b = tmp_path / "win_b.jsonl"
    root_a = r"C:\bench\run_d"
    root_b = r"C:\bench\run_p"
    batch_dual_compare.write_pose33_jsonl(
        win_a,
        [
            (
                {
                    "front_template_path": f"{root_a}\\templates\\standard_front_full.npz",
                    "side_template_path": f"{root_a}\\templates\\standard_side_full.npz",
                    "combined_percent": 88,
                },
                {},
                [],
                [],
                {"student_id": "S01"},
                [],
            )
        ],
    )
    batch_dual_compare.write_pose33_jsonl(
        win_b,
        [
            (
                {
                    "front_template_path": f"{root_b}\\templates\\standard_front_full.npz",
                    "side_template_path": f"{root_b}\\templates\\standard_side_full.npz",
                    "combined_percent": 88,
                },
                {},
                [],
                [],
                {"student_id": "S01"},
                [],
            )
        ],
    )
    assert _normalize_jsonl(win_a, root_a) == _normalize_jsonl(win_b, root_b)


def test_body_core_batch_accepts_default_workers_none_and_single_stream_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """body_core 通道未显式指定 --workers（None）时正常按单流统一预算执行。"""
    from core import evaluation, services
    from core.pose import backends

    budget = resolve_batch_budget(
        paired_mode=False, requested_workers=None, cpu_count=4, available_gb=8.0
    )
    assert (budget.max_tasks, budget.parallel_views, budget.max_streams) == (4, 1, 4)

    sdir = tmp_path / "stu"
    sdir.mkdir()
    (sdir / "v1.mp4").write_bytes(b"v1")
    out_dir = tmp_path / "out_bc"

    def fake_tpl(_video, *, out_path, **_kw):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            features=np.zeros((2, 12, 2), dtype=np.float32),
            meta=np.array({"backend": "mediapipe", "pose_variant": "full"}, dtype=object),
        )
        return Path(out_path)

    monkeypatch.setattr(services, "create_body_core_template", fake_tpl)
    monkeypatch.setattr(
        backends,
        "extract_body_core_features",
        lambda _v, **_kw: (np.zeros((3, 12, 2), dtype=np.float32), 30.0, {}),
    )
    monkeypatch.setattr(
        evaluation,
        "match_body_core_template",
        lambda tpl, v, **_kw: SimpleNamespace(
            template_path=Path(tpl),
            video_path=Path(v),
            backend="mediapipe",
            feature_layout="body_core_v1",
            start_frame=0,
            end_frame=1,
            cost=0.5,
            avg_cost=0.25,
            score=0.8,
            calibration_status="unvalidated",
            valid_frame_ratio=1.0,
            review_required=False,
            multi_person_detected=False,
            max_persons=1,
            multi_person_frames=0,
            multi_person_gate_source="",
        ),
    )

    body_core_compare.run_body_core_batch(
        args=SimpleNamespace(pose="full", rules=False, workers=None),
        backend="mediapipe",
        front_video=tmp_path / "f.mp4",
        side_video=tmp_path / "s.mp4",
        student_dir=sdir,
        out_dir=out_dir,
    )
    rows = list(csv.DictReader((out_dir / "compare_results.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 1 and Path(rows[0]["video"]).name == "v1.mp4"


# --------------------------------------------------------------------------- #
# 3) 红队回归：晚退出根因异常不被先退出取消异常吞掉 + 动态前台录像中途开录退让与恢复
# --------------------------------------------------------------------------- #


def test_run_in_order_preserves_late_root_error_over_early_sibling_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """异常任务触发 stop_evt 后若因清理更晚退出，仍必须透传真实根因异常而非先退出的 InterruptedError。"""
    base_threads = threading.active_count()
    started: list[int] = []
    lock = threading.Lock()
    both_running = threading.Barrier(2, timeout=10.0)
    sibling_exited = threading.Event()
    stop_evt = threading.Event()

    def worker(idx: int) -> int:
        with lock:
            started.append(idx)
        both_running.wait()
        if idx == 1:
            try:
                raise ValueError("REAL_ROOT_CAUSE_CORRUPT_VIDEO")
            except BaseException:
                stop_evt.set()
                # 模拟 _pose33_student 退出 pose_cache / 释放引擎耗时，晚于同级退出
                sibling_exited.wait(timeout=10.0)
                time.sleep(0.03)
                raise
        assert stop_evt.wait(timeout=10.0)
        sibling_exited.set()
        raise InterruptedError("批处理任务已取消")

    with pytest.raises(ValueError, match="REAL_ROOT_CAUSE_CORRUPT_VIDEO"):
        run_in_order(list(range(8)), worker, workers=2, stop_evt=stop_evt)
    assert sorted(started) == [0, 1]
    assert threading.active_count() <= base_threads

    # 端到端 batch_dual_compare 回归：同级 S01 先感知 stop_evt 抛 InterruptedError，S02 清理后再抛真实异常
    front, side, sdir = _prepare_paired_stubs(tmp_path, count=6)
    monkeypatch.setattr(batch_dual_compare, "create_template_pair", _fake_template_pair)
    monkeypatch.setattr("core.foundation.resources.process_available_cpus", lambda: 8)
    monkeypatch.setattr("core.pose.pair_extract.process_available_cpus", lambda: 8)
    monkeypatch.setattr("core.foundation.memory.available_memory_gb", lambda: 8.0)
    monkeypatch.setattr("core.pose.pair_extract.available_memory_gb", lambda: 8.0)

    e2e_barrier = threading.Barrier(2, timeout=10.0)
    s01_done = threading.Event()
    seen_students: list[str] = []

    def failing_compare(_scheme, _f_tpl, _s_tpl, *videos, **kw):
        name = Path(videos[0]).name
        with lock:
            seen_students.append(name)
        e2e_barrier.wait()
        evt = kw["stop_evt"]
        if name.startswith("S02"):
            evt.set()
            s01_done.wait(timeout=10.0)
            time.sleep(0.03)
            raise ValueError("REAL_ROOT_CAUSE_S02")
        assert evt.wait(timeout=10.0)
        s01_done.set()
        raise InterruptedError("批处理任务已取消")

    monkeypatch.setattr(batch_dual_compare, "compare_dual", failing_compare)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch_dual_compare.py",
            "--front",
            str(front),
            "--side",
            str(side),
            "--student_dir",
            str(sdir),
            "--out_dir",
            str(tmp_path / "out_late_err"),
            "--paired",
            "--workers",
            "2",
        ],
    )
    with pytest.raises(ValueError, match="REAL_ROOT_CAUSE_S02"):
        batch_dual_compare.main()
    assert sorted(seen_students) == ["S01_front.mp4", "S02_front.mp4"]


@pytest.mark.parametrize(
    ("cpus", "idle_slots", "expect_rec_single_parallel", "expect_idle_dt"),
    [(22, 4, True, 2), (4, 2, False, 1)],
)
def test_batch_dynamic_foreground_recording_throttles_midflight_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpus: int,
    idle_slots: int,
    expect_rec_single_parallel: bool,
    expect_idle_dt: int,
) -> None:
    """空闲启动高并发 -> 中途前台开录立即收敛在途学员 <=1、下调 decode_threads=1 并压低视角并发 -> 录完恢复。"""
    n_students = idle_slots + 4
    front, side, sdir = _prepare_paired_stubs(tmp_path, count=n_students)
    monkeypatch.setattr(batch_dual_compare, "create_template_pair", _fake_template_pair)
    monkeypatch.setattr("core.foundation.resources.process_available_cpus", lambda: cpus)
    monkeypatch.setattr("core.pose.pair_extract.process_available_cpus", lambda: cpus)
    monkeypatch.setattr("core.foundation.memory.available_memory_gb", lambda: 15.0)
    monkeypatch.setattr("core.pose.pair_extract.available_memory_gb", lambda: 15.0)

    recording = [False]
    lock = threading.Lock()
    active = 0
    max_active_by_phase = {"idle": 0, "recording": 0, "resumed": 0}
    idle_start_barrier = threading.Barrier(idle_slots, timeout=10.0)
    idle_rec_barrier = threading.Barrier(idle_slots, timeout=10.0)
    midflight_parallel_under_rec: list[bool] = []
    rec_started_records: list[tuple[int, bool]] = []
    resumed_barrier = threading.Barrier(2, timeout=10.0)
    resumed_dts: list[int] = []
    rec_count = [0]

    def fake_compare(_scheme, f_tpl, s_tpl, *videos, **kw):
        nonlocal active
        sid_num = int(Path(videos[0]).name[1:3])
        dt = int(kw["decode_threads"])
        parallel_fn = kw["parallel"]
        assert callable(parallel_fn)
        is_rec_start = recording[0]
        if sid_num <= idle_slots:
            phase = "idle"
        elif is_rec_start:
            phase = "recording"
        else:
            phase = "resumed"

        with lock:
            active += 1
            max_active_by_phase[phase] = max(max_active_by_phase[phase], active)
        try:
            if phase == "idle":
                assert dt == expect_idle_dt
                assert parallel_fn() is True
                if idle_start_barrier.wait() == 0:
                    recording[0] = True
                # 二次同步确保全部在途学员均观察到中途开录态：此时在途 >1 必经闸门退回单视角
                idle_rec_barrier.wait()
                midflight_parallel_under_rec.append(bool(parallel_fn()))
                time.sleep(0.02)
            elif phase == "recording":
                with lock:
                    rec_started_records.append((dt, bool(parallel_fn())))
                    rec_count[0] += 1
                    turn_off = rec_count[0] >= 2
                time.sleep(0.02)
                if turn_off:
                    with lock:
                        recording[0] = False
            else:
                with lock:
                    resumed_dts.append(dt)
                assert parallel_fn() is True
                if sid_num <= idle_slots + 4:
                    resumed_barrier.wait()
            return _dummy_dual_result(f_tpl, s_tpl, Path(videos[0]), 0.80)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(batch_dual_compare, "compare_dual", fake_compare)
    out_dir = tmp_path / f"out_dyn_{cpus}c"
    out_dir.mkdir()
    (out_dir / "templates").mkdir()
    (out_dir / "skeleton").mkdir()
    args = SimpleNamespace(
        pose="full",
        paired=True,
        export_raw=False,
        rules=False,
        rule_action="stance",
        rule_stance="left",
        error_analysis=False,
        workers=None,
        foreground_recording=False,
    )
    batch_dual_compare.run_pose33_batch(
        args, front, side, sdir, out_dir, foreground_recording=lambda: recording[0]
    )

    assert max_active_by_phase["idle"] == idle_slots
    assert midflight_parallel_under_rec == [False] * idle_slots
    assert max_active_by_phase["recording"] == 1
    assert len(rec_started_records) == 2
    assert all(dt == 1 and p is expect_rec_single_parallel for dt, p in rec_started_records)
    assert max_active_by_phase["resumed"] == 2
    assert resumed_dts == [expect_idle_dt, expect_idle_dt]
    rows = list(csv.DictReader((out_dir / "compare_results.csv").open(encoding="utf-8-sig")))
    assert [r["video"] for r in rows] == [f"S{i:02d}" for i in range(1, n_students + 1)]


@pytest.mark.parametrize("workers", [1, 2])
def test_cancel_during_last_item_aborts_and_cleans_staging_for_serial_and_parallel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """末位项执行期间置位 stop_evt 时，串行（workers=1）与并行（workers>=2）一致取消且清理暂存。"""
    stop_evt = threading.Event()

    def last_triggers_cancel(idx: int) -> int:
        if idx == 2:
            stop_evt.set()
        return idx

    with pytest.raises(InterruptedError):
        run_in_order([0, 1, 2], last_triggers_cancel, workers=workers, stop_evt=stop_evt)

    front = tmp_path / f"std_f_{workers}.mp4"
    side = tmp_path / f"std_s_{workers}.mp4"
    front.write_bytes(b"f")
    side.write_bytes(b"s")
    sdir = tmp_path / f"stu_{workers}"
    sdir.mkdir()
    (sdir / "a.mp4").write_bytes(b"a")
    (sdir / "b.mp4").write_bytes(b"b")
    out_dir = tmp_path / f"out_{workers}"
    (out_dir / "templates").mkdir(parents=True)
    (out_dir / "skeleton").mkdir(parents=True)

    batch_stop = threading.Event()
    monkeypatch.setattr(batch_dual_compare, "create_template_pair", _fake_template_pair)
    monkeypatch.setattr(
        batch_dual_compare,
        "compare_dual",
        lambda _s, ft, st, v, **_kw: _dummy_dual_result(ft, st, Path(v), 0.8),
    )

    def fake_extract_raw(video, **_kw):
        import numpy as np

        if Path(video).name == "b.mp4":
            batch_stop.set()
        return np.zeros((4, 33, 4), dtype=np.float32), {"video": str(video)}

    monkeypatch.setattr(batch_dual_compare, "extract_pose_raw", fake_extract_raw)
    args = SimpleNamespace(
        pose="full",
        paired=False,
        export_raw=True,
        rules=False,
        rule_action="stance",
        rule_stance="left",
        error_analysis=False,
        workers=workers,
        foreground_recording=False,
    )
    with pytest.raises(InterruptedError):
        batch_dual_compare.run_pose33_batch(args, front, side, sdir, out_dir, stop_evt=batch_stop)
    assert not (out_dir / "compare_results.csv").exists()
    assert not (out_dir / "compare_results.jsonl").exists()
    assert list((out_dir / "skeleton").iterdir()) == []
