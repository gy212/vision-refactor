# -*- coding: utf-8 -*-
"""双路模板建库与批处理姿态提取复用回归测试（Issue #90）。

覆盖：
1. ``create_template_pair`` 真并发提点、低预算/``parallel=False`` 顺序回退、``out_paths``+``auto_crop``
   与单路建模逐字节等价、同源文件/硬链接单次推理与取消/非法区间快速失败；
2. ``batch_dual_compare`` 在 ``--export_raw``（1/2 线程）与 ``--paired`` 下零额外推理、模板/raw/CSV/JSONL
   无损一致、单任务完成即释放 ``PoseSequence`` 内存、同源文件/空区间/同名文件并发确定性覆盖、遇错/取消全清理。
"""

from __future__ import annotations

import csv
import gc
import json
import os
import sys
import threading
import time
import weakref
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from batch import batch_dual_compare  # noqa: E402
from batch.raw_skeleton_staging import RawSkeletonStager, stage_student_raw  # noqa: E402
from core.pose import extract as extract_mod  # noqa: E402
from core.pose import extract_pose_raw, pose_cache  # noqa: E402
from core.services import create_template_from_video, create_template_pair  # noqa: E402
from tests import golden_harness as H  # noqa: E402

FIX_DIR = Path(__file__).resolve().parent / "fixtures" / "pose33_v3"


def _load_raw(name: str) -> np.ndarray:
    return np.asarray(np.load(FIX_DIR / name, allow_pickle=True)["landmarks"], dtype=np.float32)


def _compare_meta_exact(a: dict, b: dict) -> None:
    assert set(a.keys()) == set(b.keys())
    for key in sorted(a):
        va, vb = a[key], b[key]
        if isinstance(va, np.ndarray) or isinstance(vb, np.ndarray):
            aa, ab = np.asarray(va), np.asarray(vb)
            assert aa.dtype == ab.dtype and aa.shape == ab.shape and aa.tobytes() == ab.tobytes()
        elif isinstance(va, dict) and isinstance(vb, dict):
            _compare_meta_exact(va, vb)
        else:
            assert va == vb


def _relative_template_posix(raw_path: str, out_dir: Path | str) -> str:
    """把模板路径归一化为相对输出根目录的 POSIX 路径，兼容 Windows 反斜杠转义并校验归属目录。"""
    root_text = str(out_dir)
    is_win = (
        "\\" in raw_path
        or "\\" in root_text
        or (len(root_text) >= 2 and root_text[1] == ":")
        or (len(raw_path) >= 2 and raw_path[1] == ":")
    )
    if is_win:
        rel = PureWindowsPath(raw_path).relative_to(PureWindowsPath(root_text))
    else:
        rel = PurePosixPath(raw_path).relative_to(PurePosixPath(root_text))
    return rel.as_posix()


def _normalize_jsonl_records(jsonl_text: str, out_dir: Path | str) -> list[dict]:
    """逐行解析 JSONL，仅把正/侧模板路径转为相对各自输出根目录的 POSIX 路径，保留其余字段与顺序。"""
    records: list[dict] = []
    for line in jsonl_text.splitlines():
        rec = json.loads(line)
        for key in ("front_template_path", "side_template_path"):
            rec[key] = _relative_template_posix(str(rec[key]), out_dir)
        records.append(rec)
    return records


def _compare_npz_exact(path_a: Path, path_b: Path) -> None:
    with np.load(path_a, allow_pickle=True) as da, np.load(path_b, allow_pickle=True) as db:
        assert sorted(da.files) == sorted(db.files)
        for key in sorted(da.files):
            if key == "meta":
                _compare_meta_exact(dict(da["meta"].item()), dict(db["meta"].item()))
            else:
                aa, ab = da[key], db[key]
                assert (
                    aa.dtype == ab.dtype and aa.shape == ab.shape and aa.tobytes() == ab.tobytes()
                )


def _install_infer_counter(mp: pytest.MonkeyPatch, *, barrier_count: int = 0) -> dict[str, int]:
    """统计底层 ``infer()`` 与引擎构造次数；可选首帧栅栏证明真双路并发。"""
    stats = {"created": 0, "infer": 0, "active": 0, "max_active": 0}
    lock = threading.Lock()
    barrier = threading.Barrier(barrier_count, timeout=3.0) if barrier_count >= 2 else None
    orig_create = extract_mod.create_engine

    def tracked(spec, **kw):
        with lock:
            stats["created"] += 1
        pipe = orig_create(spec, **kw)
        orig_infer = pipe.infer
        first = [True]

        def wrapped(frame, **kwargs):
            with lock:
                stats["infer"] += 1
                stats["active"] += 1
                stats["max_active"] = max(stats["max_active"], stats["active"])
            try:
                if barrier is not None and first[0]:
                    first[0] = False
                    barrier.wait()
                return orig_infer(frame, **kwargs)
            finally:
                with lock:
                    stats["active"] -= 1

        pipe.infer = wrapped
        return pipe

    mp.setattr(extract_mod, "create_engine", tracked)
    return stats


# --------------------------------------------------------------------------- #
# 1) create_template_pair：并发/串行等价、低资源回退、同源单推、取消与快败
# --------------------------------------------------------------------------- #


def test_create_template_pair_parallel_matches_serial_and_single_auto_crop(tmp_path: Path) -> None:
    front_raw = _load_raw("front_src_raw.npz")
    side_raw = _load_raw("side_src_raw.npz")
    f_vid = tmp_path / "front.mp4"
    s_vid = tmp_path / "side.mp4"
    f_vid.write_bytes(b"f")
    s_vid.write_bytes(b"s")

    H.clear_registry()
    H.register_video(f_vid, front_raw, fps=30.0)
    H.register_video(s_vid, side_raw, fps=30.0)
    try:
        with H.replay_context():
            serial_res = create_template_pair(
                {"front": f_vid, "side": s_vid},
                action_name="直拳",
                frame_ranges={"front": (10, 50), "side": (12, 48)},
                out_dir=tmp_path / "serial",
                pose_variant="full",
                parallel=False,
            )
            with pytest.MonkeyPatch.context() as mp:
                stats = _install_infer_counter(mp, barrier_count=2)
                parallel_res = create_template_pair(
                    {"front": f_vid, "side": s_vid},
                    action_name="直拳",
                    frame_ranges={"front": (10, 50), "side": (12, 48)},
                    out_dir=tmp_path / "parallel",
                    pose_variant="full",
                    parallel=True,
                )

            assert stats["max_active"] == 2
            assert stats["created"] == 2
            assert stats["infer"] == len(front_raw) + len(side_raw)
            for s_item, p_item in zip(serial_res, parallel_res):
                _compare_npz_exact(s_item.path, p_item.path)

            # out_paths + auto_crop=True 与逐路 create_template_from_video 逐字节等价
            single_f = create_template_from_video(
                f_vid, pose_variant="full", out_path=tmp_path / "single" / "std_f.npz"
            )
            single_s = create_template_from_video(
                s_vid, pose_variant="full", out_path=tmp_path / "single" / "std_s.npz"
            )
            pair_auto = create_template_pair(
                {"front": f_vid, "side": s_vid},
                out_paths={
                    "front": tmp_path / "pair_auto" / "std_f.npz",
                    "side": tmp_path / "pair_auto" / "std_s.npz",
                },
                pose_variant="full",
                auto_crop=True,
                parallel=True,
            )
            by_view = {item.view: item.path for item in pair_auto}
            _compare_npz_exact(single_f, by_view["front"])
            _compare_npz_exact(single_s, by_view["side"])
    finally:
        H.clear_registry()


def test_create_template_pair_falls_back_sequential_on_low_memory_budget(tmp_path: Path) -> None:
    front_raw = _load_raw("front_src_raw.npz")[:40]
    side_raw = _load_raw("side_src_raw.npz")[:40]
    f_vid = tmp_path / "f.mp4"
    s_vid = tmp_path / "s.mp4"
    f_vid.write_bytes(b"f")
    s_vid.write_bytes(b"s")

    H.clear_registry()
    H.register_video(f_vid, front_raw, fps=30.0)
    H.register_video(s_vid, side_raw, fps=30.0)
    try:
        with H.replay_context(), pytest.MonkeyPatch.context() as mp:
            mp.setattr("core.pose.pair_extract.available_memory_gb", lambda: 0.3)
            stats = _install_infer_counter(mp)
            results = create_template_pair(
                {"front": f_vid, "side": s_vid},
                action_name="直拳",
                out_dir=tmp_path / "low_mem",
                pose_variant="full",
            )
            assert len(results) == 2
            assert stats["max_active"] == 1
            assert stats["created"] == 2
            assert stats["infer"] == 80
    finally:
        H.clear_registry()


def test_create_template_pair_same_source_and_hardlink_infers_once(tmp_path: Path) -> None:
    raw = _load_raw("front_src_raw.npz")[:60]
    src = tmp_path / "same.mp4"
    hard = tmp_path / "same_hard.mp4"
    src.write_bytes(b"same-video")
    os.link(src, hard)

    H.clear_registry()
    H.register_video(src, raw, fps=30.0)
    H.register_video(hard, raw, fps=30.0)
    try:
        with H.replay_context(), pytest.MonkeyPatch.context() as mp:
            stats = _install_infer_counter(mp)
            results = create_template_pair(
                {"front": src, "side": hard},
                action_name="直拳",
                frame_ranges={"front": (0, 29), "side": (20, 59)},
                out_dir=tmp_path / "out",
                pose_variant="full",
                parallel=True,
            )
            assert stats["created"] == 1
            assert stats["infer"] == 60
            by_view = {item.view: item for item in results}
            assert (by_view["front"].start_frame, by_view["front"].end_frame) == (0, 29)
            assert (by_view["side"].start_frame, by_view["side"].end_frame) == (20, 59)
            with np.load(by_view["side"].path, allow_pickle=True) as data:
                assert dict(data["meta"].item())["video"] == str(hard)
    finally:
        H.clear_registry()


def test_create_template_pair_cancel_and_invalid_inputs_fast_fail(tmp_path: Path) -> None:
    raw = _load_raw("front_src_raw.npz")[:40]
    f_vid = tmp_path / "f.mp4"
    s_vid = tmp_path / "s.mp4"
    f_vid.write_bytes(b"f")
    s_vid.write_bytes(b"s")

    H.clear_registry()
    H.register_video(f_vid, raw, fps=30.0)
    H.register_video(s_vid, raw, fps=30.0)
    try:
        with H.replay_context(), pytest.MonkeyPatch.context() as mp:
            stats = _install_infer_counter(mp)
            # 1) 非法区间、重复目标路径、错配视角在提点前快速失败
            with pytest.raises(ValueError, match="帧区间无效"):
                create_template_pair(
                    {"front": f_vid, "side": s_vid},
                    action_name="直拳",
                    frame_ranges={"front": (25, 10)},
                    out_dir=tmp_path / "bad1",
                )
            with pytest.raises(ValueError, match="同一模板路径"):
                same_out = tmp_path / "dup.npz"
                create_template_pair(
                    {"front": f_vid, "side": s_vid},
                    out_paths={"front": same_out, "side": same_out},
                )
            with pytest.raises(ValueError, match="不一致"):
                create_template_pair(
                    {"front": f_vid, "side": s_vid},
                    out_paths={"front": tmp_path / "only_f.npz"},
                )
            # 2) 预先取消：零引擎构造、零产物
            stop = threading.Event()
            stop.set()
            with pytest.raises(InterruptedError, match="已取消"):
                create_template_pair(
                    {"front": f_vid, "side": s_vid},
                    action_name="直拳",
                    out_dir=tmp_path / "pre_cancel",
                    stop_evt=stop,
                )
            assert stats["created"] == 0

            # 3) 提点中途取消：立即终止且无残留文件
            mid_stop = threading.Event()
            orig_create = extract_mod.create_engine

            def cancel_after_first(spec, **kw):
                pipe = orig_create(spec, **kw)
                orig_infer = pipe.infer

                def wrapped(frame, **kwargs):
                    mid_stop.set()
                    return orig_infer(frame, **kwargs)

                pipe.infer = wrapped
                return pipe

            mp.setattr(extract_mod, "create_engine", cancel_after_first)
            cancel_dir = tmp_path / "mid_cancel"
            with pytest.raises(InterruptedError, match="已取消"):
                create_template_pair(
                    {"front": f_vid, "side": s_vid},
                    action_name="直拳",
                    out_dir=cancel_dir,
                    parallel=True,
                    stop_evt=mid_stop,
                )
            assert not list(cancel_dir.glob("*")) if cancel_dir.exists() else True
    finally:
        H.clear_registry()


# --------------------------------------------------------------------------- #
# 2) batch_dual_compare：零额外推理、逐任务释放、同源/空区间/同名/错误与取消
# --------------------------------------------------------------------------- #


def _prepare_batch_fixture_dirs(tmp_path: Path) -> tuple[Path, Path, dict[str, np.ndarray]]:
    std_dir = tmp_path / "std"
    stu_dir = tmp_path / "stu"
    std_dir.mkdir()
    stu_dir.mkdir()
    raws = {
        "std_front": _load_raw("front_src_raw.npz"),
        "std_side": _load_raw("side_src_raw.npz"),
        "stu_a": _load_raw("student_raw.npz"),
        "stu_b": _load_raw("student_raw.npz"),
    }
    paths = {
        "std_front": std_dir / "标准_front.mp4",
        "std_side": std_dir / "标准_side.mp4",
        "stu_a": stu_dir / "a_stu.mp4",
        "stu_b": stu_dir / "b_stu.mp4",
    }
    for key, path in paths.items():
        path.write_bytes(key.encode("ascii"))
        H.register_video(path, raws[key], fps=30.0)
    return std_dir, stu_dir, raws


def test_batch_raw_export_zero_extra_infer_and_exact_parity_across_workers(tmp_path: Path) -> None:
    H.clear_registry()
    std_dir, stu_dir, raws = _prepare_batch_fixture_dirs(tmp_path)
    expected_infer = sum(len(arr) for arr in raws.values())
    try:
        with H.replay_context():
            out_w1 = tmp_path / "out_w1"
            out_w2 = tmp_path / "out_w2"
            for workers, out_dir in ((1, out_w1), (2, out_w2)):
                with pytest.MonkeyPatch.context() as mp:
                    stats = _install_infer_counter(mp)
                    mp.setattr(
                        sys,
                        "argv",
                        [
                            "batch_dual_compare.py",
                            "--standard_dir",
                            str(std_dir),
                            "--student_dir",
                            str(stu_dir),
                            "--pose",
                            "full",
                            "--rules",
                            "--rule-action",
                            "stance",
                            "--error-analysis",
                            "--workers",
                            str(workers),
                            "--export_raw",
                            "--out_dir",
                            str(out_dir),
                        ],
                    )
                    batch_dual_compare.main()
                    # 标准双路 + 两学员各仅推理一次，导出 6 份 raw 零额外推理
                    assert stats["infer"] == expected_infer
                    assert not list((out_dir / "skeleton").glob("*.tmp"))

            # 1 线程与 2 线程产物逐字节/归一化一致（逐行解析 JSON，避免 Windows 反斜杠转义失配）
            for name in ("compare_results.csv", "error_rules.csv", "error_joints.csv"):
                assert (out_w1 / name).read_bytes() == (out_w2 / name).read_bytes()
            recs_w1 = _normalize_jsonl_records(
                (out_w1 / "compare_results.jsonl").read_text(encoding="utf-8"), out_w1
            )
            recs_w2 = _normalize_jsonl_records(
                (out_w2 / "compare_results.jsonl").read_text(encoding="utf-8"), out_w2
            )
            assert recs_w1 == recs_w2
            assert recs_w1[0]["front_template_path"] == "templates/standard_front_full.npz"
            assert recs_w1[0]["side_template_path"] == "templates/standard_side_full.npz"
            for sub in ("templates", "skeleton"):
                files1 = sorted(p.name for p in (out_w1 / sub).glob("*.npz"))
                files2 = sorted(p.name for p in (out_w2 / sub).glob("*.npz"))
                assert files1 == files2 and len(files1) >= 2
                for fname in files1:
                    _compare_npz_exact(out_w1 / sub / fname, out_w2 / sub / fname)

            # 与独立全新 extract_pose_raw 基线逐字节核对（含 valid_mask 与 segment_kind）
            fresh_std_arr, fresh_std_meta = extract_pose_raw(
                std_dir / "标准_front.mp4", pose_variant="full"
            )
            with np.load(
                out_w2 / "skeleton" / "standard_front_raw_full.npz", allow_pickle=True
            ) as d:
                assert d["landmarks"].tobytes() == fresh_std_arr.tobytes()
                _compare_meta_exact(dict(d["meta"].item()), fresh_std_meta)

            first_rec = json.loads(
                (out_w2 / "compare_results.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            f_seg = first_rec["front_segment"]
            fresh_stu_arr, fresh_stu_meta = extract_pose_raw(
                stu_dir / "a_stu.mp4",
                pose_variant="full",
                start_frame=int(f_seg[0]),
                end_frame=int(f_seg[1]),
            )
            fresh_stu_meta["segment_kind"] = "front"
            with np.load(out_w2 / "skeleton" / "a_stu_front_raw_full.npz", allow_pickle=True) as d:
                assert d["landmarks"].tobytes() == fresh_stu_arr.tobytes()
                _compare_meta_exact(dict(d["meta"].item()), fresh_stu_meta)
    finally:
        H.clear_registry()


def test_batch_releases_pose_sequences_per_task_even_under_outer_pose_cache(tmp_path: Path) -> None:
    """标准对结束即释放、每个学员结束即释放，外层存在 pose_cache 时也不得累积成全批缓存。"""
    H.clear_registry()
    std_dir, stu_dir, _raws = _prepare_batch_fixture_dirs(tmp_path)
    orig_extract = extract_mod.extract_sequential
    seen_refs: list[tuple[str, weakref.ref]] = []
    alive_at_next_start: list[tuple[str, int]] = []

    def spy_sequential(video, *args, **kwargs):
        gc.collect()
        if seen_refs and Path(video).parent == stu_dir:
            alive = sum(1 for _name, ref in seen_refs if ref() is not None)
            alive_at_next_start.append((Path(video).name, alive))
        seq, eof = orig_extract(video, *args, **kwargs)
        seen_refs.append((Path(video).name, weakref.ref(seq)))
        return seq, eof

    try:
        with H.replay_context(), pytest.MonkeyPatch.context() as mp:
            mp.setattr(extract_mod, "extract_sequential", spy_sequential)
            mp.setattr("core.pose.pair_extract.extract_sequential", spy_sequential)
            mp.setattr(
                sys,
                "argv",
                [
                    "batch_dual_compare.py",
                    "--standard_dir",
                    str(std_dir),
                    "--student_dir",
                    str(stu_dir),
                    "--pose",
                    "full",
                    "--workers",
                    "1",
                    "--export_raw",
                    "--out_dir",
                    str(tmp_path / "out_mem"),
                ],
            )
            with pose_cache():
                batch_dual_compare.main()
                gc.collect()
                # 即使外层包裹 pose_cache，标准和所有学员序列均已释放（0 残留）
                assert sum(1 for _name, ref in seen_refs if ref() is not None) == 0
            # 启动 a_stu 时标准序列已释放，启动 b_stu 时 a_stu 序列已释放
            assert alive_at_next_start == [("a_stu.mp4", 0), ("b_stu.mp4", 0)]
    finally:
        H.clear_registry()


def test_batch_same_source_empty_segment_and_duplicate_stems_are_deterministic(
    tmp_path: Path,
) -> None:
    """同源文件单推、短片空区间跳过、以及同名输出（含与 standard 同名）在并发下严格按输入顺序覆盖。"""
    H.clear_registry()
    std_dir = tmp_path / "std"
    stu_dir = tmp_path / "stu"
    std_dir.mkdir()
    stu_dir.mkdir()

    std_raw = _load_raw("front_src_raw.npz")
    stu_raw_avi = _load_raw("student_raw.npz")
    stu_raw_mp4 = _load_raw("student_raw.npz").copy()
    stu_raw_mp4[:, 0, 0] += 0.05  # 区分 alice.mp4 与 alice.avi
    short_raw = _load_raw("student_raw.npz")[:6]  # < 10 帧，不切段 -> front/side_segment 为 None

    std_front = std_dir / "same.mp4"
    std_front.write_bytes(b"std-same")
    std_side = std_dir / "same_link.mp4"
    std_side.symlink_to(std_front)

    alice_avi = stu_dir / "alice.avi"
    alice_mp4 = stu_dir / "alice.mp4"
    short_vid = stu_dir / "tiny.mp4"
    std_named = stu_dir / "standard.mp4"
    for p, arr in (
        (std_front, std_raw),
        (std_side, std_raw),
        (alice_avi, stu_raw_avi),
        (alice_mp4, stu_raw_mp4),
        (short_vid, short_raw),
        (std_named, stu_raw_mp4),
    ):
        if not p.exists():
            p.write_bytes(p.name.encode("ascii"))
        H.register_video(p, arr, fps=30.0)

    try:
        with H.replay_context(), pytest.MonkeyPatch.context() as mp:
            orig_compare = batch_dual_compare.compare_dual

            def slow_avi(scheme, f_tpl, s_tpl, *videos, **kw):
                # 故意让输入在前的 alice.avi 更晚完成，检验并发下不会反客为主覆盖 alice.mp4
                if Path(videos[0]).name == "alice.avi":
                    time.sleep(0.08)
                return orig_compare(scheme, f_tpl, s_tpl, *videos, **kw)

            stats = _install_infer_counter(mp)
            mp.setattr(batch_dual_compare, "compare_dual", slow_avi)
            out_dir = tmp_path / "out_edge"
            mp.setattr(
                sys,
                "argv",
                [
                    "batch_dual_compare.py",
                    "--front",
                    str(std_front),
                    "--side",
                    str(std_side),
                    "--student_dir",
                    str(stu_dir),
                    "--pose",
                    "full",
                    "--workers",
                    "2",
                    "--export_raw",
                    "--out_dir",
                    str(out_dir),
                ],
            )
            batch_dual_compare.main()

            # 标准正侧同源只推 1 次 + 4 学员各 1 次，0 额外 raw 推理
            expected = (
                len(std_raw)
                + len(stu_raw_avi)
                + len(stu_raw_mp4)
                + len(short_raw)
                + len(stu_raw_mp4)
            )
            assert stats["infer"] == expected
            # 短片空区间不生成 raw 文件，不崩溃
            assert not (out_dir / "skeleton" / "tiny_front_raw_full.npz").exists()
            assert not (out_dir / "skeleton" / "tiny_side_raw_full.npz").exists()
            # 同名 alice.avi vs alice.mp4：输入顺序在后的 alice.mp4 胜出且文件完好
            with np.load(out_dir / "skeleton" / "alice_front_raw_full.npz", allow_pickle=True) as d:
                assert Path(dict(d["meta"].item())["video"]).name == "alice.mp4"
            # 学生 standard.mp4 覆盖标准 standard_front_raw_full.npz（与旧串行顺序一致）
            with np.load(
                out_dir / "skeleton" / "standard_front_raw_full.npz", allow_pickle=True
            ) as d:
                meta = dict(d["meta"].item())
                assert Path(meta["video"]).name == "standard.mp4"
                assert meta["segment_kind"] == "front"
            # CSV 与 JSONL 保持精确输入顺序
            rows = list(
                csv.DictReader((out_dir / "compare_results.csv").open(encoding="utf-8-sig"))
            )
            assert [Path(r["video"]).name for r in rows] == [
                "alice.avi",
                "alice.mp4",
                "standard.mp4",
                "tiny.mp4",
            ]
            assert not list((out_dir / "skeleton").glob("*.tmp"))
    finally:
        H.clear_registry()


def test_batch_error_and_cancel_mid_batch_clean_staged_files_and_stage_empty_ranges(
    tmp_path: Path,
) -> None:
    """并发遇错/取消时清理全部临时暂存且不留半截成品；空/倒置区间安全跳过。"""
    # 1) stage_student_raw 跳过 None、空元组、倒置与负区间
    stager = RawSkeletonStager(tmp_path / "skel_unit")
    fake_res = SimpleNamespace(
        video_path=tmp_path / "v.mp4", front_segment=(10, 5), side_segment=(-3, -1)
    )
    assert (
        stage_student_raw(
            fake_res,
            "full",
            stager,
            extract_raw=lambda *_a, **_k: pytest.fail("空/倒置区间不应提取"),
        )
        == []
    )

    # 2) 并发批处理中途出错 / 取消均不留 .npz 与 .tmp，且触发同级停止
    H.clear_registry()
    std_dir, stu_dir, _raws = _prepare_batch_fixture_dirs(tmp_path)
    (stu_dir / "c_stu.mp4").write_bytes(b"stu_c")
    H.register_video(stu_dir / "c_stu.mp4", _load_raw("student_raw.npz"), fps=30.0)
    try:
        for exc_cls, msg in ((RuntimeError, "boom-mid-batch"), (InterruptedError, "user-cancel")):
            out_dir = tmp_path / f"out_{exc_cls.__name__}"
            orig_compare = batch_dual_compare.compare_dual
            failed_once = threading.Event()

            def failing_compare(scheme, f_tpl, s_tpl, *videos, **kw):
                name = Path(videos[0]).name
                if name == "b_stu.mp4":
                    failed_once.set()
                    raise exc_cls(msg)
                if name == "a_stu.mp4":
                    failed_once.wait(timeout=1.0)
                return orig_compare(scheme, f_tpl, s_tpl, *videos, **kw)

            with H.replay_context(), pytest.MonkeyPatch.context() as mp:
                mp.setattr(batch_dual_compare, "compare_dual", failing_compare)
                mp.setattr(
                    sys,
                    "argv",
                    [
                        "batch_dual_compare.py",
                        "--standard_dir",
                        str(std_dir),
                        "--student_dir",
                        str(stu_dir),
                        "--pose",
                        "full",
                        "--workers",
                        "2",
                        "--export_raw",
                        "--out_dir",
                        str(out_dir),
                    ],
                )
                with pytest.raises(exc_cls, match=msg):
                    batch_dual_compare.main()
            assert not list((out_dir / "skeleton").glob("*"))
            assert not (out_dir / "compare_results.csv").exists()
    finally:
        H.clear_registry()


def test_batch_paired_mode_parallel_standard_templates_and_skips_raw(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--paired 模式并发构建标准双模板、并发比对学员双流并跳过 --export_raw。"""
    H.clear_registry()
    std_dir = tmp_path / "std"
    stu_dir = tmp_path / "stu"
    std_dir.mkdir()
    stu_dir.mkdir()
    f_raw = _load_raw("front_src_raw.npz")
    s_raw = _load_raw("side_src_raw.npz")
    for p, raw in (
        (std_dir / "front.mp4", f_raw),
        (std_dir / "side.mp4", s_raw),
        (stu_dir / "P2_front.mp4", f_raw),
        (stu_dir / "P2_side.mp4", s_raw),
    ):
        p.write_bytes(p.name.encode("ascii"))
        H.register_video(p, raw, fps=30.0)

    out_dir = tmp_path / "out_paired"
    try:
        with H.replay_context(), pytest.MonkeyPatch.context() as mp:
            # 仅在验证 2 线程并发 Barrier 的用例中固定充足 CPU/内存，避免受宿主机低内存波动干扰
            mp.setattr("core.foundation.resources.process_available_cpus", lambda: 8)
            mp.setattr("core.pose.pair_extract.process_available_cpus", lambda: 8)
            mp.setattr("core.foundation.memory.available_memory_gb", lambda: 8.0)
            mp.setattr("core.pose.pair_extract.available_memory_gb", lambda: 8.0)
            stats = _install_infer_counter(mp, barrier_count=2)
            mp.setattr(
                sys,
                "argv",
                [
                    "batch_dual_compare.py",
                    "--standard_dir",
                    str(std_dir),
                    "--student_dir",
                    str(stu_dir),
                    "--pose",
                    "full",
                    "--paired",
                    "--export_raw",
                    "--rules",
                    "--rule-action",
                    "stance",
                    "--out_dir",
                    str(out_dir),
                ],
            )
            batch_dual_compare.main()
            assert stats["max_active"] == 2
            assert stats["infer"] == 2 * (len(f_raw) + len(s_raw))
            assert not list((out_dir / "skeleton").glob("*"))
            assert "--export_raw is not supported in --paired mode" in capsys.readouterr().out
            rows = list(
                csv.DictReader((out_dir / "compare_results.csv").open(encoding="utf-8-sig"))
            )
            assert [r["video"] for r in rows] == ["P2"]
    finally:
        H.clear_registry()


def test_jsonl_normalization_handles_windows_escaped_paths_and_detects_diffs(
    tmp_path: Path,
) -> None:
    """经 write_pose33_jsonl 写出含 Windows 反斜杠路径的 JSONL 时可跨平台归一化且保留差异检测。"""
    root_a = r"C:\tmp\run_out_w1"
    root_b = r"C:\tmp\run_out_w2"

    def _write_case(
        filename: str,
        root: str,
        *,
        front_name: str = "standard_front_full.npz",
        front_seg: tuple[int, int] = (10, 40),
        score: float = 0.85,
    ) -> Path:
        res = {
            "front_template_path": f"{root}\\templates\\{front_name}",
            "side_template_path": f"{root}\\templates\\standard_side_full.npz",
            "video_path": r"C:\data\students\a_stu.mp4",
            "front_score": score,
            "front_segment": list(front_seg),
            "side_segment": [50, 80],
        }
        out = tmp_path / filename
        batch_dual_compare.write_pose33_jsonl(out, [(res, {}, [], [], None, [])])
        return out

    raw_a = _write_case("a.jsonl", root_a).read_text(encoding="utf-8")
    raw_b = _write_case("b.jsonl", root_b).read_text(encoding="utf-8")
    # 确认 JSON 原文确实包含双反斜杠转义（直接 .replace(root_a, ...) 会失效）
    assert r"C:\\tmp\\run_out_w1\\templates\\standard_front_full.npz" in raw_a
    assert raw_a.replace(root_a, "<OUT>") != raw_b.replace(root_b, "<OUT>")

    norm_a = _normalize_jsonl_records(raw_a, root_a)
    norm_b = _normalize_jsonl_records(raw_b, root_b)
    assert norm_a == norm_b
    assert norm_a[0]["front_template_path"] == "templates/standard_front_full.npz"
    assert norm_a[0]["side_template_path"] == "templates/standard_side_full.npz"

    # 改动模板名、匹配区间或分数均能检出差异
    diff_tpl = _write_case("diff_tpl.jsonl", root_b, front_name="standard_front_heavy.npz")
    diff_seg = _write_case("diff_seg.jsonl", root_b, front_seg=(10, 41))
    diff_score = _write_case("diff_score.jsonl", root_b, score=0.84)
    assert _normalize_jsonl_records(diff_tpl.read_text(encoding="utf-8"), root_b) != norm_a
    assert _normalize_jsonl_records(diff_seg.read_text(encoding="utf-8"), root_b) != norm_a
    assert _normalize_jsonl_records(diff_score.read_text(encoding="utf-8"), root_b) != norm_a

    # 模板路径脱离当前输出根目录时必须报错
    escaped = _write_case("escaped.jsonl", r"D:\other_out")
    with pytest.raises(ValueError):
        _normalize_jsonl_records(escaped.read_text(encoding="utf-8"), root_b)
