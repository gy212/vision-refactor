# -*- coding: utf-8 -*-
"""姿态提取作用域缓存、规范文件身份、模板成对提取与批处理直传契约回归（Issue #130）。"""

from __future__ import annotations

import gc
import json
import os
import threading
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from batch import body_core_compare
from batch.backend_options import yolo_batch_meta
from core import evaluation, services
from core.evaluation import load_template
from core.evaluation.scoring import exam_clock
from core.foundation import atomic_io
from core.foundation.tasks import Cancelled, CancelToken
from core.media import DecodeOptions
from core.pose import backends, pair_extract
from core.pose import extract as extract_mod
from core.pose.extract import (
    FORMAL,
    PoseCache,
    current_pose_cache,
    extract_pose_sequence,
    file_cache_key,
    formal_engine,
    pose_cache,
    pose_cache_key,
    same_video_source,
)
from core.pose.pair_extract import extract_pose_pair
from core.pose.sequence import PoseSequence, SourceMeta
from core.pose.validity import DEFAULT_VALID_CONF_THR, MEDIAPIPE_VALIDITY_POLICY
from core.services import templates as services_templates

FIX_DIR = Path(__file__).resolve().parent / "fixtures" / "pose33_v3"


def _write_avi(path: Path, n: int, *, size: tuple[int, int] = (64, 48)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, size)
    assert writer.isOpened()
    try:
        for i in range(n):
            writer.write(np.full((size[1], size[0], 3), (i * 9 + 17) % 256, dtype=np.uint8))
    finally:
        writer.release()
    return path


class _FakePipe:
    def __init__(self, spec: object, tracker: _EngineTracker) -> None:
        self.spec, self.tracker, self.index, self.closed = spec, tracker, 0, False

    def infer(self, frame: np.ndarray, *, timestamp_ms: int) -> tuple[list[SimpleNamespace], None]:
        cur = self.index
        self.index += 1
        self.tracker.record(timestamp_ms, cur)
        if self.tracker.on_infer is not None:
            self.tracker.on_infer(cur, timestamp_ms, frame)
        seed = float(np.mean(frame)) / 1000.0
        lms = [
            SimpleNamespace(x=seed + j * 0.001, y=0.25 + seed, z=0.0, visibility=0.95)
            for j in range(33)
        ]
        return lms, None

    def close(self) -> None:
        self.closed = True


class _EngineTracker:
    def __init__(self, on_infer=None) -> None:
        self.lock, self.calls, self.on_infer = threading.Lock(), [], on_infer

    def record(self, timestamp_ms: int, local_index: int) -> None:
        in_child = current_pose_cache() is None
        with self.lock:
            self.calls.append((threading.get_ident(), timestamp_ms, local_index, in_child))

    def count(self) -> int:
        with self.lock:
            return len(self.calls)

    def reset(self) -> None:
        with self.lock:
            self.calls.clear()

    def factory(self, spec: object, **_kw: object) -> _FakePipe:
        return _FakePipe(spec, self)


def _patch_engines(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _EngineTracker:
    tracker = _EngineTracker()
    monkeypatch.setattr(extract_mod, "default_models_dir", lambda: tmp_path)
    monkeypatch.setattr(extract_mod, "create_engine", tracker.factory)
    return tracker


def _assert_seq_equal(actual: PoseSequence, expected: PoseSequence) -> None:
    for field in ("landmarks", "detected", "decoded", "frame_index", "t_ms", "source_wh"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    assert actual.meta == expected.meta


def _synthetic_sequence(video: Path | str, engine: object, n: int = 36) -> PoseSequence:
    lm = np.zeros((n, 33, 4), dtype=np.float64)
    lm[:, 11, :2], lm[:, 12, :2] = (0.4, 0.3), (0.6, 0.3)
    lm[:, 23, :2], lm[:, 24, :2] = (0.4, 0.6), (0.6, 0.6)
    wave = np.sin(np.linspace(0.0, 2.0 * np.pi, n))[:, None] * 0.08
    joints = (*range(13, 23), *range(25, 33))
    lm[:, joints, 0], lm[:, joints, 1], lm[:, 11:, 3] = 0.5 + wave, 0.6 + wave, 0.95
    ok, idx = np.ones(n, dtype=bool), np.arange(n, dtype=np.int64)
    t_ms = np.rint(idx * (1000.0 / 30.0)).astype(np.int64)
    wh = np.tile(np.array([640, 480], dtype=np.int64), (n, 1))
    head = (str(video), 30.0, 30.0, n, 640, 480, engine, FORMAL.name)
    tail = ("sequential", MEDIAPIPE_VALIDITY_POLICY, DEFAULT_VALID_CONF_THR, n, 1, (640, 480))
    return PoseSequence(lm, ok, ok.copy(), idx, t_ms, wh, SourceMeta(*head, *tail))


def _with_end(end: int | None):
    return replace(FORMAL, decode=replace(FORMAL.decode, end=end))


def _write_bc_tpl(out_path: Path, backend: str, pose_variant: str) -> Path:
    meta = {
        **yolo_batch_meta({"model_name": "fake.pt"}),
        "backend": backend,
        "pose_variant": pose_variant,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path, features=np.zeros((2, 12, 2), np.float32), meta=np.array(meta, object)
    )
    return out_path


def test_prefix_ordering_two_pass_priority_and_negative_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = _write_avi(tmp_path / "clip.avi", 60)
    spec, tracker = formal_engine("full"), _patch_engines(monkeypatch, tmp_path)

    with pose_cache(isolated=True):
        fresh_30 = extract_pose_sequence(video, spec, _with_end(30))
        assert len(fresh_30) == 31 and tracker.count() == 31

    tracker.reset()
    with pose_cache(isolated=True):
        assert len(extract_pose_sequence(video, spec, _with_end(50))) == 51
        tracker.reset()
        prefixed_30 = extract_pose_sequence(video, spec, _with_end(30))
        assert tracker.count() == 0
        _assert_seq_equal(prefixed_30, fresh_30)

    tracker.reset()
    with pose_cache(isolated=True):
        assert len(extract_pose_sequence(video, spec, _with_end(30))) == 31
        tracker.reset()
        assert len(extract_pose_sequence(video, spec, _with_end(50))) == 51
        assert tracker.count() == 51

    # 全量条目在先时，两轮查找仍优先精确命中 end=30 原对象
    tracker.reset()
    with pose_cache(isolated=True):
        full_seq = extract_pose_sequence(video, spec, FORMAL)
        cache = current_pose_cache()
        assert cache is not None
        exact_30 = full_seq.prefix(30)
        cache.store(pose_cache_key(video, spec, FORMAL, 1), exact_30, end=30, reached_eof=False)
        tracker.reset()
        assert extract_pose_sequence(video, spec, _with_end(30)) is exact_30
        assert tracker.count() == 0

    for decode_opts in (
        DecodeOptions(start=2, end=10),
        DecodeOptions(sample_fps=5, end=10),
        DecodeOptions(seek=True, end=10),
        DecodeOptions(max_edge=32, end=10),
    ):
        tracker.reset()
        with pose_cache(isolated=True):
            extract_pose_sequence(video, spec, replace(FORMAL, decode=replace(decode_opts, end=20)))
            before = tracker.count()
            extract_pose_sequence(video, spec, replace(FORMAL, decode=decode_opts))
            assert tracker.count() > before

    # end=-1 绝不可从正段缓存 prefix(-1)，meta 必须与全新提取逐字段一致
    tracker.reset()
    with pose_cache(isolated=True):
        fresh_neg = extract_pose_sequence(video, spec, _with_end(-1))
        assert len(fresh_neg) == 0 and fresh_neg.meta.frames_scanned == 0
        assert fresh_neg.meta.inference_size == (0, 0)
    tracker.reset()
    with pose_cache(isolated=True):
        extract_pose_sequence(video, spec, FORMAL)
        tracker.reset()
        cached_neg = extract_pose_sequence(video, spec, _with_end(-1))
        assert tracker.count() == 0
        _assert_seq_equal(cached_neg, fresh_neg)


def test_real_eof_vs_exact_last_frame_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = _write_avi(tmp_path / "eof20.avi", 20)
    spec, tracker = formal_engine("full"), _patch_engines(monkeypatch, tmp_path)

    with pose_cache(isolated=True):
        seq_100 = extract_pose_sequence(video, spec, _with_end(100))
        assert len(seq_100) == 20 and tracker.count() == 20
        tracker.reset()
        assert extract_pose_sequence(video, spec, FORMAL) is seq_100
        hit_50 = extract_pose_sequence(video, spec, _with_end(50))
        assert tracker.count() == 0
        _assert_seq_equal(hit_50, seq_100)
        assert exam_clock.cached_pose_sequence(video) is seq_100

    tracker.reset()
    with pose_cache(isolated=True):
        seq_19 = extract_pose_sequence(video, spec, _with_end(19))
        assert len(seq_19) == 20 and exam_clock.cached_pose_sequence(video) is None
        tracker.reset()
        seq_full = extract_pose_sequence(video, spec, FORMAL)
        assert seq_full is not seq_19 and tracker.count() == 20


def test_file_identity_links_replace_and_zero_inode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig = _write_avi(tmp_path / "orig.avi", 8)
    replacement = _write_avi(tmp_path / "replacement.avi", 12, size=(80, 60))
    hardlink, symlink = tmp_path / "hardlink.avi", tmp_path / "symlink.avi"
    os.link(orig, hardlink)
    symlink.symlink_to(orig)
    subdir = tmp_path / "sub"
    subdir.mkdir()
    rel_path = subdir / ".." / "orig.avi"
    spec, tracker = formal_engine("full"), _patch_engines(monkeypatch, tmp_path)

    with pose_cache(isolated=True):
        base = extract_pose_sequence(orig, spec, FORMAL)
        tracker.reset()
        for alias in (hardlink, symlink, rel_path):
            assert extract_pose_sequence(alias, spec, FORMAL) is base
        assert exam_clock.cached_pose_sequence(hardlink) is base
        assert extract_pose_pair(orig, hardlink, spec, FORMAL, parallel=True) == (base, base)
        assert extract_pose_pair(hardlink, orig, spec, FORMAL, parallel=True) == (base, base)
        assert tracker.count() == 0

        os.replace(replacement, orig)
        updated = extract_pose_sequence(orig, spec, FORMAL)
        assert len(updated) == 12 and updated is not base and tracker.count() == 12
        tracker.reset()
        assert extract_pose_sequence(hardlink, spec, FORMAL) is base and tracker.count() == 0

    file_a, file_b = _write_avi(tmp_path / "fat_a.avi", 6), _write_avi(tmp_path / "fat_b.avi", 6)
    real_stat = Path.stat
    fake_stat = SimpleNamespace(st_dev=7, st_ino=0, st_size=4096, st_mtime_ns=1700000000000000000)

    def zero_inode_stat(self: Path, *args: object, **kwargs: object):
        return (
            fake_stat
            if self.name in {"fat_a.avi", "fat_b.avi"}
            else real_stat(self, *args, **kwargs)
        )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Path, "stat", zero_inode_stat)
        assert file_cache_key(file_a) != file_cache_key(file_b)
        assert not same_video_source(file_a, file_b)
        assert same_video_source(file_a, subdir / ".." / "fat_a.avi")
        with pose_cache(isolated=True):
            tracker.reset()
            seq_a = extract_pose_sequence(file_a, spec, FORMAL)
            tracker.reset()
            assert extract_pose_sequence(subdir / ".." / "fat_a.avi", spec, FORMAL) is seq_a
            assert tracker.count() == 0
            seq_b = extract_pose_sequence(file_b, spec, FORMAL)
            assert seq_b is not seq_a and tracker.count() == 6


def test_pair_partial_hit_and_same_source_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    front, side = _write_avi(tmp_path / "front.avi", 6), _write_avi(tmp_path / "side.avi", 9)
    hardlink = tmp_path / "front_link.avi"
    os.link(front, hardlink)
    spec, tracker = formal_engine("full"), _patch_engines(monkeypatch, tmp_path)

    def forbid_threads(*_a: object, **_k: object) -> None:
        raise AssertionError("部分命中或同源双路不得启动 TaskGroup")

    for hit_video, hit_slot, miss_frames in ((front, 0, 9), (side, 1, 6)):
        tracker.reset()
        with pose_cache(isolated=True), pytest.MonkeyPatch.context() as mp:
            cached = extract_pose_sequence(hit_video, spec, FORMAL)
            cache = current_pose_cache()
            assert cache is not None and len(cache) == 1
            tracker.reset()
            mp.setattr(pair_extract, "TaskGroup", forbid_threads)
            elapsed = [-1.0, -1.0]
            pair = extract_pose_pair(front, side, spec, FORMAL, parallel=True, elapsed_out=elapsed)
            assert pair[hit_slot] is cached and tracker.count() == miss_frames
            assert elapsed[hit_slot] == 0.0 and elapsed[1 - hit_slot] >= 0.0 and len(cache) == 2

    tracker.reset()
    with pose_cache(isolated=True), pytest.MonkeyPatch.context() as mp:
        mp.setattr(pair_extract, "TaskGroup", forbid_threads)
        elapsed = [-1.0, -1.0]
        r0, r1 = extract_pose_pair(
            front, hardlink, spec, FORMAL, parallel=True, elapsed_out=elapsed
        )
        cache = current_pose_cache()
        assert cache is not None and len(cache) == 1
        assert r0 is r1 and tracker.count() == 6 and elapsed[1] == 0.0


def test_segmented_workers_isolated_from_sequential_and_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = _write_avi(tmp_path / "seg.avi", 36)
    spec, tracker = formal_engine("full"), _patch_engines(monkeypatch, tmp_path)

    with pose_cache(isolated=True):
        seq_1 = extract_pose_sequence(video, spec, FORMAL, workers=1)
        tracker.reset()
        seq_3 = extract_pose_sequence(video, spec, FORMAL, workers=3)
        assert seq_3.meta.tracking == "segmented" and tracker.count() > 0
        tracker.reset()
        seq_2 = extract_pose_sequence(video, spec, FORMAL, workers=2)
        assert seq_2.meta.tracking == "segmented" and tracker.count() > 0
        assert seq_3 is not seq_1 and seq_2 is not seq_3

    for decode_opts in (DecodeOptions(start=5), DecodeOptions(end=15), DecodeOptions(sample_fps=5)):
        profile = replace(FORMAL, decode=decode_opts)
        with pose_cache(isolated=True):
            s_seq = extract_pose_sequence(video, spec, profile, workers=1)
            tracker.reset()
            s_seg = extract_pose_sequence(video, spec, profile, workers=3)
            assert s_seq.meta.tracking == "sequential" and s_seg is s_seq and tracker.count() == 0


def test_on_frame_and_engine_factory_bypass_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = _write_avi(tmp_path / "bypass.avi", 7)
    spec, tracker = formal_engine("full"), _patch_engines(monkeypatch, tmp_path)
    hook_frames: list[int] = []

    with pose_cache(isolated=True):
        cache = current_pose_cache()
        assert cache is not None
        extract_pose_sequence(
            video, spec, FORMAL, on_frame=lambda fr, _l: hook_frames.append(fr.index)
        )
        assert hook_frames == list(range(7)) and len(cache) == 0

        hook_frames.clear()
        warm = extract_pose_sequence(video, spec, FORMAL)
        tracker.reset()
        extract_pose_sequence(
            video, spec, FORMAL, on_frame=lambda fr, _l: hook_frames.append(fr.index)
        )
        assert hook_frames == list(range(7)) and tracker.count() == 7 and len(cache) == 1

        ext_calls: list[int] = []
        tracker.reset()
        ext_seq = extract_pose_sequence(
            video,
            spec,
            FORMAL,
            engine_factory=lambda: (ext_calls.append(1) or _FakePipe(spec, tracker)),
        )
        assert (
            len(ext_calls) == 1 and tracker.count() == 7 and ext_seq is not warm and len(cache) == 1
        )


def test_cancel_and_errors_never_pollute_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    front = _write_avi(tmp_path / "c_front.avi", 6)
    side = _write_avi(tmp_path / "c_side.avi", 6)
    fail_side = _write_avi(tmp_path / "c_side_fail.avi", 6, size=(72, 48))
    spec, tracker = formal_engine("full"), _patch_engines(monkeypatch, tmp_path)

    with pose_cache(isolated=True):
        extract_pose_sequence(front, spec, FORMAL)
        tracker.reset()
        done_cancel = CancelToken()
        done_cancel.cancel("pre")
        with pytest.raises(Cancelled):
            extract_pose_sequence(front, spec, FORMAL, cancel=done_cancel)
        assert tracker.count() == 0

    for trigger_idx in (2, 5):
        tok = CancelToken()
        tracker.on_infer = lambda cur, _t, _f, tk=tok, n=trigger_idx: (
            tk.cancel("stop") if cur == n else None
        )
        with pose_cache(isolated=True):
            cache = current_pose_cache()
            assert cache is not None
            with pytest.raises(Cancelled):
                extract_pose_sequence(front, spec, FORMAL, cancel=tok)
            assert len(cache) == 0
            tracker.on_infer = None
            assert len(extract_pose_sequence(front, spec, FORMAL)) == 6

    for parallel in (False, True):
        tok = CancelToken()
        tracker.on_infer = lambda cur, _t, _f, tk=tok: tk.cancel("last") if cur == 5 else None
        with pose_cache(isolated=True):
            cache = current_pose_cache()
            assert cache is not None
            with pytest.raises(Cancelled):
                extract_pose_pair(front, side, spec, FORMAL, parallel=parallel, cancel=tok)
            assert len(cache) == 0
            tracker.on_infer = None
            s0, s1 = extract_pose_pair(front, side, spec, FORMAL, parallel=parallel)
            assert len(s0) == 6 and len(s1) == 6 and len(cache) == 2

        def boom(cur: int, _t: int, frame: np.ndarray) -> None:
            if cur == 2 and frame.shape[1] == 72:
                raise RuntimeError("boom")

        tracker.on_infer = boom
        with pose_cache(isolated=True):
            cache = current_pose_cache()
            assert cache is not None
            with pytest.raises(RuntimeError, match="boom"):
                extract_pose_pair(front, fail_side, spec, FORMAL, parallel=parallel)
            assert len(cache) == 0
            tracker.on_infer = None
            s0, s1 = extract_pose_pair(front, fail_side, spec, FORMAL, parallel=parallel)
            assert len(s0) == 6 and len(s1) == 6 and len(cache) == 2


def test_parallel_pair_parent_scope_and_isolated_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    front, side = _write_avi(tmp_path / "p_front.avi", 8), _write_avi(tmp_path / "p_side.avi", 8)
    spec, tracker = formal_engine("full"), _patch_engines(monkeypatch, tmp_path)

    with pose_cache(isolated=True):
        outer = current_pose_cache()
        assert isinstance(outer, PoseCache)
        s0, s1 = extract_pose_pair(front, side, spec, FORMAL, parallel=True)
        child_flags = [flag for tid, _ms, _i, flag in tracker.calls if tid != threading.get_ident()]
        assert child_flags and all(child_flags) and len(outer) == 2
        tracker.reset()
        assert extract_pose_sequence(front, spec, FORMAL) is s0
        assert extract_pose_sequence(side, spec, FORMAL) is s1
        assert exam_clock.cached_pose_sequence(front) is s0
        assert exam_clock.cached_pose_sequence(side) is s1 and tracker.count() == 0

        with pose_cache(isolated=True):
            inner = current_pose_cache()
            assert inner is not None and inner is not outer and len(inner) == 0
            seq_ref = weakref.ref(extract_pose_sequence(front, spec, FORMAL))
            assert len(inner) == 1 and seq_ref() is not None
        gc.collect()
        assert len(inner) == 0 and not inner and seq_ref() is None


def test_template_service_pair_contract_and_legacy_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not hasattr(services_templates, "extract_features")
    front_v, hard_side = tmp_path / "std_front.mp4", tmp_path / "std_front_link.mp4"
    front_v.write_bytes(b"v")
    os.link(front_v, hard_side)
    pair_calls, quality_arrays, progress_events = [], {}, []
    shared_buf: dict[str, np.ndarray] = {}
    real_fwm = PoseSequence.features_with_mask
    real_assess = services_templates.assess_template_quality

    def shared_fwm(self: PoseSequence, normalizer, shape):
        if "f" not in shared_buf:
            shared_buf["f"], shared_buf["m"] = real_fwm(self, normalizer, shape)
        return shared_buf["f"], shared_buf["m"]

    def fake_pair(
        first,
        second,
        engine,
        profile=FORMAL,
        *,
        parallel=True,
        decode_threads=None,
        cancel=None,
        progress=None,
        engine_factory=None,
        elapsed_out=None,
    ):
        del profile, engine_factory, elapsed_out
        pair_calls.append((parallel, decode_threads, cancel is not None, progress is not None))
        if progress is not None:
            progress(18, 36)
        seq = _synthetic_sequence(first, engine, n=36)
        return (
            (seq, seq)
            if same_video_source(first, second)
            else (seq, _synthetic_sequence(second, engine))
        )

    def spy_assess(
        pose_seq, seg_feats, start_i, end_i, *, seg_valid_mask=None, validate_quality=True
    ):
        quality_arrays["first" if not quality_arrays else "second"] = (seg_feats, seg_valid_mask)
        return real_assess(
            pose_seq,
            seg_feats,
            start_i,
            end_i,
            seg_valid_mask=seg_valid_mask,
            validate_quality=validate_quality,
        )

    def forbid_single(*_a: object, **_k: object) -> None:
        raise AssertionError("双路建库不得回退单路提取")

    monkeypatch.setattr(PoseSequence, "features_with_mask", shared_fwm)
    monkeypatch.setattr(services_templates, "extract_pose_sequence", forbid_single)
    monkeypatch.setattr(services_templates, "extract_pose_pair", fake_pair)
    monkeypatch.setattr(services_templates, "assess_template_quality", spy_assess)

    out_f, out_s = tmp_path / "tpl_front.npz", tmp_path / "tpl_side.npz"
    results = services_templates.create_template_pair(
        {"front": front_v, "side": hard_side},
        out_paths={"front": out_f, "side": out_s},
        pose_variant="full",
        parallel=True,
        decode_threads=3,
        progress_cb=lambda stage, done, total: progress_events.append((stage, done, total)),
        stop_evt=threading.Event(),
    )
    assert len(results) == 2 and pair_calls == [(True, 3, True, True)]
    assert progress_events == [("提取骨架特征", 18, 36)]
    first_pair, second_pair = quality_arrays["first"], quality_arrays["second"]
    assert not np.shares_memory(first_pair[0], second_pair[0])
    assert not np.shares_memory(first_pair[1], second_pair[1])
    assert not np.shares_memory(first_pair[0], shared_buf["f"])
    assert not np.shares_memory(first_pair[1], shared_buf["m"])
    for target in (out_f, out_s):
        with np.load(target, allow_pickle=True) as data:
            assert {"features", "valid_mask", "meta"}.issubset(set(data.files))
            meta = dict(data["meta"].item())
        assert (meta["backend"], meta["feature_layout"], meta["normalizer_version"]) == (
            "mediapipe",
            "pose33_v3",
            "v3",
        )
        assert meta["running_mode"] == "video"
        assert {
            "crop_selection",
            "template_quality",
            "auto_start_frame",
            "auto_end_frame",
        }.issubset(meta)

    with np.load(FIX_DIR / "front_template.npz", allow_pickle=True) as src:
        legacy_meta = dict(src["meta"].item())
        for k in (
            "backend",
            "model_name",
            "normalizer_version",
            "confidence_kind",
            "validity_policy",
            "valid_conf_thr",
        ):
            legacy_meta.pop(k, None)
        legacy_path = tmp_path / "legacy.npz"
        np.savez_compressed(
            legacy_path, features=src["features"], meta=np.array(legacy_meta, object)
        )
    loaded = load_template(legacy_path)
    assert loaded.features.ndim == 3 and loaded.features.shape[1:] == (22, 2)


def test_batch_direct_kwargs_and_atomic_publish_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    front, side, sdir, out = (
        tmp_path / "f.mp4",
        tmp_path / "s.mp4",
        tmp_path / "stu",
        tmp_path / "out",
    )
    sdir.mkdir()
    out.mkdir()
    front.write_bytes(b"std")
    side.write_bytes(b"std")
    (sdir / "a.mp4").write_bytes(b"stu")
    args, score_box, seen = SimpleNamespace(pose="full", rules=False, workers=1), {"val": 0.75}, []

    def fake_match(tpl: Path, vid: Path, **_kw: object) -> SimpleNamespace:
        return SimpleNamespace(
            template_path=Path(tpl),
            video_path=Path(vid),
            backend="yolo",
            feature_layout="body_core_v1",
            start_frame=0,
            end_frame=1,
            cost=1.0,
            avg_cost=0.5,
            score=score_box["val"],
            calibration_status="unvalidated",
            valid_frame_ratio=1.0,
            review_required=False,
            multi_person_detected=False,
            max_persons=1,
            multi_person_frames=0,
            multi_person_gate_source="",
        )

    def run_once() -> None:
        body_core_compare.run_body_core_batch(
            args=args,
            backend="yolo",
            front_video=front,
            side_video=side,
            student_dir=sdir,
            out_dir=out,
        )

    def old_tpl(_v, *, backend, pose_variant, out_path, yolo_model):
        del yolo_model
        return _write_bc_tpl(Path(out_path), backend, pose_variant)

    monkeypatch.setattr(services, "create_body_core_template", old_tpl)
    with pytest.raises(TypeError, match="decode_threads"):
        run_once()

    def good_tpl(_v, *, backend, pose_variant, out_path, yolo_model, decode_threads=None):
        del yolo_model
        assert isinstance(decode_threads, int) and decode_threads > 0
        return _write_bc_tpl(Path(out_path), backend, pose_variant)

    def old_extract(_v, *, backend, pose_variant="full", yolo_model=None):
        del backend, pose_variant, yolo_model
        return np.zeros((3, 12, 2), np.float32), 30.0, {}

    monkeypatch.setattr(services, "create_body_core_template", good_tpl)
    monkeypatch.setattr(backends, "extract_body_core_features", old_extract)
    monkeypatch.setattr(evaluation, "match_body_core_template", fake_match)
    with pytest.raises(TypeError, match="decode_threads|should_stop"):
        run_once()

    def good_extract(
        _v,
        *,
        backend,
        pose_variant="full",
        yolo_model=None,
        valid_conf_thr=None,
        start_frame=None,
        end_frame=None,
        should_stop=None,
        decode_threads=None,
    ):
        del pose_variant, yolo_model, valid_conf_thr, start_frame, end_frame
        seen.append((decode_threads, should_stop))
        meta = {
            "backend": str(backend),
            "display_scope": "internal",
            "body_core_valid_frame_ratio": 1.0,
        }
        return np.zeros((3, 12, 2), np.float32), 30.0, meta

    monkeypatch.setattr(backends, "extract_body_core_features", good_extract)
    run_once()
    assert seen and isinstance(seen[0][0], int) and seen[0][0] > 0 and callable(seen[0][1])
    csv_path, jsonl_path = out / "compare_results.csv", out / "compare_results.jsonl"
    csv_snap, jsonl_snap = csv_path.read_bytes(), jsonl_path.read_bytes()
    assert csv_snap.startswith(b"\xef\xbb\xbf")
    assert json.loads(jsonl_snap.decode("utf-8").strip())["backend"] == "yolo"

    real_replace = atomic_io.os.replace

    def lock_csv(src: object, dst: object) -> None:
        if Path(str(dst)) == csv_path and not Path(str(src)).name.endswith(".bak"):
            raise PermissionError("csv locked")
        real_replace(src, dst)

    score_box["val"] = 0.91
    monkeypatch.setattr(atomic_io.os, "replace", lock_csv)
    with pytest.raises(PermissionError, match="csv locked"):
        run_once()
    assert csv_path.read_bytes() == csv_snap and jsonl_path.read_bytes() == jsonl_snap
