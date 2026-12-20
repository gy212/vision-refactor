# -*- coding: utf-8 -*-
"""离线校准原始缓存的范围、源标识、模型标识、旧元数据兼容与原子写回归测试（Issue #124）。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import core.pose
import core.pose.backends.yolo
from analysis import calibrate_body_core
from core.foundation import load_npz, npz_meta, repo_root
from core.pose.backends.yolo import DEFAULT_YOLO_MODEL_NAME

_SMALL_FILE_BYTES = 256
_LARGE_FILE_BYTES = 160 * 1024
_TAIL_OFFSET = _LARGE_FILE_BYTES - 16
_BASE_COORDS = {
    0: (0.50, 0.16),
    11: (0.42, 0.30),
    12: (0.58, 0.30),
    13: (0.36, 0.44),
    14: (0.64, 0.44),
    15: (0.32, 0.56),
    16: (0.68, 0.56),
    23: (0.45, 0.55),
    24: (0.55, 0.55),
    25: (0.44, 0.74),
    26: (0.56, 0.74),
    27: (0.43, 0.92),
    28: (0.57, 0.92),
}


def _make_landmarks(n_frames: int, tag: float) -> np.ndarray:
    """生成可供 pose33_v3 与 body_core_v1 正常归一化的合成关键点序列。"""
    lm = np.zeros((n_frames, 33, 4), dtype=np.float32)
    base = np.zeros((33, 4), dtype=np.float32)
    for idx in range(33):
        x, y = _BASE_COORDS.get(idx, (0.50 + 0.002 * idx, 0.50))
        base[idx] = (x, y, 0.0, 0.95)
    for t in range(n_frames):
        frame = base.copy()
        frame[:, 0] += np.float32(0.001 * t + tag)
        lm[t] = frame
    return lm


def _digest_tag(video_path: Path) -> float:
    return (
        float((int(hashlib.sha256(video_path.read_bytes()).hexdigest()[:6], 16) % 900) + 1) * 1e-4
    )


class FakeExtractors:
    """记录 MediaPipe 与 YOLO 合成提取器调用参数、次数与最新载荷的测试替身。"""

    def __init__(self, default_frames: int = 12) -> None:
        self.default_frames = default_frames
        self.frame_counts: dict[Path, int] = {}
        self.mp_calls: list[dict[str, Any]] = []
        self.yolo_calls: list[dict[str, Any]] = []
        self.last_mp: np.ndarray | None = None

    def total_calls(self) -> tuple[int, int]:
        return len(self.mp_calls), len(self.yolo_calls)

    def _resolve_frames(self, vp: Path, end_frame: int | None) -> int:
        available = self.frame_counts.get(vp.resolve(strict=False), self.default_frames)
        return available if end_frame is None else min(available, int(end_frame) + 1)

    def extract_mp(
        self,
        video_path: Path | str,
        *,
        pose_variant: str,
        start_frame: int | None = None,
        end_frame: int | None = None,
        decode_threads: int | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        vp = Path(video_path)
        n = self._resolve_frames(vp, end_frame)
        self.mp_calls.append(
            {"video_path": vp, "pose_variant": pose_variant, "end_frame": end_frame}
        )
        lm = _make_landmarks(n, _digest_tag(vp) + len(self.mp_calls) * 0.01)
        self.last_mp = lm
        return lm, {
            "fps": 30.0,
            "frame_count": self.frame_counts.get(vp.resolve(strict=False), self.default_frames),
            "valid_mask": np.ones((n, 33), dtype=bool),
        }

    def extract_yolo(
        self,
        video_path: Path | str,
        *,
        yolo_model: Any = None,
        valid_conf_thr: float = 0.0,
        start_frame: int | None = None,
        end_frame: int | None = None,
        **extra: Any,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        vp = Path(video_path)
        n = self._resolve_frames(vp, end_frame)
        self.yolo_calls.append(
            {
                "video_path": vp,
                "yolo_model": yolo_model,
                "valid_conf_thr": valid_conf_thr,
                "end_frame": end_frame,
            }
        )
        lm = _make_landmarks(n, _digest_tag(vp) + len(self.yolo_calls) * 0.02)
        return (
            lm,
            np.ones((n, 33), dtype=bool),
            {
                "fps": 25.0,
                "frame_count": self.frame_counts.get(vp.resolve(strict=False), self.default_frames),
                "num_persons_per_frame": [1] * n,
            },
        )


@pytest.fixture()
def fake_extractors(monkeypatch: pytest.MonkeyPatch) -> FakeExtractors:
    fake = FakeExtractors()
    monkeypatch.setattr(core.pose, "extract_pose_raw", fake.extract_mp)
    monkeypatch.setattr(core.pose.backends.yolo, "extract_yolo_landmark_series", fake.extract_yolo)
    return fake


def _sample(sample_id: str, video_path: Path) -> dict[str, Any]:
    return {"id": sample_id, "path": str(video_path), "view": "front", "multi_person": False}


def _write_manifest(tmp_path: Path, sample_id: str, video_path: Path) -> Path:
    manifest = tmp_path / "samples.json"
    manifest.write_text(json.dumps({"samples": [_sample(sample_id, video_path)]}), encoding="utf-8")
    return manifest


def _cache_path(out_dir: Path, sample_id: str) -> Path:
    return out_dir / "raw_cache" / f"{sample_id}.npz"


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_raw_npz(
    path: Path,
    *,
    mp_landmarks: np.ndarray,
    mp_valid_mask: np.ndarray,
    yolo_landmarks: np.ndarray,
    meta: Any,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mp_landmarks=mp_landmarks,
        mp_valid_mask=mp_valid_mask,
        yolo_landmarks=yolo_landmarks,
        meta=np.array(meta, dtype=object),
    )


def _legacy_meta(n_frames: int) -> dict[str, Any]:
    ym = calibrate_body_core.YOLO_ARTIFACT_METADATA
    return {
        "mp_fps": 30.0,
        "mp_infer_sec": 0.1,
        "mp_frames": n_frames,
        "yolo_fps": 25.0,
        "yolo_infer_sec": 0.2,
        "yolo_frames": n_frames,
        "yolo_num_persons_per_frame": [1] * n_frames,
        "yolo_artifact_metadata": dict(ym),
        **{f"yolo_{k}": v for k, v in ym.items()},
    }


def _assert_v2_range(
    cache_file: Path, *, expected_frames: int, end_frame: int | None, complete: bool
) -> None:
    arrays = load_npz(cache_file)
    meta = npz_meta(arrays)
    assert arrays["mp_landmarks"].shape[0] == expected_frames
    assert arrays["yolo_landmarks"].shape[0] == expected_frames
    assert meta["cache_schema_version"] == 2
    assert meta["cache_scope"]["range"] == {
        "start_frame": 0,
        "frame_stride": 1,
        "end_frame": end_frame,
        "complete": complete,
    }


def _overwrite_same_size_same_mtime(path: Path, data: bytes) -> None:
    before = path.stat()
    assert len(data) == before.st_size
    path.write_bytes(data)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def _call_cache(
    sample: dict[str, Any],
    *,
    out_dir: Path,
    pose_variant: str = "full",
    yolo_model: Any = "models/yolo11n-pose.pt",
    end_frame: int | None = None,
    force: bool = False,
) -> calibrate_body_core.RawCache:
    return calibrate_body_core.extract_or_load_cache(
        sample,
        pose_variant=pose_variant,
        yolo_model=yolo_model,
        out_dir=out_dir,
        end_frame=end_frame,
        force=force,
    )


# T1: 触发场景——限 5 帧转全量（CLI main 端到端）
def test_t1_cli_limited_then_full_rebuilds_cache(
    tmp_path: Path, fake_extractors: FakeExtractors
) -> None:
    video = tmp_path / "s1.mp4"
    video.write_bytes(b"video-bytes-t1")
    manifest = _write_manifest(tmp_path, "s1", video)
    out_dir = tmp_path / "out"
    base_argv = [
        "--samples",
        str(manifest),
        "--out",
        str(out_dir),
        "--yolo-model",
        str(tmp_path / "m.pt"),
    ]

    assert calibrate_body_core.main([*base_argv, "--max-frames", "5"]) == 0
    assert fake_extractors.total_calls() == (1, 1)
    assert fake_extractors.mp_calls[0]["end_frame"] == 4
    assert fake_extractors.yolo_calls[0]["end_frame"] == 4
    assert fake_extractors.yolo_calls[0]["valid_conf_thr"] == 0.0
    csv_short = _read_csv_rows(out_dir / "calibration_per_sample.csv")
    sum_short = _read_json(out_dir / "calibration_summary.json")
    assert (csv_short[0]["frames_mp"], csv_short[0]["frames_yolo"]) == ("5", "5")
    assert (sum_short["per_sample"][0]["frames_mp"], sum_short["per_sample"][0]["frames_yolo"]) == (
        5,
        5,
    )

    assert calibrate_body_core.main(base_argv) == 0
    assert fake_extractors.total_calls() == (2, 2)
    assert fake_extractors.mp_calls[1]["end_frame"] is None
    assert fake_extractors.yolo_calls[1]["end_frame"] is None
    csv_full = _read_csv_rows(out_dir / "calibration_per_sample.csv")
    sum_full = _read_json(out_dir / "calibration_summary.json")
    assert (csv_full[0]["frames_mp"], csv_full[0]["frames_yolo"]) == ("12", "12")
    assert (sum_full["per_sample"][0]["frames_mp"], sum_full["per_sample"][0]["frames_yolo"]) == (
        12,
        12,
    )
    _assert_v2_range(_cache_path(out_dir, "s1"), expected_frames=12, end_frame=None, complete=True)


# T2: 防数组长度反推 EOF
def test_t2_short_video_under_limit_still_rebuilds_for_full(
    tmp_path: Path, fake_extractors: FakeExtractors
) -> None:
    video = tmp_path / "short.mp4"
    video.write_bytes(b"short-video")
    fake_extractors.frame_counts[video.resolve(strict=False)] = 3
    out_dir = tmp_path / "out"
    sample = _sample("short", video)

    first = _call_cache(sample, out_dir=out_dir, end_frame=4)
    assert fake_extractors.total_calls() == (1, 1)
    assert first.mp_frames == 3

    second = _call_cache(sample, out_dir=out_dir, end_frame=None)
    assert fake_extractors.total_calls() == (2, 2)
    assert fake_extractors.mp_calls[1]["end_frame"] is None
    assert second.mp_frames == 3
    _assert_v2_range(
        _cache_path(out_dir, "short"), expected_frames=3, end_frame=None, complete=True
    )

    third = _call_cache(sample, out_dir=out_dir, end_frame=None)
    assert fake_extractors.total_calls() == (2, 2)
    assert np.array_equal(third.mp_landmarks, second.mp_landmarks)


# T3: 完整重复复用 & 调 --calib-conf-thr 复用
def test_t3_full_repeat_and_calib_conf_thr_reuse_cache(
    tmp_path: Path, fake_extractors: FakeExtractors
) -> None:
    video = tmp_path / "s1.mp4"
    video.write_bytes(b"video-t3")
    manifest = _write_manifest(tmp_path, "s1", video)
    out_dir = tmp_path / "out"
    model = tmp_path / "m.pt"
    argv = ["--samples", str(manifest), "--out", str(out_dir), "--yolo-model", str(model)]

    assert calibrate_body_core.main([*argv, "--calib-conf-thr", "0.6"]) == 0
    s1 = _read_json(out_dir / "calibration_summary.json")
    disk_meta = npz_meta(load_npz(_cache_path(out_dir, "s1")))
    assert fake_extractors.total_calls() == (1, 1)

    assert calibrate_body_core.main([*argv, "--calib-conf-thr", "0.6"]) == 0
    s2 = _read_json(out_dir / "calibration_summary.json")
    assert fake_extractors.total_calls() == (1, 1)
    assert s2["per_sample"][0]["mp_infer_sec"] == s1["per_sample"][0]["mp_infer_sec"]
    assert s2["per_sample"][0]["yolo_infer_sec"] == s1["per_sample"][0]["yolo_infer_sec"]

    assert calibrate_body_core.main([*argv, "--calib-conf-thr", "0.4"]) == 0
    s3 = _read_json(out_dir / "calibration_summary.json")
    assert fake_extractors.total_calls() == (1, 1)
    assert s3["calib_conf_thr_used"] == 0.4
    cached = _call_cache(_sample("s1", video), out_dir=out_dir, yolo_model=model)
    assert fake_extractors.total_calls() == (1, 1)
    assert cached.mp_infer_sec == float(disk_meta["mp_infer_sec"])
    assert cached.yolo_infer_sec == float(disk_meta["yolo_infer_sec"])


# T4: 同限帧重复 & 扩范围重建
def test_t4_same_limit_hits_and_wider_limit_rebuilds(
    tmp_path: Path, fake_extractors: FakeExtractors
) -> None:
    video = tmp_path / "s1.mp4"
    video.write_bytes(b"video-t4")
    sample = _sample("s1", video)
    out_dir = tmp_path / "out"

    c5_a = _call_cache(sample, out_dir=out_dir, end_frame=4)
    c5_b = _call_cache(sample, out_dir=out_dir, end_frame=4)
    assert fake_extractors.total_calls() == (1, 1)
    assert c5_a.mp_frames == 5 and np.array_equal(c5_b.mp_landmarks, c5_a.mp_landmarks)

    c8 = _call_cache(sample, out_dir=out_dir, end_frame=7)
    assert fake_extractors.total_calls() == (2, 2)
    assert c8.mp_frames == 8
    _assert_v2_range(_cache_path(out_dir, "s1"), expected_frames=8, end_frame=7, complete=False)


# T5: 全量/宽范围转限 5 帧（只读前缀复用且不降级磁盘缓存）
def test_t5_prefix_hit_scales_infer_sec_and_preserves_disk_cache(
    tmp_path: Path, fake_extractors: FakeExtractors
) -> None:
    video = tmp_path / "s1.mp4"
    video.write_bytes(b"video-t5")
    sample = _sample("s1", video)
    out_full = tmp_path / "out_full"

    full = _call_cache(sample, out_dir=out_full, end_frame=None)
    assert full.mp_frames == 12 and full.mp_infer_sec > 0.0 and full.yolo_infer_sec > 0.0

    prefix = _call_cache(sample, out_dir=out_full, end_frame=4)
    assert fake_extractors.total_calls() == (1, 1)
    assert (prefix.mp_frames, prefix.yolo_frames) == (5, 5)
    assert prefix.mp_landmarks.shape == (5, 33, 4)
    assert prefix.mp_valid_mask.shape == (5, 33)
    assert prefix.yolo_landmarks.shape == (5, 33, 4)
    assert len(prefix.yolo_num_persons_per_frame) == 5
    assert np.array_equal(prefix.mp_landmarks, full.mp_landmarks[:5])
    assert np.array_equal(prefix.yolo_landmarks, full.yolo_landmarks[:5])
    assert prefix.mp_infer_sec == pytest.approx(full.mp_infer_sec * (5 / 12), rel=1e-9, abs=1e-12)
    assert prefix.yolo_infer_sec == pytest.approx(
        full.yolo_infer_sec * (5 / 12), rel=1e-9, abs=1e-12
    )
    assert prefix.mp_frames / prefix.mp_infer_sec == pytest.approx(
        full.mp_frames / full.mp_infer_sec, rel=1e-9
    )
    assert prefix.yolo_frames / prefix.yolo_infer_sec == pytest.approx(
        full.yolo_frames / full.yolo_infer_sec, rel=1e-9
    )
    _assert_v2_range(_cache_path(out_full, "s1"), expected_frames=12, end_frame=None, complete=True)

    full_again = _call_cache(sample, out_dir=out_full, end_frame=None)
    assert fake_extractors.total_calls() == (1, 1)
    assert full_again.mp_frames == 12 and np.array_equal(full_again.mp_landmarks, full.mp_landmarks)

    out_wide = tmp_path / "out_wide"
    wide = _call_cache(sample, out_dir=out_wide, end_frame=9)
    narrow = _call_cache(sample, out_dir=out_wide, end_frame=4)
    assert fake_extractors.total_calls() == (2, 2)
    assert (narrow.mp_frames, narrow.yolo_frames) == (5, 5)
    assert narrow.mp_infer_sec == pytest.approx(wide.mp_infer_sec * (5 / 10), rel=1e-9, abs=1e-12)
    _assert_v2_range(_cache_path(out_wide, "s1"), expected_frames=10, end_frame=9, complete=False)


# T6: 同 ID 换源（4 变体）+ 等价路径复用
def test_t6_source_changes_rebuild_and_equivalent_path_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_extractors: FakeExtractors
) -> None:
    out_dir = tmp_path / "out"
    v1, v2 = tmp_path / "v1.mp4", tmp_path / "v2.mp4"
    small_payload = b"A" * _SMALL_FILE_BYTES
    v1.write_bytes(small_payload)
    v2.write_bytes(small_payload)

    _call_cache(_sample("s1", v1), out_dir=out_dir)
    c2 = _call_cache(_sample("s1", v2), out_dir=out_dir)
    assert fake_extractors.total_calls() == (2, 2)
    assert np.array_equal(c2.mp_landmarks, fake_extractors.last_mp)

    v2.write_bytes(small_payload + b"EXTRA")
    c3 = _call_cache(_sample("s1", v2), out_dir=out_dir)
    assert fake_extractors.total_calls() == (3, 3)
    assert np.array_equal(c3.mp_landmarks, fake_extractors.last_mp)

    small_mod = bytearray(v2.read_bytes())
    small_mod[len(small_mod) // 2] ^= 0xFF
    _overwrite_same_size_same_mtime(v2, bytes(small_mod))
    c4 = _call_cache(_sample("s1", v2), out_dir=out_dir)
    assert fake_extractors.total_calls() == (4, 4)
    assert np.array_equal(c4.mp_landmarks, fake_extractors.last_mp)

    large = tmp_path / "large.mp4"
    large_model = tmp_path / "large.pt"
    base_large = bytes([0x31]) * _LARGE_FILE_BYTES
    large.write_bytes(base_large)
    _call_cache(_sample("big", large), out_dir=out_dir, yolo_model=large_model)
    assert fake_extractors.total_calls() == (5, 5)

    head_mod = bytearray(base_large)
    head_mod[16] ^= 0xFF
    _overwrite_same_size_same_mtime(large, bytes(head_mod))
    _call_cache(_sample("big", large), out_dir=out_dir, yolo_model=large_model)
    assert fake_extractors.total_calls() == (6, 6)

    tail_mod = bytearray(bytes(head_mod))
    tail_mod[_TAIL_OFFSET] ^= 0xFF
    _overwrite_same_size_same_mtime(large, bytes(tail_mod))
    _call_cache(_sample("big", large), out_dir=out_dir, yolo_model=large_model)
    assert fake_extractors.total_calls() == (7, 7)

    monkeypatch.chdir(tmp_path)
    _call_cache(_sample("big", Path("large.mp4")), out_dir=out_dir, yolo_model=large_model)
    assert fake_extractors.total_calls() == (7, 7)


# T7: 模型切换与默认模型归一
def test_t7_model_switches_default_normalization_and_uncacheable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_extractors: FakeExtractors
) -> None:
    video = tmp_path / "s1.mp4"
    video.write_bytes(b"video-t7")
    sample = _sample("s1", video)
    out_dir = tmp_path / "out"
    m1, m2 = tmp_path / "m1.pt", tmp_path / "m2.pt"
    m2.write_bytes(b"weights-v1")

    _call_cache(sample, out_dir=out_dir, pose_variant="full", yolo_model=m1)
    _call_cache(sample, out_dir=out_dir, pose_variant="heavy", yolo_model=m1)
    _call_cache(sample, out_dir=out_dir, pose_variant="heavy", yolo_model=m2)
    m2.write_bytes(b"weights-v2-longer")
    _call_cache(sample, out_dir=out_dir, pose_variant="heavy", yolo_model=m2)
    assert fake_extractors.total_calls() == (4, 4)

    default_models_dir = repo_root() / "models"
    existed_before = default_models_dir.exists()
    monkeypatch.chdir(tmp_path)
    out_default = tmp_path / "out_default"
    _call_cache(sample, out_dir=out_default, yolo_model=None)
    _call_cache(
        sample, out_dir=out_default, yolo_model=default_models_dir / DEFAULT_YOLO_MODEL_NAME
    )
    assert fake_extractors.total_calls() == (5, 5)
    assert not (tmp_path / "models").exists()
    assert default_models_dir.exists() == existed_before

    class CustomAdapter:
        pass

    adapter = CustomAdapter()
    out_custom = tmp_path / "out_custom"
    _call_cache(sample, out_dir=out_custom, yolo_model=adapter)
    _call_cache(sample, out_dir=out_custom, yolo_model=adapter)
    assert fake_extractors.total_calls() == (7, 7)


# T8: 旧版缓存 & 缺字段/错类型/形状不一致
def test_t8_legacy_cache_rebuilds_and_keeps_unrelated_file(
    tmp_path: Path, fake_extractors: FakeExtractors
) -> None:
    video = tmp_path / "s1.mp4"
    video.write_bytes(b"video-t8-legacy")
    out_dir = tmp_path / "out"
    cf = _cache_path(out_dir, "s1")
    _save_raw_npz(
        cf,
        mp_landmarks=_make_landmarks(5, 0.01),
        mp_valid_mask=np.ones((5, 33), dtype=bool),
        yolo_landmarks=_make_landmarks(5, 0.02),
        meta=_legacy_meta(5),
    )
    keep = out_dir / "raw_cache" / "keep.txt"
    keep.write_bytes(b"untouched-sibling")

    rebuilt = _call_cache(_sample("s1", video), out_dir=out_dir, end_frame=None)
    assert fake_extractors.total_calls() == (1, 1)
    assert rebuilt.mp_frames == 12
    assert keep.read_bytes() == b"untouched-sibling"
    _assert_v2_range(cf, expected_frames=12, end_frame=None, complete=True)

    _call_cache(_sample("s1", video), out_dir=out_dir, end_frame=None)
    assert fake_extractors.total_calls() == (1, 1)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_source",
        "missing_models",
        "missing_range",
        "complete_true_with_end_frame",
        "complete_false_without_end_frame",
        "bool_end_frame",
        "int_complete",
        "mismatched_mp_frames",
    ],
)
def test_t8_invalid_v2_metadata_rebuilds(
    tmp_path: Path, fake_extractors: FakeExtractors, mutation: str
) -> None:
    video = tmp_path / "s1.mp4"
    video.write_bytes(b"video-t8-mut")
    sample = _sample("s1", video)
    out_dir = tmp_path / "out"
    _call_cache(sample, out_dir=out_dir, end_frame=None)

    cf = _cache_path(out_dir, "s1")
    arrays = load_npz(cf)
    meta = npz_meta(arrays)
    scope = dict(meta["cache_scope"])
    meta["cache_scope"] = scope
    if mutation in ("missing_source", "missing_models", "missing_range"):
        del scope[mutation.removeprefix("missing_")]
    elif mutation == "complete_true_with_end_frame":
        scope["range"] = {**scope["range"], "complete": True, "end_frame": 4}
    elif mutation == "complete_false_without_end_frame":
        scope["range"] = {**scope["range"], "complete": False, "end_frame": None}
    elif mutation == "bool_end_frame":
        scope["range"] = {**scope["range"], "complete": False, "end_frame": True}
    elif mutation == "int_complete":
        scope["range"] = {**scope["range"], "complete": 1, "end_frame": None}
    else:
        meta["mp_frames"] = int(arrays["mp_landmarks"].shape[0]) - 1
    _save_raw_npz(
        cf,
        mp_landmarks=arrays["mp_landmarks"],
        mp_valid_mask=arrays["mp_valid_mask"],
        yolo_landmarks=arrays["yolo_landmarks"],
        meta=meta,
    )

    rebuilt = _call_cache(sample, out_dir=out_dir, end_frame=None)
    assert fake_extractors.total_calls() == (2, 2)
    assert rebuilt.mp_frames == 12
    _assert_v2_range(cf, expected_frames=12, end_frame=None, complete=True)
    _call_cache(sample, out_dir=out_dir, end_frame=None)
    assert fake_extractors.total_calls() == (2, 2)


# T9: 损坏 NPZ 容错重建
@pytest.mark.parametrize(
    "corrupt_kind",
    ["empty_bytes", "truncated_zip", "garbage_bytes", "missing_yolo_key", "non_dict_meta"],
)
def test_t9_corrupt_npz_rebuilds_atomically(
    tmp_path: Path, fake_extractors: FakeExtractors, corrupt_kind: str
) -> None:
    video = tmp_path / "s1.mp4"
    video.write_bytes(b"video-t9")
    sample = _sample("s1", video)
    out_dir = tmp_path / "out"
    cf = _cache_path(out_dir, "s1")
    cf.parent.mkdir(parents=True, exist_ok=True)
    if corrupt_kind == "empty_bytes":
        cf.write_bytes(b"")
    elif corrupt_kind == "truncated_zip":
        src = tmp_path / "valid.npz"
        _save_raw_npz(
            src,
            mp_landmarks=_make_landmarks(2, 0.1),
            mp_valid_mask=np.ones((2, 33), dtype=bool),
            yolo_landmarks=_make_landmarks(2, 0.2),
            meta=_legacy_meta(2),
        )
        cf.write_bytes(src.read_bytes()[:24])
    elif corrupt_kind == "garbage_bytes":
        cf.write_bytes(b"not-a-zip-archive" * 8)
    elif corrupt_kind == "missing_yolo_key":
        np.savez_compressed(
            cf,
            mp_landmarks=_make_landmarks(2, 0.1),
            mp_valid_mask=np.ones((2, 33), dtype=bool),
            meta=np.array(_legacy_meta(2), dtype=object),
        )
    else:
        _save_raw_npz(
            cf,
            mp_landmarks=_make_landmarks(2, 0.1),
            mp_valid_mask=np.ones((2, 33), dtype=bool),
            yolo_landmarks=_make_landmarks(2, 0.2),
            meta="not-a-dict",
        )

    rebuilt = _call_cache(sample, out_dir=out_dir, end_frame=None)
    assert fake_extractors.total_calls() == (1, 1)
    assert rebuilt.mp_frames == 12
    _assert_v2_range(cf, expected_frames=12, end_frame=None, complete=True)
    _call_cache(sample, out_dir=out_dir, end_frame=None)
    assert fake_extractors.total_calls() == (1, 1)


# T10: 强制重建与原子写盘保护
def test_t10_force_extract_and_atomic_write_failure_preserves_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_extractors: FakeExtractors
) -> None:
    video = tmp_path / "s1.mp4"
    video.write_bytes(b"video-t10")
    manifest = _write_manifest(tmp_path, "s1", video)
    out_dir = tmp_path / "out"
    model = tmp_path / "m.pt"
    argv = ["--samples", str(manifest), "--out", str(out_dir), "--yolo-model", str(model)]

    assert calibrate_body_core.main(argv) == 0
    assert calibrate_body_core.main([*argv, "--force-extract"]) == 0
    assert calibrate_body_core.main([*argv, "--max-frames", "5", "--force-extract"]) == 0
    assert fake_extractors.total_calls() == (3, 3)
    cf = _cache_path(out_dir, "s1")

    assert calibrate_body_core.main(argv) == 0
    assert fake_extractors.total_calls() == (4, 4)
    _assert_v2_range(cf, expected_frames=12, end_frame=None, complete=True)

    original_bytes = cf.read_bytes()

    def _fail_save(target: Any, *args: Any, **kwargs: Any) -> None:
        if isinstance(target, (str, os.PathLike)):
            Path(target).write_bytes(b"partial-write")
        else:
            target.write(b"partial-write")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", _fail_save)
    with pytest.raises(OSError, match="disk full"):
        _call_cache(_sample("s1", video), out_dir=out_dir, yolo_model=model, force=True)
    assert cf.read_bytes() == original_bytes
    assert [p.name for p in cf.parent.iterdir()] == ["s1.npz"]


# T11: 参数边界与 YOLO 授权元数据保留
def test_t11_invalid_parameters_rejected_and_yolo_metadata_preserved(
    tmp_path: Path, fake_extractors: FakeExtractors
) -> None:
    video = tmp_path / "s1.mp4"
    video.write_bytes(b"video-t11")
    manifest = _write_manifest(tmp_path, "s1", video)
    out_dir = tmp_path / "out"

    for bad in ("0", "-1"):
        with pytest.raises(SystemExit) as exc_info:
            calibrate_body_core.main(
                ["--samples", str(manifest), "--out", str(out_dir), "--max-frames", bad]
            )
        assert exc_info.value.code != 0
    for bad_int in (0, -1):
        args = argparse.Namespace(
            samples=str(manifest),
            yolo_model=str(tmp_path / "m.pt"),
            pose_variant="full",
            out=str(out_dir),
            calib_conf_thr=0.6,
            only=None,
            max_frames=bad_int,
            force_extract=False,
        )
        with pytest.raises(ValueError):
            calibrate_body_core.run(args)
    with pytest.raises(ValueError):
        _call_cache(_sample("s1", video), out_dir=out_dir, end_frame=-1)
    with pytest.raises(ValueError):
        _call_cache(_sample("s1", video), out_dir=out_dir, end_frame=True)
    for bad_id in ("../escape", "   ", "C:bad"):
        with pytest.raises(ValueError):
            _call_cache(_sample(bad_id, video), out_dir=out_dir)
    assert fake_extractors.total_calls() == (0, 0)
    assert not (tmp_path / "escape.npz").exists()

    _call_cache(_sample("s1", video), out_dir=out_dir)
    meta = npz_meta(load_npz(_cache_path(out_dir, "s1")))
    expected_yolo_meta = calibrate_body_core.YOLO_ARTIFACT_METADATA
    assert meta["cache_schema_version"] == 2
    assert meta["yolo_artifact_metadata"] == expected_yolo_meta
    for key, value in expected_yolo_meta.items():
        assert meta[f"yolo_{key}"] == value
