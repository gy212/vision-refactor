# -*- coding: utf-8 -*-
"""离线标定原始关键点 NPZ 缓存的源/模型/范围元数据指纹、覆盖核验、结构校验与原子落盘。"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import pickle
import stat
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from analysis.yolo_report import YOLO_ARTIFACT_METADATA
from core.foundation import atomic_target, load_npz, npz_meta, repo_root
from core.pose.backends.yolo import DEFAULT_YOLO_MODEL_NAME

CACHE_SCHEMA_VERSION: int = 2
YOLO_RAW_EXTRACT_CONF_THR: float = 0.0
SOURCE_DIGEST_WINDOW_BYTES: int = 64 * 1024

_REQUIRED_ARRAY_KEYS: tuple[str, ...] = ("mp_landmarks", "mp_valid_mask", "yolo_landmarks")
_CORRUPT_CACHE_ERRORS = (
    OSError,
    EOFError,
    zipfile.BadZipFile,
    ValueError,
    KeyError,
    TypeError,
    pickle.UnpicklingError,
)
_UNSAFE_SAMPLE_ID_CHARS: tuple[str, ...] = ("/", "\\", ":", "\x00")
_logger = logging.getLogger(__name__)


@dataclass
class RawCache:
    """原始关键点缓存（每后端每视频只推理一次；可持久化到磁盘）。"""

    sample_id: str
    video_path: str
    view: str = "mixed"
    multi_person: bool = False
    mp_landmarks: np.ndarray | None = None  # (T,33,4)
    mp_valid_mask: np.ndarray | None = None  # (T,33) bool
    mp_fps: float = 30.0
    mp_infer_sec: float = 0.0
    mp_frames: int = 0
    yolo_landmarks: np.ndarray | None = None  # (T,33,4) 第 4 通道保留原始 conf
    yolo_fps: float = 30.0
    yolo_infer_sec: float = 0.0
    yolo_frames: int = 0
    yolo_num_persons_per_frame: list = field(default_factory=list)


@dataclass(frozen=True)
class CacheRequest:
    """单样本原始关键点缓存的核验与写入请求。"""

    sample_id: str
    video_path: Path
    pose_variant: str
    yolo_model: str | Path | object | None
    end_frame: int | None


@dataclass(frozen=True)
class CacheLookupResult:
    """缓存查询结果：精确命中（hit）、只读前缀复用（prefix_hit）或未命中（miss）。"""

    cache: RawCache | None
    status: str
    reason: str


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_bool(value: Any) -> bool:
    return type(value) is bool


def _is_finite_non_negative_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    numeric = float(value)
    return math.isfinite(numeric) and numeric >= 0.0


def _validate_sample_id(sample_id: str) -> str:
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError(f"sample_id 必须为非空字符串：{sample_id!r}")
    if any(ch in sample_id for ch in _UNSAFE_SAMPLE_ID_CHARS) or sample_id in (".", ".."):
        raise ValueError(f"sample_id 不是安全的单级路径段：{sample_id!r}")
    if Path(sample_id).name != sample_id:
        raise ValueError(f"sample_id 不是安全的单级路径段：{sample_id!r}")
    return sample_id


def _normalize_pose_variant(pose_variant: str) -> str:
    if not isinstance(pose_variant, str):
        raise ValueError(f"pose_variant 必须为非空字符串：{pose_variant!r}")
    normalized = pose_variant.strip()
    if not normalized:
        raise ValueError("pose_variant 不能为空")
    return normalized


def validate_end_frame(end_frame: int | None) -> int | None:
    """校验 0-based inclusive 结束帧上限；拒绝 bool、非整型与负数。"""
    if end_frame is None:
        return None
    if not _is_strict_int(end_frame) or end_frame < 0:
        raise ValueError(f"end_frame 必须为 None 或非负整数，实际为：{end_frame!r}")
    return int(end_frame)


def resolve_max_frames(max_frames: int | None) -> int | None:
    """将 ``--max-frames``（帧数上限）换算为 ``end_frame``；拒绝 bool、非整型与非正数。"""
    if max_frames is None:
        return None
    if not _is_strict_int(max_frames) or max_frames <= 0:
        raise ValueError(f"max_frames 必须为正整数，实际为：{max_frames!r}")
    return int(max_frames) - 1


def cache_file_path(out_dir: Path, sample_id: str) -> Path:
    """校验 ``sample_id`` 为安全单级路径段并返回 ``raw_cache/{sample_id}.npz``。"""
    sid = _validate_sample_id(sample_id)
    return Path(out_dir) / "raw_cache" / f"{sid}.npz"


def _source_stat_metadata(video_path: Path) -> tuple[str, int, int] | None:
    try:
        st = video_path.stat()
    except OSError as exc:
        _logger.debug("无法读取视频源 stat：%s (%s)", video_path, exc)
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    resolved = os.path.normcase(str(video_path.resolve(strict=False)))
    return resolved, int(st.st_size), int(st.st_mtime_ns)


def _bounded_file_digest(video_path: Path, size: int) -> str | None:
    hasher = hashlib.sha256()
    try:
        with open(video_path, "rb") as fh:
            if size <= 2 * SOURCE_DIGEST_WINDOW_BYTES:
                while chunk := fh.read(SOURCE_DIGEST_WINDOW_BYTES):
                    hasher.update(chunk)
            else:
                hasher.update(size.to_bytes(8, "big", signed=False))
                hasher.update(fh.read(SOURCE_DIGEST_WINDOW_BYTES))
                fh.seek(-SOURCE_DIGEST_WINDOW_BYTES, os.SEEK_END)
                hasher.update(fh.read(SOURCE_DIGEST_WINDOW_BYTES))
    except OSError as exc:
        _logger.debug("无法读取视频源摘要：%s (%s)", video_path, exc)
        return None
    return hasher.hexdigest()


def _build_source_scope(video_path: Path) -> dict[str, Any] | None:
    stat_meta = _source_stat_metadata(video_path)
    if stat_meta is None:
        return None
    resolved, size, mtime_ns = stat_meta
    digest = _bounded_file_digest(video_path, size)
    if digest is None:
        return None
    return {
        "resolved_path": resolved,
        "size": size,
        "mtime_ns": mtime_ns,
        "content_digest": digest,
    }


def _resolve_yolo_model_spec(yolo_model: str | Path | object | None) -> dict[str, Any]:
    if yolo_model is None:
        model_path = repo_root() / "models" / DEFAULT_YOLO_MODEL_NAME
    elif isinstance(yolo_model, (str, os.PathLike)):
        raw_model = os.fspath(yolo_model)
        if not isinstance(raw_model, str) or not raw_model.strip():
            return {"kind": "uncacheable"}
        model_path = Path(raw_model)
    else:
        return {"kind": "uncacheable"}

    resolved = os.path.normcase(str(model_path.resolve(strict=False)))
    size: int | None = None
    mtime_ns: int | None = None
    try:
        st = model_path.stat()
    except OSError as exc:
        _logger.debug("YOLO 模型权重无法 stat：%s (%s)", model_path, exc)
    else:
        if stat.S_ISREG(st.st_mode):
            size = int(st.st_size)
            mtime_ns = int(st.st_mtime_ns)
    return {
        "kind": "path",
        "path": resolved,
        "size": size,
        "mtime_ns": mtime_ns,
    }


def _build_models_scope(
    pose_variant: str, yolo_model: str | Path | object | None
) -> dict[str, Any]:
    return {
        "mp_backend": "mediapipe",
        "pose_variant": pose_variant,
        "yolo_backend": "yolo",
        "yolo_model": _resolve_yolo_model_spec(yolo_model),
        "yolo_extract_valid_conf_thr": YOLO_RAW_EXTRACT_CONF_THR,
        "yolo_artifact_metadata": dict(YOLO_ARTIFACT_METADATA),
    }


def build_cache_scope(request: CacheRequest) -> dict[str, Any]:
    """构建纯基础类型的规范化 ``cache_scope`` 元数据字典。"""
    sid = _validate_sample_id(request.sample_id)
    pose_variant = _normalize_pose_variant(request.pose_variant)
    end_frame = validate_end_frame(request.end_frame)
    return {
        "sample_id": sid,
        "source": _build_source_scope(Path(request.video_path)),
        "models": _build_models_scope(pose_variant, request.yolo_model),
        "range": {
            "start_frame": 0,
            "frame_stride": 1,
            "end_frame": end_frame,
            "complete": end_frame is None,
        },
    }


def _matches_yolo_artifact_metadata(value: Any) -> bool:
    if not isinstance(value, dict) or set(value.keys()) != set(YOLO_ARTIFACT_METADATA.keys()):
        return False
    for key, expected in YOLO_ARTIFACT_METADATA.items():
        actual = value[key]
        if type(actual) is not type(expected) or actual != expected:
            return False
    return True


def _check_source_scope(cached_source: Any, video_path: Path) -> str | None:
    current_stat = _source_stat_metadata(video_path)
    if not isinstance(cached_source, dict) or current_stat is None:
        return "source_unverifiable"
    cached_path = cached_source.get("resolved_path")
    cached_size = cached_source.get("size")
    cached_mtime_ns = cached_source.get("mtime_ns")
    cached_digest = cached_source.get("content_digest")
    if (
        not isinstance(cached_path, str)
        or not _is_strict_int(cached_size)
        or cached_size < 0
        or not _is_strict_int(cached_mtime_ns)
        or not isinstance(cached_digest, str)
        or not cached_digest
    ):
        return "source_unverifiable"
    if (cached_path, cached_size, cached_mtime_ns) != current_stat:
        return "source_mismatch"
    current_digest = _bounded_file_digest(video_path, current_stat[1])
    if current_digest is None:
        return "source_unverifiable"
    if cached_digest != current_digest:
        return "source_digest_mismatch"
    return None


def _is_valid_model_path_spec(spec: Any) -> bool:
    if not isinstance(spec, dict) or spec.get("kind") != "path":
        return False
    path = spec.get("path")
    size = spec.get("size")
    mtime_ns = spec.get("mtime_ns")
    size_ok = size is None or (_is_strict_int(size) and size >= 0)
    mtime_ok = mtime_ns is None or _is_strict_int(mtime_ns)
    return isinstance(path, str) and bool(path) and size_ok and mtime_ok


def _check_models_scope(
    cached_models: Any,
    meta: Mapping[str, Any],
    pose_variant: str,
    yolo_model: str | Path | object | None,
) -> str | None:
    if not isinstance(cached_models, dict):
        return "models_invalid"
    current_models = _build_models_scope(pose_variant, yolo_model)
    cached_yolo_model = cached_models.get("yolo_model")
    current_yolo_model = current_models["yolo_model"]
    if not isinstance(cached_yolo_model, dict):
        return "model_uncacheable"
    if cached_yolo_model.get("kind") != "path" or current_yolo_model.get("kind") != "path":
        return "model_uncacheable"
    if not _is_valid_model_path_spec(cached_yolo_model):
        return "models_invalid"
    if cached_models.get("mp_backend") != "mediapipe":
        return "model_mismatch"
    if cached_models.get("pose_variant") != current_models["pose_variant"]:
        return "model_mismatch"
    if cached_models.get("yolo_backend") != "yolo":
        return "model_mismatch"
    if cached_yolo_model != current_yolo_model:
        return "model_mismatch"
    cached_thr = cached_models.get("yolo_extract_valid_conf_thr")
    if (
        not _is_finite_non_negative_number(cached_thr)
        or float(cached_thr) != YOLO_RAW_EXTRACT_CONF_THR
    ):
        return "model_mismatch"
    if not _matches_yolo_artifact_metadata(cached_models.get("yolo_artifact_metadata")):
        return "metadata_mismatch"
    if not _matches_yolo_artifact_metadata(meta.get("yolo_artifact_metadata")):
        return "metadata_mismatch"
    return None


def _evaluate_range_coverage(cached_range: Any, request_end: int | None) -> tuple[str | None, str]:
    if not isinstance(cached_range, dict):
        return None, "range_invalid"
    start_frame = cached_range.get("start_frame")
    frame_stride = cached_range.get("frame_stride")
    cached_end = cached_range.get("end_frame")
    complete = cached_range.get("complete")
    if not (_is_strict_int(start_frame) and start_frame == 0):
        return None, "range_invalid"
    if not (_is_strict_int(frame_stride) and frame_stride == 1):
        return None, "range_invalid"
    if not _is_strict_bool(complete):
        return None, "range_invalid"
    if complete:
        if cached_end is not None:
            return None, "range_invalid"
    elif not (_is_strict_int(cached_end) and cached_end >= 0):
        return None, "range_invalid"

    if request_end is None:
        return ("hit", "exact") if complete else (None, "range_insufficient")
    if complete or cached_end > request_end:
        return "prefix_hit", "prefix"
    if cached_end == request_end:
        return "hit", "exact"
    return None, "range_insufficient"


def _validate_payload(arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> str | None:
    if any(key not in arrays for key in _REQUIRED_ARRAY_KEYS):
        return "payload_missing_key"
    mp_landmarks = arrays["mp_landmarks"]
    mp_valid_mask = arrays["mp_valid_mask"]
    yolo_landmarks = arrays["yolo_landmarks"]
    if mp_landmarks.ndim != 3 or mp_landmarks.shape[1:] != (33, 4):
        return "payload_shape_invalid"
    if mp_valid_mask.ndim != 2 or mp_valid_mask.shape != (mp_landmarks.shape[0], 33):
        return "payload_shape_invalid"
    if yolo_landmarks.ndim != 3 or yolo_landmarks.shape[1:] != (33, 4):
        return "payload_shape_invalid"
    for key in ("mp_fps", "mp_infer_sec", "yolo_fps", "yolo_infer_sec"):
        if not _is_finite_non_negative_number(meta.get(key)):
            return "payload_meta_invalid"
    mp_frames = meta.get("mp_frames")
    yolo_frames = meta.get("yolo_frames")
    if not _is_strict_int(mp_frames) or mp_frames != int(mp_landmarks.shape[0]):
        return "payload_frames_mismatch"
    if not _is_strict_int(yolo_frames) or yolo_frames != int(yolo_landmarks.shape[0]):
        return "payload_frames_mismatch"
    persons = meta.get("yolo_num_persons_per_frame")
    if not isinstance(persons, list) or len(persons) not in (0, yolo_frames):
        return "payload_persons_invalid"
    if any(not _is_strict_int(count) or count < 0 for count in persons):
        return "payload_persons_invalid"
    return None


def _scale_infer_sec(cached_sec: float, cached_frames: int, sliced_frames: int) -> float:
    if sliced_frames == 0:
        return 0.0
    if 0 < sliced_frames < cached_frames:
        return cached_sec * (sliced_frames / cached_frames)
    return cached_sec


def _materialize_cache(
    arrays: Mapping[str, np.ndarray],
    meta: Mapping[str, Any],
    sample: Mapping[str, Any],
    request: CacheRequest,
    *,
    slice_end_frame: int | None,
) -> RawCache:
    mp_landmarks = arrays["mp_landmarks"]
    mp_valid_mask = arrays["mp_valid_mask"]
    yolo_landmarks = arrays["yolo_landmarks"]
    persons = list(meta["yolo_num_persons_per_frame"])
    cached_mp_frames = int(meta["mp_frames"])
    cached_yolo_frames = int(meta["yolo_frames"])
    mp_infer_sec = float(meta["mp_infer_sec"])
    yolo_infer_sec = float(meta["yolo_infer_sec"])

    if slice_end_frame is not None:
        limit = slice_end_frame + 1
        mp_landmarks = mp_landmarks[:limit]
        mp_valid_mask = mp_valid_mask[:limit]
        yolo_landmarks = yolo_landmarks[:limit]
        persons = persons[:limit]
        mp_frames = int(mp_landmarks.shape[0])
        yolo_frames = int(yolo_landmarks.shape[0])
        mp_infer_sec = _scale_infer_sec(mp_infer_sec, cached_mp_frames, mp_frames)
        yolo_infer_sec = _scale_infer_sec(yolo_infer_sec, cached_yolo_frames, yolo_frames)
    else:
        mp_frames = cached_mp_frames
        yolo_frames = cached_yolo_frames

    return RawCache(
        sample_id=request.sample_id,
        video_path=str(request.video_path),
        view=str(sample.get("view", "mixed")),
        multi_person=(sample.get("multi_person") is True),
        mp_landmarks=mp_landmarks,
        mp_valid_mask=mp_valid_mask,
        mp_fps=float(meta["mp_fps"]),
        mp_infer_sec=mp_infer_sec,
        mp_frames=mp_frames,
        yolo_landmarks=yolo_landmarks,
        yolo_fps=float(meta["yolo_fps"]),
        yolo_infer_sec=yolo_infer_sec,
        yolo_frames=yolo_frames,
        yolo_num_persons_per_frame=persons,
    )


def _read_cache_archive(
    cache_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]] | str:
    try:
        arrays = load_npz(cache_path)
        meta_arr = arrays.get("meta")
        if meta_arr is None:
            return "legacy_schema"
        if meta_arr.shape != () or not isinstance(meta_arr.item(), dict):
            return "corrupt_npz"
        return arrays, npz_meta(arrays)
    except _CORRUPT_CACHE_ERRORS as exc:
        _logger.debug("读取缓存 NPZ 失败，准备重建：%s (%s)", cache_path, exc)
        return "corrupt_npz"


def load_matching_cache(
    cache_path: Path, sample: Mapping[str, Any], request: CacheRequest
) -> CacheLookupResult:
    """读取并核验磁盘缓存；满足覆盖时返回精确命中或只读内存前缀切片，否则返回重建原因。"""
    sid = _validate_sample_id(request.sample_id)
    pose_variant = _normalize_pose_variant(request.pose_variant)
    end_frame = validate_end_frame(request.end_frame)
    if cache_path.is_dir():
        raise IsADirectoryError(f"缓存路径是目录：{cache_path}")
    if not cache_path.is_file():
        return CacheLookupResult(None, "miss", "cache_missing")

    loaded = _read_cache_archive(cache_path)
    if isinstance(loaded, str):
        return CacheLookupResult(None, "miss", loaded)
    arrays, meta = loaded

    schema_version = meta.get("cache_schema_version")
    if schema_version is None:
        return CacheLookupResult(None, "miss", "legacy_schema")
    if not _is_strict_int(schema_version) or schema_version != CACHE_SCHEMA_VERSION:
        return CacheLookupResult(None, "miss", "schema_mismatch")

    scope = meta.get("cache_scope")
    if not isinstance(scope, dict):
        return CacheLookupResult(None, "miss", "scope_invalid")
    if not isinstance(scope.get("sample_id"), str) or scope.get("sample_id") != sid:
        return CacheLookupResult(None, "miss", "sample_id_mismatch")

    source_reason = _check_source_scope(scope.get("source"), Path(request.video_path))
    if source_reason is not None:
        return CacheLookupResult(None, "miss", source_reason)

    model_reason = _check_models_scope(scope.get("models"), meta, pose_variant, request.yolo_model)
    if model_reason is not None:
        return CacheLookupResult(None, "miss", model_reason)

    match_status, range_reason = _evaluate_range_coverage(scope.get("range"), end_frame)
    if match_status is None:
        return CacheLookupResult(None, "miss", range_reason)

    payload_reason = _validate_payload(arrays, meta)
    if payload_reason is not None:
        return CacheLookupResult(None, "miss", payload_reason)

    slice_end = end_frame if match_status == "prefix_hit" else None
    cache = _materialize_cache(arrays, meta, sample, request, slice_end_frame=slice_end)
    return CacheLookupResult(cache, match_status, range_reason)


def save_cache_atomic(cache_path: Path, cache: RawCache, scope: Mapping[str, Any]) -> None:
    """保留全部既有 ``meta`` 键并附加 v2 ``cache_scope`` 后，经 ``atomic_target`` 原子落盘。"""
    meta_payload = {
        "mp_fps": float(cache.mp_fps),
        "mp_infer_sec": float(cache.mp_infer_sec),
        "mp_frames": int(cache.mp_frames),
        "yolo_fps": float(cache.yolo_fps),
        "yolo_infer_sec": float(cache.yolo_infer_sec),
        "yolo_frames": int(cache.yolo_frames),
        "yolo_num_persons_per_frame": list(cache.yolo_num_persons_per_frame),
        "yolo_artifact_metadata": dict(YOLO_ARTIFACT_METADATA),
        **{f"yolo_{key}": value for key, value in YOLO_ARTIFACT_METADATA.items()},
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "cache_scope": dict(scope),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_target(cache_path) as tmp, open(tmp, "wb") as fh:
        np.savez_compressed(
            fh,
            mp_landmarks=cache.mp_landmarks,
            mp_valid_mask=cache.mp_valid_mask,
            yolo_landmarks=cache.yolo_landmarks,
            meta=np.array(meta_payload, dtype=object),
        )
