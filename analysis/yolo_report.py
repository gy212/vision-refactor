# -*- coding: utf-8 -*-
"""YOLO 离线分析的共用元数据、环境采集、CSV 写出与 Spike 基线导出/汇总模块。

集中维护 ``YOLO_ARTIFACT_METADATA``（所有 YOLO 离线分析产物共用）、运行环境探针、
通用 UTF-8-SIG 字典 CSV 写出，以及 ``spike_yolo_baseline`` 的结果容器 ``BackendRun``、
逐帧 JSONL 与基线 CSV 导出。
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.pose.backends.yolo import (
    YOLO_CALIBRATION_STATUS,
    YOLO_CAPABILITY,
    YOLO_DISPLAY_SCOPE_INTERNAL,
    YOLO_FEATURE_LAYOUT,
    YOLO_RAW_LAYOUT,
)

_logger = logging.getLogger(__name__)

YOLO_ARTIFACT_METADATA: dict[str, Any] = {
    "backend": "yolo",
    "raw_layout": YOLO_RAW_LAYOUT,
    "feature_layout": YOLO_FEATURE_LAYOUT,
    "capability": YOLO_CAPABILITY,
    "score_authorized": False,
    "calibration_status": YOLO_CALIBRATION_STATUS,
    "display_scope": YOLO_DISPLAY_SCOPE_INTERNAL,
}


@dataclass
class BackendRun:
    """单后端在单个视频上的提取结果与统计。"""

    backend: str
    model_name: str
    n_frames: int = 0
    n_detected: int = 0  # 至少检出 1 人/1 套 pose 的帧数
    init_sec: float = 0.0
    infer_sec: float = 0.0  # 纯推理累计耗时（不含解码）
    wall_sec: float = 0.0  # 端到端累计耗时（含解码+推理+映射）
    # landmarks[T,33,4] = (x_norm, y_norm, z, conf/visibility)；valid_mask[T,33]
    landmarks: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    multi_person_frames: int = 0
    max_persons: int = 0
    person_counts: list[int] = field(default_factory=list)
    track_ids: list[int | None] = field(default_factory=list)
    selected_indices: list[int | None] = field(default_factory=list)
    boxes_xywh_norm: list[list[float] | None] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def fps_infer(self) -> float:
        return float(self.n_frames / self.infer_sec) if self.infer_sec > 0 else 0.0

    @property
    def fps_wall(self) -> float:
        return float(self.n_frames / self.wall_sec) if self.wall_sec > 0 else 0.0

    @property
    def miss_rate(self) -> float:
        if self.n_frames <= 0:
            return 1.0
        return float(1.0 - self.n_detected / self.n_frames)


def collect_analysis_env() -> dict[str, Any]:
    """采集离线分析环境信息（平台、Python、核心依赖版本与 CUDA 可用性）。"""
    env: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    for pkg in ("numpy", "cv2", "mediapipe", "ultralytics", "torch"):
        try:
            mod = __import__(pkg)
            env[pkg] = getattr(mod, "__version__", "unknown")
        except (ImportError, OSError, RuntimeError) as exc:
            _logger.debug("采集依赖版本失败：%s", pkg, exc_info=True)
            env[pkg] = f"<not available: {exc}>"
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        env["cuda_available"] = cuda_ok
        env["torch_device"] = "cuda" if cuda_ok else "cpu"
    except (ImportError, OSError, RuntimeError):
        _logger.debug("采集 torch/CUDA 环境信息失败", exc_info=True)
        env["cuda_available"] = False
        env["torch_device"] = "cpu"
    return env


def write_dict_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """将字典列表写为 UTF-8-SIG CSV（Excel 可直接打开）；空列表写空文件。"""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _stable_video_id(video_path: Path) -> str:
    return hashlib.sha1(str(video_path).encode("utf-8")).hexdigest()[:12]


def _rounded_landmarks(arr: np.ndarray) -> list[list[float]]:
    return np.round(arr.astype(np.float32), 6).tolist()


def frame_export(run: BackendRun, frame_index: int) -> dict[str, Any]:
    """导出单帧关键点与授权元数据字典（用于 S0 审计与标定回放）。"""
    has_frame = run.landmarks is not None and frame_index < run.landmarks.shape[0]
    person_count = run.person_counts[frame_index] if frame_index < len(run.person_counts) else 0
    rec = {
        "backend": run.backend,
        "model": run.model_name,
        "detected": bool(person_count > 0),
        "person_count": int(person_count),
        "selected_person_index": (
            run.selected_indices[frame_index] if frame_index < len(run.selected_indices) else None
        ),
        "track_id": run.track_ids[frame_index] if frame_index < len(run.track_ids) else None,
        "bbox_xywh_norm": (
            run.boxes_xywh_norm[frame_index] if frame_index < len(run.boxes_xywh_norm) else None
        ),
        "keypoints_blaze33": _rounded_landmarks(run.landmarks[frame_index]) if has_frame else [],
        "valid_mask": (
            run.valid_mask[frame_index].astype(bool).tolist()
            if run.valid_mask is not None and frame_index < run.valid_mask.shape[0]
            else []
        ),
        "confidence_kind": run.extra.get("confidence_kind"),
        "validity_policy": run.extra.get("validity_policy"),
        "valid_conf_thr": run.extra.get("valid_conf_thr"),
    }
    if run.backend == "yolo":
        rec.update(YOLO_ARTIFACT_METADATA)
    else:
        rec["calibration_status"] = run.extra.get("calibration_status")
    return rec


def append_keypoints_jsonl(
    path: Path, video_path: Path, mp_run: BackendRun, yolo_run: BackendRun
) -> None:
    """逐帧追加 MediaPipe/YOLO 关键点 JSONL 审计行。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(mp_run.n_frames, yolo_run.n_frames)
    video_id = _stable_video_id(video_path)
    with path.open("a", encoding="utf-8") as fh:
        for t in range(n):
            rec = {
                "schema_version": 1,
                "video_id": video_id,
                "video": str(video_path),
                "frame_index": t,
                "mediapipe": frame_export(mp_run, t),
                "yolo": frame_export(yolo_run, t),
            }
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")


def summarize_spike(records: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总 S0b spike 全部成功视频的均值指标。"""
    ok = [r for r in records if "error" not in r]
    if not ok:
        return {"valid_videos": 0}

    def _avg(getter) -> float | None:
        vals = [getter(r) for r in ok if getter(r) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    return {
        "valid_videos": len(ok),
        "mp_fps_infer_avg": _avg(lambda r: r["mediapipe"]["fps_infer"]),
        "yolo_fps_infer_avg": _avg(lambda r: r["yolo"]["fps_infer"]),
        "fps_speedup_infer_avg": _avg(lambda r: r.get("fps_speedup_infer")),
        "mp_miss_rate_avg": _avg(lambda r: r["mediapipe"]["miss_rate"]),
        "yolo_miss_rate_avg": _avg(lambda r: r["yolo"]["miss_rate"]),
        "mp_jitter_body_core_avg": _avg(lambda r: r["mediapipe"]["jitter_body_core"]),
        "yolo_jitter_body_core_avg": _avg(lambda r: r["yolo"]["jitter_body_core"]),
        "cross_diff_median_avg": _avg(lambda r: r["cross_backend_body_core_diff"]["median_diff"]),
    }


def write_spike_csv(path: Path, records: list[dict[str, Any]]) -> None:
    """将 S0b spike 逐视频结果写出为固定列序的 UTF-8-SIG CSV。"""
    cols = [
        "video",
        "frames",
        "mp_fps_infer",
        "yolo_fps_infer",
        "fps_speedup_infer",
        "mp_miss_rate",
        "yolo_miss_rate",
        "mp_jitter_body_core",
        "yolo_jitter_body_core",
        "cross_diff_median",
        "cross_diff_p90",
        "yolo_multi_person_frames",
        "yolo_max_persons",
        "yolo_backend",
        "yolo_raw_layout",
        "yolo_feature_layout",
        "yolo_capability",
        "yolo_score_authorized",
        "yolo_calibration_status",
        "yolo_display_scope",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in records:
            if "error" in r:
                w.writerow([r.get("video", ""), "ERROR", r["error"]])
                continue
            cb = r["cross_backend_body_core_diff"]
            w.writerow(
                [
                    r["video"],
                    r["frames"],
                    r["mediapipe"]["fps_infer"],
                    r["yolo"]["fps_infer"],
                    r.get("fps_speedup_infer"),
                    r["mediapipe"]["miss_rate"],
                    r["yolo"]["miss_rate"],
                    r["mediapipe"]["jitter_body_core"],
                    r["yolo"]["jitter_body_core"],
                    cb["median_diff"],
                    cb["p90_diff"],
                    r["yolo"]["multi_person_frames"],
                    r["yolo"]["max_persons"],
                    r["yolo"]["backend"],
                    r["yolo"]["raw_layout"],
                    r["yolo"]["feature_layout"],
                    r["yolo"]["capability"],
                    r["yolo"]["score_authorized"],
                    r["yolo"]["calibration_status"],
                    r["yolo"]["display_scope"],
                ]
            )
