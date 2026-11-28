# -*- coding: utf-8 -*-
"""批处理入口共用的后端/布局 CLI 参数、保序并发执行与 UTF-8-SIG 字典 CSV 写出。"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
from typing import Any, TypeVar

from core.pose.backends import (
    BACKEND_MEDIAPIPE,
    BACKEND_YOLO,
    FEATURE_LAYOUT_BODY_CORE,
    FEATURE_LAYOUT_POSE33,
    mediapipe_body_core_metadata,
    validate_backend_layout,
    yolo_metadata,
)
from core.pose.backends.yolo import DEFAULT_YOLO26L_MODEL_NAME

_T = TypeVar("_T")
_R = TypeVar("_R")

BATCH_META_FIELDS: tuple[str, ...] = (
    "backend",
    "model_name",
    "raw_layout",
    "feature_layout",
    "capability",
    "confidence_kind",
    "validity_policy",
    "valid_conf_thr",
    "calibration_status",
    "score_authorized",
    "display_scope",
    "review_required",
)


def add_backend_layout_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--backend",
        default=BACKEND_MEDIAPIPE,
        choices=[BACKEND_MEDIAPIPE, BACKEND_YOLO],
        help="Pose backend (default: mediapipe). YOLO is debug/calibration only.",
    )
    ap.add_argument(
        "--feature-layout",
        dest="feature_layout",
        default=FEATURE_LAYOUT_POSE33,
        choices=[FEATURE_LAYOUT_POSE33, FEATURE_LAYOUT_BODY_CORE],
        help="Feature layout (default: pose33_v3).",
    )


def normalize_backend_layout(backend: str, feature_layout: str) -> tuple[str, str]:
    backend = str(backend or BACKEND_MEDIAPIPE).lower()
    feature_layout = str(feature_layout or FEATURE_LAYOUT_POSE33)
    decision = validate_backend_layout(backend, feature_layout)
    return decision.backend, decision.feature_layout


def is_default_pose33_path(backend: str, feature_layout: str) -> bool:
    backend, feature_layout = normalize_backend_layout(backend, feature_layout)
    return backend == BACKEND_MEDIAPIPE and feature_layout == FEATURE_LAYOUT_POSE33


def yolo_batch_meta(source_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    source_meta = dict(source_meta or {})
    source_meta.setdefault("model_name", DEFAULT_YOLO26L_MODEL_NAME)
    return yolo_metadata(source_meta)


def mediapipe_body_core_meta(
    source_meta: dict[str, Any] | None = None, *, pose_variant: str = "full"
) -> dict[str, Any]:
    return mediapipe_body_core_metadata(source_meta, pose_variant=pose_variant)


def meta_for_backend(
    backend: str, source_meta: dict[str, Any] | None = None, *, pose_variant: str = "full"
) -> dict[str, Any]:
    if backend == BACKEND_YOLO:
        return yolo_batch_meta(source_meta)
    return mediapipe_body_core_meta(source_meta, pose_variant=pose_variant)


def csv_meta_fields(meta: dict[str, Any]) -> dict[str, Any]:
    return {field: meta.get(field, "") for field in BATCH_META_FIELDS}


def run_in_order(items: Sequence[_T], process: Callable[[_T], _R], workers: int) -> list[_R]:
    """逐个或用线程池处理输入项，结果严格按输入顺序返回。"""
    max_workers = max(1, int(workers))
    if max_workers <= 1:
        return [process(item) for item in items]
    results: dict[int, _R] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(process, item): i for i, item in enumerate(items)}
        for fut in as_completed(futures):
            results[futures[fut]] = fut.result()
    return [results[i] for i in range(len(items))]


def write_dict_csv(
    path: Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: Sequence[str] | None = None,
) -> None:
    """将字典行写为 UTF-8-SIG（Excel 可直接打开）CSV；未指定列序时按出现顺序合并全部键。"""
    row_list = list(rows)
    if fieldnames is None:
        if not row_list:
            return
        cols: list[str] = []
        for row in row_list:
            for key in row:
                if key not in cols:
                    cols.append(key)
    else:
        cols = list(fieldnames)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(row_list)
