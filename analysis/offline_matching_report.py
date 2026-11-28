# -*- coding: utf-8 -*-
"""离线匹配性能剖析报告：阶段耗时汇总、优化决策表、JSON/CSV 产物写出与计时器辅助类型。"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import cv2


@dataclass
class StageTimer:
    name: str
    seconds: float = 0.0
    count: int = 0


@dataclass
class StageSet:
    timers: dict[str, StageTimer] = field(default_factory=dict)

    @contextmanager
    def time(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)

    def add(self, name: str, seconds: float, *, count: int = 1) -> None:
        timer = self.timers.setdefault(name, StageTimer(name=name))
        timer.seconds += float(seconds)
        timer.count += int(count)

    def total(self) -> float:
        return float(sum(t.seconds for t in self.timers.values()))

    def records(self) -> list[dict[str, Any]]:
        total = self.total()
        rows: list[dict[str, Any]] = []
        for t in self.timers.values():
            rows.append(
                {
                    "stage": t.name,
                    "seconds": round(float(t.seconds), 6),
                    "percent": round(100.0 * float(t.seconds) / total, 2) if total > 0 else 0.0,
                    "count": int(t.count),
                }
            )
        return rows


def profile_env() -> dict[str, Any]:
    env = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
    }
    try:
        import mediapipe as mp

        env["mediapipe"] = mp.__version__
    except Exception as exc:  # noqa: BLE001
        env["mediapipe_error"] = repr(exc)
    return env


def _stage_seconds(record: dict[str, Any], names: set[str]) -> float:
    total = 0.0
    for stage in record.get("stages", []):
        if str(stage.get("stage")) in names:
            total += float(stage.get("seconds") or 0.0)
    return total


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    sequence_names = {
        "video_io_read",
        "model_inference_mediapipe_pose",
        "feature_normalization_pose33",
        "feature_normalization_body_core",
        "view_score",
        "valid_mask_derivation",
    }
    dtw_names = {
        "front_multi_subsequence_dtw",
        "side_multi_subsequence_dtw",
        "front_fallback_subsequence_dtw",
        "side_fallback_subsequence_dtw",
        "subsequence_dtw_body_core",
    }
    out: dict[str, Any] = {
        "records": len(records),
        "targets": sorted({str(r.get("target")) for r in records}),
    }
    total_stage_sec = 0.0
    sequence_sec = 0.0
    dtw_sec = 0.0
    model_sec = 0.0
    video_io_sec = 0.0
    for rec in records:
        total = sum(float(s.get("seconds") or 0.0) for s in rec.get("stages", []))
        total_stage_sec += total
        sequence_sec += _stage_seconds(rec, sequence_names)
        dtw_sec += _stage_seconds(rec, dtw_names)
        model_sec += _stage_seconds(rec, {"model_inference_mediapipe_pose"})
        video_io_sec += _stage_seconds(rec, {"video_io_read"})
    out.update(
        {
            "total_stage_sec": round(total_stage_sec, 6),
            "sequence_sec": round(sequence_sec, 6),
            "sequence_percent": round(100.0 * sequence_sec / total_stage_sec, 2)
            if total_stage_sec > 0
            else 0.0,
            "dtw_sec": round(dtw_sec, 6),
            "dtw_percent": round(100.0 * dtw_sec / total_stage_sec, 2)
            if total_stage_sec > 0
            else 0.0,
            "model_inference_sec": round(model_sec, 6),
            "video_io_sec": round(video_io_sec, 6),
        }
    )
    return out


def decision_table(summary: dict[str, Any]) -> list[dict[str, str]]:
    dtw_percent = float(summary.get("dtw_percent") or 0.0)
    sequence_percent = float(summary.get("sequence_percent") or 0.0)
    rows: list[dict[str, str]] = []
    if dtw_percent >= 50.0:
        fastdtw_decision = "candidate_separate_issue"
        fastdtw_reason = (
            "DTW dominates the observed profile, but approximate alignment can change scores."
        )
    else:
        fastdtw_decision = "defer"
        fastdtw_reason = (
            "DTW is not the dominant bottleneck in this profile; no evidence to change exact DTW."
        )
    rows.append(
        {
            "option": "FastDTW",
            "decision": fastdtw_decision,
            "reason": fastdtw_reason,
            "required_guard": "Open a separate implementation issue; require pose33_v3 golden and body_core fixture score equality.",
        }
    )
    rows.append(
        {
            "option": "Numba exact DTW",
            "decision": "candidate_only_if_dtw_dominates" if dtw_percent >= 35.0 else "defer",
            "reason": "Exact acceleration is safer than approximation, but adds packaging/runtime complexity.",
            "required_guard": "Separate issue with optional dependency strategy and exact score/path regression tests.",
        }
    )
    rows.append(
        {
            "option": "DTW window constraint",
            "decision": "defer",
            "reason": "Windowing can alter subsequence start/end and user-visible scores; current PR must not change thresholds or baseline.",
            "required_guard": "Only revisit with per-fixture score and interval equality, or explicit product decision to change scoring.",
        }
    )
    rows.append(
        {
            "option": "Raw/feature cache",
            "decision": "candidate_separate_issue" if sequence_percent >= 40.0 else "low_priority",
            "reason": "Caching preserves scoring semantics and targets sequence extraction cost, which is high in real-video runs."
            if sequence_percent >= 40.0
            else "Sequence extraction is not dominant in the current fixture profile.",
            "required_guard": "Cache key must include backend, model, pose_variant, feature_layout, normalizer, valid_conf_thr, and source file metadata.",
        }
    )
    rows.append(
        {
            "option": "Template query cache",
            "decision": "low_priority",
            "reason": "Template load/query selection is small and already uses compact npz templates.",
            "required_guard": "Can be folded into raw/feature cache if future batch profiles prove repeated query selection cost.",
        }
    )
    return rows


def _write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    cols = [
        "profile_id",
        "target",
        "mode",
        "stage",
        "seconds",
        "percent",
        "count",
        "frames",
        "fps",
        "combined_percent",
        "score",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            base = {
                "profile_id": rec.get("profile_id"),
                "target": rec.get("target"),
                "mode": rec.get("mode"),
                "frames": rec.get("frames"),
                "fps": rec.get("fps"),
                "combined_percent": rec.get("combined_percent"),
                "score": rec.get("score"),
            }
            for stage in rec.get("stages", []):
                row = dict(base)
                row.update(stage)
                writer.writerow(row)


def write_profile(out_dir: Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "offline_matching_profile.json"
    csv_path = out_dir / "offline_matching_profile.csv"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(csv_path, payload["records"])
    return json_path, csv_path
