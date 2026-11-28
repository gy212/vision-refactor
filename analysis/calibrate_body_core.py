# -*- coding: utf-8 -*-
r"""S3 标定与基准报告：body_core_v1 三路对照 + 阈值标定（YOLO 迁移 Issue #10）。

用途
====
在同一批样本上跑三路特征提取与模板匹配（MediaPipe ``pose33_v3``、MediaPipe
``body_core_v1``、YOLO ``body_core_v1``），通过跨视频成对匹配矩阵产出对照数字，
用于标定 ``body_core_v1`` DTW baseline 与 YOLO ``valid_conf_thr``。

成对匹配统计、baseline 标定与报表输出见 ``analysis/calibration_stats.py``；
共用 YOLO 产物元数据与环境采集见 ``analysis/yolo_report.py``。

运行示例
========
::

    .\.venv\Scripts\python.exe -m analysis.calibrate_body_core \
        --samples docs/yolo_eval_samples.json \
        --yolo-model models/yolo11n-pose.pt \
        --pose-variant full \
        --out outputs/calib_body_core
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# 降低原生日志噪声，保持与主链路一致的安静度。
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")

# 允许以脚本或模块方式运行。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from analysis.calibration_stats import (  # noqa: E402
    PASS_SCORE_THR,
    SampleFeatures,
    calibrate_bodycore_baseline,
    mae,
    pairwise_matrix,
    passfail_consistency,
    pearson,
    print_calibration_summary,
    summarize_pairwise_metrics,
    write_calibration_outputs,
)
from analysis.yolo_report import (  # noqa: E402
    YOLO_ARTIFACT_METADATA,
    collect_analysis_env,
)
from core.evaluation import POSE33_BASELINE  # noqa: E402
from core.foundation import load_npz, npz_meta  # noqa: E402
from core.pose import (  # noqa: E402
    BODY_CORE_V1,
    POSE33_V3,
    as_landmark_objects,
    normalize_pose_body_core_v1,
    normalize_pose_xy_v3,
)
from core.pose.backends.yolo import evaluate_multi_person_gate  # noqa: E402

# YOLO valid_conf_thr 扫描网格（标定用）。
YOLO_CONF_THR_GRID: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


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


def _cache_file(out_dir: Path, sample_id: str) -> Path:
    return out_dir / "raw_cache" / f"{sample_id}.npz"


def extract_or_load_cache(
    sample: dict,
    *,
    pose_variant: str,
    yolo_model: str | Path | None,
    out_dir: Path,
    end_frame: int | None,
    force: bool,
) -> RawCache:
    sid = sample["id"]
    vp = Path(sample["path"])
    cf = _cache_file(out_dir, sid)
    if cf.exists() and not force:
        d = load_npz(cf)
        meta = npz_meta(d)
        print(f"[cache] {sid} <- {cf.name}")
        return RawCache(
            sample_id=sid,
            video_path=str(vp),
            view=str(sample.get("view", "mixed")),
            multi_person=(sample.get("multi_person") is True),
            mp_landmarks=d["mp_landmarks"],
            mp_valid_mask=d["mp_valid_mask"],
            mp_fps=float(meta["mp_fps"]),
            mp_infer_sec=float(meta["mp_infer_sec"]),
            mp_frames=int(meta["mp_frames"]),
            yolo_landmarks=d["yolo_landmarks"],
            yolo_fps=float(meta["yolo_fps"]),
            yolo_infer_sec=float(meta["yolo_infer_sec"]),
            yolo_frames=int(meta["yolo_frames"]),
            yolo_num_persons_per_frame=list(meta.get("yolo_num_persons_per_frame", [])),
        )

    from core.pose import extract_pose_raw
    from core.pose.backends.yolo import extract_yolo_landmark_series

    print(f"[extract] {sid} <- {vp}")
    t0 = time.perf_counter()
    mp_landmarks, mp_meta = extract_pose_raw(vp, pose_variant=pose_variant, end_frame=end_frame)
    mp_infer = time.perf_counter() - t0

    t0 = time.perf_counter()
    yolo_landmarks, _v, yolo_meta = extract_yolo_landmark_series(
        vp, yolo_model=yolo_model, valid_conf_thr=0.0, end_frame=end_frame
    )
    yolo_infer = time.perf_counter() - t0

    cache = RawCache(
        sample_id=sid,
        video_path=str(vp),
        view=str(sample.get("view", "mixed")),
        multi_person=(sample.get("multi_person") is True),
        mp_landmarks=mp_landmarks,
        mp_valid_mask=np.asarray(mp_meta.get("valid_mask"), dtype=bool),
        mp_fps=float(mp_meta.get("fps") or 30.0),
        mp_infer_sec=float(mp_infer),
        mp_frames=int(mp_landmarks.shape[0]),
        yolo_landmarks=yolo_landmarks,
        yolo_fps=float(yolo_meta.get("fps") or 30.0),
        yolo_infer_sec=float(yolo_infer),
        yolo_frames=int(yolo_landmarks.shape[0]),
        yolo_num_persons_per_frame=list(yolo_meta.get("num_persons_per_frame", [])),
    )

    cf.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cf,
        mp_landmarks=cache.mp_landmarks,
        mp_valid_mask=cache.mp_valid_mask,
        yolo_landmarks=cache.yolo_landmarks,
        meta=np.array(
            {
                "mp_fps": cache.mp_fps,
                "mp_infer_sec": cache.mp_infer_sec,
                "mp_frames": cache.mp_frames,
                "yolo_fps": cache.yolo_fps,
                "yolo_infer_sec": cache.yolo_infer_sec,
                "yolo_frames": cache.yolo_frames,
                "yolo_num_persons_per_frame": cache.yolo_num_persons_per_frame,
                "yolo_artifact_metadata": dict(YOLO_ARTIFACT_METADATA),
                **{f"yolo_{key}": value for key, value in YOLO_ARTIFACT_METADATA.items()},
            },
            dtype=object,
        ),
    )
    return cache


def _derive_valid_mask_from_conf(landmarks: np.ndarray, thr: float) -> np.ndarray:
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape[0] == 0:
        return np.zeros((0, 33), dtype=bool)
    return arr[..., 3] >= float(thr)


def derive_pose33_features(landmarks: np.ndarray) -> np.ndarray:
    feats: list[np.ndarray] = []
    zero = np.zeros(tuple(int(x) for x in POSE33_V3.shape), dtype=np.float32)
    for t in range(int(landmarks.shape[0])):
        f = normalize_pose_xy_v3(as_landmark_objects(landmarks[t]))
        if f is None:
            f = feats[-1].copy() if feats else zero.copy()
        feats.append(f)
    if not feats:
        return np.zeros((0, *POSE33_V3.shape), dtype=np.float32)
    return np.stack(feats, axis=0).astype(np.float32)


def derive_body_core_features(
    landmarks: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, int]:
    feats: list[np.ndarray] = []
    zero = np.zeros(tuple(int(x) for x in BODY_CORE_V1.shape), dtype=np.float32)
    core_idx = np.asarray(BODY_CORE_V1.source_indices, dtype=int)
    valid_core_frames = 0
    for t in range(int(landmarks.shape[0])):
        core_valid = bool(np.all(valid_mask[t, core_idx]))
        f = normalize_pose_body_core_v1(landmarks[t]) if core_valid else None
        if f is None:
            f = feats[-1].copy() if feats else zero.copy()
        else:
            valid_core_frames += 1
        feats.append(f)
    if not feats:
        return np.zeros((0, *BODY_CORE_V1.shape), dtype=np.float32), 0
    return np.stack(feats, axis=0).astype(np.float32), int(valid_core_frames)


def build_features(cache: RawCache, *, yolo_conf_thr: float) -> SampleFeatures:
    pose33 = derive_pose33_features(cache.mp_landmarks)
    mp_bc, mp_bc_valid = derive_body_core_features(cache.mp_landmarks, cache.mp_valid_mask)
    yolo_valid = _derive_valid_mask_from_conf(cache.yolo_landmarks, yolo_conf_thr)
    yolo_bc, yolo_bc_valid = derive_body_core_features(cache.yolo_landmarks, yolo_valid)

    n_mp = max(1, cache.mp_frames)
    n_yolo = max(1, cache.yolo_frames)
    mp_fail = (
        float(np.mean(~np.any(cache.mp_valid_mask, axis=1)))
        if cache.mp_valid_mask.shape[0]
        else 0.0
    )
    yolo_any = (
        np.any(cache.yolo_landmarks[..., 3] > 0.0, axis=1)
        if cache.yolo_landmarks.shape[0]
        else np.zeros((0,), bool)
    )
    yolo_fail = float(np.mean(~yolo_any)) if yolo_any.shape[0] else 0.0

    return SampleFeatures(
        sample_id=cache.sample_id,
        view=cache.view,
        pose33=pose33,
        mp_bodycore=mp_bc,
        mp_bodycore_valid_ratio=float(mp_bc_valid) / n_mp,
        yolo_bodycore=yolo_bc,
        yolo_bodycore_valid_ratio=float(yolo_bc_valid) / n_yolo,
        mp_fail_ratio=mp_fail,
        yolo_fail_ratio=yolo_fail,
    )


def _load_caches(args: argparse.Namespace, out_dir: Path) -> dict[str, RawCache]:
    """按样本清单（可选 ``--only`` 过滤）提取或读回每个样本的原始缓存；缺失的样本跳过。"""
    samples_cfg = json.loads(Path(args.samples).read_text(encoding="utf-8"))
    samples = samples_cfg.get("samples", [])
    if args.only:
        only = {s.strip() for s in args.only.split(",")}
        samples = [s for s in samples if s.get("id") in only]
    caches: dict[str, RawCache] = {}
    for s in samples:
        if not Path(s["path"]).exists():
            print(f"[skip] 样本不存在：{s['id']} -> {s['path']}")
            continue
        caches[s["id"]] = extract_or_load_cache(
            s,
            pose_variant=args.pose_variant,
            yolo_model=args.yolo_model,
            out_dir=out_dir,
            end_frame=(args.max_frames - 1) if args.max_frames else None,
            force=args.force_extract,
        )
    return caches


def _single_person_ids(caches: dict[str, RawCache]) -> list[str]:
    """标定统计集：声明非多人且多人闸门未触发的样本。"""
    gate_review = {
        sid: bool(evaluate_multi_person_gate(c.yolo_num_persons_per_frame)["review_required"])
        for sid, c in caches.items()
    }
    return [sid for sid, c in caches.items() if (not c.multi_person) and (not gate_review[sid])]


def _conf_sweep_row(
    thr: float, caches: dict[str, RawCache], single_ids: list[str], baseline_bodycore: float
) -> dict:
    """一个 YOLO valid_conf_thr 下的跨视频对一致性与有效帧率（只重算 YOLO body_core 特征）。"""
    feats_thr = {sid: build_features(caches[sid], yolo_conf_thr=thr) for sid in single_ids}
    rows_thr = pairwise_matrix(feats_thr, baseline_bodycore=baseline_bodycore)
    cross_thr = [r for r in rows_thr if not r["self"]]
    yb = [r["yolo_bodycore_score"] for r in cross_thr]
    mb = [r["mp_bodycore_score"] for r in cross_thr]
    pose33 = [r["pose33_score"] for r in cross_thr]
    valid_ratios = [f.yolo_bodycore_valid_ratio for f in feats_thr.values()]
    return {
        "yolo_conf_thr": float(thr),
        "corr_yolo_vs_mp_bodycore": pearson(yb, mb),
        "mae_yolo_vs_mp_bodycore": mae(yb, mb),
        "passfail_consistency_yolo_vs_pose33": passfail_consistency(pose33, yb, PASS_SCORE_THR),
        "passfail_consistency_yolo_vs_mp_bodycore": passfail_consistency(mb, yb, PASS_SCORE_THR),
        "n_cross_pairs": len(cross_thr),
        "yolo_bodycore_valid_ratio_mean": float(np.mean(valid_ratios)) if valid_ratios else None,
        "yolo_bodycore_valid_ratio_min": float(np.min(valid_ratios)) if valid_ratios else None,
        "yolo_bodycore_skip_ratio_max": float(1.0 - np.min(valid_ratios)) if valid_ratios else None,
        **{f"yolo_{key}": value for key, value in YOLO_ARTIFACT_METADATA.items()},
    }


def _gate_row(sid: str, c: RawCache, single_ids: list[str]) -> dict:
    """多人闸门展示行（全部样本）。"""
    gate = evaluate_multi_person_gate(c.yolo_num_persons_per_frame)
    return {
        "sample_id": sid,
        "declared_multi_person": (c.multi_person if c.multi_person else "unknown_or_false"),
        "max_persons": gate["max_persons"],
        "multi_person_frames": gate["multi_person_frames"],
        "review_required": gate["review_required"],
        "gate_status": gate["gate_status"],
        "in_calibration_set": sid in single_ids,
        **{f"yolo_{key}": value for key, value in YOLO_ARTIFACT_METADATA.items()},
    }


def _per_sample_row(sid: str, c: RawCache, f: SampleFeatures) -> dict:
    """逐样本基础统计：有效帧率、失败帧率、提取 FPS 与推理耗时。"""
    return {
        "sample_id": sid,
        "view": c.view,
        "frames_mp": c.mp_frames,
        "frames_yolo": c.yolo_frames,
        "extract_fps_mp": round(c.mp_frames / c.mp_infer_sec, 2) if c.mp_infer_sec > 0 else None,
        "extract_fps_yolo": round(c.yolo_frames / c.yolo_infer_sec, 2)
        if c.yolo_infer_sec > 0
        else None,
        "mp_infer_sec": round(c.mp_infer_sec, 3),
        "yolo_infer_sec": round(c.yolo_infer_sec, 3),
        "mp_fail_ratio": round(f.mp_fail_ratio, 4),
        "yolo_fail_ratio": round(f.yolo_fail_ratio, 4),
        "mp_bodycore_valid_ratio": round(f.mp_bodycore_valid_ratio, 4),
        "yolo_bodycore_valid_ratio": round(f.yolo_bodycore_valid_ratio, 4),
        **{f"yolo_{key}": value for key, value in YOLO_ARTIFACT_METADATA.items()},
    }


def run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    caches = _load_caches(args, out_dir)
    single_ids = _single_person_ids(caches)
    student_ids = [sid for sid in caches if sid not in single_ids]

    feats_calib = {
        sid: build_features(caches[sid], yolo_conf_thr=args.calib_conf_thr) for sid in single_ids
    }
    calib = calibrate_bodycore_baseline(
        pairwise_matrix(feats_calib, baseline_bodycore=POSE33_BASELINE)
    )
    baseline_bodycore = float(calib["baseline"])

    rows = pairwise_matrix(feats_calib, baseline_bodycore=baseline_bodycore)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "env": collect_analysis_env(),
        "pose_variant": args.pose_variant,
        "yolo_model": str(args.yolo_model),
        "yolo_artifact_metadata": dict(YOLO_ARTIFACT_METADATA),
        "pose33_baseline": POSE33_BASELINE,
        "calib_conf_thr_used": float(args.calib_conf_thr),
        "single_person_sample_ids": single_ids,
        "student_sample_ids": student_ids,
        "baseline_calibration": calib,
        "metrics": summarize_pairwise_metrics(rows, include_self=False),
        "metrics_with_self_match_sanity": summarize_pairwise_metrics(rows, include_self=True),
        "yolo_conf_thr_sweep": [
            _conf_sweep_row(thr, caches, single_ids, baseline_bodycore)
            for thr in YOLO_CONF_THR_GRID
        ],
        "multi_person_gate": [_gate_row(sid, c, single_ids) for sid, c in caches.items()],
        "per_sample": [
            _per_sample_row(
                sid, c, feats_calib.get(sid) or build_features(c, yolo_conf_thr=args.calib_conf_thr)
            )
            for sid, c in caches.items()
        ],
        "pairwise_rows": rows,
    }
    write_calibration_outputs(out_dir, summary)
    print_calibration_summary(out_dir, summary)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="S3 body_core_v1 三路对照 + 阈值标定（Issue #10）")
    p.add_argument("--samples", default="docs/yolo_eval_samples.json")
    p.add_argument("--yolo-model", default="models/yolo11n-pose.pt")
    p.add_argument("--pose-variant", default="full")
    p.add_argument("--out", default="outputs/calib_body_core")
    p.add_argument(
        "--calib-conf-thr",
        type=float,
        default=0.6,
        help="逐样本明细/标定使用的 YOLO valid_conf_thr",
    )
    p.add_argument("--only", default=None, help="只跑指定样本 id（逗号分隔）")
    p.add_argument("--max-frames", type=int, default=None, help="每段最多帧数（调试用）")
    p.add_argument("--force-extract", action="store_true", help="忽略磁盘缓存，强制重新推理")
    return p


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
