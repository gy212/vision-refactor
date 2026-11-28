# -*- coding: utf-8 -*-
r"""S0b 决策 Spike：YOLO vs MediaPipe 基线对照脚本（临时脚本，不接主链路）。

用途
====
对照 issue #2（S0b）：用一份独立脚本跑通 YOLO-pose 与 MediaPipe-pose 在同一批
样本上的关键点提取对照，导出 keypoints、track_id、FPS、漏检帧率、关键点抖动、
初始化耗时等客观数据，供 ``docs/yolo_baseline_report.md`` 的预注册阈值表对照。

强约束（来自迁移计划 / AGENTS.md）
================================
- 本脚本 **不得被主链路 import**，**不得修改主代码**。它只读视频、跑两套后端、
  写 JSON/CSV 到 ``outputs/spike/``。
- YOLO COCO17 → BlazePose33 的映射复用 ``core.pose.backends.yolo`` 权威常量：
  缺失点一律置 ``valid=False``，**绝不伪造成有效点**。
- 抖动/相关性等"对照"指标只在 **两套后端都判定有效** 的关键点上计算。

运行示例
========
::

    .\.venv\Scripts\python.exe -m analysis.spike_yolo_baseline \
        --samples docs/yolo_eval_samples.json \
        --yolo-model models/yolo11n-pose.pt \
        --pose-variant full \
        --out outputs/spike
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# 降低原生日志噪声，保持与主链路一致的安静度。
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")

import cv2  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:  # 直接运行脚本时也能导入 core
    sys.path.insert(0, str(_REPO_ROOT))

from analysis.yolo_report import (  # noqa: E402
    YOLO_ARTIFACT_METADATA,
    BackendRun,
    append_keypoints_jsonl,
    collect_analysis_env,
    summarize_spike,
    write_spike_csv,
)
from core.media import open_video  # noqa: E402
from core.pose.backends.yolo import (  # noqa: E402
    BLAZE33_MISSING_IN_COCO17,
    BODY_CORE_V1_VALID_INDICES as BODY_CORE_V1_INDICES,
    COCO17_TO_BLAZE33,
)


def run_mediapipe(video_path: Path, *, pose_variant: str, models_dir: Path) -> BackendRun:
    """运行 MediaPipe PoseLandmarker 并采集逐帧关键点与推理耗时。"""
    import mediapipe as mp

    source = open_video(video_path)  # 打不开时抛 VideoOpenError
    fps = source.meta.fps

    pose_path = models_dir / f"pose_landmarker_{pose_variant}.task"
    if not pose_path.exists():
        source.close()
        from core.pose import missing_model_message  # 提示文案唯一来源

        raise FileNotFoundError(missing_model_message("pose_path", path=pose_path))

    t_init = time.perf_counter()
    landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(
        mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
        )
    )
    init_sec = time.perf_counter() - t_init

    run = BackendRun(
        backend="mediapipe", model_name=f"pose_landmarker_{pose_variant}", init_sec=init_sec
    )
    lms: list[np.ndarray] = []
    masks: list[np.ndarray] = []

    i = 0
    for decoded in source:
        frame = decoded.bgr
        t_wall = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(i * 1000.0 / fps)

        t_inf = time.perf_counter()
        res = landmarker.detect_for_video(mp_image, ts)
        run.infer_sec += time.perf_counter() - t_inf

        arr = np.zeros((33, 4), dtype=np.float32)
        mask = np.zeros((33,), dtype=bool)
        pose_landmarks = res.pose_landmarks[0] if getattr(res, "pose_landmarks", None) else None
        if pose_landmarks is not None:
            run.n_detected += 1
            for j in range(min(33, len(pose_landmarks))):
                lm = pose_landmarks[j]
                vis = float(getattr(lm, "visibility", 0.0))
                arr[j] = (float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0)), vis)
                mask[j] = vis >= 0.5
        run.person_counts.append(1 if pose_landmarks is not None else 0)
        run.track_ids.append(None)
        run.selected_indices.append(0 if pose_landmarks is not None else None)
        run.boxes_xywh_norm.append(None)
        lms.append(arr)
        masks.append(mask)
        run.wall_sec += time.perf_counter() - t_wall
        i += 1

    source.close()
    landmarker.close()
    run.n_frames = i
    run.landmarks = np.stack(lms, axis=0) if lms else np.zeros((0, 33, 4), np.float32)
    run.valid_mask = np.stack(masks, axis=0) if masks else np.zeros((0, 33), bool)
    run.max_persons = 1
    run.extra["confidence_kind"] = "mp_visibility"
    run.extra["validity_policy"] = "visibility_thr"
    run.extra["valid_conf_thr"] = 0.5
    run.extra["fps"] = fps
    return run


@dataclass
class SimpleTrackAssigner:
    """Spike-only selected-target tracker for recording a reproducible track_id."""

    next_id: int = 1
    active_id: int | None = None
    active_box: np.ndarray | None = None
    missed: int = 0
    max_missed: int = 5
    max_center_dist: float = 0.18
    min_iou: float = 0.05

    def update(self, box_xywh_norm: list[float] | None) -> int | None:
        if box_xywh_norm is None:
            self.missed += 1
            if self.missed > self.max_missed:
                self.active_id = None
                self.active_box = None
            return None

        box = np.asarray(box_xywh_norm, dtype=np.float32)
        if self.active_id is None or self.active_box is None:
            return self._start_track(box)

        center_dist = float(np.linalg.norm(box[:2] - self.active_box[:2]))
        iou = _xywh_iou(self.active_box, box)
        if center_dist > self.max_center_dist and iou < self.min_iou:
            return self._start_track(box)

        self.active_box = box
        self.missed = 0
        return self.active_id

    def _start_track(self, box: np.ndarray) -> int:
        self.active_id = self.next_id
        self.next_id += 1
        self.active_box = box
        self.missed = 0
        return self.active_id


def run_yolo(
    video_path: Path,
    *,
    yolo_model: str,
    valid_conf_thr: float,
    imgsz: int = 640,
) -> BackendRun:
    """运行 Ultralytics YOLO-pose 并映射到 BlazePose33-like 布局。"""
    from ultralytics import YOLO

    source = open_video(video_path)  # 打不开时抛 VideoOpenError
    w, h, fps = source.meta.width, source.meta.height, source.meta.fps

    t_init = time.perf_counter()
    model = YOLO(yolo_model)
    init_sec = time.perf_counter() - t_init

    run = BackendRun(backend="yolo", model_name=Path(yolo_model).name, init_sec=init_sec)
    lms: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    track_assigner = SimpleTrackAssigner()

    i = 0
    for decoded in source:
        frame = decoded.bgr
        t_wall = time.perf_counter()
        t_inf = time.perf_counter()
        results = model.predict(frame, imgsz=imgsz, verbose=False, device="cpu")
        run.infer_sec += time.perf_counter() - t_inf

        arr = np.zeros((33, 4), dtype=np.float32)
        mask = np.zeros((33,), dtype=bool)
        n_persons = 0
        selected_idx: int | None = None
        selected_box_xywh_norm: list[float] | None = None
        res = results[0] if results else None
        kpts = getattr(res, "keypoints", None) if res is not None else None
        if kpts is not None and kpts.data is not None and len(kpts.data) > 0:
            n_persons = int(len(kpts.data))
            best = _select_main_person(res)
            selected_idx = best
            selected_box_xywh_norm = _box_xywh_norm(res, best, w, h)
            xy = kpts.xyn[best].cpu().numpy() if kpts.xyn is not None else None
            conf = kpts.conf[best].cpu().numpy() if kpts.conf is not None else None
            if xy is not None and xy.shape[0] >= 17:
                run.n_detected += 1
                for blaze_idx, coco_idx in COCO17_TO_BLAZE33.items():
                    c = float(conf[coco_idx]) if conf is not None else 0.0
                    arr[blaze_idx] = (float(xy[coco_idx, 0]), float(xy[coco_idx, 1]), 0.0, c)
                    mask[blaze_idx] = c >= valid_conf_thr
                for miss in BLAZE33_MISSING_IN_COCO17:
                    mask[miss] = False
        if n_persons > 1:
            run.multi_person_frames += 1
        run.max_persons = max(run.max_persons, n_persons)
        run.person_counts.append(n_persons)
        run.selected_indices.append(selected_idx)
        run.boxes_xywh_norm.append(selected_box_xywh_norm)
        run.track_ids.append(track_assigner.update(selected_box_xywh_norm))
        lms.append(arr)
        masks.append(mask)
        run.wall_sec += time.perf_counter() - t_wall
        i += 1

    source.close()
    run.n_frames = i
    run.landmarks = np.stack(lms, axis=0) if lms else np.zeros((0, 33, 4), np.float32)
    run.valid_mask = np.stack(masks, axis=0) if masks else np.zeros((0, 33), bool)
    run.extra["confidence_kind"] = "yolo_conf"
    run.extra["validity_policy"] = "confidence_thr"
    run.extra["valid_conf_thr"] = valid_conf_thr
    run.extra["calibration_status"] = "unvalidated"
    run.extra["fps"] = fps
    run.extra["width"] = w
    run.extra["height"] = h
    run.extra["track_policy"] = "spike_selected_largest_box_iou_center"
    run.extra["track_note"] = (
        "Spike-only track_id for data audit; production multi-person gate is S2."
    )
    return run


def _select_main_person(res: Any) -> int:
    """单人 MVP：从多实例里选主目标（按检测框面积最大）。多人正确性风险在 S2 处理。"""
    boxes = getattr(res, "boxes", None)
    if boxes is None or boxes.xywh is None or len(boxes.xywh) == 0:
        return 0
    xywh = boxes.xywh.cpu().numpy()
    areas = xywh[:, 2] * xywh[:, 3]
    return int(np.argmax(areas))


def _box_xywh_norm(res: Any, idx: int, width: int, height: int) -> list[float] | None:
    boxes = getattr(res, "boxes", None)
    if boxes is None or boxes.xywh is None or len(boxes.xywh) <= idx or width <= 0 or height <= 0:
        return None
    xywh = boxes.xywh[idx].cpu().numpy().astype(np.float32)
    return [
        round(float(xywh[0] / width), 6),
        round(float(xywh[1] / height), 6),
        round(float(xywh[2] / width), 6),
        round(float(xywh[3] / height), 6),
    ]


def _xywh_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = _xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = _xywh_to_xyxy(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _xywh_to_xyxy(box: np.ndarray) -> tuple[float, float, float, float]:
    x, y, w, h = [float(v) for v in box[:4]]
    return x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0


def temporal_jitter(run: BackendRun, indices: tuple[int, ...]) -> float | None:
    """逐帧位移（归一化坐标）的中位数，仅在该点连续两帧都有效时计入。"""
    if run.landmarks is None or run.valid_mask is None or run.n_frames < 2:
        return None
    lm = run.landmarks
    mask = run.valid_mask
    diffs: list[float] = []
    for idx in indices:
        for t in range(1, lm.shape[0]):
            if mask[t, idx] and mask[t - 1, idx]:
                d = float(np.linalg.norm(lm[t, idx, :2] - lm[t - 1, idx, :2]))
                if np.isfinite(d):
                    diffs.append(d)
    if not diffs:
        return None
    return float(np.median(diffs))


def cross_backend_position_diff(
    mp_run: BackendRun, yolo_run: BackendRun, indices: tuple[int, ...]
) -> dict[str, Any]:
    """两后端在共同有效关键点上的逐帧位置差（归一化坐标）。"""
    out: dict[str, Any] = {"compared_points": 0, "median_diff": None, "p90_diff": None}
    if mp_run.landmarks is None or yolo_run.landmarks is None:
        return out
    n = min(mp_run.landmarks.shape[0], yolo_run.landmarks.shape[0])
    if n <= 0:
        return out
    diffs: list[float] = []
    for t in range(n):
        for idx in indices:
            if bool(mp_run.valid_mask[t, idx]) and bool(yolo_run.valid_mask[t, idx]):
                d = float(
                    np.linalg.norm(mp_run.landmarks[t, idx, :2] - yolo_run.landmarks[t, idx, :2])
                )
                if np.isfinite(d):
                    diffs.append(d)
    if diffs:
        out["compared_points"] = len(diffs)
        out["median_diff"] = float(np.median(diffs))
        out["p90_diff"] = float(np.percentile(diffs, 90))
    return out


def _round_or_none(x: float | None, ndigits: int = 4) -> float | None:
    return None if x is None else round(float(x), ndigits)


def process_video(
    video_path: Path,
    *,
    pose_variant: str,
    yolo_model: str,
    models_dir: Path,
    yolo_conf_thr: float,
    keypoints_jsonl: Path | None = None,
) -> dict[str, Any]:
    print(f"[spike] 处理：{video_path}", flush=True)
    mp_run = run_mediapipe(video_path, pose_variant=pose_variant, models_dir=models_dir)
    yolo_run = run_yolo(video_path, yolo_model=yolo_model, valid_conf_thr=yolo_conf_thr)

    body_core = BODY_CORE_V1_INDICES
    yolo_meta = {
        **YOLO_ARTIFACT_METADATA,
        "model": yolo_run.model_name,
        "fps_infer": round(yolo_run.fps_infer, 3),
        "fps_wall": round(yolo_run.fps_wall, 3),
        "miss_rate": round(yolo_run.miss_rate, 4),
        "init_sec": round(yolo_run.init_sec, 3),
        "jitter_body_core": _round_or_none(temporal_jitter(yolo_run, body_core)),
        "multi_person_frames": yolo_run.multi_person_frames,
        "max_persons": yolo_run.max_persons,
        "track_policy": yolo_run.extra.get("track_policy"),
    }
    rec: dict[str, Any] = {
        "video": str(video_path),
        "frames": mp_run.n_frames,
        "mediapipe": {
            "model": mp_run.model_name,
            "fps_infer": round(mp_run.fps_infer, 3),
            "fps_wall": round(mp_run.fps_wall, 3),
            "miss_rate": round(mp_run.miss_rate, 4),
            "init_sec": round(mp_run.init_sec, 3),
            "jitter_body_core": _round_or_none(temporal_jitter(mp_run, body_core)),
        },
        "yolo": yolo_meta,
        "cross_backend_body_core_diff": cross_backend_position_diff(mp_run, yolo_run, body_core),
        "fps_speedup_infer": _round_or_none(
            yolo_run.fps_infer / mp_run.fps_infer if mp_run.fps_infer > 0 else None
        ),
    }
    if keypoints_jsonl is not None:
        append_keypoints_jsonl(keypoints_jsonl, video_path, mp_run, yolo_run)
        rec["keypoints_export"] = str(keypoints_jsonl)
    return rec


def load_samples(samples_json: Path) -> list[Path]:
    data = json.loads(samples_json.read_text(encoding="utf-8"))
    items = data.get("samples", []) if isinstance(data, dict) else data
    paths: list[Path] = []
    base = samples_json.resolve().parent.parent  # 仓库根（docs/ 的上一级）
    for it in items:
        p = it["path"] if isinstance(it, dict) else str(it)
        pp = Path(p)
        if not pp.is_absolute():
            pp = base / pp
        paths.append(pp)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S0b YOLO vs MediaPipe 基线对照 spike（不接主链路）")
    ap.add_argument(
        "--samples", type=str, default=None, help="样本清单 JSON（docs/yolo_eval_samples.json）"
    )
    ap.add_argument("--video", type=str, default=None, help="单个视频路径（与 --samples 二选一）")
    ap.add_argument("--yolo-model", type=str, default="models/yolo11n-pose.pt")
    ap.add_argument("--pose-variant", type=str, default="full", choices=["lite", "full", "heavy"])
    ap.add_argument("--models-dir", type=str, default="models")
    ap.add_argument(
        "--yolo-conf-thr", type=float, default=0.5, help="YOLO 有效性占位阈值（待 S3 标定）"
    )
    ap.add_argument("--out", type=str, default="outputs/spike")
    ap.add_argument(
        "--no-keypoints-export",
        action="store_true",
        help="不写出 spike_keypoints.jsonl（默认写出 YOLO/MediaPipe keypoints 与 track_id）",
    )
    args = ap.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    models_dir = (repo_root / args.models_dir).resolve()

    if args.video:
        videos = [Path(args.video)]
    elif args.samples:
        videos = load_samples(Path(args.samples))
    else:
        ap.error("必须提供 --samples 或 --video 之一")
        return 2

    out_dir = (repo_root / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    keypoints_jsonl = None if args.no_keypoints_export else out_dir / "spike_keypoints.jsonl"
    if keypoints_jsonl is not None and keypoints_jsonl.exists():
        keypoints_jsonl.unlink()

    env = collect_analysis_env()
    print(f"[spike] 环境：{json.dumps(env, ensure_ascii=False)}", flush=True)

    records: list[dict[str, Any]] = []
    for v in videos:
        if not v.exists():
            print(f"[spike] 跳过（文件不存在）：{v}", flush=True)
            continue
        try:
            records.append(
                process_video(
                    v,
                    pose_variant=args.pose_variant,
                    yolo_model=str((repo_root / args.yolo_model).resolve()),
                    models_dir=models_dir,
                    yolo_conf_thr=args.yolo_conf_thr,
                    keypoints_jsonl=keypoints_jsonl,
                )
            )
        except Exception as exc:
            print(f"[spike] 处理失败：{v} -> {exc}", flush=True)
            records.append({"video": str(v), "error": str(exc)})

    summary = summarize_spike(records)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": env,
        "yolo_model": args.yolo_model,
        "pose_variant": args.pose_variant,
        "yolo_conf_thr": args.yolo_conf_thr,
        "note": "YOLO valid_conf_thr 为待标定占位值；YOLO 分数 calibration_status=unvalidated，不得对外评分。",
        "summary": summary,
        "records": records,
    }

    json_path = out_dir / "spike_baseline.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_spike_csv(out_dir / "spike_baseline.csv", records)
    print(f"[spike] 已写出：{json_path}", flush=True)
    if keypoints_jsonl is not None:
        print(f"[spike] 已写出 keypoints：{keypoints_jsonl}", flush=True)
    print(f"[spike] 汇总：{json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
