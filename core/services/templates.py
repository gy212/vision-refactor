# -*- coding: utf-8 -*-
"""从标准动作视频生成 pose33_v3 比对模板、双摄配对建库与长视频自动裁剪复核（CompareWindow、制作模板弹窗、CLI、batch 共用）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event
import uuid

import numpy as np

from core.foundation.atomic_io import atomic_commit_staged, temporary_sibling
from core.foundation.paths import templates_dir
from core.foundation.signal import masked_motion_energy
from core.foundation.tasks import Cancelled, from_stopped
from core.pose.engine import EngineSpec
from core.pose.extract import FORMAL, extract_pose_sequence, formal_engine, pose_cache
from core.pose.features import ProgressCb, extract_features
from core.pose.layouts import POSE33_V3
from core.pose.normalize import (
    AXIS_ORIENTATION_KEY,
    AXIS_ORIENTATION_UPRIGHT,
    normalize_pose_xy_v3,
)
from core.pose.pair_extract import ParallelFlag, can_parallel_pose_pair, extract_pose_pair
from core.pose.validity import DEFAULT_VALID_CONF_THR, MEDIAPIPE_VALIDITY_POLICY
from core.services.preview import export_match_preview
from core.services.template_quality import (
    TemplateAutoCropAnalysis,
    TemplateAutoCropReviewRequired,
    TemplateQualityReport,
    analyze_template_auto_crop,
    assess_template_quality,
    resolve_pair_targets,
    validate_frame_bounds,
    validate_pair_frame_ranges,
)

_DEFAULT_EXTRACT_FEATURES = extract_features
_DEFAULT_EXTRACT_POSE_SEQUENCE = extract_pose_sequence


@dataclass(frozen=True)
class TemplateCreateResult:
    """单路模板建库产物及质量摘要。"""

    view: str
    path: Path
    start_frame: int
    end_frame: int
    frame_count: int
    fps: float
    quality: TemplateQualityReport
    preview_path: Path | None = None


@dataclass(frozen=True)
class _StagedTemplate:
    """待原子写盘的单路模板载荷（特征、逐关节有效掩码、元数据与预览信息）。"""

    view: str
    video_path: Path
    target: Path
    seg_feats: np.ndarray
    seg_valid_mask: np.ndarray | None
    meta: dict
    quality: TemplateQualityReport
    start_i: int
    end_i: int
    fps: float


def _extract_pose_and_features(
    video_path: Path,
    *,
    pose_variant: str,
    decode_threads: int | None = None,
    progress_cb: ProgressCb | None = None,
    stop_evt: Event | None = None,
) -> tuple[object | None, np.ndarray, np.ndarray | None, float]:
    """单次顺序提取姿态序列、pose33_v3 特征与逐关节有效掩码；支持测试替身对 ``extract_features`` 的 monkeypatch。"""
    if extract_features is not _DEFAULT_EXTRACT_FEATURES:
        feats, fps, _view = extract_features(
            video_path,
            pose_variant=pose_variant,
            workers=1,
            normalizer=normalize_pose_xy_v3,
            progress_cb=progress_cb,
            stop_evt=stop_evt,
        )
        arr = np.asarray(feats, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[0] <= 0:
            raise RuntimeError("视频为空或无法读取帧")
        return None, arr, None, float(fps)

    def progress(done: int, total: int) -> None:
        if progress_cb is not None:
            progress_cb("提取骨架特征", done, total)

    cancel = from_stopped(stop_evt.is_set) if stop_evt is not None else None
    extra = {"decode_threads": decode_threads} if decode_threads is not None else {}
    try:
        pose_seq = extract_pose_sequence(
            video_path,
            formal_engine(pose_variant),
            FORMAL,
            workers=1,
            cancel=cancel,
            progress=progress,
            **extra,
        )
        if cancel is not None:
            cancel.raise_if_cancelled()
    except Cancelled:
        raise InterruptedError("姿态特征提取已取消") from None
    if pose_seq.decoded_count == 0 or len(pose_seq) == 0:
        raise RuntimeError("视频为空或无法读取帧")
    feats, valid_mask = pose_seq.features_with_mask(normalize_pose_xy_v3, tuple(POSE33_V3.shape))
    return pose_seq, feats.copy(), valid_mask.copy(), float(pose_seq.meta.fps)


def _resolve_crop_range(
    features: np.ndarray,
    *,
    fps: float,
    start: int | None,
    end: int | None,
    auto_crop: bool,
    valid_mask: np.ndarray | None = None,
) -> tuple[int, int, TemplateAutoCropAnalysis, str]:
    """校验显式起止帧或执行自动裁剪/整段截取，返回 ``(start_i, end_i, auto_crop, crop_selection)``。"""
    n_frames = int(features.shape[0])
    energy = masked_motion_energy(features, valid_mask)
    analysis = analyze_template_auto_crop(energy, fps=fps)

    if start is None and end is None:
        if auto_crop:
            if analysis.requires_review:
                raise TemplateAutoCropReviewRequired(analysis)
            return analysis.start_frame, analysis.end_frame, analysis, "auto"
        return 0, n_frames - 1, analysis, "full"

    start_i, end_i = validate_frame_bounds(n_frames, start, end)
    return start_i, end_i, analysis, "manual"


def _build_template_meta(
    video_path: Path,
    *,
    fps: float,
    total_frames: int,
    start_i: int,
    end_i: int,
    pose_variant: str,
    crop_selection: str,
    analysis: TemplateAutoCropAnalysis,
    quality: TemplateQualityReport,
) -> dict:
    return {
        "video": str(video_path),
        "fps": float(fps),
        "frame_count": int(total_frames),
        "start_frame": int(start_i),
        "end_frame": int(end_i),
        "auto_start_frame": int(analysis.start_frame),
        "auto_end_frame": int(analysis.end_frame),
        "pose_variant": pose_variant,
        "feature_layout": POSE33_V3.name,
        "running_mode": "video",
        "cfg": asdict(
            EngineSpec(pose_variant=pose_variant, running_mode="video", enable_hands=False)
        ),
        # 模板 metadata 扩展（YOLO 迁移 S1 / Issue #6）：增量字段，向后兼容。
        "backend": "mediapipe",
        "model_name": f"pose_landmarker_{pose_variant}",
        "normalizer_version": "v3",
        AXIS_ORIENTATION_KEY: AXIS_ORIENTATION_UPRIGHT,
        "confidence_kind": "visibility",
        "validity_policy": MEDIAPIPE_VALIDITY_POLICY,
        "valid_conf_thr": float(DEFAULT_VALID_CONF_THR),
        "crop_selection": crop_selection,
        "selected_retained_ratio": float((end_i - start_i + 1) / max(1, total_frames)),
        "template_scope": "single_action",
        "template_quality": quality.to_meta(),
        **analysis.to_meta(),
    }


def _prepare_template_payload(
    video_path: Path,
    *,
    pose_variant: str,
    start: int | None = None,
    end: int | None = None,
    auto_crop: bool = True,
    validate_quality: bool = True,
    decode_threads: int | None = None,
    bounds_fn=None,
    progress_cb: ProgressCb | None = None,
    stop_evt: Event | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict, TemplateQualityReport, int, int, float]:
    pose_seq, features, valid_mask, fps = _extract_pose_and_features(
        video_path,
        pose_variant=pose_variant,
        decode_threads=decode_threads,
        progress_cb=progress_cb,
        stop_evt=stop_evt,
    )
    if bounds_fn is not None:
        start, end = bounds_fn(int(features.shape[0]), float(fps))
    start_i, end_i, analysis, crop_selection = _resolve_crop_range(
        features, fps=fps, start=start, end=end, auto_crop=auto_crop, valid_mask=valid_mask
    )
    seg_feats = features[start_i : end_i + 1]
    seg_mask = None if valid_mask is None else valid_mask[start_i : end_i + 1].copy()
    quality = assess_template_quality(
        pose_seq,
        seg_feats,
        start_i,
        end_i,
        seg_valid_mask=seg_mask,
        validate_quality=validate_quality,
    )
    meta = _build_template_meta(
        video_path,
        fps=fps,
        total_frames=int(features.shape[0]),
        start_i=start_i,
        end_i=end_i,
        pose_variant=pose_variant,
        crop_selection=crop_selection,
        analysis=analysis,
        quality=quality,
    )
    return seg_feats, seg_mask, meta, quality, start_i, end_i, float(fps)


def create_template_from_video(
    video_path: str | Path,
    *,
    pose_variant: str = "heavy",
    start: int | None = None,
    end: int | None = None,
    out_path: str | Path | None = None,
    workers: int = 1,
    preview: bool = False,
    auto_crop: bool = True,
    overwrite: bool = True,
    validate_quality: bool = True,
    progress_cb: ProgressCb | None = None,
    stop_evt: Event | None = None,
) -> Path:
    """从单段视频生成 ``pose33_v3`` 模板（强制顺序跟踪 ``workers=1``、严格边界与质量体检、原子落盘）。"""
    del workers  # 模板元数据固定为 VIDEO 顺序跟踪，统一走单线程保证与比对侧跟踪一致
    video_path = Path(video_path)
    out_dir = templates_dir()
    resolved_out = (
        Path(out_path) if out_path else (out_dir / f"{video_path.stem}_{pose_variant}.npz")
    )
    if not overwrite and resolved_out.exists():
        raise FileExistsError(f"模板文件已存在：{resolved_out}")

    seg_feats, seg_mask, meta, quality, start_i, end_i, fps = _prepare_template_payload(
        video_path,
        pose_variant=pose_variant,
        start=start,
        end=end,
        auto_crop=auto_crop,
        validate_quality=validate_quality,
        progress_cb=progress_cb,
        stop_evt=stop_evt,
    )
    results = _commit_staged_pair(
        [
            _StagedTemplate(
                view="single",
                video_path=video_path,
                target=resolved_out,
                seg_feats=seg_feats,
                seg_valid_mask=seg_mask,
                meta=meta,
                quality=quality,
                start_i=start_i,
                end_i=end_i,
                fps=fps,
            )
        ],
        pose_variant=pose_variant,
        preview=preview,
        overwrite=overwrite,
        progress_cb=progress_cb,
        stop_evt=stop_evt,
    )
    return results[0].path


def _preview_target_and_stale(target: Path, actual_preview: Path) -> tuple[Path, Path]:
    if actual_preview.suffix.lower() == ".avi":
        return target.with_suffix(".preview.avi"), target.with_suffix(".preview.mp4")
    return target.with_suffix(".preview.mp4"), target.with_suffix(".preview.avi")


def _stage_npz_and_previews(
    staged: Sequence[_StagedTemplate],
    *,
    pose_variant: str,
    preview: bool,
    progress_cb: ProgressCb | None,
    stop_evt: Event | None,
    tmp_cleanup: list[Path],
) -> tuple[list[tuple[Path, Path]], list[Path], list[Path | None]]:
    commit_pairs: list[tuple[Path, Path]] = []
    stale_previews: list[Path] = []
    staged_previews: list[Path | None] = []
    for item in staged:
        if stop_evt is not None and stop_evt.is_set():
            raise InterruptedError("模板生成已取消")
        item.target.parent.mkdir(parents=True, exist_ok=True)
        tmp_npz = temporary_sibling(item.target)
        tmp_cleanup.append(tmp_npz)
        payload: dict[str, object] = {
            "features": item.seg_feats,
            "meta": np.array(item.meta, dtype=object),
        }
        if item.seg_valid_mask is not None:
            payload["valid_mask"] = item.seg_valid_mask
        with open(tmp_npz, "wb") as fh:
            np.savez_compressed(fh, **payload)
        commit_pairs.append((tmp_npz, item.target))

    for item in staged:
        if not preview:
            staged_previews.append(None)
            continue
        if stop_evt is not None and stop_evt.is_set():
            raise InterruptedError("模板生成已取消")
        if progress_cb is not None:
            progress_cb("导出模板预览", 0, 1)
        tmp_req = item.target.with_name(f"_tmp_{uuid.uuid4().hex}.preview.mp4")
        tmp_cleanup.extend((tmp_req, tmp_req.with_suffix(".avi")))
        actual_tmp = export_match_preview(
            item.video_path,
            out_path=tmp_req,
            start_frame=item.start_i,
            end_frame=item.end_i,
            pose_variant=pose_variant,
            progress_cb=progress_cb,
            stop_evt=stop_evt,
        )
        tmp_cleanup.append(actual_tmp)
        final_prev, stale_prev = _preview_target_and_stale(item.target, actual_tmp)
        commit_pairs.append((actual_tmp, final_prev))
        stale_previews.append(stale_prev)
        staged_previews.append(final_prev)
    return commit_pairs, stale_previews, staged_previews


def _commit_staged_pair(
    staged: Sequence[_StagedTemplate],
    *,
    pose_variant: str,
    preview: bool,
    overwrite: bool,
    progress_cb: ProgressCb | None,
    stop_evt: Event | None,
) -> list[TemplateCreateResult]:
    if stop_evt is not None and stop_evt.is_set():
        raise InterruptedError("模板生成已取消")
    for item in staged:
        if not overwrite and item.target.exists():
            raise FileExistsError(f"模板文件已存在：{item.target}")

    tmp_cleanup: list[Path] = []
    try:
        commit_pairs, stale_previews, staged_previews = _stage_npz_and_previews(
            staged,
            pose_variant=pose_variant,
            preview=preview,
            progress_cb=progress_cb,
            stop_evt=stop_evt,
            tmp_cleanup=tmp_cleanup,
        )
        if stop_evt is not None and stop_evt.is_set():
            raise InterruptedError("模板生成已取消")
        for item in staged:
            if not overwrite and item.target.exists():
                raise FileExistsError(f"模板文件已存在：{item.target}")
        atomic_commit_staged(commit_pairs)
        for stale in stale_previews:
            stale.unlink(missing_ok=True)
    finally:
        for path in dict.fromkeys(tmp_cleanup):
            path.unlink(missing_ok=True)

    return [
        TemplateCreateResult(
            view=item.view,
            path=item.target,
            start_frame=item.start_i,
            end_frame=item.end_i,
            frame_count=int(item.seg_feats.shape[0]),
            fps=float(item.fps),
            quality=item.quality,
            preview_path=prev_path,
        )
        for item, prev_path in zip(staged, staged_previews)
    ]


def _warm_template_pair(
    videos: Mapping[str, str | Path],
    *,
    pose_variant: str,
    parallel: ParallelFlag | None,
    decode_threads: int | None,
    progress_cb: ProgressCb | None,
    stop_evt: Event | None,
) -> None:
    """双路建库在 ``pose_cache`` 内复用 ``extract_pose_pair`` 顺序提点，资源紧张时退回串行。"""
    if (
        len(videos) != 2
        or extract_features is not _DEFAULT_EXTRACT_FEATURES
        or extract_pose_sequence is not _DEFAULT_EXTRACT_POSE_SEQUENCE
    ):
        return
    paths = [Path(raw) for raw in videos.values()]
    progress = (
        (lambda done, total: progress_cb("提取骨架特征", done, total))
        if progress_cb is not None
        else None
    )
    cancel = from_stopped(stop_evt.is_set) if stop_evt is not None else None
    effective_parallel: ParallelFlag = can_parallel_pose_pair() if parallel is None else parallel
    extra = {"decode_threads": decode_threads} if decode_threads is not None else {}
    try:
        extract_pose_pair(
            paths[0],
            paths[1],
            formal_engine(pose_variant),
            FORMAL,
            parallel=effective_parallel,
            cancel=cancel,
            progress=progress,
            **extra,
        )
        if cancel is not None:
            cancel.raise_if_cancelled()
    except Cancelled:
        raise InterruptedError("姿态特征提取已取消") from None


def create_template_pair(
    videos: Mapping[str, str | Path],
    *,
    action_name: str = "",
    out_paths: Mapping[str, str | Path] | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    frame_ranges: Mapping[str, tuple[int, int]] | None = None,
    out_dir: str | Path | None = None,
    pose_variant: str = "heavy",
    auto_crop: bool = False,
    validate_quality: bool = True,
    preview: bool = False,
    overwrite: bool = True,
    parallel: ParallelFlag | None = None,
    decode_threads: int | None = None,
    progress_cb: ProgressCb | None = None,
    stop_evt: Event | None = None,
) -> list[TemplateCreateResult]:
    """按动作名或显式路径为单路或正/侧双路建库（双路复用共享提取原语，全视角体检通过后再统一原子写盘）。"""
    if not videos:
        raise ValueError("至少需要提供一路视频")
    if start_s is not None and end_s is not None and float(start_s) > float(end_s):
        raise ValueError(f"起始时间 {start_s:.2f}s 不能大于结束时间 {end_s:.2f}s")
    validate_pair_frame_ranges(videos, frame_ranges)

    paths = resolve_pair_targets(
        videos, action_name=action_name, out_dir=out_dir, out_paths=out_paths
    )
    if not overwrite:
        for target in paths.values():
            if target.exists():
                raise FileExistsError(f"模板文件已存在：{target}")
    if stop_evt is not None and stop_evt.is_set():
        raise InterruptedError("姿态特征提取已取消")

    use_auto_crop = bool(auto_crop and start_s is None and end_s is None and frame_ranges is None)
    staged: list[_StagedTemplate] = []
    with pose_cache():
        _warm_template_pair(
            videos,
            pose_variant=pose_variant,
            parallel=parallel,
            decode_threads=decode_threads,
            progress_cb=progress_cb,
            stop_evt=stop_evt,
        )
        for view, raw_video in videos.items():
            if stop_evt is not None and stop_evt.is_set():
                raise InterruptedError("姿态特征提取已取消")
            video_path = Path(raw_video)

            def _bounds(n_frames: int, fps: float, v: str = view) -> tuple[int, int]:
                return _pair_frame_bounds(
                    view=v,
                    n_frames=n_frames,
                    fps=fps,
                    start_s=start_s,
                    end_s=end_s,
                    frame_ranges=frame_ranges,
                )

            seg_feats, seg_mask, meta, quality, start_i, end_i, fps = _prepare_template_payload(
                video_path,
                pose_variant=pose_variant,
                auto_crop=use_auto_crop,
                validate_quality=validate_quality,
                decode_threads=decode_threads,
                bounds_fn=None if use_auto_crop else _bounds,
                progress_cb=progress_cb,
                stop_evt=stop_evt,
            )
            staged.append(
                _StagedTemplate(
                    view=view,
                    video_path=video_path,
                    target=paths[view],
                    seg_feats=seg_feats,
                    seg_valid_mask=seg_mask,
                    meta=meta,
                    quality=quality,
                    start_i=start_i,
                    end_i=end_i,
                    fps=fps,
                )
            )

    return _commit_staged_pair(
        staged,
        pose_variant=pose_variant,
        preview=preview,
        overwrite=overwrite,
        progress_cb=progress_cb,
        stop_evt=stop_evt,
    )


def _pair_frame_bounds(
    *,
    view: str,
    n_frames: int,
    fps: float,
    start_s: float | None,
    end_s: float | None,
    frame_ranges: Mapping[str, tuple[int, int]] | None,
) -> tuple[int, int]:
    if frame_ranges is not None and view in frame_ranges:
        s_raw, e_raw = frame_ranges[view]
        return int(s_raw), int(e_raw)
    if start_s is not None or end_s is not None:
        fps_val = float(fps or 30.0)
        s_i = (
            0
            if start_s is None
            else max(0, min(n_frames - 1, int(round(float(start_s) * fps_val))))
        )
        e_i = (
            (n_frames - 1)
            if end_s is None
            else max(0, min(n_frames - 1, int(round(float(end_s) * fps_val))))
        )
        return s_i, e_i
    return 0, n_frames - 1
