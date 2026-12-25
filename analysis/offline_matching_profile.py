# -*- coding: utf-8 -*-
"""Offline matching profile harness for S5 Issue #44 (staged vs production timing)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any
from collections.abc import Callable

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from analysis.offline_matching_report import (
    StageSet,
    decision_table,
    profile_env as _profile_env,
    summarize,
    write_profile,
)
from core.evaluation import (
    BODY_CORE_CALIBRATION_NOTE,
    BODY_CORE_V1_CALIBRATED_BASELINE,
    CALIBRATION_STATUS_UNVALIDATED,
    POSE33_BASELINE,
    active_window,
    compare_dual_templates as compare_video_to_dual_templates,
    load_template,
    match_body_core_template,
    match_query,
    match_query_with_mirror,
    multi_subsequence_matches,
    score_from_avg_cost,
    select_representative_cycle_range,
    split_front_side,
)
from core.foundation import find_active_range, load_npz, motion_energy, trimmed_mean
from core.media import DecodeOptions, open_video
from core.pose import (
    AXIS_ORIENTATION_KEY,
    AXIS_ORIENTATION_UPRIGHT,
    BODY_CORE_V1,
    DEFAULT_VALID_CONF_THR,
    POSE33_V3,
    as_landmark_objects,
    create_engine,
    derive_valid_mask,
    formal_engine,
    normalize_pose_body_core_v1,
    normalize_pose_xy,
    normalize_pose_xy_v1,
    normalize_pose_xy_v1_with_mask,
    normalize_pose_xy_v3,
    normalize_pose_xy_v3_with_mask,
    normalize_pose_xy_with_mask,
    pose_view_score,
)


def _score(avg_cost: float | None, baseline: float) -> float:
    return 0.0 if avg_cost is None else score_from_avg_cost(float(avg_cost), float(baseline))


def _safe_ratio(num: float, den: float) -> float:
    return float(num) / float(den) if float(den) > 0 else 0.0


def _normalizer_for_dual_templates(
    front_template: Path, side_template: Path
) -> tuple[Callable[[Any], np.ndarray | None], str]:
    version_f = load_template(front_template).normalizer_version
    if version_f != load_template(side_template).normalizer_version:
        raise ValueError("Front/side templates use different normalizer versions.")
    if version_f == "v3":
        return normalize_pose_xy_v3, "v3"
    return (normalize_pose_xy, "v2") if version_f == "v2" else (normalize_pose_xy_v1, "v1")


def _accumulate_pose33(
    poses: Any, *, stages: StageSet, normalizer: Callable[[Any], np.ndarray | None]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feats: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    views: list[float] = []
    last_view, zero = 0.0, np.zeros(tuple(int(x) for x in POSE33_V3.shape), dtype=np.float32)
    norm_with_mask = {
        normalize_pose_xy_v3: normalize_pose_xy_v3_with_mask,
        normalize_pose_xy: normalize_pose_xy_with_mask,
        normalize_pose_xy_v1: normalize_pose_xy_v1_with_mask,
    }.get(normalizer)
    for pose_landmarks in poses:
        with stages.time("feature_normalization_pose33"):
            if norm_with_mask is not None:
                f, m = norm_with_mask(pose_landmarks)
            else:
                f = normalizer(pose_landmarks)
                m = np.full((POSE33_V3.shape[0],), f is not None, dtype=bool)
        if f is None:
            f = feats[-1].copy() if feats else zero.copy()
        feats.append(f)
        masks.append(m)
        with stages.time("view_score"):
            v = pose_view_score(pose_landmarks, valid_conf_thr=DEFAULT_VALID_CONF_THR)
        last_view = float(v) if v is not None else last_view
        views.append(last_view)
    if not feats:
        z_f = np.zeros((0, *POSE33_V3.shape), dtype=np.float32)
        return z_f, np.zeros((0,), dtype=np.float32), np.zeros((0, POSE33_V3.shape[0]), dtype=bool)
    return (
        np.stack(feats).astype(np.float32),
        np.asarray(views, dtype=np.float32),
        np.stack(masks).astype(bool),
    )


def _normalize_pose33_from_raw(
    landmarks: np.ndarray,
    *,
    fps: float,
    stages: StageSet,
    normalizer: Callable[[Any], np.ndarray | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _accumulate_pose33(
        (as_landmark_objects(row) for row in np.asarray(landmarks, dtype=np.float32)),
        stages=stages,
        normalizer=normalizer,
    )


def _extract_pose33_from_video(
    video_path: Path,
    *,
    pose_variant: str,
    limit_frames: int | None,
    stages: StageSet,
    normalizer: Callable[[Any], np.ndarray | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    source = open_video(
        video_path, DecodeOptions(end=None if limit_frames is None else int(limit_frames) - 1)
    )
    pipe = None

    def _iter_poses():
        frames = iter(source)
        while True:
            with stages.time("video_io_read"):
                frame = next(frames, None)
            if frame is None:
                break
            with stages.time("model_inference_mediapipe_pose"):
                pose_landmarks, _hands = pipe.infer(frame.bgr, timestamp_ms=frame.t_ms)
            yield pose_landmarks

    try:
        fps, pipe = source.meta.fps, create_engine(formal_engine(pose_variant))
        feats, views, masks = _accumulate_pose33(
            _iter_poses(), stages=stages, normalizer=normalizer
        )
    finally:
        source.close()
        if pipe is not None:
            pipe.close()
    if feats.shape[0] == 0:
        raise RuntimeError(f"视频未产出 pose33_v3 特征：{video_path}")
    return feats, views, masks, fps


def _split_views(
    seq: np.ndarray, view_scores: np.ndarray, fps: float, stages: StageSet
) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    with stages.time("view_split"):
        if view_scores.size == seq.shape[0] and seq.shape[0] >= 10:
            front_seg, side_seg, _mode = split_front_side(view_scores, fps, mode="median_always")
            return front_seg, side_seg
    return None, None


def _combine_dual(front: float | None, side: float | None) -> float | None:
    if front is not None and side is not None:
        return float(np.clip(0.4 * front + 0.6 * side, 0.0, 1.0))
    if front is not None:
        return float(np.clip(front, 0.0, 1.0))
    return None if side is None else float(np.clip(side, 0.0, 1.0))


def _profile_single_view(
    name: str,
    tpl: Any,
    seq: np.ndarray,
    seq_mask: np.ndarray | None,
    seg: tuple[int, int] | None,
    *,
    fps: float,
    baseline: float,
    stages: StageSet,
) -> tuple[float | None, list[Any], dict[str, Any]]:
    tpl_features = np.asarray(tpl.features, dtype=np.float32)
    with stages.time(f"{name}_query_select"):
        q_s, q_e = select_representative_cycle_range(
            tpl_features, fps=float(tpl.raw_meta.get("fps") or fps), valid_mask=tpl.valid_mask
        )
        query = tpl_features[q_s:q_e]
        q_mask = None if tpl.valid_mask is None else tpl.valid_mask[q_s:q_e]
    with stages.time(f"{name}_active_range"):
        seg_seq, seg_offset = active_window(seq, seg, valid_mask=seq_mask)
        seg_mask = (
            None if seq_mask is None else seq_mask[seg_offset : seg_offset + seg_seq.shape[0]]
        )
    exclusion = max(3, int(round(0.2 * float(query.shape[0]))))
    max_matches = int(
        min(30, max(1, round(float(seg_seq.shape[0]) / max(1.0, float(query.shape[0])))))
    )
    with stages.time(f"{name}_multi_subsequence_dtw"):
        matches = multi_subsequence_matches(
            query,
            seg_seq,
            baseline=float(baseline),
            max_matches=max_matches,
            exclusion=exclusion,
            offset=seg_offset,
            query_mask=q_mask,
            seq_mask=seg_mask,
        )
    meta = {"query_frames": int(query.shape[0]), "segment_frames": int(seg_seq.shape[0])}
    if not matches and seg_seq.size > 0 and seg_seq.shape[0] < max(8, int(query.shape[0]) // 2):
        with stages.time(f"{name}_fallback_subsequence_dtw"):
            m = match_query_with_mirror(query, seg_seq, query_mask=q_mask, seq_mask=seg_mask)
        if not m.available:
            return None, [], {**meta, "matches": 0, "fallback": True}
        return (
            _score(m.avg_cost, baseline),
            [],
            {
                **meta,
                "matches": 1,
                "fallback": True,
                "start_frame": int(seg_offset + m.start_frame),
                "end_frame": int(seg_offset + m.end_frame),
            },
        )
    scores = [m.score for m in matches]
    return (
        trimmed_mean(scores) if scores else None,
        matches,
        {**meta, "matches": int(len(matches)), "fallback": False},
    )


def _profile_multi_view(
    *,
    label: str,
    front_template: Path,
    side_template: Path,
    seq: np.ndarray,
    seq_mask: np.ndarray | None,
    view_scores: np.ndarray,
    fps: float,
    stages: StageSet,
    normalizer_version: str,
    baseline: float = POSE33_BASELINE,
) -> dict[str, Any]:
    with stages.time("template_load_pose33"):
        tpl_f, tpl_s = load_template(front_template), load_template(side_template)
    front_seg, side_seg = _split_views(seq, view_scores, fps, stages)
    front_score, front_matches, f_meta = _profile_single_view(
        "front", tpl_f, seq, seq_mask, front_seg, fps=fps, baseline=baseline, stages=stages
    )
    side_score, side_matches, s_meta = _profile_single_view(
        "side", tpl_s, seq, seq_mask, side_seg, fps=fps, baseline=baseline, stages=stages
    )
    combined = _combine_dual(front_score, side_score)
    pct = None if combined is None else int(np.clip(int(round(combined * 100.0)), 0, 100))
    return {
        "profile_id": label,
        "target": "compare_video_to_dual_templates",
        "mode": "staged",
        "normalizer_version": str(normalizer_version),
        "frames": int(seq.shape[0]),
        "fps": float(fps),
        "front_score": front_score,
        "side_score": side_score,
        "combined_score": combined,
        "combined_percent": pct,
        "front_segment": _segment(front_seg),
        "side_segment": _segment(side_seg),
        "front_query_frames": f_meta["query_frames"],
        "side_query_frames": s_meta["query_frames"],
        "front_segment_frames": f_meta["segment_frames"],
        "side_segment_frames": s_meta["segment_frames"],
        "front_matches": int(len(front_matches)) if front_matches else int(f_meta["matches"]),
        "side_matches": int(len(side_matches)) if side_matches else int(s_meta["matches"]),
        "stages": stages.records(),
    }


def _body_core_from_raw(
    landmarks: np.ndarray, valid_mask: np.ndarray, stages: StageSet
) -> tuple[np.ndarray, int]:
    feats: list[np.ndarray] = []
    zero = np.zeros(tuple(int(x) for x in BODY_CORE_V1.shape), dtype=np.float32)
    core_idx = np.asarray(BODY_CORE_V1.source_indices, dtype=int)
    valid_core_frames = 0
    for t in range(int(landmarks.shape[0])):
        core_valid = bool(np.all(valid_mask[t, core_idx]))
        with stages.time("feature_normalization_body_core"):
            f = normalize_pose_body_core_v1(landmarks[t]) if core_valid else None
        if f is None:
            f = feats[-1].copy() if feats else zero.copy()
        else:
            valid_core_frames += 1
        feats.append(f)
    if not feats:
        return np.zeros((0, *BODY_CORE_V1.shape), dtype=np.float32), 0
    return np.stack(feats).astype(np.float32), int(valid_core_frames)


def _write_fixture_body_core_template(path: Path, raw: np.ndarray, *, fps: float = 30.0) -> Path:
    stages = StageSet()
    mask = derive_valid_mask(raw, DEFAULT_VALID_CONF_THR)
    feats, valid_frames = _body_core_from_raw(raw, mask, stages)
    seq = feats.reshape(feats.shape[0], -1)
    energy = motion_energy(seq)
    start, end = find_active_range(energy, pad=10)
    start = max(0, min(int(start), int(feats.shape[0] - 1)))
    end = max(start, min(int(end), int(feats.shape[0] - 1)))
    meta = {
        "video": "fixture://body_core_template.mp4",
        "fps": float(fps),
        "frame_count": int(feats.shape[0]),
        "start_frame": int(start),
        "end_frame": int(end),
        "backend": "mediapipe",
        "feature_layout": BODY_CORE_V1.name,
        "normalizer_version": "body_core_v1",
        AXIS_ORIENTATION_KEY: AXIS_ORIENTATION_UPRIGHT,
        "running_mode": "video",
        "calibration_status": CALIBRATION_STATUS_UNVALIDATED,
        "calibration_note": BODY_CORE_CALIBRATION_NOTE,
        "baseline": float(BODY_CORE_V1_CALIBRATED_BASELINE),
        "baseline_calibrated": True,
        "score_authorized": False,
        "body_core_valid_frame_ratio": _safe_ratio(valid_frames, feats.shape[0]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, features=feats[start : end + 1], meta=np.array(meta, dtype=object))
    return path


def _profile_body_core_from_raw(
    *, label: str, template_path: Path, landmarks: np.ndarray, stages: StageSet
) -> dict[str, Any]:
    with stages.time("template_load_body_core"):
        tpl = load_template(template_path)
        query = np.asarray(tpl.features, dtype=np.float32)
    with stages.time("valid_mask_derivation"):
        valid_mask = derive_valid_mask(landmarks, DEFAULT_VALID_CONF_THR)
    seq, valid_frames = _body_core_from_raw(landmarks, valid_mask, stages)
    baseline = float(tpl.raw_meta.get("baseline", BODY_CORE_V1_CALIBRATED_BASELINE))
    with stages.time("subsequence_dtw_body_core"):
        m = match_query(query, seq)
    return {
        "profile_id": label,
        "target": "match_body_core_template",
        "mode": "staged",
        "frames": int(seq.shape[0]),
        "query_frames": int(query.shape[0]),
        "valid_frame_ratio": _safe_ratio(valid_frames, seq.shape[0]),
        "start_frame": int(m.start_frame),
        "end_frame": int(m.end_frame),
        "avg_cost": float(m.avg_cost),
        "score": _score(m.avg_cost, baseline),
        "calibration_status": CALIBRATION_STATUS_UNVALIDATED,
        "score_authorized": False,
        "stages": stages.records(),
    }


def _load_fixture_raw(name: str) -> np.ndarray:
    path = _REPO_ROOT / "tests" / "fixtures" / "pose33_v3" / name
    return np.asarray(load_npz(path)["landmarks"], dtype=np.float32)


def _segment(seg) -> list[int] | None:
    return None if seg is None else [int(seg[0]), int(seg[1])]


def _replay_production(
    videos: dict[str, np.ndarray], fps: float, stages: StageSet, stage: str, call
):
    """在 golden 回放环境里计时调用生产函数：登记 ``golden://`` 视频，结束后清空登记。"""
    from tests import golden_harness as H

    try:
        H.clear_registry()
        for name, raw in videos.items():
            H.register_video(f"golden://{name}", raw, fps=fps)
        with H.replay_context(), stages.time(stage):
            return call()
    finally:
        try:
            H.clear_registry()
        except Exception:
            logging.getLogger(__name__).debug("清理剖析缓存注册表失败", exc_info=True)


def _fixture_production_record(
    fixture_dir: Path, front_raw: np.ndarray, student_raw: np.ndarray, fps: float
) -> dict[str, Any]:
    """生产路径 ``compare_video_to_dual_templates`` 在 fixture 上的一次计时调用。"""
    stages = StageSet()
    videos = {
        "front_src.mp4": front_raw,
        "side_src.mp4": _load_fixture_raw("side_src_raw.npz"),
        "student.mp4": student_raw,
    }
    res = _replay_production(
        videos,
        fps,
        stages,
        "production_compare_video_to_dual_templates",
        lambda: compare_video_to_dual_templates(
            fixture_dir / "front_template.npz",
            fixture_dir / "side_template.npz",
            "golden://student.mp4",
            pose_variant="full",
            enable_rules=False,
            enable_error_analysis=False,
        ),
    )
    return {
        "profile_id": "fixture_pose33_production",
        "target": "compare_video_to_dual_templates",
        "mode": "production_call",
        "frames": int(student_raw.shape[0]),
        "combined_percent": None if res.combined_percent is None else int(res.combined_percent),
        "combined_score": None if res.combined_score is None else float(res.combined_score),
        "front_score": None if res.front_score is None else float(res.front_score),
        "side_score": None if res.side_score is None else float(res.side_score),
        "front_segment": _segment(res.front_segment),
        "side_segment": _segment(res.side_segment),
        "front_matches": int(len(res.front_matches)),
        "side_matches": int(len(res.side_matches)),
        "stages": stages.records(),
    }


def _fixture_body_core_production_record(
    body_tpl: Path, student_raw: np.ndarray, fps: float
) -> dict[str, Any]:
    """生产路径 ``match_body_core_template`` 在 fixture 上的一次计时调用。"""
    stages = StageSet()
    res = _replay_production(
        {"student.mp4": student_raw},
        fps,
        stages,
        "production_match_body_core_template",
        lambda: match_body_core_template(body_tpl, "golden://student.mp4", backend="mediapipe"),
    )
    return {
        "profile_id": "fixture_body_core_production",
        "target": "match_body_core_template",
        "mode": "production_call",
        "frames": int(student_raw.shape[0]),
        "score": None if res.score is None else float(res.score),
        "avg_cost": float(res.avg_cost),
        "start_frame": int(res.start_frame),
        "end_frame": int(res.end_frame),
        "stages": stages.records(),
    }


def run_fixture_profile(out_dir: Path) -> dict[str, Any]:
    fixture_dir = _REPO_ROOT / "tests" / "fixtures" / "pose33_v3"
    front_tpl, side_tpl = fixture_dir / "front_template.npz", fixture_dir / "side_template.npz"
    student_raw, front_raw = (
        _load_fixture_raw("student_raw.npz"),
        _load_fixture_raw("front_src_raw.npz"),
    )
    fps = 30.0
    records: list[dict[str, Any]] = [
        _fixture_production_record(fixture_dir, front_raw, student_raw, fps)
    ]
    pose_stages = StageSet()
    normalizer, normalizer_version = _normalizer_for_dual_templates(front_tpl, side_tpl)
    seq, views, seq_mask = _normalize_pose33_from_raw(
        student_raw, fps=fps, stages=pose_stages, normalizer=normalizer
    )
    records.append(
        _profile_multi_view(
            label="fixture_pose33_staged",
            front_template=front_tpl,
            side_template=side_tpl,
            seq=seq,
            seq_mask=seq_mask,
            view_scores=views,
            fps=fps,
            stages=pose_stages,
            normalizer_version=normalizer_version,
        )
    )
    body_tpl = _write_fixture_body_core_template(
        out_dir / "fixture_body_core_template.npz", front_raw, fps=fps
    )
    records.append(
        _profile_body_core_from_raw(
            label="fixture_body_core_staged",
            template_path=body_tpl,
            landmarks=student_raw,
            stages=StageSet(),
        )
    )
    records.append(_fixture_body_core_production_record(body_tpl, student_raw, fps))
    return {"profile_kind": "fixture_smoke", "records": records}


def run_video_profile(
    *,
    front_template: Path,
    side_template: Path,
    video_path: Path,
    pose_variant: str,
    limit_frames: int | None,
) -> dict[str, Any]:
    normalizer, normalizer_version = _normalizer_for_dual_templates(front_template, side_template)
    stages = StageSet()
    seq, views, seq_mask, fps = _extract_pose33_from_video(
        video_path,
        pose_variant=pose_variant,
        limit_frames=limit_frames,
        stages=stages,
        normalizer=normalizer,
    )
    record = _profile_multi_view(
        label="local_video_pose33_staged",
        front_template=front_template,
        side_template=side_template,
        seq=seq,
        seq_mask=seq_mask,
        view_scores=views,
        fps=fps,
        stages=stages,
        normalizer_version=normalizer_version,
    )
    record["video"] = str(video_path)
    record["limit_frames"] = None if limit_frames is None else int(limit_frames)
    return {"profile_kind": "local_video", "records": [record]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S5 offline DTW profiler (Issue #44)")
    parser.add_argument(
        "--fixture-smoke", action="store_true", help="Deterministic fixture profile"
    )
    for flag in ("--front-template", "--side-template", "--video"):
        parser.add_argument(flag, default=None)
    parser.add_argument("--pose-variant", default="full", choices=["lite", "full", "heavy"])
    parser.add_argument("--limit-frames", type=int, default=None)
    parser.add_argument("--out", default="outputs/offline_matching_profile_issue44")
    args = parser.parse_args(argv)
    out_dir, runs = (_REPO_ROOT / args.out).resolve(), []
    if args.fixture_smoke or not (args.front_template and args.side_template and args.video):
        runs.append(run_fixture_profile(out_dir))
    if args.front_template and args.side_template and args.video:
        runs.append(
            run_video_profile(
                front_template=Path(args.front_template).resolve(),
                side_template=Path(args.side_template).resolve(),
                video_path=Path(args.video).resolve(),
                pose_variant=str(args.pose_variant),
                limit_frames=args.limit_frames,
            )
        )
    records = [rec for run in runs for rec in run["records"]]
    summary = summarize(records)
    json_path, csv_path = write_profile(
        out_dir,
        {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "environment": _profile_env(),
            "runs": [
                {"profile_kind": r["profile_kind"], "records": len(r["records"])} for r in runs
            ],
            "summary": summary,
            "decision_table": decision_table(summary),
            "records": records,
        },
    )
    print(f"[offline-profile] written: {json_path}\n[offline-profile] written: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
