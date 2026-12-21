# -*- coding: utf-8 -*-
"""批处理 body_core_v1 / YOLO 调试标定通道。

供 ``batch/batch_dual_compare.py`` 在非默认 ``pose33_v3`` 路径下调用；所有输出明确标记
``score_authorized=False``，分数只写 ``*_debug_score``，不混入对外成绩列。
"""

from __future__ import annotations

from collections.abc import Callable
import inspect
from pathlib import Path
from threading import Event
from typing import Any

from batch.backend_options import (
    BACKEND_YOLO,
    BatchBudgetController,
    FEATURE_LAYOUT_BODY_CORE,
    csv_meta_fields,
    meta_for_backend,
    run_in_order,
)
from batch.staged_publish import BatchPublishGroup
from core.evaluation import COMPARE, load_template
from core.media import iter_videos


def _load_npz_meta(path: Path) -> dict[str, Any]:
    return dict(load_template(path, COMPARE).raw_meta)


def body_core_result_dict(res: Any, *, meta: dict[str, Any]) -> dict[str, Any]:
    """将单视角 body_core 匹配结果序列化为 JSONL 调试字典。"""
    score_authorized = bool(meta.get("score_authorized", False))
    return {
        "template_path": str(res.template_path),
        "video_path": str(res.video_path),
        "backend": str(res.backend),
        "raw_layout": str(meta.get("raw_layout", "")),
        "feature_layout": str(res.feature_layout),
        "capability": str(meta.get("capability", "")),
        "start_frame": int(res.start_frame),
        "end_frame": int(res.end_frame),
        "cost": float(res.cost),
        "avg_cost": float(res.avg_cost),
        "debug_score": None if res.score is None else float(res.score),
        "calibration_status": str(res.calibration_status),
        "score_authorized": score_authorized,
        "display_scope": str(meta.get("display_scope", "")),
        "valid_frame_ratio": res.valid_frame_ratio,
        "review_required": bool(res.review_required),
        "multi_person_detected": bool(res.multi_person_detected),
        "max_persons": int(res.max_persons),
        "multi_person_frames": int(res.multi_person_frames),
        "multi_person_gate_source": str(res.multi_person_gate_source or ""),
    }


def body_core_row(
    v: Path, front_res: Any, side_res: Any, *, meta: dict[str, Any]
) -> dict[str, Any]:
    """组装单个学员视频的 body_core 调试 CSV 汇总行。"""
    review_required = bool(
        front_res.review_required or side_res.review_required or meta.get("review_required", False)
    )
    review_status = "需人工复核" if review_required else "调试/标定"
    return {
        "video": str(v),
        **csv_meta_fields({**meta, "review_required": review_required}),
        "review_status": review_status,
        "front_debug_score": "" if front_res.score is None else float(front_res.score),
        "side_debug_score": "" if side_res.score is None else float(side_res.score),
        "front_avg_cost": float(front_res.avg_cost),
        "side_avg_cost": float(side_res.avg_cost),
        "front_valid_frame_ratio": (
            "" if front_res.valid_frame_ratio is None else float(front_res.valid_frame_ratio)
        ),
        "side_valid_frame_ratio": (
            "" if side_res.valid_frame_ratio is None else float(side_res.valid_frame_ratio)
        ),
        "front_review_required": bool(front_res.review_required),
        "side_review_required": bool(side_res.review_required),
        "max_persons": max(int(front_res.max_persons), int(side_res.max_persons)),
        "multi_person_frames": (
            int(front_res.multi_person_frames) + int(side_res.multi_person_frames)
        ),
    }


def _body_core_yolo_model(backend: str) -> tuple[str | None, Path | None]:
    """YOLO 后端用的权重名与路径；MediaPipe 返回 ``(None, None)``。"""
    if backend != BACKEND_YOLO:
        return None, None
    from core.foundation import models_dir
    from core.pose.backends.yolo import DEFAULT_YOLO26L_MODEL_NAME

    return DEFAULT_YOLO26L_MODEL_NAME, models_dir() / DEFAULT_YOLO26L_MODEL_NAME


def _optional_kwargs(fn: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
    """仅透传非 None 且目标函数签名可接受的可选关键字参数，兼容既有测试桩函数。"""
    wanted = {k: v for k, v in kwargs.items() if v is not None}
    if not wanted:
        return {}
    try:
        params = tuple(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return wanted
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return wanted
    names = {p.name for p in params}
    return {k: v for k, v in wanted.items() if k in names}


def _body_core_templates(
    args,
    backend: str,
    front_video: Path,
    side_video: Path,
    out_dir: Path,
    yolo_model,
    *,
    decode_threads: int | Callable[[], int] | None = None,
    stop_evt: Event | None = None,
):
    """从标准正、侧视频各生成一个 body_core_v1 模板，返回两条模板路径。"""
    from core.services import create_body_core_template

    built: list[Path] = []
    for view, video in (("front", front_video), ("side", side_video)):
        if stop_evt is not None and stop_evt.is_set():
            raise InterruptedError("批处理任务已取消")
        dt = decode_threads() if callable(decode_threads) else decode_threads
        extra = _optional_kwargs(create_body_core_template, decode_threads=dt)
        built.append(
            create_body_core_template(
                video,
                backend=backend,
                pose_variant=args.pose,
                out_path=(
                    out_dir
                    / "templates"
                    / f"standard_{view}_{backend}_{FEATURE_LAYOUT_BODY_CORE}.npz"
                ),
                yolo_model=yolo_model,
                **extra,
            )
        )
    return tuple(built)


def _body_core_student(
    v: Path,
    *,
    args,
    backend: str,
    templates,
    yolo_model,
    batch_meta: dict,
    decode_threads: int | None = None,
    stop_evt: Event | None = None,
) -> tuple[dict, dict]:
    """一个学员视频：提取一次 body_core 特征，分别匹配正、侧模板，返回 CSV 行与 JSONL 记录。"""
    from core.evaluation import match_body_core_template
    from core.pose.backends import extract_body_core_features

    if stop_evt is not None and stop_evt.is_set():
        raise InterruptedError("批处理任务已取消")
    extra = _optional_kwargs(
        extract_body_core_features,
        decode_threads=decode_threads,
        should_stop=stop_evt.is_set if stop_evt is not None else None,
    )
    try:
        precomputed = extract_body_core_features(
            v, backend=backend, pose_variant=args.pose, yolo_model=yolo_model, **extra
        )
        if stop_evt is not None and stop_evt.is_set():
            raise InterruptedError("批处理任务已取消")
        front_res, side_res = (
            match_body_core_template(
                tpl,
                v,
                backend=backend,
                pose_variant=args.pose,
                reject_multi_person=False,
                yolo_model=yolo_model,
                precomputed_features=precomputed,
            )
            for tpl in templates
        )
    except BaseException:
        if stop_evt is not None:
            stop_evt.set()
        raise
    row = body_core_row(v, front_res, side_res, meta=batch_meta)
    payload = {
        "video_path": str(v),
        "backend": backend,
        "feature_layout": FEATURE_LAYOUT_BODY_CORE,
        "meta": {**batch_meta, "review_required": bool(row["review_required"])},
        "front_debug_match": body_core_result_dict(front_res, meta=batch_meta),
        "side_debug_match": body_core_result_dict(side_res, meta=batch_meta),
    }
    return row, payload


def _publish_body_core_outputs(
    out_dir: Path,
    results: list[tuple[dict, dict]],
    *,
    stop_evt: Event | None = None,
) -> tuple[Path | None, Path]:
    """成组暂存并原子提交 ``compare_results.jsonl`` 与 ``compare_results.csv``。"""
    with BatchPublishGroup(stop_evt=stop_evt) as group:
        jsonl_path = group.stage_jsonl(
            out_dir / "compare_results.jsonl",
            (payload for _row, payload in results),
        )
        csv_path = group.stage_csv(
            out_dir / "compare_results.csv",
            (row for row, _payload in results),
        )
        group.commit()
    return csv_path, jsonl_path


def run_body_core_batch(
    *,
    args,
    backend: str,
    front_video: Path,
    side_video: Path,
    student_dir: Path,
    out_dir: Path,
    stop_evt: Event | None = None,
    foreground_recording: bool | Callable[[], bool] | None = None,
) -> None:
    """运行 ``body_core_v1`` 调试/标定批处理路径，不输出对外成绩列。"""
    if backend == BACKEND_YOLO and args.rules:
        print("YOLO body_core_v1 不支持规则评分；本批次仅输出调试/标定分数。")

    fg_source: bool | Callable[[], bool] = (
        bool(getattr(args, "foreground_recording", False))
        if foreground_recording is None
        else foreground_recording
    )
    controller = BatchBudgetController(
        paired_mode=False,
        requested_workers=getattr(args, "workers", None),
        fg_source=fg_source,
    )
    run_stop = stop_evt if stop_evt is not None else Event()

    yolo_model_name, yolo_model = _body_core_yolo_model(backend)
    templates = _body_core_templates(
        args,
        backend,
        front_video,
        side_video,
        out_dir,
        yolo_model,
        decode_threads=controller.current_decode_threads,
        stop_evt=run_stop,
    )
    template_meta = _load_npz_meta(templates[0])
    if yolo_model_name:
        template_meta.setdefault("model_name", yolo_model_name)
    batch_meta = meta_for_backend(backend, template_meta, pose_variant=args.pose)

    student_videos = iter_videos(student_dir)
    if not student_videos:
        raise FileNotFoundError(f"No student videos found in: {student_dir}")

    def process(v: Path) -> tuple[dict, dict]:
        with controller.track_student():
            return _body_core_student(
                v,
                args=args,
                backend=backend,
                templates=templates,
                yolo_model=yolo_model,
                batch_meta=batch_meta,
                decode_threads=controller.current_decode_threads(),
                stop_evt=run_stop,
            )

    results = run_in_order(
        student_videos,
        process,
        controller.pool_workers,
        stop_evt=run_stop,
        max_in_flight=controller.max_in_flight,
    )
    if run_stop.is_set():
        raise InterruptedError("批处理任务已取消")
    csv_path, jsonl_path = _publish_body_core_outputs(out_dir, results, stop_evt=run_stop)
    print(f"Saved templates: {templates[0]} , {templates[1]}")
    if csv_path is not None:
        print(f"Saved debug/calibration results: {csv_path}")
    print(f"Saved jsonl: {jsonl_path}")
