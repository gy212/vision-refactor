# -*- coding: utf-8 -*-
"""正侧双模板比对：单视频按视角自动切分（``compare_dual_templates``）与正侧两路视频（``compare_dual_streams``）（设计文档 §7.5）。

两者都由模板读取、视角切分、``repetition.score_view`` 与统一规则目录的逐视角检查组合而成；计分方案分别是
``DUAL_TEMPLATE`` 与 ``DUAL_STREAM``（``scoring.schemes``）。规则只报告逐项结论，不计入分数（D-3）。两者都在
``pose_cache`` 作用域内执行：特征与规则原始序列在顺序跟踪下共用同一次推理；分段提取的特征不满足规则的顺序跟踪要求，
规则仍独立提取（§6.3）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event

import numpy as np

from core.evaluation.matching.engine import (
    assert_feature_layout_match,
    effective_workers,
    raise_if_cancelled,
)
from core.evaluation.matching.repetition import (
    JointErrorStat,
    RawSlice,
    RepetitionMatch,
    score_view,
)
from core.evaluation.rule_checks import judge_view, judge_views, series_from_raw
from core.evaluation.rules.adapters import RuleCheck
from core.evaluation.rules.sanda_v5 import (
    DEFAULT_STANCE,
    FeedbackConfig,
    build_checks,
    load_feedback_config,
)
from core.evaluation.scoring.cost import POSE33_BASELINE
from core.evaluation.segmentation import split_front_side
from core.evaluation.templates import COMPARE, Template, load_template, normalizer_for
from core.foundation.tasks import Cancelled, from_stopped
from core.pose.extract import FORMAL, formal_engine, pose_cache
from core.pose.pair_extract import ParallelFlag, can_parallel_pose_pair, extract_pose_pair
from core.pose.features import ProgressCb, extract_features, extract_features_with_mask
from core.pose.raw_series import extract_pose_raw_series, slice_pose_raw_series

_DEFAULT_EXTRACT_FEATURES = extract_features
_DEFAULT_EXTRACT_POSE_RAW_SERIES = extract_pose_raw_series


@dataclass(frozen=True)
class DualCompareResult:
    front_template_path: Path
    side_template_path: Path
    video_path: Path
    pose_variant: str
    fps: float
    front_score: float | None
    side_score: float | None
    combined_score: float | None
    combined_percent: int | None
    front_matches: tuple[RepetitionMatch, ...]
    side_matches: tuple[RepetitionMatch, ...]
    front_segment: tuple[int, int] | None = None  # 原视频中的 (start, end)
    side_segment: tuple[int, int] | None = None
    # 统一规则目录的逐视角结论（只报告，不计分）；未开启规则时为 None。
    front_rule_checks: tuple[RuleCheck, ...] | None = None
    side_rule_checks: tuple[RuleCheck, ...] | None = None
    front_joint_errors: tuple[JointErrorStat, ...] | None = None
    side_joint_errors: tuple[JointErrorStat, ...] | None = None
    # 同步双流共用一份；单视频先后两段分别识别，按正面、侧面顺序保存。
    shared_action_records: tuple[dict, ...] = ()
    front_unavailable_reason: str = ""
    side_unavailable_reason: str = ""


@dataclass(frozen=True)
class _Pair:
    front: Template
    side: Template
    normalizer: Callable
    pose_variant: str
    workers: int


def _load_pair(front_path: Path, side_path: Path, pose_variant: str | None, workers: int) -> _Pair:
    """正侧模板布局必须一致、归一化版本必须相同；模型规格取正面、再取侧面、默认 full。"""
    front = load_template(front_path, COMPARE)
    side = load_template(side_path, COMPARE)
    assert_feature_layout_match(
        front.features,
        side.features,
        left_label=f"front template {front_path}",
        right_label=f"side template {side_path}",
        left_layout=front.layout,
        right_layout=side.layout,
    )
    if front.normalizer_version != side.normalizer_version:
        raise ValueError(
            "Front/side templates use different feature layouts; regenerate templates with the same version."
        )
    pv = pose_variant or front.meta.get("pose_variant") or side.meta.get("pose_variant") or "full"
    return _Pair(
        front,
        side,
        normalizer_for(front.normalizer_version),
        pv,
        effective_workers(workers, front.running_mode, side.running_mode),
    )


def _lazy_raw(video: Path, pose_variant: str, *, decode_threads: int | None = None) -> RawSlice:
    """同一视频的原始序列只提取一次，规则与关节误差共用（``test_t008_single_pass_reuse``）。"""
    cache: list = []

    def raw_slice(start_frame: int | None, end_frame: int | None) -> tuple[np.ndarray, dict]:
        if not cache:
            if (
                decode_threads is not None
                and extract_pose_raw_series is _DEFAULT_EXTRACT_POSE_RAW_SERIES
            ):
                cache.append(
                    extract_pose_raw_series(
                        video, pose_variant=pose_variant, decode_threads=decode_threads
                    )
                )
            else:
                cache.append(extract_pose_raw_series(video, pose_variant=pose_variant))
        return slice_pose_raw_series(cache[0], start_frame=start_frame, end_frame=end_frame)

    return raw_slice


def _rules(
    raw_slice: RawSlice,
    seg: tuple[int, int] | None,
    *,
    view: str,
    action: str,
    stance: str,
    pose_variant: str,
    rule_cfg: FeedbackConfig | None = None,
) -> tuple[tuple[RuleCheck, ...], dict]:
    """一段（``seg=None`` 为整段）在 ``view`` 视角上按统一规则目录的逐项结论。"""
    s, e = (None, None) if seg is None else (int(seg[0]), int(seg[1]))
    raw, raw_meta = raw_slice(s, e)
    base_cfg = load_feedback_config() if rule_cfg is None else rule_cfg
    cfg = replace(base_cfg, pose_variant=pose_variant)
    checks, diagnostics = judge_view(series_from_raw(raw, raw_meta), view, action, stance, cfg)
    return checks, diagnostics["sharedActionRecord"]


def _synchronized_rules(
    raw_front: RawSlice,
    raw_side: RawSlice,
    *,
    action: str,
    stance: str,
    pose_variant: str,
    stop_evt: Event,
    rule_cfg: FeedbackConfig | None = None,
) -> tuple[tuple, tuple, tuple[dict, ...]]:
    """同步录制的正、侧两路整段按统一规则目录的逐项结论；相位经 ``judge_views`` 与练习同样跨机位准备。"""
    views = {}
    for view, raw_slice in (("front", raw_front), ("side", raw_side)):
        views[view] = series_from_raw(*raw_slice(None, None))
        raise_if_cancelled(stop_evt)
    base_cfg = load_feedback_config() if rule_cfg is None else rule_cfg
    cfg = replace(base_cfg, pose_variant=pose_variant)
    judged = judge_views(views, action, stance, cfg)
    return judged["front"][0], judged["side"][0], (judged["front"][1]["sharedActionRecord"],)


def _rule_target(
    enable_rules: bool,
    rule_action: str,
    rule_stance: str,
    *,
    cfg: FeedbackConfig | None = None,
) -> tuple[str, str]:
    """开启规则时先校验动作与左右式，避免比对跑完才报错。"""
    if enable_rules:
        build_checks(rule_action, rule_stance, cfg=cfg)
    return rule_action, rule_stance


def _combine(
    w_front: float,
    w_side: float,
    front_score: float | None,
    side_score: float | None,
) -> tuple[float | None, int | None]:
    if front_score is None and side_score is None:
        return None, None
    if front_score is None:
        combined = float(np.clip(float(side_score), 0.0, 1.0))
    elif side_score is None:
        combined = float(np.clip(float(front_score), 0.0, 1.0))
    else:
        combined = float(
            np.clip((w_front * float(front_score)) + (w_side * float(side_score)), 0.0, 1.0)
        )
    return combined, int(np.clip(int(round(combined * 100.0)), 0, 100))


def _result(
    pair: _Pair,
    video: Path,
    fps: float,
    w: tuple[float, float],
    front: tuple,
    side: tuple,
    segments: tuple,
    rules: tuple,
) -> DualCompareResult:
    (f_score, f_matches, f_joints), (s_score, s_matches, s_joints) = front, side
    combined, pct = _combine(w[0], w[1], f_score, s_score)
    rf, rs, records = rules
    return DualCompareResult(
        front_template_path=pair.front.path,
        side_template_path=pair.side.path,
        video_path=video,
        pose_variant=pair.pose_variant,
        fps=float(fps),
        front_score=None if f_score is None else float(f_score),
        side_score=None if s_score is None else float(s_score),
        combined_score=None if combined is None else float(combined),
        combined_percent=None if pct is None else int(pct),
        front_matches=tuple(f_matches),
        side_matches=tuple(s_matches),
        front_segment=segments[0],
        side_segment=segments[1],
        front_rule_checks=rf,
        side_rule_checks=rs,
        front_joint_errors=None if f_joints is None else tuple(f_joints),
        side_joint_errors=None if s_joints is None else tuple(s_joints),
        shared_action_records=records,
        front_unavailable_reason=(
            "" if f_score is not None else "正面有效姿态覆盖不足，无法计算模板相似度"
        ),
        side_unavailable_reason=(
            "" if s_score is not None else "侧面有效姿态覆盖不足，无法计算模板相似度"
        ),
    )


def _extract_dual_features(
    video_path: Path,
    pair: _Pair,
    *,
    compute_view: bool,
    decode_threads: int | None = None,
    progress_cb: ProgressCb | None,
    stop_evt: Event | None,
) -> tuple[np.ndarray, np.ndarray | None, float, np.ndarray | None]:
    if extract_features is not _DEFAULT_EXTRACT_FEATURES:
        seq, fps, view_scores = extract_features(
            video_path,
            pose_variant=pair.pose_variant,
            workers=pair.workers,
            normalizer=pair.normalizer,
            compute_view=compute_view,
            progress_cb=progress_cb,
            stop_evt=stop_evt,
        )
        return seq, None, fps, view_scores
    return extract_features_with_mask(
        video_path,
        pose_variant=pair.pose_variant,
        workers=pair.workers,
        decode_threads=decode_threads,
        normalizer=pair.normalizer,
        compute_view=compute_view,
        progress_cb=progress_cb,
        stop_evt=stop_evt,
    )


def _check_video(template: Template, seq: np.ndarray, *, tpl_label: str, video_label: str) -> None:
    assert_feature_layout_match(
        template.features,
        seq,
        left_label=f"{tpl_label} {template.path}",
        right_label=video_label,
        left_layout=template.layout,
        right_layout=template.layout,
    )


@pose_cache()
def compare_dual_templates(
    front_template_path: str | Path,
    side_template_path: str | Path,
    video_path: str | Path,
    *,
    pose_variant: str | None = None,
    workers: int = 1,
    decode_threads: int | None = None,
    w_front: float = 0.4,
    w_side: float = 0.6,
    baseline: float = POSE33_BASELINE,
    enable_rules: bool = False,
    rule_action: str = "stance",
    rule_stance: str = DEFAULT_STANCE,
    enable_error_analysis: bool = False,
    is_static: bool = False,
    progress_cb: ProgressCb | None = None,
    stop_evt: Event | None = None,
    rule_cfg: FeedbackConfig | None = None,
) -> DualCompareResult:
    """一段同时含正面与侧面的学员视频对正/侧两个模板（``DUAL_TEMPLATE``）。

    按正面程度把视频切成正/侧两段（``median_always``），每段对各自模板取代表周期多次匹配、截尾均值，
    按 ``w_front``/``w_side`` 合成 0..1 与 0..100；可选在原始 Pose33 上按统一规则目录检查 ``rule_action``
    （左右式 ``rule_stance``，逐视角报告，不计分）与关节误差。
    """
    stop_evt = stop_evt or Event()
    video_path = Path(video_path)
    rule_action, rule_stance = _rule_target(enable_rules, rule_action, rule_stance, cfg=rule_cfg)
    pair = _load_pair(Path(front_template_path), Path(side_template_path), pose_variant, workers)
    seq, seq_mask, fps, view_scores = _extract_dual_features(
        video_path,
        pair,
        compute_view=True,
        decode_threads=decode_threads,
        progress_cb=progress_cb,
        stop_evt=stop_evt,
    )
    _check_video(pair.front, seq, tpl_label="front template", video_label=f"video {video_path}")
    _check_video(pair.side, seq, tpl_label="side template", video_label=f"video {video_path}")
    raw_slice = _lazy_raw(video_path, pair.pose_variant, decode_threads=decode_threads)

    front_seg = side_seg = None
    if view_scores is not None and view_scores.size == seq.shape[0] and seq.shape[0] >= 10:
        front_seg, side_seg, _mode = split_front_side(view_scores, fps, mode="median_always")
    rules = (None, None, ())
    if enable_rules:  # 同一路视频切出的先后两段不同步，各段独立判定相位
        front_checks, front_record = _rules(
            raw_slice,
            front_seg,
            view="front",
            action=rule_action,
            stance=rule_stance,
            pose_variant=pair.pose_variant,
            rule_cfg=rule_cfg,
        )
        side_checks, side_record = _rules(
            raw_slice,
            side_seg,
            view="side",
            action=rule_action,
            stance=rule_stance,
            pose_variant=pair.pose_variant,
            rule_cfg=rule_cfg,
        )
        rules = front_checks, side_checks, (front_record, side_record)

    def view(template: Template, seg):  # 现状：单视频双模板的打分不响应取消
        return score_view(
            seq,
            raw_slice,
            template.features,
            template.meta,
            seg,
            fps=fps,
            baseline=baseline,
            enable_error_analysis=enable_error_analysis,
            is_static=is_static,
            seq_mask=seq_mask,
            tpl_valid_mask=template.valid_mask,
        )

    front = view(pair.front, front_seg)
    side = view(pair.side, side_seg)
    return _result(
        pair, video_path, fps, (w_front, w_side), front, side, (front_seg, side_seg), rules
    )


def _warm_dual_streams(
    front_video: Path,
    side_video: Path,
    pair: _Pair,
    *,
    parallel: ParallelFlag | None,
    decode_threads: int | None,
    progress_cb: ProgressCb | None,
    stop_evt: Event,
) -> None:
    """在 ``pose_cache`` 作用域内经共享原语预热正/侧两路顺序姿态，下游特征与规则 100% 命中缓存。"""
    if pair.workers != 1 or extract_features is not _DEFAULT_EXTRACT_FEATURES:
        return
    progress = (
        (lambda done, total: progress_cb("提取骨架特征", done, total))
        if progress_cb is not None
        else None
    )
    effective_parallel: ParallelFlag = can_parallel_pose_pair() if parallel is None else parallel
    extra = {"decode_threads": decode_threads} if decode_threads is not None else {}
    try:
        extract_pose_pair(
            front_video,
            side_video,
            formal_engine(pair.pose_variant),
            FORMAL,
            parallel=effective_parallel,
            cancel=from_stopped(stop_evt.is_set),
            progress=progress,
            **extra,
        )
    except Cancelled:
        raise InterruptedError("姿态特征提取已取消") from None


def _extract_stream_view(
    pair: _Pair,
    template: Template,
    video: Path,
    label: str,
    *,
    decode_threads: int | None = None,
    progress_cb: ProgressCb | None,
    stop_evt: Event,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    seq, seq_mask, fps, _views = _extract_dual_features(
        video,
        pair,
        compute_view=False,
        decode_threads=decode_threads,
        progress_cb=progress_cb,
        stop_evt=stop_evt,
    )
    raise_if_cancelled(stop_evt)
    _check_video(template, seq, tpl_label=f"{label} template", video_label=f"{label} video {video}")
    return seq, seq_mask, fps


def _score_stream_views(
    pair: _Pair,
    front_stream: tuple[np.ndarray, np.ndarray | None, float, RawSlice],
    side_stream: tuple[np.ndarray, np.ndarray | None, float, RawSlice],
    *,
    baseline: float,
    enable_error_analysis: bool,
    is_static: bool,
    stop_evt: Event,
) -> tuple[tuple, tuple]:
    seq_f, mask_f, fps_f, raw_f = front_stream
    seq_s, mask_s, fps_s, raw_s = side_stream
    view_opts = dict(
        baseline=baseline,
        enable_error_analysis=enable_error_analysis,
        is_static=is_static,
        stop_evt=stop_evt,
    )
    front = score_view(
        seq_f,
        raw_f,
        pair.front.features,
        pair.front.meta,
        None,
        fps=fps_f,
        seq_mask=mask_f,
        tpl_valid_mask=pair.front.valid_mask,
        **view_opts,
    )
    raise_if_cancelled(stop_evt)
    side = score_view(
        seq_s,
        raw_s,
        pair.side.features,
        pair.side.meta,
        None,
        fps=fps_s,
        seq_mask=mask_s,
        tpl_valid_mask=pair.side.valid_mask,
        **view_opts,
    )
    raise_if_cancelled(stop_evt)
    return front, side


@pose_cache()
def compare_dual_streams(
    front_template_path: str | Path,
    side_template_path: str | Path,
    front_video_path: str | Path,
    side_video_path: str | Path,
    *,
    pose_variant: str | None = None,
    workers: int = 1,
    decode_threads: int | None = None,
    w_front: float = 0.4,
    w_side: float = 0.6,
    baseline: float = POSE33_BASELINE,
    enable_rules: bool = False,
    rule_action: str = "stance",
    rule_stance: str = DEFAULT_STANCE,
    enable_error_analysis: bool = False,
    is_static: bool = False,
    progress_cb: ProgressCb | None = None,
    stop_evt: Event | None = None,
    parallel: ParallelFlag | None = None,
    rule_cfg: FeedbackConfig | None = None,
) -> DualCompareResult:
    """正、侧两路已知视角的同步视频分别对正/侧模板（``DUAL_STREAM``，``batch --paired``）；每路整段参与，不切分。"""
    stop_evt = stop_evt or Event()
    raise_if_cancelled(stop_evt)
    front_video, side_video = Path(front_video_path), Path(side_video_path)
    rule_action, rule_stance = _rule_target(enable_rules, rule_action, rule_stance, cfg=rule_cfg)
    pair = _load_pair(Path(front_template_path), Path(side_template_path), pose_variant, workers)
    _warm_dual_streams(
        front_video,
        side_video,
        pair,
        parallel=parallel,
        decode_threads=decode_threads,
        progress_cb=progress_cb,
        stop_evt=stop_evt,
    )
    seq_f, mask_f, fps_f = _extract_stream_view(
        pair,
        pair.front,
        front_video,
        "front",
        decode_threads=decode_threads,
        progress_cb=progress_cb,
        stop_evt=stop_evt,
    )
    seq_s, mask_s, fps_s = _extract_stream_view(
        pair,
        pair.side,
        side_video,
        "side",
        decode_threads=decode_threads,
        progress_cb=progress_cb,
        stop_evt=stop_evt,
    )
    raw_f = _lazy_raw(front_video, pair.pose_variant, decode_threads=decode_threads)
    raw_s = _lazy_raw(side_video, pair.pose_variant, decode_threads=decode_threads)

    raise_if_cancelled(stop_evt)
    rules: tuple = (None, None, ())
    if enable_rules:
        rules = _synchronized_rules(
            raw_f,
            raw_s,
            action=rule_action,
            stance=rule_stance,
            pose_variant=pair.pose_variant,
            stop_evt=stop_evt,
            rule_cfg=rule_cfg,
        )
    raise_if_cancelled(stop_evt)
    front, side = _score_stream_views(
        pair,
        (seq_f, mask_f, fps_f, raw_f),
        (seq_s, mask_s, fps_s, raw_s),
        baseline=baseline,
        enable_error_analysis=enable_error_analysis,
        is_static=is_static,
        stop_evt=stop_evt,
    )
    segments = ((0, int(seq_f.shape[0] - 1)), (0, int(seq_s.shape[0] - 1)))
    result = _result(pair, front_video, fps_f, (w_front, w_side), front, side, segments, rules)
    raise_if_cancelled(stop_evt)
    return result
