# -*- coding: utf-8 -*-
"""双摄考试同次动作最佳成对对齐、按秒投影覆盖核对与多动作统一时序回归测试（Issue #97）。"""

from __future__ import annotations

from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from core.evaluation import (
    ActionTemplateBinding,
    ExamScoringConfig,
    POSE33_BASELINE,
    match_query,
    match_video_windows,
    recalculate_exam_scores,
    score_exam,
    score_exam_pools,
    score_from_avg_cost,
)
from core.evaluation.scoring.exam_clock import (
    build_equal_partition,
    project_partition_to_clock,
    resolve_view_clock,
    unify_multi_action_partitions,
)
from core.evaluation.scoring.exam_pool import rule_target
from core.evaluation.scoring.exam_targets import evaluate_exam_actions
from core.pose import Pose33RawSeries, normalize_pose_xy_v3_batch
from core.pose.extract import FORMAL, current_pose_cache, formal_engine, pose_cache, pose_cache_key
from core.pose.sequence import PoseSequence, SourceMeta
from core.pose.validity import DEFAULT_VALID_CONF_THR, MEDIAPIPE_VALIDITY_POLICY


def _inject_pose_cache(
    video: Path,
    landmarks: np.ndarray,
    *,
    fps: float = 30.0,
    start_ms: int = 0,
    detected: np.ndarray | None = None,
) -> None:
    n = len(landmarks)
    engine = formal_engine("heavy")
    meta = SourceMeta(
        str(video),
        float(fps),
        float(fps),
        n,
        1080,
        1080,
        engine,
        FORMAL.name,
        "sequential",
        MEDIAPIPE_VALIDITY_POLICY,
        DEFAULT_VALID_CONF_THR,
        n,
    )
    det = np.ones(n, dtype=bool) if detected is None else np.asarray(detected, dtype=bool)
    t_ms = start_ms + (np.arange(n, dtype=np.int64) * 1000 // int(round(fps)))
    seq = PoseSequence(
        landmarks.astype(float),
        det,
        np.ones(n, dtype=bool),
        np.arange(n, dtype=np.int64),
        t_ms,
        np.full((n, 2), 1080, dtype=np.int64),
        meta,
    )
    cache = current_pose_cache()
    assert cache is not None
    cache.store(pose_cache_key(video, engine, FORMAL, 1), seq, end=None, reached_eof=True)


def _punch_clip(
    view: str,
    *,
    fps: float = 30.0,
    duration_s: float = 2.0,
    deviated: bool = False,
    rear_hand: bool = False,
) -> np.ndarray:
    n = int(round(fps * duration_s))
    t_sec = np.arange(n, dtype=np.float64) / fps
    curve = np.clip(1.0 - np.abs(t_sec - 1.0) / 0.5, 0.0, 1.0).astype(np.float32)
    x = np.full((n, 33, 4), 0.5, dtype=np.float32)
    x[:, :, 3] = 1.0
    x[:, 11, :2] = (0.58, 0.30)
    x[:, 12, :2] = (0.42, 0.30)
    x[:, 23:25, 1] = 0.60
    dx_e, dx_w = (0.02, 0.04) if view == "front" else (0.135, 0.27)
    if not rear_hand:
        x[:, 13, 1] = 0.43 - 0.1 * curve
        x[:, 15:23:2, 1] = 0.28
        x[:, 13, 0] = 0.57 + dx_e * curve
        x[:, 15:23:2, 0] = 0.60 + dx_w * curve[:, None]
        if deviated:
            x[:, 13, 0] -= 0.09 * curve
            x[:, 15:23:2, 0] -= 0.19 * curve[:, None]
    else:
        x[:, 14, 1] = 0.43 - 0.1 * curve
        x[:, 16:24:2, 1] = 0.28
        x[:, 14, 0] = 0.43 - dx_e * curve
        x[:, 16:24:2, 0] = 0.40 - dx_w * curve[:, None]
        if deviated:
            x[:, 14, 0] += 0.09 * curve
            x[:, 16:24:2, 0] += 0.19 * curve[:, None]
    return x


def _save_tpl(
    path: Path, raw_clip: np.ndarray, *, view: str, fps: float = 30.0
) -> tuple[Path, np.ndarray]:
    feats = normalize_pose_xy_v3_batch(raw_clip)[0]
    np.savez(
        path,
        features=feats,
        meta=dict(
            pose_variant="heavy",
            feature_layout="pose33_v3",
            fps=float(fps),
            stance="left",
            view=view,
        ),
    )
    return path, feats


def _expected_dtw_score(query: np.ndarray, clip: np.ndarray) -> float:
    return float(
        score_from_avg_cost(
            match_query(query, normalize_pose_xy_v3_batch(clip)[0]).avg_cost, POSE33_BASELINE
        )
    )


def _concat_two_rounds(round1: np.ndarray, round2: np.ndarray, *, fps: float = 30.0) -> np.ndarray:
    pause = np.repeat(round1[:1], int(round(1.5 * fps)), axis=0)
    return np.concatenate([round1, pause, round2], axis=0)


def test_split_reps_enforces_same_instance_best_pair_across_modes_and_pools(
    tmp_path: Path,
) -> None:
    """触发场景：正面命中第 1 轮、侧面命中第 2 轮时，绝不拼出 100 分，按同次最佳对追溯第 2 轮。"""
    f_vid, s_vid = tmp_path / "front.mp4", tmp_path / "side.mp4"
    f_good, f_dev = _punch_clip("front"), _punch_clip("front", deviated=True)
    s_good, s_dev = _punch_clip("side"), _punch_clip("side", deviated=True)
    f_tpl, q_f = _save_tpl(tmp_path / "前手直拳_正面.npz", f_good, view="front")
    s_tpl, q_s = _save_tpl(tmp_path / "前手直拳_侧面.npz", s_good, view="side")

    # 独立推导两轮同次双面均分：第 1 轮 (f_good, s_dev) 与第 2 轮 (f_dev[16:45], s_good)
    # （正面偏离出拳不得躲到出拳前后的静态护位帧 0..15 / 45..59，须落入侧面真实发力核心 16..44）
    r1_dual = 0.5 * (_expected_dtw_score(q_f, f_good) + _expected_dtw_score(q_s, s_dev))
    r2_dual = 0.5 * (_expected_dtw_score(q_f, f_dev[16:45]) + _expected_dtw_score(q_s, s_good))
    expected_best = max(r1_dual, r2_dual)
    assert expected_best < 0.99 and r2_dual > r1_dual

    front_seq = _concat_two_rounds(f_good, f_dev)
    side_seq = _concat_two_rounds(s_dev, s_good)

    with pose_cache():
        _inject_pose_cache(f_vid, front_seq)
        _inject_pose_cache(s_vid, side_seq)

        # 1. template_only
        cfg_tpl = ExamScoringConfig(
            actions=("front_straight",),
            scoring_mode="template_only",
            templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
        )
        res_tpl = score_exam(f_vid, s_vid, cfg_tpl, parallel=False, stop_evt=Event())
        assert res_tpl.combined_percent == int(round(expected_best * 100))
        assert res_tpl.combined_percent < 100
        assert res_tpl.front_segment is not None and res_tpl.side_segment is not None
        assert res_tpl.front_segment[0] >= 104 and res_tpl.front_segment[1] <= 164
        assert res_tpl.side_segment[0] >= 104 and res_tpl.side_segment[1] <= 164
        assert res_tpl.exam_scoring is not None
        act = res_tpl.exam_scoring["actions"][0]
        assert act["similarity_score"] == pytest.approx(expected_best, abs=1e-4)
        align = act["dual_alignment"]
        assert align["status"] == "realigned"
        assert align["same_instance"] is True and align["conflict"] is True
        assert align["anchor_view"] == "side"
        assert align["front"]["independent_segment"] == [0, 45]
        assert align["side"]["independent_segment"] == [104, 150]
        assert "不相交" in act["alignment_note"]

        # 2. hybrid 模式共用同次相似度且不产出 1.0 虚假相似度
        cfg_hyb = ExamScoringConfig(
            actions=("front_straight",),
            scoring_mode="hybrid",
            templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
        )
        res_hyb = score_exam(f_vid, s_vid, cfg_hyb, parallel=False, stop_evt=Event())
        assert res_hyb.exam_scoring is not None
        assert res_hyb.exam_scoring["similarity_score"] == pytest.approx(expected_best, abs=1e-4)
        assert res_hyb.front_segment is not None and res_hyb.front_segment[0] >= 104

        # 3. 逐次动作未切出次数回落整段搜索时同样受同次对齐约束
        cfg_step = ExamScoringConfig(
            actions=("step_straight_combo",),
            scoring_mode="template_only",
            templates={
                "step_straight_combo": ActionTemplateBinding("step_straight_combo", f_tpl, s_tpl)
            },
        )
        res_step = score_exam(f_vid, s_vid, cfg_step, parallel=False, stop_evt=Event())
        assert res_step.combined_percent == int(round(expected_best * 100))
        assert res_step.exam_scoring is not None
        step_act = res_step.exam_scoring["actions"][0]
        assert step_act["repetition_note"] == "未切出动作次数，按整段匹配一次"
        assert step_act["dual_alignment"]["status"] == "realigned"

        # 4. score_exam_pools（离线复算/录后比对入口）同样受同次对齐约束
        res_pool = score_exam_pools(
            [f_tpl],
            [s_tpl],
            f_vid,
            s_vid,
            compare_windows=match_video_windows,
            parallel=False,
            stop_evt=Event(),
        )
        assert res_pool.combined_percent == int(round(expected_best * 100))
        assert res_pool.front_segment is not None and res_pool.front_segment[0] >= 104
        assert res_pool.side_segment is not None and res_pool.side_segment[0] >= 104


def test_simultaneous_match_and_single_view_preserve_full_score(tmp_path: Path) -> None:
    """正常场景与单面边界：两面同轮命中仍得 100 且无冲突；单面模板保留独立计分。"""
    f_vid, s_vid = tmp_path / "front.mp4", tmp_path / "side.mp4"
    f_good, f_dev = _punch_clip("front"), _punch_clip("front", deviated=True)
    s_good, s_dev = _punch_clip("side"), _punch_clip("side", deviated=True)
    f_tpl, _ = _save_tpl(tmp_path / "f.npz", f_good, view="front")
    s_tpl, _ = _save_tpl(tmp_path / "s.npz", s_good, view="side")

    with pose_cache():
        _inject_pose_cache(f_vid, _concat_two_rounds(f_good, f_dev))
        _inject_pose_cache(s_vid, _concat_two_rounds(s_good, s_dev))

        cfg_dual = ExamScoringConfig(
            actions=("front_straight",),
            scoring_mode="template_only",
            templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
        )
        res_dual = score_exam(f_vid, s_vid, cfg_dual, parallel=False, stop_evt=Event())
        assert res_dual.combined_percent == 100
        assert res_dual.front_segment == (0, 45) and res_dual.side_segment == (0, 45)
        assert res_dual.exam_scoring is not None
        act = res_dual.exam_scoring["actions"][0]
        assert act["dual_alignment"]["status"] == "agreed"
        assert act["dual_alignment"]["conflict"] is False
        assert "alignment_note" not in act

        # 单面（仅正面 / 仅侧面）保留独立 100 分
        for binding in (
            ActionTemplateBinding("front_straight", front_template=f_tpl),
            ActionTemplateBinding("front_straight", side_template=s_tpl),
        ):
            cfg_single = ExamScoringConfig(
                actions=("front_straight",),
                scoring_mode="template_only",
                templates={"front_straight": binding},
            )
            res_single = score_exam(f_vid, s_vid, cfg_single, parallel=False, stop_evt=Event())
            assert res_single.combined_percent == 100
            assert res_single.exam_scoring is not None
            assert "dual_alignment" not in res_single.exam_scoring["actions"][0]


def _combo_punch_clip(view: str, *, rear_hand: bool, fps: float = 30.0) -> np.ndarray:
    """双臂护位一致的连打单轮合成轨迹：仅出拳手沿对应视角伸展，另一手保持护位。"""
    n = int(round(fps * 2.0))
    t_sec = np.arange(n, dtype=np.float64) / fps
    curve = np.clip(1.0 - np.abs(t_sec - 1.0) / 0.5, 0.0, 1.0).astype(np.float32)
    x = np.full((n, 33, 4), 0.5, dtype=np.float32)
    x[:, :, 3] = 1.0
    x[:, 11, :2] = (0.58, 0.30)
    x[:, 12, :2] = (0.42, 0.30)
    x[:, 23:25, 1] = 0.60
    # 双臂共同起始护位（左右对称，确保停顿帧与前/后直拳起止护位一致）
    x[:, 13, :2] = (0.57, 0.43)
    x[:, 15:23:2, :2] = (0.60, 0.28)
    x[:, 14, :2] = (0.43, 0.43)
    x[:, 16:24:2, :2] = (0.40, 0.28)
    dx_e, dx_w = (0.04, 0.08) if view == "front" else (0.14, 0.28)
    if not rear_hand:
        x[:, 13, 1] -= 0.12 * curve
        x[:, 13, 0] += dx_e * curve
        x[:, 15:23:2, 0] += dx_w * curve[:, None]
    else:
        x[:, 14, 1] -= 0.12 * curve
        x[:, 14, 0] -= dx_e * curve
        x[:, 16:24:2, 0] -= dx_w * curve[:, None]
    return x


def test_multi_action_opposite_order_unifies_physical_order_and_records_conflict(
    tmp_path: Path,
) -> None:
    """同级场景：连打正侧对前直、后直顺序相反时，统一唯一物理时序并保留顺序冲突证据。"""
    f_vid, s_vid = tmp_path / "front.mp4", tmp_path / "side.mp4"
    f_front = _combo_punch_clip("front", rear_hand=False)
    f_rear = _combo_punch_clip("front", rear_hand=True)
    s_front = _combo_punch_clip("side", rear_hand=False)
    s_rear = _combo_punch_clip("side", rear_hand=True)

    f_front_tpl, q_ff = _save_tpl(tmp_path / "ff.npz", f_front, view="front")
    f_rear_tpl, q_fr = _save_tpl(tmp_path / "fr.npz", f_rear, view="front")
    s_front_tpl, q_sf = _save_tpl(tmp_path / "sf.npz", s_front, view="side")
    s_rear_tpl, q_sr = _save_tpl(tmp_path / "sr.npz", s_rear, view="side")

    # 正面：前直在前、后直在后；侧面：后直在前、前直在后
    front_seq = _concat_two_rounds(f_front, f_rear)
    side_seq = _concat_two_rounds(s_rear, s_front)

    # 独立计算两种统一物理顺序下的双面均值（每半区使用完全一致的起始护位）
    ord_fr_score = 0.5 * (
        0.5 * (_expected_dtw_score(q_ff, f_front) + _expected_dtw_score(q_sf, s_rear))
        + 0.5 * (_expected_dtw_score(q_fr, f_rear) + _expected_dtw_score(q_sr, s_front))
    )
    ord_rf_score = 0.5 * (
        0.5 * (_expected_dtw_score(q_fr, f_front) + _expected_dtw_score(q_sr, s_rear))
        + 0.5 * (_expected_dtw_score(q_ff, f_rear) + _expected_dtw_score(q_sf, s_front))
    )
    best_expected = max(ord_fr_score, ord_rf_score)
    assert best_expected < 0.99

    cfg = ExamScoringConfig(
        actions=("front_straight", "rear_straight"),
        scoring_mode="template_only",
        templates={
            "front_straight": ActionTemplateBinding("front_straight", f_front_tpl, s_front_tpl),
            "rear_straight": ActionTemplateBinding("rear_straight", f_rear_tpl, s_rear_tpl),
        },
    )
    with pose_cache():
        _inject_pose_cache(f_vid, front_seq)
        _inject_pose_cache(s_vid, side_seq)
        res = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())

    assert res.combined_percent < 100
    assert res.combined_score == pytest.approx(best_expected, abs=5e-3)
    assert res.exam_scoring is not None
    by_act = {a["action"]: a for a in res.exam_scoring["actions"]}
    for act_name in ("front_straight", "rear_straight"):
        entry = by_act[act_name]
        assert entry["similarity_score"] < 0.99
        align = entry["dual_alignment"]
        assert align["status"] == "order_conflict_realigned"
        assert align["same_instance"] is True and align["conflict"] is True
        assert align["order_conflict"] is True
        assert align["independent_front_order"] == ["front_straight", "rear_straight"]
        assert align["independent_side_order"] == ["rear_straight", "front_straight"]
        assert "顺序冲突" in entry["alignment_note"]

    # 两动作在正侧必须落在相同物理半区，且彼此互不重叠
    f_fs, f_fe = by_act["front_straight"]["front_segment"]
    s_fs, s_fe = by_act["front_straight"]["side_segment"]
    f_rs, f_re = by_act["rear_straight"]["front_segment"]
    s_rs, s_re = by_act["rear_straight"]["side_segment"]
    assert (f_fe < f_rs and s_fe < s_rs) or (f_re < f_fs and s_re < s_fs)


def test_different_fps_and_clip_start_offset_project_by_physical_seconds(tmp_path: Path) -> None:
    """边界场景：异帧率（30 vs 60 fps）与不同裁片起点按真实时钟秒投影，不强制帧号一致。"""
    f_vid, s_vid = tmp_path / "front30.mp4", tmp_path / "side60.mp4"
    f_good, f_dev = _punch_clip("front", fps=30.0), _punch_clip("front", fps=30.0, deviated=True)
    s_good60 = _punch_clip("side", fps=60.0)
    s_dev60 = _punch_clip("side", fps=60.0, deviated=True)
    f_tpl, q_f = _save_tpl(tmp_path / "f30.npz", f_good, view="front", fps=30.0)
    s_tpl, q_s = _save_tpl(tmp_path / "s60.npz", s_good60, view="side", fps=60.0)

    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )

    # 1. 异帧率同时命中第 1 轮：正面 (0, 45) @30fps vs 侧面 (0, 90) @60fps -> 仍为 100
    with pose_cache():
        _inject_pose_cache(f_vid, _concat_two_rounds(f_good, f_dev, fps=30.0), fps=30.0)
        _inject_pose_cache(s_vid, _concat_two_rounds(s_good60, s_dev60, fps=60.0), fps=60.0)
        res_sync = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
        assert res_sync.combined_percent == 100
        assert res_sync.front_segment is not None and res_sync.side_segment is not None
        assert res_sync.front_segment[1] <= 59 and res_sync.side_segment[1] >= 80
        assert res_sync.exam_scoring is not None
        assert res_sync.exam_scoring["actions"][0]["dual_alignment"]["status"] == "agreed"

    # 2. 异帧率跨轮冲突：正面 30fps 第 1 轮 vs 侧面 60fps 第 2 轮（帧号 208..300 -> 正面真实发力段）
    r2_expected = 0.5 * (
        _expected_dtw_score(q_f, f_dev[16:45]) + _expected_dtw_score(q_s, s_good60)
    )
    with pose_cache():
        _inject_pose_cache(f_vid, _concat_two_rounds(f_good, f_dev, fps=30.0), fps=30.0)
        _inject_pose_cache(s_vid, _concat_two_rounds(s_dev60, s_good60, fps=60.0), fps=60.0)
        res_split = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
        assert res_split.combined_percent < 100
        assert res_split.combined_score == pytest.approx(r2_expected, abs=2e-3)
        assert res_split.front_segment is not None and res_split.side_segment is not None
        assert 100 <= res_split.front_segment[0] <= 164
        assert 200 <= res_split.side_segment[0] <= 329

    # 3. 不同裁片起点（t_ms 偏移 3.5s）：正面 0..5.5s（两轮），侧面从 3.5s 才开始（仅第 2 轮，帧号 0..59）
    # 即使两路独立帧号都为 (0, 45)，按真实时钟秒仍不相交，必须对齐到 3.5..5.0s！
    s_good30 = _punch_clip("side", fps=30.0)
    s_tpl30, q_s30 = _save_tpl(tmp_path / "s30.npz", s_good30, view="side", fps=30.0)
    cfg_off = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl30)},
    )
    r2_off_expected = 0.5 * (
        _expected_dtw_score(q_f, f_dev[16:45]) + _expected_dtw_score(q_s30, s_good30)
    )
    with pose_cache():
        _inject_pose_cache(f_vid, _concat_two_rounds(f_good, f_dev, fps=30.0), fps=30.0, start_ms=0)
        _inject_pose_cache(s_vid, s_good30, fps=30.0, start_ms=3500)
        res_off = score_exam(f_vid, s_vid, cfg_off, parallel=False, stop_evt=Event())
        assert res_off.combined_percent < 100
        assert res_off.combined_score == pytest.approx(r2_off_expected, abs=1e-4)
        assert res_off.front_segment is not None and res_off.front_segment[0] >= 104
        assert res_off.side_segment is not None and res_off.side_segment[1] <= 59
        assert res_off.exam_scoring is not None
        align_off = res_off.exam_scoring["actions"][0]["dual_alignment"]
        assert align_off["status"] == "realigned"
        assert align_off["rejected_candidates"][0]["anchor_view"] == "front"


def test_missing_round_occluded_round_and_zero_overlap_coverage_guards(tmp_path: Path) -> None:
    """边界场景：缺一轮（截断 / 未检出）自动拒止未覆盖候选并回退到共同覆盖轮；零重叠拒绝合成。"""
    f_vid, s_vid = tmp_path / "front.mp4", tmp_path / "side.mp4"
    f_good, f_dev = _punch_clip("front"), _punch_clip("front", deviated=True)
    s_good = _punch_clip("side")
    f_tpl, q_f = _save_tpl(tmp_path / "f.npz", f_good, view="front")
    s_tpl, q_s = _save_tpl(tmp_path / "s.npz", s_good, view="side")

    # 正面：第 1 轮偏离，第 2 轮标准 -> 正面独立最优落在第 2 轮；侧面只有第 1 轮标准（真实发力段 16..44）
    r1_expected = 0.5 * (_expected_dtw_score(q_f, f_dev[16:45]) + _expected_dtw_score(q_s, s_good))
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )

    # 1. 侧面截断缺第 2 轮（仅 0..2s）
    with pose_cache():
        _inject_pose_cache(f_vid, _concat_two_rounds(f_dev, f_good))
        _inject_pose_cache(s_vid, s_good)
        res_trunc = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
        assert res_trunc.combined_score == pytest.approx(r1_expected, abs=1e-4)
        assert res_trunc.front_segment is not None and res_trunc.front_segment[1] <= 59
        assert res_trunc.side_segment is not None and res_trunc.side_segment[1] <= 59
        assert res_trunc.exam_scoring is not None
        align = res_trunc.exam_scoring["actions"][0]["dual_alignment"]
        assert align["anchor_view"] == "side"
        assert align["rejected_candidates"][0]["anchor_view"] == "front"

    # 2. 侧面第 2 轮全程姿态未检出（detected=False），不得拿前填帧充当有效覆盖
    side_two = _concat_two_rounds(s_good, s_good)
    det_mask = np.ones(len(side_two), dtype=bool)
    det_mask[105:] = False
    with pose_cache():
        _inject_pose_cache(f_vid, _concat_two_rounds(f_dev, f_good))
        _inject_pose_cache(s_vid, side_two, detected=det_mask)
        res_occ = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
        assert res_occ.combined_score == pytest.approx(r1_expected, abs=1e-4)
        assert res_occ.front_segment is not None and res_occ.front_segment[1] <= 59

    # 3. 两路物理时间完全零重叠（正面 0..2s，侧面 4..6s）-> 拒绝跨轮平均且不给假 0 分，标无法判定
    with pose_cache():
        _inject_pose_cache(f_vid, f_good, start_ms=0)
        _inject_pose_cache(s_vid, s_good, start_ms=4000)
        res_zero = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
        assert res_zero.combined_percent is None
        assert res_zero.combined_score is None
        assert res_zero.exam_scoring is not None
        assert res_zero.exam_scoring["similarity_unavailable"] is True
        assert res_zero.exam_scoring["template_needs_review"] is True
        act_zero = res_zero.exam_scoring["actions"][0]
        assert act_zero["similarity_score"] is None
        assert act_zero["similarity_unavailable"] is True
        assert act_zero["dual_alignment"]["status"] == "unresolved"
        assert act_zero["dual_alignment"]["same_instance"] is False
        assert "覆盖" in act_zero["alignment_note"]


def test_direct_subwindow_and_evaluate_actions_refuse_opposite_or_disjoint_fusion(
    tmp_path: Path,
) -> None:
    """直调 unify_multi_action_partitions / evaluate_exam_actions / recalculate 均保持 SSOT 护栏。"""
    raw_300 = Pose33RawSeries(np.zeros((300, 33, 4), dtype=np.float32), {"fps": 30.0})
    front_m = {
        "front_straight": type("M", (), {"start_frame": 10, "end_frame": 55, "fps": 30.0})(),
        "rear_straight": type("M", (), {"start_frame": 200, "end_frame": 245, "fps": 30.0})(),
    }
    side_m = {
        "front_straight": type("M", (), {"start_frame": 200, "end_frame": 245, "fps": 30.0})(),
        "rear_straight": type("M", (), {"start_frame": 10, "end_frame": 55, "fps": 30.0})(),
    }
    fc = resolve_view_clock(raw_300, None, front_m)
    sc = resolve_view_clock(raw_300, None, side_m)
    agreed, cands, meta = unify_multi_action_partitions(
        ("front_straight", "rear_straight"), front_m, side_m, fc, sc
    )
    assert agreed is None and meta["order_conflict"] is True and len(cands) == 2
    eq_part = build_equal_partition(("front_straight", "rear_straight"), fc, sc)
    sw = project_partition_to_clock(("front_straight", "rear_straight"), eq_part, sc)
    fw = project_partition_to_clock(("front_straight", "rear_straight"), eq_part, fc)
    assert sw == fw == {"front_straight": (0, 149), "rear_straight": (150, 299)}

    # 直调 evaluate_exam_actions 传入不相交的未预对齐明细，绝不静默求均值
    tpl = _save_tpl(tmp_path / "f.npz", _punch_clip("front"), view="front")[0]
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", tpl, tpl)},
    )
    inputs, _ = evaluate_exam_actions(
        cfg,
        {"front_straight": {"name": "前手直拳", "score": 1.0, "start": 0, "end": 45}},
        {"front_straight": {"name": "前手直拳", "score": 1.0, "start": 104, "end": 150}},
        raw_300,
        raw_300,
        None,
        target_fn=rule_target,
    )
    assert inputs[0]["similarity_score"] is None
    assert inputs[0]["similarity_unavailable"] is True
    assert inputs[0]["dual_alignment"]["same_instance"] is False
    assert inputs[0]["dual_alignment"]["conflict"] is True

    # recalculate_exam_scores 往返保留 dual_alignment、alignment_note 与不可用状态
    recalc = recalculate_exam_scores(inputs, scoring_mode="template_only")
    assert recalc["combined_percent"] is None
    assert recalc["combined_score"] is None
    assert recalc["similarity_unavailable"] is True
    assert recalc["actions"][0]["dual_alignment"] == inputs[0]["dual_alignment"]
    assert recalc["actions"][0]["alignment_note"] == inputs[0]["alignment_note"]


def test_multi_action_opposite_order_with_different_fps_and_shared_overlap_fallback(
    tmp_path: Path,
) -> None:
    """异帧率多动作反序统一物理秒分割；两独立最优均未覆盖但片段中段有交集时回落共同覆盖段对齐。"""
    # 1. 异帧率（正面 30fps vs 侧面 60fps）多动作顺序相反
    f_vid, s_vid = tmp_path / "f30_combo.mp4", tmp_path / "s60_combo.mp4"
    f_front, f_rear = (
        _combo_punch_clip("front", rear_hand=False, fps=30.0),
        _combo_punch_clip("front", rear_hand=True, fps=30.0),
    )
    s_front60, s_rear60 = (
        _combo_punch_clip("side", rear_hand=False, fps=60.0),
        _combo_punch_clip("side", rear_hand=True, fps=60.0),
    )
    ff_tpl, _ = _save_tpl(tmp_path / "ff30.npz", f_front, view="front", fps=30.0)
    fr_tpl, _ = _save_tpl(tmp_path / "fr30.npz", f_rear, view="front", fps=30.0)
    sf_tpl, _ = _save_tpl(tmp_path / "sf60.npz", s_front60, view="side", fps=60.0)
    sr_tpl, _ = _save_tpl(tmp_path / "sr60.npz", s_rear60, view="side", fps=60.0)

    cfg = ExamScoringConfig(
        actions=("front_straight", "rear_straight"),
        scoring_mode="template_only",
        templates={
            "front_straight": ActionTemplateBinding("front_straight", ff_tpl, sf_tpl),
            "rear_straight": ActionTemplateBinding("rear_straight", fr_tpl, sr_tpl),
        },
    )
    with pose_cache():
        _inject_pose_cache(f_vid, _concat_two_rounds(f_front, f_rear, fps=30.0), fps=30.0)
        _inject_pose_cache(s_vid, _concat_two_rounds(s_rear60, s_front60, fps=60.0), fps=60.0)
        res = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())

    assert res.combined_percent < 100
    assert res.exam_scoring is not None
    by_act = {a["action"]: a for a in res.exam_scoring["actions"]}
    assert all(a["dual_alignment"]["order_conflict"] is True for a in by_act.values())
    # 两动作在各自物理秒轴上同半区对应且互不重叠
    f_fs, f_fe = by_act["front_straight"]["front_segment"]
    s_fs, s_fe = by_act["front_straight"]["side_segment"]
    f_rs, f_re = by_act["rear_straight"]["front_segment"]
    s_rs, s_re = by_act["rear_straight"]["side_segment"]
    assert (f_fe < f_rs and s_fe < s_rs) or (f_re < f_fs and s_re < s_fs)

    # 2. 两路独立最优均落入对方未覆盖区，但中段 [2.0s, 4.0s] 有共同覆盖 -> 回落 shared_overlap
    f_mid_vid, s_mid_vid = tmp_path / "f_mid.mp4", tmp_path / "s_mid.mp4"
    f_good, f_dev = _punch_clip("front"), _punch_clip("front", deviated=True)
    s_good, s_dev = _punch_clip("side"), _punch_clip("side", deviated=True)
    f_tpl, q_f = _save_tpl(tmp_path / "fm.npz", f_good, view="front")
    s_tpl, q_s = _save_tpl(tmp_path / "sm.npz", s_good, view="side")
    # 共同覆盖段 [2.0s, 4.0s] 内正面偏离出拳须落在侧面真实发力核心投影段 [17:44]，禁止躲入前导静止护位
    mid_expected = 0.5 * (_expected_dtw_score(q_f, f_dev[17:44]) + _expected_dtw_score(q_s, s_dev))
    cfg_mid = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )
    with pose_cache():
        # 正面覆盖 0..4s（前 2s 标准、后 2s 偏离），侧面覆盖 2..6s（前 2s 偏离、后 2s 标准）
        _inject_pose_cache(f_mid_vid, np.concatenate([f_good, f_dev], axis=0), fps=30.0, start_ms=0)
        _inject_pose_cache(
            s_mid_vid, np.concatenate([s_dev, s_good], axis=0), fps=30.0, start_ms=2000
        )
        res_mid = score_exam(f_mid_vid, s_mid_vid, cfg_mid, parallel=False, stop_evt=Event())
    assert res_mid.combined_percent < 100
    assert res_mid.combined_score == pytest.approx(mid_expected, abs=1e-4)
    assert res_mid.exam_scoring is not None
    align_mid = res_mid.exam_scoring["actions"][0]["dual_alignment"]
    assert align_mid["anchor_view"] == "shared_overlap"
    assert align_mid["same_instance"] is True
    assert res_mid.front_segment is not None and res_mid.front_segment[0] >= 60
    assert res_mid.side_segment is not None and res_mid.side_segment[1] <= 59


def test_same_instance_shifted_endpoints_preserve_native_dtw_bounds(tmp_path: Path) -> None:
    """同一轮中两面 DTW 起止帧略有错位时判定一致，不强行截断或要求帧号完全相同。"""
    f_vid, s_vid = tmp_path / "f_shift.mp4", tmp_path / "s_shift.mp4"
    f_good = _punch_clip("front")
    s_good = _punch_clip("side")
    f_tpl, _ = _save_tpl(tmp_path / "fs.npz", f_good, view="front")
    # 侧面模板仅截取核心出拳段 [12:48]，使侧面天然匹配更窄起止点
    s_tpl, _ = _save_tpl(tmp_path / "ss.npz", s_good[12:48], view="side")
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )
    with pose_cache():
        _inject_pose_cache(f_vid, f_good)
        _inject_pose_cache(s_vid, s_good)
        res = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
    assert res.combined_percent == 100
    assert res.front_segment != res.side_segment
    assert res.exam_scoring is not None
    align = res.exam_scoring["actions"][0]["dual_alignment"]
    assert align["status"] == "agreed" and align["conflict"] is False


def test_different_fps_without_cache_or_video_propagates_result_fps_hint(tmp_path: Path) -> None:
    """无 pose_cache 且无落盘视频时，必须沿 CompareResult/detail.fps 按真实帧率换算秒并精准投影。"""
    f_tpl = _save_tpl(tmp_path / "f60.npz", _punch_clip("front"), view="front", fps=60.0)[0]
    s_tpl = _save_tpl(tmp_path / "s30.npz", _punch_clip("side"), view="side", fps=30.0)[0]
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )

    # 1. 同次一致：正面 60fps (120, 210) == 2.00–3.50s，侧面 30fps (60, 105) == 2.00–3.50s
    win_calls_sync: list[tuple[str, list[tuple[int, int]]]] = []

    def cmp_sync(tpls, video, **_kw):
        if Path(video).name == "missing_f60.mp4":
            return [
                SimpleNamespace(score=1.0, start_frame=120, end_frame=210, fps=60.0) for _ in tpls
            ]
        return [SimpleNamespace(score=1.0, start_frame=60, end_frame=105, fps=30.0) for _ in tpls]

    def cmp_win_sync(tpls, video, windows, **_kw):
        win_calls_sync.append((Path(video).name, list(windows)))
        return [
            [SimpleNamespace(score=0.5, start_frame=w[0], end_frame=w[1]) for w in windows]
            for _ in tpls
        ]

    res_sync = score_exam(
        Path("missing_f60.mp4"),
        Path("missing_s30.mp4"),
        cfg,
        compare=cmp_sync,
        compare_windows=cmp_win_sync,
        raw_series=lambda *_a, **_k: pytest.fail("template_only 不应提取原始序列"),
        stop_evt=Event(),
    )
    assert res_sync.combined_percent == 100
    assert win_calls_sync == []
    assert res_sync.exam_scoring is not None
    align_sync = res_sync.exam_scoring["actions"][0]["dual_alignment"]
    assert align_sync["status"] == "agreed" and align_sync["conflict"] is False
    assert align_sync["front"]["seconds"] == [2.0, 3.5]
    assert align_sync["side"]["seconds"] == [2.0, 3.5]

    # 2. 跨轮冲突：正面 60fps (0, 90) == 0.00–1.50s，侧面 30fps (105, 150) == 3.50–5.00s
    #    投影窗口必须严格为侧面 (0, 45) 与正面 (210, 300)
    win_calls_split: list[tuple[str, list[tuple[int, int]]]] = []

    def cmp_split(tpls, video, **_kw):
        if Path(video).name == "missing_f60.mp4":
            return [SimpleNamespace(score=1.0, start_frame=0, end_frame=90, fps=60.0) for _ in tpls]
        return [SimpleNamespace(score=1.0, start_frame=105, end_frame=150, fps=30.0) for _ in tpls]

    def cmp_win_split(tpls, video, windows, **_kw):
        name = Path(video).name
        win_calls_split.append((name, list(windows)))
        sc, fps_v = (0.9, 60.0) if name == "missing_f60.mp4" else (0.7, 30.0)
        return [
            [
                SimpleNamespace(score=sc, start_frame=w[0], end_frame=w[1], fps=fps_v)
                for w in windows
            ]
            for _ in tpls
        ]

    res_split = score_exam(
        Path("missing_f60.mp4"),
        Path("missing_s30.mp4"),
        cfg,
        compare=cmp_split,
        compare_windows=cmp_win_split,
        raw_series=lambda *_a, **_k: pytest.fail("template_only 不应提取原始序列"),
        stop_evt=Event(),
    )
    assert ("missing_s30.mp4", [(0, 45)]) in win_calls_split
    assert ("missing_f60.mp4", [(210, 300)]) in win_calls_split
    assert res_split.combined_score == pytest.approx(0.95)
    assert res_split.front_segment == (210, 300) and res_split.side_segment == (105, 150)

    # 3. 直调 evaluate_exam_actions（raw=None）同样尊重 detail["fps"]
    agreed_in, _ = evaluate_exam_actions(
        cfg,
        {
            "front_straight": {
                "name": "前手直拳",
                "score": 1.0,
                "start": 120,
                "end": 210,
                "fps": 60.0,
            }
        },
        {
            "front_straight": {
                "name": "前手直拳",
                "score": 1.0,
                "start": 60,
                "end": 105,
                "fps": 30.0,
            }
        },
        None,
        None,
        None,
        target_fn=rule_target,
    )
    assert agreed_in[0]["similarity_score"] == pytest.approx(1.0)
    assert agreed_in[0]["dual_alignment"]["status"] == "agreed"

    disjoint_in, _ = evaluate_exam_actions(
        cfg,
        {"front_straight": {"name": "前手直拳", "score": 1.0, "start": 0, "end": 90, "fps": 60.0}},
        {
            "front_straight": {
                "name": "前手直拳",
                "score": 1.0,
                "start": 105,
                "end": 150,
                "fps": 30.0,
            }
        },
        None,
        None,
        None,
        target_fn=rule_target,
    )
    assert disjoint_in[0]["similarity_score"] is None
    assert disjoint_in[0]["similarity_unavailable"] is True
    assert disjoint_in[0]["dual_alignment"]["same_instance"] is False
