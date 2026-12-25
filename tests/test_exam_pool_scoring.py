# -*- coding: utf-8 -*-
"""考试池计分与考试 v2 配置合并回归（``evaluation.scoring.exam_pool`` + ``exam_config``）。"""

from __future__ import annotations

from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from core.evaluation import (
    ActionTemplateBinding,
    ExamScoringConfig,
    TemplateError,
    score_exam,
    sides_for_stance,
)
from core.evaluation.scoring import exam_pool
from core.evaluation.scoring.exam_clock import (
    build_equal_partition,
    project_partition_to_clock,
    resolve_view_clock,
    unify_multi_action_partitions,
)
from core.pose import Pose33RawSeries, normalize_pose_xy_v3_batch
from core.pose.landmarks import NOSE
from tests import golden_harness as H


def _write(path: Path, *, variant="heavy", layout="pose33_v3", shape=(5, 22, 2)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"pose_variant": variant, "feature_layout": layout}
    np.savez_compressed(
        path, features=np.zeros(shape, np.float32), meta=np.array(meta, dtype=object)
    )
    return path


def test_usable_pools_filters_bad_templates_and_dedups(tmp_path) -> None:
    good = _write(tmp_path / "直拳.npz")
    bad = _write(tmp_path / "bad.npz", variant="full")
    front, side = exam_pool.usable_pools([good, bad, str(good), " ", None], [bad])
    assert front == [good] and side == []
    with pytest.raises(TemplateError) as exc:
        exam_pool.usable_pools([bad], None)
    assert exc.value.code == "template_missing"


def test_score_exam_pools_legacy_reuses_one_extraction_per_view(tmp_path) -> None:
    tpls = [_write(tmp_path / f"{n}.npz") for n in ("直拳", "自定义动作_正面")]
    side_tpls = [_write(tmp_path / "side" / "自定义动作_侧面.npz")]
    calls = []

    def compare(templates, video, **kwargs):
        calls.append((tuple(templates), video, kwargs["pose_variant"]))
        return [
            SimpleNamespace(score=0.5 + 0.1 * i, start_frame=i, end_frame=i + 3)
            for i in range(len(templates))
        ]

    res = exam_pool.score_exam_pools(
        tpls,
        side_tpls,
        Path("f.mp4"),
        Path("s.mp4"),
        compare=compare,
        raw_series=lambda *_a, **_k: pytest.fail("非规则目录动作不该提原始序列"),
        stop_evt=Event(),
    )
    assert [c[1] for c in calls] == [Path("f.mp4"), Path("s.mp4")]
    assert {c[2] for c in calls} == {"heavy"}
    assert res.front_score == pytest.approx(0.55)
    assert res.side_score == pytest.approx(0.5)
    assert [a["name"] for a in res.action_scores] == ["直拳", "自定义动作_正面", "自定义动作_侧面"]
    assert res.combined_score == pytest.approx((0.5 + 0.6 + 0.5) / 3)
    assert res.front_segment == (0, 3) and res.side_segment == (0, 3)


def test_v2_exam_config_merges_front_and_side_templates_per_action(tmp_path) -> None:
    front_tpl = _write(tmp_path / "any_front.npz")
    side_tpl = _write(tmp_path / "any_side.npz")
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        stance="left",
        scoring_mode="template_only",
        templates={
            "front_straight": ActionTemplateBinding(
                "front_straight",
                front_template=str(front_tpl),
                side_template=str(side_tpl),
            )
        },
    )

    def compare(templates, video, **kwargs):
        score = 0.6 if Path(video).name == "f.mp4" else 0.8
        return [SimpleNamespace(score=score, start_frame=1, end_frame=5) for _ in templates]

    res = exam_pool.score_exam(
        Path("f.mp4"),
        Path("s.mp4"),
        cfg,
        compare=compare,
        raw_series=lambda *_a, **_k: pytest.fail("template_only 不该提取规则原始序列"),
        stop_evt=Event(),
    )
    assert res.front_score == pytest.approx(0.6)
    assert res.side_score == pytest.approx(0.8)
    assert res.combined_score == pytest.approx(0.7)
    assert len(res.action_scores) == 1
    assert res.action_scores[0]["action"] == "front_straight"
    assert res.action_scores[0]["score"] == pytest.approx(0.7)
    assert res.exam_scoring is not None
    assert res.exam_scoring["similarity_score"] == pytest.approx(0.7)
    assert res.exam_scoring["combined_percent"] == 70


def _raw_series(action: str, view: str):
    """合成练习序列（左式）作为考试的正式原始序列：归一化坐标，未检出帧 visibility 置 0（D-2）。"""
    from core.pose import Pose33RawSeries
    from tests.eval_diff import synth_practice as sp

    lm, detected = sp.landmarks(action, "left", view, 7)
    lm = lm.astype(np.float32)
    lm[~detected, :, 3] = 0.0
    return Pose33RawSeries(
        landmarks=lm,
        meta={
            "video": f"{view}.mp4",
            "fps": sp.FPS,
            "frame_count": sp.N,
            "width": sp.W,
            "height": sp.H,
            "start_frame": 0,
            "valid_conf_thr": 0.5,
        },
    )


def test_catalog_actions_get_rule_checks_without_changing_the_score(tmp_path) -> None:
    """D-3：考试池里属于规则目录的动作按统一目录、左式、相位窗口逐视角检查，只写结论，不改分数。"""
    front_tpls = [_write(tmp_path / "前手直拳.npz"), _write(tmp_path / "直拳.npz")]
    side_tpls = [_write(tmp_path / "side" / "前手直拳.npz")]

    def compare(templates, video, **_kwargs):
        return [SimpleNamespace(score=0.8, start_frame=30, end_frame=45) for _ in templates]

    res = exam_pool.score_exam_pools(
        front_tpls,
        side_tpls,
        Path("front.mp4"),
        Path("side.mp4"),
        compare=compare,
        raw_series=lambda video, **_k: _raw_series("front_straight", Path(video).stem),
        stop_evt=Event(),
    )
    assert res.combined_score == pytest.approx(0.8) and res.rule_error == ""
    assert [(r["name"], r["view"], r["action"], r["stance"]) for r in res.rule_checks] == [
        ("前手直拳", "front", "front_straight", "left"),
        ("前手直拳", "side", "front_straight", "left"),
    ]
    front, side = res.rule_checks[0], res.rule_checks[1]
    assert front["start"] == 0 and front["end"] == 75  # 匹配窗口前后各放宽 1 秒
    front_codes = {c.code for c in front["checks"]}
    side_codes = {c.code for c in side["checks"]}
    assert {"stance_height", "stance_width", "stance_torso", "guard_jaw"} <= front_codes
    assert {"stance_elbow", "punch_extension", "guard_shoulder"} <= side_codes
    assert "stance_width" not in side_codes  # 站距只在正面测量
    assert all(
        c.state in {"pass", "violation", "unable"} for c in (*front["checks"], *side["checks"])
    )
    assert any(c.state in {"pass", "violation"} for c in front["checks"] if c.phase == "start")


def test_score_exam_pools_removes_exam_config_dual_track(tmp_path) -> None:
    """[P1-10] score_exam_pools 不再接受 exam_config 双轨参数。"""
    tpl = _write(tmp_path / "前手直拳.npz")
    cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")
    with pytest.raises(TypeError):
        exam_pool.score_exam_pools(
            [tpl],
            [tpl],
            Path("f.mp4"),
            Path("s.mp4"),
            exam_config=cfg,  # type: ignore[call-arg]
        )


def _synth_side_punch_clip(punches_s: tuple[float, ...], seconds: float = 6.0) -> np.ndarray:
    fps = 30.0
    n = int(seconds * fps)
    lm = np.zeros((n, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 0.96
    f_sh, f_el, f_wr, f_hp, f_kn, f_ak, _hl, _to = sides_for_stance("front", "left")
    r_sh, r_el, r_wr, r_hp, r_kn, r_ak, _rhl, _rto = sides_for_stance("rear", "left")
    pts = {
        NOSE: (0.54, 0.14),
        f_sh: (0.50, 0.28),
        r_sh: (0.50, 0.28),
        f_hp: (0.50, 0.58),
        r_hp: (0.50, 0.58),
        f_el: (0.54, 0.36),
        f_wr: (0.58, 0.22),
        r_el: (0.53, 0.36),
        r_wr: (0.56, 0.22),
        f_kn: (0.58, 0.74),
        f_ak: (0.62, 0.90),
        r_kn: (0.43, 0.74),
        r_ak: (0.41, 0.90),
    }
    for idx, xy in pts.items():
        lm[:, idx, :2] = xy
    times = np.arange(n) / fps
    for t0 in punches_s:
        for wrist, elbow, ps, pe in ((f_wr, f_el, t0, t0 + 0.3), (r_wr, r_el, t0 + 0.4, t0 + 0.7)):
            inside = (times >= ps) & (times <= pe)
            reach = 0.22 * (1.0 - np.abs(2.0 * (times[inside] - ps) / (pe - ps) - 1.0))
            lm[inside, wrist, 0] += reach
            lm[inside, elbow, 0] += 0.5 * reach
    return lm


def test_score_exam_preserves_segments_reps_notes_and_collided_combo_isolation(tmp_path) -> None:
    """[P1-1][P1-9][P0-3] 透传区间/逐次/漏次且删截断 timing_diagnostics；模板碰撞时顺序分窗隔离。"""
    # 1. 仅做 1 次 step_straight_combo（应为 2 次），验证 P1-1 与 P1-9 字段透传
    one_side = _synth_side_punch_clip((1.5,), seconds=6.0)
    one_front = one_side.copy()
    f_feats, _ = normalize_pose_xy_v3_batch(one_front[40:75])
    s_feats, _ = normalize_pose_xy_v3_batch(one_side[40:75])
    f_tpl = tmp_path / "f_step.npz"
    s_tpl = tmp_path / "s_step.npz"
    for p, feats in ((f_tpl, f_feats), (s_tpl, s_feats)):
        np.savez_compressed(
            p,
            features=feats,
            meta=np.array(
                {
                    "pose_variant": "heavy",
                    "feature_layout": "pose33_v3",
                    "normalizer_version": "v3",
                },
                dtype=object,
            ),
        )
    cfg1 = ExamScoringConfig(
        actions=("step_straight_combo",),
        scoring_mode="hybrid",
        templates={
            "step_straight_combo": ActionTemplateBinding(
                "step_straight_combo", str(f_tpl), str(s_tpl)
            )
        },
    )
    H.clear_registry()
    H.register_video("golden://p19_f.mp4", one_front, fps=30.0, width=720, height=720)
    H.register_video("golden://p19_s.mp4", one_side, fps=30.0, width=720, height=720)
    with H.replay_context():
        r1 = score_exam(
            Path("golden://p19_f.mp4"), Path("golden://p19_s.mp4"), cfg1, stop_evt=Event()
        )
    assert r1.exam_scoring is not None
    act1 = r1.exam_scoring["actions"][0]
    assert "timing_diagnostics" not in act1
    assert len(act1["shared_action_record"]["eventDetails"]) == 2
    assert isinstance(act1["front_segment"], tuple) and len(act1["front_segment"]) == 2
    assert isinstance(act1["side_segment"], tuple) and len(act1["side_segment"]) == 2
    assert len(act1["repetitions"]) == 1
    assert act1["repetition_note"].startswith("检测到 1 次动作")
    assert len(r1.action_scores[0]["repetitions"]) == 1
    assert r1.action_scores[0]["repetition_note"] == act1["repetition_note"]

    # 2. 碰撞回退：前 6s（straight_combo）略带偏移导致两动作粗匹配同落入后 6s，仍须按顺序非重叠子窗隔离
    twelve_side = _synth_side_punch_clip((1.5, 7.5, 9.5), seconds=12.0)
    twelve_side[40:75, 15, 0] += 0.03  # 轻微偏移前段，使无约束模板匹配优先落入后段
    twelve_front = twelve_side.copy()
    cfg2 = ExamScoringConfig(
        actions=("straight_combo", "step_straight_combo"),
        scoring_mode="hybrid",
        templates={
            "straight_combo": ActionTemplateBinding("straight_combo", str(f_tpl), str(s_tpl)),
            "step_straight_combo": ActionTemplateBinding(
                "step_straight_combo", str(f_tpl), str(s_tpl)
            ),
        },
    )
    H.register_video("golden://col_f.mp4", twelve_front, fps=30.0, width=720, height=720)
    H.register_video("golden://col_s.mp4", twelve_side, fps=30.0, width=720, height=720)
    with H.replay_context():
        r2 = score_exam(
            Path("golden://col_f.mp4"), Path("golden://col_s.mp4"), cfg2, stop_evt=Event()
        )
    H.clear_registry()
    assert r2.exam_scoring is not None
    first_act, second_act = r2.exam_scoring["actions"]
    assert first_act["side_segment"][1] < 180
    assert len(second_act["repetitions"]) == 2
    assert all(rep["start"] >= 180 for rep in second_act["repetitions"])


def test_multi_action_partitions_sort_by_time_and_allow_touching_endpoints() -> None:
    """[R2 P0-2][R2 P1-1] 按真实时间序排序并兼容端点轻触，template_only 可经视频元数据探针分窗。"""
    raw_300 = Pose33RawSeries(np.zeros((300, 33, 4), dtype=np.float32), {"fps": 30.0})
    touching_f = {
        "a": SimpleNamespace(start_frame=10, end_frame=60, fps=30.0),
        "b": SimpleNamespace(start_frame=60, end_frame=290, fps=30.0),
    }
    fc_300 = resolve_view_clock(raw_300, None, touching_f)
    sc_300 = resolve_view_clock(raw_300, None, touching_f)
    agreed, cands, meta = unify_multi_action_partitions(
        ("a", "b"), touching_f, touching_f, fc_300, sc_300
    )
    assert agreed is not None and cands == [agreed] and meta["order_conflict"] is False
    assert project_partition_to_clock(("a", "b"), agreed, sc_300) == {"a": (0, 59), "b": (60, 299)}
    assert project_partition_to_clock(("a", "b"), agreed, fc_300) == {"a": (0, 59), "b": (60, 299)}

    # 逆序端点轻触：配置顺序为 ("b", "a")，仍按真实时间序切在交界帧 60
    rev_agreed, rev_cands, rev_meta = unify_multi_action_partitions(
        ("b", "a"), touching_f, touching_f, fc_300, sc_300
    )
    assert rev_agreed is not None and rev_cands == [rev_agreed]
    assert rev_meta["order_conflict"] is False
    assert project_partition_to_clock(("b", "a"), rev_agreed, sc_300) == {
        "b": (60, 299),
        "a": (0, 59),
    }
    assert project_partition_to_clock(("b", "a"), rev_agreed, fc_300) == {
        "b": (60, 299),
        "a": (0, 59),
    }

    # 逆序非重叠 360 帧：front_low_kick=(40,75), rear_low_kick=(220,255)
    raw_360 = Pose33RawSeries(np.zeros((360, 33, 4), dtype=np.float32), {"fps": 30.0})
    rev_kick_m = {
        "front_low_kick": SimpleNamespace(start_frame=40, end_frame=75, fps=30.0),
        "rear_low_kick": SimpleNamespace(start_frame=220, end_frame=255, fps=30.0),
    }
    fc_360 = resolve_view_clock(raw_360, None, rev_kick_m)
    sc_360 = resolve_view_clock(raw_360, None, rev_kick_m)
    rk_agreed, rk_cands, rk_meta = unify_multi_action_partitions(
        ("rear_low_kick", "front_low_kick"), rev_kick_m, rev_kick_m, fc_360, sc_360
    )
    assert rk_agreed is not None and rk_cands == [rk_agreed] and rk_meta["order_conflict"] is False
    assert project_partition_to_clock(("rear_low_kick", "front_low_kick"), rk_agreed, sc_360) == {
        "rear_low_kick": (148, 359),
        "front_low_kick": (0, 147),
    }
    assert project_partition_to_clock(("rear_low_kick", "front_low_kick"), rk_agreed, fc_360) == {
        "rear_low_kick": (148, 359),
        "front_low_kick": (0, 147),
    }

    # 实质重叠（prev_end > next_start）与缺失锚点仍判定碰撞并均分
    overlap_m = {
        "a": SimpleNamespace(start_frame=10, end_frame=61, fps=30.0),
        "b": SimpleNamespace(start_frame=60, end_frame=290, fps=30.0),
    }
    ov_agreed, ov_cands, ov_meta = unify_multi_action_partitions(
        ("a", "b"), overlap_m, overlap_m, fc_300, sc_300
    )
    assert ov_agreed is None and ov_meta["order_conflict"] is False
    assert len(ov_cands) == 1 and ov_cands[0].source == "equal_fallback"
    eq_part = build_equal_partition(("a", "b"), fc_300, sc_300)
    assert project_partition_to_clock(("a", "b"), eq_part, sc_300) == {
        "a": (0, 149),
        "b": (150, 299),
    }

    miss_agreed, miss_cands, miss_meta = unify_multi_action_partitions(
        ("a", "b"), {}, {"a": touching_f["a"]}, fc_300, sc_300
    )
    assert miss_agreed is None and miss_meta["order_conflict"] is False
    assert len(miss_cands) == 1 and miss_cands[0].source == "equal_fallback"
    assert project_partition_to_clock(("a", "b"), eq_part, sc_300) == {
        "a": (0, 149),
        "b": (150, 299),
    }

    # raw 为 None 时走轻量视频探针，无需 Pose33RawSeries
    H.clear_registry()
    H.register_video("golden://probe_f.mp4", np.zeros((300, 33, 4), dtype=np.float32), fps=30.0)
    H.register_video("golden://probe_s.mp4", np.zeros((300, 33, 4), dtype=np.float32), fps=30.0)
    with H.replay_context():
        p_fc = resolve_view_clock(None, Path("golden://probe_f.mp4"), touching_f)
        p_sc = resolve_view_clock(None, Path("golden://probe_s.mp4"), touching_f)
        p_agreed, p_cands, p_meta = unify_multi_action_partitions(
            ("a", "b"), touching_f, touching_f, p_fc, p_sc
        )
    H.clear_registry()
    assert p_agreed is not None and p_cands == [p_agreed] and p_meta["order_conflict"] is False
    assert project_partition_to_clock(("a", "b"), p_agreed, p_sc) == {"a": (0, 59), "b": (60, 299)}
    assert project_partition_to_clock(("a", "b"), p_agreed, p_fc) == {"a": (0, 59), "b": (60, 299)}


def _save_pose33_tpl(path: Path, raw_slice: np.ndarray) -> Path:
    feats, _ = normalize_pose_xy_v3_batch(raw_slice)
    np.savez_compressed(
        path,
        features=feats,
        meta=np.array(
            {
                "pose_variant": "heavy",
                "feature_layout": "pose33_v3",
                "normalizer_version": "v3",
            },
            dtype=object,
        ),
    )
    return path


def test_score_exam_template_only_isolates_collided_front_and_side_combos(tmp_path) -> None:
    """[R2 P1-1] template_only 多动作（含纯非逐次与混合逐次）在正/侧均须完成碰撞隔离。"""
    twelve_side = _synth_side_punch_clip((1.5, 7.5, 9.5), seconds=12.0)
    f_tpl = _save_pose33_tpl(tmp_path / "tpl_f.npz", twelve_side[40:75])
    s_tpl = _save_pose33_tpl(tmp_path / "tpl_s.npz", twelve_side[40:75])
    twelve_side[40:75, 15, 0] += 0.03  # 轻微偏移前段，使无约束正/侧粗匹配同落入后段
    twelve_front = twelve_side.copy()

    H.clear_registry()
    H.register_video("golden://t_col_f.mp4", twelve_front, fps=30.0, width=720, height=720)
    H.register_video("golden://t_col_s.mp4", twelve_side, fps=30.0, width=720, height=720)
    try:
        for actions in (
            ("front_straight", "straight_combo"),
            ("straight_combo", "step_straight_combo"),
        ):
            cfg = ExamScoringConfig(
                actions=actions,
                scoring_mode="template_only",
                templates={
                    actions[0]: ActionTemplateBinding(actions[0], str(f_tpl), str(s_tpl)),
                    actions[1]: ActionTemplateBinding(actions[1], str(f_tpl), str(s_tpl)),
                },
            )
            with H.replay_context():
                res = score_exam(
                    Path("golden://t_col_f.mp4"),
                    Path("golden://t_col_s.mp4"),
                    cfg,
                    stop_evt=Event(),
                )
            assert res.exam_scoring is not None
            first_act, second_act = res.exam_scoring["actions"]
            assert first_act["front_segment"][1] < 180
            assert first_act["side_segment"][1] < 180
            assert second_act["front_segment"][0] >= 180
            assert second_act["side_segment"][0] >= 180
            if actions[1] == "step_straight_combo":
                assert len(second_act["repetitions"]) == 2
                assert all(rep["start"] >= 180 for rep in second_act["repetitions"])
    finally:
        H.clear_registry()


def test_rule_target_hard_clamps_to_subwindow_including_disjoint_and_no_windows(tmp_path) -> None:
    """[R2 P1-2] rule_target 在未重匹配碰撞与无交集详情下严格钳制于 [sub_start, sub_end]。"""
    raw_360 = Pose33RawSeries(
        np.zeros((360, 33, 4), dtype=np.float32),
        {"fps": 30.0, "width": 720, "height": 720},
    )

    disjoint = exam_pool.rule_target(
        raw_360,
        {"name": "a", "start": 220, "end": 255, "sub_start": 0, "sub_end": 179},
        "straight_combo",
        "side",
        is_multi_action=True,
    )
    assert (disjoint["start"], disjoint["end"]) == (0, 179)

    margin_bleed = exam_pool.rule_target(
        raw_360,
        {"name": "a", "start": 190, "end": 210, "sub_start": 0, "sub_end": 179},
        "straight_combo",
        "side",
        is_multi_action=True,
    )
    assert (margin_bleed["start"], margin_bleed["end"]) == (0, 179)

    reverse_disjoint = exam_pool.rule_target(
        raw_360,
        {"name": "b", "start": 40, "end": 75, "sub_start": 180, "sub_end": 359},
        "step_straight_combo",
        "side",
        is_multi_action=True,
    )
    assert (reverse_disjoint["start"], reverse_disjoint["end"]) == (180, 359)

    partial = exam_pool.rule_target(
        raw_360,
        {"name": "a", "start": 165, "end": 205, "sub_start": 0, "sub_end": 179},
        "straight_combo",
        "side",
        is_multi_action=True,
    )
    assert (partial["start"], partial["end"]) == (135, 179)

    # compare_windows=None 时碰撞未重匹配，score_exam 规则切片仍被硬钳制在各动作子窗内
    twelve_side = _synth_side_punch_clip((1.5, 7.5, 9.5), seconds=12.0)
    f_tpl = _save_pose33_tpl(tmp_path / "nw_f.npz", twelve_side[40:75])
    s_tpl = _save_pose33_tpl(tmp_path / "nw_s.npz", twelve_side[40:75])
    twelve_side[40:75, 15, 0] += 0.03
    twelve_front = twelve_side.copy()
    cfg = ExamScoringConfig(
        actions=("straight_combo", "step_straight_combo"),
        scoring_mode="hybrid",
        templates={
            "straight_combo": ActionTemplateBinding("straight_combo", str(f_tpl), str(s_tpl)),
            "step_straight_combo": ActionTemplateBinding(
                "step_straight_combo", str(f_tpl), str(s_tpl)
            ),
        },
    )
    H.clear_registry()
    H.register_video("golden://nw_col_f.mp4", twelve_front, fps=30.0, width=720, height=720)
    H.register_video("golden://nw_col_s.mp4", twelve_side, fps=30.0, width=720, height=720)
    try:
        with H.replay_context():
            res = score_exam(
                Path("golden://nw_col_f.mp4"),
                Path("golden://nw_col_s.mp4"),
                cfg,
                compare_windows=None,
                stop_evt=Event(),
            )
    finally:
        H.clear_registry()
    by_act = [r for r in res.rule_checks if r["action"] == "straight_combo"]
    by_step = [r for r in res.rule_checks if r["action"] == "step_straight_combo"]
    assert by_act and all(0 <= r["start"] <= r["end"] <= 179 for r in by_act)
    assert by_step and all(180 <= r["start"] <= r["end"] <= 359 for r in by_step)


def _upright_pose_clip(n: int) -> np.ndarray:
    lm = np.zeros((n, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 0.99
    coords = {
        11: (0.65, 0.35),
        12: (0.35, 0.35),
        13: (0.72, 0.48),
        14: (0.28, 0.48),
        15: (0.76, 0.42),
        16: (0.24, 0.42),
        17: (0.78, 0.41),
        18: (0.22, 0.41),
        19: (0.77, 0.40),
        20: (0.23, 0.40),
        21: (0.75, 0.41),
        22: (0.25, 0.41),
        23: (0.60, 0.65),
        24: (0.40, 0.65),
        25: (0.62, 0.80),
        26: (0.38, 0.80),
        27: (0.62, 0.94),
        28: (0.38, 0.94),
        29: (0.63, 0.96),
        30: (0.37, 0.96),
        31: (0.60, 0.96),
        32: (0.40, 0.96),
    }
    for idx, (x, y) in coords.items():
        lm[:, idx, 0] = x
        lm[:, idx, 1] = y
    return lm


def test_multi_action_template_only_partial_unavailable_headline_and_scores(tmp_path: Path):
    """多动作纯模板考试对照全部可评、部分缺分与全部不可评三种情形的分数、复核标记与报告标题。"""
    from core.reporting import build_exam_report_model
    from core.services.templates import create_template_from_video

    act1 = _upright_pose_clip(24)
    act1[:, 15, 0] += 0.15 * np.sin(np.linspace(0.0, np.pi, 24, dtype=np.float32))
    act2 = _upright_pose_clip(96)
    act2[:, 16, 0] -= 0.15 * np.sin(np.linspace(0.0, np.pi, 96, dtype=np.float32))
    combo_ok = np.concatenate([act1, act2], axis=0)
    combo_partial = combo_ok.copy()
    combo_partial[24:, :, 3] = 0.0
    combo_none = combo_ok.copy()
    combo_none[:, :, 3] = 0.0

    H.clear_registry()
    H.register_video("p12://act1.mp4", act1, fps=30.0)
    H.register_video("p12://act2.mp4", act2, fps=30.0)
    H.register_video("p12://ok.mp4", combo_ok, fps=30.0)
    H.register_video("p12://partial.mp4", combo_partial, fps=30.0)
    H.register_video("p12://none.mp4", combo_none, fps=30.0)
    ta1, ta2 = tmp_path / "a1.npz", tmp_path / "a2.npz"
    try:
        with H.replay_context():
            create_template_from_video(
                "p12://act1.mp4", pose_variant="heavy", out_path=ta1, auto_crop=False
            )
            create_template_from_video(
                "p12://act2.mp4", pose_variant="heavy", out_path=ta2, auto_crop=False
            )
            cfg = ExamScoringConfig(
                actions=("front_straight", "rear_straight"),
                stance="left",
                scoring_mode="template_only",
                templates={
                    "front_straight": ActionTemplateBinding("front_straight", str(ta1), str(ta1)),
                    "rear_straight": ActionTemplateBinding("rear_straight", str(ta2), str(ta2)),
                },
            )
            res_ok = score_exam(Path("p12://ok.mp4"), Path("p12://ok.mp4"), cfg, parallel=False)
            res_partial = score_exam(
                Path("p12://partial.mp4"), Path("p12://partial.mp4"), cfg, parallel=False
            )
            res_none = score_exam(
                Path("p12://none.mp4"), Path("p12://none.mp4"), cfg, parallel=False
            )
    finally:
        H.clear_registry()

    # 1) 全部可评：双项满分，报告正常显示评定完成
    es_ok = res_ok.exam_scoring
    assert [a["final_score"] for a in es_ok["actions"]] == [
        pytest.approx(1.0, abs=1e-4),
        pytest.approx(1.0, abs=1e-4),
    ]
    assert not es_ok.get("template_needs_review")
    m_ok = build_exam_report_model(es_ok)
    assert "纯模板相似度评定完成（综合得分 100 分）" in m_ok.headline.title
    assert m_ok.headline.status_tone == "info"
    assert m_ok.headline.level == "info"

    # 2) 部分缺分：前手直拳 1.0、后手直拳 None，标题明确标暂定分与缺分动作复核原因
    es_partial = res_partial.exam_scoring
    assert es_partial["actions"][0]["final_score"] == pytest.approx(1.0, abs=1e-4)
    assert es_partial["actions"][1]["final_score"] is None
    assert es_partial["actions"][1]["similarity_unavailable"] is True
    assert es_partial["template_needs_review"] is True
    assert es_partial["combined_percent"] == 100
    assert "后手直拳" in es_partial["similarity_unavailable_reason"]
    m_partial = build_exam_report_model(es_partial)
    assert "部分动作模板相似度无法判定" in m_partial.headline.title
    assert "暂定得分 100 分" in m_partial.headline.title
    assert "后手直拳" in m_partial.headline.subtitle
    assert "暂定分" in m_partial.headline.subtitle
    assert m_partial.headline.status_tone == "notice"
    assert m_partial.headline.level == "warning"

    # 3) 全部不可评：总分为 None，报告提示无法计算模板相似度
    es_none = res_none.exam_scoring
    assert [a["final_score"] for a in es_none["actions"]] == [None, None]
    assert es_none["combined_score"] is None
    assert es_none["combined_percent"] is None
    assert es_none["template_needs_review"] is True
    m_none = build_exam_report_model(es_none)
    assert "暂无法计算模板相似度" in m_none.headline.title
    assert m_none.headline.status_tone == "unable"
    assert m_none.headline.level == "warning"


def test_hybrid_exam_report_distinguishes_partial_missing_from_all_missing_and_full(tmp_path: Path):
    """混合考试对照模板全可用、部分缺分（综合分≠规则分）与全缺三种情形的逐项成绩和报告说明。"""
    from core.evaluation import recalculate_exam_scores
    from core.reporting import build_exam_report_model
    from core.services.templates import create_template_from_video

    act1 = _upright_pose_clip(24)
    act1[:, 15, 0] += 0.15 * np.sin(np.linspace(0.0, np.pi, 24, dtype=np.float32))
    act2 = _upright_pose_clip(96)
    act2[:, 16, 0] -= 0.15 * np.sin(np.linspace(0.0, np.pi, 96, dtype=np.float32))
    combo_ok = np.concatenate([act1, act2], axis=0)
    combo_ok[:24, 15, 0] += 0.12
    combo_partial = combo_ok.copy()
    combo_partial[24:, :, 3] = 0.0
    combo_none = combo_ok.copy()
    combo_none[:, :, 3] = 0.0

    H.clear_registry()
    H.register_video("p13://act1.mp4", act1, fps=30.0)
    H.register_video("p13://act2.mp4", act2, fps=30.0)
    H.register_video("p13://ok.mp4", combo_ok, fps=30.0)
    H.register_video("p13://partial.mp4", combo_partial, fps=30.0)
    H.register_video("p13://none.mp4", combo_none, fps=30.0)
    ta1, ta2 = tmp_path / "h1.npz", tmp_path / "h2.npz"
    try:
        with H.replay_context():
            create_template_from_video(
                "p13://act1.mp4", pose_variant="heavy", out_path=ta1, auto_crop=False
            )
            create_template_from_video(
                "p13://act2.mp4", pose_variant="heavy", out_path=ta2, auto_crop=False
            )
            cfg = ExamScoringConfig(
                actions=("front_straight", "rear_straight"),
                stance="left",
                scoring_mode="hybrid",
                similarity_weight=0.4,
                rule_weight=0.6,
                templates={
                    "front_straight": ActionTemplateBinding("front_straight", str(ta1), str(ta1)),
                    "rear_straight": ActionTemplateBinding("rear_straight", str(ta2), str(ta2)),
                },
            )
            r_ok = score_exam(Path("p13://ok.mp4"), Path("p13://ok.mp4"), cfg, parallel=False)
            r_part = score_exam(
                Path("p13://partial.mp4"), Path("p13://partial.mp4"), cfg, parallel=False
            )
            r_none = score_exam(Path("p13://none.mp4"), Path("p13://none.mp4"), cfg, parallel=False)
    finally:
        H.clear_registry()

    # 1) 全可用：两项均有模板分与融合分，副标题无不可用提示
    es_ok = r_ok.exam_scoring
    assert all(a["similarity_score"] is not None for a in es_ok["actions"])
    assert not es_ok.get("template_needs_review")
    m_ok = build_exam_report_model(es_ok)
    assert "模板相似度不可用" not in m_ok.headline.subtitle

    # 2) 部分缺分：前手含模板融合分，后手暂按规则分，综合分≠规则分，报告不得称全场为规则暂定分
    es_part = r_part.exam_scoring
    front_a, rear_a = es_part["actions"]
    assert front_a["similarity_score"] is not None and front_a["similarity_score"] > 0.8
    assert front_a["final_score"] == pytest.approx(
        0.4 * front_a["similarity_score"] + 0.6 * front_a["rule_score"], abs=1e-5
    )
    assert rear_a["similarity_score"] is None and rear_a["similarity_unavailable"] is True
    assert rear_a["final_score"] == pytest.approx(rear_a["rule_score"], abs=1e-5)
    assert es_part["combined_percent"] != int(round(es_part["rule_score"] * 100.0))
    assert es_part["template_needs_review"] is True
    m_part = build_exam_report_model(es_part)
    assert f"综合得分 {es_part['combined_percent']} 分" in m_part.headline.subtitle
    assert "当前综合分为规则暂定分" not in m_part.headline.subtitle
    assert "仅后手直拳暂按规则计分" in m_part.headline.subtitle
    assert "前手直拳的模板成绩" in m_part.headline.subtitle
    assert "请考官复核" in m_part.headline.subtitle

    # 3) 全缺：双项均无模板分，综合分等于规则分，报告明确说明当前综合分为规则暂定分
    es_none = r_none.exam_scoring
    assert all(
        a["similarity_score"] is None and a["similarity_unavailable"] for a in es_none["actions"]
    )
    assert es_none["combined_percent"] == int(round(es_none["rule_score"] * 100.0))
    m_none = build_exam_report_model(es_none)
    assert "当前综合分为规则暂定分" in m_none.headline.subtitle
    assert "前手直拳" in m_none.headline.subtitle and "后手直拳" in m_none.headline.subtitle

    # 4) 全部规则通过分支同样区分部分缺分与全缺
    es_pass_part = recalculate_exam_scores(
        [
            {
                "action": "front_straight",
                "action_label": "前手直拳",
                "similarity_score": 0.90,
                "checks": [{"check_id": "c1", "label": "检查1", "machine_status": "pass"}],
            },
            {
                "action": "rear_straight",
                "action_label": "后手直拳",
                "similarity_score": None,
                "similarity_unavailable": True,
                "similarity_unavailable_reason": "未检出有效姿态帧",
                "checks": [{"check_id": "c2", "label": "检查2", "machine_status": "pass"}],
            },
        ],
        scoring_mode="hybrid",
        similarity_weight=0.4,
        rule_weight=0.6,
    )
    m_pp = build_exam_report_model(es_pass_part)
    assert es_pass_part["combined_percent"] == 98
    assert "部分动作模板相似度不可用（暂定得分 98 分）" in m_pp.headline.title
    assert "仅后手直拳暂按规则计分" in m_pp.headline.subtitle
    assert "前手直拳的模板成绩" in m_pp.headline.subtitle
    assert "当前综合分为规则暂定分" not in m_pp.headline.subtitle
