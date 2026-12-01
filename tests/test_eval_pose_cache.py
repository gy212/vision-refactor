# -*- coding: utf-8 -*-
"""评分流程接入 ``pose_cache``（issue #11，设计文档 §6.3）：统计底层 ``infer()`` 次数。

双模板比对的"特征 + 规则/误差原始序列"、考试池的"模板比对 + 踢腿几何"在顺序跟踪下各只推理一次；
分段提取（``workers > 1``）的特征不被规则复用，规则仍独立顺序提取。分数与不走缓存的旧行为一致。
"""

from __future__ import annotations

import sys
from pathlib import Path
from threading import Event

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.evaluation import (  # noqa: E402
    ActionTemplateBinding,
    ExamScoringConfig,
    compare_dual_streams,
    compare_dual_templates,
    score_exam,
    sides_for_stance,
)
from core.evaluation.scoring import exam_pool  # noqa: E402
from core.pose import extract as extract_mod  # noqa: E402
from core.pose import extract_pose_raw_series, normalize_pose_xy_v3_batch, pose_cache  # noqa: E402
from core.pose.landmarks import NOSE  # noqa: E402
from core.services.analyze import match_video  # noqa: E402
from tests import golden_harness as H  # noqa: E402

FIX_DIR = Path(__file__).resolve().parent / "fixtures" / "pose33_v3"
FRONT_TPL = FIX_DIR / "front_template.npz"
SIDE_TPL = FIX_DIR / "side_template.npz"
FRONT_SRC = "golden://cache_front_src.mp4"
SIDE_SRC = "golden://cache_side_src.mp4"
STUDENT = "golden://cache_student.mp4"
FPS = 30.0


def _raw(name: str) -> np.ndarray:
    return np.asarray(np.load(FIX_DIR / name, allow_pickle=True)["landmarks"], dtype=np.float32)


@pytest.fixture()
def infer_calls():
    """golden 回放 + 统计假引擎的 ``infer()`` 调用（底层推理次数，不是提取函数的调用次数）。"""
    H.clear_registry()
    H.register_video(FRONT_SRC, _raw("front_src_raw.npz"), fps=FPS)
    H.register_video(SIDE_SRC, _raw("side_src_raw.npz"), fps=FPS)
    H.register_video(STUDENT, _raw("student_raw.npz"), fps=FPS)
    calls: list[int] = [0]
    with H.replay_context(), pytest.MonkeyPatch.context() as mp:
        fake_create = extract_mod.create_engine

        def counted(spec, **kw):
            pipe = fake_create(spec, **kw)
            infer = pipe.infer

            def counted_infer(frame, **kwargs):
                calls[0] += 1
                return infer(frame, **kwargs)

            pipe.infer = counted_infer
            return pipe

        mp.setattr(extract_mod, "create_engine", counted)
        yield calls
    H.clear_registry()


def _dual_fields(r) -> tuple:
    return (
        r.front_score,
        r.side_score,
        r.combined_score,
        r.combined_percent,
        r.front_segment,
        r.side_segment,
        r.front_rule_checks,
        r.side_rule_checks,
        r.front_joint_errors,
        r.side_joint_errors,
    )


def test_dual_templates_infers_once_with_rules_and_error_analysis(infer_calls):
    result = compare_dual_templates(
        FRONT_TPL, SIDE_TPL, STUDENT, enable_rules=True, enable_error_analysis=True
    )
    assert infer_calls[0] == 180  # 180 帧 fixture：特征与规则/误差原始序列共用一次推理
    assert result.front_rule_checks is not None and result.front_joint_errors is not None


def test_dual_templates_scores_match_per_consumer_extraction(infer_calls):
    cached = compare_dual_templates(
        FRONT_TPL, SIDE_TPL, STUDENT, enable_rules=True, enable_error_analysis=True
    )
    infer_calls[0] = 0
    fresh = compare_dual_templates.__wrapped__(
        FRONT_TPL,
        SIDE_TPL,
        STUDENT,  # 去掉作用域：旧行为参照
        enable_rules=True,
        enable_error_analysis=True,
    )
    assert infer_calls[0] == 360  # 不走缓存时特征、原始序列各推理一次
    assert _dual_fields(cached) == _dual_fields(fresh)


def test_dual_streams_infers_each_video_once(infer_calls):
    result = compare_dual_streams(
        FRONT_TPL, SIDE_TPL, FRONT_SRC, SIDE_SRC, enable_rules=True, enable_error_analysis=True
    )
    assert infer_calls[0] == 90 + 90
    assert result.front_rule_checks is not None and result.side_joint_errors is not None


def test_segmented_features_do_not_feed_sequential_rules(infer_calls, tmp_path):
    """``workers > 1`` 的特征是分段跟踪，规则要顺序跟踪：缓存不命中，规则独立提取。"""
    front = _template(
        tmp_path / "front.npz", FRONT_TPL, running_mode="image"
    )  # VIDEO 模板会强制单线程
    side = _template(tmp_path / "side.npz", SIDE_TPL, running_mode="image")
    compare_dual_templates(front, side, STUDENT, workers=3)
    segmented_only = infer_calls[0]
    assert segmented_only > 180  # 分段含每段 15 帧预热
    infer_calls[0] = 0
    compare_dual_templates(front, side, STUDENT, workers=3, enable_rules=True)
    assert infer_calls[0] == segmented_only + 180  # 规则另做一次完整顺序推理


def test_scope_is_reentrant_and_ends_with_outer_scope(infer_calls):
    with pose_cache():
        compare_dual_templates(FRONT_TPL, SIDE_TPL, STUDENT, enable_rules=True)
        extract_pose_raw_series(STUDENT, pose_variant="full")  # 外层作用域仍持有内层的结果
    assert infer_calls[0] == 180
    extract_pose_raw_series(STUDENT, pose_variant="full")  # 作用域外不缓存
    assert infer_calls[0] == 360


def _template(out: Path, src: Path, **meta_overrides) -> Path:
    data = np.load(src, allow_pickle=True)
    meta = {**data["meta"].item(), **meta_overrides}
    np.savez_compressed(out, features=data["features"], meta=np.array(meta, dtype=object))
    return out


def _kick_pool(tmp_path: Path) -> list[Path]:
    """把 fixture 模板改写成考试池契约（heavy + pose33_v3），名字取规则目录动作与非目录动作各一。"""
    return [
        _template(tmp_path / f"{name}.npz", src, pose_variant="heavy")
        for name, src in (("前低鞭腿", FRONT_TPL), ("直拳", SIDE_TPL))
    ]


def test_exam_pool_with_kick_infers_each_video_once(infer_calls, tmp_path):
    pool = _kick_pool(tmp_path)
    raw_videos: list[str] = []

    def raw_series(video, **kw):
        raw_videos.append(str(video))
        return extract_pose_raw_series(video, **kw)

    exam_pool.score_exam_pools(
        pool,
        pool,
        Path(FRONT_SRC),
        Path(SIDE_SRC),
        compare=match_video,
        raw_series=raw_series,
        stop_evt=Event(),
    )
    assert len(raw_videos) == 2  # 两路都走了踢腿几何的原始序列
    assert infer_calls[0] == 90 + 90  # 模板比对与踢腿几何共用每路视频的一次推理


def test_exam_pool_scores_match_per_consumer_extraction(infer_calls, tmp_path, monkeypatch):
    pool = _kick_pool(tmp_path)

    def run():
        return exam_pool.score_exam_pools(
            pool,
            [],
            Path(FRONT_SRC),
            Path(SIDE_SRC),
            compare=match_video,
            raw_series=extract_pose_raw_series,
            stop_evt=Event(),
        )

    cached = run()
    assert infer_calls[0] == 90
    infer_calls[0] = 0
    monkeypatch.setattr(
        exam_pool, "score_pool", exam_pool.score_pool.__wrapped__
    )  # 去掉作用域：旧行为参照
    fresh = run()
    assert infer_calls[0] == 180  # 不走缓存时比对与踢腿几何各推理一次
    assert cached == fresh


def test_score_exam_template_only_single_side_has_zero_redundant_infer(infer_calls, tmp_path):
    """[P1-11] template_only 仅绑单侧模板时绝不预热或推理未用侧视频。"""
    f_tpl = _template(tmp_path / "front_only.npz", FRONT_TPL, pose_variant="heavy")
    s_tpl = _template(tmp_path / "side_only.npz", SIDE_TPL, pose_variant="heavy")

    front_only_cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={
            "front_straight": ActionTemplateBinding(
                "front_straight", front_template=str(f_tpl), side_template=None
            )
        },
    )
    res_f = score_exam(Path(FRONT_SRC), Path(SIDE_SRC), front_only_cfg, stop_evt=Event())
    assert infer_calls[0] == 90
    assert res_f.front_score is not None and res_f.side_score is None

    infer_calls[0] = 0
    side_only_cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={
            "front_straight": ActionTemplateBinding(
                "front_straight", front_template=None, side_template=str(s_tpl)
            )
        },
    )
    res_s = score_exam(Path(FRONT_SRC), Path(SIDE_SRC), side_only_cfg, stop_evt=Event())
    assert infer_calls[0] == 90
    assert res_s.front_score is None and res_s.side_score is not None

    infer_calls[0] = 0
    both_cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={
            "front_straight": ActionTemplateBinding(
                "front_straight", front_template=str(f_tpl), side_template=str(s_tpl)
            )
        },
    )
    score_exam(Path(FRONT_SRC), Path(SIDE_SRC), both_cfg, stop_evt=Event())
    assert infer_calls[0] == 180


def _collided_12s_punch_clip() -> np.ndarray:
    fps, n = 30.0, 360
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
    for t0 in (1.5, 7.5, 9.5):
        for wrist, elbow, ps, pe in ((f_wr, f_el, t0, t0 + 0.3), (r_wr, r_el, t0 + 0.4, t0 + 0.7)):
            inside = (times >= ps) & (times <= pe)
            reach = 0.22 * (1.0 - np.abs(2.0 * (times[inside] - ps) / (pe - ps) - 1.0))
            lm[inside, wrist, 0] += reach
            lm[inside, elbow, 0] += 0.5 * reach
    return lm


def test_score_exam_multi_action_template_only_collided_zero_redundant_infer(infer_calls, tmp_path):
    """[R2 P1-1] 多动作 template_only 碰撞隔离（纯非逐次与混合逐次）在正/侧均须零冗余推理。"""
    twelve_side = _collided_12s_punch_clip()
    feats, _ = normalize_pose_xy_v3_batch(twelve_side[40:75])
    tpl = tmp_path / "punch_heavy.npz"
    np.savez_compressed(
        tpl,
        features=feats,
        meta=np.array(
            {"pose_variant": "heavy", "feature_layout": "pose33_v3", "normalizer_version": "v3"},
            dtype=object,
        ),
    )
    twelve_side[40:75, 15, 0] += 0.03
    twelve_front = twelve_side.copy()
    H.register_video("golden://r2_p11_f.mp4", twelve_front, fps=FPS)
    H.register_video("golden://r2_p11_s.mp4", twelve_side, fps=FPS)

    for actions in (
        ("front_straight", "straight_combo"),
        ("straight_combo", "step_straight_combo"),
    ):
        infer_calls[0] = 0
        cfg = ExamScoringConfig(
            actions=actions,
            scoring_mode="template_only",
            templates={
                actions[0]: ActionTemplateBinding(actions[0], str(tpl), str(tpl)),
                actions[1]: ActionTemplateBinding(actions[1], str(tpl), str(tpl)),
            },
        )
        res = score_exam(
            Path("golden://r2_p11_f.mp4"), Path("golden://r2_p11_s.mp4"), cfg, stop_evt=Event()
        )
        assert infer_calls[0] == 360 + 360
        assert res.exam_scoring is not None
        first_act, second_act = res.exam_scoring["actions"]
        assert first_act["front_segment"][1] < 180 and first_act["side_segment"][1] < 180
        assert second_act["front_segment"][0] >= 180 and second_act["side_segment"][0] >= 180
        if actions[1] == "step_straight_combo":
            assert len(second_act["repetitions"]) == 2
            assert all(rep["start"] >= 180 for rep in second_act["repetitions"])
