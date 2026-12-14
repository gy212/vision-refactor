"""双摄同源时钟容差配对、肩宽投影测量与跨入口证据互查的契约回归测试。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from core.evaluation import (
    ACTIONS,
    FeedbackConfig,
    compare_dual_streams,
    evaluate_series,
    judge_view,
    judge_views,
    rule_profile,
    rule_series,
)
from core.evaluation.paired_torso import paired_torso_measurements
from core.evaluation.phase_alignment import (
    TIME_BOUNDARY_TOLERANCE_SECONDS,
    match_synchronized_timestamps,
)
from core.evaluation.rules.evidence import build_rule_evidence
from core.evaluation.rules.spec import RuleEvidence, RuleOutcome
from core.evaluation.scoring.exam_deductions import (
    fuse_exam_view_checks,
    recalculate_exam_scores,
)
from core.pose.landmarks import L_HEEL, L_SHOULDER, R_HEEL, R_SHOULDER
from tests import golden_harness as H
from tests.test_hook_and_step_rules import _make_step_hook_views
from tests.test_step_straight_combo import _series

FIXTURES = Path(__file__).parent / "fixtures" / "pose33_v3"


def _static_stand(shoulder_w: float, n_frames: int = 90) -> np.ndarray:
    """构造固定实战式合成序列（90 帧全点可见），肩宽由参数控制。"""
    lm = np.full((n_frames, 33, 4), 0.50, dtype=np.float32)
    lm[:, :, 3] = 1.0
    lm[:, 0, :2] = (0.54, 0.17)
    for j, sign in ((0, 1), (1, -1)):
        x = 0.5 + shoulder_w * sign / 2.0
        lm[:, 11 + j, :2] = (x, 0.30)
        lm[:, 13 + j, :2] = (x + 0.04 * sign, 0.44)
        lm[:, 15 + j, :2] = (x + 0.08, 0.26)
        lm[:, 23 + j, :2] = (0.5 + 0.05 * sign, 0.59)
        lm[:, 25 + j, :2] = (0.53 + 0.08 * sign, 0.75)
        for k in (27, 29, 31):
            lm[:, k + j, :2] = (0.50 + 0.14 * sign + 0.02 * (k - 29), 0.94)
    return lm


def _clock_stance_views(
    side_fps: float = 30.0,
    *,
    offset: float = 0.0,
    side_shoulder_w: float = 0.05,
    n_frames: int = 90,
) -> dict[str, dict]:
    views = {
        name: rule_series(_static_stand(width, n_frames), range(n_frames), rate, 1.0)
        for name, width, rate in (("front", 0.22, 30.0), ("side", side_shoulder_w, side_fps))
    }
    views["side"]["times"] = [t + offset for t in views["side"]["times"]]
    return views


def _drop_frame_indices(series: dict, dropped: set[int]) -> dict:
    keep = [i for i in range(len(series["times"])) if i not in dropped]
    return {
        "landmarks": series["landmarks"][keep].copy(),
        "valid_mask": series["valid_mask"][keep].copy(),
        "frames": [series["frames"][i] for i in keep],
        "times": [series["times"][i] for i in keep],
    }


def _assert_references_match_paired_source(
    details,
    views: dict[str, dict],
    *,
    primary_view: str,
    ref_view: str,
) -> None:
    """断言每条 reference 证据都对应 match_synchronized_timestamps 给出的同一源帧索引。"""
    fi, si = match_synchronized_timestamps(views[primary_view]["times"], views[ref_view]["times"])
    expected_ref_frame = {
        int(views[primary_view]["frames"][int(p)]): (
            int(views[ref_view]["frames"][int(r)]),
            float(views[ref_view]["times"][int(r)]),
        )
        for p, r in zip(fi, si)
    }
    primaries = {d["ref"]: d for d in details if d["view"] == primary_view}
    references = [d for d in details if d["view"] == ref_view and d["purpose"] == "reference"]
    assert primaries and references
    for ref in references:
        primary = primaries[ref["referenceFor"]]
        exp_frame, exp_time = expected_ref_frame[int(primary["frame"])]
        assert int(ref["frame"]) == exp_frame
        assert ref["timeSeconds"] == pytest.approx(exp_time, abs=0.0)
        assert (
            abs(float(ref["timeSeconds"]) - float(primary["timeSeconds"]))
            <= TIME_BOUNDARY_TOLERANCE_SECONDS
        )


def test_match_synchronized_timestamps_equivalence_classes() -> None:
    base = np.arange(90, dtype=float) / 30.0
    expected = np.arange(90, dtype=int)

    for variant in (
        base.copy(),
        np.arange(90, dtype=float) / float(np.nextafter(30.0, 31.0)),
        np.arange(90, dtype=float) / float(np.nextafter(30.0, 29.0)),
        base + 1e-9,
        base - 1e-9,
        base + 5e-7,
        base - 5e-7,
        base + np.where(np.arange(90) % 2 == 0, 5e-7, -5e-7),
    ):
        li, ri = match_synchronized_timestamps(base, variant)
        np.testing.assert_array_equal(li, expected)
        np.testing.assert_array_equal(ri, expected)
        # 对称性：交换左右输入得到完全镜像的索引序列。
        ri_sym, li_sym = match_synchronized_timestamps(variant, base)
        np.testing.assert_array_equal(li_sym, li)
        np.testing.assert_array_equal(ri_sym, ri)

    # 超出 1 微秒容差（2e-6 / 1ms / 50ms / 50s / 100s）一律拒绝，不得强配。
    for bad_offset in (2e-6, -2e-6, 1e-5, 1e-3, 0.05, 50.0, 100.0):
        li, ri = match_synchronized_timestamps(base, base + bad_offset)
        assert li.size == 0 and ri.size == 0

    # 同源不同采样率（30 fps vs 60 fps 末位偏移）：仅对齐共同时刻 k <-> 2k。
    high_rate = np.arange(180, dtype=float) / float(np.nextafter(60.0, 61.0))
    li, ri = match_synchronized_timestamps(base, high_rate)
    np.testing.assert_array_equal(li, expected)
    np.testing.assert_array_equal(ri, expected * 2)


def test_match_synchronized_timestamps_rejects_ambiguity_and_preserves_indices() -> None:
    # 1) 单侧精确重复或容差内多候选：拒绝歧义时刻，保留其余唯一对应。
    li, ri = match_synchronized_timestamps([0.0, 0.0, 0.1], [0.0, 0.1])
    np.testing.assert_array_equal(li, [2])
    np.testing.assert_array_equal(ri, [1])

    li, ri = match_synchronized_timestamps([0.0, 0.1], [0.0, 0.0, 0.1])
    np.testing.assert_array_equal(li, [1])
    np.testing.assert_array_equal(ri, [2])

    li, ri = match_synchronized_timestamps([0.0, 0.0], [0.0, 0.0])
    assert li.size == 0 and ri.size == 0

    # 非对称近邻多候选（1e-7 与 5e-7 均落入 1e-6 内）：禁止贪心选更近项。
    li, ri = match_synchronized_timestamps([1.0, 2.0], [1.0 + 1e-7, 1.0 + 5e-7, 2.0])
    np.testing.assert_array_equal(li, [1])
    np.testing.assert_array_equal(ri, [2])

    li, ri = match_synchronized_timestamps([1.0 + 1e-7, 1.0 + 5e-7, 2.0], [1.0, 2.0])
    np.testing.assert_array_equal(li, [2])
    np.testing.assert_array_equal(ri, [1])

    # 2 对 2 交叠落在同一容差窗内：全部拒绝。
    li, ri = match_synchronized_timestamps([1.0, 1.0 + 4e-7], [1.0 + 1e-7, 1.0 + 5e-7])
    assert li.size == 0 and ri.size == 0

    # 2) 无序与非有限值（NaN / ±inf）：忽略非有限值并严格保留原始索引。
    li, ri = match_synchronized_timestamps(
        [np.nan, 0.2, np.inf, 0.0, -np.inf, 0.1],
        [0.1 + 1e-9, np.nan, 0.2 - 1e-9, 0.0],
    )
    np.testing.assert_array_equal(li, [3, 5, 1])
    np.testing.assert_array_equal(ri, [3, 0, 2])

    # 3) 空序列、全 NaN、大时间基准与极值防溢出。
    for a, b in (([], []), ([0.0], []), ([], [0.0]), ([np.nan], [0.0])):
        li, ri = match_synchronized_timestamps(a, b)
        assert li.size == 0 and ri.size == 0 and li.dtype == int and ri.dtype == int

    epoch = 1_700_000_000.0 + np.arange(10, dtype=float) / 30.0
    li, ri = match_synchronized_timestamps(epoch, epoch + 1e-7)
    np.testing.assert_array_equal(li, np.arange(10))
    np.testing.assert_array_equal(ri, np.arange(10))

    li, ri = match_synchronized_timestamps([-1e308, 1e308], [1e308, -1e308])
    np.testing.assert_array_equal(li, [0, 1])
    np.testing.assert_array_equal(ri, [1, 0])

    # 4) 非法容差与高维输入快速失败。
    for bad_tol in (-1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            match_synchronized_timestamps([0.0], [0.0], tolerance=bad_tol)
    with pytest.raises(ValueError):
        match_synchronized_timestamps([[0.0]], [0.0])


def test_paired_torso_measurements_preserves_indices_visibility_and_missingness() -> None:
    # 1) 末位帧率误差与 0.5 微秒偏移与精确 30 fps 逐帧结果一致。
    exact = paired_torso_measurements(_clock_stance_views(30.0))
    ulp = paired_torso_measurements(_clock_stance_views(float(np.nextafter(30.0, 31.0))))
    half_us = paired_torso_measurements(_clock_stance_views(30.0, offset=5e-7))
    for view in ("front", "side"):
        np.testing.assert_allclose(ulp[view][0], exact[view][0], rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(ulp[view][1], exact[view][1])
        np.testing.assert_allclose(half_us[view][0], exact[view][0], rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(half_us[view][1], exact[view][1])

    # 2) 无序时间序列须回写到各自原始帧下标。
    front_lm = np.stack([_static_stand(w, 1)[0] for w in (0.20, 0.30, 0.40)], axis=0)
    side_lm = _static_stand(0.10, 3)
    front_s = rule_series(front_lm, [0, 1, 2], 30.0, 1.0)
    side_s = rule_series(side_lm, [0, 1, 2], 30.0, 1.0)
    front_s["times"] = [0.2, 0.0, 0.1]
    side_s["times"] = [0.1 + 1e-9, 0.2 - 1e-9, 0.0 + 1e-9]
    unsorted_paired = paired_torso_measurements({"front": front_s, "side": side_s})
    assert unsorted_paired["front"][1].all() and unsorted_paired["side"][1].all()
    # front[0](w=0.20,t=0.2)<->side[1], front[1](w=0.30,t=0.0)<->side[2], front[2](w=0.40,t=0.1)<->side[0]
    assert unsorted_paired["front"][0][0] == pytest.approx(unsorted_paired["side"][0][1])
    assert unsorted_paired["front"][0][1] == pytest.approx(unsorted_paired["side"][0][2])
    assert unsorted_paired["front"][0][2] == pytest.approx(unsorted_paired["side"][0][0])
    assert (
        unsorted_paired["front"][0][0]
        < unsorted_paired["front"][0][1]
        < unsorted_paired["front"][0][2]
    )

    # 3) 侧面缺帧、重复歧义帧、肩点不可见均保留缺失而不伪造。
    views = _clock_stance_views(float(np.nextafter(30.0, 31.0)), n_frames=10)
    views["side"] = _drop_frame_indices(views["side"], {3})
    dropped = paired_torso_measurements(views)
    assert not dropped["front"][1][3]
    assert dropped["front"][1][[0, 1, 2, 4, 5, 6, 7, 8, 9]].all()
    assert dropped["side"][1].all()

    dup_views = _clock_stance_views(30.0, n_frames=10)
    dup_views["side"]["times"][4] = dup_views["side"]["times"][3] + 2e-7
    dup_paired = paired_torso_measurements(dup_views)
    assert not dup_paired["front"][1][3] and not dup_paired["front"][1][4]
    assert dup_paired["front"][1][[0, 1, 2, 5, 6, 7, 8, 9]].all()

    occ_views = _clock_stance_views(float(np.nextafter(30.0, 31.0)), n_frames=10)
    occ_views["side"]["valid_mask"][2, L_SHOULDER] = False
    occ_paired = paired_torso_measurements(occ_views)
    assert not occ_paired["front"][1][2] and not occ_paired["side"][1][2]
    assert occ_paired["front"][1][[0, 1, 3, 4]].all()

    # 4) 单路输入返回空字典，不受双摄逻辑牵连。
    assert paired_torso_measurements({"front": views["front"]}) == {}
    assert paired_torso_measurements({"side": views["side"]}) == {}


def test_stance_clock_tolerance_practice_exam_scores_and_review_flags() -> None:
    cfg = FeedbackConfig()

    def run_case(views: dict[str, dict]):
        practice = evaluate_series("stance", "left", deepcopy(views), cfg)
        judged = judge_views(deepcopy(views), "stance", "left", cfg)
        exam_checks = fuse_exam_view_checks(judged, "stance", "left", cfg)
        summary = recalculate_exam_scores(
            [{"action": "stance", "checks": exam_checks}], scoring_mode="rules_only"
        )
        return practice, exam_checks, summary["combined_percent"]

    # 1) 精确相同 / 末位变化 / 1 纳秒 / 0.5 微秒均恢复 7/7 帧与暂计分 70。
    for side_fps, offset in (
        (30.0, 0.0),
        (float(np.nextafter(30.0, 31.0)), 0.0),
        (30.0, 1e-9),
        (30.0, 5e-7),
    ):
        practice, exam_checks, score = run_case(_clock_stance_views(side_fps, offset=offset))
        assert score == 70
        p_by_id = {c["id"]: c for c in practice["checks"]}
        e_by_id = {c["check_id"]: c for c in exam_checks}
        for scope in ("stance:start", "stance:end"):
            torso_id = f"{scope}::stance_torso"
            width_id = f"{scope}::stance_width"
            assert p_by_id[torso_id]["status"] == "candidate"
            assert p_by_id[torso_id]["measurements"][0]["validFrames"] == 7
            assert p_by_id[torso_id]["measurements"][0]["totalFrames"] == 7
            assert e_by_id[torso_id]["machine_status"] == "violation"
            assert e_by_id[torso_id]["needs_review"] is False
            assert p_by_id[width_id]["status"] == "not_observed"
            assert p_by_id[width_id]["measurements"][0]["validFrames"] == 7
            assert e_by_id[width_id]["machine_status"] == "pass"
            assert e_by_id[width_id]["needs_review"] is False

    # 2) 正常侧身（肩宽比 1.28）保持通过且暂计分 80。
    for side_fps in (30.0, float(np.nextafter(30.0, 31.0))):
        practice, exam_checks, score = run_case(_clock_stance_views(side_fps, side_shoulder_w=0.17))
        assert score == 80
        for scope in ("stance:start", "stance:end"):
            torso_id = f"{scope}::stance_torso"
            assert (
                next(c for c in practice["checks"] if c["id"] == torso_id)["status"]
                == "not_observed"
            )
            e_chk = next(c for c in exam_checks if c["check_id"] == torso_id)
            assert e_chk["machine_status"] == "pass" and e_chk["needs_review"] is False

    # 3) 超容差（2e-6）与真正异步（0.05s / 50s / 100s）不得强配，必须保持 unable + 待复核。
    for bad_offset in (2e-6, 0.05, 50.0, 100.0):
        practice, exam_checks, _ = run_case(_clock_stance_views(30.0, offset=bad_offset))
        for cid in (
            "stance:start::stance_torso",
            "stance:end::stance_torso",
            "stance:start::stance_width",
            "stance:end::stance_width",
        ):
            assert next(c for c in practice["checks"] if c["id"] == cid)["status"] == "unable"
            e_chk = next(c for c in exam_checks if c["check_id"] == cid)
            assert e_chk["machine_status"] == "unable" and e_chk["needs_review"] is True

    # 4) 窗口内重复多候选时间戳及肩点缺失均须退回 unable + 待复核。
    amb_views = _clock_stance_views(30.0)
    # 在稳定窗 42..48 内把侧面 42..48 全部构造为同源容差内的多候选重复时间。
    side_times = list(amb_views["side"]["times"])
    extra_lm = amb_views["side"]["landmarks"][42:49].copy()
    extra_mask = amb_views["side"]["valid_mask"][42:49].copy()
    amb_views["side"] = {
        "landmarks": np.concatenate([amb_views["side"]["landmarks"], extra_lm], axis=0),
        "valid_mask": np.concatenate([amb_views["side"]["valid_mask"], extra_mask], axis=0),
        "frames": amb_views["side"]["frames"] + list(range(90, 97)),
        "times": side_times + [side_times[i] + 2e-7 for i in range(42, 49)],
    }
    amb_p, amb_e, _ = run_case(amb_views)
    for cid in ("stance:start::stance_torso", "stance:start::stance_width"):
        p_chk = next(c for c in amb_p["checks"] if c["id"] == cid)
        e_chk = next(c for c in amb_e if c["check_id"] == cid)
        assert p_chk["status"] == "unable"
        assert e_chk["machine_status"] == "unable" and e_chk["needs_review"] is True
        assert not any(d["purpose"] == "reference" for d in p_chk["evidenceDetails"])

    occ_views = _clock_stance_views(float(np.nextafter(30.0, 31.0)))
    occ_views["side"]["valid_mask"][:, [L_SHOULDER, R_SHOULDER]] = False
    occ_p, occ_e, _ = run_case(occ_views)
    for cid in ("stance:start::stance_torso", "stance:start::stance_width"):
        assert next(c for c in occ_p["checks"] if c["id"] == cid)["status"] == "unable"
        e_chk = next(c for c in occ_e if c["check_id"] == cid)
        assert e_chk["machine_status"] == "unable" and e_chk["needs_review"] is True

    # 5) 单路测量不受牵连：单面 stance_elbow 正常通过，双面项仍 unable。
    single_checks, _ = judge_view(
        _clock_stance_views(30.0)["front"], "front", "stance", "left", cfg
    )
    by_id = {c.check_id: c for c in single_checks}
    assert by_id["stance:start::stance_torso"].state == "unable"
    assert by_id["stance:start:front:stance_height"].state == "pass"


def test_all_catalog_actions_and_step_feet_together_reuse_paired_clock_alignment() -> None:
    cfg = FeedbackConfig()

    def make_catalog_views(side_fps: float, offset: float = 0.0) -> dict[str, dict]:
        base = _series(0)
        front, side = deepcopy(base), deepcopy(base)
        front["landmarks"][:, [L_SHOULDER, R_SHOULDER], 0] = (0.39, 0.61)
        side["landmarks"][:, [L_SHOULDER, R_SHOULDER], 0] = (0.475, 0.525)
        side["times"] = [i / side_fps + offset for i in side["frames"]]
        return {"front": front, "side": side}

    # 12 个目录动作的起止 stance_torso / stance_width 在末位变化与 1 纳秒偏移下均与 30 fps 一致。
    for action in ACTIONS:
        ref = evaluate_series(action, "left", make_catalog_views(30.0), cfg)
        ulp = evaluate_series(
            action, "left", make_catalog_views(float(np.nextafter(30.0, 31.0))), cfg
        )
        ns = evaluate_series(action, "left", make_catalog_views(30.0, offset=1e-9), cfg)
        over = evaluate_series(action, "left", make_catalog_views(30.0, offset=2e-6), cfg)
        for cid in (
            "stance:start::stance_torso",
            "stance:end::stance_torso",
            "stance:start::stance_width",
            "stance:end::stance_width",
        ):
            r_c = next(c for c in ref["checks"] if c["id"] == cid)
            u_c = next(c for c in ulp["checks"] if c["id"] == cid)
            n_c = next(c for c in ns["checks"] if c["id"] == cid)
            o_c = next(c for c in over["checks"] if c["id"] == cid)
            assert r_c["status"] == u_c["status"] == n_c["status"]
            assert r_c["status"] != "unable"
            assert o_c["status"] == "unable"

    # 上步并脚（step_feet_together）在 step_hook_combo 与 step_straight_combo 下复用同一配对关系。
    hook_base = _make_step_hook_views(reps=2)
    # 将步法窗口内的侧面两脚跟并拢，构造明确违规并验证恢复与超容差拒绝。
    hook_base["side"]["landmarks"][:, [L_HEEL, R_HEEL], 0] = (0.51, 0.49)
    hook_ref_p = evaluate_series("step_hook_combo", "left", deepcopy(hook_base), cfg)
    hook_ref_e = fuse_exam_view_checks(
        judge_views(deepcopy(hook_base), "step_hook_combo", "left", cfg),
        "step_hook_combo",
        "left",
        cfg,
    )
    step_id = "step_footwork:motion::step_feet_together"
    assert next(c for c in hook_ref_p["checks"] if c["id"] == step_id)["status"] == "candidate"
    assert next(c for c in hook_ref_e if c["check_id"] == step_id)["machine_status"] == "violation"

    for side_fps, offset, expect_match in (
        (float(np.nextafter(30.0, 31.0)), 0.0, True),
        (30.0, 1e-9, True),
        (30.0, 5e-7, True),
        (30.0, 2e-6, False),
        (30.0, 0.05, False),
    ):
        v = deepcopy(hook_base)
        v["side"]["times"] = [i / side_fps + offset for i in v["side"]["frames"]]
        p = evaluate_series("step_hook_combo", "left", deepcopy(v), cfg)
        e = fuse_exam_view_checks(
            judge_views(deepcopy(v), "step_hook_combo", "left", cfg),
            "step_hook_combo",
            "left",
            cfg,
        )
        p_step = next(c for c in p["checks"] if c["id"] == step_id)
        e_step = next(c for c in e if c["check_id"] == step_id)
        if expect_match:
            assert p_step["status"] == "candidate"
            assert e_step["machine_status"] == "violation" and e_step["needs_review"] is False
            _assert_references_match_paired_source(
                p_step["evidenceDetails"], v, primary_view="side", ref_view="front"
            )
        else:
            assert p_step["status"] == "unable"
            assert e_step["machine_status"] == "unable" and e_step["needs_review"] is True

    # step_straight_combo 同级验证 step_feet_together 与起止站宽/朝向。
    straight_base = {"front": _series(1), "side": _series(1)}
    for series in straight_base.values():
        series["landmarks"][:, [L_SHOULDER, R_SHOULDER], 0] = (0.45, 0.55)
    straight_base["side"]["landmarks"][:, [L_HEEL, R_HEEL], 0] = (0.44, 0.56)
    straight_ulp = deepcopy(straight_base)
    straight_ulp["side"]["times"] = [
        i / float(np.nextafter(30.0, 31.0)) for i in straight_ulp["side"]["frames"]
    ]
    st_ref = judge_views(deepcopy(straight_base), "step_straight_combo", "left", cfg)
    st_ulp = judge_views(deepcopy(straight_ulp), "step_straight_combo", "left", cfg)
    for view, cid in (
        ("front", "stance:start::stance_torso"),
        ("front", "stance:start::stance_width"),
        ("side", step_id),
    ):
        r_chk = next(c for c in st_ref[view][0] if c.check_id == cid)
        u_chk = next(c for c in st_ulp[view][0] if c.check_id == cid)
        assert r_chk.state == u_chk.state and r_chk.state != "unable"
        assert r_chk.valid_frames == u_chk.valid_frames


def test_dual_stream_batch_and_evidence_frames_cross_verify_paired_sources() -> None:
    cfg = FeedbackConfig()
    action = "step_straight_combo"
    front, side = _series(1), _series(1)
    front["landmarks"][:, [L_SHOULDER, R_SHOULDER], 0] = (0.39, 0.61)
    side["landmarks"][:, [L_SHOULDER, R_SHOULDER], 0] = (0.475, 0.525)

    def run_batch(side_fps: float):
        H.clear_registry()
        H.register_video("clock://front.mp4", front["landmarks"], fps=30.0, width=720, height=720)
        H.register_video("clock://side.mp4", side["landmarks"], fps=side_fps, width=720, height=720)
        try:
            with H.replay_context():
                return compare_dual_streams(
                    FIXTURES / "front_template.npz",
                    FIXTURES / "side_template.npz",
                    "clock://front.mp4",
                    "clock://side.mp4",
                    pose_variant="full",
                    enable_rules=True,
                    rule_action=action,
                )
        finally:
            H.clear_registry()

    batch_exact = run_batch(30.0)
    batch_ulp = run_batch(float(np.nextafter(30.0, 31.0)))
    for cid in ("stance:start::stance_torso", "stance:start::stance_width"):
        c_ex = next(c for c in batch_exact.front_rule_checks if c.check_id == cid)
        c_ul = next(c for c in batch_ulp.front_rule_checks if c.check_id == cid)
        assert c_ex.state == c_ul.state and c_ex.state != "unable"
        assert c_ex.valid_frames == c_ul.valid_frames

    # 非零起始帧号 + 窗口外缺帧 + 0.5 微秒偏移：验证练习与考试附图来源帧与配对计算源一一可互查。
    views = {
        "front": deepcopy(front),
        "side": _drop_frame_indices(deepcopy(side), {0, 1}),
    }
    views["side"]["frames"] = [f + 100 for f in views["side"]["frames"]]
    views["side"]["times"] = [t + 5e-7 for t in views["side"]["times"]]
    practice = evaluate_series(action, "left", deepcopy(views), cfg)
    judged = judge_views(deepcopy(views), action, "left", cfg)
    for cid in ("stance:start::stance_torso", "stance:start::stance_width"):
        p_chk = next(c for c in practice["checks"] if c["id"] == cid)
        j_chk = next(c for c in judged["front"][0] if c.check_id == cid)
        assert p_chk["status"] != "unable" and j_chk.state != "unable"
        _assert_references_match_paired_source(
            p_chk["evidenceDetails"], views, primary_view="front", ref_view="side"
        )
        _assert_references_match_paired_source(
            j_chk.evidence_details, views, primary_view="front", ref_view="side"
        )

    # 直接核验 build_rule_evidence：容差内重复候选拒绝造假 reference，唯一无序对应准确指向源帧。
    spec = next(
        s for s in rule_profile(action, "left", cfg).rules if s.code == "stance:start::stance_torso"
    )
    check = {"id": spec.code, "segment": "stance", "phase": "start"}
    f_small = rule_series(_static_stand(0.22, 3), [10, 11, 12], 30.0, 1.0)
    s_unsorted = rule_series(_static_stand(0.05, 3), [200, 201, 202], 30.0, 1.0)
    f_small["times"] = [0.0, 0.1, 0.2]
    s_unsorted["times"] = [0.2 - 3e-7, 0.0 + 3e-7, 0.1 + 3e-7]
    bundle = build_rule_evidence(
        check,
        "front",
        RuleOutcome(
            spec,
            "violation",
            None,
            1.0,
            3,
            3,
            evidence_frames=(1,),
            evidence_instances=(RuleEvidence(1, purpose="violation"),),
        ),
        {"front": f_small, "side": s_unsorted},
        {"front": {"timingSource": "own_view"}, "side": {"timingSource": "own_view"}},
    )
    refs = [d for d in bundle.details if d["purpose"] == "reference"]
    assert len(refs) == 1 and refs[0]["frame"] == 202 and refs[0]["ref"] == "side:202"

    s_amb = deepcopy(s_unsorted)
    s_amb["times"] = [0.1 + 1e-7, 0.0, 0.1 + 5e-7]
    amb_bundle = build_rule_evidence(
        check,
        "front",
        RuleOutcome(
            spec,
            "unable",
            "insufficient_valid_frames",
            0.0,
            0,
            3,
            evidence_frames=(1,),
            evidence_instances=(RuleEvidence(1, purpose="diagnostic"),),
        ),
        {"front": f_small, "side": s_amb},
        {"front": {"timingSource": "own_view"}, "side": {"timingSource": "own_view"}},
    )
    assert not any(d["purpose"] == "reference" for d in amb_bundle.details)
