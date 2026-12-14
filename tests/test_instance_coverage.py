# -*- coding: utf-8 -*-
"""单次轮次测量覆盖、缺测归因、L3/L4 对账及跨入口表述契约测试（Issue #101）。"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from core.evaluation import FeedbackConfig, evaluate_series, rule_profile
from core.evaluation.rule_checks import judge_views, rule_series
from core.evaluation.rules.engine import evaluate_rules
from core.evaluation.rules.instance_coverage import (
    has_unmeasured_instances,
    is_unmeasured_instance,
)
from core.evaluation.rules.spec import RuleContext
from core.evaluation.rules.verdict_summary import summarize_check_verdict
from core.evaluation.scoring.exam_deductions import fuse_exam_view_checks
from core.pose.landmarks import L_ELBOW, L_HIP, L_SHOULDER, L_WRIST, R_ELBOW, R_HIP
from core.reporting import (
    build_exam_report_model,
    build_report_model,
    evidence_caption,
    format_report,
    render_html_report,
    render_model_html,
    render_report_text,
    select_evidence,
)
from tests.test_hook_and_step_rules import stance_pose
from tests.tk_headless_doubles import headless_tk_modules

ACTION = "step_straight_combo"
FRONT_EXT_ID = "front_straight:finish:front:punch_extension"
REAR_EXT_ID = "rear_straight:finish:rear:punch_extension"


def _combo_signal(
    front_modes: tuple[str, ...],
    *,
    rear_modes: tuple[str, ...] | None = None,
    fps: int = 30,
) -> np.ndarray:
    """构造多轮上步前后手直拳合成骨架，独立控制前后手每轮可见性与达标状态。"""
    n_trials = len(front_modes)
    rear_seq = rear_modes if rear_modes is not None else ("ok",) * n_trials
    t = np.arange(int((2 * n_trials + 1) * fps)) / fps
    p = np.zeros((len(t), 33, 4), np.float32)
    p[:, :, :2] = 0.5
    p[:, :, 3] = 1.0
    p[:, 0, :2] = (0.58, 0.21)
    p[:, [11, 12], :2] = (0.48, 0.32)
    p[:, [13, 14], :2] = (0.53, 0.45)
    p[:, [15, 16], :2] = (0.58, 0.32)
    p[:, [23, 24], :2] = (0.48, 0.62)
    p[:, [25, 26], :2] = (0.54, 0.75)
    p[:, [27, 28], :2] = (0.47, 0.90)
    for i in range(n_trials):
        for wrist, elbow, peak, mode in (
            (15, 13, 1.5 + 2 * i, front_modes[i]),
            (16, 14, 2.0 + 2 * i, rear_seq[i]),
        ):
            d = np.clip(1.0 - np.abs(t - peak) / 0.2, 0.0, 1.0)
            p[:, wrist, 0] += 0.21 * d
            p[:, elbow, 0] += 0.105 * d
            pick = np.abs(t - peak) < 0.12
            p[pick, elbow, 1] = 0.32 if mode == "ok" else 0.42
            if mode == "lost":
                p[pick, elbow, 3] = 0.0
            elif mode == "one":
                p[pick & (np.abs(t - peak) > 0.01), elbow, 3] = 0.0
    return p


def _unmeasured_inst(
    rep: int,
    reason: str,
    *,
    start: float | None = None,
    end: float | None = None,
) -> dict:
    item: dict = {
        "repetition": rep,
        "passed": None,
        "measured": False,
        "values": [],
        "reason": reason,
    }
    if start is not None and end is not None:
        item["startTime"] = start
        item["endTime"] = end
    return item


def _passed_inst(
    rep: int,
    name: str,
    unit: str,
    value: float,
    *,
    start: float | None = None,
    end: float | None = None,
) -> dict:
    item: dict = {
        "repetition": rep,
        "passed": True,
        "measured": True,
        "values": [{"name": name, "unit": unit, "value": value, "exceeded": False}],
    }
    if start is not None and end is not None:
        item["startTime"] = start
        item["endTime"] = end
    return item


def _outcome_reason(out, view: str = "side") -> str:
    return summarize_check_verdict(
        status=out.state,
        measurements=[
            {
                "view": view,
                "violationRatio": out.violation_ratio,
                "values": out.measurements,
                "instances": out.instances,
                "verdictMode": out.verdict_mode,
            }
        ],
    )


def _eval_combo(front_modes: tuple[str, ...], *, rear_modes: tuple[str, ...] | None = None):
    cfg = FeedbackConfig()
    lm = _combo_signal(front_modes, rear_modes=rear_modes)
    views = {"side": rule_series(lm, range(len(lm)), 30.0, 1.0)}
    practice = evaluate_series(ACTION, "left", deepcopy(views), cfg)
    judged = judge_views(deepcopy(views), ACTION, "left", cfg)
    exam_items = fuse_exam_view_checks(judged, ACTION, "left", cfg)
    exam_scoring = {
        "scoring_mode": "rules_only",
        "stance": "left",
        "combined_percent": 100,
        "actions": [
            {
                "action": ACTION,
                "action_label": "上步前后手直拳组合",
                "stance": "left",
                "rule_score": 1.0,
                "final_score": 1.0,
                "shared_action_record": judged["side"][1]["sharedActionRecord"],
                "checks": exam_items,
            }
        ],
    }
    return practice, exam_items, exam_scoring


@pytest.mark.parametrize(
    ("modes", "missing_rep", "measured_reps", "measured_text"),
    [
        (("lost", "ok", "ok"), 1, (2, 3), "第 2、3 次实测均达标"),
        (("ok", "lost", "ok"), 2, (1, 3), "第 1、3 次实测均达标"),
        (("ok", "ok", "lost"), 3, (1, 2), "第 1、2 次实测均达标"),
    ],
)
def test_single_missing_rep_at_any_position_preserved_across_all_surfaces(
    monkeypatch, modes, missing_rep, measured_reps, measured_text
):
    """第 1 次、第 2 次、末次分别全缺时，练考结果、选图、HTML、纯文本与 Tk 均准确区分缺测与实测。"""
    practice, exam_items, exam_scoring = _eval_combo(modes)
    p_raw = next(c for c in practice["checks"] if c["id"] == FRONT_EXT_ID)
    e_raw = next(c for c in exam_items if c["check_id"] == FRONT_EXT_ID)

    # 兼容边界：状态、复核标记、有效帧数与违规比例均不漂移
    assert p_raw["status"] == "not_observed"
    assert e_raw["machine_status"] == "pass"
    assert e_raw["needs_review"] is False
    assert p_raw["measurements"][0]["validFrames"] == 10
    assert p_raw["measurements"][0]["totalFrames"] == 15

    # 共享 phaseInstances 对应轮次与实例记录完全对齐
    slots = {
        s["repetition"]: s
        for s in practice["sharedActionRecord"]["phaseInstances"]
        if s["segment"] == "front_straight" and s["phase"] == "finish"
    }
    assert set(slots) == {1, 2, 3}
    insts = p_raw["measurements"][0]["instances"]
    assert [it["repetition"] for it in insts] == [1, 2, 3]
    by_rep = {it["repetition"]: it for it in insts}

    miss_inst = by_rep[missing_rep]
    assert is_unmeasured_instance(miss_inst)
    assert miss_inst["passed"] is None
    assert miss_inst["measured"] is False
    assert miss_inst["values"] == []
    assert miss_inst["validFrames"] == 0 and miss_inst["totalFrames"] == 5
    assert miss_inst["missingLandmarks"] == ["左肘"]
    assert "左肘 0/5 帧可见" in miss_inst["reason"]
    assert miss_inst["startTime"] == pytest.approx(slots[missing_rep]["start"], abs=1e-4)
    assert miss_inst["endTime"] == pytest.approx(slots[missing_rep]["end"], abs=1e-4)

    for ok_rep in measured_reps:
        ok_inst = by_rep[ok_rep]
        assert ok_inst["passed"] is True and ok_inst["measured"] is True
        assert ok_inst["values"][0]["value"] == pytest.approx(180.0, abs=0.5)
        assert ok_inst["startTime"] == pytest.approx(slots[ok_rep]["start"], abs=1e-4)
        assert ok_inst["endTime"] == pytest.approx(slots[ok_rep]["end"], abs=1e-4)

    # 判定值标签与总结文案不得再误写「各次均达标」或「各次最高至少」
    val = p_raw["measurements"][0]["values"][0]
    assert val["verdictLabel"] == "实测最高至少"
    assert "各次均达标" not in p_raw["reason"]
    assert "各次最高至少" not in p_raw["reason"]
    assert p_raw["reason"] == e_raw["reason"]
    assert (
        f"共 3 次，第 {missing_rep} 次左肘 0/5 帧可见（未测到），{measured_text}" in p_raw["reason"]
    )
    assert "180.0°" in p_raw["reason"] and "要求 ≥ 168°" in p_raw["reason"]

    # L4 练考模型与公共选图：缺测次保留诊断画面且时间戳落在本轮窗内，绝不借用别次画面
    p_record = {"id": "a" * 32, "action": ACTION, "stance": "left", "result": practice}
    p_model = build_report_model(p_record)
    e_model = build_exam_report_model(exam_scoring)
    p_chk = next(c for c in p_model.all_checks if c.id == FRONT_EXT_ID)
    e_chk = next(c for c in e_model.all_checks if c.id == FRONT_EXT_ID)
    assert p_chk.reason == e_chk.reason == p_raw["reason"]
    assert has_unmeasured_instances(p_chk.measurements)
    assert any(
        f"第 {missing_rep} 次" in line and "左肘 0/5 帧可见" in line
        for line in p_chk.essential_lines
    )
    assert any(
        f"第 {missing_rep} 次" in line and "（未测到）" in line for line in p_chk.detail_lines
    )

    for model, chk in ((p_model, p_chk), (e_model, e_chk)):
        picks = select_evidence(chk, model.evidence_catalog)
        assert {p.repetition for p in picks} == {1, 2, 3}
        miss_picks = [p for p in picks if p.repetition == missing_rep]
        ok_picks = [p for p in picks if p.repetition in measured_reps]
        assert miss_picks and all(p.purpose == "diagnostic" for p in miss_picks)
        assert ok_picks and all(p.purpose == "observation" for p in ok_picks)
        for mp in miss_picks:
            ev = model.evidence_catalog[mp.ref]
            assert (
                slots[missing_rep]["start"] - 1e-4
                <= ev["timeSeconds"]
                <= slots[missing_rep]["end"] + 1e-4
            )
            assert "未能判定的取帧" in evidence_caption(mp, ev)

    # 纯文本与 HTML 导出（练考双端一致呈现缺测说明、诊断图注与逐次明细）
    p_txt = format_report(p_record)
    e_txt = render_report_text(e_model)
    p_html = render_html_report(p_record)
    e_html = render_model_html(e_model)
    for output in (p_txt, e_txt, p_html, e_html):
        assert f"第 {missing_rep} 次左肘 0/5 帧可见（未测到）" in output
        assert measured_text in output
        assert "未测到轮次" in output
    assert "未能判定的取帧" in p_html and "未能判定的取帧" in e_html

    # Tk 视图展示模型与首图配对：预览图与「截图帧」数值一致，依据与必要测量完整露出缺测信息
    with headless_tk_modules(monkeypatch, "apps.tk.views.practice_result.evidence_view") as (
        (ev_mod,),
        _,
    ):
        disp = ev_mod.build_evidence_display_content(p_chk)
        assert f"第 {missing_rep} 次左肘 0/5 帧可见（未测到）" in disp.reason_text
        assert "未测到轮次：" in disp.essential_text
        assert "（未测到）" in disp.detail_text
        picked_tk, counts_tk = ev_mod.pair_view_selections(
            select_evidence(p_chk, p_model.evidence_catalog), p_model.evidence_catalog
        )
        assert picked_tk["side"].purpose == "observation"
        assert picked_tk["side"].repetition in measured_reps
        assert counts_tk["side"] >= 3


def test_all_visible_all_invisible_and_local_violation_boundaries(monkeypatch):
    """验证全可见保留原「各次均达标」、全不可见保持 unable 诊断，以及局部未达标与缺测的边界区分。"""
    # 1) 全可见：保留原「各次均达标」与原标签，HTML 通过行保持紧凑不展开
    ok_practice, ok_exam, ok_scoring = _eval_combo(("ok", "ok", "ok"))
    ok_p = next(c for c in ok_practice["checks"] if c["id"] == FRONT_EXT_ID)
    ok_e = next(c for c in ok_exam if c["check_id"] == FRONT_EXT_ID)
    assert ok_p["status"] == "not_observed" and ok_e["machine_status"] == "pass"
    assert ok_p["reason"] == "各次均达标（出拳手肘夹角各次最高至少 180.0°）（要求 ≥ 168°）"
    assert ok_e["reason"] == ok_p["reason"]
    assert not has_unmeasured_instances(ok_p["measurements"])
    ok_p_only = {**ok_practice, "checks": [ok_p]}
    ok_html = render_html_report(
        {"id": "b" * 32, "action": ACTION, "stance": "left", "result": ok_p_only}
    )
    assert "未测到轮次" not in ok_html
    ok_exam_only = {
        **ok_scoring,
        "actions": [{**ok_scoring["actions"][0], "checks": [ok_e]}],
    }
    assert "未测到轮次" not in render_model_html(build_exam_report_model(ok_exam_only))

    # 2) 全不可见（单轮与三轮）：保持 unable + needs_review + 全轮诊断图 + 逐次缺测归因与时段
    for lost_modes, expected_reps, frac in (
        (("lost",), {1}, "0/5帧"),
        (("lost", "lost", "lost"), {1, 2, 3}, "0/15帧"),
    ):
        lost_practice, lost_exam, lost_scoring = _eval_combo(lost_modes)
        lp = next(c for c in lost_practice["checks"] if c["id"] == FRONT_EXT_ID)
        le = next(c for c in lost_exam if c["check_id"] == FRONT_EXT_ID)
        assert lp["status"] == "unable" and le["machine_status"] == "unable"
        assert le["effective_status"] == "unable" and le["needs_review"] is True
        assert le["applied_deduction"] == 0.0
        for check_insts in (lp["measurements"][0]["instances"], le["measurements"][0]["instances"]):
            assert [it["repetition"] for it in check_insts] == sorted(expected_reps)
            for it in check_insts:
                assert is_unmeasured_instance(it) and it["passed"] is None
                assert it["validFrames"] == 0 and it["totalFrames"] == 5
                assert it["values"] == [] and it["reason"] == "左肘 0/5 帧可见"
                assert it["missingLandmarks"] == ["左肘"]
                assert it["startTime"] < it["endTime"]
        assert f"左肘{frac}" in lp["reason"] and "各次均达标" not in lp["reason"]
        lm_model = build_report_model(
            {"id": "c" * 32, "action": ACTION, "stance": "left", "result": lost_practice}
        )
        l_chk = next(c for c in lm_model.all_checks if c.id == FRONT_EXT_ID)
        l_picks = select_evidence(l_chk, lm_model.evidence_catalog)
        assert {p.repetition for p in l_picks} == expected_reps
        assert all(p.purpose == "diagnostic" for p in l_picks)
        assert any("未测到轮次：" in line for line in l_chk.essential_lines)
        e_lost_chk = next(
            c for c in build_exam_report_model(lost_scoring).all_checks if c.id == FRONT_EXT_ID
        )
        assert len(e_lost_chk.measurements[0]["instances"]) == len(expected_reps)

    # 2b) 整体 unable 下交换缺测次序 ('lost','ok') vs ('ok','lost')：练考均保留逐次归属、数值与时段且不补判通过
    for swap_modes, miss_rep, ok_rep in ((("lost", "ok"), 1, 2), (("ok", "lost"), 2, 1)):
        sp, se, s_scoring = _eval_combo(swap_modes)
        pc = next(c for c in sp["checks"] if c["id"] == FRONT_EXT_ID)
        ec = next(c for c in se if c["check_id"] == FRONT_EXT_ID)
        assert pc["status"] == "unable" and ec["machine_status"] == "unable"
        assert ec["effective_status"] == "unable" and ec["needs_review"] is True
        assert ec["applied_deduction"] == 0.0 and s_scoring["combined_percent"] == 100
        assert "有效帧不足（5/10帧）" in pc["reason"] and "左肘5/10帧" in pc["reason"]
        assert "各次均达标" not in pc["reason"]
        for meas in (pc["measurements"][0], ec["measurements"][0]):
            top_v = meas["values"][0]
            assert top_v["verdictValue"] is None and top_v["verdictLabel"] == ""
            assert top_v["exceeded"] is None and top_v["median"] == pytest.approx(180.0, abs=0.5)
            by_rep = {it["repetition"]: it for it in meas["instances"]}
            assert set(by_rep) == {1, 2}
            m_it, o_it = by_rep[miss_rep], by_rep[ok_rep]
            assert m_it["passed"] is None and m_it["measured"] is False
            assert m_it["validFrames"] == 0 and m_it["totalFrames"] == 5 and m_it["values"] == []
            assert m_it["reason"] == "左肘 0/5 帧可见" and m_it["missingLandmarks"] == ["左肘"]
            assert o_it["passed"] is None and o_it["measured"] is True
            assert o_it["validFrames"] == 5 and o_it["totalFrames"] == 5
            assert o_it["values"][0]["value"] == pytest.approx(180.0, abs=0.5)
            assert o_it["values"][0]["exceeded"] is None
            assert m_it["startTime"] < m_it["endTime"] and o_it["startTime"] < o_it["endTime"]
        pm = build_report_model({"id": "c" * 32, "action": ACTION, "stance": "left", "result": sp})
        em = build_exam_report_model(s_scoring)
        for mod in (pm, em):
            chk = next(c for c in mod.all_checks if c.id == FRONT_EXT_ID)
            picks = select_evidence(chk, mod.evidence_catalog)
            assert {p.repetition for p in picks} == {1, 2}
            assert all(p.purpose == "diagnostic" for p in picks)
            assert any(f"未测到轮次：第 {miss_rep} 次" in line for line in chk.essential_lines)
            assert any(
                f"第 {miss_rep} 次" in line and "（未测到）" in line for line in chk.detail_lines
            )
            assert any(
                f"第 {ok_rep} 次" in line and "180.0°（暂无法判断）" in line
                for line in chk.detail_lines
            )
            assert not any("（达标）" in line for line in chk.detail_lines)

    # 3) 局部确有测量且未达标、整体未触发：保留原语义，不误写为未测到
    mix_practice, mix_exam, _ = _eval_combo(("bad", "ok", "ok", "ok"))
    mp = next(c for c in mix_practice["checks"] if c["id"] == FRONT_EXT_ID)
    me = next(c for c in mix_exam if c["check_id"] == FRONT_EXT_ID)
    assert mp["status"] == "not_observed" and me["machine_status"] == "pass"
    assert (
        mp["reason"]
        == "总体未超标（出拳手肘夹角峰值 180.0°；第 1 次局部未达标但整体占比未达违规门槛，要求 ≥ 168°）"
    )
    assert me["reason"] == mp["reason"]
    assert "未测到" not in mp["reason"]

    # 4) 缺测与局部未达标同场出现且整体仍未触发：清晰区分第 1 次未测到与第 2 次局部未达标
    both_practice, both_exam, _ = _eval_combo(("lost", "bad", "ok", "ok", "ok"))
    bp = next(c for c in both_practice["checks"] if c["id"] == FRONT_EXT_ID)
    be = next(c for c in both_exam if c["check_id"] == FRONT_EXT_ID)
    assert bp["status"] == "not_observed" and be["machine_status"] == "pass"
    assert [it["passed"] for it in bp["measurements"][0]["instances"]] == [
        None,
        False,
        True,
        True,
        True,
    ]
    assert bp["reason"] == be["reason"]
    assert "共 5 次，总体未超标" in bp["reason"]
    assert "第 1 次左肘 0/5 帧可见（未测到）" in bp["reason"]
    assert "第 2 次局部未达标但整体占比未达违规门槛" in bp["reason"]

    # 5) 缺测与真实违规同场出现：第 2 次报违规，第 1 次标明未测到而非违规，选图保留诊断+违规并过滤正常第 3 次
    viol_practice, viol_exam, _ = _eval_combo(("lost", "bad", "ok"))
    vp = next(c for c in viol_practice["checks"] if c["id"] == FRONT_EXT_ID)
    ve = next(c for c in viol_exam if c["check_id"] == FRONT_EXT_ID)
    assert vp["status"] == "candidate" and ve["machine_status"] == "violation"
    assert [it["passed"] for it in vp["measurements"][0]["instances"]] == [None, False, True]
    assert vp["reason"] == ve["reason"]
    assert "第 2 次出拳手肘夹角最高仅" in vp["reason"]
    assert "另第 1 次左肘 0/5 帧可见（未测到）" in vp["reason"]
    assert "第 1、2 次未达标" not in vp["reason"]
    vm = build_report_model(
        {"id": "d" * 32, "action": ACTION, "stance": "left", "result": viol_practice}
    )
    v_chk = next(c for c in vm.all_checks if c.id == FRONT_EXT_ID)
    v_picks = select_evidence(v_chk, vm.evidence_catalog)
    assert {(p.repetition, p.purpose) for p in v_picks} == {(1, "diagnostic"), (2, "violation")}
    with headless_tk_modules(monkeypatch, "apps.tk.views.practice_result.evidence_view") as (
        (ev_mod,),
        _,
    ):
        tk_picked, _ = ev_mod.pair_view_selections(v_picks, vm.evidence_catalog)
        assert tk_picked["side"].repetition == 2 and tk_picked["side"].purpose == "violation"


def test_sibling_shared_rules_and_non_landmark_unmeasured_cause():
    """同级共享规则（前直单练、直拳组合、后手伸肘、护手、摆拳弯臂、双视角、缺身体尺度）共用同一 L3 缺测机制。"""
    # 0) 前直单练与直拳组合复用同一伸肘项时，第 1 次缺左肘同样准确报告缺测
    cfg = FeedbackConfig()
    lm_combo = _combo_signal(("lost", "ok", "ok"))
    for sibling_action in ("front_straight", "straight_combo"):
        sibling_views = {"side": rule_series(lm_combo, range(len(lm_combo)), 30.0, 1.0)}
        sib_res = evaluate_series(sibling_action, "left", sibling_views, cfg)
        sib_chk = next(c for c in sib_res["checks"] if c["id"] == FRONT_EXT_ID)
        assert sib_chk["status"] == "not_observed"
        assert "各次均达标" not in sib_chk["reason"]
        assert (
            "共 3 次，第 1 次左肘 0/5 帧可见（未测到），第 2、3 次实测均达标" in sib_chk["reason"]
        )

    # 1) 后手直拳伸肘（组合动作内复用）
    rear_practice, rear_exam, _ = _eval_combo(("ok", "ok", "ok"), rear_modes=("lost", "ok", "ok"))
    rp = next(c for c in rear_practice["checks"] if c["id"] == REAR_EXT_ID)
    re_chk = next(c for c in rear_exam if c["check_id"] == REAR_EXT_ID)
    assert rp["status"] == "not_observed" and re_chk["machine_status"] == "pass"
    assert rp["reason"] == re_chk["reason"]
    assert "共 3 次，第 1 次右肘 0/5 帧可见（未测到），第 2、3 次实测均达标" in rp["reason"]

    # 2) 所需臂点全可见但躯干/髋点缺失导致无法算身体尺度：不得误甩锅给臂点
    lm_body = np.repeat(stance_pose("left", "side")[None], 30, axis=0)
    lm_body[:, R_ELBOW, 1] = 0.37
    mask_body = np.ones((30, 33), bool)
    mask_body[:10, L_HIP] = False
    mask_body[:10, R_HIP] = False
    ctx_body = RuleContext(
        view="side",
        action="front_straight",
        stance="left",
        phase_windows={"front_straight:motion": np.arange(30)},
        phase_instances={
            "front_straight:motion": (
                (1, np.arange(10)),
                (2, np.arange(10, 20)),
                (3, np.arange(20, 30)),
            )
        },
        baseline=np.arange(4),
        params=cfg,
    )
    out_body = next(
        o
        for o in evaluate_rules(
            lm_body, mask_body, rule_profile("front_straight", "left", cfg), context=ctx_body
        )
        if o.spec.code == "front_straight:motion:rear:guard_elbow"
    )
    assert out_body.state == "pass"
    assert out_body.instances[0]["passed"] is None
    assert "missingLandmarks" not in out_body.instances[0]
    body_reason = _outcome_reason(out_body)
    assert "右肘 0/10" not in body_reason
    assert "第 1 次未测到：有效帧 0/10（身体尺度或测量参照不可用）" in body_reason
    assert "第 2、3 次实测均达标" in body_reason

    # 3) 公共护手规则（frame_ratio 模式，前手直拳过程后手护肘）：第 2 次右肘全缺
    lm = np.repeat(stance_pose("left", "side")[None], 30, axis=0)
    lm[:, R_ELBOW, 1] = 0.37
    mask = np.ones((30, 33), bool)
    mask[10:20, R_ELBOW] = False
    out_guard = next(
        o
        for o in evaluate_rules(
            lm, mask, rule_profile("front_straight", "left", cfg), context=ctx_body
        )
        if o.spec.code == "front_straight:motion:rear:guard_elbow"
    )
    assert out_guard.state == "pass"
    assert [it["passed"] for it in out_guard.instances] == [True, None, True]
    assert out_guard.instances[1]["missingLandmarks"] == ["右肘"]
    assert {(e.repetition, e.purpose) for e in out_guard.evidence_instances} == {
        (1, "observation"),
        (2, "diagnostic"),
        (3, "observation"),
    }
    guard_reason = _outcome_reason(out_guard)
    assert "各次均达标" not in guard_reason
    assert "共 3 次，第 2 次右肘 0/10 帧可见（未测到），第 1、3 次实测均达标" in guard_reason

    # 4) 摆拳双指标规则（腕在肘后 + 第 1 次缺左肘）：保留肘后上限，不泄漏在肘前
    lm_hk = np.repeat(stance_pose("left", "side")[None], 18, axis=0)
    lm_hk[:, L_SHOULDER, :2] = (0.45, 0.35)
    lm_hk[:, L_ELBOW, :2] = (0.65, 0.35)
    lm_hk[:, L_WRIST, :2] = (0.58, 0.35)
    mask_hk = np.ones((18, 33), bool)
    mask_hk[:6, L_ELBOW] = False
    ctx_hk = RuleContext(
        view="side",
        action="front_hook",
        stance="left",
        phase_windows={"front_hook:finish": np.arange(18)},
        phase_instances={
            "front_hook:finish": (
                (1, np.arange(6)),
                (2, np.arange(6, 12)),
                (3, np.arange(12, 18)),
            )
        },
        baseline=np.arange(4),
        params=cfg,
    )
    out_hk = next(
        o
        for o in evaluate_rules(
            lm_hk, mask_hk, rule_profile("front_hook", "left", cfg), context=ctx_hk
        )
        if o.spec.code == "front_hook:finish:front:hook_arm_bend"
    )
    assert out_hk.state == "pass"
    hk_reason = _outcome_reason(out_hk)
    assert "共 3 次，第 1 次左肘 0/6 帧可见（未测到），第 2、3 次实测均达标" in hk_reason
    assert "手腕在肘后" in hk_reason and "在肘前" not in hk_reason

    # 5) 双视角融合摘要：单视角存在缺测次时明确注明机位与次数
    def _dual_val(val: float) -> dict:
        return {
            "name": "拳肩高度差",
            "unit": "倍上身长",
            "verdictValue": val,
            "verdictLabel": "实测中位",
            "targetText": "≤ 0.20 倍上身长",
        }

    dual_reason = summarize_check_verdict(
        status="pass",
        measurements=[
            {
                "view": "front",
                "values": [_dual_val(0.05)],
                "instances": [
                    _unmeasured_inst(1, "左腕 0/5 帧可见"),
                    _passed_inst(2, "拳肩高度差", "倍上身长", 0.05),
                    _passed_inst(3, "拳肩高度差", "倍上身长", 0.05),
                ],
            },
            {
                "view": "side",
                "values": [_dual_val(0.06)],
                "instances": [_passed_inst(r, "拳肩高度差", "倍上身长", 0.06) for r in (1, 2, 3)],
            },
        ],
    )
    assert "正面第 1 次左腕 0/5 帧可见（未测到）" in dual_reason
    assert "侧面" in dual_reason


def test_unmeasured_edge_cases_dual_view_grouping_and_html_sanitization(monkeypatch):
    """边界覆盖：双摄首轮缺测时练考 Tk 首图对齐实测轮次并保留诊断回退、多缺测分组与 HTML 脱敏。"""
    # 1) 双摄场景：第 1 次侧面缺左肘，第 1 次正面留伴随观测，练考 Tk 首图须选中第 2 次实测双机位配对
    cfg = FeedbackConfig()
    lm_side = _combo_signal(("lost", "ok", "ok"))
    lm_front = _combo_signal(("ok", "ok", "ok"))
    views = {
        "front": rule_series(lm_front, range(len(lm_front)), 30.0, 1.0),
        "side": rule_series(lm_side, range(len(lm_side)), 30.0, 1.0),
    }
    dual_res = evaluate_series(ACTION, "left", deepcopy(views), cfg)
    dual_model = build_report_model(
        {"id": "1" * 32, "action": ACTION, "stance": "left", "result": dual_res}
    )
    dual_judged = judge_views(deepcopy(views), ACTION, "left", cfg)
    dual_fused = fuse_exam_view_checks(dual_judged, ACTION, "left", cfg)
    dual_exam_model = build_exam_report_model(
        {
            "scoring_mode": "rules_only",
            "stance": "left",
            "combined_percent": 100,
            "actions": [
                {
                    "action": ACTION,
                    "action_label": "上步前后手直拳组合",
                    "stance": "left",
                    "rule_score": 1.0,
                    "final_score": 1.0,
                    "checks": dual_fused,
                }
            ],
        }
    )
    lost_all_views = {
        "front": rule_series(_combo_signal(("ok", "ok", "ok")), range(len(lm_front)), 30.0, 1.0),
        "side": rule_series(
            _combo_signal(("lost", "lost", "lost")), range(len(lm_side)), 30.0, 1.0
        ),
    }
    lost_all_model = build_report_model(
        {
            "id": "3" * 32,
            "action": ACTION,
            "stance": "left",
            "result": evaluate_series(ACTION, "left", lost_all_views, cfg),
        }
    )
    with headless_tk_modules(monkeypatch, "apps.tk.views.practice_result.evidence_formatting") as (
        (ev_mod,),
        _,
    ):
        for mod in (dual_model, dual_exam_model):
            chk = next(c for c in mod.all_checks if c.id == FRONT_EXT_ID)
            picks = select_evidence(chk, mod.evidence_catalog)
            rep1_picks = [p for p in picks if p.repetition == 1]
            assert {p.view for p in rep1_picks} == {"front", "side"}
            rep1_side = next(p for p in rep1_picks if p.view == "side")
            rep1_front = next(p for p in rep1_picks if p.view == "front")
            assert rep1_side.purpose == "diagnostic" and rep1_front.purpose == "observation"
            assert rep1_front.reference_for == rep1_side.ref
            picked, counts = ev_mod.pair_view_selections(picks, mod.evidence_catalog)
            assert set(picked) == {"front", "side"} and counts == {"front": 3, "side": 3}
            assert picked["side"].repetition == 2 and picked["front"].repetition == 2
            assert picked["side"].purpose == "observation" and not picked["side"].reference_for
            assert picked["front"].reference_for == picked["side"].ref
            assert (
                abs(
                    mod.evidence_catalog[picked["front"].ref]["timeSeconds"]
                    - mod.evidence_catalog[picked["side"].ref]["timeSeconds"]
                )
                <= 0.04
            )
            assert any("截图帧 180.0°" in line for line in chk.essential_lines)
        # 全缺测双摄时保留第 1 次诊断回退且两机位同次同刻
        la_chk = next(c for c in lost_all_model.all_checks if c.id == FRONT_EXT_ID)
        la_picked, _ = ev_mod.pair_view_selections(
            select_evidence(la_chk, lost_all_model.evidence_catalog),
            lost_all_model.evidence_catalog,
        )
        assert set(la_picked) == {"front", "side"}
        assert la_picked["side"].repetition == 1 and la_picked["front"].repetition == 1
        assert la_picked["side"].purpose == "diagnostic"
        assert la_picked["front"].reference_for == la_picked["side"].ref

    # 2) 共 2 次仅第 2 次实测达标（单数「实测达标」而非「实测均达标」）与多缺测原因分组
    single_measured = summarize_check_verdict(
        status="pass",
        measurements=[
            {
                "view": "side",
                "verdictMode": "frame_ratio",
                "values": [
                    {
                        "name": "脚背伸直角",
                        "unit": "度",
                        "verdictValue": 160.0,
                        "verdictLabel": "实测中位",
                        "targetText": "≥ 145°",
                    }
                ],
                "instances": [
                    _unmeasured_inst(1, "左脚尖 0/5 帧可见"),
                    _passed_inst(2, "脚背伸直角", "度", 160.0),
                ],
            }
        ],
    )
    assert (
        single_measured
        == "共 2 次，第 1 次左脚尖 0/5 帧可见（未测到），第 2 次实测达标（脚背伸直角实测中位 160.0°）（要求 ≥ 145°）"
    )

    multi_unmeas = summarize_check_verdict(
        status="not_observed",
        measurements=[
            {
                "view": "side",
                "verdictMode": "peak_reach",
                "values": [
                    {
                        "name": "出拳手肘夹角",
                        "unit": "度",
                        "verdictValue": 178.0,
                        "verdictLabel": "实测最高达",
                        "targetText": "≥ 168°",
                    }
                ],
                "instances": [
                    _unmeasured_inst(1, "左肘 0/5 帧可见"),
                    _unmeasured_inst(2, "左肘 0/5 帧可见"),
                    _passed_inst(3, "出拳手肘夹角", "度", 178.0),
                ],
            }
        ],
    )
    assert "共 3 次，第 1、2 次左肘 0/5 帧可见（未测到），第 3 次实测达标" in multi_unmeas

    # 3) HTML 渲染含缺测通过行时须安全转义 XSS 与脱敏路径
    xss_rec = {
        "id": "2" * 32,
        "action": ACTION,
        "stance": "left",
        "result": {
            "schemaVersion": 1,
            "checks": [
                {
                    "id": FRONT_EXT_ID,
                    "code": "punch_extension",
                    "name": "出拳未伸直",
                    "bodyPart": "前拳（左）",
                    "segment": "front_straight",
                    "segmentLabel": "前手直拳",
                    "phase": "finish",
                    "phaseLabel": "动作结束瞬间",
                    "standard": "判定：出拳手肘夹角 ≥ 168°",
                    "status": "not_observed",
                    "review": "pending",
                    "reason": r"共 2 次，<script>alert(1)</script> C:\Users\secret\clip.mp4",
                    "measurements": [
                        {
                            "view": "side",
                            "validFrames": 5,
                            "totalFrames": 10,
                            "violationRatio": 0.0,
                            "verdictMode": "peak_reach",
                            "values": [
                                {
                                    "name": "出拳手肘夹角",
                                    "unit": "度",
                                    "median": 180.0,
                                    "min": 180.0,
                                    "max": 180.0,
                                    "targetText": "≥ 168°",
                                    "verdictValue": 180.0,
                                    "verdictLabel": "实测最高达",
                                    "exceeded": False,
                                }
                            ],
                            "instances": [
                                _unmeasured_inst(
                                    1,
                                    r"<img src=x onerror=alert(1)> /home/user/raw.mp4",
                                    start=1.43,
                                    end=1.57,
                                ),
                                _passed_inst(2, "出拳手肘夹角", "度", 180.0, start=3.43, end=3.57),
                            ],
                        }
                    ],
                    "evidence": [],
                }
            ],
        },
    }
    html = render_html_report(xss_rec)
    assert "<script>" not in html and "<img src=x" not in html
    assert r"C:\Users\secret" not in html and "/home/user/raw.mp4" not in html
    assert "[已脱敏路径]" in html
