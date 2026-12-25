# -*- coding: utf-8 -*-
"""定型检查收敛选窗、尾窗聚合、静态裁剪、代表帧择优与实时站稳门控的五层端到端回归测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.evaluation import (
    ExamScoringConfig,
    FeedbackConfig,
    active_window,
    build_checks,
    catalog_checks,
    estimate_action_range,
    evaluate_series,
    is_static_action,
    judge_views,
    phase_windows,
    rule_profile,
    rule_series,
    series_from_raw,
)
from core.evaluation.action_catalog import action_definition
from core.evaluation.action_timing import shared_timeline
from core.evaluation.kick_phases import kick_combo_windows
from core.evaluation.measures.feet import measure_rear_foot_overtake_frames
from core.evaluation.measures.motion import measure_punch_post_peak_hold
from core.evaluation.motion_events import EventPolicy, MotionEvent, excursion_events
from core.evaluation.punch_events import settled_returns
from core.evaluation.punch_phases import RECOVERY_SETTLE_SECONDS, punch_detail_windows
from core.evaluation.rules.engine import evaluate_rules
from core.evaluation.rules.spec import PhaseVerdict, RuleContext, RuleProfile, RuleSpec
from core.evaluation.stance_windows import select_settled_window, stable_guard_windows
from core.evaluation.step_reps import (
    STEP_POST_TAIL_SECONDS,
    STEP_PRE_LEAD_SECONDS,
    step_combo_windows,
)
from core.media import PRESENCE_INTERVAL_S
from core.recording import FinishedSegment, SegmentMeta, SegmentRef
from core.workflows import (
    CommandExecutor,
    ExamCandidate,
    ExamClipStep,
    ExamSession,
    PlanSettings,
    PracticeSession,
    PresenceGate,
    PresenceGateConfig,
    PresenceRecordingCycle,
    PresenceStillnessProbe,
    SegmentIntent,
    WorkflowHost,
    WorkflowPorts,
    build_segment_plan,
    hip_midpoint_in_roi,
)
from core.workflows.exam.registry import ScorebookRegistry
from tests.test_hook_and_step_rules import stance_pose
from tests.test_low_kick_rules import make_kick_sequence

FPS = 30.0


def _pose_frame(
    *,
    hip_x: float = 0.50,
    front_wrist_y: float = 0.28,
    rear_wrist_y: float = 0.28,
    ankle_dx: float = 0.0,
) -> np.ndarray:
    lm = np.zeros((33, 4), dtype=np.float32)
    lm[:, 3] = 0.95
    lm[0, :2] = (hip_x + 0.05, 0.14)
    lm[[9, 10], :2] = (hip_x + 0.04, 0.18)
    lm[11, :2], lm[12, :2] = (hip_x - 0.06, 0.30), (hip_x + 0.06, 0.30)
    lm[13, :2], lm[14, :2] = (hip_x - 0.08, 0.44), (hip_x + 0.08, 0.44)
    lm[15, :2], lm[16, :2] = (hip_x - 0.04, front_wrist_y), (hip_x + 0.04, rear_wrist_y)
    lm[23, :2], lm[24, :2] = (hip_x - 0.05, 0.60), (hip_x + 0.05, 0.60)
    lm[25, :2], lm[26, :2] = (hip_x - 0.06, 0.76), (hip_x + 0.06, 0.76)
    lm[27, :2], lm[28, :2] = (hip_x - 0.08 + ankle_dx, 0.92), (hip_x + 0.08 + ankle_dx, 0.92)
    lm[29, :2], lm[30, :2] = (hip_x - 0.09 + ankle_dx, 0.93), (hip_x + 0.07 + ankle_dx, 0.93)
    lm[31, :2], lm[32, :2] = (hip_x - 0.05 + ankle_dx, 0.93), (hip_x + 0.11 + ankle_dx, 0.93)
    return lm


def _build_series(lm: np.ndarray) -> dict:
    return rule_series(lm, list(range(len(lm))), FPS, 1.0)


# ---------------------------------------------------------------- Layer 1: L3 选窗与事件边界
def test_stable_guard_windows_rejects_walking_legs_and_tolerates_occluded_lower_body():
    n = 30
    lm = np.repeat(_pose_frame()[None], n, axis=0)
    # 前 15 帧双手已抬起到位，但双脚/双膝仍在迈步调整（进框未站稳）。
    for i in range(15):
        shift = i * 0.015
        lm[i, [25, 26, 27, 28, 29, 30, 31, 32], 0] += shift
    mask = np.ones((n, 33), dtype=bool)
    torso = np.full(n, 0.30, dtype=float)
    cfg = FeedbackConfig()

    stable = stable_guard_windows(lm, mask, torso, 7, cfg)
    assert stable
    # 迈步帧 [0..14] 须全部被排掉，只保留站稳后的 [15..29]。
    assert all(int(win[0]) >= 15 for win in stable)

    # 下肢被遮挡（mask=False）不得误伤上身已站稳的有效窗口。
    mask_occluded = mask.copy()
    mask_occluded[:, 25:33] = False
    stable_occluded = stable_guard_windows(lm, mask_occluded, torso, 7, cfg)
    assert any(int(win[0]) == 0 for win in stable_occluded)


def test_select_settled_window_picks_final_substantial_run_and_ignores_micro_pause():
    # 早期过渡段 0..19 + 最终定型段 40..69 -> 取最终定型段中段
    early = [np.arange(i, i + 7) for i in range(0, 14)]
    final = [np.arange(i, i + 7) for i in range(40, 64)]
    chosen = select_settled_window(early + final)
    assert chosen is not None
    assert 48 <= int(chosen[0]) <= 54

    # 真正长定型段 10..55 后出现 1 窗极短 7 帧微顿 65..71 -> 不被极短微顿抢走
    long_hold = [np.arange(i, i + 7) for i in range(10, 50)]
    micro_pause = [np.arange(65, 72)]
    chosen_hold = select_settled_window(long_hold + micro_pause)
    assert chosen_hold is not None
    assert 25 <= int(chosen_hold[0]) <= 35

    # 静态 stance 动作的 start 与 end 统一落到最终定型段而非首帧 stable[0]
    lm = np.repeat(_pose_frame()[None], 90, axis=0)
    lm[25:38, 15, 0] += np.linspace(0.0, 0.16, 13)
    lm[38:, 15, 0] += 0.16
    series = _build_series(lm)
    windows = phase_windows(series, "stance", "left", FeedbackConfig())
    assert int(windows[("stance", "start")][0]) >= 38
    np.testing.assert_array_equal(windows[("stance", "start")], windows[("stance", "end")])


def test_excursion_onset_lookback_and_settled_returns_and_recovery_window():
    times, cfg = np.arange(40, dtype=float) / FPS, FeedbackConfig()
    policy = EventPolicy(start_at_rest=True, max_onset_seconds=0.20)
    # 平滑起动：帧 10 仍低于 fall，11/12 爬升，13 越过 rise；应回溯至起动帧 11，不吞长悬停
    sig = np.zeros(40, dtype=float)
    sig[11:17] = [0.15, 0.24, 0.35, 0.45, 0.25, 0.05]
    ev = excursion_events(sig, times, np.arange(5), cfg, rise=0.30, fall=0.12, policy=policy)
    assert len(ev) == 1 and ev[0].start == 11 and ev[0].peak == 14 and ev[0].end == 16

    # 长悬停（0.5s > 0.20s）：回溯受 max_onset_seconds 截断，不吞掉 0.5s 悬停
    sig_hover = np.zeros(40, dtype=float)
    sig_hover[5:22], sig_hover[22:26] = 0.18, [0.35, 0.45, 0.20, 0.05]
    ev_hover = excursion_events(
        sig_hover, times, np.arange(4), cfg, rise=0.30, fall=0.12, policy=policy
    )
    assert len(ev_hover) == 1 and ev_hover[0].start >= 16

    # settled_returns 传入 fall 时拒绝半收回停顿（值高于 0.5*(rise+fall)=0.21），接受充分回落稳态
    reach = np.array([0.0, 0.35, 0.60, 0.25, 0.25, 0.25, 0.15, 0.15, 0.15, 0.05])
    half_win = [np.arange(3, 6)]
    full_win = [np.arange(3, 6), np.arange(6, 9)]
    raw_ev = [MotionEvent(1, 2, 9, "returned")]
    assert settled_returns(raw_ev, reach, times[:10], half_win, cfg, rise=0.30, fall=0.12) == raw_ev
    settled = settled_returns(raw_ev, reach, times[:10], full_win, cfg, rise=0.30, fall=0.12)
    assert settled[0].end == 6

    # punch_detail_windows：RECOVERY_SETTLE_SECONDS=0.8 且选取收敛后的最终稳定段中段而非 candidates[0]
    assert RECOVERY_SETTLE_SECONDS == pytest.approx(0.8)
    punches = [MotionEvent(10, 14, 18, "returned")]
    stable = [np.arange(i, i + 7) for i in range(18, 36)]
    instances = []
    wins = punch_detail_windows(
        np.arange(60, dtype=float) / FPS,
        punches,
        stable,
        segment="rear_straight",
        phase_instances=instances,
    )
    rec = wins[("rear_straight", "recovered")]
    assert int(rec[0]) > 18 and int(rec[-1]) <= 42
    assert STEP_PRE_LEAD_SECONDS == pytest.approx(0.35)
    assert STEP_POST_TAIL_SECONDS == pytest.approx(0.50)


# ---------------------------------------------------------------- Layer 2: 相位绑定与尾窗收敛聚合
def test_settled_tail_aggregation_prevents_early_transition_false_violation():
    # 10 帧窗口：前 5 帧 55° 过渡违规、尾 5 帧 95° 已收敛达标 -> 判 pass 且摘要严格反映尾窗 95°
    lm, mask = np.zeros((10, 33, 4), dtype=float), np.ones((10, 33), dtype=bool)
    lm12, mask12 = np.zeros((12, 33, 4), dtype=float), np.ones((12, 33), dtype=bool)
    sc = "rear_straight:recovered"
    ctx = RuleContext(
        "front", "stance", phase_windows={"stance:start": np.arange(10)}, baseline=np.arange(3)
    )
    ctx_inst = RuleContext(
        "front",
        "rear_straight",
        phase_windows={sc: np.arange(12)},
        phase_instances={sc: ((1, np.arange(6)), (2, np.arange(6, 12)))},
        baseline=np.arange(3),
    )

    def _run(
        code: str,
        bad: np.ndarray,
        vals: np.ndarray,
        *,
        valid: np.ndarray | None = None,
        multi: bool = False,
    ):
        v_mask = np.ones(len(vals), dtype=bool) if valid is None else valid.copy()
        metric, unit, scope = (
            ("距口部", "躯干长度", sc) if multi else ("前手肘角", "度", "stance:start")
        )
        spec = RuleSpec(
            code,
            "收回护颚" if multi else "尾窗",
            lambda *_a, b=bad.copy(), m=v_mask, a=vals: (b, m, {metric: (a, unit)}),
            (16 if multi else 11,),
            "front",
            scope,
            PhaseVerdict(3, 0.6, 0.3, settled_tail=0.5),
        )
        return evaluate_rules(
            lm12 if multi else lm,
            mask12 if multi else mask,
            RuleProfile("p", (spec,)),
            context=ctx_inst if multi else ctx,
        )[0]

    def _stats(out) -> list[float]:
        return [out.measurements[0][s] for s in ("median", "min", "max")]

    pass_vals = np.array([55.0] * 5 + [95.0] * 5, dtype=float)
    bad_vals = np.array([105.0] * 5 + [75.0] * 5, dtype=float)
    out_pass = _run("tail_ok", pass_vals < 80.0, pass_vals)
    assert out_pass.state == "pass" and out_pass.violation_ratio == 0.0
    assert _stats(out_pass) == pytest.approx([95.0] * 3)

    # 前 5 帧 105° 达标、尾 5 帧 75° 违规 -> 判 violation，证据帧与摘要均严格落在尾窗 [5..9]
    out_bad = _run("tail_bad", bad_vals < 80.0, bad_vals)
    assert out_bad.state == "violation" and out_bad.violation_ratio == 1.0
    assert all(frame >= 5 for frame in out_bad.evidence_frames)
    assert _stats(out_bad) == pytest.approx([75.0] * 3)

    # 多实例尾窗（2 次各 6 帧）：第 1 次 6/6 违规 + 第 2 次 0/6 遮挡 -> 违规取第 1 次尾窗 [3..5]，诊断取第 2 次 [6..11]
    cid_rec, vals_inst = "rear_straight:recovered:rear:punch_recover", np.arange(12, dtype=float)
    half_true = np.array([True] * 6 + [False] * 6)
    out_viol_occ = _run(cid_rec, half_true, vals_inst, valid=half_true, multi=True)
    assert out_viol_occ.state == "violation"
    viol_ev = [e for e in out_viol_occ.evidence_instances if e.purpose == "violation"]
    diag_ev = [e for e in out_viol_occ.evidence_instances if e.purpose == "diagnostic"]
    assert viol_ev and all(e.repetition == 1 and 3 <= e.frame <= 5 for e in viol_ev)
    assert diag_ev and all(e.repetition == 2 and 6 <= e.frame <= 11 for e in diag_ev)
    assert len(viol_ev) + len(diag_ev) == len(out_viol_occ.evidence_instances)
    assert _stats(out_viol_occ) == pytest.approx([4.0, 3.0, 5.0])

    # 第 1 次 6/6 通过 + 第 2 次有效帧不足（2/6 与 0/6）-> 整体 unable，第 1 次沿用尾窗 [3..5]（中位 4.0、最小 3.0）
    for valid_rep2 in (2, 0):
        valid_vec = np.array([True] * 6 + [True] * valid_rep2 + [False] * (6 - valid_rep2))
        out_u = _run(cid_rec, np.zeros(12, dtype=bool), vals_inst, valid=valid_vec, multi=True)
        assert out_u.state == "unable" and out_u.settled_frames == 3
        assert "存在有效帧不足的动作次" in out_u.detail
        assert all(e.purpose == "diagnostic" for e in out_u.evidence_instances)
        assert _stats(out_u) == pytest.approx([4.0, 3.0, 5.0])
        r1, r2 = out_u.instances
        assert r1["repetition"] == 1 and r1["measured"] is True and r1["passed"] is None
        assert r1["values"][0]["value"] == pytest.approx(4.0)
        assert r2["repetition"] == 2 and r2["measured"] is False and r2["passed"] is None


def test_punch_unrecovered_e2e_short_truncation_nan_and_mid_hover():
    """经完整 judge_views 链路验证直拳与摆拳：真实短截断退回 unable，单帧缺检及 (fall, rise] 悬停判违规。"""
    cfg = FeedbackConfig()
    for action, hover_reach in (("rear_straight", 0.25), ("rear_hook", 0.18)):
        for mode, expected_state in (
            ("short_trunc", "unable"),
            ("nan_1frame", "violation"),
            ("hover_mid", "violation"),
        ):
            n_frames = 33 if mode == "short_trunc" else 60
            lm_s = np.repeat(stance_pose("left", "side")[None], n_frames, axis=0)
            lm_f = np.repeat(stance_pose("left", "front")[None], n_frames, axis=0)
            bx_s, torso_s = float(lm_s[0, 16, 0]), float(abs(lm_s[0, 12, 1] - lm_s[0, 24, 1]))
            bx_f, torso_f = float(lm_f[0, 16, 0]), float(abs(lm_f[0, 12, 1] - lm_f[0, 24, 1]))
            lm_s[20:22, 16, 0], lm_s[22:, 16, 0] = (
                bx_s + np.array([0.20, 0.40]) * torso_s,
                bx_s + 0.60 * torso_s,
            )
            lm_f[20:22, 16, 0], lm_f[22:, 16, 0] = (
                bx_f - np.array([0.20, 0.35]) * torso_f,
                bx_f - 0.50 * torso_f,
            )
            if mode == "nan_1frame":
                lm_s[33, 16, 3] = 0.0
                lm_f[33, 16, 3] = 0.0
            elif mode == "hover_mid":
                lm_s[33:, 16, 0] = bx_s + hover_reach * torso_s
                lm_f[33:, 16, 0] = bx_f - hover_reach * torso_f
            views = {
                "front": rule_series(lm_f, range(n_frames), FPS, 1.0),
                "side": rule_series(lm_s, range(n_frames), FPS, 1.0),
            }
            jv = judge_views(views, action, "left", cfg)
            outcome = next(c for c in jv["side"][0] if c.code == "punch_unrecovered")
            assert outcome.state == expected_state, f"{action}/{mode}: {outcome.detail}"
            if expected_state == "unable":
                assert "不足上限0.45秒" in outcome.detail


def test_step_and_pad_overtake_representative_frame_lands_in_overtaking_tail():
    """step_overtake 与 pad_step_overtake 须兼顾尾窗代表帧、尾窗遮挡 unable 与长窗不稀释。"""
    cfg = FeedbackConfig()
    base = stance_pose("left", "side")
    fx = float(base[27, 0])
    torso = float(abs(base[12, 1] - base[24, 1]))
    cases = (
        ("step_straight_combo", "step_footwork:motion", ":step_overtake", cfg.step_overtake_max),
        (
            "step_front_low_kick",
            "pad_step:prepare",
            ":pad_step_overtake",
            cfg.pad_step_overtake_max,
        ),
    )
    for action, scope, suffix, overtake_max in cases:
        spec = next(r for r in rule_profile(action, "left", cfg).rules if r.code.endswith(suffix))
        profile = RuleProfile("p", (spec,))

        def _run(lm_arr: np.ndarray, m_arr: np.ndarray):
            n = len(lm_arr)
            ctx = RuleContext(
                "side",
                action,
                stance="left",
                phase_windows={scope: np.arange(n)},
                phase_instances={scope: ((1, np.arange(n)),)},
                baseline=np.arange(5),
                params=cfg,
            )
            return evaluate_rules(lm_arr, m_arr, profile, context=ctx)[0]

        # 30 帧短窗：代表帧须落在尾窗真实越前帧上
        lm = np.repeat(base[None], 30, axis=0)
        lm[:24, 28, 0] = fx - 0.08
        lm[24:, 28, 0] = fx + 0.09
        out = _run(lm, np.ones((30, 33), bool))
        assert out.state == "violation" and all(frame >= 20 for frame in out.evidence_frames)
        reps = [item.frame for item in out.evidence_instances if item.representative]
        assert len(reps) == 1 and reps[0] >= 24
        assert float(lm[reps[0], 28, 0] - lm[reps[0], 27, 0]) / torso > overtake_max

        # 尾窗重度遮挡（仅 1/10 或 2/10 有效）不得凭前段伪造 pass，须退回 unable 并写明尾窗不足
        for n_len, vis_end, tail_tag in ((42, 33, "1/10"), (110, 102, "2/10")):
            lm_occ = np.repeat(base[None], n_len, axis=0)
            m_occ = np.ones((n_len, 33), bool)
            lm_occ[:vis_end, 28, 0] = fx - 0.17 * torso
            lm_occ[vis_end - 1 :, 28, 0] = fx + (overtake_max + 0.25) * torso
            if tail_tag == "1/10":
                lm_occ[vis_end - 1, 28, 0] = fx - 0.17 * torso
            m_occ[vis_end:, 28] = False
            out_occ = _run(lm_occ, m_occ)
            assert out_occ.state == "unable" and out_occ.measurements == ()
            assert f"落稳尾窗有效帧不足（{tail_tag}帧" in out_occ.detail

        # 210 帧全可见长窗仅末 2 帧越前拉高尾中位超限 -> 须稳定判 violation 且代表帧落于越前尾帧
        lm_long = np.repeat(base[None], 210, axis=0)
        lm_long[:208, 28, 0] = fx + (overtake_max - 0.01) * torso
        lm_long[208:, 28, 0] = fx + (overtake_max + 0.28) * torso
        out_long = _run(lm_long, np.ones((210, 33), bool))
        assert out_long.state == "violation" and out_long.measurements[0]["median"] > overtake_max
        long_reps = [item.frame for item in out_long.evidence_instances if item.representative]
        assert len(long_reps) == 1 and long_reps[0] in (208, 209)


def test_phase_bindings_and_single_frame_veto_removal_and_overtake_and_unrecovered():
    all_ids = {c["id"] for c in catalog_checks("left")}
    assert len(all_ids) == 144
    removed_ids = {
        "front_straight:motion:front:shoulder_level",
        "rear_straight:motion:front:guard_jaw",
        "rear_hook:motion:front:guard_jaw",
        "front_low_kick:motion:front:foot_flexed",
        "rear_low_kick:motion:rear:foot_flexed",
    }
    kept_ids = {
        "front_straight:finish:front:shoulder_level",
        "rear_straight:finish:front:guard_jaw",
        "rear_hook:finish:front:guard_jaw",
        "front_low_kick:finish:front:foot_flexed",
        "rear_low_kick:finish:rear:foot_flexed",
    }
    assert removed_ids.isdisjoint(all_ids) and kept_ids <= all_ids

    # head_down / body_lean / 踢腿 guard_back 已取消 0.01 单帧否决，恢复标准 trigger_ratio=0.30
    cfg = FeedbackConfig()
    kick_specs = {s.code: s for s in rule_profile("front_low_kick", "left", cfg).rules}
    for code in (
        "front_low_kick:motion::head_down",
        "front_low_kick:motion::body_lean",
        "front_low_kick:motion:rear:guard_back",
    ):
        assert kick_specs[code].aggregation.trigger_ratio == pytest.approx(0.30)

    # 实战式与 punch_recover 声明 settled_tail=0.5
    rear_specs = {s.code: s for s in rule_profile("rear_straight", "left", cfg).rules}
    for code in ("stance:start:front:stance_elbow", "rear_straight:recovered:rear:punch_recover"):
        assert rear_specs[code].aggregation.settled_tail == pytest.approx(0.5)

    # measure_rear_foot_overtake_frames 已移除 peak_median
    lm = np.repeat(_pose_frame()[None], 15, axis=0)
    with pytest.raises(ValueError, match="不支持的后脚越前聚合模式"):
        measure_rear_foot_overtake_frames(lm, np.ones((15, 33), bool), 28, 27, mode="peak_median")

    # 短截断 held_ending（<= 0.45s）在完整规则引擎下输出 unable 而非误报违规
    base = np.repeat(_pose_frame()[None], 5, axis=0)
    short_lm = np.repeat(_pose_frame()[None], 12, axis=0)
    short_lm[2:, 15, 0] += 0.25
    bad_s, val_s, _ = measure_punch_post_peak_hold(
        short_lm,
        np.ones((12, 33), bool),
        np.full(12, 0.30),
        np.arange(12, dtype=float) / FPS,
        base,
        np.ones((5, 33), bool),
        np.full(5, 0.30),
        11,
        15,
        1.0,
        held_ending=True,
    )
    assert not bad_s and not val_s.any()


# ---------------------------------------------------------------- Layer 3: 静态实战式分段与预裁剪
def test_static_stance_preserves_settled_tail_across_segmentation_and_exam_plan():
    assert is_static_action("stance") is True
    assert is_static_action("front_straight") is False
    assert action_definition("stance").rule_input == "whole_clip"

    # 前 2s 进框高能量调整 + 后 4s 静态站稳低能量：is_static=True 必须保留低能量定型尾段
    n = 180
    energy = np.full(n - 1, 0.002, dtype=np.float32)
    energy[:60] = 0.50
    s_dyn, e_dyn, _ = estimate_action_range(n, fps=30.0, energy=energy, is_static=False)
    s_stat, e_stat, warns_stat = estimate_action_range(n, fps=30.0, energy=energy, is_static=True)
    assert e_dyn < 90  # 动态模式会裁掉尾部低能量
    assert s_stat == 15 and e_stat == n and "static_keep_tail" in warns_stat

    # active_window(is_static=True) 保留全段，不把窗口裁到高能量进框段
    seq = np.zeros((100, 4, 2), dtype=np.float32)
    for i in range(25):
        seq[i, :, 0] = i * 0.1
    win_dyn, _ = active_window(seq, None, is_static=False)
    win_stat, off_stat = active_window(seq, None, is_static=True)
    assert win_dyn.shape[0] < 60
    assert win_stat.shape[0] == 100 and off_stat == 0

    # build_segment_plan 对纯静态及含 stance 的混合多动作考试均下发 ExamClipStep(is_static=True)，纯动态为 False
    def _plan_for(actions: tuple[str, ...]):
        cfg = ExamScoringConfig(actions=actions, scoring_mode="rules_only")
        meta = SegmentMeta(
            base_dir=Path("seg"),
            context=SegmentIntent(auto_compare=True, exam={"student_id": "01"}, exam_config=cfg),
        )
        ref = SegmentRef(stamp="20261202_100000", views=("front", "side"), meta=meta)
        seg = FinishedSegment(ref=ref, views={}, started=True)
        return build_segment_plan(seg, PlanSettings(record_skeleton=False, auto_compare=True))

    static_plan = _plan_for(("stance",))
    mixed_plan = _plan_for(("front_straight", "stance"))
    dyn_plan = _plan_for(("front_straight",))
    assert isinstance(static_plan.steps[0], ExamClipStep) and static_plan.steps[0].is_static is True
    assert isinstance(mixed_plan.steps[0], ExamClipStep) and mixed_plan.steps[0].is_static is True
    assert isinstance(dyn_plan.steps[0], ExamClipStep) and dyn_plan.steps[0].is_static is False
    # 混合考试录像（前段直拳高能量 + 尾段 4s 静态实战式低能量）须完整保留尾段静态实战式
    mixed_energy = np.full(254, 0.002, dtype=np.float32)
    mixed_energy[30:120] = 0.50
    s_mix, e_mix, warns_mix = estimate_action_range(
        255, fps=30.0, energy=mixed_energy, is_static=mixed_plan.steps[0].is_static
    )
    assert (s_mix, e_mix) == (15, 255) and "static_keep_tail" in warns_mix


def _elbow_guard_sequence(view: str) -> dict:
    """构造 90 帧序列：0..24 调整期肘角 65°，25..37 过渡，38..89 标准定型 105°。"""
    base = stance_pose("left", view).copy()
    sh = base[11, :2].astype(float)
    el = sh + np.array([-0.14, 0.12])
    base[13, :2] = el
    up = float(np.arctan2((sh - el)[1], (sh - el)[0]))
    early, settled = base.copy(), base.copy()
    for frame, deg in ((early, 65.0), (settled, 105.0)):
        ang = up - float(np.radians(deg))
        frame[15, :2] = el + 0.16 * np.array([np.cos(ang), np.sin(ang)])
    seq = np.repeat(early[None], 90, axis=0)
    for idx, alpha in enumerate(np.linspace(0.0, 1.0, 15)[1:-1], start=25):
        seq[idx] = (1.0 - alpha) * early + alpha * settled
    seq[38:] = settled
    return rule_series(seq, list(range(90)), FPS, 1.0)


def test_static_stance_settled_consistency_vs_dynamic_zero_event_split():
    cfg = FeedbackConfig()
    views = {v: _elbow_guard_sequence(v) for v in ("front", "side")}
    settled = np.arange(60, 67)
    pw_s = phase_windows(views["front"], "stance", "left", cfg)
    st_s, _, _, _ = shared_timeline(views, "stance", "left", cfg)
    ev_s = evaluate_series("stance", "left", views, cfg)
    for k in (("stance", "start"), ("stance", "end")):
        np.testing.assert_array_equal(pw_s[k], settled)
    for view in ("front", "side"):
        assert st_s[view][("stance", "start")].tolist() == settled.tolist()
        assert st_s[view][("stance", "end")].tolist() == settled.tolist()
        pw_r = ev_s["phaseWindows"][view]
        assert [(i["phase"], i["ranges"]) for i in pw_r] == [
            ("start", [[2.0, 2.2]]),
            ("end", [[2.0, 2.2]]),
        ]
    elbow = next(c for c in ev_s["checks"] if c["id"] == "stance:start:front:stance_elbow")
    assert elbow["status"] == "not_observed"

    pw_d = phase_windows(views["side"], "front_straight", "left", cfg)
    assert int(pw_d[("stance", "start")][-1]) < 27
    np.testing.assert_array_equal(pw_d[("stance", "end")], settled)
    for dyn in ("front_straight", "step_straight_combo"):
        st_d, diag_d, _, _ = shared_timeline(views, dyn, "left", cfg)
        assert diag_d["side"]["events"] == []
        for view in ("front", "side"):
            assert st_d[view][("stance", "start")].tolist() == pw_d[("stance", "start")].tolist()
            assert st_d[view][("stance", "end")].tolist() == settled.tolist()


# ---------------------------------------------------------------- Layer 5: 实时静止门控、单髋容错与常驻播报
def test_live_stillness_probe_single_hip_tolerance_and_practice_min_record():
    roi = (0.2, 0.1, 0.8, 0.95)
    # 侧身遮挡仅单髋可见仍在 ROI 内 -> present=True；双髋均遮挡 -> False
    one_hip = _pose_frame(hip_x=0.50)
    one_hip[24, 3] = 0.05
    assert hip_midpoint_in_roi(one_hip, roi) is True
    no_hip = one_hip.copy()
    no_hip[23, 3] = 0.05
    assert hip_midpoint_in_roi(no_hip, roi) is False

    # 进框走动时 still=False 阻止 enter_stable；停步站稳后满 enter_stable_s 触发；录制中移动不触发离场
    probe = PresenceStillnessProbe()
    cycle = PresenceRecordingCycle(
        PresenceGateConfig(enter_stable_s=0.8, empty_hold_s=2.0, min_record_s=3.0)
    )
    cycle.arm_enter(ignore_before=0.0)
    t = 0.0
    for step_x in (0.30, 0.36, 0.42, 0.48, 0.54):
        present, still = probe(_pose_frame(hip_x=step_x), roi)
        assert present is True
        assert cycle.update(present, t, still=still) == []
        t += 0.2
    # 停在 0.54 站稳 0.8s 以上
    events = []
    for _ in range(6):
        present, still = probe(_pose_frame(hip_x=0.54), roi)
        assert present is True and still is True
        events.extend(cycle.update(present, t, still=still))
        t += 0.2
    assert [e.kind for e in events] == ["enter_stable"]

    # 录制中大幅移动仍在框内（still=False）绝不触发 empty_stable
    cycle.recording_started(t)
    for k in range(20):
        t += 0.2
        present, still = probe(_pose_frame(hip_x=0.45 + 0.10 * (k % 2)), roi)
        assert present is True and still is False
        assert cycle.update(present, t, still=still) == []

    # 10Hz 持续慢走或原地转肩超过 0.8s 均不得触发 enter_stable
    def _assert_no_enter_10hz(frames: list[np.ndarray]) -> None:
        p = PresenceStillnessProbe()
        gate = PresenceGate(PresenceGateConfig(enter_stable_s=0.8))
        gate.begin_wait_enter()
        ev = []
        for k, fr in enumerate(frames):
            present, still = p(fr, roi)
            assert present is True
            t_cur = round(k * PRESENCE_INTERVAL_S, 3)
            ev.extend(gate.update(present, t_cur, mode="wait_enter", still=still))
        assert ev == []

    _assert_no_enter_10hz([_pose_frame(hip_x=0.30 + k * 0.010) for k in range(12)])
    turn = np.repeat(_pose_frame(hip_x=0.50)[None], 12, axis=0)
    turn[:, 11, 0] += np.arange(12) * 0.025
    turn[:, 12, 0] -= np.arange(12) * 0.025
    _assert_no_enter_10hz(list(turn))

    # 单侧交替遮挡跳变（左右零共同关节，含大幅跳变与同 x 切换）绝不得空真返回 still=True
    alt_probe = PresenceStillnessProbe()
    left_only = _pose_frame(hip_x=0.30)
    left_only[[12, 24, 26, 28], 3] = 0.0
    right_only = _pose_frame(hip_x=0.70)
    right_only[[11, 23, 25, 27], 3] = 0.0
    right_same_x = _pose_frame(hip_x=0.30)
    right_same_x[[11, 23, 25, 27], 3] = 0.0
    assert alt_probe(left_only, roi) == (True, True)
    assert alt_probe(right_only, roi) == (True, False)
    alt_probe.reset()
    assert alt_probe(left_only, roi) == (True, True)
    assert alt_probe(right_same_x, roi) == (True, False)

    # WorkflowHost.presence(..., still=False) 真实驱动 PracticeSession 与 ExamSession
    def _make_ports(started: list[str]):
        def noop(*_a, **_k):
            return None

        def start_segment(_payload, on_confirm):
            started.append("begin")
            seg = SimpleNamespace(segment_id="seg_h", directory=Path("seg_h"))
            on_confirm(seg, None)
            return seg

        occ, ann = SimpleNamespace(arm=noop, set_roi=noop), SimpleNamespace(announce=noop)
        rec = SimpleNamespace(
            start_segment=start_segment,
            **dict.fromkeys(("pause_segment", "resume_segment", "finish"), noop),
        )
        ui_keys = "lock_manual_record status alert show_result refresh_rows refresh".split()
        ui = SimpleNamespace(**dict.fromkeys(ui_keys, noop))
        return WorkflowPorts(recorder=rec, occupancy=occ, announcer=ann, ui=ui)

    # PracticeSession via WorkflowHost
    p_started: list[str] = []
    p_session = PracticeSession(lambda: {"studentId": "001"})
    assert p_session.presence.config.min_record_s == pytest.approx(3.0)
    p_host = WorkflowHost(ScorebookRegistry())
    p_host.activate(p_session, CommandExecutor(_make_ports(p_started), clock=lambda: 2.0))
    p_host.session_started("tok_p")
    p_host.dispatch("start", now=0.0, session_ready=True)
    p_host.presence("tok_p", True, 0.0, still=False)
    p_host.presence("tok_p", True, 1.0, still=False)
    assert p_session.phase == "waiting_enter" and p_started == []
    p_host.presence("tok_p", True, 1.2, still=True)
    p_host.presence("tok_p", True, 2.0, still=True)
    assert p_session.phase == "recording" and p_started == ["begin"]

    # ExamSession via WorkflowHost
    e_started: list[str] = []
    e_session = ExamSession()
    e_session.load_roster([ExamCandidate(order=1, student_id="001", name="张三")])
    e_host = WorkflowHost(ScorebookRegistry())
    e_host.activate(e_session, CommandExecutor(_make_ports(e_started), clock=lambda: 4.0))
    e_host.session_started("tok_e")
    e_host.dispatch("start_exam", now=0.0, run_id="run_still")
    e_host.dispatch("call_guard_elapsed", now=1.5)
    assert e_session.phase == "wait_enter"
    e_host.presence("tok_e", True, 1.6, still=False)
    e_host.presence("tok_e", True, 2.8, still=False)
    assert e_session.phase == "wait_enter" and e_started == []
    e_host.presence("tok_e", True, 3.0, still=True)
    e_host.presence("tok_e", True, 3.9, still=True)
    assert e_session.phase == "recording" and e_started == ["begin"]


def test_kick_and_step_windows_exclude_walkin_before_start_stance():
    # 前 20 帧进框走动 -> 21..49 站稳 -> 第 60~78 帧起腿踢击：pad_step:prepare 须从站稳之后起算
    n = 110
    lm = np.repeat(_pose_frame()[None], n, axis=0)
    for i in range(20):
        lm[i, [25, 26, 27, 28, 29, 30, 31, 32], 0] += (i - 20) * 0.012
    # 52..59 垫步后脚前移，60..76 前腿踢出收回
    lm[52:60, [28, 30, 32], 0] += np.linspace(0.0, 0.14, 8)[:, None]
    lm[60:, [28, 30, 32], 0] += 0.14
    kick_arc = np.sin(np.linspace(0.0, np.pi, 17))
    lm[60:77, [25, 27, 29, 31], 0] += (0.28 * kick_arc)[:, None]
    lm[60:77, [27, 29, 31], 1] -= (0.20 * kick_arc)[:, None]
    series = _build_series(lm)
    diag: dict = {}
    kick_wins = kick_combo_windows(series, "step_front_low_kick", "left", FeedbackConfig(), diag)
    assert ("stance", "start") in kick_wins and ("pad_step", "prepare") in kick_wins
    assert int(kick_wins[("stance", "start")][0]) >= 20
    assert int(kick_wins[("pad_step", "prepare")][0]) >= int(kick_wins[("stance", "start")][-1])

    assert step_combo_windows(series, "left", FeedbackConfig(), {})
    assert len(build_checks("stance", "left")) == 16
    res = evaluate_series("stance", "left", {"front": series, "side": series})
    assert res["status"] in {"completed", "partial"}


def test_step_front_low_kick_pad_pause_keeps_pre_pad_start_stance_and_detects_pause():
    """上步前低鞭腿垫步停顿（0.35/0.55/0.80s、进框走动、7 帧短站姿与抖动）正侧 stance:start 均不越界。"""
    cfg = FeedbackConfig(pose_variant="heavy")
    pad_all_pass = {
        "pad_step_missing": "pass",
        "pad_step_overtake": "pass",
        "pad_step_pause": "pass",
    }

    def _pad_states(jv: dict) -> dict[str, str]:
        return {c.code: c.state for c in jv["side"][0] if c.check_id.startswith("pad_step:")}

    cases = (
        (1, 0.35, "pass"),
        (2, 0.35, "pass"),
        (1, 0.55, "pass"),
        (2, 0.55, "pass"),
        (1, 0.80, "violation"),
        (2, 0.80, "violation"),
    )
    for n_kicks, pause, expect_pause in cases:
        views = {
            v: series_from_raw(
                *make_kick_sequence(stance="left", view=v, n_kicks=n_kicks, pad_pause_s=pause)
            )
            for v in ("front", "side")
        }
        wins, _, _, _ = shared_timeline(views, "step_front_low_kick", "left", cfg)
        # 垫步始于帧 25：正侧双路 stance:start 必须一致落在垫步之前（< 25）
        assert int(wins["front"][("stance", "start")][-1]) < 25
        assert int(wins["side"][("stance", "start")][-1]) < 25
        pad_jv = _pad_states(judge_views(views, "step_front_low_kick", "left", cfg))
        assert pad_jv["pad_step_missing"] == "pass" and pad_jv["pad_step_pause"] == expect_pause
        ev = evaluate_series("step_front_low_kick", "left", views, cfg)
        pad_ev = {c["code"]: c["status"] for c in ev["checks"] if c["segment"] == "pad_step"}
        assert pad_ev["pad_step_missing"] == "not_observed"
        assert pad_ev["pad_step_pause"] == (
            "candidate" if expect_pause == "violation" else "not_observed"
        )

    # 进框走动（0..19）+ 垫步前站稳（20..44）+ 垫步（45..59）+ 0.35s 停顿（60..69）+ 踢腿
    lm_f_base, mf_w = make_kick_sequence(stance="left", view="front", n_kicks=1, pad_pause_s=0.35)
    lm_s_base, ms_w = make_kick_sequence(stance="left", view="side", n_kicks=1, pad_pause_s=0.35)
    walk_n = 20
    walk_f = np.repeat(lm_f_base[:1], walk_n, axis=0)
    walk_s = np.repeat(lm_s_base[:1], walk_n, axis=0)
    shift = (np.arange(walk_n, dtype=np.float32) - walk_n)[:, None] * 0.012
    walk_f[:, 25:33, 0] += shift
    walk_s[:, 25:33, 0] += shift
    views_walk = {
        "front": series_from_raw(np.concatenate([walk_f, lm_f_base], axis=0), mf_w),
        "side": series_from_raw(np.concatenate([walk_s, lm_s_base], axis=0), ms_w),
    }
    wins_w, _, _, _ = shared_timeline(views_walk, "step_front_low_kick", "left", cfg)
    for view in ("front", "side"):
        start_w = wins_w[view][("stance", "start")]
        assert int(start_w[0]) >= walk_n and int(start_w[-1]) < walk_n + 25
    p_idx = wins_w["side"][("pad_step", "prepare")][0]
    assert int(p_idx) >= int(wins_w["side"][("stance", "start")][-1])
    assert _pad_states(judge_views(views_walk, "step_front_low_kick", "left", cfg)) == pad_all_pass

    # 边界回归 A/B：7 帧紧接垫步与 25 帧 ±0.025*torso 2 帧块抖动均不得清空正侧 stance:start
    for pause in (0.0, 0.35):
        lm_f0, mf0 = make_kick_sequence(stance="left", view="front", n_kicks=1, pad_pause_s=pause)
        lm_s0, ms0 = make_kick_sequence(stance="left", view="side", n_kicks=1, pad_pause_s=pause)
        trim = int(np.where(np.abs(lm_s0[:, 28, 0] - lm_s0[0, 28, 0]) > 1e-6)[0][0]) - 7
        lm_fa, lm_sa = lm_f0[trim:].copy(), lm_s0[trim:].copy()
        views_a = {
            "front": series_from_raw(lm_fa, {**mf0, "frame_indices": list(range(len(lm_fa)))}),
            "side": series_from_raw(lm_sa, {**ms0, "frame_indices": list(range(len(lm_sa)))}),
        }
        wins_a, _, _, _ = shared_timeline(views_a, "step_front_low_kick", "left", cfg)
        np.testing.assert_array_equal(wins_a["front"][("stance", "start")], np.arange(7))
        np.testing.assert_array_equal(wins_a["side"][("stance", "start")], np.arange(7))
        assert _pad_states(judge_views(views_a, "step_front_low_kick", "left", cfg)) == pad_all_pass

        lm_sb = lm_s0.copy()
        torso_b = float(abs(lm_sb[0, 12, 1] - lm_sb[0, 24, 1]))
        for i in range(25):
            lm_sb[i, 28, 0] += (1.0 if (i // 2) % 2 == 0 else -1.0) * 0.025 * torso_b
        base_v = {"front": series_from_raw(lm_f0, mf0), "side": series_from_raw(lm_s0, ms0)}
        jit_v = {"front": series_from_raw(lm_f0, mf0), "side": series_from_raw(lm_sb, ms0)}
        wins_b, _, _, _ = shared_timeline(jit_v, "step_front_low_kick", "left", cfg)
        assert int(wins_b["front"][("stance", "start")][-1]) < 25
        assert int(wins_b["side"][("stance", "start")][-1]) < 25
        jv_base = judge_views(base_v, "step_front_low_kick", "left", cfg)
        jv_jit = judge_views(jit_v, "step_front_low_kick", "left", cfg)
        for view in ("front", "side"):
            base_s = {
                c.check_id: c.state for c in jv_base[view][0] if "stance:start:" in c.check_id
            }
            jit_items = [c for c in jv_jit[view][0] if "stance:start:" in c.check_id]
            assert {c.check_id: c.state for c in jit_items} == base_s
            assert all(c.detail != "未找到该阶段" for c in jit_items)
