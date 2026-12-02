# -*- coding: utf-8 -*-
"""定型检查收敛选窗、尾窗聚合、静态裁剪、代表帧择优与实时站稳门控的五层端到端回归测试。"""

from __future__ import annotations

import io
from pathlib import Path
import threading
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
    phase_windows,
    rule_profile,
    rule_series,
)
from core.evaluation.action_catalog import action_definition
from core.evaluation.kick_phases import kick_combo_windows
from core.evaluation.measures.feet import measure_rear_foot_overtake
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
from core.foundation.tasks import CancelToken
from core.live import LiveControls, PresenceSample, PresenceSampler
from core.live import presence as live_presence_mod
from core.media import CapturedFrame, PRIMARY
from core.recording import FinishedSegment, SegmentMeta, SegmentRef
from core.reporting import build_report_model, select_evidence
from core.workflows import (
    Announcer,
    CommandExecutor,
    ExamClipStep,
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
    lm[11, :2] = (hip_x - 0.06, 0.30)
    lm[12, :2] = (hip_x + 0.06, 0.30)
    lm[13, :2] = (hip_x - 0.08, 0.44)
    lm[14, :2] = (hip_x + 0.08, 0.44)
    lm[15, :2] = (hip_x - 0.04, front_wrist_y)
    lm[16, :2] = (hip_x + 0.04, rear_wrist_y)
    lm[23, :2] = (hip_x - 0.05, 0.60)
    lm[24, :2] = (hip_x + 0.05, 0.60)
    lm[25, :2] = (hip_x - 0.06, 0.76)
    lm[26, :2] = (hip_x + 0.06, 0.76)
    lm[27, :2] = (hip_x - 0.08 + ankle_dx, 0.92)
    lm[28, :2] = (hip_x + 0.08 + ankle_dx, 0.92)
    lm[29, :2] = (hip_x - 0.09 + ankle_dx, 0.93)
    lm[30, :2] = (hip_x + 0.07 + ankle_dx, 0.93)
    lm[31, :2] = (hip_x - 0.05 + ankle_dx, 0.93)
    lm[32, :2] = (hip_x + 0.11 + ankle_dx, 0.93)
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
    times = np.arange(40, dtype=float) / FPS
    cfg = FeedbackConfig()
    # 平滑起动：帧 10 仍低于 fall，11/12 爬升，13 越过 rise；应回溯至起动帧 11，不吞长悬停
    sig = np.zeros(40, dtype=float)
    sig[11], sig[12], sig[13], sig[14], sig[15], sig[16] = 0.15, 0.24, 0.35, 0.45, 0.25, 0.05
    ev = excursion_events(
        sig,
        times,
        np.arange(5),
        cfg,
        rise=0.30,
        fall=0.12,
        policy=EventPolicy(start_at_rest=True, max_onset_seconds=0.20),
    )
    assert len(ev) == 1 and ev[0].start == 11 and ev[0].peak == 14 and ev[0].end == 16

    # 长悬停（0.5s > 0.20s）：回溯受 max_onset_seconds 截断，不吞掉 0.5s 悬停
    sig_hover = np.zeros(40, dtype=float)
    sig_hover[5:22] = 0.18
    sig_hover[22:26] = [0.35, 0.45, 0.20, 0.05]
    ev_hover = excursion_events(
        sig_hover,
        times,
        np.arange(4),
        cfg,
        rise=0.30,
        fall=0.12,
        policy=EventPolicy(start_at_rest=True, max_onset_seconds=0.20),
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
    # 10 帧窗口：前 5 帧过渡违规、后 5 帧已收敛达标 -> 启用 settled_tail=0.5 应判 pass
    lm = np.zeros((10, 33, 4), dtype=float)
    mask = np.ones((10, 33), dtype=bool)
    bad_transition = np.array([True] * 5 + [False] * 5)

    def check_transition(_lm, _m, _b, _bm, _ctx):
        return (
            bad_transition.copy(),
            np.ones(10, dtype=bool),
            {"测试值": (np.arange(10, dtype=float), "单位")},
        )

    spec_tail = RuleSpec(
        "tail_ok",
        "尾窗收敛",
        check_transition,
        (11,),
        "front",
        "stance:start",
        PhaseVerdict(3, 0.6, 0.3, settled_tail=0.5),
    )
    ctx = RuleContext(
        "front", "stance", phase_windows={"stance:start": np.arange(10)}, baseline=np.arange(3)
    )
    out_pass = evaluate_rules(lm, mask, RuleProfile("p", (spec_tail,)), context=ctx)[0]
    assert out_pass.state == "pass" and out_pass.violation_ratio == 0.0

    # 后 5 帧尾部仍违规 -> 判 violation，且证据帧只落在尾部 [5..9]
    bad_tail = np.array([False] * 5 + [True] * 5)
    spec_bad = RuleSpec(
        "tail_bad",
        "尾窗未收敛",
        lambda *_a: (bad_tail.copy(), np.ones(10, dtype=bool), {}),
        (11,),
        "front",
        "stance:start",
        PhaseVerdict(3, 0.6, 0.3, settled_tail=0.5),
    )
    out_bad = evaluate_rules(lm, mask, RuleProfile("p", (spec_bad,)), context=ctx)[0]
    assert out_bad.state == "violation" and out_bad.violation_ratio == 1.0
    assert all(frame >= 5 for frame in out_bad.evidence_frames)

    # 多次实例中任一次有效帧不足且无违规 -> 退回 unable（绝不伪造 pass）
    valid_partial = np.array([True] * 5 + [False] * 5)
    spec_inst = RuleSpec(
        "tail_inst",
        "多实例尾窗",
        lambda *_a: (np.zeros(10, dtype=bool), valid_partial.copy(), {}),
        (11,),
        "front",
        "rear_straight:recovered",
        PhaseVerdict(3, 0.6, 0.3, settled_tail=0.5),
    )
    ctx_inst = RuleContext(
        "front",
        "rear_straight",
        phase_windows={"rear_straight:recovered": np.arange(10)},
        phase_instances={"rear_straight:recovered": ((1, np.arange(5)), (2, np.arange(5, 10)))},
        baseline=np.arange(3),
    )
    out_unable = evaluate_rules(lm, mask, RuleProfile("p", (spec_inst,)), context=ctx_inst)[0]
    assert out_unable.state == "unable"


def test_phase_bindings_and_single_frame_veto_removal_and_overtake_and_unrecovered():
    all_ids = {c["id"] for c in catalog_checks("left")}
    assert len(all_ids) == 144
    for removed in (
        "front_straight:motion:front:shoulder_level",
        "rear_straight:motion:front:guard_jaw",
        "rear_hook:motion:front:guard_jaw",
        "front_low_kick:motion:front:foot_flexed",
        "rear_low_kick:motion:rear:foot_flexed",
    ):
        assert removed not in all_ids
    for kept in (
        "front_straight:finish:front:shoulder_level",
        "rear_straight:finish:front:guard_jaw",
        "rear_hook:finish:front:guard_jaw",
        "front_low_kick:finish:front:foot_flexed",
        "rear_low_kick:finish:rear:foot_flexed",
    ):
        assert kept in all_ids

    # head_down / body_lean / 踢腿 guard_back 已取消 0.01 单帧否决，恢复标准 trigger_ratio=0.30
    cfg = FeedbackConfig()
    kick_specs = {s.code: s for s in rule_profile("front_low_kick", "left", cfg).rules}
    assert kick_specs[
        "front_low_kick:motion::head_down"
    ].aggregation.trigger_ratio == pytest.approx(0.30)
    assert kick_specs[
        "front_low_kick:motion::body_lean"
    ].aggregation.trigger_ratio == pytest.approx(0.30)
    assert kick_specs[
        "front_low_kick:motion:rear:guard_back"
    ].aggregation.trigger_ratio == pytest.approx(0.30)

    # 实战式与 punch_recover 声明 settled_tail=0.5
    rear_specs = {s.code: s for s in rule_profile("rear_straight", "left", cfg).rules}
    assert rear_specs["stance:start:front:stance_elbow"].aggregation.settled_tail == pytest.approx(
        0.5
    )
    assert rear_specs[
        "rear_straight:recovered:rear:punch_recover"
    ].aggregation.settled_tail == pytest.approx(0.5)

    # measure_rear_foot_overtake 已移除 peak_median
    lm = np.repeat(_pose_frame()[None], 15, axis=0)
    with pytest.raises(ValueError, match="不支持的后脚越前聚合模式"):
        measure_rear_foot_overtake(lm, np.ones((15, 33), bool), 28, 27, mode="peak_median")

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

    # build_segment_plan 对纯静态实战式考试自动下发 ExamClipStep(is_static=True)，动态/混合为 False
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
    dyn_plan = _plan_for(("front_straight",))
    assert isinstance(static_plan.steps[0], ExamClipStep) and static_plan.steps[0].is_static is True
    assert isinstance(dyn_plan.steps[0], ExamClipStep) and dyn_plan.steps[0].is_static is False


# ---------------------------------------------------------------- Layer 4: 代表证据帧择优
def test_engine_and_selection_pick_peak_deviation_frame_over_entry_edge():
    # 模拟动作过程 8 帧：前 2 帧正常 (0.1)，3..7 帧违规，第 6 帧偏离峰值最大 (0.9)
    vals = np.array([0.1, 0.1, 0.35, 0.50, 0.65, 0.90, 0.45, 0.40])
    bad = vals > 0.30
    spec = RuleSpec(
        "peak_rule",
        "峰值偏离测试",
        lambda *_a: (bad.copy(), np.ones(8, dtype=bool), {"偏离度": (vals.copy(), "单位")}),
        (11,),
        "side",
        "front_straight:motion",
        PhaseVerdict(3, 0.5, 0.3),
    )
    outcome = evaluate_rules(
        np.zeros((8, 33, 4)),
        np.ones((8, 33), dtype=bool),
        RuleProfile("p", (spec,)),
        context=RuleContext(
            "side",
            "front_straight",
            phase_windows={"front_straight:motion": np.arange(8)},
            baseline=np.arange(3),
        ),
    )[0]
    assert outcome.state == "violation"
    rep_items = [item for item in outcome.evidence_instances if item.representative]
    assert len(rep_items) == 1 and rep_items[0].frame == 5  # 峰值 0.90 帧而非起始边缘帧 2

    # L4 select_evidence 应把 representative=True 的帧排在首位，而不是 observed[0]
    record = {
        "id": "r" * 32,
        "action": "front_straight",
        "stance": "left",
        "result": {
            "schemaVersion": 1,
            "checks": [
                {
                    "id": "front_straight:motion:rear:guard_elbow",
                    "segment": "front_straight",
                    "phase": "motion",
                    "phaseLabel": "动作过程",
                    "code": "guard_elbow",
                    "name": "抬肘",
                    "bodyPart": "后手",
                    "status": "candidate",
                    "review": "pending",
                    "reason": "疑似问题",
                    "evidence": ["side:2", "side:5", "side:7"],
                    "evidenceDetails": [
                        {
                            "ref": f"side:{f}",
                            "checkId": "front_straight:motion:rear:guard_elbow",
                            "phase": "motion",
                            "phaseLabel": "动作过程",
                            "view": "side",
                            "highlightJoints": [12, 14, 16],
                            "purpose": "violation",
                            "weight": 1.0,
                            **({"representative": True} if f == 5 else {}),
                        }
                        for f in (2, 5, 7)
                    ],
                }
            ],
            "evidence": [
                {"id": f"side:{f}", "view": "side", "frame": f, "timeSeconds": f / 30.0}
                for f in (2, 5, 7)
            ],
        },
    }
    model = build_report_model(record)
    picked = select_evidence(model.all_checks[0], model.evidence_catalog)
    assert picked[0].ref == "side:5"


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

    # PracticeSession 默认共享 3s 最短录制时长，且等待进场受 still 门控
    session = PracticeSession(lambda: {"studentId": "001"})
    assert session.presence.config.min_record_s == pytest.approx(3.0)
    session.handle("start", now=0.0, session_ready=True)
    assert session.handle("presence", present=True, now=0.0, still=False) == []
    assert session.handle("presence", present=True, now=1.0, still=False) == []
    assert session.phase == "waiting_enter"
    session.handle("presence", present=True, now=1.2, still=True)
    cmds = session.handle("presence", present=True, now=2.0, still=True)
    assert [c.kind for c in cmds] == ["BEGIN_SEGMENT"]

    # WorkflowHost 透传 still，且不传时保持向后兼容
    host = WorkflowHost(ScorebookRegistry())
    assert host.active is None
    gate = PresenceGate(PresenceGateConfig(enter_stable_s=0.8))
    gate.begin_wait_enter()
    assert gate.update(True, 0.0, mode="wait_enter", still=True) == []
    assert gate.update(True, 0.5, mode="wait_enter", still=False) == []
    assert gate.update(True, 1.0, mode="wait_enter", still=True) == []
    assert [e.kind for e in gate.update(True, 1.8, mode="wait_enter", still=True)] == [
        "enter_stable"
    ]


def test_presence_sampler_emits_still_and_resets_probe_on_rearm(monkeypatch):
    resets = 0
    calls = 0

    class _Probe:
        def __call__(self, _pose, _roi):
            nonlocal calls
            calls += 1
            return True, calls >= 2

        def reset(self):
            nonlocal resets
            resets += 1

    class _FakeEngine:
        def infer(self, _img, *, timestamp_ms=None):
            return _pose_frame(), []

        def close(self):
            pass

    monkeypatch.setattr(live_presence_mod, "create_engine", lambda *_a, **_k: _FakeEngine())
    controls = LiveControls()
    controls.arm_occupancy("practice", True)
    seq_counter = 0

    def latest(role):
        nonlocal seq_counter
        if role != PRIMARY:
            return None
        seq_counter += 1
        return CapturedFrame(
            role=PRIMARY,
            bgr=np.zeros((8, 8, 3), dtype=np.uint8),
            captured_at_ns=seq_counter * 1_000_000_000,
            seq=seq_counter,
            generation=1,
        )

    feed = SimpleNamespace(latest=latest)
    token = CancelToken()
    emitted: list[PresenceSample] = []

    def emit(kind, payload):
        assert kind == "presence"
        emitted.append(payload)
        if len(emitted) == 1:
            controls.set_roi((0.25, 0.1, 0.75, 0.9))
        elif len(emitted) >= 2:
            token.cancel("done")

    sampler = PresenceSampler(_Probe(), interval_s=0.0)
    sampler.run(token, feed, controls, emit)
    assert len(emitted) == 2
    assert emitted[0].present is True and emitted[0].still is False
    assert emitted[1].present is True and emitted[1].still is True
    assert resets >= 2


def test_announcer_windows_persistent_worker_reuses_single_process(monkeypatch):
    from core.workflows import announcer as announcer_mod

    written: list[str] = []
    spawned: list[list[str]] = []
    done = threading.Event()

    class _FakeStdin(io.StringIO):
        def write(self, s: str) -> int:
            written.append(s)
            if len(written) >= 2:
                done.set()
            return super().write(s)

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _FakeStdin()
            self.closed = False
            self.terminated = False

        def poll(self):
            return 0 if self.closed else None

        def wait(self, timeout=None):
            self.closed = True
            return 0

        def terminate(self):
            self.terminated = True
            self.closed = True

    procs: list[_FakeProc] = []

    def fake_popen(cmd, **_kw):
        spawned.append(cmd)
        proc = _FakeProc()
        procs.append(proc)
        return proc

    monkeypatch.setattr(announcer_mod.sys, "platform", "win32")
    monkeypatch.setattr(announcer_mod.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(announcer_mod.subprocess, "Popen", fake_popen)

    speaker = Announcer()
    try:
        speaker.announce("开始")
        speaker.announce("结束")
        assert done.wait(timeout=3.0)
    finally:
        speaker.close()

    assert len(spawned) == 1  # 只预热启动一次常驻 PowerShell，不再逐句冷启动
    assert written == ["开始\n", "结束\n"]
    assert procs[0].closed is True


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


def test_practice_session_command_executor_min_record_clock_timeline():
    """无头验证 PracticeSession + CommandExecutor 同步确认时钟与 3s 最短录制保护时序。"""
    clock = [110.0]
    state = {"rec": "idle"}
    spoken: list[str] = []

    def noop(*_a, **_k):
        return None

    def start_segment(_payload, on_confirm):
        state["rec"] = "recording"
        seg = SimpleNamespace(segment_id="seg_1", directory=Path("seg_1"))
        on_confirm(seg, None)
        return seg

    ports = WorkflowPorts(
        recorder=SimpleNamespace(
            start_segment=start_segment,
            pause_segment=noop,
            resume_segment=noop,
            finish=lambda *, discard: state.__setitem__("rec", "idle"),
        ),
        occupancy=SimpleNamespace(arm=noop, set_roi=noop),
        announcer=SimpleNamespace(announce=spoken.append),
        ui=SimpleNamespace(
            lock_manual_record=noop,
            status=noop,
            alert=noop,
            show_result=noop,
            refresh_rows=noop,
            refresh=noop,
        ),
    )
    session = PracticeSession(lambda: {"studentId": "001"})
    executor = CommandExecutor(ports, clock=lambda: clock[0])
    executor.dispatch(session, "start", now=clock[0], session_ready=True, roi=(0.3, 0.2, 0.7, 0.9))
    executor.dispatch(session, "presence", present=True, now=110.0, still=True)
    clock[0] = 110.9
    executor.dispatch(session, "presence", present=True, now=110.9, still=True)
    assert state["rec"] == "recording" and spoken == ["开始"]

    # 111.0 离场 -> 113.0 满 2s 空场但仅录 2.1s（< 3.0s），保护期阻止提前停录
    executor.dispatch(session, "presence", present=False, now=111.0, still=True)
    executor.dispatch(session, "presence", present=False, now=113.0, still=True)
    assert state["rec"] == "recording" and spoken == ["开始"]

    # 113.9 满 3.0s 保护期后正常停录并播报结束
    executor.dispatch(session, "presence", present=False, now=113.9, still=True)
    assert state["rec"] == "idle" and spoken == ["开始", "结束"]


def test_announcer_windows_close_never_falls_back_and_uses_utf8_stream_reader(monkeypatch):
    from core.workflows import announcer as announcer_mod

    spawned: list[list[str]] = []
    fallback_calls: list[str] = []
    fallback_done = threading.Event()
    writing = threading.Event()
    stdin_closed = threading.Event()

    def fake_fallback(text: str) -> None:
        fallback_calls.append(text)
        fallback_done.set()

    monkeypatch.setattr(announcer_mod.sys, "platform", "win32")
    monkeypatch.setattr(announcer_mod.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(announcer_mod, "_default_windows_speak", fake_fallback)

    # 场景 1：close() 与 write() 竞态关闭 stdin，已关闭态绝不拉起 60s 阻塞回退
    class _RacingStdin:
        def write(self, _s: str) -> int:
            writing.set()
            stdin_closed.wait(timeout=2.0)
            raise ValueError("I/O operation on closed file")

        def flush(self) -> None:
            pass

        def close(self) -> None:
            stdin_closed.set()

    class _FakeProc:
        def __init__(self, stdin_obj) -> None:
            self.stdin = stdin_obj

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

    def fake_popen_racing(cmd, **_kw):
        spawned.append(cmd)
        return _FakeProc(_RacingStdin())

    monkeypatch.setattr(announcer_mod.subprocess, "Popen", fake_popen_racing)
    speaker = Announcer()
    speaker.announce("开始")
    assert writing.wait(timeout=2.0)
    speaker.close()
    assert fallback_calls == []
    script = " ".join(spawned[0])
    assert "InputEncoding" not in script
    assert (
        "OpenStandardInput" in script and "StreamReader" in script and "Encoding]::UTF8" in script
    )

    # 场景 2：未关闭时子进程意外断管（BrokenPipeError），正常回退一次单次播报
    class _BrokenStdin:
        def write(self, _s: str) -> int:
            raise BrokenPipeError("broken pipe")

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        announcer_mod.subprocess, "Popen", lambda *_a, **_kw: _FakeProc(_BrokenStdin())
    )
    speaker2 = Announcer()
    try:
        speaker2.announce("结束")
        assert fallback_done.wait(timeout=2.0)
    finally:
        speaker2.close()
    assert fallback_calls == ["结束"]
