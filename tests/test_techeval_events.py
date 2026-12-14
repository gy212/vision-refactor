# -*- coding: utf-8 -*-
"""侧面出拳与回收事件相邻有效帧契约回归测试（Issue #102）。"""

from __future__ import annotations

import numpy as np
import pytest

from core.evaluation.techeval import (
    eval_cog_side_prefer_punch_windows,
    eval_force_sequence,
    eval_retract_speed_side,
    eval_wrist_angle,
    evaluate_arrays,
)
from core.evaluation.techeval.events import detect_extension_events, detect_retract_events_side
from core.pose import (
    L_ANKLE,
    L_ELBOW,
    L_FOOT_INDEX,
    L_HEEL,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ANKLE,
    R_ELBOW,
    R_FOOT_INDEX,
    R_HEEL,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    R_WRIST,
    derive_valid_mask,
)

FPS = 30.0
_LEFT_ARM = (L_SHOULDER, L_ELBOW, L_WRIST)
_RIGHT_ARM = (R_SHOULDER, R_ELBOW, R_WRIST)
_FACE_INDICES = (0, 7, 8, 9, 10)


def _arm_indices(arm: str) -> tuple[int, int, int]:
    return _LEFT_ARM if arm.upper() == "L" else _RIGHT_ARM


def _make_cycle(
    *,
    arm: str = "L",
    ext_frames: int = 13,
    total_frames: int = 20,
    facing: float = 1.0,
    with_legs: bool = False,
) -> np.ndarray:
    """构造单轮侧面出拳合成序列：前 ``ext_frames`` 帧伸直前伸，其余帧弯肘回收。"""
    p = np.zeros((total_frames, 33, 4), dtype=np.float32)
    p[:, :, :2] = 0.5
    p[:, :, 3] = 1.0

    # 面朝方向：facing > 0 朝右（鼻在髋右），facing < 0 朝左（鼻在髋左）。
    hip_x = 0.47
    p[:, [L_HIP, R_HIP], :2] = (hip_x, 0.60)
    p[:, NOSE, :2] = (hip_x + 0.17 * facing, 0.16)

    sh, el, wr = _arm_indices(arm)
    other = _RIGHT_ARM if arm.upper() == "L" else _LEFT_ARM
    p[:, list(other), 3] = 0.0

    sh_x = 0.42 if facing > 0 else 0.58
    p[:, sh, :2] = (sh_x, 0.30)
    p[:, el, :2] = (sh_x + 0.13 * facing, 0.30)
    # 回收态：腕向肩收回，肘角约 22.7° <= 45°。
    p[:, wr, :2] = (sh_x + 0.035 * facing, 0.26)
    # 伸展态：肩肘腕共线前伸，肘角 180° >= 160° 且朝向前伸 dx = 0.27 >= 0.02。
    p[:ext_frames, wr, :2] = (sh_x + 0.27 * facing, 0.30)

    if with_legs:
        # 居中站姿（膝盖投影落在前脚中部），确保侧面重心评估可判定。
        p[:, L_HIP, :2] = (hip_x + 0.03 * facing, 0.55)
        p[:, L_KNEE, :2] = (hip_x + 0.10 * facing, 0.70)
        p[:, L_ANKLE, :2] = (hip_x + 0.10 * facing, 0.85)
        p[:, L_HEEL, :2] = (hip_x + 0.05 * facing, 0.86)
        p[:, L_FOOT_INDEX, :2] = (hip_x + 0.15 * facing, 0.86)

        p[:, R_HIP, :2] = (hip_x - 0.03 * facing, 0.55)
        p[:, R_KNEE, :2] = (hip_x - 0.10 * facing, 0.70)
        p[:, R_ANKLE, :2] = (hip_x - 0.08 * facing, 0.85)
        p[:, R_HEEL, :2] = (hip_x - 0.12 * facing, 0.86)
        p[:, R_FOOT_INDEX, :2] = (hip_x - 0.04 * facing, 0.86)

    return p


def _assert_retract_event_invariants(
    events: list[dict],
    landmarks: np.ndarray,
    *,
    fps: float = FPS,
    valid_mask: np.ndarray | None = None,
) -> None:
    """独立核对事件不变量：起止帧及各自相邻确认帧均有效且坐标有限，未闭环事件无虚假时长。"""
    mask = (
        derive_valid_mask(landmarks) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    )
    n = int(landmarks.shape[0])
    for ev in events:
        joints = list(_arm_indices(ev["arm"]))
        start = ev["start"]
        assert isinstance(start, int) and 0 <= start < n - 1
        assert bool(mask[start, joints].all()), f"无效起点帧 start={start}"
        assert bool(mask[start + 1, joints].all()), f"起点相邻帧无效 start+1={start + 1}"
        assert bool(np.isfinite(landmarks[start : start + 2, joints, :2]).all())

        end = ev["end"]
        if end is None:
            assert ev["duration_sec"] is None
            assert ev["slow"] is True
        else:
            assert isinstance(end, int) and start < end < n - 1
            assert bool(mask[end, joints].all()), f"无效终点帧 end={end}"
            assert bool(mask[end + 1, joints].all()), f"终点相邻帧无效 end+1={end + 1}"
            assert bool(np.isfinite(landmarks[end : end + 2, joints, :2]).all())
            assert ev["duration_sec"] == pytest.approx((end - start) / fps, abs=1e-6)


# --------------------------------------------------------------------------- #
# 1) Issue #102 核心四场景对照（slow / normal / gap / absent）
# --------------------------------------------------------------------------- #
def test_issue102_repro_four_modes():
    expected = {
        "slow": ("不合格", 4, [(0, 13), (20, 33), (40, 53), (60, 73)], 13 / FPS),
        "normal": ("合格", 4, [(0, 3), (20, 23), (40, 43), (60, 63)], 3 / FPS),
        "gap": ("无法判定", 0, [], None),
        "absent": ("无法判定", 0, [], None),
    }

    for mode, (exp_status, exp_cnt, exp_spans, exp_dur) in expected.items():
        p = _make_cycle(ext_frames=3 if mode == "normal" else 13)
        if mode == "gap":
            p[1:12, L_ELBOW, 3] = 0.0
        elif mode == "absent":
            p[:, L_ELBOW, 3] = 0.0
        x = np.tile(p, (4, 1, 1))

        r = eval_retract_speed_side(x, fps=FPS)
        v = evaluate_arrays(
            x,
            np.zeros(len(x), dtype=np.float32),
            {"fps": FPS},
            pose_variant="heavy",
            stance="left",
            view_hint="side",
            keep_detail=True,
        )
        events = r.detail["events"]
        _assert_retract_event_invariants(events, x)

        assert r.status == exp_status
        assert v.retract_speed.status == exp_status
        assert len(events) == exp_cnt
        assert [(e["start"], e["end"]) for e in events] == exp_spans
        if exp_dur is not None:
            for e in events:
                assert e["duration_sec"] == pytest.approx(exp_dur, abs=1e-6)


# --------------------------------------------------------------------------- #
# 2) 伸展侧 1 帧缺口：孤立点不合成，缺口后的连续有效对记真实起点
# --------------------------------------------------------------------------- #
def test_extension_side_single_frame_gap_rejects_isolated_and_records_real_start():
    # 场景 A：第 0 帧与第 2 帧孤立伸展，中间第 1 帧不可见 → 绝不回填无效第 1 帧。
    isolated = _make_cycle(ext_frames=3)
    isolated[1, L_ELBOW, 3] = 0.0
    x_iso = np.tile(isolated, (4, 1, 1))
    r_iso = eval_retract_speed_side(x_iso, fps=FPS)
    assert r_iso.status == "无法判定"
    assert r_iso.detail["events"] == []

    # 场景 B：第 1 帧不可见，但第 2–12 帧连续有效伸展 → 真实起点必须是 2（非 1）。
    recovered = _make_cycle(ext_frames=13)
    recovered[1, L_ELBOW, 3] = 0.0
    x_rec = np.tile(recovered, (4, 1, 1))
    r_rec = eval_retract_speed_side(x_rec, fps=FPS)
    events = r_rec.detail["events"]
    _assert_retract_event_invariants(events, x_rec)
    assert r_rec.status == "不合格"
    assert [(e["start"], e["end"]) for e in events] == [(2, 13), (22, 33), (42, 53), (62, 73)]
    for e in events:
        assert e["duration_sec"] == pytest.approx(11 / FPS, abs=1e-6)


# --------------------------------------------------------------------------- #
# 3) 回收侧 1 帧缺口、多帧缺口（Issue #102 第 4–10 帧）与仅剩孤立点
# --------------------------------------------------------------------------- #
def test_retraction_side_single_and_multi_frame_gaps_never_land_on_invalid():
    # 1 帧缺口：第 4 帧不可见，第 3 帧孤立回收不与第 5 帧凑对；真实终点落到有效第 5 帧（由 5,6 确认）。
    gap1 = _make_cycle(ext_frames=3)
    gap1[4, L_ELBOW, 3] = 0.0
    x1 = np.tile(gap1, (4, 1, 1))
    r1 = eval_retract_speed_side(x1, fps=FPS)
    ev1 = r1.detail["events"]
    _assert_retract_event_invariants(ev1, x1)
    assert [(e["start"], e["end"]) for e in ev1] == [(0, 5), (20, 25), (40, 45), (60, 65)]
    assert r1.status == "合格"

    # 长缺口（Issue #102 同级反例）：第 4–10 帧不可见，第 11–19 帧有效回收 → 终点必须落到有效第 11 帧（非无效第 10 帧）。
    gap_multi = _make_cycle(ext_frames=3)
    gap_multi[4:11, L_ELBOW, 3] = 0.0
    x_multi = np.tile(gap_multi, (4, 1, 1))
    r_multi = eval_retract_speed_side(x_multi, fps=FPS)
    ev_multi = r_multi.detail["events"]
    _assert_retract_event_invariants(ev_multi, x_multi)
    assert [(e["start"], e["end"]) for e in ev_multi] == [(0, 11), (20, 31), (40, 51), (60, 71)]
    assert r_multi.status == "不合格"
    for e in ev_multi:
        assert e["duration_sec"] == pytest.approx(11 / FPS, abs=1e-6)


def test_retraction_side_isolated_observations_without_adjacent_pair_cannot_pass():
    # 20 帧单轮：0–2 有效伸展，3 孤立回收，4–10 不可见，11 孤立回收，12–19 不可见 → 无连续有效回收对。
    p20 = _make_cycle(ext_frames=3, total_frames=20)
    p20[4:11, L_ELBOW, 3] = 0.0
    p20[12:, L_ELBOW, 3] = 0.0
    r20 = eval_retract_speed_side(p20, fps=FPS, min_punches=1)
    _assert_retract_event_invariants(r20.detail["events"], p20)
    assert r20.status == "不合格"
    assert r20.detail["events"] == [
        {"arm": "L", "start": 0, "end": None, "duration_sec": None, "slow": True}
    ]

    # 6 帧短片段片尾对抗：0–2 伸展，3 孤立回收，4 不可见，5 孤立回收（片尾）→ 不能把第 5 帧当 0.167s 合格。
    p6 = _make_cycle(ext_frames=3, total_frames=6)
    p6[4, L_ELBOW, 3] = 0.0
    r6 = eval_retract_speed_side(p6, fps=FPS, min_punches=1)
    _assert_retract_event_invariants(r6.detail["events"], p6)
    assert r6.status == "不合格"
    assert r6.detail["events"] == [
        {"arm": "L", "start": 0, "end": None, "duration_sec": None, "slow": True}
    ]


# --------------------------------------------------------------------------- #
# 4) 有效伸展对与有效回收对之间存在缺口：保持原始时间轴不压缩，超时记慢回收
# --------------------------------------------------------------------------- #
def test_mid_punch_gap_preserves_original_timeline_and_timeout():
    # 窗内缺口：0,1 有效伸展，2–5 遮挡，6–19 有效回收 → 原始时长 (6 - 0)/30 = 0.200s（绝不压缩为 2/30）。
    mid_fast = _make_cycle(ext_frames=2, total_frames=20)
    mid_fast[2:6, L_ELBOW, 3] = 0.0
    x_fast = np.tile(mid_fast, (4, 1, 1))
    r_fast = eval_retract_speed_side(x_fast, fps=FPS)
    _assert_retract_event_invariants(r_fast.detail["events"], x_fast)
    assert [(e["start"], e["end"]) for e in r_fast.detail["events"]] == [
        (0, 6),
        (20, 26),
        (40, 46),
        (60, 66),
    ]
    assert r_fast.status == "合格"

    # 窗内长缺口：0,1 有效伸展，2–12 遮挡，13–19 有效回收 → 原始时长 13/30 = 0.433s，慢回收不合格。
    mid_slow = _make_cycle(ext_frames=2, total_frames=20)
    mid_slow[2:13, L_ELBOW, 3] = 0.0
    x_slow = np.tile(mid_slow, (4, 1, 1))
    r_slow = eval_retract_speed_side(x_slow, fps=FPS)
    _assert_retract_event_invariants(r_slow.detail["events"], x_slow)
    assert [(e["start"], e["end"]) for e in r_slow.detail["events"]] == [
        (0, 13),
        (20, 33),
        (40, 53),
        (60, 73),
    ]
    assert r_slow.status == "不合格"

    # 精确 max_window_frames=30 边界：29,30 帧有效回收（30 - 0 == 30）仍命中；30,31 帧回收（31 - 0 > 30）按超时处理。
    at_limit = _make_cycle(ext_frames=2, total_frames=35)
    at_limit[2:29, L_ELBOW, 3] = 0.0
    r_lim = eval_retract_speed_side(at_limit, fps=FPS, min_punches=1)
    _assert_retract_event_invariants(r_lim.detail["events"], at_limit)
    assert [(e["start"], e["end"]) for e in r_lim.detail["events"]] == [(0, 29)]
    assert r_lim.detail["events"][0]["duration_sec"] == pytest.approx(29 / FPS, abs=1e-6)

    over_limit = _make_cycle(ext_frames=2, total_frames=35)
    over_limit[2:30, L_ELBOW, 3] = 0.0
    r_over = eval_retract_speed_side(over_limit, fps=FPS, min_punches=1)
    _assert_retract_event_invariants(r_over.detail["events"], over_limit)
    assert r_over.detail["events"] == [
        {"arm": "L", "start": 0, "end": None, "duration_sec": None, "slow": True}
    ]

    # 超出 max_window_sec（30 帧）的缺口：0,1 有效伸展，2–35 遮挡，36–40 有效回收 → 超时记 end=None, slow=True。
    timeout_seq = _make_cycle(ext_frames=2, total_frames=42)
    timeout_seq[2:36, L_ELBOW, 3] = 0.0
    r_to = eval_retract_speed_side(timeout_seq, fps=FPS, min_punches=1)
    _assert_retract_event_invariants(r_to.detail["events"], timeout_seq)
    assert r_to.status == "不合格"
    assert r_to.detail["events"] == [
        {"arm": "L", "start": 0, "end": None, "duration_sec": None, "slow": True}
    ]


def test_alternating_every_other_frame_occluded_yields_zero_events():
    """奇偶交替遮挡时不存在任何相邻有效帧对，伸展与回收状态机都必须产出零事件。"""
    x = np.tile(_make_cycle(ext_frames=13), (4, 1, 1))
    x[1::2, L_ELBOW, 3] = 0.0
    assert eval_retract_speed_side(x, fps=FPS).status == "无法判定"
    assert eval_retract_speed_side(x, fps=FPS).detail["events"] == []
    assert detect_extension_events(x, fps=FPS) == []


# --------------------------------------------------------------------------- #
# 5) 左右手对称性、朝左视角与双臂同场隔离
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("arm", ["L", "R"])
@pytest.mark.parametrize("facing", [1.0, -1.0])
def test_left_and_right_arms_both_facings_share_exact_adjacency_rule(arm, facing):
    elbow = L_ELBOW if arm == "L" else R_ELBOW

    # 正常快速组。
    normal = np.tile(_make_cycle(arm=arm, ext_frames=3, facing=facing), (4, 1, 1))
    r_norm = eval_retract_speed_side(normal, fps=FPS)
    _assert_retract_event_invariants(r_norm.detail["events"], normal)
    assert r_norm.status == "合格"
    assert all(e["arm"] == arm for e in r_norm.detail["events"])
    assert [(e["start"], e["end"]) for e in r_norm.detail["events"]] == [
        (0, 3),
        (20, 23),
        (40, 43),
        (60, 63),
    ]

    # 伸展遮挡组：0 虚假事件。
    gap = _make_cycle(arm=arm, ext_frames=13, facing=facing)
    gap[1:12, elbow, 3] = 0.0
    r_gap = eval_retract_speed_side(np.tile(gap, (4, 1, 1)), fps=FPS)
    assert r_gap.status == "无法判定"
    assert r_gap.detail["events"] == []

    # 回收遮挡组：终点落到有效第 11 帧。
    ret_gap = _make_cycle(arm=arm, ext_frames=3, facing=facing)
    ret_gap[4:11, elbow, 3] = 0.0
    x_ret = np.tile(ret_gap, (4, 1, 1))
    r_ret = eval_retract_speed_side(x_ret, fps=FPS)
    _assert_retract_event_invariants(r_ret.detail["events"], x_ret)
    assert r_ret.status == "不合格"
    assert [(e["start"], e["end"]) for e in r_ret.detail["events"]] == [
        (0, 11),
        (20, 31),
        (40, 51),
        (60, 71),
    ]


def test_mixed_arms_occluded_left_does_not_pollute_valid_right():
    # 左臂存在 1–11 帧缺口（不应产生虚假事件），右臂连续正常快出拳。
    left_gap = _make_cycle(arm="L", ext_frames=13)
    left_gap[1:12, L_ELBOW, 3] = 0.0
    right_ok = _make_cycle(arm="R", ext_frames=3)
    combined = left_gap.copy()
    combined[:, list(_RIGHT_ARM), :] = right_ok[:, list(_RIGHT_ARM), :]
    x = np.tile(combined, (4, 1, 1))

    r = eval_retract_speed_side(x, fps=FPS)
    _assert_retract_event_invariants(r.detail["events"], x)
    assert r.status == "合格"
    assert [(e["arm"], e["start"], e["end"]) for e in r.detail["events"]] == [
        ("R", 0, 3),
        ("R", 20, 23),
        ("R", 40, 43),
        ("R", 60, 63),
    ]


# --------------------------------------------------------------------------- #
# 6) 多种无效来源（肩/腕/朝向缺失、显式 valid_mask、非有限坐标）与空/单帧边界
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cause", ["shoulder", "wrist", "facing", "explicit_mask", "nan_xy"])
def test_non_elbow_invalidity_sources_also_reset_hold_counters(cause):
    p = _make_cycle(ext_frames=13)
    explicit_mask = None

    if cause == "shoulder":
        p[1:12, L_SHOULDER, 3] = 0.0
    elif cause == "wrist":
        p[1:12, L_WRIST, 3] = 0.0
    elif cause == "facing":
        p[1:12, list(_FACE_INDICES), 3] = 0.0
    elif cause == "nan_xy":
        p[1:12, L_ELBOW, 0] = np.nan

    x = np.tile(p, (4, 1, 1))
    if cause == "explicit_mask":
        explicit_mask = derive_valid_mask(x)
        for base in range(0, 80, 20):
            explicit_mask[base + 1 : base + 12, L_ELBOW] = False

    events = detect_retract_events_side(
        x,
        fps=FPS,
        vis_thr=0.5,
        ext_angle_thr=160.0,
        retract_angle_thr=45.0,
        ext_forward_dx=0.02,
        retract_sec_thr=0.2,
        max_window_sec=1.0,
        valid_mask=explicit_mask,
    )
    assert events == []


def test_empty_and_single_frame_sequences_return_no_events():
    empty = np.zeros((0, 33, 4), dtype=np.float32)
    single = _make_cycle(ext_frames=1, total_frames=1)
    assert eval_retract_speed_side(empty, fps=FPS).status == "无法判定"
    assert eval_retract_speed_side(single, fps=FPS).status == "无法判定"
    assert detect_extension_events(empty, fps=FPS) == []
    assert detect_extension_events(single, fps=FPS) == []


# --------------------------------------------------------------------------- #
# 7) 同源伸展状态机（detect_extension_events / eval_wrist_angle）及全下游一致性
# --------------------------------------------------------------------------- #
def test_detect_extension_events_enforces_adjacency_and_valid_eof():
    # 11 帧缺口与 1 帧缺口均不得凭孤立帧合成虚假伸展事件。
    p_gap = _make_cycle(ext_frames=13)
    p_gap[1:12, L_ELBOW, 3] = 0.0
    x_gap = np.tile(p_gap, (4, 1, 1))
    assert detect_extension_events(x_gap, fps=FPS) == []
    assert eval_wrist_angle(x_gap, fps=FPS).status == "无法判定"

    p_gap1 = _make_cycle(ext_frames=3)
    p_gap1[1, L_ELBOW, 3] = 0.0
    assert detect_extension_events(np.tile(p_gap1, (4, 1, 1)), fps=FPS) == []

    # 有效伸展后片尾遮挡：start / peak / end 全部必须落在真实有效帧。
    p_tail = _make_cycle(ext_frames=2, total_frames=20)
    p_tail[2:, L_ELBOW, 3] = 0.0
    ext_ev = detect_extension_events(p_tail, fps=FPS)
    mask = derive_valid_mask(p_tail)
    assert ext_ev == [{"arm": "L", "start": 0, "peak": 1, "end": 1}]
    for key in ("start", "peak", "end"):
        assert bool(mask[ext_ev[0][key], list(_LEFT_ARM)].all())


def test_downstream_consumers_cog_force_wrist_and_evaluate_arrays_parity():
    # 全身可见的正常快出拳：重心走 punch_windows，发力顺序/腕角均消费同一批 4 个真实事件。
    x_norm = np.tile(_make_cycle(ext_frames=3, with_legs=True), (4, 1, 1))
    v_norm = evaluate_arrays(
        x_norm,
        np.zeros(len(x_norm), dtype=np.float32),
        {"fps": FPS},
        pose_variant="heavy",
        stance="left",
        view_hint="side",
        keep_detail=True,
    )
    cog_norm, _ = eval_cog_side_prefer_punch_windows(x_norm, fps=FPS, use_com=True)
    force_norm = eval_force_sequence(
        np.zeros((0, 33, 4), dtype=np.float32), x_norm, fps=FPS, stance="left"
    )
    wrist_norm = eval_wrist_angle(x_norm, fps=FPS)

    assert v_norm.retract_speed.status == "合格"
    assert cog_norm.detail["eval_scope"] == "punch_windows"
    assert cog_norm.detail["punch_events"] == 4
    assert v_norm.cog_side.detail["eval_scope"] == "punch_windows"
    assert v_norm.cog_side.detail["punch_events"] == 4
    assert force_norm.detail["events_total"] == 4
    assert v_norm.force_sequence.detail["events_total"] == 4
    assert wrist_norm.detail["events_total"] == 4
    assert v_norm.wrist_angle.detail["events_total"] == 4

    # 隐藏 1–11 帧左肘：所有下游共用同一零虚假事件结果，不污染重心取窗、发力顺序与腕角。
    p_gap = _make_cycle(ext_frames=13, with_legs=True)
    p_gap[1:12, L_ELBOW, 3] = 0.0
    x_gap = np.tile(p_gap, (4, 1, 1))
    v_gap = evaluate_arrays(
        x_gap,
        np.zeros(len(x_gap), dtype=np.float32),
        {"fps": FPS},
        pose_variant="heavy",
        stance="left",
        view_hint="side",
        keep_detail=True,
    )
    cog_gap, _ = eval_cog_side_prefer_punch_windows(x_gap, fps=FPS, use_com=True)
    force_gap = eval_force_sequence(
        np.zeros((0, 33, 4), dtype=np.float32), x_gap, fps=FPS, stance="left"
    )
    wrist_gap = eval_wrist_angle(x_gap, fps=FPS)

    assert v_gap.retract_speed.status == "无法判定"
    assert v_gap.retract_speed.detail["events"] == []
    assert cog_gap.detail["eval_scope"] == "segment"
    assert "punch_events" not in cog_gap.detail
    assert v_gap.cog_side.detail["eval_scope"] == "segment"
    assert force_gap.status == "无法判定"
    assert v_gap.force_sequence.status == "无法判定"
    assert v_gap.force_sequence.detail["events"] == []
    assert wrist_gap.status == "无法判定"
    assert v_gap.wrist_angle.status == "无法判定"
    assert v_gap.wrist_angle.detail["events_total"] == 0


# --------------------------------------------------------------------------- #
# 8) 同臂连拳回收中断后独立分拳（PR #108 P1-1 回归）
# --------------------------------------------------------------------------- #
def _make_combo_sequence(
    cycles: list[tuple[int, int, int]],
    *,
    arm: str = "L",
    facing: float = 1.0,
    with_legs: bool = False,
) -> np.ndarray:
    """按 ``(伸展帧数, 回收帧数, 屈臂护位帧数)`` 列表拼接同臂多拳序列。"""
    parts: list[np.ndarray] = []
    sh, el, wr = _arm_indices(arm)
    sh_x = 0.42 if facing > 0 else 0.58
    for ext_len, ret_len, guard_len in cycles:
        total = ext_len + ret_len + guard_len
        c = _make_cycle(
            arm=arm,
            ext_frames=ext_len,
            total_frames=total,
            facing=facing,
            with_legs=with_legs,
        )
        # 屈臂护位：腕在肘下方，肘角 90°（< ext_angle_thr - 20 且 > retract_angle_thr）。
        c[ext_len + ret_len :, wr, :2] = (sh_x + 0.13 * facing, 0.43)
        parts.append(c)
    return np.concatenate(parts, axis=0)


def test_interrupted_retract_does_not_steal_next_punch_end_across_consumers():
    """同臂四快拳只遮首拳第 5 帧：首拳留缺失终点，第二拳独立保留 15→19，四下游全可见。"""
    seq = _make_combo_sequence([(4, 3, 8)] * 4, arm="L", with_legs=True)
    seq[5, L_ELBOW, 3] = 0.0

    r = eval_retract_speed_side(seq, fps=FPS)
    v = evaluate_arrays(
        seq,
        np.zeros(len(seq), dtype=np.float32),
        {"fps": FPS},
        pose_variant="heavy",
        stance="left",
        view_hint="side",
        keep_detail=True,
    )
    events = r.detail["events"]
    _assert_retract_event_invariants(events, seq)

    assert r.status == "合格"
    assert v.retract_speed.status == "合格"
    assert [(e["start"], e["end"], e["slow"]) for e in events] == [
        (0, None, True),
        (15, 19, False),
        (30, 34, False),
        (45, 49, False),
    ]
    assert events[1]["duration_sec"] == pytest.approx(4 / FPS, abs=1e-6)

    # 重心、发力顺序与腕角均独立定位全部 4 拳（包含第二拳起点 15）。
    cog_res, _ = eval_cog_side_prefer_punch_windows(seq, fps=FPS, use_com=True)
    assert cog_res.detail["eval_scope"] == "punch_windows"
    assert cog_res.detail["punch_events"] == 4
    assert v.cog_side.detail["punch_events"] == 4

    force_events = v.force_sequence.detail["events"]
    assert v.force_sequence.detail["events_total"] == 4
    assert [e["t_punch"] for e in force_events] == [0, 15, 30, 45]

    ext_events = detect_extension_events(seq, fps=FPS)
    assert [e["start"] for e in ext_events] == [0, 15, 30, 45]
    assert v.wrist_angle.detail["events_total"] == 4


def test_five_punch_three_fast_two_slow_not_merged_into_false_fail():
    """三快两慢五拳首拳第 5 帧被遮时维持 3/5 慢（合格），不得错合并成 3/4 慢判不合格。"""
    seq = _make_combo_sequence([(4, 3, 8), (4, 3, 8), (4, 3, 8), (8, 3, 8), (8, 3, 8)], arm="L")
    seq[5, L_ELBOW, 3] = 0.0

    r = eval_retract_speed_side(seq, fps=FPS)
    events = r.detail["events"]
    _assert_retract_event_invariants(events, seq)

    assert r.status == "合格"
    assert r.detail["total_punches"] == 5
    assert r.detail["slow_punches"] == 3
    assert [(e["start"], e["end"], e["slow"]) for e in events] == [
        (0, None, True),
        (15, 19, False),
        (30, 34, False),
        (45, 53, True),
        (64, 72, True),
    ]


@pytest.mark.parametrize("arm", ["L", "R"])
@pytest.mark.parametrize("fps", [25.0, 30.0])
def test_interrupted_retract_both_arms_fps_and_single_edge_frame_controls(arm, fps):
    """左右臂在 25/30 fps 下遮第 5 帧不串拳，仅遮第 4 或第 6 帧仍正常分拳并记录有效终点。"""
    elbow = L_ELBOW if arm == "L" else R_ELBOW
    base = _make_combo_sequence([(4, 3, 8)] * 4, arm=arm)

    # 遮第 5 帧：第 4、6 帧孤立，首拳缺失终点，第二拳仍为 15→19。
    s5 = base.copy()
    s5[5, elbow, 3] = 0.0
    r5 = eval_retract_speed_side(s5, fps=fps)
    _assert_retract_event_invariants(r5.detail["events"], s5, fps=fps)
    assert r5.status == "合格"
    assert [(e["arm"], e["start"], e["end"], e["slow"]) for e in r5.detail["events"]] == [
        (arm, 0, None, True),
        (arm, 15, 19, False),
        (arm, 30, 34, False),
        (arm, 45, 49, False),
    ]

    # 仅遮第 4 帧：第 5、6 帧构成有效回收对 → 首拳 0→5，第二拳 15→19。
    s4 = base.copy()
    s4[4, elbow, 3] = 0.0
    r4 = eval_retract_speed_side(s4, fps=fps)
    _assert_retract_event_invariants(r4.detail["events"], s4, fps=fps)
    assert r4.status == "合格"
    assert [(e["start"], e["end"], e["slow"]) for e in r4.detail["events"]] == [
        (0, 5, False),
        (15, 19, False),
        (30, 34, False),
        (45, 49, False),
    ]

    # 仅遮第 6 帧：第 4、5 帧构成有效回收对 → 首拳 0→4，第二拳 15→19。
    s6 = base.copy()
    s6[6, elbow, 3] = 0.0
    r6 = eval_retract_speed_side(s6, fps=fps)
    _assert_retract_event_invariants(r6.detail["events"], s6, fps=fps)
    assert r6.status == "合格"
    assert [(e["start"], e["end"], e["slow"]) for e in r6.detail["events"]] == [
        (0, 4, False),
        (15, 19, False),
        (30, 34, False),
        (45, 49, False),
    ]


def test_continuous_extension_with_gap_or_mild_jitter_never_double_counts():
    """持续伸展期间偶发缺帧或未低于伸展滞回阈值（>=140°）的抖动不得重复计拳。"""
    # 持续伸展 0–12 帧，仅遮挡第 5–6 帧肘点（期间未屈臂）→ 仅记 1 拳 0→13。
    with_gap = _make_cycle(ext_frames=13, total_frames=20)
    with_gap[5:7, L_ELBOW, 3] = 0.0
    r_gap = eval_retract_speed_side(with_gap, fps=FPS, min_punches=1)
    _assert_retract_event_invariants(r_gap.detail["events"], with_gap)
    assert [(e["start"], e["end"], e["slow"]) for e in r_gap.detail["events"]] == [(0, 13, True)]

    # 持续伸展 0–12 帧，第 5–6 帧轻微弯至约 150°（<160° 但 >=140°）再回到 180° → 仍仅记 1 拳 0→13。
    with_jitter = _make_cycle(ext_frames=13, total_frames=20)
    with_jitter[5:7, L_WRIST, :2] = (0.67, 0.37)  # 肘角约 150° >= 140°
    r_jit = eval_retract_speed_side(with_jitter, fps=FPS, min_punches=1)
    _assert_retract_event_invariants(r_jit.detail["events"], with_jitter)
    assert [(e["start"], e["end"], e["slow"]) for e in r_jit.detail["events"]] == [(0, 13, True)]


def test_reextension_across_timeout_boundary_and_post_retract_gap_keep_second_punch():
    """屈臂后跨 max_window_frames 边界再伸展，及首拳回收后全程遮挡至第二拳，均不吞掉第二拳。"""
    # 场景 A：首拳 0..3 伸展，4 回收，5 遮挡，6..29 屈臂护位，30..33 第二拳伸展（恰好跨 30 帧超时线）。
    boundary = _make_combo_sequence([(4, 3, 23), (4, 3, 8)], arm="L")
    boundary[5, L_ELBOW, 3] = 0.0
    r_b = eval_retract_speed_side(boundary, fps=FPS, min_punches=2)
    _assert_retract_event_invariants(r_b.detail["events"], boundary)
    assert [(e["start"], e["end"], e["slow"]) for e in r_b.detail["events"]] == [
        (0, None, True),
        (30, 34, False),
    ]

    # 场景 B：首拳 0..3 伸展、4..5 正常回收，随后 6..14 全部遮挡，15..18 立即第二拳 → 回收与伸展事件均不吞第二拳。
    post_gap = _make_combo_sequence([(4, 3, 8), (4, 3, 8)], arm="L")
    post_gap[6:15, L_ELBOW, 3] = 0.0
    r_p = eval_retract_speed_side(post_gap, fps=FPS, min_punches=2)
    _assert_retract_event_invariants(r_p.detail["events"], post_gap)
    assert [(e["start"], e["end"], e["slow"]) for e in r_p.detail["events"]] == [
        (0, 4, False),
        (15, 19, False),
    ]
    assert [e["start"] for e in detect_extension_events(post_gap, fps=FPS)] == [0, 15]
