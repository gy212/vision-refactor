# -*- coding: utf-8 -*-
"""测量数据与复核记录分层展示（core/reporting/measurement_display.py）领域单测。"""

from __future__ import annotations

import numpy as np

from core.evaluation import FeedbackConfig
from core.evaluation.body_sides import sides_for_stance
from core.evaluation.rules.engine import evaluate_rules
from core.evaluation.rules.sanda_v5 import rule_profile
from core.evaluation.rules.spec import RuleContext
from core.pose.landmarks import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER
from core.reporting import build_check_measurement_view, format_check_detail_text


def make_front_arm_swing_landmarks(rep_specs: list[list[tuple[float, float]]]) -> np.ndarray:
    """构造正视甩臂合成骨架序列，每组 ``(drop, elbow_deg)`` 对应一帧几何点位。"""
    frames: list[np.ndarray] = []
    f_sh, f_el, f_wr, *_ = sides_for_stance("front", "left")
    torso = 0.30
    upper = 0.165
    forearm = 0.165
    for rep in rep_specs:
        for drop, elbow_deg in rep:
            lm = np.zeros((33, 4), dtype=np.float32)
            lm[:, 3] = 0.95
            lm[L_SHOULDER, :2] = (0.40, 0.25)
            lm[R_SHOULDER, :2] = (0.60, 0.25)
            lm[L_HIP, :2] = (0.40, 0.55)
            lm[R_HIP, :2] = (0.60, 0.55)
            sh_x, sh_y = 0.40, 0.25
            wr_y = sh_y + drop * torso
            if elbow_deg >= 179.0:
                el_x = sh_x + 0.10
                el_y = (sh_y + wr_y) / 2.0
                wr_x = sh_x + 0.20
            else:
                el_x = sh_x
                el_y = sh_y + upper
                wr_x = el_x + forearm
                wr_y = el_y
            lm[f_sh, :2] = (sh_x, sh_y)
            lm[f_el, :2] = (el_x, el_y)
            lm[f_wr, :2] = (wr_x, wr_y)
            frames.append(lm)
    return np.stack(frames, axis=0)


def run_arm_swing_outcome(rep_specs: list[list[tuple[float, float]]]):
    """运行真实规则引擎评估 ``arm_swing`` 并返回对应视角检查结论。"""
    cfg = FeedbackConfig()
    lm = make_front_arm_swing_landmarks(rep_specs)
    scope = "front_low_kick:finish"
    phase_insts = []
    cursor = 0
    for rep_idx, rep in enumerate(rep_specs, 1):
        idxs = np.arange(cursor, cursor + len(rep), dtype=int)
        phase_insts.append((rep_idx, idxs))
        cursor += len(rep)
    ctx = RuleContext(
        view="front",
        action="front_low_kick",
        stance="left",
        phase_windows={scope: np.arange(cursor, dtype=int)},
        phase_instances={scope: tuple(phase_insts)},
        baseline=np.arange(cursor, dtype=int),
        params=cfg,
    )
    return next(
        outcome
        for outcome in evaluate_rules(
            lm,
            np.ones((cursor, 33), bool),
            rule_profile("front_low_kick", "left", cfg),
            context=ctx,
        )
        if outcome.spec.code == "front_low_kick:finish:front:arm_swing"
    )


def test_arm_swing_mixed_failure_skips_compliant_submetric_rep_in_essential():
    """多指标混合失败：第1次腕下伸不达标、第2次未同时达标，必要数据不得把第2次0.55标为腕下伸失败。"""
    check = {
        "id": "front_low_kick:finish:front:arm_swing",
        "code": "arm_swing",
        "status": "candidate",
        "measurements": [
            {
                "view": "front",
                "verdictMode": "absence",
                "validFrames": 12,
                "totalFrames": 12,
                "violationRatio": 1.0,
                "values": [
                    {
                        "name": "踢腿侧腕下伸距离",
                        "unit": "倍上身长",
                        "median": 0.40,
                        "min": 0.20,
                        "max": 0.55,
                        "targetText": "≥ 0.45 倍上身长",
                        "representativeValue": 0.25,
                        "verdictValue": 0.25,
                        "verdictLabel": "最高仅",
                        "exceeded": True,
                    },
                    {
                        "name": "踢腿侧肘伸展角",
                        "unit": "度",
                        "median": 150.0,
                        "min": 90.0,
                        "max": 180.0,
                        "targetText": "≥ 115°",
                        "representativeValue": 180.0,
                        "verdictValue": 180.0,
                        "verdictLabel": "峰值",
                        "exceeded": False,
                    },
                ],
                "instances": [
                    {
                        "repetition": 1,
                        "passed": False,
                        "startTime": 0.20,
                        "endTime": 0.50,
                        "values": [
                            {
                                "name": "踢腿侧腕下伸距离",
                                "unit": "倍上身长",
                                "value": 0.25,
                                "targetText": "≥ 0.45 倍上身长",
                                "exceeded": True,
                            },
                            {
                                "name": "踢腿侧肘伸展角",
                                "unit": "度",
                                "value": 180.0,
                                "targetText": "≥ 115°",
                                "exceeded": False,
                            },
                        ],
                    },
                    {
                        "repetition": 2,
                        "passed": False,
                        "startTime": 1.20,
                        "endTime": 1.50,
                        "values": [
                            {
                                "name": "踢腿侧腕下伸距离",
                                "unit": "倍上身长",
                                "value": 0.55,
                                "targetText": "≥ 0.45 倍上身长",
                                "exceeded": False,
                            },
                            {
                                "name": "踢腿侧肘伸展角",
                                "unit": "度",
                                "value": 180.0,
                                "targetText": "≥ 115°",
                                "exceeded": False,
                            },
                        ],
                    },
                ],
            }
        ],
    }

    view = build_check_measurement_view(check)
    assert view.essential_lines == (
        "踢腿侧腕下伸距离：第 1 次 0.25 倍上身长（要求 ≥ 0.45 倍上身长）",
        "踢腿侧肘伸展角：峰值 180.0°（截图帧 180.0°；要求 ≥ 115°）",
    )
    assert "第 2 次" not in view.essential_lines[0]
    assert "0.55" not in view.essential_lines[0]
    assert any(
        "第 1 次（0.20s–0.50s）：踢腿侧腕下伸距离 0.25 倍上身长、踢腿侧肘伸展角 180.0°（未达标）"
        in line
        for line in view.detail_lines
    )
    assert any(
        "第 2 次（1.20s–1.50s）：踢腿侧腕下伸距离 0.55 倍上身长、踢腿侧肘伸展角 180.0°（未达标）"
        in line
        for line in view.detail_lines
    )


def test_arm_swing_three_rep_mixed_failures_isolate_each_metric_to_its_own_failing_rep():
    """多轮多指标分项超标与分帧未同时达标并存时，各指标只列出自身真正超标的轮次。"""
    check = {
        "id": "front_low_kick:finish:front:arm_swing",
        "measurements": [
            {
                "view": "front",
                "verdictMode": "absence",
                "validFrames": 18,
                "totalFrames": 18,
                "violationRatio": 1.0,
                "values": [
                    {
                        "name": "踢腿侧腕下伸距离",
                        "unit": "倍上身长",
                        "median": 0.40,
                        "min": 0.25,
                        "max": 0.55,
                        "targetText": "≥ 0.45 倍上身长",
                        "verdictValue": 0.25,
                        "verdictLabel": "最高仅",
                        "exceeded": True,
                    },
                    {
                        "name": "踢腿侧肘伸展角",
                        "unit": "度",
                        "median": 150.0,
                        "min": 95.0,
                        "max": 180.0,
                        "targetText": "≥ 115°",
                        "verdictValue": 95.0,
                        "verdictLabel": "最高仅",
                        "exceeded": True,
                    },
                ],
                "instances": [
                    {
                        "repetition": 1,
                        "passed": False,
                        "values": [
                            {
                                "name": "踢腿侧腕下伸距离",
                                "unit": "倍上身长",
                                "value": 0.25,
                                "exceeded": True,
                            },
                            {
                                "name": "踢腿侧肘伸展角",
                                "unit": "度",
                                "value": 180.0,
                                "exceeded": False,
                            },
                        ],
                    },
                    {
                        "repetition": 2,
                        "passed": False,
                        "values": [
                            {
                                "name": "踢腿侧腕下伸距离",
                                "unit": "倍上身长",
                                "value": 0.55,
                                "exceeded": False,
                            },
                            {
                                "name": "踢腿侧肘伸展角",
                                "unit": "度",
                                "value": 95.0,
                                "exceeded": True,
                            },
                        ],
                    },
                    {
                        "repetition": 3,
                        "passed": False,
                        "values": [
                            {
                                "name": "踢腿侧腕下伸距离",
                                "unit": "倍上身长",
                                "value": 0.55,
                                "exceeded": False,
                            },
                            {
                                "name": "踢腿侧肘伸展角",
                                "unit": "度",
                                "value": 180.0,
                                "exceeded": False,
                            },
                        ],
                    },
                ],
            }
        ],
    }

    view = build_check_measurement_view(check)
    assert view.essential_lines == (
        "踢腿侧腕下伸距离：第 1 次 0.25 倍上身长（要求 ≥ 0.45 倍上身长）",
        "踢腿侧肘伸展角：第 2 次 95.0°（要求 ≥ 115°）",
    )
    assert sum("（未达标）" in line for line in view.detail_lines) == 3


def test_non_simultaneous_failure_single_and_all_rep_fall_back_to_verdict_summary():
    """单轮及全轮次均因分帧未同时达标失败（子项全为 exceeded=False）时，必要数据回退到峰值摘要。"""
    for rep_count, top_exceeded in ((1, False), (2, False), (2, None)):
        instances = [
            {
                "repetition": rep_no,
                "passed": False,
                "values": [
                    {
                        "name": "踢腿侧腕下伸距离",
                        "unit": "倍上身长",
                        "value": 0.55,
                        "exceeded": False,
                    },
                    {
                        "name": "踢腿侧肘伸展角",
                        "unit": "度",
                        "value": 180.0,
                        "exceeded": False,
                    },
                ],
            }
            for rep_no in range(1, rep_count + 1)
        ]
        val_drop = {
            "name": "踢腿侧腕下伸距离",
            "unit": "倍上身长",
            "median": 0.40,
            "min": 0.25,
            "max": 0.55,
            "targetText": "≥ 0.45 倍上身长",
            "verdictValue": 0.55,
            "verdictLabel": "峰值",
        }
        val_elbow = {
            "name": "踢腿侧肘伸展角",
            "unit": "度",
            "median": 135.0,
            "min": 90.0,
            "max": 180.0,
            "targetText": "≥ 115°",
            "verdictValue": 180.0,
            "verdictLabel": "峰值",
        }
        if top_exceeded is not None:
            val_drop["exceeded"] = top_exceeded
            val_elbow["exceeded"] = top_exceeded
        view = build_check_measurement_view(
            {
                "id": "front_low_kick:finish:front:arm_swing",
                "measurements": [
                    {
                        "view": "front",
                        "verdictMode": "absence",
                        "validFrames": 6 * rep_count,
                        "totalFrames": 6 * rep_count,
                        "violationRatio": 1.0,
                        "values": [val_drop, val_elbow],
                        "instances": instances,
                    }
                ],
            }
        )
        assert view.essential_lines == (
            "踢腿侧腕下伸距离：峰值 0.55 倍上身长（要求 ≥ 0.45 倍上身长）",
            "踢腿侧肘伸展角：峰值 180.0°（要求 ≥ 115°）",
        )
        assert sum("（未达标）" in line for line in view.detail_lines) == rep_count


def test_legacy_multi_metric_instances_without_exceeded_still_surface_failing_reps():
    """兼容旧版缺省 exceeded（None）的多指标逐次记录，仍按 passed=False 列出违规轮次。"""
    legacy_check = {
        "id": "front_low_kick:finish:front:arm_swing",
        "measurements": [
            {
                "view": "front",
                "verdictMode": "absence",
                "validFrames": 10,
                "totalFrames": 10,
                "violationRatio": 1.0,
                "values": [
                    {
                        "name": "踢腿侧腕下伸距离",
                        "unit": "倍上身长",
                        "median": 0.30,
                        "min": 0.25,
                        "max": 0.35,
                        "targetText": "≥ 0.45 倍上身长",
                        "verdictValue": 0.30,
                        "verdictLabel": "实测中位",
                    },
                    {
                        "name": "踢腿侧肘伸展角",
                        "unit": "度",
                        "median": 100.0,
                        "min": 95.0,
                        "max": 105.0,
                        "targetText": "≥ 115°",
                        "verdictValue": 100.0,
                        "verdictLabel": "实测中位",
                    },
                ],
                "instances": [
                    {
                        "repetition": 1,
                        "passed": True,
                        "values": [
                            {"name": "踢腿侧腕下伸距离", "unit": "倍上身长", "value": 0.55},
                            {"name": "踢腿侧肘伸展角", "unit": "度", "value": 165.0},
                        ],
                    },
                    {
                        "repetition": 2,
                        "passed": False,
                        "values": [
                            {"name": "踢腿侧腕下伸距离", "unit": "倍上身长", "value": 0.25},
                            {"name": "踢腿侧肘伸展角", "unit": "度", "value": 98.0},
                        ],
                    },
                ],
            }
        ],
    }

    view = build_check_measurement_view(legacy_check)
    assert view.essential_lines == (
        "踢腿侧腕下伸距离：第 2 次 0.25 倍上身长（要求 ≥ 0.45 倍上身长）",
        "踢腿侧肘伸展角：第 2 次 98.0°（要求 ≥ 115°）",
    )

    # 单指标逐次记录在无 exceeded 字段时同样保留违规轮次
    single_legacy = {
        "id": "rear_straight:motion:side:punch_unrecovered",
        "measurements": [
            {
                "view": "side",
                "verdictMode": "per_instance",
                "values": [
                    {
                        "name": "出拳峰值后滞留时长",
                        "unit": "秒",
                        "median": 0.50,
                        "min": 0.20,
                        "max": 0.65,
                        "targetText": "≤ 0.45 秒",
                        "verdictValue": 0.65,
                    }
                ],
                "instances": [
                    {
                        "repetition": 1,
                        "passed": False,
                        "values": [{"name": "出拳峰值后滞留时长", "unit": "秒", "value": 0.65}],
                    }
                ],
            }
        ],
    }
    assert build_check_measurement_view(single_legacy).essential_lines == (
        "出拳峰值后滞留时长：第 1 次 0.65 秒（要求 ≤ 0.45 秒）",
    )


def test_end_to_end_evaluate_rules_arm_swing_mixed_and_split_frame_display():
    """端到端链路：evaluate_rules 生成 arm_swing 混合/分帧未达标数据，经测量视图展示无误标。"""
    # 混合失败：第 1 次腕下伸不足 (0.25) 但肘角达标 (180°)；第 2 次分帧达标（前两帧腕 0.55/肘 90°，后两帧腕 0.25/肘 180°）
    mixed_out = run_arm_swing_outcome(
        [
            [(0.25, 180.0)] * 4,
            [(0.55, 90.0), (0.55, 90.0), (0.25, 180.0), (0.25, 180.0)],
        ]
    )
    assert mixed_out.state == "violation"
    assert len(mixed_out.instances) == 2
    assert mixed_out.instances[0]["passed"] is False
    assert mixed_out.instances[1]["passed"] is False

    mixed_check = {
        "id": mixed_out.spec.code,
        "code": "arm_swing",
        "status": "candidate",
        "measurements": [
            {
                "view": "front",
                "validFrames": mixed_out.valid_frames,
                "totalFrames": mixed_out.total_frames,
                "violationRatio": mixed_out.violation_ratio,
                "verdictMode": mixed_out.verdict_mode,
                "triggerRatio": mixed_out.trigger_ratio,
                "values": list(mixed_out.measurements),
                "instances": list(mixed_out.instances),
            }
        ],
    }
    mixed_view = build_check_measurement_view(mixed_check)
    assert len(mixed_view.essential_lines) == 2
    drop_line, elbow_line = mixed_view.essential_lines
    assert drop_line.startswith("踢腿侧腕下伸距离：第 1 次 0.25 倍上身长")
    assert "第 2 次" not in drop_line
    assert "0.55" not in drop_line
    assert elbow_line.startswith("踢腿侧肘伸展角：峰值 180.0°")
    assert "第 1 次" not in elbow_line and "第 2 次" not in elbow_line
    assert any("第 1 次" in line and "（未达标）" in line for line in mixed_view.detail_lines)
    assert any("第 2 次" in line and "（未达标）" in line for line in mixed_view.detail_lines)
    essential_txt = format_check_detail_text(mixed_check, include_detail=False)
    assert "第 2 次" not in essential_txt

    # 单次与全轮次分帧未同时达标：各次均分帧分别达标但未在同一帧同时达标
    for rep_specs in (
        [[(0.55, 90.0), (0.55, 90.0), (0.25, 180.0), (0.25, 180.0)]],
        [
            [(0.55, 90.0), (0.55, 90.0), (0.25, 180.0), (0.25, 180.0)],
            [(0.55, 90.0), (0.55, 90.0), (0.25, 180.0), (0.25, 180.0)],
        ],
    ):
        split_out = run_arm_swing_outcome(rep_specs)
        assert split_out.state == "violation"
        assert len(split_out.instances) == len(rep_specs)
        split_view = build_check_measurement_view(
            {
                "id": split_out.spec.code,
                "code": "arm_swing",
                "status": "candidate",
                "measurements": [
                    {
                        "view": "front",
                        "validFrames": split_out.valid_frames,
                        "totalFrames": split_out.total_frames,
                        "violationRatio": split_out.violation_ratio,
                        "verdictMode": split_out.verdict_mode,
                        "triggerRatio": split_out.trigger_ratio,
                        "values": list(split_out.measurements),
                        "instances": list(split_out.instances),
                    }
                ],
            }
        )
        assert split_view.essential_lines[0].startswith("踢腿侧腕下伸距离：峰值 0.55 倍上身长")
        assert split_view.essential_lines[1].startswith("踢腿侧肘伸展角：峰值 180.0°")
        assert all(
            "第 1 次" not in line and "第 2 次" not in line for line in split_view.essential_lines
        )
