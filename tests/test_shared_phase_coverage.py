"""公开入口必须用同一动作实例的实际录像覆盖，缺失次数不能被相邻动作代替。"""

from copy import deepcopy

import numpy as np
import pytest

from core.evaluation import FeedbackConfig, evaluate_series, judge_views
from tests.test_step_straight_combo import _series


def _rapid_punches():
    series = _series(0, seconds=4)
    for start in (30, 35, 40, 45):
        series["landmarks"][start : start + 4, 16, 0] += 0.18
        series["landmarks"][start : start + 4, 14, 0] += 0.09
    return series


def _select(series, indices):
    result = deepcopy(series)
    for key in ("landmarks", "valid_mask"):
        result[key] = result[key][indices]
    for key in ("times", "frames"):
        result[key] = [result[key][i] for i in indices]
    return result


@pytest.mark.parametrize(
    "removed,repetition",
    [
        (range(44, 120), 4),  # 末尾整次缺失，前一次距离不足旧的 0.4 秒容差。
        (range(34, 39), 2),  # 录像头尾均完整，但中间整次缺失。
        ([31], 1),  # 同次阶段内部缺帧：相邻数组下标不代表原视频时间连续。
        ([44, 45, 46], 4),  # 最后一次只剩末帧，不能按部分画面宣布完整通过。
        ([45], 4),  # 同帧率本应存在的阶段首帧不能用采样误差掩盖。
    ],
)
def test_missing_instance_blocks_practice_and_shared_judging(removed, repetition):
    side = _rapid_punches()
    retained = np.setdiff1d(np.arange(len(side["times"])), list(removed))
    views = {"front": _select(side, retained), "side": side}
    practice = evaluate_series("rear_straight", "left", views)
    judged = judge_views(views, "rear_straight", "left", FeedbackConfig())
    check_id = "rear_straight:finish:front:guard_shoulder"
    check = next(item for item in practice["checks"] if item["id"] == check_id)
    assert check["status"] == "unable"
    assert f"第 {repetition} 次" in check["reason"]
    assert "正面录像" in check["reason"]
    front = next(item for item in judged["front"][0] if item.check_id == check_id)
    assert front.state == "unable" and front.skip_reason == "phase_not_found"
    assert f"第 {repetition} 次" in front.detail
    # 护手现在只看正面；独立的侧面出拳检查不受正面缺帧连坐。
    side_check = next(
        item
        for item in judged["side"][0]
        if item.check_id == "rear_straight:finish:rear:shoulder_level"
    )
    assert side_check.state == "pass"
    # 仍保存实际已有的测量，不将整段录像伪装成没有任何画面。
    assert front.valid_frames > 0 and front.measurements
    coverage = practice["alignment"]["phases"]["rear_straight:finish"]
    assert not coverage["reliable"]
    missing = [i for i in coverage["views"]["front"]["instances"] if not i["covered"]]
    assert [i["repetition"] for i in missing] == [repetition]
    assert coverage["views"]["side"]["complete"]


def test_front_only_rule_uses_same_missing_instance_gate():
    side = _series(2)
    front = _select(side, np.flatnonzero(np.asarray(side["times"]) < 3.9))
    views = {"front": front, "side": side}
    practice = evaluate_series("step_straight_combo", "left", views)
    judged = judge_views(views, "step_straight_combo", "left", FeedbackConfig())
    check_id = "rear_straight:finish:front:guard_shoulder"
    check = next(item for item in practice["checks"] if item["id"] == check_id)
    assert check["fusion"]["method"] == "primary_view"
    assert check["status"] == "unable" and "第 2 次" in check["reason"]
    exported = next(item for item in judged["front"][0] if item.check_id == check_id)
    assert exported.state == "unable" and "第 2 次" in exported.detail
    source_only = next(
        item
        for item in practice["checks"]
        if item["id"] == "rear_straight:finish:rear:shoulder_level"
    )
    assert source_only["status"] == "not_observed"


@pytest.mark.parametrize("stride,offset", [(1, 0.01), (2, 0.0), (2, 0.01)])
def test_real_sampling_boundaries_cover_the_same_instances(stride, offset):
    side = _rapid_punches()
    front = _select(side, np.arange(0, len(side["times"]), stride))
    front["times"] = [time + offset for time in front["times"]]
    views = {"front": front, "side": side}
    practice = evaluate_series("rear_straight", "left", views)
    judged = judge_views(views, "rear_straight", "left", FeedbackConfig())
    check_id = "rear_straight:finish:front:guard_shoulder"
    check = next(item for item in practice["checks"] if item["id"] == check_id)
    assert check["status"] == "not_observed"
    assert next(item for item in judged["front"][0] if item.check_id == check_id).state == "pass"
    assert practice["alignment"]["phases"]["rear_straight:finish"]["reliable"]
    projected = practice["diagnostics"]["front"]["projectedPhaseInstances"]
    assert projected == practice["diagnostics"]["side"]["phaseInstances"]


@pytest.mark.parametrize("action", ["rear_straight", "straight_combo"])
def test_boundary_tolerance_avoids_phantom_none_repetition_and_false_unable(action):
    side = _series(1, seconds=5)
    front = deepcopy(side)
    # 制造 < 1e-6 秒的边界时间戳抖动：确保与 project_windows 保持同一 ±1e-6 边界容差。
    front["times"] = [
        float(t) - 5e-7 if i % 2 == 0 else float(t) + 5e-7 for i, t in enumerate(front["times"])
    ]
    # 确保正侧站好且前手/后手各检查项有有效点（仅关注切片与实例归属，不产 repetition=None 幽灵帧）。
    views = {"front": front, "side": side}
    practice = evaluate_series(action, "left", views)
    judged = judge_views(views, action, "left", FeedbackConfig())

    dynamic_checks = [c for c in practice["checks"] if c["segment"] != "stance"]
    for chk in dynamic_checks:
        assert all(d["repetition"] is not None for d in chk.get("evidenceDetails", [])), chk["id"]
    for chk in judged["front"][0]:
        if chk.segment != "stance":
            assert all(d["repetition"] is not None for d in chk.evidence_details), chk.check_id

    # 正面有效帧全满且在容差内时，recover（settled_tail）与 hip_turn（absence）不得误降 unable。
    recover_check = next(
        c for c in practice["checks"] if c["id"] == "rear_straight:recovered:rear:punch_recover"
    )
    assert recover_check["status"] != "unable"
    hip_check = next(
        c for c in practice["checks"] if c["id"] == "rear_straight:finish:rear:hip_turn"
    )
    assert hip_check["status"] != "unable"

    # 同级验证 per_instance（front_hook 以正面为计时源，侧面为投影机位）。
    hook_front = _series(0, seconds=4)
    hook_t = np.asarray(hook_front["times"])
    inside = (hook_t >= 1.5) & (hook_t <= 2.1)
    hook_front["landmarks"][inside, 15, 0] += 0.2 * (
        1 - np.abs(2 * (hook_t[inside] - 1.5) / 0.6 - 1)
    )
    hook_side = deepcopy(hook_front)
    hook_side["times"] = [
        float(t) - 5e-7 if i % 2 == 0 else float(t) + 5e-7 for i, t in enumerate(hook_side["times"])
    ]
    hook_practice = evaluate_series("front_hook", "left", {"front": hook_front, "side": hook_side})
    unrec = next(
        c for c in hook_practice["checks"] if c["id"] == "front_hook:motion:front:punch_unrecovered"
    )
    assert unrec["status"] != "unable"
    assert all(d["repetition"] is not None for d in unrec["evidenceDetails"])

    # 负向对照：真缺帧（后手动作过程内缺失 1 帧）仍必须被实例门控拦截为 unable。
    rear_peak = next(
        e["peak"]
        for e in practice["diagnostics"]["side"]["eventDetails"]
        if e["segment"] == "rear_straight"
    )
    mid_rear = int(np.searchsorted(side["times"], rear_peak))
    keep_idx = np.setdiff1d(np.arange(len(side["times"])), [mid_rear])
    res_gap = evaluate_series(
        "rear_straight", "left", {"front": _select(side, keep_idx), "side": side}
    )
    assert not res_gap["alignment"]["phases"]["rear_straight:motion"]["reliable"]
