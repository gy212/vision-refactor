"""长缺点后恢复时已伸出的手不能补算出拳，实际归位后的新拳仍保留。"""

import numpy as np
import pytest

from core.evaluation import evaluate_series
from core.evaluation.motion_events import (
    PEAK_LEADING_SECONDS,
    EventPolicy,
    MotionEvent,
    excursion_events,
)
from core.evaluation.rules.feedback_config import FeedbackConfig
from tests.test_step_straight_combo import _series


@pytest.mark.parametrize(
    "action,view",
    [
        ("front_straight", "side"),
        ("straight_combo", "side"),
        ("step_straight_combo", "side"),
        ("front_straight", "front"),
        ("straight_combo", "front"),
    ],
)
def test_missing_departure_is_not_a_punch_and_observed_return_rearms(action, view):
    series = _series(0)
    times = np.asarray(series["times"])
    # 离开护位发生在遮挡中。恢复时手已经伸出，随后下放，不能据此补算一拳。
    series["valid_mask"][(times >= 1.0) & (times <= 1.6), 15] = False
    series["landmarks"][:, 15, 0] += np.interp(
        times, [0.0, 0.99, 1.0, 1.8, 2.2, 5.99], [0.0, 0.0, 0.18, 0.18, 0.0, 0.0]
    )
    series["landmarks"][:, 15, 1] += np.interp(
        times, [0.0, 1.8, 2.2, 2.8, 3.0, 5.99], [0.0, 0.0, 0.1, 0.1, 0.0, 0.0]
    )
    # 重新回到护位后，完整可见地出拳并收回，应保留这一拳及它的检查阶段。
    series["landmarks"][:, 15, 0] += np.interp(
        times, [0.0, 3.5, 3.8, 4.1, 5.99], [0.0, 0.0, 0.2, 0.0, 0.0]
    )

    result = evaluate_series(action, "left", {view: series})

    events = result["sharedActionRecord"]["eventDetails"]
    assert len(events) == 1
    event = events[0]
    assert event["segment"] == "front_straight"
    assert 3.5 <= event["start"] < event["peak"] < event["end"] <= 4.1
    assert event["ending"] == "returned"
    phases = result["sharedActionRecord"]["phaseInstances"]
    assert {"motion", "finish"} <= {
        phase["phase"] for phase in phases if phase.get("eventId") == event["eventId"]
    }


def _gap_rearm_base() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = 75
    times = np.arange(n, dtype=float) / 30.0
    baseline = np.arange(15)
    sig = np.zeros(n, dtype=float)
    ret = np.zeros(n, dtype=float)
    drift = np.zeros(n, dtype=bool)
    # 第 1 拳 15..25
    sig[15:25] = ret[15:25] = np.interp(np.arange(15, 25), [15, 20, 24], [0.28, 0.45, 0.16])
    # 遮挡断档 26..35（0.33s > max_gap=0.25s），断档后 armed=False
    sig[26:36] = np.nan
    ret[26:36] = np.nan
    drift[26:36] = True
    # 帧 36..49 转肩护位：原始位移停在 [fall=0.12, rise)，但双肩中点补偿信号已落回 fall 下方
    sig[36:50] = 0.15
    ret[36:50] = 0.05
    return times, baseline, sig, ret, drift


@pytest.mark.parametrize("rise", [0.20, 0.25])
def test_gap_rearm_recovers_on_return_signal_without_false_twist_trigger(rise: float):
    cfg = FeedbackConfig()
    policy = EventPolicy(
        start_at_rest=True,
        max_gap_seconds=0.25,
        rearm_after_gap=True,
        max_onset_seconds=0.20,
        leading_peak_seconds=PEAK_LEADING_SECONDS,
    )
    times, baseline, sig, ret, drift = _gap_rearm_base()
    # 正向：帧 50..65 打出第 2 拳（50..57 升至 0.45，58 起回落 0.0）
    sig[50:58] = ret[50:58] = np.interp(np.arange(50, 58), [50, 54, 57], [0.28, 0.45, 0.28])
    events = excursion_events(
        sig,
        times,
        baseline,
        cfg,
        rise=rise,
        fall=0.12,
        policy=policy,
        return_signal=ret,
        drift_mask=drift,
    )
    assert events == [
        MotionEvent(15, 20, 25, "returned"),
        MotionEvent(50, 54, 58, "returned"),
    ]

    # 负向：断档后 ret_returned 完成重武装，但转肩导致 sig > rise 且 ret <= rise，仍不误触假拳
    _, _, neg_sig, neg_ret, neg_drift = _gap_rearm_base()
    neg_sig[43:56] = 0.30
    neg_ret[43:56] = rise  # 边界 ret == rise（not ret_val > rise）
    neg_events = excursion_events(
        neg_sig,
        times,
        baseline,
        cfg,
        rise=rise,
        fall=0.12,
        policy=policy,
        return_signal=neg_ret,
        drift_mask=neg_drift,
    )
    assert neg_events == [MotionEvent(15, 20, 25, "returned")]


def test_side_straight_post_gap_shoulder_twist_guard_still_rearms_second_punch():
    series = _series(0)
    times = np.asarray(series["times"])
    lm = series["landmarks"]
    mask = series["valid_mask"]
    # 第 1 拳 0.5..0.9s，遮挡断档 1.0..1.4s（>0.25s）
    lm[:, 15, 0] += np.interp(times, [0.0, 0.5, 0.7, 0.9, 5.99], [0.0, 0.0, 0.32, 0.0, 0.0])
    mask[(times >= 1.0) & (times <= 1.4), 15] = False
    # 恢复后 1.45..2.0s 转肩：左肩后撤 -0.10、右肩前压 +0.10，左腕回守相对躯干伸出仍 >= 0.12 但对双肩中点 < 0.12
    twist = (times >= 1.45) & (times <= 2.0)
    lm[twist, 11, 0] -= 0.10
    lm[twist, 12, 0] += 0.10
    lm[twist, 15, 0] += 0.04
    # 第 2 拳 2.2..2.7s 正常打出
    lm[:, 15, 0] += np.interp(times, [0.0, 2.2, 2.45, 2.7, 5.99], [0.0, 0.0, 0.32, 0.0, 0.0])

    result = evaluate_series("front_straight", "left", {"side": series})
    events = result["sharedActionRecord"]["eventDetails"]
    assert len(events) == 2
    assert 0.5 <= events[0]["start"] < events[0]["peak"] < events[0]["end"] <= 0.95
    assert 2.15 <= events[1]["start"] < events[1]["peak"] < events[1]["end"] <= 2.75
