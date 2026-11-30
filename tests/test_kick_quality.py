# -*- coding: utf-8 -*-
"""踢腿高度几何质量评分（low_whip / high_whip / kick_up）单元测试。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.evaluation import score_kick_quality
from core.evaluation.scoring.kick_quality import Q_PASS
from core.pose import L_ANKLE, L_HIP, L_KNEE, NOSE, R_ANKLE, R_HIP, R_KNEE


def _height_frame(
    *, kick_ankle_y: float, stand_knee_y: float, stand_hip_y: float, nose_y: float, side: str = "L"
) -> np.ndarray:
    lm = np.zeros((33, 4), dtype=np.float32)
    ka, _kk = (L_ANKLE, L_KNEE) if side == "L" else (R_ANKLE, R_KNEE)
    sh, sk = (R_HIP, R_KNEE) if side == "L" else (L_HIP, L_KNEE)
    lm[ka, 1] = kick_ankle_y
    lm[sk, 1] = stand_knee_y
    lm[sh, 1] = stand_hip_y
    lm[NOSE, 1] = nose_y
    lm[ka, 0] = 0.4
    lm[R_ANKLE if side == "L" else L_ANKLE, 0] = -0.4
    return lm


def _height_series(kick_ankle_y: float, n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    base = dict(stand_knee_y=0.7, stand_hip_y=0.5, nose_y=0.1)
    frames = [_height_frame(kick_ankle_y=0.95, **base) for _ in range(n - 1)]
    frames.append(_height_frame(kick_ankle_y=kick_ankle_y, **base))
    return np.stack(frames), np.ones((n, 33), dtype=bool)


def _angle_series(deg: float, n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, radius = 0.5, 0.4, 0.3
    ang = math.radians(deg)

    def _frame(*, peak: bool) -> np.ndarray:
        lm = np.zeros((33, 4), dtype=np.float32)
        lm[L_HIP] = [hx - 0.02, hy, 0, 0]
        lm[R_HIP] = [hx + 0.02, hy, 0, 0]
        lm[R_ANKLE] = [hx, hy + radius, 0, 0]
        if peak:
            lm[L_ANKLE] = [hx - radius * math.sin(ang), hy + radius * math.cos(ang), 0, 0]
        else:
            lm[L_ANKLE] = [hx - 0.02, hy + radius + 0.2, 0, 0]
        return lm

    frames = [_frame(peak=False) for _ in range(n - 1)]
    frames.append(_frame(peak=True))
    return np.stack(frames), np.ones((n, 33), dtype=bool)


@pytest.mark.parametrize("deg", [64.0, 73.0, 84.0])
def test_low_whip_full_score_plateau(deg: float):
    lm, vm = _angle_series(deg)
    score, detail = score_kick_quality(lm, vm, "low_whip")
    assert score is not None and score > 0.95, detail


def test_low_whip_tapers_above_84_and_zeroes_at_boundaries():
    lm_mid, vm_mid = _angle_series(87.0)
    mid_score, _ = score_kick_quality(lm_mid, vm_mid, "low_whip")
    assert mid_score is not None and 0.3 < mid_score < 0.7

    for boundary_deg in (40.0, 90.0):
        lm, vm = _angle_series(boundary_deg)
        score, detail = score_kick_quality(lm, vm, "low_whip")
        assert score is not None and score < 0.05, (boundary_deg, score, detail)


@pytest.mark.parametrize("kind", ["high_whip", "kick_up"])
def test_high_kick_and_kick_up_height_mapping(kind: str):
    lm_nose, vm_nose = _height_series(0.1)
    s_nose, _ = score_kick_quality(lm_nose, vm_nose, kind)
    assert s_nose is not None and s_nose > 0.95

    lm_hip, vm_hip = _height_series(0.5)
    s_hip, _ = score_kick_quality(lm_hip, vm_hip, kind)
    assert s_hip is not None and abs(s_hip - Q_PASS) < 0.05

    lm_knee, vm_knee = _height_series(0.7)
    s_knee, _ = score_kick_quality(lm_knee, vm_knee, kind)
    assert s_knee is not None and s_knee < 0.1


def test_insufficient_frames_returns_none_and_unknown_kind_raises():
    lm = np.zeros((2, 33, 4), dtype=np.float32)
    vm = np.ones((2, 33), dtype=bool)
    score, detail = score_kick_quality(lm, vm, "low_whip")
    assert score is None and detail

    lm5, vm5 = _height_series(0.5)
    with pytest.raises(ValueError, match="未知踢腿类型"):
        score_kick_quality(lm5, vm5, "unknown_kind")
