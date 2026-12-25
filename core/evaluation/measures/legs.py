# -*- coding: utf-8 -*-
"""腿部测量：膝角、髋轴转角；数值口径逐位复现迁移前的规则。"""

from __future__ import annotations

import numpy as np

from core.foundation.geometry import angle_deg, landmark_xy
from core.pose.landmarks import L_ANKLE, L_HIP, L_KNEE, R_ANKLE, R_HIP, R_KNEE


def knee_angles(lm: np.ndarray) -> tuple[float, float]:
    """左、右膝角（髋–膝–踝，度）。"""
    ang_l = angle_deg(landmark_xy(lm, L_HIP), landmark_xy(lm, L_KNEE), landmark_xy(lm, L_ANKLE))
    ang_r = angle_deg(landmark_xy(lm, R_HIP), landmark_xy(lm, R_KNEE), landmark_xy(lm, R_ANKLE))
    return ang_l, ang_r
