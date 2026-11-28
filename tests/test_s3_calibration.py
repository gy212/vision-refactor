# -*- coding: utf-8 -*-
"""
S3 标定落配置回归（YOLO 迁移 Issue #10）。

验收目标（对应 Issue #10）
-------------------------
- ``body_core_v1`` baseline 已落配置（``FeatureLayoutSpec.default_baseline``），
  不再写死占位 2.0。
- YOLO ``valid_conf_thr`` 已标定入库（``DEFAULT_YOLO_VALID_CONF_THR``），占位 0.5 移除。
- body_core 闭环 baseline 取自 layout（与占位脱钩），但 calibration_status 仍不授权评分。

这些断言把「标定值入库」固化为回归——若有人误改回占位值，测试会失败。

验收命令
--------
    .\\.venv\\Scripts\\python.exe -m pytest tests\\test_s3_calibration.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.evaluation import BODY_CORE_V1_CALIBRATED_BASELINE, CALIBRATION_STATUS_UNVALIDATED  # noqa: E402
from core.pose import BODY_CORE_V1, POSE33_V3  # noqa: E402
from core.pose.backends.yolo import DEFAULT_YOLO_VALID_CONF_THR  # noqa: E402
from core.pose.backends import YOLO_CALIBRATION_STATUS  # noqa: E402
from analysis import bench_annotate_cases  # noqa: E402

CALIB_BASELINE = 1.2826
CALIB_YOLO_CONF_THR = 0.6


# --------------------------------------------------------------------------- #
# 1) baseline 已落配置（不再写死 2.0）
# --------------------------------------------------------------------------- #
def test_body_core_baseline_calibrated_in_layout():
    # body_core_v1 的 baseline 已标定入 layout（替换占位 2.0 / None）。
    assert BODY_CORE_V1.default_baseline == CALIB_BASELINE
    assert BODY_CORE_V1.default_baseline is not None
    # 闭环 baseline 取自 layout，与之一致。
    assert BODY_CORE_V1_CALIBRATED_BASELINE == CALIB_BASELINE
    # pose33_v3 的 baseline 已于 2026-07-11 从 2.0 校准到 3.0（同人自复现锚点）。
    assert POSE33_V3.default_baseline == 3.0


# --------------------------------------------------------------------------- #
# 2) YOLO valid_conf_thr 已标定入库（占位 0.5 移除）
# --------------------------------------------------------------------------- #
def test_yolo_valid_conf_thr_calibrated():
    assert DEFAULT_YOLO_VALID_CONF_THR == CALIB_YOLO_CONF_THR
    # 占位 0.5 已移除（YOLO 侧不再等于 MediaPipe 的 0.5）。
    assert DEFAULT_YOLO_VALID_CONF_THR != 0.5


def test_offline_benchmark_default_model_is_yolo26l(tmp_path):
    assert bench_annotate_cases.default_yolo_model_path(tmp_path) == tmp_path / "yolo26l-pose.pt"


# --------------------------------------------------------------------------- #
# 3) calibration_status 仍不授权评分（S3 只落参数）
# --------------------------------------------------------------------------- #
def test_calibration_status_remains_unvalidated():
    assert YOLO_CALIBRATION_STATUS == "unvalidated"
    assert CALIBRATION_STATUS_UNVALIDATED == "unvalidated"
