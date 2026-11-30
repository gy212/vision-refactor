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

import csv
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from analysis import bench_annotate_cases  # noqa: E402
from analysis.calibration_stats import (  # noqa: E402
    SampleFeatures,
    pairwise_matrix,
    write_calibration_outputs,
)
from core.evaluation import BODY_CORE_V1_CALIBRATED_BASELINE, CALIBRATION_STATUS_UNVALIDATED  # noqa: E402
from core.pose import BODY_CORE_V1, POSE33_V3  # noqa: E402
from core.pose.backends import YOLO_CALIBRATION_STATUS  # noqa: E402
from core.pose.backends.yolo import DEFAULT_YOLO_VALID_CONF_THR  # noqa: E402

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


# --------------------------------------------------------------------------- #
# 4) P1-3：标定输出在空结果集与目录复用时仍写出固定表头且清零旧 CSV
# --------------------------------------------------------------------------- #
_EXPECTED_YOLO_META_COLS = [
    "yolo_backend",
    "yolo_raw_layout",
    "yolo_feature_layout",
    "yolo_capability",
    "yolo_score_authorized",
    "yolo_calibration_status",
    "yolo_display_scope",
]

_EXPECTED_CALIB_HEADERS = {
    "calibration_pairwise.csv": [
        "template",
        "video",
        "self",
        "view",
        "pose33_avg_cost",
        "pose33_score",
        "mp_bodycore_avg_cost",
        "mp_bodycore_score",
        "yolo_bodycore_avg_cost",
        "yolo_bodycore_score",
        *_EXPECTED_YOLO_META_COLS,
    ],
    "calibration_conf_sweep.csv": [
        "yolo_conf_thr",
        "corr_yolo_vs_mp_bodycore",
        "mae_yolo_vs_mp_bodycore",
        "passfail_consistency_yolo_vs_pose33",
        "passfail_consistency_yolo_vs_mp_bodycore",
        "n_cross_pairs",
        "yolo_bodycore_valid_ratio_mean",
        "yolo_bodycore_valid_ratio_min",
        "yolo_bodycore_skip_ratio_max",
        *_EXPECTED_YOLO_META_COLS,
    ],
    "calibration_per_sample.csv": [
        "sample_id",
        "view",
        "frames_mp",
        "frames_yolo",
        "extract_fps_mp",
        "extract_fps_yolo",
        "mp_infer_sec",
        "yolo_infer_sec",
        "mp_fail_ratio",
        "yolo_fail_ratio",
        "mp_bodycore_valid_ratio",
        "yolo_bodycore_valid_ratio",
        *_EXPECTED_YOLO_META_COLS,
    ],
    "calibration_multi_person_gate.csv": [
        "sample_id",
        "declared_multi_person",
        "max_persons",
        "multi_person_frames",
        "review_required",
        "gate_status",
        "in_calibration_set",
        *_EXPECTED_YOLO_META_COLS,
    ],
}


def _read_csv_with_header(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open(encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def test_write_calibration_outputs_creates_header_only_csvs_in_fresh_dir(tmp_path):
    fresh_dir = tmp_path / "fresh" / "calib"
    summary = {
        "pairwise_rows": [],
        "yolo_conf_thr_sweep": [],
        "per_sample": [],
        "multi_person_gate": [],
    }
    write_calibration_outputs(fresh_dir, summary)

    disk_summary = json.loads((fresh_dir / "calibration_summary.json").read_text(encoding="utf-8"))
    assert disk_summary == summary
    for filename, expected_cols in _EXPECTED_CALIB_HEADERS.items():
        fieldnames, rows = _read_csv_with_header(fresh_dir / filename)
        assert fieldnames == expected_cols
        assert rows == []


def test_write_calibration_outputs_clears_stale_csvs_and_keeps_extension_keys(tmp_path):
    cal_dir = tmp_path / "calib"
    cal_dir.mkdir()

    feats = {
        "s1": SampleFeatures(
            sample_id="s1",
            view="front",
            pose33=np.full((6, 66), 0.1, dtype=np.float32),
            mp_bodycore=np.full((6, 12), 0.2, dtype=np.float32),
            mp_bodycore_valid_ratio=1.0,
            yolo_bodycore=np.full((6, 12), 0.25, dtype=np.float32),
            yolo_bodycore_valid_ratio=1.0,
            mp_fail_ratio=0.0,
            yolo_fail_ratio=0.0,
        ),
        "s2": SampleFeatures(
            sample_id="s2",
            view="front",
            pose33=np.full((6, 66), 0.3, dtype=np.float32),
            mp_bodycore=np.full((6, 12), 0.4, dtype=np.float32),
            mp_bodycore_valid_ratio=1.0,
            yolo_bodycore=np.full((6, 12), 0.45, dtype=np.float32),
            yolo_bodycore_valid_ratio=1.0,
            mp_fail_ratio=0.0,
            yolo_fail_ratio=0.0,
        ),
    }
    pairwise_rows = pairwise_matrix(feats, baseline_bodycore=CALIB_BASELINE)
    assert len(pairwise_rows) == 4

    round1 = {
        "pairwise_rows": pairwise_rows,
        "yolo_conf_thr_sweep": [{"yolo_conf_thr": 0.2, "n_cross_pairs": 2}],
        "per_sample": [{"sample_id": "s1", "view": "front", "extra_note": "keep_me"}],
        "multi_person_gate": [{"sample_id": "s1", "review_required": False}],
    }
    write_calibration_outputs(cal_dir, round1)

    pw_cols, pw_rows = _read_csv_with_header(cal_dir / "calibration_pairwise.csv")
    assert pw_cols == _EXPECTED_CALIB_HEADERS["calibration_pairwise.csv"]
    assert len(pw_rows) == 4
    ps_cols, ps_rows = _read_csv_with_header(cal_dir / "calibration_per_sample.csv")
    assert ps_cols == [*_EXPECTED_CALIB_HEADERS["calibration_per_sample.csv"], "extra_note"]
    assert ps_rows[0]["extra_note"] == "keep_me"

    # 复用同一输出目录进行第二轮（仅多人样本，pairwise_rows 与 conf_sweep 均为空）
    round2 = {
        "pairwise_rows": [],
        "yolo_conf_thr_sweep": [],
        "per_sample": [{"sample_id": "mp_only"}],
        "multi_person_gate": [{"sample_id": "mp_only", "review_required": True}],
    }
    write_calibration_outputs(cal_dir, round2)

    disk_summary = json.loads((cal_dir / "calibration_summary.json").read_text(encoding="utf-8"))
    assert disk_summary == round2

    for empty_csv in ("calibration_pairwise.csv", "calibration_conf_sweep.csv"):
        cols, rows = _read_csv_with_header(cal_dir / empty_csv)
        assert cols == _EXPECTED_CALIB_HEADERS[empty_csv]
        assert rows == []

    ps2_cols, ps2_rows = _read_csv_with_header(cal_dir / "calibration_per_sample.csv")
    assert ps2_cols == _EXPECTED_CALIB_HEADERS["calibration_per_sample.csv"]
    assert [r["sample_id"] for r in ps2_rows] == ["mp_only"]

    gate2_cols, gate2_rows = _read_csv_with_header(cal_dir / "calibration_multi_person_gate.csv")
    assert gate2_cols == _EXPECTED_CALIB_HEADERS["calibration_multi_person_gate.csv"]
    assert [(r["sample_id"], r["review_required"]) for r in gate2_rows] == [("mp_only", "True")]
