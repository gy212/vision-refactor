# -*- coding: utf-8 -*-
"""S3 body_core_v1 标定的成对匹配矩阵、一致性指标、baseline 尺度标定与报表输出。

与 ``analysis/calibrate_body_core.py`` 解耦：本模块只负责纯数值统计、成对 DTW 矩阵汇总与
JSON/CSV 落盘，不涉及视频推理或磁盘原始缓存。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from analysis.yolo_report import YOLO_ARTIFACT_METADATA
from core.evaluation import POSE33_BASELINE, match_query, score_from_avg_cost
from core.foundation import find_active_range, motion_energy, write_dict_csv

# pass/fail 参照阈值（预注册口径，见报告头部）：pose33 分数 >= 该值视为 "pass(相似)"。
PASS_SCORE_THR: float = 0.55

_YOLO_METADATA_COLUMNS: tuple[str, ...] = tuple(f"yolo_{key}" for key in YOLO_ARTIFACT_METADATA)

PAIRWISE_CSV_COLUMNS: tuple[str, ...] = (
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
    *_YOLO_METADATA_COLUMNS,
)

CONF_SWEEP_CSV_COLUMNS: tuple[str, ...] = (
    "yolo_conf_thr",
    "corr_yolo_vs_mp_bodycore",
    "mae_yolo_vs_mp_bodycore",
    "passfail_consistency_yolo_vs_pose33",
    "passfail_consistency_yolo_vs_mp_bodycore",
    "n_cross_pairs",
    "yolo_bodycore_valid_ratio_mean",
    "yolo_bodycore_valid_ratio_min",
    "yolo_bodycore_skip_ratio_max",
    *_YOLO_METADATA_COLUMNS,
)

PER_SAMPLE_CSV_COLUMNS: tuple[str, ...] = (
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
    *_YOLO_METADATA_COLUMNS,
)

MULTI_PERSON_GATE_CSV_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "declared_multi_person",
    "max_persons",
    "multi_person_frames",
    "review_required",
    "gate_status",
    "in_calibration_set",
    *_YOLO_METADATA_COLUMNS,
)

_CALIBRATION_CSV_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("calibration_pairwise.csv", "pairwise_rows", PAIRWISE_CSV_COLUMNS),
    ("calibration_conf_sweep.csv", "yolo_conf_thr_sweep", CONF_SWEEP_CSV_COLUMNS),
    ("calibration_per_sample.csv", "per_sample", PER_SAMPLE_CSV_COLUMNS),
    ("calibration_multi_person_gate.csv", "multi_person_gate", MULTI_PERSON_GATE_CSV_COLUMNS),
)


@dataclass
class SampleFeatures:
    """单个样本的三路特征束（YOLO body_core 随 conf_thr 重算）。"""

    sample_id: str
    view: str
    pose33: np.ndarray
    mp_bodycore: np.ndarray
    mp_bodycore_valid_ratio: float
    yolo_bodycore: np.ndarray
    yolo_bodycore_valid_ratio: float
    mp_fail_ratio: float
    yolo_fail_ratio: float


def _active_query(features: np.ndarray) -> np.ndarray:
    if features.shape[0] < 2:
        return features
    energy = motion_energy(features.reshape(features.shape[0], -1))
    a_s, a_e = find_active_range(energy, pad=10)
    a_s = max(0, min(int(a_s), int(features.shape[0] - 1)))
    a_e = max(a_s, min(int(a_e), int(features.shape[0] - 1)))
    return features[a_s : a_e + 1]


def _match(query_feats: np.ndarray, seq_feats: np.ndarray) -> float | None:
    """以 query 活跃区间匹配 seq 整段，返回 avg_cost。"""
    if query_feats.shape[0] == 0 or seq_feats.shape[0] == 0:
        return None
    q = _active_query(query_feats)
    return match_query(q, seq_feats).avg_cost


def _score(avg_cost: float | None, baseline: float) -> float | None:
    if avg_cost is None:
        return None
    return score_from_avg_cost(float(avg_cost), float(baseline))


def pairwise_matrix(
    feats: dict[str, SampleFeatures],
    *,
    baseline_bodycore: float,
    include_cross_view: bool = False,
) -> list[dict]:
    """对 (模板, 视频) 对（视角组内）三路打分，返回逐对记录。"""
    ids = list(feats.keys())
    rows: list[dict] = []
    for tpl_id, vid_id in product(ids, ids):
        tf = feats[tpl_id]
        vf = feats[vid_id]
        same_view = tf.view == vf.view
        if not include_cross_view and not same_view:
            continue
        pose33_cost = _match(tf.pose33, vf.pose33)
        mpbc_cost = _match(tf.mp_bodycore, vf.mp_bodycore)
        yolobc_cost = _match(tf.yolo_bodycore, vf.yolo_bodycore)
        rows.append(
            {
                "template": tpl_id,
                "video": vid_id,
                "self": tpl_id == vid_id,
                "view": tf.view,
                "pose33_avg_cost": pose33_cost,
                "pose33_score": _score(pose33_cost, POSE33_BASELINE),
                "mp_bodycore_avg_cost": mpbc_cost,
                "mp_bodycore_score": _score(mpbc_cost, baseline_bodycore),
                "yolo_bodycore_avg_cost": yolobc_cost,
                "yolo_bodycore_score": _score(yolobc_cost, baseline_bodycore),
                **{f"yolo_{key}": value for key, value in YOLO_ARTIFACT_METADATA.items()},
            }
        )
    return rows


def pearson(a: list, b: list) -> float | None:
    """两组分数的 Pearson 相关系数（样本不足或零方差时返回 None）。"""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    va = np.asarray([p[0] for p in pairs], dtype=np.float64)
    vb = np.asarray([p[1] for p in pairs], dtype=np.float64)
    if np.std(va) < 1e-9 or np.std(vb) < 1e-9:
        return None
    return float(np.corrcoef(va, vb)[0, 1])


def mae(a: list, b: list) -> float | None:
    """两组分数的平均绝对误差。"""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None
    return float(np.mean([abs(x - y) for x, y in pairs]))


def passfail_consistency(ref_scores: list, test_scores: list, thr: float) -> float | None:
    """按阈值 ``thr`` 判定的 pass/fail 一致率。"""
    pairs = [(x, y) for x, y in zip(ref_scores, test_scores) if x is not None and y is not None]
    if not pairs:
        return None
    agree = sum(1 for x, y in pairs if (x >= thr) == (y >= thr))
    return float(agree) / float(len(pairs))


def summarize_pairwise_metrics(rows: list[dict], *, include_self: bool = False) -> dict:
    """按预注册口径汇总跨视频成对指标（self-match 默认剔除）。"""
    metric_rows = rows if include_self else [r for r in rows if not r["self"]]
    pose33_s = [r["pose33_score"] for r in metric_rows]
    mpbc_s = [r["mp_bodycore_score"] for r in metric_rows]
    yolobc_s = [r["yolo_bodycore_score"] for r in metric_rows]
    return {
        "corr_mp_bodycore_vs_pose33": pearson(mpbc_s, pose33_s),
        "corr_yolo_bodycore_vs_mp_bodycore": pearson(yolobc_s, mpbc_s),
        "mae_yolo_bodycore_vs_mp_bodycore": mae(yolobc_s, mpbc_s),
        "mae_mp_bodycore_vs_pose33": mae(mpbc_s, pose33_s),
        "passfail_consistency_mp_bodycore_vs_pose33": passfail_consistency(
            pose33_s, mpbc_s, PASS_SCORE_THR
        ),
        "passfail_consistency_yolo_bodycore_vs_pose33": passfail_consistency(
            pose33_s, yolobc_s, PASS_SCORE_THR
        ),
        "passfail_consistency_yolo_bodycore_vs_mp_bodycore": passfail_consistency(
            mpbc_s, yolobc_s, PASS_SCORE_THR
        ),
        "pass_score_thr": PASS_SCORE_THR,
        "n_pairs": len(metric_rows),
        "n_total_pairs": len(rows),
        "n_cross_pairs": sum(1 for r in rows if not r["self"]),
        "self_matches_included": bool(include_self),
    }


def calibrate_bodycore_baseline(rows_with_pose33: list[dict]) -> dict:
    """按跨样本对的 avg_cost 尺度比标定 body_core baseline（使其分数与 pose33 同尺度）。"""
    cross = [r for r in rows_with_pose33 if not r["self"]]
    pose33_costs = [r["pose33_avg_cost"] for r in cross if r["pose33_avg_cost"] is not None]
    bc_costs = [r["mp_bodycore_avg_cost"] for r in cross if r["mp_bodycore_avg_cost"] is not None]
    if not pose33_costs or not bc_costs:
        return {"baseline": POSE33_BASELINE, "scale_ratio": 1.0, "note": "insufficient data"}
    med_pose33 = float(np.median(pose33_costs))
    med_bc = float(np.median(bc_costs))
    ratio = med_bc / med_pose33 if med_pose33 > 1e-9 else 1.0
    baseline = float(POSE33_BASELINE * ratio)
    return {
        "baseline": round(baseline, 4),
        "scale_ratio": round(ratio, 4),
        "median_pose33_avg_cost": round(med_pose33, 4),
        "median_bodycore_avg_cost": round(med_bc, 4),
        "n_cross_pairs": len(cross),
    }


def _csv_fieldnames(
    base_columns: tuple[str, ...], rows: Sequence[Mapping[str, Any]]
) -> tuple[str, ...]:
    """保留固定表头列序，并将非空行偶发扩展键按首次出现顺序追加在末尾。"""
    cols = list(base_columns)
    seen = set(base_columns)
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                cols.append(key)
    return tuple(cols)


def write_calibration_outputs(out_dir: Path, summary: dict) -> None:
    """写出标定 JSON 汇总与 4 张明细 CSV。"""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "calibration_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for filename, summary_key, base_columns in _CALIBRATION_CSV_SPECS:
        rows = list(summary[summary_key])
        write_dict_csv(
            target_dir / filename,
            rows,
            fieldnames=_csv_fieldnames(base_columns, rows),
        )


def print_calibration_summary(out_dir: Path, summary: dict) -> None:
    """在控制台打印标定关键指标、置信度扫描与多人闸门摘要。"""
    calib, metrics = summary["baseline_calibration"], summary["metrics"]
    print(f"\n[done] 输出目录：{out_dir}")
    print(f"  baseline 标定: {calib}")
    print(
        f"  metrics（跨视频，不含 self-match）: corr(mp_bc,pose33)={metrics['corr_mp_bodycore_vs_pose33']}, "
        f"corr(yolo_bc,mp_bc)={metrics['corr_yolo_bodycore_vs_mp_bodycore']}, "
        f"MAE(yolo_bc,mp_bc)={metrics['mae_yolo_bodycore_vs_mp_bodycore']}"
    )
    print(
        f"  pass/fail 一致率(yolo_bc vs pose33)={metrics['passfail_consistency_yolo_bodycore_vs_pose33']}"
    )
    print("  conf sweep:")
    for r in summary["yolo_conf_thr_sweep"]:
        print(
            f"    thr={r['yolo_conf_thr']:.2f}  corr={r['corr_yolo_vs_mp_bodycore']}  "
            f"MAE={r['mae_yolo_vs_mp_bodycore']}  valid_min={r['yolo_bodycore_valid_ratio_min']}"
        )
    print("  多人闸门:")
    for g in summary["multi_person_gate"]:
        print(
            f"    {g['sample_id']}: max_persons={g['max_persons']} "
            f"multi_frames={g['multi_person_frames']} review_required={g['review_required']}"
        )
