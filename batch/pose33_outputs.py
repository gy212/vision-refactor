# -*- coding: utf-8 -*-
"""Pose33 批处理比对结果的表格行拼装、JSONL 与 CSV 写出。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.foundation import to_jsonable

ERROR_RULE_FIELDS: tuple[str, ...] = (
    "video",
    "view",
    "check_id",
    "rule_name",
    "state",
    "skip_reason",
    "violation_ratio",
    "valid_frames",
    "total_frames",
    "detail",
    "missing_landmarks",
)
ERROR_JOINT_FIELDS: tuple[str, ...] = (
    "video",
    "view",
    "joint",
    "mean_dist",
    "p90_dist",
    "max_dist",
    "valid_frames",
)


def _count_state(checks, state: str) -> int | str:
    return "" if checks is None else sum(1 for rc in checks if rc.state == state)


def rule_error_rows(res, label: str) -> list[dict[str, Any]]:
    """统一规则目录的逐视角结论，每个检查项一行；``unable`` 的原因写在 ``skip_reason``/``detail``，不当作合格或不合格。"""
    rows: list[dict[str, Any]] = []
    for view, checks in (("front", res.front_rule_checks), ("side", res.side_rule_checks)):
        for rc in checks or ():
            rows.append(
                {
                    "video": label,
                    "view": str(view),
                    "check_id": str(rc.check_id),
                    "rule_name": str(rc.name),
                    "state": str(rc.state),
                    "skip_reason": str(rc.skip_reason or ""),
                    "violation_ratio": float(rc.violation_ratio),
                    "valid_frames": int(rc.valid_frames),
                    "total_frames": int(rc.total_frames),
                    "detail": str(rc.detail),
                    "missing_landmarks": ",".join(rc.missing_landmarks),
                }
            )
    return rows


def joint_error_rows(res, label: str) -> list[dict[str, Any]]:
    """正/侧两视角的逐关节误差统计行。"""
    rows: list[dict[str, Any]] = []
    for view, joints in (("front", res.front_joint_errors), ("side", res.side_joint_errors)):
        for je in joints or ():
            rows.append(
                {
                    "video": label,
                    "view": str(view),
                    "joint": str(je.joint),
                    "mean_dist": "" if je.mean_dist is None else float(je.mean_dist),
                    "p90_dist": "" if je.p90_dist is None else float(je.p90_dist),
                    "max_dist": "" if je.max_dist is None else float(je.max_dist),
                    "valid_frames": int(je.valid_frames),
                }
            )
    return rows


def pose33_summary_row(res, label: str) -> dict[str, Any]:
    """一个学员的汇总 CSV 行（分数口径：内部 0..1，综合列 ``combined_percent``；不可用时留空）。"""
    return {
        "video": label,
        "front_score": "" if res.front_score is None else float(res.front_score),
        "side_score": "" if res.side_score is None else float(res.side_score),
        "combined_percent": "" if res.combined_percent is None else int(res.combined_percent),
        # 规则只报告（D-3）：问题项数与证据不足项数，不折算分数。
        "front_rule_issues": _count_state(res.front_rule_checks, "violation"),
        "side_rule_issues": _count_state(res.side_rule_checks, "violation"),
        "front_rule_unable": _count_state(res.front_rule_checks, "unable"),
        "side_rule_unable": _count_state(res.side_rule_checks, "unable"),
        "front_segment": ""
        if res.front_segment is None
        else f"{res.front_segment[0]}..{res.front_segment[1]}",
        "side_segment": ""
        if res.side_segment is None
        else f"{res.side_segment[0]}..{res.side_segment[1]}",
        "front_matches": int(len(res.front_matches)),
        "side_matches": int(len(res.side_matches)),
        "pose_variant": str(res.pose_variant),
        "fps": float(res.fps),
    }


def write_pose33_jsonl(path: Path, results: list) -> None:
    """将 pose33 批量比对结果按行写入 ``compare_results.jsonl``。"""
    with path.open("w", encoding="utf-8") as jf:
        for entry in results:
            res, payload_extra = entry[0], entry[4]
            payload = to_jsonable(res)
            if payload_extra:
                payload.update(payload_extra)
            jf.write(json.dumps(payload, ensure_ascii=False) + "\n")
