# -*- coding: utf-8 -*-
"""Pose33 批处理比对结果的表格行拼装、JSONL 与成组原子发布。"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any

from batch.staged_publish import BatchPublishGroup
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


@dataclass(frozen=True)
class Pose33PublishedOutputs:
    """单次 Pose33 批处理成组原子提交的最终产物路径。"""

    csv_path: Path | None
    jsonl_path: Path
    error_rules_path: Path | None = None
    error_joints_path: Path | None = None
    skeleton_paths: tuple[Path, ...] = ()


def pose33_jsonl_records(results: Sequence[Any]) -> Iterator[dict[str, Any]]:
    """按输入顺序生成 Pose33 JSONL 记录字典（兼容 5/6 元组结果项）。"""
    for entry in results:
        res, payload_extra = entry[0], entry[4]
        payload = to_jsonable(res)
        if payload_extra:
            payload.update(payload_extra)
        yield payload


def write_pose33_jsonl(path: Path, results: Sequence[Any]) -> None:
    """将 pose33 批量比对结果按行原子写入 ``compare_results.jsonl``。"""
    with BatchPublishGroup() as group:
        group.stage_jsonl(path, pose33_jsonl_records(results))
        group.commit()


def publish_pose33_outputs(
    out_dir: Path,
    results: Sequence[Any],
    *,
    enable_error_analysis: bool,
    enable_rules: bool,
    staged_skeletons: Sequence[tuple[Path, Path]] = (),
    stop_evt: Event | None = None,
) -> Pose33PublishedOutputs:
    """在单次事务中将骨架与全部请求报表暂存并成组原子提交。"""
    skeleton_targets = tuple(Path(dst) for _src, dst in staged_skeletons)
    published_rules: Path | None = None
    published_joints: Path | None = None
    with BatchPublishGroup(stop_evt=stop_evt) as group:
        # 先排骨架与 JSONL，再排主 CSV，确保主 CSV 被占用时完整触发前序回滚。
        if staged_skeletons:
            group.add_staged(staged_skeletons)
        published_jsonl = group.stage_jsonl(
            out_dir / "compare_results.jsonl",
            pose33_jsonl_records(results),
        )
        published_csv = group.stage_csv(
            out_dir / "compare_results.csv",
            [r[1] for r in results],
        )
        if enable_error_analysis and enable_rules:
            published_rules = group.stage_csv(
                out_dir / "error_rules.csv",
                [x for r in results for x in r[2]],
                ERROR_RULE_FIELDS,
            )
        if enable_error_analysis:
            published_joints = group.stage_csv(
                out_dir / "error_joints.csv",
                [x for r in results for x in r[3]],
                ERROR_JOINT_FIELDS,
            )
        group.commit()
    return Pose33PublishedOutputs(
        csv_path=published_csv,
        jsonl_path=published_jsonl,
        error_rules_path=published_rules,
        error_joints_path=published_joints,
        skeleton_paths=skeleton_targets,
    )
