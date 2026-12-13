# -*- coding: utf-8 -*-
"""考试台账行数据模型、评分配置与场次快照的 JSON 序列化和原子写盘。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from core.evaluation import (
    ACTIONS,
    ActionTemplateBinding,
    ExamScoringConfig,
    exam_config as eval_exam_config,
    recalculate_exam_scores,
)
from core.foundation.atomic_io import atomic_write_json
from core.foundation.jsonable import to_jsonable
from core.workflows.exam.boundary import (
    extract_action_scores,
    parse_exam_score_pair,
    parse_finite_float,
    parse_finite_int,
    parse_unit_score,
    portable_exam_path,
    require_nonneg_float,
    require_str_seq,
    safe_seq,
)

EXAM_SESSION_FILENAME = "exam_session.json"
EXAM_SESSION_SCHEMA_VERSION = 1

RowStatus = Literal[
    "pending",
    "recording",
    "processing",
    "completed",
    "failed",
    "skipped",
    "superseded",
    "cancelled",
]
VALID_ROW_STATUSES: frozenset[str] = frozenset(
    {
        "pending",
        "recording",
        "processing",
        "completed",
        "failed",
        "skipped",
        "superseded",
        "cancelled",
    }
)


@dataclass(frozen=True)
class ExamCandidate:
    order: int
    student_id: str
    name: str
    class_name: str = ""
    note: str = ""


@dataclass
class ExamResultRow:
    candidate: ExamCandidate
    status: RowStatus = "pending"
    segment_id: str | None = None
    segment_dir: str | None = None
    front_score: float | None = None  # 0..1
    side_score: float | None = None  # 0..1
    combined_score: float | None = None  # 0..1
    combined_percent: int | None = None  # 0..100
    error_code: str | None = None
    error_message: str | None = None
    warnings: list[str] = field(default_factory=list)
    # 逐动作子分：动作名 → 0..1 分数（宽表导出为「<动作>分」列，×100 一位小数）
    action_scores: dict[str, float] = field(default_factory=dict)
    called_at: str | None = None
    record_started_at: str | None = None
    record_ended_at: str | None = None
    attempt_index: int = 1
    is_scoring_row: bool = True
    row_id: str = ""
    scoring_mode: str = ""
    similarity_score: float | None = None
    rule_score: float | None = None
    violation_count: int = 0
    pass_count: int = 0
    unable_count: int = 0
    needs_review_count: int = 0
    total_deduction_points: float = 0.0
    exam_scoring: dict[str, Any] | None = None
    reviews: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    front_video_path: str = ""
    side_video_path: str = ""

    def __post_init__(self) -> None:
        if not self.row_id:
            self.row_id = f"{self.candidate.student_id}#{self.attempt_index}@{self.candidate.order}"


def local_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _normalize_template_entry(raw: Any) -> dict[str, str | None]:
    if isinstance(raw, ActionTemplateBinding):
        front = str(raw.front_template) if raw.front_template is not None else None
        side = str(raw.side_template) if raw.side_template is not None else None
        return {"front": front, "side": side}
    if isinstance(raw, Mapping):
        front_val = raw.get("front") if "front" in raw else raw.get("front_template")
        side_val = raw.get("side") if "side" in raw else raw.get("side_template")
        front = str(front_val).strip() if front_val is not None and str(front_val).strip() else None
        side = str(side_val).strip() if side_val is not None and str(side_val).strip() else None
        return {"front": front, "side": side}
    raise TypeError("模板绑定必须是 ActionTemplateBinding 或 Mapping")


def prepare_session_exam_config(
    current: ExamScoringConfig | None,
    incoming: ExamScoringConfig | None,
    *,
    resumed_snapshot: bool,
) -> ExamScoringConfig | None:
    """开考时按是否从历史快照续考决定是否冻结规则阈值快照。"""
    if incoming is not None:
        if resumed_snapshot and incoming == current:
            return current
        return eval_exam_config.freeze_exam_rule_config(incoming)
    if current is not None and not resumed_snapshot:
        return eval_exam_config.freeze_exam_rule_config(current)
    return current


def build_segment_exam_meta(run_id: str, row: ExamResultRow) -> dict[str, Any]:
    """生成写入片段结果 JSON 的考生信息（``ResultSpec.exam``），供录后结果按 run_id 回填台账。"""
    candidate = row.candidate
    return {
        "exam_run_id": str(run_id) if run_id else None,
        "student_id": candidate.student_id,
        "student_name": candidate.name,
        "student_order": candidate.order,
        "attempt_index": row.attempt_index,
    }


def exam_config_to_dict(
    cfg: ExamScoringConfig | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """将 ``ExamScoringConfig`` 或其字典形式规范化为可 JSON 持久化的字典。"""
    if cfg is None:
        return None
    if isinstance(cfg, ExamScoringConfig):
        out: dict[str, Any] = {
            "actions": list(cfg.actions),
            "stance": str(cfg.stance),
            "scoring_mode": str(cfg.scoring_mode),
            "similarity_weight": float(cfg.similarity_weight),
            "rule_weight": float(cfg.rule_weight),
            "default_deduction": float(cfg.default_deduction),
            "rule_deductions": {str(k): float(v) for k, v in cfg.rule_deductions.items()},
            "disabled_checks": list(cfg.disabled_checks),
            "templates": {
                act: _normalize_template_entry(binding) for act, binding in cfg.templates.items()
            },
        }
        if cfg.rule_config is not None:
            out["rule_config"] = eval_exam_config.normalize_rule_config_snapshot(cfg.rule_config)
        return out
    if not isinstance(cfg, Mapping):
        raise TypeError("exam_config 必须是 ExamScoringConfig 或 Mapping")
    raw_templates = cfg.get("templates")
    templates: dict[str, dict[str, str | None]] = {}
    if raw_templates is not None:
        if not isinstance(raw_templates, Mapping):
            raise TypeError("exam_config.templates 必须是 Mapping")
        for act, binding in raw_templates.items():
            key = str(act).strip()
            if key:
                templates[key] = _normalize_template_entry(binding)
    raw_ded = cfg.get("rule_deductions")
    if raw_ded is not None and not isinstance(raw_ded, Mapping):
        raise TypeError("exam_config.rule_deductions 必须是 Mapping")
    rule_deductions = (
        {
            str(k).strip(): require_nonneg_float(v, f"rule_deductions[{k!r}]", max_val=100.0)
            for k, v in raw_ded.items()
            if str(k).strip()
        }
        if isinstance(raw_ded, Mapping)
        else {}
    )
    out = {
        "actions": require_str_seq(cfg.get("actions"), "actions"),
        "stance": str(cfg.get("stance") or "left").strip(),
        "scoring_mode": str(cfg.get("scoring_mode") or "hybrid").strip(),
        "similarity_weight": require_nonneg_float(
            cfg.get("similarity_weight", 0.4), "similarity_weight"
        ),
        "rule_weight": require_nonneg_float(cfg.get("rule_weight", 0.6), "rule_weight"),
        "default_deduction": require_nonneg_float(
            cfg.get("default_deduction", 5.0), "default_deduction", max_val=100.0
        ),
        "rule_deductions": rule_deductions,
        "disabled_checks": require_str_seq(cfg.get("disabled_checks"), "disabled_checks"),
        "templates": templates,
    }
    rule_cfg = eval_exam_config.normalize_rule_config_snapshot(cfg.get("rule_config"))
    if rule_cfg is not None:
        out["rule_config"] = rule_cfg
    return out


def exam_config_from_dict(raw: Mapping[str, Any] | None) -> ExamScoringConfig | None:
    """从持久化字典恢复 ``ExamScoringConfig``。"""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("exam_config 必须是 Mapping")
    normalized = exam_config_to_dict(raw)
    assert normalized is not None
    bindings = {
        act: ActionTemplateBinding(act, entry.get("front"), entry.get("side"))
        for act, entry in normalized["templates"].items()
    }
    return ExamScoringConfig(
        actions=normalized["actions"],
        stance=normalized["stance"],
        scoring_mode=normalized["scoring_mode"],  # type: ignore[arg-type]
        similarity_weight=normalized["similarity_weight"],
        rule_weight=normalized["rule_weight"],
        default_deduction=normalized["default_deduction"],
        rule_deductions=normalized["rule_deductions"],
        disabled_checks=normalized["disabled_checks"],
        templates=bindings,
        rule_config=normalized.get("rule_config"),
    )


def candidate_to_dict(candidate: ExamCandidate) -> dict[str, Any]:
    """将 ``ExamCandidate`` 转为 JSON 字典。"""
    return {
        "order": int(candidate.order),
        "student_id": str(candidate.student_id),
        "name": str(candidate.name),
        "class_name": str(candidate.class_name),
        "note": str(candidate.note),
    }


def candidate_from_dict(raw: Mapping[str, Any]) -> ExamCandidate:
    """从 JSON 字典恢复 ``ExamCandidate``；缺少必填字段抛 ``ValueError``。"""
    if not isinstance(raw, Mapping):
        raise ValueError("candidate 必须是对象")
    order = parse_finite_int(raw.get("order"))
    if order is None:
        raise ValueError("candidate.order 缺失或无效")
    student_id = str(raw.get("student_id") or "").strip()
    name = str(raw.get("name") or "").strip()
    if not student_id or not name:
        raise ValueError("candidate 缺少 student_id 或 name")
    return ExamCandidate(
        order=order,
        student_id=student_id,
        name=name,
        class_name=str(raw.get("class_name") or ""),
        note=str(raw.get("note") or ""),
    )


def _normalize_reviews(raw: Any) -> dict[str, dict[str, dict[str, Any]]]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for act, check_map in raw.items():
        if not isinstance(act, str) or not isinstance(check_map, Mapping):
            continue
        cleaned: dict[str, dict[str, Any]] = {}
        for cid, entry in check_map.items():
            if isinstance(cid, str) and isinstance(entry, Mapping):
                cleaned[cid] = deepcopy(dict(entry))
        if cleaned:
            out[act] = cleaned
    return out


def row_to_dict(row: ExamResultRow, *, run_dir: Path | str | None = None) -> dict[str, Any]:
    """将 ``ExamResultRow`` 完整序列化为 JSON 字典；提供 ``run_dir`` 时优先输出相对路径。"""
    base_dir = Path(run_dir) if run_dir is not None else None
    seg_dir = portable_exam_path(row.segment_dir, run_dir=base_dir)
    front_vp = portable_exam_path(str(row.front_video_path or ""), run_dir=base_dir) or ""
    side_vp = portable_exam_path(str(row.side_video_path or ""), run_dir=base_dir) or ""
    return {
        "row_id": row.row_id,
        "candidate": candidate_to_dict(row.candidate),
        "status": row.status,
        "segment_id": row.segment_id,
        "segment_dir": seg_dir,
        "front_score": row.front_score,
        "side_score": row.side_score,
        "combined_score": row.combined_score,
        "combined_percent": row.combined_percent,
        "error_code": row.error_code,
        "error_message": row.error_message,
        "warnings": list(row.warnings),
        "action_scores": {str(k): float(v) for k, v in row.action_scores.items()},
        "called_at": row.called_at,
        "record_started_at": row.record_started_at,
        "record_ended_at": row.record_ended_at,
        "attempt_index": int(row.attempt_index),
        "is_scoring_row": bool(row.is_scoring_row),
        "scoring_mode": row.scoring_mode,
        "similarity_score": row.similarity_score,
        "rule_score": row.rule_score,
        "violation_count": int(row.violation_count),
        "pass_count": int(row.pass_count),
        "unable_count": int(row.unable_count),
        "needs_review_count": int(row.needs_review_count),
        "total_deduction_points": float(row.total_deduction_points),
        "exam_scoring": to_jsonable(row.exam_scoring) if row.exam_scoring is not None else None,
        "reviews": to_jsonable(row.reviews),
        "front_video_path": front_vp,
        "side_video_path": side_vp,
    }


def row_from_dict(raw: Mapping[str, Any], *, warnings: list[str] | None = None) -> ExamResultRow:
    """从 JSON 字典恢复 ``ExamResultRow``，并按域边界校验成绩字段。"""
    if not isinstance(raw, Mapping):
        raise ValueError("row 必须是对象")
    cand_raw = raw.get("candidate")
    if not isinstance(cand_raw, Mapping):
        raise ValueError("row.candidate 缺失")
    candidate = candidate_from_dict(cand_raw)
    status_raw = str(raw.get("status") or "pending")
    status: RowStatus = status_raw if status_raw in VALID_ROW_STATUSES else "pending"  # type: ignore[assignment]
    action_scores = extract_action_scores(raw.get("action_scores"))
    raw_scoring = raw.get("exam_scoring")
    exam_scoring = deepcopy(dict(raw_scoring)) if isinstance(raw_scoring, Mapping) else None
    es = exam_scoring or {}
    scoring_mode = str(raw.get("scoring_mode") or es.get("scoring_mode") or "")
    sim_score = parse_unit_score(raw.get("similarity_score", es.get("similarity_score")))
    rule_score = parse_unit_score(raw.get("rule_score", es.get("rule_score")))
    row_warnings = [str(w) for w in safe_seq(raw.get("warnings"))]
    field_warnings: list[str] = []
    combined_score, combined_percent = parse_exam_score_pair(
        raw.get("combined_score", es.get("combined_score")),
        raw.get("combined_percent", es.get("combined_percent")),
        label=f"成绩行 {candidate.student_id}",
        warnings=field_warnings,
    )
    if exam_scoring is not None:
        if (
            "combined_score" in exam_scoring
            and parse_unit_score(exam_scoring["combined_score"]) is None
        ):
            exam_scoring["combined_score"] = None
        if (
            "combined_percent" in exam_scoring
            and parse_finite_int(exam_scoring["combined_percent"], min_val=0, max_val=100) is None
        ):
            exam_scoring["combined_percent"] = None
    for msg in field_warnings:
        if warnings is not None:
            warnings.append(msg)
        if msg not in row_warnings:
            row_warnings.append(msg)
    attempt_index = parse_finite_int(raw.get("attempt_index"), min_val=1) or 1
    viol_cnt = parse_finite_int(raw.get("violation_count", es.get("violation_count")), min_val=0)
    pass_cnt = parse_finite_int(raw.get("pass_count", es.get("pass_count")), min_val=0)
    unable_cnt = parse_finite_int(raw.get("unable_count", es.get("unable_count")), min_val=0)
    review_cnt = parse_finite_int(
        raw.get("needs_review_count", es.get("needs_review_count")), min_val=0
    )
    total_ded = parse_finite_float(
        raw.get("total_deduction_points", es.get("total_deduction_points")), min_val=0.0
    )
    return ExamResultRow(
        candidate=candidate,
        status=status,
        segment_id=_opt_str(raw.get("segment_id")),
        segment_dir=_opt_str(raw.get("segment_dir")),
        front_score=parse_unit_score(raw.get("front_score")),
        side_score=parse_unit_score(raw.get("side_score")),
        combined_score=combined_score,
        combined_percent=combined_percent,
        error_code=_opt_str(raw.get("error_code")),
        error_message=_opt_str(raw.get("error_message")),
        warnings=row_warnings,
        action_scores=action_scores,
        called_at=_opt_str(raw.get("called_at")),
        record_started_at=_opt_str(raw.get("record_started_at")),
        record_ended_at=_opt_str(raw.get("record_ended_at")),
        attempt_index=attempt_index,
        is_scoring_row=bool(raw.get("is_scoring_row", True)),
        row_id=str(raw.get("row_id") or ""),
        scoring_mode=scoring_mode,
        similarity_score=sim_score,
        rule_score=rule_score,
        violation_count=viol_cnt or 0,
        pass_count=pass_cnt or 0,
        unable_count=unable_cnt or 0,
        needs_review_count=review_cnt or 0,
        total_deduction_points=total_ded or 0.0,
        exam_scoring=exam_scoring,
        reviews=_normalize_reviews(raw.get("reviews")),
        front_video_path=str(raw.get("front_video_path") or ""),
        side_video_path=str(raw.get("side_video_path") or ""),
    )


def build_session_snapshot(
    run_dir: Path | str,
    rows: Iterable[ExamResultRow],
    *,
    roster: Iterable[ExamCandidate] = (),
    exam_config: ExamScoringConfig | Mapping[str, Any] | None = None,
    phase: str = "",
    pending_queue: Iterable[ExamCandidate] = (),
    run_id: str = "",
    created_at: str = "",
    session_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """组装 ``exam_session.json``（``schemaVersion=1``）的完整持久化载荷。"""
    target_dir = Path(run_dir)
    row_list = list(rows)
    roster_list = list(roster)
    if not roster_list and row_list:
        seen_ids: set[str] = set()
        for r in row_list:
            if r.candidate.student_id not in seen_ids:
                seen_ids.add(r.candidate.student_id)
                roster_list.append(r.candidate)
    pending_list = list(pending_queue)
    if not pending_list:
        pending_list = [
            r.candidate for r in row_list if r.status in {"pending", "recording", "processing"}
        ]
    now_ts = local_timestamp()
    resolved_run_id = str(run_id or target_dir.name.removeprefix("exam_"))
    resolved_phase = str(phase or "").strip()
    if not resolved_phase:
        if pending_list:
            resolved_phase = "ready"
        elif row_list:
            resolved_phase = "completed"
        else:
            resolved_phase = "idle"
    return {
        "schemaVersion": EXAM_SESSION_SCHEMA_VERSION,
        "run_id": resolved_run_id,
        "run_dir": str(target_dir),
        "phase": resolved_phase,
        "created_at": created_at or now_ts,
        "updated_at": now_ts,
        "exam_config": exam_config_to_dict(exam_config),
        "session_config": dict(session_config) if isinstance(session_config, Mapping) else {},
        "roster": [candidate_to_dict(c) for c in roster_list],
        "pending_queue": [candidate_to_dict(c) for c in pending_list],
        "rows": [row_to_dict(r, run_dir=target_dir) for r in row_list],
    }


def write_session_snapshot(run_dir: Path | str, payload: Mapping[str, Any]) -> Path:
    """原子写入 ``<run_dir>/exam_session.json``。"""
    target_dir = Path(run_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    session_path = target_dir / EXAM_SESSION_FILENAME
    atomic_write_json(session_path, dict(payload), trailing_newline=True)
    return session_path


def _sync_row_scoring_fields(
    row: ExamResultRow, updated_scoring: dict[str, Any], reviews_copy: dict[str, Any]
) -> ExamResultRow:
    use_id_keys = any(
        str(act.get("action") or "") in row.action_scores
        and str(act.get("action_label") or "") not in row.action_scores
        for act in updated_scoring["actions"]
    )
    action_scores: dict[str, float] = {}
    for act in updated_scoring["actions"]:
        act_id = str(act.get("action") or "")
        key = act_id if use_id_keys else str(act.get("action_label") or ACTIONS.get(act_id, act_id))
        if act.get("final_score") is not None:
            action_scores[key] = float(act["final_score"])

    raw_c = updated_scoring["combined_score"]
    raw_p = updated_scoring["combined_percent"]
    row.reviews = reviews_copy
    row.exam_scoring = updated_scoring
    row.scoring_mode = str(updated_scoring["scoring_mode"])
    row.similarity_score = updated_scoring["similarity_score"]
    row.rule_score = updated_scoring["rule_score"]
    row.combined_score = None if raw_c is None else float(raw_c)
    row.combined_percent = None if raw_p is None else int(raw_p)
    row.violation_count = int(updated_scoring["violation_count"])
    row.pass_count = int(updated_scoring["pass_count"])
    row.unable_count = int(updated_scoring["unable_count"])
    row.needs_review_count = int(updated_scoring["needs_review_count"])
    row.total_deduction_points = float(updated_scoring["total_deduction_points"])
    row.action_scores = action_scores
    return row


def apply_row_review_override(
    row: ExamResultRow,
    action: str,
    check_id: str,
    verdict: str | None,
    note: str = "",
    *,
    exam_config: Mapping[str, Any] | None = None,
) -> ExamResultRow:
    """应用或撤销考官复核改判，调用 ``recalculate_exam_scores``（SSOT）重算并回写行字段。"""
    old_scoring = row.exam_scoring
    if not isinstance(old_scoring, Mapping) or not old_scoring.get("actions"):
        raise ValueError("该考生行尚无考试规则评分明细，无法复核改判")
    matching_actions = [
        act for act in old_scoring["actions"] if str(act.get("action") or "") == action
    ]
    if not matching_actions:
        raise ValueError(f"未找到动作：{action!r}")
    if not any(
        str(chk.get("check_id") or "") == check_id
        for act in matching_actions
        for chk in (act.get("checks") or ())
    ):
        raise ValueError(f"动作 {action!r} 中未找到检查项：{check_id!r}")

    reviews_copy = deepcopy(row.reviews)
    recalc_reviews = deepcopy(row.reviews)
    if verdict is None:
        if action in reviews_copy:
            reviews_copy[action].pop(check_id, None)
            if not reviews_copy[action]:
                reviews_copy.pop(action, None)
        recalc_reviews.setdefault(action, {})[check_id] = None  # type: ignore[assignment]
    else:
        entry = {"verdict": str(verdict), "note": str(note or "")}
        reviews_copy.setdefault(action, {})[check_id] = entry
        recalc_reviews.setdefault(action, {})[check_id] = dict(entry)

    cfg = exam_config or {}

    def _cfg_num(key: str, default: float) -> float:
        val = parse_finite_float(old_scoring.get(key))
        if val is None:
            val = parse_finite_float(cfg.get(key))
        return default if val is None else val

    rule_deductions = (
        old_scoring["rule_deductions"]
        if "rule_deductions" in old_scoring and old_scoring["rule_deductions"] is not None
        else cfg.get("rule_deductions")
    )
    updated_scoring = recalculate_exam_scores(
        old_scoring["actions"],
        scoring_mode=str(old_scoring.get("scoring_mode") or cfg.get("scoring_mode") or "hybrid"),  # type: ignore[arg-type]
        similarity_weight=_cfg_num("similarity_weight", 0.4),
        rule_weight=_cfg_num("rule_weight", 0.6),
        default_deduction=_cfg_num("default_deduction", 5.0),
        rule_deductions=rule_deductions,
        reviews=recalc_reviews,
        stance=str(old_scoring.get("stance") or cfg.get("stance") or "left"),
    )
    for extra_key in (
        "capture",
        "diagnostics",
        "alignment",
        "evidence_catalog",
        "evidence",
        "rule_version",
        "needs_rerecord",
        "rule_config",
    ):
        if extra_key in old_scoring and extra_key not in updated_scoring:
            updated_scoring[extra_key] = deepcopy(old_scoring[extra_key])
    return _sync_row_scoring_fields(row, updated_scoring, reviews_copy)
