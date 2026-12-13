# -*- coding: utf-8 -*-
"""考试规则正侧视角融合、扣分换算与考官复核重算的唯一事实来源（SSOT）。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from core.evaluation.action_catalog import ACTIONS, STANCES
from core.evaluation.rules.adapters import RuleCheck
from core.evaluation.rules.verdict_summary import summarize_check_verdict
from core.evaluation.rules.sanda_v5 import (
    FeedbackConfig,
    check_view_weights,
    select_practice_checks,
)
from core.evaluation.scoring.exam_config import (
    DEFAULT_EXAM_DEDUCTION,
    ExamScoringMode,
    VALID_EXAM_SCORING_MODES,
    validate_deduction_map,
    validate_deduction_value,
    validate_finite_number,
)
from core.evaluation.view_weights import fuse_weighted_support
from core.foundation.jsonable import to_jsonable
from core.media.segment_layout import VIEW_LABELS

_MISSING = object()


def _extract_view_checks(view_reports: Mapping[str, Any]) -> dict[str, dict[str, RuleCheck]]:
    by_view: dict[str, dict[str, RuleCheck]] = {}
    for view in ("front", "side"):
        if view not in view_reports:
            continue
        raw = view_reports[view]
        if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], Mapping):
            checks_seq = raw[0]
        else:
            checks_seq = raw
        by_view[view] = {rc.check_id: rc for rc in checks_seq}
    return by_view


def _scale_evidence_details(
    rc: RuleCheck, view: str, weight: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    for raw_detail in rc.evidence_details:
        item = deepcopy(dict(raw_detail))
        if item.get("purpose") != "observation" and item.get("view") == view:
            item["weight"] = float(weight)
        details.append(item)
    catalog = [deepcopy(dict(frame)) for frame in rc.evidence_catalog]
    return details, catalog


def _collect_evidence(
    required_views: list[str],
    by_view: Mapping[str, Mapping[str, RuleCheck]],
    cid: str,
    weights: Mapping[str, float],
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    measurements: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    catalog_by_id: dict[str, dict[str, Any]] = {}
    for view in required_views:
        rc = by_view.get(view, {}).get(cid)
        if rc is None:
            continue
        quality = (rc.valid_frames / rc.total_frames) if rc.total_frames else 0.0
        entry: dict[str, Any] = {
            "view": view,
            "validFrames": int(rc.valid_frames),
            "totalFrames": int(rc.total_frames),
            "validRatio": float(quality),
            "violationRatio": float(rc.violation_ratio) if rc.valid_frames else None,
            "baseWeight": float(weights[view]),
            "values": to_jsonable(rc.measurements),
            "verdictMode": rc.verdict_mode,
            "triggerRatio": float(rc.trigger_ratio),
            "settledFrames": rc.settled_frames,
            "instances": to_jsonable(rc.instances),
        }
        if rc.state != "unable":
            entry["issueObserved"] = rc.state == "violation"
        measurements.append(entry)
        view_details, view_catalog = _scale_evidence_details(
            rc, view, float(weights[view]) * quality
        )
        details.extend(view_details)
        for frame in view_catalog:
            fid = str(frame.get("id") or "")
            if fid and fid not in catalog_by_id:
                catalog_by_id[fid] = frame
    refs = list(dict.fromkeys(str(d["ref"]) for d in details if d.get("ref")))
    return measurements, refs, details, list(catalog_by_id.values())


def _fuse_single_view(
    view: str,
    by_view: Mapping[str, Mapping[str, RuleCheck]],
    cid: str,
    weights: Mapping[str, float],
    cfg: FeedbackConfig,
    measurements: Sequence[Mapping[str, Any]],
) -> tuple[str, str | None, str, dict[str, Any]]:
    fusion = {
        "method": "primary_view",
        "baseWeights": dict(weights),
        "effectiveWeights": {},
        "support": None,
        "threshold": float(cfg.fusion_support),
    }
    rc = by_view.get(view, {}).get(cid)
    if view not in by_view or rc is None:
        return "unable", "phase_not_found", f"缺少{VIEW_LABELS[view]}视频，无法检查这一项", fusion
    if rc.state == "unable":
        return rc.state, rc.skip_reason, rc.detail or "暂无法判断", fusion
    reason = summarize_check_verdict(status=rc.state, measurements=measurements, fusion=fusion)
    return rc.state, rc.skip_reason, reason, fusion


def _fuse_multi_view(
    required_views: list[str],
    by_view: Mapping[str, Mapping[str, RuleCheck]],
    cid: str,
    weights: Mapping[str, float],
    cfg: FeedbackConfig,
    measurements: Sequence[Mapping[str, Any]],
) -> tuple[str, str | None, str, dict[str, Any]]:
    fusion: dict[str, Any] = {
        "method": "weighted_support",
        "baseWeights": dict(weights),
        "effectiveWeights": {},
        "support": None,
        "threshold": float(cfg.fusion_support),
    }
    missing_views = [v for v in required_views if v not in by_view or cid not in by_view[v]]
    if missing_views:
        labels = "、".join(VIEW_LABELS[v] for v in missing_views)
        return "unable", "phase_not_found", f"缺少{labels}视频，无法融合判断这一项", fusion

    unable_views = [v for v in required_views if by_view[v][cid].state == "unable"]
    if unable_views:
        skip = next(
            (by_view[v][cid].skip_reason for v in unable_views if by_view[v][cid].skip_reason),
            "insufficient_valid_frames",
        )
        reason = "；".join(
            f"{VIEW_LABELS[v]}：{by_view[v][cid].detail}"
            for v in unable_views
            if by_view[v][cid].detail
        )
        return "unable", skip, reason or "正侧视角关键点或阶段不足，无法融合判断", fusion

    observations = {
        v: (
            by_view[v][cid].state == "violation",
            float(weights[v])
            * (
                (by_view[v][cid].valid_frames / by_view[v][cid].total_frames)
                if by_view[v][cid].total_frames
                else 0.0
            ),
        )
        for v in required_views
    }
    fused = fuse_weighted_support(observations, cfg.fusion_support)
    if fused.zero_weight:
        return "unable", "insufficient_valid_frames", "正侧有效帧权重为 0，无法融合判断", fusion

    fusion["effectiveWeights"] = fused.effective_weights
    fusion["support"] = fused.support
    if fused.decision in ("violation", "pass"):
        reason = summarize_check_verdict(
            status=fused.decision, measurements=measurements, fusion=fusion
        )
        return fused.decision, None, reason, fusion
    return "unable", None, "正侧加权证据接近，暂不能确定，请考官复核", fusion


def fuse_exam_view_checks(
    view_reports: Mapping[str, Any],
    action: str,
    stance: str,
    cfg: FeedbackConfig,
    *,
    default_deduction: float = DEFAULT_EXAM_DEDUCTION,
    rule_deductions: Mapping[str, float] | None = None,
    disabled_checks: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """将 ``judge_views`` 产出的正/侧逐视角 ``RuleCheck`` 融合为每条检查项唯一一行的考试结论。"""
    default_ded = validate_deduction_value(default_deduction, "default_deduction")
    deduction_map = validate_deduction_map(rule_deductions)
    by_view = _extract_view_checks(view_reports)
    catalog, _, _ = select_practice_checks(
        action,
        stance,
        pose_variant=cfg.pose_variant,
        disabled_checks=tuple(disabled_checks or ()),
        cfg=cfg,
    )
    action_label = ACTIONS.get(action, action)
    fused: list[dict[str, Any]] = []
    for check_meta in catalog:
        cid = check_meta["id"]
        weights = check_view_weights(check_meta, cfg)
        required_views = [v for v in ("front", "side") if weights.get(v, 0.0) > 0]
        if all(v in by_view for v in required_views) and all(
            cid not in by_view[v] for v in required_views
        ):
            # 视图已传入但未返回该检查项，说明在 judge_views 中已被共享开关关闭。
            continue

        measurements, refs, details, frame_catalog = _collect_evidence(
            required_views, by_view, cid, weights
        )
        if len(required_views) == 1:
            row_view = required_views[0]
            machine_status, skip_reason, reason, fusion = _fuse_single_view(
                row_view, by_view, cid, weights, cfg, measurements
            )
        else:
            row_view = "any"
            machine_status, skip_reason, reason, fusion = _fuse_multi_view(
                required_views, by_view, cid, weights, cfg, measurements
            )

        deduction_points = float(deduction_map.get(cid, default_ded))
        applied = deduction_points if machine_status == "violation" else 0.0
        fused.append(
            {
                "check_id": cid,
                "code": str(check_meta.get("code") or ""),
                "action": action,
                "action_label": action_label,
                "segment": str(check_meta.get("segment") or ""),
                "segment_label": str(check_meta.get("segmentLabel") or ""),
                "phase": str(check_meta.get("phase") or ""),
                "phase_label": str(check_meta.get("phaseLabel") or ""),
                "name": str(check_meta.get("name") or ""),
                "body_part": str(check_meta.get("bodyPart") or ""),
                "description": str(check_meta.get("standard") or ""),
                "standard": str(check_meta.get("standard") or ""),
                "source": str(check_meta.get("source") or ""),
                "view": row_view,
                "machine_status": machine_status,
                "effective_status": machine_status,
                "deduction_points": deduction_points,
                "applied_deduction": applied,
                "needs_review": machine_status == "unable",
                "skip_reason": skip_reason,
                "reason": reason,
                "fusion": fusion,
                "measurements": measurements,
                "evidence_refs": refs,
                "evidence_details": details,
                "evidence_catalog": frame_catalog,
                "review": None,
            }
        )
    return fused


def _resolve_review_target(
    review_dict: Mapping[str, Any], *, machine_status: str = "unable"
) -> str | None:
    if "verdict" in review_dict:
        raw_verdict = review_dict["verdict"]
        if raw_verdict is None and not review_dict.get("status"):
            return None
        if raw_verdict is not None:
            verdict = str(raw_verdict).strip()
            if verdict not in ("pass", "violation"):
                raise ValueError(f"不支持的复核改判结论：{verdict!r}")
            return verdict
    raw_status = review_dict.get("status")
    if raw_status is None:
        return None
    status = str(raw_status).strip()
    if status == "confirmed":
        if machine_status in ("pass", "violation"):
            return machine_status
        raise ValueError("unable 状态不能使用 'confirmed' 复核，必须明确裁定为 pass 或 violation")
    mapping = {
        "revoked": "pass",
        "adjudicated_pass": "pass",
        "pass": "pass",
        "adjudicated_violation": "violation",
        "violation": "violation",
    }
    if status not in mapping:
        raise ValueError(f"不支持的复核状态：{status!r}")
    return mapping[status]


def apply_review_override(
    check_dict: Mapping[str, Any], review_dict: Mapping[str, Any] | None
) -> dict[str, Any]:
    """应用或恢复考官复核改判；返回新检查项字典，不原地篡改入参。"""
    updated = deepcopy(dict(check_dict))
    machine_status = str(updated.get("machine_status") or "unable")
    if machine_status not in ("violation", "pass", "unable"):
        raise ValueError(f"非法机判状态：{machine_status!r}")
    deduction_points = validate_deduction_value(
        updated.get("deduction_points", 0.0), "deduction_points"
    )
    updated["deduction_points"] = deduction_points

    target = (
        _resolve_review_target(review_dict, machine_status=machine_status)
        if review_dict is not None
        else None
    )
    if target is None or review_dict is None:
        updated["effective_status"] = machine_status
        updated["applied_deduction"] = deduction_points if machine_status == "violation" else 0.0
        updated["needs_review"] = machine_status == "unable"
        updated["review"] = None
        return updated

    if machine_status == "violation" and target == "pass":
        review_status = "revoked"
    elif target == machine_status:
        review_status = "confirmed"
    elif target == "violation":
        review_status = "adjudicated_violation"
    else:
        review_status = "adjudicated_pass"

    review_payload = {
        str(k): deepcopy(v) for k, v in review_dict.items() if k not in ("status", "verdict")
    }
    note = review_payload.get("note", "")
    review_payload["status"] = review_status
    review_payload["verdict"] = target
    review_payload["note"] = "" if note is None else str(note)

    updated["effective_status"] = target
    updated["applied_deduction"] = deduction_points if target == "violation" else 0.0
    updated["needs_review"] = False
    updated["review"] = review_payload
    return updated


def _normalized_weights(
    scoring_mode: ExamScoringMode, similarity_weight: float, rule_weight: float
) -> tuple[float, float]:
    if scoring_mode not in VALID_EXAM_SCORING_MODES:
        raise ValueError(f"不支持的计分模式：{scoring_mode!r}")
    sim_w = validate_finite_number(similarity_weight, "similarity_weight", min_value=0.0)
    rul_w = validate_finite_number(rule_weight, "rule_weight", min_value=0.0)
    if scoring_mode == "rules_only":
        return 0.0, 1.0
    if scoring_mode == "template_only":
        return 1.0, 0.0
    total = sim_w + rul_w
    if total <= 0.0:
        raise ValueError("hybrid 模式下 similarity_weight 与 rule_weight 不能同时为 0")
    return sim_w / total, rul_w / total


def _lookup_review(
    reviews: Mapping[Any, Any] | None, action: str, check_id: str, existing: Any
) -> Any:
    if reviews is None:
        return existing
    if (action, check_id) in reviews:
        return reviews[(action, check_id)]
    action_map = reviews.get(action)
    if isinstance(action_map, Mapping) and check_id in action_map:
        return action_map[check_id]
    if check_id in reviews:
        return reviews[check_id]
    return existing


def _resolve_action_final_score(
    action: str,
    *,
    scoring_mode: ExamScoringMode,
    sim_score: float | None,
    rule_score: float | None,
    norm_sim_w: float,
    norm_rule_w: float,
    sim_unavailable: bool,
) -> float | None:
    if scoring_mode == "rules_only":
        assert rule_score is not None
        return float(rule_score)
    if scoring_mode == "template_only":
        if sim_score is None:
            if not sim_unavailable:
                raise ValueError(f"动作 {action} 在 template_only 模式下缺少 similarity_score")
            return None
        return float(sim_score)
    if norm_sim_w > 0.0 and sim_score is None:
        if not sim_unavailable:
            raise ValueError(f"动作 {action} 在 hybrid 模式下缺少 similarity_score")
        # 模板相似度不可用时不抛错、不给伪相似度分，暂按规则分给出暂定成绩并标注待复核。
        return None if rule_score is None else float(rule_score)
    sim_val = 0.0 if sim_score is None else float(sim_score)
    rule_val = 0.0 if rule_score is None else float(rule_score)
    return float(norm_sim_w * sim_val + norm_rule_w * rule_val)


def _recalculate_action(
    act_res: Mapping[str, Any],
    *,
    scoring_mode: ExamScoringMode,
    norm_sim_w: float,
    norm_rule_w: float,
    default_deduction: float,
    deduction_map: Mapping[str, float],
    reviews: Mapping[Any, Any] | None,
    stance: str,
    override_stance: bool = False,
) -> dict[str, Any]:
    action = str(act_res["action"])
    action_label = str(act_res.get("action_label") or ACTIONS.get(action, action))
    act_stance = stance if override_stance else str(act_res.get("stance") or stance)
    if act_stance not in STANCES:
        raise ValueError(f"左右式仅支持 left 或 right，当前为 {act_stance!r}")
    raw_sim = act_res.get("similarity_score")
    sim_score = (
        validate_finite_number(raw_sim, "similarity_score", min_value=0.0, max_value=1.0)
        if raw_sim is not None
        else None
    )

    recalc_checks: list[dict[str, Any]] = []
    for raw_chk in act_res.get("checks", ()):
        chk = deepcopy(dict(raw_chk))
        cid = str(chk["check_id"])
        chk["deduction_points"] = float(deduction_map.get(cid, default_deduction))
        review_val = _lookup_review(reviews, action, cid, chk.get("review"))
        recalc_checks.append(apply_review_override(chk, review_val))

    violation_count = sum(1 for c in recalc_checks if c["effective_status"] == "violation")
    pass_count = sum(1 for c in recalc_checks if c["effective_status"] == "pass")
    unable_count = sum(1 for c in recalc_checks if c["effective_status"] == "unable")
    needs_review_count = sum(1 for c in recalc_checks if c["needs_review"])
    deduction_total = float(sum(float(c["applied_deduction"]) for c in recalc_checks))

    rule_score: float | None = (
        max(0.0, 100.0 - deduction_total) / 100.0
        if (recalc_checks or scoring_mode != "template_only")
        else None
    )
    sim_unavailable = act_res.get("similarity_unavailable") is True
    final_score = _resolve_action_final_score(
        action,
        scoring_mode=scoring_mode,
        sim_score=sim_score,
        rule_score=rule_score,
        norm_sim_w=norm_sim_w,
        norm_rule_w=norm_rule_w,
        sim_unavailable=sim_unavailable,
    )
    out: dict[str, Any] = {
        "action": action,
        "action_label": action_label,
        "stance": act_stance,
        "similarity_score": sim_score,
        "rule_score": rule_score,
        "final_score": final_score,
        "total_deduction_points": deduction_total,
        "violation_count": violation_count,
        "pass_count": pass_count,
        "unable_count": unable_count,
        "needs_review_count": needs_review_count,
        "checks": recalc_checks,
    }
    if sim_unavailable and sim_score is None:
        out["similarity_unavailable"] = True
        out["similarity_unavailable_reason"] = (
            str(act_res.get("similarity_unavailable_reason") or "").strip()
            or "有效姿态覆盖不足，无法计算模板相似度"
        )
        out["template_needs_review"] = True
    for opt_key in (
        "timing_diagnostics",
        "shared_action_record",
        "front_score",
        "side_score",
        "front_segment",
        "side_segment",
        "repetitions",
        "repetition_note",
        "similarity_note",
        "rule_error",
    ):
        if opt_key in act_res:
            out[opt_key] = deepcopy(act_res[opt_key])
    return out


def recalculate_exam_scores(
    action_results: Sequence[Mapping[str, Any]],
    *,
    scoring_mode: ExamScoringMode = "hybrid",
    similarity_weight: float = 0.4,
    rule_weight: float = 0.6,
    default_deduction: float = DEFAULT_EXAM_DEDUCTION,
    rule_deductions: Mapping[str, float] | None = None,
    reviews: Mapping[Any, Any] | None = None,
    stance: str | None = None,
) -> dict[str, Any]:
    """考试扣分与考官复核重算唯一真源（SSOT），返回结构化 ``exam_scoring`` 载荷。"""
    if stance is not None:
        resolved_stance = stance
    elif action_results:
        resolved_stance = str(action_results[0].get("stance") or "left")
    else:
        resolved_stance = "left"
    if resolved_stance not in STANCES:
        raise ValueError(f"左右式仅支持 left 或 right，当前为 {resolved_stance!r}")
    norm_sim_w, norm_rule_w = _normalized_weights(scoring_mode, similarity_weight, rule_weight)
    default_ded = validate_deduction_value(default_deduction, "default_deduction")
    deduction_map = validate_deduction_map(rule_deductions)

    recalc_actions = [
        _recalculate_action(
            act_res,
            scoring_mode=scoring_mode,
            norm_sim_w=norm_sim_w,
            norm_rule_w=norm_rule_w,
            default_deduction=default_ded,
            deduction_map=deduction_map,
            reviews=reviews,
            stance=resolved_stance,
            override_stance=stance is not None,
        )
        for act_res in action_results
    ]
    if recalc_actions:
        final_vals = [
            float(a["final_score"]) for a in recalc_actions if a["final_score"] is not None
        ]
        if final_vals:
            combined_score: float | None = float(sum(final_vals) / len(final_vals))
            combined_percent: int | None = max(0, min(100, int(round(combined_score * 100.0))))
        else:
            combined_score = None
            combined_percent = None
    else:
        combined_score = 0.0
        combined_percent = 0
    sim_vals = [a["similarity_score"] for a in recalc_actions if a["similarity_score"] is not None]
    rule_vals = [a["rule_score"] for a in recalc_actions if a["rule_score"] is not None]
    sim_unavail_actions = [a for a in recalc_actions if a.get("similarity_unavailable") is True]
    sim_notes = list(
        dict.fromkeys(
            str(a.get("similarity_note") or "").strip()
            for a in recalc_actions
            if str(a.get("similarity_note") or "").strip()
        )
    )
    payload: dict[str, Any] = {
        "scoring_mode": scoring_mode,
        "stance": resolved_stance,
        "similarity_weight": float(similarity_weight),
        "rule_weight": float(rule_weight),
        "effective_similarity_weight": norm_sim_w,
        "effective_rule_weight": norm_rule_w,
        "default_deduction": default_ded,
        "rule_deductions": deduction_map,
        "similarity_score": float(sum(sim_vals) / len(sim_vals)) if sim_vals else None,
        "rule_score": float(sum(rule_vals) / len(rule_vals)) if rule_vals else None,
        "combined_score": combined_score,
        "combined_percent": combined_percent,
        "violation_count": sum(a["violation_count"] for a in recalc_actions),
        "pass_count": sum(a["pass_count"] for a in recalc_actions),
        "unable_count": sum(a["unable_count"] for a in recalc_actions),
        "needs_review_count": sum(a["needs_review_count"] for a in recalc_actions),
        "total_deduction_points": float(sum(a["total_deduction_points"] for a in recalc_actions)),
        "actions": recalc_actions,
    }
    if sim_unavail_actions:
        multi = len(recalc_actions) > 1
        reasons = list(
            dict.fromkeys(
                (f"{a['action_label']}：{r}" if multi else r)
                for a in sim_unavail_actions
                for r in (
                    str(a.get("similarity_unavailable_reason") or "").strip()
                    or "有效姿态覆盖不足，无法计算模板相似度",
                )
            )
        )
        payload["similarity_unavailable"] = True
        payload["similarity_unavailable_reason"] = "；".join(reasons)
        payload["template_needs_review"] = True
    if sim_notes:
        payload["similarity_note"] = "；".join(sim_notes)
    return payload
