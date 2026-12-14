# -*- coding: utf-8 -*-
"""考试规则输入切片窗口、逐次明细装配、多动作判定融合与输出行汇总。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
import inspect
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np

from core.evaluation.action_catalog import ACTIONS
from core.evaluation.rule_checks import judge_views
from core.evaluation.rules.sanda_v5 import DEFAULT_STANCE, FeedbackConfig
from core.evaluation.scoring.exam_config import ExamScoringConfig
from core.evaluation.scoring.exam_deductions import fuse_exam_view_checks
from core.evaluation.step_reps import EXPECTED_REPETITIONS
from core.foundation.jsonable import to_jsonable

POSE_VARIANT = "heavy"  # 黑盒检测统一走精度最高的 heavy + pose33_v3 链路
RULE_MARGIN_SECONDS = 1.0  # 相位检测前后各放宽 1 秒看完整实战式
REP_MARGIN_SECONDS = 0.5  # 逐次 DTW 前后各放宽 0.5 秒


@dataclass(frozen=True)
class ExamPoolResult:
    """考试池与规则扣分/融合结果；保持既有兼容字段并携带结构化 ``exam_scoring``。"""

    front_score: float | None
    side_score: float | None
    combined_score: float | None
    combined_percent: int | None
    front_matches: tuple = ()
    side_matches: tuple = ()
    front_segment: tuple[int, int] | None = None
    side_segment: tuple[int, int] | None = None
    action_scores: tuple[dict, ...] = ()
    rule_checks: tuple[dict, ...] = ()
    rule_error: str = ""
    exam_scoring: dict[str, Any] | None = None


def rep_windows(reps: list[tuple[float, float]], fps: float) -> list[tuple[int, int]]:
    """各次时间 → 帧范围：前后最多放宽 0.5 s，在相邻两次之间的中点截断，避免重复匹配同一次动作。"""
    windows = [
        (
            max(0, int(round((start - REP_MARGIN_SECONDS) * fps))),
            int(round((end + REP_MARGIN_SECONDS) * fps)),
        )
        for start, end in reps
    ]
    for i in range(1, len(windows)):
        boundary = int(round((reps[i - 1][1] + reps[i][0]) * fps / 2))
        prev_start, prev_end = windows[i - 1]
        start, end = windows[i]
        windows[i - 1] = (prev_start, min(prev_end, boundary - 1))
        windows[i] = (max(start, boundary), end)
    return windows


def _is_match_available(res: Any) -> bool:
    return bool(getattr(res, "available", True)) and getattr(res, "score", None) is not None


def _detail_has_score(detail: Mapping[str, Any] | None) -> bool:
    return (
        detail is not None
        and bool(detail.get("available", True))
        and detail.get("score") is not None
    )


def _build_detail(
    name: str,
    view: str,
    *,
    score: float | None,
    start: int,
    end: int,
    available: bool,
    action: str | None = None,
    reason: str = "",
    repetitions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    detail: dict[str, Any] = {
        "name": name,
        "view": view,
        "score": score,
        "dtw_score": score,
        "available": available,
        "geom_score": None,
        "geom_detail": "",
        "start": int(start),
        "end": int(end),
    }
    if not available:
        detail["unavailable_reason"] = reason
    if repetitions is not None:
        detail["repetitions"] = repetitions
    if action is not None:
        detail["action"] = action
    return detail


def _rep_entry(res: Any) -> dict[str, Any]:
    ok = _is_match_available(res)
    item: dict[str, Any] = {
        "start": int(res.start_frame),
        "end": int(res.end_frame),
        "score": float(res.score) if ok else None,
    }
    if not ok:
        item["unavailable_reason"] = str(getattr(res, "unavailable_reason", "") or "")
    return item


def stepwise_detail(name: str, view: str, per_rep: list, *, action: str | None = None) -> dict:
    """一个逐次模板的逐次匹配 → 动作明细：仅对有效观测次取均值，全次不可用时标记不可用。"""
    valid_reps = [r for r in per_rep if _is_match_available(r)]
    reps_payload = [_rep_entry(r) for r in per_rep]
    if not valid_reps:
        reason = next(
            (
                str(getattr(r, "unavailable_reason", "") or "").strip()
                for r in per_rep
                if getattr(r, "unavailable_reason", "")
            ),
            "逐次区间有效姿态覆盖不足，无法计算模板相似度",
        )
        return _build_detail(
            name,
            view,
            score=None,
            start=0,
            end=0,
            available=False,
            action=action,
            reason=reason,
            repetitions=reps_payload,
        )

    score = float(np.mean([float(r.score) for r in valid_reps]))
    detail = _build_detail(
        name,
        view,
        score=score,
        start=valid_reps[0].start_frame,
        end=valid_reps[-1].end_frame,
        available=True,
        action=action,
        repetitions=reps_payload,
    )
    if len(valid_reps) < len(per_rep):
        detail["repetition_note"] = (
            f"检测到 {len(per_rep)} 次动作，其中 {len(valid_reps)} 次有效姿态可评分，按有效次数取均值"
        )
    elif len(valid_reps) != EXPECTED_REPETITIONS:
        detail["repetition_note"] = (
            f"检测到 {len(valid_reps)} 次动作（应为 {EXPECTED_REPETITIONS} 次），按检测到的次数取均值"
        )
    return detail


def plain_detail(name: str, view: str, res, *, action: str | None = None) -> dict:
    """单次匹配结果 → 动作明细字典（有效覆盖不足时显式标记不可用，不给伪分数）。"""
    if not _is_match_available(res):
        reason = (
            str(getattr(res, "unavailable_reason", "") or "").strip()
            or "有效姿态覆盖不足，无法计算模板相似度"
        )
        return _build_detail(
            name, view, score=None, start=0, end=0, available=False, action=action, reason=reason
        )
    return _build_detail(
        name,
        view,
        score=float(res.score),
        start=res.start_frame,
        end=res.end_frame,
        available=True,
        action=action,
    )


def pack_rule_reports(targets: list[dict], judged: dict[int, tuple], stance: str) -> list[dict]:
    """将正/侧逐视角判定打包为旧格式 ``rule_checks`` 报告列表并去重挂载 ``sharedActionRecord``。"""
    reports, record_reports = [], {}
    for target in targets:
        checks, diagnostics = judged[id(target)]
        report: dict[str, Any] = {
            "name": target["name"],
            "view": target["view"],
            "action": target["action"],
            "stance": stance,
            "start": target["start"],
            "end": target["end"],
            "phase_reason": diagnostics.get("reason", ""),
            "checks": checks,
        }
        record = diagnostics["sharedActionRecord"]
        if id(record) not in record_reports:
            record_reports[id(record)] = len(reports)
            report["sharedActionRecord"] = record
        report["sharedActionRecordReport"] = record_reports[id(record)]
        reports.append(report)
    return reports


def rule_reports(
    front_targets: list[dict],
    side_targets: list[dict],
    cfg: FeedbackConfig,
    *,
    stance: str = DEFAULT_STANCE,
    disabled_checks: Iterable[str] | None = None,
) -> list[dict]:
    """两池的规则目录动作按指定左右式判定；同一动作的正侧匹配按出现顺序成对，经 ``judge_views`` 共用同步相位。"""
    cfg = replace(cfg, pose_variant=POSE_VARIANT)
    judged: dict[int, tuple] = {}
    unpaired = list(side_targets)
    for front in front_targets:
        side = next((t for t in unpaired if t["action"] == front["action"]), None)
        views = {"front": front["series"]}
        if side is not None:
            views["side"] = side["series"]
        result = judge_views(views, front["action"], stance, cfg, disabled_checks=disabled_checks)
        judged[id(front)] = result["front"]
        if side is not None:
            unpaired.remove(side)
            judged[id(side)] = result["side"]
    for side in unpaired:
        judged[id(side)] = judge_views(
            {"side": side["series"]}, side["action"], stance, cfg, disabled_checks=disabled_checks
        )["side"]
    return pack_rule_reports(front_targets + side_targets, judged, stance)


def _accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kwarg for p in sig.parameters.values()
    )


def call_compare(
    fn: Callable[..., Any],
    *args: Any,
    target_stance: str | None = None,
    view: str | None = None,
    builtin_fns: tuple[Callable[..., Any], ...] = (),
    **kwargs: Any,
) -> Any:
    """仅当 ``target_stance`` 非空（考试 v2 路径）时透传 ``target_stance`` 与 ``view``。"""
    if target_stance is not None:
        if fn in builtin_fns or _accepts_kwarg(fn, "target_stance"):
            kwargs["target_stance"] = target_stance
        if view is not None and (fn in builtin_fns or _accepts_kwarg(fn, "view")):
            kwargs["view"] = view
    return fn(*args, **kwargs)


def build_pool_details(
    names: list[str],
    catalog_actions: list[str | None],
    view: str,
    stepped: dict[int, list],
    results: dict[int, Any],
    timed: set[int],
    compare_windows: Any,
) -> list[dict]:
    """合并逐次与整段模板比对明细，并补齐未切出次数时的提示。"""
    details: list[dict] = []
    for i, name in enumerate(names):
        act = catalog_actions[i]
        if i in stepped:
            details.append(stepwise_detail(name, view, stepped[i], action=act))
            continue
        detail = plain_detail(name, view, results[i], action=act)
        if i in timed:
            detail["repetition_note"] = (
                "未接入逐次比对，按整段匹配一次"
                if compare_windows is None
                else "未切出动作次数，按整段匹配一次"
            )
        details.append(detail)
    return details


def stepwise_pool_matches(
    templates: list[Path],
    video: Path,
    timed: list[int],
    catalog_actions: list[str | None],
    reps: list[tuple[float, float]] | None,
    reps_by_action: dict[str, list[tuple[float, float]]] | None,
    compare_windows: Any,
    raw_series: Callable[..., Any],
    stop_evt: Event,
    *,
    pose_variant: str,
    target_stance: str | None = None,
    view: str | None = None,
    builtin_fns: tuple[Callable[..., Any], ...] = (),
) -> tuple[object | None, dict[int, list]]:
    """按动作目录分组逐次匹配模板；一次也没匹配上的模板回到整段匹配。"""
    grouped: dict[str, tuple[list[int], list[tuple[float, float]]]] = {}
    for idx in timed:
        act = catalog_actions[idx]
        assert act is not None
        act_reps = reps_by_action.get(act) if reps_by_action is not None else reps
        if act_reps:
            grouped.setdefault(act, ([], act_reps))[0].append(idx)
    if not grouped or compare_windows is None:
        return None, {}
    series = raw_series(video, pose_variant=pose_variant)
    if stop_evt.is_set():
        raise InterruptedError("后台比对已取消")
    fps = float(series.meta.get("fps") or 30.0)
    stepped: dict[int, list] = {}
    for indices, act_reps in grouped.values():
        per_template = call_compare(
            compare_windows,
            [templates[i] for i in indices],
            video,
            rep_windows(act_reps, fps),
            target_stance=target_stance,
            view=view,
            builtin_fns=builtin_fns,
            pose_variant=pose_variant,
            workers=1,
            stop_evt=stop_evt,
        )
        for j, per_rep in enumerate(per_template):
            if per_rep:
                stepped[indices[j]] = per_rep
    return series, stepped


def project_partner_detail(
    source_detail: dict, source_raw: Any, target_raw: Any, action: str
) -> dict:
    """当仅一侧有模板时，按时间把匹配到的起止窗口映射到另一侧帧序列。"""
    fps_src = float(source_raw.meta.get("fps") or 30.0)
    fps_dst = float(target_raw.meta.get("fps") or 30.0)
    max_f = max(0, len(target_raw.landmarks) - 1) if hasattr(target_raw, "landmarks") else 0

    def _map(frame_idx: int) -> int:
        return min(max_f, max(0, int(round((float(frame_idx) / fps_src) * fps_dst))))

    s_dst = _map(int(source_detail["start"]))
    e_dst = max(s_dst, _map(int(source_detail["end"])))
    out: dict[str, Any] = {"name": ACTIONS.get(action, action), "start": s_dst, "end": e_dst}
    if "sub_start" in source_detail and "sub_end" in source_detail:
        sub_s = _map(int(source_detail["sub_start"]))
        out["sub_start"] = sub_s
        out["sub_end"] = max(sub_s, _map(int(source_detail["sub_end"])))
    return out


def whole_clip_detail(series: Any, action: str) -> dict:
    """无模板纯规则模式下取整段视频帧范围。"""
    last_idx = max(0, len(series.landmarks) - 1) if hasattr(series, "landmarks") else 0
    return {"name": ACTIONS.get(action, action), "start": 0, "end": last_idx}


def _target_for_view(
    view: str,
    action: str,
    own_detail: dict | None,
    own_raw: Any,
    partner_detail: dict | None,
    partner_raw: Any,
    *,
    is_multi_action: bool,
    target_fn: Callable[..., dict],
) -> dict | None:
    if own_raw is None:
        return None
    if own_detail is not None:
        return target_fn(own_raw, own_detail, action, view, is_multi_action=is_multi_action)
    if partner_detail is not None and partner_raw is not None:
        proj = project_partner_detail(partner_detail, partner_raw, own_raw, action)
        return target_fn(own_raw, proj, action, view, is_multi_action=is_multi_action)
    return target_fn(
        own_raw, whole_clip_detail(own_raw, action), action, view, is_multi_action=False
    )


def _view_unavail_reason(detail: Mapping[str, Any]) -> str:
    return str(detail.get("unavailable_reason") or "有效姿态覆盖不足")


def _combine_view_similarity(
    f_detail: Mapping[str, Any] | None,
    s_detail: Mapping[str, Any] | None,
) -> tuple[float | None, bool, str, str]:
    """合并正/侧视角模板相似度：单侧不可用时用有效侧并附注，双侧不可用时显式标注。"""
    f_ok, s_ok = _detail_has_score(f_detail), _detail_has_score(s_detail)
    if f_ok and s_ok:
        assert f_detail is not None and s_detail is not None
        return 0.5 * (float(f_detail["score"]) + float(s_detail["score"])), False, "", ""
    for ok, own, other, own_lbl, other_lbl in (
        (f_ok, f_detail, s_detail, "正面", "侧面"),
        (s_ok, s_detail, f_detail, "侧面", "正面"),
    ):
        if ok and own is not None:
            note = (
                f"{other_lbl}模板相似度不可用（{_view_unavail_reason(other)}），当前仅采用{own_lbl}相似度"
                if other is not None
                else ""
            )
            return float(own["score"]), False, "", note
    parts = [
        f"{lbl}：{_view_unavail_reason(d)}"
        for lbl, d in (("正面", f_detail), ("侧面", s_detail))
        if d is not None
    ]
    return (None, True, "；".join(parts), "") if parts else (None, False, "", "")


def _build_action_entry(
    act: str,
    stance: str,
    f_detail: dict | None,
    s_detail: dict | None,
    fused_checks: list[dict[str, Any]],
    extra: dict[str, Any],
) -> dict[str, Any]:
    f_ok, s_ok = _detail_has_score(f_detail), _detail_has_score(s_detail)
    sim_score, sim_unavail, sim_unavail_reason, sim_note = _combine_view_similarity(
        f_detail, s_detail
    )
    entry: dict[str, Any] = {
        "action": act,
        "action_label": ACTIONS.get(act, act),
        "stance": stance,
        "similarity_score": sim_score,
        "checks": fused_checks,
        **extra,
    }
    if sim_unavail:
        entry["similarity_unavailable"] = True
        entry["similarity_unavailable_reason"] = sim_unavail_reason
    if sim_note:
        entry["similarity_note"] = sim_note
    for key, seg_key, ok, detail in (
        ("front_score", "front_segment", f_ok, f_detail),
        ("side_score", "side_segment", s_ok, s_detail),
    ):
        if ok and detail is not None:
            entry[key] = float(detail["score"])
            entry[seg_key] = (int(detail["start"]), int(detail["end"]))
        elif detail is not None:
            entry[key] = None
    rep_src = next((d for d in (s_detail, f_detail) if d is not None and "repetitions" in d), None)
    if rep_src is not None:
        entry["repetitions"] = deepcopy(rep_src["repetitions"])
    rep_note = (s_detail or {}).get("repetition_note") or (f_detail or {}).get("repetition_note")
    if rep_note:
        entry["repetition_note"] = str(rep_note)
    return entry


def evaluate_exam_actions(
    exam_config: ExamScoringConfig,
    front_by_action: dict[str, dict],
    side_by_action: dict[str, dict],
    front_raw: Any,
    side_raw: Any,
    rule_cfg: FeedbackConfig | None,
    *,
    target_fn: Callable[..., dict],
) -> tuple[list[dict[str, Any]], list[dict]]:
    """对 ``exam_config.actions`` 逐动作切窗运行规则并融合为唯一检查项，供计分 SSOT 汇总。"""
    stance = exam_config.stance
    is_multi = len(exam_config.actions) >= 2
    all_reports: list[dict] = []
    action_inputs: list[dict[str, Any]] = []
    for act in exam_config.actions:
        f_detail, s_detail = front_by_action.get(act), side_by_action.get(act)
        f_span = f_detail if _detail_has_score(f_detail) else None
        s_span = s_detail if _detail_has_score(s_detail) else None
        fused_checks: list[dict[str, Any]] = []
        extra: dict[str, Any] = {}
        if rule_cfg is not None:
            f_tgt = _target_for_view(
                "front",
                act,
                f_span,
                front_raw,
                s_span,
                side_raw,
                is_multi_action=is_multi,
                target_fn=target_fn,
            )
            s_tgt = _target_for_view(
                "side",
                act,
                s_span,
                side_raw,
                f_span,
                front_raw,
                is_multi_action=is_multi,
                target_fn=target_fn,
            )
            targets_order = [t for t in (f_tgt, s_tgt) if t is not None]
            views_arg = {t["view"]: t["series"] for t in targets_order}
            judged = judge_views(
                views_arg, act, stance, rule_cfg, disabled_checks=exam_config.disabled_checks
            )
            all_reports.extend(
                pack_rule_reports(
                    targets_order, {id(t): judged[t["view"]] for t in targets_order}, stance
                )
            )
            fused_checks = fuse_exam_view_checks(
                judged,
                act,
                stance,
                rule_cfg,
                default_deduction=exam_config.default_deduction,
                rule_deductions=exam_config.rule_deductions,
                disabled_checks=exam_config.disabled_checks,
            )
            extra["shared_action_record"] = to_jsonable(
                next(iter(judged.values()))[1]["sharedActionRecord"]
            )
        action_inputs.append(
            _build_action_entry(act, stance, f_detail, s_detail, fused_checks, extra)
        )
    return action_inputs, all_reports


def _action_view_label(
    action: str, front_by_action: dict[str, dict], side_by_action: dict[str, dict]
) -> str:
    has_f, has_s = action in front_by_action, action in side_by_action
    if has_f and has_s:
        return "combined"
    if has_f:
        return "front"
    return "side" if has_s else "rules_only"


def build_action_score_rows(
    exam_scoring: dict[str, Any],
    front_by_action: dict[str, dict],
    side_by_action: dict[str, dict],
) -> list[dict[str, Any]]:
    """生成向后兼容的 ``action_scores`` 汇总列表（每个选中动作唯一一行）。"""
    rows: list[dict[str, Any]] = []
    for act_entry in exam_scoring["actions"]:
        act = act_entry["action"]
        final_raw = act_entry["final_score"]
        row: dict[str, Any] = {
            "action": act,
            "name": act_entry["action_label"],
            "view": _action_view_label(act, front_by_action, side_by_action),
            "score": None if final_raw is None else float(final_raw),
            "similarity_score": act_entry["similarity_score"],
            "rule_score": act_entry["rule_score"],
        }
        if act in front_by_action:
            f_val = front_by_action[act].get("score")
            row["front_score"] = None if f_val is None else float(f_val)
        if act in side_by_action:
            s_val = side_by_action[act].get("score")
            row["side_score"] = None if s_val is None else float(s_val)
        for opt_key in (
            "front_segment",
            "side_segment",
            "repetitions",
            "repetition_note",
            "similarity_unavailable",
            "similarity_unavailable_reason",
            "similarity_note",
        ):
            if opt_key in act_entry:
                row[opt_key] = deepcopy(act_entry[opt_key])
        rows.append(row)
    return rows
