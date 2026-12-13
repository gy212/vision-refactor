# -*- coding: utf-8 -*-
"""考试规则输入切片窗口、逐次明细装配、多动作判定融合与输出行汇总。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
import inspect
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np

from core.evaluation.action_catalog import ACTIONS, action_definition
from core.evaluation.rule_checks import ACTION_BY_NAME, judge_views
from core.evaluation.rules.sanda_v5 import DEFAULT_STANCE, FeedbackConfig, load_feedback_config
from core.evaluation.scoring.exam_alignment_meta import rep_windows_for_clock
from core.evaluation.scoring.exam_clock import resolve_view_clock, valid_fps
from core.evaluation.scoring.exam_config import ExamScoringConfig, usable_template
from core.evaluation.scoring.exam_deductions import fuse_exam_view_checks
from core.evaluation.scoring.exam_pool_alignment import check_unaligned_pair
from core.evaluation.step_reps import EXPECTED_REPETITIONS
from core.evaluation.templates import base_action_name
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


def rule_action_for(name: str) -> str | None:
    """模板名（可带 ``_正面``/``_侧面`` 后缀）对应的规则目录动作；目录外的动作为 None。"""
    return ACTION_BY_NAME.get(base_action_name(name))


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


def stepwise_detail(name: str, view: str, per_rep: list, *, action: str | None = None) -> dict:
    """一个逐次模板的逐次匹配 → 动作明细：子分取各次均值，范围从第一次匹配起到最后一次匹配止。"""
    score = float(np.mean([float(r.score) for r in per_rep]))
    detail: dict[str, Any] = {
        "name": name,
        "view": view,
        "score": score,
        "dtw_score": score,
        "geom_score": None,
        "geom_detail": "",
        "start": int(per_rep[0].start_frame),
        "end": int(per_rep[-1].end_frame),
        "repetitions": [
            {"start": int(r.start_frame), "end": int(r.end_frame), "score": float(r.score)}
            for r in per_rep
        ],
    }
    if action is not None:
        detail["action"] = action
    fps = valid_fps(getattr(per_rep[0], "fps", None)) if per_rep else None
    if fps is not None:
        detail["fps"] = fps
    if len(per_rep) != EXPECTED_REPETITIONS:
        detail["repetition_note"] = (
            f"检测到 {len(per_rep)} 次动作（应为 {EXPECTED_REPETITIONS} 次），按检测到的次数取均值"
        )
    return detail


def plain_detail(name: str, view: str, res, *, action: str | None = None) -> dict:
    """单次匹配结果 → 动作明细字典。"""
    dtw_score = float(res.score)
    detail: dict[str, Any] = {
        "name": name,
        "view": view,
        "score": dtw_score,
        "dtw_score": dtw_score,
        "geom_score": None,
        "geom_detail": "",
        "start": int(res.start_frame),
        "end": int(res.end_frame),
    }
    if action is not None:
        detail["action"] = action
    fps = valid_fps(getattr(res, "fps", None))
    if fps is not None:
        detail["fps"] = fps
    return detail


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


def load_rule_cfg_for_exam(
    *, strict: bool, loader: Callable[[], FeedbackConfig] = load_feedback_config
) -> tuple[FeedbackConfig | None, str]:
    """读取规则配置；``strict=True`` 时配置异常直接抛错，否则降级返回错误信息。"""
    try:
        return loader(), ""
    except ValueError as exc:
        if strict:
            raise ValueError(str(exc)) from None
        return None, str(exc)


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


def per_rep_actions(actions: Sequence[str | None]) -> list[str]:
    """筛选并保序去重属于 ``per_repetition`` 逐次评分策略的动作列表。"""
    return list(
        dict.fromkeys(
            act
            for act in actions
            if act is not None and action_definition(act).scoring == "per_repetition"
        )
    )


def rebuild_rule_targets(
    details: Sequence[dict],
    video: Path,
    view: str,
    raw_series: Callable[..., Any],
    target_fn: Callable[..., dict],
) -> list[dict]:
    """当双面同次对齐更新了起止区间时，按新区间重建规则检查目标。"""
    actions = [d.get("action") for d in details]
    if not any(actions):
        return []
    series = raw_series(video, pose_variant=POSE_VARIANT)
    return [target_fn(series, d, act, view) for d, act in zip(details, actions) if act]


def resolve_pool_actions(
    templates: list[Path], action_overrides: Sequence[str | None] | None
) -> tuple[list[str], list[str | None]]:
    """把模板池映射为展示名列表与规则目录动作 ID 列表。"""
    if action_overrides is None:
        names = [Path(t).stem for t in templates]
        return names, [rule_action_for(n) for n in names]
    actions = list(action_overrides)
    names = [
        ACTIONS[act] if act is not None and act in ACTIONS else Path(t).stem
        for t, act in zip(templates, actions)
    ]
    return names, actions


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
    view_clock = resolve_view_clock(series, video, fallback_fps=fps)
    stepped: dict[int, list] = {}
    for indices, act_reps in grouped.values():
        wins = rep_windows_for_clock(act_reps, view_clock, margin_s=REP_MARGIN_SECONDS)
        if wins is None:
            wins = rep_windows(act_reps, fps)
        if not wins:
            continue
        per_template = call_compare(
            compare_windows,
            [templates[i] for i in indices],
            video,
            wins,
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


def _resolve_action_similarity(
    action: str,
    f_detail: dict | None,
    s_detail: dict | None,
    front_raw: Any,
    side_raw: Any,
) -> tuple[float | None, dict[str, Any] | None, str, bool, str]:
    """按同次对应关系汇总单动作相似度，未对齐时显式标不可用而非伪造 0 分或跨轮合成高分。"""
    if f_detail is not None and s_detail is not None:
        alignment = f_detail.get("dual_alignment") or s_detail.get("dual_alignment")
        note = str(f_detail.get("alignment_note") or s_detail.get("alignment_note") or "")
        if not isinstance(alignment, Mapping):
            checked = check_unaligned_pair(f_detail, s_detail, front_raw, side_raw, action=action)
            if checked is None:
                return (
                    0.5 * (float(f_detail["score"]) + float(s_detail["score"])),
                    None,
                    "",
                    False,
                    "",
                )
            alignment = checked.metadata
            note = checked.conflict_reason
        align_copy = deepcopy(dict(alignment))
        if alignment.get("same_instance") is False:
            reason = note or "双摄无法对齐至同一次动作，无法计算模板相似度"
            return None, align_copy, note, True, reason
        paired_raw = alignment.get("paired_dual_score")
        dual_val = (
            float(paired_raw)
            if paired_raw is not None
            else 0.5 * (float(f_detail["score"]) + float(s_detail["score"]))
        )
        return dual_val, align_copy, note, False, ""
    if f_detail is not None:
        return float(f_detail["score"]), None, "", False, ""
    if s_detail is not None:
        return float(s_detail["score"]), None, "", False, ""
    return None, None, "", False, ""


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
        sim_score, dual_alignment, alignment_note, sim_unavail, sim_unavail_reason = (
            _resolve_action_similarity(act, f_detail, s_detail, front_raw, side_raw)
        )

        fused_checks: list[dict[str, Any]] = []
        extra: dict[str, Any] = {}
        if rule_cfg is not None:
            f_tgt = _target_for_view(
                "front",
                act,
                f_detail,
                front_raw,
                s_detail,
                side_raw,
                is_multi_action=is_multi,
                target_fn=target_fn,
            )
            s_tgt = _target_for_view(
                "side",
                act,
                s_detail,
                side_raw,
                f_detail,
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
            shared_record = to_jsonable(next(iter(judged.values()))[1]["sharedActionRecord"])
            extra["shared_action_record"] = shared_record
        entry: dict[str, Any] = {
            "action": act,
            "action_label": ACTIONS.get(act, act),
            "stance": stance,
            "similarity_score": sim_score,
            "checks": fused_checks,
            **extra,
        }
        if f_detail is not None:
            entry["front_score"] = float(f_detail["score"])
            entry["front_segment"] = (int(f_detail["start"]), int(f_detail["end"]))
        if s_detail is not None:
            entry["side_score"] = float(s_detail["score"])
            entry["side_segment"] = (int(s_detail["start"]), int(s_detail["end"]))
        if dual_alignment is not None:
            entry["dual_alignment"] = dual_alignment
        if alignment_note:
            entry["alignment_note"] = alignment_note
        if sim_unavail:
            entry["similarity_unavailable"] = True
            entry["similarity_unavailable_reason"] = sim_unavail_reason
        rep_src = next(
            (d for d in (s_detail, f_detail) if d is not None and "repetitions" in d),
            None,
        )
        if rep_src is not None:
            entry["repetitions"] = deepcopy(rep_src["repetitions"])
        rep_note = (s_detail or {}).get("repetition_note") or (f_detail or {}).get(
            "repetition_note"
        )
        if rep_note:
            entry["repetition_note"] = str(rep_note)
        action_inputs.append(entry)
    return action_inputs, all_reports


def collect_exam_template_items(
    exam_config: ExamScoringConfig,
) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]]]:
    """按 ``exam_config.actions`` 与 ``exam_config.templates`` 提取正/侧可用模板列表。"""
    front_items: list[tuple[str, Any]] = []
    side_items: list[tuple[str, Any]] = []
    for act in exam_config.actions:
        binding = exam_config.templates.get(act)
        if binding is None:
            continue
        front_tpl = usable_template(binding.front_template)
        side_tpl = usable_template(binding.side_template)
        if front_tpl is not None:
            front_items.append((act, front_tpl))
        if side_tpl is not None:
            side_items.append((act, side_tpl))
    return front_items, side_items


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
            row["front_score"] = float(front_by_action[act]["score"])
        if act in side_by_action:
            row["side_score"] = float(side_by_action[act]["score"])
        for opt_key in (
            "front_segment",
            "side_segment",
            "repetitions",
            "repetition_note",
            "dual_alignment",
            "alignment_note",
            "similarity_unavailable",
            "similarity_unavailable_reason",
            "similarity_note",
        ):
            if opt_key in act_entry:
                row[opt_key] = deepcopy(act_entry[opt_key])
        rows.append(row)
    return rows
