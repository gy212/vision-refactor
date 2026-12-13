# -*- coding: utf-8 -*-
"""唯一的规则引擎 ``evaluate_rules``：按视角筛规则，判后端缺点、相位窗口与有效帧，再按 ``PhaseVerdict`` 出结论（设计文档 §7.2）。

考试、学生练习与离线处理都经这里执行同一套规则目录（``sanda_v5``，D-3）；结论带证据帧与测量值摘要。
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from core.evaluation.phase_alignment import missing_phase_coverage, sanitize_coverage_instances
from core.evaluation.rules.spec import (
    RULE_STATE_PASS,
    RULE_STATE_UNABLE,
    RULE_STATE_VIOLATION,
    SKIP_INSUFFICIENT_VALID_FRAMES,
    SKIP_MISSING_LANDMARKS,
    SKIP_PHASE_NOT_FOUND,
    PhaseVerdict,
    RuleContext,
    RuleEvidence,
    RuleOutcome,
    RuleProfile,
    RuleSpec,
)
from core.evaluation.rules.instance_coverage import group_is_measured
from core.evaluation.rules.verdict_summary import build_verdict_metadata, verdict_mode_name
from core.pose.validity import landmark_label, landmarks_missing_for_capabilities
from core.foundation.signal import contiguous_runs


def _preflight_unable(
    spec: RuleSpec,
    indices: np.ndarray | None,
    ctx: RuleContext,
    supported_capabilities,
) -> RuleOutcome | None:
    """前置检查：后端缺少所需关键点或阶段窗口帧数不足时提前返回 ``unable``。"""
    agg = spec.aggregation
    mode = verdict_mode_name(agg, spec.strategy)
    trigger_ratio = float(agg.trigger_ratio)
    backend_missing = landmarks_missing_for_capabilities(spec.required, supported_capabilities)
    if backend_missing:
        diag = () if indices is None else _diagnostic_evidence(indices, ctx, spec)
        return RuleOutcome(
            spec,
            RULE_STATE_UNABLE,
            SKIP_MISSING_LANDMARKS,
            0.0,
            0,
            0,
            detail="后端缺少所需关键点：" + "、".join(backend_missing),
            missing_landmarks=tuple(backend_missing),
            evidence_frames=tuple(item.frame for item in diag),
            evidence_instances=diag,
            verdict_mode=mode,
            trigger_ratio=trigger_ratio,
        )
    if indices is None or len(indices) < agg.min_valid:
        return RuleOutcome(
            spec,
            RULE_STATE_UNABLE,
            SKIP_PHASE_NOT_FOUND,
            0.0,
            0,
            0 if indices is None else len(indices),
            detail="未找到该阶段"
            if indices is None
            else f"阶段仅有{len(indices)}帧，至少需要{agg.min_valid}帧",
            evidence_frames=() if indices is None else tuple(int(i) for i in indices),
            evidence_instances=() if indices is None else _diagnostic_evidence(indices, ctx, spec),
            verdict_mode=mode,
            trigger_ratio=trigger_ratio,
        )
    return None


def _resolve_aggregation(
    indices: np.ndarray,
    valid: np.ndarray,
    bad: np.ndarray,
    instances: tuple,
    agg: PhaseVerdict,
    ctx: RuleContext,
) -> tuple[bool, np.ndarray, float, bool, np.ndarray]:
    """按策略聚合单视角有效帧与违规结果，返回 ``(是否违规, 有效证据违规掩码, 违规比例, 是否退回 unable, 摘要统计掩码)``。"""
    count = int(valid.sum())
    total = len(indices)
    if agg.per_instance:
        # 按次标量规则逐次独立门控：任一次有效且违规则保留违规，无违规但任一次有效帧不足则退回 unable。
        issue, out_bad, has_insufficient = _resolve_per_instance(
            indices, valid, bad, instances, agg
        )
        if not issue and has_insufficient:
            if instances and not ctx.measurement_issues:
                ctx.measurement_issues.append("存在有效帧不足的动作次，无法确认全部次数均未违规")
            return False, out_bad, 0.0, True, valid
        violation = float((out_bad & valid).sum() / count) if count else 0.0
        return issue, out_bad, violation, False, valid
    if agg.settled_tail is not None:
        # 定型尾窗规则逐次独立门控（无次切片时在内部执行全窗门槛）：不因另一次遮挡吞没已确认违规。
        issue, out_bad, tail_ratio, has_insufficient, tail_mask = _resolve_settled_tail(
            indices, valid, bad, instances, agg
        )
        if not issue and has_insufficient:
            if instances and not ctx.measurement_issues:
                ctx.measurement_issues.append("存在有效帧不足的动作次，无法确认全部次数均未违规")
            return False, out_bad, tail_ratio, True, tail_mask
        return issue, out_bad, tail_ratio, False, tail_mask
    if count < agg.min_valid or count / total < agg.valid_ratio:
        return False, bad, float((bad & valid).sum() / count) if count else 0.0, True, valid
    if agg.absence:
        # "未做某动作"按每次重复独立判定：任一次有效帧全程未出现该动作即成立；
        # 若未发现明确违规但存在有效帧不足的次，不能伪造通过，退回 unable。
        issue, out_bad, has_insufficient = _resolve_absence(
            indices, valid, bad, instances, agg.min_valid
        )
        if not issue and has_insufficient:
            ctx.measurement_issues.append("存在有效帧不足的动作次，无法确认全部次数均未违规")
            return False, out_bad, 0.0, True, valid
        violation = float((out_bad & valid).sum() / count) if count else 0.0
        return issue, out_bad, violation, False, valid
    violation = float((bad & valid).sum() / count) if count else 0.0
    return violation >= agg.trigger_ratio, bad, violation, False, valid


def _evaluate_phase(
    spec: RuleSpec,
    landmarks: np.ndarray,
    valid_mask: np.ndarray,
    ctx: RuleContext,
    supported_capabilities,
) -> RuleOutcome:
    """一条规则在其相位窗口里的单视角结论；证据帧保留首/代表/末帧并标记最典型代表帧。"""
    indices = ctx.phase_windows.get(spec.scope)
    preflight = _preflight_unable(spec, indices, ctx, supported_capabilities)
    if preflight is not None:
        return preflight
    agg = spec.aggregation
    ctx = replace(ctx, measurement_issues=[])
    baseline = ctx.baseline
    bad, valid, details = spec.check(
        landmarks[indices],
        valid_mask[indices],
        landmarks[baseline],
        valid_mask[baseline],
        ctx,
    )
    count = int(valid.sum())
    total = len(indices)
    instances = ctx.phase_instances.get(spec.scope, ())
    groups = (
        _instance_groups(indices, instances)
        if instances
        else [(None, np.ones(len(indices), dtype=bool))]
    )
    issue, out_bad, violation, unable, summary_mask = _resolve_aggregation(
        indices, valid, bad, instances, agg, ctx
    )
    if unable:
        diag_evidence = _diagnostic_evidence(indices, ctx, spec)
        unable_eval_mask = summary_mask if summary_mask.any() else valid
        measurements, inst_meta = build_verdict_metadata(
            spec,
            ctx,
            indices,
            valid,
            out_bad,
            unable_eval_mask,
            details,
            groups,
            diag_evidence,
            issue=False,
            unable=True,
            phase_mask=valid_mask[indices],
        )
        unable_settled = (
            int(summary_mask.sum()) if agg.settled_tail is not None and summary_mask.any() else None
        )
        return _insufficient_outcome(
            spec,
            valid_mask[indices],
            count,
            total,
            out_bad,
            valid,
            measurements,
            diag_evidence,
            ctx,
            instances=inst_meta,
            settled_frames=unable_settled,
        )
    evidence = _phase_evidence(indices, valid, out_bad, issue, instances, details=details, agg=agg)
    measurements, inst_meta = build_verdict_metadata(
        spec,
        ctx,
        indices,
        valid,
        out_bad,
        summary_mask,
        details,
        groups,
        evidence,
        issue=issue,
        unable=False,
        phase_mask=valid_mask[indices],
    )
    settled_frames = int(summary_mask.sum()) if agg.settled_tail is not None else None
    return RuleOutcome(
        spec,
        RULE_STATE_VIOLATION if issue else RULE_STATE_PASS,
        None,
        violation,
        count,
        total,
        evidence_frames=tuple(dict.fromkeys(item.frame for item in evidence)),
        measurements=measurements,
        evidence_instances=evidence,
        verdict_mode=verdict_mode_name(agg, spec.strategy),
        trigger_ratio=float(agg.trigger_ratio),
        settled_frames=settled_frames,
        instances=inst_meta,
    )


def _insufficient_outcome(
    spec: RuleSpec,
    phase_mask: np.ndarray,
    count: int,
    total: int,
    bad: np.ndarray,
    valid: np.ndarray,
    measurements: tuple[dict, ...],
    evidence: tuple[RuleEvidence, ...],
    ctx: RuleContext,
    *,
    instances: tuple[dict, ...] = (),
    settled_frames: int | None = None,
) -> RuleOutcome:
    """构造有效帧或实例不足的 unable 结论，保留原始选帧、已测数据与逐次观测覆盖。"""
    violation = float((bad & valid).sum() / count) if count else 0.0
    return RuleOutcome(
        spec,
        RULE_STATE_UNABLE,
        SKIP_INSUFFICIENT_VALID_FRAMES,
        violation,
        count,
        total,
        detail=_insufficient_detail(spec, phase_mask, count, ctx),
        evidence_frames=tuple(item.frame for item in evidence),
        measurements=measurements,
        evidence_instances=evidence,
        verdict_mode=verdict_mode_name(spec.aggregation, spec.strategy),
        trigger_ratio=float(spec.aggregation.trigger_ratio),
        settled_frames=settled_frames,
        instances=instances,
    )


def _diagnostic_evidence(indices, ctx: RuleContext, spec: RuleSpec) -> tuple[RuleEvidence, ...]:
    """保留实际选中的阶段画面，失效点不会被当成可用测量。"""
    samples = _phase_evidence(
        indices,
        np.ones(len(indices), bool),
        np.zeros(len(indices), bool),
        False,
        ctx.phase_instances.get(spec.scope, ()),
    )
    return tuple(replace(sample, purpose="diagnostic") for sample in samples)


def _insufficient_detail(spec: RuleSpec, mask: np.ndarray, count: int, ctx: RuleContext) -> str:
    """解释测量卡在所需点还是必需参照，不把所有失败归为录像缺帧。"""
    total = len(mask)
    required = spec.aggregation
    reason = (
        f"该项测量有效帧不足（{count}/{total}帧）；"
        f"至少需要{required.min_valid}帧且占比达到{required.valid_ratio:.0%}"
    )
    absent = [
        f"{landmark_label(index)}{int(mask[:, index].sum())}/{total}帧"
        for index in spec.required
        if not mask[:, index].all()
    ]
    if absent:
        reason += "；关键点可用情况：" + "、".join(absent)
    if ctx.measurement_issues:
        reason += "；" + "；".join(ctx.measurement_issues)
    elif not absent:
        reason += "；所需点已识别，但身体尺度或测量参照无法计算"
    return reason


def _instance_groups(indices, instances) -> list[tuple[int | None, np.ndarray]]:
    """按已识别的重复次数切片分组，未覆盖片段按连续段补齐。"""
    covered = np.zeros(len(indices), bool)
    groups: list[tuple[int | None, np.ndarray]] = []
    for repetition, frames in instances:
        inside = np.isin(indices, frames)
        covered |= inside
        groups.append((repetition, inside))
    for window in contiguous_runs(indices[~covered]):
        groups.append((None, (indices >= window[0]) & (indices <= window[-1]) & ~covered))
    return groups


def _resolve_per_instance(
    indices: np.ndarray,
    valid: np.ndarray,
    bad: np.ndarray,
    instances: tuple,
    agg: PhaseVerdict,
) -> tuple[bool, np.ndarray, bool]:
    """按次判定标量规则：任一次达有效门槛且违规则判违规；无违规但任一次有效帧不足则报不足。"""
    if not instances:
        total = len(indices)
        count = int(valid.sum())
        if total == 0 or count < agg.min_valid or count / total < agg.valid_ratio:
            return False, np.zeros_like(bad), True
        ratio = float((bad & valid).sum() / count)
        issue = ratio >= agg.trigger_ratio
        return issue, bad if issue else np.zeros_like(bad), False
    out_bad = np.zeros_like(bad)
    issue = False
    has_insufficient = False
    for _, inside in _instance_groups(indices, instances):
        inst_total = int(inside.sum())
        if inst_total == 0:
            has_insufficient = True
            continue
        inst_valid = inside & valid
        inst_count = int(inst_valid.sum())
        if inst_count < agg.min_valid or inst_count / inst_total < agg.valid_ratio:
            has_insufficient = True
            continue
        if float((bad & inst_valid).sum() / inst_count) >= agg.trigger_ratio:
            issue = True
            out_bad[inst_valid] = bad[inst_valid]
    return issue, out_bad, has_insufficient


def _resolve_absence(
    indices: np.ndarray,
    valid: np.ndarray,
    bad: np.ndarray,
    instances: tuple,
    min_valid: int,
) -> tuple[bool, np.ndarray, bool]:
    """按次判定缺省类规则：无次切片时整窗全错才违规；多次重复时任一次有效帧全错即违规。"""
    if not instances:
        issue = bool(valid.any() and bad[valid].all())
        return issue, bad if issue else np.zeros_like(bad), False
    out_bad = np.zeros_like(bad)
    issue = False
    has_insufficient = False
    for _, inside in _instance_groups(indices, instances):
        inst_valid = inside & valid
        if int(inst_valid.sum()) < min_valid:
            has_insufficient = True
            continue
        if bool(bad[inst_valid].all()):
            issue = True
            out_bad[inst_valid] = True
    return issue, out_bad, has_insufficient


def _resolve_settled_tail(
    indices: np.ndarray,
    valid: np.ndarray,
    bad: np.ndarray,
    instances: tuple,
    agg: PhaseVerdict,
) -> tuple[bool, np.ndarray, float, bool, np.ndarray]:
    """定型尾窗收敛聚合：逐次或全窗有效帧达标后仅统计尾部 settled_tail 比例（至少 min_valid 帧）。"""
    tail_frac = float(agg.settled_tail) if agg.settled_tail is not None else 1.0
    tail_mask = np.zeros_like(valid)
    if not instances:
        total = len(indices)
        count = int(valid.sum())
        if total == 0 or count < agg.min_valid or count / total < agg.valid_ratio:
            return False, np.zeros_like(bad), 0.0, True, tail_mask
        valid_pos = np.flatnonzero(valid)
        tail_k = min(len(valid_pos), max(agg.min_valid, int(math.ceil(len(valid_pos) * tail_frac))))
        tail_pos = valid_pos[-tail_k:]
        tail_mask[tail_pos] = True
        tail_ratio = float(bad[tail_pos].mean()) if len(tail_pos) else 0.0
        issue = tail_ratio >= agg.trigger_ratio
        out_bad = np.zeros_like(bad)
        if issue:
            out_bad[tail_pos] = bad[tail_pos]
        return issue, out_bad, tail_ratio, False, tail_mask
    out_bad = np.zeros_like(bad)
    issue = False
    has_insufficient = False
    tail_bad_sum = 0
    tail_total_sum = 0
    for _, inside in _instance_groups(indices, instances):
        inst_total = int(inside.sum())
        if inst_total == 0:
            has_insufficient = True
            continue
        inst_valid = inside & valid
        inst_count = int(inst_valid.sum())
        if inst_count < agg.min_valid or inst_count / inst_total < agg.valid_ratio:
            has_insufficient = True
            continue
        valid_pos = np.flatnonzero(inst_valid)
        tail_k = min(len(valid_pos), max(agg.min_valid, int(math.ceil(len(valid_pos) * tail_frac))))
        tail_pos = valid_pos[-tail_k:]
        tail_mask[tail_pos] = True
        tail_bad_sum += int(bad[tail_pos].sum())
        tail_total_sum += len(tail_pos)
        if float(bad[tail_pos].mean()) >= agg.trigger_ratio:
            issue = True
            out_bad[tail_pos] = bad[tail_pos]
    ratio = float(tail_bad_sum / tail_total_sum) if tail_total_sum else 0.0
    return issue, out_bad, ratio, has_insufficient, tail_mask


def _select_representative_pos(
    local_pos: np.ndarray,
    inside: np.ndarray,
    valid: np.ndarray,
    bad: np.ndarray,
    has_issue: bool,
    details: dict | None,
    agg: PhaseVerdict | None,
) -> int:
    """选择最典型证据在 ``local_pos`` 中的位置：定型/标量取中段，过程违规优先取最大偏离峰值帧。"""
    n = len(local_pos)
    mid = n // 2
    if not has_issue or n <= 1 or not details:
        return mid
    if agg is not None and (agg.settled_tail is not None or agg.per_instance):
        return mid
    total_len = len(valid)
    pass_mask = inside & valid & ~bad
    for values, _ in details.values():
        arr = np.asarray(values, dtype=float)
        if arr.ndim != 1 or len(arr) != total_len:
            continue
        obs_vals = arr[local_pos]
        fin = np.isfinite(obs_vals)
        if not fin.any():
            continue
        fin_vals = obs_vals[fin]
        if float(fin_vals.max() - fin_vals.min()) <= 1e-6:
            continue
        if pass_mask.any():
            pass_vals = arr[pass_mask]
            pass_vals = pass_vals[np.isfinite(pass_vals)]
            if pass_vals.size:
                ref = float(np.median(pass_vals))
                devs = np.where(fin, np.abs(obs_vals - ref), -1.0)
                return int(np.argmax(devs))
        fin_pos = np.flatnonzero(fin)
        v0, v1 = float(obs_vals[fin_pos[0]]), float(obs_vals[fin_pos[-1]])
        hi_edge, lo_edge = max(v0, v1), min(v0, v1)
        peak_hi = int(fin_pos[int(np.argmax(obs_vals[fin_pos]))])
        peak_lo = int(fin_pos[int(np.argmin(obs_vals[fin_pos]))])
        hi_margin = float(obs_vals[peak_hi]) - hi_edge
        lo_margin = lo_edge - float(obs_vals[peak_lo])
        if hi_margin > 1e-6 or lo_margin > 1e-6:
            return peak_hi if hi_margin >= lo_margin else peak_lo
    return mid


def _phase_evidence(
    indices,
    valid,
    bad,
    issue,
    instances,
    *,
    details: dict | None = None,
    agg: PhaseVerdict | None = None,
) -> tuple[RuleEvidence, ...]:
    """按已识别的每次阶段取首/代表/末帧并标记代表帧；缺测次数保留诊断帧，聚合判断不参与重算。"""
    evidence = []
    for repetition, inside in _instance_groups(indices, instances):
        if not inside.any():
            continue
        if not group_is_measured(inside, valid, agg):
            if repetition is None and instances:
                continue
            observed = indices[np.flatnonzero(inside)]
            best_pos = len(observed) // 2
            sample_pos = np.unique([0, best_pos, len(observed) - 1])
            evidence.extend(
                RuleEvidence(
                    int(observed[pos]),
                    repetition,
                    "diagnostic",
                    representative=(int(pos) == best_pos),
                )
                for pos in sample_pos
            )
            continue
        has_issue = issue and bool((inside & valid & bad).any())
        local_pos = np.flatnonzero(inside & valid & (bad if has_issue else True))
        if local_pos.size:
            observed = indices[local_pos]
            best_pos = _select_representative_pos(
                local_pos, inside, valid, bad, has_issue, details, agg
            )
            sample_pos = np.unique([0, best_pos, len(observed) - 1])
            purpose = "violation" if has_issue else "observation"
            evidence.extend(
                RuleEvidence(
                    int(observed[pos]),
                    repetition,
                    purpose,
                    representative=(int(pos) == best_pos),
                )
                for pos in sample_pos
            )
    return tuple(evidence)


def evaluate_rules(
    landmarks: np.ndarray,
    valid_mask: np.ndarray,
    profile: RuleProfile,
    *,
    context: RuleContext,
    supported_capabilities=None,
) -> list[RuleOutcome]:
    """``profile`` 中适用于 ``context.view`` 的规则逐条出结论，保持目录顺序。

    ``supported_capabilities=None`` 表示后端全部支持（MediaPipe），缺点判定不生效。
    """
    outcomes = []
    for spec in profile.rules:
        if spec.view not in ("any", context.view):
            continue
        outcome = _evaluate_phase(spec, landmarks, valid_mask, context, supported_capabilities)
        views = spec.required_views or (context.view,)
        missing = missing_phase_coverage(context.phase_coverage, spec.scope, views)
        if missing and outcome.skip_reason != SKIP_MISSING_LANDMARKS:
            sanitized = tuple(
                {**item, "verdictValue": None, "verdictLabel": "", "exceeded": None}
                for item in outcome.measurements
            )
            sanitized_instances = sanitize_coverage_instances(
                outcome.instances,
                context.phase_coverage,
                spec.scope,
                views,
                has_observed_frames=outcome.valid_frames > 0,
            )
            outcome = replace(
                outcome,
                state=RULE_STATE_UNABLE,
                skip_reason=SKIP_PHASE_NOT_FOUND,
                detail=missing,
                measurements=sanitized,
                instances=sanitized_instances,
                settled_frames=None,
            )
        outcomes.append(outcome)
    return outcomes
