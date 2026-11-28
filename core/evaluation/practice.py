# -*- coding: utf-8 -*-
"""学生练习分析：逐帧序列提取、相位窗口、经规则引擎的单视角判定与正侧证据融合，产出练习结果字典（设计文档 §7.8）。

规则输入与单视角判定和考试、离线处理共用 ``rule_checks``（统一目录 ``sanda_v5``，D-3、D-5）；练习在此之上做正侧证据融合。
丢失帧全无效，绝不复用上一帧；结论只是待教师确认的问题说明，``scoreAuthorized=False``。
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
import time
from pathlib import Path

from core.evaluation.paired_torso import paired_torso_measurements
from core.evaluation.action_record import shared_action_record
from core.evaluation.action_catalog import action_definition
from core.evaluation.rule_checks import rule_series, synchronized_windows, view_outcomes
from core.evaluation.rules.adapters import to_practice_check
from core.evaluation.rules.sanda_v5 import (
    RULE_VERSION,
    FeedbackConfig,
    build_checks,
    check_view_weights,
    load_feedback_config,
    rule_profile,
)
from core.evaluation.rules.spec import RuleOutcome
from core.foundation.geometry import torso_length
from core.foundation.paths import models_dir
from core.foundation.signal import contiguous_runs
from core.foundation.tasks import Cancelled, from_stopped
from core.media.segment_layout import VIEW_LABELS as _VIEW_LABELS
from core.media.video_source import (
    UndecodableFrame,
    VideoFpsUnavailable,
    VideoOpenError,
)
from core.pose.engine import create_engine
from core.pose.extract import (
    extract_pose_sequence,
    practice_engine,
    practice_v4_profile,
)
from core.pose.pair_extract import extract_pose_pair
from core.pose.sequence import Coords, GapPolicy, PoseSequence


def create_practice_engine(cfg: FeedbackConfig | None = None):
    """练习分析用的 MediaPipe 引擎（不联网下载模型）。"""
    cfg = cfg or FeedbackConfig()
    return create_engine(practice_engine(cfg.pose_variant), models_dir=models_dir(), download=False)


_DEFAULT_CREATE_PRACTICE_ENGINE = create_practice_engine
_DEFAULT_MODELS_DIR = models_dir
_DEFAULT_CREATE_ENGINE = create_engine


def _resolve_engine_factory(cfg: FeedbackConfig, pipeline_factory):
    """默认生产路径返回 None 复用主线程单次模型预播种与 pose_cache；外部注入或打桩时退回闭包工厂。"""
    if pipeline_factory is not None:
        return pipeline_factory
    if (
        create_practice_engine is not _DEFAULT_CREATE_PRACTICE_ENGINE
        or models_dir is not _DEFAULT_MODELS_DIR
        or create_engine is not _DEFAULT_CREATE_ENGINE
    ):
        return lambda: create_practice_engine(cfg)
    return None


@contextmanager
def _practice_extract_errors() -> Iterator[None]:
    """统一将底层视频/取消异常转换为练习分析对外的业务错误契约。"""
    try:
        yield
    except VideoOpenError as exc:
        raise ValueError(f"视频无法读取，请重新录制：{exc.path.name}") from None
    except VideoFpsUnavailable:
        raise ValueError("视频帧率不可用，请重新录制") from None
    except UndecodableFrame:
        raise ValueError("视频存在不可解码的帧，请重新录制") from None
    except Cancelled:
        raise InterruptedError("分析已取消") from None


def _sequence_to_series(
    seq: PoseSequence,
    started: float | None = None,
    *,
    elapsed_s: float | None = None,
) -> dict:
    """将提取出的 ``PoseSequence`` 转为练习规则序列字典（宽高比修正坐标、丢帧全无效）。"""
    if len(seq) == 0:
        raise ValueError("视频没有可读取的帧，请重新录制")
    w, h = (int(v) for v in seq.source_wh[-1])
    fps = seq.meta.fps_reported
    series = rule_series(
        seq.raw(GapPolicy.ZERO, Coords.ASPECT_CORRECTED).copy(),
        seq.frame_index,
        fps,
        w / h,
    )
    if elapsed_s is not None:
        analysis_seconds = max(0.0, float(elapsed_s))
    elif started is not None:
        analysis_seconds = max(0.0, time.monotonic() - started)
    else:
        raise ValueError("started 与 elapsed_s 不能同时为 None")
    inference_w, inference_h = seq.meta.inference_size
    series["capture"] = {
        "sourceFps": fps,
        "sourceFrames": seq.meta.frames_scanned,
        "analyzedFrames": len(series["frames"]),
        "stride": seq.meta.stride,
        "width": w,
        "height": h,
        "inferenceWidth": inference_w,
        "inferenceHeight": inference_h,
        "analysisSeconds": round(analysis_seconds, 3),
    }
    return series


def extract_series(
    path: Path, cfg: FeedbackConfig, stopped: Callable[[], bool], pipeline_factory=None
) -> dict:
    """默认原帧率逐帧推理，只保留关键点。丢失帧全无效，绝不复用上一帧。

    ``PRACTICE_V4`` 提取（长边上限、抽帧取自 ``cfg``）+ ``raw(ZERO, ASPECT_CORRECTED)``：x、z 统一为图像高度单位。
    """
    started = time.monotonic()
    profile = practice_v4_profile(sample_fps=cfg.sample_fps, max_edge=cfg.max_edge)
    with _practice_extract_errors():
        seq = extract_pose_sequence(
            path,
            practice_engine(cfg.pose_variant),
            profile,
            cancel=from_stopped(stopped),
            engine_factory=_resolve_engine_factory(cfg, pipeline_factory),
        )
    return _sequence_to_series(seq, started)


_DEFAULT_EXTRACT_SERIES = extract_series


def _observe_view(
    c: dict,
    view: str,
    series: dict,
    view_windows: dict,
    view_diagnostics: dict,
    alignment: dict,
    weights: dict,
    cfg: FeedbackConfig,
    evidence: dict,
    outcome: RuleOutcome,
    views: dict,
    diagnostics: dict,
):
    """一路视角对一个检查项的观测：``(该阶段时间段或 None, (是否有问题, 证据权重) 或 None)``。

    ``outcome`` 是 ``evaluate_rules`` 对该项在本视角的结论；调用方只传入该项使用的视角。
    """
    indices = view_windows.get((c["segment"], c["phase"]))
    if indices is None or len(indices) < cfg.min_valid:
        c["viewProblems"][view] = outcome.detail or (
            "未找到该阶段；" + view_diagnostics.get("reason", "阶段不足")
        )
        to_practice_check(c, view, outcome, weights[view], views, diagnostics, evidence)
        return None, None
    # 共用的只能是同步时间段；每路仍须独立提供有效人体和规则所需的点。
    ranges = None
    body_valid = (
        torso_length(
            series["landmarks"][indices],
            series["valid_mask"][indices],
            "visible_side_chain",
        )
        > 1e-4
    )
    if body_valid.mean() >= cfg.valid_ratio and body_valid.sum() >= cfg.min_valid:
        offset = alignment["sideOffsetSeconds"] if view == "side" else 0
        ranges = [
            (
                float(series["times"][run[0]]) + offset,
                float(series["times"][run[-1]]) + offset,
            )
            for run in contiguous_runs(indices)
        ]
    else:
        c["viewProblems"][view] = f"该阶段可见肩髋链不足（{body_valid.sum()}/{len(indices)}帧）"
    return ranges, to_practice_check(c, view, outcome, weights[view], views, diagnostics, evidence)


def _fuse(
    c: dict,
    views: dict,
    ranges: dict,
    outcomes: dict,
    weights: dict,
    alignment: dict,
    cfg: FeedbackConfig,
) -> None:
    """正侧观测合成一个检查项的状态与原因；任一前提不满足时保持 ``unable`` 并写明原因。"""
    required_views = [view for view, weight in weights.items() if weight > 0]
    if any(view not in views for view in required_views):
        c["reason"] = (
            "缺少"
            + "、".join(_VIEW_LABELS[view] for view in required_views if view not in views)
            + "视频，无法检查这一项"
        )
        return
    if any(view not in ranges for view in required_views):
        c["reason"] = "；".join(
            _VIEW_LABELS[v] + "：" + c["viewProblems"].get(v, "阶段不足")
            for v in required_views
            if v not in ranges
        )
        return
    # 动作阶段来自同一份识别；这里只核对两路是否覆盖该时间。
    # 本身需要双路数据的测量（如肩线朝向）仍由其规则检查数据完整性。
    if len(required_views) > 1:
        scope = f"{c['segment']}:{c['phase']}"
        correspondence = alignment["phases"][scope]
        if not correspondence["reliable"]:
            c["reason"] = correspondence["reason"]
            return
    if any(weight > 0 and view not in outcomes for view, weight in weights.items()):
        c["reason"] = "；".join(
            _VIEW_LABELS[v] + "：" + problem for v, problem in c["viewProblems"].items()
        )
        return
    total = sum(value[1] for value in outcomes.values())
    effective = {view: value[1] / total for view, value in outcomes.items()}
    support = sum(effective[view] * value[0] for view, value in outcomes.items())
    c["fusion"].update(effectiveWeights=effective, support=float(support))
    if support >= cfg.fusion_support - 1e-9:
        c["status"] = "candidate"
    elif support <= 1 - cfg.fusion_support + 1e-9:
        c["status"] = "not_observed"
    else:
        c["reason"] = "正侧加权证据接近，暂不能确定，请教师复核"
        return
    if c["fusion"]["method"] == "weighted_support":
        c["reason"] = "按动作与检查项权重、有效帧比例融合；权重待标定"
    else:
        primary_label = "正面" if weights["front"] else "侧面"
        c["reason"] = f"本项按{primary_label}的检查结果判断；不要求另一面也单独判断这一项"


def _evaluate_check(
    c: dict,
    views: dict,
    windows: dict,
    diagnostics: dict,
    alignment: dict,
    outcomes_by_view: dict,
    cfg: FeedbackConfig,
    evidence: dict,
) -> None:
    c.update(
        status="unable",
        reason="关键点、视角或动作阶段不足，请重新录制",
        evidence=[],
        review="pending",
    )
    weights = check_view_weights(c, cfg)
    c["fusion"] = {
        "method": "weighted_support" if all(weights.values()) else "primary_view",
        "baseWeights": weights,
        "effectiveWeights": {},
        "support": None,
        "threshold": cfg.fusion_support,
        "calibrationStatus": "unvalidated",
    }
    c["measurements"] = []
    c["viewProblems"] = {}
    outcomes = {}
    ranges = {}
    for view in ("front", "side"):
        if view not in views or weights[view] == 0:
            continue
        view_ranges, outcome = _observe_view(
            c,
            view,
            views[view],
            windows[view],
            diagnostics[view],
            alignment,
            weights,
            cfg,
            evidence,
            outcomes_by_view[view][c["id"]],
            views,
            diagnostics,
        )
        if view_ranges is not None:
            ranges[view] = view_ranges
        if outcome is not None:
            outcomes[view] = outcome
    _fuse(c, views, ranges, outcomes, weights, alignment, cfg)


def _view_diagnostics(views: dict, diagnostics: dict, phase_sources: dict) -> dict:
    return {
        view: {
            **diagnostics[view],
            "phaseSource": phase_sources[view],
            "bodyValidFrames": int(
                (torso_length(s["landmarks"], s["valid_mask"], "visible_side_chain") > 1e-4).sum()
            ),
            "totalFrames": len(s["times"]),
            "jointValidRatios": s["valid_mask"].mean(axis=0).tolist(),
        }
        for view, s in views.items()
    }


def _phase_ranges(views: dict, windows: dict) -> dict:
    return {
        view: [
            {
                "segment": segment,
                "phase": phase,
                "ranges": [
                    [float(series["times"][run[0]]), float(series["times"][run[-1]])]
                    for run in contiguous_runs(indices)
                ],
            }
            for (segment, phase), indices in windows[view].items()
        ]
        for view, series in views.items()
    }


def select_practice_checks(
    action: str,
    stance: str,
    *,
    pose_variant: str = "full",
    disabled_checks: Collection[str] = (),
) -> tuple[list[dict], list[str], int]:
    """按全局关闭 ID 过滤当前动作的检查项，并阻止当前动作全部检查项被关闭。"""
    all_checks = build_checks(action, stance, pose_variant=pose_variant)
    disabled_set = {s.strip() for s in (disabled_checks or ()) if isinstance(s, str) and s.strip()}
    skipped_ids = [c["id"] for c in all_checks if c["id"] in disabled_set]
    enabled_checks = [c for c in all_checks if c["id"] not in disabled_set]
    if not enabled_checks:
        raise ValueError("当前动作至少需要保留 1 个开启的检查项")
    return enabled_checks, skipped_ids, len(all_checks)


def evaluate_series(
    action: str,
    stance: str,
    views: dict,
    cfg: FeedbackConfig | None = None,
    *,
    disabled_checks: Collection[str] = (),
) -> dict:
    """``views``（``{"front"/"side": extract_series 的结果}``）上的练习结果字典（``schemaVersion=1``）。"""
    cfg = cfg or FeedbackConfig()
    checks, skipped_ids, total_catalog_checks = select_practice_checks(
        action,
        stance,
        pose_variant=cfg.pose_variant,
        disabled_checks=disabled_checks,
    )
    windows, diagnostics, alignment, phase_sources = synchronized_windows(
        views, action, stance, cfg
    )
    base_profile = rule_profile(action, stance, cfg)
    enabled_ids = {c["id"] for c in checks}
    profile = replace(
        base_profile,
        rules=tuple(spec for spec in base_profile.rules if spec.code in enabled_ids),
    )
    paired = (
        paired_torso_measurements(views)
        if any(len(s.required_views) > 1 for s in profile.rules)
        else {}
    )
    outcomes_by_view = {
        view: view_outcomes(
            view,
            s,
            windows[view],
            profile,
            action,
            stance,
            cfg,
            paired_torso=paired.get(view),
            phase_instances=(
                diagnostics[view].get("phaseInstances")
                or diagnostics[view].get("projectedPhaseInstances", ())
            ),
            phase_coverage=alignment["phases"],
            event_details=(
                diagnostics[view].get("eventDetails")
                or diagnostics[view].get("projectedEventDetails", ())
            ),
            combo_pairs=diagnostics[view].get("comboPairs", ()),
            repetitions=diagnostics[view].get("repetitions", ()),
        )
        for view, s in views.items()
    }
    evidence = {}
    for c in checks:
        _evaluate_check(c, views, windows, diagnostics, alignment, outcomes_by_view, cfg, evidence)
    unable, summary, repetitions = _summarize_practice(action, checks, diagnostics)
    result = {
        "schemaVersion": 1,
        "ruleVersion": RULE_VERSION,
        "action": action,
        "stance": stance,
        "backend": "mediapipe",
        "poseVariant": cfg.pose_variant,
        "delegate": "cpu",
        "actionSource": "user_selected",
        "fusionMethod": "action_rule_quality_weighted_v1",
        "inputViews": sorted(views),
        "capture": {view: series.get("capture", {}) for view, series in views.items()},
        "alignment": alignment,
        "sharedActionRecord": shared_action_record(
            action, stance, diagnostics, alignment, phase_sources
        ),
        "diagnostics": _view_diagnostics(views, diagnostics, phase_sources),
        "phaseWindows": _phase_ranges(views, windows),
        "config": asdict(cfg),
        "status": "partial" if unable else "completed",
        "needsRerecord": unable,
        "scoreAuthorized": False,
        "calibrationStatus": "unvalidated",
        "summary": summary,
        "checks": checks,
        "evidence": list(evidence.values()),
        "reviewHistory": [],
    }
    if repetitions is not None:
        result["repetitions"] = repetitions
    if skipped_ids:
        result["disabledCheckIds"] = skipped_ids
        result["totalCatalogChecks"] = total_catalog_checks
    return result


def _summarize_practice(
    action: str, checks: list[dict], diagnostics: dict
) -> tuple[bool, str, dict | None]:
    """根据检查结果与重复次数生成练习总评状态、摘要与次数记录。"""
    unable = any(c["status"] == "unable" for c in checks)
    issues = any(c["status"] == "candidate" for c in checks)
    if issues:
        summary = "规则检查发现待教师确认的问题"
    elif unable:
        summary = "证据不足，请重新录制"
    else:
        summary = "已检查项目未发现明显问题，不代表全部项目合格"
    repetitions = _repetitions(action, diagnostics)
    if repetitions is not None and repetitions["detected"] != repetitions["expected"]:
        summary += f"；检测到 {repetitions['detected']} 次动作，应做 {repetitions['expected']} 次"
    if repetitions is not None and repetitions.get("incompleteRecovery"):
        summary += "；存在打出后保持的动作，尚未观察到收回"
    return unable, summary, repetitions


def _repetitions(action: str, diagnostics: dict) -> dict | None:
    """按侧面逐次评分策略登记的动作统计重复次数与各次时间；其余动作不统计次数，为 None。"""
    side = diagnostics.get("side", {})
    if action_definition(action).scoring != "per_repetition" or "repetitions" not in side:
        return None
    result = {
        "expected": side["expectedRepetitions"],
        "detected": len(side["repetitions"]),
        "times": side["repetitions"],
    }
    if side.get("incompleteRecovery"):
        result["incompleteRecovery"] = side["incompleteRecovery"]
    return result


def analyze_practice(
    action,
    stance,
    front,
    side,
    *,
    stopped=lambda: False,
    config=None,
    pipeline_factory=None,
    disabled_checks: Collection[str] = (),
    parallel: bool = True,
) -> dict:
    """正、侧两路练习视频（可缺一路）→ 练习结果字典；``config=None`` 时读 ``feedback_config.json``。"""
    cfg = config or load_feedback_config()
    select_practice_checks(
        action,
        stance,
        pose_variant=cfg.pose_variant,
        disabled_checks=disabled_checks,
    )
    if front is not None and side is not None and Path(front).samefile(Path(side)):
        raise ValueError("正侧面不能使用同一个视频，请选择同次录制的两路视频")
    views = {}
    if front is not None and side is not None and extract_series is _DEFAULT_EXTRACT_SERIES:
        if stopped():
            raise InterruptedError("分析已取消")
        profile = practice_v4_profile(sample_fps=cfg.sample_fps, max_edge=cfg.max_edge)
        elapsed = [0.0, 0.0]
        with _practice_extract_errors():
            seq_f, seq_s = extract_pose_pair(
                Path(front),
                Path(side),
                practice_engine(cfg.pose_variant),
                profile,
                parallel=parallel,
                cancel=from_stopped(stopped),
                engine_factory=_resolve_engine_factory(cfg, pipeline_factory),
                elapsed_out=elapsed,
            )
        views["front"] = _sequence_to_series(seq_f, elapsed_s=elapsed[0])
        views["side"] = _sequence_to_series(seq_s, elapsed_s=elapsed[1])
    else:
        for view, path in (("front", front), ("side", side)):
            if stopped():
                raise InterruptedError("分析已取消")
            if path is not None:
                views[view] = extract_series(Path(path), cfg, stopped, pipeline_factory)
    if stopped():
        raise InterruptedError("分析已取消")
    return evaluate_series(action, stance, views, cfg, disabled_checks=disabled_checks)
