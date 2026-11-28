# -*- coding: utf-8 -*-
"""录制与自动比对的纯配置与状态格式化：处理计划构建、模式预检组装、状态文案、分数回显与错误归集（无 ``tkinter`` 依赖）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from core.recording import (
    TERMINAL_STATUSES,
    FinishedSegment,
    ProcessingPlan,
    RecorderSnapshot,
    SegmentUpdate,
)
from core.workflows import PlanSettings, PreflightContext, build_segment_plan

from apps.tk.controllers.flags import LiveFlags

EMPTY_SCORES = "正面：-　侧面：-　综合：-"

STATUS_LABELS = {
    "queued": "排队中",
    "transcoding": "正在转码",
    "validating": "正在校验",
    "rendering": "正在生成骨架成片",
    "comparing": "正在比对",
    "completed": "已完成",
    "failed": "失败",
    "skipped": "已跳过",
    "cancelled": "已取消",
}


def percent(score: float | None) -> str:
    """将 0..1 分数格式化为保留 1 位小数的百分比，缺省返回 ``-``。"""
    return "-" if score is None else f"{float(score) * 100.0:.1f}%"


def auto_compare_hint(on: bool) -> str:
    """双摄录制自动比对开关的说明文案（面板初值与控制器切换共用）。"""
    return "录制后自动比对（检测一条龙）" if on else "仅录制落盘，不自动比对"


def parse_auto_compare_scale(value: str) -> bool:
    """自动比对滑块值吸附到两端；非数字值默认按开启处理。"""
    try:
        return float(value) >= 0.5
    except (TypeError, ValueError):
        return True


def compare_display(update: SegmentUpdate) -> tuple[str, str | None, str]:
    """片段后处理更新 → ``(状态标签, 分数行或 None, 错误明细)``。"""
    label = f"自动比对：{STATUS_LABELS.get(update.status, update.status)}"
    if update.status == "completed":
        scores = (
            f"正面：{percent(update.front_score)}　侧面：{percent(update.side_score)}　"
            f"综合：{int(update.combined_percent or 0)}%"
        )
        return label, scores, ""
    if update.status in TERMINAL_STATUSES:
        detail = f"{update.error_code}：{update.message}" if update.error_code else update.message
        return label, EMPTY_SCORES, detail
    return label, None, ""


def collect_recording_errors(pending: list[str], snapshot_errors: Mapping[str, str]) -> list[str]:
    """取出待提示错误并合并快照中的各路写错误（保序去重）。"""
    errors: list[str] = []
    while pending:
        errors.append(pending.pop(0))
    for view, error in snapshot_errors.items():
        text = f"{'第二路' if view == 'side' else '第一路'}：{error}"
        if text not in errors:
            errors.append(text)
    return errors


def recording_status_text(recorder: RecorderSnapshot) -> str:
    """根据录制器快照生成状态栏录制状态与路径说明文字。"""
    if recorder.state in ("recording", "paused"):
        multi = len(recorder.views) > 1
        texts = [
            str(snap.result_path) if snap.result_path is not None else "（准备中）"
            for snap in recorder.views.values()
        ]
        path_text = f"正面 {texts[0]}；侧面 {texts[1]}" if multi else texts[0]
        prefix = "录制中" if recorder.state == "recording" else "已暂停"
        return f"{prefix}：{path_text}"
    return "正在结束录制…" if recorder.state == "stopping" else ""


def build_recording_plan(
    segment: FinishedSegment,
    flags: LiveFlags,
    *,
    auto_compare: bool,
    front_templates: Sequence[Path],
    side_templates: Sequence[Path],
) -> ProcessingPlan | None:
    """按片段类型与会话标志组装录后处理计划。"""
    if not segment.multi:
        settings = PlanSettings(
            record_skeleton=flags.record_skeleton,
            auto_compare=False,
            pose_variant=flags.pose_variant,
            enable_hands=flags.enable_hands,
        )
    else:
        settings = PlanSettings(
            record_skeleton=flags.record_skeleton,
            auto_compare=bool(auto_compare),
            front_templates=tuple(front_templates),
            side_templates=tuple(side_templates),
            pose_variant=flags.pose_variant,
            enable_hands=flags.enable_hands,
        )
    return build_segment_plan(segment, settings)


def build_preflight_context(
    flags: LiveFlags,
    *,
    skeleton_on: bool,
    front_templates: Sequence[Path],
    side_templates: Sequence[Path],
    model_installed: Callable[[str], bool],
    identity_error: str | None = None,
    cameras_error: str | None = None,
) -> PreflightContext:
    """按录制标志与模板列表构造模式预检上下文。"""
    return PreflightContext(
        dual_active=flags.dual_active,
        recording_ready=flags.recording_ready,
        skeleton_on=skeleton_on,
        front_templates=tuple(front_templates),
        side_templates=tuple(side_templates),
        model_installed=model_installed,
        identity_error=identity_error,
        cameras_error=cameras_error,
    )
