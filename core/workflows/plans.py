# -*- coding: utf-8 -*-
"""片段处理计划的构建：开录时由工作流给出 ``SegmentIntent``，结束时按它与用户设置组装 ``ProcessingPlan``。

开录方把 ``SegmentIntent`` 放进 ``SegmentMeta.context``，片段结束时 ``build_segment_plan`` 读回它：
考试片段在步骤前加裁剪并强制比对，学生练习强制不比对，普通片段跟随结束时的自动比对开关（设计文档 §8.4、§8.5）。
单路片段只转码（V-4）。录像本身是原始画面，开了"录制骨架"的片段在录后生成骨架成片（D-26）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.evaluation import ExamScoringConfig, is_static_action
from core.recording import (
    FinishedSegment,
    ProcessingPlan,
    RenderSkeleton,
    ResultSpec,
    dual_segment_steps,
    single_segment_steps,
    skeleton_engine,
)
from core.workflows.exam.clip import EXAM_CLOSE_BUDGET_S, ExamClipStep
from core.workflows.exam.records import exam_config_to_dict


@dataclass(frozen=True)
class SegmentIntent:
    """开录时冻结的片段意图。``auto_compare`` 为 None 时跟随用户开关；``exam`` 与 ``exam_config`` 是开考时冻结的考生与评分配置快照。"""

    auto_compare: bool | None = None
    exam: Mapping[str, Any] | None = None
    exam_config: ExamScoringConfig | None = None


@dataclass(frozen=True)
class PlanSettings:
    """片段结束时读取的用户设置与模板池。"""

    record_skeleton: bool
    auto_compare: bool
    front_templates: tuple[Path, ...] = ()
    side_templates: tuple[Path, ...] = ()
    pose_variant: str = "full"  # 骨架成片用会话的模型与手部设置
    enable_hands: bool = False
    exam_config: ExamScoringConfig | None = None


def segment_intent(segment: FinishedSegment) -> SegmentIntent:
    """片段开录时登记的意图；没有登记（如旧路径开录）时按普通片段处理。"""
    context = segment.ref.meta.context
    return context if isinstance(context, SegmentIntent) else SegmentIntent()


def _resolve_templates(
    settings: PlanSettings, exam_config: ExamScoringConfig | None
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    if exam_config is not None:
        front_templates = tuple(
            binding.front_template
            for act in exam_config.actions
            if (binding := exam_config.templates.get(act)) is not None
            and binding.front_template is not None
        )
        side_templates = tuple(
            binding.side_template
            for act in exam_config.actions
            if (binding := exam_config.templates.get(act)) is not None
            and binding.side_template is not None
        )
        return front_templates, side_templates
    return tuple(settings.front_templates), tuple(settings.side_templates)


def build_segment_plan(segment: FinishedSegment, settings: PlanSettings) -> ProcessingPlan:
    """按片段意图与结束时的设置组装处理计划。"""
    skeleton = None
    if settings.record_skeleton:
        skeleton = RenderSkeleton(skeleton_engine(settings.pose_variant, settings.enable_hands))
    if not segment.multi:
        # 骨架成片可能很久：关窗时取消（保留原始录像），只转码的计划关窗后仍做完（V-4）
        return ProcessingPlan(
            single_segment_steps(skeleton=skeleton), finish_on_close=skeleton is None
        )
    intent = segment_intent(segment)
    auto_compare = (
        settings.auto_compare if intent.auto_compare is None else bool(intent.auto_compare)
    )
    exam_config: ExamScoringConfig | None = None
    if intent.exam is not None and auto_compare:
        exam_config = intent.exam_config if intent.exam_config is not None else settings.exam_config
    front_templates, side_templates = _resolve_templates(settings, exam_config)
    steps = dual_segment_steps(
        record_skeleton=settings.record_skeleton,
        auto_compare=auto_compare,
        front_templates=front_templates,
        side_templates=side_templates,
        skeleton=skeleton,
        exam_config=exam_config,
    )
    exam = dict(intent.exam) if intent.exam is not None else None
    if exam is not None:
        static_only = bool(
            exam_config is not None
            and exam_config.actions
            and all(is_static_action(act) for act in exam_config.actions)
        )
        steps = (ExamClipStep(is_static=static_only), *steps)
    return ProcessingPlan(
        steps,
        result=ResultSpec(
            record_skeleton=settings.record_skeleton,
            auto_compare=auto_compare,
            front_template=front_templates[0] if front_templates else Path(""),
            side_template=side_templates[0] if side_templates else Path(""),
            exam=exam,
            exam_config=exam_config_to_dict(exam_config),
            front_templates=front_templates,
            side_templates=side_templates,
        ),
        close_budget_s=EXAM_CLOSE_BUDGET_S if exam is not None else 0.0,
    )
