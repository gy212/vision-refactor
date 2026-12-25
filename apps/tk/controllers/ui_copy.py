# -*- coding: utf-8 -*-
"""桌面端面向教练与考官的共享中文文案（纯 Python，零 ``tkinter`` 依赖）。

集中维护无效模板引导、录后错误码翻译以及学生练习/考试提示文案，避免各弹窗与控制器各自拼接内部英文标识。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

RECORDING_ERROR_CODE_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "result_write_failed": "结果保存失败",
        "app_closing": "应用正在关闭",
        "cancelled": "已取消",
        "auto_compare_disabled": "未开启自动比对",
        "skeleton_render_failed": "骨架成片生成失败",
        "transcode_failed": "视频转码失败",
        "transcode_error": "视频转码失败",
        "video_unreadable": "录像文件无法读取",
        "recording_missing": "录像文件缺失",
        "recording_empty": "录像无有效画面",
        "frame_count_mismatch": "正侧录像帧数不一致",
        "model_missing": "姿态模型未就绪",
        "template_missing": "标准模板缺失",
        "template_invalid": "标准模板无效",
        "template_mismatch": "正侧标准模板不匹配",
        "compare_failed": "动作比对失败",
        "ffmpeg_failed": "视频转码工具失败",
        "front_recording_failed": "正面录像失败",
        "side_recording_failed": "侧面录像失败",
        "begin_failed": "录制启动失败",
        "exam_aborted": "考试已中止",
    }
)

PRACTICE_ANALYZING_TEXT = "正在本机提取动作关键点并检查规则，完成后保存到个人历史…"
PRACTICE_ANALYSIS_ERROR_TEXT = "分析或保存失败，请检查姿态模型、视频和保存目录后重试。"

EXAM_NO_SCOREBOOK_TEXT = (
    "尚无本场成绩台账，无法重考。\n\n"
    "正确顺序：\n"
    "1. 导入考生名单并确认考题与评分配置\n"
    "2. 点击「开始考试」建立本场成绩表（系统会自动开启双摄）\n"
    "3. 考生考完（或失败/跳过）后，选中该考生点「重考」\n"
    "4. 若整场已结束或中止，再点一次「开始考试」才会叫到重考行\n\n"
    "说明：仅恢复名单不会恢复旧成绩；如需续接历史场次，请先点击「历史场次」加载原记录。"
)


def invalid_templates_message(names: Sequence[str], *, builder_button: str = "制作模板…") -> str:
    """多选添加无效模板时的桌面弹窗提示文案。"""
    listed = "\n".join(names)
    return (
        "以下文件不是当前版本可用的标准动作模板，已跳过：\n"
        f"{listed}\n\n"
        f"请点击「{builder_button}」打开「从视频制作模板」窗口重新生成后再添加。"
    )


def invalid_template_message(name: str, *, builder_button: str = "从视频制作模板…") -> str:
    """单选添加无效模板时的桌面弹窗提示文案。"""
    return (
        f"{name} 不是当前版本可用的标准动作模板，已跳过。\n\n"
        f"请点击「{builder_button}」打开「从视频制作模板」窗口重新生成后再添加。"
    )


def format_recording_error(error_code: str | None, message: str) -> str:
    """将录后处理错误码与明细格式化为纯中文提示，避免暴露内部英文 error_code。"""
    cleaned_msg = str(message or "").strip()
    code = str(error_code or "").strip()
    if not code:
        return cleaned_msg
    label = RECORDING_ERROR_CODE_LABELS.get(code)
    if not label:
        return cleaned_msg or "后台处理失败"
    if not cleaned_msg or cleaned_msg == label:
        return label
    if cleaned_msg.startswith(f"{label}：") or cleaned_msg.startswith(f"{label}:"):
        return cleaned_msg
    return f"{label}：{cleaned_msg}"


def practice_intro_text(default_model: str) -> str:
    """学生练习区顶部说明文案，与当前默认姿态模型保持同步。"""
    return (
        f"仅指出动作问题，不打分；默认使用 {default_model} 在本机运行。"
        "骨架、手部、自动比对、在线识别由学生练习模式锁定为关闭，不改你的设置"
    )


def exam_retest_processing_text(name: str) -> str:
    """考生仍在后台评分时拒绝重考的中文提示。"""
    return f"{name} 正在后台评分，请待出分后再重考。"


def exam_phase_status_text(phase_text: str) -> str:
    """考试阶段状态条的中文文案。"""
    return f"阶段：{phase_text}"


def exam_import_blocked_text(phase_text: str) -> str:
    """考试进行中禁止更换名单的中文提示。"""
    return f"当前阶段「{phase_text}」，请先中止当前考试再更换名单"


__all__ = [
    "EXAM_NO_SCOREBOOK_TEXT",
    "PRACTICE_ANALYSIS_ERROR_TEXT",
    "PRACTICE_ANALYZING_TEXT",
    "RECORDING_ERROR_CODE_LABELS",
    "exam_import_blocked_text",
    "exam_phase_status_text",
    "exam_retest_processing_text",
    "format_recording_error",
    "invalid_template_message",
    "invalid_templates_message",
    "practice_intro_text",
]
