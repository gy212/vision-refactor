# -*- coding: utf-8 -*-
"""图文报告的文本清洗与安全 HTML 片段格式化：脱敏本机绝对路径并做 HTML 转义，所有动态文字都经这里写入报告。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import html
import re
from typing import Any

from core.reporting.practice_types import ReportHeader, audit_log_parts, finite_float

WIN_UNC_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\)(?:[^\\/\r\n\"\'<>,;，。]+[\\/])*(?:[^\\/\r\n\"\'<>,;，。]*\.[a-zA-Z0-9_]+|[^ \t\\/\r\n\"\'<>,;，。]+)"
)
UNIX_PATH_RE = re.compile(
    r"/(?:home|Users)/(?:[^\\/\r\n\"\'<>,;，。]+[\\/])*(?:[^\\/\r\n\"\'<>,;，。]*\.[a-zA-Z0-9_]+|[^ \t\\/\r\n\"\'<>,;，。]+)"
)


def desensitize_paths(text: str) -> str:
    """Strip or replace Windows and Unix absolute filesystem paths to avoid machine leaks."""
    if not isinstance(text, str):
        return text
    cleaned = WIN_UNC_PATH_RE.sub("[已脱敏路径]", text)
    cleaned = UNIX_PATH_RE.sub("[已脱敏路径]", cleaned)
    return cleaned


def safe_clean(val: Any, default: str = "") -> str:
    """Safely handle None, desensitize filesystem paths, and HTML escape."""
    if val is None:
        val = default
    text = str(val)
    return html.escape(desensitize_paths(text))


def safe_float(val: Any, default: float = 0.0) -> float:
    """Safely coerce any value to a finite float, falling back to default on error."""
    numeric = finite_float(val, allow_str=True)
    return default if numeric is None else numeric


def format_audit_divs(audit_logs: Sequence[Mapping[str, Any]]) -> list[str]:
    """将复核历史记录格式化为转义脱敏后的 ``<div>`` 行列表。"""
    lines: list[str] = []
    for audit in audit_logs:
        when, teacher, decision, reason = audit_log_parts(audit)
        lines.append(
            f"<div>• {safe_clean(when)} 由 {safe_clean(teacher)} 复核为「{safe_clean(decision)}」；"
            f"原因：{safe_clean(reason)}</div>"
        )
    return lines


def format_custom_threshold_section(header: ReportHeader, fill_fn: Callable[..., str]) -> str:
    """将自定义规则阈值摘要与明细安全转义并填充为离线 HTML 提示区块；无自定义时返回空串。"""
    if not header.custom_threshold_note:
        return ""
    items_block = ""
    if header.custom_threshold_items:
        lis = "\n".join(
            f"        <li>{safe_clean(item)}</li>" for item in header.custom_threshold_items
        )
        items_block = (
            '\n      <ul style="margin: 6px 0 0; padding-left: 18px; '
            'font-size: 12px; color: var(--color-ink); line-height: 1.7;">\n'
            f"{lis}\n"
            "      </ul>"
        )
    return (
        fill_fn(
            "custom_threshold_section",
            note=safe_clean(header.custom_threshold_note),
            items_block=items_block,
        )
        + "\n"
    )
