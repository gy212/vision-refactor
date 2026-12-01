# -*- coding: utf-8 -*-
"""图文报告的状态配色与内联 SVG 状态图标（不引用任何外部资源）。"""

from __future__ import annotations

from core.reporting.practice_types import STATUS_STYLE

COLOR_CANDIDATE = STATUS_STYLE["candidate"]["fg"]  # Foreground alert
COLOR_CANDIDATE_BG = STATUS_STYLE["candidate"]["bg"]  # Light bg
COLOR_CANDIDATE_BORDER = STATUS_STYLE["candidate"]["border"]  # Border
COLOR_NOT_OBSERVED = STATUS_STYLE["not_observed"]["fg"]  # Success green
COLOR_NOT_OBSERVED_BG = STATUS_STYLE["not_observed"]["bg"]
COLOR_NOT_OBSERVED_BORDER = STATUS_STYLE["not_observed"]["border"]
COLOR_UNABLE = STATUS_STYLE["unable"]["fg"]  # Muted slate
COLOR_UNABLE_BG = STATUS_STYLE["unable"]["bg"]
COLOR_UNABLE_BORDER = STATUS_STYLE["unable"]["border"]
COLOR_REVOKED = STATUS_STYLE["revoked"]["fg"]  # Gray
COLOR_REVOKED_BG = STATUS_STYLE["revoked"]["bg"]
COLOR_REVOKED_BORDER = STATUS_STYLE["revoked"]["border"]
COLOR_VIOLATION = STATUS_STYLE["violation"]["fg"]
COLOR_VIOLATION_BG = STATUS_STYLE["violation"]["bg"]
COLOR_PASS = STATUS_STYLE["pass"]["fg"]
COLOR_PASS_BG = STATUS_STYLE["pass"]["bg"]

_ICON_BODIES = {
    "candidate": (
        "疑似问题",
        f'<path d="M12 4L4 19.5H20L12 4Z" stroke="{COLOR_CANDIDATE}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="{COLOR_CANDIDATE_BG}"/>'
        f'<line x1="12" y1="9" x2="12" y2="13.5" stroke="{COLOR_CANDIDATE}" stroke-width="2" stroke-linecap="round"/>'
        f'<circle cx="12" cy="16.5" r="1" fill="{COLOR_CANDIDATE}"/>',
    ),
    "violation": (
        "违规扣分",
        f'<circle cx="12" cy="12" r="9.5" stroke="{COLOR_VIOLATION}" stroke-width="2" fill="{COLOR_VIOLATION_BG}"/>'
        f'<line x1="8.5" y1="8.5" x2="15.5" y2="15.5" stroke="{COLOR_VIOLATION}" stroke-width="2" stroke-linecap="round"/>'
        f'<line x1="15.5" y1="8.5" x2="8.5" y2="15.5" stroke="{COLOR_VIOLATION}" stroke-width="2" stroke-linecap="round"/>',
    ),
    "not_observed": (
        "未发现问题",
        f'<circle cx="12" cy="12" r="9.5" stroke="{COLOR_NOT_OBSERVED}" stroke-width="2" fill="{COLOR_NOT_OBSERVED_BG}"/>'
        f'<path d="M7 12L10.5 15.5L17 9" stroke="{COLOR_NOT_OBSERVED}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
    ),
    "pass": (
        "通过",
        f'<circle cx="12" cy="12" r="9.5" stroke="{COLOR_PASS}" stroke-width="2" fill="{COLOR_PASS_BG}"/>'
        f'<path d="M7 12L10.5 15.5L17 9" stroke="{COLOR_PASS}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
    ),
    "unable": (
        "暂无法判断",
        f'<circle cx="12" cy="12" r="9.5" stroke="{COLOR_UNABLE}" stroke-width="2" fill="{COLOR_UNABLE_BG}"/>'
        f'<path d="M9.5 9.5C9.5 7.8 10.6 6.5 12 6.5C13.5 6.5 14.5 7.6 14.5 9C14.5 10.5 12 11.5 12 13" stroke="{COLOR_UNABLE}" stroke-width="2" stroke-linecap="round"/>'
        f'<circle cx="12" cy="16.5" r="1" fill="{COLOR_UNABLE}"/>',
    ),
    "revoked": (
        "已撤销",
        f'<circle cx="12" cy="12" r="9.5" stroke="{COLOR_REVOKED}" stroke-width="2" fill="{COLOR_REVOKED_BG}"/>'
        f'<line x1="7" y1="12" x2="17" y2="12" stroke="{COLOR_REVOKED}" stroke-width="2" stroke-linecap="round"/>',
    ),
}


def status_icon(status: str, size: int = 20) -> str:
    """状态对应的内联 SVG 图标；未知状态返回空串。"""
    entry = _ICON_BODIES.get(status)
    if entry is None:
        return ""
    label, body = entry
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" role="img" aria-label="{label}">'
        f"{body}</svg>"
    )
