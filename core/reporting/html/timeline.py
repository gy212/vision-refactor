# -*- coding: utf-8 -*-
"""图文报告的相位时间线：把相位时间线数据画成自包含的内联 SVG（2px 圆角描边、4px 网格、无外部资源）。"""

from __future__ import annotations

import html
import math
import re

from core.reporting.html.icons import (
    COLOR_CANDIDATE,
    COLOR_CANDIDATE_BG,
    COLOR_CANDIDATE_BORDER,
    COLOR_NOT_OBSERVED,
    COLOR_NOT_OBSERVED_BG,
    COLOR_UNABLE,
    COLOR_UNABLE_BG,
    COLOR_UNABLE_BORDER,
)
from core.reporting.practice_types import PhaseTimelineItem, StatusCounts

_FONT = "font-family=\"-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Microsoft YaHei UI', sans-serif\""
_NODE_H = 68
_NODE_Y = 36
_MIN_NODE_W = 136
_MAX_AUTO_NODE_W = 180
_TEXT_PAD_LEFT = 12
_TEXT_PAD_RIGHT = 8
_START_ACCENT = "#1D4ED8"
_START_BORDER = "#BFDBFE"


def _normalize_id_prefix(id_prefix: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", id_prefix).strip("-")
    return f"{cleaned}-" if cleaned else ""


def _estimate_text_px(text: str, font_size: int) -> float:
    """估算中英文混排文字在 SVG 中的渲染宽度（px）。"""
    width = 0.0
    for ch in text:
        width += 1.0 if ord(ch) > 127 else 0.58
    return width * font_size


def _empty_svg(vb_w: int, prefix: str) -> str:
    title_id = f"{prefix}flow-title"
    desc_id = f"{prefix}flow-desc"
    return (
        f'<svg viewBox="0 0 {vb_w} 80" width="100%" height="auto" '
        f'role="img" aria-labelledby="{title_id} {desc_id}">\n'
        f'  <title id="{title_id}">动作阶段时序流图</title>\n'
        f'  <desc id="{desc_id}">暂无记录的动作阶段时序信息。</desc>\n'
        '  <rect width="100%" height="100%" rx="6" fill="#F8FAFC" stroke="#D8E0EA" stroke-width="1"/>\n'
        f'  <text x="400" y="45" fill="{COLOR_UNABLE}" font-size="12" text-anchor="middle" {_FONT}>未记录动作阶段时间</text>\n'
        "</svg>"
    )


def _svg_head(vb_w: int, vb_h: int, prefix: str, clip_defs: list[str]) -> list[str]:
    title_id = f"{prefix}flow-title"
    desc_id = f"{prefix}flow-desc"
    arrow_id = f"{prefix}arrow"
    arrow_warn_id = f"{prefix}arrow-warn"
    return [
        f'<svg viewBox="0 0 {vb_w} {vb_h}" width="100%" height="auto" '
        f'role="img" aria-labelledby="{title_id} {desc_id}">',
        f'  <title id="{title_id}">动作阶段时序流图</title>',
        f'  <desc id="{desc_id}">展示散打动作各阶段起止时间、检查项与疑似问题分布时序图。</desc>',
        "  <defs>",
        f'    <marker id="{arrow_id}" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">',
        f'      <polygon points="0 0, 8 3, 0 6" fill="{COLOR_UNABLE}"/>',
        "    </marker>",
        f'    <marker id="{arrow_warn_id}" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">',
        f'      <polygon points="0 0, 8 3, 0 6" fill="{COLOR_CANDIDATE}"/>',
        "    </marker>",
        *clip_defs,
        "  </defs>",
        '  <rect width="100%" height="100%" rx="6" fill="#F8FAFC" stroke="#D8E0EA" stroke-width="1"/>',
    ]


def _node_style(i: int, phase: PhaseTimelineItem) -> tuple[str, str, str, str, str, str]:
    """节点的填充、描边、强调线、徽标文字、徽标底色与徽标描边。"""
    if phase.candidate_count > 0:
        return (
            COLOR_CANDIDATE_BG,
            COLOR_CANDIDATE_BORDER,
            COLOR_CANDIDATE,
            f"⚠ {phase.candidate_count}项",
            "#FEF3C7",
            COLOR_CANDIDATE,
        )
    if phase.unable_count > 0:
        return (
            COLOR_UNABLE_BG,
            COLOR_UNABLE_BORDER,
            COLOR_UNABLE,
            f"? {phase.unable_count}项",
            COLOR_UNABLE_BORDER,
            COLOR_UNABLE,
        )
    if phase.not_observed_count > 0:
        return (
            "#FFFFFF",
            _START_BORDER if i == 0 else "#D8E0EA",
            _START_ACCENT if i == 0 else "#10B981",
            "✓",
            COLOR_NOT_OBSERVED_BG,
            COLOR_NOT_OBSERVED,
        )
    return (
        "#F8FAFC",
        "#D8E0EA",
        "#64748B",
        "—",
        COLOR_UNABLE_BG,
        "#64748B",
    )


def _node(i: int, phase: PhaseTimelineItem, nx: int, node_w: int, prefix: str) -> list[str]:
    ny, node_h = _NODE_Y, _NODE_H
    step_num = f"{i + 1:02d}"
    fill_color, stroke_color, accent_line, badge_text, badge_fill, badge_stroke = _node_style(
        i, phase
    )
    badge_w = 40 if len(badge_text) > 2 else 22
    badge_x = nx + node_w - badge_w - 6
    clip_id = f"{prefix}node-clip-{i}"
    max_text_w = max(24, node_w - _TEXT_PAD_LEFT - _TEXT_PAD_RIGHT)
    title_fit = (
        f' textLength="{max_text_w}" lengthAdjust="spacingAndGlyphs"'
        if _estimate_text_px(phase.title, 12) > max_text_w
        else ""
    )
    time_fit = (
        f' textLength="{max_text_w}" lengthAdjust="spacingAndGlyphs"'
        if _estimate_text_px(phase.time_range_text, 10) > max_text_w
        else ""
    )
    return [
        f"  <!-- Stage {step_num}: {html.escape(phase.title)} -->",
        f'  <rect x="{nx}" y="{ny}" width="{node_w}" height="{node_h}" rx="6" fill="#FFFFFF"/>',
        f'  <rect x="{nx}" y="{ny}" width="{node_w}" height="{node_h}" rx="6" '
        f'fill="{fill_color}" stroke="{stroke_color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
        f'  <line x1="{nx + 4}" y1="{ny + 8}" x2="{nx + 4}" y2="{ny + node_h - 8}" '
        f'stroke="{accent_line}" stroke-width="2" stroke-linecap="round"/>',
        f'  <text x="{nx + _TEXT_PAD_LEFT}" y="{ny + 20}" fill="{COLOR_UNABLE}" font-size="10" font-weight="600" '
        f"{_FONT}>{step_num}</text>",
        f'  <rect x="{badge_x}" y="{ny + 8}" width="{badge_w}" height="16" rx="4" '
        f'fill="{badge_fill}" stroke="{badge_stroke}" stroke-width="1"/>',
        f'  <text x="{badge_x + badge_w // 2}" y="{ny + 20}" fill="{badge_stroke}" font-size="9" font-weight="600" '
        f'text-anchor="middle" {_FONT}>{html.escape(badge_text)}</text>',
        f'  <text x="{nx + _TEXT_PAD_LEFT}" y="{ny + 40}" fill="#1F2937" font-size="12" font-weight="600" '
        f'clip-path="url(#{clip_id})"{title_fit} {_FONT}>{html.escape(phase.title)}</text>',
        f'  <text x="{nx + _TEXT_PAD_LEFT}" y="{ny + 58}" fill="#64748B" font-size="10" '
        f'clip-path="url(#{clip_id})"{time_fit} {_FONT}>{html.escape(phase.time_range_text)}</text>',
    ]


def generate_phase_timeline_svg(
    phases: list[PhaseTimelineItem], counts: StatusCounts, id_prefix: str = ""
) -> str:
    """Generate self-contained inline SVG timeline compliant with diagram-design Process/Timeline standard.

    Adheres strictly to:
    - 2px stroke, round caps/joins (stroke-linecap="round" stroke-linejoin="round")
    - 4px grid alignment for structural bounds
    - Accessible contract (role="img", aria-labelledby, <title>, <desc>)
    - Zero external URLs or fonts (no http:// or https://)
    - Globally unique DOM IDs when ``id_prefix`` is supplied for multi-action reports
    """
    prefix = _normalize_id_prefix(id_prefix)
    n = len(phases)
    vb_w = 800
    if n == 0:
        return _empty_svg(vb_w, prefix)

    margin_x = 24
    gap = 20
    raw_node_w = (vb_w - 2 * margin_x - (n - 1) * gap) / n
    needed_text_w = max(
        (
            max(
                _estimate_text_px(p.title, 12),
                _estimate_text_px(p.time_range_text, 10),
            )
            for p in phases
        ),
        default=0.0,
    )
    desired_min_w = min(
        _MAX_AUTO_NODE_W,
        max(
            _MIN_NODE_W,
            int(math.ceil((needed_text_w + _TEXT_PAD_LEFT + _TEXT_PAD_RIGHT) / 4.0) * 4),
        ),
    )
    node_w = int(max(desired_min_w, math.floor(raw_node_w / 4.0) * 4))
    center_y = _NODE_Y + _NODE_H // 2
    vb_w = max(vb_w, 2 * margin_x + n * node_w + (n - 1) * gap)

    xs = [margin_x + i * (node_w + gap) for i in range(n)]
    clip_w = max(24, node_w - _TEXT_PAD_LEFT - _TEXT_PAD_RIGHT + 2)
    clip_defs = [
        f'    <clipPath id="{prefix}node-clip-{i}">'
        f'<rect x="{xs[i] + _TEXT_PAD_LEFT - 2}" y="{_NODE_Y + 24}" width="{clip_w}" height="{_NODE_H - 26}"/>'
        "</clipPath>"
        for i in range(n)
    ]
    parts = _svg_head(vb_w, 132, prefix, clip_defs)
    for i in range(n - 1):  # 连线先画，节点压在上面
        warn = phases[i].candidate_count > 0 or phases[i + 1].candidate_count > 0
        marker_id = f"{prefix}arrow-warn" if warn else f"{prefix}arrow"
        stroke_color = COLOR_CANDIDATE if warn else COLOR_UNABLE
        parts.append(
            f'  <line x1="{xs[i] + node_w}" y1="{center_y}" x2="{xs[i + 1]}" y2="{center_y}" '
            f'stroke="{stroke_color}" stroke-width="2" stroke-linecap="round" marker-end="url(#{marker_id})"/>'
        )
    for i, phase in enumerate(phases):
        parts.extend(_node(i, phase, xs[i], node_w, prefix))
    parts.append("</svg>")
    return "\n".join(parts)
