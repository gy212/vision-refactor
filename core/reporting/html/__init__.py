"""练习与考试图文报告（HTML）的公共 API：渲染器、导出接口、相位时间线 SVG 与路径脱敏。"""

from core.reporting.html.exam_report import export_exam_html, render_exam_html
from core.reporting.html.renderer import render_html_report, render_model_html
from core.reporting.html.sanitize import desensitize_paths, safe_clean
from core.reporting.html.timeline import generate_phase_timeline_svg

__all__ = [
    "desensitize_paths",
    "export_exam_html",
    "generate_phase_timeline_svg",
    "render_exam_html",
    "render_html_report",
    "render_model_html",
    "safe_clean",
]
