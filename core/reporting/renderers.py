"""学生练习历史导出的 HTML 图文报告渲染器表，由调用方注入 ``HistoryStore``。"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from core.reporting.html import render_html_report

ReportRenderer = Callable[[dict, Path], str]  # (历史记录, 历史根目录) -> 报告全文


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def practice_report_renderers(
    *, clock: Callable[[], datetime | str] | None = None
) -> dict[str, ReportRenderer]:
    """``.html``/``.htm`` → 自包含的离线图文报告（导出端注入独立生成时间）。"""
    now_fn = _utc_now if clock is None else clock

    def _html(record: dict, history_root: Path) -> str:
        return render_html_report(record, history_root=history_root, generated_at=now_fn())

    return {".html": _html, ".htm": _html}
