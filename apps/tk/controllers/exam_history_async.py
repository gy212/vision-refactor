# -*- coding: utf-8 -*-
"""历史考试场次枚举与手动目录校验的零 Tk 后台调度器（复用共享双槽折叠加载器）。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.foundation import CancelToken, TaskGroup
from core.workflows import summarize_exam_session

from apps.tk.controllers.async_loader import TwoSlotFoldingLoader, UiPost

__all__ = ["ExamHistoryLoader", "InspectDirOutcome", "UiPost", "inspect_exam_directory"]


@dataclass(frozen=True)
class InspectDirOutcome:
    """手动选择历史考试场次目录的后台检验结果。"""

    target_dir: Path
    summary: Any | None
    missing_marker: bool


def inspect_exam_directory(
    target_dir: Path,
    *,
    summarizer: Callable[..., Any] | None = None,
    cancel_token: CancelToken | None = None,
) -> InspectDirOutcome:
    """校验目录标记文件并在后台解析历史考试场次摘要。"""
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    target = Path(target_dir)
    if not ((target / "exam_session.json").is_file() or (target / "成绩汇总.xlsx").is_file()):
        return InspectDirOutcome(target, None, True)
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    if summarizer is not None:
        summary = summarizer(target)
    else:
        summary = summarize_exam_session(target, cancel_token=cancel_token)
    return InspectDirOutcome(target, summary, False)


class ExamHistoryLoader:
    """历史场次枚举与手动目录检验的薄业务适配层（共享 ``TwoSlotFoldingLoader``）。"""

    def __init__(
        self,
        *,
        post: UiPost,
        tasks: TaskGroup,
        owner: str,
        list_sessions: Callable[[Path | None, CancelToken], Sequence[Any]],
        inspect_session: Callable[[Path, CancelToken], InspectDirOutcome],
        on_list_loaded: Callable[[Path | None, list[Any]], None],
        on_list_error: Callable[[Path | None, Exception], None],
        on_inspect_loaded: Callable[[InspectDirOutcome], None],
        on_inspect_error: Callable[[Path, Exception], None],
        on_cancelled: Callable[[str, Any], None] | None = None,
    ) -> None:
        def _forward_cancelled(kind: str, payload: Any) -> None:
            if on_cancelled is not None:
                mapped = "list" if kind == "primary" else "inspect"
                on_cancelled(mapped, payload)

        self._loader = TwoSlotFoldingLoader(
            post=post,
            tasks=tasks,
            owner=owner,
            task_name="exam-history-worker",
            run_primary=lambda target, tok: list(list_sessions(target, tok)),
            run_secondary=inspect_session,
            on_primary_loaded=lambda target, items: on_list_loaded(
                target, items if items is not None else []
            ),
            on_primary_error=on_list_error,
            on_secondary_loaded=lambda _target, outcome: on_inspect_loaded(outcome),
            on_secondary_error=on_inspect_error,
            on_cancelled=_forward_cancelled if on_cancelled is not None else None,
        )

    @property
    def loading_list(self) -> bool:
        return self._loader.loading_primary

    @property
    def loading_inspect(self) -> bool:
        return self._loader.loading_secondary

    def request_list(self, record_dir: Path | None) -> int:
        target = Path(record_dir) if record_dir is not None else None
        return self._loader.submit_primary(target)

    def request_inspect(self, target_dir: Path) -> tuple[int, int]:
        return self._loader.submit_secondary(Path(target_dir))

    def close(self) -> None:
        self._loader.close("window_closed")

    def wait_idle(self, timeout: float = 5.0) -> bool:
        return self._loader.wait_idle(timeout)
