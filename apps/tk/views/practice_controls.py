# -*- coding: utf-8 -*-
"""学生练习的身份与分析控件：学号、姓名、动作、实战式、分析模型，以及个人历史、导入旧视频、导出图文报告与取消分析按钮。

分析任务与历史存储在 ``PracticeAnalysis``；本视图负责输入校验、弹框与按钮状态，历史窗口见 ``practice_history``。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from tkinter import StringVar, filedialog, messagebox, ttk
from typing import Any

from core.evaluation import ACTIONS, DEFAULT_STANCE, STANCES
from core.foundation import TaskGroup
from core.services import HistoryStore, validate_identity

from apps.tk.controllers.practice_analysis import (
    DEFAULT_MODEL,
    MODEL_CHOICES,
    PracticeAnalysis,
)
from apps.tk.controllers.practice_checks import (
    checks_button_text,
    validate_action_checks,
)
from apps.tk.controllers.practice_history import (
    ExportFailure,
    ExportResult,
    PracticeExportCoordinator,
)
from apps.tk.views.practice_checks_dialog import PracticeChecksDialog
from apps.tk.views.practice_history import HistoryWindow
from apps.tk.views.practice_import_dialog import PracticeVideoImportDialog
from apps.tk.views.widgets import window_exists

_logger = logging.getLogger(__name__)


class PracticeControls:
    _closing = False

    def __init__(
        self,
        parent: Any,
        *,
        root: Any,
        post: Callable[[Callable[[], Any]], Any],
        set_busy: Callable[[bool], None],
        show_result: Callable[[str], None],
        set_status: Callable[[str], None],
        can_analyze: Callable[[], bool],
        on_identity_changed: Callable[[], None] | None = None,
        on_cancelled: Callable[[], None] | None = None,
        on_record_updated: Callable[[dict], None] | None = None,
    ) -> None:
        self.root = root
        self.post = post
        self._closing = False
        self.io_tasks = TaskGroup("practice-io")
        self._history_seq = 0
        self.set_busy, self.show_result, self.set_status = (
            set_busy,
            show_result,
            set_status,
        )
        self.can_analyze = can_analyze
        self.on_identity_changed = on_identity_changed
        self.on_cancelled = on_cancelled
        self.on_record_updated = on_record_updated
        self.analysis = PracticeAnalysis(
            post,
            on_busy=set_busy,
            on_result=show_result,
            on_status=set_status,
            on_finished=self._on_finished,
            current_student_id=lambda: self.student_id.get(),
            on_record_updated=self._handle_record_updated,
        )
        self.exporter = PracticeExportCoordinator(
            post=post,
            tasks=self.io_tasks,
            history_provider=lambda: self.history(),
            current_student_id=lambda: self.student_id.get(),
            is_analysis_busy=lambda: self.busy,
            on_busy_changed=lambda _busy: self._sync_export_button(),
            on_succeeded=self._on_export_succeeded,
            on_failed=self._on_export_failed,
        )
        self.history_window: HistoryWindow | None = None
        self.checks_dialog: PracticeChecksDialog | None = None
        self.import_dialog: PracticeVideoImportDialog | None = None
        self._import_identity: dict[str, str] | None = None
        self._import_generation = 0
        self.student_id = StringVar(root, value="")
        self.student_name = StringVar(root, value="")
        self.action = StringVar(
            root, value=ACTIONS["step_straight_combo"]
        )  # 第二批样本标定的动作（D-24）
        self.stance = StringVar(root, value=STANCES["left"])
        self.analysis_model = StringVar(root, value=DEFAULT_MODEL)
        self.fields: list[tuple[Any, str]] = []
        self._build(parent)
        self.student_id.trace_add("write", self.identity_changed)
        self.student_name.trace_add("write", self._import_context_changed)
        self.action.trace_add("write", self._import_context_changed)
        self.stance.trace_add("write", self._import_context_changed)

    def _build(self, parent: Any) -> None:
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=(6, 0))
        for label, variable, values in (
            ("学号", self.student_id, None),
            ("姓名（选填）", self.student_name, None),
            ("动作", self.action, list(ACTIONS.values())),
            ("实战式", self.stance, list(STANCES.values())),
            ("分析模型", self.analysis_model, list(MODEL_CHOICES)),
        ):
            row = ttk.Frame(frame)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=label, width=12).pack(side="left")
            widget = (
                ttk.Combobox(row, textvariable=variable, values=values, state="readonly")
                if values
                else ttk.Entry(row, textvariable=variable)
            )
            widget.pack(side="left", fill="x", expand=True)
            self.fields.append((widget, "readonly" if values else "normal"))
        self.checks_button = ttk.Button(
            frame, text=checks_button_text(), command=self.open_checks_dialog
        )
        self.checks_button.pack(fill="x", pady=(4, 0))
        row = ttk.Frame(frame)
        row.pack(fill="x", pady=5)
        self.history_button = ttk.Button(row, text="个人历史", command=self.open_history)
        self.history_button.pack(side="left")
        self.import_button = ttk.Button(row, text="导入旧视频", command=self.import_video)
        self.import_button.pack(side="left", padx=4)
        self.export_button = ttk.Button(
            row,
            text="导出图文报告",
            command=self.export,
            state="disabled",
        )
        self.export_button.pack(side="left")
        self.cancel_button = ttk.Button(
            frame, text="取消分析", command=self.cancel, state="disabled"
        )
        self.cancel_button.pack(fill="x")
        ttk.Label(
            frame,
            text="按学号保存14天；规则检出问题可在历史中由教师复核。",
            wraplength=310,
        ).pack(anchor="w", pady=4)

    # ------------------------------------------------------------------ 状态
    @property
    def busy(self) -> bool:
        return self.analysis.busy

    @property
    def current(self) -> dict | None:
        return self.analysis.current

    @property
    def exporting(self) -> bool:
        return self.exporter.exporting

    def next_history_owner(self) -> str:
        self._history_seq += 1
        return f"practice-history-{self._history_seq}"

    def wait_export_idle(self, timeout: float = 5.0) -> bool:
        return self.exporter.wait_idle(timeout)

    def wait_background_idle(self, timeout: float = 1.5) -> bool:
        return self.io_tasks.wait_idle(timeout)

    def _sync_export_button(self) -> None:
        if not self.is_open():
            return
        enabled = bool(self.current) and not self.busy and not self.exporting
        self.export_button.configure(state="normal" if enabled else "disabled")
        if self.history_window is not None and self.history_window.exists():
            self.history_window.sync_action_states()

    def history(self) -> HistoryStore:
        return self.analysis.history()

    def identity(self) -> dict:
        action = next((k for k, v in ACTIONS.items() if v == self.action.get()), "")
        stance = next((k for k, v in STANCES.items() if v == self.stance.get()), "")
        return validate_identity(self.student_id.get(), self.student_name.get(), action, stance)

    def identity_changed(self, *_args: object) -> None:
        had_current = self.analysis.current is not None
        self.analysis.invalidate()
        self._close_import_dialog()
        self._close_history()
        self.exporter.invalidate()
        self._sync_export_button()
        if had_current:
            self.show_result("")
        if self.on_identity_changed:
            try:
                self.on_identity_changed()
            except Exception:
                _logger.warning("学员身份变更回调执行失败", exc_info=True)

    def _import_context_changed(self, *_args: object) -> None:
        """姓名、动作或实战式变化时关闭旧导入窗并作废其中已选视频，防止错绑归属。"""
        self._close_import_dialog()

    def publish_record(self, record: dict, *, include_status: bool = True) -> None:
        if not self.is_open():
            return
        self.analysis.publish(record, include_status=include_status)
        self._sync_export_button()

    def review_record(
        self, record_id: str, check_id: str, decision: str, teacher: str, reason: str
    ) -> dict:
        return self.analysis.review(record_id, check_id, decision, teacher, reason)

    def _handle_record_updated(self, record: dict) -> None:
        if not self.is_open():
            return
        if self.history_window is not None and self.history_window.exists():
            self.history_window.apply_record(record)
        if self.on_record_updated is not None:
            self.on_record_updated(record)

    def set_current(self, record: dict | None) -> None:
        self.analysis.current = record
        self._sync_export_button()

    def set_recording(self, recording: bool) -> None:
        locked = recording or self.busy
        for widget, normal in self.fields:
            widget.configure(state="disabled" if locked else normal)
        self.checks_button.configure(state="disabled" if locked else "normal")
        if locked:
            self._close_checks_dialog()
            self._close_import_dialog()
        self.import_button.configure(state="disabled" if locked else "normal")
        self.history_button.configure(state="disabled" if locked else "normal")
        self._sync_export_button()

    # ------------------------------------------------------------------ 分析
    def analyze_recording(
        self,
        identity: dict,
        front: Path | None,
        side: Path | None,
        *,
        record_id: str | None = None,
        on_saved: Callable[[dict], None] | None = None,
        token: Any = None,
        defer_publish: bool = False,
    ) -> bool:
        """发起后台分析；配置错误或当前不可分析时返回 False，调用方据此恢复可重试状态。"""
        analyzer = self._analyzer(
            action=identity.get("action"),
            stance=identity.get("stance", DEFAULT_STANCE),
        )
        if analyzer is None or not self._ready():
            return False
        return self._begin(
            self.analysis.analyze(
                identity,
                front,
                side,
                analyzer=analyzer,
                record_id=record_id,
                on_saved=on_saved,
                token=token,
                expected_student_id=identity.get("studentId"),
                defer_publish=defer_publish,
            )
        )

    def reanalyze(self, record_id: str) -> None:
        if not self.is_open():
            return
        parent = (
            self.history_window.window
            if self.history_window is not None and self.history_window.exists()
            else self.root
        )
        try:
            record = self.history().get(record_id)
            validate_action_checks(record["action"], record["stance"])
        except (OSError, ValueError) as exc:
            if self.is_open():
                messagebox.showerror("补充分析", str(exc), parent=parent)
            return
        analyzer = self._analyzer(
            action=record["action"],
            stance=record["stance"],
        )
        if analyzer is not None and self._ready():
            self._begin(
                self.analysis.analyze(
                    {},
                    None,
                    None,
                    analyzer=analyzer,
                    record_id=record_id,
                    expected_student_id=record.get("studentId"),
                )
            )

    def _analyzer(
        self, *, action: str | None = None, stance: str = DEFAULT_STANCE
    ) -> Callable[..., Any] | None:
        """Tk 变量在主线程读取一次；配置损坏或动作全关时展示原因并返回 None。"""
        try:
            return self.analysis.analyzer(self.analysis_model.get(), action=action, stance=stance)
        except (ValueError, OSError) as exc:
            self.set_status(str(exc))
            self.show_result(str(exc))
            return None

    def _ready(self) -> bool:
        if not self.is_open():
            return False
        if self.busy or not self.can_analyze():
            messagebox.showinfo(
                "动作问题说明", "请先结束录制并等待当前任务完成。", parent=self.root
            )
            return False
        return True

    def _begin(self, started: bool) -> bool:
        if started:
            self.exporter.invalidate()
            self.set_recording(False)
            self.cancel_button.configure(state="normal")
        return started

    def _on_finished(self, applied: bool) -> None:
        self.cancel_button.configure(state="disabled")
        self.set_recording(False)
        if self.history_window is not None and self.history_window.exists():
            if applied:
                self.history_window.refresh()
            else:
                self.history_window.recover_after_analysis()

    def cancel(self) -> None:
        self.analysis.cancel()
        self.cancel_button.configure(state="disabled")
        if self.on_cancelled:
            try:
                self.on_cancelled()
            except Exception:
                _logger.warning("练习分析取消回调执行失败", exc_info=True)

    def _close_checks_dialog(self) -> None:
        if self.checks_dialog is not None and self.checks_dialog.is_open():
            self.checks_dialog.close()
        self.checks_dialog = None

    def _close_import_dialog(self) -> None:
        self._import_generation += 1
        dialog = self.import_dialog
        self.import_dialog = None
        self._import_identity = None
        if dialog is not None and dialog.is_open():
            dialog.close()

    def close_dialogs(self) -> None:
        """关闭已打开的检查项设置弹窗、导入弹窗与个人历史窗口。"""
        self.exporter.invalidate()
        self._close_checks_dialog()
        self._close_import_dialog()
        self._close_history()

    def is_open(self) -> bool:
        return not self._closing and window_exists(self.root)

    def close(self) -> None:
        self._closing = True
        self.analysis.close()
        self.exporter.close()
        self.close_dialogs()
        self.io_tasks.cancel(reason="app_close")

    # ------------------------------------------------------------------ 检查项设置、导入、导出与历史
    def _current_stance(self) -> str:
        return next((k for k, v in STANCES.items() if v == self.stance.get()), DEFAULT_STANCE)

    def refresh_checks_button(self) -> None:
        self.checks_button.configure(text=checks_button_text())

    def open_checks_dialog(self) -> None:
        if not self.is_open() or self.busy or str(self.checks_button.cget("state")) == "disabled":
            return
        if self.checks_dialog is not None and self.checks_dialog.is_open():
            self.checks_dialog.focus()
            return
        self.checks_dialog = PracticeChecksDialog(
            self.root,
            stance=self._current_stance(),
            on_saved=self.refresh_checks_button,
        )

    def import_video(self) -> None:
        if not self.is_open():
            return
        try:
            identity = self.identity()
            validate_action_checks(identity["action"], identity["stance"])
        except ValueError as exc:
            messagebox.showerror("导入旧视频", str(exc), parent=self.root)
            return
        if self.import_dialog is not None and self.import_dialog.is_open():
            if self._import_identity == identity:
                self.import_dialog.focus()
                return
            self._close_import_dialog()
        self._import_generation += 1
        generation = self._import_generation
        expected_identity = dict(identity)
        self._import_identity = expected_identity
        dialog: PracticeVideoImportDialog | None = None

        def _on_close() -> None:
            if dialog is not None and self.import_dialog is dialog:
                self.import_dialog = None
                self._import_identity = None

        dialog = PracticeVideoImportDialog(
            self.root,
            on_confirm=lambda front, side: self._on_import_confirmed(
                expected_identity, generation, front, side
            ),
            on_close=_on_close,
        )
        self.import_dialog = dialog

    def _on_import_confirmed(
        self,
        expected_identity: dict[str, str],
        generation: int,
        front: Path | None,
        side: Path | None,
    ) -> None:
        if not self.is_open() or (front is None and side is None):
            return
        if generation != self._import_generation:
            messagebox.showwarning(
                "导入旧视频",
                "当前学员身份、动作或实战式已变化，已取消本次导入。请重新打开「导入旧视频」确认归属后再选择视频。",
                parent=self.root,
            )
            return
        try:
            current_identity = self.identity()
        except ValueError:
            messagebox.showwarning(
                "导入旧视频",
                "当前学员身份、动作或实战式已变化，已取消本次导入。请重新打开「导入旧视频」确认归属后再选择视频。",
                parent=self.root,
            )
            return
        if current_identity != expected_identity:
            messagebox.showwarning(
                "导入旧视频",
                "当前学员身份、动作或实战式已变化，已取消本次导入。请重新打开「导入旧视频」确认归属后再选择视频。",
                parent=self.root,
            )
            return
        try:
            validate_action_checks(current_identity["action"], current_identity["stance"])
        except ValueError as exc:
            messagebox.showerror("导入旧视频", str(exc), parent=self.root)
            return
        self.analyze_recording(current_identity, front, side)

    def _on_export_succeeded(self, result: ExportResult) -> None:
        if not self.is_open():
            return
        self.set_status(f"报告已成功导出至：{result.path.name}")
        messagebox.showinfo(
            "导出成功",
            f"报告已导出至：\n{result.path}\n\n"
            "双击文件即可用浏览器查看；可通过浏览器打印或另存为 PDF。",
            parent=self.root,
        )

    def _on_export_failed(self, failure: ExportFailure) -> None:
        if not self.is_open():
            return
        self.set_status(f"报告导出失败：{failure.error}")
        messagebox.showerror("导出失败", str(failure.error), parent=self.root)

    def export(self, record: dict | None = None) -> None:
        """工具栏、历史窗口与结果页共用 HTML 后台导出及历史库的安全写入。"""
        if not self.is_open() or self.busy or self.exporting:
            return
        current = record if record is not None else self.current
        if not current:
            return
        expected_epoch = self.exporter.capture_epoch()
        action = current.get("action", "action")
        action_name = ACTIONS.get(action, action)
        destination = filedialog.asksaveasfilename(
            parent=self.root,
            title="导出练习图文报告",
            defaultextension=".html",
            initialfile=f"{current['studentId']}_{action_name}_练习分析报告",
            filetypes=[("HTML 图文报告", "*.html")],
        )
        if not self.is_open() or not destination:
            return
        self.exporter.start_export(current, Path(destination), expected_epoch=expected_epoch)

    def open_history(self) -> None:
        if not self.is_open():
            return
        try:
            self.identity()
        except ValueError as exc:
            if self.is_open():
                messagebox.showerror("个人历史", str(exc), parent=self.root)
            return
        if self.history_window is not None and self.history_window.exists():
            self.history_window.lift()
            self.history_window.refresh()
            return
        self.history_window = HistoryWindow(self.root, self)

    def _close_history(self) -> None:
        if self.history_window is not None and self.history_window.exists():
            self.history_window.destroy()
        self.history_window = None
