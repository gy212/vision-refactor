# -*- coding: utf-8 -*-
"""考试工作台的宿主（``ExamHost``）：向考试控制器提供会话、录制、预览与模式能力，并负责内嵌工作台的切入与退出。"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.foundation import DEFAULT_EXPORT_TARGET_GUARD, ExportTargetGuard, TaskGroup
from core.live import LiveControls
from core.media import PRIMARY
from core.workflows import (
    EXAM,
    IDLE_PHASES,
    ModeManager,
    ScorebookRegistry,
    WorkflowHost,
    WorkflowPorts,
)

from apps.tk.controllers.exam_workspace_ctrl import ExamWorkspaceController
from apps.tk.controllers.flags import LiveFlags
from apps.tk.controllers.session_config import OccupancyPort, update_preview_roi_overlay

_logger = logging.getLogger(__name__)


class ExamHostAdapter:
    def __init__(
        self,
        root: Any,
        *,
        workflows: WorkflowHost,
        scorebooks: ScorebookRegistry,
        modes: ModeManager,
        controls: LiveControls,
        flags: LiveFlags,
        post: Callable[..., Any],
        session_active: Callable[[], bool],
        export_targets: ExportTargetGuard | None = None,
    ) -> None:
        self.root = root
        self.workflows = workflows
        self.exam_scorebooks = scorebooks
        self.modes = modes
        self.controls = controls
        self.flags = flags
        self._post = post
        self._session_active = session_active
        self.recording: Any = None
        self.session: Any = None
        self.cameras: Any = None
        self.window: Any = None
        self.exam_panel: Any = None  # 打开中的 ExamController
        self.io_tasks = TaskGroup("exam-io")
        self.export_targets = (
            export_targets if export_targets is not None else DEFAULT_EXPORT_TARGET_GUARD
        )

    def attach(
        self,
        window: Any,
        session: Any,
        cameras: Any,
        recording: Any,
    ) -> None:
        """组合根完成各控制器构建后绑定主窗、会话、摄像头与录制控制器。"""
        self.window = window
        self.session = session
        self.cameras = cameras
        self.recording = recording

    def _info(self, title: str, text: str) -> None:
        if getattr(self.flags, "closing", False):
            return
        if self.window is not None and hasattr(self.window, "exam_workspace"):
            self.window.exam_workspace.info(title, text)
            return
        from tkinter import messagebox

        messagebox.showinfo(title, text, parent=self.root)

    def open(self) -> None:
        if getattr(self.flags, "closing", False):
            return
        if self.modes.is_active("practice"):
            self._info("学生练习", "请先退出学生练习模式，再进入考试模式。")
            return
        if self.recording is not None and self.recording.state in {
            "recording",
            "paused",
            "stopping",
        }:
            self._info("考试模式", "当前正在录制片段，请先结束录制后再进入考试模式。")
            return
        if self.exam_panel is not None:
            if self.window is not None:
                self.window.show_exam(True)
            return
        if self.window is not None:
            ctrl = ExamWorkspaceController(self, self.window.exam_workspace)
            self.exam_panel = ctrl.exam
            self.window.show_exam(True)

    def exit(self) -> None:
        """退出内嵌考试工作台返回普通模式；存在活跃录制或进行中考试时拒绝误中断。"""
        if self.exam_panel is None:
            return
        if self.recording is not None and self.recording.state in {
            "recording",
            "paused",
            "stopping",
        }:
            self._info("考试模式", "录制进行中，请先结束录制后再退出考试模式。")
            return
        if self.exam_panel.awaiting_dual_start or self.exam_panel.session.phase not in IDLE_PHASES:
            self._info("考试模式", "考试仍在进行中，请先点击「中止考试」后再退出考试模式。")
            return
        if self.modes.is_active("exam") and self.is_session_active():
            self.stop_dual_session()
        self.exam_panel.close()
        if self.window is not None:
            self.window.show_exam(False)

    def prepare_for_app_close(self) -> None:
        """关窗第 1 步：中止考试并移交面板台账；没有面板但仍在考试模式时丢弃进行中的片段。"""
        try:
            if self.exam_panel is not None:
                try:
                    self.exam_panel.prepare_for_app_close()
                except Exception:
                    _logger.warning("主窗关闭前收尾考试面板失败", exc_info=True)
            elif self.modes.is_active("exam"):
                try:
                    self.recording.end(discard=True)
                except Exception:
                    _logger.warning("主窗关闭前放弃考试录制失败", exc_info=True)
        finally:
            self.io_tasks.cancel(reason="app_close")

    def wait_background_idle(self, timeout: float = 1.5) -> bool:
        """等待考试后台导出与历史扫描任务结束。"""
        return self.io_tasks.wait_idle(timeout)

    # ------------------------------------------------------------------ ExamHost
    def post(self, callback: Callable[[], Any]) -> bool:
        return self._post(callback)

    def exam_primary_rotation(self) -> int:
        return int(self.controls.rotation_of(PRIMARY))

    def exam_record_dir(self) -> Path:
        return self.recording.record_dir()

    def exam_closed(self, controller: Any) -> None:
        if self.exam_panel is controller:
            self.exam_panel = None

    def exam_ports(self, *, ui: Any, announcer: Any) -> WorkflowPorts:
        return WorkflowPorts(
            recorder=self.recording,
            occupancy=OccupancyPort(self.controls, "exam"),
            announcer=announcer,
            ui=ui,
        )

    def exam_preflight(
        self, *, exam_config: Any = None, auto_start_dual: bool = False
    ) -> list[str]:
        cameras_error = None
        if auto_start_dual:
            if self.is_session_active() and not self.flags.dual_active:
                cameras_error = "当前运行中的会话不是双摄会话，请先点击「停止」后再开考。"
            elif self.cameras is not None:
                cameras_error = self.cameras.dual_selection_problem(role_label="考试模式")
        return EXAM.requirements.preflight(
            self.recording.preflight_context(
                exam_config=exam_config,
                auto_start_dual=auto_start_dual,
                cameras_error=cameras_error,
            )
        )

    def set_exam_scoring_config(self, cfg: Any) -> None:
        if self.recording is not None and hasattr(self.recording, "set_exam_config"):
            self.recording.set_exam_config(cfg)

    def is_dual_ready(self) -> bool:
        return bool(self.flags.dual_active and self.flags.recording_ready)

    def is_session_active(self) -> bool:
        return bool(self._session_active())

    def start_dual_session(self) -> None:
        if self.session is not None:
            self.session.start()

    def stop_dual_session(self) -> None:
        if self.session is not None and self._session_active():
            self.session.stop()

    def set_exam_mode(self, active: bool) -> None:
        if active:
            self.modes.enter(EXAM)
            self.flags.auto_compare = True
            return
        self.modes.leave("exam")
        self.controls.arm_occupancy("exam", False)

    def lock_manual_record(self, locked: bool) -> None:
        self.recording.lock_manual(locked, session_active=self._session_active())

    def set_preview_roi(
        self,
        *,
        editable: bool,
        roi: Any = None,
        on_change: Any = None,
        show_readonly: bool = False,
    ) -> None:
        if self.window is not None:
            update_preview_roi_overlay(
                self.window,
                editable=editable,
                roi=roi,
                on_change=on_change,
                show_readonly=show_readonly,
            )

    def show_detail_page(self, model: Any, **kwargs: Any) -> None:
        if self.window is not None:
            self.window.show_exam_result_page(model, **kwargs)

    def set_exam_export_enabled(self, enabled: bool) -> None:
        if self.window is not None and hasattr(self.window, "set_exam_export_enabled"):
            self.window.set_exam_export_enabled(enabled)

    def show_preview_page(self) -> None:
        if self.window is not None:
            self.window.result_panel.clear()
            self.window.show_preview_page()

    def on_shared_rules_saved(self) -> None:
        if self.window is not None:
            self.window.practice.controls.refresh_checks_button()
