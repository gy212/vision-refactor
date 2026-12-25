# -*- coding: utf-8 -*-
"""设置窗口的双标签页布局：MediaPipe「模型管理」页签与动作规则「规则参数」微调页签。

模型状态与下载任务在 ``SettingsController``；48 项规则阈值草稿、校验与差量落盘在
``RuleThresholdsController`` / ``RuleThresholdsTab``。
"""

from __future__ import annotations

from collections.abc import Callable
from tkinter import StringVar, Tk, Toplevel, messagebox, ttk
from typing import Any

from core.foundation import models_dir
from core.pose import MEDIAPIPE_MODELS, ModelSpec, is_installed

from apps.tk.controllers.rule_thresholds import RuleThresholdsController
from apps.tk.controllers.settings import (
    SettingsController,
    active_model_keys,
    current_summary,
    model_state,
)
from apps.tk.views.rule_thresholds_tab import RuleThresholdsTab
from apps.tk.views.widgets import focus_window, guarded_post, window_exists


class SettingsDialog:
    """应用设置弹窗：承载「模型管理」与「规则参数」两个标签页并处理关闭前保存确认。"""

    def __init__(
        self,
        parent: Tk,
        post: Callable[[Callable[[], Any]], Any],
        *,
        current_pose: str = "full",
        hands_enabled: bool = False,
        rule_controller: RuleThresholdsController | None = None,
    ) -> None:
        resolved_rule_ctrl = (
            RuleThresholdsController() if rule_controller is None else rule_controller
        )
        self._win = Toplevel(parent)
        self._win.title("设置")
        self._win.geometry("780x660")
        self._win.minsize(680, 560)

        # 主界面当前选择：用于在模型列表中标注「当前使用」并在顶部汇总展示。
        self._current_pose = (current_pose or "full").strip().lower()
        self._hands_enabled = bool(hands_enabled)
        self._active_keys = active_model_keys(self._current_pose, self._hands_enabled)

        self.status_var = StringVar(value="就绪")
        self.progress_text_var = StringVar(value="")
        self.current_model_var = StringVar(value="")
        self._indeterminate = False
        # 每个模型一行的控件引用：key -> dict(spec, state_var, btn)
        self._rows: dict[str, dict] = {}

        # 后台线程只经 UiDispatcher 回到 Tk 线程；窗口已关时丢弃
        self.controller = SettingsController(self, guarded_post(self._win, post))
        outer = ttk.Frame(self._win, padding=12)
        outer.pack(fill="both", expand=True)

        self.notebook = ttk.Notebook(outer)
        self.notebook.pack(fill="both", expand=True)

        self.models_tab = ttk.Frame(self.notebook, padding=10)
        self._build_models(self.models_tab)
        self._build_status(self.models_tab)
        self.notebook.add(self.models_tab, text="模型管理")

        self.rule_thresholds_tab = RuleThresholdsTab(
            self.notebook,
            dialog_parent=self._win,
            controller=resolved_rule_ctrl,
        )
        self.notebook.add(self.rule_thresholds_tab.frame, text="规则参数")

        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(8, 0))
        self.close_btn = ttk.Button(footer, text="关闭", width=10, command=self.request_close)
        self.close_btn.pack(side="right")

        self.refresh_states()
        self._win.protocol("WM_DELETE_WINDOW", self._on_close)

    def is_open(self) -> bool:
        return window_exists(self._win)

    def focus(self) -> None:
        focus_window(self._win)

    def select_rules_tab(self) -> None:
        """将当前展示的页签切换为「规则参数」。"""
        if self.is_open():
            self.notebook.select(self.rule_thresholds_tab.frame)

    def _build_models(self, outer: ttk.Frame) -> None:
        current_frame = ttk.Labelframe(outer, text="当前模型", padding=10)
        current_frame.pack(fill="x")
        ttk.Label(current_frame, textvariable=self.current_model_var, wraplength=680).pack(
            anchor="w"
        )

        mp_frame = ttk.Labelframe(outer, text="MediaPipe 模型", padding=10)
        mp_frame.pack(fill="x", pady=(12, 0))
        ttk.Label(mp_frame, text="模型目录：" + str(models_dir()), wraplength=680).pack(
            anchor="w", pady=(0, 8)
        )
        for spec in MEDIAPIPE_MODELS:
            row = ttk.Frame(mp_frame)
            row.pack(fill="x", pady=(4, 0))
            ttk.Label(row, text=spec.label, width=34, anchor="w").grid(row=0, column=0, sticky="w")
            state_var = StringVar(value="检查中…")
            ttk.Label(row, textvariable=state_var, width=14, anchor="w").grid(
                row=0, column=1, sticky="w", padx=(8, 0)
            )
            btn = ttk.Button(
                row, text="下载", width=8, command=lambda s=spec: self.controller.download([s])
            )
            btn.grid(row=0, column=2, sticky="e", padx=(8, 0))
            row.columnconfigure(0, weight=1)
            self._rows[spec.key] = {"spec": spec, "state_var": state_var, "btn": btn}

        bulk_row = ttk.Frame(mp_frame)
        bulk_row.pack(fill="x", pady=(12, 0))
        self.download_all_btn = ttk.Button(
            bulk_row, text="下载全部缺失模型", command=self.download_missing
        )
        self.download_all_btn.pack(side="left")
        self.refresh_btn = ttk.Button(bulk_row, text="刷新状态", command=self.refresh_states)
        self.refresh_btn.pack(side="left", padx=(8, 0))
        self.cancel_btn = ttk.Button(
            bulk_row, text="取消下载", command=self.cancel_download, state="disabled"
        )
        self.cancel_btn.pack(side="left", padx=(8, 0))

    def _build_status(self, outer: ttk.Frame) -> None:
        status_frame = ttk.Labelframe(outer, text="状态", padding=10)
        status_frame.pack(fill="both", expand=True, pady=(12, 0))
        ttk.Label(status_frame, textvariable=self.status_var, wraplength=680).pack(anchor="w")
        self.progress_bar = ttk.Progressbar(
            status_frame, orient="horizontal", mode="determinate", maximum=100.0
        )
        self.progress_bar.pack(fill="x", pady=(8, 0))
        ttk.Label(status_frame, textvariable=self.progress_text_var, wraplength=680).pack(
            anchor="w", pady=(4, 0)
        )
        ttk.Label(
            status_frame,
            text="说明：模型从 Google 官方源下载。若长时间无进度或失败，通常是网络无法访问"
            " storage.googleapis.com，请自行配置代理后重试。",
            wraplength=680,
            foreground="#666",
        ).pack(anchor="w", pady=(10, 0))

    def download_missing(self) -> None:
        if not self.is_open():
            return
        missing: list[ModelSpec] = [
            info["spec"] for info in self._rows.values() if not is_installed(info["spec"])
        ]
        if not missing:
            messagebox.showinfo("模型管理", "所有模型均已安装。", parent=self._win)
            return
        self.controller.download(missing)

    def cancel_download(self) -> None:
        if self.controller.cancel_download() and self.is_open():
            self.cancel_btn.configure(state="disabled")

    def _stop_indeterminate(self) -> None:
        if self._indeterminate:
            if self.is_open():
                self.progress_bar.stop()
                self.progress_bar.configure(mode="determinate", maximum=100.0)
            self._indeterminate = False

    def close(self) -> None:
        """无弹窗直接停止下载并销毁设置窗口（供主窗退出收尾调用）。"""
        self._stop_indeterminate()
        self.controller.close()
        if self.is_open():
            self._win.destroy()

    def request_close(self) -> bool:
        """关闭前检查活动下载与规则参数未保存更改，返回是否已完成关闭。"""
        if not self.is_open():
            self.close()
            return True
        if self.controller.busy:
            confirm = messagebox.askyesno(
                "下载进行中",
                "模型正在下载中，关闭窗口将中断当前下载。是否确认关闭？",
                parent=self._win,
            )
            if not self.is_open():
                self.close()
                return True
            if not confirm:
                return False
        if self.rule_thresholds_tab.is_dirty():
            choice = messagebox.askyesnocancel(
                "未保存的更改",
                "规则参数有未保存的修改，是否先保存再关闭？",
                parent=self._win,
            )
            if not self.is_open():
                self.close()
                return True
            if choice is None:
                return False
            if choice:
                if not self.rule_thresholds_tab.save():
                    if self.is_open():
                        self.select_rules_tab()
                    return False
            else:
                self.rule_thresholds_tab.discard_changes()
        self.close()
        return True

    def _on_close(self) -> None:
        self.request_close()

    # ------------------------------------------------------------------ SettingsView
    def refresh_states(self) -> None:
        """刷新每个模型的「已安装 / 未安装」状态显示，并标注当前使用的模型。"""
        for key, info in self._rows.items():
            state, button = model_state(info["spec"], key in self._active_keys)
            info["state_var"].set(state)
            info["btn"].configure(text=button)
        specs = [info["spec"] for info in self._rows.values()]
        self.current_model_var.set(
            current_summary(self._current_pose, self._hands_enabled, self._active_keys, specs)
        )

    def set_buttons_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for info in self._rows.values():
            info["btn"].configure(state=state)
        self.download_all_btn.configure(state=state)
        self.refresh_btn.configure(state=state)
        self.cancel_btn.configure(state="disabled" if enabled else "normal")
        if enabled:
            self._stop_indeterminate()

    def set_status(self, text: str) -> None:
        self.status_var.set(text)

    def set_progress(self, downloaded: int, total: int | None) -> None:
        if total is not None and total > 0:
            self._stop_indeterminate()
            self.progress_bar.configure(mode="determinate", maximum=100.0)
            pct = (downloaded / total) * 100.0
            self.progress_bar["value"] = pct
            self.progress_text_var.set(
                f"{downloaded / 1024 / 1024:.1f} / {total / 1024 / 1024:.1f} MB（{pct:.0f}%）"
            )
        else:
            if not self._indeterminate:
                self.progress_bar.configure(mode="indeterminate", maximum=100.0)
                self.progress_bar.start(10)
                self._indeterminate = True
            self.progress_text_var.set(f"{downloaded / 1024 / 1024:.1f} MB…")

    def show_download_errors(self, detail: str) -> None:
        if not self.is_open():
            return
        messagebox.showerror(
            "下载失败",
            "以下模型下载失败（多为网络无法访问 Google 源，请配置代理后重试）：\n\n" + detail,
            parent=self._win,
        )
