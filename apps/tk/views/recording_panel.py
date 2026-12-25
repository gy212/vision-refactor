# -*- coding: utf-8 -*-
"""录制控件组：开始/暂停/继续与结束录制、"仅录制 ↔ 自动比对"滑块、正/侧模板池、骨架开关与保存目录。

录制按钮是三态，结束写盘期间另显示"正在结束…"（``RECORD_BTN_TEXT``）；会话未运行时整组禁用。命令在控制器建好后经 ``connect`` 接上。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from tkinter import BooleanVar, DoubleVar, Listbox, StringVar, filedialog, ttk
from typing import Any

from apps.tk.controllers.recording_status import auto_compare_hint
from apps.tk.views.template_pool_list import TemplatePoolList
from apps.tk.views.widgets import CollapsibleSection, window_exists

RECORD_BTN_TEXT = {
    "idle": "开始录制",
    "recording": "暂停录制",
    "paused": "继续录制",
    "stopping": "正在结束…",
}
RECORD_SUMMARY_STATE = {
    "idle": "待机",
    "recording": "录制中",
    "paused": "已暂停",
    "stopping": "正在结束…",
}
TEMPLATE_VIEWS = (("front", "正面模板池"), ("side", "侧面模板池"))


class RecordingPanel:
    def __init__(
        self,
        parent: Any,
        *,
        root: Any,
        record_dir: Path | None = None,
        front: Iterable[Path],
        side: Iterable[Path],
        expanded: bool = False,
        on_toggle: Callable[[bool], None] | None = None,
    ) -> None:
        self.root = root
        # 双摄默认「录制+检测一条龙」；骨架默认关（预览与录制都不叠骨架、不跑姿态推理）。
        self.auto_compare_var = BooleanVar(root, value=True)
        self.auto_compare_scale_var = DoubleVar(root, value=1.0)
        self.auto_compare_hint_var = StringVar(root, value=auto_compare_hint(True))
        self.record_skeleton_var = BooleanVar(root, value=False)
        self.record_dir_var = StringVar(root, value="" if record_dir is None else str(record_dir))
        self.template_status_var = StringVar(root, value="")
        self._record_state = "idle"
        self._manual_locked = False
        self.pools: dict[str, Listbox] = {}
        self.pool_lists: dict[str, TemplatePoolList] = {}

        self.frame = ttk.Frame(parent)
        self.frame.pack(fill="x", pady=(0, 8))
        self.section = CollapsibleSection(
            self.frame,
            self._summary_title(0, 0),
            expanded=expanded,
            on_toggle=on_toggle,
        )
        self.section.pack_header(fill="x")
        group = ttk.Labelframe(self.section.content, text="录制与模板池", padding=8)
        group.pack(fill="x")
        self.record_btn = ttk.Button(group, text=RECORD_BTN_TEXT["idle"], state="disabled")
        self.record_btn.pack(fill="x")
        self.record_stop_btn = ttk.Button(group, text="结束录制", state="disabled")
        self.record_stop_btn.pack(fill="x", pady=(6, 0))
        self._build_auto_compare(group)
        self._build_pools(group, {"front": list(front), "side": list(side)})
        self.record_skeleton_check = ttk.Checkbutton(
            group,
            text="开启骨架（预览与录制；双摄开启后不自动比对）",
            variable=self.record_skeleton_var,
        )
        self.record_skeleton_check.pack(anchor="w", pady=(4, 0))
        ttk.Label(group, text="保存目录：").pack(anchor="w", pady=(8, 0))
        row = ttk.Frame(group)
        row.pack(fill="x", pady=(2, 0))
        self.record_dir_entry = ttk.Entry(row, textvariable=self.record_dir_var)
        self.record_dir_entry.pack(side="left", fill="x", expand=True)
        self.record_dir_btn = ttk.Button(row, text="选择…")
        self.record_dir_btn.pack(side="left", padx=(8, 0))
        self._refresh_summary_title()

    def _build_auto_compare(self, group: Any) -> None:
        row = ttk.Frame(group)
        row.pack(fill="x", pady=(8, 0))
        ttk.Label(row, text="仅录制").pack(side="left")
        self.auto_compare_scale = ttk.Scale(
            row,
            from_=0,
            to=1,
            orient="horizontal",
            length=96,
            variable=self.auto_compare_scale_var,
        )
        self.auto_compare_scale.pack(side="left", padx=(6, 6), fill="x", expand=True)
        ttk.Label(row, text="自动比对").pack(side="left")
        ttk.Label(group, textvariable=self.auto_compare_hint_var).pack(anchor="w", pady=(2, 0))

    def _build_pools(self, group: Any, seeds: dict[str, list[Path]]) -> None:
        """正/侧两个模板池（正对正、侧对侧，每边可多个动作模板；动作名 = 文件 stem）。"""
        self._pool_buttons: list[tuple[str, Any, Any]] = []
        self.pool_buttons: dict[str, tuple[Any, Any]] = {}
        for view, label in TEMPLATE_VIEWS:
            frame = ttk.Frame(group)
            frame.pack(fill="x", pady=(6, 0))
            head = ttk.Frame(frame)
            head.pack(fill="x")
            ttk.Label(head, text=label).pack(side="left")
            add = ttk.Button(head, text="添加…", width=6)
            add.pack(side="right")
            remove = ttk.Button(head, text="移除选中", width=8)
            remove.pack(side="right", padx=(0, 4))
            self._pool_buttons.append((view, add, remove))
            self.pool_buttons[view] = (add, remove)
            pool_list = TemplatePoolList(
                frame,
                height=4,
                empty_text=f"暂无{label.removesuffix('池')}，点击「添加…」选择 .npz",
                on_change=self._refresh_summary_title,
            )
            pool_list.frame.pack(fill="x", pady=(2, 0))
            pool_list.set_paths(seeds[view])
            self.pool_lists[view] = pool_list
            self.pools[view] = pool_list.listbox
        ttk.Label(
            group,
            textvariable=self.template_status_var,
            wraplength=320,
            foreground="#555",
        ).pack(anchor="w", pady=(2, 0))
        self.build_templates_btn = ttk.Button(group, text="制作模板…")
        self.build_templates_btn.pack(fill="x", pady=(6, 0))

    def connect(
        self,
        *,
        toggle: Callable[[], None],
        stop: Callable[[], None],
        add_templates: Callable[[str], None],
        remove_templates: Callable[[str], None],
        auto_scale: Callable[[str], None],
        auto_changed: Callable[[], None],
        choose_dir: Callable[[], None],
        commit_dir: Callable[[], Any] | None = None,
        build_templates: Callable[[], None] | None = None,
    ) -> None:
        self.record_btn.configure(command=toggle)
        self.record_stop_btn.configure(command=stop)
        self.auto_compare_scale.configure(command=auto_scale)
        self.auto_compare_var.trace_add("write", lambda *_args: auto_changed())
        self.record_dir_btn.configure(command=choose_dir)
        if commit_dir is not None:
            for seq in ("<Return>", "<FocusOut>"):
                self.record_dir_entry.bind(seq, lambda _event: commit_dir())
        if build_templates is not None:
            self.build_templates_btn.configure(command=build_templates)
        for view, add, remove in self._pool_buttons:
            add.configure(command=lambda v=view: add_templates(v))
            remove.configure(command=lambda v=view: remove_templates(v))

    # ------------------------------------------------------------------ 模板池
    def _summary_title(self, front_count: int, side_count: int) -> str:
        state_text = "已锁定" if self._manual_locked else RECORD_SUMMARY_STATE[self._record_state]
        return f"录制与模板（{state_text} · 正{front_count}/侧{side_count}）"

    def _refresh_summary_title(self) -> None:
        front_n = len(self.pool_lists["front"].paths()) if "front" in self.pool_lists else 0
        side_n = len(self.pool_lists["side"].paths()) if "side" in self.pool_lists else 0
        self.section.set_title(self._summary_title(front_n, side_n))

    def pool_paths(self, view: str) -> list[Path]:
        return self.pool_lists[view].paths()

    def add_pool_path(self, view: str, path: Path) -> None:
        self.pool_lists[view].add_path(path)

    def remove_selected(self, view: str) -> None:
        self.pool_lists[view].remove_selected()

    def is_open(self) -> bool:
        return window_exists(self.root)

    def ask_templates(self, view: str) -> tuple[str, ...]:
        if not self.is_open():
            return ()
        paths = filedialog.askopenfilenames(
            title="添加正面模板" if view == "front" else "添加侧面模板",
            filetypes=[("模板文件", "*.npz"), ("所有文件", "*.*")],
            parent=self.root,
        )
        if not self.is_open():
            return ()
        return tuple(paths) if paths else ()

    def ask_record_dir(self, initial: str) -> str:
        if not self.is_open():
            return ""
        chosen = filedialog.askdirectory(
            title="选择录制视频保存目录",
            initialdir=initial,
            parent=self.root,
        )
        if not self.is_open():
            return ""
        return chosen or ""

    # ------------------------------------------------------------------ 状态联动
    def set_record_text(self, state: str) -> None:
        self._record_state = state
        self.record_btn.configure(text=RECORD_BTN_TEXT[state])
        self._refresh_summary_title()

    def _pool_action_widgets(self) -> list[Any]:
        return [btn for _view, add, remove in self._pool_buttons for btn in (add, remove)]

    def set_controls_state(self, state: str) -> None:
        """关窗时禁用录制相关的全部控件。"""
        for widget in (
            self.record_btn,
            self.record_stop_btn,
            self.auto_compare_scale,
            self.record_skeleton_check,
            self.record_dir_entry,
            self.record_dir_btn,
            *self._pool_action_widgets(),
            self.build_templates_btn,
        ):
            widget.configure(state=state)

    def set_manual_locked(
        self, locked: bool, *, session_active: bool, recording_ready: bool
    ) -> None:
        """考试锁定/解锁手动录制、模板池增删、制模及保存目录控件；锁定时全部禁用并关骨架，解锁时按会话状态恢复。"""
        self._manual_locked = bool(locked)
        pool_and_dir_widgets = (
            self.record_dir_entry,
            self.record_dir_btn,
            *self._pool_action_widgets(),
            self.build_templates_btn,
        )
        if locked:
            for widget in (
                self.record_btn,
                self.record_stop_btn,
                self.record_skeleton_check,
                self.auto_compare_scale,
                *pool_and_dir_widgets,
            ):
                widget.configure(state="disabled")
            self.record_skeleton_var.set(False)
            self._refresh_summary_title()
            return
        if not session_active:
            self.record_skeleton_check.configure(state="normal")
        self.auto_compare_scale.configure(state="normal")
        for widget in pool_and_dir_widgets:
            widget.configure(state="normal")
        if recording_ready or session_active:
            self.record_btn.configure(state="normal")
        self._refresh_summary_title()
