# -*- coding: utf-8 -*-
"""历史考试场次选择弹窗：展示 ``list_exam_sessions`` 摘要（时间、计分模式、进度、状态、是否可续考），支持打开复核、断点续考与手动浏览目录。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tkinter import StringVar, Toplevel, filedialog, messagebox, ttk
from typing import Any

from core.foundation import CancelToken, TaskGroup, normalize_path_key
from core.workflows import list_exam_sessions, summarize_exam_session

from apps.tk.controllers.exam_async import (
    ExamHistoryLoader,
    InspectDirOutcome,
    inspect_exam_directory,
)
from apps.tk.controllers.exam_rules import phase_label, scoring_mode_label
from apps.tk.views.widgets import EmptyTableOverlay, focus_window, window_exists

_HISTORY_COLUMNS: tuple[tuple[str, str, int], ...] = (
    ("time", "时间", 145),
    ("mode", "计分模式", 125),
    ("progress", "已考/总人数", 85),
    ("status", "状态", 78),
    ("resume", "是否可续考", 82),
    ("dir", "场次目录", 210),
)


@dataclass(frozen=True)
class HistorySessionEntry:
    """历史考试场次在弹窗表格中的标准化摘要项。"""

    run_dir: Path
    run_id: str
    timestamp_text: str
    scoring_mode_label: str
    progress_text: str
    status_text: str
    can_resume: bool


def _pick_attr(item: Any, keys: Sequence[str], default: Any = None) -> Any:
    if isinstance(item, Mapping):
        for key in keys:
            if key in item and item[key] is not None:
                return item[key]
        return default
    for key in keys:
        if hasattr(item, key):
            val = getattr(item, key)
            if val is not None:
                return val
    return default


def coerce_history_entry(item: Any) -> HistorySessionEntry:
    """将 ``ExamSessionSummary`` 对象或字典统一适配为 ``HistorySessionEntry``。"""
    if isinstance(item, HistorySessionEntry):
        return item
    raw_dir = _pick_attr(item, ("run_dir", "session_dir", "directory", "path"), "")
    run_dir = Path(str(raw_dir)) if raw_dir else Path(".")
    run_id = str(_pick_attr(item, ("run_id",), "") or run_dir.name)
    ts = str(
        _pick_attr(
            item,
            ("timestamp_text", "updated_at", "created_at", "timestamp", "time_text"),
            "",
        )
        or run_id
    )
    mode_raw = str(_pick_attr(item, ("scoring_mode_label", "scoring_mode"), "") or "")
    mode_text = (
        mode_raw
        if mode_raw in ("纯规则扣分", "模板相似度 + 规则扣分", "纯模板相似度")
        else scoring_mode_label(mode_raw)
    )
    done = _pick_attr(item, ("completed_count", "scored_count", "done_count"), None)
    total = _pick_attr(item, ("total_count", "roster_count"), None)
    if done is not None and total is not None:
        progress = f"{int(done)}/{int(total)}"
    else:
        progress = str(_pick_attr(item, ("progress_text",), "—") or "—")
    phase_raw = str(_pick_attr(item, ("phase", "status"), "") or "")
    status_text = phase_label(phase_raw) if phase_raw else "—"
    can_resume = bool(_pick_attr(item, ("can_resume",), False))
    return HistorySessionEntry(
        run_dir=run_dir,
        run_id=run_id,
        timestamp_text=ts,
        scoring_mode_label=mode_text,
        progress_text=progress,
        status_text=status_text,
        can_resume=can_resume,
    )


def format_history_session_row(item: Any) -> tuple[str, str, str, str, str, str]:
    """将历史场次摘要格式化为 6 列弹窗表格元组。"""
    entry = coerce_history_entry(item)
    return (
        entry.timestamp_text,
        entry.scoring_mode_label,
        entry.progress_text,
        entry.status_text,
        "可续考" if entry.can_resume else "只读复核",
        str(entry.run_dir),
    )


def inspect_session_dir(
    directory: Path | str,
    *,
    summarizer: Callable[[Path | str], Any] = summarize_exam_session,
) -> HistorySessionEntry:
    """复用 L5 单源摘要函数读取历史场次目录并适配为弹窗条目。"""
    return coerce_history_entry(summarizer(Path(directory)))


def _resolve_list_fn(
    sessions: Sequence[Any] | Callable[[], Sequence[Any]] | None,
    list_sessions: Callable[[Path | None, CancelToken], Sequence[Any]] | None,
) -> Callable[[Path | None, CancelToken], Sequence[Any]]:
    if list_sessions is not None:
        return list_sessions
    if callable(sessions):
        return lambda _d, _tok: list(sessions())
    if sessions is not None:
        frozen = list(sessions)
        return lambda _d, _tok: list(frozen)
    return lambda d, tok: [] if d is None else list(list_exam_sessions(d, cancel_token=tok))


class ExamHistoryDialog:
    """历史考试场次选择弹窗：后台异步枚举/校验目录，支持打开复核与断点续考。"""

    def __init__(
        self,
        parent: Any,
        *,
        post: Callable[[Callable[[], Any]], Any] | None = None,
        tasks: TaskGroup | None = None,
        owner: str | None = None,
        sessions: Sequence[Any] | Callable[[], Sequence[Any]] | None = None,
        record_dir: Path | None = None,
        record_dir_provider: Callable[[], Path | None] | None = None,
        list_sessions: Callable[[Path | None, CancelToken], Sequence[Any]] | None = None,
        inspect_session: Callable[[Path, CancelToken], InspectDirOutcome] | None = None,
        on_open_review: Callable[[Path], Any] | None = None,
        on_resume: Callable[[Path], Any] | None = None,
        summarize_session: Callable[[Path | str], Any] | None = None,
    ) -> None:
        if post is None:
            raise ValueError("必须显式提供主线程 post 调度器")
        self._win = Toplevel(parent)
        self._win.title("打开历史考试场次")
        self._win.geometry("760x460")
        self._win.minsize(640, 360)
        self._record_dir = Path(record_dir) if record_dir is not None else None
        self._record_dir_provider = record_dir_provider
        self._on_open_review = on_open_review
        self._on_resume = on_resume
        self._entries: list[HistorySessionEntry] = []
        self._entry_by_iid: dict[str, HistorySessionEntry] = {}

        list_fn = _resolve_list_fn(sessions, list_sessions)
        inspect_fn = inspect_session or (
            lambda d, tok: inspect_exam_directory(d, summarizer=summarize_session, cancel_token=tok)
        )
        self._loader = ExamHistoryLoader(
            post=post,
            tasks=tasks if tasks is not None else TaskGroup("exam-history-io"),
            owner=owner or f"exam-history-{id(self)}",
            list_sessions=list_fn,
            inspect_session=inspect_fn,
            on_list_loaded=self._apply_list_loaded,
            on_list_error=self._apply_list_error,
            on_inspect_loaded=self._apply_inspect_loaded,
            on_inspect_error=self._apply_inspect_error,
            on_cancelled=self._apply_load_cancelled,
        )

        self.info_var = StringVar(
            self._win,
            value=f"扫描目录：{self._record_dir}" if self._record_dir else "历史考试场次列表",
        )
        outer = ttk.Frame(self._win, padding=10)
        outer.pack(fill="both", expand=True)
        self._build_header(outer)
        self._build_tree(outer)
        self._build_footer(outer)
        self._win.protocol("WM_DELETE_WINDOW", self.close)
        self._win.bind("<Destroy>", self._on_destroy, add="+")
        self.refresh()

    def _build_header(self, outer: ttk.Frame) -> None:
        head = ttk.Frame(outer)
        head.pack(fill="x", pady=(0, 8))
        ttk.Label(head, textvariable=self.info_var, wraplength=580).pack(
            side="left", fill="x", expand=True
        )
        self.refresh_btn = ttk.Button(head, text="刷新", command=self.refresh)
        self.refresh_btn.pack(side="right")

    def _build_tree(self, outer: ttk.Frame) -> None:
        box = ttk.Frame(outer)
        box.pack(fill="both", expand=True)
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            box,
            columns=tuple(c for c, _t, _w in _HISTORY_COLUMNS),
            show="headings",
            height=12,
            selectmode="browse",
        )
        for col, title, width in _HISTORY_COLUMNS:
            self.tree.heading(col, text=title, anchor="center")
            self.tree.column(col, width=width, minwidth=60, anchor="center", stretch=col == "dir")
        scroll = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", self._sync_buttons)
        self.tree.bind("<Double-1>", lambda _e: self.open_review())
        self.empty_overlay = EmptyTableOverlay(self.tree, "当前目录暂无历史考试场次")

    def _build_footer(self, outer: ttk.Frame) -> None:
        bar = ttk.Frame(outer)
        bar.pack(fill="x", pady=(10, 0))
        self.browse_btn = ttk.Button(
            bar, text="手动选择场次目录…", command=lambda: self.browse_directory()
        )
        self.browse_btn.pack(side="left")
        self.close_btn = ttk.Button(bar, text="关闭", command=self.close)
        self.close_btn.pack(side="right")
        self.resume_btn = ttk.Button(
            bar, text="断点续考", state="disabled", command=self.resume_selected
        )
        self.resume_btn.pack(side="right", padx=(0, 8))
        self.review_btn = ttk.Button(
            bar, text="打开复核", state="disabled", command=self.open_review
        )
        self.review_btn.pack(side="right", padx=(0, 8))

    def is_open(self) -> bool:
        return window_exists(self._win)

    def focus(self) -> None:
        focus_window(self._win)

    def _on_destroy(self, event: Any = None) -> None:
        if event is None or getattr(event, "widget", None) is self._win:
            self._loader.close()

    def close(self) -> None:
        self._loader.close()
        if self.is_open():
            self._win.destroy()

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """等待弹窗后台扫描与目录校验线程结束。"""
        return self._loader.wait_idle(timeout)

    def _is_loading(self) -> bool:
        return self._loader.loading_list or self._loader.loading_inspect

    def _disable_action_buttons(self) -> None:
        self.review_btn.configure(state="disabled")
        self.resume_btn.configure(state="disabled")

    def _ready_info_text(self) -> str:
        if self._record_dir is not None:
            return f"扫描目录：{self._record_dir}（共 {len(self._entries)} 个场次）"
        return f"历史考试场次列表（共 {len(self._entries)} 个场次）"

    def refresh(self, record_dir: Path | str | None = None) -> None:
        """在主线程求值最新目录后异步扫描历史场次列表。"""
        if not self.is_open():
            return
        if record_dir is not None:
            self._record_dir = Path(record_dir)
        elif self._record_dir_provider is not None:
            provided = self._record_dir_provider()
            self._record_dir = Path(provided) if provided is not None else None
        self.info_var.set("正在扫描历史场次…")
        self._disable_action_buttons()
        try:
            self._loader.request_list(self._record_dir)
        except Exception as exc:
            self.info_var.set(f"扫描历史场次失败：{exc}")
            self._sync_buttons()
            messagebox.showerror("扫描失败", f"启动历史场次扫描失败：{exc}", parent=self._win)

    def _restore_ready_ui(self) -> None:
        self.info_var.set(self._ready_info_text())
        self._sync_buttons()

    def _apply_list_loaded(self, record_dir: Path | None, raw_items: list[Any]) -> None:
        if not self.is_open():
            return
        self._record_dir = record_dir if record_dir is not None else self._record_dir
        self._entries = [coerce_history_entry(item) for item in raw_items]
        self._render_entries()
        if self._loader.loading_inspect:
            self.info_var.set("正在读取场次目录…")
            return self._disable_action_buttons()
        self._restore_ready_ui()

    def _apply_inspect_loaded(self, outcome: InspectDirOutcome) -> None:
        if not self.is_open():
            return
        if outcome.missing_marker:
            self._restore_ready_ui()
            messagebox.showwarning(
                "未识别为考试场次目录",
                f"目录 {outcome.target_dir} 下未找到 exam_session.json 或 成绩汇总.xlsx。",
                parent=self._win,
            )
            return
        entry = coerce_history_entry(outcome.summary)
        target_key = normalize_path_key(entry.run_dir)
        self._entries = [
            entry,
            *[e for e in self._entries if normalize_path_key(e.run_dir) != target_key],
        ]
        self._render_entries()
        self.tree.selection_set("session_0")
        self._restore_ready_ui()

    def _apply_list_error(self, _record_dir: Path | None, error: Exception) -> None:
        if not self.is_open():
            return
        self.info_var.set(f"扫描历史场次失败：{error}")
        self._sync_buttons()
        messagebox.showerror("扫描失败", f"读取历史场次列表失败：{error}", parent=self._win)

    def _apply_inspect_error(self, target_dir: Path, error: Exception) -> None:
        if not self.is_open():
            return
        self.info_var.set(f"读取场次目录失败：{target_dir}")
        self._sync_buttons()
        messagebox.showerror(
            "读取失败", f"无法读取场次目录 {target_dir}：\n{error}", parent=self._win
        )

    def _apply_load_cancelled(self, kind: str, _payload: Any) -> None:
        if not self.is_open():
            return
        if self._is_loading():
            msg = "正在扫描历史场次…" if self._loader.loading_list else "正在读取场次目录…"
            self.info_var.set(msg)
            return self._disable_action_buttons()
        prefix = "已取消扫描历史场次" if kind == "list" else "已取消读取场次目录"
        self.info_var.set(f"{prefix}；{self._ready_info_text()}")
        self._sync_buttons()

    def _render_entries(self) -> None:
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        self._entry_by_iid.clear()
        for idx, entry in enumerate(self._entries):
            iid = f"session_{idx}"
            self._entry_by_iid[iid] = entry
            self.tree.insert("", "end", iid=iid, values=format_history_session_row(entry))
        if self._entries:
            self.tree.selection_set("session_0")
        self.empty_overlay.sync(bool(self._entries))

    def selected_entry(self) -> HistorySessionEntry | None:
        sel = self.tree.selection()
        if not sel:
            return None
        return self._entry_by_iid.get(str(sel[0]))

    def _sync_buttons(self, _event: object = None) -> None:
        if self._is_loading():
            self._disable_action_buttons()
            return
        entry = self.selected_entry()
        self.review_btn.configure(state="normal" if entry is not None else "disabled")
        self.resume_btn.configure(
            state="normal" if (entry is not None and entry.can_resume) else "disabled"
        )

    def open_review(self) -> None:
        if self._is_loading() or not self.is_open():
            return
        entry = self.selected_entry()
        if entry is None:
            return
        should_close = True
        if self._on_open_review is not None:
            should_close = self._on_open_review(entry.run_dir) is not False
        if should_close:
            self.close()

    def resume_selected(self) -> None:
        if self._is_loading() or not self.is_open():
            return
        entry = self.selected_entry()
        if entry is None or not entry.can_resume:
            return
        should_close = True
        if self._on_resume is not None:
            should_close = self._on_resume(entry.run_dir) is not False
        if should_close:
            self.close()

    def browse_directory(self, chosen: str | Path | None = None) -> bool:
        """在主线程选择历史 ``exam_*`` 目录并投递后台校验读取。"""
        if not self.is_open():
            return False
        if chosen is not None:
            target_str = str(chosen)
        else:
            initial_dir = str(self._record_dir) if self._record_dir else ""
            target_str = filedialog.askdirectory(
                title="选择历史考试场次目录（exam_*）",
                initialdir=initial_dir,
                parent=self._win,
            )
        if not target_str or not self.is_open():
            return False
        self.info_var.set("正在读取场次目录…")
        self._disable_action_buttons()
        try:
            self._loader.request_inspect(Path(target_str))
        except Exception as exc:
            self.info_var.set(f"读取场次目录失败：{target_str}")
            self._sync_buttons()
            messagebox.showerror("读取失败", f"启动场次目录读取失败：{exc}", parent=self._win)
            return False
        return True
