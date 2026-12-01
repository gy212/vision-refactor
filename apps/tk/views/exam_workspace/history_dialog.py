# -*- coding: utf-8 -*-
"""历史考试场次选择弹窗：展示 ``list_exam_sessions`` 摘要（时间、计分模式、进度、状态、是否可续考），支持打开复核、断点续考与手动浏览目录。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from tkinter import StringVar, Toplevel, filedialog, messagebox, ttk
from typing import Any

from apps.tk.controllers.exam_rules import phase_label, scoring_mode_label
from apps.tk.views.widgets import focus_window, window_exists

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


def inspect_session_dir(directory: Path | str) -> HistorySessionEntry:
    """从手动选择的场次目录读取 ``exam_session.json`` 或成绩表元数据以构建条目。"""
    run_dir = Path(directory)
    session_file = run_dir / "exam_session.json"
    if session_file.is_file():
        try:
            data = json.loads(session_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if isinstance(data, Mapping):
            rows = data.get("rows") if isinstance(data.get("rows"), list) else []
            pending = (
                data.get("pending_queue") if isinstance(data.get("pending_queue"), list) else []
            )
            done = sum(
                1
                for r in rows
                if isinstance(r, Mapping)
                and r.get("status") in {"completed", "skipped", "failed", "superseded"}
            )
            cfg = data.get("exam_config") if isinstance(data.get("exam_config"), Mapping) else {}
            phase = str(data.get("phase") or "")
            can_resume = (
                bool(data.get("can_resume"))
                or bool(pending)
                or phase in {"aborted", "paused", "ready"}
            )
            return coerce_history_entry(
                {
                    "run_dir": str(run_dir),
                    "run_id": str(data.get("run_id") or run_dir.name),
                    "updated_at": str(
                        data.get("updated_at") or data.get("created_at") or run_dir.name
                    ),
                    "scoring_mode": str(cfg.get("scoring_mode") or ""),
                    "completed_count": done,
                    "total_count": len(rows),
                    "phase": phase,
                    "can_resume": can_resume,
                }
            )
    return HistorySessionEntry(
        run_dir=run_dir,
        run_id=run_dir.name,
        timestamp_text=run_dir.name,
        scoring_mode_label="—",
        progress_text="—",
        status_text="历史场次",
        can_resume=False,
    )


def _default_session_fetcher(record_dir: Path | None) -> list[Any]:
    if record_dir is None:
        return []
    import core.workflows as workflows_pkg

    list_fn = getattr(workflows_pkg, "list_exam_sessions", None)
    if callable(list_fn):
        return list(list_fn(record_dir))
    return []


class ExamHistoryDialog:
    """历史考试场次选择弹窗：支持打开复核、断点续考与手动浏览目录。"""

    def __init__(
        self,
        parent: Any,
        *,
        sessions: Sequence[Any] | Callable[[], Sequence[Any]] | None = None,
        record_dir: Path | None = None,
        on_open_review: Callable[[Path], None] | None = None,
        on_resume: Callable[[Path], None] | None = None,
    ) -> None:
        self._win = Toplevel(parent)
        self._win.title("打开历史考试场次")
        self._win.geometry("760x460")
        self._win.minsize(640, 360)
        self._sessions_source = sessions
        self._record_dir = Path(record_dir) if record_dir is not None else None
        self._on_open_review = on_open_review
        self._on_resume = on_resume
        self._entries: list[HistorySessionEntry] = []
        self._entry_by_iid: dict[str, HistorySessionEntry] = {}

        self.info_var = StringVar(
            self._win,
            value=f"扫描目录：{self._record_dir}" if self._record_dir else "历史考试场次列表",
        )
        outer = ttk.Frame(self._win, padding=10)
        outer.pack(fill="both", expand=True)
        self._build_header(outer)
        self._build_tree(outer)
        self._build_footer(outer)
        self.refresh()
        self._win.protocol("WM_DELETE_WINDOW", self.close)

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

    def close(self) -> None:
        if self.is_open():
            self._win.destroy()

    def refresh(self) -> None:
        if not self.is_open():
            return
        if callable(self._sessions_source):
            raw_items = list(self._sessions_source())
        elif self._sessions_source is not None:
            raw_items = list(self._sessions_source)
        else:
            raw_items = _default_session_fetcher(self._record_dir)
        self._entries = [coerce_history_entry(item) for item in raw_items]
        self._render_entries()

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
        self._sync_buttons()

    def selected_entry(self) -> HistorySessionEntry | None:
        sel = self.tree.selection()
        if not sel:
            return None
        return self._entry_by_iid.get(str(sel[0]))

    def _sync_buttons(self, _event: object = None) -> None:
        entry = self.selected_entry()
        self.review_btn.configure(state="normal" if entry is not None else "disabled")
        self.resume_btn.configure(
            state="normal" if (entry is not None and entry.can_resume) else "disabled"
        )

    def open_review(self) -> None:
        entry = self.selected_entry()
        if entry is None or not self.is_open():
            return
        if self._on_open_review is not None:
            self._on_open_review(entry.run_dir)
        self.close()

    def resume_selected(self) -> None:
        entry = self.selected_entry()
        if entry is None or not entry.can_resume or not self.is_open():
            return
        if self._on_resume is not None:
            self._on_resume(entry.run_dir)
        self.close()

    def browse_directory(self, chosen: str | Path | None = None) -> HistorySessionEntry | None:
        """手动选择任意历史 ``exam_*`` 目录并加入/选中于列表。"""
        if not self.is_open():
            return None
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
            return None
        target = Path(target_str)
        has_marker = (target / "exam_session.json").is_file() or (
            target / "成绩汇总.xlsx"
        ).is_file()
        if not has_marker:
            messagebox.showwarning(
                "未识别为考试场次目录",
                f"目录 {target} 下未找到 exam_session.json 或 成绩汇总.xlsx。",
                parent=self._win,
            )
            return None
        entry = inspect_session_dir(target)
        self._entries = [entry, *[e for e in self._entries if e.run_dir != entry.run_dir]]
        self._render_entries()
        self.tree.selection_set("session_0")
        self._sync_buttons()
        return entry
