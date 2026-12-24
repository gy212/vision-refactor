# -*- coding: utf-8 -*-
"""历史考试场次选择弹窗测试：摘要适配、可续考状态联动、手动浏览目录与 SSOT 口径对齐。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.workflows import list_exam_sessions
from tests.tk_headless_doubles import FakeWidget


class _DialogTree(FakeWidget):
    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self.rows: dict[str, dict[str, Any]] = {}
        self.row_order: list[str] = []
        self.selected: tuple[str, ...] = ()
        self.bindings: dict[str, Any] = {}

    def bind(self, seq: str, fn: Any) -> None:
        self.bindings[seq] = fn

    def insert(
        self, _parent: str, _index: str, *, iid: str = "", values: Any = (), **_kw: Any
    ) -> str:
        self._require_alive()
        key = str(iid or f"item_{len(self.row_order)}")
        self.rows[key] = {"values": tuple(values)}
        if key not in self.row_order:
            self.row_order.append(key)
        return key

    def delete(self, *iids: Any) -> None:
        self._require_alive()
        for iid in iids:
            self.rows.pop(str(iid), None)
            if str(iid) in self.row_order:
                self.row_order.remove(str(iid))
        self.selected = tuple(s for s in self.selected if s in self.rows)

    def get_children(self) -> tuple[str, ...]:
        return tuple(self.row_order)

    def selection_set(self, iid: str) -> None:
        self.selected = (str(iid),) if str(iid) in self.rows else ()

    def selection(self) -> tuple[str, ...]:
        return self.selected


def test_exam_history_dialog_lists_resumable_and_browse_directory(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    with headless_tk.modules(
        "apps.tk.views.widgets", "apps.tk.views.exam_workspace.history_dialog"
    ) as (
        (widgets_mod, hist_mod),
        tcl_error,
    ):
        headless_tk.patch_widgets(
            widgets_mod,
            hist_mod,
            tcl_error=tcl_error,
            ttk_overrides={
                "Treeview": lambda m=None, **kw: _DialogTree(m, tcl_error=tcl_error, **kw)
            },
        )
        warnings: list[str] = []
        monkeypatch.setattr(
            hist_mod.messagebox, "showwarning", lambda _t, m, **_k: warnings.append(m)
        )

        run_done = tmp_path / "exam_done"
        run_resume = tmp_path / "exam_paused"
        sessions = [
            SimpleNamespace(
                run_dir=run_done,
                run_id="exam_done",
                created_at="2026-12-01 10:00",
                scoring_mode="rules_only",
                completed_count=3,
                total_count=3,
                phase="completed",
                can_resume=False,
            ),
            {
                "run_dir": str(run_resume),
                "run_id": "exam_paused",
                "updated_at": "2026-12-01 14:20",
                "scoring_mode": "hybrid",
                "completed_count": 1,
                "total_count": 3,
                "phase": "aborted",
                "can_resume": True,
            },
        ]
        reviewed: list[Path] = []
        resumed: list[Path] = []
        dlg = hist_mod.ExamHistoryDialog(
            headless_tk.widget(tcl_error=tcl_error),
            post=lambda cb: cb(),
            sessions=sessions,
            record_dir=tmp_path,
            on_open_review=reviewed.append,
            on_resume=resumed.append,
        )
        assert dlg.wait_idle(5.0)
        assert dlg.tree.get_children() == ("session_0", "session_1")
        assert dlg.selected_entry().run_dir == run_done
        assert str(dlg.review_btn.cget("state")) == "normal"
        assert str(dlg.resume_btn.cget("state")) == "disabled"

        dlg.tree.selection_set("session_1")
        dlg.tree.bindings["<<TreeviewSelect>>"](None)
        assert str(dlg.resume_btn.cget("state")) == "normal"

        bad_dir = tmp_path / "empty_dir"
        bad_dir.mkdir()
        assert dlg.browse_directory(bad_dir) is True and dlg.wait_idle(5.0)
        assert warnings and "exam_session.json" in warnings[-1]

        manual_dir = tmp_path / "exam_manual"
        manual_dir.mkdir()
        (manual_dir / "exam_session.json").write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "run_id": "exam_manual",
                    "updated_at": "2026-12-01 15:00",
                    "phase": "paused",
                    "exam_config": {"scoring_mode": "template_only"},
                    "rows": [{"status": "completed"}, {"status": "pending"}],
                    "pending_queue": [{"student_id": "S2"}],
                }
            ),
            encoding="utf-8",
        )
        assert dlg.browse_directory(manual_dir) is True and dlg.wait_idle(5.0)
        added = dlg.selected_entry()
        assert added is not None and added.can_resume is True
        assert str(dlg.resume_btn.cget("state")) == "normal"
        dlg.resume_selected()
        assert resumed == [manual_dir]
        assert not dlg.is_open()

        dlg2 = hist_mod.ExamHistoryDialog(
            headless_tk.widget(tcl_error=tcl_error),
            post=lambda cb: cb(),
            sessions=sessions,
            on_open_review=reviewed.append,
        )
        assert dlg2.wait_idle(5.0)
        dlg2.open_review()
        assert reviewed == [run_done]
        assert not dlg2.is_open()


def test_history_dialog_ssot_bom_superseded_aborted_and_xlsx_only(
    headless_tk: Any, tmp_path: Path
) -> None:
    bom_dir = tmp_path / "exam_20261201_bom"
    bom_dir.mkdir()
    (bom_dir / "exam_session.json").write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": "exam_20261201_bom",
                "updated_at": "2026-12-01 12:00",
                "phase": "aborted",
                "exam_config": {"scoring_mode": "rules_only"},
                "rows": [
                    {
                        "row_id": "S1#1@1",
                        "candidate": {"order": 1, "student_id": "S1", "name": "张三"},
                        "status": "superseded",
                    },
                    {
                        "row_id": "S1#1@2",
                        "candidate": {"order": 1, "student_id": "S1", "name": "张三"},
                        "status": "completed",
                    },
                ],
                "pending_queue": [],
            }
        ),
        encoding="utf-8-sig",
    )
    xlsx_dir = tmp_path / "exam_20261201_xlsx"
    xlsx_dir.mkdir()
    (xlsx_dir / "成绩汇总.xlsx").write_bytes(b"placeholder")
    l5_entries = {str(e.run_dir): e for e in list_exam_sessions(tmp_path)}
    with headless_tk.modules(
        "apps.tk.views.widgets", "apps.tk.views.exam_workspace.history_dialog"
    ) as (
        loaded,
        _tcl_error,
    ):
        hist_mod = loaded[1]
        for run_dir in (bom_dir, xlsx_dir):
            view_entry = hist_mod.inspect_session_dir(run_dir)
            l5_entry = hist_mod.coerce_history_entry(l5_entries[str(run_dir)])
            assert view_entry is not None
            assert (
                view_entry.run_id,
                view_entry.status_text,
                view_entry.progress_text,
                view_entry.can_resume,
            ) == (
                l5_entry.run_id,
                l5_entry.status_text,
                l5_entry.progress_text,
                l5_entry.can_resume,
            )
        bom_entry = hist_mod.inspect_session_dir(bom_dir)
        assert bom_entry is not None
        assert (bom_entry.progress_text, bom_entry.can_resume) == ("1/1", False)


def test_history_dialog_stays_open_when_mount_callback_returns_false(
    headless_tk: Any, tmp_path: Path
) -> None:
    with headless_tk.modules(
        "apps.tk.views.widgets", "apps.tk.views.exam_workspace.history_dialog"
    ) as (
        (widgets_mod, hist_mod),
        tcl_error,
    ):
        headless_tk.patch_widgets(
            widgets_mod,
            hist_mod,
            tcl_error=tcl_error,
            ttk_overrides={
                "Treeview": lambda m=None, **kw: _DialogTree(m, tcl_error=tcl_error, **kw)
            },
        )
        run_resume = tmp_path / "exam_blocked"
        sessions = [
            SimpleNamespace(
                run_dir=run_resume,
                run_id="exam_blocked",
                created_at="2026-12-18 10:00",
                scoring_mode="rules_only",
                completed_count=1,
                total_count=2,
                phase="aborted",
                can_resume=True,
            )
        ]
        allow_mount = [False]
        seen: list[tuple[str, Path]] = []

        def _on_review(path: Path) -> bool:
            seen.append(("review", path))
            return allow_mount[0]

        def _on_resume(path: Path) -> bool:
            seen.append(("resume", path))
            return allow_mount[0]

        dlg = hist_mod.ExamHistoryDialog(
            headless_tk.widget(tcl_error=tcl_error),
            post=lambda cb: cb(),
            sessions=sessions,
            on_open_review=_on_review,
            on_resume=_on_resume,
        )
        assert dlg.wait_idle(5.0)
        assert dlg.is_open() is True
        dlg.open_review()
        dlg.resume_selected()
        assert seen == [("review", run_resume), ("resume", run_resume)]
        assert dlg.is_open() is True

        allow_mount[0] = True
        dlg.open_review()
        assert dlg.is_open() is False

        dlg2 = hist_mod.ExamHistoryDialog(
            headless_tk.widget(tcl_error=tcl_error),
            post=lambda cb: cb(),
            sessions=sessions,
            on_resume=_on_resume,
        )
        assert dlg2.wait_idle(5.0)
        dlg2.resume_selected()
        assert dlg2.is_open() is False

        dlg3 = hist_mod.ExamHistoryDialog(
            headless_tk.widget(tcl_error=tcl_error),
            post=lambda cb: cb(),
            sessions=sessions,
            on_open_review=lambda _p: None,
        )
        assert dlg3.wait_idle(5.0)
        dlg3.open_review()
        assert dlg3.is_open() is False
