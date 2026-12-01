# -*- coding: utf-8 -*-
"""详情页 P1-26 / P0-1 回归测试：真实 build_exam_report_model 多动作阶段去重、头部三字段透传与备注不串写。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import importlib
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from core.evaluation import ExamScoringConfig, recalculate_exam_scores
from core.reporting import build_exam_report_model
from tests.tk_headless_doubles import FakeVar, restore_imported_modules


class _StrictWidget:
    _widget_kind = "widget"
    _LAYOUT_KWARGS = frozenset(
        {"before", "after", "side", "fill", "expand", "in_", "ipadx", "ipady"}
    )

    def __init__(
        self,
        master: Any = None,
        *,
        text: str = "",
        textvariable: Any = None,
        command: Any = None,
        **kwargs: Any,
    ) -> None:
        bad = [k for k in kwargs if k in self._LAYOUT_KWARGS]
        if bad:
            raise ValueError(f'unknown option "-{bad[0]}" in {self._widget_kind} constructor')
        self.master, self.command, self.attrs = master, command, {"text": text, **kwargs}
        if textvariable is not None:
            self.attrs["textvariable"] = textvariable
        self.children: list[_StrictWidget] = []
        self.alive, self.rows, self.row_order, self.selected, self.entry_val = True, {}, [], (), ""
        if isinstance(master, _StrictWidget):
            master.children.append(self)

    def __getattr__(self, _name: str) -> Any:
        return lambda *_a, **_k: self

    def winfo_children(self) -> list[_StrictWidget]:
        return [c for c in self.children if c.alive]

    def winfo_exists(self) -> bool:
        return self.alive

    def destroy(self) -> None:
        self.alive = False

    def configure(self, **kw: Any) -> None:
        self.attrs.update(kw)

    def cget(self, key: str) -> Any:
        if key == "text" and self.attrs.get("textvariable") is not None:
            return self.attrs["textvariable"].get()
        return self.attrs.get(key, "")

    def invoke(self) -> Any:
        return self.command() if self.command is not None else None

    def get(self, *_a: Any) -> str:
        return self.entry_val

    def insert(self, _idx: Any, text: str = "", **_kw: Any) -> str:
        self.entry_val = text
        return ""

    def delete(self, *_a: Any) -> None:
        self.entry_val = ""


class _StrictTree(_StrictWidget):
    def get_children(self) -> tuple[str, ...]:
        return tuple(self.row_order)

    def insert(self, _p: str, _idx: str, *, iid: str = "", values: Any = (), **_kw: Any) -> str:
        key = str(iid or len(self.row_order))
        self.rows[key] = {"values": tuple(values)}
        self.row_order.append(key)
        return key

    def delete(self, *iids: Any) -> None:
        for iid in iids or self.row_order:
            self.rows.pop(str(iid), None)
        if not iids:
            self.row_order.clear()

    def selection_set(self, iid: str) -> None:
        self.selected = (str(iid),)

    def selection(self) -> tuple[str, ...]:
        return self.selected


@contextmanager
def _strict_panel_env(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[ModuleType, ModuleType, _StrictWidget]]:
    names = (
        "apps.tk.views.practice_result.exam_view_types",
        "apps.tk.views.practice_result.style",
        "apps.tk.views.practice_result.header",
        "apps.tk.views.practice_result.overview",
        "apps.tk.views.practice_result.action_tabs",
        "apps.tk.views.practice_result.phase_bar",
        "apps.tk.views.practice_result.check_list",
        "apps.tk.views.practice_result.evidence_view",
        "apps.tk.views.practice_result.review_box",
        "apps.tk.views.practice_result.diagnostics",
        "apps.tk.views.practice_result.action_bar",
        "apps.tk.views.practice_result.panel",
    )

    class _TclError(Exception):
        pass

    class _Btn(_StrictWidget):
        _widget_kind = "button"

    fake_ttk = SimpleNamespace(
        Frame=_StrictWidget,
        Label=_StrictWidget,
        Button=_Btn,
        Treeview=_StrictTree,
        Entry=_StrictWidget,
        Combobox=_StrictWidget,
        Checkbutton=_StrictWidget,
        Radiobutton=_StrictWidget,
        Scale=_StrictWidget,
        Spinbox=_StrictWidget,
        Labelframe=_StrictWidget,
        Progressbar=_StrictWidget,
        Separator=_StrictWidget,
        Scrollbar=lambda *a, **k: _StrictWidget(*a, **k),
        Style=lambda *_a: SimpleNamespace(
            configure=lambda *_x, **_y: None, theme_use=lambda *_x: None
        ),
    )
    fake_tk = SimpleNamespace(
        Frame=_StrictWidget,
        Label=_StrictWidget,
        Button=_Btn,
        Canvas=_StrictWidget,
        Entry=_StrictWidget,
        Text=_StrictWidget,
        Listbox=_StrictWidget,
        Tk=_StrictWidget,
        Toplevel=_StrictWidget,
        Scrollbar=lambda *a, **k: _StrictWidget(*a, **k),
        StringVar=FakeVar,
        IntVar=FakeVar,
        BooleanVar=FakeVar,
        DoubleVar=FakeVar,
        TclError=_TclError,
        filedialog=SimpleNamespace(),
        messagebox=SimpleNamespace(),
        ttk=fake_ttk,
    )
    with restore_imported_modules():
        monkeypatch.setitem(sys.modules, "tkinter", fake_tk)
        monkeypatch.setitem(sys.modules, "tkinter.ttk", fake_ttk)
        mods = [importlib.import_module(n) for n in names]
        yield mods[0], mods[-1], _StrictWidget()


def test_p1_26_multi_action_phases_header_banner_and_non_leaking_review_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = ExamScoringConfig(
        actions=("stance", "front_straight"), scoring_mode="rules_only", default_deduction=10.0
    )
    exam_scoring = recalculate_exam_scores(
        [
            {
                "action": "stance",
                "checks": [
                    {
                        "check_id": "chk_hold",
                        "label": "站架稳",
                        "phase": "hold",
                        "machine_status": "violation",
                        "deduction_points": 10.0,
                        "review": {"verdict": "pass", "note": "已人工核准通过"},
                    }
                ],
                "shared_action_record": {
                    "phases": {
                        "stance:hold": {"ranges": [[0.2, 0.8]]},
                    }
                },
            },
            {
                "action": "front_straight",
                "checks": [
                    {
                        "check_id": "chk_punch",
                        "label": "直拳回收",
                        "phase": "motion",
                        "machine_status": "unable",
                        "deduction_points": 10.0,
                        "skip_reason": "phase_not_found",
                    }
                ],
                "shared_action_record": {
                    "phases": {
                        "front_straight:motion": {"ranges": [[1.0, 1.8]]},
                    }
                },
            },
        ],
        scoring_mode=cfg.scoring_mode,
        default_deduction=cfg.default_deduction,
    )
    model = build_exam_report_model(
        exam_scoring,
        student_id="2026099",
        student_name="王五",
        student_class="高二(3)班",
        exam_run_id="exam_run_09",
        attempt_index=2,
        created_at_utc="2026-12-01T08:00:00Z",
    )

    with _strict_panel_env(monkeypatch) as (evt_mod, panel_mod, root):
        # 1) [P1-26] 不传 score_banner 时 resolve_exam_banner 必须透传 student_class / exam_run_id / attempt_index
        banner = evt_mod.resolve_exam_banner(model, None)
        assert (banner.student_class, banner.exam_run_id, banner.attempt_index) == (
            "高二(3)班",
            "exam_run_09",
            2,
        )

        # 2) [P0-1] 带 on_back 在严格拒绝布局 kwargs 的 _StrictWidget 上成功构建，且传入 before= 会直接报错
        panel = panel_mod.FeedbackResultPanel(root, on_switch_to_preview=lambda: None)
        panel.pack()
        calls: list[tuple] = []
        panel.set_exam_result(
            model,
            on_exam_review=lambda a, cid, v, note: calls.append((a, cid, v, note)),
            on_back=lambda: None,
        )
        assert "高二(3)班" in panel.header.meta_var.get()
        assert "第2次" in panel.header.meta_var.get()
        assert "场次：exam_run_09" in panel.header.sub_var.get()

        # 3) 多动作切换到 stance：PhaseBar 不重复且不错贴「前手直拳」前缀
        assert panel.action_tab_bar is not None
        panel.select_action("stance")
        stance_titles = [
            btn.attrs["text"]
            for btn in panel.phase_bar.buttons_frame.winfo_children()
            if not str(btn.attrs["text"]).startswith("全部")
        ]
        assert len(stance_titles) == len(set(stance_titles)) == 1
        assert "前手直拳" not in stance_titles[0]

        # 4) check_meta 按钮生成 + 备注仅回显自身最新 audit_logs，切到另一项自动清空
        panel.select_action("all")
        panel.select_check("chk_hold")
        assert panel.review_box.exam_note_entry.get() == "已人工核准通过"
        assert "恢复机判" in panel.review_box.exam_buttons

        panel.select_check("chk_punch")
        assert panel.review_box.exam_note_entry.get() == ""
        assert list(panel.review_box.exam_buttons) == ["判为违规（补扣分）", "判为通过（不扣分）"]
