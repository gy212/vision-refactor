# -*- coding: utf-8 -*-
"""统一结果详情页考试模式全链路测试：视图协议适配、多动作切换、三态筛选、考官复核改判、放大看图与模式往返。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from core.reporting import (
    HeadlineSummary,
    NormalizedCheck,
    NormalizedReportModel,
    PhaseTimelineItem,
    ReportHeader,
    StatusCounts,
)
from tests.tk_headless_doubles import (
    FakeVar,
    HeadlessTclError,
    active_tcl_error,
    restore_imported_modules,
)


def _exam_check(
    cid: str,
    *,
    action: str,
    action_label: str,
    phase: str = "motion",
    phase_label: str = "动作过程",
    status: str = "violation",
    review: str = "pending",
    deduction: float = 5.0,
    applied: float = 5.0,
    evidence_refs: list[str] | None = None,
) -> NormalizedCheck:
    """构造带考试附加字段的 NormalizedCheck（模拟 L4 考试模型契约）。"""
    chk = NormalizedCheck(
        id=cid,
        code=cid.split(":")[-1],
        name=f"检查-{cid}",
        body_part="前手",
        segment=action,
        segment_label=action_label,
        phase=phase,
        phase_label=phase_label,
        standard="标准动作规范",
        source="散打评分标准",
        status=status,
        status_display=status,
        review=review,
        review_display=review,
        reason="动作轨迹说明",
        evidence_refs=list(evidence_refs or []),
    )
    setattr(chk, "action", action)
    setattr(chk, "action_label", action_label)
    setattr(chk, "machine_status", status)
    setattr(chk, "deduction_points", deduction)
    setattr(chk, "applied_deduction", applied)
    setattr(chk, "needs_review", status == "unable")
    return chk


def _exam_model(
    checks: list[NormalizedCheck], *, evidence_catalog: dict | None = None
) -> NormalizedReportModel:
    counts = StatusCounts(
        total_checks=len(checks),
        candidate_count=0,
        confirmed_count=0,
        unconfirmed_count=0,
        revoked_count=sum(1 for c in checks if c.review == "revoked"),
        not_observed_count=sum(1 for c in checks if c.status == "pass"),
        unable_count=sum(1 for c in checks if c.status == "unable"),
    )
    return NormalizedReportModel(
        header=ReportHeader(
            student_id="2026008",
            student_name="李考生",
            action="stance",
            action_label="实战式 / 前手直拳",
            stance="left",
            stance_label="左式",
            created_at_utc="2026-12-01T08:00:00Z",
            created_at_local="2026-12-01 16:00:00 (UTC+8)",
            record_id="exam_seg_001",
            revision=1,
            rule_version="sanda-rules-v5.22",
            backend_description="MediaPipe 姿态与动作规则引擎",
        ),
        headline=HeadlineSummary(
            title="考试评分完成：85 分（含 1 项待复核）",
            subtitle="扣分 10 分，另有 1 项暂无法判断待考官复核。",
            needs_rerecord=False,
            status_tone="warning",
            level="warning",
            reason="存在规则违规扣分与待复核项",
        ),
        counts=counts,
        phases=[
            PhaseTimelineItem(
                segment="stance",
                phase="start",
                title="开始实战式",
                time_range_text="0.20s ～ 0.80s",
                start_seconds=0.2,
                end_seconds=0.8,
                candidate_count=1,
                unable_count=0,
                not_observed_count=0,
            ),
            PhaseTimelineItem(
                segment="front_straight",
                phase="motion",
                title="动作过程",
                time_range_text="1.00s ～ 1.60s",
                start_seconds=1.0,
                end_seconds=1.6,
                candidate_count=1,
                unable_count=1,
                not_observed_count=1,
            ),
        ],
        candidate_groups=[],
        candidate_checks=[],
        revoked_checks=[],
        not_observed_checks=[],
        unable_checks=[],
        all_checks=checks,
        evidence_catalog=evidence_catalog or {},
        diagnostics={"front": {"bodyValidFrames": 28, "totalFrames": 30}},
        capture={"front": {"width": 320, "height": 240, "sourceFps": 30.0}},
        alignment={},
        needs_rerecord=False,
    )


class _StatefulWidget:
    """支持子类继承 (ttk.Frame)、Treeview 行管理、Text 内容、Entry 输入与 Button 触发的替身。"""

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
        bad = sorted(k for k in kwargs if k in self._LAYOUT_KWARGS)
        if bad:
            raise ValueError(f'unknown option "-{bad[0]}" in {self._widget_kind} constructor')
        self.master = master
        self.kind = self._widget_kind
        self.command = command
        self.attrs: dict[str, Any] = dict(kwargs)
        self.attrs["text"] = text
        if textvariable is not None:
            self.attrs["textvariable"] = textvariable
        self.children: list[_StatefulWidget] = []
        self.alive = True
        self.packed = False
        self.bindings: dict[str, Any] = {}
        self.rows: dict[str, dict[str, Any]] = {}
        self.row_order: list[str] = []
        self.selected: tuple[str, ...] = ()
        self.text_buf = ""
        self.entry_val = ""
        if isinstance(master, _StatefulWidget):
            master.children.append(self)

    def __getattr__(self, _name: str):
        return lambda *_a, **_k: self

    def winfo_children(self) -> list[_StatefulWidget]:
        return [c for c in self.children if c.alive]

    def winfo_exists(self) -> bool:
        return self.alive

    def configure(self, **kw: Any) -> None:
        self.attrs.update(kw)

    def cget(self, key: str) -> Any:
        if key == "text" and self.attrs.get("textvariable") is not None:
            return self.attrs["textvariable"].get()
        return self.attrs.get(key, "")

    def pack(self, **_kw: Any) -> None:
        self.packed = True

    def pack_forget(self) -> None:
        self.packed = False

    def grid(self, **_kw: Any) -> None:
        self.packed = True

    def grid_remove(self) -> None:
        self.packed = False

    def create_window(self, *_args: Any, window: Any = None, **_kwargs: Any) -> int:
        if isinstance(window, _StatefulWidget):
            window.packed = True
        return 1

    def destroy(self) -> None:
        self.alive = False
        for child in list(self.children):
            child.destroy()
        if isinstance(self.master, _StatefulWidget) and self in self.master.children:
            self.master.children.remove(self)

    def bind(self, seq: str, fn: Any) -> None:
        self.bindings[seq] = fn

    def invoke(self) -> Any:
        if self.command is not None:
            return self.command()
        return None

    def heading(self, *_a: Any, **_k: Any) -> None:
        return None

    def column(self, *_a: Any, **_k: Any) -> None:
        return None

    def tag_configure(self, *_a: Any, **_k: Any) -> None:
        return None

    def insert(self, *args: Any, **kwargs: Any) -> Any:
        if self.kind == "text":
            self.text_buf += str(args[1] if len(args) > 1 else "")
            return None
        if self.kind == "entry":
            self.entry_val += str(args[1] if len(args) > 1 else "")
            return None
        iid = str(kwargs.get("iid", ""))
        self.rows[iid] = {
            "values": tuple(kwargs.get("values", ())),
            "tags": tuple(kwargs.get("tags", ())),
        }
        if iid not in self.row_order:
            self.row_order.append(iid)
        return iid

    def delete(self, *items: Any) -> None:
        if self.kind == "text":
            self.text_buf = ""
            return
        if self.kind == "entry":
            self.entry_val = ""
            return
        for iid in items:
            self.rows.pop(iid, None)
            if iid in self.row_order:
                self.row_order.remove(iid)
        self.selected = tuple(s for s in self.selected if s in self.rows)

    def get_children(self) -> tuple[str, ...]:
        return tuple(self.row_order)

    def item(self, iid: str, option: str | None = None) -> Any:
        row = self.rows[iid]
        return row[option] if option else row

    def selection_set(self, iid: str) -> None:
        self.selected = (iid,) if iid in self.rows else ()

    def selection(self) -> tuple[str, ...]:
        return self.selected

    def see(self, _iid: str) -> None:
        return None

    def get(self, *_args: Any) -> str:
        if self.kind == "entry":
            return self.entry_val
        return self.text_buf


def _subclass(kind: str) -> type[_StatefulWidget]:
    return type(f"_Fake_{kind}", (_StatefulWidget,), {"_widget_kind": kind})


@contextmanager
def _stateful_panel_modules(
    monkeypatch: pytest.MonkeyPatch, *names: str
) -> Iterator[tuple[tuple[Any, ...], _StatefulWidget]]:
    """构造带类继承能力的无头 Tk 命名空间并加载结果页模块，支持跨环境无跳过实测。"""
    try:
        import tkinter
    except ImportError:
        tkinter = None

    if tkinter is not None:
        mods = tuple(importlib.import_module(name) for name in names)
        fake_root = _subclass("frame")(None)
        _patch_panel_widgets(monkeypatch, mods, active_tcl_error())
        yield mods, fake_root
        return

    with restore_imported_modules(), monkeypatch.context() as mp:
        tk_mod, ttk_mod, fd_mod, mb_mod = _build_fake_tk_package()
        mp.setitem(sys.modules, "tkinter", tk_mod)
        mp.setitem(sys.modules, "tkinter.ttk", ttk_mod)
        mp.setitem(sys.modules, "tkinter.filedialog", fd_mod)
        mp.setitem(sys.modules, "tkinter.messagebox", mb_mod)
        mods = tuple(importlib.import_module(name) for name in names)
        _patch_panel_widgets(monkeypatch, mods, HeadlessTclError)
        yield mods, _subclass("frame")(None)


def _build_fake_tk_package() -> tuple[ModuleType, ModuleType, ModuleType, ModuleType]:
    ttk_mod = ModuleType("tkinter.ttk")
    for attr, kind in (
        ("Frame", "frame"),
        ("Labelframe", "labelframe"),
        ("Label", "label"),
        ("Button", "button"),
        ("Entry", "entry"),
        ("Combobox", "combobox"),
        ("Checkbutton", "checkbutton"),
        ("Scale", "scale"),
        ("Progressbar", "progressbar"),
        ("Radiobutton", "radiobutton"),
        ("Spinbox", "spinbox"),
        ("Scrollbar", "scrollbar"),
        ("Treeview", "treeview"),
    ):
        setattr(ttk_mod, attr, _subclass(kind))

    fd_mod = ModuleType("tkinter.filedialog")
    fd_mod.askopenfilename = lambda **_k: ""
    fd_mod.askopenfilenames = lambda **_k: ()
    fd_mod.asksaveasfilename = lambda **_k: ""
    fd_mod.askdirectory = lambda **_k: ""
    mb_mod = ModuleType("tkinter.messagebox")
    mb_mod.showinfo = lambda *_a, **_k: None
    mb_mod.showerror = lambda *_a, **_k: None
    mb_mod.showwarning = lambda *_a, **_k: None
    mb_mod.askyesno = lambda *_a, **_k: False

    tk_mod = ModuleType("tkinter")
    tk_mod.TclError = HeadlessTclError
    tk_mod.Misc = _StatefulWidget
    tk_mod.Tk = _subclass("tk")
    tk_mod.StringVar = FakeVar
    tk_mod.BooleanVar = FakeVar
    tk_mod.DoubleVar = FakeVar
    tk_mod.IntVar = FakeVar
    tk_mod.Listbox = _subclass("listbox")
    tk_mod.Frame = _subclass("frame")
    tk_mod.Button = _subclass("button")
    tk_mod.Label = _subclass("label")
    tk_mod.Canvas = _subclass("canvas")
    tk_mod.Text = _subclass("text")
    tk_mod.Toplevel = _subclass("toplevel")
    tk_mod.Scrollbar = _subclass("scrollbar")
    tk_mod.ttk = ttk_mod
    tk_mod.filedialog = fd_mod
    tk_mod.messagebox = mb_mod
    return tk_mod, ttk_mod, fd_mod, mb_mod


def _patch_panel_widgets(
    monkeypatch: pytest.MonkeyPatch, mods: tuple[Any, ...], tcl_error: type[Exception]
) -> None:
    tk_mod, ttk_mod, _, mb_mod = _build_fake_tk_package()
    tk_mod.TclError = tcl_error
    for mod in mods:
        if hasattr(mod, "tk"):
            monkeypatch.setattr(mod, "tk", tk_mod)
        if hasattr(mod, "ttk"):
            monkeypatch.setattr(mod, "ttk", ttk_mod)
        if hasattr(mod, "messagebox"):
            monkeypatch.setattr(mod, "messagebox", mb_mod)
        for attr, val in (
            ("StringVar", FakeVar),
            ("Canvas", tk_mod.Canvas),
            ("Text", tk_mod.Text),
            ("Toplevel", tk_mod.Toplevel),
        ):
            if hasattr(mod, attr):
                monkeypatch.setattr(mod, attr, val)
        if hasattr(mod, "ImageTk"):
            monkeypatch.setattr(
                mod.ImageTk,
                "PhotoImage",
                lambda img, **_kw: SimpleNamespace(width=img.width, height=img.height),
            )


def _walk_texts(widget: _StatefulWidget, *, only_packed: bool = False) -> list[str]:
    if only_packed and not widget.packed:
        return []
    out: list[str] = []
    txt = str(widget.cget("text") or "")
    if txt:
        out.append(txt)
    for child in widget.winfo_children():
        out.extend(_walk_texts(child, only_packed=only_packed))
    return out


def _find_buttons(widget: _StatefulWidget, substr: str) -> list[_StatefulWidget]:
    out: list[_StatefulWidget] = []
    if widget.kind == "button" and substr in str(widget.cget("text") or ""):
        out.append(widget)
    for child in widget.winfo_children():
        out.extend(_find_buttons(child, substr))
    return out


def _write_test_avi(path: Path) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    assert writer.isOpened()
    for i in range(4):
        frame = np.full((120, 160, 3), 40 + i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_exam_view_types_pure_filtering_badges_and_review_buttons(monkeypatch):
    with _stateful_panel_modules(monkeypatch, "apps.tk.views.practice_result.exam_view_types") as (
        (evt_mod,),
        _root,
    ):
        c_viol = _exam_check(
            "stance:start:front:elbow",
            action="stance",
            action_label="实战式",
            phase="start",
            phase_label="开始实战式",
            status="violation",
            deduction=5.0,
            applied=5.0,
        )
        c_unable = _exam_check(
            "front_straight:motion:side:guard",
            action="front_straight",
            action_label="前手直拳",
            status="unable",
            deduction=5.0,
            applied=0.0,
        )
        c_pass = _exam_check(
            "front_straight:finish:front:ext",
            action="front_straight",
            action_label="前手直拳",
            phase="finish",
            phase_label="结束",
            status="pass",
            deduction=5.0,
            applied=0.0,
        )
        c_revoked = _exam_check(
            "stance:end:front:knee",
            action="stance",
            action_label="实战式",
            phase="end",
            phase_label="结束实战式",
            status="pass",
            review="revoked",
            deduction=5.0,
            applied=0.0,
        )
        c_adj_viol = _exam_check(
            "front_straight:motion:front:shoulder",
            action="front_straight",
            action_label="前手直拳",
            status="violation",
            review="adjudicated_violation",
            deduction=7.5,
            applied=7.5,
        )
        all_checks = [c_viol, c_unable, c_pass, c_revoked, c_adj_viol]
        model = _exam_model(all_checks)
        banner = evt_mod.ExamScoreBanner(
            scoring_mode="hybrid",
            scoring_mode_label="综合评分（相似度 + 规则）",
            combined_percent=85,
            similarity_percent=82.5,
            rule_percent=87.5,
            total_deduction_points=12.5,
            violation_count=2,
            pass_count=2,
            unable_count=1,
            needs_review_count=1,
            revoked_count=1,
        )

        # 多动作无 explicit "all" 时自动前置「全部动作」页
        tabs = evt_mod.resolve_exam_action_tabs(
            model,
            [
                evt_mod.ExamActionTab(action="stance", action_label="实战式", final_percent=90.0),
                evt_mod.ExamActionTab(
                    action="front_straight", action_label="前手直拳", final_percent=80.0
                ),
            ],
            score_banner=banner,
        )
        assert [t.action for t in tabs] == ["all", "stance", "front_straight"]
        assert len(evt_mod.filter_exam_checks_by_action(all_checks, tabs[1])) == 2
        assert len(evt_mod.filter_exam_checks_by_action(all_checks, tabs[2])) == 3

        # 三态 + 已改判筛选
        assert evt_mod.filter_exam_checks(all_checks, None, "violation") == [c_viol, c_adj_viol]
        assert evt_mod.filter_exam_checks(all_checks, None, "unable") == [c_unable]
        assert evt_mod.filter_exam_checks(all_checks, None, "pass") == [c_pass, c_revoked]
        assert evt_mod.filter_exam_checks(all_checks, None, "reviewed") == [c_revoked, c_adj_viol]

        # 列表行徽章格式
        assert evt_mod.exam_check_row_values(c_viol, include_action=True) == (
            "[实战式 · 开始实战式] 检查-stance:start:front:elbow",
            "-5分",
            "",
        )
        assert evt_mod.exam_check_row_values(c_unable) == (
            "[动作过程] 检查-front_straight:motion:side:guard",
            "待复核",
            "",
        )
        assert evt_mod.exam_check_row_values(c_revoked)[1:] == ("已撤销", "已撤销")
        assert evt_mod.exam_check_row_values(c_adj_viol)[1:] == ("-7.5分", "考官判违规")

        # 动态复核按钮矩阵
        assert [b[0] for b in evt_mod.exam_review_buttons_for_check(c_viol)] == [
            "撤销扣分（改判通过）",
            "确认违规",
        ]
        assert [b[0] for b in evt_mod.exam_review_buttons_for_check(c_unable)] == [
            "判为违规（补扣分）",
            "判为通过（不扣分）",
        ]
        assert [b[0] for b in evt_mod.exam_review_buttons_for_check(c_pass)] == [
            "补判违规（扣分）",
        ]
        assert [b[0] for b in evt_mod.exam_review_buttons_for_check(c_revoked)] == [
            "补判违规（扣分）",
            "恢复机判",
        ]
        assert [b[0] for b in evt_mod.exam_review_buttons_for_check(c_adj_viol)] == [
            "撤销扣分（改判通过）",
            "确认违规",
            "恢复机判",
        ]


def test_feedback_result_panel_exam_mode_full_workflow_and_practice_roundtrip(
    monkeypatch, tmp_path: Path
):
    mod_names = (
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
    with _stateful_panel_modules(monkeypatch, *mod_names) as (mods, root):
        evt_mod = mods[0]
        panel_mod = mods[-1]

        video_front = _write_test_avi(tmp_path / "front_exam.avi")
        c1 = _exam_check(
            "stance:start:front:elbow",
            action="stance",
            action_label="实战式",
            phase="start",
            phase_label="开始实战式",
            status="violation",
            deduction=5.0,
            applied=5.0,
            evidence_refs=["front:1"],
        )
        c2 = _exam_check(
            "front_straight:motion:side:guard",
            action="front_straight",
            action_label="前手直拳",
            phase="motion",
            phase_label="动作过程",
            status="unable",
            deduction=5.0,
            applied=0.0,
        )
        c3 = _exam_check(
            "front_straight:motion:front:shoulder",
            action="front_straight",
            action_label="前手直拳",
            phase="motion",
            phase_label="动作过程",
            status="pass",
            deduction=5.0,
            applied=0.0,
        )
        c4 = _exam_check(
            "stance:end:front:knee",
            action="stance",
            action_label="实战式",
            phase="end",
            phase_label="结束实战式",
            status="pass",
            review="revoked",
            deduction=5.0,
            applied=0.0,
        )
        model = _exam_model(
            [c1, c2, c3, c4],
            evidence_catalog={
                "front:1": {
                    "id": "front:1",
                    "view": "front",
                    "frame": 1,
                    "timeSeconds": 0.1,
                    "landmarks": [],
                    "validMask": [],
                }
            },
        )
        banner = evt_mod.ExamScoreBanner(
            scoring_mode="hybrid",
            scoring_mode_label="综合评分（相似度 + 规则）",
            combined_percent=88,
            similarity_percent=84.0,
            rule_percent=92.0,
            total_deduction_points=5.0,
            violation_count=1,
            pass_count=2,
            unable_count=1,
            needs_review_count=1,
            revoked_count=1,
            student_class="2026级1班",
            exam_run_id="run_2026_01",
            attempt_index=2,
        )
        tabs = [
            evt_mod.ExamActionTab(
                action="stance",
                action_label="实战式",
                final_percent=91.0,
                similarity_percent=86.0,
                rule_percent=95.0,
                total_deduction_points=5.0,
                violation_count=1,
                pass_count=1,
                unable_count=0,
            ),
            evt_mod.ExamActionTab(
                action="front_straight",
                action_label="前手直拳",
                final_percent=85.0,
                similarity_percent=82.0,
                rule_percent=89.0,
                total_deduction_points=0.0,
                violation_count=0,
                pass_count=1,
                unable_count=1,
            ),
        ]

        review_calls: list[tuple] = []
        back_calls: list[bool] = []
        export_calls: list[bool] = []
        panel = panel_mod.FeedbackResultPanel(root, on_switch_to_preview=lambda: None)
        panel.pack()
        panel.set_exam_result(
            model,
            score_banner=banner,
            action_tabs=tabs,
            on_exam_review=lambda a, cid, v, note: review_calls.append((a, cid, v, note)),
            on_export_html=lambda: export_calls.append(True),
            on_back=lambda: back_calls.append(True),
            video_paths={"front": video_front},
        )

        # 1) 顶部概览与诊断：含成绩数据，严禁出现练习“不打分/不产生扣分”文案
        visible_texts = "\n".join(_walk_texts(panel, only_packed=True))
        assert "综合评分（相似度 + 规则）" in visible_texts
        assert "88 分" in visible_texts
        assert "84.0%" in visible_texts
        assert "92.0%" in visible_texts
        assert "-5 分" in visible_texts
        assert "仅指出动作问题" not in visible_texts
        assert "不打分" not in visible_texts
        diag_text = panel.diagnostics.text.get("1.0", "end")
        assert "不产生扣分" not in diag_text
        assert "无法判断项（unable）不自动扣分" in diag_text

        # 返回成绩表 / 导出 HTML 报告按钮唯一且可用；练习底部按钮已隐藏
        back_btns = _find_buttons(panel, "返回成绩表")
        exp_btns = _find_buttons(panel, "导出 HTML 报告")
        assert len(back_btns) == 1 and len(exp_btns) == 1
        assert "个人历史" not in visible_texts
        assert "再练一次" not in visible_texts
        back_btns[0].invoke()
        exp_btns[0].invoke()
        assert back_calls == [True]
        assert export_calls == [True]

        # 2) 多动作切换条：默认选中全部 (4项)，切到「前手直拳」过滤为 2 项并显示动作子分
        assert panel.action_tab_bar is not None
        assert set(panel.check_tree.get_children()) == {c1.id, c2.id, c3.id, c4.id}
        assert panel.check_tree.item(c1.id, "values")[1] == "-5分"
        assert panel.check_tree.item(c2.id, "values")[1] == "待复核"
        assert panel.check_tree.item(c4.id, "values")[1:] == ("已撤销", "已撤销")

        panel.select_action("front_straight")
        assert set(panel.check_tree.get_children()) == {c2.id, c3.id}
        assert "85.0分" in panel.action_tab_bar.subscore_var.get()

        # 切回全部并测试三态筛选
        panel.select_action("all")
        panel.select_status("unable")
        assert panel.check_tree.get_children() == (c2.id,)
        panel.select_status("reviewed")
        assert panel.check_tree.get_children() == (c4.id,)
        panel.select_status("all")

        # 3) 选中不同状态项：验证动态复核按钮与回调 + 备注输入
        panel.select_check(c1.id)  # violation -> 撤销扣分 / 确认违规 + 可放大看图
        assert list(panel.review_box.exam_buttons) == ["撤销扣分（改判通过）", "确认违规"]
        assert panel.evidence.has_zoomable_frames()
        zoom_win = panel.zoom_evidence("front")
        assert zoom_win is not None and hasattr(zoom_win, "zoom_photo")

        assert panel.review_box.exam_note_entry is not None
        panel.review_box.exam_note_entry.insert(0, "左肘角度达标")
        panel.review_box.exam_buttons["撤销扣分（改判通过）"].invoke()
        assert review_calls[-1] == ("stance", c1.id, "pass", "左肘角度达标")

        panel.select_check(c2.id)  # 切项清空备注框，绝不将 c1 备注串写入 c2
        assert panel.review_box.exam_note_entry.get() == ""
        assert list(panel.review_box.exam_buttons) == ["判为违规（补扣分）", "判为通过（不扣分）"]
        panel.review_box.exam_buttons["判为违规（补扣分）"].invoke()
        assert review_calls[-1] == ("front_straight", c2.id, "violation", "")

        panel.select_check(c3.id)  # pass -> 补判违规
        assert list(panel.review_box.exam_buttons) == ["补判违规（扣分）"]
        panel.review_box.exam_buttons["补判违规（扣分）"].invoke()
        assert review_calls[-1] == ("front_straight", c3.id, "violation", "")

        panel.select_check(c4.id)  # manually reviewed -> 含「恢复机判」且不串写无关备注
        assert "恢复机判" in panel.review_box.exam_buttons
        panel.review_box.exam_buttons["恢复机判"].invoke()
        assert review_calls[-1] == ("stance", c4.id, None, "")

        # 4) 单动作考试不展示多动作切换条
        panel.set_exam_result(
            model,
            score_banner=banner,
            action_tabs=[tabs[0]],
        )
        assert panel.action_tab_bar is None

        # 5) 切回学生练习模式与 clear() 零残留
        from tests.test_feedback_report import make_synthetic_record

        panel.set_record(make_synthetic_record())
        assert panel.mode == "practice"
        assert panel.action_tab_bar is None
        practice_texts = "\n".join(_walk_texts(panel, only_packed=True))
        assert "仅指出动作问题" in practice_texts
        assert "计分模式" not in practice_texts
        assert panel.actions.history_btn.packed
        panel.clear()
        assert panel.check_tree.get_children() == ()
