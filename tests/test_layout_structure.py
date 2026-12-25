# -*- coding: utf-8 -*-
"""控制区布局结构断言单元测试。

本文件在**真实 Tk 控件树**上断言左侧控制区的布局结构：
  1. ``controls_inner`` 顶层分区顺序为
     [Primary Labelframe(主要操作), Status Labelframe(状态),
      Recording Frame(可折叠录制与模板), Separator, Secondary Frame(可折叠次要选项)]。
  2. Primary_Controls 按垂直顺序排列核心控件：
     camera_combo → model_combo → start_btn → compare_btn → exam_btn → student_practice_btn，
     且均为 Primary Labelframe 的后代。
  3. 1100x720 启动时，摄像头选择、三大模式入口按钮与 StatusPanel 主状态均位于可视折叠线以上。
  4. Separator 位于 Recording 与 Secondary 之间；Secondary 默认折叠且包含 workers_spin。
  5. 切换学生练习 / 考试模式并退出后，主侧栏分区顺序完整恢复。
  6. Sanity：root.minsize() == (800, 600)。

无显示环境（无 DISPLAY / TclError）时整体 ``pytest.skip``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def app():
    """构造隐藏的 Tk root 与 App；无显示环境时 skip。"""
    from tests.tk_app_doubles import build_app, tk_root

    root = tk_root()
    application = build_app(root)
    root.update_idletasks()
    try:
        yield application
    finally:
        root.destroy()


def _is_descendant(widget, ancestor) -> bool:
    """判断 widget 是否为 ancestor 的后代（含自身）。"""
    w = widget
    while w is not None:
        if w is ancestor:
            return True
        parent_name = w.winfo_parent()
        if not parent_name:
            return False
        w = w.nametowidget(parent_name)
    return False


def test_controls_inner_section_order(app):
    """controls_inner 顶层分区顺序：Primary → Status → Recording → Separator → Secondary。"""
    from tkinter import ttk

    slaves = app.window.controls_inner.pack_slaves()

    assert len(slaves) >= 5, f"顶层分区数量不足：{slaves}"
    assert slaves[0] is app.window.primary
    assert isinstance(slaves[0], ttk.Labelframe)
    assert slaves[0].cget("text") == "主要操作"

    assert slaves[1] is app.window.status.frame
    assert isinstance(slaves[1], ttk.Labelframe)
    assert slaves[1].cget("text") == "状态"

    assert slaves[2] is app.window.recording.frame
    assert slaves[3] is app.window.primary_secondary_separator
    assert isinstance(slaves[3], ttk.Separator)
    assert slaves[4] is app.window.secondary_block


def test_primary_controls_in_vertical_order_and_above_fold_at_1100x720(app):
    """核心入口按垂直顺序排列，且在 1100x720 启动时全部位于可视折叠线以上。"""
    app.root.geometry("1100x720")
    app.root.deiconify()
    app.root.update()

    ordered = [
        app.window.capture.camera_combo,
        app.window.capture.camera_combo_2,
        app.window.capture.model_combo,
        app.window.capture.start_btn,
        app.window.compare_btn,
        app.window.exam_btn,
        app.window.student_practice_btn,
    ]
    for widget in ordered:
        assert _is_descendant(widget, app.window.primary), f"{widget} 不是 Primary 组后代"

    ys = [w.winfo_rooty() for w in ordered]
    for prev, cur in zip(ys, ys[1:]):
        assert prev < cur, f"核心控件垂直顺序不满足严格递增：{ys}"

    canvas = app.window.left_canvas
    canvas_top = canvas.winfo_rooty()
    canvas_bottom = canvas_top + canvas.winfo_height()
    assert canvas.winfo_height() > 0

    for widget in (
        app.window.capture.camera_combo,
        app.window.capture.camera_combo_2,
        app.window.compare_btn,
        app.window.exam_btn,
        app.window.student_practice_btn,
        app.window.status.frame,
    ):
        bottom = widget.winfo_rooty() + widget.winfo_height()
        assert bottom <= canvas_bottom, (
            f"控件 {widget} 底部 {bottom} 超出 1100x720 侧栏可视底边 {canvas_bottom}"
        )


def test_separator_and_collapsible_sections_default_collapsed(app):
    """录制区与次要选项默认折叠，分隔线位于两者之间，workers_spin 为 Secondary 后代。"""
    app.root.update_idletasks()

    assert not app.window.recording.section.is_expanded()
    assert not app.window.secondary_section.is_expanded()
    assert not app.window.status.detail_section.is_expanded()

    slaves = app.window.controls_inner.pack_slaves()
    assert slaves[3] is app.window.primary_secondary_separator
    assert app.window.secondary_block.winfo_rooty() > app.window.primary.winfo_rooty()
    assert _is_descendant(app.window.capture.workers_spin, app.window.secondary_block)


def test_mode_switch_restores_sidebar_section_order(app):
    """切换学生练习与考试模式并退出后，侧栏分区顺序与启动一致。"""
    expected = list(app.window.controls_inner.pack_slaves())

    app.window.show_practice(True)
    assert app.window.recording.frame not in app.window.controls_inner.pack_slaves()
    assert app.window.secondary_block not in app.window.controls_inner.pack_slaves()
    app.window.show_practice(False)
    assert list(app.window.controls_inner.pack_slaves()) == expected

    app.window.show_exam(True)
    assert app.window.recording.frame not in app.window.controls_inner.pack_slaves()
    app.window.show_exam(False)
    assert list(app.window.controls_inner.pack_slaves()) == expected


def test_minsize_sanity(app):
    """Sanity：root.minsize() == (800, 600)。"""
    assert tuple(app.root.minsize()) == (800, 600)
