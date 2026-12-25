# -*- coding: utf-8 -*-
"""侧栏重排、可折叠模板池、文件名展示与作用域滚轮回归测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("tkinter")


def test_format_template_labels_basenames_and_disambiguation():
    from apps.tk.views.template_pool_list import format_template_labels

    unique = [
        Path("/data/templates/front/straight.npz"),
        Path("/data/templates/front/hook.npz"),
    ]
    assert format_template_labels(unique) == ["straight.npz", "hook.npz"]

    dup_parent = [
        Path("/data/class_a/straight.npz"),
        Path("/data/class_b/straight.npz"),
        Path("/data/class_a/low_kick.npz"),
    ]
    assert format_template_labels(dup_parent) == [
        "straight.npz (class_a)",
        "straight.npz (class_b)",
        "low_kick.npz",
    ]

    same_parent_name = [
        Path("/root_a/front/straight.npz"),
        Path("/root_b/front/straight.npz"),
    ]
    labels = format_template_labels(same_parent_name)
    assert len(set(labels)) == 2
    assert "root_a" in labels[0] and "root_b" in labels[1]


def test_recording_panel_collapsible_summary_pools_scrollbars_and_tooltips(tmp_path):
    from tests.tk_app_doubles import build_app, tk_root

    root = tk_root()
    try:
        app = build_app(root)
        win = app.window
        rec = win.recording

        assert not rec.section.is_expanded()
        assert "待机" in rec.section._toggle_btn.cget("text")
        assert "正0/侧0" in rec.section._toggle_btn.cget("text")

        # 添加长路径及同名模板，列表显示可读文件名，pool_paths 返回完整 Path
        p1 = tmp_path / "very_long_folder_alpha_2026" / "straight_punch.npz"
        p2 = tmp_path / "very_long_folder_beta_2026" / "straight_punch.npz"
        p3 = tmp_path / "very_long_folder_gamma_2026" / "side_kick.npz"
        rec.add_pool_path("front", p1)
        rec.add_pool_path("front", p2)
        rec.add_pool_path("side", p3)

        assert rec.pool_paths("front") == [p1, p2]
        assert rec.pool_paths("side") == [p3]
        assert list(rec.pools["front"].get(0, "end")) == [
            "straight_punch.npz (very_long_folder_alpha_2026)",
            "straight_punch.npz (very_long_folder_beta_2026)",
        ]
        assert list(rec.pools["side"].get(0, "end")) == ["side_kick.npz"]
        assert "正2/侧1" in rec.section._toggle_btn.cget("text")

        # 双滚动条已接入 Listbox，悬停可取完整路径
        front_list = rec.pool_lists["front"]
        assert front_list.y_scroll is not None and front_list.x_scroll is not None
        assert front_list.tooltip_text_for_index(0) == str(p1)
        assert front_list.tooltip_text_for_index(1) == str(p2)

        # 展开与收起更新 Canvas scrollregion，且锁定/录制状态在摘要标题中可见
        root.geometry("1100x720")
        root.deiconify()
        root.update()
        collapsed_bbox = win.left_canvas.bbox("all")

        rec.section.toggle()
        root.update()
        expanded_bbox = win.left_canvas.bbox("all")
        assert rec.section.is_expanded()
        assert expanded_bbox[3] > collapsed_bbox[3]

        rec.set_record_text("recording")
        assert "录制中" in rec.section._toggle_btn.cget("text")
        rec.set_manual_locked(True, session_active=True, recording_ready=True)
        assert "已锁定" in rec.section._toggle_btn.cget("text")
        rec.set_manual_locked(False, session_active=True, recording_ready=True)
        assert "录制中" in rec.section._toggle_btn.cget("text")

        # 移除选中项后池路径与计数同步更新，清空时展示空态提示
        rec.pools["side"].selection_set(0)
        rec.remove_selected("side")
        assert rec.pool_paths("side") == []
        assert "正2/侧0" in rec.section._toggle_btn.cget("text")
        assert rec.pool_lists["side"].empty_label.winfo_manager() == "place"

        rec.section.toggle()
        root.update()
        recollapsed_bbox = win.left_canvas.bbox("all")
        assert not rec.section.is_expanded()
        assert recollapsed_bbox[3] < expanded_bbox[3]
    finally:
        root.destroy()


def test_compare_dialog_pool_shows_basenames_returns_full_paths_and_empty_hint(
    monkeypatch, tmp_path
):
    from apps.tk.dispatcher import UiDispatcher
    from apps.tk.views.compare_dialog import CompareDialog
    from tests.tk_app_doubles import tk_root

    root = tk_root()
    try:
        dispatcher = UiDispatcher(root)
        dlg = CompareDialog(root, dispatcher.post)
        assert dlg._pool_list.empty_label.winfo_manager() == "place"

        p1 = tmp_path / "group_one" / "hook.npz"
        p2 = tmp_path / "group_two" / "hook.npz"
        monkeypatch.setattr(
            "apps.tk.views.compare_dialog.usable_template",
            lambda path, existing: (path, False) if path not in existing else (None, False),
        )
        dlg.add_template(str(p1))
        dlg.add_template(str(p2))

        assert dlg.pool_paths() == [str(p1), str(p2)]
        assert list(dlg.template_listbox.get(0, "end")) == [
            "hook.npz (group_one)",
            "hook.npz (group_two)",
        ]
        assert dlg._pool_list.empty_label.winfo_manager() == ""
        assert dlg._pool_list.tooltip_text_for_index(0) == str(p1)
        assert dlg._pool_list.y_scroll is not None and dlg._pool_list.x_scroll is not None

        dlg._clear_templates()
        assert dlg.pool_paths() == []
        assert dlg._pool_list.empty_label.winfo_manager() == "place"
        dlg.close()
    finally:
        root.destroy()


def test_scoped_wheel_survives_rule_thresholds_tab_open_scroll_and_close():
    from tkinter import Toplevel

    from apps.tk.views.rule_thresholds_tab import RuleThresholdsTab
    from tests.tk_app_doubles import build_app, tk_root

    root = tk_root()
    try:
        app = build_app(root)
        win = app.window
        win.recording.section.set_expanded(True)
        win.secondary_section.set_expanded(True)
        root.geometry("1100x720")
        root.deiconify()
        root.update()

        main_scrolls: list[int] = []
        orig_main_scroll = win.left_canvas.yview_scroll

        def spy_main_scroll(units: int, what: str) -> None:
            main_scrolls.append(int(units))
            orig_main_scroll(units, what)

        win.left_canvas.yview_scroll = spy_main_scroll  # type: ignore[method-assign]

        # 打开包含 RuleThresholdsTab 的设置弹窗并滚动
        dlg = Toplevel(root)
        dlg.geometry("760x620")
        tab = RuleThresholdsTab(dlg, dialog_parent=dlg)
        tab.frame.pack(fill="both", expand=True)
        dlg.update()

        tab_scrolls: list[int] = []
        orig_tab_scroll = tab._canvas.yview_scroll

        def spy_tab_scroll(units: int, what: str) -> None:
            tab_scrolls.append(int(units))
            orig_tab_scroll(units, what)

        tab._canvas.yview_scroll = spy_tab_scroll  # type: ignore[method-assign]

        # 在规则参数页签内滚动（Windows MouseWheel 与 Linux Button-4/5）不应串滚主侧栏
        tab._wheel_handler(SimpleNamespace(widget=tab._content, delta=-120, num=None))
        tab._wheel_handler(SimpleNamespace(widget=tab._content, delta=0, num=5))
        tab._wheel_handler(SimpleNamespace(widget=tab._content, delta=0, num=4))
        assert tab_scrolls == [1, 1, -1]
        assert main_scrolls == []

        # 关闭设置弹窗后，主侧栏三种滚轮事件均保持有效
        dlg.destroy()
        root.update()

        win._wheel_handler(SimpleNamespace(widget=win.compare_btn, delta=-120, num=None))
        win._wheel_handler(SimpleNamespace(widget=win.compare_btn, delta=0, num=5))
        win._wheel_handler(SimpleNamespace(widget=win.compare_btn, delta=0, num=4))
        assert main_scrolls == [1, 1, -1]

        # 悬停在右侧预览区不触发左侧栏滚动
        win._wheel_handler(SimpleNamespace(widget=win.preview.frame, delta=-120, num=None))
        assert main_scrolls == [1, 1, -1]
    finally:
        root.destroy()
