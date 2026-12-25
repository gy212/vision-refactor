# -*- coding: utf-8 -*-
"""结果页响应式折行、多行标签流、诊断只读滚动、作用域滚轮路由、单实例放大与解码失败提示回归测试。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from core.media import video_source as vs_mod
from core.reporting import PhaseTimelineItem, build_report_model, evidence as report_ev_mod
from tests.test_exam_result_panel import _exam_check, _exam_model
from tests.test_feedback_result_panel import make_dummy_record
from tests.test_result_frame_batching import _make_record, _write_colored_avi


@pytest.fixture(name="tk_root")
def _tk_root_fixture() -> Iterator[tuple[Any, Any]]:
    tk = pytest.importorskip("tkinter")
    root = tk.Tk()
    root.geometry("1100x720")
    root.update_idletasks()
    try:
        yield tk, root
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass


def _make_six_action_tabs():
    from apps.tk.views.practice_result import ExamActionTab

    specs = (
        ("stance", "实战式", 92.0),
        ("front_straight", "前手直拳", 88.5),
        ("rear_straight", "后手直拳", 86.0),
        ("front_hook", "前手摆拳", 84.5),
        ("rear_hook", "后手摆拳", 81.0),
        ("rear_low_kick", "后腿低鞭腿", 79.5),
    )
    return [
        ExamActionTab(
            action=act,
            action_label=label,
            final_percent=score,
            similarity_percent=score,
            rule_percent=score,
            total_deduction_points=5.0,
            violation_count=1,
            pass_count=2,
            unable_count=0,
        )
        for act, label, score in specs
    ]


def _make_six_phases() -> list[PhaseTimelineItem]:
    titles = (
        ("stance", "start", "开始实战式"),
        ("front_straight", "motion", "前手直拳过程"),
        ("front_straight", "finish", "前手直拳结束"),
        ("rear_straight", "motion", "后手直拳过程"),
        ("step_footwork", "motion", "上步步法衔接"),
        ("stance", "end", "结束实战式"),
    )
    return [
        PhaseTimelineItem(
            segment=seg,
            phase=ph,
            title=title,
            time_range_text=f"{idx}.00s ～ {idx}.50s",
            start_seconds=float(idx),
            end_seconds=idx + 0.5,
            candidate_count=1 if idx % 2 == 0 else 0,
            unable_count=0,
            not_observed_count=1,
        )
        for idx, (seg, ph, title) in enumerate(titles)
    ]


def test_exam_mode_1100x720_responsive_wraplength_and_wrapping_bars(
    tk_root: tuple[Any, Any],
) -> None:
    """1100x720 考试模式（470px 左栏开启）下头部、横幅、证据区动态折行，多动作/多阶段自动换行且可点击。"""
    tk, root = tk_root
    from apps.tk.views.practice_result import FeedbackResultPanel

    outer = tk.Frame(root)
    outer.pack(fill="both", expand=True)
    outer.columnconfigure(0, weight=0)
    outer.columnconfigure(1, weight=1)
    outer.rowconfigure(0, weight=1)

    sidebar = tk.Frame(outer, width=470)
    sidebar.grid(row=0, column=0, sticky="ns")
    sidebar.grid_propagate(False)

    panel = FeedbackResultPanel(outer)
    panel.grid(row=0, column=1, sticky="nsew")
    try:
        checks = [
            _exam_check(
                f"{tab.action}:motion:front:c{idx}",
                action=tab.action,
                action_label=tab.action_label,
                status="violation" if idx % 2 == 0 else "unable",
            )
            for idx, tab in enumerate(_make_six_action_tabs())
        ]
        model = _exam_model(checks)
        model.phases[:] = _make_six_phases()
        panel.set_exam_result(model, action_tabs=_make_six_action_tabs())
        panel.evidence.detail_var.set("详细测量数据：" + "左肘角 142.3°（超过上限 135°）；" * 8)
        panel.evidence.detail_toggle_btn.pack(anchor="w")
        panel.evidence.toggle_details()
        root.update()
        root.update_idletasks()

        # HeaderCard 与 HeadlineBanner 的 wraplength 均受容器实时宽度约束，不再硬编码 850
        header_w = panel.header.frame.winfo_width()
        assert header_w > 200
        assert 120 <= int(panel.header.meta_label.cget("wraplength")) <= header_w
        assert 120 <= int(panel.header.sub_label.cget("wraplength")) <= header_w

        headline_w = panel.headline.frame.winfo_width()
        assert 120 <= int(panel.headline.title_label.cget("wraplength")) <= headline_w
        assert 120 <= int(panel.headline.sub_label.cget("wraplength")) <= headline_w
        assert int(panel.headline.sub_label.cget("wraplength")) < 700

        # EvidenceView 标签 wraplength 适配窄列，不再硬编码 480/468
        ev_w = panel.evidence.frame.winfo_width()
        assert ev_w > 150
        assert int(panel.evidence.name_label.cget("wraplength")) <= ev_w
        assert int(panel.evidence.standard_label.cget("wraplength")) <= ev_w
        assert int(panel.evidence.reason_label.cget("wraplength")) <= ev_w
        assert int(panel.evidence.detail_label.cget("wraplength")) <= ev_w

        # ActionTabBar（7 个按钮：全部 + 6 动作）与 PhaseBar（7 个按钮：全部 + 6 阶段）自动折行并全部可点击
        assert panel.action_tab_bar is not None
        tab_ys = {btn.winfo_y() for btn in panel.action_tab_bar.buttons.values()}
        assert len(tab_ys) >= 2
        tab_avail = panel.action_tab_bar.buttons_frame.winfo_width()
        for btn in panel.action_tab_bar.buttons.values():
            assert btn.winfo_x() + btn.winfo_reqwidth() <= tab_avail + 4

        panel.action_tab_bar.buttons["rear_low_kick"].invoke()
        assert panel._selected_action == "rear_low_kick"

        # 切回全部后验证 6+ 阶段按钮折行且末项可点击
        panel.select_action("all")
        panel.phase_bar.render(_make_six_phases(), len(checks), None)
        root.update()
        phase_btns = panel.phase_bar.buttons_frame.winfo_children()
        assert len(phase_btns) == 7
        phase_ys = {btn.winfo_y() for btn in phase_btns}
        assert len(phase_ys) >= 2
        phase_btns[-1].invoke()
        assert panel._phase == "end"
    finally:
        panel.destroy()


def test_diagnostics_accordion_readonly_scrollbar_and_scroll(tk_root: tuple[Any, Any]) -> None:
    """诊断折叠区带垂直滚动条、外部只读防误改、支持选中复制且可平滑滚动到末行。"""
    _tk, root = tk_root
    from apps.tk.views.practice_result.diagnostics import DiagnosticsAccordion

    acc = DiagnosticsAccordion(root)
    model = build_report_model(make_dummy_record())
    acc.show(model, mode="exam")
    acc.toggle()
    root.update()

    assert acc.scrollbar is not None
    assert acc.text.cget("state") == "disabled"
    before = acc.text.get("1.0", "end")

    # 模拟键盘尝试写入，disabled 状态下内容不变
    acc.text.focus_set()
    acc.text.insert("1.0", "ILLEGAL_EDIT")
    assert acc.text.get("1.0", "end") == before

    # 支持文本选中
    acc.text.tag_add("sel", "1.0", "1.6")
    assert acc.text.get("sel.first", "sel.last") == before[:6]

    # 填充超过 9 行内容验证可滚动
    acc._set_text("\n".join(f"诊断行 {i}" for i in range(40)))
    assert acc.text.cget("state") == "disabled"
    root.update()
    lo0, hi0 = acc.text.yview()
    assert hi0 < 1.0
    acc.text.yview_scroll(5, "units")
    lo1, _hi1 = acc.text.yview()
    assert lo1 > lo0


def test_scoped_scroll_routing_normalizes_deltas_and_yields_to_nested_and_sidebar(
    tk_root: tuple[Any, Any],
) -> None:
    """作用域滚轮路由归一化触控板与 Linux 按键增量，不劫持嵌套树/诊断框且与主窗侧栏独立。"""
    _tk, root = tk_root
    from apps.tk.views.main_window import MainWindow
    from apps.tk.views.practice_result.scroll_routing import wheel_scroll_units

    assert wheel_scroll_units(SimpleNamespace(delta=120)) == -1
    assert wheel_scroll_units(SimpleNamespace(delta=-120)) == 1
    assert wheel_scroll_units(SimpleNamespace(delta=30)) == -1
    assert wheel_scroll_units(SimpleNamespace(delta=-45)) == 1
    assert wheel_scroll_units(SimpleNamespace(delta=0, num=4)) == -1
    assert wheel_scroll_units(SimpleNamespace(delta=0, num=5)) == 1

    win = MainWindow(root, post=lambda cb: cb(), templates=((), ()))
    try:
        # 严禁再注册全局 bind_all("<MouseWheel>")
        assert not root.bind_all("<MouseWheel>")

        panel = win.result_panel
        panel.set_record(make_dummy_record())
        root.update()

        panel_calls: list[tuple[int, str]] = []
        sidebar_calls: list[tuple[int, str]] = []
        panel._scroll_canvas.yview_scroll = lambda u, what: panel_calls.append((u, what))
        win.left_canvas.yview_scroll = lambda u, what: sidebar_calls.append((u, what))

        # 1) 在结果页普通标签上滚轮（含触控板细增量与 X11 Button-5）-> 只滚结果页
        assert (
            panel._scroll.handle_wheel(SimpleNamespace(widget=panel.header.meta_label, delta=-40))
            == "break"
        )
        assert (
            panel._scroll.handle_wheel(
                SimpleNamespace(widget=panel.header.meta_label, delta=0, num=5)
            )
            == "break"
        )
        assert panel_calls == [(1, "units"), (1, "units")]
        assert sidebar_calls == []

        # 2) 在 CheckList.tree 与 DiagnosticsAccordion.text 上滚轮 -> 让权，不滚结果页外层画布
        assert (
            panel._scroll.handle_wheel(SimpleNamespace(widget=panel.check_list.tree, delta=-120))
            is None
        )
        assert (
            panel._scroll.handle_wheel(SimpleNamespace(widget=panel.diagnostics.text, delta=-120))
            is None
        )
        assert len(panel_calls) == 2

        # 3) 在主窗侧栏内滚轮 -> 只滚侧栏，不滚结果页
        assert (
            win._handle_sidebar_wheel(SimpleNamespace(widget=win.compare_btn, delta=30)) == "break"
        )
        assert (
            win._handle_sidebar_wheel(SimpleNamespace(widget=win.compare_btn, delta=0, num=5))
            == "break"
        )
        assert sidebar_calls == [(-1, "units"), (1, "units")]
        assert len(panel_calls) == 2

        # 4) 跨区域事件（结果页控件传入侧栏处理器，或侧栏控件传入结果页处理器）互不串扰
        assert (
            win._handle_sidebar_wheel(SimpleNamespace(widget=panel.header.meta_label, delta=-120))
            is None
        )
        assert (
            panel._scroll.handle_wheel(SimpleNamespace(widget=win.compare_btn, delta=-120)) is None
        )
        assert len(panel_calls) == 2 and len(sidebar_calls) == 2
    finally:
        win.result_panel.destroy()


def test_practice_and_exam_zoom_affordances_single_instance_escape_and_screen_bounds(
    tk_root: tuple[Any, Any], tmp_path: Path
) -> None:
    """练考双模式均提供手型光标、点击提示与放大按钮；同视角单实例复聚焦、Escape 关闭且不超屏幕。"""
    _tk, root = tk_root
    from apps.tk.views.practice_result import FeedbackResultPanel
    from apps.tk.views.practice_result.evidence_zoom import EvidenceZoomWindows

    front_avi = _write_colored_avi(tmp_path / "front.avi", frames=3, size=(160, 120), base_b=60)
    rec = _make_record(
        "a" * 32, "S1", [("candidate", "k0", 0, None, [11])], videos={"front": "front.avi"}
    )
    panel = FeedbackResultPanel(root)
    try:
        panel.set_record(rec, record_dir=tmp_path)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        root.update()

        # 练习模式：缩略图 hand2 光标 + 放大提示 + ReviewBox 放大按钮可用
        front_box = panel.evidence.boxes["front"]
        assert front_box.image_label.cget("cursor") == "hand2"
        assert "放大" in front_box.hint_var.get()
        assert panel.review_box.zoom_btn is not None

        w1 = panel.zoom_evidence("front")
        assert w1 is not None and panel.evidence.zoom_window_count == 1
        # 重复放大同一视角复用现有窗口而非重复创建
        w2 = panel.zoom_evidence("front")
        assert w2 is w1 and panel.evidence.zoom_window_count == 1

        # 按 <Escape> 关闭放大窗并释放图片引用
        w1.event_generate("<Escape>")
        root.update()
        assert panel.evidence.zoom_window_count == 0
        assert w1.zoom_photo is None

        # 切入考试模式后缩略图光标与放大按钮同样可用
        model = _exam_model(
            [
                _exam_check(
                    "stance:motion:front:k0",
                    action="stance",
                    action_label="实战式",
                    evidence_refs=["front:0"],
                )
            ],
            evidence_catalog={
                "front:0": {
                    "id": "front:0",
                    "view": "front",
                    "frame": 0,
                    "timeSeconds": 0.0,
                    "landmarks": [],
                    "validMask": [],
                }
            },
        )
        panel.set_exam_result(model, video_paths={"front": front_avi}, video_dir=tmp_path)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        root.update()
        assert panel.evidence.boxes["front"].image_label.cget("cursor") == "hand2"
        assert panel.review_box.zoom_btn is not None

        # 超大原图按可用屏幕边界缩放，不超出屏幕尺寸
        zoom_mgr = EvidenceZoomWindows()
        huge = np.full((2400, 3200, 3), 120, dtype=np.uint8)
        zwin = zoom_mgr.open(root, "超大图测试", huge, view_key="huge")
        try:
            assert zwin.zoom_photo.width() <= root.winfo_screenwidth()
            assert zwin.zoom_photo.height() <= root.winfo_screenheight()
        finally:
            zoom_mgr.close_all()
    finally:
        panel.destroy()


def test_evicted_async_zoom_decode_failure_notifies_user(
    tk_root: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """原帧被驱逐且异步放大解码失败时，FeedbackResultPanel 向用户弹出明确提示而非静默吞错。"""
    _tk, root = tk_root
    from apps.tk.views.practice_result import panel as panel_mod

    fv = _write_colored_avi(tmp_path / "front.avi", frames=4, size=(120, 100), base_b=30, step_b=30)
    specs = [("candidate", f"k{i}", i, None, [11]) for i in range(3)]
    rec = _make_record("b" * 32, "SZ", specs, videos={"front": "front.avi"})
    messages: list[str] = []
    monkeypatch.setattr(panel_mod.messagebox, "showinfo", lambda _t, m, **_kw: messages.append(m))

    fail_decode = [False]
    orig_iter = vs_mod.iter_frames_at

    def wrapped_iter(path: Any, indices: Any, *, cancel: Any = None):
        if fail_decode[0]:
            return
        yield from orig_iter(Path(path), list(indices), cancel=cancel)

    monkeypatch.setattr(vs_mod, "iter_frames_at", wrapped_iter)
    monkeypatch.setattr(report_ev_mod, "iter_frames_at", wrapped_iter)

    panel = panel_mod.FeedbackResultPanel(root)
    try:
        # 缩小原帧缓存预算，令第 0 帧在切项后被驱逐
        panel.evidence.close()
        panel.evidence = panel_mod.EvidenceView(
            panel.evidence.frame.master,
            raw_cache_budget_bytes=100 * 120 * 3,
            on_zoom_error=panel._on_zoom_error,
        )
        panel.set_record(rec, record_dir=tmp_path)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        root.update()
        ids = panel.check_tree.get_children()
        panel.select_check(ids[1])
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        root.update()
        # 切回第 0 项（缩略图命中 photo_cache，但 raw_bgr 已被预算驱逐）
        panel.select_check(ids[0])
        root.update()
        assert panel.evidence.boxes["front"].photo is not None

        # 触发异步回读放大并注入解码失败 -> 用户收到清晰提示，不打开空窗
        fail_decode[0] = True
        assert panel.zoom_evidence("front") is None
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        root.update()
        assert panel.evidence.zoom_window_count == 0
        assert len(messages) == 1
        assert "无法解码" in messages[0]
        assert fv.exists()
    finally:
        panel.destroy()
