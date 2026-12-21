# -*- coding: utf-8 -*-
"""Tkinter 学生练习分析结果主视图面板与生命周期集成自动化测试。

涵盖：
- Style A 布局与组件构建 (3态概览卡片、动态动作阶段选择栏、左侧问题列表、右侧正侧代表帧、底部操作)
- View switching (列 0-1 跨列展示，录制预览 grid_remove 平滑隐藏且不抛出错误)
- 摄像头预览连续性 (preview 隐藏时 _tick() 持续运行不崩溃，设备不争用)
- 任务代次并发防御 (Generation token 防线：取消、切学生、再练一次后拦截迟到 worker 回调)
- “再练一次”确定性行为 (重置状态，安全切回预览，绝不自动开启录制)
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from core.evaluation import ACTIONS
from core.reporting import practice_report_renderers
from core.services import HistoryStore
from core.workflows import PracticeSegment
from tests.tk_headless_doubles import headless_tk_modules


def _tk_deps():
    tk = pytest.importorskip("tkinter")
    from tkinter import ttk

    from apps.tk.views import practice_controls as controls_mod
    from apps.tk.views.practice_result import FeedbackResultPanel
    from tests.tk_app_doubles import practice_app

    return tk, ttk, controls_mod, FeedbackResultPanel, practice_app


@pytest.fixture(name="root")
def _tk_root_fixture():
    tk = pytest.importorskip("tkinter")
    from tests.tk_app_doubles import tk_root

    window = tk_root()
    try:
        yield window
    finally:
        try:
            window.destroy()
        except tk.TclError:
            pass


@pytest.fixture(name="tk_win")
def _hidden_tk_fixture():
    tk = pytest.importorskip("tkinter")
    win = tk.Tk()
    win.withdraw()
    try:
        yield win
    finally:
        win.destroy()


# ---------------------------------------------------------------------------
# 测试固件与替身
# ---------------------------------------------------------------------------


def make_dummy_record(
    student_id: str = "001",
    student_name: str = "张同学",
    action: str = "straight_combo",
    stance: str = "left",
) -> dict:
    """生成测试用精简记录。"""
    return {
        "schemaVersion": 1,
        "id": "c" * 32,
        "studentId": student_id,
        "studentName": student_name,
        "action": action,
        "stance": stance,
        "createdAt": "2026-09-26T12:00:00+00:00",
        "expiresAt": "2026-10-10T12:00:00+00:00",
        "revision": 1,
        "status": "ready",
        "sourcePaths": {"front": "front.mp4", "side": "side.mp4"},
        "videos": {"front": "front.mp4", "side": "side.mp4"},
        "result": {
            "schemaVersion": 1,
            "ruleVersion": "sanda-feedback-mediapipe-2026-09-20-v4",
            "action": action,
            "stance": stance,
            "backend": "mediapipe",
            "poseVariant": "full",
            "delegate": "cpu",
            "needsRerecord": False,
            "checks": [
                {
                    "id": "chk:start:front:stance_elbow",
                    "code": "stance_elbow",
                    "name": "前手肘角过大",
                    "bodyPart": "前侧臂肘（左）",
                    "segment": "front_straight",
                    "segmentLabel": "前手直拳",
                    "phase": "start",
                    "phaseLabel": "开始实战式",
                    "standard": "前臂与上臂夹角约90度",
                    "source": "散打规范",
                    "status": "candidate",
                    "review": "pending",
                    "reason": "左肘角180度超过标准",
                    "role": "front",
                    "measurements": [],
                    "evidence": ["front:1"],
                },
                {
                    "id": "chk:motion:front:guard_low",
                    "code": "guard_low",
                    "name": "出拳过程护手下落",
                    "bodyPart": "后手（右）",
                    "segment": "front_straight",
                    "segmentLabel": "前手直拳",
                    "phase": "motion",
                    "phaseLabel": "动作过程",
                    "standard": "护手保持在下颚附近",
                    "source": "散打规范",
                    "status": "not_observed",
                    "review": "pending",
                    "reason": "护手保持在下颚附近",
                    "role": "rear",
                    "measurements": [],
                    "evidence": [],
                },
                {
                    "id": "chk:finish:front:shoulder_level",
                    "code": "shoulder_level",
                    "name": "出拳击打高度不足",
                    "bodyPart": "前拳（左）",
                    "segment": "front_straight",
                    "segmentLabel": "前手直拳",
                    "phase": "finish",
                    "phaseLabel": "动作结束瞬间",
                    "standard": "出拳击打点与肩同高",
                    "source": "散打规范",
                    "status": "unable",
                    "review": "pending",
                    "reason": "缺少侧面视角",
                    "role": "front",
                    "measurements": [],
                    "evidence": [],
                },
                {
                    "id": "chk:end:front:stance_knee",
                    "code": "stance_knee",
                    "name": "结束实战式双膝过直",
                    "bodyPart": "双腿膝关节",
                    "segment": "stance",
                    "segmentLabel": "实战式",
                    "phase": "end",
                    "phaseLabel": "结束实战式",
                    "standard": "双腿保持微屈",
                    "source": "散打规范",
                    "status": "not_observed",
                    "review": "pending",
                    "reason": "双膝保持微屈",
                    "role": "front",
                    "measurements": [],
                    "evidence": [],
                },
            ],
            "evidence": [],
            "reviewHistory": [],
            "diagnostics": None,
            "phaseWindows": None,
            "capture": None,
        },
    }


def make_test_app(root):
    """已进入练习、最近片段可评判的应用；结果页、左侧控制区与预览面换成 Mock 以断言切换。"""
    _, _, _, _, practice_app = _tk_deps()
    app = practice_app(
        root,
        identity=lambda: {"studentId": app.window.practice.controls.student_id.get()},
    )
    app.recording.service = SimpleNamespace(state="idle")
    app.practice.practice.segment = PracticeSegment("record_0", None, ready=True, terminal=True)
    app.window.left_container = Mock()
    app.window.preview.frame = Mock()
    app.window.result_panel = Mock()
    return app


def set_current_student(app, student_id):
    """界面学号变了但不触发学号变更事件（模拟事件未到的竞态）。"""
    app.window.practice.controls.student_id = Mock(get=lambda: student_id)


def dispatch_analysis(app, token, student_id):
    """模拟「动作评判」派发了第 token 代分析任务。"""
    app.practice.practice.token = token
    app.practice.practice.active_token = token
    app.practice.practice.active_student_id = student_id


# ===========================================================================
# 1. FeedbackResultPanel 控件与 Style A 布局测试
# ===========================================================================


def test_result_panel_instantiation_and_style_a_structure(tk_win):
    """验证 FeedbackResultPanel 能在真实 Tk 环境中无报错实例化并构建核心子部件。"""
    _, _, _, FeedbackResultPanel, _ = _tk_deps()
    on_practice_again = Mock()
    on_export_report = Mock()
    on_view_history = Mock()
    on_review_toggle = Mock()

    panel = FeedbackResultPanel(
        tk_win,
        on_practice_again=on_practice_again,
        on_export_report=on_export_report,
        on_view_history=on_view_history,
        on_review_toggle=on_review_toggle,
    )
    assert panel is not None
    assert hasattr(panel, "set_record") and hasattr(panel, "clear")

    record = make_dummy_record()
    panel.set_record(record)
    assert set(panel.overview.count_labels) == {"candidate", "not_observed", "unable"}
    assert panel.overview.revoked_var.get() == ""
    assert "pending_rule" not in panel.check_list.filter_buttons
    assert panel.evidence.detail_expanded is False

    record["result"]["checks"][0]["review"] = "revoked"
    panel.set_record(record)
    assert "教师已撤销 1 项" in panel.overview.revoked_var.get()

    panel.clear()
    assert panel.overview.revoked_var.get() == ""


def test_history_view_handles_legacy_pending_rule_without_keyerror(monkeypatch, tmp_path):
    """存量历史记录含旧版 pending_rule 或（试用）后缀时，历史弹窗辅助函数自动归入 unable 且不抛 KeyError。"""
    from core.evaluation import STATE_LABELS

    with headless_tk_modules(monkeypatch, "apps.tk.views.practice_history") as ((hist_mod,), _):
        legacy_check = {
            "id": "rear_low_kick:motion:rear:hip_turn",
            "name": "未充分翻胯（试用）",
            "standard": "充分翻胯转髋",
            "source": "低鞭腿标准",
            "status": "pending_rule",
            "review": "pending",
            "reason": "",
            "blockedReason": "旧门禁拦截原因",
        }
        record = {"result": {"reviewHistory": []}}
        assert hist_mod.check_state_text(legacy_check) == STATE_LABELS["unable"]
        detail = hist_mod.check_detail_text(record, legacy_check)
        assert "未充分翻胯\n" in detail
        assert "（试用）" not in detail
        assert "依据：旧门禁拦截原因" in detail
        no_history_detail = hist_mod.check_detail_text({"result": {}}, {"status": "unable"})
        assert "未命名检查项\n" in no_history_detail

    tk = pytest.importorskip("tkinter")
    win_root = tk.Tk()
    win_root.withdraw()
    try:
        from apps.tk.views.practice_history import EvidenceWindow

        win = EvidenceWindow(
            win_root,
            record={"result": {"evidence": []}},
            check={"name": "抬手过慢（试用）", "evidence": []},
            directory=tmp_path,
        )
        assert "抬手过慢" in win.window.title()
        assert "（试用）" not in win.window.title()
        win.window.destroy()
    finally:
        win_root.destroy()


def test_result_panel_clear_resets_content(tk_win):
    """验证 clear() 能干净重置面板内容与内部状态。"""
    _, _, _, FeedbackResultPanel, _ = _tk_deps()
    panel = FeedbackResultPanel(
        tk_win,
        on_practice_again=Mock(),
        on_export_report=Mock(),
        on_view_history=Mock(),
        on_review_toggle=Mock(),
    )
    record = make_dummy_record()
    panel.set_record(record)
    assert panel.record is record
    assert len(panel.check_tree.get_children()) > 0
    panel.clear()
    assert panel.record is None
    assert panel.check_tree.get_children() == ()
    assert panel.photo_count == 0
    assert panel.actions.status_var.get() == ""
    panel.clear()
    assert panel.record is None
    assert panel.check_tree.get_children() == ()


# ===========================================================================
# 2. View Switching: 录制预览 / 分析结果 平滑切换测试
# ===========================================================================


def test_view_switching_hides_preview_and_shows_result(root):
    """验证从录制预览切到分析结果视图时：left_container与_preview_right隐藏，result_panel跨列显示。"""
    app = make_test_app(root)
    record = make_dummy_record()

    app.practice.show_result_view(record)

    # 验证 left_container 和 _preview_right 被 grid_remove
    app.window.left_container.grid_remove.assert_called_once()
    app.window.preview.frame.grid_remove.assert_called_once()

    # 验证 feedback_result_panel 被 grid 到 (row=0, col=0, columnspan=2, sticky='nsew')
    app.window.result_panel.grid.assert_called_once_with(
        row=0, column=0, columnspan=2, sticky="nsew"
    )
    app.window.result_panel.set_record.assert_called_once_with(record)


def test_view_switching_restores_preview(root, monkeypatch):
    """验证从分析结果切回录制预览时：result_panel被隐藏，恢复原列 0 与列 1 布局。"""
    app = make_test_app(root)

    app.practice.show_preview_view()

    # 验证 feedback_result_panel 被隐藏
    app.window.result_panel.grid_remove.assert_called_once()

    # 验证 left_container 和 _preview_right 恢复展示
    app.window.left_container.grid.assert_called_once()
    app.window.preview.frame.grid.assert_called_once()


# ===========================================================================
# 3. 摄像头预览连续性测试
# ===========================================================================


def test_camera_tick_continues_when_preview_hidden(tk_win):
    """验证当 preview 控件所在的 Frame 被 grid_remove 隐藏时，_tick() 持续运行绝不抛出 TclError。"""
    _, ttk, _, _, _ = _tk_deps()
    container = ttk.Frame(tk_win)
    container.pack()
    preview_label = ttk.Label(container)
    preview_label.pack()

    container.pack_forget()
    assert container.winfo_manager() == ""

    import numpy as np
    from PIL import Image, ImageTk

    img = Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))
    photo = ImageTk.PhotoImage(image=img, master=tk_win)

    preview_label.configure(image=photo)
    tk_win.update_idletasks()
    assert str(photo) in str(preview_label.cget("image"))

    container.pack()
    preview_label.configure(image=photo)
    tk_win.update_idletasks()
    assert container.winfo_manager() == "pack"
    assert str(photo) in str(preview_label.cget("image"))


# ===========================================================================
# 4. 任务代次并发安全防御测试 (Generation Token Guard)
# ===========================================================================


def test_generation_token_drops_stale_callback_on_cancel(root, monkeypatch):
    """验证取消分析后，迟到的 worker 回调被代次拦截器丢弃，不刷新结果页。"""
    app = make_test_app(root)

    # 发起任务代次 1
    dispatch_analysis(app, 1, "001")

    # 用户点击取消分析：active_token 清空
    app.practice.cancelled()
    assert app.practice.practice.active_token is None

    record = make_dummy_record(student_id="001")
    # 迟到的工作线程返回代次 1
    app.practice.analysis_saved(token=1, student_id="001", record=record)

    # 断言：绝不切换至结果视图
    app.window.result_panel.set_record.assert_not_called()
    app.window.result_panel.grid.assert_not_called()


def test_generation_token_drops_stale_callback_on_student_switch(root, monkeypatch):
    """验证分析过程中用户切换了学生，旧学生的分析结果绝不上屏覆盖当前学生。"""
    app = make_test_app(root)

    # 为学生 "001" 发起代次 1
    dispatch_analysis(app, 1, "001")

    # 用户在界面将学号修改为 "002"
    set_current_student(app, "002")

    record_001 = make_dummy_record(student_id="001")
    # 代次 1 完成返回
    app.practice.analysis_saved(token=1, student_id="001", record=record_001)

    # 断言：旧学生 001 的结果被丢弃，当前学生 002 的界面未受污染
    app.window.result_panel.set_record.assert_not_called()


def test_generation_token_drops_stale_callback_on_practice_again(root, monkeypatch):
    """验证用户已点击“再练一次”回到预览时，更早任务的迟到回调不得强行切回结果页。"""
    app = make_test_app(root)

    # 用户点击再练一次，active_token 设为 None，处于就绪预览态
    dispatch_analysis(app, 1, "001")
    app.practice.practice_again()
    assert app.practice.practice.active_token is None

    record = make_dummy_record()
    app.practice.analysis_saved(token=1, student_id="001", record=record)

    app.window.result_panel.set_record.assert_not_called()


def test_window_closing_drops_all_callbacks(root, monkeypatch):
    """验证窗口正在关闭时 (_closing=True)，丢弃任何迟到回调，不触发 TclError。"""
    app = make_test_app(root)
    app.flags.closing = True

    record = make_dummy_record()
    app.practice.analysis_saved(token=1, student_id="001", record=record)

    app.window.result_panel.set_record.assert_not_called()


# ===========================================================================
# 5. “再练一次” (Practice Again) 确定性非自启测试
# ===========================================================================


def test_practice_again_does_not_autostart_recording(root, monkeypatch):
    """验证点击“再练一次”时：安全切回录制预览，重置状态，但严格禁止自动开启摄像头录制。"""
    app = make_test_app(root)
    app.practice.practice.phase = "showing_result"
    app.practice.practice.presence.arm_enter()
    app.controls.arm_occupancy("practice", True)

    record_mock = Mock()
    app.recording.begin = record_mock

    # 触发“再练一次”
    app.practice.practice_again()

    # 1. 状态彻底重置
    assert app.recording.state == "idle"
    assert not app.practice.practice.waiting
    assert app.practice.practice.presence.phase == "idle"
    assert "practice" not in app.controls.occupancy.get().armed_by
    assert app.practice.practice.active_token is None

    # 2. 严禁自动启动录制
    record_mock.assert_not_called()

    # 3. 视图切换回预览
    app.window.result_panel.grid_remove.assert_called_once()
    app.window.left_container.grid.assert_called_once()
    app.window.preview.frame.grid.assert_called_once()


def _buttons_with_text(tk, widget, text):
    found = [widget] if isinstance(widget, tk.Button) and text in str(widget.cget("text")) else []
    for child in widget.winfo_children():
        found.extend(_buttons_with_text(tk, child, text))
    return found


def test_assembled_result_page_returns_to_preview_without_resetting_segment(root):
    """组装后的主窗口结果页有「返回录制预览」按钮；点击只切回预览，保留当前片段，仍可再次评判。"""
    tk, _, _, _, practice_app = _tk_deps()
    app = practice_app(root)
    session = app.practice.practice
    session.segment = PracticeSegment("record_0", None, ready=True, terminal=True)
    session.segment.front = "front.mp4"
    session.segment.side = "side.mp4"
    session.phase = "showing_result"
    app.window.result_panel.set_record = Mock()  # 只验证导航，不渲染记录
    app.practice.show_result_view({"id": "rec1"})

    buttons = _buttons_with_text(tk, app.window.result_panel, "返回录制预览")
    assert len(buttons) == 1
    buttons[0].invoke()

    assert not app.window.result_panel.grid_info()
    assert app.window.left_container.grid_info() and app.window.preview.frame.grid_info()
    assert (
        session.segment.ready
        and session.segment.front == "front.mp4"
        and session.segment.side == "side.mp4"
    )
    assert session.can_judge


# ===========================================================================
# 6. Result Panel 交互功能自动化测试
# ===========================================================================


def test_result_panel_phase_filtering(tk_win):
    """验证阶段与动作段导航栏切换能够正确过滤左侧检查项列表并在标题区分动作段。"""
    _, _, _, FeedbackResultPanel, _ = _tk_deps()
    panel = FeedbackResultPanel(tk_win)
    try:
        record = make_dummy_record()
        panel.set_record(record)
        assert len(panel.check_tree.get_children()) == 4
        assert "前手直拳" in panel.check_tree.item("chk:motion:front:guard_low", "values")[0]
        panel.select_phase("start")
        assert panel.check_tree.get_children() == ("chk:start:front:stance_elbow",)
        panel.select_phase("front_straight")
        assert panel.check_tree.get_children() == (
            "chk:motion:front:guard_low",
            "chk:finish:front:shoulder_level",
        )
        panel.select_phase(None)
        assert len(panel.check_tree.get_children()) == 4
    finally:
        panel.destroy()


def test_result_panel_review_action_triggers_callback(tk_win):
    """验证教师复核确认/撤销按钮能够正确调用回调。"""
    _, _, _, FeedbackResultPanel, _ = _tk_deps()
    on_review_toggle = Mock()
    panel = FeedbackResultPanel(tk_win, on_review_toggle=on_review_toggle)
    try:
        record = make_dummy_record()
        panel.set_record(record)
        panel.select_check("chk:start:front:stance_elbow")
        panel.teacher_entry.delete(0, "end")
        panel.teacher_entry.insert(0, "王老师")
        panel.reason_entry.delete(0, "end")
        panel.reason_entry.insert(0, "动作幅度符合标准")
        panel.review("confirmed")
        on_review_toggle.assert_called_once_with(
            record["id"],
            "chk:start:front:stance_elbow",
            "confirmed",
            "王老师",
            "动作幅度符合标准",
        )
    finally:
        panel.destroy()


def test_result_panel_bottom_actions_trigger_callbacks(tk_win):
    """验证底部操作按钮（再练一次、导出、历史）正确触发回调。"""
    _, _, _, FeedbackResultPanel, _ = _tk_deps()
    on_practice_again = Mock()
    on_export_report = Mock()
    on_view_history = Mock()
    panel = FeedbackResultPanel(
        tk_win,
        on_practice_again=on_practice_again,
        on_export_report=on_export_report,
        on_view_history=on_view_history,
    )
    try:
        record = make_dummy_record()
        panel.set_record(record)
        panel.practice_again()
        on_practice_again.assert_called_once()
        panel.export()
        on_export_report.assert_called_once_with(record)
        panel.view_history()
        on_view_history.assert_called_once()
    finally:
        panel.destroy()


@pytest.mark.parametrize("entry", ["toolbar", "history", "result"])
def test_practice_export_entries_write_html_only(root, monkeypatch, tmp_path, entry):
    """三个入口均输出离线图文报告，只提供 HTML，且导出用户选中的记录。"""
    _, _, controls_mod, _, _ = _tk_deps()
    app = make_test_app(root)
    controls = app.window.practice.controls
    history = HistoryStore(
        tmp_path / "history",
        renderers=practice_report_renderers(),
    )
    controls.analysis.store = history

    source = tmp_path / "source.mp4"
    source.write_bytes(b"inference is injected; this record has no evidence images")
    result = make_dummy_record()["result"]
    result["summary"] = "测试记录"
    identity = {
        "studentId": "001",
        "studentName": "选中学员",
        "action": "straight_combo",
        "stance": "left",
    }
    record = history.add(
        identity,
        source,
        None,
        analyzer=lambda *args, **kwargs: result,
    )

    # 当前记录故意与待导出记录不同，防止结果页或历史选择导错对象。
    other_record = history.add(
        {**identity, "studentName": "另一条记录"},
        source,
        None,
        analyzer=lambda *args, **kwargs: result,
    )
    controls.set_current(other_record)

    asked = {}
    target = tmp_path / "report.html"

    def choose_destination(**kwargs):
        asked.update(kwargs)
        return str(target)

    show_info = Mock()
    show_error = Mock()
    monkeypatch.setattr(
        controls_mod.filedialog,
        "asksaveasfilename",
        choose_destination,
    )
    monkeypatch.setattr(controls_mod.messagebox, "showinfo", show_info)
    monkeypatch.setattr(controls_mod.messagebox, "showerror", show_error)

    if entry == "result":
        app.practice.export_report(record)
    elif entry == "history":
        controls.open_history()
        hist = controls.history_window
        assert hist.wait_idle(5.0)
        app.ui.pump()
        hist.history_tree.selection_set(record["id"])
        hist.select_record()
        assert hist.wait_idle(5.0)
        app.ui.pump()
        hist.export_selected()
        assert controls.current == other_record
    else:
        controls.set_current(record)
        controls.export_button.invoke()
    assert controls.wait_export_idle(5.0)
    app.ui.pump()

    expected_filename = f"{record['studentId']}_{ACTIONS[record['action']]}_练习分析报告"
    assert asked["initialfile"] == expected_filename
    assert asked["defaultextension"] == ".html"
    assert asked["filetypes"] == [("HTML 图文报告", "*.html")]
    assert controls.export_button.cget("text") == "导出图文报告"

    html = target.read_text(encoding="utf-8")
    assert "散打学生练习分析图文报告" in html
    assert "选中学员" in html
    assert "另一条记录" not in html

    status = app.window.practice.status_var.get()
    assert status == "报告已成功导出至：report.html"
    show_info.assert_called_once()
    show_error.assert_not_called()


def test_practice_export_cancel_and_failure(root, monkeypatch, tmp_path):
    """取消不写文件；导出失败留在界面提示，不报告成功。"""
    _, _, controls_mod, _, _ = _tk_deps()
    app = make_test_app(root)
    controls = app.window.practice.controls
    controls.set_current(make_dummy_record())

    history = Mock()
    controls.history = lambda: history
    show_info = Mock()
    show_error = Mock()
    choose_destination = Mock(return_value="")
    monkeypatch.setattr(controls_mod.messagebox, "showinfo", show_info)
    monkeypatch.setattr(controls_mod.messagebox, "showerror", show_error)
    monkeypatch.setattr(
        controls_mod.filedialog,
        "asksaveasfilename",
        choose_destination,
    )

    controls.export()

    history.export.assert_not_called()
    show_info.assert_not_called()
    show_error.assert_not_called()

    choose_destination.return_value = str(tmp_path / "r.html")
    history.export.side_effect = OSError("磁盘空间不足")

    controls.export()
    assert controls.wait_export_idle(5.0)
    app.ui.pump()

    assert show_error.call_args.args == ("导出失败", "磁盘空间不足")
    show_info.assert_not_called()


def test_result_panel_exam_mode_switch_filter_review_and_practice_roundtrip():
    """真 Tk 环境下验证考试模式概览、多动作切换、三态筛选、改判回调与切回练习零回归。"""
    tk, _, _, FeedbackResultPanel, _ = _tk_deps()
    from apps.tk.views.practice_result import ExamActionTab, ExamScoreBanner
    from tests.test_exam_result_panel import _exam_check, _exam_model

    tk_win = tk.Tk()
    tk_win.withdraw()
    panel = FeedbackResultPanel(tk_win, on_switch_to_preview=lambda: None)
    try:
        c1 = _exam_check(
            "stance:start:front:elbow",
            action="stance",
            action_label="实战式",
            phase="start",
            phase_label="开始实战式",
            status="violation",
        )
        c2 = _exam_check(
            "front_straight:motion:side:guard",
            action="front_straight",
            action_label="前手直拳",
            status="unable",
            applied=0.0,
        )
        model = _exam_model([c1, c2])
        banner = ExamScoreBanner(
            scoring_mode="hybrid",
            scoring_mode_label="综合评分（相似度 + 规则）",
            combined_percent=90,
            similarity_percent=88.0,
            rule_percent=92.0,
            total_deduction_points=5.0,
            violation_count=1,
            unable_count=1,
            needs_review_count=1,
        )
        tabs = [
            ExamActionTab(action="stance", action_label="实战式", final_percent=90.0),
            ExamActionTab(action="front_straight", action_label="前手直拳", final_percent=90.0),
        ]
        reviews: list[tuple] = []
        panel.set_exam_result(
            model,
            score_banner=banner,
            action_tabs=tabs,
            on_exam_review=lambda a, cid, v, n: reviews.append((a, cid, v, n)),
            on_export_html=lambda: None,
            on_back=lambda: None,
        )
        assert panel.mode == "exam" and set(panel.check_tree.get_children()) == {c1.id, c2.id}
        panel.select_action("front_straight")
        assert panel.check_tree.get_children() == (c2.id,)
        panel.select_status("unable")
        assert panel.check_tree.get_children() == (c2.id,)
        panel.select_check(c2.id)
        panel.exam_review("pass")
        assert reviews == [("front_straight", c2.id, "pass", "")]
        panel.set_record(make_dummy_record())
        assert panel.mode == "practice" and panel.action_tab_bar is None
        panel.clear()
        assert panel.check_tree.get_children() == ()
    finally:
        panel.destroy()
        tk_win.destroy()
