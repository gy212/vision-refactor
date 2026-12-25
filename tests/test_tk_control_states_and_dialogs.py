# -*- coding: utf-8 -*-
"""桌面控件状态、空表占位、共享检查项范围与弹窗行为回归测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from apps.tk.controllers.exam_rules import exam_button_states
from apps.tk.controllers.practice_checks import checks_summary_text
from core.media import PRIMARY, SECONDARY
from core.workflows import ExamCandidate, ExamResultRow


def _make_tk_root():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:  # pragma: no cover - 无显示环境
        pytest.skip(f"Tk 不可用：{exc}")
    root.withdraw()
    return root


def _state(widget) -> str:
    return str(widget.cget("state"))


def test_exam_button_states_respects_selected_row_openable() -> None:
    """未评分行选中时禁用查看详情与单人 HTML 导出；未传参数时保持向后兼容。"""
    compat = exam_button_states(
        "completed",
        has_roster=True,
        has_selected_row=True,
        has_scorebook=True,
        can_resume=False,
    )
    assert compat["open_detail"] is True
    assert compat["export_html"] is True

    unscored = exam_button_states(
        "completed",
        has_roster=True,
        has_selected_row=True,
        has_scorebook=True,
        can_resume=False,
        selected_row_openable=False,
    )
    assert unscored["open_detail"] is False
    assert unscored["export_html"] is False
    assert unscored["retest"] is True

    starting_unscored = exam_button_states(
        "ready",
        has_roster=True,
        has_selected_row=True,
        has_scorebook=True,
        can_resume=False,
        starting=True,
        selected_row_openable=False,
    )
    assert starting_unscored["open_detail"] is False
    assert starting_unscored["export_html"] is False

    scored = exam_button_states(
        "completed",
        has_roster=True,
        has_selected_row=True,
        has_scorebook=True,
        can_resume=False,
        selected_row_openable=True,
    )
    assert scored["open_detail"] is True
    assert scored["export_html"] is True


def test_checks_summary_text_mentions_both_practice_and_exam() -> None:
    practice_text = checks_summary_text(10, 12, show_deductions=False)
    exam_text = checks_summary_text(10, 12, show_deductions=True)
    assert "练习动作" in practice_text and "考试" in practice_text
    assert "练习" in exam_text and "考试" in exam_text


def test_preview_surface_syncs_hints_and_cursors_across_states() -> None:
    root = _make_tk_root()
    from apps.tk.views.preview_surface import PreviewSurface

    try:
        surface = PreviewSurface(root)
        # 1. 空闲态：无旋转提示，无手形光标
        assert str(surface._hint_labels[PRIMARY].cget("text")) == ""
        assert str(surface.primary_canvas.cget("cursor")) == ""
        assert str(surface._hint_labels[SECONDARY].cget("text")) == ""
        assert str(surface.labels[SECONDARY].cget("cursor")) == ""

        # 2. 进入 ROI 编辑态：显示黄框编辑提示，不显示旋转提示
        surface.set_roi_editable(True)
        roi_hint = str(surface._hint_labels[PRIMARY].cget("text"))
        assert "拖动黄框" in roi_hint and "暂不旋转" in roi_hint
        assert str(surface.primary_canvas.cget("cursor")) == "crosshair"

        # 3. 退出 ROI 编辑态但仍无帧：恢复空闲无提示与默认光标
        surface.set_roi_editable(False)
        assert str(surface._hint_labels[PRIMARY].cget("text")) == ""
        assert str(surface.primary_canvas.cget("cursor")) == ""

        # 4. 显示双摄实时帧：两路显示旋转提示与手形光标
        surface.set_dual_visible(True)
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        surface.show({PRIMARY: img, SECONDARY: img}, {PRIMARY: (16, 16), SECONDARY: (16, 16)})
        primary_rotate_hint = str(surface._hint_labels[PRIMARY].cget("text"))
        secondary_rotate_hint = str(surface._hint_labels[SECONDARY].cget("text"))
        assert "点击画面" in primary_rotate_hint and "90°" in primary_rotate_hint
        assert str(surface.primary_canvas.cget("cursor")) == "hand2"
        assert "点击画面" in secondary_rotate_hint and "90°" in secondary_rotate_hint
        assert str(surface.labels[SECONDARY].cget("cursor")) == "hand2"

        # 5. 有帧期间进入 ROI 编辑态：主摄切换为黄框提示，退出后恢复旋转提示
        surface.set_roi_editable(True)
        assert str(surface._hint_labels[PRIMARY].cget("text")) == roi_hint
        surface.set_roi_editable(False)
        assert str(surface._hint_labels[PRIMARY].cget("text")) == primary_rotate_hint
        assert str(surface.primary_canvas.cget("cursor")) == "hand2"

        # 6. clear 后回到空闲态
        surface.clear()
        assert str(surface._hint_labels[PRIMARY].cget("text")) == ""
        assert str(surface.primary_canvas.cget("cursor")) == ""
        assert str(surface._hint_labels[SECONDARY].cget("text")) == ""
        assert str(surface.labels[SECONDARY].cget("cursor")) == ""
    finally:
        root.destroy()


def test_exam_workspace_panel_disables_unscored_row_actions_and_shows_empty_overlay() -> None:
    root = _make_tk_root()
    from apps.tk.views.exam_workspace.panel import ExamWorkspacePanel

    try:
        panel = ExamWorkspacePanel(root, root=root)
        panel.connect()
        assert panel.run.empty_overlay.visible is True

        pending_row = ExamResultRow(
            candidate=ExamCandidate(1, "S001", "甲"),
            row_id="r1",
            status="pending",
        )
        scored_row = ExamResultRow(
            candidate=ExamCandidate(2, "S002", "乙"),
            row_id="r2",
            status="completed",
            combined_percent=88.0,
        )
        panel.set_rows([pending_row, scored_row], has_scorebook=True)
        panel.set_phase("completed", has_scorebook=True)
        assert panel.run.empty_overlay.visible is False

        panel.select_row("r1")
        assert panel.run.selected_row_openable() is False
        assert _state(panel.run.buttons["open_detail"]) == "disabled"
        assert _state(panel.run.buttons["export_html"]) == "disabled"

        panel.select_row("r2")
        assert panel.run.selected_row_openable() is True
        assert _state(panel.run.buttons["open_detail"]) == "normal"
        assert _state(panel.run.buttons["export_html"]) == "normal"

        panel.set_rows([], has_scorebook=False)
        assert panel.run.empty_overlay.visible is True
    finally:
        root.destroy()


def test_exam_history_dialog_empty_overlay() -> None:
    root = _make_tk_root()
    from apps.tk import UiDispatcher
    from apps.tk.views.exam_workspace.history_dialog import ExamHistoryDialog

    dispatcher = UiDispatcher(root)
    try:
        dlg = ExamHistoryDialog(root, post=dispatcher.post, sessions=[])
        assert dlg.wait_idle(2.0)
        dispatcher.pump()
        assert dlg.empty_overlay.visible is True
        dlg.close()

        dlg2 = ExamHistoryDialog(
            root,
            post=dispatcher.post,
            sessions=[
                {
                    "run_dir": Path("/tmp/exam_1"),
                    "run_id": "exam_1",
                    "phase": "completed",
                    "completed_count": 1,
                    "total_count": 1,
                    "can_resume": False,
                }
            ],
        )
        assert dlg2.wait_idle(2.0)
        dispatcher.pump()
        assert dlg2.empty_overlay.visible is False
        dlg2.close()
    finally:
        dispatcher.destroy()
        root.destroy()


def test_practice_history_evidence_button_and_empty_overlays(tmp_path: Path) -> None:
    root = _make_tk_root()
    from apps.tk import UiDispatcher
    from apps.tk.views.practice_controls import PracticeControls
    from core.reporting import practice_report_renderers
    from core.services import HistoryStore

    dispatcher = UiDispatcher(root)
    controls = PracticeControls(
        root,
        root=root,
        post=dispatcher.post,
        set_busy=lambda _b: None,
        show_result=lambda _t: None,
        set_status=lambda _t: None,
        can_analyze=lambda: True,
    )
    controls.analysis.store = HistoryStore(
        tmp_path / "history", renderers=practice_report_renderers()
    )
    controls.student_id.set("001")
    try:
        controls.open_history()
        win = controls.history_window
        assert win is not None and win.wait_idle(2.0)
        dispatcher.pump()
        assert _state(win.evidence_button) == "disabled"
        assert win.history_empty.visible is True
        assert win.check_empty.visible is True

        sample_record = {
            "id": "rec-1",
            "studentId": "001",
            "studentName": "甲",
            "action": "stance",
            "stance": "left",
            "createdAt": "2026-12-01T10:00:00+00:00",
            "result": {
                "summary": "测试摘要",
                "evidence": [
                    {
                        "id": "front:12",
                        "view": "front",
                        "frame": 12,
                        "timeS": 0.4,
                    }
                ],
                "checks": [
                    {
                        "id": "chk-with-ev",
                        "segment": "stance",
                        "segmentLabel": "实战式",
                        "phase": "start",
                        "phaseLabel": "开始",
                        "bodyPart": "护架",
                        "name": "双手护头",
                        "status": "candidate",
                        "reason": "偏低",
                        "evidence": ["front:12"],
                    },
                    {
                        "id": "chk-empty-ev",
                        "segment": "stance",
                        "segmentLabel": "实战式",
                        "phase": "start",
                        "phaseLabel": "开始",
                        "bodyPart": "步法",
                        "name": "两脚开立",
                        "status": "candidate",
                        "reason": "无证据列表",
                        "evidence": [],
                    },
                    {
                        "id": "chk-missing-ref",
                        "segment": "stance",
                        "segmentLabel": "实战式",
                        "phase": "start",
                        "phaseLabel": "开始",
                        "bodyPart": "躯干",
                        "name": "身体直立",
                        "status": "candidate",
                        "reason": "引用不在目录中",
                        "evidence": ["front:99"],
                    },
                ],
            },
        }
        win._apply_list_loaded(
            SimpleNamespace(
                student_id="001",
                prev_record_id=None,
                prev_check_id=None,
                fallback_record_id="rec-1",
            ),
            [sample_record],
        )
        assert win.history_empty.visible is False
        assert win.check_empty.visible is False
        assert _state(win.evidence_button) == "disabled"
        assert _state(win.confirm_button) == "disabled"
        assert _state(win.revoke_button) == "disabled"

        # 1. 有可用证据引用：查看证据与复核按钮均启用
        win.check_tree.selection_set("chk-with-ev")
        win.select_check()
        assert _state(win.evidence_button) == "normal"
        assert _state(win.confirm_button) == "normal"
        assert _state(win.revoke_button) == "normal"

        # 2. 空证据列表：禁用查看证据，保留独立可用的复核操作
        win.check_tree.selection_set("chk-empty-ev")
        win.select_check()
        assert _state(win.evidence_button) == "disabled"
        assert _state(win.confirm_button) == "normal"
        assert _state(win.revoke_button) == "normal"

        # 3. 证据引用缺失于 evidenceCatalog：同样禁用查看证据，复核仍可用
        win.check_tree.selection_set("chk-missing-ref")
        win.select_check()
        assert _state(win.evidence_button) == "disabled"
        assert _state(win.confirm_button) == "normal"
        assert _state(win.revoke_button) == "normal"

        # 4. 重新选中有可用证据的检查项：查看证据按钮恢复启用
        win.check_tree.selection_set("chk-with-ev")
        win.select_check()
        assert _state(win.evidence_button) == "normal"

        # 5. 清空选中项：所有检查项操作禁用
        win.check_tree.selection_set(())
        win.select_check()
        assert _state(win.evidence_button) == "disabled"
        assert _state(win.confirm_button) == "disabled"
        assert _state(win.revoke_button) == "disabled"
    finally:
        controls.close()
        controls.wait_background_idle(2.0)
        dispatcher.destroy()
        root.destroy()


def test_practice_video_import_dialog_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    root = _make_tk_root()
    import apps.tk.views.practice_import_dialog as import_mod
    from apps.tk.views.practice_import_dialog import PracticeVideoImportDialog

    confirmed: list[tuple[Path | None, Path | None]] = []
    closed: list[bool] = []
    try:
        dlg = PracticeVideoImportDialog(
            root,
            on_confirm=lambda f, s: confirmed.append((f, s)),
            on_close=lambda: closed.append(True),
        )
        assert _state(dlg.start_btn) == "disabled"
        assert dlg.confirm() is False

        monkeypatch.setattr(import_mod.filedialog, "askopenfilename", lambda **_k: "/tmp/front.mp4")
        dlg.choose_front()
        assert dlg.front_var.get() == "/tmp/front.mp4"
        assert _state(dlg.start_btn) == "normal"

        dlg.clear_front()
        assert dlg.front_var.get() == ""
        assert _state(dlg.start_btn) == "disabled"

        monkeypatch.setattr(import_mod.filedialog, "askopenfilename", lambda **_k: "/tmp/side.mp4")
        dlg.choose_side()
        assert _state(dlg.start_btn) == "normal"
        assert dlg.confirm() is True
        assert not dlg.is_open()
        assert confirmed == [(None, Path("/tmp/side.mp4"))]
        assert closed == [True]
    finally:
        root.destroy()


def _wait_analysis_done(controls, dispatcher, *, timeout: float = 5.0) -> None:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        dispatcher.pump()
        if not controls.busy and controls.wait_background_idle(0.05):
            dispatcher.pump()
            if not controls.busy:
                return
        time.sleep(0.01)
    raise AssertionError("分析任务未在预期时间内结束")


def test_practice_import_invalidates_on_student_action_stance_switch_and_preserves_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """开窗后换人、改姓名/动作/站架会关闭旧导入窗并作废选择；重开后仅写入目标学员历史。"""
    root = _make_tk_root()
    import apps.tk.views.practice_controls as controls_mod
    from apps.tk import UiDispatcher
    from apps.tk.views.practice_controls import PracticeControls
    from core.evaluation import ACTIONS, STANCES
    from core.reporting import practice_report_renderers
    from core.services import HistoryStore

    warnings: list[tuple[str, str]] = []
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        controls_mod.messagebox,
        "showwarning",
        lambda title, msg, **_k: warnings.append((title, msg)),
    )
    monkeypatch.setattr(
        controls_mod.messagebox,
        "showerror",
        lambda title, msg, **_k: errors.append((title, msg)),
    )

    dispatcher = UiDispatcher(root)
    store = HistoryStore(tmp_path / "history", renderers=practice_report_renderers())
    controls = PracticeControls(
        root,
        root=root,
        post=dispatcher.post,
        set_busy=lambda _b: None,
        show_result=lambda _t: None,
        set_status=lambda _t: None,
        can_analyze=lambda: True,
    )
    controls.analysis.store = store

    def _fake_analyzer(_model_label: str, *, action: str | None = None, stance: str = "left"):
        def _run(act: str, st: str, front: Path | None, side: Path | None, **_k: object) -> dict:
            return {
                "summary": f"{act}/{st}",
                "checks": [],
                "videosUsed": {
                    "front": front.name if front else None,
                    "side": side.name if side else None,
                },
            }

        return _run

    monkeypatch.setattr(controls.analysis, "analyzer", _fake_analyzer)

    vid_a_front = tmp_path / "studentA_front.mp4"
    vid_a_side = tmp_path / "studentA_side.mp4"
    vid_b = tmp_path / "studentB.avi"
    vid_a_front.write_bytes(b"fake-front-a")
    vid_a_side.write_bytes(b"fake-side-a")
    vid_b.write_bytes(b"fake-front-b")

    try:
        # 1. 001/A 以实战式左架打开导入窗并选片
        controls.student_id.set("001")
        controls.student_name.set("A")
        controls.action.set(ACTIONS["stance"])
        controls.stance.set(STANCES["left"])
        controls.import_video()
        old_dlg = controls.import_dialog
        assert old_dlg is not None and old_dlg.is_open()
        old_dlg.front_var.set(str(vid_a_front))

        # 2. 切换为 002/B、组合拳右架：旧导入窗自动关闭并作废，确认旧窗不写入任何历史
        controls.student_id.set("002")
        assert not old_dlg.is_open()
        assert controls.import_dialog is None
        assert old_dlg.confirm() is False
        controls.student_name.set("B")
        controls.action.set(ACTIONS["straight_combo"])
        controls.stance.set(STANCES["right"])
        assert store.list("001") == []
        assert store.list("002") == []

        # 3. 同一人变更姓名、动作、实战式均会关闭旧导入窗
        for field_var, new_val in (
            (controls.student_name, "B2"),
            (controls.action, ACTIONS["stance"]),
            (controls.stance, STANCES["left"]),
        ):
            controls.import_video()
            dlg_tmp = controls.import_dialog
            assert dlg_tmp is not None and dlg_tmp.is_open()
            dlg_tmp.front_var.set(str(vid_b))
            field_var.set(new_val)
            assert not dlg_tmp.is_open()
            assert controls.import_dialog is None
            assert dlg_tmp.confirm() is False

        # 4. 恢复 002/B、组合拳右架，重新打开导入窗并单路导入 B 的视频：仅写入 002 历史
        controls.student_name.set("B")
        controls.action.set(ACTIONS["straight_combo"])
        controls.stance.set(STANCES["right"])
        controls.import_video()
        dlg_b = controls.import_dialog
        assert dlg_b is not None and dlg_b.is_open()
        assert dlg_b.front_var.get() == "" and dlg_b.side_var.get() == ""
        dlg_b.front_var.set(str(vid_b))
        assert dlg_b.confirm() is True
        _wait_analysis_done(controls, dispatcher)

        hist_001 = store.list("001")
        hist_002 = store.list("002")
        assert hist_001 == []
        assert len(hist_002) == 1
        rec_b = hist_002[0]
        assert rec_b["studentId"] == "002"
        assert rec_b["studentName"] == "B"
        assert rec_b["action"] == "straight_combo"
        assert rec_b["stance"] == "right"
        assert rec_b["sourcePaths"] == {"front": str(vid_b.resolve())}

        # 5. 切回 001/A 做正常双路导入：仅在 001 历史留下双路视频与身份
        controls.student_id.set("001")
        controls.student_name.set("A")
        controls.action.set(ACTIONS["stance"])
        controls.stance.set(STANCES["left"])
        controls.import_video()
        dlg_a = controls.import_dialog
        assert dlg_a is not None and dlg_a.is_open()
        dlg_a.front_var.set(str(vid_a_front))
        dlg_a.side_var.set(str(vid_a_side))
        assert dlg_a.confirm() is True
        _wait_analysis_done(controls, dispatcher)

        hist_001 = store.list("001")
        hist_002 = store.list("002")
        assert len(hist_001) == 1
        assert len(hist_002) == 1
        rec_a = hist_001[0]
        assert rec_a["studentId"] == "001"
        assert rec_a["studentName"] == "A"
        assert rec_a["action"] == "stance"
        assert rec_a["stance"] == "left"
        assert rec_a["sourcePaths"] == {
            "front": str(vid_a_front.resolve()),
            "side": str(vid_a_side.resolve()),
        }

        # 6. 确认前校验防线：即使旧窗未提前关闭，确认前重新核验身份仍会拒绝静默转写并提示
        controls.import_video()
        dlg_stale = controls.import_dialog
        assert dlg_stale is not None and dlg_stale.is_open()
        dlg_stale.front_var.set(str(vid_b))
        with monkeypatch.context() as mp:
            mp.setattr(controls, "_close_import_dialog", lambda: None)
            controls.student_id.set("002")
        assert dlg_stale.is_open()
        assert dlg_stale.confirm() is True
        assert warnings and "已变化" in warnings[-1][1]
        assert len(store.list("001")) == 1
        assert len(store.list("002")) == 1

        # 模拟打开弹窗后禁用全部检查项，再点确认应拦截并报错，不写入历史
        controls.import_video()
        dlg_checks = controls.import_dialog
        assert dlg_checks is not None and dlg_checks.is_open()
        dlg_checks.front_var.set(str(vid_b))
        monkeypatch.setattr(
            controls_mod,
            "validate_action_checks",
            lambda _a, _s: (_ for _ in ()).throw(ValueError("当前动作没有启用检查项")),
        )
        assert dlg_checks.confirm() is True
        assert errors and "没有启用检查项" in errors[-1][1]
        assert len(store.list("002")) == 1
    finally:
        controls.close()
        controls.wait_background_idle(2.0)
        dispatcher.destroy()
        root.destroy()


def test_compare_dialog_cleans_row_frames_and_keeps_raw_text_readonly() -> None:
    root = _make_tk_root()
    from apps.tk.views.compare_dialog import CompareDialog

    try:
        dlg = CompareDialog(root, lambda cb: cb())
        assert str(dlg.start_btn.cget("text")) == "开始分析"
        assert _state(dlg.raw_text) == "disabled"

        dlg.set_raw('{"ok": true}')
        assert _state(dlg.raw_text) == "disabled"
        assert dlg.raw_text.get("1.0", "end").strip() == '{"ok": true}'

        dlg.show_scores([("直拳", 0.9), ("摆拳", 0.6)], "round 1")
        assert len(dlg._action_frame.winfo_children()) == 2

        dlg.show_scores([("低鞭腿", 0.8)], "round 2")
        assert len(dlg._action_frame.winfo_children()) == 1

        dlg.reset_scores()
        assert len(dlg._action_frame.winfo_children()) == 0
        dlg.close()
    finally:
        root.destroy()


def test_settings_dialog_benchmark_button_and_app_wiring() -> None:
    root = _make_tk_root()
    from apps.tk.views.settings_dialog import SettingsDialog
    from tests.tk_app_doubles import build_app

    try:
        dlg_no_cb = SettingsDialog(root, lambda cb: cb())
        assert str(dlg_no_cb.benchmark_btn.cget("text")) == "录制性能测试…"
        assert _state(dlg_no_cb.benchmark_btn) == "disabled"
        dlg_no_cb.close()

        opened: list[bool] = []
        dlg = SettingsDialog(root, lambda cb: cb(), on_open_benchmark=lambda: opened.append(True))
        assert _state(dlg.benchmark_btn) == "normal"
        dlg._open_benchmark()
        assert opened == [True]
        dlg.close()
        dlg._open_benchmark()
        assert opened == [True]

        app = build_app(root)
        bench_calls: list[bool] = []
        app.open_benchmark = lambda: bench_calls.append(True)
        app.open_settings()
        settings_dlg = app._dialogs["settings"]
        assert _state(settings_dlg.benchmark_btn) == "normal"
        settings_dlg._open_benchmark()
        assert bench_calls == [True]
        settings_dlg.close()
    finally:
        root.destroy()
