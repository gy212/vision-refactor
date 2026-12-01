# -*- coding: utf-8 -*-
"""主窗内嵌考试工作台视图、中文状态映射、按钮状态机、成绩表行格式化、历史弹窗与录制面板锁控测试（兼容无头 WSL）。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from core.evaluation import ACTIONS, ExamScoringConfig
from core.workflows import ExamCandidate, ExamResultRow, ExamSession

from apps.tk.controllers.exam_rules import (
    EXAM_PHASE_LABELS,
    EXAM_ROW_STATUS_LABELS,
    exam_button_states,
    exam_start_guard,
    format_score_table_row,
    phase_label,
    row_status_label,
    scoring_mode_label,
)
from tests.tk_headless_doubles import FakeWidget, HeadlessTclError


class _StatefulTreeview(FakeWidget):
    """支持表行插入/更新/移位/删除与选中的无头 Treeview 替身。"""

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

    def item(self, iid: str, option: str | None = None, **kw: Any) -> Any:
        if kw and iid in self.rows:
            self.rows[iid].update(kw)
            return None
        row = self.rows[iid]
        return row[option] if option else row

    def move(self, iid: str, _parent: str, _index: str) -> None:
        if iid in self.row_order:
            self.row_order.remove(iid)
            self.row_order.append(iid)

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


def _write_tpl(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        features=np.zeros((5, 22, 2), np.float32),
        meta=np.array({"pose_variant": "heavy", "feature_layout": "pose33_v3"}, dtype=object),
    )
    return path


def test_chinese_phase_status_labels_and_start_guard() -> None:
    expected_phases = {
        "idle": "未开始",
        "ready": "就绪",
        "calling": "叫号中",
        "wait_enter": "等待进框",
        "recording": "录制中",
        "finishing": "收尾评分",
        "paused": "已暂停",
        "completed": "已完成",
        "aborted": "已中止",
    }
    assert EXAM_PHASE_LABELS == expected_phases
    for key, zh in expected_phases.items():
        assert phase_label(key) == zh
        assert zh != key

    for status in (
        "pending",
        "recording",
        "processing",
        "completed",
        "skipped",
        "failed",
        "superseded",
        "cancelled",
    ):
        assert status in EXAM_ROW_STATUS_LABELS
        assert row_status_label(status) != status

    assert scoring_mode_label("rules_only") == "纯规则扣分"
    assert "模板" in scoring_mode_label("hybrid")

    sess = ExamSession()
    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")
    assert exam_start_guard(sess, cfg) == ["请先导入考生名单"]

    sess.load_roster([ExamCandidate(1, "S1", "甲")])
    assert exam_start_guard(sess, cfg) == []

    sess.phase = "aborted"
    assert exam_start_guard(sess, cfg, can_resume=False)
    assert exam_start_guard(sess, cfg, can_resume=True) == []


def test_exam_button_states_matrix_across_all_phases() -> None:
    # 1. idle 无名单：只能导名单/开历史/改配置/调黄框
    s_idle = exam_button_states(
        "idle", has_roster=False, has_selected_row=False, has_scorebook=False, can_resume=False
    )
    assert s_idle["start"] is False
    assert s_idle["edit_config"] is True
    assert s_idle["import_roster"] is True
    assert s_idle["open_history"] is True
    assert s_idle["edit_roi"] is True
    assert s_idle["abort"] is False
    assert s_idle["export_excel"] is False

    # 2. ready 有名单无台账：可开考，不可导出/重考
    s_ready = exam_button_states(
        "ready", has_roster=True, has_selected_row=True, has_scorebook=False, can_resume=False
    )
    assert s_ready["start"] is True
    assert s_ready["retest"] is False
    assert s_ready["edit_config"] is True

    # 3. calling / wait_enter：锁定配置、名单、历史、黄框；允许暂停、跳过、中止、重考(当前)
    for p in ("calling", "wait_enter"):
        st = exam_button_states(
            p, has_roster=True, has_selected_row=False, has_scorebook=True, can_resume=False
        )
        assert st["start"] is False
        assert st["pause"] is True
        assert st["resume"] is False
        assert st["skip"] is True
        assert st["force_finish"] is False
        assert st["abort"] is True
        assert st["retest"] is True
        assert st["edit_config"] is False
        assert st["import_roster"] is False
        assert st["open_history"] is False
        assert st["edit_roi"] is False

    # 4. recording：额外允许 force_finish
    s_rec = exam_button_states(
        "recording", has_roster=True, has_selected_row=False, has_scorebook=True, can_resume=False
    )
    assert s_rec["force_finish"] is True
    assert s_rec["pause"] is True
    assert s_rec["skip"] is True
    assert s_rec["edit_config"] is False

    # 5. finishing：只允许中止和导出，暂停/跳过/强制结束/重考关闭
    s_fin = exam_button_states(
        "finishing", has_roster=True, has_selected_row=False, has_scorebook=True, can_resume=False
    )
    assert s_fin["pause"] is False
    assert s_fin["skip"] is False
    assert s_fin["force_finish"] is False
    assert s_fin["retest"] is False
    assert s_fin["abort"] is True
    assert s_fin["edit_config"] is False

    # 6. paused：允许继续与中止，不可重复暂停或跳过
    s_paused = exam_button_states(
        "paused", has_roster=True, has_selected_row=False, has_scorebook=True, can_resume=False
    )
    assert s_paused["resume"] is True
    assert s_paused["pause"] is False
    assert s_paused["skip"] is False
    assert s_paused["abort"] is True
    assert s_paused["edit_config"] is False

    # 7. completed：解锁配置/名单，选中行可重考/看详情/导出 HTML
    s_done = exam_button_states(
        "completed", has_roster=True, has_selected_row=True, has_scorebook=True, can_resume=False
    )
    assert s_done["start"] is False
    assert s_done["edit_config"] is True
    assert s_done["retest"] is True
    assert s_done["open_detail"] is True
    assert s_done["export_html"] is True
    assert s_done["export_batch_html"] is True

    # 8. aborted + can_resume=True：允许点击继续续考
    s_resumable = exam_button_states(
        "aborted", has_roster=True, has_selected_row=False, has_scorebook=True, can_resume=True
    )
    assert s_resumable["start"] is True
    assert s_resumable["edit_config"] is True

    with pytest.raises(ValueError, match="未知考试阶段"):
        exam_button_states(
            "bad_phase",
            has_roster=True,
            has_selected_row=False,
            has_scorebook=False,
            can_resume=False,
        )


def test_format_score_table_row_supports_v1_and_v2_fields() -> None:
    # 旧版 ExamResultRow
    v1_row = ExamResultRow(
        candidate=ExamCandidate(1, "2026001", "张三", note="备考"),
        status="completed",
        combined_percent=88,
    )
    assert format_score_table_row(v1_row) == (
        "1",
        "2026001",
        "张三",
        "已完成",
        "—",
        "—",
        "—",
        "88分",
        "备考",
    )

    # v2 混合模式含违规与待复核、第 2 次尝试
    v2_row = SimpleNamespace(
        candidate=ExamCandidate(2, "2026002", "李四"),
        status="completed",
        scoring_mode="hybrid",
        similarity_score=0.84,
        rule_score=0.90,
        violation_count=2,
        needs_review_count=1,
        total_deduction_points=10.0,
        combined_percent=88,
        attempt_index=2,
        is_scoring_row=True,
    )
    assert format_score_table_row(v2_row) == (
        "2",
        "2026002",
        "李四",
        "已完成",
        "84.0%",
        "90.0分",
        "2违(-10分) · 1待复核",
        "88分",
        "第2次",
    )

    # 纯规则模式 + 全通过
    rules_row = SimpleNamespace(
        candidate=ExamCandidate(3, "2026003", "王五"),
        status="completed",
        scoring_mode="rules_only",
        similarity_score=None,
        rule_score=1.0,
        violation_count=0,
        needs_review_count=0,
        total_deduction_points=0.0,
        combined_percent=100,
        attempt_index=1,
        is_scoring_row=True,
    )
    assert format_score_table_row(rules_row)[4:8] == ("免模板", "100.0分", "全通过", "100分")

    # 仅模板模式 + 被重考覆盖
    tpl_row = SimpleNamespace(
        candidate=ExamCandidate(4, "2026004", "赵六"),
        status="superseded",
        scoring_mode="template_only",
        similarity_score=0.76,
        rule_score=None,
        combined_percent=76,
        attempt_index=1,
        is_scoring_row=False,
    )
    assert format_score_table_row(tpl_row)[3:] == (
        "已覆盖",
        "76.0%",
        "免规则",
        "免规则",
        "76分",
        "已覆盖",
    )


def test_exam_workspace_panel_setup_run_lock_and_double_click_headless(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    mod_names = (
        "apps.tk.views.widgets",
        "apps.tk.views.exam_workspace.setup_section",
        "apps.tk.views.exam_workspace.run_section",
        "apps.tk.views.exam_workspace.panel",
    )
    with headless_tk.modules(*mod_names) as (
        (widgets_mod, setup_mod, run_mod, panel_mod),
        tcl_error,
    ):
        tree_cls = lambda master=None, **kw: _StatefulTreeview(master, tcl_error=tcl_error, **kw)
        headless_tk.patch_widgets(
            widgets_mod,
            setup_mod,
            run_mod,
            panel_mod,
            tcl_error=tcl_error,
            ttk_overrides={"Treeview": tree_cls},
        )
        errors: list[str] = []
        monkeypatch.setattr(setup_mod.messagebox, "showerror", lambda _t, m, **_k: errors.append(m))

        root = headless_tk.widget(tcl_error=tcl_error)
        panel = panel_mod.ExamWorkspacePanel(root, root=root)
        assert len(panel.setup.action_checks) == len(ACTIONS)

        # 注册回调并验证设置区配置交互
        events: list[tuple[Any, ...]] = []
        panel.connect(
            on_config_changed=lambda c: events.append(
                ("cfg", c.actions, c.scoring_mode, c.similarity_weight)
            ),
            on_toggle_roi=lambda on: events.append(("roi_edit", on)),
            on_open_detail=lambda idx: events.append(("detail", idx)),
            on_export_html=lambda idx: events.append(("export_html", idx)),
            on_validate=lambda _c: [],
        )

        # 单动作 + 纯规则 -> 免模板提示 & 仅渲染该动作模板行
        panel.set_config(ExamScoringConfig(actions=("stance",), scoring_mode="rules_only"))
        assert list(panel.setup.binding_rows) == ["stance"]
        assert "免绑定模板" in panel.setup.template_hint_var.get()
        assert str(panel.setup.sim_entry.cget("state")) == "disabled"

        # 切换到 hybrid：权重输入开放，调整相似度自动联动规则占比保持和 100%
        panel.setup.scoring_mode_var.set("hybrid")
        panel.setup.mode_radios["hybrid"].command()
        assert str(panel.setup.sim_entry.cget("state")) == "normal"
        panel.setup.set_similarity_percent(30)
        assert panel.setup.rule_pct_var.get() == "70"
        panel.setup.set_rule_percent(55)
        assert panel.setup.sim_pct_var.get() == "45"

        # 绑定无效与有效模板，并测试清除与高级节拍/ROI 回调
        bad_tpl = tmp_path / "missing.npz"
        assert panel.setup.bind_template_path("stance", "front", bad_tpl) is False
        assert errors and "不存在" in errors[-1]
        good_tpl = _write_tpl(tmp_path / "stance_front.npz")
        assert panel.setup.bind_template_path("stance", "front", good_tpl) is True
        assert "stance_front.npz" in panel.setup.binding_rows["stance"]["front_var"].get()
        panel.setup.clear_template_binding("stance", "front")
        assert "未绑定" in panel.setup.binding_rows["stance"]["front_var"].get()
        assert panel.setup.bind_template_path("stance", "front", good_tpl) is True

        panel.set_rules_summary(["stance:start:front:stance_elbow"], 6.0, {"x": 8.0})
        assert "默认扣6分" in str(panel.setup.rules_btn.cget("text"))
        panel.set_roi((0.1, 0.2, 0.8, 0.9))
        assert "0.10, 0.20" in panel.setup.roi_summary_var.get()
        panel.setup.validate_btn.command()
        assert "满足开考条件" in panel.setup.validation_var.get()
        panel.setup.apply_advanced_btn.command()
        panel.setup.reset_timing_btn.command()

        # 开启黄框编辑并在考中锁定时自动关闭且禁用配置控件
        panel.setup.toggle_roi_edit()
        assert ("roi_edit", True) in events
        assert str(panel.setup.roi_toggle_btn.cget("text")) == "完成黄框框选"

        # 运行区：导入两行，1 行已完成、1 行待考；双击待考不触发，双击已完成触发 on_open_detail(0)
        panel.switch_tab("run")
        assert panel.active_tab == "run"
        panel.set_session_banner("当前场次：20261201_01")
        row_done = SimpleNamespace(
            row_id="S1#1@1",
            candidate=ExamCandidate(1, "S1", "张三"),
            status="completed",
            scoring_mode="hybrid",
            similarity_score=0.88,
            rule_score=0.95,
            violation_count=1,
            needs_review_count=0,
            total_deduction_points=5.0,
            combined_percent=92,
            attempt_index=1,
            is_scoring_row=True,
        )
        row_wait = ExamResultRow(candidate=ExamCandidate(2, "S2", "李四"), status="pending")
        panel.set_rows([row_done, row_wait], has_scorebook=True)
        assert panel.run.tree.get_children() == ("S1#1@1", row_wait.row_id)
        assert panel.run.progress_var.get() == "进度：1/2"

        # 考中录制阶段锁定全部配置并退出 ROI 编辑
        panel.set_phase("recording", has_scorebook=True)
        assert ("roi_edit", False) in events
        assert panel.run.phase_var.get() == "阶段：录制中"
        assert str(panel.setup.action_checks["stance"].cget("state")) == "disabled"
        assert str(panel.setup.rules_btn.cget("state")) == "disabled"
        assert str(panel.setup.binding_rows["stance"]["front_btn"].cget("state")) == "disabled"
        assert str(panel.run.buttons["force_finish"].cget("state")) == "normal"
        assert str(panel.run.buttons["import_roster"].cget("state")) == "disabled"

        # 双击未考行不触发，双击已完成行触发详情
        panel.select_row(row_wait.row_id)
        panel.run.tree.bindings["<Double-1>"](None)
        assert not any(ev[0] == "detail" for ev in events)
        panel.select_row("S1#1@1")
        panel.run.tree.bindings["<Double-1>"](None)
        assert ("detail", 0) in events
        panel.run.buttons["export_html"].command()
        assert ("export_html", 0) in events

        # 已中止可续考显示「继续续考」且解锁配置
        panel.set_phase("aborted", has_scorebook=True, can_resume=True)
        assert str(panel.run.buttons["start"].cget("text")) == "继续续考"
        assert str(panel.run.buttons["start"].cget("state")) == "normal"
        assert str(panel.setup.action_checks["stance"].cget("state")) == "normal"


def test_exam_history_dialog_lists_resumable_and_browse_directory(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    with headless_tk.modules(
        "apps.tk.views.widgets", "apps.tk.views.exam_workspace.history_dialog"
    ) as (
        (widgets_mod, hist_mod),
        tcl_error,
    ):
        tree_cls = lambda master=None, **kw: _StatefulTreeview(master, tcl_error=tcl_error, **kw)
        headless_tk.patch_widgets(
            widgets_mod, hist_mod, tcl_error=tcl_error, ttk_overrides={"Treeview": tree_cls}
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
            sessions=sessions,
            record_dir=tmp_path,
            on_open_review=reviewed.append,
            on_resume=resumed.append,
        )
        assert dlg.tree.get_children() == ("session_0", "session_1")
        # 第 1 行不可续考：续考按钮禁用
        assert dlg.selected_entry().run_dir == run_done
        assert str(dlg.review_btn.cget("state")) == "normal"
        assert str(dlg.resume_btn.cget("state")) == "disabled"

        # 选中第 2 行可续考：续考按钮启用
        dlg.tree.selection_set("session_1")
        dlg.tree.bindings["<<TreeviewSelect>>"](None)
        assert str(dlg.resume_btn.cget("state")) == "normal"

        # 手动浏览无效目录告警
        bad_dir = tmp_path / "empty_dir"
        bad_dir.mkdir()
        assert dlg.browse_directory(bad_dir) is None
        assert warnings and "exam_session.json" in warnings[-1]

        # 手动浏览含 exam_session.json 的历史目录并加入列表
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
        added = dlg.browse_directory(manual_dir)
        assert added is not None and added.can_resume is True
        assert str(dlg.resume_btn.cget("state")) == "normal"
        dlg.resume_selected()
        assert resumed == [manual_dir]
        assert not dlg.is_open()

        # 再开一例触发打开复核
        dlg2 = hist_mod.ExamHistoryDialog(
            headless_tk.widget(tcl_error=tcl_error),
            sessions=sessions,
            on_open_review=reviewed.append,
        )
        dlg2.open_review()
        assert reviewed == [run_done]
        assert not dlg2.is_open()


def test_recording_panel_manual_lock_disables_pool_buttons_and_record_dir(
    headless_tk: Any, tmp_path: Path
) -> None:
    with headless_tk.modules("apps.tk.views.widgets", "apps.tk.views.recording_panel") as (
        (widgets_mod, panel_mod),
        tcl_error,
    ):
        headless_tk.patch_widgets(widgets_mod, panel_mod, tcl_error=tcl_error)
        root = headless_tk.widget(tcl_error=tcl_error)
        panel = panel_mod.RecordingPanel(root, root=root, record_dir=tmp_path, front=[], side=[])
        panel.record_skeleton_var.set(True)

        panel.set_manual_locked(True, session_active=True, recording_ready=True)
        locked_widgets = [
            panel.record_btn,
            panel.record_stop_btn,
            panel.record_skeleton_check,
            panel.auto_compare_scale,
            panel.record_dir_entry,
            panel.record_dir_btn,
            panel.build_templates_btn,
            *panel.pool_buttons["front"],
            *panel.pool_buttons["side"],
        ]
        assert all(str(w.cget("state")) == "disabled" for w in locked_widgets)
        assert panel.record_skeleton_var.get() is False

        # 会话进行中解锁：模板池、保存目录与录制按钮恢复，骨架仍锁
        panel.set_manual_locked(False, session_active=True, recording_ready=True)
        for w in (
            panel.record_btn,
            panel.auto_compare_scale,
            panel.record_dir_entry,
            panel.record_dir_btn,
            panel.build_templates_btn,
            *panel.pool_buttons["front"],
            *panel.pool_buttons["side"],
        ):
            assert str(w.cget("state")) == "normal"
        assert str(panel.record_skeleton_check.cget("state")) == "disabled"

        # 会话未运行解锁：骨架复选框同步恢复
        panel.set_manual_locked(False, session_active=False, recording_ready=False)
        assert str(panel.record_skeleton_check.cget("state")) == "normal"

        # 关窗禁用全部控件
        panel.set_controls_state("disabled")
        assert all(str(w.cget("state")) == "disabled" for w in locked_widgets)
        with pytest.raises(HeadlessTclError if tcl_error is HeadlessTclError else Exception):
            root.destroy()
            panel.record_dir_btn.delete(0)


def test_p1_6_starting_state_persists_across_row_select_and_reset_workspace_clears_vars(
    headless_tk: Any,
) -> None:
    assert exam_button_states(
        "ready",
        has_roster=True,
        has_scorebook=False,
        has_selected_row=False,
        can_resume=False,
        starting=True,
    ) == {
        "start": False,
        "pause": False,
        "resume": False,
        "skip": False,
        "force_finish": False,
        "retest": False,
        "abort": True,
        "import_roster": False,
        "edit_config": False,
        "edit_roi": False,
        "open_history": False,
        "open_detail": False,
        "export_excel": False,
        "export_html": False,
        "export_batch_html": False,
    }
    mod_names = (
        "apps.tk.views.widgets",
        "apps.tk.views.exam_workspace.setup_section",
        "apps.tk.views.exam_workspace.run_section",
        "apps.tk.views.exam_workspace.history_dialog",
        "apps.tk.views.exam_workspace.panel",
    )
    with headless_tk.modules(*mod_names) as (loaded, tcl_error):
        _w, _s, _r, _h, panel_mod = loaded
        tree_cls = lambda master=None, **kw: _StatefulTreeview(master, tcl_error=tcl_error, **kw)
        headless_tk.patch_widgets(
            *loaded, tcl_error=tcl_error, ttk_overrides={"Treeview": tree_cls}
        )
        root = headless_tk.widget(tcl_error=tcl_error)
        panel = panel_mod.ExamWorkspacePanel(root, root=root)
        panel.set_rows(
            [
                ExamResultRow(
                    candidate=ExamCandidate(1, "S1", "张三"),
                    status="completed",
                    is_scoring_row=True,
                )
            ]
        )
        panel.set_session_banner("场次：进行中")
        panel.setup.validation_var.set("配置待完善：测试提示")
        panel.set_phase("ready", has_scorebook=False, starting=True)
        assert str(panel.run.buttons["abort"].cget("state")) == "normal"
        assert str(panel.run.buttons["start"].cget("state")) == "disabled"
        # 启动等待期选中任意行触发 refresh_buttons() 不得解锁互斥按钮
        panel.select_row("S1#1@1")
        assert str(panel.run.buttons["abort"].cget("state")) == "normal"
        assert str(panel.run.buttons["start"].cget("state")) == "disabled"
        assert str(panel.run.buttons["import_roster"].cget("state")) == "disabled"
        # reset_workspace() 全量清零旧场次横幅/阶段/校验文案并退出 starting
        panel.reset_workspace()
        assert panel.session_banner_var.get() == "场次：未开始（可先配置考题并导入名单）"
        assert panel.setup.validation_var.get() == ""
        assert panel.run.phase_var.get() == "阶段：未开始"
        assert panel.run.current_var.get() == "当前考生：—"
        assert "—" in panel.run.next_var.get()
        assert str(panel.run.buttons["abort"].cget("state")) == "disabled"


def test_p1_7_history_dialog_ssot_bom_superseded_aborted_and_xlsx_only(
    headless_tk: Any, tmp_path: Path
) -> None:
    from core.workflows import list_exam_sessions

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


def test_p1_28_setup_section_nan_weights_locked_binding_and_compact_rows(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    tpl = tmp_path / "ok.npz"
    np.savez_compressed(
        tpl,
        features=np.zeros((6, 22, 2), np.float32),
        meta=np.array({"pose_variant": "heavy", "feature_layout": "pose33_v3"}, dtype=object),
    )
    with headless_tk.modules(
        "apps.tk.views.widgets", "apps.tk.views.exam_workspace.setup_section"
    ) as (
        loaded,
        tcl_error,
    ):
        headless_tk.patch_widgets(*loaded, tcl_error=tcl_error)
        setup_mod = loaded[1]
        root = headless_tk.widget(tcl_error=tcl_error)
        sec = setup_mod.ExamSetupSection(root, root=root)
        sec.set_config(
            ExamScoringConfig(
                actions=("stance",), scoring_mode="hybrid", similarity_weight=0.4, rule_weight=0.6
            )
        )

        # 1) nan / inf 权重保持原值，绝不跳成 100% / 0%
        sec.set_similarity_percent(float("nan"))
        sec.set_rule_percent(float("inf"))
        cfg = sec.get_config()
        assert (cfg.similarity_weight, cfg.rule_weight) == pytest.approx((0.4, 0.6))

        # 2) bind_template_path 透传回调结果并守卫锁态
        assert sec.bind_template_path("stance", "front", tpl) is True
        sec.connect(on_bind_template=lambda *_a: False)
        assert sec.bind_template_path("stance", "front", tpl) is False
        sec.connect(on_bind_template=lambda *_a: True)
        sec.set_config_locked(True)
        assert sec.bind_template_path("stance", "front", tpl) is False
        sec.set_config_locked(False)
        monkeypatch.setattr(
            setup_mod.filedialog,
            "askopenfilename",
            lambda **_k: sec.set_config_locked(True) or str(tpl),
        )
        called: list[str] = []
        sec.connect(on_bind_template=lambda a, _v, _p: called.append(a) or True)
        sec.binding_rows["stance"]["front_btn"].command()
        assert called == []

        # 3) 两行紧凑模板行结构（标题行 + 控件行，且每视图宽度 <= 8/5/2 字符）
        row_info = sec.binding_rows["stance"]
        assert (
            int(row_info["front_btn"].cget("width")) <= 6
            and int(row_info["side_clear_btn"].cget("width")) <= 3
        )
