# -*- coding: utf-8 -*-
"""Wave 2.5 主窗内嵌考试工作台总装接线端到端无头测试（覆盖全部 6 条核心链路）。"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import openpyxl  # noqa: F401 - 预加载避免后台写 xlsx 线程与 headless_tk 还原 sys.modules 竞态
import pytest

from core.evaluation import ExamScoringConfig
from core.foundation import (
    EXAM_ROI,
    EXAM_ROI_ROTATE,
    EXAM_ROSTER_PATH,
    PRACTICE_DISABLED_CHECKS,
    PreferenceStore,
)
from core.live import LiveControls
from core.media import PRIMARY, SECONDARY
from core.recording import (
    FinishedSegment,
    ScoreExamPool,
    SegmentMeta,
    SegmentRef,
    ViewRecording,
)
from core.workflows import (
    PRACTICE,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    ModeManager,
    ScorebookRegistry,
    WorkflowHost,
    build_row_report_model,
    save_exam_session,
    write_import_template,
)
from tests.tk_headless_doubles import FakeWidget


class _StatefulTree(FakeWidget):
    def __init__(self, master: Any = None, **kw: Any) -> None:
        super().__init__(master, **kw)
        self._items, self._order, self._sel, self._bindings = {}, [], (), {}

    def bind(self, seq: str, fn: Any) -> None:
        self._bindings[seq] = fn

    def insert(self, _p: str, _idx: str, *, iid: str = "", values: Any = (), **_kw: Any) -> str:
        key = str(iid or f"row_{len(self._order)}")
        self._items[key] = {"values": tuple(values)}
        self._order.append(key) if key not in self._order else None
        return key

    def item(self, iid: str, option: str | None = None, **kw: Any) -> Any:
        if kw and iid in self._items:
            return self._items[iid].update(kw)
        return self._items[iid][option] if option else self._items[iid]

    def move(self, iid: str, _p: str, _idx: str) -> None:
        if iid in self._order:
            self._order.remove(iid)
            self._order.append(iid)

    def delete(self, *iids: Any) -> None:
        for iid in iids:
            self._items.pop(str(iid), None)
            if str(iid) in self._order:
                self._order.remove(str(iid))
        self._sel = tuple(s for s in self._sel if s in self._items)

    def get_children(self) -> tuple[str, ...]:
        return tuple(self._order)

    def selection_set(self, iid: str) -> None:
        self._sel = (str(iid),) if str(iid) in self._items else ()

    def selection(self) -> tuple[str, ...]:
        return self._sel

    def trigger_double_click(self, iid: str) -> None:
        self.selection_set(iid)
        cb = self._bindings.get("<Double-1>")
        if cb is not None:
            cb(SimpleNamespace(y=0))


class _SpyVar:
    def __init__(self, value: Any = "") -> None:
        self.value = value

    def get(self) -> Any:
        return self.value

    def set(self, value: Any) -> None:
        self.value = value


def _var_dict(**items: Any) -> dict[str, _SpyVar]:
    return {k: _SpyVar(v) for k, v in items.items()}


class _SpyResultPanel:
    def __init__(self, parent: Any = None, **_kw: Any) -> None:
        self.parent, self.visible, self.cleared = parent, False, 0
        self.grid_calls, self.exam_calls, self.selected_checks = [], [], []
        self.check_tree = SimpleNamespace(
            get_children=lambda: tuple(c.id for c in self.exam_calls[-1]["model"].checks)
            if self.exam_calls
            else ()
        )

    def grid(self, **kw: Any) -> None:
        self.visible = True
        self.grid_calls.append(dict(kw))

    def grid_remove(self) -> None:
        self.visible = False

    def set_exam_result(self, model: Any, **kw: Any) -> None:
        self.exam_calls.append({"model": model, **kw})

    def select_check(self, check_id: str) -> None:
        self.selected_checks.append(check_id)

    def clear(self) -> None:
        self.cleared += 1


class _SpyPreview:
    def __init__(self, parent: Any = None, **_kw: Any) -> None:
        self.frame = FakeWidget(parent)
        self.roi_calls, self.roi_overlay_visible, self.editable = [], False, False
        self.on_change, self.roi = None, None

    def set_roi_editable(
        self, editable: bool, roi: Any = None, *, on_change: Any = None, show_readonly: bool = False
    ) -> None:
        self.editable = bool(editable)
        self.roi = tuple(roi) if roi is not None else self.roi
        self.on_change, self.roi_overlay_visible = on_change, bool(editable or show_readonly)
        self.roi_calls.append({"editable": editable, "roi": roi, "show_readonly": show_readonly})

    def drag_roi(self, roi: tuple[float, float, float, float]) -> None:
        assert self.editable and self.on_change is not None
        self.roi = roi
        self.on_change(roi)


_WORKSPACE_MODS = (
    "apps.tk.views.widgets",
    "apps.tk.views.exam_workspace.setup_section",
    "apps.tk.views.exam_workspace.run_section",
    "apps.tk.views.exam_workspace.history_dialog",
    "apps.tk.views.exam_workspace.panel",
    "apps.tk.views.practice_checks_dialog",
)


def _chk(*vals: Any) -> dict[str, Any]:
    return dict(zip(("check_id", "label", "phase", "verdict", "severity", "deduction"), vals))


def _sample_multi_action_scoring() -> dict[str, Any]:
    return {
        "scoring_mode": "rules_only",
        "rule_score": 0.90,
        "combined_percent": 90,
        "actions": [
            {
                "action": "stance",
                "label": "格斗式",
                "rule_score": 1.0,
                "checks": [_chk("shared_chk", "站架稳定", "hold", "passed", "info", 0.0)],
            },
            {
                "action": "front_straight",
                "label": "前直拳",
                "rule_score": 0.80,
                "checks": [
                    _chk("shared_chk", "收拳回位", "retract", "deduct", "major", 10.0),
                    _chk("rev_chk", "肘部偏移", "extend", "needs_review", "warn", 0.0),
                ],
            },
        ],
    }


def _make_scored_book(
    run_dir: Path,
    cfg: ExamScoringConfig,
    candidates: list[ExamCandidate],
    run_id: str,
    phase: str,
    percent: int,
    exam_scoring: dict[str, Any],
    **extra: Any,
) -> ExamScorebook:
    run_dir.mkdir(parents=True, exist_ok=True)
    book = ExamScorebook(
        path=run_dir / "成绩汇总.xlsx",
        run_dir=run_dir,
        exam_config=cfg,
        roster=candidates,
        run_id=run_id,
        session_phase=phase,
    )
    book.load_candidates(candidates)
    book.update_row(
        book.rows[0],
        status="completed",
        scoring_mode=cfg.scoring_mode,
        rule_score=percent / 100.0,
        combined_score=percent / 100.0,
        combined_percent=percent,
        is_scoring_row=True,
        exam_scoring=exam_scoring,
        **extra,
    )
    return book


@contextmanager
def _full_stack(
    monkeypatch: pytest.MonkeyPatch,
    headless_tk: Any,
    tmp_path: Path,
    *,
    dual_error: str | None = None,
    primary_rot: int = 0,
):
    with headless_tk.modules(*_WORKSPACE_MODS) as (mods, tcl_error):
        from apps.tk.controllers.exam_host import ExamHostAdapter
        from apps.tk.controllers.flags import LiveFlags
        from apps.tk.controllers.recording import RecordingController

        monkeypatch.setattr(
            "apps.tk.controllers.recording_status.model_installed", lambda *_a, **_k: True
        )
        _w, setup_mod, _r, history_mod, panel_mod, checks_mod = mods
        headless_tk.patch_widgets(
            *mods,
            tcl_error=tcl_error,
            ttk_overrides={
                "Treeview": lambda m=None, **kw: _StatefulTree(m, tcl_error=tcl_error, **kw)
            },
        )
        alerts: list[tuple[str, str, str]] = []
        for m in (panel_mod, setup_mod, history_mod, checks_mod):
            for kind, fn in (("info", "showinfo"), ("error", "showerror")):
                monkeypatch.setattr(
                    m.messagebox, fn, lambda t, s, k=kind, **_k: alerts.append((k, str(t), str(s)))
                )
            monkeypatch.setattr(m.messagebox, "askyesno", lambda *_a, **_k: True)

        root = headless_tk.widget(tcl_error=tcl_error)
        record_dir = tmp_path / "recordings"
        record_dir.mkdir(parents=True, exist_ok=True)
        scorebooks, modes, controls = ScorebookRegistry(), ModeManager(), LiveControls()
        workflows = WorkflowHost(scorebooks)
        controls.rotation[PRIMARY].set(primary_rot)
        flags = LiveFlags(recording_ready=False, dual_active=False)
        manual_locks, checks_btn_refreshes, exam_visible = [], [], []

        def _noop(*_a: Any, **_k: Any) -> None:
            return None

        rec_panel = SimpleNamespace(
            **_var_dict(
                record_dir_var=str(record_dir),
                auto_var=False,
                auto_scale_var=100.0,
                auto_compare_var=False,
                auto_compare_scale_var=0.0,
                auto_compare_hint_var="",
                record_skeleton_var=False,
                status_var="",
            ),
            front_pool=SimpleNamespace(set=_noop),
            side_pool=SimpleNamespace(set=_noop),
            pool_paths=lambda _v: (tmp_path / "manual_dummy.npz",),
            set_pool_status=_noop,
            is_open=lambda: True,
            set_manual_locked=lambda locked, **_k: manual_locks.append(bool(locked)),
            set_record_state=_noop,
            set_auto_enabled=_noop,
            set_can_record=_noop,
        )
        preview, result_panel = _SpyPreview(root), _SpyResultPanel(root)
        ws_panel = panel_mod.ExamWorkspacePanel(root, root=root)
        window = SimpleNamespace(
            root=root,
            preview=preview,
            result_panel=result_panel,
            recording=rec_panel,
            exam_workspace=ws_panel,
            practice=SimpleNamespace(
                controls=SimpleNamespace(
                    refresh_checks_button=lambda: checks_btn_refreshes.append(1)
                )
            ),
            show_exam=lambda active: exam_visible.append(bool(active)),
            show_exam_result_page=lambda model, *, select_check_id=None, **kw: (
                result_panel.set_exam_result(model, **kw),
                select_check_id
                and select_check_id in result_panel.check_tree.get_children()
                and result_panel.select_check(select_check_id),
            ),
            show_preview_page=result_panel.grid_remove,
        )
        session_state = {"active": False, "starts": 0, "stops": 0, "auto_ready": True}

        def start_session() -> None:
            session_state["starts"] += 1
            session_state["active"] = True
            if session_state["auto_ready"]:
                flags.dual_active = flags.recording_ready = True

        def stop_session() -> None:
            session_state["stops"] += 1
            session_state["active"] = flags.dual_active = flags.recording_ready = False

        fake_session = SimpleNamespace(
            start=start_session,
            stop=stop_session,
            active=lambda: session_state["active"],
            live_now=lambda: controls,
        )
        fake_cameras = SimpleNamespace(
            dual_selection_problem=lambda role_label="考试模式": dual_error
        )
        host = ExamHostAdapter(
            root,
            workflows=workflows,
            scorebooks=scorebooks,
            modes=modes,
            controls=controls,
            flags=flags,
            post=lambda cb: cb(),
            session_active=lambda: session_state["active"],
        )
        recording = RecordingController(
            window,
            workflows=workflows,
            modes=modes,
            flags=flags,
            post=lambda cb: cb(),
            session_live=lambda: controls,
            exam_open=lambda: host.exam_panel is not None,
            record_dir=record_dir,
        )
        recording.build_service()
        host.attach(window, fake_session, fake_cameras, recording)
        yield SimpleNamespace(
            host=host,
            recording=recording,
            ws_panel=ws_panel,
            preview=preview,
            result_panel=result_panel,
            controls=controls,
            modes=modes,
            flags=flags,
            record_dir=record_dir,
            alerts=alerts,
            manual_locks=manual_locks,
            checks_btn_refreshes=checks_btn_refreshes,
            exam_visible=exam_visible,
            session_state=session_state,
            panel_mod=panel_mod,
        )


def test_main_window_embedded_exam_layout_and_mode_guards(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """链路 1：MainWindow 内嵌 ExamWorkspacePanel 切入/退出、结果页右侧保留左栏及误切守卫。"""
    mod_names = (
        "apps.tk.views.capture_panel",
        "apps.tk.views.status_panel",
        "apps.tk.views.recording_panel",
        "apps.tk.views.practice_controls",
        "apps.tk.views.practice_block",
        "apps.tk.views.preview_surface",
        "apps.tk.views.roi_overlay",
        *_WORKSPACE_MODS[:-1],
        "apps.tk.views.main_window",
    )
    spy_res = _SpyResultPanel()
    monkeypatch.setitem(
        sys.modules,
        "apps.tk.views.practice_result",
        SimpleNamespace(FeedbackResultPanel=lambda *_a, **_k: spy_res),
    )
    with headless_tk.modules(*mod_names) as (loaded, tcl_error):
        *view_mods, main_win_mod = loaded
        headless_tk.patch_widgets(
            *view_mods,
            main_win_mod,
            tcl_error=tcl_error,
            ttk_overrides={
                "Treeview": lambda m=None, **kw: _StatefulTree(m, tcl_error=tcl_error, **kw),
                "Separator": lambda *a, **kw: headless_tk.widget(*a, tcl_error=tcl_error, **kw),
            },
        )
        monkeypatch.setattr(
            main_win_mod.ttk,
            "Style",
            lambda *_a, **_k: SimpleNamespace(theme_use=str),
            raising=False,
        )
        titles: list[str] = []
        root = headless_tk.widget(tcl_error=tcl_error)
        root.title = lambda t="": titles.append(t) or ""
        win = main_win_mod.MainWindow(
            root, record_dir=tmp_path, templates=([], []), post=lambda cb: cb()
        )
        assert win.exam_btn.text == "考试模式" and win.exit_exam_btn.text == "退出考试模式"
        exits: list[int] = []
        win.connect(
            compare=lambda: None,
            exam=lambda: None,
            practice=lambda: None,
            back_to_preview=win.show_preview_page,
            exit_exam=lambda: exits.append(1),
        )
        win.exit_exam_btn.cget("command")()
        assert exits == [1]
        win.show_exam(True)
        assert "考试模式" in titles[-1] and int(win.left_canvas.cget("width")) == 470
        row = ExamResultRow(
            candidate=ExamCandidate(1, "S1", "张三"),
            status="completed",
            scoring_mode="rules_only",
            rule_score=0.9,
            combined_percent=90,
            is_scoring_row=True,
            exam_scoring={"scoring_mode": "rules_only", "actions": []},
        )
        win.show_exam_result_page(build_row_report_model(row))
        assert (spy_res.grid_calls[-1]["column"], spy_res.grid_calls[-1]["columnspan"]) == (1, 1)
        win.show_exam(False)
        assert not spy_res.visible and int(win.left_canvas.cget("width")) == 360

    # Host mode guards
    with _full_stack(monkeypatch, headless_tk, tmp_path) as env:
        env.modes.enter(PRACTICE)
        env.host.open()
        assert env.host.exam_panel is None and any("学生练习" in m for _, _, m in env.alerts)
        env.modes.leave("practice")
        for obj in (SimpleNamespace(state="recording"), env.recording):
            monkeypatch.setattr(env.host, "recording", obj)
            env.host.open()
        assert env.host.exam_panel is not None and env.exam_visible[-1] is True
        monkeypatch.setattr(env.host, "recording", SimpleNamespace(state="recording"))
        env.host.exit()
        assert env.host.exam_panel is not None
        monkeypatch.setattr(env.host, "recording", env.recording)
        env.host.exam_panel.session.phase = "calling"
        env.host.exit()
        assert env.host.exam_panel is not None
        env.host.exam_panel.session.phase = "idle"
        env.host.exit()
        assert env.host.exam_panel is None and env.exam_visible[-1] is False

        # Re-entry resets stale Treeview rows/status when EXAM_ROSTER_PATH fails or is cleared
        env.host.open()
        stale_roster = write_import_template(tmp_path / "stale_roster.xlsx")
        env.host.exam_panel.load_roster(stale_roster, persist=True)
        assert len(env.ws_panel.run.tree.get_children()) == 2
        env.host.exit()
        stale_roster.unlink()
        env.host.open()
        assert env.ws_panel.run.tree.get_children() == () and env.host.exam_panel.session.rows == []
        assert str(env.ws_panel.run.buttons["start"].cget("state")) == "disabled"
        assert "请重新导入" in env.ws_panel.run.status_var.get()
        env.host.exit()
        PreferenceStore().set(EXAM_ROSTER_PATH, "")
        env.host.open()
        assert (
            env.ws_panel.run.tree.get_children() == () and env.ws_panel.run.status_var.get() == ""
        )
        assert (
            "未开始" in env.ws_panel.session_banner_var.get() and env.ws_panel.active_tab == "setup"
        )


def test_single_action_rules_only_auto_dual_and_frozen_config_snapshot(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """链路 2：单动作纯规则免模板开考、双摄延迟/失败回滚自启，与冻结配置透传 PlanSettings→ScoreExamPool。"""
    with _full_stack(monkeypatch, headless_tk, tmp_path) as env:
        env.host.open()
        ws = env.ws_panel
        assert ws.active_tab == "setup"

        # 1) 单动作纯规则配置（无任何模板）：无名单时拦截，导入名单后校验通过
        cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")
        ws.setup.set_config(cfg)
        ws.setup.validate_btn.command()
        assert "导入考生名单" in ws.setup.validation_var.get()

        roster_path = write_import_template(tmp_path / "roster.xlsx")
        monkeypatch.setattr(
            env.panel_mod.filedialog, "askopenfilename", lambda **_k: str(roster_path)
        )
        ws.run.buttons["import_roster"].command()
        assert len(env.host.exam_panel.session.rows) == 2
        ws.setup.validate_btn.command()
        assert "满足开考条件" in ws.setup.validation_var.get()
        assert env.host.exam_preflight(exam_config=cfg, auto_start_dual=True) == []

        # 2) 延迟双摄就绪：先挂起 awaiting_dual_start 并锁控，dual_ready 到达后自动启动考试
        env.session_state["auto_ready"] = False
        ws.run.buttons["start"].command()
        assert env.session_state["starts"] == 1
        assert env.host.exam_panel.awaiting_dual_start is True
        assert env.manual_locks[-1] is True
        assert str(ws.run.buttons["start"].cget("state")) == "disabled"
        assert str(ws.setup.mode_radios["hybrid"].cget("state")) == "disabled"
        assert str(ws.setup.scoring_mode_var.get()) == "rules_only"

        # 改 setup 里的配置不会影响已冻结的 recording.exam_config
        mutated = ExamScoringConfig(actions=("stance", "front_straight"), scoring_mode="hybrid")
        ws.setup.set_config(mutated)

        env.flags.dual_active = True
        env.flags.recording_ready = True
        env.host.exam_panel.refresh()
        assert env.host.exam_panel.awaiting_dual_start is False
        assert env.host.exam_panel.session.phase == "calling"
        assert env.recording.exam_config == cfg

        # 3) 验证 RecordingController.plan() → build_segment_plan 冻结 exam_config 透传 ScoreExamPool（忽略手动模板）
        from apps.tk.controllers.recording_status import SegmentIntent

        seg_dir = env.record_dir / "seg_exam_01"
        seg_dir.mkdir(parents=True, exist_ok=True)
        front_vid, side_vid = seg_dir / "front.mp4", seg_dir / "side.mp4"
        front_vid.write_bytes(b"f")
        side_vid.write_bytes(b"s")
        seg = FinishedSegment(
            ref=SegmentRef(
                stamp="20261201_120000",
                views=(PRIMARY, SECONDARY),
                meta=SegmentMeta(base_dir=env.record_dir, context=SegmentIntent(exam_config=cfg)),
            ),
            views={
                PRIMARY: ViewRecording(front_vid, 30, None),
                SECONDARY: ViewRecording(side_vid, 30, None),
            },
            started=True,
        )
        plan = env.recording.plan(seg)
        assert plan is not None
        score_steps = [step for step in plan.steps if isinstance(step, ScoreExamPool)]
        assert len(score_steps) == 1 and score_steps[0].exam_config == cfg
        assert score_steps[0].front_templates == () and score_steps[0].side_templates == ()

        # 中止后释放配置锁与录制锁，清空 recording.exam_config，且已自动落盘 exam_session.json
        run_dir = env.host.exam_panel.run_dir
        assert run_dir is not None and (run_dir / "exam_session.json").is_file()
        ws.run.buttons["abort"].command()
        assert env.host.exam_panel.session.phase == "aborted" and env.recording.exam_config is None
        assert (
            env.manual_locks[-1] is False
            and str(ws.setup.mode_radios["hybrid"].cget("state")) == "normal"
        )

    # 双摄未选全或启动失败时，回滚锁控并报错提示
    with _full_stack(monkeypatch, headless_tk, tmp_path, dual_error="缺少侧摄") as env_bad:
        env_bad.host.open()
        env_bad.host.exam_panel.load_roster(
            write_import_template(tmp_path / "r2.xlsx"), persist=False
        )
        env_bad.ws_panel.setup.set_config(
            ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")
        )
        env_bad.ws_panel.run.buttons["start"].command()
        assert env_bad.session_state["starts"] == 0 and any(
            "缺少侧摄" in m for _, _, m in env_bad.alerts
        )


def test_shared_visual_yellow_roi_between_exam_and_practice(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """链路 3：可视化黄框 ROI 练考共用、实时拖拽同步偏好/控制器与旋转对齐。"""
    with _full_stack(monkeypatch, headless_tk, tmp_path, primary_rot=0) as env:
        PreferenceStore().update({EXAM_ROI: (0.10, 0.20, 0.80, 0.90), EXAM_ROI_ROTATE: 90})
        env.host.open()

        # 未旋转主摄进入工作台时，按共享 EXAM_ROI_ROTATE=90 自动对齐主摄旋转并只读显示黄框
        assert env.controls.rotation_of(PRIMARY) == 90
        assert env.host.exam_panel.roi == (0.10, 0.20, 0.80, 0.90)
        assert env.controls.occupancy.get().roi == env.host.exam_panel.roi
        assert env.preview.roi_overlay_visible is True

        # 考试工作台点击“框选站位黄框”→ 拖拽预览框更新共享 EXAM_ROI / EXAM_ROI_ROTATE
        env.ws_panel.setup.toggle_roi_edit()
        assert env.preview.editable is True
        env.preview.drag_roi((0.25, 0.15, 0.75, 0.85))
        saved = EXAM_ROI.read(PreferenceStore().raw())
        assert tuple(round(v, 2) for v in saved) == (0.25, 0.15, 0.75, 0.85)
        assert EXAM_ROI_ROTATE.read(PreferenceStore().raw()) == 90
        assert "0.25, 0.15" in env.ws_panel.setup.roi_summary_var.get()

    # PracticeController 内同样调用 set_roi_editable，不再提示去旧考试窗填坐标
    with headless_tk.modules("apps.tk.controllers.practice", "apps.tk.views.practice_block") as (
        (practice_mod, block_mod),
        tcl_error,
    ):
        from apps.tk.controllers.flags import LiveFlags

        assert "输入" not in practice_mod.INTRO_TEXT and "调整站位黄框" in practice_mod.INTRO_TEXT
        headless_tk.patch_widgets(block_mod, tcl_error=tcl_error)
        p_preview = _SpyPreview()
        controls_state = LiveControls()
        root = headless_tk.widget(tcl_error=tcl_error)
        p_block = block_mod.PracticeBlock(root, root=root, post=lambda cb: cb())
        assert hasattr(p_block, "roi_btn")
        p_win = SimpleNamespace(
            root=root,
            preview=p_preview,
            practice=p_block,
            result_panel=SimpleNamespace(clear=lambda: None),
            status=SimpleNamespace(status_var=_SpyVar("")),
            show_practice=lambda _a: None,
            show_preview_page=lambda: None,
            show_result_page=lambda _r: None,
        )
        p_ctrl = practice_mod.PracticeController(
            p_win,
            session=SimpleNamespace(active=lambda: False, start=lambda: None, stop=lambda: None),
            cameras=SimpleNamespace(dual_selection_problem=lambda: None, sync_warmup=lambda: None),
            recording=SimpleNamespace(record_dir=lambda: tmp_path, set_practice=lambda *_a: None),
            workflows=WorkflowHost(ScorebookRegistry()),
            controls=controls_state,
            modes=ModeManager(),
            flags=LiveFlags(dual_active=True, recording_ready=True),
            exam=lambda: None,
        )
        p_ctrl.enter()
        assert p_preview.roi_overlay_visible is True
        p_ctrl.toggle_roi()
        assert p_preview.editable is True
        p_preview.drag_roi((0.30, 0.20, 0.70, 0.80))
        saved_roi = tuple(round(v, 2) for v in EXAM_ROI.read(PreferenceStore().raw()))
        assert (
            saved_roi == (0.30, 0.20, 0.70, 0.80)
            and controls_state.occupancy.get().roi == saved_roi
        )


def test_shared_practice_checks_dialog_and_deductions_sync_both_sides(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """链路 4：工作台点击「规则与扣分设置」打开共享 PracticeChecksDialog，保存同步练习侧与规则摘要。"""
    with _full_stack(monkeypatch, headless_tk, tmp_path) as env:
        env.host.open()
        env.ws_panel.setup.rules_btn.command()
        dlg = env.ws_panel.checks_dialog
        assert dlg is not None and dlg.show_deductions is True
        first_cid = next(iter(dlg.vars))
        dlg.vars[first_cid].set(False)
        dlg.default_deduction_var.set("7.5")
        if first_cid in dlg.deduction_vars:
            dlg.deduction_vars[first_cid].set("9.0")
        dlg.save()
        disabled = PRACTICE_DISABLED_CHECKS.read(PreferenceStore().raw())
        assert first_cid in disabled and env.checks_btn_refreshes == [1]
        assert "默认扣7.5分" in str(env.ws_panel.setup.rules_btn.cget("text"))


def test_exam_detail_review_override_recalc_and_exports_end_to_end(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """链路 5：双击考生成绩行打开右侧共享详情页、多动作消歧 ID 改判重算/持久化刷新、与三种导出。"""
    with _full_stack(monkeypatch, headless_tk, tmp_path) as env:
        env.host.open()

        run_dir = tmp_path / "run_review"
        run_dir.mkdir(parents=True, exist_ok=True)
        front_vid = run_dir / "S1_front.mp4"
        side_vid = run_dir / "S1_side.mp4"
        front_vid.write_bytes(b"front")
        side_vid.write_bytes(b"side")

        cand1, cand2 = ExamCandidate(1, "2026001", "张三"), ExamCandidate(2, "2026002", "李四")
        cfg = ExamScoringConfig(actions=("stance", "front_straight"), scoring_mode="rules_only")
        book = _make_scored_book(
            run_dir,
            cfg,
            [cand1, cand2],
            "20261201_120000",
            "completed",
            90,
            _sample_multi_action_scoring(),
            violation_count=1,
            needs_review_count=1,
            total_deduction_points=10.0,
            front_video_path=str(front_vid),
            side_video_path=str(side_vid),
            segment_dir=str(run_dir),
        )
        ep = env.host.exam_panel
        ep.scorebook, ep.run_dir, ep.exam_config = book, run_dir, cfg
        ep.session.rows, ep.session.phase = book.rows, "completed"
        ep.refresh_rows()

        # 双击第一名考生打开详情页
        env.ws_panel.run.tree.trigger_double_click(book.rows[0].row_id)
        assert len(env.result_panel.exam_calls) == 1
        call0 = env.result_panel.exam_calls[-1]
        assert call0["video_paths"] == {"front": str(front_vid), "side": str(side_vid)}
        disambiguated = "front_straight::shared_chk"
        assert disambiguated in {c.id for c in call0["model"].checks}

        # 考官点击“撤销扣分 / 判为通过”改判，验证重算分数 + exam_session.json/xlsx 持久化 + 详情/表格实时刷新
        call0["on_exam_review"]("front_straight", disambiguated, "pass", "现场确认过关")
        updated = book.rows[0]
        assert updated.combined_percent == 100
        assert (run_dir / "exam_session.json").is_file() and (run_dir / "成绩汇总.xlsx").is_file()
        assert len(env.result_panel.exam_calls) == 2
        assert env.result_panel.selected_checks[-1] == disambiguated
        assert "100分" in env.ws_panel.run.tree.item(updated.row_id, "values")

        # 验证三种导出动作
        xlsx_out, html_out = tmp_path / "export_out.xlsx", tmp_path / "export_one.html"
        batch_dir = tmp_path / "batch_html"
        save_paths = [str(xlsx_out), str(html_out)]
        monkeypatch.setattr(
            env.panel_mod.filedialog, "asksaveasfilename", lambda **_k: save_paths.pop(0)
        )
        env.ws_panel.run.buttons["export_excel"].command()
        assert xlsx_out.is_file() and xlsx_out.stat().st_size > 0
        env.ws_panel.select_row(updated.row_id)
        env.ws_panel.run.buttons["export_html"].command()
        assert html_out.is_file() and html_out.stat().st_size > 200
        monkeypatch.setattr(env.panel_mod.filedialog, "askdirectory", lambda **_k: str(batch_dir))
        env.ws_panel.run.buttons["export_batch_html"].command()
        assert list(batch_dir.glob("*.html"))
        ep.close()


def test_exam_auto_persistence_history_review_and_breakpoint_resume(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """链路 6：考试快照自动落盘、历史场次弹窗「打开复核」与「断点续考」继续待考考生。"""
    with _full_stack(monkeypatch, headless_tk, tmp_path) as env:
        run_dir = env.record_dir / "exam_20261201_100000"
        cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")
        cand1, cand2 = ExamCandidate(1, "2026001", "甲同学"), ExamCandidate(2, "2026002", "乙同学")
        book = _make_scored_book(
            run_dir,
            cfg,
            [cand1, cand2],
            "20261201_100000",
            "aborted",
            95,
            {"scoring_mode": "rules_only", "actions": []},
        )
        save_exam_session(
            run_dir,
            book,
            phase="aborted",
            pending_queue=[cand2],
            exam_config=cfg,
            run_id="20261201_100000",
        )
        book.close()

        env.host.open()
        env.ws_panel.run.buttons["open_history"].command()
        hdlg = env.ws_panel.history_dialog
        assert hdlg is not None and len(hdlg.tree.get_children()) == 1

        # 1) 先打开历史场次进行复核与查看详情
        hdlg.tree.selection_set(hdlg.tree.get_children()[0])
        hdlg.review_btn.command()
        assert env.host.exam_panel.run_dir == run_dir and env.host.exam_panel.scorebook is not None
        env.ws_panel.run.tree.trigger_double_click(env.host.exam_panel.session.rows[0].row_id)
        assert len(env.result_panel.exam_calls) == 1

        # 2) 返回再从历史场次选择「断点续考」，恢复待考考生并自动拉起双摄进入叫号
        env.ws_panel.run.buttons["open_history"].command()
        hdlg2 = env.ws_panel.history_dialog
        assert hdlg2 is not None
        hdlg2.tree.selection_set(hdlg2.tree.get_children()[0])
        assert str(hdlg2.resume_btn.cget("state")) == "normal"
        hdlg2.resume_btn.command()
        assert env.alerts == [] and env.session_state["starts"] >= 1
        assert env.host.exam_panel.session.phase == "calling"
        assert env.host.exam_panel.session.current.candidate.student_id == "2026002"
        assert env.recording.exam_config == cfg
