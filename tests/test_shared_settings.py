# -*- coding: utf-8 -*-
"""练考共享设置单一事实来源、原子提交、高精度保真、跨页同步与历史冻结测试。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from core.evaluation import ExamScoringConfig, catalog_checks
from core.foundation import (
    EXAM_INTER_STUDENT_GAP_S,
    EXAM_ROI,
    EXAM_ROI_ROTATE,
    EXAM_ROSTER_PATH,
    PRACTICE_DISABLED_CHECKS,
    PreferenceStore,
    load_practice_disabled_checks,
    save_practice_disabled_checks,
)
from core.live import LiveControls
from core.media import PRIMARY
from core.workflows import (
    ExamCandidate,
    ExamScorebook,
    ExamSessionConfig,
    ModeManager,
    PreflightContext,
    ScorebookRegistry,
    WorkflowHost,
    save_exam_session,
)

from apps.tk.controllers import shared_settings as ss
from apps.tk.controllers.exam_rules import session_config as exam_rules_session_config
from apps.tk.controllers.exam_setup import ExamSetupController
from apps.tk.controllers.exam_snapshot import load_workspace_roi, save_validated_roi
from apps.tk.controllers.session_config import save_shared_roi
from tests.tk_headless_doubles import FakeWidget


class _StubTree(FakeWidget):
    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self.rows: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []

    def insert(self, _p: str, _idx: str, *, iid: str = "", values: Any = (), **_kw: Any) -> str:
        key = str(iid or f"row_{len(self.order)}")
        self.rows[key] = {"values": tuple(values)}
        if key not in self.order:
            self.order.append(key)
        return key

    def item(self, iid: str, option: str | None = None, **kw: Any) -> Any:
        if kw and iid in self.rows:
            return self.rows[iid].update(kw)
        return self.rows[iid][option] if option else self.rows[iid]

    def move(self, iid: str, _p: str, _idx: str) -> None:
        if iid in self.order:
            self.order.remove(iid)
            self.order.append(iid)

    def delete(self, *iids: Any) -> None:
        for iid in iids:
            self.rows.pop(str(iid), None)
            if str(iid) in self.order:
                self.order.remove(str(iid))

    def get_children(self) -> tuple[str, ...]:
        return tuple(self.order)

    def selection(self) -> tuple[str, ...]:
        return ()


class _BindingEntry(FakeWidget):
    def __init__(self, master: Any = None, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)
        self.bindings: dict[str, Any] = {}

    def bind(self, sequence: str, fn: Any) -> None:
        self.bindings[sequence] = fn

    def trigger(self, sequence: str) -> None:
        cb = self.bindings.get(sequence)
        if cb is not None:
            cb(SimpleNamespace())


class _SpyPreview:
    def __init__(self, parent: Any = None) -> None:
        self.frame = FakeWidget(parent)
        self.editable = False
        self.roi: tuple[float, float, float, float] | None = None
        self.on_change: Any = None

    def set_roi_editable(
        self, editable: bool, roi: Any = None, *, on_change: Any = None, show_readonly: bool = False
    ) -> None:
        self.editable = bool(editable)
        if roi is not None:
            self.roi = tuple(float(v) for v in roi)  # type: ignore[assignment]
        self.on_change = on_change
        _ = show_readonly

    def drag_roi(self, roi: tuple[float, float, float, float]) -> None:
        assert self.editable and self.on_change is not None
        self.roi = roi
        self.on_change(roi)


class _VarBox:
    def __init__(self, value: Any = "") -> None:
        self.value = value

    def get(self) -> Any:
        return self.value

    def set(self, value: Any) -> None:
        self.value = value


def _noop(*_a: Any, **_k: Any) -> None:
    return None


def _spy_pref_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[Path, dict[object, object], bool]]:
    calls: list[tuple[Path, dict[object, object], bool]] = []
    orig = PreferenceStore.update

    def _wrapped(self: PreferenceStore, values: dict[object, object], *, strict: bool = False):
        calls.append((self.path(), dict(values), bool(strict)))
        return orig(self, values, strict=strict)

    monkeypatch.setattr(PreferenceStore, "update", _wrapped)
    return calls


def _build_host_and_rec(
    root: Any,
    window: Any,
    controls: LiveControls,
    flags: Any,
    record_dir: Path,
    sess_active: dict[str, bool],
) -> Any:
    from apps.tk.controllers.exam_host import ExamHostAdapter
    from apps.tk.controllers.recording import RecordingController

    scorebooks, modes = ScorebookRegistry(), ModeManager()
    workflows = WorkflowHost(scorebooks)
    fake_session = SimpleNamespace(
        start=lambda: (
            sess_active.update(on=True),
            setattr(flags, "dual_active", True),
            setattr(flags, "recording_ready", True),
        ),
        stop=lambda: sess_active.update(on=False),
        active=lambda: sess_active["on"],
        live_now=lambda: controls,
    )
    host = ExamHostAdapter(
        root,
        workflows=workflows,
        scorebooks=scorebooks,
        modes=modes,
        controls=controls,
        flags=flags,
        post=lambda cb: cb(),
        session_active=lambda: sess_active["on"],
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
    host.attach(
        window, fake_session, SimpleNamespace(dual_selection_problem=lambda **_k: None), recording
    )
    return host


@contextmanager
def _workspace_stack(
    monkeypatch: pytest.MonkeyPatch,
    headless_tk: Any,
    tmp_path: Path,
    store: PreferenceStore,
    *,
    primary_rot: int = 0,
) -> Iterator[Any]:
    mod_names = tuple(
        f"apps.tk.views.{s}"
        for s in (
            "widgets",
            "exam_workspace.setup_section",
            "exam_workspace.run_section",
            "exam_workspace.history_dialog",
            "exam_workspace.panel",
            "practice_checks_dialog",
        )
    )
    with headless_tk.modules(*mod_names) as (mods, tcl_error):
        from apps.tk.controllers.exam_workspace_ctrl import ExamWorkspaceController
        from apps.tk.controllers.flags import LiveFlags

        monkeypatch.setattr(
            "apps.tk.controllers.recording_status.model_installed", lambda *_a, **_k: True
        )
        _w, setup_mod, _r, hist_mod, panel_mod, checks_mod = mods
        headless_tk.patch_widgets(
            *mods,
            tcl_error=tcl_error,
            ttk_overrides={
                "Entry": lambda m=None, **kw: _BindingEntry(m, tcl_error=tcl_error, **kw),
                "Treeview": lambda m=None, **kw: _StubTree(m, tcl_error=tcl_error, **kw),
            },
        )
        alerts: list[tuple[str, str, str]] = []
        for mod in (setup_mod, hist_mod, panel_mod, checks_mod):
            for kind, fn in (("info", "showinfo"), ("warn", "showwarning"), ("error", "showerror")):
                monkeypatch.setattr(
                    mod.messagebox,
                    fn,
                    lambda t, s, k=kind, **_k: alerts.append((k, str(t), str(s))),
                )
            monkeypatch.setattr(mod.messagebox, "askyesno", lambda *_a, **_k: True)

        root = headless_tk.widget(tcl_error=tcl_error)
        rec_dir = tmp_path / "recordings"
        rec_dir.mkdir(parents=True, exist_ok=True)
        controls = LiveControls()
        controls.rotation[PRIMARY].set(primary_rot)
        flags = LiveFlags(recording_ready=False, dual_active=False)
        checks_refreshed: list[int] = []
        rec_panel = SimpleNamespace(
            **{
                k: _VarBox(v)
                for k, v in dict(
                    record_dir_var=str(rec_dir),
                    auto_var=False,
                    auto_scale_var=100.0,
                    auto_compare_var=False,
                    auto_compare_scale_var=0.0,
                    auto_compare_hint_var="",
                    record_skeleton_var=False,
                    status_var="",
                ).items()
            },
            front_pool=SimpleNamespace(set=_noop),
            side_pool=SimpleNamespace(set=_noop),
            pool_paths=lambda _v: (),
            set_pool_status=_noop,
            is_open=lambda: True,
            set_manual_locked=_noop,
            set_record_state=_noop,
            set_auto_enabled=_noop,
            set_can_record=_noop,
        )
        preview = _SpyPreview(root)
        ws_panel = panel_mod.ExamWorkspacePanel(root, root=root)
        window = SimpleNamespace(
            root=root,
            preview=preview,
            result_panel=SimpleNamespace(clear=_noop, grid_remove=_noop),
            recording=rec_panel,
            exam_workspace=ws_panel,
            practice=SimpleNamespace(
                controls=SimpleNamespace(refresh_checks_button=lambda: checks_refreshed.append(1))
            ),
            show_exam=_noop,
            show_preview_page=_noop,
        )
        host = _build_host_and_rec(root, window, controls, flags, rec_dir, {"on": False})
        setup = ExamSetupController(store)
        ctrl = ExamWorkspaceController(host, ws_panel, setup=setup, restore=True)
        try:
            yield SimpleNamespace(
                ctrl=ctrl,
                setup=setup,
                panel=ws_panel,
                host=host,
                preview=preview,
                controls=controls,
                alerts=alerts,
                checks_refreshed=checks_refreshed,
                record_dir=rec_dir,
                store=store,
            )
        finally:
            ctrl.exam.close()
            host.exam_scorebooks.close_all()


def _seed_history_run(record_dir: Path, cfg: ExamScoringConfig, *, phase: str = "paused") -> Path:
    run_dir = record_dir / "exam_hist_01"
    run_dir.mkdir(parents=True, exist_ok=True)
    roster = [ExamCandidate(1, "001", "张三"), ExamCandidate(2, "002", "李四")]
    book = ExamScorebook(
        path=run_dir / "成绩汇总.xlsx",
        run_dir=run_dir,
        exam_config=cfg,
        roster=roster,
        run_id="run-hist-01",
        session_phase=phase,
    )
    book.load_candidates(roster)
    save_exam_session(run_dir, book, phase=phase)
    book.close()
    return run_dir


def test_shared_settings_parsers_and_lossless_formatters() -> None:
    # 拒绝 bool / numpy bool / 下划线 / 空白 / 非有限值，并把 -0.0 归零
    assert ss.parse_finite_float("-0.0") == 0.0
    assert math.copysign(1.0, ss.parse_finite_float("-0.0") or 0.0) == 1.0
    for bad in (True, False, np.bool_(True), "", "   ", "1_000", "nan", math.inf, -math.inf):
        assert ss.parse_finite_float(bad) is None
        with pytest.raises(ValueError):
            ss.parse_bounded_float(bad, field_name="测试值", min_val=0.0, max_val=100.0)

    assert ss.validate_roi_rotate(None) is None
    assert ss.validate_roi_rotate(90) == 90
    for bad_rot in (True, 1.5, "90"):
        with pytest.raises(ValueError):
            ss.validate_roi_rotate(bad_rot)

    raw_prefs = {
        "exam_post_call_guard_s": True,
        "exam_inter_student_gap_s": 999.0,
        "exam_enter_stable_s": "nan",
        "exam_empty_hold_s": "2.5",
        "exam_min_record_s": False,
    }
    expected = ExamSessionConfig(1.5, 2.0, 0.8, 2.5, 3.0)
    assert ss.read_timing_config(raw_prefs) == expected
    assert exam_rules_session_config(raw_prefs) == expected

    third = 1.0 / 3.0
    assert ss.format_roi_summary((0.2345, 0.1, 0.8, 0.95)) == "(0.23, 0.10)-(0.80, 0.95)"
    assert ss.format_roi_input(0.2) == "0.20"
    assert ss.format_roi_input(0.2345) == "0.2345"
    assert float(ss.format_roi_input(third)) == third
    assert ss.format_roi_input(-0.0) == "0.00"
    assert ss.format_timing_input(3.0) == "3"
    assert float(ss.format_timing_input(2.3456789)) == 2.3456789

    assert ss.format_percent_input(0.29 * 100.0) == "29"
    assert ss.format_percent_input(0.14 * 100.0) == "14"
    assert ss.format_percent_input(0.57 * 100.0) == "57"
    assert ss.format_percent_input(100.0 - 23.45) == "76.55"
    assert ss.resolve_config_weights("23.45", "23.45", 0.2345, 0.7655) == (0.2345, 0.7655)
    assert ss.resolve_config_weights("23.4", "23.45", 0.2345, 0.7655) == (0.234, 0.766)
    assert ss.resolve_config_weights("abc", "23.45", 0.2345, 0.7655) == (0.2345, 0.7655)

    assert ss.format_deduction_input(None) == ""
    assert ss.format_deduction_input(-1.0) == ""
    assert ss.format_deduction_input(0.0) == "0"
    assert ss.format_deduction_input(5.0) == "5"
    assert float(ss.format_deduction_input(third)) == third
    with pytest.raises(ValueError, match="检查项 ID"):
        ss.validate_deduction_bounds(5.0, {"": 2.0})


def test_advanced_partial_invalid_rejects_atomically_and_keeps_draft(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    pref_file = tmp_path / "custom_prefs.json"
    store = PreferenceStore(lambda: pref_file)
    store.update(
        {EXAM_INTER_STUDENT_GAP_S: 2.0, EXAM_ROI: (0.2, 0.1, 0.8, 0.9), EXAM_ROI_ROTATE: 0},
        strict=True,
    )
    before_bytes = pref_file.read_bytes()
    with _workspace_stack(monkeypatch, headless_tk, tmp_path, store) as ws:
        writes = _spy_pref_updates(monkeypatch)
        ws.panel.setup.timing_vars["inter_student_gap_s"].set("3")
        ws.panel.setup.roi_vars[0].set("0.9")
        ws.panel.setup.apply_advanced_btn.command()

        assert writes == []
        assert pref_file.read_bytes() == before_bytes
        assert ws.ctrl.exam.session.config.inter_student_gap_s == 2.0
        assert ws.ctrl.exam.roi == (0.2, 0.1, 0.8, 0.9)
        assert ws.controls.occupancy.get().roi == (0.2, 0.1, 0.8, 0.9)
        assert ws.panel.setup.timing_vars["inter_student_gap_s"].get() == "3"
        assert ws.panel.setup.roi_vars[0].get() == "0.9"
        assert any(kind == "error" for kind, _t, _m in ws.alerts)

        # 非法节拍 + 合法 ROI：整组拒收，零写盘，保留草稿
        ws.alerts.clear()
        ws.panel.setup.timing_vars["inter_student_gap_s"].set("-1")
        ws.panel.setup.roi_vars[0].set("0.25")
        ws.panel.setup.apply_advanced_btn.command()
        assert writes == []
        assert pref_file.read_bytes() == before_bytes
        assert ws.ctrl.exam.roi == (0.2, 0.1, 0.8, 0.9)
        assert ws.panel.setup.timing_vars["inter_student_gap_s"].get() == "-1"
        assert ws.panel.setup.roi_vars[0].get() == "0.25"
        assert any(kind == "error" for kind, _t, _m in ws.alerts)


def test_precision_preservation_explicit_edit_and_unsaved_start(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    pref_file = tmp_path / "user_prefs.json"
    third = 1.0 / 3.0
    pref_file.write_text(
        json.dumps(
            {
                "exam_actions": ["stance"],
                "exam_scoring_mode": "rules_only",
                "exam_similarity_weight": 0.2345,
                "exam_rule_weight": 0.7655,
                "exam_inter_student_gap_s": 2.3456789,
                "exam_roi_norm": [0.2345, 0.1, third, 0.95],
                "exam_roi_rotate": 0,
            }
        ),
        encoding="utf-8",
    )
    store = PreferenceStore(lambda: pref_file)
    with _workspace_stack(monkeypatch, headless_tk, tmp_path, store) as ws:
        writes = _spy_pref_updates(monkeypatch)
        assert "0.23" in ws.panel.setup.roi_summary_var.get()
        assert ws.panel.setup.roi_vars[0].get() == "0.2345"
        assert float(ws.panel.setup.roi_vars[2].get()) == third
        assert ws.panel.setup.timing_vars["inter_student_gap_s"].get() == "2.3456789"
        assert ws.panel.setup.sim_pct_var.get() == "23.45"
        assert ws.panel.setup.rule_pct_var.get() == "76.55"

        # 权重浮点尾噪收敛与高精度/非归一化基线保护
        base = dict(actions=("stance",), scoring_mode="hybrid")
        ws.panel.set_config(ExamScoringConfig(**base, similarity_weight=0.29, rule_weight=0.71))
        assert (ws.panel.setup.sim_pct_var.get(), ws.panel.setup.rule_pct_var.get()) == ("29", "71")
        for sw, rw in ((third, 1.0 - third), (2.0, 3.0)):
            ws.panel.set_config(ExamScoringConfig(**base, similarity_weight=sw, rule_weight=rw))
            ws.panel.setup.sim_pct_var.set("abc")
            ws.panel.setup.sim_entry.trigger("<FocusOut>")
            got = ws.panel.setup.get_config()
            assert (got.similarity_weight, got.rule_weight) == (sw, rw)
        ws.panel.setup.sim_pct_var.set("23.4")
        ws.panel.setup.sim_entry.trigger("<Return>")
        got = ws.panel.setup.get_config()
        assert (got.similarity_weight, got.rule_weight) == (0.234, 0.766)

        # 不编辑 ROI 直接保存高级参数：写盘 1 次并保住 0.2345 与逐比特 1/3
        writes.clear()
        ws.panel.setup.apply_advanced_btn.command()
        assert len(writes) == 1
        assert store.get(EXAM_ROI)[0] == 0.2345
        assert store.get(EXAM_ROI)[2] == third

        # 主动改为 "0.23" 并点击保存：精确落盘为 0.23（写盘 1 次）
        writes.clear()
        ws.panel.setup.roi_vars[0].set("0.23")
        ws.panel.setup.apply_advanced_btn.command()
        assert len(writes) == 1
        assert store.get(EXAM_ROI)[0] == 0.23
        assert ws.ctrl.exam.roi[0] == 0.23

        # 载入 0.2345 并填入未保存草稿 "0.9"，挂载名单后直接开考：零写盘且沿用 0.2345
        ws.ctrl.on_config_changed(ExamScoringConfig(actions=("stance",), scoring_mode="rules_only"))
        store.update({EXAM_ROI: (0.2345, 0.1, 0.8, 0.95)}, strict=True)
        ws.panel.set_roi((0.2345, 0.1, 0.8, 0.95))
        ws.panel.setup.roi_vars[0].set("0.9")
        ws.ctrl.exam.session.load_roster([ExamCandidate(1, "001", "张三")])
        writes.clear()
        ws.ctrl.on_start()
        assert ws.ctrl.exam.scorebook is not None
        assert writes == []
        assert store.get(EXAM_ROI)[0] == 0.2345
        assert ws.ctrl.exam.roi[0] == 0.2345
        assert ws.controls.occupancy.get().roi[0] == 0.2345
        assert ws.panel.setup.roi_vars[0].get() == "0.9"
        ws.ctrl.exam.event("abort_exam")


def test_os_error_zero_runtime_pollution_and_snapshot_isolation(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    pref_file = tmp_path / "isolated_prefs.json"
    store = PreferenceStore(lambda: pref_file)
    default_path = PreferenceStore().path()
    default_before = default_path.read_bytes() if default_path.exists() else None
    store.update(
        {
            EXAM_INTER_STUDENT_GAP_S: 2.0,
            EXAM_ROI: (0.2, 0.1, 0.8, 0.9),
            EXAM_ROI_ROTATE: 0,
            PRACTICE_DISABLED_CHECKS: (),
            EXAM_ROSTER_PATH: str(tmp_path / "missing_roster.xlsx"),
        },
        strict=True,
    )
    before_bytes = pref_file.read_bytes()
    with _workspace_stack(monkeypatch, headless_tk, tmp_path, store) as ws:
        assert (default_path.read_bytes() if default_path.exists() else None) == default_before
        assert load_workspace_roi(ws.host, ws.setup) == (0.2, 0.1, 0.8, 0.9)

        def _disk_err(_self: PreferenceStore, _vals: dict[object, object], **_kw: object) -> None:
            raise OSError("权限拒绝")

        monkeypatch.setattr(PreferenceStore, "update", _disk_err)

        ws.panel.setup.timing_vars["inter_student_gap_s"].set("4")
        ws.panel.setup.roi_vars[0].set("0.25")
        ws.panel.setup.apply_advanced_btn.command()
        assert pref_file.read_bytes() == before_bytes
        assert ws.ctrl.exam.session.config.inter_student_gap_s == 2.0
        assert ws.ctrl.exam.roi == (0.2, 0.1, 0.8, 0.9)
        assert ws.panel.setup.timing_vars["inter_student_gap_s"].get() == "4"
        assert ws.panel.setup.roi_vars[0].get() == "0.25"

        ws.ctrl.on_open_rules()
        dlg = ws.panel.checks_dialog
        assert dlg is not None
        cid0 = catalog_checks("left")[0]["id"]
        before_rules_btn = ws.panel.setup.rules_btn.cget("text")
        dlg.vars[cid0].set(False)
        assert dlg.save() is False
        assert dlg.is_open()
        assert ws.panel.setup.rules_btn.cget("text") == before_rules_btn
        assert ws.checks_refreshed == []
        assert store.get(PRACTICE_DISABLED_CHECKS) == ()
        dlg.close()

        ws.ctrl.on_toggle_roi(True)
        ws.preview.drag_roi((0.3, 0.2, 0.7, 0.8))
        assert ws.ctrl.exam.roi == (0.2, 0.1, 0.8, 0.9)
        assert ws.preview.roi == (0.2, 0.1, 0.8, 0.9)

        ws.alerts.clear()
        ws.ctrl.on_config_changed(ExamScoringConfig(actions=("stance",)))
        assert any(kind == "error" for kind, _t, _m in ws.alerts)
        errs = ws.ctrl.on_validate(ExamScoringConfig(actions=("stance",)))
        assert errs and "权限拒绝" in errs[0]
        ws.ctrl.on_reset_timing()
        assert ws.ctrl.exam.session.config.inter_student_gap_s == 2.0

        view_errors, view_rois, occ_rois = [], [], []
        fake_view = SimpleNamespace(
            error=lambda _t, m: view_errors.append(m),
            set_roi=view_rois.append,
            set_status=lambda _s: pytest.fail("失败不应更新已保存状态"),
        )
        fake_occ = SimpleNamespace(set_roi=occ_rois.append)
        for vals in ((0.25, 0.15, 0.75, 0.85), (True, 0.1, 0.8, 0.9)):
            assert (
                save_validated_roi(
                    lambda v=vals: v, host=ws.host, occupancy=fake_occ, view=fake_view, store=store
                )
                is None
            )
        assert view_errors and "权限拒绝" in view_errors[0]
        assert view_rois == [] and occ_rois == []


def _make_practice_controller(
    monkeypatch: pytest.MonkeyPatch,
    practice_mod: Any,
    controls: LiveControls,
    preview: _SpyPreview,
) -> tuple[Any, list[str]]:
    errors: list[str] = []
    monkeypatch.setattr(
        practice_mod.messagebox, "showerror", lambda _t, m, **_k: errors.append(str(m))
    )
    window = SimpleNamespace(
        root=FakeWidget(),
        practice=SimpleNamespace(
            controls=SimpleNamespace(
                identity=lambda: {"student_id": "001", "action": "stance", "stance": "left"},
                on_record_updated=None,
                refresh_checks_button=_noop,
                close_dialogs=_noop,
                set_recording=_noop,
                close=_noop,
            ),
            status_var=_VarBox(""),
            set_roi_editing=_noop,
            set_result_text=_noop,
            set_buttons=_noop,
        ),
        preview=preview,
        status=SimpleNamespace(status_var=_VarBox("")),
        result_panel=SimpleNamespace(clear=_noop),
        show_practice=_noop,
        show_preview_page=_noop,
        capture=SimpleNamespace(start_btn=FakeWidget(), stop_btn=FakeWidget()),
    )
    ctrl = practice_mod.PracticeController(
        window,
        session=SimpleNamespace(
            active=lambda: False, start=_noop, stop=_noop, set_running_controls=_noop
        ),
        cameras=SimpleNamespace(dual_selection_problem=lambda: None, sync_warmup=_noop),
        recording=SimpleNamespace(
            state="idle",
            preflight_context=lambda **kw: PreflightContext(
                identity_error=kw.get("identity_error"), cameras_error=kw.get("cameras_error")
            ),
        ),
        modes=ModeManager(),
        workflows=WorkflowHost(ScorebookRegistry()),
        controls=controls,
        flags=SimpleNamespace(exam_locked=False, recording_ready=False, closing=False),
        exam=lambda: None,
        announcer_factory=lambda: SimpleNamespace(close=_noop),
    )
    return ctrl, errors


def test_cross_mode_practice_exam_sync_and_restart_unknown_keys(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    store = PreferenceStore()
    pref_file = store.path()
    pref_file.write_text(json.dumps({"future_custom_key": {"v": [1, 2]}}), encoding="utf-8")
    writes = _spy_pref_updates(monkeypatch)
    practice_preview = _SpyPreview()
    controls = LiveControls()
    controls.rotation[PRIMARY].set(90)
    with headless_tk.modules("apps.tk.controllers.practice") as ((practice_mod,), _tcl):
        p_ctrl, practice_errors = _make_practice_controller(
            monkeypatch, practice_mod, controls, practice_preview
        )
        p_ctrl.enter()
        p_ctrl.toggle_roi()
        writes.clear()
        practice_preview.drag_roi((0.2345, 0.1234, 0.8765, 0.9123))
        assert len(writes) == 1
        assert store.get(EXAM_ROI) == (0.2345, 0.1234, 0.8765, 0.9123)
        assert store.get(EXAM_ROI_ROTATE) == 90
        orig_update = PreferenceStore.update

        def _fail_once(_self: PreferenceStore, _vals: dict[object, object], **_kw: object) -> None:
            raise OSError("练习写失败")

        monkeypatch.setattr(PreferenceStore, "update", _fail_once)
        practice_preview.drag_roi((0.3, 0.3, 0.7, 0.7))
        assert controls.occupancy.get().roi == (0.2345, 0.1234, 0.8765, 0.9123)
        assert practice_preview.roi == (0.2345, 0.1234, 0.8765, 0.9123)
        assert practice_errors and "练习写失败" in practice_errors[-1]
        monkeypatch.setattr(PreferenceStore, "update", orig_update)
        p_ctrl.exit()
        cid0, cid1 = catalog_checks("left")[0]["id"], catalog_checks("left")[1]["id"]
        save_practice_disabled_checks((cid0,))
        with _workspace_stack(monkeypatch, headless_tk, tmp_path, store) as ws:
            assert ws.ctrl.exam.roi == (0.2345, 0.1234, 0.8765, 0.9123)
            assert ws.controls.rotation_of(PRIMARY) == 90
            assert cid0 in ws.setup.load_config().disabled_checks
            writes = _spy_pref_updates(monkeypatch)
            ws.ctrl.on_open_rules()
            dlg = ws.panel.checks_dialog
            assert dlg is not None
            dlg.vars[cid1].set(False)
            assert dlg.default_deduction_var is not None
            dlg.default_deduction_var.set("8.5")
            dlg.deduction_vars[cid1].set("12")
            assert dlg.save() is True
            assert len(writes) == 1
            assert load_practice_disabled_checks(store) == (cid0, cid1)
            assert ws.checks_refreshed == [1]
            writes.clear()
            ws.ctrl.on_toggle_roi(True)
            ws.preview.drag_roi((0.18, 0.12, 0.82, 0.88))
            assert len(writes) == 1
        restarted = ExamSetupController(PreferenceStore(lambda: pref_file))
        assert pref_file.name == "user_prefs.json"
        raw = json.loads(pref_file.read_text(encoding="utf-8"))
        assert raw["future_custom_key"] == {"v": [1, 2]}
        assert raw["exam_roi_norm"] == [0.18, 0.12, 0.82, 0.88]
        assert raw["exam_roi_rotate"] == 90
        assert raw["practice_disabled_checks"] == [cid0, cid1]
        assert raw["exam_default_deduction"] == 8.5
        assert raw["exam_rule_deductions"] == {cid1: 12.0}
        assert restarted.load_roi() == (0.18, 0.12, 0.82, 0.88)
        p_ctrl.enter()
        assert controls.occupancy.get().roi == (0.18, 0.12, 0.82, 0.88)
        p_ctrl.exit()
        with pytest.raises(ValueError):
            save_shared_roi((True, 0.1, 0.8, 0.9), controls=controls, store=store)


def test_history_session_freeze_blocks_mutations_and_preserves_global_prefs(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    pref_file = tmp_path / "user_prefs.json"
    store = PreferenceStore(lambda: pref_file)
    store.update({EXAM_ROI: (0.2345, 0.1, 0.8, 0.95), EXAM_INTER_STUDENT_GAP_S: 2.0}, strict=True)
    before_bytes = pref_file.read_bytes()
    with _workspace_stack(monkeypatch, headless_tk, tmp_path, store) as ws:
        hist_cfg = ExamScoringConfig(
            actions=("stance",), scoring_mode="rules_only", default_deduction=9.0
        )
        run_dir = _seed_history_run(ws.record_dir, hist_cfg, phase="paused")
        writes = _spy_pref_updates(monkeypatch)
        assert ws.ctrl.open_history_for_review(run_dir) is True
        ws.ctrl.on_config_changed(ExamScoringConfig(actions=("front_straight",)))
        ws.ctrl.on_apply_advanced({"inter_student_gap_s": "5"}, (0.1, 0.1, 0.9, 0.9))
        ws.ctrl.on_reset_timing()
        ws.ctrl.on_toggle_roi(True)
        ws.ctrl.on_retest()
        assert writes == []
        assert pref_file.read_bytes() == before_bytes
        assert store.get(EXAM_ROI)[0] == 0.2345
        assert ws.ctrl.resume_history_session(run_dir) is True
        assert writes == [] and pref_file.read_bytes() == before_bytes
        assert ws.ctrl.exam.exam_config.default_deduction == 9.0
        assert store.get(EXAM_ROI)[0] == 0.2345
        ws.ctrl.exam.event("abort_exam")
        ws.ctrl.exam.clear_scorebook_state()
        assert ws.ctrl.exam.roi[0] == 0.2345
        assert store.get(EXAM_ROI)[0] == 0.2345


def test_real_tk_shared_settings_roundtrip(tmp_path: Path) -> None:
    try:
        import tkinter as tk
    except ImportError:
        pytest.skip("无 tkinter 环境，跳过真实 Tk 回归")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("无显示服务，跳过真实 Tk 回归")
    root.withdraw()
    try:
        from apps.tk.controllers.exam_workspace_ctrl import ExamWorkspaceController
        from apps.tk.controllers.flags import LiveFlags
        from apps.tk.views.exam_workspace.panel import ExamWorkspacePanel

        pref_file = tmp_path / "user_prefs.json"
        store = PreferenceStore(lambda: pref_file)
        store.update(
            {EXAM_ROI: (0.2345, 0.1, 0.8, 0.95), EXAM_INTER_STUDENT_GAP_S: 2.0}, strict=True
        )
        controls = LiveControls()
        flags = LiveFlags(recording_ready=False, dual_active=False)
        panel = ExamWorkspacePanel(root, root=root)
        window = SimpleNamespace(
            root=root,
            preview=_SpyPreview(root),
            result_panel=SimpleNamespace(clear=_noop, grid_remove=_noop),
            recording=SimpleNamespace(
                is_open=lambda: True,
                set_manual_locked=_noop,
                set_record_state=_noop,
                set_auto_enabled=_noop,
                set_can_record=_noop,
            ),
            exam_workspace=panel,
            practice=SimpleNamespace(controls=SimpleNamespace(refresh_checks_button=_noop)),
            show_exam=_noop,
            show_preview_page=_noop,
        )
        host = _build_host_and_rec(root, window, controls, flags, tmp_path / "rec", {"on": False})
        ctrl = ExamWorkspaceController(host, panel, setup=ExamSetupController(store), restore=False)
        assert "0.23" in panel.setup.roi_summary_var.get()
        assert panel.setup.roi_vars[0].get() == "0.2345"
        panel.setup.apply_advanced_btn.invoke()
        assert store.get(EXAM_ROI)[0] == 0.2345
        panel.setup.roi_vars[0].set("0.23")
        panel.setup.apply_advanced_btn.invoke()
        assert store.get(EXAM_ROI)[0] == 0.23
        assert ctrl.exam.roi[0] == 0.23
        # 部分非法整组拒收（避免弹真实 Tk 阻塞对话框，直接校验控制器拒绝写盘）
        panel.setup.timing_vars["inter_student_gap_s"].set("4")
        panel.setup.roi_vars[0].set("0.9")
        with pytest.raises(ValueError):
            ctrl.setup.save_advanced(panel.setup.get_timing_raw(), panel.setup.get_roi_raw())
        assert store.get(EXAM_INTER_STUDENT_GAP_S) == 2.0
        assert store.get(EXAM_ROI)[0] == 0.23
        ctrl.on_open_rules()
        dlg = panel.checks_dialog
        assert dlg is not None
        assert dlg.save() is True
    finally:
        root.destroy()
