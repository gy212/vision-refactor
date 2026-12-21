# -*- coding: utf-8 -*-
"""PR #152 复审回归：权重双基线防截断、配置提交同步与回滚、练考共享黄框复用及隔离 store 读写一致。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core.evaluation import ExamScoringConfig
from core.foundation import (
    EXAM_ROI,
    EXAM_ROSTER_PATH,
    EXAM_SIMILARITY_WEIGHT,
    EXAM_STANCE,
    PreferenceStore,
)
from core.live import LiveControls
from core.workflows import ModeManager, ScorebookRegistry, WorkflowHost, write_import_template

from apps.tk.controllers.exam import ExamController
from apps.tk.controllers.exam_setup import ExamSetupController
from apps.tk.controllers.exam_workspace_setup import ExamWorkspaceSetupActions
from apps.tk.controllers.session_config import SharedRoiEditor
from tests.tk_headless_doubles import FakeWidget, headless_tk  # noqa: F401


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


def _spy_updates(monkeypatch: pytest.MonkeyPatch) -> list[dict[object, object]]:
    calls: list[dict[object, object]] = []
    orig = PreferenceStore.update

    def _wrapped(self: PreferenceStore, values: dict[object, object], *, strict: bool = False):
        calls.append(dict(values))
        return orig(self, values, strict=strict)

    monkeypatch.setattr(PreferenceStore, "update", _wrapped)
    return calls


@contextmanager
def _workspace(
    monkeypatch: pytest.MonkeyPatch,
    headless: Any,
    tmp_path: Path,
    store: PreferenceStore,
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
    with headless.modules(*mod_names) as (mods, tcl_error):
        from apps.tk.controllers.exam_host import ExamHostAdapter
        from apps.tk.controllers.exam_workspace_ctrl import ExamWorkspaceController
        from apps.tk.controllers.flags import LiveFlags
        from apps.tk.controllers.recording import RecordingController

        monkeypatch.setattr(
            "apps.tk.controllers.recording_status.model_installed", lambda *_a, **_k: True
        )
        _w, setup_mod, _r, hist_mod, panel_mod, checks_mod = mods
        headless.patch_widgets(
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

        root = headless.widget(tcl_error=tcl_error)
        rec_dir = tmp_path / "recordings"
        rec_dir.mkdir(parents=True, exist_ok=True)
        controls = LiveControls()
        flags = LiveFlags(recording_ready=False, dual_active=False)
        sess_active = {"on": False}
        preview = _SpyPreview(root)
        panel = panel_mod.ExamWorkspacePanel(root, root=root)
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
        window = SimpleNamespace(
            root=root,
            preview=preview,
            result_panel=SimpleNamespace(clear=_noop, grid_remove=_noop),
            recording=rec_panel,
            exam_workspace=panel,
            practice=SimpleNamespace(controls=SimpleNamespace(refresh_checks_button=_noop)),
            show_exam=_noop,
            show_preview_page=_noop,
        )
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
            record_dir=rec_dir,
        )
        recording.build_service()
        host.attach(
            window,
            fake_session,
            SimpleNamespace(dual_selection_problem=lambda **_k: None),
            recording,
        )
        setup = ExamSetupController(store)
        ctrl = ExamWorkspaceController(host, panel, setup=setup, restore=True)
        try:
            yield SimpleNamespace(
                ctrl=ctrl,
                setup=setup,
                panel=panel,
                host=host,
                preview=preview,
                controls=controls,
                alerts=alerts,
                store=store,
            )
        finally:
            ctrl.exam.close()
            scorebooks.close_all()


def test_weight_baseline_preserved_and_untouched_blur_skips_write(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    store = PreferenceStore(lambda: tmp_path / "isolated_prefs.json")
    third = 1.0 / 3.0
    two_thirds = 1.0 - third
    with _workspace(monkeypatch, headless_tk, tmp_path, store) as ws:
        writes = _spy_updates(monkeypatch)
        for sw, rw in ((third, two_thirds), (2.0, 3.0)):
            cfg = ExamScoringConfig(
                actions=("stance",), scoring_mode="hybrid", similarity_weight=sw, rule_weight=rw
            )
            ws.panel.set_config(cfg)
            init_sim = ws.panel.setup.sim_pct_var.get()
            init_rule = ws.panel.setup.rule_pct_var.get()

            # 无编辑直接失焦或回车（相似度框与规则框双向）：零写盘且逐比特保真
            writes.clear()
            for entry in (ws.panel.setup.sim_entry, ws.panel.setup.rule_entry):
                for seq in ("<FocusOut>", "<Return>"):
                    entry.trigger(seq)
            assert writes == []
            got = ws.panel.setup.get_config()
            assert (got.similarity_weight, got.rule_weight) == (sw, rw)

            # 误输非法文本后失焦（双框双向）：恢复显示、保留基线、零写盘且逐比特保真
            for var, entry in (
                (ws.panel.setup.sim_pct_var, ws.panel.setup.sim_entry),
                (ws.panel.setup.rule_pct_var, ws.panel.setup.rule_entry),
            ):
                var.set("abc")
                entry.trigger("<FocusOut>")
                assert writes == []
                assert ws.panel.setup.sim_pct_var.get() == init_sim
                assert ws.panel.setup.rule_pct_var.get() == init_rule
                got = ws.panel.setup.get_config()
                assert (got.similarity_weight, got.rule_weight) == (sw, rw)

        # 主动编辑规则框为 25% 并回车：写入 (0.75, 0.25) 并更新已提交基线
        writes.clear()
        ws.panel.setup.rule_pct_var.set("25")
        ws.panel.setup.rule_entry.trigger("<Return>")
        assert len(writes) == 1
        assert store.get(EXAM_SIMILARITY_WEIGHT) == 0.75
        writes.clear()
        ws.panel.setup.sim_entry.trigger("<FocusOut>")
        assert writes == []
        assert ws.panel.setup.get_config().similarity_weight == 0.75


def test_config_changed_syncs_snapshot_and_rolls_back_widgets_on_os_error(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    store = PreferenceStore(lambda: tmp_path / "isolated_prefs.json")
    store.update(
        {
            EXAM_STANCE: "left",
            EXAM_SIMILARITY_WEIGHT: 0.4,
            EXAM_ROI: (0.2, 0.1, 0.8, 0.9),
        },
        strict=True,
    )
    with _workspace(monkeypatch, headless_tk, tmp_path, store) as ws:
        sec = ws.panel.setup
        ws.panel.set_config(
            ExamScoringConfig(
                actions=("stance",),
                scoring_mode="hybrid",
                similarity_weight=0.4,
                rule_weight=0.6,
                stance="left",
            )
        )
        ws.ctrl.on_config_changed(sec.get_config())

        # 保存新权重 25% 后，输入框暂存非法文本或清空再切实战式/勾动作，不得回退旧 0.4
        sec.sim_pct_var.set("25")
        sec.sim_entry.trigger("<Return>")
        assert store.get(EXAM_SIMILARITY_WEIGHT) == 0.25

        sec.sim_pct_var.set("bad")
        sec.stance_var.set("right")
        sec.stance_radios["right"].command()
        assert store.get(EXAM_SIMILARITY_WEIGHT) == 0.25
        assert store.get(EXAM_STANCE) == "right"

        sec.sim_pct_var.set("")
        sec.action_vars["front_straight"].set(True)
        sec.action_checks["front_straight"].command()
        assert store.get(EXAM_SIMILARITY_WEIGHT) == 0.25
        assert store.raw().get("exam_actions") == ["stance", "front_straight"]

        # 写盘抛 OSError：实战式、计分模式、动作与权重控件全部回滚，与后续开考读盘配置一致
        saved_cfg = ws.setup.load_config()
        orig_update = PreferenceStore.update

        def _disk_ro(_self: PreferenceStore, _vals: dict[object, object], **_kw: object) -> None:
            raise OSError("disk ro")

        monkeypatch.setattr(PreferenceStore, "update", _disk_ro)

        ws.alerts.clear()
        sec.stance_var.set("left")
        sec.stance_radios["left"].command()
        assert sec.stance_var.get() == "right"
        assert store.get(EXAM_STANCE) == "right"
        assert any(kind == "error" for kind, _t, _m in ws.alerts)

        sec.scoring_mode_var.set("rules_only")
        sec.mode_radios["rules_only"].command()
        assert sec.scoring_mode_var.get() == "hybrid"

        sec.action_vars["front_straight"].set(False)
        sec.action_checks["front_straight"].command()
        assert sec.selected_actions() == ("stance", "front_straight")

        sec.sim_pct_var.set("60")
        sec.sim_entry.trigger("<Return>")
        assert sec.sim_pct_var.get() == "25"
        assert sec.rule_pct_var.get() == "75"
        assert sec.get_config().similarity_weight == saved_cfg.similarity_weight

        # 切到可免模板直接开考的单动作纯规则态，再次验证写盘失败回滚后 on_start() 读盘一致
        monkeypatch.setattr(PreferenceStore, "update", orig_update)
        sec.action_vars["front_straight"].set(False)
        sec.action_checks["front_straight"].command()
        sec.scoring_mode_var.set("rules_only")
        sec.mode_radios["rules_only"].command()
        roster_xlsx = write_import_template(tmp_path / "roster.xlsx")
        ws.ctrl.exam.import_roster(roster_xlsx)

        monkeypatch.setattr(PreferenceStore, "update", _disk_ro)
        sec.stance_var.set("left")
        sec.stance_radios["left"].command()
        assert sec.stance_var.get() == "right"
        ws.ctrl.on_start()
        assert ws.ctrl.exam.exam_config.stance == "right"
        assert ws.ctrl.exam.exam_config.scoring_mode == "rules_only"
        assert ws.ctrl.exam.exam_config.similarity_weight == 0.25
        ws.ctrl.exam.event("abort_exam")


def test_shared_roi_editor_button_sync_and_corrupt_prefs_rollback(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    assert not hasattr(ExamWorkspaceSetupActions, "on_preview_roi_changed")
    store = PreferenceStore(lambda: tmp_path / "isolated_prefs.json")
    store.update({EXAM_ROI: (0.2, 0.1, 0.8, 0.9)}, strict=True)
    with _workspace(monkeypatch, headless_tk, tmp_path, store) as ws:
        sec = ws.panel.setup
        sec.toggle_roi_edit()
        assert ws.preview.editable is True
        assert sec.roi_toggle_btn.cget("text") == "完成黄框框选"

        # 保存高级参数后预览编辑与按钮文案同步复位，下次单击即可重新进入编辑
        sec.apply_advanced_btn.command()
        assert ws.preview.editable is False
        assert sec.roi_toggle_btn.cget("text") == "框选站位黄框"
        sec.toggle_roi_edit()
        assert ws.preview.editable is True
        assert sec.roi_toggle_btn.cget("text") == "完成黄框框选"

        # 考试端经 SharedRoiEditor 拖拽写盘失败：回滚至内存已提交 ROI
        orig_update = PreferenceStore.update

        def _fail_ro(_self: PreferenceStore, _vals: dict[object, object], **_kw: object) -> None:
            raise OSError("ro")

        monkeypatch.setattr(PreferenceStore, "update", _fail_ro)
        ws.preview.drag_roi((0.3, 0.2, 0.7, 0.8))
        assert ws.ctrl.exam.roi == (0.2, 0.1, 0.8, 0.9)
        assert ws.controls.occupancy.get().roi == (0.2, 0.1, 0.8, 0.9)
        assert ws.preview.roi == (0.2, 0.1, 0.8, 0.9)
        monkeypatch.setattr(PreferenceStore, "update", orig_update)

    # 偏好文件损坏不可读且写盘失败时，SharedRoiEditor 回滚至内存 LiveControls ROI（不跳回默认）
    corrupt_file = tmp_path / "corrupt_prefs.json"
    corrupt_file.write_text("{corrupt", encoding="utf-8")
    corrupt_store = PreferenceStore(lambda: corrupt_file)
    controls = LiveControls()
    controls.set_roi((0.25, 0.15, 0.75, 0.85))
    preview = _SpyPreview()
    errors: list[tuple[str, str]] = []
    editor = SharedRoiEditor(
        SimpleNamespace(preview=preview),
        SimpleNamespace(set_roi_editing=_noop),
        controls,
        on_error=lambda title, msg: errors.append((title, msg)),
        store=corrupt_store,
    )
    editor.sync(True, roi=(0.25, 0.15, 0.75, 0.85), show_readonly=True)
    monkeypatch.setattr(
        PreferenceStore,
        "update",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("ro")),
    )
    assert editor.on_drag_changed((0.3, 0.3, 0.7, 0.7)) is None
    assert controls.occupancy.get().roi == (0.25, 0.15, 0.75, 0.85)
    assert preview.roi == (0.25, 0.15, 0.75, 0.85)
    assert errors and errors[0][0] == "站位黄框保存失败"


def test_isolated_store_end_to_end_roster_and_roi_persistence(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    iso_file = tmp_path / "isolated_prefs.json"
    iso_store = PreferenceStore(lambda: iso_file)
    iso_store.update({EXAM_ROI: (0.22, 0.12, 0.78, 0.88)}, strict=True)
    default_path = PreferenceStore().path()
    default_before = default_path.read_bytes() if default_path.exists() else None
    roster_xlsx = write_import_template(tmp_path / "roster.xlsx")

    with _workspace(monkeypatch, headless_tk, tmp_path, iso_store) as ws:
        ws.ctrl.exam.import_roster(roster_xlsx)
        assert iso_store.get(EXAM_ROSTER_PATH) == str(roster_xlsx.resolve())
        assert (default_path.read_bytes() if default_path.exists() else None) == default_before
        assert PreferenceStore().get(EXAM_ROSTER_PATH) == ""

        # 直接传 store 给 ExamController（不传 prefs）亦按隔离 store 初始化与写入
        standalone = ExamController(
            ws.host, ws.ctrl, store=iso_store, announcer=SimpleNamespace(close=_noop), restore=True
        )
        try:
            assert standalone.roi == (0.22, 0.12, 0.78, 0.88)
            assert len(standalone.session.rows) == 2
            assert standalone.save_roi(lambda: (0.15, 0.12, 0.85, 0.88)) is True
            assert iso_store.get(EXAM_ROI) == (0.15, 0.12, 0.85, 0.88)
            assert (default_path.read_bytes() if default_path.exists() else None) == default_before
        finally:
            standalone.close()

    # 重建同一隔离 store 的工作台（restore=True）：正确恢复 2 名考生与新 ROI
    with _workspace(monkeypatch, headless_tk, tmp_path, iso_store) as reopened:
        assert len(reopened.ctrl.exam.session.rows) == 2
        assert reopened.ctrl.exam.roi == (0.15, 0.12, 0.85, 0.88)
        assert (default_path.read_bytes() if default_path.exists() else None) == default_before


@pytest.mark.parametrize(
    ("trigger", "raw_sim", "expected_weight", "expected_sim", "expected_rule"),
    [
        ("stance", "60", 0.6, "60", "40"),
        ("action", "70", 0.7, "70", "30"),
        ("stance", "150", 1.0, "100", "0"),
        ("action", "-10", 0.0, "0", "100"),
    ],
)
def test_unsubmitted_weight_syncs_widgets_on_other_control_click(
    monkeypatch: pytest.MonkeyPatch,
    headless_tk: Any,
    tmp_path: Path,
    trigger: str,
    raw_sim: str,
    expected_weight: float,
    expected_sim: str,
    expected_rule: str,
) -> None:
    store = PreferenceStore(lambda: tmp_path / "isolated_prefs.json")
    store.update({EXAM_STANCE: "left", EXAM_SIMILARITY_WEIGHT: 0.4}, strict=True)
    with _workspace(monkeypatch, headless_tk, tmp_path, store) as ws:
        sec = ws.panel.setup
        ws.panel.set_config(
            ExamScoringConfig(
                actions=("stance",),
                scoring_mode="hybrid",
                similarity_weight=0.4,
                rule_weight=0.6,
                stance="left",
            )
        )
        ws.ctrl.on_config_changed(sec.get_config())
        writes = _spy_updates(monkeypatch)

        # 修改相似度输入框但不按回车，直接点击实战式单选钮或勾选考题复选框
        sec.sim_pct_var.set(raw_sim)
        if trigger == "stance":
            sec.stance_var.set("right")
            sec.stance_radios["right"].command()
            assert store.get(EXAM_STANCE) == "right"
        else:
            sec.action_vars["front_straight"].set(True)
            sec.action_checks["front_straight"].command()
            assert store.raw().get("exam_actions") == ["stance", "front_straight"]

        assert len(writes) == 1
        assert store.get(EXAM_SIMILARITY_WEIGHT) == expected_weight
        assert sec.sim_pct_var.get() == expected_sim
        assert sec.rule_pct_var.get() == expected_rule
        assert sec.weight_scale_var.get() == expected_weight * 100.0
        assert (
            sec.weight_summary_var.get()
            == f"当前权重：相似度 {expected_sim}% + 规则 {expected_rule}% = 100%"
        )

        # 随后对两个权重输入框触发回车或失焦均零写盘且保留已提交权重
        writes.clear()
        for entry in (sec.sim_entry, sec.rule_entry):
            for seq in ("<Return>", "<FocusOut>"):
                entry.trigger(seq)
        assert writes == []
        assert store.get(EXAM_SIMILARITY_WEIGHT) == expected_weight
        assert sec.sim_pct_var.get() == expected_sim
        assert sec.rule_pct_var.get() == expected_rule
        assert sec.weight_scale_var.get() == expected_weight * 100.0
        assert sec.get_config().similarity_weight == expected_weight

        # 滑块拖动路径仍即时同步且失焦零写盘
        writes.clear()
        sec.weight_scale.command("55")
        assert len(writes) == 1
        assert store.get(EXAM_SIMILARITY_WEIGHT) == 0.55
        assert sec.sim_pct_var.get() == "55"
        assert sec.rule_pct_var.get() == "45"
        assert sec.weight_scale_var.get() == 55.0
        assert sec.weight_summary_var.get() == "当前权重：相似度 55% + 规则 45% = 100%"
        writes.clear()
        sec.sim_entry.trigger("<FocusOut>")
        sec.rule_entry.trigger("<FocusOut>")
        assert writes == []
