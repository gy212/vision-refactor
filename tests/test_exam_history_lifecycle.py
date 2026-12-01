# -*- coding: utf-8 -*-
"""考试工作台生命周期与隔离回归：运行态历史拦截、只读历史全周期零写盘、挂载锁控与换名单草稿还原。"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import openpyxl  # noqa: F401 - 预加载避免 headless_tk 还原 sys.modules 竞态
import pytest

from core.evaluation import ExamScoringConfig, recalculate_exam_scores
from core.foundation import PRACTICE_DISABLED_CHECKS, PreferenceStore
from core.live import LiveControls
from core.workflows import (
    ExamCandidate,
    ExamScorebook,
    ExamSession,
    ExamSessionConfig,
    ModeManager,
    ScorebookRegistry,
    WorkflowHost,
    save_exam_session,
    write_import_template,
)
from tests.tk_headless_doubles import FakeWidget


class _VarStub:
    def __init__(self, value: Any = "") -> None:
        self.value = value

    def get(self) -> Any:
        return self.value

    def set(self, value: Any) -> None:
        self.value = value


class _TreeStub(FakeWidget):
    def __init__(self, master: Any = None, **kw: Any) -> None:
        super().__init__(master, **kw)
        self._items, self._order, self._sel = {}, [], ()

    def bind(self, _seq: str, _fn: Any) -> None:
        pass

    def insert(self, _p: str, _idx: str, *, iid: str = "", values: Any = (), **_kw: Any) -> str:
        key = str(iid or f"row_{len(self._order)}")
        self._items[key] = {"values": tuple(values)}
        if key not in self._order:
            self._order.append(key)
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


@contextmanager
def _lifecycle_stack(
    monkeypatch: pytest.MonkeyPatch,
    headless_tk: Any,
    tmp_path: Path,
    *,
    auto_ready: bool = True,
):
    mods_tuple = (
        "apps.tk.views.widgets",
        "apps.tk.views.exam_workspace.setup_section",
        "apps.tk.views.exam_workspace.run_section",
        "apps.tk.views.exam_workspace.history_dialog",
        "apps.tk.views.exam_workspace.panel",
        "apps.tk.views.practice_checks_dialog",
    )
    with headless_tk.modules(*mods_tuple) as (mods, tcl_error):
        from apps.tk.controllers.exam_host import ExamHostAdapter
        from apps.tk.controllers.flags import LiveFlags
        from apps.tk.controllers.recording import RecordingController

        monkeypatch.setattr(
            "apps.tk.controllers.recording_status.model_installed", lambda *_a, **_k: True
        )
        panel_mod = mods[4]
        headless_tk.patch_widgets(
            *mods,
            tcl_error=tcl_error,
            ttk_overrides={
                "Treeview": lambda m=None, **kw: _TreeStub(m, tcl_error=tcl_error, **kw)
            },
        )
        alerts: list[tuple[str, str, str]] = []
        for m in (mods[1], mods[3], panel_mod, mods[5]):
            monkeypatch.setattr(
                m.messagebox, "showinfo", lambda t, s, **_k: alerts.append(("info", str(t), str(s)))
            )
            monkeypatch.setattr(
                m.messagebox,
                "showerror",
                lambda t, s, **_k: alerts.append(("error", str(t), str(s))),
            )
            monkeypatch.setattr(m.messagebox, "askyesno", lambda *_a, **_k: True)

        root = headless_tk.widget(tcl_error=tcl_error)
        record_dir = tmp_path / "recordings"
        record_dir.mkdir(parents=True, exist_ok=True)
        scorebooks, modes, controls = ScorebookRegistry(), ModeManager(), LiveControls()
        workflows = WorkflowHost(scorebooks)
        flags = LiveFlags(recording_ready=False, dual_active=False)

        def noop(*_a: Any, **_k: Any) -> None:
            return None

        rec_panel = SimpleNamespace(
            **{
                k: _VarStub(v)
                for k, v in dict(
                    record_dir_var=str(record_dir),
                    auto_var=False,
                    auto_scale_var=100.0,
                    auto_compare_var=False,
                    auto_compare_scale_var=0.0,
                    auto_compare_hint_var="",
                    record_skeleton_var=False,
                    status_var="",
                ).items()
            },
            front_pool=SimpleNamespace(set=noop),
            side_pool=SimpleNamespace(set=noop),
            pool_paths=lambda _v: (),
            set_pool_status=noop,
            is_open=lambda: True,
            set_manual_locked=noop,
            set_record_state=noop,
            set_auto_enabled=noop,
            set_can_record=noop,
        )
        result_panel = SimpleNamespace(
            clear=noop,
            grid_remove=noop,
            set_exam_result=noop,
            select_check=noop,
            check_tree=SimpleNamespace(get_children=lambda: ()),
        )
        ws_panel = panel_mod.ExamWorkspacePanel(root, root=root)
        window = SimpleNamespace(
            root=root,
            preview=SimpleNamespace(frame=FakeWidget(root), set_roi_editable=noop),
            result_panel=result_panel,
            recording=rec_panel,
            exam_workspace=ws_panel,
            practice=SimpleNamespace(controls=SimpleNamespace(refresh_checks_button=noop)),
            show_exam=noop,
            show_exam_result_page=noop,
            show_preview_page=noop,
        )
        session_state = {"active": False}

        def start_session() -> None:
            session_state["active"] = True
            if auto_ready:
                flags.dual_active = flags.recording_ready = True

        def stop_session() -> None:
            session_state["active"] = flags.dual_active = flags.recording_ready = False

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
        host.attach(
            window,
            SimpleNamespace(
                start=start_session,
                stop=stop_session,
                active=lambda: session_state["active"],
                live_now=lambda: controls,
            ),
            SimpleNamespace(
                dual_selection_problem=lambda role_label="考试模式": None, sync_warmup=noop
            ),
            recording,
        )
        yield SimpleNamespace(
            host=host,
            ws_panel=ws_panel,
            panel_mod=panel_mod,
            record_dir=record_dir,
            alerts=alerts,
            flags=flags,
        )


def _seed_readonly_history(
    run_dir: Path,
    cfg: ExamScoringConfig,
    candidates: list[ExamCandidate],
    run_id: str,
    phase: str,
    *,
    pending: list[ExamCandidate] = (),
    timing: ExamSessionConfig | None = None,
    updated_at: str = "2020-01-01T00:00:00+08:00",
    mtime_ns: int = 1_577_836_800_000_000_000,
) -> tuple[Path, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = asdict(timing) if timing is not None else None
    book = ExamScorebook(
        path=run_dir / "成绩汇总.xlsx",
        run_dir=run_dir,
        exam_config=cfg,
        roster=candidates,
        run_id=run_id,
        session_phase=phase,
        session_config=cfg_dict,
    )
    book.load_candidates(candidates)
    scoring = recalculate_exam_scores(
        [
            {
                "action": cfg.actions[0],
                "checks": [
                    {
                        "check_id": "chk_a",
                        "label": "站架稳",
                        "phase": "hold",
                        "machine_status": "violation",
                        "deduction_points": cfg.default_deduction,
                    }
                ],
            }
        ],
        scoring_mode=cfg.scoring_mode,
        default_deduction=cfg.default_deduction,
        stance=cfg.stance,
    )
    book.update_row(
        book.rows[0],
        status="completed",
        scoring_mode=cfg.scoring_mode,
        combined_percent=scoring["combined_percent"],
        rule_score=scoring["rule_score"],
        combined_score=scoring["combined_score"],
        violation_count=scoring["violation_count"],
        total_deduction_points=scoring["total_deduction_points"],
        is_scoring_row=True,
        exam_scoring=scoring,
    )
    save_exam_session(
        run_dir,
        book,
        phase=phase,
        pending_queue=list(pending),
        exam_config=cfg,
        session_config=cfg_dict,
        run_id=run_id,
    )
    book.close()
    snap_path = run_dir / "exam_session.json"
    payload = json.loads(snap_path.read_text(encoding="utf-8"))
    payload["updated_at"] = updated_at
    snap_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    xlsx_path = run_dir / "成绩汇总.xlsx"
    os.utime(snap_path, ns=(mtime_ns, mtime_ns))
    os.utime(xlsx_path, ns=(mtime_ns, mtime_ns))
    return snap_path, xlsx_path


def test_running_and_starting_guards_block_history_load(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """[R2 P1-4] 控制器在启动等待期(starting)与考中运行态均拒绝替换当前会话并报错提示。"""
    with _lifecycle_stack(monkeypatch, headless_tk, tmp_path, auto_ready=False) as env:
        cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")
        hist_dir = env.record_dir / "exam_hist_guard"
        _seed_readonly_history(
            hist_dir, cfg, [ExamCandidate(1, "H1", "历史甲")], "hist_guard", "completed"
        )

        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view
        ep.replace_roster([ExamCandidate(1, "CUR1", "当前生")])
        env.ws_panel.setup.set_config(cfg)
        ws_ctrl.on_start(override_config=cfg)
        assert ep.awaiting_dual_start is True

        ws_ctrl.open_history_for_review(hist_dir)
        ws_ctrl.resume_history_session(hist_dir)
        assert ep.scorebook is None and ep.run_dir is None
        assert ep.session.rows[0].candidate.student_id == "CUR1"
        assert sum(1 for k, _, _ in env.alerts if k == "error") == 2

        env.flags.dual_active = env.flags.recording_ready = True
        ep.refresh()
        ep.session.phase = "recording"
        active_book = ep.scorebook
        active_dir = ep.run_dir
        env.alerts.clear()

        ws_ctrl.open_history_for_review(hist_dir)
        ws_ctrl.resume_history_session(hist_dir)
        assert ep.scorebook is active_book and ep.run_dir == active_dir
        assert ep.session.phase == "recording"
        assert sum(1 for k, _, _ in env.alerts if k == "error") == 2


def test_readonly_history_full_lifecycle_zero_disk_writes(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """[R2 P1-5] 只读打开历史后，退出工作台 / 切另一历史 / 换名单 / 关窗收尾全周期磁盘零改动。"""
    with _lifecycle_stack(monkeypatch, headless_tk, tmp_path) as env:
        cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")
        dir_a = env.record_dir / "exam_ro_a"
        dir_b = env.record_dir / "exam_ro_b"
        cands_a = [ExamCandidate(1, "A1", "甲"), ExamCandidate(2, "A2", "乙")]
        cands_b = [ExamCandidate(1, "B1", "丙")]
        snap_a, xlsx_a = _seed_readonly_history(
            dir_a, cfg, cands_a, "ro_a", "aborted", pending=[cands_a[1]]
        )
        snap_b, xlsx_b = _seed_readonly_history(dir_b, cfg, cands_b, "ro_b", "completed")
        snap_a_bytes, snap_b_bytes = snap_a.read_bytes(), snap_b.read_bytes()
        xlsx_a_mtime, xlsx_b_mtime = xlsx_a.stat().st_mtime_ns, xlsx_b.stat().st_mtime_ns

        # 1) 打开 -> 退出工作台 (exam.close)
        env.host.open()
        env.host.exam_panel.view.open_history_for_review(dir_a)
        env.host.exit()

        # 2) 打开 A -> 切另一历史 B -> 换名单 (on_import_roster)
        env.host.open()
        ws_ctrl = env.host.exam_panel.view
        ws_ctrl.open_history_for_review(dir_a)
        ws_ctrl.open_history_for_review(dir_b)
        roster_xlsx = write_import_template(tmp_path / "new_roster.xlsx")
        monkeypatch.setattr(
            env.panel_mod.filedialog, "askopenfilename", lambda **_k: str(roster_xlsx)
        )
        ws_ctrl.on_import_roster()
        env.host.exit()

        # 3) 打开 A -> 主窗关窗 (prepare_for_app_close + scorebooks.close_all)
        env.host.open()
        env.host.exam_panel.view.open_history_for_review(dir_a)
        env.host.prepare_for_app_close()
        env.host.exam_scorebooks.close_all()

        assert snap_a.read_bytes() == snap_a_bytes
        assert snap_b.read_bytes() == snap_b_bytes
        assert (
            json.loads(snap_a.read_text(encoding="utf-8"))["updated_at"]
            == "2020-01-01T00:00:00+08:00"
        )
        assert xlsx_a.stat().st_mtime_ns == xlsx_a_mtime
        assert xlsx_b.stat().st_mtime_ns == xlsx_b_mtime


def test_mounted_history_locks_setup_and_import_roster_restores_global_draft(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """[R2 P1-6] 挂载历史期间配置区锁定且回调零串改全局偏好；导入新名单立即还原全局草稿。"""
    with _lifecycle_stack(monkeypatch, headless_tk, tmp_path) as env:
        from apps.tk.controllers.exam_setup import ExamSetupController

        tpl_path = tmp_path / "stance_f.npz"
        np.savez_compressed(
            tpl_path,
            features=np.zeros((6, 22, 2), np.float32),
            meta=np.array({"pose_variant": "heavy", "feature_layout": "pose33_v3"}, dtype=object),
        )
        setup = ExamSetupController()
        setup.save_config(
            ExamScoringConfig(
                actions=("front_straight",), scoring_mode="rules_only", default_deduction=5.0
            )
        )
        setup.save_shared_rules_and_deductions(["chk_global"], default_deduction=5.0)
        setup.save_timing(ExamSessionConfig(min_record_s=3.0))

        hist_dir = env.record_dir / "exam_hist_locked"
        hist_cfg = ExamScoringConfig(
            actions=("stance",),
            scoring_mode="rules_only",
            default_deduction=12.0,
            disabled_checks=("chk_hist",),
        )
        cands = [ExamCandidate(1, "H1", "历史甲"), ExamCandidate(2, "H2", "历史乙")]
        _seed_readonly_history(
            hist_dir,
            hist_cfg,
            cands,
            "hist_locked",
            "aborted",
            pending=[cands[1]],
            timing=ExamSessionConfig(min_record_s=9.0),
        )

        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view
        ws_ctrl.open_history_for_review(hist_dir)

        assert env.ws_panel.setup.selected_actions() == ("stance",)
        assert env.ws_panel.setup.get_timing_raw()["min_record_s"] == "9"
        assert str(env.ws_panel.setup.action_checks["stance"].cget("state")) == "disabled"
        assert str(env.ws_panel.setup.reset_timing_btn.cget("state")) == "disabled"

        # 挂载历史期间直接触发各类配置回调：既不篡改全局偏好，也不篡改历史 session.config
        ws_ctrl.on_clear_template("stance", "front")
        ws_ctrl.on_reset_timing()
        ws_ctrl.on_apply_advanced({"min_record_s": "4.0"}, ("0.1", "0.1", "0.9", "0.9"))
        ws_ctrl.on_config_changed(
            ExamScoringConfig(actions=("front_low_kick",), scoring_mode="rules_only")
        )
        assert ws_ctrl.on_bind_template("stance", "side", tpl_path) is False
        ws_ctrl.on_open_rules()
        assert env.ws_panel.checks_dialog is None
        assert setup.load_config().actions == ("front_straight",)
        assert setup.load_timing().min_record_s == pytest.approx(3.0)
        assert PreferenceStore().get(PRACTICE_DISABLED_CHECKS) == ("chk_global",)
        assert ep.session.config.min_record_s == pytest.approx(9.0)
        assert env.ws_panel.setup.selected_actions() == ("stance",)

        # 导入新名单（经过 UI 导入与直接 replace_roster）：立即还原全局草稿并解锁配置区
        roster_xlsx = write_import_template(tmp_path / "roster.xlsx")
        monkeypatch.setattr(
            env.panel_mod.filedialog, "askopenfilename", lambda **_k: str(roster_xlsx)
        )
        env.ws_panel.run.buttons["import_roster"].command()
        assert ep.scorebook is None
        assert env.ws_panel.setup.selected_actions() == ("front_straight",)
        assert env.ws_panel.setup.get_config().default_deduction == pytest.approx(5.0)
        assert env.ws_panel.setup.get_timing_raw()["min_record_s"] == "3"
        assert ep.session.config.min_record_s == pytest.approx(3.0)
        assert str(env.ws_panel.setup.action_checks["stance"].cget("state")) == "normal"

        # 再挂载一次后直接调用 replace_roster 同样恢复全局草稿
        ws_ctrl.open_history_for_review(hist_dir)
        assert env.ws_panel.setup.selected_actions() == ("stance",)
        ep.replace_roster([ExamCandidate(1, "N1", "新甲")])
        assert env.ws_panel.setup.selected_actions() == ("front_straight",)
        assert ep.session.config.min_record_s == pytest.approx(3.0)


def test_registry_has_run_id_prevents_collision_without_local_dir(tmp_path: Path) -> None:
    """[R3 P1-1] ScorebookRegistry 已登记但当前 record_dir 无同名目录时，新场分配避开并保持旧台账存活回填。"""
    from apps.tk.controllers.exam_snapshot import allocate_unique_run_id, ensure_exam_scorebook

    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")
    record_dir = tmp_path / "recordings"
    record_dir.mkdir(parents=True, exist_ok=True)
    archived_dir = tmp_path / "archived_elsewhere" / "exam_20261201_120000"
    archived_dir.mkdir(parents=True, exist_ok=True)

    existing_book = ExamScorebook(
        path=archived_dir / "成绩汇总.xlsx",
        run_dir=archived_dir,
        exam_config=cfg,
        run_id="20261201_120000",
    )
    existing_book.load_candidates([ExamCandidate(1, "OLD1", "旧生甲")])
    existing_book.bind_segment(
        existing_book.rows[0], segment_id="seg_old", segment_dir=str(archived_dir)
    )
    existing_book.update_row(existing_book.rows[0], status="processing")

    close_calls: list[bool] = []
    orig_close = existing_book.close

    def _spy_close(*, flush: bool = True) -> None:
        close_calls.append(bool(flush))
        orig_close(flush=flush)

    existing_book.close = _spy_close  # type: ignore[method-assign]

    reg = ScorebookRegistry()
    reg.register("20261201_120000", existing_book)
    reg.detach(existing_book)
    assert reg.has_run_id("20261201_120000") is True
    assert reg.has_run_id("20261201_120000_2") is False
    assert not (record_dir / "exam_20261201_120000").exists()

    # 负向契约：缺失 has_run_id 公开契约的伪登记表立即快速失败，不再静默绕过
    bad_host = SimpleNamespace(
        exam_scorebooks=SimpleNamespace(detach=lambda _b: None),
        exam_record_dir=lambda: record_dir,
    )
    with pytest.raises(AttributeError):
        allocate_unique_run_id(bad_host, preferred="20261201_120000")

    host = SimpleNamespace(exam_scorebooks=reg, exam_record_dir=lambda: record_dir)
    allocated = allocate_unique_run_id(host, preferred="20261201_120000")
    assert allocated == "20261201_120000_2"

    new_session = ExamSession()
    new_session.load_roster([ExamCandidate(1, "NEW1", "新生乙")])
    new_book, new_dir, resolved_id = ensure_exam_scorebook(
        host,
        new_session,
        None,
        None,
        cfg,
        run_id="20261201_120000",
    )
    assert resolved_id == "20261201_120000_2"
    assert new_dir == record_dir / "exam_20261201_120000_2"
    assert new_book is not existing_book
    assert close_calls == []
    assert reg.has_detached is True
    assert reg.has_run_id("20261201_120000") is True
    assert reg.has_run_id("20261201_120000_2") is True

    applied = reg.apply(
        SimpleNamespace(
            segment_id="seg_old",
            exam_run_id="20261201_120000",
            status="completed",
            combined_percent=91,
            front_score=None,
            side_score=None,
            exam_scoring={
                "scoring_mode": "rules_only",
                "combined_score": 0.91,
                "combined_percent": 91,
                "actions": [],
            },
            action_scores=(),
        )
    )
    assert applied == (existing_book, existing_book.rows[0])
    assert existing_book.rows[0].status == "completed"
    assert existing_book.rows[0].combined_percent == 91
    assert existing_book.write_error is None

    reg.close_all()
    assert reg.has_run_id("20261201_120000") is False


def test_mid_exam_abort_and_window_close_persist_aborted_phase_with_force_false(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """[R3 P1-2] 正常考中中止退出与主窗关闭在 is_dirty=False 且 force=False 下均成功落盘 phase='aborted'。"""
    with _lifecycle_stack(monkeypatch, headless_tk, tmp_path) as env:
        cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")

        # 1) 考中退出工作台：_teardown(abort_running=True) + persist_session(force=False)
        env.host.open()
        ep1 = env.host.exam_panel
        ep1.replace_roster([ExamCandidate(1, "A1", "甲")])
        env.ws_panel.setup.set_config(cfg)
        ep1.view.on_start(override_config=cfg)
        assert ep1.session.phase == "calling"
        book1, run_dir1 = ep1.scorebook, ep1.run_dir
        book1.flush()
        assert book1.is_dirty is False
        assert (
            json.loads((run_dir1 / "exam_session.json").read_text(encoding="utf-8"))["phase"]
            == "calling"
        )

        ep1.close()
        assert (
            json.loads((run_dir1 / "exam_session.json").read_text(encoding="utf-8"))["phase"]
            == "aborted"
        )

        # 2) 考中主窗关窗：prepare_for_app_close() -> _teardown(abort_running=False) + force=False
        env.host.open()
        ep2 = env.host.exam_panel
        ep2.replace_roster([ExamCandidate(1, "B1", "乙")])
        env.ws_panel.setup.set_config(cfg)
        ep2.view.on_start(override_config=cfg)
        assert ep2.session.phase == "calling"
        book2, run_dir2 = ep2.scorebook, ep2.run_dir
        book2.flush()
        assert book2.is_dirty is False

        env.host.prepare_for_app_close()
        env.host.exam_scorebooks.close_all()
        assert (
            json.loads((run_dir2 / "exam_session.json").read_text(encoding="utf-8"))["phase"]
            == "aborted"
        )


def test_persist_exam_snapshot_keeps_last_sig_on_write_error_and_recovers_on_teardown(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """[R3 P1-2] 写盘瞬时 PermissionError 时保留 last_sig，锁解除后退场重试成功落盘 phase='aborted'。"""
    import core.workflows.exam.records as records_mod
    from apps.tk.controllers.exam_snapshot import persist_exam_snapshot

    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")
    orig_atomic_write = records_mod.atomic_write_json
    locked = [False]

    def _flaky_write(path: Path, payload: Any, **kw: Any) -> Path:
        if locked[0] and Path(path).name == "exam_session.json":
            raise PermissionError("antivirus lock")
        return orig_atomic_write(path, payload, **kw)

    monkeypatch.setattr(records_mod, "atomic_write_json", _flaky_write)

    # 1) 快照与签名契约验证：calling 落盘后（is_dirty=False），aborted 遇锁返回 last_sig，解锁后 force=False+close(flush=True) 更新磁盘
    snap_dir = tmp_path / "exam_direct_retry"
    snap_dir.mkdir(parents=True, exist_ok=True)
    cands = [ExamCandidate(1, "S1", "甲"), ExamCandidate(2, "S2", "乙")]
    book = ExamScorebook(
        path=snap_dir / "成绩汇总.xlsx",
        run_dir=snap_dir,
        exam_config=cfg,
        roster=cands,
        run_id="direct_retry",
    )
    book.load_candidates(cands)
    sess = ExamSession()
    sess.load_roster(cands)
    sess.rows = book.rows
    sess.run_id = "direct_retry"
    sess.phase = "calling"

    sig_calling = persist_exam_snapshot(snap_dir, book, sess, exam_config=cfg, force=True)
    assert sig_calling is not None and sig_calling[0] == "calling"
    book.flush()
    assert book.is_dirty is False

    sess.phase = "aborted"
    locked[0] = True
    sig_after_err = persist_exam_snapshot(
        snap_dir, book, sess, exam_config=cfg, last_sig=sig_calling, force=False
    )
    assert sig_after_err == sig_calling and sig_after_err[0] == "calling"
    assert (
        json.loads((snap_dir / "exam_session.json").read_text(encoding="utf-8"))["phase"]
        == "calling"
    )

    locked[0] = False
    sig_final = persist_exam_snapshot(
        snap_dir, book, sess, exam_config=cfg, last_sig=sig_after_err, force=False
    )
    book.close(flush=True)
    assert sig_final is not None and sig_final[0] == "aborted"
    assert (
        json.loads((snap_dir / "exam_session.json").read_text(encoding="utf-8"))["phase"]
        == "aborted"
    )

    # 2) 控制器全生命周期验证：abort_exam 遇瞬时锁失败后，后续 close() 退场仍能重试落盘 aborted
    with _lifecycle_stack(monkeypatch, headless_tk, tmp_path / "ctrl") as env:
        env.host.open()
        ep = env.host.exam_panel
        ep.replace_roster([ExamCandidate(1, "C1", "丙")])
        env.ws_panel.setup.set_config(cfg)
        ep.view.on_start(override_config=cfg)
        ctrl_book, ctrl_dir = ep.scorebook, ep.run_dir
        assert ep.session.phase == "calling"
        ctrl_book.flush()
        assert ctrl_book.is_dirty is False

        locked[0] = True
        ep.event("abort_exam")
        assert ep.session.phase == "aborted"
        assert ctrl_book.is_dirty is False
        assert (
            json.loads((ctrl_dir / "exam_session.json").read_text(encoding="utf-8"))["phase"]
            == "calling"
        )

        locked[0] = False
        ep.close()
        assert (
            json.loads((ctrl_dir / "exam_session.json").read_text(encoding="utf-8"))["phase"]
            == "aborted"
        )
