# -*- coding: utf-8 -*-
"""Wave B Tk 接线回归测试：复核失败回滚(P0-7)、历史配置隔离(P0-8)、批量导出容错(P1-18)、手动防劫持(P1-5)与生命周期互斥(P1-22/23/24)。"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import openpyxl  # noqa: F401 - 预加载避免 headless_tk 还原 sys.modules 竞态
import pytest

from core.evaluation import ExamScoringConfig, recalculate_exam_scores
from core.foundation import PRACTICE_DISABLED_CHECKS, PreferenceStore
from core.live import LiveControls
from core.media import PRIMARY, SECONDARY, CameraDevice
from core.recording import FinishedSegment, ScoreExamPool, SegmentMeta, SegmentRef, ViewRecording
from core.workflows import (
    ExamCandidate,
    ExamScorebook,
    ExamSessionConfig,
    ModeManager,
    ScorebookRegistry,
    WorkflowHost,
    save_exam_session,
)
from tests.tk_headless_doubles import FakeWidget


class _HistoryTree(FakeWidget):
    def __init__(self, master: Any = None, **kw: Any) -> None:
        super().__init__(master, **kw)
        self._items, self._order, self._sel, self._bindings = {}, [], (), {}

    def bind(self, seq: str, fn: Any) -> None:
        self._bindings[seq] = fn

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

    def trigger_double_click(self, iid: str) -> None:
        self.selection_set(iid)
        cb = self._bindings.get("<Double-1>")
        if cb is not None:
            cb(SimpleNamespace(y=0))


class _VarStub:
    def __init__(self, value: Any = "") -> None:
        self.value = value

    def get(self) -> Any:
        return self.value

    def set(self, value: Any) -> None:
        self.value = value


@contextmanager
def _history_stack(
    monkeypatch: pytest.MonkeyPatch,
    headless_tk: Any,
    tmp_path: Path,
    *,
    dual_error: str | None = None,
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
                "Treeview": lambda m=None, **kw: _HistoryTree(m, tcl_error=tcl_error, **kw)
            },
        )
        alerts: list[tuple[str, str, str]] = []
        asks: list[bool] = [True]
        for m in (mods[1], mods[3], panel_mod, mods[5]):
            monkeypatch.setattr(
                m.messagebox, "showinfo", lambda t, s, **_k: alerts.append(("info", str(t), str(s)))
            )
            monkeypatch.setattr(
                m.messagebox,
                "showerror",
                lambda t, s, **_k: alerts.append(("error", str(t), str(s))),
            )
            monkeypatch.setattr(m.messagebox, "askyesno", lambda *_a, **_k: asks[-1])

        root = headless_tk.widget(tcl_error=tcl_error)
        record_dir = tmp_path / "recordings"
        record_dir.mkdir(parents=True, exist_ok=True)
        scorebooks, modes, controls = ScorebookRegistry(), ModeManager(), LiveControls()
        workflows = WorkflowHost(scorebooks)
        flags = LiveFlags(recording_ready=False, dual_active=False)
        exam_calls: list[dict[str, Any]] = []
        noop = lambda *_a, **_k: None  # noqa: E731
        manual_tpl = tmp_path / "manual_tpl.npz"
        manual_tpl.write_bytes(b"manual")
        rec_vars = {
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
        }
        rec_panel = SimpleNamespace(
            **rec_vars,
            front_pool=SimpleNamespace(set=noop),
            side_pool=SimpleNamespace(set=noop),
            pool_paths=lambda _v: (manual_tpl,),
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
            set_exam_result=lambda model, **kw: exam_calls.append({"model": model, **kw}),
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
            show_exam_result_page=lambda model, *, select_check_id=None, **kw: exam_calls.append(
                {"model": model, "select_check_id": select_check_id, **kw}
            ),
            show_preview_page=noop,
        )
        session_state = {"active": False, "starts": 0, "stops": 0, "stop_raises": False}

        def start_session() -> None:
            session_state["starts"] += 1
            session_state["active"] = True
            if auto_ready:
                flags.dual_active = flags.recording_ready = True

        def stop_session() -> None:
            session_state["stops"] += 1
            if session_state["stop_raises"]:
                raise RuntimeError("设备关闭超时")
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
                dual_selection_problem=lambda role_label="考试模式": dual_error, sync_warmup=noop
            ),
            recording,
        )
        yield SimpleNamespace(
            host=host,
            recording=recording,
            ws_panel=ws_panel,
            result_panel=result_panel,
            exam_calls=exam_calls,
            modes=modes,
            flags=flags,
            workflows=workflows,
            record_dir=record_dir,
            alerts=alerts,
            asks=asks,
            session_state=session_state,
            panel_mod=panel_mod,
            manual_tpl=manual_tpl,
            window=window,
        )


def _real_scoring(cfg: ExamScoringConfig, *, violation: bool = True) -> dict[str, Any]:
    ms = "violation" if violation else "pass"
    return recalculate_exam_scores(
        [
            {
                "action": "stance",
                "checks": [
                    {
                        "check_id": "chk_a",
                        "label": "站架稳",
                        "phase": "hold",
                        "machine_status": ms,
                        "deduction_points": cfg.default_deduction,
                    }
                ],
            }
        ],
        scoring_mode=cfg.scoring_mode,
        default_deduction=cfg.default_deduction,
        stance=cfg.stance,
    )


def _seed_history_book(
    run_dir: Path,
    cfg: ExamScoringConfig,
    candidates: list[ExamCandidate],
    run_id: str,
    phase: str,
    pending: list[ExamCandidate],
    session_cfg: ExamSessionConfig | None = None,
) -> ExamScorebook:
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_payload = asdict(session_cfg) if session_cfg is not None else None
    book = ExamScorebook(
        path=run_dir / "成绩汇总.xlsx",
        run_dir=run_dir,
        exam_config=cfg,
        roster=candidates,
        run_id=run_id,
        session_phase=phase,
        session_config=cfg_payload,
    )
    book.load_candidates(candidates)
    scoring = _real_scoring(cfg, violation=True)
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
        pending_queue=pending,
        exam_config=cfg,
        session_config=cfg_payload,
        run_id=run_id,
    )
    return book


def test_exam_auto_persistence_history_review_and_breakpoint_resume(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """链路 6：考试快照自动落盘、历史场次弹窗「打开复核」与「断点续考」继续待考考生。"""
    with _history_stack(monkeypatch, headless_tk, tmp_path) as env:
        run_dir = env.record_dir / "exam_20261201_100000"
        cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")
        cands = [ExamCandidate(1, "2026001", "甲同学"), ExamCandidate(2, "2026002", "乙同学")]
        book = _seed_history_book(run_dir, cfg, cands, "20261201_100000", "aborted", [cands[1]])
        book.close()

        env.host.open()
        env.ws_panel.run.buttons["open_history"].command()
        hdlg = env.ws_panel.history_dialog
        assert hdlg is not None and len(hdlg.tree.get_children()) == 1

        hdlg.tree.selection_set(hdlg.tree.get_children()[0])
        hdlg.review_btn.command()
        assert env.host.exam_panel.run_dir == run_dir and env.host.exam_panel.scorebook is not None
        env.ws_panel.run.tree.trigger_double_click(env.host.exam_panel.session.rows[0].row_id)
        assert len(env.exam_calls) == 1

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


def test_p0_7_and_p1_18_review_flush_failure_rollback_and_batch_html_partial_errors(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    with _history_stack(monkeypatch, headless_tk, tmp_path) as env:
        env.host.open()
        run_dir = env.record_dir / "exam_p07"
        cfg = ExamScoringConfig(
            actions=("stance",), scoring_mode="rules_only", default_deduction=10.0
        )
        timing = ExamSessionConfig(min_record_s=9.5)
        cands = [ExamCandidate(1, "S1", "张三"), ExamCandidate(2, "S2", "李四")]
        book = _seed_history_book(
            run_dir, cfg, cands, "exam_p07", "completed", [], session_cfg=timing
        )
        scoring2 = _real_scoring(cfg, violation=False)
        book.update_row(
            book.rows[1],
            status="completed",
            scoring_mode="rules_only",
            combined_percent=100,
            is_scoring_row=True,
            exam_scoring=scoring2,
        )
        save_exam_session(
            run_dir,
            book,
            phase="completed",
            exam_config=cfg,
            session_config=timing,
            run_id="exam_p07",
        )
        book.close()

        env.ws_panel.run.buttons["open_history"].command()
        hdlg = env.ws_panel.history_dialog
        assert hdlg is not None
        hdlg.tree.selection_set(hdlg.tree.get_children()[0])
        hdlg.review_btn.command()

        # [P0-7] flush 因 Excel 占锁抛 PermissionError 时：apply_review_override 回滚内存至 90 分、保留 session_config、弹错且状态栏留存失败告警
        ep = env.host.exam_panel
        env.ws_panel.run.tree.trigger_double_click(ep.scorebook.rows[0].row_id)
        rev_cb = env.exam_calls[-1]["on_exam_review"]
        monkeypatch.setattr(
            ep.scorebook,
            "flush",
            lambda **_k: (_ for _ in ()).throw(PermissionError("成绩汇总.xlsx 被占用")),
        )
        rev_cb("stance", "chk_a", "pass", "测试失败回滚")
        assert ep.scorebook.rows[0].combined_percent == 90
        assert ep.scorebook.rows[0].violation_count == 1
        assert any(kind == "error" and "复核" in title for kind, title, _ in env.alerts)
        assert "复核改判失败" in env.ws_panel.run.status_var.get()
        assert "已更新考官复核" not in env.ws_panel.run.status_var.get()
        snap = json.loads((run_dir / "exam_session.json").read_text(encoding="utf-8"))
        assert snap["session_config"]["min_record_s"] == pytest.approx(9.5)

        # [P1-18] 批量导出 HTML 存在部分考生失败时汇报成功/失败数与错误明细
        env.alerts.clear()
        batch_dir = tmp_path / "batch_out"
        monkeypatch.setattr(env.panel_mod.filedialog, "askdirectory", lambda **_k: str(batch_dir))

        def _partial_export(_book, out_dir, *, errors=None, **_kw):
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            out = Path(out_dir) / "S1.html"
            out.write_text("<html>ok</html>", encoding="utf-8")
            if errors is not None:
                errors.append(("S2 李四", "磁盘写入拒绝"))
            return [out]

        monkeypatch.setattr(
            "apps.tk.controllers.exam_review.export_exam_batch_html", _partial_export
        )
        env.ws_panel.run.buttons["export_batch_html"].command()
        assert any(
            "成功 1 份，失败 1 份" in msg and "磁盘写入拒绝" in msg for _, _, msg in env.alerts
        )


def test_p0_8_and_p1_23_frozen_config_isolation_zero_readonly_writes_and_single_book_load(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    with _history_stack(monkeypatch, headless_tk, tmp_path) as env:
        from apps.tk.controllers.exam_setup import ExamSetupController

        # 预设全局偏好 ≠ 历史场次冻结配置
        setup = ExamSetupController()
        setup.save_config(
            ExamScoringConfig(
                actions=("front_straight",), scoring_mode="rules_only", default_deduction=5.0
            )
        )
        setup.save_shared_rules_and_deductions(["chk_global"], default_deduction=5.0)
        setup.save_timing(ExamSessionConfig(min_record_s=3.0))

        run_dir = env.record_dir / "exam_hist_isolated"
        hist_cfg = ExamScoringConfig(
            actions=("stance",),
            scoring_mode="rules_only",
            default_deduction=12.0,
            disabled_checks=("chk_hist",),
        )
        hist_timing = ExamSessionConfig(min_record_s=9.0)
        cands = [ExamCandidate(1, "H1", "历史甲"), ExamCandidate(2, "H2", "历史乙")]
        book = _seed_history_book(
            run_dir,
            hist_cfg,
            cands,
            "exam_hist_isolated",
            "aborted",
            [cands[1]],
            session_cfg=hist_timing,
        )
        book.close()

        snap_path = run_dir / "exam_session.json"
        before_bytes = snap_path.read_bytes()

        env.host.open()
        env.ws_panel.run.buttons["open_history"].command()
        hdlg = env.ws_panel.history_dialog
        assert hdlg is not None
        hdlg.tree.selection_set(hdlg.tree.get_children()[0])
        hdlg.review_btn.command()

        # 1) 只读打开复核：零磁盘改写，不污染全局 PRACTICE_DISABLED_CHECKS 与全局默认配置
        assert snap_path.read_bytes() == before_bytes
        assert PreferenceStore().get(PRACTICE_DISABLED_CHECKS) == ("chk_global",)
        assert setup.load_config().actions == ("front_straight",)

        # 2) 重考 / 续考沿用历史场次冻结配置与节拍，绝不用全局偏好覆盖
        env.asks.append(False)
        env.ws_panel.select_row(env.host.exam_panel.session.rows[0].row_id)
        env.ws_panel.run.buttons["retest"].command()
        assert env.host.exam_panel.exam_config.actions == ("stance",)
        assert env.host.exam_panel.exam_config.default_deduction == pytest.approx(12.0)
        assert env.host.exam_panel.session.config.min_record_s == pytest.approx(9.0)

        env.ws_panel.run.buttons["start"].command()
        assert env.recording.exam_config is not None
        assert env.recording.exam_config.actions == ("stance",)
        assert env.recording.exam_config.default_deduction == pytest.approx(12.0)
        assert PreferenceStore().get(PRACTICE_DISABLED_CHECKS) == ("chk_global",)
        env.ws_panel.run.buttons["abort"].command()

        # 3) [P1-23] 不可续考历史场次点续考：复用单次 load_exam_session 结果，绝不创建第二个 ExamScorebook 泄漏后台线程
        comp_dir = env.record_dir / "exam_comp_single"
        stale_cand = ExamCandidate(1, "H1", "历史甲")
        c_book = _seed_history_book(
            comp_dir,
            hist_cfg,
            [stale_cand],
            "exam_comp_single",
            "aborted",
            [stale_cand],
            session_cfg=hist_timing,
        )
        c_book.rows[0].status = "pending"
        save_exam_session(
            comp_dir,
            c_book,
            phase="aborted",
            pending_queue=[stale_cand],
            exam_config=hist_cfg,
            session_config=asdict(hist_timing),
            run_id="exam_comp_single",
        )
        c_book.close()

        env.ws_panel.run.buttons["open_history"].command()
        hdlg2 = env.ws_panel.history_dialog
        assert hdlg2 is not None and hdlg2.browse_directory(comp_dir) is not None
        # 打开弹窗后原场次在磁盘完成/无待考，用户仍点「断点续考」：只允许 load 1 个 ExamScorebook
        comp_book = _seed_history_book(
            comp_dir,
            hist_cfg,
            [stale_cand],
            "exam_comp_single",
            "completed",
            [],
            session_cfg=hist_timing,
        )
        comp_book.close()
        created_books: list[ExamScorebook] = []
        orig_cls = ExamScorebook

        def _counting_book(*a: Any, **kw: Any) -> ExamScorebook:
            obj = orig_cls(*a, **kw)
            created_books.append(obj)
            return obj

        monkeypatch.setattr("core.workflows.exam.persistence.ExamScorebook", _counting_book)
        hdlg2.resume_selected()
        assert len(created_books) == 1
        assert env.host.exam_panel.scorebook is created_books[0]


def test_replace_roster_resets_run_id_isolates_dirs_and_preserves_detached_scorebook(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """[R2 P0-1] 换名单清零 run_id、同秒目录不碰撞且不踢出/关闭上一场托管台账。"""
    with _history_stack(monkeypatch, headless_tk, tmp_path) as env:
        old_dir = env.record_dir / "exam_20261201_090000"
        cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")
        old_cands = [ExamCandidate(1, "OLD1", "旧生甲"), ExamCandidate(2, "OLD2", "旧生乙")]
        old_book = _seed_history_book(old_dir, cfg, old_cands, "20261201_090000", "completed", [])
        s2 = _real_scoring(cfg, violation=False)
        old_book.update_row(
            old_book.rows[1],
            status="completed",
            combined_percent=92,
            combined_score=0.92,
            is_scoring_row=True,
            exam_scoring=s2,
        )
        old_book.close()
        old_snap_bytes = (old_dir / "exam_session.json").read_bytes()
        old_xlsx_bytes = (old_dir / "成绩汇总.xlsx").read_bytes()

        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view
        ws_ctrl.open_history_for_review(old_dir)
        assert ep.session.run_id == "20261201_090000"

        ep.replace_roster([ExamCandidate(1, "NEW1", "新考生丙")])
        assert ep.session.run_id == "" and ep.scorebook is None and ep.run_dir is None

        monkeypatch.setattr("time.strftime", lambda *_a: "20261201_090000")
        env.ws_panel.setup.set_config(cfg)
        ws_ctrl.on_start(override_config=cfg)
        assert ep.session.run_id == "20261201_090000_2"
        assert ep.run_dir == env.record_dir / "exam_20261201_090000_2"
        assert (old_dir / "exam_session.json").read_bytes() == old_snap_bytes
        assert (old_dir / "成绩汇总.xlsx").read_bytes() == old_xlsx_bytes

        # 2) 上一场有 processing 行移交托管给 ScorebookRegistry，同秒换名单开新场不得踢出或关闭旧台账
        first_book = ep.scorebook
        first_run_id = ep.session.run_id
        first_book.bind_segment(
            first_book.rows[0], segment_id="seg_tail", segment_dir=str(ep.run_dir)
        )
        first_book.update_row(first_book.rows[0], status="processing")
        ep.event("abort_exam")
        ep.replace_roster([ExamCandidate(1, "NEW2", "新考生丁")])
        assert env.host.exam_scorebooks.has_detached and env.host.exam_scorebooks.has_processing

        ws_ctrl.on_start(override_config=cfg)
        assert ep.session.run_id == "20261201_090000_3"
        assert ep.scorebook is not first_book
        env.workflows.segment_update(
            SimpleNamespace(
                segment_id="seg_tail",
                exam_run_id=first_run_id,
                status="completed",
                combined_percent=95,
                front_score=None,
                side_score=None,
                exam_scoring={
                    "scoring_mode": "rules_only",
                    "combined_score": 0.95,
                    "combined_percent": 95,
                    "actions": [],
                },
                action_scores=(),
            ),
            route=False,
        )
        assert (
            first_book.rows[0].status == "completed" and first_book.rows[0].combined_percent == 95
        )
        assert first_book.write_error is None
        env.host.exam_scorebooks.close_all()


def test_p1_5_p1_22_p1_23_p1_24_manual_isolation_dual_rollback_close_discard_and_practice_mutex(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    # 1) [P1-5] 残留 exam_config 时，手动双摄片段仍走用户手动模板池且 ScoreExamPool.exam_config is None
    with _history_stack(monkeypatch, headless_tk, tmp_path, auto_ready=False) as env:
        from apps.tk.controllers.recording_status import SegmentIntent

        env.flags.exam_config = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")
        env.flags.dual_active = env.flags.recording_ready = True
        env.recording.set_auto_compare(True)
        env.recording.exam_config = ExamScoringConfig(
            actions=("stance",), scoring_mode="rules_only"
        )
        seg_dir = env.record_dir / "manual_seg"
        seg_dir.mkdir(parents=True, exist_ok=True)
        fv, sv = seg_dir / "f.mp4", seg_dir / "s.mp4"
        fv.write_bytes(b"f")
        sv.write_bytes(b"s")
        seg = FinishedSegment(
            ref=SegmentRef(
                stamp="m1",
                views=(PRIMARY, SECONDARY),
                meta=SegmentMeta(
                    base_dir=env.record_dir, context=SegmentIntent(exam=None, auto_compare=True)
                ),
            ),
            views={PRIMARY: ViewRecording(fv, 30, None), SECONDARY: ViewRecording(sv, 30, None)},
            started=True,
        )
        plan = env.recording.plan(seg)
        assert plan is not None
        pool_steps = [s for s in plan.steps if isinstance(s, ScoreExamPool)]
        assert len(pool_steps) == 1
        assert pool_steps[0].exam_config is None
        assert pool_steps[0].front_templates == (env.manual_tpl,) and pool_steps[
            0
        ].side_templates == (env.manual_tpl,)

    # 2) [P1-22] 双摄等待期取消：零僵尸 exam_* 目录且 scorebook is None；预检失败保持 aborted phase 不脏写
    with _history_stack(monkeypatch, headless_tk, tmp_path, auto_ready=False) as env:
        env.host.open()
        ep = env.host.exam_panel
        ep.replace_roster([ExamCandidate(1, "S1", "张三")])
        env.ws_panel.setup.set_config(
            ExamScoringConfig(actions=("stance",), scoring_mode="rules_only")
        )
        env.ws_panel.setup.validate_btn.command()
        env.ws_panel.run.buttons["start"].command()
        assert ep.awaiting_dual_start is True and ep.scorebook is None
        assert list(env.record_dir.glob("exam_*")) == []
        env.ws_panel.run.buttons["abort"].command()
        assert (
            ep.awaiting_dual_start is False
            and ep.scorebook is None
            and ep.can_resume_session() is False
        )
        assert list(env.record_dir.glob("exam_*")) == []

        from apps.tk.controllers.exam_snapshot import preflight_and_guard_start

        ep.session.phase = "aborted"
        err = preflight_and_guard_start(
            SimpleNamespace(exam_preflight=lambda **_k: ["侧摄未就绪"]),
            ep.session,
            exam_config=ExamScoringConfig(actions=("stance",), scoring_mode="rules_only"),
            auto_start_dual=True,
            can_resume=True,
        )
        assert err == "侧摄未就绪" and ep.session.phase == "aborted"

    # 2b) [P1-22] cameras.dual_selection_problem() 拦截同索引别名与同 device_id 冲突
    with headless_tk.modules("apps.tk.controllers.cameras") as ((cam_mod,), _tcl_error):
        from apps.tk.controllers.flags import LiveFlags

        view = SimpleNamespace(camera_choice=_VarStub("C0"), camera_choice_2=_VarStub("A"))
        cam = cam_mod.CameraController(
            view,
            SimpleNamespace(),
            modes=ModeManager(),
            flags=LiveFlags(),
            post=lambda fn: fn(),
            session_active=lambda: False,
            set_status=lambda _s: None,
        )
        for p, s, a, b in ((0, 0, None, None), (0, 1, r"\\?\usb#a", r" \\?\USB#A ")):
            cam.entries = [CameraDevice("C0", p, device_id=a), CameraDevice("A", s, device_id=b)]
            assert "不同的摄像头" in (cam.dual_selection_problem(role_label="考试模式") or "")

    # 3) [P1-23] 关窗 prepare_for_app_close 在 session_stopped 抛异常时仍记录告警并强制 discard 录制
    with _history_stack(monkeypatch, headless_tk, tmp_path) as env:
        discard_calls: list[bool] = []
        env.host.open()
        monkeypatch.setattr(
            env.host.exam_panel.executor,
            "dispatch",
            lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("收尾状态机异常")),
        )
        monkeypatch.setattr(
            env.host.exam_panel.executor.ports.recorder,
            "finish",
            lambda *, discard=False: discard_calls.append(bool(discard)),
        )
        env.host.prepare_for_app_close()
        assert discard_calls == [True]

    # 4) [P1-24] 闲置考试工作台阻塞 PracticeController.enter()，退出练习绝不误把考试会话重激活进 workflows
    with headless_tk.modules("apps.tk.controllers.practice") as ((practice_mod,), _tcl_error):
        with _history_stack(monkeypatch, headless_tk, tmp_path) as env:
            alerts: list[str] = []
            monkeypatch.setattr(
                practice_mod.messagebox, "showinfo", lambda _t, m, **_k: alerts.append(m)
            )
            env.host.open()
            assert env.host.exam_panel is not None and env.host.exam_panel.session.phase == "idle"
            btn_stub = SimpleNamespace(configure=lambda **_k: None)
            p_win = SimpleNamespace(
                root=env.window.root,
                preview=env.window.preview,
                result_panel=env.window.result_panel,
                practice=SimpleNamespace(
                    controls=SimpleNamespace(
                        identity=lambda: {
                            "student_id": "S0",
                            "student_name": "练",
                            "action": "stance",
                            "stance": "left",
                        },
                        refresh_checks_button=lambda: None,
                        close_dialogs=lambda: None,
                        set_recording=lambda *_a: None,
                    ),
                    set_roi_editing=lambda *_a: None,
                    set_result_text=lambda *_a: None,
                    set_buttons=lambda **_k: None,
                    status_var=_VarStub(""),
                ),
                status=SimpleNamespace(status_var=_VarStub("")),
                show_practice=lambda _a: None,
                show_preview_page=lambda: None,
                show_result_page=lambda _r: None,
                capture=SimpleNamespace(start_btn=btn_stub, stop_btn=btn_stub),
            )
            p_ctrl = practice_mod.PracticeController(
                p_win,
                session=SimpleNamespace(active=lambda: False, set_running_controls=lambda _b: None),
                cameras=env.host.cameras,
                recording=env.recording,
                modes=env.modes,
                workflows=env.workflows,
                controls=env.host.controls,
                flags=env.flags,
                exam=lambda: env.host.exam_panel,
            )
            p_ctrl.enter()
            assert alerts and "退出考试" in alerts[-1] and not env.modes.is_active("practice")
            env.host.exit()
            p_ctrl.enter()
            p_ctrl.exit()
            assert env.workflows.active is None
