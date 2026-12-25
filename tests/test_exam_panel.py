# -*- coding: utf-8 -*-
"""考试控制器：名单导入/恢复、换名单时的台账移交、表格刷新、重考与开考、关窗收尾（假视图 + 假主窗口）。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from apps.tk.controllers import exam_rules as exam_mod
from apps.tk.controllers.exam import ExamController
from core.foundation import prefs as user_prefs
from core.workflows import (
    ExamCandidate,
    ExamScorebook,
    ExamSession,
    ScorebookRegistry,
    WorkflowPorts,
    write_import_template,
)
from tests.tk_headless_doubles import HeadlessTclError, isolated_tk_import_env


class _View:
    """``ExamView`` 替身：表格按台账顺序记录行，弹框按类型记录文字。"""

    def __init__(self) -> None:
        self.phase = ""
        self.status = ""
        self.present = ""
        self.rows: dict[str, tuple] = {}
        self.order: list[str] = []
        self.selection: list[str] = []
        self.infos: list[str] = []
        self.errors: list[str] = []
        self.answer = False
        self.destroyed = False

    def info(self, _title, text) -> None:
        self.infos.append(str(text))

    def error(self, _title, text) -> None:
        self.errors.append(str(text))

    def ask(self, _title, _text) -> bool:
        return self.answer

    def set_phase(self, text) -> None:
        self.phase = text

    def set_status(self, text) -> None:
        self.status = text

    def set_present(self, text) -> None:
        self.present = text

    def set_announce(self, _text) -> None:
        pass

    def set_roi(self, _roi) -> None:
        pass

    def show_rows(self, rows) -> None:
        from apps.tk.controllers.exam_rules import row_values

        self.order = [r.row_id for r in rows]
        self.rows = {r.row_id: row_values(r) for r in rows}
        self.selection = [i for i in self.selection if i in self.rows]

    def select_row(self, row_id) -> None:
        self.selection = [row_id]

    def selected(self):
        if not self.selection:
            return None
        return self.selection[0], str(self.rows.get(self.selection[0], ("", ""))[1])

    def is_open(self) -> bool:
        return not self.destroyed

    def destroy(self) -> None:
        self.destroyed = True


def _controller(
    session: ExamSession | None = None, lifecycle: list | None = None, **host_kw
) -> ExamController:
    """命令经真实 CommandExecutor 执行，端口与主窗口回调记录到 ``lifecycle``。"""
    events = lifecycle if lifecycle is not None else []
    registry = ScorebookRegistry()
    host = SimpleNamespace(
        workflows=SimpleNamespace(
            activate=lambda *_a: None, deactivate=lambda s: events.append(("deactivated", s))
        ),
        exam_scorebooks=registry,
        exam_ports=lambda *, ui, announcer: WorkflowPorts(
            recorder=SimpleNamespace(),
            occupancy=SimpleNamespace(
                arm=lambda armed: events.append(("armed", armed)),
                set_roi=lambda roi: events.append(("roi", roi)),
            ),
            announcer=announcer,
            ui=ui,
        ),
        exam_preflight=lambda: [],
        set_exam_mode=lambda active: events.append(("active", active)),
        lock_manual_record=lambda locked: events.append(("locked", locked)),
        exam_primary_rotation=lambda: 0,
        exam_record_dir=lambda: Path("."),
        post=lambda cb: cb(),
        exam_closed=lambda c: events.append(("closed", c)),
        controls=SimpleNamespace(set_roi=lambda roi: events.append(("controls_roi", roi))),
        flags=SimpleNamespace(closing=False),
        set_preview_roi=lambda **_k: None,
        show_detail_page=lambda *_a, **_k: None,
        show_preview_page=lambda: None,
        on_shared_rules_saved=lambda: None,
        is_session_active=lambda: False,
    )
    for key, value in host_kw.items():
        setattr(host, key, value)
    announcer = SimpleNamespace(
        announce=lambda text: events.append(("announce", text)),
        close=lambda: events.append(("announcer_closed",)),
    )
    controller = ExamController(host, _View(), prefs={}, announcer=announcer, restore=False)
    if session is not None:
        controller.session = session
        controller.refresh_rows()
    return controller


def test_close_callback_detaches_and_destroys_window() -> None:
    """WM_DELETE_WINDOW 回调：释放工作流、通知主窗口后必须销毁窗口，不留下脱管的面板。"""
    events: list = []
    controller = _controller(lifecycle=events)

    controller.close()

    assert ("deactivated", controller.session) in events
    assert ("closed", controller) in events
    assert ("announcer_closed",) in events
    assert controller.view.destroyed


def test_imported_roster_path_is_saved_and_restored(tmp_path: Path) -> None:
    roster_path = write_import_template(tmp_path / "roster.xlsx")
    controller = _controller()

    count = controller.load_roster(roster_path, persist=True)

    assert count == 2
    assert controller.session.phase == "ready"
    assert len(controller.session.rows) == 2
    store = user_prefs.PreferenceStore()
    assert store.get(user_prefs.EXAM_ROSTER_PATH) == str(roster_path.resolve())

    restored = _controller()
    restored.restore_roster(store.get(user_prefs.EXAM_ROSTER_PATH))

    assert restored.session.phase == "ready"
    assert len(restored.session.rows) == 2
    assert "已恢复上次名单" in restored.view.status


def test_missing_saved_roster_stays_idle_with_actionable_status(tmp_path: Path) -> None:
    controller = _controller()

    controller.restore_roster(str(tmp_path / "missing.xlsx"))

    assert controller.session.phase == "idle"
    assert controller.session.rows == []
    assert "请重新导入" in controller.view.status


def test_import_roster_is_blocked_while_exam_is_active() -> None:
    session = ExamSession()
    session.load_roster([ExamCandidate(1, "S1", "甲")])
    session.phase = "recording"
    controller = _controller(session)

    assert controller.can_import() is False

    assert len(controller.view.errors) == 1
    assert "先中止当前考试" in controller.view.errors[0]


class _Book:
    def __init__(self, status: str) -> None:
        self.rows = [SimpleNamespace(status=status)]
        self.flush_calls = 0
        self.close_calls = 0

    def flush(self) -> None:
        self.flush_calls += 1

    def close(self) -> None:
        self.close_calls += 1


def test_replacing_roster_hands_processing_scorebook_to_registry() -> None:
    book = _Book("processing")
    book.run_id = "run_proc"
    registry = ScorebookRegistry()
    registry.register("run_proc", book)
    lifecycle: list = []
    controller = _controller(lifecycle=lifecycle, exam_scorebooks=registry)
    controller.scorebook, controller.run_dir = book, Path("old-run")

    controller.replace_roster([ExamCandidate(1, "NEW", "新考生")])

    assert book.flush_calls == 1 and book.close_calls == 0
    assert registry.has_detached and registry.has_processing and registry.has_run_id("run_proc")
    assert controller.scorebook is None and controller.run_dir is None
    assert controller.session.phase == "ready"
    assert lifecycle == [("armed", False), ("active", False), ("locked", False)]
    registry.close_all()


def test_replacing_roster_closes_terminal_scorebook(tmp_path: Path) -> None:
    book = _Book("completed")
    controller = _controller()
    controller.scorebook = book
    controller.replace_roster([ExamCandidate(1, "NEW", "新考生")])
    assert book.flush_calls == 0 and book.close_calls == 1
    assert controller.scorebook is None and controller.session.phase == "ready"

    run_dir = tmp_path / "exam_term_dirty"
    run_dir.mkdir()
    dirty = ExamScorebook(
        path=run_dir / "成绩汇总.xlsx", run_dir=run_dir, run_id="term_dirty", throttle_s=60.0
    )
    dirty.load_candidates([ExamCandidate(1, "S1", "甲")])
    dirty.update_row(dirty.rows[0], status="completed", combined_percent=88)
    controller.host.exam_scorebooks.register("term_dirty", dirty)
    controller.scorebook, controller.run_dir = dirty, run_dir
    controller.replace_roster([ExamCandidate(1, "NEW2", "新乙")])
    assert controller.scorebook is None and not controller.host.exam_scorebooks.has_detached
    assert not controller.host.exam_scorebooks.has_run_id("term_dirty")
    assert (run_dir / "成绩汇总.xlsx").is_file() and (run_dir / "exam_session.json").is_file()


def test_tree_refresh_preserves_selected_candidate() -> None:
    session = ExamSession()
    session.load_roster([ExamCandidate(1, "S1", "甲"), ExamCandidate(2, "S2", "乙")])
    controller = _controller(session)
    selected_id = session.rows[0].row_id
    controller.view.select_row(selected_id)

    session.rows[0].status = "processing"
    controller.refresh_rows()

    assert controller.view.selected()[0] == selected_id
    assert controller.view.rows[selected_id][3] == "processing"


def _book_session(candidates, phase: str, *, pointer: int = 0, run_id: str | None = None):
    book = ExamScorebook(path=None)
    book.load_candidates(candidates)
    session = ExamSession()
    session.rows = book.rows
    session.phase = phase
    session.pointer = pointer
    session.run_id = run_id
    return book, session


def test_aborted_retest_becomes_startable_without_skipping_remaining_roster(tmp_path: Path) -> None:
    book, session = _book_session(
        [ExamCandidate(1, "S1", "甲"), ExamCandidate(2, "S2", "乙")],
        "aborted",
        run_id="run-existing",
    )
    first = book.rows[0]
    book.update_row(first, status="skipped", error_code="exam_aborted")
    events: list = []
    controller = _controller(session, lifecycle=events)
    controller.scorebook = book
    controller.run_dir = tmp_path
    controller.view.select_row(first.row_id)
    commands = []
    controller.dispatch = commands.extend
    controller.view.answer = False  # 测「入队后手动再开考」；不自动点是

    controller.retest(lambda: True)

    assert controller.session.phase == "ready"
    assert controller.session.pointer == 0
    assert len(controller.session.rows) == 3
    assert controller.session.rows[-1].attempt_index == 2
    assert controller.view.selected()[0] == controller.session.rows[-1].row_id

    controller.start_exam(lambda: True)

    assert controller.session.phase == "calling"
    assert controller.session.pointer == 1
    assert controller.session.current is controller.session.rows[1]
    assert [e for e in events if e[0] == "active"] == [("active", True)]
    assert controller.session.run_id == "run-existing"
    assert controller.run_dir == tmp_path
    # 沿用的台账登记到新场次，录后结果按 run_id 回填到它
    registry = controller.host.exam_scorebooks
    assert (
        registry.apply(
            SimpleNamespace(segment_id="none", exam_run_id="run-existing", status="queued")
        )
        is None
    )
    assert registry.unregister("run-existing", close=False) is book
    assert any(command.kind == "ANNOUNCE" for command in commands)
    book.close()


def test_completed_retest_can_auto_start_when_confirmed(tmp_path: Path) -> None:
    book, session = _book_session(
        [ExamCandidate(1, "S1", "甲")], "completed", pointer=1, run_id="run-done"
    )
    first = book.rows[0]
    book.update_row(first, status="completed", combined_percent=88, combined_score=0.88)
    controller = _controller(session)
    controller.scorebook = book
    controller.run_dir = tmp_path
    controller.view.select_row(first.row_id)
    commands: list = []
    controller.dispatch = commands.extend
    controller.view.answer = True

    controller.retest(lambda: True)

    assert controller.session.phase == "calling"
    assert controller.session.pointer == 1
    assert controller.session.current is not None
    assert controller.session.current.attempt_index == 2
    assert any(c.kind == "ANNOUNCE" for c in commands)
    book.close()


def test_retest_without_scorebook_explains_workflow() -> None:
    session = ExamSession()
    session.load_roster([ExamCandidate(1, "S1", "甲")])
    controller = _controller(session)
    controller.view.select_row(session.rows[0].row_id)

    controller.retest(lambda: True)

    assert len(controller.view.errors) == 1
    assert "成绩台账" in controller.view.errors[0]
    assert "开始考试" in controller.view.errors[0]


def test_retest_rejects_pure_pending_candidate() -> None:
    book, session = _book_session([ExamCandidate(1, "S1", "甲")], "ready")
    controller = _controller(session)
    controller.scorebook = book
    controller.view.select_row(session.rows[0].row_id)

    controller.retest(lambda: True)

    assert len(controller.session.rows) == 1
    assert any("无需重考" in msg for msg in controller.view.infos)
    book.close()


def test_retest_falls_back_to_session_current_when_no_selection() -> None:
    book, session = _book_session(
        [ExamCandidate(1, "S1", "甲"), ExamCandidate(2, "S2", "乙")], "wait_enter"
    )
    book.update_row(book.rows[0], status="failed", error_code="begin_failed")
    controller = _controller(session)
    controller.scorebook = book
    controller.view.selection = []  # 故意不选中

    controller.retest(lambda: True)

    assert len(controller.session.rows) == 3
    assert controller.session.rows[-1].attempt_index == 2
    assert controller.session.rows[-1].candidate.student_id == "S1"
    assert any("队尾" in msg for msg in controller.view.infos)
    book.close()


def test_nonempty_aborted_session_does_not_claim_roster_is_missing() -> None:
    session = ExamSession()
    session.load_roster([ExamCandidate(1, "S1", "甲")])
    session.phase = "aborted"

    def preflight():
        raise AssertionError("phase validation must run before preflight")

    controller = _controller(session, exam_preflight=preflight)

    controller.start_exam(lambda: True)

    assert len(controller.view.errors) == 1
    assert "中止" in controller.view.errors[0]
    assert "导入名单" not in controller.view.errors[0]


def test_retest_and_start_refusal_texts() -> None:
    row = SimpleNamespace(
        candidate=SimpleNamespace(name="甲"), status="processing", attempt_index=1
    )
    refusal = exam_mod.retest_refusal(row, [row])
    assert refusal is not None and "后台评分" in refusal and "processing" not in refusal
    row.status = "completed"
    assert exam_mod.retest_refusal(row, [row]) is None
    assert exam_mod.roi_problem((0.5, 0.0, 0.4, 1.0)) is not None
    assert exam_mod.roi_problem((0.1, 0.1, 0.9, 0.9)) is None
    assert exam_mod.start_refusal(ExamSession()) == "请先导入名单"


def test_exam_host_open_reuses_workspace_and_reopens_after_exit(
    monkeypatch, tmp_path: Path
) -> None:
    from apps.tk.controllers import exam_workspace_ctrl as ws_ctrl_mod
    from apps.tk.controllers.exam_host import ExamHostAdapter
    from apps.tk.controllers.exam_setup import ExamSetupController
    from core.foundation import PreferenceStore
    from core.live import LiveControls
    from core.workflows import ModeManager, ScorebookRegistry, WorkflowHost

    shown: list[bool] = []
    built: list[object] = []
    noop = lambda *_a, **_k: None  # noqa: E731
    ws_names = (
        "connect reset_workspace set_config set_timing set_roi set_phase set_present set_announce "
        "show_rows select_row destroy set_config_locked set_session_banner set_phase_info "
        "set_status refresh_buttons info error"
    ).split()
    ws_view = SimpleNamespace(
        **dict.fromkeys(ws_names, noop),
        selected=lambda: None,
        is_open=lambda: True,
        ask=lambda *_a: False,
    )
    scorebooks = ScorebookRegistry()
    adapter = ExamHostAdapter(
        root=None,
        workflows=WorkflowHost(scorebooks),
        scorebooks=scorebooks,
        modes=ModeManager(),
        controls=LiveControls(),
        flags=SimpleNamespace(auto_compare=False, closing=False),
        post=lambda cb: cb(),
        session_active=lambda: False,
    )
    adapter.attach(
        SimpleNamespace(root=None, exam_workspace=ws_view, show_exam=shown.append),
        SimpleNamespace(active=lambda: False),
        SimpleNamespace(sync_warmup=noop),
        SimpleNamespace(state="idle"),
    )
    orig_init = ws_ctrl_mod.ExamWorkspaceController.__init__
    pref = PreferenceStore(lambda: tmp_path / "prefs.json")
    monkeypatch.setattr(
        ws_ctrl_mod.ExamWorkspaceController,
        "__init__",
        lambda self, h, p: built.append(self)
        or orig_init(self, h, p, setup=ExamSetupController(pref), restore=False),
    )

    adapter.open()
    adapter.open()
    assert len(built) == 1 and shown == [True, True] and adapter.exam_panel is not None
    adapter.exit()
    assert adapter.exam_panel is None and shown[-1] is False
    adapter.open()
    assert len(built) == 2 and shown[-1] is True


def test_exam_workspace_builds_on_real_tk() -> None:
    tk = pytest.importorskip("tkinter")

    from apps.tk.controllers.exam_workspace_ctrl import ExamWorkspaceController
    from apps.tk.views.exam_workspace import ExamWorkspacePanel

    try:
        root = tk.Tk()
    except tk.TclError as exc:  # pragma: no cover - 无显示环境
        pytest.skip(f"Tk 不可用：{exc}")
    root.withdraw()
    try:
        host = _controller().host
        panel = ExamWorkspacePanel(root)
        workspace = ExamWorkspaceController(host, panel, restore=False)
        controller = workspace.exam
        controller.replace_roster([ExamCandidate(1, "S1", "甲"), ExamCandidate(2, "S2", "乙")])
        assert panel.run.tree.get_children() == tuple(r.row_id for r in controller.session.rows)
        panel.select_row(controller.session.rows[1].row_id)
        assert panel.selected() == (controller.session.rows[1].row_id, "S2")
        controller.close()
        assert not workspace.is_open()
    finally:
        root.destroy()


def _build_headless_workspace(
    headless_tk,
    tcl_error: type[Exception],
    mods: tuple,
    *,
    monkeypatch,
    alerts: list[tuple] | None = None,
    host=None,
):
    from apps.tk.controllers.exam_workspace_ctrl import ExamWorkspaceController

    widgets_mod, setup_mod, run_mod, panel_mod = mods
    buttons: dict[str, object] = {}

    def make_button(parent=None, *, text: str = "", command=None, **kw):
        btn = headless_tk.widget(parent, text=text, command=command, tcl_error=tcl_error, **kw)
        buttons[text] = command
        return btn

    class _HeadlessTree(type(headless_tk.widget(tcl_error=tcl_error))):
        def __init__(self, master=None, **kw):
            super().__init__(master, tcl_error=tcl_error, **kw)
            self._items, self._order, self._sel = {}, [], ()

        def insert(self, _p, _idx, *, iid="", values=(), **_kw):
            key = str(iid or f"item_{len(self._order)}")
            self._items[key] = {"values": tuple(values)}
            if key not in self._order:
                self._order.append(key)
            return key

        def item(self, iid, option=None, **kw):
            if kw and iid in self._items:
                return self._items[iid].update(kw)
            return self._items[iid][option] if option else self._items[iid]

        def move(self, iid, _p, _idx):
            if iid in self._order:
                self._order.remove(iid)
                self._order.append(iid)

        def delete(self, *iids):
            for iid in iids:
                self._items.pop(str(iid), None)
                if str(iid) in self._order:
                    self._order.remove(str(iid))
            self._sel = tuple(s for s in self._sel if s in self._items)

        def get_children(self):
            return tuple(self._order)

        def selection_set(self, iid):
            self._sel = (str(iid),) if str(iid) in self._items else ()

        def selection(self):
            return self._sel

    headless_tk.patch_widgets(
        widgets_mod,
        setup_mod,
        run_mod,
        panel_mod,
        tcl_error=tcl_error,
        ttk_overrides={"Button": make_button, "Treeview": _HeadlessTree},
    )

    if alerts is not None:

        def fail_modal(t, msg, **kw):
            if kw.get("parent") is not None and not kw["parent"].alive:
                raise tcl_error("modal on destroyed win")
            alerts.append((t, msg))

        for mod in (panel_mod, setup_mod):
            monkeypatch.setattr(mod.messagebox, "showinfo", fail_modal)
            monkeypatch.setattr(mod.messagebox, "showerror", fail_modal)

    root = headless_tk.widget(tcl_error=tcl_error)
    panel = panel_mod.ExamWorkspacePanel(root, root=root)
    return (
        root,
        panel,
        ExamWorkspaceController(host or _controller().host, panel, restore=False),
        buttons,
    )


_WS_MOD_NAMES = (
    "apps.tk.views.widgets",
    "apps.tk.views.exam_workspace.setup_section",
    "apps.tk.views.exam_workspace.run_section",
    "apps.tk.views.exam_workspace.panel",
)


def test_exam_workspace_modals_abort_silently_after_prepare_for_app_close(
    monkeypatch, headless_tk, tmp_path: Path
) -> None:
    with headless_tk.modules(*_WS_MOD_NAMES) as (mods, tcl_error):
        panel_mod = mods[-1]
        alerts: list[tuple] = []
        root1, panel1, ws1, buttons1 = _build_headless_workspace(
            headless_tk, tcl_error, mods, monkeypatch=monkeypatch, alerts=alerts
        )
        book1, sess1 = _book_session([ExamCandidate(1, "S1", "甲")], "completed", run_id="run-1")
        ws1.exam.session = sess1
        ws1.exam.scorebook = book1
        ws1.exam.run_dir = tmp_path

        out_xlsx = tmp_path / "late_export.xlsx"

        def close_and_return_xlsx(**_k):
            ws1.exam.prepare_for_app_close()
            root1.destroy()
            return str(out_xlsx)

        monkeypatch.setattr(panel_mod.filedialog, "asksaveasfilename", close_and_return_xlsx)
        buttons1["导出 Excel 成绩单…"]()
        assert not ws1.is_open()
        assert ws1.exam.scorebook is None
        assert not out_xlsx.exists()
        assert alerts == []
        assert ws1.review.export_excel() is None
        assert not out_xlsx.exists()
        book1.close()

        # 2) 导入名单模态阻塞期间主窗关窗：不导入名单、不写偏好、不抛错
        root2, panel2, ws2, buttons2 = _build_headless_workspace(
            headless_tk, tcl_error, mods, monkeypatch=monkeypatch, alerts=alerts
        )
        roster_xlsx = write_import_template(tmp_path / "roster.xlsx")

        def close_and_return_roster(**_k):
            ws2.exam.prepare_for_app_close()
            root2.destroy()
            return str(roster_xlsx)

        monkeypatch.setattr(panel_mod.filedialog, "askopenfilename", close_and_return_roster)
        buttons2["导入名单…"]()
        assert not ws2.is_open()
        assert ws2.exam.session.rows == []
        assert alerts == []

        # 3) 下载导入模板模态阻塞期间主窗关窗：不写文件、不弹完成提示
        root3, panel3, ws3, buttons3 = _build_headless_workspace(
            headless_tk, tcl_error, mods, monkeypatch=monkeypatch, alerts=alerts
        )
        tpl_xlsx = tmp_path / "tpl.xlsx"

        def close_and_return_tpl(**_k):
            ws3.exam.prepare_for_app_close()
            root3.destroy()
            return str(tpl_xlsx)

        monkeypatch.setattr(panel_mod.filedialog, "asksaveasfilename", close_and_return_tpl)
        buttons3["下载名单模板…"]()
        assert not ws3.is_open()
        assert not tpl_xlsx.exists()
        assert alerts == []


def test_headless_tk_doubles_work_under_real_tcl_error_and_missing_tkinter(
    monkeypatch, headless_tk, tmp_path: Path
) -> None:
    """双分支回归：无论宿主装有真实 tkinter 还是缺失 tkinter，共享无头替身均绑定激活 TclError。"""

    class _SimulatedRealTclError(Exception):
        """模拟 Windows 标准库 _tkinter.TclError（与 HeadlessTclError 无继承关系）。"""

    for simulated_err, expected_err in (
        (_SimulatedRealTclError, _SimulatedRealTclError),
        (None, HeadlessTclError),
    ):
        with isolated_tk_import_env(monkeypatch, simulated_tcl_error=simulated_err):
            with headless_tk.modules(*_WS_MOD_NAMES) as (mods, tcl_error):
                panel_mod = mods[-1]
                assert tcl_error is expected_err
                root, panel, ws, buttons = _build_headless_workspace(
                    headless_tk, tcl_error, mods, monkeypatch=monkeypatch
                )
                book, sess = _book_session(
                    [ExamCandidate(1, "S1", "甲")], "completed", run_id="run-dual"
                )
                ws.exam.session = sess
                ws.exam.scorebook = book
                ws.exam.run_dir = tmp_path
                out_xlsx = tmp_path / f"dual_{expected_err.__name__}.xlsx"

                def close_on_export(**_k):
                    ws.exam.prepare_for_app_close()
                    root.destroy()
                    return str(out_xlsx)

                monkeypatch.setattr(panel_mod.filedialog, "asksaveasfilename", close_on_export)
                buttons["导出 Excel 成绩单…"]()
                with pytest.raises(expected_err):
                    panel.root.winfo_exists()
                assert not panel.is_open()
                assert not ws.is_open()
                assert not out_xlsx.exists()
                book.close()


def test_exam_controller_retest_aborts_start_when_closed_during_ask(tmp_path: Path) -> None:
    book, session = _book_session(
        [ExamCandidate(1, "S1", "甲")], "completed", pointer=1, run_id="run-close"
    )
    book.update_row(book.rows[0], status="completed", combined_percent=90, combined_score=0.9)
    events: list = []
    controller = _controller(session, lifecycle=events)
    controller.scorebook = book
    controller.run_dir = tmp_path
    controller.view.select_row(book.rows[0].row_id)
    commands: list = []
    controller.dispatch = commands.extend
    save_roi_calls: list[bool] = []

    def close_during_ask(_title: str, _text: str) -> bool:
        controller.prepare_for_app_close()
        return True

    controller.view.ask = close_during_ask
    controller.retest(lambda: save_roi_calls.append(True) or True)

    assert not controller.view.is_open()
    assert controller.scorebook is None
    assert save_roi_calls == []
    assert controller.session.phase != "calling"
    assert ("active", True) not in events
    assert all(cmd.kind != "ANNOUNCE" for cmd in commands)
    book.close()


def test_exam_host_and_practice_controller_suppress_modals_when_closing(
    monkeypatch, headless_tk
) -> None:
    from apps.tk.controllers import exam_host as exam_host_mod
    from apps.tk.controllers.flags import LiveFlags
    from core.live import LiveControls
    from core.workflows import PRACTICE, ModeManager, ScorebookRegistry, WorkflowHost

    with headless_tk.modules("apps.tk.controllers.practice") as ((practice_mod,), _tcl_error):
        shown: list[tuple] = []
        monkeypatch.setattr(
            practice_mod.messagebox, "showinfo", lambda *a, **k: shown.append((a, k))
        )
        monkeypatch.setattr(
            practice_mod.messagebox, "showwarning", lambda *a, **k: shown.append((a, k))
        )
        monkeypatch.setattr(
            practice_mod.messagebox, "showerror", lambda *a, **k: shown.append((a, k))
        )

        modes = ModeManager()
        modes.enter(PRACTICE)
        flags = LiveFlags(closing=True)
        scorebooks = ScorebookRegistry()
        adapter = exam_host_mod.ExamHostAdapter(
            root=None,
            workflows=WorkflowHost(scorebooks),
            scorebooks=scorebooks,
            modes=modes,
            controls=LiveControls(),
            flags=flags,
            post=lambda cb: cb(),
            session_active=lambda: False,
        )
        adapter.open()  # closing=True 时不弹“请先退出学生练习”也不开窗

        result_updates: list[dict] = []
        sv = SimpleNamespace(set=lambda _t: None)
        controls = SimpleNamespace(busy=False)
        controls.review_record = lambda *_a: (
            setattr(flags, "closing", True) or controls.on_record_updated({"id": "r1"})
        )
        panel = SimpleNamespace(
            mode="practice", record={"id": "r1"}, set_record=result_updates.append
        )
        window = SimpleNamespace(
            practice=SimpleNamespace(controls=controls, status_var=sv, set_result_text=sv.set),
            status=SimpleNamespace(status_var=sv),
            result_panel=panel,
            root=None,
        )
        flags.closing = False
        p_ctrl = practice_mod.PracticeController(
            window,
            session=SimpleNamespace(active=lambda: False),
            cameras=SimpleNamespace(),
            recording=SimpleNamespace(),
            modes=modes,
            workflows=WorkflowHost(scorebooks),
            controls=LiveControls(),
            flags=flags,
            exam=lambda: None,
        )
        p_ctrl.review("r1", "c1", "confirmed", "师", "")
        assert result_updates == []  # review 期间 flags.closing 变 True 后不再更新结果页

        p_ctrl.alert("标题", "内容", error=True)
        p_ctrl.enter()
        p_ctrl.start()
        assert shown == []
