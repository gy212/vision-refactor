# -*- coding: utf-8 -*-
"""Issue #117 端到端回归：历史成绩导出不预刷原件、别名覆盖与占锁提示、迟到更新及工作台同步去重。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import openpyxl
import pytest

from apps.tk.controllers import exam_snapshot as snap_mod
from apps.tk.controllers.exam import ExamController
from apps.tk.controllers.exam_setup import ExamSetupController
from apps.tk.controllers.exam_workspace_ctrl import ExamWorkspaceController
from core.evaluation import ExamScoringConfig
from core.foundation import EXAM_ROSTER_PATH, PreferenceStore
from core.workflows import (
    DEDUCTION_DETAIL_HEADERS,
    EXAM_SESSION_FILENAME,
    EXPORT_HEADERS,
    RULE_SUMMARY_HEADERS,
    ExamCandidate,
    ExamScorebook,
    ScorebookRegistry,
    WorkflowHost,
    WorkflowPorts,
    collect_action_names,
    save_exam_session,
    write_import_template,
    write_scorebook_xlsx,
)
from tests.exam_reopen_harness import (
    drive_record_to_processing,
    make_exam_segment_ref,
    reopen_stack,
    scoring_payload,
    submit_gated_exam_job,
)

_HISTORICAL_NS = 1_577_836_800_000_000_000
_EXTRA_SHEET = "手工补充"
_EXTRA_CELL_A1 = "考官备注"
_EXTRA_CELL_B1 = "原表保留校验"


def _try_symlink(link: Path, target: Path, *, target_is_directory: bool = False) -> bool:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError:
        return False
    return True


def _add_extra_sheet(xlsx_path: Path) -> None:
    wb = openpyxl.load_workbook(xlsx_path)
    try:
        ws = wb.create_sheet(_EXTRA_SHEET)
        ws["A1"] = _EXTRA_CELL_A1
        ws["B1"] = _EXTRA_CELL_B1
        wb.save(xlsx_path)
    finally:
        wb.close()


def _fingerprint(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest, path.stat().st_mtime_ns


def _read_workbook(path: Path) -> tuple[list[str], dict[str, list[list[Any]]]]:
    wb = openpyxl.load_workbook(path)
    try:
        names = list(wb.sheetnames)
        data = {name: [list(row) for row in wb[name].iter_rows(values_only=True)] for name in names}
    finally:
        wb.close()
    return names, data


def _expected_sheet_headers(rows: list[Any]) -> tuple[list[str], list[str]]:
    summary = (
        list(EXPORT_HEADERS)
        + [f"{name}分" for name in collect_action_names(rows)]
        + list(RULE_SUMMARY_HEADERS)
    )
    return summary, list(DEDUCTION_DETAIL_HEADERS)


def _assert_matches_reference(dest: Path, rows: list[Any], ref_path: Path) -> None:
    write_scorebook_xlsx(ref_path, rows)
    exp_names, exp_data = _read_workbook(ref_path)
    got_names, got_data = _read_workbook(dest)
    assert got_names == ["成绩汇总", "扣分明细"] == exp_names
    summary_hdr, detail_hdr = _expected_sheet_headers(rows)
    assert got_data["成绩汇总"][0] == summary_hdr
    assert got_data["扣分明细"][0] == detail_hdr
    assert got_data == exp_data


def _seed_history_run(
    record_dir: Path,
    *,
    run_id: str = "hist_exp_01",
    extra_sheet: bool = True,
    corrupt_json: bool = False,
    pending_second: bool = False,
    violation: bool = True,
) -> tuple[Path, ExamScoringConfig, Path, Path]:
    run_dir = record_dir / f"exam_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only", default_deduction=10.0)
    candidates = [ExamCandidate(1, "S001", "甲")]
    if pending_second:
        candidates.append(ExamCandidate(2, "S002", "乙"))
    xlsx_path = run_dir / "成绩汇总.xlsx"
    json_path = run_dir / EXAM_SESSION_FILENAME
    book = ExamScorebook(
        roster=candidates,
        path=xlsx_path,
        run_dir=run_dir,
        run_id=run_id,
        exam_config=cfg,
        session_phase="aborted" if pending_second else "completed",
    )
    try:
        book.load_candidates(candidates)
        scoring = scoring_payload(cfg, violation=violation)
        book.update_row(
            book.rows[0],
            status="completed",
            combined_score=scoring["combined_score"],
            combined_percent=scoring["combined_percent"],
            exam_scoring=scoring,
        )
        book.flush()
        save_exam_session(
            run_dir,
            book,
            phase=book.session_phase,
            pending_queue=book.pending_candidates(),
            exam_config=cfg,
            run_id=run_id,
            session_config={"min_record_s": 1.0},
        )
    finally:
        book.close(flush=False)

    if extra_sheet:
        _add_extra_sheet(xlsx_path)
    if corrupt_json:
        json_path.write_text("{corrupt json", encoding="utf-8")

    os.utime(xlsx_path, ns=(_HISTORICAL_NS, _HISTORICAL_NS))
    os.utime(json_path, ns=(_HISTORICAL_NS, _HISTORICAL_NS))
    return run_dir, cfg, xlsx_path, json_path


def _panel_module() -> Any:
    return sys.modules["apps.tk.views.exam_workspace.panel"]


def _wait_until(pred: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError("等待后台事件超时")


def _install_replace_lock(
    monkeypatch: pytest.MonkeyPatch, target: Path, *, message: str = "locked by Excel"
) -> None:
    real_replace = os.replace
    locked_key = str(target.resolve(strict=False))

    def _guarded_replace(src: Any, dst: Any) -> None:
        src_key = str(Path(src).resolve(strict=False))
        dst_key = str(Path(dst).resolve(strict=False))
        if locked_key in {src_key, dst_key}:
            raise PermissionError(message)
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _guarded_replace)


def _find_action_check(row: Any) -> tuple[str, str]:
    es = row.exam_scoring
    assert isinstance(es, dict)
    act = es["actions"][0]
    chk = act["checks"][0]
    return str(act["action"]), str(chk["check_id"])


def test_t1_history_export_cancel_preserves_extra_sheet_and_never_flushes(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """T1：历史工作簿含额外工作表时取消导出，不调 flush，原双文件散列、mtime 与额外表完全不变。"""
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        run_dir, _cfg, xlsx_path, json_path = _seed_history_run(env.record_dir)
        xlsx_before = _fingerprint(xlsx_path)
        json_before = _fingerprint(json_path)

        env.host.open()
        ws = env.host.exam_panel.view
        assert ws.open_history_for_review(run_dir) is True
        book = ws.exam.scorebook
        assert book is not None
        env.tracker.reset_flush_count(book)
        env.alerts.clear()

        monkeypatch.setattr(_panel_module().filedialog, "asksaveasfilename", lambda **_k: "")
        assert ws.review.export_excel() is None
        assert env.tracker.flush_count(book) == 0
        assert _fingerprint(xlsx_path) == xlsx_before
        assert _fingerprint(json_path) == json_before
        names, data = _read_workbook(xlsx_path)
        assert _EXTRA_SHEET in names
        assert data[_EXTRA_SHEET][0][:2] == [_EXTRA_CELL_A1, _EXTRA_CELL_B1]
        assert env.alerts == []


def test_t2_history_export_save_as_preserves_original_and_matches_copy_schema(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """T2：另存为新路径不改原件与 JSON，副本工作表、列序与逐格内容与参考输出完全一致。"""
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        run_dir, _cfg, xlsx_path, json_path = _seed_history_run(env.record_dir)
        xlsx_before = _fingerprint(xlsx_path)
        json_before = _fingerprint(json_path)
        copy_path = tmp_path / "copy_scores.xlsx"
        ref_path = tmp_path / "ref_scores.xlsx"

        env.host.open()
        ws = env.host.exam_panel.view
        assert ws.open_history_for_review(run_dir) is True
        book = ws.exam.scorebook
        assert book is not None
        env.tracker.reset_flush_count(book)
        env.alerts.clear()

        monkeypatch.setattr(
            _panel_module().filedialog, "asksaveasfilename", lambda **_k: str(copy_path)
        )
        assert ws.review.export_excel() == copy_path
        assert env.tracker.flush_count(book) == 0
        assert _fingerprint(xlsx_path) == xlsx_before
        assert _fingerprint(json_path) == json_before
        names, data = _read_workbook(xlsx_path)
        assert _EXTRA_SHEET in names
        assert data[_EXTRA_SHEET][0][:2] == [_EXTRA_CELL_A1, _EXTRA_CELL_B1]
        _assert_matches_reference(copy_path, book.rows, ref_path)
        assert any(kind == "info" and title == "导出成功" for kind, title, _ in env.alerts)
        assert str(copy_path) in env.ws_panel.run.status_var.get()


def test_t3_history_export_explicit_overwrite_aliases_and_degraded_json(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """T3：显式覆盖（相对路径/符号链接目录）更新原表但不改 JSON；损坏 JSON 降级台账受保护。"""
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        run_dir, _cfg, xlsx_path, json_path = _seed_history_run(env.record_dir, run_id="alias_01")
        json_before = _fingerprint(json_path)
        rel_alias = run_dir / ".." / run_dir.name / "成绩汇总.xlsx"
        link_dir = tmp_path / "sym_run"
        aliases = [xlsx_path, rel_alias]
        if _try_symlink(link_dir, run_dir, target_is_directory=True):
            aliases.append(link_dir / "成绩汇总.xlsx")

        env.host.open()
        ws = env.host.exam_panel.view
        assert ws.open_history_for_review(run_dir) is True
        book = ws.exam.scorebook
        assert book is not None
        for idx, alias in enumerate(aliases):
            if idx > 0:
                _add_extra_sheet(xlsx_path)
            os.utime(xlsx_path, ns=(_HISTORICAL_NS, _HISTORICAL_NS))
            before_names, _ = _read_workbook(xlsx_path)
            assert _EXTRA_SHEET in before_names
            monkeypatch.setattr(
                _panel_module().filedialog, "asksaveasfilename", lambda p=alias, **_k: str(p)
            )
            assert ws.review.export_excel() == alias
            after_names, _ = _read_workbook(xlsx_path)
            assert _EXTRA_SHEET not in after_names
            assert xlsx_path.stat().st_mtime_ns != _HISTORICAL_NS
            assert _fingerprint(json_path) == json_before
            _assert_matches_reference(xlsx_path, book.rows, tmp_path / f"ref_alias_{idx}.xlsx")

        deg_dir, _dcfg, deg_xlsx, deg_json = _seed_history_run(
            env.record_dir, run_id="degraded_01", corrupt_json=True
        )
        deg_json_before = _fingerprint(deg_json)
        deg_json_bytes = deg_json.read_bytes()
        assert ws.open_history_for_review(deg_dir) is True
        deg_book = ws.exam.scorebook
        assert deg_book is not None and deg_book.degraded_snapshot is True
        monkeypatch.setattr(
            _panel_module().filedialog, "asksaveasfilename", lambda **_k: str(deg_xlsx)
        )
        assert ws.review.export_excel() == deg_xlsx
        assert _fingerprint(deg_json) == deg_json_before
        assert deg_json.read_bytes() == deg_json_bytes
        assert deg_book.degraded_snapshot is True
        _assert_matches_reference(deg_xlsx, deg_book.rows, tmp_path / "ref_deg.xlsx")


def test_t4_history_export_occupied_original_ui_feedback(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """T4：原表占用时另存成功；显式覆盖返回 None、提示关闭 Excel 并保持原表与目录整洁。"""
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        run_dir, _cfg, xlsx_path, json_path = _seed_history_run(env.record_dir, run_id="locked_01")
        xlsx_before = _fingerprint(xlsx_path)
        json_before = _fingerprint(json_path)
        files_before = sorted(p.name for p in run_dir.iterdir())
        copy_path = tmp_path / "copy_when_locked.xlsx"

        env.host.open()
        ws = env.host.exam_panel.view
        assert ws.open_history_for_review(run_dir) is True
        book = ws.exam.scorebook
        assert book is not None
        _install_replace_lock(monkeypatch, xlsx_path)

        env.alerts.clear()
        monkeypatch.setattr(
            _panel_module().filedialog, "asksaveasfilename", lambda **_k: str(copy_path)
        )
        assert ws.review.export_excel() == copy_path
        assert any(kind == "info" and title == "导出成功" for kind, title, _ in env.alerts)
        assert _fingerprint(xlsx_path) == xlsx_before

        env.alerts.clear()
        monkeypatch.setattr(
            _panel_module().filedialog, "asksaveasfilename", lambda **_k: str(xlsx_path)
        )
        assert ws.review.export_excel() is None
        errors = [msg for kind, title, msg in env.alerts if kind == "error" and title == "导出失败"]
        assert len(errors) == 1
        assert "占用" in errors[0] and "Excel" in errors[0]
        assert "占用" in env.ws_panel.run.status_var.get()
        assert _fingerprint(xlsx_path) == xlsx_before
        assert _fingerprint(json_path) == json_before
        assert sorted(p.name for p in run_dir.iterdir()) == files_before
        names, data = _read_workbook(xlsx_path)
        assert _EXTRA_SHEET in names
        assert data[_EXTRA_SHEET][0][:2] == [_EXTRA_CELL_A1, _EXTRA_CELL_B1]


def test_t5_history_export_late_update_and_session_swap_during_dialog(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """T5：保存弹窗期间迟到更新被纳入导出副本与覆盖原表；弹窗期间切场静默中止零写出。"""
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        other_dir, _ocfg, _ox, _oj = _seed_history_run(env.record_dir, run_id="other_hist_01")
        cfg = ExamScoringConfig(
            actions=("stance",), scoring_mode="rules_only", default_deduction=10.0
        )
        env.host.open()
        ep = env.host.exam_panel
        ws = ep.view
        ep.replace_roster([ExamCandidate(1, "S10", "迟到考生")])
        ws.on_start(override_config=cfg)
        book = ep.scorebook
        run_dir = ep.run_dir
        assert book is not None and run_dir is not None

        seg_ref = make_exam_segment_ref(env.record_dir, "20261219_120001")
        row = drive_record_to_processing(ep, seg_ref=seg_ref)
        step, payload = submit_gated_exam_job(
            env, run_id=ep.session.run_id, row=row, seg_ref=seg_ref, cfg=cfg, violation=True
        )
        copy_path = tmp_path / "late_copy.xlsx"
        orig_xlsx = run_dir / "成绩汇总.xlsx"

        def _release_and_choose(dest: Path) -> str:
            step.release.set()
            _wait_until(lambda: (env.pump() >= 0) and book.rows[0].status == "completed")
            return str(dest)

        monkeypatch.setattr(
            _panel_module().filedialog,
            "asksaveasfilename",
            lambda **_k: _release_and_choose(copy_path),
        )
        assert ws.review.export_excel() == copy_path
        expected_pct = payload["combined_percent"]
        assert book.rows[0].combined_percent == expected_pct
        _assert_matches_reference(copy_path, book.rows, tmp_path / "ref_late_copy.xlsx")

        monkeypatch.setattr(
            _panel_module().filedialog, "asksaveasfilename", lambda **_k: str(orig_xlsx)
        )
        assert ws.review.export_excel() == orig_xlsx
        _assert_matches_reference(orig_xlsx, book.rows, tmp_path / "ref_late_orig.xlsx")

        # 弹窗期间切换历史场次：旧台账导出必须静默中止
        swapped_out = tmp_path / "must_not_exist.xlsx"
        env.alerts.clear()

        def _swap_and_return(**_k: Any) -> str:
            assert ws.open_history_for_review(other_dir) is True
            return str(swapped_out)

        monkeypatch.setattr(_panel_module().filedialog, "asksaveasfilename", _swap_and_return)
        assert ws.review.export_excel() is None
        assert not swapped_out.exists()
        assert env.alerts == []


def test_t6_core_flows_preserved_auto_submit_and_review_save_rollback(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """T6：自动交卷仍走 flush 落盘；复核改判事务更新原件与 JSON 并在占锁失败时回滚。"""
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        cfg = ExamScoringConfig(
            actions=("stance",), scoring_mode="rules_only", default_deduction=10.0
        )
        env.host.open()
        ep = env.host.exam_panel
        ws = ep.view
        ep.replace_roster([ExamCandidate(1, "S20", "自动交卷")])
        ws.on_start(override_config=cfg)
        book = ep.scorebook
        run_dir = ep.run_dir
        assert book is not None and run_dir is not None
        env.tracker.reset_flush_count(book)

        seg_ref = make_exam_segment_ref(env.record_dir, "20261219_130001")
        row = drive_record_to_processing(ep, seg_ref=seg_ref)
        step, _payload = submit_gated_exam_job(
            env, run_id=ep.session.run_id, row=row, seg_ref=seg_ref, cfg=cfg, violation=True
        )
        step.release.set()
        _wait_until(
            lambda: (
                (env.pump() >= 0)
                and ep.session.phase == "completed"
                and book.rows[0].status == "completed"
            )
        )
        assert env.tracker.flush_count(book) >= 1
        snap = json.loads((run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8-sig"))
        assert snap["phase"] == "completed"
        assert "session_config" in snap and "pending_queue" in snap

        assert ws.review.open_detail(0) is True
        action, check_id = _find_action_check(book.rows[0])
        old_pct = book.rows[0].combined_percent
        updated = ws.review.apply_review(action, check_id, "pass", "人工改判通过")
        assert updated is not None and updated.combined_percent != old_pct
        snap_after = json.loads((run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8-sig"))
        assert "session_config" in snap_after and "pending_queue" in snap_after

        # 占锁下复核改判：返回 None、提示失败、回滚内存分数
        orig_xlsx = run_dir / "成绩汇总.xlsx"
        saved_pct = book.rows[0].combined_percent
        env.alerts.clear()
        with monkeypatch.context() as mp:
            _install_replace_lock(mp, orig_xlsx)
            assert ws.review.apply_review(action, check_id, "violation", "应回滚") is None
        assert book.rows[0].combined_percent == saved_pct
        assert any(kind == "error" and title == "复核改判失败" for kind, title, _ in env.alerts)


def test_t7_workspace_sync_coalesced_and_independent_of_persistence(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """T7：工作台同步按载荷去重不双发，独立于 persist_session；无 on_sync 控制器仍回调 set_phase。"""
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        run_dir, cfg, _xlsx, _json = _seed_history_run(
            env.record_dir, run_id="sync_hist_01", pending_second=True
        )
        roster_path = write_import_template(tmp_path / "restore_roster.xlsx")
        PreferenceStore().set(EXAM_ROSTER_PATH, str(roster_path))

        sync_calls: list[str] = []
        phase_calls: list[tuple[str, dict[str, Any]]] = []
        banner_calls: list[str] = []
        save_calls: list[str] = []

        orig_set_phase = env.ws_panel.set_phase
        orig_set_banner = env.ws_panel.set_session_banner
        orig_save = snap_mod.save_exam_session

        monkeypatch.setattr(
            env.ws_panel,
            "set_phase",
            lambda p, **kw: (phase_calls.append((p, kw)), orig_set_phase(p, **kw)),
        )
        monkeypatch.setattr(
            env.ws_panel,
            "set_session_banner",
            lambda t: (banner_calls.append(t), orig_set_banner(t)),
        )
        monkeypatch.setattr(
            snap_mod,
            "save_exam_session",
            lambda *a, **kw: (save_calls.append(str(a[0])), orig_save(*a, **kw)),
        )

        stub_ann = SimpleNamespace(announce=lambda *_a, **_k: None, close=lambda: None)
        ws_init = ExamWorkspaceController(
            env.host, env.ws_panel, setup=ExamSetupController(), restore=True, announcer=stub_ann
        )
        orig_sync = ws_init.sync_workspace
        monkeypatch.setattr(
            ws_init, "sync_workspace", lambda: (sync_calls.append("sync"), orig_sync())
        )
        ws_init.exam.on_sync = ws_init.sync_workspace
        # 初始化 restore=True 已完成单次同步（无双发）
        assert len(phase_calls) == 1 and len(banner_calls) == 1

        def _reset_counts() -> None:
            sync_calls.clear()
            phase_calls.clear()
            banner_calls.clear()
            save_calls.clear()

        # 单次 refresh_rows / refresh / replace_roster / open_history_for_review 均为单次分发
        _reset_counts()
        ws_init.exam.refresh_rows()
        assert len(sync_calls) == 1
        assert len(phase_calls) == 0 and len(banner_calls) == 0

        _reset_counts()
        for _ in range(5):
            ws_init.exam.refresh()
        assert len(sync_calls) == 5
        assert len(phase_calls) == 0 and len(banner_calls) == 0

        _reset_counts()
        ws_init.exam.replace_roster([ExamCandidate(1, "S99", "新考生")])
        assert len(sync_calls) == 1
        assert len(phase_calls) == 1 and len(banner_calls) == 1

        _reset_counts()
        assert ws_init.open_history_for_review(run_dir) is True
        assert len(sync_calls) == 1
        assert len(phase_calls) == 1 and len(banner_calls) == 1

        # 复核改判会独立经 persist_session 落盘，且不触发无变化的重复 set_phase
        _reset_counts()
        assert ws_init.review.open_detail(0) is True
        action, check_id = _find_action_check(ws_init.exam.scorebook.rows[0])
        assert ws_init.review.apply_review(action, check_id, "pass", "复核") is not None
        assert len(sync_calls) == 1
        assert len(phase_calls) == 0 and len(banner_calls) == 0
        assert len(save_calls) == 1

        # 开考与中止为真实阶段切换，必须立即推送 panel.set_phase
        _reset_counts()
        ws_init.on_start(override_config=cfg)
        assert phase_calls[-1][0] in {"calling", "wait_enter", "recording"}
        assert len(save_calls) >= 1

        _reset_counts()
        ws_init.exam.event("abort_exam")
        assert phase_calls[-1][0] == "aborted"
        ws_init.exam.close()

    # 独立 ExamController（on_sync=None）在开窗时回调 view.set_phase，关窗后不再回调
    view_open = True
    seen_phases: list[str] = []

    def _close_and_fail() -> None:
        nonlocal view_open
        view_open = False
        raise RuntimeError("dual start failed")

    fake_view = SimpleNamespace(
        info=lambda *_a: None,
        error=lambda *_a: None,
        ask=lambda *_a: False,
        set_phase=lambda text: seen_phases.append(text),
        set_status=lambda _t: None,
        set_present=lambda _t: None,
        set_announce=lambda _t: None,
        set_roi=lambda _r: None,
        show_rows=lambda _r: None,
        select_row=lambda _id: None,
        selected=lambda: None,
        is_open=lambda: view_open,
        destroy=lambda: None,
    )
    registry = ScorebookRegistry()
    wf_host = WorkflowHost(registry)
    fake_host = SimpleNamespace(
        workflows=wf_host,
        exam_scorebooks=registry,
        exam_ports=lambda *, ui, announcer: WorkflowPorts(
            ui=ui,
            announcer=announcer,
            occupancy=SimpleNamespace(arm=lambda _on: None),
            recorder=SimpleNamespace(),
            scorebook=None,
        ),
        exam_preflight=lambda **_k: [],
        set_exam_mode=lambda _b: None,
        lock_manual_record=lambda _b: None,
        exam_primary_rotation=lambda: 0,
        exam_record_dir=lambda: tmp_path,
        is_dual_ready=lambda: False,
        is_session_active=lambda: False,
        start_dual_session=_close_and_fail,
        post=lambda cb: cb(),
        exam_closed=lambda _c: None,
    )
    ctrl = ExamController(
        fake_host,
        fake_view,
        prefs={},
        announcer=SimpleNamespace(announce=lambda *_a, **_k: None, close=lambda: None),
        restore=False,
    )
    try:
        ctrl.refresh_rows()
        ctrl.refresh()
        assert seen_phases == ["阶段：idle", "阶段：idle"]
        ctrl.replace_roster([ExamCandidate(1, "S98", "关窗测试")])
        seen_phases.clear()
        assert ctrl.start_exam(lambda: True, auto_start_dual=True) is False
        assert view_open is False
        assert seen_phases == ["阶段：ready"]
    finally:
        ctrl.close()
        registry.close_all()
