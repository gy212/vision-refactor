# -*- coding: utf-8 -*-
"""Issue #115 可控时序闭环回归：同场重开/冲突、跨场浏览、完成在先、冷启动恢复与关窗收尾。

全部用例基于真实 ``SegmentFinalizer``、``RecordingController``、``WorkflowHost``、
``ScorebookRegistry``、``ExamHostAdapter``、``ExamWorkspaceController`` 与
``ShutdownCoordinator``（无头运行，WSL2 直接执行），通过事件门控精确控制录后评分完成时机，
并在磁盘回读 ``exam_session.json`` 与 ``成绩汇总.xlsx`` 核验片段绑定、终态与单写者不变量。
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import pytest

from core.evaluation import ExamScoringConfig
from core.workflows import (
    EXAM_SESSION_FILENAME,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    load_exam_session,
    save_exam_session,
)
from tests.exam_reopen_harness import (
    drive_record_to_processing,
    make_exam_segment_ref,
    read_disk_state,
    reopen_stack,
    result_payload,
    scoring_payload,
    submit_gated_exam_job,
)


def test_scenario_1_same_session_reopen_conflict_and_roster_switch_retry(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """场景 1（同场）：在途复核/续考拦截、同号异目录冲突、换名单移交后拦截与落盘失败重试闭环。"""
    import core.workflows.exam.scorebook as scorebook_mod

    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only", default_deduction=10.0)
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view
        ep.replace_roster([ExamCandidate(1, "S1", "张三")])
        ws_ctrl.on_start(override_config=cfg)

        active_book = ep.scorebook
        run_dir = ep.run_dir
        run_id = ep.session.run_id
        assert active_book is not None and run_dir is not None and run_id

        seg_ref = make_exam_segment_ref(env.record_dir, "20261218_100001")
        row = drive_record_to_processing(ep, seg_ref=seg_ref)
        assert ep.session.phase == "completed"
        assert row.status == "processing" and row.segment_id == seg_ref.segment_id

        step, expected = submit_gated_exam_job(
            env,
            run_id=run_id,
            row=row,
            seg_ref=seg_ref,
            cfg=cfg,
            violation=True,
        )
        env.pump()
        assert row.status == "processing"

        # 统计单次回填：仅允许最后一行被 completed 回填一次
        completed_updates = 0
        orig_update = active_book.update_row

        def _spy_update(target_row: Any, **fields: Any) -> None:
            nonlocal completed_updates
            if fields.get("status") == "completed":
                completed_updates += 1
            orig_update(target_row, **fields)

        monkeypatch.setattr(active_book, "update_row", _spy_update)

        created_before = env.tracker.created_count
        env.alerts.clear()

        # 1a) 同场复核 + 同场续考 + 路径变体（相对上级/快照文件路径）均走公共入口在建写者前拦截
        assert ws_ctrl.open_history_for_review(run_dir) is False
        assert ws_ctrl.resume_history_session(run_dir) is False
        assert ws_ctrl.open_history_for_review(run_dir / ".." / run_dir.name) is False
        assert ws_ctrl.resume_history_session(run_dir / EXAM_SESSION_FILENAME) is False
        assert env.tracker.created_count == created_before
        assert ep.scorebook is active_book
        assert ep.session.phase == "completed"
        assert row.status == "processing" and row.segment_id == seg_ref.segment_id
        assert active_book.get_by_segment(seg_ref.segment_id) is row
        assert len(env.alerts) == 4
        assert all(kind == "info" and "稍后" in msg for kind, _t, msg in env.alerts)

        # 1b) 同 session_id 不同目录明确提示冲突，且零新建写者
        conflict_dir = tmp_path / "external_copy" / f"exam_{run_id}"
        conflict_dir.mkdir(parents=True)
        (conflict_dir / EXAM_SESSION_FILENAME).write_text(
            json.dumps({"schemaVersion": 1, "run_id": run_id, "phase": "completed", "rows": []}),
            encoding="utf-8",
        )
        env.alerts.clear()
        assert ws_ctrl.open_history_for_review(conflict_dir) is False
        assert ws_ctrl.resume_history_session(conflict_dir) is False
        assert env.tracker.created_count == created_before
        assert ep.scorebook is active_book
        assert len(env.alerts) == 2
        assert all(
            kind == "error" and run_id in msg and str(conflict_dir) in msg
            for kind, _t, msg in env.alerts
        )

        # 1c) 直接调 ExamController.load_loaded_session 的纵深防御也拦截并关闭临时台账
        direct_loaded = load_exam_session(conflict_dir)
        assert ep.load_loaded_session(direct_loaded) is False
        assert ep.scorebook is active_book
        assert env.tracker.live_count == 1

        # 1d) 放行录后任务 -> 仅回填一次并落盘
        step.release.set()
        assert env.recording.service.finalizer.wait_idle(5.0)
        env.pump()
        active_book.flush()
        assert completed_updates == 1
        assert row.status == "completed"
        assert row.combined_percent == expected["combined_percent"]
        snap, xlsx_rows = read_disk_state(run_dir)
        assert snap["rows"][0]["status"] == "completed"
        assert snap["rows"][0]["segment_id"] == seg_ref.segment_id
        assert snap["rows"][0]["combined_percent"] == expected["combined_percent"]
        assert xlsx_rows[0]["状态"] == "completed"
        assert xlsx_rows[0]["综合分"] == expected["combined_percent"]
        assert xlsx_rows[0]["片段ID"] == seg_ref.segment_id
        assert env.tracker.max_concurrent_for(run_dir) == 1

        # 1e) 切换名单后旧场进入移交态：同场复核/续考仍拦截；末条落盘遇锁保留注册并支持重试
        orig_xlsx = scorebook_mod.write_scorebook_xlsx
        lock_excel = [False]
        locked_target: list[Path | None] = [None]

        def _flaky_xlsx(path: Path, rows: Any) -> None:
            if (
                lock_excel[0]
                and locked_target[0] is not None
                and Path(path).parent == locked_target[0]
            ):
                raise PermissionError("Excel locked by viewer")
            orig_xlsx(path, rows)

        monkeypatch.setattr(scorebook_mod, "write_scorebook_xlsx", _flaky_xlsx)
        ep.replace_roster([ExamCandidate(1, "D1", "李四")])
        ws_ctrl.on_start(override_config=cfg)
        detached_book = ep.scorebook
        detached_dir = ep.run_dir
        detached_id = ep.session.run_id
        assert detached_book is not None and detached_dir is not None
        locked_target[0] = detached_dir
        seg_ref_d = make_exam_segment_ref(env.record_dir, "20261218_100002")
        row_d = drive_record_to_processing(ep, seg_ref=seg_ref_d, now_base=30)
        step_d, expected_d = submit_gated_exam_job(
            env,
            run_id=detached_id,
            row=row_d,
            seg_ref=seg_ref_d,
            cfg=cfg,
            violation=False,
        )
        env.pump()

        env.tracker.reset_flush_count(detached_book)
        ep.replace_roster([ExamCandidate(1, "NEW1", "新名单生")])
        assert env.tracker.flush_count(detached_book) == 1
        assert ep.scorebook is None
        assert env.scorebooks.has_detached is True

        created_after_switch = env.tracker.created_count
        env.alerts.clear()
        assert ws_ctrl.open_history_for_review(detached_dir) is False
        assert ws_ctrl.resume_history_session(detached_dir) is False
        assert env.tracker.created_count == created_after_switch
        assert ep.scorebook is None
        assert ep.session.rows[0].candidate.student_id == "NEW1"
        assert len(env.alerts) == 2

        # 注入 Excel 占锁使移交末条落盘失败 -> 登记表保留注册并阻断过早重开
        lock_excel[0] = True
        step_d.release.set()
        assert env.recording.service.finalizer.wait_idle(5.0)
        env.pump()
        assert detached_book.rows[0].status == "completed"
        assert env.scorebooks.has_detached is True
        assert env.scorebooks.has_run_id(detached_id) is True

        env.alerts.clear()
        assert ws_ctrl.open_history_for_review(detached_dir) is False
        assert env.tracker.created_count == created_after_switch
        assert any("Excel locked by viewer" in msg or "占用" in msg for _, _, msg in env.alerts)

        # 解除占锁后重开：先重试落盘并释放旧写者，再单写者挂载历史
        lock_excel[0] = False
        env.alerts.clear()
        assert ws_ctrl.open_history_for_review(detached_dir) is True
        assert env.alerts == []
        assert ep.run_dir == detached_dir
        assert ep.scorebook is not None and ep.scorebook is not detached_book
        assert env.scorebooks.has_detached is False
        assert env.tracker.max_concurrent_for(detached_dir) == 1
        snap_d, xlsx_d = read_disk_state(detached_dir)
        assert snap_d["rows"][0]["status"] == "completed"
        assert snap_d["rows"][0]["segment_id"] == seg_ref_d.segment_id
        assert snap_d["rows"][0]["combined_percent"] == expected_d["combined_percent"]
        assert xlsx_d[0]["状态"] == "completed"
        assert xlsx_d[0]["综合分"] == expected_d["combined_percent"]
        assert xlsx_d[0]["片段ID"] == seg_ref_d.segment_id


def test_scenario_1b_aborted_inflight_blocks_review_resume_and_keeps_dialog_open(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """场景 1b（同场中止态）：前生在途 processing、后生 pending 时同场复核/续考均拦截且弹窗保持打开。"""
    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only", default_deduction=10.0)
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view
        ep.replace_roster([ExamCandidate(1, "A1", "前生在途"), ExamCandidate(2, "A2", "后生待考")])
        ws_ctrl.on_start(override_config=cfg)

        active_book = ep.scorebook
        run_dir = ep.run_dir
        run_id = ep.session.run_id
        assert active_book is not None and run_dir is not None and run_id

        seg_ref = make_exam_segment_ref(env.record_dir, "20261218_105001")
        row_a1 = drive_record_to_processing(ep, seg_ref=seg_ref)
        step, expected = submit_gated_exam_job(
            env,
            run_id=run_id,
            row=row_a1,
            seg_ref=seg_ref,
            cfg=cfg,
            violation=True,
        )
        ep.event("abort_exam")
        env.pump()
        assert ep.session.phase == "aborted"
        assert row_a1.status == "processing" and row_a1.segment_id == seg_ref.segment_id
        assert ep.session.rows[1].status == "pending"

        # 通过真实历史弹窗触发复核与断点续考：均拦截、零新建写者、弹窗保持打开
        ws_ctrl.on_open_history()
        hdlg = env.ws_panel.history_dialog
        assert hdlg is not None and hdlg.is_open() is True
        assert hdlg.wait_idle(5.0)
        env.pump()
        assert hdlg.selected_entry() is not None and hdlg.selected_entry().can_resume is True

        created_before = env.tracker.created_count
        env.alerts.clear()
        hdlg.open_review()
        hdlg.resume_selected()
        assert hdlg.is_open() is True
        assert env.tracker.created_count == created_before
        assert ep.scorebook is active_book
        assert ep.session.phase == "aborted"
        assert row_a1.status == "processing" and row_a1.segment_id == seg_ref.segment_id
        assert len(env.alerts) == 2
        assert all(kind == "info" and "稍后" in msg for kind, _t, msg in env.alerts)

        # 放行前生录后回填后，直接从保持打开的弹窗点续考即可关闭弹窗并叫号后生
        step.release.set()
        assert env.recording.service.finalizer.wait_idle(5.0)
        env.pump()
        active_book.flush()
        assert row_a1.status == "completed"
        assert row_a1.combined_percent == expected["combined_percent"]

        env.alerts.clear()
        hdlg.resume_selected()
        assert hdlg.is_open() is False
        assert env.alerts == []
        assert ep.session.phase == "calling"
        assert ep.session.current is not None and ep.session.current.candidate.student_id == "A2"
        assert env.tracker.max_concurrent_for(run_dir) == 1

        snap, xlsx_rows = read_disk_state(run_dir)
        assert snap["rows"][0]["status"] == "completed"
        assert snap["rows"][0]["segment_id"] == seg_ref.segment_id
        assert snap["rows"][0]["combined_percent"] == expected["combined_percent"]
        assert snap["rows"][1]["status"] == "pending"
        assert xlsx_rows[0]["状态"] == "completed"
        assert xlsx_rows[0]["综合分"] == expected["combined_percent"]
        assert xlsx_rows[0]["片段ID"] == seg_ref.segment_id


def test_scenario_2_cross_session_browse_single_handoff_flush_and_late_backfill(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """场景 2（跨场）：A 场末生在途时浏览 B 场，A 仅由登记表单次移交落盘，放行后独立回填并释放。"""
    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only", default_deduction=10.0)
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        dir_b = env.record_dir / "exam_hist_b"
        dir_b.mkdir(parents=True)
        book_b = ExamScorebook(
            path=dir_b / "成绩汇总.xlsx",
            run_dir=dir_b,
            exam_config=cfg,
            roster=[ExamCandidate(1, "B1", "历史乙")],
            run_id="hist_b",
            session_phase="completed",
        )
        book_b.load_candidates([ExamCandidate(1, "B1", "历史乙")])
        s_b = scoring_payload(cfg, violation=False)
        book_b.update_row(
            book_b.rows[0],
            status="completed",
            combined_percent=s_b["combined_percent"],
            combined_score=s_b["combined_score"],
            exam_scoring=s_b,
        )
        save_exam_session(dir_b, book_b, phase="completed", exam_config=cfg, run_id="hist_b")
        book_b.close()

        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view
        ep.replace_roster([ExamCandidate(1, "A1", "考场甲")])
        ws_ctrl.on_start(override_config=cfg)
        book_a, dir_a, id_a = ep.scorebook, ep.run_dir, ep.session.run_id
        assert book_a is not None and dir_a is not None
        seg_ref_a = make_exam_segment_ref(env.record_dir, "20261218_110001")
        row_a = drive_record_to_processing(ep, seg_ref=seg_ref_a)
        step_a, expected_a = submit_gated_exam_job(
            env, run_id=id_a, row=row_a, seg_ref=seg_ref_a, cfg=cfg
        )
        env.pump()

        # 跨场打开 B 场：A 场移交仅触发 1 次 flush，B 场成功挂载
        env.tracker.reset_flush_count(book_a)
        env.alerts.clear()
        ws_ctrl.open_history_for_review(dir_b)
        assert env.alerts == []
        assert env.tracker.flush_count(book_a) == 1
        assert ep.run_dir == dir_b
        assert ep.session.rows[0].candidate.student_id == "B1"
        assert env.scorebooks.has_detached is True
        assert env.scorebooks.has_run_id(id_a) is True

        # 放行 A 场录后分析：后台回填 A 场并落盘注销，不干扰当前界面上的 B 场
        step_a.release.set()
        assert env.recording.service.finalizer.wait_idle(5.0)
        env.pump()
        assert env.scorebooks.has_detached is False
        assert env.scorebooks.has_run_id(id_a) is False
        assert ep.run_dir == dir_b
        assert ep.session.rows[0].candidate.student_id == "B1"

        snap_a, xlsx_a = read_disk_state(dir_a)
        assert snap_a["rows"][0]["status"] == "completed"
        assert snap_a["rows"][0]["segment_id"] == seg_ref_a.segment_id
        assert snap_a["rows"][0]["combined_percent"] == expected_a["combined_percent"]
        assert xlsx_a[0]["状态"] == "completed"
        assert xlsx_a[0]["综合分"] == expected_a["combined_percent"]
        assert xlsx_a[0]["片段ID"] == seg_ref_a.segment_id
        assert env.tracker.max_concurrent_for(dir_a) == 1
        assert env.tracker.max_concurrent_for(dir_b) == 1


def test_scenario_3_completed_first_reopen_review_and_resume_with_single_writer(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """场景 3（完成在先）：回填先完成后重开同场复核与续考，全程单写者并保留片段绑定。"""
    import core.workflows.exam.scorebook as scorebook_mod

    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only", default_deduction=10.0)
    orig_xlsx = scorebook_mod.write_scorebook_xlsx
    lock_excel = [False]

    def _flaky_xlsx(path: Path, rows: Any) -> None:
        if lock_excel[0]:
            raise PermissionError("xlsx busy")
        orig_xlsx(path, rows)

    monkeypatch.setattr(scorebook_mod, "write_scorebook_xlsx", _flaky_xlsx)
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view
        ep.replace_roster([ExamCandidate(1, "C1", "先完甲"), ExamCandidate(2, "C2", "待考乙")])
        ws_ctrl.on_start(override_config=cfg)
        book_c, dir_c, id_c = ep.scorebook, ep.run_dir, ep.session.run_id
        assert book_c is not None and dir_c is not None
        seg_ref_c = make_exam_segment_ref(env.record_dir, "20261218_120001")
        row_c1 = drive_record_to_processing(ep, seg_ref=seg_ref_c)
        step_c, expected_c = submit_gated_exam_job(
            env,
            run_id=id_c,
            row=row_c1,
            seg_ref=seg_ref_c,
            cfg=cfg,
            violation=True,
        )
        ep.event("abort_exam")
        assert ep.session.phase == "aborted"

        # 录后任务先完成并回填到当前台账
        step_c.release.set()
        assert env.recording.service.finalizer.wait_idle(5.0)
        env.pump()
        assert (
            row_c1.status == "completed"
            and row_c1.combined_percent == expected_c["combined_percent"]
        )

        # 若脏台账在释放旧写者时遇 Excel 锁，应中止重开且保留原在屏台账、零新建写者
        lock_excel[0] = True
        book_c.update_row(row_c1, combined_percent=expected_c["combined_percent"])
        created_before = env.tracker.created_count
        env.alerts.clear()
        ws_ctrl.open_history_for_review(dir_c)
        assert env.tracker.created_count == created_before
        assert ep.scorebook is book_c
        assert any("xlsx busy" in msg or "占用" in msg for _, _, msg in env.alerts)

        # 解锁后重开同场复核：先关旧写者再开新写者，全程单写者
        lock_excel[0] = False
        env.alerts.clear()
        ws_ctrl.open_history_for_review(dir_c)
        assert env.alerts == []
        assert ep.scorebook is not None and ep.scorebook is not book_c
        assert ep.session.rows[0].status == "completed"
        assert ep.session.rows[0].segment_id == seg_ref_c.segment_id
        assert ep.session.rows[1].status == "pending"
        assert env.tracker.max_concurrent_for(dir_c) == 1

        # 紧接着同场续考：干净旧写者先关闭再单写者加载并叫到第二位考生
        reopened_book = ep.scorebook
        env.tracker.reset_flush_count(reopened_book)
        ws_ctrl.resume_history_session(dir_c)
        assert env.alerts == []
        assert env.tracker.flush_count(reopened_book) == 0
        assert ep.session.phase == "calling"
        assert ep.session.current is not None and ep.session.current.candidate.student_id == "C2"
        assert env.tracker.max_concurrent_for(dir_c) == 1

        snap_c, xlsx_c = read_disk_state(dir_c)
        assert snap_c["rows"][0]["status"] == "completed"
        assert snap_c["rows"][0]["segment_id"] == seg_ref_c.segment_id
        assert snap_c["rows"][0]["combined_percent"] == expected_c["combined_percent"]
        assert xlsx_c[0]["状态"] == "completed"
        assert xlsx_c[0]["综合分"] == expected_c["combined_percent"]
        assert xlsx_c[0]["片段ID"] == seg_ref_c.segment_id


def test_scenario_4_cold_start_recovers_interrupted_rows_and_backfills_result_json(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """场景 4（冷启动）：空登记表读盘，有 result.json 的回填 completed，无结果的中断行重置 pending。"""
    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only", default_deduction=10.0)
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        cold_dir = env.record_dir / "exam_cold_20261218"
        cold_dir.mkdir(parents=True)
        seg_done = cold_dir / "seg_cold_done"
        seg_done.mkdir()
        done_res = result_payload(cfg, seg_done, violation=False)
        (seg_done / "result.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "completed",
                    "front_video_path": done_res["front_video_path"],
                    "side_video_path": done_res["side_video_path"],
                    "result": done_res,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        cands = [
            ExamCandidate(1, "K1", "已出分"),
            ExamCandidate(2, "K2", "中断评分"),
            ExamCandidate(3, "K3", "中断录制"),
        ]
        seed = ExamScorebook(
            path=cold_dir / "成绩汇总.xlsx",
            run_dir=cold_dir,
            exam_config=cfg,
            roster=cands,
            run_id="cold_20261218",
            session_phase="finishing",
        )
        seed.restore_rows(
            [
                ExamResultRow(
                    candidate=cands[0],
                    status="processing",
                    segment_id="seg_cold_done",
                    segment_dir=str(seg_done),
                ),
                ExamResultRow(
                    candidate=cands[1],
                    status="processing",
                    segment_id="seg_stale_proc",
                    segment_dir=str(cold_dir / "seg_stale_proc"),
                ),
                ExamResultRow(
                    candidate=cands[2],
                    status="recording",
                    segment_id="seg_stale_rec",
                    segment_dir=str(cold_dir / "seg_stale_rec"),
                ),
            ],
            roster=cands,
            exam_config=cfg,
            run_id="cold_20261218",
            session_phase="finishing",
        )
        save_exam_session(
            cold_dir, seed, phase="finishing", exam_config=cfg, run_id="cold_20261218"
        )
        seed.flush()
        seed.close()

        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view
        ws_ctrl.open_history_for_review(cold_dir)
        assert env.alerts == []
        assert ep.session.phase == "ready"
        assert ep.session.rows[0].status == "completed"
        assert ep.session.rows[0].segment_id == "seg_cold_done"
        assert ep.session.rows[0].combined_percent == done_res["combined_percent"]
        assert ep.session.rows[1].status == "pending" and ep.session.rows[1].segment_id is None
        assert ep.session.rows[2].status == "pending" and ep.session.rows[2].segment_id is None
        assert env.tracker.max_concurrent_for(cold_dir) == 1

        ws_ctrl.resume_history_session(cold_dir)
        assert ep.session.phase == "calling"
        assert ep.session.current is not None and ep.session.current.candidate.student_id == "K2"
        ep.scorebook.flush()
        snap, xlsx_rows = read_disk_state(cold_dir)
        assert snap["rows"][0]["status"] == "completed"
        assert snap["rows"][0]["segment_id"] == "seg_cold_done"
        assert snap["rows"][1]["status"] == "pending" and snap["rows"][1]["segment_id"] is None
        assert snap["rows"][2]["status"] == "pending" and snap["rows"][2]["segment_id"] is None
        assert xlsx_rows[0]["状态"] == "completed"
        assert xlsx_rows[0]["综合分"] == done_res["combined_percent"]
        assert xlsx_rows[0]["片段ID"] == "seg_cold_done"
        assert env.tracker.max_concurrent_for(cold_dir) == 1


def test_scenario_5_window_close_drains_inflight_cancel_and_commit_protected(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """场景 5（关窗）：驱动真实 ``ShutdownCoordinator``，验证单次移交落盘、关窗回填与零写者泄漏。"""
    from apps.tk.shutdown import ShutdownCoordinator, ShutdownSteps, close_extra_budget_s

    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only", default_deduction=10.0)

    def _run_close_case(case_dir_name: str, stamp: str, *, commit_before_wait: bool) -> None:
        with reopen_stack(monkeypatch, headless_tk, tmp_path / case_dir_name) as env:
            env.host.open()
            ep = env.host.exam_panel
            ws_ctrl = ep.view
            ep.replace_roster([ExamCandidate(1, "W1", "关窗生")])
            ws_ctrl.on_start(override_config=cfg)
            book, run_dir, run_id = ep.scorebook, ep.run_dir, ep.session.run_id
            assert book is not None and run_dir is not None
            seg_ref = make_exam_segment_ref(env.record_dir, stamp)
            row = drive_record_to_processing(ep, seg_ref=seg_ref)
            step, expected = submit_gated_exam_job(
                env,
                run_id=run_id,
                row=row,
                seg_ref=seg_ref,
                cfg=cfg,
                commit_before_wait=commit_before_wait,
            )
            env.pump()
            env.tracker.reset_flush_count(book)

            after_callbacks: list[Any] = []
            destroyed = [False]
            fake_root = SimpleNamespace(
                after=lambda _ms, cb: after_callbacks.append(cb),
                destroy=lambda: destroyed.__setitem__(0, True),
            )
            observed_budget: list[float] = []
            handoff_flushes: list[int] = []

            def _prepare() -> None:
                env.host.prepare_for_app_close()
                handoff_flushes.append(env.tracker.flush_count(book))

            def _stop_session() -> None:
                env.flags.closing = True
                env.flags.recording_ready = False

            def _extra_budget() -> float:
                b = close_extra_budget_s(
                    env.recording.service.finalizer.close_budget_s(), env.scorebooks
                )
                observed_budget.append(b)
                return b

            def _release() -> None:
                env.recording.service.cancel_all()

            def _flush() -> None:
                env.dispatcher.pump()
                env.scorebooks.close_all()

            coord = ShutdownCoordinator(
                fake_root,
                env.dispatcher,
                ShutdownSteps(
                    prepare_workflows=_prepare,
                    stop_session=_stop_session,
                    extra_budget_s=_extra_budget,
                    release=_release,
                    wait_session_idle=lambda _t: True,
                    finalizer_idle=lambda: env.recording.service.finalizer.idle,
                    flush=_flush,
                ),
            )
            coord.request()
            assert handoff_flushes == [1]
            assert observed_budget == [12.0]
            assert env.scorebooks.has_detached is True

            assert coord.join_release(5.0)
            if commit_before_wait:
                # 取消广播已在 commit_point 之后执行完毕：受提交保护任务绝不能被提前取消
                assert not env.recording.service.finalizer.idle
                step.release.set()
            assert env.recording.service.finalizer.wait_idle(5.0)
            deadline = time.monotonic() + 5.0
            while not destroyed[0] and time.monotonic() < deadline:
                if after_callbacks:
                    after_callbacks.pop(0)()
                else:
                    coord.poll()
            assert destroyed[0] is True
            assert env.tracker.live_count == 0
            assert env.scorebooks.has_detached is False

            snap, xlsx_rows = read_disk_state(run_dir)
            assert snap["rows"][0]["segment_id"] == seg_ref.segment_id
            assert snap["rows"][0]["segment_dir"]
            if commit_before_wait:
                assert snap["rows"][0]["status"] == "completed"
                assert snap["rows"][0]["combined_percent"] == expected["combined_percent"]
                assert xlsx_rows[0]["状态"] == "completed"
                assert xlsx_rows[0]["综合分"] == expected["combined_percent"]
                assert xlsx_rows[0]["片段ID"] == seg_ref.segment_id
            else:
                assert snap["rows"][0]["status"] == "cancelled"
                assert snap["rows"][0]["error_code"] == "app_closing"
                assert xlsx_rows[0]["状态"] == "cancelled"
                assert xlsx_rows[0]["片段ID"] == seg_ref.segment_id
            assert env.tracker.max_concurrent_for(run_dir) == 1

    _run_close_case("close_cancel", "20261218_130001", commit_before_wait=False)
    _run_close_case("close_commit", "20261218_130002", commit_before_wait=True)
