# -*- coding: utf-8 -*-
"""历史挂载守卫（``exam_history_mount``）Tk 边界回归：别名/异号空闲释放、脏表落盘失败保留与预释放后异常清理。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from core.evaluation import ExamScoringConfig
from core.workflows import (
    EXAM_SESSION_FILENAME,
    ExamCandidate,
    ExamScorebook,
    ScorebookOwnership,
    ScorebookOwnershipError,
    load_exam_session,
    save_exam_session,
)
from tests.exam_reopen_harness import (
    drive_record_to_processing,
    make_exam_segment_ref,
    read_disk_state,
    reopen_stack,
    scoring_payload,
)


def _seed_completed_session(
    run_dir: Path,
    cfg: ExamScoringConfig,
    *,
    run_id: str,
    student_id: str = "S1",
    student_name: str = "测试甲",
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    cand = ExamCandidate(1, student_id, student_name)
    book = ExamScorebook(
        path=run_dir / "成绩汇总.xlsx",
        run_dir=run_dir,
        exam_config=cfg,
        roster=[cand],
        run_id=run_id,
        session_phase="completed",
    )
    try:
        book.load_candidates([cand])
        scoring = scoring_payload(cfg, violation=True)
        book.update_row(
            book.rows[0],
            status="completed",
            scoring_mode=cfg.scoring_mode,
            combined_percent=scoring["combined_percent"],
            combined_score=scoring["combined_score"],
            violation_count=scoring["violation_count"],
            total_deduction_points=scoring["total_deduction_points"],
            is_scoring_row=True,
            exam_scoring=scoring,
        )
        save_exam_session(run_dir, book, phase="completed", exam_config=cfg, run_id=run_id)
        book.flush()
    finally:
        book.close(flush=False)
    return run_dir


def test_p1_1_idle_reopen_via_symlink_relative_and_mismatched_or_empty_run_id(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """[P1-1 Tk] 符号链接、相对路径及磁盘 run_id 变更/置空时，均经 L5 release_idle_owner 单写者释放旧台账。"""
    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only", default_deduction=10.0)
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        run_dir = _seed_completed_session(
            env.record_dir / "exam_alias_20261218", cfg, run_id="orig_alias_id"
        )
        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view

        assert ws_ctrl.open_history_for_review(run_dir) is True
        first_book = ep.scorebook
        assert first_book is not None
        assert env.tracker.live_count == 1

        # 1) 符号链接与含 `..` 的相对路径别名重开：必须先释放同目录旧空闲写者，全程最大并发写者 = 1
        alias_dir = tmp_path / "symlink_to_exam"
        symlink_ok = True
        try:
            os.symlink(run_dir, alias_dir, target_is_directory=True)
        except OSError:
            symlink_ok = False
        if symlink_ok:
            assert ws_ctrl.open_history_for_review(alias_dir) is True
            second_book = ep.scorebook
            assert second_book is not None and second_book is not first_book
            assert len(ep.session.rows) == 1 and ep.session.rows[0].candidate.student_id == "S1"
            assert env.tracker.live_count == 1
            assert env.tracker.max_concurrent_for(run_dir) == 1

            rel_alias = alias_dir.parent / "recordings" / ".." / alias_dir.name
            assert ws_ctrl.open_history_for_review(rel_alias) is True
            third_book = ep.scorebook
            assert third_book is not None and third_book is not second_book
            assert len(ep.session.rows) == 1 and ep.session.rows[0].candidate.student_id == "S1"
            assert env.tracker.live_count == 1
            assert env.tracker.max_concurrent_for(run_dir) == 1
        else:
            third_book = first_book

        assert ws_ctrl.open_history_for_review(run_dir / ".." / run_dir.name) is True
        rel_book = ep.scorebook
        assert rel_book is not None and rel_book is not third_book
        assert len(ep.session.rows) == 1 and ep.session.rows[0].candidate.student_id == "S1"
        assert env.tracker.live_count == 1
        assert env.tracker.max_concurrent_for(run_dir) == 1

        # 2) 磁盘快照 run_id 改写为不同值后重开同目录：按目录键释放旧写者，零写者泄漏
        snap_path = run_dir / EXAM_SESSION_FILENAME
        snap_data = json.loads(snap_path.read_text(encoding="utf-8-sig"))
        snap_data["run_id"] = "renamed_run_id"
        snap_path.write_text(json.dumps(snap_data, ensure_ascii=False), encoding="utf-8")

        assert ws_ctrl.open_history_for_review(run_dir) is True
        fourth_book = ep.scorebook
        assert fourth_book is not None and fourth_book is not rel_book
        assert ep.session.run_id == "renamed_run_id"
        assert env.tracker.live_count == 1
        assert env.tracker.max_concurrent_for(run_dir) == 1

        # 3) 磁盘快照 run_id 置为空白后重开同目录（回落目录名）：仍单写者释放并挂载
        snap_data["run_id"] = "   "
        snap_path.write_text(json.dumps(snap_data, ensure_ascii=False), encoding="utf-8")
        assert ws_ctrl.open_history_for_review(run_dir) is True
        fifth_book = ep.scorebook
        assert fifth_book is not None and fifth_book is not fourth_book
        assert env.tracker.live_count == 1
        assert env.tracker.max_concurrent_for(run_dir) == 1


def test_p1_1_dirty_idle_release_failure_keeps_mounted_owner_out_of_detached(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """[P1-1 Tk] 脏空闲台账释放落盘遇锁时保留在屏挂载且绝不悬空在 _detached，解锁后可重试成功。"""
    import core.workflows.exam.scorebook as scorebook_mod

    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only", default_deduction=10.0)
    orig_xlsx = scorebook_mod.write_scorebook_xlsx
    lock_excel = [False]

    def _flaky_xlsx(path: Path, rows: Any) -> None:
        if lock_excel[0]:
            raise PermissionError("xlsx locked during idle release")
        orig_xlsx(path, rows)

    monkeypatch.setattr(scorebook_mod, "write_scorebook_xlsx", _flaky_xlsx)
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        run_dir = _seed_completed_session(
            env.record_dir / "exam_dirty_idle", cfg, run_id="dirty_idle_id"
        )
        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view

        assert ws_ctrl.open_history_for_review(run_dir) is True
        mounted_book = ep.scorebook
        assert mounted_book is not None

        # 制造脏表 + 占锁 -> 预释放失败应保持挂载态、零 detached 悬空、零新建写者
        lock_excel[0] = True
        mounted_book.update_row(mounted_book.rows[0], combined_percent=88)
        created_before = env.tracker.created_count
        env.alerts.clear()

        assert ws_ctrl.open_history_for_review(run_dir) is False
        assert env.tracker.created_count == created_before
        assert ep.scorebook is mounted_book
        assert env.scorebooks.has_detached is False
        assert env.scorebooks.has_run_id("dirty_idle_id") is True
        own = env.scorebooks.inspect_owner("dirty_idle_id", run_dir)
        assert own.status == "same_session_idle" and own.owner_run_id == "dirty_idle_id"
        assert env.tracker.live_count == 1
        assert any("xlsx locked" in msg or "落盘" in msg for _, _, msg in env.alerts)

        # 解锁后重试：先将 88 分落盘并释放旧写者，再单写者挂载新台账
        lock_excel[0] = False
        env.alerts.clear()
        assert ws_ctrl.open_history_for_review(run_dir) is True
        assert env.alerts == []
        assert ep.scorebook is not None and ep.scorebook is not mounted_book
        assert env.scorebooks.has_detached is False
        assert env.tracker.live_count == 1
        assert env.tracker.max_concurrent_for(run_dir) == 1
        snap, xlsx_rows = read_disk_state(run_dir)
        assert snap["rows"][0]["combined_percent"] == 88
        assert xlsx_rows[0]["综合分"] == 88


def test_p2_2_post_prerelease_load_failure_resets_detail_rows_and_global_draft(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """[P2-2] 预释放空闲旧台账后若 load_exam_session 抛错，必须关闭详情页、清空陈旧行并恢复全局草稿。"""
    from apps.tk.controllers.exam_setup import ExamSetupController

    global_cfg = ExamScoringConfig(
        actions=("front_straight",), scoring_mode="rules_only", default_deduction=5.0
    )
    hist_cfg = ExamScoringConfig(
        actions=("stance",), scoring_mode="rules_only", default_deduction=12.0
    )
    ExamSetupController().save_config(global_cfg)

    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        run_dir = _seed_completed_session(
            env.record_dir / "exam_fail_after_release", cfg=hist_cfg, run_id="fail_after_release"
        )
        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view

        assert ws_ctrl.open_history_for_review(run_dir) is True
        assert env.ws_panel.setup.selected_actions() == ("stance",)
        ws_ctrl.review.open_detail(0)
        assert ws_ctrl.review.detail_open is True
        assert len(ep.session.rows) == 1

        # 预释放完成后磁盘读取失败 -> 不得把旧行、旧详情页和旧历史配置留在已解锁的工作台
        monkeypatch.setattr(
            "apps.tk.controllers.exam_history_mount.load_exam_session",
            lambda _path: (_ for _ in ()).throw(OSError("disk disappeared")),
        )
        with pytest.raises(OSError, match="disk disappeared"):
            ws_ctrl.open_history_for_review(run_dir)

        assert ep.scorebook is None
        assert ep.run_dir is None
        assert ws_ctrl.review.detail_open is False
        assert ep.session.rows == []
        assert ep.session.run_id == ""
        assert env.ws_panel.setup.selected_actions() == ("front_straight",)
        assert env.tracker.live_count == 0


def test_p2_2_commit_loaded_scorebook_closes_temp_book_on_non_ownership_exception(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """[P2-2] commit_loaded_scorebook 遭遇非所有权异常时必须无刷盘关闭临时台账并按需恢复旧在途台账。"""
    cfg = ExamScoringConfig(actions=("stance",), scoring_mode="rules_only", default_deduction=10.0)
    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        dir_a = _seed_completed_session(env.record_dir / "exam_a", cfg, run_id="run_a")
        dir_b = _seed_completed_session(env.record_dir / "exam_b", cfg, run_id="run_b")

        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view

        # 场景 A：旧台账空闲，挂载 B 时 mount_loaded_scorebook 抛非所有权异常
        assert ws_ctrl.open_history_for_review(dir_a) is True
        loaded_b1 = load_exam_session(dir_b)
        env.tracker.reset_flush_count(loaded_b1.scorebook)
        with monkeypatch.context() as mp:
            mp.setattr(
                "apps.tk.controllers.exam_snapshot.mount_loaded_scorebook",
                lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("unexpected mount failure")),
            )
            with pytest.raises(RuntimeError, match="unexpected mount failure"):
                ep.load_loaded_session(loaded_b1)
        assert env.tracker.flush_count(loaded_b1.scorebook) == 0
        assert env.tracker.live_count == 0
        assert ep.scorebook is None
        assert ep.session.rows == []
        assert ep.session.run_id == ""

    # 场景 B：旧台账有在途 processing 行，移交后挂载 B 抛非所有权异常 -> 关闭临时 B 并恢复旧台账为挂载态
    with reopen_stack(monkeypatch, headless_tk, tmp_path / "inflight_prev") as env:
        dir_b = _seed_completed_session(env.record_dir / "exam_b2", cfg, run_id="run_b2")

        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view
        ep.replace_roster([ExamCandidate(1, "P1", "在途生")])
        ws_ctrl.on_start(override_config=cfg)
        prev_book = ep.scorebook
        assert prev_book is not None
        seg_ref = make_exam_segment_ref(env.record_dir, "20261218_140001")
        row = drive_record_to_processing(ep, seg_ref=seg_ref)
        assert row.status == "processing"

        loaded_b2 = load_exam_session(dir_b)
        env.tracker.reset_flush_count(loaded_b2.scorebook)
        with monkeypatch.context() as mp:
            mp.setattr(
                "apps.tk.controllers.exam_snapshot.mount_loaded_scorebook",
                lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("unexpected mount failure 2")),
            )
            with pytest.raises(RuntimeError, match="unexpected mount failure 2"):
                ep.load_loaded_session(loaded_b2)
        assert env.tracker.flush_count(loaded_b2.scorebook) == 0
        assert ep.scorebook is prev_book
        assert env.scorebooks.has_detached is False
        assert env.tracker.live_count == 1


def test_p2_1_cross_session_idle_handoff_mount_failure_resets_session_detail_and_dialogs(
    monkeypatch: pytest.MonkeyPatch, headless_tk: Any, tmp_path: Path
) -> None:
    """[P2-1] 跨场 A(空闲)->B 移交关闭 A 后挂载 B 失败（异常与冲突返回 False），均复位陈旧行、详情页、弹窗与草稿。"""
    from apps.tk.controllers.exam_setup import ExamSetupController

    global_cfg = ExamScoringConfig(
        actions=("front_straight",), scoring_mode="rules_only", default_deduction=5.0
    )
    hist_cfg = ExamScoringConfig(
        actions=("stance",), scoring_mode="rules_only", default_deduction=12.0
    )
    ExamSetupController().save_config(global_cfg)

    with reopen_stack(monkeypatch, headless_tk, tmp_path) as env:
        dir_a = _seed_completed_session(env.record_dir / "exam_cross_a", hist_cfg, run_id="cross_a")
        dir_b = _seed_completed_session(env.record_dir / "exam_cross_b", hist_cfg, run_id="cross_b")

        env.host.open()
        ep = env.host.exam_panel
        ws_ctrl = ep.view

        # 路径 1：跨场移交关闭 A 后，mount_loaded_scorebook 抛非所有权异常
        assert ws_ctrl.open_history_for_review(dir_a) is True
        assert env.ws_panel.setup.selected_actions() == ("stance",)
        ws_ctrl.review.open_detail(0)
        ws_ctrl.on_open_history()
        hdlg1 = env.ws_panel.history_dialog
        assert ws_ctrl.review.detail_open is True
        assert hdlg1 is not None and hdlg1.is_open() is True

        with monkeypatch.context() as mp:
            mp.setattr(
                "apps.tk.controllers.exam_snapshot.mount_loaded_scorebook",
                lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("cross mount boom")),
            )
            with pytest.raises(RuntimeError, match="cross mount boom"):
                ws_ctrl.open_history_for_review(dir_b)

        assert ep.scorebook is None
        assert ep.run_dir is None
        assert ep.exam_config is None
        assert ep.session.rows == []
        assert ep.session.run_id == ""
        assert ws_ctrl.review.detail_open is False
        assert hdlg1.is_open() is False
        assert env.ws_panel.setup.selected_actions() == ("front_straight",)
        assert env.tracker.live_count == 0

        # 路径 2：跨场移交关闭 A 后，mount_loaded_scorebook 触发并发所有权冲突（返回 False）
        assert ws_ctrl.open_history_for_review(dir_a) is True
        ws_ctrl.review.open_detail(0)
        ws_ctrl.on_open_history()
        hdlg2 = env.ws_panel.history_dialog
        assert ws_ctrl.review.detail_open is True
        assert hdlg2 is not None and hdlg2.is_open() is True

        conflict_err = ScorebookOwnershipError(
            ScorebookOwnership(
                status="run_id_conflict",
                run_id="cross_b",
                target_dir=dir_b,
                owner_run_id="cross_b",
                owner_dir=tmp_path / "raced_other",
            )
        )
        with monkeypatch.context() as mp:
            mp.setattr(
                "apps.tk.controllers.exam_snapshot.mount_loaded_scorebook",
                lambda *_a, **_k: (_ for _ in ()).throw(conflict_err),
            )
            assert ws_ctrl.open_history_for_review(dir_b) is False

        assert ep.scorebook is None
        assert ep.run_dir is None
        assert ep.session.rows == []
        assert ep.session.run_id == ""
        assert ws_ctrl.review.detail_open is False
        assert hdlg2.is_open() is False
        assert env.ws_panel.setup.selected_actions() == ("front_straight",)
        assert env.tracker.live_count == 0
