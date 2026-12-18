# -*- coding: utf-8 -*-
"""考试场次持久化、考官复核重算、历史扫描与二次续考生命周期测试。"""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from core.evaluation import (
    ActionTemplateBinding,
    ExamScoringConfig,
    score_exam,
)
from core.pose import Pose33RawSeries
from core.recording import SegmentUpdate
from core.workflows import (
    EXAM_SESSION_FILENAME,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    ExamSession,
    ExamSessionConfig,
    ScorebookOwnershipError,
    ScorebookRegistry,
    load_exam_session,
    save_exam_session,
    write_scorebook_xlsx,
)
from tests.eval_diff import synth_practice as sp


def _write_tpl(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"pose_variant": "heavy", "feature_layout": "pose33_v3"}
    np.savez_compressed(
        path,
        features=np.zeros((5, 22, 2), np.float32),
        meta=np.array(meta, dtype=object),
    )
    return path


def _synth_series(action: str, stance: str, view: str, seed: int = 7) -> Pose33RawSeries:
    lm, detected = sp.landmarks(action, stance, view, seed)
    lm = lm.astype(np.float32)
    lm[~detected, :, 3] = 0.0
    return Pose33RawSeries(
        landmarks=lm,
        meta={
            "video": f"{action}_{stance}_{view}.mp4",
            "fps": sp.FPS,
            "frame_count": len(lm),
            "width": sp.W,
            "height": sp.H,
            "start_frame": 0,
            "valid_conf_thr": 0.5,
        },
    )


def _real_exam_scoring(
    tmp_path: Path, *, mode: str = "hybrid", seed: int = 7
) -> tuple[ExamScoringConfig, dict]:
    front_s = _synth_series("front_straight", "left", "front", seed=seed)
    side_s = _synth_series("front_straight", "left", "side", seed=seed)
    templates: dict[str, ActionTemplateBinding] = {}
    if mode != "rules_only":
        templates["front_straight"] = ActionTemplateBinding(
            "front_straight",
            front_template=str(_write_tpl(tmp_path / "tpl_front.npz")),
            side_template=str(_write_tpl(tmp_path / "tpl_side.npz")),
        )
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        stance="left",
        scoring_mode=mode,  # type: ignore[arg-type]
        similarity_weight=0.4,
        rule_weight=0.6,
        default_deduction=5.0,
        templates=templates,
    )
    res = score_exam(
        Path("front.mp4"),
        Path("side.mp4"),
        cfg,
        compare=lambda tpls, *_a, **_k: [
            SimpleNamespace(score=0.85, start_frame=10, end_frame=25) for _ in tpls
        ],
        raw_series=lambda video, **_k: front_s if "front" in Path(video).name else side_s,
        stop_evt=Event(),
    )
    assert res.exam_scoring is not None
    return cfg, res.exam_scoring


def test_session_persistence_review_recalc_and_two_stage_resume_lifecycle(tmp_path: Path) -> None:
    """完整生命周期：创建 → 回填更新 → 复核改判重算 → 关闭重开 → 一次续考中途停 → 二次续考收尾。"""
    cfg, scoring_payload = _real_exam_scoring(tmp_path, mode="hybrid")
    run_dir = tmp_path / "exam_20261201_090000"
    run_dir.mkdir(parents=True)
    roster = [
        ExamCandidate(1, "S001", "张三", "一班"),
        ExamCandidate(2, "S002", "李四", "一班"),
        ExamCandidate(3, "S003", "王五", "一班"),
    ]

    # 1. 创建台账并纯内存挂载到登记表（不隐式写盘），随后显式保存首次写入 exam_session.json
    book = ExamScorebook(
        path=run_dir / "成绩汇总.xlsx",
        run_dir=run_dir,
        exam_config=cfg,
        roster=roster,
        run_id="20261201_090000",
        throttle_s=0.0,
    )
    book.load_candidates(roster)
    registry = ScorebookRegistry()
    registry.register("20261201_090000", book)
    session_file = run_dir / EXAM_SESSION_FILENAME
    assert not session_file.exists()
    book.save_session()
    assert session_file.is_file()
    saved_json = json.loads(session_file.read_text(encoding="utf-8"))
    assert saved_json["schemaVersion"] == 1
    assert saved_json["run_id"] == "20261201_090000"
    assert [c["student_id"] for c in saved_json["pending_queue"]] == ["S001", "S002", "S003"]

    # 2. 考生 1 完成录入并经 ScorebookRegistry.apply 写回台账与快照
    seg1_dir = run_dir / "seg_001"
    seg1_dir.mkdir()
    front_v = seg1_dir / "front_exam.mp4"
    side_v = seg1_dir / "side_exam.mp4"
    front_v.write_bytes(b"f")
    side_v.write_bytes(b"s")
    book.bind_segment(book.rows[0], segment_id="seg_001", segment_dir=str(seg1_dir))
    update1 = SegmentUpdate(
        segment_id="seg_001",
        status="completed",
        message="完成",
        front_score=0.85,
        side_score=0.85,
        combined_percent=scoring_payload["combined_percent"],
        action_scores=({"action": "front_straight", "name": "前手直拳", "score": 0.85},),
        front_video=front_v,
        side_video=side_v,
        exam_run_id="20261201_090000",
        exam_scoring=scoring_payload,
        front_video_path=str(front_v),
        side_video_path=str(side_v),
    )
    assert registry.apply(update1) is not None
    assert book.rows[0].status == "completed"
    assert book.rows[0].front_video_path == str(front_v)
    assert [c.student_id for c in book.pending_candidates()] == ["S002", "S003"]

    # 3. 考官复核改判：把第一条检查项改判为 pass，然后恢复机判，再改判为 violation 并写备注
    first_check = scoring_payload["actions"][0]["checks"][0]
    cid = first_check["check_id"]
    orig_pct = book.rows[0].combined_percent
    book.apply_review_override(0, "front_straight", cid, "violation", note="确认违规")
    assert book.rows[0].reviews["front_straight"][cid]["verdict"] == "violation"
    assert book.rows[0].violation_count >= 1
    book.apply_review_override(0, "front_straight", cid, None)
    assert "front_straight" not in book.rows[0].reviews
    assert book.rows[0].combined_percent == orig_pct
    book.apply_review_override(0, "front_straight", cid, "violation", note="复核扣5分")
    expected_rule_score = max(0.0, 100.0 - book.rows[0].total_deduction_points) / 100.0
    assert book.rows[0].rule_score == pytest.approx(expected_rule_score)
    expected_combined = 0.4 * 0.85 + 0.6 * expected_rule_score
    assert book.rows[0].combined_score == pytest.approx(expected_combined)
    assert book.rows[0].combined_percent == int(round(expected_combined * 100.0))
    assert (run_dir / "成绩汇总.xlsx").is_file()

    # 4. 关闭并从磁盘重新打开，验证一切字段及模板绑定无损恢复
    save_exam_session(run_dir, book, phase="aborted")
    registry.close_all()

    loaded = load_exam_session(run_dir)
    assert loaded.run_id == "20261201_090000"
    assert loaded.can_resume is True
    assert [c.student_id for c in loaded.pending_queue] == ["S002", "S003"]
    assert loaded.exam_config is not None
    assert loaded.exam_config.actions == ("front_straight",)
    assert loaded.exam_config.templates["front_straight"].front_template is not None
    assert loaded.scorebook.rows[0].reviews["front_straight"][cid]["note"] == "复核扣5分"
    assert loaded.scorebook.rows[0].combined_percent == int(round(expected_combined * 100.0))

    # 5. 第一次重入续考：从 S002 开考，完成 S002 后中止（S003 仍 pending）
    session1 = ExamSession.resume(
        loaded,
        config=ExamSessionConfig(post_call_guard_s=0.0, inter_student_gap_s=0.0),
    )
    assert session1.phase == "ready"
    assert session1.pointer == 1
    assert session1.run_id == "20261201_090000"

    reg2 = ScorebookRegistry()
    reg2.mount(loaded.scorebook)
    cmds = session1.handle("start_exam", now=0.0)
    assert any("李四" in str(c.payload.get("text") or "") for c in cmds if c.kind == "ANNOUNCE")
    session1.handle("tick", now=0.0)
    session1.handle("enter_stable", now=1.0)
    session1.handle(
        "record_started", now=1.1, segment=SimpleNamespace(segment_id="seg_002", directory=None)
    )
    loaded.scorebook.bind_segment(loaded.scorebook.rows[1], segment_id="seg_002", segment_dir=None)
    session1.handle("empty_stable", now=5.0)
    session1.handle("record_stopped", now=5.1)
    reg2.apply(
        SegmentUpdate(
            segment_id="seg_002",
            status="completed",
            message="完成",
            combined_percent=91,
            exam_run_id="20261201_090000",
        )
    )
    # 轮到王五前中止
    session1.handle("tick", now=5.2)
    session1.handle("abort_exam", now=5.3)
    assert session1.phase == "aborted"
    save_exam_session(run_dir, loaded.scorebook, phase=session1.phase)
    reg2.close_all()

    # 6. 第二次重入续考：从 exam_session.json 文件路径加载并完成 S003
    loaded2 = load_exam_session(run_dir / EXAM_SESSION_FILENAME)
    assert loaded2.can_resume is True
    assert [c.student_id for c in loaded2.pending_queue] == ["S003"]
    session2 = ExamSession.resume(
        loaded2,
        config=ExamSessionConfig(post_call_guard_s=0.0, inter_student_gap_s=0.0),
    )
    assert session2.pointer == 2
    cmds2 = session2.handle("start_exam", now=0.0)
    assert any("王五" in str(c.payload.get("text") or "") for c in cmds2 if c.kind == "ANNOUNCE")
    session2.handle("tick", now=0.0)
    session2.handle("enter_stable", now=1.0)
    session2.handle("empty_stable", now=5.0)
    session2.handle("record_stopped", now=5.1)
    assert session2.phase == "completed"
    loaded2.scorebook.update_row(loaded2.scorebook.rows[2], status="completed", combined_percent=88)
    save_exam_session(run_dir, loaded2.scorebook, phase="completed")
    loaded2.scorebook.close()

    final_loaded = load_exam_session(run_dir)
    assert final_loaded.can_resume is False
    assert final_loaded.pending_queue == []
    assert [r.combined_percent for r in final_loaded.scorebook.rows] == [
        int(round(expected_combined * 100.0)),
        91,
        88,
    ]
    final_loaded.scorebook.close()


def test_apply_review_override_rejects_invalid_inputs() -> None:
    book = ExamScorebook(path=None)
    book.load_candidates([ExamCandidate(1, "S1", "甲")])
    with pytest.raises(IndexError):
        book.apply_review_override(3, "front_straight", "c1", "pass")
    with pytest.raises(ValueError, match="评分明细"):
        book.apply_review_override(0, "front_straight", "c1", "pass")
    book.update_row(
        book.rows[0],
        status="completed",
        combined_percent=90,
        exam_scoring={
            "scoring_mode": "rules_only",
            "actions": [
                {
                    "action": "front_straight",
                    "checks": [
                        {
                            "check_id": "c1",
                            "machine_status": "violation",
                            "effective_status": "violation",
                            "deduction_points": 5.0,
                        }
                    ],
                }
            ],
        },
    )
    with pytest.raises(ValueError, match="未找到动作"):
        book.apply_review_override(0, "unknown_act", "c1", "pass")
    with pytest.raises(ValueError, match="未找到检查项"):
        book.apply_review_override(0, "front_straight", "missing_chk", "pass")
    with pytest.raises(ValueError, match="不支持的复核改判结论"):
        book.apply_review_override(0, "front_straight", "c1", "invalid_verdict")


def _make_sample_exam_scoring(
    *,
    c1_status: str = "violation",
    c2_status: str = "unable",
    c1_points: float = 5.0,
    rule_deductions: dict[str, float] | None = None,
    extra: dict | None = None,
) -> dict:
    from core.evaluation.scoring.exam_deductions import recalculate_exam_scores

    c1_applied = c1_points if c1_status == "violation" else 0.0
    raw_action = {
        "action": "front_straight",
        "action_label": "正拳",
        "similarity_score": 0.9,
        "checks": [
            {
                "check_id": "c1",
                "name": "出拳",
                "standard": "出拳伸直",
                "description": "出拳伸直",
                "machine_status": c1_status,
                "effective_status": c1_status,
                "deduction_points": c1_points,
                "applied_deduction": c1_applied,
                "needs_review": c1_status == "unable",
                "skip_reason": "",
                "reason": "未伸直" if c1_status == "violation" else "",
                "review": None,
            },
            {
                "check_id": "c2",
                "name": "收拳",
                "standard": "收拳贴颌",
                "description": "收拳贴颌",
                "machine_status": c2_status,
                "effective_status": c2_status,
                "deduction_points": c1_points,
                "applied_deduction": 0.0,
                "needs_review": c2_status == "unable",
                "skip_reason": "missing_landmarks" if c2_status == "unable" else "",
                "reason": "",
                "review": None,
            },
        ],
    }
    scored = recalculate_exam_scores(
        [raw_action],
        scoring_mode="rules_only",
        default_deduction=c1_points,
        rule_deductions=rule_deductions,
    )
    if extra:
        scored.update(extra)
    return scored


def test_p0_5_corrupt_snapshot_mount_zero_writes_and_preserves_metadata(tmp_path) -> None:
    """挂载损坏快照绝不静默覆写磁盘或建空表；合法场次的 created_at 与 session_config 连续保存不丢。"""
    for idx, payload in enumerate(("{not valid json", json.dumps({"rows": 123}))):
        bad_dir = tmp_path / f"bad_snap_{idx}"
        bad_dir.mkdir(parents=True, exist_ok=True)
        snap = bad_dir / EXAM_SESSION_FILENAME
        snap.write_text(payload, encoding="utf-8")

        loaded = load_exam_session(bad_dir)
        assert loaded.scorebook.degraded_snapshot is True
        reg = ScorebookRegistry()
        reg.mount(loaded.scorebook)
        loaded.scorebook.flush()
        reg.detach(loaded.scorebook)
        reg.close_all()
        assert loaded.scorebook.save_session() is None
        save_exam_session(bad_dir, loaded.scorebook)

        assert snap.read_text(encoding="utf-8") == payload
        assert not (bad_dir / "成绩汇总.xlsx").exists()

    good_dir = tmp_path / "good_snap"
    c1 = ExamCandidate(order=1, student_id="S001", name="张一")
    book = ExamScorebook(
        path=good_dir / "成绩汇总.xlsx",
        run_dir=good_dir,
        run_id="20261201_160000",
        created_at="2026-12-01T10:00:00",
        session_config={"post_call_guard_s": 2.2, "empty_hold_s": 3.5},
    )
    book.load_candidates([c1])
    save_exam_session(good_dir, book, phase="paused")

    loaded1 = load_exam_session(good_dir)
    assert loaded1.created_at == "2026-12-01T10:00:00"
    assert loaded1.session_config["post_call_guard_s"] == 2.2
    assert loaded1.session_config["empty_hold_s"] == 3.5

    save_exam_session(good_dir, loaded1.scorebook, phase="running")
    loaded2 = load_exam_session(good_dir)
    assert loaded2.created_at == "2026-12-01T10:00:00"
    assert loaded2.session_config["post_call_guard_s"] == 2.2
    loaded2.scorebook.save_session(phase="completed")
    loaded3 = load_exam_session(good_dir)
    assert loaded3.created_at == "2026-12-01T10:00:00"
    assert loaded3.session_config["empty_hold_s"] == 3.5


def test_p0_7_review_override_transactional_rollback_and_write_error(tmp_path, monkeypatch) -> None:
    """复核改判在 Excel 锁死或 session 写失败时必须回滚内存并暴露 write_error。"""
    import core.workflows.exam.records as records_mod

    run_dir = tmp_path / "exam_p07"
    xlsx_path = run_dir / "成绩汇总.xlsx"
    c1 = ExamCandidate(order=1, student_id="S001", name="李一")
    scoring = _make_sample_exam_scoring(
        c1_status="violation", c2_status="unable", c1_points=5.0, rule_deductions={"c1": 5.0}
    )

    # 1. Excel PermissionError 时回滚内存且不覆写 exam_session.json
    fail_excel = True

    def gated_write(path, rows):
        if fail_excel:
            raise PermissionError("locked by excel")
        write_scorebook_xlsx(path, rows)

    book = ExamScorebook(
        path=xlsx_path,
        write_fn=gated_write,
        run_dir=run_dir,
        run_id="20261201_161000",
        created_at="2026-12-01T11:00:00",
        session_config={"empty_hold_s": 4.0},
    )
    row = ExamResultRow(
        candidate=c1,
        status="completed",
        segment_id="seg_1",
        scoring_mode="rules_only",
        combined_score=0.95,
        combined_percent=95,
        violation_count=1,
        unable_count=1,
        needs_review_count=1,
        total_deduction_points=5.0,
        exam_scoring=scoring,
    )
    book.restore_rows([row], run_id="20261201_161000")
    fail_excel = False
    snap_path = book.save_session(phase="completed")
    assert snap_path is not None
    book.strict_flush()
    initial_snap_text = (run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8")

    fail_excel = True
    with pytest.raises(PermissionError):
        book.apply_review_override(0, "front_straight", "c1", "pass", note="改判")
    assert book.write_error and book.write_error.startswith("scorebook_locked:")
    assert book.rows[0].combined_percent == 95
    assert book.rows[0].violation_count == 1
    assert book.rows[0].reviews == {}
    assert (run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8") == initial_snap_text

    # 2. Excel 成功但 session 写盘 OSError 时同样回滚并暴露 session_write_failed
    fail_excel = False
    monkeypatch.setattr(
        records_mod,
        "atomic_write_json",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(OSError, match="disk full"):
        book.apply_review_override(0, "front_straight", "c1", "pass", note="改判2")
    assert book.write_error and book.write_error.startswith("session_write_failed:")
    assert book.rows[0].combined_percent == 95
    assert book.rows[0].reviews == {}
    with pytest.raises(OSError, match="disk full"):
        book.strict_flush()

    # 3. 恢复后 strict_flush 成功清除 write_error 并保留元数据
    monkeypatch.undo()
    book.apply_review_override(0, "front_straight", "c1", "pass", note="成功")
    assert book.write_error is None
    assert book.rows[0].combined_percent == 100
    saved = json.loads((run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8"))
    assert saved["created_at"] == "2026-12-01T11:00:00"
    assert saved["session_config"]["empty_hold_s"] == 4.0


def test_registry_protects_detached_book_until_final_persist_and_unregisters(tmp_path) -> None:
    """在途 detached 台账受冲突保护不可被跨目录同号替换；末条更新落盘后自动注销关闭，空闲台账支持 unregister。"""
    c1 = ExamCandidate(order=1, student_id="S001", name="甲")
    c2 = ExamCandidate(order=2, student_id="S002", name="乙")
    b1_dir = tmp_path / "b1"
    b2_dir = tmp_path / "b2"
    b1 = ExamScorebook(path=b1_dir / "成绩汇总.xlsx")
    b1.restore_rows(
        [ExamResultRow(candidate=c1, status="processing", segment_id="s1")], run_id="r1"
    )

    closed_books: list[str] = []
    orig_b1_close = b1.close
    b1.close = lambda *, flush=True: (
        closed_books.append(f"b1:{flush}"),
        orig_b1_close(flush=flush),
    )  # type: ignore[method-assign]

    reg = ScorebookRegistry()
    reg.mount(b1, run_id="r1")
    assert reg.has_run_id("r1") is True
    assert reg.has_run_id("missing") is False
    assert reg.detach(b1) is True
    assert reg.has_detached is True
    assert reg.has_processing is True
    assert reg.has_run_id("r1") is True

    b2 = ExamScorebook(path=b2_dir / "成绩汇总.xlsx")
    b2.restore_rows([ExamResultRow(candidate=c2, status="completed", segment_id="s2")], run_id="r1")
    orig_b2_close = b2.close
    b2.close = lambda *, flush=True: (
        closed_books.append(f"b2:{flush}"),
        orig_b2_close(flush=flush),
    )  # type: ignore[method-assign]

    # b1 在途时同 run_id 跨目录注册必须拒绝并保留 b1 回填能力
    with pytest.raises(ScorebookOwnershipError) as exc_info:
        reg.register("r1", b2)
    assert exc_info.value.ownership.status == "run_id_conflict"
    assert closed_books == []
    assert reg.has_detached is True
    assert reg.has_processing is True

    # b1 末条结果回填并落盘成功后自动注销并关闭，之后 b2 可正常登记并经 unregister 关闭
    applied = reg.apply(
        SegmentUpdate(
            segment_id="s1", status="completed", message="ok", combined_percent=88, exam_run_id="r1"
        )
    )
    assert applied == (b1, b1.rows[0])
    assert b1.rows[0].status == "completed"
    assert closed_books == ["b1:False"]
    assert reg.has_run_id("r1") is False
    assert reg.has_detached is False
    assert reg.has_processing is False

    reg.register("r1", b2)
    assert reg.has_run_id("r1") is True
    removed = reg.unregister("r1")
    assert removed is b2
    assert reg.has_run_id("r1") is False
    assert "b2:True" in closed_books
    assert (
        reg.apply(
            SegmentUpdate(segment_id="s2", status="completed", message="ok", exam_run_id="r1")
        )
        is None
    )


def test_p1_20_empty_rule_deductions_snapshot_preserved_during_review(tmp_path) -> None:
    """历史 exam_scoring['rule_deductions'] == {} 不得当成 falsy 回退到当前配置的高扣分。"""
    c1 = ExamCandidate(order=1, student_id="S001", name="老规则")
    old_scoring = _make_sample_exam_scoring(
        c1_status="violation",
        c2_status="unable",
        c1_points=5.0,
        rule_deductions={},
    )
    assert old_scoring["rule_deductions"] == {}
    assert old_scoring["total_deduction_points"] == 5.0

    book = ExamScorebook(
        path=tmp_path / "p120" / "成绩汇总.xlsx",
        run_dir=tmp_path / "p120",
        exam_config={
            "scoring_mode": "rules_only",
            "default_deduction": 5.0,
            "rule_deductions": {"c1": 20.0},
        },
    )
    book.restore_rows(
        [
            ExamResultRow(
                candidate=c1,
                status="completed",
                scoring_mode="rules_only",
                combined_score=0.95,
                combined_percent=95,
                violation_count=1,
                unable_count=1,
                needs_review_count=1,
                total_deduction_points=5.0,
                exam_scoring=old_scoring,
            )
        ]
    )
    updated = book.apply_review_override(0, "front_straight", "c2", "pass")
    assert updated.total_deduction_points == 5.0
    assert updated.combined_percent == 95


def test_r2_p1_5_readonly_restore_close_flush_true_zero_disk_writes(tmp_path: Path) -> None:
    """只读恢复历史台账初始 is_dirty=False，close(flush=True) 零写盘；真实改写后才落盘。"""
    import os
    import time

    run_dir = tmp_path / "exam_20261201_080000"
    xlsx_path = run_dir / "成绩汇总.xlsx"
    snap_path = run_dir / EXAM_SESSION_FILENAME
    cands = [ExamCandidate(1, "S001", "甲"), ExamCandidate(2, "S002", "乙")]

    seed_book = ExamScorebook(
        path=xlsx_path,
        run_dir=run_dir,
        run_id="20261201_080000",
        created_at="2020-01-01T00:00:00+08:00",
    )
    seed_book.load_candidates(cands)
    seed_book.update_row(
        seed_book.rows[0], status="completed", combined_percent=88, combined_score=0.88
    )
    seed_book.flush()
    seed_book.close()

    snap_payload = json.loads(snap_path.read_text(encoding="utf-8"))
    snap_payload["updated_at"] = "2020-01-01T00:00:00+08:00"
    snap_path.write_text(json.dumps(snap_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    fixed_ts = 1_577_836_800.0
    os.utime(xlsx_path, (fixed_ts, fixed_ts))
    os.utime(snap_path, (fixed_ts, fixed_ts))
    xlsx_before = xlsx_path.read_bytes()
    snap_before = snap_path.read_bytes()
    xlsx_mtime_before = xlsx_path.stat().st_mtime_ns
    snap_mtime_before = snap_path.stat().st_mtime_ns

    # 1. load_exam_session -> 只读挂载 -> 经过一次唤醒窗口与 only_if_dirty flush -> close(flush=True) 均零改写
    loaded = load_exam_session(run_dir)
    assert loaded.scorebook.is_dirty is False
    loaded.scorebook.flush(only_if_dirty=True)
    time.sleep(0.05)
    loaded.scorebook.close(flush=True)
    loaded.scorebook.flush()  # 已关闭且未脏：亦不得写盘

    assert xlsx_path.read_bytes() == xlsx_before
    assert snap_path.read_bytes() == snap_before
    assert xlsx_path.stat().st_mtime_ns == xlsx_mtime_before
    assert snap_path.stat().st_mtime_ns == snap_mtime_before

    # 2. restore_rows 即使在曾脏台账上调用也必须清零脏标记，close(flush=True) 不写盘
    reused = ExamScorebook(path=xlsx_path, run_dir=run_dir, run_id="20261201_080000")
    reused.load_candidates(cands)
    assert reused.is_dirty is True
    reused.restore_rows(loaded.scorebook.rows, roster=cands, run_id="20261201_080000")
    assert reused.is_dirty is False
    reused.close(flush=True)
    assert xlsx_path.stat().st_mtime_ns == xlsx_mtime_before
    assert snap_path.stat().st_mtime_ns == snap_mtime_before

    # 3. 真实修改后 is_dirty=True，close(flush=True) 必须正常终刷落盘
    dirty_loaded = load_exam_session(run_dir)
    dirty_loaded.scorebook.update_row(
        dirty_loaded.scorebook.rows[1],
        status="completed",
        combined_percent=93,
        combined_score=0.93,
    )
    assert dirty_loaded.scorebook.is_dirty is True
    dirty_loaded.scorebook.close(flush=True)
    assert dirty_loaded.scorebook.is_dirty is False
    reloaded = load_exam_session(run_dir)
    assert reloaded.scorebook.rows[1].combined_percent == 93
    reloaded.scorebook.close()


def test_r2_p1_7_row_from_dict_and_session_json_reject_out_of_range_scores(tmp_path: Path) -> None:
    """row_from_dict 与 exam_session.json 加载必须拒收越界分数并置空记告警。"""
    from core.workflows.exam.records import row_from_dict

    warnings: list[str] = []
    bad_row = row_from_dict(
        {
            "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
            "status": "completed",
            "combined_score": 5.0,
            "combined_percent": 999,
            "front_score": 1.5,
            "side_score": -0.2,
            "similarity_score": 2.0,
            "rule_score": -1.0,
            "action_scores": {"": 0.9, "前手直拳": 0.85, "越界": 5.0, "负数": -0.1},
            "exam_scoring": {"combined_score": 5.0, "combined_percent": 999},
        },
        warnings=warnings,
    )
    assert bad_row.combined_score is None
    assert bad_row.combined_percent is None
    assert bad_row.front_score is None
    assert bad_row.side_score is None
    assert bad_row.similarity_score is None
    assert bad_row.rule_score is None
    assert bad_row.action_scores == {"前手直拳": 0.85}
    assert bad_row.exam_scoring is not None
    assert bad_row.exam_scoring["combined_score"] is None
    assert bad_row.exam_scoring["combined_percent"] is None
    assert len(warnings) >= 2 and len(bad_row.warnings) >= 2

    # exam_session.json 写入越界分数 (5.0 / 999 与 -0.5 / -50) 时，load_exam_session 同样拒收置空并告警
    run_dir = tmp_path / "exam_bad_bounds"
    run_dir.mkdir(parents=True)
    (run_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": "bad_bounds",
                "phase": "completed",
                "roster": [
                    {"order": 1, "student_id": "S1", "name": "甲"},
                    {"order": 2, "student_id": "S2", "name": "乙"},
                ],
                "rows": [
                    {
                        "candidate": {"order": 1, "student_id": "S1", "name": "甲"},
                        "status": "completed",
                        "combined_score": 5.0,
                        "combined_percent": 999,
                    },
                    {
                        "candidate": {"order": 2, "student_id": "S2", "name": "乙"},
                        "status": "completed",
                        "combined_score": -0.5,
                        "combined_percent": -50,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = load_exam_session(run_dir)
    for row in loaded.scorebook.rows:
        assert row.combined_score is None
        assert row.combined_percent is None
    assert len(loaded.warnings) >= 4
    loaded.scorebook.close()
