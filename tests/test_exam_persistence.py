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
    ScorebookRegistry,
    list_exam_sessions,
    load_exam_session,
    save_exam_session,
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


def test_load_exam_session_backfills_from_result_json_and_handles_degraded_files(
    tmp_path: Path,
) -> None:
    """后台 processing 行可由 result.json 自动回填；缺文件与坏 JSON 清晰降级不崩。"""
    cfg, scoring_payload = _real_exam_scoring(tmp_path, mode="rules_only")
    run_dir = tmp_path / "exam_backfill"
    seg_dir = run_dir / "record_001"
    seg_dir.mkdir(parents=True)
    front_v = seg_dir / "front_exam.mp4"
    side_v = seg_dir / "side_exam.mp4"
    front_v.write_bytes(b"f")
    side_v.write_bytes(b"s")

    # result.json 已落盘 completed，但 exam_session.json 仍停留在 processing
    (seg_dir / "result.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "completed",
                "front_video_path": str(front_v),
                "side_video_path": str(side_v),
                "result": {
                    "front_score": None,
                    "side_score": None,
                    "combined_score": scoring_payload["combined_score"],
                    "combined_percent": scoring_payload["combined_percent"],
                    "action_scores": [
                        {"action": "front_straight", "name": "前手直拳", "score": 0.9}
                    ],
                    "exam_scoring": scoring_payload,
                    "front_video_path": str(front_v),
                    "side_video_path": str(side_v),
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    book = ExamScorebook(path=None, exam_config=cfg, run_id="backfill")
    book.load_candidates([ExamCandidate(1, "S1", "甲")])
    book.bind_segment(book.rows[0], segment_id="record_001", segment_dir=str(seg_dir))
    book.update_row(book.rows[0], status="processing")
    save_exam_session(run_dir, book, phase="finishing")

    loaded = load_exam_session(run_dir)
    assert loaded.scorebook.rows[0].status == "completed"
    assert loaded.scorebook.rows[0].exam_scoring is not None
    assert loaded.scorebook.rows[0].front_video_path == str(front_v)
    assert loaded.can_resume is False
    loaded.scorebook.close()

    # 坏 JSON 与缺失目录降级不崩
    bad_dir = tmp_path / "exam_corrupt"
    bad_dir.mkdir()
    (bad_dir / EXAM_SESSION_FILENAME).write_text("{not valid json", encoding="utf-8")
    degraded = load_exam_session(bad_dir)
    assert degraded.can_resume is False
    assert degraded.warnings
    degraded.scorebook.close()

    missing = load_exam_session(tmp_path / "exam_absent")
    assert missing.can_resume is False
    assert missing.scorebook.rows == []
    assert missing.warnings


def test_list_exam_sessions_orders_by_mtime_desc_and_handles_legacy_dirs(tmp_path: Path) -> None:
    """历史场次列表按时间倒序、忽略非 exam_ 目录并兼容无 exam_session.json 的旧目录。"""
    import os

    (tmp_path / "20261201").mkdir()  # 非 exam_* 目录忽略

    legacy_dir = tmp_path / "exam_20261101_100000"
    legacy_book = ExamScorebook(path=legacy_dir / "成绩汇总.xlsx")
    legacy_book.load_candidates([ExamCandidate(1, "L1", "旧考生")])
    legacy_book.update_row(legacy_book.rows[0], status="completed", combined_percent=75)
    legacy_book.flush()
    legacy_book.close()
    (legacy_dir / EXAM_SESSION_FILENAME).unlink()  # 模拟升级前无快照目录

    newer_dir = tmp_path / "exam_20261201_120000"
    cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")
    newer_book = ExamScorebook(path=None, exam_config=cfg, run_id="20261201_120000")
    newer_book.load_candidates([ExamCandidate(1, "N1", "甲"), ExamCandidate(2, "N2", "乙")])
    newer_book.update_row(newer_book.rows[0], status="completed", combined_percent=92)
    newer_session = save_exam_session(newer_dir, newer_book, phase="aborted")

    os.utime(legacy_dir, (1_700_000_000, 1_700_000_000))
    os.utime(newer_session, (1_800_000_000, 1_800_000_000))
    os.utime(newer_dir, (1_800_000_000, 1_800_000_000))

    summaries = list_exam_sessions(tmp_path)
    assert [s.run_dir for s in summaries] == [newer_dir, legacy_dir]
    assert summaries[0].scoring_mode == "rules_only"
    assert summaries[0].action_count == 1
    assert (summaries[0].completed_count, summaries[0].total_count) == (1, 2)
    assert summaries[0].can_resume is True
    assert summaries[1].has_session_file is False
    assert summaries[1].has_scorebook is True
    assert (summaries[1].completed_count, summaries[1].total_count) == (1, 1)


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
    import json
    import pytest
    from core.workflows.exam import (
        EXAM_SESSION_FILENAME,
        ExamCandidate,
        ExamScorebook,
        ScorebookRegistry,
        load_exam_session,
        save_exam_session,
    )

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
    import json
    import pytest
    import core.workflows.exam.records as records_mod
    from core.workflows.exam import (
        EXAM_SESSION_FILENAME,
        ExamCandidate,
        ExamResultRow,
        ExamScorebook,
        write_scorebook_xlsx,
    )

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


def test_p1_7_summarize_exam_session_single_source_and_edge_cases(tmp_path) -> None:
    """summarize_exam_session 应三处同源导出、兼容 BOM 与旧 xlsx、去重 superseded、正确判别 can_resume。"""
    import json
    from core.workflows import summarize_exam_session as top_summarize
    from core.workflows.exam import (
        EXAM_SESSION_FILENAME,
        ExamCandidate,
        ExamResultRow,
        ExamScorebook,
        list_exam_sessions,
        summarize_exam_session as exam_summarize,
        write_scorebook_xlsx,
    )
    from core.workflows.exam.persistence import summarize_exam_session as pers_summarize

    assert top_summarize is exam_summarize is pers_summarize

    # 1. BOM + superseded + completed -> 应去重记为 1/1，且 aborted + 空 pending_queue -> can_resume=False
    d1 = tmp_path / "exam_bom_superseded"
    d1.mkdir()
    c1 = ExamCandidate(order=1, student_id="S001", name="王一")
    r_old = ExamResultRow(candidate=c1, status="superseded", attempt_index=1, is_scoring_row=False)
    r_new = ExamResultRow(
        candidate=c1, status="completed", attempt_index=2, is_scoring_row=True, combined_percent=92
    )
    b1 = ExamScorebook(path=d1 / "成绩汇总.xlsx", run_dir=d1, run_id="bom_superseded")
    b1.restore_rows([r_old, r_new], roster=[c1], run_id="bom_superseded")
    snap_p = b1.save_session(phase="aborted", pending_queue=[])
    assert snap_p is not None
    raw_text = snap_p.read_text(encoding="utf-8")
    snap_p.write_bytes(("\ufeff" + raw_text).encode("utf-8"))

    s1 = top_summarize(d1)
    assert s1.total_count == 1
    assert s1.completed_count == 1
    assert s1.pending_count == 0
    assert s1.can_resume is False
    listed = {item.run_id: item for item in list_exam_sessions(tmp_path)}
    assert listed["bom_superseded"] == s1

    # 2. 仅 xlsx 旧目录兜底
    d2 = tmp_path / "run_legacy_xlsx"
    d2.mkdir()
    c2 = ExamCandidate(order=1, student_id="S002", name="赵二")
    write_scorebook_xlsx(
        d2 / "成绩汇总.xlsx", [ExamResultRow(candidate=c2, status="completed", combined_percent=85)]
    )
    s2 = top_summarize(d2)
    assert s2.has_session_file is False
    assert s2.has_scorebook is True
    assert s2.total_count == 1 and s2.completed_count == 1

    # 3. 畸形 rows: 123 / actions: "stance" 不崩溃
    d3 = tmp_path / "run_malformed"
    d3.mkdir()
    (d3 / EXAM_SESSION_FILENAME).write_text(
        json.dumps({"rows": 123, "exam_config": {"actions": "stance"}}, ensure_ascii=False),
        encoding="utf-8",
    )
    s3 = top_summarize(d3)
    assert s3.run_id == "run_malformed"
    assert s3.total_count == 0
    assert s3.actions == ()


def test_p1_16_external_boundary_validation_and_row_isolation(tmp_path) -> None:
    """加载、回填、xlsx 恢复应对 Infinity/bool/非容器字段隔离降级并保留诊断附件。"""
    import json
    from openpyxl import load_workbook
    from core.workflows.exam import (
        EXAM_SESSION_FILENAME,
        ExamCandidate,
        ExamResultRow,
        ExamScorebook,
        load_exam_session,
        write_scorebook_xlsx,
    )

    run_dir = tmp_path / "exam_p116"
    run_dir.mkdir()
    # 坏 schemaVersion=True / rows=123 / roster="bad" / exam_config 含坏字段 -> 降级不崩溃
    (run_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": True,
                "rows": 123,
                "roster": "bad",
                "pending_queue": 456,
                "exam_config": {
                    "actions": "stance",
                    "default_deduction": True,
                    "similarity_weight": float("nan"),
                },
                "session_config": {"post_call_guard_s": float("nan"), "empty_hold_s": 3.0},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded_bad = load_exam_session(run_dir)
    assert loaded_bad.scorebook.degraded_snapshot is True
    assert loaded_bad.session_config["empty_hold_s"] == 3.0
    assert "post_call_guard_s" not in loaded_bad.session_config

    # result.json 含 Infinity + 单行损坏隔离 + 保留 evidence_catalog/diagnostics
    run_dir2 = tmp_path / "exam_p116_backfill"
    run_dir2.mkdir()
    c1 = ExamCandidate(order=1, student_id="S001", name="张一")
    c2 = ExamCandidate(order=2, student_id="S002", name="张二")
    scoring1 = _make_sample_exam_scoring(
        extra={"evidence_catalog": {"front": ["a.jpg"]}, "diagnostics": {"latency_ms": 12}}
    )
    b = ExamScorebook(
        path=run_dir2 / "成绩汇总.xlsx", run_dir=run_dir2, run_id="exam_p116_backfill"
    )
    b.restore_rows(
        [
            ExamResultRow(
                candidate=c1,
                status="processing",
                segment_id="seg_ok",
                segment_dir=str(run_dir2 / "seg_ok"),
                reviews={"front_straight": {"c2": {"verdict": "pass", "note": "人工"}}},
            ),
            ExamResultRow(
                candidate=c2,
                status="processing",
                segment_id="seg_bad",
                segment_dir=str(run_dir2 / "seg_bad"),
            ),
        ],
        roster=[c1, c2],
        run_id="exam_p116_backfill",
    )
    b.save_session(phase="paused")

    seg_ok = run_dir2 / "seg_ok"
    seg_ok.mkdir()
    (seg_ok / "result.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "result": {
                    "combined_percent": float("inf"),
                    "combined_score": 0.95,
                    "exam_scoring": scoring1,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    seg_bad = run_dir2 / "seg_bad"
    seg_bad.mkdir()
    (seg_bad / "result.json").write_text(
        json.dumps(["not", "a", "dict"]),
        encoding="utf-8",
    )

    loaded_bf = load_exam_session(run_dir2)
    r0 = loaded_bf.scorebook.rows[0]
    assert r0.status == "completed"
    assert r0.reviews["front_straight"]["c2"]["verdict"] == "pass"
    assert r0.exam_scoring is not None
    assert r0.exam_scoring["evidence_catalog"] == {"front": ["a.jpg"]}
    assert r0.exam_scoring["diagnostics"] == {"latency_ms": 12}

    # 无 exam_scoring 的 result.json 中若 combined_percent 为 Infinity，不得写入非有限数值
    run_dir3 = tmp_path / "exam_p116_inf_plain"
    run_dir3.mkdir()
    b_inf = ExamScorebook(
        path=run_dir3 / "成绩汇总.xlsx", run_dir=run_dir3, run_id="exam_p116_inf_plain"
    )
    b_inf.restore_rows(
        [
            ExamResultRow(
                candidate=c1,
                status="processing",
                segment_id="seg_inf",
                segment_dir=str(run_dir3 / "seg_inf"),
            )
        ],
        roster=[c1],
        run_id="exam_p116_inf_plain",
    )
    b_inf.save_session(phase="paused")
    seg_inf = run_dir3 / "seg_inf"
    seg_inf.mkdir()
    (seg_inf / "result.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "result": {"combined_percent": float("inf"), "combined_score": 0.85},
            }
        ),
        encoding="utf-8",
    )
    loaded_inf = load_exam_session(run_dir3)
    assert loaded_inf.scorebook.rows[0].status == "completed"
    assert loaded_inf.scorebook.rows[0].combined_percent is None
    assert loaded_inf.scorebook.rows[0].combined_score == 0.85

    # xlsx 恢复时对坏行隔离并拒绝 bool 作为数值
    xlsx_dir = tmp_path / "exam_p116_xlsx"
    xlsx_dir.mkdir()
    write_scorebook_xlsx(
        xlsx_dir / "成绩汇总.xlsx",
        [ExamResultRow(candidate=c1, status="completed", combined_percent=88)],
    )
    wb = load_workbook(xlsx_dir / "成绩汇总.xlsx")
    ws = wb.active
    ws.append([True, "S002", "坏行", "", "completed", True, 90, 90, 90, ""])
    wb.save(xlsx_dir / "成绩汇总.xlsx")
    wb.close()
    loaded_xlsx = load_exam_session(xlsx_dir)
    assert any(
        r.candidate.student_id == "S001" and r.combined_percent == 88
        for r in loaded_xlsx.scorebook.rows
    )


def test_p1_17_portable_relative_paths_relocate_after_shutil_move(tmp_path) -> None:
    """目录整体迁移后，加载、续考与带图 HTML 导出应能安全重定位且阻止路径穿越。"""
    import json
    import shutil
    import cv2
    import numpy as np
    from core.workflows.exam import (
        EXAM_SESSION_FILENAME,
        ExamCandidate,
        ExamResultRow,
        ExamScorebook,
        ExamSession,
        export_row_html,
        load_exam_session,
        save_exam_session,
    )

    def _dummy_video(path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
        try:
            for _ in range(3):
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
        finally:
            writer.release()

    rec_root = tmp_path / "recordings"
    run_dir = rec_root / "exam_run_1"
    sibling_seg = rec_root / "20261201" / "record_1"
    flat_seg = run_dir / "seg_1"
    front_v = sibling_seg / "front.avi"
    side_v = flat_seg / "side.avi"
    _dummy_video(front_v)
    _dummy_video(side_v)

    c1 = ExamCandidate(order=1, student_id="S001", name="迁移甲")
    c2 = ExamCandidate(order=2, student_id="S002", name="迁移乙")
    scoring = _make_sample_exam_scoring(
        extra={
            "evidence_catalog": {
                "ev1": {"view": "front", "frame_index": 1, "timestamp_s": 0.1},
            }
        }
    )
    scoring["actions"][0]["checks"][0]["evidence_refs"] = ["ev1"]

    book = ExamScorebook(path=run_dir / "成绩汇总.xlsx", run_dir=run_dir, run_id="exam_run_1")
    book.restore_rows(
        [
            ExamResultRow(
                candidate=c1,
                status="completed",
                segment_id="seg_1",
                segment_dir=str(sibling_seg),
                front_video_path=str(front_v),
                side_video_path=str(side_v),
                combined_score=0.95,
                combined_percent=95,
                exam_scoring=scoring,
            ),
            ExamResultRow(candidate=c2, status="pending"),
        ],
        roster=[c1, c2],
        run_id="exam_run_1",
    )
    snap_path = save_exam_session(run_dir, book, phase="paused")
    raw = json.loads(snap_path.read_text(encoding="utf-8"))
    assert raw["rows"][0]["segment_dir"] == "../20261201/record_1"
    assert raw["rows"][0]["front_video_path"] == "../20261201/record_1/front.avi"
    assert raw["rows"][0]["side_video_path"] == "seg_1/side.avi"

    # 注入穿越路径测试兜底防御
    raw_trav = dict(raw)
    raw_trav["rows"] = [dict(raw["rows"][0]), dict(raw["rows"][1])]
    raw_trav["rows"][1]["segment_dir"] = "../../../../etc/passwd"
    raw_trav["rows"][1]["front_video_path"] = "../../../../etc/passwd"

    moved_root = tmp_path / "moved_recordings"
    shutil.move(str(rec_root), str(moved_root))
    moved_run = moved_root / "exam_run_1"

    loaded = load_exam_session(moved_run)
    r0 = loaded.scorebook.rows[0]
    assert r0.segment_dir and Path(r0.segment_dir).exists()
    assert Path(r0.front_video_path).exists()
    assert Path(r0.side_video_path).exists()
    resumed = ExamSession.resume(loaded)
    assert resumed.phase == "ready"
    html_out = export_row_html(r0, tmp_path / "moved_report.html")
    assert html_out.is_file()
    assert "data:image/" in html_out.read_text(encoding="utf-8")

    # 路径穿越校验：写回含穿越的快照后加载不得解析到外部路径
    (moved_run / EXAM_SESSION_FILENAME).write_text(
        json.dumps(raw_trav, ensure_ascii=False), encoding="utf-8"
    )
    loaded_trav = load_exam_session(moved_run)
    assert loaded_trav.scorebook.rows[1].front_video_path == ""


def test_p1_19_registry_replaces_and_unregisters_old_detached_book(tmp_path) -> None:
    """同 run_id 重新注册/挂载应注销并关闭旧 detached 台账，且提供公共 unregister。"""
    from core.recording.finalizer import SegmentUpdate
    from core.workflows.exam import ExamCandidate, ExamResultRow, ExamScorebook, ScorebookRegistry

    c1 = ExamCandidate(order=1, student_id="S001", name="甲")
    c2 = ExamCandidate(order=2, student_id="S002", name="乙")
    b1 = ExamScorebook(path=tmp_path / "b1" / "成绩汇总.xlsx")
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
    reg.detach(b1)
    assert reg.has_detached is True
    assert reg.has_processing is True

    b2 = ExamScorebook(path=tmp_path / "b2" / "成绩汇总.xlsx")
    b2.restore_rows([ExamResultRow(candidate=c2, status="completed", segment_id="s2")], run_id="r1")
    orig_b2_close = b2.close
    b2.close = lambda *, flush=True: (
        closed_books.append(f"b2:{flush}"),
        orig_b2_close(flush=flush),
    )  # type: ignore[method-assign]

    reg.register("r1", b2)
    assert closed_books == ["b1:False"]
    assert reg.has_detached is False
    assert reg.has_processing is False
    assert (
        reg.apply(
            SegmentUpdate(segment_id="s1", status="completed", message="ok", exam_run_id="r1")
        )
        is None
    )

    removed = reg.unregister("r1")
    assert removed is b2
    assert "b2:True" in closed_books
    assert (
        reg.apply(
            SegmentUpdate(segment_id="s2", status="completed", message="ok", exam_run_id="r1")
        )
        is None
    )


def test_p1_20_empty_rule_deductions_snapshot_preserved_during_review(tmp_path) -> None:
    """历史 exam_scoring['rule_deductions'] == {} 不得当成 falsy 回退到当前配置的高扣分。"""
    from core.workflows.exam import ExamCandidate, ExamResultRow, ExamScorebook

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
