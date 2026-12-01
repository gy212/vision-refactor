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

    # 1. 创建台账并挂载到登记表，首次写入 exam_session.json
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
