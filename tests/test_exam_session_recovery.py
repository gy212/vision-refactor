# -*- coding: utf-8 -*-
"""考试历史场次摘要、损坏降级恢复、result.json 回填、xlsx 恢复与目录迁移重定位测试。"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
from openpyxl import load_workbook

from core.evaluation import ActionTemplateBinding, ExamScoringConfig, score_exam
from core.evaluation.scoring.exam_deductions import recalculate_exam_scores
from core.pose import Pose33RawSeries
from core.workflows import summarize_exam_session as top_summarize
from core.workflows.exam import (
    EXAM_SESSION_FILENAME,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    ExamSession,
    export_row_html,
    list_exam_sessions,
    load_exam_session,
    save_exam_session,
    summarize_exam_session as exam_summarize,
    write_scorebook_xlsx,
)
from core.workflows.exam.persistence import summarize_exam_session as pers_summarize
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


def _make_sample_exam_scoring(
    *,
    c1_status: str = "violation",
    c2_status: str = "unable",
    c1_points: float = 5.0,
    rule_deductions: dict[str, float] | None = None,
    extra: dict | None = None,
) -> dict:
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


def test_p1_7_summarize_exam_session_single_source_and_edge_cases(tmp_path) -> None:
    """summarize_exam_session 应三处同源导出、兼容 BOM 与旧 xlsx、去重 superseded、正确判别 can_resume。"""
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


def test_r2_p1_7_result_json_rejects_corrupt_empty_out_of_range_and_filters_blank_action(
    tmp_path: Path,
) -> None:
    """损坏/空/越界 result.json 不得伪造 completed 0/500/-50 分；缺失动作名不生成空键，合法 0/100 放行。"""
    import pytest

    bad_payloads = [
        (
            "seg_oops",
            {"status": "completed", "result": {"exam_scoring": {"combined_score": "oops"}}},
        ),
        ("seg_empty", {"status": "completed", "result": {}}),
        ("seg_over", {"status": "completed", "result": {"exam_scoring": {"combined_score": 5.0}}}),
        ("seg_neg", {"status": "completed", "result": {"exam_scoring": {"combined_score": -0.5}}}),
        (
            "seg_plain_over",
            {"status": "completed", "result": {"combined_score": 5.0, "combined_percent": 999}},
        ),
        (
            "seg_plain_neg",
            {"status": "completed", "result": {"combined_score": -0.5, "combined_percent": -50}},
        ),
    ]
    run_dir = tmp_path / "exam_p17_result"
    run_dir.mkdir()
    cands = [ExamCandidate(i, f"S{i}", f"生{i}") for i in range(1, len(bad_payloads) + 4)]
    rows = [
        ExamResultRow(
            candidate=cands[idx],
            status="processing",
            segment_id=seg_id,
            segment_dir=str(run_dir / seg_id),
        )
        for idx, (seg_id, _) in enumerate(bad_payloads)
    ]
    # 第 7~9 项分别覆盖：未知动作/空 action_label 过滤、合法 0 分、合法 100 分
    extra_segs = [
        (
            "seg_blank_act",
            {
                "status": "completed",
                "result": {
                    "exam_scoring": {
                        "scoring_mode": "rules_only",
                        "combined_score": 0.9,
                        "combined_percent": 90,
                        "actions": [
                            {"action": "front_straight", "final_score": 0.9},
                            {"action": "unknown_act_xyz", "final_score": 0.8},
                            {"action": "", "action_label": "  ", "final_score": 0.7},
                        ],
                    }
                },
            },
        ),
        (
            "seg_zero_ok",
            {
                "status": "completed",
                "result": {"exam_scoring": {"combined_score": 0.0, "combined_percent": 0}},
            },
        ),
        (
            "seg_full_ok",
            {
                "status": "completed",
                "result": {"exam_scoring": {"combined_score": 1.0, "combined_percent": 100}},
            },
        ),
    ]
    for offset, (seg_id, _) in enumerate(extra_segs):
        rows.append(
            ExamResultRow(
                candidate=cands[len(bad_payloads) + offset],
                status="processing",
                segment_id=seg_id,
                segment_dir=str(run_dir / seg_id),
            )
        )

    book = ExamScorebook(path=run_dir / "成绩汇总.xlsx", run_dir=run_dir, run_id="p17_result")
    book.restore_rows(rows, roster=cands, run_id="p17_result")
    save_exam_session(run_dir, book, phase="finishing", run_id="p17_result")
    book.close(flush=False)

    for seg_id, payload in [*bad_payloads, *extra_segs]:
        seg_dir = run_dir / seg_id
        seg_dir.mkdir(parents=True)
        (seg_dir / "result.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    loaded = load_exam_session(run_dir)
    by_seg = {r.segment_id: r for r in loaded.scorebook.rows}

    for seg_id, _ in bad_payloads:
        r = by_seg[seg_id]
        assert r.status == "processing"
        assert r.combined_score is None
        assert r.combined_percent is None
        assert r.exam_scoring is None
        assert any(seg_id in w for w in loaded.warnings)

    r_blank = by_seg["seg_blank_act"]
    assert r_blank.status == "completed"
    assert r_blank.combined_score == pytest.approx(0.9)
    assert r_blank.combined_percent == 90
    assert "" not in r_blank.action_scores
    assert r_blank.action_scores == {"前手直拳": pytest.approx(0.9)}

    xlsx_out = tmp_path / "check_headers.xlsx"
    write_scorebook_xlsx(xlsx_out, [r_blank])
    wb = load_workbook(xlsx_out)
    headers = [c.value for c in next(wb["成绩汇总"].iter_rows(min_row=1, max_row=1))]
    wb.close()
    assert "分" not in headers
    assert "前手直拳分" in headers

    assert by_seg["seg_zero_ok"].status == "completed"
    assert by_seg["seg_zero_ok"].combined_score == 0.0
    assert by_seg["seg_zero_ok"].combined_percent == 0
    assert by_seg["seg_full_ok"].status == "completed"
    assert by_seg["seg_full_ok"].combined_score == 1.0
    assert by_seg["seg_full_ok"].combined_percent == 100
    loaded.scorebook.close(flush=False)


def test_backfill_strict_explicit_unavailable_vs_corrupt_result_json(tmp_path: Path) -> None:
    """[P1-2] 仅合法纯模板/旧版显式空分可回填 completed；字符串标志、缺键、混合缺总分与动作有分均拒收。"""
    run_dir = tmp_path / "exam_p12_strict"
    act_unavail = {
        "action": "front_straight",
        "action_label": "前手直拳",
        "final_score": None,
        "similarity_score": None,
        "similarity_unavailable": True,
    }
    valid_tpl = {
        "combined_score": None,
        "combined_percent": None,
        "exam_scoring": {
            "scoring_mode": "template_only",
            "combined_score": None,
            "combined_percent": None,
            "similarity_score": None,
            "rule_score": None,
            "similarity_unavailable": True,
            "similarity_unavailable_reason": "双视角均未检出有效姿态帧",
            "actions": [act_unavail],
        },
    }
    valid_legacy = {
        "combined_score": None,
        "combined_percent": None,
        "action_scores": [
            {
                "name": "前手直拳",
                "score": None,
                "available": False,
                "unavailable_reason": "有效姿态覆盖不足",
            }
        ],
    }
    reject_cases = {
        "seg_str_flag": {
            "exam_scoring": {"scoring_mode": "template_only", "similarity_unavailable": "false"}
        },
        "seg_missing_keys": {
            "exam_scoring": {
                "scoring_mode": "template_only",
                "similarity_unavailable": True,
                "similarity_unavailable_reason": "缺总分键",
            }
        },
        "seg_hybrid_none": {
            "exam_scoring": {
                "scoring_mode": "hybrid",
                "rule_score": 0.8,
                "combined_score": None,
                "combined_percent": None,
                "similarity_unavailable": True,
                "similarity_unavailable_reason": "缺姿态",
                "actions": [act_unavail],
            }
        },
        "seg_act_scored": {
            "exam_scoring": {
                "scoring_mode": "template_only",
                "combined_score": None,
                "combined_percent": None,
                "similarity_unavailable": True,
                "similarity_unavailable_reason": "动作有分但总分为空",
                "actions": [{**act_unavail, "final_score": 0.85}],
            }
        },
        "seg_legacy_str": {
            "combined_score": None,
            "combined_percent": None,
            "action_scores": [
                {
                    "name": "前手直拳",
                    "score": None,
                    "available": "false",
                    "unavailable_reason": "坏",
                }
            ],
        },
    }
    all_cases = {"seg_valid_tpl": valid_tpl, "seg_valid_legacy": valid_legacy, **reject_cases}
    rows = []
    for idx, (seg_id, body) in enumerate(all_cases.items(), start=1):
        d = run_dir / seg_id
        d.mkdir(parents=True)
        (d / "result.json").write_text(
            json.dumps({"status": "completed", "result": body}, ensure_ascii=False),
            encoding="utf-8",
        )
        rows.append(
            {
                "candidate": {"order": idx, "student_id": f"S{idx}", "name": f"生{idx}"},
                "status": "processing",
                "segment_id": seg_id,
            }
        )
    (run_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": "p12_strict",
                "phase": "running",
                "roster": [r["candidate"] for r in rows],
                "rows": rows,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = load_exam_session(run_dir)
    by_seg = {r.segment_id: r for r in loaded.scorebook.rows}
    for ok_id, expect_warn in (
        ("seg_valid_tpl", "双视角均未检出有效姿态帧"),
        ("seg_valid_legacy", "有效姿态覆盖不足"),
    ):
        row = by_seg[ok_id]
        assert row.status == "completed" and row.combined_score is None
        assert row.combined_percent is None and expect_warn in row.warnings
    for bad_id in reject_cases:
        row = by_seg[bad_id]
        assert row.status == "processing" and row.exam_scoring is None
        assert any(bad_id in w and "拒绝改写为 completed" in w for w in loaded.warnings)
    loaded.scorebook.close(flush=False)
