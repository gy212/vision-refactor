# -*- coding: utf-8 -*-
"""考试 HTML 完整快照、端到端取消与进度契约、场次扫描取消及 TaskGroup.wait_idle 测试。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any

import pytest

from core.foundation import (
    DEFAULT_EXPORT_TARGET_GUARD,
    Cancelled,
    CancelToken,
    ExportTargetGuard,
    TaskGroup,
)
from core.reporting import (
    build_exam_report_model,
    export_exam_html,
    extract_evidence_frame,
    render_exam_html,
    render_html_report,
)
import core.reporting.evidence as evidence_mod
import core.reporting.html.exam_report as exam_report_mod
import core.reporting.html.renderer as renderer_mod
from core.services import HistoryStore, validate_identity
import core.workflows as wf_top
import core.workflows.exam as wf_exam
from core.workflows import (
    ExamCandidate,
    ExamHtmlBatchResult,
    ExamHtmlExportFailure,
    ExamHtmlExportItem,
    ExamHtmlExportProgress,
    ExamHtmlExportSnapshot,
    ExamResultRow,
    ExamScorebook,
    default_exam_row_html_filename,
    export_exam_batch_html,
    export_row_html,
    list_exam_sessions,
    load_exam_session,
    refresh_html_export_snapshot,
    run_exam_batch_html_export,
    snapshot_exam_html,
    summarize_exam_session,
    write_scorebook_xlsx,
)
from tests.test_exam_reporting import _make_exam_check, _make_single_exam_scoring
from tests.test_feedback_report import make_dummy_video


def _make_rich_row(
    tmp_path: Path,
    *,
    order: int = 1,
    sid: str = "2026001",
    name: str = "张三",
    attempt_index: int = 1,
    status: str = "completed",
    is_scoring_row: bool = True,
    with_video: bool = False,
) -> ExamResultRow:
    check = _make_exam_check(
        "front_straight:start:front:elbow",
        name="前手肘角",
        machine_status="violation",
        effective_status="violation",
        deduction_points=5.0,
        applied_deduction=5.0,
        evidence_frame=1,
    )
    check["measurements"] = [{"label": "肘角", "value": 72.5, "unit": "°"}]
    es = _make_single_exam_scoring(scoring_mode="hybrid", checks=[check], similarity_score=0.86)
    es["shared_actions"] = [{"id": "sa_1", "label": "前手直拳"}]
    es["timing_diagnostics"] = [{"code": "ok", "message": "对齐正常"}]
    front_vp = ""
    side_vp = ""
    if with_video:
        front_vp = str(make_dummy_video(tmp_path / f"{order}_{attempt_index}_f.avi", frames=6))
        side_vp = str(make_dummy_video(tmp_path / f"{order}_{attempt_index}_s.avi", frames=6))
    return ExamResultRow(
        candidate=ExamCandidate(order, sid, name, "一班", "备注"),
        status=status,  # type: ignore[arg-type]
        segment_id=f"seg_{order}_{attempt_index}",
        segment_dir=str(tmp_path / f"seg_{order}_{attempt_index}"),
        front_score=0.82,
        side_score=0.88,
        combined_score=float(es["combined_score"]),
        combined_percent=int(es["combined_percent"]),
        warnings=["原始告警"],
        action_scores={"前手直拳": float(es["actions"][0]["final_score"])},
        attempt_index=attempt_index,
        is_scoring_row=is_scoring_row,
        scoring_mode="hybrid",
        similarity_score=0.86,
        rule_score=float(es["rule_score"]),
        violation_count=int(es["violation_count"]),
        pass_count=int(es["pass_count"]),
        unable_count=int(es["unable_count"]),
        needs_review_count=int(es["needs_review_count"]),
        total_deduction_points=float(es["total_deduction_points"]),
        exam_scoring=es,
        reviews={"front_straight": {"front_straight:start:front:elbow": {"note": "复核备注"}}},
        front_video_path=front_vp,
        side_video_path=side_vp,
    )


def _file_digest(path: Path) -> tuple[bytes, int]:
    return (hashlib.sha256(path.read_bytes()).digest(), path.stat().st_mtime_ns)


def test_public_exports_match_between_workflows_and_exam() -> None:
    """新增 HTML 快照与批量契约符号须在 core.workflows 与 core.workflows.exam 同源导出。"""
    expected = (
        ("ExamHtmlBatchResult", ExamHtmlBatchResult),
        ("ExamHtmlExportFailure", ExamHtmlExportFailure),
        ("ExamHtmlExportItem", ExamHtmlExportItem),
        ("ExamHtmlExportProgress", ExamHtmlExportProgress),
        ("ExamHtmlExportSnapshot", ExamHtmlExportSnapshot),
        ("default_exam_row_html_filename", default_exam_row_html_filename),
        ("refresh_html_export_snapshot", refresh_html_export_snapshot),
        ("run_exam_batch_html_export", run_exam_batch_html_export),
        ("snapshot_exam_html", snapshot_exam_html),
    )
    for name, obj in expected:
        assert getattr(wf_exam, name) is obj
        assert getattr(wf_top, name) is obj


def test_html_snapshot_keeps_full_details_unlike_xlsx_snapshot(tmp_path: Path) -> None:
    """HTML 完整快照须保留规则明细、测量值、证据目录与复核记录，与 Excel 轻量快照严格隔离。"""
    book = ExamScorebook(
        run_id="run_full",
        run_dir=tmp_path,
        exam_config={"actions": ["front_straight"], "scoring_mode": "hybrid"},
    )
    row = _make_rich_row(tmp_path, with_video=True)
    book.restore_rows([row])

    xlsx_row = book.snapshot_xlsx_rows()[0]
    html_snap = book.snapshot_html_export()
    html_row = html_snap.items[0].row

    assert isinstance(xlsx_row.exam_scoring, dict)
    assert "shared_actions" not in xlsx_row.exam_scoring
    assert "timing_diagnostics" not in xlsx_row.exam_scoring
    assert "measurements" not in xlsx_row.exam_scoring["actions"][0]["checks"][0]
    assert "evidence_details" not in xlsx_row.exam_scoring["actions"][0]["checks"][0]
    assert "evidence_catalog" not in xlsx_row.exam_scoring["actions"][0]["checks"][0]
    assert xlsx_row.reviews == {}

    assert isinstance(html_row.exam_scoring, dict)
    assert html_row.exam_scoring["shared_actions"] == [{"id": "sa_1", "label": "前手直拳"}]
    assert html_row.exam_scoring["timing_diagnostics"] == [{"code": "ok", "message": "对齐正常"}]
    html_check = html_row.exam_scoring["actions"][0]["checks"][0]
    assert html_check["measurements"] == [{"label": "肘角", "value": 72.5, "unit": "°"}]
    assert html_check["evidence_details"]
    assert html_check["evidence_catalog"]
    assert html_row.reviews == row.reviews
    assert html_row.front_video_path == row.front_video_path
    assert html_row.side_video_path == row.side_video_path
    assert html_row.segment_dir == row.segment_dir
    assert html_row.segment_id == row.segment_id


def test_html_snapshot_isolated_from_concurrent_mutations_and_reviews(tmp_path: Path) -> None:
    """生成 HTML 快照后并发修改台账行、复核覆盖、新增重录与配置均不得污染冻结快照。"""
    book = ExamScorebook(
        run_id="run_iso",
        run_dir=tmp_path,
        exam_config={
            "actions": ["front_straight"],
            "scoring_mode": "hybrid",
            "rule_deductions": {"c1": 5.0},
        },
    )
    row = _make_rich_row(tmp_path, order=1, sid="2026001", name="甲")
    book.restore_rows([row])

    snap = book.snapshot_html_export()
    orig_version = snap.version

    row.warnings.append("新告警")
    row.action_scores["前手直拳"] = 0.1
    row.reviews["front_straight"]["front_straight:start:front:elbow"]["note"] = "被篡改"
    assert row.exam_scoring is not None
    row.exam_scoring["shared_actions"].append({"id": "sa_new", "label": "新动作"})
    row.exam_scoring["actions"][0]["checks"][0]["name"] = "被篡改检查项"
    assert book.exam_config is not None
    book.exam_config["actions"].append("side_kick")
    book.exam_config["rule_deductions"]["c1"] = 99.0
    book.update_row(row, combined_percent=12, combined_score=0.12)
    book.append_retest(ExamCandidate(1, "2026001", "甲"))

    assert snap.version == orig_version
    assert len(snap.items) == 1
    frozen = snap.items[0].row
    assert frozen.warnings == ["原始告警"]
    assert frozen.combined_percent != 12
    assert frozen.reviews["front_straight"]["front_straight:start:front:elbow"]["note"] == (
        "复核备注"
    )
    assert frozen.exam_scoring is not None
    assert len(frozen.exam_scoring["shared_actions"]) == 1
    assert frozen.exam_scoring["actions"][0]["checks"][0]["name"] == "前手肘角"
    assert snap.exam_config is not None
    assert snap.exam_config["actions"] == ["front_straight"]
    assert snap.exam_config["rule_deductions"]["c1"] == 5.0

    out = export_exam_batch_html(snap, tmp_path / "out_frozen")
    html_text = out[0].read_text(encoding="utf-8")
    assert "前手肘角" in html_text
    assert "被篡改检查项" not in html_text


def test_readonly_history_snapshot_zero_disk_io_and_no_write_lock_block(tmp_path: Path) -> None:
    """只读历史场次快照零写盘且不改变 dirty；写线程阻塞写盘期间 snapshot_html_export 立即返回。"""
    run_dir = tmp_path / "exam_ro"
    xlsx_path = run_dir / "成绩汇总.xlsx"
    json_path = run_dir / "exam_session.json"
    row = _make_rich_row(tmp_path)
    seed = ExamScorebook(path=None, run_dir=run_dir, run_id="ro")
    seed.restore_rows([row])
    seed.save_session(phase="completed")
    write_scorebook_xlsx(xlsx_path, [row])
    before_xlsx = _file_digest(xlsx_path)
    before_json = _file_digest(json_path)

    loaded = load_exam_session(run_dir).scorebook
    try:
        snap = loaded.snapshot_html_export()
        assert len(snap.items) == 1
        assert not loaded.is_dirty
        assert _file_digest(xlsx_path) == before_xlsx
        assert _file_digest(json_path) == before_json
    finally:
        loaded.close(flush=False)

    entered = threading.Event()
    release = threading.Event()

    def slow_write(_path: Path, _rows: list[ExamResultRow]) -> None:
        entered.set()
        release.wait(timeout=5.0)

    busy_dir = tmp_path / "exam_busy"
    busy_dir.mkdir()
    busy_book = ExamScorebook(
        path=busy_dir / "成绩汇总.xlsx", run_dir=busy_dir, write_fn=slow_write
    )
    busy_book.restore_rows([row])
    busy_book.update_row(busy_book.rows[0], combined_percent=88, combined_score=0.88)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(busy_book.flush)
            assert entered.wait(timeout=3.0)
            snap_fast = busy_book.snapshot_html_export()
            assert len(snap_fast.items) == 1
            assert snap_fast.items[0].row.combined_percent == 88
            assert busy_book.is_dirty
            release.set()
            fut.result(timeout=3.0)
    finally:
        busy_book.close(flush=False)


def test_snapshot_scoring_rows_for_batch_and_superseded_for_single(tmp_path: Path) -> None:
    """批量快照走计分行排除 superseded/pending；单人快照按 row_id 支持导出 superseded 历史行。"""
    old_attempt = _make_rich_row(
        tmp_path,
        order=1,
        sid="2026001",
        name="张三",
        attempt_index=1,
        status="superseded",
        is_scoring_row=False,
    )
    old_attempt.combined_percent = 71
    old_attempt.combined_score = 0.71
    new_attempt = _make_rich_row(
        tmp_path,
        order=1,
        sid="2026001",
        name="张三",
        attempt_index=2,
        status="completed",
        is_scoring_row=True,
    )
    pending = ExamResultRow(candidate=ExamCandidate(2, "2026002", "李四"), status="pending")
    book = ExamScorebook(run_id="run_retest", run_dir=tmp_path)
    book.restore_rows([old_attempt, new_attempt, pending])

    batch_snap = snapshot_exam_html(book)
    assert [item.row_id for item in batch_snap.items] == [new_attempt.row_id]

    single_snap = snapshot_exam_html(book, row_id=old_attempt.row_id)
    assert [item.row_id for item in single_snap.items] == [old_attempt.row_id]
    assert single_snap.items[0].row.status == "superseded"
    out = export_row_html(single_snap.items[0].row, tmp_path / "old.html", scorebook=single_snap)
    assert out.is_file()

    assert snapshot_exam_html(single_snap, row_id=old_attempt.row_id) == single_snap
    with pytest.raises(ValueError, match="未找到指定考生记录"):
        snapshot_exam_html(single_snap, row_id="missing#1@99")
    with pytest.raises(ValueError, match="尚未完成评定"):
        snapshot_exam_html(book, row_id=pending.row_id)
    with pytest.raises(ValueError, match="未找到指定考生记录"):
        snapshot_exam_html(book, row_id="missing#1@99")


def test_pre_cancelled_batch_export_creates_no_empty_dir(tmp_path: Path) -> None:
    """启动前已取消时不得创建空输出目录，并完整返回待续导行 ID。"""
    book = ExamScorebook(run_id="run_cancel_pre")
    r1 = _make_rich_row(tmp_path, order=1, sid="2026001", name="甲")
    r2 = _make_rich_row(tmp_path, order=2, sid="2026002", name="乙")
    book.restore_rows([r1, r2])

    token = CancelToken()
    token.cancel("user_stop")

    out_dir = tmp_path / "should_not_exist"
    result = run_exam_batch_html_export(book, out_dir, cancel_token=token)
    assert result.cancelled is True
    assert result.exported == ()
    assert result.failures == ()
    assert result.remaining_row_ids == (r1.row_id, r2.row_id)
    assert not out_dir.exists()

    with pytest.raises(Cancelled):
        export_exam_batch_html(book, tmp_path / "should_not_exist_2", cancel_token=token)
    assert not (tmp_path / "should_not_exist_2").exists()


def test_cancel_during_prefetch_fallback_and_before_write_leaves_no_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """预取、回退截帧、编码及写盘前直接抛 Cancelled 均须原样上抛且不残留父目录或 .tmp。"""
    row = _make_rich_row(tmp_path, with_video=True)
    assert row.exam_scoring is not None
    model = build_exam_report_model(row.exam_scoring, student_id="2026001", student_name="张三")
    videos = {"front": row.front_video_path, "side": row.side_video_path}

    def raise_cancelled(*_a: Any, **_kw: Any) -> Any:
        raise Cancelled("direct_cancel")

    # 1) _prefetch_batch 内 annotate_evidence_frame 与 frame_to_data_uri 直接抛 Cancelled
    monkeypatch.setattr(renderer_mod, "annotate_evidence_frame", raise_cancelled)
    out_prefetch = tmp_path / "out_prefetch"
    with pytest.raises(Cancelled):
        export_exam_html(model, out_prefetch / "a.html", video_paths=videos)
    assert not out_prefetch.exists()
    monkeypatch.undo()

    monkeypatch.setattr(renderer_mod, "frame_to_data_uri", raise_cancelled)
    out_prefetch_enc = tmp_path / "out_prefetch_enc"
    with pytest.raises(Cancelled):
        export_exam_html(model, out_prefetch_enc / "a2.html", video_paths=videos)
    assert not out_prefetch_enc.exists()
    monkeypatch.undo()

    # 2) extract_evidence_frame 内部 read_frame_at 抛 Cancelled（直调与 renderer 回退均不得吞掉）
    orig_extract = evidence_mod.extract_evidence_frame
    monkeypatch.setattr(evidence_mod, "read_frame_at", raise_cancelled)
    with pytest.raises(Cancelled):
        extract_evidence_frame(Path(row.front_video_path), 0, cancel=CancelToken())
    monkeypatch.setattr(
        renderer_mod, "extract_evidence_frame", lambda *a, **kw: orig_extract(*a, **kw)
    )
    out_read_cancel = tmp_path / "out_read_cancel"
    with pytest.raises(Cancelled):
        export_exam_html(model, out_read_cancel / "b0.html", video_paths=videos)
    assert not out_read_cancel.exists()
    monkeypatch.undo()

    # 3) data_uri 回退路径 extract_evidence_frame 直接抛 Cancelled（触发 renderer.py 回退 except）
    monkeypatch.setattr(renderer_mod, "extract_evidence_frame", raise_cancelled)
    out_fallback = tmp_path / "out_fallback"
    with pytest.raises(Cancelled):
        export_exam_html(model, out_fallback / "b.html", video_paths=videos)
    assert not out_fallback.exists()
    monkeypatch.undo()

    # 4) render_exam_html 返回后、写盘前取消：不得创建父目录或调用 atomic_write_text
    tok_write = CancelToken()
    write_called: list[Path] = []
    orig_render = exam_report_mod.render_exam_html

    def cancel_after_render(*args: Any, **kwargs: Any) -> str:
        html_text = orig_render(*args, **kwargs)
        tok_write.cancel("before_write")
        return html_text

    monkeypatch.setattr(exam_report_mod, "render_exam_html", cancel_after_render)
    monkeypatch.setattr(
        exam_report_mod, "atomic_write_text", lambda p, *_a, **_kw: write_called.append(p)
    )
    out_write = tmp_path / "out_write"
    with pytest.raises(Cancelled):
        export_exam_html(model, out_write / "c.html", video_paths=videos, cancel_token=tok_write)
    assert write_called == []
    assert not out_write.exists()

    with pytest.raises(Cancelled):
        render_exam_html(model, video_paths=videos, cancel_token=tok_write)
    with pytest.raises(Cancelled):
        render_html_report(
            {
                "id": "0" * 32,
                "studentId": "S1",
                "studentName": "甲",
                "action": "stance",
                "stance": "left",
                "createdAt": "2026-12-01T00:00:00+00:00",
                "videos": {},
                "result": {"checks": []},
            },
            cancel_token=tok_write,
        )


def test_batch_failure_isolation_subset_retry_keeps_duplicate_suffix_and_cancel_mid_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """单人失败隔离、同名重号 _2.html 重试不漂移，及中途取消保留成功/失败/剩余状态。"""
    # 两人规范化后文件名主干相同，第二人须稳定分配 _2.html
    r1 = _make_rich_row(tmp_path, order=1, sid="2026/001", name="张三")
    r2 = _make_rich_row(tmp_path, order=1, sid="2026_001", name="张三")
    r3 = _make_rich_row(tmp_path, order=2, sid="2026002", name="李四")
    book = ExamScorebook(run_id="run_dup", run_dir=tmp_path)
    book.restore_rows([r1, r2, r3])

    snap = book.snapshot_html_export()
    assert [item.filename for item in snap.items] == [
        "001_2026_001_张三.html",
        "001_2026_001_张三_2.html",
        "002_2026002_李四.html",
    ]

    out_dir = tmp_path / "batch_dup"
    out_dir.mkdir()
    blocker = out_dir / "001_2026_001_张三_2.html"
    blocker.mkdir()

    events: list[ExamHtmlExportProgress] = []
    errors: list[tuple[str, str]] = []
    first = run_exam_batch_html_export(snap, out_dir, on_progress=events.append)
    assert first.cancelled is False
    assert [p.name for p in first.exported] == ["001_2026_001_张三.html", "002_2026002_李四.html"]
    assert first.failed_row_ids == (r2.row_id,)
    assert first.pending_retry_row_ids == (r2.row_id,)
    assert [e.completed for e in events] == [1, 2, 3]
    assert events[0].last_path == out_dir / "001_2026_001_张三.html"
    assert events[1].last_error is not None and events[1].failed == 1
    assert events[2].succeeded == 2

    first_r1_bytes = (out_dir / "001_2026_001_张三.html").read_bytes()
    blocker.rmdir()
    retry_snap = snap.subset(first.failed_row_ids)
    assert [item.filename for item in retry_snap.items] == ["001_2026_001_张三_2.html"]
    retried = export_exam_batch_html(
        snap, out_dir, errors=errors, only_row_ids=first.failed_row_ids
    )
    assert errors == []
    assert [p.name for p in retried] == ["001_2026_001_张三_2.html"]
    assert (out_dir / "001_2026_001_张三.html").read_bytes() == first_r1_bytes

    # 中途取消：第 1 人成功，第 2 人失败，第 3 人前取消
    out_mid = tmp_path / "batch_mid"
    out_mid.mkdir()
    (out_mid / "001_2026_001_张三_2.html").mkdir()
    mid_tok = CancelToken()

    def cancel_before_third(progress: ExamHtmlExportProgress) -> None:
        if progress.completed == 2:
            mid_tok.cancel("mid_stop")

    mid_res = run_exam_batch_html_export(
        snap, out_mid, cancel_token=mid_tok, on_progress=cancel_before_third
    )
    assert mid_res.cancelled is True
    assert [p.name for p in mid_res.exported] == ["001_2026_001_张三.html"]
    assert mid_res.failed_row_ids == (r2.row_id,)
    assert mid_res.remaining_row_ids == (r3.row_id,)
    assert mid_res.pending_retry_row_ids == (r2.row_id, r3.row_id)
    assert not (out_mid / "002_2026002_李四.html").exists()


def test_list_and_summarize_exam_sessions_honor_cancel_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """场次列表逐目录与单目录 xlsx 降级恢复前均须响应 CancelToken 取消。"""
    d1 = tmp_path / "exam_001"
    d2 = tmp_path / "exam_002"
    d3 = tmp_path / "exam_003"
    for d in (d1, d2, d3):
        d.mkdir()
        (d / "exam_session.json").write_text(
            json.dumps({"schemaVersion": 1, "run_id": d.name, "rows": []}),
            encoding="utf-8",
        )

    pre = CancelToken()
    pre.cancel("pre")
    with pytest.raises(Cancelled):
        list_exam_sessions(tmp_path, cancel_token=pre)
    with pytest.raises(Cancelled):
        summarize_exam_session(d1, cancel_token=pre)

    # 扫描第一个目录后取消，确认不再继续读取后续目录
    seen: list[str] = []
    mid = CancelToken()
    orig_loads = json.loads

    def spy_loads(text: str, *args: Any, **kwargs: Any) -> Any:
        data = orig_loads(text, *args, **kwargs)
        if isinstance(data, dict) and str(data.get("run_id", "")).startswith("exam_00"):
            seen.append(str(data["run_id"]))
            mid.cancel("stop_after_first")
        return data

    monkeypatch.setattr(json, "loads", spy_loads)
    with pytest.raises(Cancelled):
        list_exam_sessions(tmp_path, cancel_token=mid)
    assert len(seen) == 1

    # 读取损坏 JSON 后在 recover_rows_from_xlsx 前触发取消，不继续解析 xlsx
    legacy = tmp_path / "exam_legacy"
    legacy.mkdir()
    (legacy / "exam_session.json").write_text("{corrupt", encoding="utf-8")
    (legacy / "成绩汇总.xlsx").write_bytes(b"placeholder")
    tok_legacy = CancelToken()
    orig_loads_legacy = orig_loads

    def cancel_on_corrupt(text: str, *args: Any, **kwargs: Any) -> Any:
        if text == "{corrupt":
            tok_legacy.cancel("skip_xlsx")
        return orig_loads_legacy(text, *args, **kwargs)

    xlsx_called: list[str] = []
    monkeypatch.setattr(json, "loads", cancel_on_corrupt)
    import openpyxl

    monkeypatch.setattr(openpyxl, "load_workbook", lambda *a, **kw: xlsx_called.append("called"))
    with pytest.raises(Cancelled):
        summarize_exam_session(legacy, cancel_token=tok_legacy)
    assert xlsx_called == []


def test_task_group_wait_idle_scopes_by_owner_and_timeout() -> None:
    """TaskGroup.wait_idle 按所有者筛选等待，超时返回 False，任务结束后返回 True。"""
    group = TaskGroup("wait-idle-test")
    gate_a = threading.Event()
    gate_b = threading.Event()
    entered_a = threading.Event()
    entered_b = threading.Event()

    def worker_a(token: CancelToken) -> str:
        entered_a.set()
        gate_a.wait(timeout=5.0)
        token.raise_if_cancelled()
        return "a"

    def worker_b(_token: CancelToken) -> str:
        entered_b.set()
        gate_b.wait(timeout=5.0)
        return "b"

    handle_a = group.spawn("task-a", worker_a, owner="owner-a")
    handle_b = group.spawn("task-b", worker_b, owner="owner-b")
    try:
        assert entered_a.wait(timeout=2.0) and entered_b.wait(timeout=2.0)
        assert group.wait_idle(timeout=0.05, owner="owner-a") is False
        assert group.wait_idle(timeout=0.05) is False

        gate_a.set()
        assert group.wait_idle(timeout=2.0, owner="owner-a") is True
        assert handle_a.done
        assert not handle_b.done
        assert group.wait_idle(timeout=0.05) is False

        gate_b.set()
        assert group.wait_idle(timeout=2.0) is True
        assert handle_b.done
    finally:
        gate_a.set()
        gate_b.set()
        group.wait_idle(timeout=2.0)


def test_task_group_wait_idle_tracks_concurrent_respawn_and_edge_timeouts() -> None:
    """等待期并发补交同 owner 新任务须继续等待至全部结束；空组与 timeout<=0 行为准确。"""
    group = TaskGroup("wait-idle-respawn")
    assert group.wait_idle(timeout=0.0) is True
    assert group.wait_idle(timeout=-1.0, owner="o") is True

    second_done = threading.Event()
    second_gate = threading.Event()
    first_entered = threading.Event()

    def first_task(_token: CancelToken) -> str:
        first_entered.set()
        threading.Event().wait(0.03)
        group.spawn(
            "t2",
            lambda _t: (second_gate.wait(2.0), second_done.set()),
            owner="o",
        )
        return "t1"

    group.spawn("t1", first_task, owner="o")
    assert first_entered.wait(2.0)
    assert group.wait_idle(timeout=0.0, owner="o") is False
    timer = threading.Timer(0.08, second_gate.set)
    timer.start()
    try:
        assert group.wait_idle(timeout=2.0, owner="o") is True
        assert second_done.is_set()
    finally:
        timer.cancel()
        second_gate.set()
        group.wait_idle(timeout=2.0)


def test_cross_mode_export_target_guard_and_case_folded_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """练习 HistoryStore.export 与考试 export_exam_html / 批量目录共享 L0 碰撞守卫及大小写防覆盖。"""
    guard = ExportTargetGuard()
    vid = make_dummy_video(tmp_path / "src.avi", frames=4)
    in_render = threading.Event()
    release = threading.Event()

    def blocking_renderer(_rec: dict, _root: Path) -> str:
        in_render.set()
        release.wait(timeout=3.0)
        return "<html>practice</html>"

    store = HistoryStore(
        tmp_path / "history",
        renderers={".html": blocking_renderer},
        export_targets=guard,
    )
    rec = store.add(
        validate_identity("001", "甲", "stance", "left"),
        vid,
        None,
        analyzer=lambda *_a, **_kw: {"checks": [], "reviewHistory": []},
    )
    shared_dir = tmp_path / "out"
    shared_dir.mkdir()
    sibling_dir = tmp_path / "out2"
    shared_file = shared_dir / "report.html"
    row = _make_rich_row(tmp_path)
    assert row.exam_scoring is not None
    model = build_exam_report_model(row.exam_scoring, student_id="S1", student_name="甲")

    # 1) 练习持有文件租约 → 阻断考试同文件与父目录批量导出，不误伤 /out2
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(store.export, rec["id"], shared_file)
        assert in_render.wait(timeout=2.0)
        with pytest.raises(ValueError, match="正在导出中"):
            export_exam_html(model, shared_file, target_guard=guard)
        with pytest.raises(ValueError, match="正在导出中"):
            run_exam_batch_html_export([row], shared_dir, target_guard=guard)
        ok_sibling = export_exam_html(model, sibling_dir / "report.html", target_guard=guard)
        assert ok_sibling.is_file()
        release.set()
        assert fut.result(timeout=2.0) == shared_file.resolve()

    # 2) 考试持有目录租约 → 阻断练习同目录导出；parent_lease 允许子文件而不放行越界路径
    dir_lease = guard.try_acquire(shared_dir, is_dir=True)
    other_lease = guard.try_acquire(sibling_dir, is_dir=True)
    assert dir_lease is not None and other_lease is not None
    try:
        with pytest.raises(ValueError, match="正在导出中"):
            store.export(rec["id"], shared_file)
        with pytest.raises(ValueError, match="正在导出中"):
            export_exam_html(
                model, sibling_dir / "x.html", target_guard=guard, parent_lease=dir_lease
            )
        child = export_exam_html(model, shared_file, target_guard=guard, parent_lease=dir_lease)
        assert child.is_file()
    finally:
        guard.release(other_lease)
        guard.release(dir_lease)

    # 3) 默认共享实例 DEFAULT_EXPORT_TARGET_GUARD 跨入口互通
    default_lease = DEFAULT_EXPORT_TARGET_GUARD.try_acquire(tmp_path / "default.html", is_dir=False)
    assert default_lease is not None
    try:
        with pytest.raises(ValueError, match="正在导出中"):
            export_exam_html(model, tmp_path / "default.html")
    finally:
        DEFAULT_EXPORT_TARGET_GUARD.release(default_lease)

    # 4) 大小写折叠防覆盖原视频（模拟 Windows normcase）
    monkeypatch.setattr(os.path, "normcase", lambda s: s.lower())
    with pytest.raises(ValueError, match="覆盖原视频"):
        export_exam_html(
            model, tmp_path / "clip.html", video_paths={"front": tmp_path / "CLIP.HTML"}
        )


def test_default_filename_sanitization_matches_batch_and_refresh_snapshot_updates_scores(
    tmp_path: Path,
) -> None:
    """单人默认文件名与批量消毒规则一致；复核改判或重考后刷新快照保留 _2.html 且输出最新分。"""
    r1 = _make_rich_row(tmp_path, order=1, sid="2026/001", name="张:三")
    r2 = _make_rich_row(tmp_path, order=1, sid="2026_001", name="张_三")
    special = _make_rich_row(tmp_path, order=2, sid="a*b?c<d>e|f\\g..h", name='李"四')
    assert default_exam_row_html_filename(r1) == "001_2026_001_张_三.html"
    assert default_exam_row_html_filename(r1) == snapshot_exam_html([r1]).items[0].filename
    assert (
        default_exam_row_html_filename(special) == snapshot_exam_html([special]).items[0].filename
    )
    assert ".." not in default_exam_row_html_filename(special)

    book = ExamScorebook(
        run_id="run_refresh",
        run_dir=tmp_path,
        exam_config={"actions": ["front_straight"], "scoring_mode": "hybrid"},
    )
    book.restore_rows([r1, r2])
    prev = book.snapshot_html_export()
    assert [it.filename for it in prev.items] == [
        "001_2026_001_张_三.html",
        "001_2026_001_张_三_2.html",
    ]
    orig_pct = r2.combined_percent

    # 复核改判后刷新：保留 _2.html 文件名，输出新分数与新版本
    book.apply_review_override(1, "front_straight", "front_straight:start:front:elbow", "pass")
    reviewed = refresh_html_export_snapshot(book, prev, [r2.row_id])
    assert reviewed.version > prev.version
    assert [it.filename for it in reviewed.items] == ["001_2026_001_张_三_2.html"]
    assert reviewed.items[0].row.combined_percent != orig_pct

    # 重考完成替代原行（r2 superseded）后刷新：切换到新计分行且 _2.html 零漂移
    retest = book.append_retest(ExamCandidate(1, "2026_001", "张_三"))
    retest_es = _make_single_exam_scoring(scoring_mode="hybrid", checks=[], similarity_score=0.95)
    book.update_row(
        retest,
        status="completed",
        combined_score=0.95,
        combined_percent=95,
        exam_scoring=retest_es,
    )
    after_retest = refresh_html_export_snapshot(book, prev, [r2.row_id])
    assert after_retest.version > reviewed.version
    assert [it.filename for it in after_retest.items] == ["001_2026_001_张_三_2.html"]
    assert after_retest.items[0].row.attempt_index == 2
    assert after_retest.items[0].row.combined_percent == 95
    assert after_retest.items[0].row_id == retest.row_id

    # 空批量与预取消不建空目录
    empty_dir = tmp_path / "empty_batch"
    empty_res = run_exam_batch_html_export([], empty_dir)
    assert empty_res.total == 0 and not empty_dir.exists()
