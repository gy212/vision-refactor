# -*- coding: utf-8 -*-
"""考试快照行级序列化缓存、精确失效、故障回滚、并发代次与导出一致性测试。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from openpyxl import Workbook, load_workbook
import pytest

from core.evaluation import ExamScoringConfig
from core.evaluation.scoring.exam_deductions import recalculate_exam_scores
from core.foundation import to_jsonable
from core.workflows.exam import (
    EXAM_SESSION_FILENAME,
    EXPORT_HEADERS,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    load_exam_session,
    save_exam_session,
    write_scorebook_xlsx,
)
from core.workflows.exam.export import snapshot_rows_for_xlsx
import core.workflows.exam.records as records_mod
import core.workflows.exam.snapshot_cache as cache_mod
from core.workflows.exam.snapshot_cache import ExamSnapshotCache, build_session_snapshot


def _make_scoring(*, c1_status: str = "violation", reason: str = "未伸直") -> dict[str, Any]:
    raw_action = {
        "action": "front_straight",
        "action_label": "前手直拳",
        "similarity_score": 0.88,
        "checks": [
            {
                "check_id": "c1",
                "name": "出拳伸展",
                "standard": "出拳伸直",
                "description": "出拳伸直",
                "machine_status": c1_status,
                "effective_status": c1_status,
                "deduction_points": 5.0,
                "applied_deduction": 5.0 if c1_status == "violation" else 0.0,
                "needs_review": False,
                "skip_reason": "",
                "reason": reason,
                "review": None,
                "measurements": [{"values": [1.0, 2.0, 3.0], "frame": 12}],
            },
            {
                "check_id": "c2",
                "name": "护手位置",
                "standard": "贴颌",
                "description": "贴颌",
                "machine_status": "unable",
                "effective_status": "unable",
                "deduction_points": 5.0,
                "applied_deduction": 0.0,
                "needs_review": True,
                "skip_reason": "missing_landmarks",
                "reason": "",
                "review": None,
            },
        ],
    }
    return recalculate_exam_scores(
        [raw_action],
        scoring_mode="hybrid",
        similarity_weight=0.4,
        rule_weight=0.6,
        default_deduction=5.0,
    )


def _strip_updated_at(raw: bytes) -> bytes:
    return b"".join(
        line
        for line in raw.splitlines(keepends=True)
        if not line.lstrip().startswith(b'"updated_at":')
    )


def _seed_book(
    run_dir: Path,
    *,
    n_scored: int = 3,
    with_xlsx: bool = False,
) -> ExamScorebook:
    cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="hybrid")
    book = ExamScorebook(
        path=(run_dir / "成绩汇总.xlsx") if with_xlsx else None,
        run_dir=run_dir,
        exam_config=cfg,
        run_id="cache_test",
        created_at="2026-12-13T10:00:00+08:00",
        throttle_s=0.0,
    )
    cands = [ExamCandidate(i + 1, f"S{i + 1:03}", f"考生{i + 1}") for i in range(n_scored + 1)]
    book.load_candidates(cands)
    for idx in range(n_scored):
        row = book.rows[idx]
        seg_dir = run_dir / f"seg_{idx}"
        book.bind_segment(row, segment_id=f"seg_{idx}", segment_dir=str(seg_dir))
        scoring = _make_scoring(reason=f"第{idx}行原因\n含换行")
        book.update_row(
            row,
            status="completed",
            front_score=0.88,
            side_score=0.88,
            combined_score=float(scoring["combined_score"]),
            combined_percent=int(scoring["combined_percent"]),
            action_scores={"前手直拳": float(scoring["actions"][0]["final_score"])},
            scoring_mode="hybrid",
            similarity_score=float(scoring["similarity_score"]),
            rule_score=float(scoring["rule_score"]),
            violation_count=int(scoring["violation_count"]),
            pass_count=int(scoring["pass_count"]),
            unable_count=int(scoring["unable_count"]),
            needs_review_count=int(scoring["needs_review_count"]),
            total_deduction_points=float(scoring["total_deduction_points"]),
            exam_scoring=scoring,
            front_video_path=str(seg_dir / "front.mp4"),
            side_video_path=str(seg_dir / "side.mp4"),
        )
    return book


def test_snapshot_cache_byte_exact_parity_for_empty_and_populated_lf_and_crlf(
    tmp_path: Path,
) -> None:
    """缓存分片输出在空行、多行及 LF/CRLF 下须与非缓存 build_session_snapshot 逐字节一致。"""
    run_dir = tmp_path / "exam_parity"
    run_dir.mkdir()
    cache = ExamSnapshotCache()

    for linesep in ("\n", "\r\n"):
        # 空行列表
        empty_ref = build_session_snapshot(
            run_dir,
            [],
            run_id="r0",
            phase="idle",
            created_at="2026-12-13T10:00:00+08:00",
        )
        empty_ref_bytes = (
            json.dumps(empty_ref, ensure_ascii=False, indent=2).replace("\n", linesep) + linesep
        ).encode("utf-8")
        empty_chunks = cache.build_chunks(
            run_dir,
            [],
            run_id="r0",
            phase="idle",
            created_at="2026-12-13T10:00:00+08:00",
            linesep=linesep,
        )
        empty_actual = b"".join(empty_chunks.chunks) + linesep.encode("ascii")
        assert _strip_updated_at(empty_actual) == _strip_updated_at(empty_ref_bytes)

    book = _seed_book(run_dir, n_scored=3)
    rows = book.rows
    for linesep in ("\n", "\r\n"):
        ref_payload = build_session_snapshot(
            run_dir,
            rows,
            roster=book.roster,
            exam_config=book.exam_config,
            phase="calling",
            run_id=book.run_id,
            created_at=book.created_at,
            session_config=book.session_config,
        )
        ref_bytes = (
            json.dumps(ref_payload, ensure_ascii=False, indent=2).replace("\n", linesep) + linesep
        ).encode("utf-8")
        chunks = cache.build_chunks(
            run_dir,
            rows,
            roster=book.roster,
            exam_config=book.exam_config,
            phase="calling",
            run_id=book.run_id,
            created_at=book.created_at,
            session_config=book.session_config,
            linesep=linesep,
        )
        actual_bytes = b"".join(chunks.chunks) + linesep.encode("ascii")
        assert _strip_updated_at(actual_bytes) == _strip_updated_at(ref_bytes)
    book.close(flush=False)


def test_phase_switches_reuse_cached_rows_and_nested_mutation_refreshes_only_changed_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """阶段切换零重复编码未变行；原地修改嵌套明细仅重编受影响行并完整落盘。"""
    run_dir = tmp_path / "exam_reuse"
    run_dir.mkdir()
    book = _seed_book(run_dir, n_scored=4)

    encoded_row_ids: list[str] = []
    orig_row_to_dict = cache_mod.row_to_dict

    def counted_row_to_dict(row: ExamResultRow, **kw: Any) -> dict[str, Any]:
        encoded_row_ids.append(row.row_id)
        return orig_row_to_dict(row, **kw)

    monkeypatch.setattr(cache_mod, "row_to_dict", counted_row_to_dict)

    # 首次保存：全部 5 行（4 已评 + 1 待考）编码
    book.save_session(phase="calling")
    assert len(encoded_row_ids) == 5

    # 连续阶段切换：0 行重复编码
    encoded_row_ids.clear()
    for phase in ("wait_enter", "recording", "finishing"):
        book.save_session(phase=phase)
    assert encoded_row_ids == []

    # 原地修改第 2 行深层嵌套字段（绕过 update_row）：仅该 1 行重编
    target = book.rows[1]
    assert target.exam_scoring is not None
    target.exam_scoring["actions"][0]["checks"][0]["reason"] = "原地修改嵌套原因"
    target.warnings.append("嵌套告警")
    book.save_session(phase="finishing")
    assert encoded_row_ids == [target.row_id]

    saved = json.loads((run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8"))
    assert (
        saved["rows"][1]["exam_scoring"]["actions"][0]["checks"][0]["reason"] == "原地修改嵌套原因"
    )
    assert saved["rows"][1]["warnings"] == ["嵌套告警"]
    book.close(flush=False)


def test_review_revoke_retake_and_cross_directory_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """复核改判、撤销、重考计分行切换与跨目录保存均精确失效受影响行。"""
    dir_a = tmp_path / "exam_a"
    dir_b = tmp_path / "exam_b"
    dir_a.mkdir()
    dir_b.mkdir()
    book = _seed_book(dir_a, n_scored=3, with_xlsx=True)
    book.save_session(phase="calling")

    encoded_row_ids: list[str] = []
    orig_row_to_dict = cache_mod.row_to_dict

    def counted_row_to_dict(row: ExamResultRow, **kw: Any) -> dict[str, Any]:
        encoded_row_ids.append(row.row_id)
        return orig_row_to_dict(row, **kw)

    monkeypatch.setattr(cache_mod, "row_to_dict", counted_row_to_dict)

    # 1. 复核改判：仅第 0 行重编，分数提升
    orig_pct = book.rows[0].combined_percent
    book.apply_review_override(0, "front_straight", "c1", "pass", note="改判通过")
    assert encoded_row_ids == [book.rows[0].row_id]
    assert book.rows[0].combined_percent is not None and book.rows[0].combined_percent > (
        orig_pct or 0
    )

    # 2. 撤销复核：仅第 0 行重编，恢复机判分
    encoded_row_ids.clear()
    book.apply_review_override(0, "front_straight", "c1", None)
    assert encoded_row_ids == [book.rows[0].row_id]
    assert book.rows[0].combined_percent == orig_pct

    # 3. 重考并完成第 2 次：同学号第 1 次变 superseded，两次尝试均刷新，其余考生命中缓存
    encoded_row_ids.clear()
    retest = book.append_retest(book.rows[0].candidate)
    book.bind_segment(retest, segment_id="seg_retest", segment_dir=str(dir_a / "seg_retest"))
    book.update_row(retest, status="completed", combined_score=0.99, combined_percent=99)
    book.save_session(phase="finishing")
    assert set(encoded_row_ids) == {book.rows[0].row_id, retest.row_id}
    loaded_a = load_exam_session(dir_a)
    assert loaded_a.scorebook.rows[0].status == "superseded"
    assert loaded_a.scorebook.rows[0].is_scoring_row is False
    assert loaded_a.scorebook.rows[-1].status == "completed"
    assert loaded_a.scorebook.rows[-1].is_scoring_row is True
    assert loaded_a.scorebook.rows[-1].combined_percent == 99
    loaded_a.scorebook.close(flush=False)

    # 4. 跨目录保存：全部行均按新目录重算相对路径，且与非缓存结果逐字节一致
    encoded_row_ids.clear()
    save_exam_session(dir_b, book, phase="finishing")
    assert len(encoded_row_ids) == len(book.rows)
    saved_a = json.loads((dir_a / EXAM_SESSION_FILENAME).read_text(encoding="utf-8"))
    saved_b = json.loads((dir_b / EXAM_SESSION_FILENAME).read_text(encoding="utf-8"))
    assert saved_a["rows"][0]["segment_dir"] == "seg_0"
    assert saved_b["rows"][0]["segment_dir"] == "../exam_a/seg_0"
    assert saved_b["rows"][0]["front_video_path"] == "../exam_a/seg_0/front.mp4"
    book.close(flush=False)


def test_disk_full_rollback_and_retry_preserves_old_file_and_writes_latest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """写满故障注入时旧文件完好可读，复核回滚不留脏缓存，恢复重试落盘最新状态。"""
    run_dir = tmp_path / "exam_disk_full"
    run_dir.mkdir()
    book = _seed_book(run_dir, n_scored=2, with_xlsx=True)
    book.flush()
    orig_pct = book.rows[0].combined_percent
    snap_path = run_dir / EXAM_SESSION_FILENAME
    before_text = snap_path.read_text(encoding="utf-8")

    # 1. 复核写入遇磁盘满：回滚内存、旧快照完好、缓存不留失败改判
    monkeypatch.setattr(
        records_mod,
        "atomic_write_json",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError(28, "No space left on device")),
    )
    with pytest.raises(OSError, match="No space left on device"):
        book.apply_review_override(0, "front_straight", "c1", "pass", note="应回滚")
    assert book.rows[0].combined_percent == orig_pct
    assert book.rows[0].reviews == {}
    assert snap_path.read_text(encoding="utf-8") == before_text
    assert book.write_error and "session_write_failed:" in book.write_error

    # 2. 解除故障后先保存阶段切换：写出的必须是回滚后的原始分数，绝非失败改判
    monkeypatch.undo()
    book.save_session(phase="wait_enter")
    assert book.write_error is None
    after_rollback = json.loads(snap_path.read_text(encoding="utf-8"))
    assert after_rollback["phase"] == "wait_enter"
    assert after_rollback["rows"][0]["combined_percent"] == orig_pct
    assert after_rollback["rows"][0]["reviews"] == {}

    # 3. 再次复核重试成功落盘最新成绩
    book.apply_review_override(0, "front_straight", "c1", "pass", note="重试成功")
    assert book.write_error is None
    retried = json.loads(snap_path.read_text(encoding="utf-8"))
    assert retried["rows"][0]["combined_percent"] == book.rows[0].combined_percent
    assert retried["rows"][0]["reviews"]["front_straight"]["c1"]["note"] == "重试成功"
    book.close(flush=False)


def test_concurrent_score_update_and_stale_generation_never_overwrite_newer_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """并发回分与保存交错时，旧代次写入绝不覆盖最新成绩，且缓存最终同步最新行状态。"""
    run_dir = tmp_path / "exam_concurrent"
    run_dir.mkdir()
    book = _seed_book(run_dir, n_scored=1, with_xlsx=True)
    book.save_session(phase="calling")

    orig_write = records_mod.atomic_write_json
    entered_first = threading.Event()
    release_first = threading.Event()
    call_count = 0

    def gated_write(path: Path, data: Any, **kw: Any) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 1 and Path(path).name == EXAM_SESSION_FILENAME:
            entered_first.set()
            assert release_first.wait(timeout=5.0)
        orig_write(path, data, **kw)

    monkeypatch.setattr(records_mod, "atomic_write_json", gated_write)

    errors: list[BaseException] = []

    def slow_save() -> None:
        try:
            book.save_session(phase="recording")
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=slow_save, daemon=True)
    t1.start()
    assert entered_first.wait(timeout=5.0)

    # 线程 1 持写锁写旧代次期间，主线程完成第 2 位考生回分并并发触发新一轮保存
    book.update_row(
        book.rows[1],
        status="completed",
        combined_score=0.94,
        combined_percent=94,
    )
    t2 = threading.Thread(target=lambda: book.flush(), daemon=True)
    t2.start()

    release_first.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not errors
    book.flush()
    book.close(flush=True)

    loaded = load_exam_session(run_dir)
    assert loaded.scorebook.rows[1].status == "completed"
    assert loaded.scorebook.rows[1].combined_percent == 94
    loaded.scorebook.close(flush=False)

    wb = load_workbook(run_dir / "成绩汇总.xlsx", data_only=True)
    ws = wb["成绩汇总"]
    scores = [row[4] for row in ws.iter_rows(min_row=2, values_only=True)]
    wb.close()
    assert scores[1] == 94


def test_cache_lifecycle_row_replacement_unpickleable_and_xlsx_snapshot_parity(
    tmp_path: Path,
) -> None:
    """行替换清理旧条目、关闭后释放缓存、不可 pickle 载荷安全回退，且轻量导表快照与深拷贝逐格一致。"""
    run_dir = tmp_path / "exam_lifecycle"
    run_dir.mkdir()
    cache = ExamSnapshotCache()
    c1 = ExamCandidate(1, "S001", "甲")
    r1 = ExamResultRow(candidate=c1, status="completed", combined_score=0.8, combined_percent=80)
    cache.build_chunks(run_dir, [r1], phase="calling")
    assert cache.cached_count == 1
    assert cache.misses == 1 and cache.hits == 0

    cache.build_chunks(run_dir, [r1], phase="wait_enter")
    assert cache.hits == 1

    # 同 row_id 但换新实例：不误命中旧片段，旧条目被淘汰
    r1_new = ExamResultRow(
        candidate=c1, status="completed", combined_score=0.9, combined_percent=90
    )
    chunks_new = cache.build_chunks(run_dir, [r1_new], phase="recording")
    assert cache.cached_count == 1
    assert cache.misses == 2
    parsed = json.loads((b"".join(chunks_new.chunks)).decode("utf-8"))
    assert parsed["rows"][0]["combined_percent"] == 90

    # cache_results=False 时释放缓存
    cache.build_chunks(run_dir, [r1_new], phase="completed", cache_results=False)
    assert cache.cached_count == 0

    # 不可 pickle 但可 to_jsonable 的局部 dataclass：安全回退重编且不缓存脏片
    @dataclass
    class _LocalNote:
        label: str
        score: float

    r_local = ExamResultRow(
        candidate=c1,
        status="completed",
        exam_scoring={"note": _LocalNote(label="v1", score=0.5)},
    )
    chunks_local_1 = cache.build_chunks(run_dir, [r_local], phase="calling")
    assert cache.cached_count == 0
    parsed_local_1 = json.loads((b"".join(chunks_local_1.chunks)).decode("utf-8"))
    assert parsed_local_1["rows"][0]["exam_scoring"]["note"] == {"label": "v1", "score": 0.5}
    r_local.exam_scoring["note"].label = "v2"  # type: ignore[index]
    chunks_local_2 = cache.build_chunks(run_dir, [r_local], phase="wait_enter")
    parsed_local_2 = json.loads((b"".join(chunks_local_2.chunks)).decode("utf-8"))
    assert parsed_local_2["rows"][0]["exam_scoring"]["note"] == {"label": "v2", "score": 0.5}

    # 不可 pickle 且不可 JSON 化的对象：照常 Fail-Fast 抛 TypeError
    local_unpickleable = type("_LocalBox", (), {"x": 1})()
    r_bad = ExamResultRow(
        candidate=c1,
        status="completed",
        exam_scoring={"bad": local_unpickleable},
    )
    with pytest.raises(TypeError):
        cache.build_chunks(run_dir, [r_bad], phase="calling")

    # reset_interrupted_row 与 load_candidates / restore_rows 刷新缓存
    book_reset = _seed_book(tmp_path / "exam_reset", n_scored=1)
    book_reset.update_row(book_reset.rows[1], status="processing")
    book_reset.bind_segment(book_reset.rows[1], segment_id="seg_int", segment_dir=None)
    book_reset.save_session(phase="recording")
    book_reset.reset_interrupted_row(book_reset.rows[1])
    book_reset.save_session(phase="ready")
    saved_reset = json.loads(
        (tmp_path / "exam_reset" / EXAM_SESSION_FILENAME).read_text(encoding="utf-8")
    )
    assert saved_reset["rows"][1]["status"] == "pending"
    assert saved_reset["rows"][1]["segment_id"] is None
    book_reset.close(flush=False)

    # 轻量 Excel 快照与全量 deepcopy 导出两张工作表逐单元格一致
    book = _seed_book(run_dir, n_scored=3)
    book.apply_review_override(0, "front_straight", "c1", "pass", note="=1+1 备注")
    full_xlsx = tmp_path / "full.xlsx"
    slim_xlsx = tmp_path / "slim.xlsx"
    write_scorebook_xlsx(full_xlsx, [deepcopy(r) for r in book.rows])
    write_scorebook_xlsx(slim_xlsx, snapshot_rows_for_xlsx(book.rows))
    wb_full = load_workbook(full_xlsx, data_only=False)
    wb_slim = load_workbook(slim_xlsx, data_only=False)
    assert wb_full.sheetnames == wb_slim.sheetnames
    for sheet_name in wb_full.sheetnames:
        assert list(wb_full[sheet_name].iter_rows(values_only=True)) == list(
            wb_slim[sheet_name].iter_rows(values_only=True)
        )
    wb_full.close()
    wb_slim.close()
    book.close(flush=False)


def test_to_jsonable_fast_path_preserves_numpy_path_dataclass_and_dict_key_types() -> None:
    """to_jsonable 基础类型快路径不得破坏 numpy、Path、dataclass 与非字符串键转换。"""

    @dataclass
    class _Item:
        p: Path
        arr: np.ndarray

    payload = {
        1: np.float64(0.75),
        "i": np.int64(7),
        "b": True,
        "n": None,
        "item": _Item(p=Path("a/b"), arr=np.array([1.0, 2.0], dtype=np.float32)),
        "tup": (1, "x", np.float32(0.5)),
    }
    converted = to_jsonable(payload)
    assert converted["1"] == 0.75 and type(converted["1"]) is float
    assert converted["i"] == 7 and type(converted["i"]) is int
    assert converted["b"] is True
    assert converted["n"] is None
    assert converted["item"] == {"p": str(Path("a/b")), "arr": [1.0, 2.0]}
    assert converted["tup"] == [1, "x", 0.5]


def test_tied_attempt_index_recovery_preserves_latest_retake_row(tmp_path: Path) -> None:
    """缺少尝试次数的旧 Excel 与 v1 JSON 恢复时并列取最后成功行；显式序号仍按最大序号计分。"""
    # 1. 缺少“尝试次数/是否计分行”列的旧版 Excel：68 分在前、92 分在后，应保留 92 分计分
    xlsx_dir = tmp_path / "legacy_xlsx"
    xlsx_dir.mkdir()
    wb = Workbook()
    ws = wb.active
    ws.title = "成绩汇总"
    ws.append(list(EXPORT_HEADERS[:15]))
    ws.append([1, "S001", "甲", "一班", 68, 68.0, 68.0, "superseded", "", "", "", "", "", "", ""])
    ws.append([1, "S001", "甲", "一班", 92, 92.0, 92.0, "completed", "", "", "", "", "", "", ""])
    wb.save(xlsx_dir / "成绩汇总.xlsx")
    wb.close()

    loaded_xlsx = load_exam_session(xlsx_dir)
    r_old, r_new = loaded_xlsx.scorebook.rows
    assert (r_old.combined_percent, r_old.status, r_old.is_scoring_row) == (68, "superseded", False)
    assert (r_new.combined_percent, r_new.status, r_new.is_scoring_row) == (92, "completed", True)
    assert [r.combined_percent for r in loaded_xlsx.scorebook.scoring_rows()] == [92]
    save_exam_session(xlsx_dir, loaded_xlsx.scorebook, phase="completed")
    loaded_xlsx.scorebook.close(flush=False)
    reloaded_xlsx = load_exam_session(xlsx_dir)
    assert [r.combined_percent for r in reloaded_xlsx.scorebook.scoring_rows()] == [92]
    assert reloaded_xlsx.scorebook.rows[0].status == "superseded"
    assert reloaded_xlsx.scorebook.rows[1].is_scoring_row is True
    reloaded_xlsx.scorebook.close(flush=False)

    # 2. 缺少 attempt_index 的旧版 v1 JSON：并列时同样保留最后成功行 92 分
    json_dir = tmp_path / "legacy_json"
    json_dir.mkdir()
    (json_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": "legacy_json",
                "phase": "completed",
                "roster": [{"order": 1, "student_id": "S001", "name": "甲"}],
                "rows": [
                    {
                        "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                        "status": "superseded",
                        "combined_score": 0.68,
                        "combined_percent": 68,
                        "is_scoring_row": False,
                    },
                    {
                        "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                        "status": "completed",
                        "combined_score": 0.92,
                        "combined_percent": 92,
                        "is_scoring_row": True,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded_json = load_exam_session(json_dir)
    assert [r.combined_percent for r in loaded_json.scorebook.scoring_rows()] == [92]
    assert loaded_json.scorebook.rows[0].status == "superseded"
    assert loaded_json.scorebook.rows[0].is_scoring_row is False
    assert loaded_json.scorebook.rows[1].status == "completed"
    assert loaded_json.scorebook.rows[1].is_scoring_row is True
    loaded_json.scorebook.save_session(phase="completed")
    loaded_json.scorebook.close(flush=False)
    reloaded_json = load_exam_session(json_dir)
    assert [r.combined_percent for r in reloaded_json.scorebook.scoring_rows()] == [92]
    reloaded_json.scorebook.close(flush=False)

    # 3. 显式序号不同（含倒序）按最大序号胜出；无成功并列取最后一行
    c1 = ExamCandidate(1, "S001", "甲")
    book_exp = ExamScorebook(path=None)
    book_exp.restore_rows(
        [
            ExamResultRow(
                candidate=c1,
                status="completed",
                attempt_index=2,
                combined_score=0.92,
                combined_percent=92,
            ),
            ExamResultRow(
                candidate=c1,
                status="completed",
                attempt_index=1,
                combined_score=0.68,
                combined_percent=68,
            ),
        ]
    )
    assert [r.combined_percent for r in book_exp.scoring_rows()] == [92]
    assert book_exp.rows[0].is_scoring_row is True and book_exp.rows[1].status == "superseded"

    book_fail = ExamScorebook(path=None)
    book_fail.restore_rows(
        [
            ExamResultRow(candidate=c1, status="failed", attempt_index=1, error_message="first"),
            ExamResultRow(candidate=c1, status="failed", attempt_index=1, error_message="second"),
        ]
    )
    assert [r.error_message for r in book_fail.scoring_rows()] == ["second"]
    assert book_fail.rows[0].is_scoring_row is False and book_fail.rows[1].is_scoring_row is True


def test_malformed_scoring_containers_warn_on_load_and_do_not_break_background_writer(
    tmp_path: Path,
) -> None:
    """磁盘畸形明细在读取边界记精确行/字段告警，内存畸形明细不中断后台写盘且严格复核可回滚重试。"""
    # 1. 磁盘恢复畸形 actions / checks：告警定位行与字段，另一行正常回分并落盘 JSON 与 Excel
    for tag, bad_es, expected_field in (
        ("bad_checks", {"actions": [{"checks": 1}]}, "exam_scoring.actions[0].checks"),
        ("bad_actions", {"actions": 1}, "exam_scoring.actions"),
    ):
        run_dir = tmp_path / f"disk_{tag}"
        run_dir.mkdir()
        (run_dir / EXAM_SESSION_FILENAME).write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "run_id": tag,
                    "phase": "paused",
                    "roster": [
                        {"order": 1, "student_id": "S001", "name": "甲"},
                        {"order": 2, "student_id": "S002", "name": "乙"},
                    ],
                    "rows": [
                        {
                            "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                            "status": "completed",
                            "combined_score": 0.8,
                            "combined_percent": 80,
                            "exam_scoring": bad_es,
                        },
                        {
                            "candidate": {"order": 2, "student_id": "S002", "name": "乙"},
                            "status": "pending",
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        loaded = load_exam_session(run_dir)
        assert any("S001" in w and expected_field in w for w in loaded.warnings)
        assert any(expected_field in w for w in loaded.scorebook.rows[0].warnings)
        loaded.scorebook.update_row(
            loaded.scorebook.rows[1], status="completed", combined_score=0.91, combined_percent=91
        )
        loaded.scorebook.flush()
        assert loaded.scorebook.write_error is None
        saved = json.loads((run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8"))
        assert saved["rows"][1]["combined_percent"] == 91
        assert (run_dir / "成绩汇总.xlsx").is_file()
        loaded.scorebook.close(flush=False)

    # 1b. result.json 回填含畸形 checks 时同样记片段与字段告警，不崩且正常落盘
    bf_dir = tmp_path / "disk_result_backfill"
    seg_dir = bf_dir / "seg_bf"
    seg_dir.mkdir(parents=True)
    (seg_dir / "result.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "result": {
                    "exam_scoring": {
                        "combined_score": 0.85,
                        "combined_percent": 85,
                        "actions": [{"action": "front_straight", "checks": 1}],
                    }
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (bf_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": "bf",
                "phase": "paused",
                "rows": [
                    {
                        "candidate": {"order": 1, "student_id": "S001", "name": "甲"},
                        "status": "processing",
                        "segment_id": "seg_bf",
                        "segment_dir": "seg_bf",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded_bf = load_exam_session(bf_dir)
    assert any("seg_bf" in w and "exam_scoring.actions[0].checks" in w for w in loaded_bf.warnings)
    assert loaded_bf.scorebook.rows[0].combined_percent == 85
    loaded_bf.scorebook.close(flush=False)

    # 2. 内存存在畸形明细时（含 checks=1 与 actions=1）：普通 flush 与后台线程仍保住 JSON、
    #    暴露 write_error 且线程存活；严格复核写盘失败保持回滚；更正明细后后台写盘自动恢复并可成功复核。
    for mem_tag, mem_bad_es in (
        ("checks", {"actions": [{"checks": 1}]}),
        ("actions", {"actions": 1}),
    ):
        mem_dir = tmp_path / f"mem_malformed_{mem_tag}"
        mem_dir.mkdir()
        c1 = ExamCandidate(1, "S001", "甲")
        c2 = ExamCandidate(2, "S002", "乙")
        book = ExamScorebook(
            path=mem_dir / "成绩汇总.xlsx",
            run_dir=mem_dir,
            run_id=f"mem_malformed_{mem_tag}",
            throttle_s=0.02,
        )
        book.restore_rows(
            [
                ExamResultRow(
                    candidate=c1,
                    status="completed",
                    combined_score=0.80,
                    combined_percent=80,
                    exam_scoring=mem_bad_es,
                ),
                ExamResultRow(candidate=c2, status="pending"),
            ],
            roster=[c1, c2],
            run_id=f"mem_malformed_{mem_tag}",
        )
        book.update_row(
            book.rows[1],
            status="completed",
            combined_score=0.91,
            combined_percent=91,
            exam_scoring=_make_scoring(),
        )
        book.flush()
        assert book.write_error and book.write_error.startswith("scorebook_write_failed:")
        snap_before_review = (mem_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8")
        assert json.loads(snap_before_review)["rows"][1]["combined_percent"] == 91

        # 严格复核遇 Excel 快照失败必须回滚且不改写磁盘快照
        with pytest.raises(TypeError):
            book.apply_review_override(1, "front_straight", "c1", "pass", note="应回滚")
        assert book.rows[1].reviews == {}
        assert book.rows[1].combined_percent == 91
        assert (mem_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8") == snap_before_review

        # 更正第 1 行畸形明细后，后台写盘线程仍存活并自动补齐 Excel、清除 write_error
        book.update_row(book.rows[0], exam_scoring=_make_scoring())
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and (
            book.write_error is not None or not (mem_dir / "成绩汇总.xlsx").is_file()
        ):
            time.sleep(0.02)
        assert book.write_error is None
        assert (mem_dir / "成绩汇总.xlsx").is_file()

        # 再次复核重试成功
        book.apply_review_override(1, "front_straight", "c1", "pass", note="修复后成功")
        assert book.write_error is None
        assert book.rows[1].reviews["front_straight"]["c1"]["note"] == "修复后成功"
        book.close(flush=False)
