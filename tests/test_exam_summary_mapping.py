# -*- coding: utf-8 -*-
"""考试结果摘要公共字段映射 SSOT 回归：三路一致性、缺值/双向推导、旧格式兼容与导出不变量。"""

from __future__ import annotations

from contextlib import closing, contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openpyxl import load_workbook
import pytest

from core.workflows.exam import (
    EXAM_SESSION_FILENAME,
    EXPORT_HEADERS,
    RULE_SUMMARY_HEADERS,
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    apply_segment_update,
    build_row_report_model,
    load_exam_session,
    save_exam_session,
    write_scorebook_xlsx,
)
from core.workflows.exam.export import row_to_export_values, snapshot_rows_for_xlsx
from core.workflows.exam.records import (
    COMBINED_SCORE_FIELDS,
    EXAM_SUMMARY_SCALAR_FIELDS,
    RULE_SUMMARY_SCALAR_FIELDS,
    ExamScoringSummary,
    apply_exam_scoring_summary,
    build_exam_scoring_row_fields,
    extract_exam_scoring_action_scores,
    extract_exam_summary_scalars,
    resolve_row_combined_percent,
    resolve_row_scoring_summary,
    row_from_dict,
    row_scoring_summary,
    row_to_dict,
)

# fmt: off
_EXPECTED_ROW_JSON_KEYS = [
    "row_id", "candidate", "status", "segment_id", "segment_dir", "front_score",
    "side_score", "combined_score", "combined_percent", "error_code", "error_message",
    "warnings", "action_scores", "called_at", "record_started_at", "record_ended_at",
    "attempt_index", "is_scoring_row", "scoring_mode", "similarity_score", "rule_score",
    "violation_count", "pass_count", "unable_count", "needs_review_count",
    "total_deduction_points", "exam_scoring", "reviews", "front_video_path", "side_video_path",
]
# fmt: on
_CAND = ExamCandidate(1, "S001", "甲")
_CAND_DICT = {"order": 1, "student_id": "S001", "name": "甲"}
_ALIGNMENT_NOTE = "中性对齐备注"
_UNAVAILABLE_REASON = "中性不可用原因"
_HIST_MTIME_NS = 1_577_836_800_000_000_000
_COMBINED_91 = 0.4 * 0.85 + 0.6 * 0.95


def _neutral_check(cid: str, name: str, status: str, deduction: float = 5.0) -> dict[str, Any]:
    is_viol, is_unable = status == "violation", status == "unable"
    return dict(
        check_id=cid,
        name=name,
        standard=f"{name}标准",
        description=f"{name}标准",
        machine_status=status,
        effective_status=status,
        deduction_points=deduction,
        applied_deduction=deduction if is_viol else 0.0,
        needs_review=is_unable,
        skip_reason="insufficient_valid_frames" if is_unable else "",
        reason="未达标" if is_viol else "",
        review=None,
    )


def _neutral_hybrid_scoring(extra_top: dict[str, Any] | None = None) -> dict[str, Any]:
    counts = {"violation_count": 1, "pass_count": 1, "unable_count": 1, "needs_review_count": 1}
    scores = {"similarity_score": 0.85, "rule_score": 0.95, "total_deduction_points": 5.0}
    checks = [
        _neutral_check(cid, name, st)
        for cid, name, st in (
            ("c_viol", "中性违规项", "violation"),
            ("c_pass", "中性通过项", "pass"),
            ("c_unable", "中性无法判定项", "unable"),
        )
    ]
    action = {
        "action": "front_straight",
        "action_label": "前手直拳",
        "stance": "left",
        "final_score": _COMBINED_91,
        "alignment_note": _ALIGNMENT_NOTE,
        "checks": checks,
        **scores,
        **counts,
    }
    payload = {"scoring_mode": "hybrid", "stance": "left", "rule_deductions": {}}
    payload.update(similarity_weight=0.4, rule_weight=0.6, default_deduction=5.0)
    payload.update(effective_similarity_weight=0.4, effective_rule_weight=0.6)
    payload.update(combined_score=_COMBINED_91, combined_percent=91, alignment_note=_ALIGNMENT_NOTE)
    payload.update(actions=[action], **scores, **counts, **(extra_top or {}))
    return payload


def _make_update(segment_id: str, **overrides: Any) -> SimpleNamespace:
    return SimpleNamespace(
        segment_id=segment_id,
        status=overrides.pop("status", "completed"),
        exam_scoring=overrides.pop("exam_scoring", None),
        action_scores=overrides.pop("action_scores", ()),
        combined_percent=overrides.pop("combined_percent", None),
        front_score=overrides.pop("front_score", 0.85),
        side_score=overrides.pop("side_score", 0.85),
        front_video_path=overrides.pop("front_video_path", ""),
        side_video_path=overrides.pop("side_video_path", ""),
        error_code=None,
        message=None,
        **overrides,
    )


def _run_live(update: SimpleNamespace, *, segment_id: str = "seg_1") -> ExamResultRow:
    book = ExamScorebook(path=None)
    try:
        book.load_candidates([_CAND])
        book.bind_segment(book.rows[0], segment_id=segment_id, segment_dir=segment_id)
        row = apply_segment_update(book, update)
        assert row is not None
        return row
    finally:
        book.close(flush=False)


def _completed_row(scoring: dict[str, Any], **extra: Any) -> ExamResultRow:
    return ExamResultRow(
        candidate=_CAND,
        status="completed",
        **{**build_exam_scoring_row_fields(deepcopy(scoring)), **extra},
    )


def _load_via_result_json(
    run_dir: Path,
    result_payload: dict[str, Any],
    *,
    segment_id: str = "seg_1",
    row_status: str = "processing",
    row_extra: dict[str, Any] | None = None,
    extra_rows: list[ExamResultRow] | None = None,
) -> ExamResultRow:
    row = ExamResultRow(
        candidate=_CAND,
        status=row_status,  # type: ignore[arg-type]
        segment_id=segment_id,
        segment_dir=str(run_dir / segment_id),
        **(row_extra or {}),
    )
    with _seeded_book(row, extra_rows=extra_rows, run_id="r_summary", run_dir=run_dir) as book:
        save_exam_session(run_dir, book, phase="finishing", run_id="r_summary")
    seg_dir = run_dir / segment_id
    seg_dir.mkdir(parents=True, exist_ok=True)
    res_json = json.dumps({"status": "completed", "result": result_payload}, ensure_ascii=False)
    (seg_dir / "result.json").write_text(res_json, encoding="utf-8")
    return load_exam_session(run_dir).scorebook.rows[0]


@contextmanager
def _seeded_book(
    row: ExamResultRow,
    *,
    extra_rows: list[ExamResultRow] | None = None,
    run_id: str = "r_rev",
    **kw: Any,
):
    book = ExamScorebook(**{"path": None, **kw})
    try:
        book.restore_rows([row, *(extra_rows or [])], roster=[_CAND], run_id=run_id)
        yield book
    finally:
        book.close(flush=False)


def _read_sheet1(xlsx_path: Path) -> tuple[list[Any], list[list[Any]]]:
    with closing(load_workbook(xlsx_path)) as wb:
        rows = [list(r) for r in wb["成绩汇总"].iter_rows(values_only=True)]
    return rows[0], rows[1:]


def _file_fp(path: Path) -> tuple[str, int]:
    return hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns


def _expected_headers(actions: list[str]) -> list[str]:
    return list(EXPORT_HEADERS) + [f"{name}分" for name in actions] + list(RULE_SUMMARY_HEADERS)


def test_ssot_field_constants_and_three_path_consistency(tmp_path: Path) -> None:
    """T1：同一中性 1-action 摘要经实时/恢复/复核后公共元数据、JSON 键序、Excel 与撤销一致。"""
    assert EXAM_SUMMARY_SCALAR_FIELDS == (*COMBINED_SCORE_FIELDS, *RULE_SUMMARY_SCALAR_FIELDS)
    neutral = _neutral_hybrid_scoring({"future_meta": {"v": 1}})
    row_live = _run_live(_make_update("seg_1", exam_scoring=deepcopy(neutral)))
    row_rec = _load_via_result_json(tmp_path / "rec", {"exam_scoring": deepcopy(neutral)})

    # ③ 复核写回（起始 warnings=[]，先确认原 pass 项，再改判 violation->pass 后撤销复原）
    rev_init = _completed_row(neutral, front_score=0.85, side_score=0.85, warnings=[])
    with _seeded_book(rev_init) as review_book:
        row_rev = review_book.apply_review_override(0, "front_straight", "c_pass", "pass", "维持")
        expected = ExamScoringSummary(_COMBINED_91, 91, "hybrid", 0.85, 0.95, 1, 1, 1, 1, 5.0)
        for tag, r in (("live", row_live), ("rec", row_rec), ("rev", row_rev)):
            assert row_scoring_summary(r) == expected, tag
            assert r.action_scores == {"前手直拳": pytest.approx(0.91)}, tag
            assert r.warnings == [_ALIGNMENT_NOTE] and not hasattr(r, "future_meta"), tag
            dumped = row_to_dict(r)
            assert list(dumped.keys()) == _EXPECTED_ROW_JSON_KEYS and "future_meta" not in dumped
            assert all(dumped[k] == getattr(expected, k) for k in EXAM_SUMMARY_SCALAR_FIELDS)
            rt = row_from_dict(dumped)
            assert row_scoring_summary(rt) == expected and rt.action_scores == r.action_scores
            assert rt.warnings == [_ALIGNMENT_NOTE], tag
            write_scorebook_xlsx(tmp_path / f"{tag}.xlsx", [r])
            headers, body = _read_sheet1(tmp_path / f"{tag}.xlsx")
            assert headers == _expected_headers(["前手直拳"]), tag
            assert type(body[0][4]) is int and body[0][4] == 91 and body[0][17] == 91.0, tag
            assert tuple(body[0][18:]) == ("模板相似度 + 规则扣分", 85.0, 95.0, 5.0, 1, 1, 1, 1)

        changed = review_book.apply_review_override(0, "front_straight", "c_viol", "pass", "改判")
        assert (changed.combined_percent, changed.violation_count, changed.pass_count) == (94, 0, 2)
        assert (
            changed.combined_score == pytest.approx(0.94) and changed.total_deduction_points == 0.0
        )
        reverted = review_book.apply_review_override(0, "front_straight", "c_viol", None, "")
        assert row_scoring_summary(reverted) == expected


@pytest.mark.parametrize(
    ("raw", "exp_score", "exp_pct"),
    [
        ({"combined_score": 0.876}, 0.876, 88),
        ({"combined_percent": 88}, 0.88, 88),
        ({"combined_score": 0.0, "combined_percent": 0}, 0.0, 0),
    ],
)
def test_metadata_only_bidirectional_and_zero_scores(
    tmp_path: Path, raw: dict[str, Any], exp_score: float, exp_pct: int
) -> None:
    """T2①②③：纯元数据单给 score/percent 双向补齐，0 分不被吞为空。"""
    s_api = extract_exam_summary_scalars(raw)
    assert (s_api.combined_score, s_api.combined_percent) == (pytest.approx(exp_score), exp_pct)
    r_live = _run_live(_make_update("seg_1", exam_scoring=deepcopy(raw)))
    r_rec = _load_via_result_json(tmp_path / "rec", {"exam_scoring": deepcopy(raw)})
    r_json = row_from_dict({"candidate": _CAND_DICT, **raw})
    for r in (r_live, r_rec, r_json):
        assert r.combined_score == pytest.approx(exp_score)
        assert r.combined_percent == exp_pct


def test_unavailable_defaults_boundary_validation_and_immutability(tmp_path: Path) -> None:
    """T2④⑤⑥：template_only 显式无分、缺省默认值、越界拒收不回退、脏计数导出与入参不可变。"""
    unavail_act = {
        "action": "front_straight",
        "action_label": "前手直拳",
        "final_score": None,
        "similarity_score": None,
        "similarity_unavailable": True,
    }
    unavail = {
        "scoring_mode": "template_only",
        "combined_score": None,
        "combined_percent": None,
        "similarity_unavailable": True,
        "similarity_unavailable_reason": _UNAVAILABLE_REASON,
        "actions": [unavail_act],
    }
    u_live = _run_live(_make_update("seg_1", exam_scoring=deepcopy(unavail)))
    u_rec = _load_via_result_json(tmp_path / "unavail", {"exam_scoring": deepcopy(unavail)})
    for r in (u_live, u_rec, row_from_dict(row_to_dict(u_rec))):
        assert r.combined_score is None and r.combined_percent is None
        assert _UNAVAILABLE_REASON in r.warnings
    u_xlsx = tmp_path / "unavail.xlsx"
    write_scorebook_xlsx(u_xlsx, [u_rec])
    u_headers, u_body = _read_sheet1(u_xlsx)
    assert u_body[0][4] in (None, "") and u_body[0][u_headers.index("相似度分")] == "无法判定"

    assert extract_exam_summary_scalars({}) == ExamScoringSummary()
    assert resolve_row_combined_percent(ExamResultRow(candidate=_CAND, combined_score=0.756)) == 76
    str_s = extract_exam_summary_scalars(
        dict(
            scoring_mode="hybrid",
            similarity_score="0.75",
            combined_percent="75",
            violation_count="3",
            pass_count=True,
            unable_count=float("nan"),
            needs_review_count=float("inf"),
            total_deduction_points="2.5",
        )
    )
    assert (str_s.similarity_score, str_s.combined_score, str_s.combined_percent) == (
        0.75,
        0.75,
        75,
    )
    assert (str_s.violation_count, str_s.pass_count, str_s.unable_count) == (3, 0, 0)
    assert (str_s.needs_review_count, str_s.total_deduction_points) == (0, pytest.approx(2.5))

    warns: list[str] = []
    bad_raw = {
        "candidate": _CAND_DICT,
        "combined_score": 5.0,
        "similarity_score": 2.0,
        "exam_scoring": {"combined_score": 0.8, "similarity_score": 0.8},
    }
    bad = row_from_dict(bad_raw, warnings=warns)
    assert bad.combined_score is None and bad.similarity_score is None
    assert any("combined_score" in w for w in warns)

    dirty_es = {
        "scoring_mode": "hybrid",
        "violation_count": "bad",
        "pass_count": True,
        "unable_count": -1,
        "needs_review_count": math.inf,
        "total_deduction_points": "oops",
    }
    res = resolve_row_scoring_summary(ExamResultRow(candidate=_CAND, exam_scoring=dirty_es))
    assert (res.violation_count, res.pass_count, res.unable_count) == (0, 0, 0)
    assert (res.needs_review_count, res.total_deduction_points) == (0, 0.0)

    src = _neutral_hybrid_scoring()
    snap_src = deepcopy(src)
    build_exam_scoring_row_fields(src)
    target = ExamResultRow(candidate=_CAND, status="completed", warnings=["已有告警"])
    written = apply_exam_scoring_summary(target, src)
    assert target.combined_percent == 91 and target.warnings == ["已有告警", _ALIGNMENT_NOTE]
    assert written["combined_score"] == pytest.approx(0.91) and src == snap_src


def test_legacy_formats_and_action_key_precedence(tmp_path: Path) -> None:
    """T3①②：旧扁平格式、视频旧路径、动作键优先级/中文回退、状态与双摄分保护。"""
    r_flat = _run_live(
        _make_update(
            "seg_flat",
            combined_percent=84,
            front_video="legacy_front.mp4",
            side_video="legacy_side.mp4",
        ),
        segment_id="seg_flat",
    )
    assert r_flat.combined_percent == 84 and r_flat.combined_score == pytest.approx(0.84)
    assert (r_flat.front_video_path, r_flat.side_video_path) == (
        "legacy_front.mp4",
        "legacy_side.mp4",
    )
    r_pri = _run_live(
        _make_update(
            "seg_pri",
            exam_scoring=_neutral_hybrid_scoring(),
            action_scores=[{"name": "显式拳", "score": 0.92}],
        ),
        segment_id="seg_pri",
    )
    assert r_pri.action_scores == {"显式拳": pytest.approx(0.92)}
    no_label_es = {
        "scoring_mode": "rules_only",
        "combined_score": 0.9,
        "combined_percent": 90,
        "actions": [
            {"action": "front_straight", "final_score": 0.9},
            {"action": "unknown_act_xyz", "final_score": 0.8},
            {"action": "", "action_label": "  ", "final_score": 0.7},
        ],
    }
    r_lbl = _run_live(_make_update("seg_lbl", exam_scoring=no_label_es), segment_id="seg_lbl")
    assert r_lbl.action_scores == {"前手直拳": pytest.approx(0.9)}
    assert extract_exam_scoring_action_scores(no_label_es) == {"前手直拳": pytest.approx(0.9)}

    flat_payload = {
        "combined_percent": 78,
        "action_scores": [{"name": "前手直拳", "score": 0.78}],
        "front_score": 0.66,
        "side_score": 0.67,
    }
    winner = ExamResultRow(
        candidate=_CAND, status="completed", attempt_index=2, combined_percent=95
    )
    r_flat_rec = _load_via_result_json(
        tmp_path / "flat_rec",
        flat_payload,
        row_status="superseded",
        row_extra={"front_score": 0.99, "side_score": 0.98},
        extra_rows=[winner],
    )
    assert r_flat_rec.status == "superseded" and (
        r_flat_rec.front_score,
        r_flat_rec.side_score,
    ) == (0.99, 0.98)
    assert r_flat_rec.combined_percent == 78 and r_flat_rec.combined_score == pytest.approx(0.78)
    assert r_flat_rec.action_scores == {"前手直拳": pytest.approx(0.78)}
    embedded = row_from_dict(
        {"candidate": _CAND_DICT, "status": "completed", "exam_scoring": _neutral_hybrid_scoring()}
    )
    assert (embedded.combined_percent, embedded.scoring_mode, embedded.violation_count) == (
        91,
        "hybrid",
        1,
    )
    assert embedded.action_scores == {"前手直拳": pytest.approx(0.91)}


def test_review_preserves_action_id_keys_and_rolls_back_on_error(tmp_path: Path) -> None:
    """T3③：复核保留历史 action_id 键风格，且写盘抛错时完整回滚内存状态。"""
    id_row = _completed_row(_neutral_hybrid_scoring(), action_scores={"front_straight": 0.91})
    with _seeded_book(id_row, run_id="r_idkey") as id_book:
        id_book.apply_review_override(0, "front_straight", "c_viol", "pass", "改判")
        assert id_row.action_scores == {"front_straight": pytest.approx(0.94)}

    def _fail_write(_path: Path, _rows: list[ExamResultRow]) -> None:
        raise OSError("磁盘模拟故障")

    fail_dir = tmp_path / "rollback"
    fail_dir.mkdir()
    fail_row = _completed_row(_neutral_hybrid_scoring())
    with _seeded_book(
        fail_row,
        run_id="r_rb",
        path=fail_dir / "成绩汇总.xlsx",
        run_dir=fail_dir,
        write_fn=_fail_write,
    ) as fail_book:
        before = (
            row_scoring_summary(fail_row),
            dict(fail_row.action_scores),
            deepcopy(fail_row.reviews),
        )
        with pytest.raises(OSError, match="磁盘模拟故障"):
            fail_book.apply_review_override(0, "front_straight", "c_viol", "pass", "应回滚")
        assert (row_scoring_summary(fail_row), fail_row.action_scores, fail_row.reviews) == before


def test_unknown_fields_html_fallback_and_save_as_isolation(tmp_path: Path) -> None:
    """T4：未知字段抗干扰、无明细 HTML 回退与 PR #138 另存/快照隔离不变量。"""
    extras = {"future_flag": True, "extra_metric": 42}
    r_rec = _load_via_result_json(
        tmp_path / "extra", {"exam_scoring": _neutral_hybrid_scoring(extras)}
    )
    parsed = row_from_dict({**row_to_dict(r_rec), **extras})
    assert not hasattr(parsed, "future_flag") and not hasattr(parsed, "extra_metric")
    assert "future_flag" not in row_to_dict(parsed)

    summary_only = ExamResultRow(
        candidate=_CAND,
        status="completed",
        action_scores={"前手直拳": 0.91},
        exam_scoring=None,
        **ExamScoringSummary(0.91, 91, "hybrid", 0.85, 0.95, 1, 2, 1, 1, 5.0).to_row_fields(),
    )
    ms = build_row_report_model(summary_only).exam_score_summary
    assert ms is not None and (ms.combined_percent, ms.violation_count, ms.pass_count) == (91, 1, 2)
    assert (ms.unable_count, ms.needs_review_count) == (1, 1)
    assert ms.total_deduction_points == pytest.approx(5.0)
    write_scorebook_xlsx(tmp_path / "fallback.xlsx", [summary_only])
    fb_headers, fb_body = _read_sheet1(tmp_path / "fallback.xlsx")
    assert fb_headers == _expected_headers(["前手直拳"])
    assert tuple(fb_body[0][18:]) == ("模板相似度 + 规则扣分", 85.0, 95.0, 5.0, 1, 2, 1, 1)

    run_dir = tmp_path / "save_as_run"
    orig_xlsx, orig_json = run_dir / "成绩汇总.xlsx", run_dir / EXAM_SESSION_FILENAME
    book = ExamScorebook(path=orig_xlsx, run_dir=run_dir, run_id="r_save_as")
    try:
        book.load_candidates([_CAND])
        book.bind_segment(book.rows[0], segment_id="seg_1", segment_dir="seg_1")
        apply_segment_update(book, _make_update("seg_1", exam_scoring=_neutral_hybrid_scoring()))
        book.apply_review_override(0, "front_straight", "c_viol", "pass", "定稿")
        book.strict_flush()
        os.utime(orig_xlsx, ns=(_HIST_MTIME_NS, _HIST_MTIME_NS))
        os.utime(orig_json, ns=(_HIST_MTIME_NS, _HIST_MTIME_NS))
        fps_before = (_file_fp(orig_xlsx), _file_fp(orig_json), book.is_dirty)
        book.export_xlsx(tmp_path / "copy_export.xlsx")
        assert (_file_fp(orig_xlsx), _file_fp(orig_json), book.is_dirty) == fps_before
        copy_headers, copy_body = _read_sheet1(tmp_path / "copy_export.xlsx")
        assert copy_headers == _expected_headers(["前手直拳"]) and copy_body[0][4] == 94

        snap = book.snapshot_xlsx_rows()
        snap[0].combined_percent = 1
        snap[0].warnings.append("污染测试")
        snap[0].action_scores["前手直拳"] = 0.01
        if snap[0].exam_scoring is not None:
            snap[0].exam_scoring["combined_percent"] = 1
        assert book.rows[0].combined_percent == 94 and "污染测试" not in book.rows[0].warnings
        assert book.rows[0].action_scores["前手直拳"] == pytest.approx(0.94)
        assert book.rows[0].exam_scoring is not None
        assert book.rows[0].exam_scoring["combined_percent"] == 94
    finally:
        book.close(flush=False)


def test_row_summary_dirty_boundaries_and_v1_empty_export(tmp_path: Path) -> None:
    """P1-1 回归：es=None/缺键脏值、bool/NaN/Inf/85.7 拦截、v1 8 空列、双向推导与 0 优先级。"""
    dirty_none_kw: dict[str, Any] = dict(
        scoring_mode="hybrid",
        violation_count="bad",
        pass_count=True,
        unable_count=-1,
        needs_review_count=math.inf,
        total_deduction_points="oops",
        combined_percent=True,
    )
    r_dirty = ExamResultRow(candidate=_CAND, status="completed", exam_scoring=None, **dirty_none_kw)
    s_dirty = resolve_row_scoring_summary(r_dirty)
    assert (s_dirty.violation_count, s_dirty.pass_count, s_dirty.unable_count) == (0, 0, 0)
    assert (s_dirty.needs_review_count, s_dirty.total_deduction_points) == (0, 0.0)
    assert s_dirty.combined_percent is None and resolve_row_combined_percent(r_dirty) is None
    ms_dirty = build_row_report_model(r_dirty).exam_score_summary
    assert ms_dirty is not None and ms_dirty.combined_percent is None
    assert (ms_dirty.violation_count, ms_dirty.pass_count, ms_dirty.unable_count) == (0, 0, 0)
    assert (ms_dirty.needs_review_count, ms_dirty.total_deduction_points) == (0, 0.0)

    # snapshot_rows_for_xlsx 不在锁内强转裸 int/float，交由导出统一走边界解析
    snapped = snapshot_rows_for_xlsx([r_dirty])[0]
    assert snapped.violation_count == "bad" and snapped.pass_count is True
    snap_vals = row_to_export_values(snapped, include_rule_summary=True)
    assert snap_vals[4] == "" and tuple(snap_vals[17:]) == (
        "模板相似度 + 规则扣分",
        "",
        "",
        0.0,
        0,
        0,
        0,
        0,
    )

    # exam_scoring 为 Mapping 但缺键回退至行级脏值时，仍拦截 bool/脏串/NaN
    missing_kw: dict[str, Any] = dict(
        scoring_mode="   ",
        violation_count="bad",
        pass_count=True,
        unable_count=math.nan,
        needs_review_count=True,
        total_deduction_points="oops",
        combined_percent=True,
        exam_scoring={"scoring_mode": " hybrid "},
    )
    s_missing = resolve_row_scoring_summary(
        ExamResultRow(candidate=_CAND, status="completed", **missing_kw)
    )
    assert s_missing.scoring_mode == "hybrid" and s_missing.combined_percent is None
    assert (s_missing.violation_count, s_missing.pass_count, s_missing.unable_count) == (0, 0, 0)
    assert (s_missing.needs_review_count, s_missing.total_deduction_points) == (0, 0.0)

    # bool 计分模式与空白 scoring_mode + exam_scoring=None 导出保持 v1 8 空列
    bool_mode_kw: dict[str, Any] = {"scoring_mode": True, "exam_scoring": None}
    r_bool_mode = ExamResultRow(candidate=_CAND, status="completed", **bool_mode_kw)
    assert resolve_row_scoring_summary(r_bool_mode).scoring_mode == ""
    ms_bool_mode = build_row_report_model(r_bool_mode).exam_score_summary
    assert ms_bool_mode is not None and ms_bool_mode.scoring_mode == "template_only"
    r_ws = ExamResultRow(
        candidate=_CAND,
        status="completed",
        scoring_mode="   ",
        combined_score=0.85,
        combined_percent=None,
        exam_scoring=None,
    )
    assert resolve_row_scoring_summary(r_ws).scoring_mode == ""
    assert resolve_row_scoring_summary(r_ws).combined_percent == 85
    assert row_to_export_values(r_ws, include_rule_summary=True)[17:] == [""] * 8
    v1_xlsx = tmp_path / "v1_ws.xlsx"
    write_scorebook_xlsx(v1_xlsx, [r_ws])
    v1_headers, v1_body = _read_sheet1(v1_xlsx)
    assert v1_headers == _expected_headers([])
    assert type(v1_body[0][4]) is int and v1_body[0][4] == 85
    assert all(cell in (None, "") for cell in v1_body[0][17:])

    # es=None 与 es={} 双向推导一致、0.975->98 舍入、双在高精度 (0.854, 85) 不覆盖
    for es in (None, {}):
        s_from_score = resolve_row_scoring_summary(
            ExamResultRow(
                candidate=_CAND,
                status="completed",
                combined_score=0.85,
                combined_percent=None,
                exam_scoring=es,
            )
        )
        assert (s_from_score.combined_score, s_from_score.combined_percent) == (0.85, 85)
        s_from_pct = resolve_row_scoring_summary(
            ExamResultRow(
                candidate=_CAND,
                status="completed",
                combined_score=None,
                combined_percent=85,
                exam_scoring=es,
            )
        )
        assert (s_from_pct.combined_score, s_from_pct.combined_percent) == (0.85, 85)
        s_pair = resolve_row_scoring_summary(
            ExamResultRow(
                candidate=_CAND,
                status="completed",
                combined_score=0.854,
                combined_percent=85,
                exam_scoring=es,
            )
        )
        assert (s_pair.combined_score, s_pair.combined_percent) == (pytest.approx(0.854), 85)
    r_975 = ExamResultRow(candidate=_CAND, combined_score=0.975, combined_percent=None)
    assert resolve_row_combined_percent(r_975) == 98
    assert resolve_row_scoring_summary(r_975).combined_percent == 98

    # NaN / Inf / 非整数 85.7 / bool 拦截（不崩溃、不截断、不误转 1）
    for raw_pct, raw_comb, expected_pct in (
        (85.7, None, None),
        (85.7, 0.72, 72),
        (True, 0.72, 72),
        (float("nan"), None, None),
        (float("inf"), None, None),
        (None, float("nan"), None),
        (None, float("inf"), None),
        (None, True, None),
    ):
        edge_kw: dict[str, Any] = {"combined_percent": raw_pct, "combined_score": raw_comb}
        r_edge = ExamResultRow(candidate=_CAND, status="completed", **edge_kw)
        assert resolve_row_combined_percent(r_edge) == expected_pct
        assert resolve_row_scoring_summary(r_edge).combined_percent == expected_pct

    # 主映射显式 0 / 0.0 不被非零 fallback 覆盖
    zero_primary = {
        "combined_score": 0.0,
        "combined_percent": 0,
        "similarity_score": 0.0,
        "rule_score": 0.0,
        "violation_count": 0,
        "pass_count": 0,
        "unable_count": 0,
        "needs_review_count": 0,
        "total_deduction_points": 0.0,
    }
    nonzero_fb = {
        "combined_score": 0.9,
        "combined_percent": 90,
        "similarity_score": 0.8,
        "rule_score": 0.95,
        "violation_count": 3,
        "pass_count": 4,
        "unable_count": 2,
        "needs_review_count": 1,
        "total_deduction_points": 12.5,
    }
    s_zero = extract_exam_summary_scalars(zero_primary, fallback=nonzero_fb)
    assert s_zero == ExamScoringSummary(0.0, 0, "", 0.0, 0.0, 0, 0, 0, 0, 0.0)
    r_zero = resolve_row_scoring_summary(
        ExamResultRow(
            candidate=_CAND,
            status="completed",
            similarity_score=0.0,
            rule_score=0.0,
            exam_scoring={"similarity_score": 0.8, "rule_score": 0.95, "pass_count": 0},
            pass_count=5,
        )
    )
    assert (r_zero.similarity_score, r_zero.rule_score, r_zero.pass_count) == (0.0, 0.0, 0)
