# -*- coding: utf-8 -*-
"""考试场次持久化与历史场次扫描：``exam_session.json`` 原子保存、恢复续考、``result.json`` 回填与降级加载。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Any

from core.evaluation import ACTIONS, ExamScoringConfig, recalculate_exam_scores
from core.media.segment_layout import SegmentLayout
from core.workflows.exam.boundary import (
    collect_similarity_warnings,
    extract_action_scores,
    is_explicit_unavailable_actions,
    is_explicit_unavailable_exam_scoring,
    merge_unique_warnings,
    parse_finite_float,
    parse_finite_int,
    parse_unit_score,
    relocate_exam_segment_dir,
    relocate_exam_video_path,
    resolve_exam_score_pair,
    safe_seq,
    safe_seq_checked,
    sanitize_session_config,
)
from core.workflows.exam.records import (
    EXAM_SESSION_FILENAME,
    ExamCandidate,
    ExamResultRow,
    build_session_snapshot,
    candidate_from_dict,
    exam_config_from_dict,
    exam_config_to_dict,
    row_from_dict,
    write_session_snapshot,
)
from core.workflows.exam.scorebook import ExamScorebook
from core.workflows.exam.xlsx_recovery import recover_rows_from_xlsx

_logger = logging.getLogger(__name__)


@dataclass
class LoadedExamSession:
    """从历史场次目录恢复的考试上下文，可直接用于界面复核或断点续考。"""

    run_dir: Path
    run_id: str
    phase: str
    scorebook: ExamScorebook
    exam_config: ExamScoringConfig | None
    roster: list[ExamCandidate]
    pending_queue: list[ExamCandidate]
    can_resume: bool
    session_config: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExamSessionSummary:
    """历史考试场次摘要（供历史场次列表展示与选择续考/复核）。"""

    run_dir: Path
    run_id: str
    updated_at: str
    created_at: str
    phase: str
    scoring_mode: str
    action_count: int
    actions: tuple[str, ...]
    completed_count: int
    total_count: int
    pending_count: int
    can_resume: bool
    has_session_file: bool = True
    has_scorebook: bool = False
    mtime: float = 0.0


def save_exam_session(
    run_dir: Path | str,
    scorebook: ExamScorebook,
    *,
    phase: str = "",
    pending_queue: Iterable[ExamCandidate] = (),
    exam_config: ExamScoringConfig | Mapping[str, Any] | None = None,
    run_id: str = "",
    session_config: Mapping[str, Any] | None = None,
    overwrite_degraded: bool = False,
) -> Path:
    """原子保存考试场次到 ``<run_dir>/exam_session.json``（``schemaVersion=1``），透传时间戳与节拍配置。"""
    target_dir = Path(run_dir)
    if hasattr(scorebook, "save_session"):
        saved = scorebook.save_session(
            phase=phase,
            pending_queue=pending_queue,
            exam_config=exam_config if exam_config is not None else scorebook.exam_config,
            session_config=session_config,
            run_id=run_id or scorebook.run_id,
            run_dir=target_dir,
            overwrite_degraded=overwrite_degraded,
        )
        return saved if saved is not None else (target_dir / EXAM_SESSION_FILENAME)
    resolved_cfg = exam_config if exam_config is not None else scorebook.exam_config
    payload = build_session_snapshot(
        target_dir,
        scorebook.rows,
        roster=scorebook.roster,
        exam_config=resolved_cfg,
        phase=phase or scorebook.session_phase,
        pending_queue=list(pending_queue),
        run_id=run_id or scorebook.run_id,
        created_at=getattr(scorebook, "created_at", ""),
        session_config=(
            session_config
            if session_config is not None
            else getattr(scorebook, "session_config", None)
        ),
    )
    return write_session_snapshot(target_dir, payload)


def _locate_result_json(row: ExamResultRow, run_dir: Path) -> Path | None:
    if row.segment_dir:
        seg_dir = Path(row.segment_dir)
        if not seg_dir.is_symlink():
            res = seg_dir / "result.json"
            if res.is_file() and not res.is_symlink():
                return res
        found = SegmentLayout.resolve_contained(run_dir, seg_dir.name, "result.json")
        if found is not None:
            return found
    if row.segment_id:
        found = SegmentLayout.resolve_contained(run_dir, row.segment_id, "result.json")
        if found is not None:
            return found
    return None


def _reapply_saved_reviews(row: ExamResultRow, scoring_dict: dict[str, Any]) -> dict[str, Any]:
    actions = safe_seq(scoring_dict.get("actions"))
    if not row.reviews or not actions:
        return scoring_dict
    sim_w = parse_finite_float(scoring_dict.get("similarity_weight"), min_val=0.0)
    rule_w = parse_finite_float(scoring_dict.get("rule_weight"), min_val=0.0)
    def_ded = parse_finite_float(scoring_dict.get("default_deduction"), min_val=0.0, max_val=100.0)
    updated = recalculate_exam_scores(
        actions,
        scoring_mode=str(scoring_dict.get("scoring_mode") or "hybrid"),  # type: ignore[arg-type]
        similarity_weight=0.4 if sim_w is None else sim_w,
        rule_weight=0.6 if rule_w is None else rule_w,
        default_deduction=5.0 if def_ded is None else def_ded,
        rule_deductions=scoring_dict.get("rule_deductions"),
        reviews=row.reviews,
        stance=str(scoring_dict.get("stance") or "left"),
    )
    for key, val in scoring_dict.items():
        if key not in updated:
            updated[key] = deepcopy(val)
    return updated


def _apply_completed_result_json(
    row: ExamResultRow,
    result: Mapping[str, Any],
    *,
    warnings: list[str] | None = None,
) -> None:
    tag = f"片段 {row.segment_id or row.row_id} result.json"
    raw_es = result.get("exam_scoring")
    if isinstance(raw_es, Mapping):
        scoring_dict = _reapply_saved_reviews(row, deepcopy(dict(raw_es)))
        comb, pct, ok = resolve_exam_score_pair(
            scoring_dict.get("combined_score"),
            scoring_dict.get("combined_percent"),
            label=tag,
            allow_unavailable=is_explicit_unavailable_exam_scoring(scoring_dict),
            warnings=warnings,
        )
        if not ok:
            return
        scoring_dict["combined_score"], scoring_dict["combined_percent"] = comb, pct
        row.exam_scoring = scoring_dict
        row.scoring_mode = str(scoring_dict.get("scoring_mode") or "")
        row.similarity_score = parse_unit_score(scoring_dict.get("similarity_score"))
        row.rule_score = parse_unit_score(scoring_dict.get("rule_score"))
        row.combined_score, row.combined_percent = comb, pct
        for attr in ("violation_count", "pass_count", "unable_count", "needs_review_count"):
            setattr(row, attr, parse_finite_int(scoring_dict.get(attr), min_val=0) or 0)
        row.total_deduction_points = (
            parse_finite_float(scoring_dict.get("total_deduction_points"), min_val=0.0) or 0.0
        )
        row.action_scores = extract_action_scores(
            scoring_dict.get("actions"), action_labels=ACTIONS, score_key="final_score"
        )
        row.warnings = collect_similarity_warnings(scoring_dict, row.warnings)
    else:
        all_unavail, unavail_reasons = is_explicit_unavailable_actions(
            result.get("action_scores"), result
        )
        comb, pct, ok = resolve_exam_score_pair(
            result.get("combined_score"),
            result.get("combined_percent"),
            label=tag,
            allow_unavailable=all_unavail,
            derive_percent=False,
            warnings=warnings,
        )
        if not ok:
            return
        if pct is not None or all_unavail:
            row.combined_percent = pct
        row.combined_score = comb
        if not row.action_scores:
            row.action_scores = extract_action_scores(
                result.get("action_scores"), score_key="score"
            )
        if unavail_reasons:
            row.warnings = merge_unique_warnings(row.warnings, unavail_reasons)
    if row.front_score is None:
        row.front_score = parse_unit_score(result.get("front_score"))
    if row.side_score is None:
        row.side_score = parse_unit_score(result.get("side_score"))
    if row.status in {"pending", "recording", "processing"}:
        row.status = "completed"
        row.error_code = None
        row.error_message = None


def _backfill_row_from_result(
    row: ExamResultRow, run_dir: Path, warnings: list[str] | None = None
) -> None:
    relocated_seg = relocate_exam_segment_dir(
        row.segment_dir, segment_id=row.segment_id, run_dir=run_dir
    )
    if relocated_seg is not None or row.segment_dir is not None:
        row.segment_dir = relocated_seg

    res_path = _locate_result_json(row, run_dir)
    if res_path is not None:
        if not row.segment_dir or not Path(row.segment_dir).is_dir():
            row.segment_dir = str(res_path.parent)
        try:
            payload = json.loads(res_path.read_text(encoding="utf-8-sig"))
            if isinstance(payload, Mapping):
                result = payload.get("result") if isinstance(payload.get("result"), Mapping) else {}
                front_vp = str(
                    result.get("front_video_path") or payload.get("front_video_path") or ""
                )
                side_vp = str(result.get("side_video_path") or payload.get("side_video_path") or "")
                if front_vp and not row.front_video_path:
                    row.front_video_path = front_vp
                if side_vp and not row.side_video_path:
                    row.side_video_path = side_vp
                res_status = str(payload.get("status") or "")
                if res_status == "completed" and (
                    row.status in {"pending", "recording", "processing"} or row.exam_scoring is None
                ):
                    _apply_completed_result_json(row, result, warnings=warnings)
                elif res_status in {"failed", "skipped", "cancelled"} and row.status in {
                    "pending",
                    "recording",
                    "processing",
                }:
                    row.status = res_status  # type: ignore[assignment]
                    err = payload.get("error") if isinstance(payload.get("error"), Mapping) else {}
                    row.error_code = str(err.get("code") or "") or row.error_code
                    row.error_message = str(err.get("message") or "") or row.error_message
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            if warnings is not None:
                warnings.append(f"片段 {row.segment_id or row.row_id} 回填失败，已忽略：{exc}")

    if row.front_video_path:
        row.front_video_path = relocate_exam_video_path(
            row.front_video_path,
            run_dir=run_dir,
            segment_dir=row.segment_dir,
            segment_id=row.segment_id,
        )
    if row.side_video_path:
        row.side_video_path = relocate_exam_video_path(
            row.side_video_path,
            run_dir=run_dir,
            segment_dir=row.segment_dir,
            segment_id=row.segment_id,
        )


def _recover_rows_from_xlsx(xlsx_path: Path, warnings: list[str]) -> list[ExamResultRow]:
    return recover_rows_from_xlsx(xlsx_path, warnings)


def _resolve_session_target(run_dir_or_file: Path | str) -> tuple[Path, Path]:
    target = Path(run_dir_or_file)
    if target.is_file() or target.suffix.lower() in {".json", ".xlsx"}:
        run_dir = target.parent
        session_file = (
            target if target.suffix.lower() == ".json" else run_dir / EXAM_SESSION_FILENAME
        )
        return run_dir, session_file
    return target, target / EXAM_SESSION_FILENAME


def _parse_exam_config_safe(
    raw: Any, warnings: list[str]
) -> tuple[ExamScoringConfig | None, dict[str, Any] | None]:
    if not isinstance(raw, Mapping):
        return None, None
    try:
        cfg_dict = exam_config_to_dict(raw)
        return exam_config_from_dict(raw), cfg_dict
    except (TypeError, ValueError) as exc:
        warnings.append(f"exam_config 解析失败，已忽略：{exc}")
        return None, None


def _parse_roster_and_rows(
    data: Mapping[str, Any], run_dir: Path, warnings: list[str]
) -> tuple[list[ExamCandidate], list[ExamResultRow], bool]:
    roster: list[ExamCandidate] = []
    raw_roster, _ = safe_seq_checked(data.get("roster"), field_name="roster", warnings=warnings)
    for raw_c in raw_roster:
        try:
            roster.append(candidate_from_dict(raw_c))
        except (TypeError, ValueError) as exc:
            warnings.append(f"名单项解析失败，已跳过：{exc}")
    rows: list[ExamResultRow] = []
    raw_rows, rows_ok = safe_seq_checked(data.get("rows"), field_name="rows", warnings=warnings)
    row_parse_failed = not rows_ok
    for raw_r in raw_rows:
        try:
            row = row_from_dict(raw_r, warnings=warnings)
        except (TypeError, ValueError, OverflowError) as exc:
            row_parse_failed = True
            warnings.append(f"成绩行解析失败，已跳过：{exc}")
            continue
        _backfill_row_from_result(row, run_dir, warnings)
        rows.append(row)
    return roster, rows, row_parse_failed


def _infer_phase(has_pending: bool, has_rows: bool) -> str:
    if has_pending:
        return "ready"
    if has_rows:
        return "completed"
    return "idle"


def _read_session_file(session_file: Path, warnings: list[str]) -> Mapping[str, Any] | None:
    if not session_file.is_file():
        warnings.append(f"缺少场次快照文件 {session_file.name}，已尝试降级加载")
        return None
    try:
        parsed = json.loads(session_file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        warnings.append(f"exam_session.json 读取/解析失败，已降级加载：{exc}")
        return None
    if not isinstance(parsed, Mapping):
        warnings.append("exam_session.json 顶层不是 JSON 对象，已降级加载")
        return None
    sv = parsed.get("schemaVersion")
    if sv is not None and (isinstance(sv, bool) or sv != 1):
        warnings.append(f"未知 schemaVersion={sv!r}，按 v1 尝试读取")
    return parsed


def load_exam_session(run_dir_or_file: Path | str) -> LoadedExamSession:
    """加载场次目录或 ``exam_session.json``，回填缺失证据，缺文件或损坏时清晰降级不崩。"""
    run_dir, session_file = _resolve_session_target(run_dir_or_file)
    warnings: list[str] = []
    data = _read_session_file(session_file, warnings)

    run_id = run_dir.name.removeprefix("exam_")
    phase = ""
    created_at = ""
    updated_at = ""
    session_cfg: dict[str, Any] = {}
    exam_config: ExamScoringConfig | None = None
    raw_cfg: dict[str, Any] | None = None
    roster: list[ExamCandidate] = []
    rows: list[ExamResultRow] = []
    raw_pending: list[ExamCandidate] = []
    rows_degraded = False

    if data is not None:
        run_id = str(data.get("run_id") or run_id)
        phase = str(data.get("phase") or "")
        created_at = str(data.get("created_at") or "")
        updated_at = str(data.get("updated_at") or "")
        session_cfg = sanitize_session_config(data.get("session_config"), warnings=warnings)
        exam_config, raw_cfg = _parse_exam_config_safe(data.get("exam_config"), warnings)
        roster, rows, rows_degraded = _parse_roster_and_rows(data, run_dir, warnings)
        raw_pending_seq, _ = safe_seq_checked(
            data.get("pending_queue"), field_name="pending_queue", warnings=warnings
        )
        for raw_p in raw_pending_seq:
            try:
                raw_pending.append(candidate_from_dict(raw_p))
            except (TypeError, ValueError):
                continue

    if not rows:
        rows = _recover_rows_from_xlsx(run_dir / "成绩汇总.xlsx", warnings)
        for row in rows:
            _backfill_row_from_result(row, run_dir, warnings)
    if not roster and rows:
        seen_ids: set[str] = set()
        for row in rows:
            if row.candidate.student_id not in seen_ids:
                seen_ids.add(row.candidate.student_id)
                roster.append(row.candidate)

    degraded_snapshot = session_file.is_file() and (data is None or rows_degraded)
    has_dir = run_dir.is_dir()
    scorebook = ExamScorebook(
        path=(run_dir / "成绩汇总.xlsx") if has_dir else None,
        run_dir=run_dir if has_dir else None,
        exam_config=raw_cfg,
        roster=roster,
        run_id=run_id,
        session_phase=phase,
        created_at=created_at,
        session_config=session_cfg,
        degraded_snapshot=degraded_snapshot,
    )
    scorebook.restore_rows(
        rows,
        roster=roster,
        exam_config=raw_cfg,
        run_id=run_id,
        session_phase=phase,
        created_at=created_at,
        session_config=session_cfg,
        degraded_snapshot=degraded_snapshot,
    )
    pending_queue = scorebook.pending_candidates() if rows else raw_pending
    if not phase:
        phase = _infer_phase(bool(pending_queue), bool(rows))
    can_resume = bool(pending_queue)
    return LoadedExamSession(
        run_dir=run_dir,
        run_id=run_id,
        phase=phase,
        scorebook=scorebook,
        exam_config=exam_config,
        roster=list(scorebook.roster),
        pending_queue=list(pending_queue),
        can_resume=can_resume,
        session_config=session_cfg,
        created_at=created_at,
        updated_at=updated_at,
        warnings=warnings,
    )


def _summary_from_json(
    entry: Path,
    data: Mapping[str, Any],
    run_id: str,
    xlsx_file: Path,
    mtime: float,
    mtime_ns: int,
) -> tuple[tuple[int, str, str], ExamSessionSummary]:
    run_id = str(data.get("run_id") or run_id)
    updated_at = str(data.get("updated_at") or data.get("created_at") or "")
    created_at = str(data.get("created_at") or "")
    phase = str(data.get("phase") or "")
    raw_cfg = data.get("exam_config") if isinstance(data.get("exam_config"), Mapping) else {}
    actions = tuple(str(a) for a in safe_seq(raw_cfg.get("actions")) if str(a).strip())
    scoring_mode = str(raw_cfg.get("scoring_mode") or "")
    raw_rows = [r for r in safe_seq(data.get("rows")) if isinstance(r, Mapping)]
    raw_roster = [c for c in safe_seq(data.get("roster")) if isinstance(c, Mapping)]
    roster_sids = {
        str(c.get("student_id") or "").strip()
        for c in raw_roster
        if str(c.get("student_id") or "").strip()
    }
    sids: set[str] = set()
    completed_sids: set[str] = set()
    pending_count = 0
    for raw_r in raw_rows:
        cand = raw_r.get("candidate") if isinstance(raw_r.get("candidate"), Mapping) else {}
        sid = str(cand.get("student_id") or "").strip()
        if sid:
            sids.add(sid)
        st = str(raw_r.get("status") or "pending")
        if st == "completed" and sid:
            completed_sids.add(sid)
        if st in {"pending", "recording", "processing"}:
            pending_count += 1
        if not scoring_mode and raw_r.get("scoring_mode"):
            scoring_mode = str(raw_r.get("scoring_mode") or "")
    if roster_sids:
        total_count = len(roster_sids)
    elif raw_roster:
        total_count = len(raw_roster)
    else:
        total_count = len(sids)
    completed_count = len(completed_sids)
    if not phase:
        phase = _infer_phase(pending_count > 0, bool(raw_rows))
    summary = ExamSessionSummary(
        run_dir=entry,
        run_id=run_id,
        updated_at=updated_at,
        created_at=created_at,
        phase=phase,
        scoring_mode=scoring_mode,
        action_count=len(actions),
        actions=actions,
        completed_count=completed_count,
        total_count=total_count,
        pending_count=pending_count,
        can_resume=pending_count > 0,
        has_session_file=True,
        has_scorebook=xlsx_file.is_file(),
        mtime=mtime,
    )
    return (mtime_ns, updated_at, entry.name), summary


def _summarize_session_dir(entry: Path) -> tuple[tuple[int, str, str], ExamSessionSummary]:
    session_file = entry / EXAM_SESSION_FILENAME
    xlsx_file = entry / "成绩汇总.xlsx"
    run_id = entry.name.removeprefix("exam_")
    try:
        entry_stat = entry.stat()
        mtime = float(entry_stat.st_mtime)
        mtime_ns = int(entry_stat.st_mtime_ns)
    except OSError:
        mtime, mtime_ns = 0.0, 0

    data: Mapping[str, Any] | None = None
    has_session = session_file.is_file()
    if has_session:
        try:
            s_stat = session_file.stat()
            mtime = max(mtime, float(s_stat.st_mtime))
            mtime_ns = max(mtime_ns, int(s_stat.st_mtime_ns))
            parsed = json.loads(session_file.read_text(encoding="utf-8-sig"))
            if isinstance(parsed, Mapping):
                data = parsed
        except (OSError, ValueError):
            data = None

    if data is not None:
        return _summary_from_json(entry, data, run_id, xlsx_file, mtime, mtime_ns)

    warnings: list[str] = []
    recovered = _recover_rows_from_xlsx(xlsx_file, warnings) if xlsx_file.is_file() else []
    completed_sids = {r.candidate.student_id for r in recovered if r.status == "completed"}
    total_sids = {r.candidate.student_id for r in recovered}
    pending_count = sum(1 for r in recovered if r.status in {"pending", "recording", "processing"})
    summary = ExamSessionSummary(
        run_dir=entry,
        run_id=run_id,
        updated_at="",
        created_at="",
        phase=_infer_phase(pending_count > 0, bool(recovered)),
        scoring_mode="",
        action_count=0,
        actions=(),
        completed_count=len(completed_sids),
        total_count=len(total_sids),
        pending_count=pending_count,
        can_resume=False,
        has_session_file=has_session,
        has_scorebook=xlsx_file.is_file(),
        mtime=mtime,
    )
    return (mtime_ns, "", entry.name), summary


def summarize_exam_session(run_dir: Path | str) -> ExamSessionSummary:
    """读取单个历史考试场次目录并返回标准摘要 ``ExamSessionSummary``（兼容 BOM 与旧 xlsx 目录）。"""
    return _summarize_session_dir(Path(run_dir))[1]


def list_exam_sessions(record_dir: Path | str) -> list[ExamSessionSummary]:
    """扫描 ``record_dir`` 下的 ``exam_*`` 历史场次目录，按修改时间倒序返回场次摘要。"""
    root = Path(record_dir)
    if not root.is_dir():
        return []
    items: list[tuple[tuple[int, str, str], ExamSessionSummary]] = []
    for entry in root.iterdir():
        if not entry.is_dir() or not entry.name.startswith("exam_"):
            continue
        items.append(_summarize_session_dir(entry))
    items.sort(key=lambda pair: pair[0], reverse=True)
    return [summary for _, summary in items]
