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
) -> Path:
    """原子保存考试场次到 ``<run_dir>/exam_session.json``（``schemaVersion=1``）。"""
    target_dir = Path(run_dir)
    resolved_cfg = exam_config if exam_config is not None else scorebook.exam_config
    payload = build_session_snapshot(
        target_dir,
        scorebook.rows,
        roster=scorebook.roster,
        exam_config=resolved_cfg,
        phase=phase or scorebook.session_phase,
        pending_queue=list(pending_queue),
        run_id=run_id or scorebook.run_id,
        session_config=session_config,
    )
    return write_session_snapshot(target_dir, payload)


def _locate_result_json(row: ExamResultRow, run_dir: Path) -> Path | None:
    candidates: list[Path] = []
    if row.segment_dir:
        seg_dir = Path(row.segment_dir)
        candidates.append(seg_dir / "result.json")
        candidates.append(run_dir / seg_dir.name / "result.json")
    if row.segment_id:
        candidates.append(run_dir / row.segment_id / "result.json")
    for path in candidates:
        if path.is_file():
            return path
    return None


def _reapply_saved_reviews(row: ExamResultRow, scoring_dict: dict[str, Any]) -> dict[str, Any]:
    if not row.reviews:
        return scoring_dict
    return recalculate_exam_scores(
        scoring_dict["actions"],
        scoring_mode=str(scoring_dict.get("scoring_mode") or "hybrid"),  # type: ignore[arg-type]
        similarity_weight=float(scoring_dict.get("similarity_weight", 0.4)),
        rule_weight=float(scoring_dict.get("rule_weight", 0.6)),
        default_deduction=float(scoring_dict.get("default_deduction", 5.0)),
        rule_deductions=scoring_dict.get("rule_deductions"),
        reviews=row.reviews,
        stance=str(scoring_dict.get("stance") or "left"),
    )


def _apply_completed_result_json(
    row: ExamResultRow, payload: Mapping[str, Any], result: Mapping[str, Any]
) -> None:
    raw_es = result.get("exam_scoring")
    if isinstance(raw_es, Mapping):
        scoring_dict = _reapply_saved_reviews(row, deepcopy(dict(raw_es)))
        row.exam_scoring = scoring_dict
        row.scoring_mode = str(scoring_dict.get("scoring_mode") or "")
        row.similarity_score = (
            float(scoring_dict["similarity_score"])
            if scoring_dict.get("similarity_score") is not None
            else None
        )
        row.rule_score = (
            float(scoring_dict["rule_score"])
            if scoring_dict.get("rule_score") is not None
            else None
        )
        row.combined_score = float(scoring_dict.get("combined_score") or 0.0)
        row.combined_percent = int(
            scoring_dict.get("combined_percent")
            if scoring_dict.get("combined_percent") is not None
            else round(row.combined_score * 100.0)
        )
        row.violation_count = int(scoring_dict.get("violation_count") or 0)
        row.pass_count = int(scoring_dict.get("pass_count") or 0)
        row.unable_count = int(scoring_dict.get("unable_count") or 0)
        row.needs_review_count = int(scoring_dict.get("needs_review_count") or 0)
        row.total_deduction_points = float(scoring_dict.get("total_deduction_points") or 0.0)
        row.action_scores = {
            str(a.get("action_label") or ACTIONS.get(str(a.get("action") or ""), "")): float(
                a["final_score"]
            )
            for a in (scoring_dict.get("actions") or ())
            if isinstance(a, Mapping) and a.get("final_score") is not None
        }
    else:
        if result.get("combined_percent") is not None:
            row.combined_percent = int(result["combined_percent"])
        if result.get("combined_score") is not None:
            row.combined_score = float(result["combined_score"])
        elif row.combined_percent is not None:
            row.combined_score = float(row.combined_percent) / 100.0
        if not row.action_scores and isinstance(result.get("action_scores"), list):
            row.action_scores = {
                str(d["name"]): float(d.get("score") or 0.0)
                for d in result["action_scores"]
                if isinstance(d, Mapping) and d.get("name")
            }
    if row.front_score is None and result.get("front_score") is not None:
        row.front_score = float(result["front_score"])
    if row.side_score is None and result.get("side_score") is not None:
        row.side_score = float(result["side_score"])
    if row.status in {"pending", "recording", "processing"}:
        row.status = "completed"
        row.error_code = None
        row.error_message = None


def _backfill_row_from_result(row: ExamResultRow, run_dir: Path) -> None:
    res_path = _locate_result_json(row, run_dir)
    if res_path is None:
        return
    try:
        payload = json.loads(res_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return
    if not isinstance(payload, Mapping):
        return
    result = payload.get("result") if isinstance(payload.get("result"), Mapping) else {}
    front_vp = str(result.get("front_video_path") or payload.get("front_video_path") or "")
    side_vp = str(result.get("side_video_path") or payload.get("side_video_path") or "")
    if front_vp and not row.front_video_path:
        row.front_video_path = front_vp
    if side_vp and not row.side_video_path:
        row.side_video_path = side_vp

    res_status = str(payload.get("status") or "")
    if res_status == "completed" and (
        row.status in {"pending", "recording", "processing"} or row.exam_scoring is None
    ):
        _apply_completed_result_json(row, payload, result)
    elif res_status in {"failed", "skipped", "cancelled"} and row.status in {
        "pending",
        "recording",
        "processing",
    }:
        row.status = res_status  # type: ignore[assignment]
        err = payload.get("error") if isinstance(payload.get("error"), Mapping) else {}
        row.error_code = str(err.get("code") or "") or row.error_code
        row.error_message = str(err.get("message") or "") or row.error_message


def _recover_rows_from_xlsx(xlsx_path: Path, warnings: list[str]) -> list[ExamResultRow]:
    if not xlsx_path.is_file():
        return []
    try:
        from openpyxl import load_workbook

        wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    except Exception as exc:
        warnings.append(f"成绩汇总 Excel 降级读取失败：{exc}")
        return []
    try:
        ws = wb[wb.sheetnames[0]]
        it = ws.iter_rows(values_only=True)
        headers = [str(v or "").strip() for v in next(it, ())]
        idx = {name: i for i, name in enumerate(headers) if name}
        if not {"序号", "学号", "姓名"} <= set(idx):
            return []
        recovered: list[ExamResultRow] = []
        for values in it:
            if not values or all(v is None or str(v).strip() == "" for v in values):
                continue
            sid = str(values[idx["学号"]] or "").strip()
            name = str(values[idx["姓名"]] or "").strip()
            if not sid or not name:
                continue
            order_raw = values[idx["序号"]]
            order = int(order_raw) if order_raw is not None else len(recovered) + 1
            cand = ExamCandidate(
                order=order,
                student_id=sid,
                name=name,
                class_name=str(values[idx["班级"]] or "") if "班级" in idx else "",
                note=str(values[idx["备注"]] or "") if "备注" in idx else "",
            )
            status_val = str(values[idx["状态"]] or "pending") if "状态" in idx else "pending"
            if status_val not in {
                "pending",
                "recording",
                "processing",
                "completed",
                "failed",
                "skipped",
                "superseded",
                "cancelled",
            }:
                status_val = "pending"
            pct_raw = values[idx["综合分"]] if "综合分" in idx else None
            pct = int(pct_raw) if isinstance(pct_raw, (int, float)) else None
            seg_id = str(values[idx["片段ID"]] or "") if "片段ID" in idx else ""
            seg_dir = str(values[idx["录制目录"]] or "") if "录制目录" in idx else ""
            attempt_raw = values[idx["尝试次数"]] if "尝试次数" in idx else 1
            attempt = int(attempt_raw) if isinstance(attempt_raw, (int, float)) else 1
            recovered.append(
                ExamResultRow(
                    candidate=cand,
                    status=status_val,  # type: ignore[arg-type]
                    segment_id=seg_id or None,
                    segment_dir=seg_dir or None,
                    combined_percent=pct,
                    combined_score=(pct / 100.0) if pct is not None else None,
                    attempt_index=max(1, attempt),
                    is_scoring_row=(str(values[idx["是否计分行"]] or "是") == "是")
                    if "是否计分行" in idx
                    else True,
                )
            )
        return recovered
    except Exception as exc:
        warnings.append(f"成绩汇总 Excel 解析异常：{exc}")
        return []
    finally:
        wb.close()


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
) -> tuple[list[ExamCandidate], list[ExamResultRow]]:
    roster: list[ExamCandidate] = []
    for raw_c in data.get("roster") or ():
        try:
            roster.append(candidate_from_dict(raw_c))
        except (TypeError, ValueError) as exc:
            warnings.append(f"名单项解析失败，已跳过：{exc}")
    rows: list[ExamResultRow] = []
    for raw_r in data.get("rows") or ():
        try:
            row = row_from_dict(raw_r)
        except (TypeError, ValueError) as exc:
            warnings.append(f"成绩行解析失败，已跳过：{exc}")
            continue
        _backfill_row_from_result(row, run_dir)
        rows.append(row)
    return roster, rows


def _infer_phase(has_pending: bool, has_rows: bool) -> str:
    if has_pending:
        return "ready"
    if has_rows:
        return "completed"
    return "idle"


def load_exam_session(run_dir_or_file: Path | str) -> LoadedExamSession:
    """加载场次目录或 ``exam_session.json``，回填缺失证据，缺文件或损坏时清晰降级不崩。"""
    run_dir, session_file = _resolve_session_target(run_dir_or_file)
    warnings: list[str] = []
    data: Mapping[str, Any] | None = None
    if session_file.is_file():
        try:
            parsed = json.loads(session_file.read_text(encoding="utf-8-sig"))
            if isinstance(parsed, Mapping):
                data = parsed
                if parsed.get("schemaVersion") not in (None, 1):
                    warnings.append(
                        f"未知 schemaVersion={parsed.get('schemaVersion')!r}，按 v1 尝试读取"
                    )
            else:
                warnings.append("exam_session.json 顶层不是 JSON 对象，已降级加载")
        except (OSError, ValueError) as exc:
            warnings.append(f"exam_session.json 读取/解析失败，已降级加载：{exc}")
    else:
        warnings.append(f"缺少场次快照文件 {session_file.name}，已尝试降级加载")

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

    if data is not None:
        run_id = str(data.get("run_id") or run_id)
        phase = str(data.get("phase") or "")
        created_at = str(data.get("created_at") or "")
        updated_at = str(data.get("updated_at") or "")
        if isinstance(data.get("session_config"), Mapping):
            session_cfg = dict(data["session_config"])
        exam_config, raw_cfg = _parse_exam_config_safe(data.get("exam_config"), warnings)
        roster, rows = _parse_roster_and_rows(data, run_dir, warnings)
        for raw_p in data.get("pending_queue") or ():
            try:
                raw_pending.append(candidate_from_dict(raw_p))
            except (TypeError, ValueError):
                continue

    if not rows:
        rows = _recover_rows_from_xlsx(run_dir / "成绩汇总.xlsx", warnings)
        for row in rows:
            _backfill_row_from_result(row, run_dir)
    if not roster and rows:
        seen_ids: set[str] = set()
        for row in rows:
            if row.candidate.student_id not in seen_ids:
                seen_ids.add(row.candidate.student_id)
                roster.append(row.candidate)

    has_dir = run_dir.is_dir()
    scorebook = ExamScorebook(
        path=(run_dir / "成绩汇总.xlsx") if has_dir else None,
        run_dir=run_dir if has_dir else None,
        exam_config=raw_cfg,
        roster=roster,
        run_id=run_id,
        session_phase=phase,
    )
    scorebook.restore_rows(
        rows,
        roster=roster,
        exam_config=raw_cfg,
        run_id=run_id,
        session_phase=phase,
        created_at=created_at,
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
        run_id = str(data.get("run_id") or run_id)
        updated_at = str(data.get("updated_at") or data.get("created_at") or "")
        created_at = str(data.get("created_at") or "")
        phase = str(data.get("phase") or "")
        raw_cfg = data.get("exam_config") if isinstance(data.get("exam_config"), Mapping) else {}
        actions = tuple(str(a) for a in (raw_cfg.get("actions") or ()) if str(a).strip())
        scoring_mode = str(raw_cfg.get("scoring_mode") or "")
        raw_rows = [r for r in (data.get("rows") or ()) if isinstance(r, Mapping)]
        raw_roster = [c for c in (data.get("roster") or ()) if isinstance(c, Mapping)]
        sids: set[str] = set()
        completed_sids: set[str] = set()
        pending_count = 0
        for raw_r in raw_rows:
            cand = raw_r.get("candidate") if isinstance(raw_r.get("candidate"), Mapping) else {}
            sid = str(cand.get("student_id") or "")
            if sid:
                sids.add(sid)
            st = str(raw_r.get("status") or "pending")
            if st == "completed" and sid:
                completed_sids.add(sid)
            if st in {"pending", "recording", "processing"}:
                pending_count += 1
            if not scoring_mode and raw_r.get("scoring_mode"):
                scoring_mode = str(raw_r.get("scoring_mode") or "")
        total_count = len(raw_roster) if raw_roster else len(sids)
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
