# -*- coding: utf-8 -*-
"""录后结果回填台账与 ``ScorebookRegistry``：按 ``exam_run_id`` 路由、重挂载历史台账并同步保存 ``exam_session.json``。"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import logging
from pathlib import Path
import threading
from typing import Any

from core.evaluation import recalculate_exam_scores
from core.workflows.exam.boundary import (
    collect_similarity_warnings,
    parse_finite_float,
    safe_seq,
)
from core.workflows.exam.records import ExamResultRow
from core.workflows.exam.scorebook import ExamScorebook

_logger = logging.getLogger(__name__)
_PROCESSING_STATUSES = frozenset({"queued", "transcoding", "validating", "comparing"})


def reapply_saved_reviews(
    row: ExamResultRow,
    scoring_dict: dict[str, Any],
    *,
    tag: str,
    warnings: list[str] | None,
) -> dict[str, Any] | None:
    """按台账行已保存的考官复核记录重算 ``exam_scoring``；动作数据损坏导致重算失败时记录告警并返回 None。"""
    actions = safe_seq(scoring_dict.get("actions"))
    if not row.reviews or not actions:
        return scoring_dict
    sim_w = parse_finite_float(scoring_dict.get("similarity_weight"), min_val=0.0)
    rule_w = parse_finite_float(scoring_dict.get("rule_weight"), min_val=0.0)
    def_ded = parse_finite_float(scoring_dict.get("default_deduction"), min_val=0.0, max_val=100.0)
    try:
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
    except (KeyError, TypeError, ValueError) as exc:
        if warnings is not None:
            warnings.append(f"{tag} 复核重算失败（{exc}），已拒绝改写为 completed")
        return None
    for key, val in scoring_dict.items():
        if key not in updated:
            updated[key] = deepcopy(val)
    return updated


def _action_scores_from_update(
    update: Any, scoring_dict: Mapping[str, Any] | None
) -> dict[str, float]:
    action_scores = {
        str(d.get("name")): float(d["score"])
        for d in getattr(update, "action_scores", ()) or ()
        if d.get("name") and d.get("score") is not None
    }
    if not action_scores and scoring_dict is not None:
        for act in scoring_dict.get("actions") or ():
            if not isinstance(act, Mapping):
                continue
            key = str(act.get("action_label") or act.get("action") or "")
            if key and act.get("final_score") is not None:
                action_scores[key] = float(act["final_score"])
    return action_scores


def apply_segment_update(scorebook: ExamScorebook, update: Any) -> ExamResultRow | None:
    """把一条片段更新写进台账；台账里没有该片段时返回 None。"""
    row = scorebook.get_by_segment(str(update.segment_id))
    if row is None:
        return None
    front_vp = str(
        getattr(update, "front_video_path", "") or getattr(update, "front_video", "") or ""
    )
    side_vp = str(getattr(update, "side_video_path", "") or getattr(update, "side_video", "") or "")
    if update.status == "completed":
        front_score = (
            float(update.front_score) if getattr(update, "front_score", None) is not None else None
        )
        side_score = (
            float(update.side_score) if getattr(update, "side_score", None) is not None else None
        )
        raw_scoring = getattr(update, "exam_scoring", None)
        if isinstance(raw_scoring, Mapping):
            scoring_dict = deepcopy(dict(raw_scoring))
            raw_c_score = scoring_dict.get("combined_score")
            combined_score = None if raw_c_score is None else float(raw_c_score)
            raw_pct = scoring_dict.get("combined_percent")
            if raw_pct is not None:
                combined_percent: int | None = int(raw_pct)
            elif combined_score is not None:
                combined_percent = int(round(combined_score * 100.0))
            else:
                combined_percent = None
            extra_warnings = collect_similarity_warnings(scoring_dict, row.warnings)
            scorebook.update_row(
                row,
                status="completed",
                front_score=front_score,
                side_score=side_score,
                combined_score=combined_score,
                combined_percent=combined_percent,
                action_scores=_action_scores_from_update(update, scoring_dict),
                scoring_mode=str(scoring_dict.get("scoring_mode") or ""),
                similarity_score=(
                    float(scoring_dict["similarity_score"])
                    if scoring_dict.get("similarity_score") is not None
                    else None
                ),
                rule_score=(
                    float(scoring_dict["rule_score"])
                    if scoring_dict.get("rule_score") is not None
                    else None
                ),
                violation_count=int(scoring_dict.get("violation_count") or 0),
                pass_count=int(scoring_dict.get("pass_count") or 0),
                unable_count=int(scoring_dict.get("unable_count") or 0),
                needs_review_count=int(scoring_dict.get("needs_review_count") or 0),
                total_deduction_points=float(scoring_dict.get("total_deduction_points") or 0.0),
                exam_scoring=scoring_dict,
                warnings=extra_warnings,
                front_video_path=front_vp,
                side_video_path=side_vp,
                error_code=None,
                error_message=None,
            )
        else:
            raw_pct = getattr(update, "combined_percent", None)
            combined_pct = None if raw_pct is None else int(raw_pct)
            scorebook.update_row(
                row,
                status="completed",
                front_score=front_score,
                side_score=side_score,
                combined_percent=combined_pct,
                combined_score=None if combined_pct is None else float(combined_pct) / 100.0,
                action_scores=_action_scores_from_update(update, None),
                front_video_path=front_vp,
                side_video_path=side_vp,
                error_code=None,
                error_message=None,
            )
    elif update.status in {"failed", "skipped", "cancelled"}:
        extra: dict[str, Any] = {}
        if front_vp:
            extra["front_video_path"] = front_vp
        if side_vp:
            extra["side_video_path"] = side_vp
        scorebook.update_row(
            row,
            status="failed" if update.status == "failed" else update.status,
            error_code=update.error_code,
            error_message=update.message,
            **extra,
        )
    elif update.status in _PROCESSING_STATUSES:
        scorebook.update_row(row, status="processing")
    return row


class ScorebookRegistry:
    """按 ``exam_run_id`` 持有各场考试的台账，录后结果按 run_id 回填；支持重新挂载并同步场次快照。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_run: dict[str, ExamScorebook] = {}
        self._books: list[ExamScorebook] = []
        self._detached: list[ExamScorebook] = []

    def _remove_book_unlocked(
        self, book: ExamScorebook, *, ignore_run_id: str | None = None
    ) -> None:
        self._detached = [item for item in self._detached if item is not book]
        still_referenced = any(
            item is book for rid, item in self._by_run.items() if rid != ignore_run_id
        )
        if not still_referenced:
            self._books = [item for item in self._books if item is not book]

    def _close_replaced_book(self, book: ExamScorebook | None) -> None:
        if book is None:
            return
        try:
            book.close(flush=False)
        except TypeError:
            try:
                book.close()
            except Exception:
                _logger.warning("关闭被替换旧台账失败", exc_info=True)
        except Exception:
            _logger.warning("关闭被替换旧台账失败", exc_info=True)

    def register(self, run_id: str, scorebook: ExamScorebook) -> None:
        """纯内存登记台账；覆盖同 ``run_id`` 时移除并关闭旧台账（不写盘）。"""
        key = str(run_id)
        replaced: ExamScorebook | None = None
        with self._lock:
            existing = self._by_run.get(key)
            if existing is not None and existing is not scorebook:
                replaced = existing
                self._remove_book_unlocked(existing, ignore_run_id=key)
            self._by_run[key] = scorebook
            if not any(book is scorebook for book in self._books):
                self._books.append(scorebook)
            self._detached = [book for book in self._detached if book is not scorebook]
        if hasattr(scorebook, "run_id") and run_id and not scorebook.run_id:
            scorebook.run_id = key
        self._close_replaced_book(replaced)

    def mount(self, scorebook: ExamScorebook, *, run_id: str = "") -> ExamScorebook:
        """纯内存挂载已加载的 ``ExamScorebook``（不触发隐式落盘）。"""
        resolved_run_id = str(run_id or getattr(scorebook, "run_id", "") or "")
        if not resolved_run_id and getattr(scorebook, "run_dir", None) is not None:
            resolved_run_id = Path(scorebook.run_dir).name.removeprefix("exam_")
        if resolved_run_id:
            self.register(resolved_run_id, scorebook)
        else:
            with self._lock:
                if not any(book is scorebook for book in self._books):
                    self._books.append(scorebook)
                self._detached = [book for book in self._detached if book is not scorebook]
        return scorebook

    def unregister(self, run_id: str, *, close: bool = True) -> ExamScorebook | None:
        """移除指定 ``run_id`` 的台账并在 ``close=True`` 时关闭其后台写盘线程。"""
        key = str(run_id)
        with self._lock:
            book = self._by_run.pop(key, None)
            if book is not None:
                self._remove_book_unlocked(book)
        if book is not None and close:
            try:
                book.close()
            except Exception:
                _logger.warning("注销台账时关闭失败：%s", key, exc_info=True)
        return book

    def detach(self, scorebook: ExamScorebook) -> None:
        """面板不再持有该台账：落盘一次，留在登记表里继续接收回填。"""
        with self._lock:
            if not any(book is scorebook for book in self._books):
                self._books.append(scorebook)
            if not any(book is scorebook for book in self._detached):
                self._detached.append(scorebook)
        try:
            scorebook.flush()
        except Exception:
            _logger.warning("移交台账时落盘失败", exc_info=True)

    def apply(self, update: Any) -> tuple[ExamScorebook, ExamResultRow] | None:
        """回填一条片段更新；返回 (台账, 行)，没有台账认领该片段时返回 None。"""
        run_id = getattr(update, "exam_run_id", None)
        with self._lock:
            book = self._by_run.get(str(run_id)) if run_id else None
            books = [book] if book is not None else list(self._books)
        for candidate in books:
            row = apply_segment_update(candidate, update)
            if row is None:
                continue
            self._sync_session(candidate)
            self._flush_if_detached(candidate)
            return candidate, row
        return None

    @property
    def has_detached(self) -> bool:
        with self._lock:
            return bool(self._detached)

    def has_run_id(self, run_id: str) -> bool:
        """判断指定 ``run_id`` 是否已登记在台账注册表中（线程安全）。"""
        with self._lock:
            return str(run_id) in self._by_run

    @property
    def has_processing(self) -> bool:
        with self._lock:
            books = list(self._books)
        return any(any(r.status == "processing" for r in book.rows) for book in books)

    def close_all(self) -> None:
        with self._lock:
            books = list(self._books)
            self._books.clear()
            self._by_run.clear()
            self._detached.clear()
        for book in books:
            try:
                book.flush()
            except Exception:
                _logger.warning("关闭全部台账时落盘失败", exc_info=True)
            finally:
                try:
                    book.close()
                except Exception:
                    _logger.warning("关闭全部台账时关闭线程失败", exc_info=True)

    def _sync_session(self, scorebook: ExamScorebook) -> None:
        run_dir = getattr(scorebook, "run_dir", None)
        save_fn = getattr(scorebook, "save_session", None)
        if run_dir is not None and callable(save_fn):
            try:
                save_fn()
            except Exception:
                _logger.warning("同步场次快照失败", exc_info=True)

    def _flush_if_detached(self, scorebook: ExamScorebook) -> None:
        with self._lock:
            detached = any(book is scorebook for book in self._detached)
        if detached and not any(r.status == "processing" for r in scorebook.rows):
            try:
                scorebook.flush()
            except Exception:
                _logger.warning("已移交台账收尾落盘失败", exc_info=True)
