# -*- coding: utf-8 -*-
"""录后结果回填台账与 ``ScorebookRegistry``：按 ``exam_run_id`` 与场次目录校验所有权、统一移交落盘与收尾注销。"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import logging
from pathlib import Path
import threading
from typing import Any

from core.evaluation import unit_score_to_percent
from core.workflows.exam.boundary import collect_similarity_warnings
from core.workflows.exam.ownership import (
    ExamSessionIdentity,
    OwnershipStatus,
    ScorebookOwnership,
    ScorebookOwnershipError,
    has_processing_rows,
    inspect_exam_session_identity,
    matches_session_dir,
    normalize_session_dir,
    scorebook_run_id,
    scorebook_session_dir,
)
from core.workflows.exam.records import ExamResultRow
from core.workflows.exam.scorebook import ExamScorebook

_logger = logging.getLogger(__name__)
_PROCESSING_STATUSES = frozenset({"queued", "transcoding", "validating", "comparing"})


def _has_persistence_target(scorebook: Any) -> bool:
    return (
        getattr(scorebook, "path", None) is not None
        or getattr(scorebook, "run_dir", None) is not None
    )


def _uses_native_flush(scorebook: Any) -> bool:
    return isinstance(scorebook, ExamScorebook) and type(scorebook).flush is ExamScorebook.flush


def _is_cleanly_persisted(scorebook: Any) -> bool:
    if getattr(scorebook, "write_error", None):
        return False
    if _uses_native_flush(scorebook) and _has_persistence_target(scorebook):
        return not bool(scorebook.is_dirty)
    return True


def _persist_scorebook(scorebook: Any) -> bool:
    """统一执行一次落盘（实盘台账单次 flush 同步落盘快照与 Excel），返回是否落盘成功。"""
    if not _uses_native_flush(scorebook):
        run_dir = getattr(scorebook, "run_dir", None)
        save_fn = getattr(scorebook, "save_session", None)
        if run_dir is not None and callable(save_fn):
            try:
                save_fn()
            except Exception:
                _logger.warning("同步场次快照失败", exc_info=True)
                return False
    try:
        scorebook.flush()
    except Exception:
        _logger.warning("台账落盘失败", exc_info=True)
        return False
    return _is_cleanly_persisted(scorebook)


def _close_book(book: ExamScorebook | None, *, flush: bool = False) -> None:
    if book is None:
        return
    try:
        book.close(flush=flush)
    except TypeError:
        try:
            book.close()
        except Exception:
            _logger.warning("关闭台账失败", exc_info=True)
    except Exception:
        _logger.warning("关闭台账失败", exc_info=True)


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
                combined_percent = unit_score_to_percent(combined_score)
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
    """按 ``exam_run_id`` 与场次目录持有各场考试台账，统一在途所有权校验、移交落盘与收尾注销。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_run: dict[str, ExamScorebook] = {}
        self._books: list[ExamScorebook] = []
        self._detached: list[ExamScorebook] = []

    def _is_detached_unlocked(self, book: ExamScorebook) -> bool:
        return any(item is book for item in self._detached)

    def _owner_run_id_unlocked(self, book: ExamScorebook) -> str:
        for rid, item in self._by_run.items():
            if item is book:
                return rid
        return scorebook_run_id(book)

    def _track_detached_unlocked(self, scorebook: ExamScorebook) -> None:
        if not any(book is scorebook for book in self._books):
            self._books.append(scorebook)
        if not self._is_detached_unlocked(scorebook):
            self._detached.append(scorebook)
        rid = scorebook_run_id(scorebook)
        if rid and (rid not in self._by_run or self._by_run[rid] is scorebook):
            self._by_run[rid] = scorebook

    def _remove_book_unlocked(
        self, book: ExamScorebook, *, ignore_run_id: str | None = None
    ) -> None:
        self._detached = [item for item in self._detached if item is not book]
        still_referenced = any(
            item is book for rid, item in self._by_run.items() if rid != ignore_run_id
        )
        if not still_referenced:
            self._books = [item for item in self._books if item is not book]

    def _release_book_unlocked(self, book: ExamScorebook) -> bool:
        stale_keys = [rid for rid, item in self._by_run.items() if item is book]
        for rid in stale_keys:
            self._by_run.pop(rid, None)
        before_books = len(self._books)
        before_detached = len(self._detached)
        self._books = [item for item in self._books if item is not book]
        self._detached = [item for item in self._detached if item is not book]
        return (
            bool(stale_keys)
            or len(self._books) != before_books
            or len(self._detached) != before_detached
        )

    def _build_ownership_unlocked(
        self,
        status: OwnershipStatus,
        *,
        run_id: str,
        target_dir: Path | None,
        owner: ExamScorebook | None,
    ) -> ScorebookOwnership:
        if owner is None:
            return ScorebookOwnership(status=status, run_id=run_id, target_dir=target_dir)
        return ScorebookOwnership(
            status=status,
            run_id=run_id,
            target_dir=target_dir,
            owner_run_id=self._owner_run_id_unlocked(owner),
            owner_dir=scorebook_session_dir(owner),
            is_detached=self._is_detached_unlocked(owner),
            has_processing=has_processing_rows(owner),
            write_error=getattr(owner, "write_error", None),
        )

    def _inspect_owner_unlocked(
        self,
        run_id: str,
        session_dir: Path | str | None,
        *,
        ignore_book: ExamScorebook | None = None,
        target_book: ExamScorebook | None = None,
    ) -> ScorebookOwnership:
        key = str(run_id or "").strip()
        raw_dir = str(session_dir).strip() if session_dir is not None else ""
        target_dir = Path(raw_dir) if raw_dir else None
        norm_target = normalize_session_dir(target_dir)

        by_run = self._by_run.get(key) if key else None
        if by_run is not None and by_run is not ignore_book:
            if norm_target is None:
                same_dir = normalize_session_dir(scorebook_session_dir(by_run)) is None
            else:
                same_dir = matches_session_dir(by_run, norm_target, target_book)
            if not same_dir:
                return self._build_ownership_unlocked(
                    "run_id_conflict", run_id=key, target_dir=target_dir, owner=by_run
                )
            in_flight = has_processing_rows(by_run) or self._is_detached_unlocked(by_run)
            status: OwnershipStatus = "same_session_in_flight" if in_flight else "same_session_idle"
            return self._build_ownership_unlocked(
                status, run_id=key, target_dir=target_dir, owner=by_run
            )

        if norm_target is not None:
            dir_matches = [
                book
                for book in self._books
                if book is not ignore_book and matches_session_dir(book, norm_target, target_book)
            ]
            if dir_matches:
                in_flight_match = next(
                    (
                        book
                        for book in dir_matches
                        if has_processing_rows(book) or self._is_detached_unlocked(book)
                    ),
                    None,
                )
                owner = in_flight_match if in_flight_match is not None else dir_matches[0]
                status = (
                    "same_session_in_flight" if in_flight_match is not None else "same_session_idle"
                )
                return self._build_ownership_unlocked(
                    status, run_id=key, target_dir=target_dir, owner=owner
                )

        return ScorebookOwnership(status="free", run_id=key, target_dir=target_dir)

    def inspect_owner(self, run_id: str, session_dir: Path | str | None) -> ScorebookOwnership:
        """按 ``(run_id, session_dir)`` 只读查询台账所有权（零磁盘 I/O、零副作用）。"""
        with self._lock:
            return self._inspect_owner_unlocked(run_id, session_dir)

    def _collect_replaced_idle_unlocked(
        self,
        key: str,
        target_dir: Path | None,
        scorebook: ExamScorebook,
    ) -> list[ExamScorebook]:
        replaced: list[ExamScorebook] = []
        existing = self._by_run.get(key) if key else None
        if existing is not None and existing is not scorebook:
            replaced.append(existing)
        norm_target = normalize_session_dir(target_dir)
        if norm_target is not None:
            for book in self._books:
                if (
                    book is not scorebook
                    and not any(item is book for item in replaced)
                    and matches_session_dir(book, norm_target, scorebook)
                ):
                    replaced.append(book)
        for old in replaced:
            self._release_book_unlocked(old)
        return replaced

    def register(self, run_id: str, scorebook: ExamScorebook) -> None:
        """纯内存登记台账；拒绝覆盖在途回填或跨目录同号冲突，空闲同场替换时关闭旧台账（不写盘）。"""
        key = str(run_id).strip()
        target_dir = scorebook_session_dir(scorebook)
        with self._lock:
            ownership = self._inspect_owner_unlocked(
                key,
                target_dir,
                ignore_book=scorebook,
                target_book=scorebook,
            )
            if not ownership.can_mount:
                raise ScorebookOwnershipError(ownership)
            replaced = self._collect_replaced_idle_unlocked(key, target_dir, scorebook)
            if key:
                self._by_run[key] = scorebook
            if not any(book is scorebook for book in self._books):
                self._books.append(scorebook)
            self._detached = [book for book in self._detached if book is not scorebook]
        if hasattr(scorebook, "run_id") and key and not scorebook.run_id:
            scorebook.run_id = key
        for old in replaced:
            _close_book(old, flush=False)

    def mount(self, scorebook: ExamScorebook, *, run_id: str = "") -> ExamScorebook:
        """纯内存挂载已加载的 ``ExamScorebook``（不触发隐式落盘，受在途与冲突守卫约束）。"""
        resolved_run_id = scorebook_run_id(scorebook, fallback=run_id)
        self.register(resolved_run_id, scorebook)
        return scorebook

    def unregister(self, run_id: str, *, close: bool = True) -> ExamScorebook | None:
        """移除指定 ``run_id`` 的台账并在 ``close=True`` 时关闭其后台写盘线程。"""
        key = str(run_id).strip()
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

    def detach(self, scorebook: ExamScorebook) -> bool:
        """统一台账移交入口：无在途且干净时零写盘注销关闭；否则单次落盘并仅在完结且落盘成功后释放。

        返回 ``True`` 表示台账仍由登记表保留（仍有 ``processing`` 行或落盘失败待重试）；
        返回 ``False`` 表示已注销并关闭。
        """
        with self._lock:
            has_proc = has_processing_rows(scorebook)
            if not has_proc and _is_cleanly_persisted(scorebook):
                self._release_book_unlocked(scorebook)
                close_immediately = True
            else:
                self._track_detached_unlocked(scorebook)
                close_immediately = False
        if close_immediately:
            _close_book(scorebook, flush=False)
            return False

        persisted_ok = _persist_scorebook(scorebook)
        released = False
        needs_followup = False
        with self._lock:
            still_detached = self._is_detached_unlocked(scorebook)
            still_proc = has_processing_rows(scorebook)
            if still_detached and not still_proc:
                if persisted_ok and _is_cleanly_persisted(scorebook):
                    self._release_book_unlocked(scorebook)
                    released = True
                elif has_proc:
                    needs_followup = True
        if released:
            _close_book(scorebook, flush=False)
            return False
        if needs_followup:
            self._try_finalize_detached(scorebook, skip_flush_if_clean=False)
        with self._lock:
            return self._is_detached_unlocked(scorebook)

    def _matching_detached_unlocked(
        self, run_id: str, session_dir: Path | str | None
    ) -> list[ExamScorebook]:
        key = str(run_id or "").strip()
        norm_dir = normalize_session_dir(session_dir)
        if not key and norm_dir is None:
            return list(self._detached)
        matched: list[ExamScorebook] = []
        if key:
            target = self._by_run.get(key)
            if target is not None and self._is_detached_unlocked(target):
                matched.append(target)
        if norm_dir is not None:
            for book in self._detached:
                if not any(item is book for item in matched) and matches_session_dir(
                    book, norm_dir
                ):
                    matched.append(book)
        return matched

    def flush_detached(self, *, run_id: str = "", session_dir: Path | str | None = None) -> int:
        """重试已移交且无在途 ``processing`` 行的台账落盘；成功后注销并关闭，返回仍留在移交表的数量。"""
        with self._lock:
            candidates = self._matching_detached_unlocked(run_id, session_dir)
        for book in candidates:
            self._try_finalize_detached(book, skip_flush_if_clean=True)
        with self._lock:
            return len(self._matching_detached_unlocked(run_id, session_dir))

    def apply(self, update: Any) -> tuple[ExamScorebook, ExamResultRow] | None:
        """回填一条片段更新；已移交台账末条更新仅在落盘成功后注销关闭，返回 ``(台账, 行)`` 或 ``None``。"""
        raw_run_id = getattr(update, "exam_run_id", None)
        key = str(raw_run_id).strip() if raw_run_id else ""
        with self._lock:
            book = self._by_run.get(key) if key else None
            books = [book] if book is not None else list(self._books)
        for candidate in books:
            row = apply_segment_update(candidate, update)
            if row is None:
                continue
            with self._lock:
                detached = self._is_detached_unlocked(candidate)
            if detached and not has_processing_rows(candidate):
                self._try_finalize_detached(candidate, skip_flush_if_clean=False)
            else:
                self._sync_session(candidate)
            return candidate, row
        return None

    @property
    def has_detached(self) -> bool:
        with self._lock:
            return bool(self._detached)

    def has_run_id(self, run_id: str) -> bool:
        """判断指定 ``run_id`` 是否已登记在台账注册表中（线程安全）。"""
        with self._lock:
            return str(run_id).strip() in self._by_run

    @property
    def has_processing(self) -> bool:
        with self._lock:
            books = list(self._books)
        return any(has_processing_rows(book) for book in books)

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

    def _try_finalize_detached(
        self,
        scorebook: ExamScorebook,
        *,
        skip_flush_if_clean: bool = False,
    ) -> bool:
        with self._lock:
            if not self._is_detached_unlocked(scorebook) or has_processing_rows(scorebook):
                return False
            already_clean = (
                skip_flush_if_clean
                and _uses_native_flush(scorebook)
                and _has_persistence_target(scorebook)
                and _is_cleanly_persisted(scorebook)
            )
        persisted_ok = True if already_clean else _persist_scorebook(scorebook)
        if not persisted_ok:
            return False
        released = False
        with self._lock:
            if (
                self._is_detached_unlocked(scorebook)
                and not has_processing_rows(scorebook)
                and _is_cleanly_persisted(scorebook)
            ):
                self._release_book_unlocked(scorebook)
                released = True
        if released:
            _close_book(scorebook, flush=False)
        return released


__all__ = [
    "ExamSessionIdentity",
    "OwnershipStatus",
    "ScorebookOwnership",
    "ScorebookOwnershipError",
    "ScorebookRegistry",
    "apply_segment_update",
    "inspect_exam_session_identity",
]
