# -*- coding: utf-8 -*-
"""录后结果回填台账与 ``ScorebookRegistry``：按 ``exam_run_id`` 与场次目录校验所有权、统一移交落盘与收尾注销。"""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
import threading
from typing import Any

from core.workflows.exam.ownership import (
    ExamSessionIdentity,
    IdleReleaseResult,
    OwnershipStatus,
    ScorebookOwnership,
    ScorebookOwnershipError,
    close_scorebook_no_flush,
    has_processing_rows,
    inspect_exam_session_identity,
    matches_session_dir,
    scorebook_run_id,
    scorebook_session_dir,
    session_dir_keys,
)
from core.workflows.exam.records import ExamResultRow
from core.workflows.exam.scorebook import ExamScorebook
from core.workflows.exam.segment_backfill import apply_segment_update

_logger = logging.getLogger(__name__)


def _has_persistence_target(scorebook: Any) -> bool:
    return (
        getattr(scorebook, "path", None) is not None
        or getattr(scorebook, "run_dir", None) is not None
    )


def _tracks_dirty_state(scorebook: Any) -> bool:
    return hasattr(scorebook, "is_dirty")


def _is_cleanly_persisted(scorebook: Any) -> bool:
    if getattr(scorebook, "write_error", None):
        return False
    if _tracks_dirty_state(scorebook) and _has_persistence_target(scorebook):
        return not bool(scorebook.is_dirty)
    return True


def _is_clean_before_flush(scorebook: Any) -> bool:
    return _is_cleanly_persisted(scorebook) and (
        _tracks_dirty_state(scorebook) or not _has_persistence_target(scorebook)
    )


def _persist_scorebook(scorebook: Any) -> bool:
    """统一执行一次落盘；``ExamScorebook``（含子类）单次 ``flush()`` 已同步落盘快照与 Excel。"""
    if not isinstance(scorebook, ExamScorebook):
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
        raw_dir = str(session_dir) if session_dir is not None else ""
        target_dir = Path(raw_dir) if raw_dir.strip() else None
        target_keys = session_dir_keys(target_dir)

        by_run = self._by_run.get(key) if key else None
        if by_run is not None and by_run is not ignore_book:
            if not target_keys:
                same_dir = not session_dir_keys(scorebook_session_dir(by_run))
            else:
                same_dir = matches_session_dir(by_run, target_keys, target_book)
            if not same_dir:
                return self._build_ownership_unlocked(
                    "run_id_conflict", run_id=key, target_dir=target_dir, owner=by_run
                )
            in_flight = has_processing_rows(by_run) or self._is_detached_unlocked(by_run)
            status: OwnershipStatus = "same_session_in_flight" if in_flight else "same_session_idle"
            return self._build_ownership_unlocked(
                status, run_id=key, target_dir=target_dir, owner=by_run
            )

        if target_keys:
            dir_matches = [
                book
                for book in self._books
                if book is not ignore_book and matches_session_dir(book, target_keys, target_book)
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

    def _collect_matching_books_unlocked(
        self,
        key: str,
        target_dir: Path | None,
        *,
        ignore_book: ExamScorebook | None = None,
        target_book: ExamScorebook | None = None,
    ) -> list[ExamScorebook]:
        matched: list[ExamScorebook] = []
        existing = self._by_run.get(key) if key else None
        if existing is not None and existing is not ignore_book:
            matched.append(existing)
        target_keys = session_dir_keys(target_dir)
        if target_keys:
            for book in self._books:
                if (
                    book is not ignore_book
                    and not any(item is book for item in matched)
                    and matches_session_dir(book, target_keys, target_book)
                ):
                    matched.append(book)
        return matched

    def _collect_replaced_idle_unlocked(
        self,
        key: str,
        target_dir: Path | None,
        scorebook: ExamScorebook,
    ) -> list[ExamScorebook]:
        replaced = self._collect_matching_books_unlocked(
            key, target_dir, ignore_book=scorebook, target_book=scorebook
        )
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
            close_scorebook_no_flush(old)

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
            if not has_proc and _is_clean_before_flush(scorebook):
                self._release_book_unlocked(scorebook)
                close_immediately = True
            else:
                self._track_detached_unlocked(scorebook)
                close_immediately = False
        if close_immediately:
            close_scorebook_no_flush(scorebook)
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
            close_scorebook_no_flush(scorebook)
            return False
        if needs_followup:
            self._try_finalize_detached(scorebook, skip_flush_if_clean=False)
        with self._lock:
            return self._is_detached_unlocked(scorebook)

    def release_idle_owner(
        self,
        run_id: str,
        session_dir: Path | str | None,
        *,
        keep_mounted_on_failure: Any | None = None,
        before_release: Callable[[Any], None] | None = None,
    ) -> IdleReleaseResult:
        """按 ``(run_id, session_dir)`` 释放全部同场空闲台账；干净零写盘，脏表按移交语义落盘并在失败时保留。"""
        key = str(run_id or "").strip()
        raw_dir = str(session_dir) if session_dir is not None else ""
        target_dir = Path(raw_dir) if raw_dir.strip() else None
        with self._lock:
            ownership = self._inspect_owner_unlocked(key, target_dir)
            if ownership.status == "free":
                return IdleReleaseResult(True, (), None)
            if ownership.status != "same_session_idle":
                return IdleReleaseResult(False, (), ownership)
            targets = [
                (book, self._owner_run_id_unlocked(book))
                for book in self._collect_matching_books_unlocked(key, target_dir)
            ]

        released_books: list[ExamScorebook] = []
        for book, owner_rid in targets:
            if before_release is not None:
                before_release(book)
            with self._lock:
                still_present = any(item is book for item in self._books) or any(
                    item is book for item in self._by_run.values()
                )
                if not still_present:
                    continue
                if has_processing_rows(book) or self._is_detached_unlocked(book):
                    return IdleReleaseResult(
                        False,
                        tuple(released_books),
                        self._inspect_owner_unlocked(key, target_dir),
                    )
                if _is_clean_before_flush(book):
                    self._release_book_unlocked(book)
                    clean_release = True
                else:
                    clean_release = False
            if clean_release:
                close_scorebook_no_flush(book)
                released_books.append(book)
                continue
            if not self.detach(book):
                released_books.append(book)
                continue
            with self._lock:
                if not self._is_detached_unlocked(book):
                    still_registered = any(item is book for item in self._books) or any(
                        item is book for item in self._by_run.values()
                    )
                    if not still_registered:
                        released_books.append(book)
                        continue
                    return IdleReleaseResult(
                        False,
                        tuple(released_books),
                        self._inspect_owner_unlocked(key, target_dir),
                    )
                if keep_mounted_on_failure is not None and book is keep_mounted_on_failure:
                    self._detached = [item for item in self._detached if item is not book]
                    if not any(item is book for item in self._books):
                        self._books.append(book)
                    if owner_rid and (
                        owner_rid not in self._by_run or self._by_run[owner_rid] is book
                    ):
                        self._by_run[owner_rid] = book
                blocked = self._build_ownership_unlocked(
                    "same_session_in_flight",
                    run_id=key,
                    target_dir=target_dir,
                    owner=book,
                )
            return IdleReleaseResult(False, tuple(released_books), blocked)
        return IdleReleaseResult(True, tuple(released_books), None)

    def _matching_detached_unlocked(
        self, run_id: str, session_dir: Path | str | None
    ) -> list[ExamScorebook]:
        key = str(run_id or "").strip()
        target_keys = session_dir_keys(session_dir)
        if not key and not target_keys:
            return list(self._detached)
        matched: list[ExamScorebook] = []
        if key:
            target = self._by_run.get(key)
            if target is not None and self._is_detached_unlocked(target):
                matched.append(target)
        if target_keys:
            for book in self._detached:
                if not any(item is book for item in matched) and matches_session_dir(
                    book, target_keys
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
                and _tracks_dirty_state(scorebook)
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
            close_scorebook_no_flush(scorebook)
        return released


__all__ = [
    "ExamSessionIdentity",
    "IdleReleaseResult",
    "OwnershipStatus",
    "ScorebookOwnership",
    "ScorebookOwnershipError",
    "ScorebookRegistry",
    "apply_segment_update",
    "close_scorebook_no_flush",
    "inspect_exam_session_identity",
]
