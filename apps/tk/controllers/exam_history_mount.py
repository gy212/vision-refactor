# -*- coding: utf-8 -*-
"""历史考试场次挂载守卫与单写者装载编排（无 ``tkinter`` 依赖）：在途所有权预检、冲突提示与安全挂载。"""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
from typing import Any

from core.workflows import (
    ExamSessionIdentity,
    LoadedExamSession,
    ScorebookOwnership,
    ScorebookOwnershipError,
    inspect_exam_session_identity,
    load_exam_session,
)

from apps.tk.controllers import exam_snapshot as snap

_logger = logging.getLogger(__name__)


def format_mount_block_notice(ownership: ScorebookOwnership) -> tuple[bool, str, str, str]:
    """将不可挂载的所有权状态格式化为 ``(is_error, title, dialog_text, status_text)``。"""
    label = ownership.owner_run_id or ownership.run_id or "当前场次"
    if ownership.is_conflict:
        owner_dir = str(ownership.owner_dir) if ownership.owner_dir is not None else "未知目录"
        target_dir = str(ownership.target_dir) if ownership.target_dir is not None else "未知目录"
        dialog_text = (
            f"场次号「{label}」已被其他目录占用，无法挂载目标历史场次。\n\n"
            f"当前登记目录：{owner_dir}\n"
            f"目标场次目录：{target_dir}\n\n"
            "请先关闭或切换当前占用该场次号的台账，或确认目录未重复使用同一场次号。"
        )
        status_text = f"场次号冲突（{label}）：已登记目录 {owner_dir}，目标目录 {target_dir}"
        return True, "场次标识冲突", dialog_text, status_text

    if ownership.is_in_flight:
        if ownership.has_processing:
            dialog_text = (
                f"场次「{label}」仍有考生正在后台评分回填，已保留当前在途台账。\n\n"
                "请等待后台评分完成后稍后再重新打开复核或断点续考。"
            )
            status_text = f"场次 {label} 仍有后台评分回填进行中，请稍后再挂载"
            return False, "请稍后挂载", dialog_text, status_text
        err_detail = str(ownership.write_error or "等待落盘完成")
        dialog_text = (
            f"场次「{label}」的录后结果尚未完成落盘（{err_detail}），已保留在途台账待重试。\n\n"
            "请解除文件占用后稍后再重新打开复核或断点续考。"
        )
        status_text = f"场次 {label} 录后结果尚未完成落盘（{err_detail}），请稍后再挂载"
        return False, "请稍后挂载", dialog_text, status_text

    status_text = f"场次 {label} 当前不可挂载（{ownership.status}）"
    return True, "无法加载历史", status_text, status_text


def _report_mount_block(
    ownership: ScorebookOwnership,
    *,
    on_status: Callable[[str], None],
    on_info: Callable[[str, str], None],
    on_error: Callable[[str, str], None],
) -> None:
    is_error, title, dialog_text, status_text = format_mount_block_notice(ownership)
    on_status(status_text)
    (on_error if is_error else on_info)(title, dialog_text)


def close_unmounted_scorebook(scorebook: Any) -> None:
    """无写盘关闭被拦截而未挂载的临时 ``ExamScorebook``，避免后台写线程泄漏。"""
    try:
        scorebook.close(flush=False)
    except TypeError:
        try:
            scorebook.close()
        except Exception:
            _logger.warning("关闭未挂载台账失败", exc_info=True)
    except Exception:
        _logger.warning("关闭未挂载台账失败", exc_info=True)


def query_mount_ownership(
    scorebooks: Any,
    run_id: str,
    session_dir: Path | str | None,
) -> ScorebookOwnership:
    """先尝试回收/重试该场次已完结的移交台账，再只读查询当前所有权。"""
    scorebooks.flush_detached(run_id=run_id, session_dir=session_dir)
    return scorebooks.inspect_owner(run_id, session_dir)


def _mounted_run_id(exam: Any, scorebook: Any) -> str:
    return str(getattr(scorebook, "run_id", "") or exam.session.run_id or "").strip()


def _mounted_session_dir(exam: Any, scorebook: Any) -> Path | None:
    run_dir = getattr(scorebook, "run_dir", None)
    if run_dir is not None:
        return Path(run_dir)
    path = getattr(scorebook, "path", None)
    if path is not None:
        return Path(path).parent
    return Path(exam.run_dir) if exam.run_dir is not None else None


def _is_same_mounted_book(exam: Any, ownership: ScorebookOwnership) -> bool:
    book = exam.scorebook
    if book is None:
        return False
    mounted_rid = _mounted_run_id(exam, book)
    if mounted_rid and ownership.owner_run_id and mounted_rid == ownership.owner_run_id:
        return True
    mounted_dir = _mounted_session_dir(exam, book)
    return mounted_dir is not None and ownership.owner_dir == mounted_dir


def _release_idle_same_session(
    exam: Any,
    identity: ExamSessionIdentity,
    ownership: ScorebookOwnership,
    *,
    on_status: Callable[[str], None],
    on_info: Callable[[str, str], None],
    on_error: Callable[[str, str], None],
) -> tuple[bool, bool]:
    """重开同场空闲台账前先释放旧写者，保证单写者与只读零写盘；返回 ``(ok, released_mounted)``。"""
    scorebooks = exam.host.exam_scorebooks
    if _is_same_mounted_book(exam, ownership):
        exam.persist_session(force=False)
        old_book = exam.scorebook
        old_run_id = _mounted_run_id(exam, old_book)
        retained = snap.hand_over_scorebook(exam.host, old_book)
        if retained:
            blocked = scorebooks.inspect_owner(identity.run_id, identity.run_dir)
            scorebooks.mount(old_book, run_id=old_run_id)
            _report_mount_block(blocked, on_status=on_status, on_info=on_info, on_error=on_error)
            return False, False
        exam.clear_scorebook_state()
        return True, True
    if ownership.owner_run_id:
        scorebooks.unregister(ownership.owner_run_id, close=True)
    return True, False


def commit_loaded_scorebook(exam: Any, loaded: LoadedExamSession) -> bool:
    """``ExamController.load_loaded_session`` 的纵深防御：校验所有权、移交旧台账并安全登记新台账。"""
    scorebooks = exam.host.exam_scorebooks
    prev_book = exam.scorebook
    if prev_book is not loaded.scorebook:
        ownership = query_mount_ownership(scorebooks, loaded.run_id, loaded.run_dir)
        if not ownership.can_mount:
            close_unmounted_scorebook(loaded.scorebook)
            is_err, title, msg, status = format_mount_block_notice(ownership)
            exam.status(status)
            exam.alert(title, msg, error=is_err)
            return False

    prev_run_id = _mounted_run_id(exam, prev_book) if prev_book is not None else ""
    retained_prev = False
    if prev_book is not None and prev_book is not loaded.scorebook:
        retained_prev = snap.hand_over_scorebook(exam.host, prev_book)
        exam.scorebook = None

    try:
        snap.mount_loaded_scorebook(exam.host, loaded)
    except ScorebookOwnershipError as exc:
        close_unmounted_scorebook(loaded.scorebook)
        if prev_book is not None and retained_prev:
            scorebooks.mount(prev_book, run_id=prev_run_id)
            exam.scorebook = prev_book
        elif prev_book is not None:
            exam.clear_scorebook_state()
            exam.refresh_rows()
        is_err, title, msg, status = format_mount_block_notice(exc.ownership)
        exam.status(status)
        exam.alert(title, msg, error=is_err)
        return False
    return True


def open_history_session(
    exam: Any,
    panel: Any,
    review: Any,
    run_dir: Path,
    *,
    on_sync: Callable[[], None],
    on_info: Callable[[str, str], None],
    on_error: Callable[[str, str], None],
) -> LoadedExamSession | None:
    """历史复核与断点续考共用的唯一挂载入口：建写者前先查所有权，通过后再读盘并挂载。"""
    identity = inspect_exam_session_identity(run_dir)
    ownership = query_mount_ownership(exam.host.exam_scorebooks, identity.run_id, identity.run_dir)
    if not ownership.can_mount:
        _report_mount_block(
            ownership, on_status=panel.set_status, on_info=on_info, on_error=on_error
        )
        return None

    released_mounted = False
    if ownership.status == "same_session_idle":
        ok, released_mounted = _release_idle_same_session(
            exam,
            identity,
            ownership,
            on_status=panel.set_status,
            on_info=on_info,
            on_error=on_error,
        )
        if not ok:
            return None

    try:
        loaded = load_exam_session(run_dir)
    except Exception:
        if released_mounted:
            exam.refresh_rows()
        raise

    if not exam.load_loaded_session(loaded, timing=None):
        if released_mounted:
            exam.refresh_rows()
        return None
    panel.close_dialogs()
    review.close_detail()
    if loaded.exam_config is not None:
        panel.set_config(loaded.exam_config)
    panel.set_timing(exam.session.config)
    panel.switch_tab("run")
    on_sync()
    msg = "；".join(loaded.warnings) if loaded.warnings else f"已打开历史场次：{loaded.run_id}"
    panel.set_status(msg)
    return loaded
