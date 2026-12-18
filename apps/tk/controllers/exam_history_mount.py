# -*- coding: utf-8 -*-
"""历史考试场次挂载守卫与单写者装载编排（无 ``tkinter`` 依赖）：在途所有权预检、冲突提示与安全挂载。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.workflows import (
    LoadedExamSession,
    ScorebookOwnership,
    ScorebookOwnershipError,
    close_scorebook_no_flush,
    inspect_exam_session_identity,
    load_exam_session,
)

from apps.tk.controllers import exam_snapshot as snap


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


def query_mount_ownership(
    scorebooks: Any,
    run_id: str,
    session_dir: Path | str | None,
) -> ScorebookOwnership:
    """先尝试回收/重试该场次已完结的移交台账，再只读查询当前所有权。"""
    scorebooks.flush_detached(run_id=run_id, session_dir=session_dir)
    return scorebooks.inspect_owner(run_id, session_dir)


def _reset_exam_session_to_draft(exam: Any) -> None:
    """清空已释放台账遗留的陈旧会话行与场次号并恢复全局草稿配置。"""
    exam.clear_scorebook_state()
    exam.session.load_roster([])
    exam.session.run_id = ""
    if exam.on_roster_replaced is not None:
        exam.on_roster_replaced()
    exam.refresh_rows()


def _reset_after_released_mount_failure(
    exam: Any,
    panel: Any,
    review: Any,
    *,
    on_sync: Callable[[], None],
) -> None:
    """旧在屏台账已释放但后续装载失败时，清理弹窗/详情页、清空陈旧行并恢复全局草稿。"""
    panel.close_dialogs()
    review.close_detail()
    _reset_exam_session_to_draft(exam)
    on_sync()


def _restore_prev_after_mount_failure(
    exam: Any,
    scorebooks: Any,
    prev_book: Any,
    prev_run_id: str,
    *,
    retained_prev: bool,
) -> None:
    if prev_book is None:
        return
    if retained_prev:
        scorebooks.mount(prev_book, run_id=prev_run_id)
        exam.scorebook = prev_book
    else:
        _reset_exam_session_to_draft(exam)


def commit_loaded_scorebook(exam: Any, loaded: LoadedExamSession) -> bool:
    """``ExamController.load_loaded_session`` 的纵深防御：校验所有权、移交旧台账并安全登记新台账。"""
    scorebooks = exam.host.exam_scorebooks
    prev_book = exam.scorebook
    if prev_book is not loaded.scorebook:
        try:
            ownership = query_mount_ownership(scorebooks, loaded.run_id, loaded.run_dir)
        except Exception:
            close_scorebook_no_flush(loaded.scorebook)
            raise
        if not ownership.can_mount:
            close_scorebook_no_flush(loaded.scorebook)
            is_err, title, msg, status = format_mount_block_notice(ownership)
            exam.status(status)
            exam.alert(title, msg, error=is_err)
            return False

    prev_run_id = (
        str(getattr(prev_book, "run_id", "") or exam.session.run_id or "").strip()
        if prev_book is not None
        else ""
    )
    retained_prev = False
    if prev_book is not None and prev_book is not loaded.scorebook:
        try:
            retained_prev = snap.hand_over_scorebook(exam.host, prev_book)
        except Exception:
            close_scorebook_no_flush(loaded.scorebook)
            raise
        exam.scorebook = None

    try:
        snap.mount_loaded_scorebook(exam.host, loaded)
    except ScorebookOwnershipError as exc:
        close_scorebook_no_flush(loaded.scorebook)
        _restore_prev_after_mount_failure(
            exam, scorebooks, prev_book, prev_run_id, retained_prev=retained_prev
        )
        is_err, title, msg, status = format_mount_block_notice(exc.ownership)
        exam.status(status)
        exam.alert(title, msg, error=is_err)
        return False
    except Exception:
        close_scorebook_no_flush(loaded.scorebook)
        _restore_prev_after_mount_failure(
            exam, scorebooks, prev_book, prev_run_id, retained_prev=retained_prev
        )
        raise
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
    """历史复核与断点续考共用的唯一挂载入口：建写者前经 L5 校验并释放空闲同场，再读盘挂载。"""
    scorebooks = exam.host.exam_scorebooks
    identity = inspect_exam_session_identity(run_dir)
    scorebooks.flush_detached(run_id=identity.run_id, session_dir=identity.run_dir)
    current_book = exam.scorebook
    release_res = scorebooks.release_idle_owner(
        identity.run_id,
        identity.run_dir,
        keep_mounted_on_failure=current_book,
        before_release=lambda book: (
            exam.persist_session(force=False) if book is current_book else None
        ),
    )
    released_mounted = current_book is not None and any(
        book is current_book for book in release_res.released_books
    )
    if released_mounted:
        exam.clear_scorebook_state()
    if not release_res.released:
        if released_mounted:
            _reset_after_released_mount_failure(exam, panel, review, on_sync=on_sync)
        if release_res.blocked_ownership is not None:
            _report_mount_block(
                release_res.blocked_ownership,
                on_status=panel.set_status,
                on_info=on_info,
                on_error=on_error,
            )
        return None

    try:
        loaded = load_exam_session(run_dir)
        mounted = exam.load_loaded_session(loaded, timing=None)
    except Exception:
        if released_mounted or (current_book is not None and exam.scorebook is None):
            _reset_after_released_mount_failure(exam, panel, review, on_sync=on_sync)
        raise

    if not mounted:
        if released_mounted or (current_book is not None and exam.scorebook is None):
            _reset_after_released_mount_failure(exam, panel, review, on_sync=on_sync)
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
