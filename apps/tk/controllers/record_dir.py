# -*- coding: utf-8 -*-
"""录制根目录的唯一状态更新与解析入口：统一初始化、只读查询、手填确认、开录确认与目录选择。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.foundation import outputs_dir, resolve_record_dir, save_record_dir

from apps.tk.controllers.flags import LiveFlags


def _is_existing_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _apply(
    panel: Any,
    resolved: Path,
    *,
    sync_ui: bool,
    persist: bool,
    save: Callable[[Path | str], None],
) -> Path:
    """唯一更新落点：按需回写输入框与持久化偏好。"""
    text = str(resolved)
    if sync_ui and panel.record_dir_var.get() != text:
        panel.record_dir_var.set(text)
    if persist:
        save(resolved)
    return resolved


def init(panel: Any, initial: Path | str | None) -> Path:
    """启动时归一化初始录制根目录并同步到界面，返回已确认目录。"""
    confirmed, _ = resolve_record_dir(initial, outputs_dir)
    return _apply(panel, confirmed, sync_ui=True, persist=False, save=save_record_dir)


def query(panel: Any, confirmed: Path) -> Path:
    """只读查询当前生效录制根目录；空值或非法输入统一沿用已确认目录。"""
    return resolve_record_dir(panel.record_dir_var.get(), confirmed)[0]


def commit_typed(
    panel: Any,
    confirmed: Path,
    flags: LiveFlags,
    *,
    save: Callable[[Path | str], None] = save_record_dir,
    on_status: Callable[[str], None] | None = None,
) -> Path:
    """确认手填的已存在目录；空值、非法或不存在时回退输入框为已确认目录并提示原因。"""
    if flags.closing or not panel.is_open():
        return confirmed
    raw = str(panel.record_dir_var.get() or "").strip()
    resolved, valid = resolve_record_dir(raw, confirmed)
    if valid and _is_existing_dir(resolved):
        return _apply(
            panel,
            resolved,
            sync_ui=True,
            persist=(resolved != confirmed),
            save=save,
        )
    _apply(panel, confirmed, sync_ui=True, persist=False, save=save)
    if on_status is not None:
        if not raw:
            on_status("录制目录不能为空，已恢复为当前保存目录。")
        elif not valid:
            on_status(f"录制目录路径无效：{raw}，已恢复为当前保存目录。")
        else:
            on_status(f"录制目录不存在：{resolved}，已恢复为当前保存目录。")
    return confirmed


def confirm_begin(
    panel: Any,
    confirmed: Path,
    *,
    save: Callable[[Path | str], None] = save_record_dir,
) -> Path:
    """开录时统一解析并确认录制根目录：回写规范路径并持久化，空值或非法输入回退已确认目录。"""
    resolved, _ = resolve_record_dir(panel.record_dir_var.get(), confirmed)
    return _apply(panel, resolved, sync_ui=True, persist=True, save=save)


def choose(
    panel: Any,
    confirmed: Path,
    flags: LiveFlags,
    *,
    save: Callable[[Path | str], None] = save_record_dir,
) -> Path:
    """打开文件夹选择器；取消、非法或模态期间关窗时不改动界面、状态与偏好。"""
    if flags.closing or not panel.is_open():
        return confirmed
    candidate = query(panel, confirmed)
    initial = candidate if _is_existing_dir(candidate) else confirmed
    chosen = panel.ask_record_dir(str(initial))
    if flags.closing or not panel.is_open():
        return confirmed
    resolved, valid = resolve_record_dir(chosen, confirmed)
    if not valid:
        return confirmed
    return _apply(panel, resolved, sync_ui=True, persist=True, save=save)
