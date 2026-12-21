# -*- coding: utf-8 -*-
"""结果页证据帧异步加载控制器：封装原帧预取器、选择与放大双代次隔离及主线程回调桥接。

纯 Python 无 ``tkinter`` 与 ``PIL.ImageTk`` 依赖，也不反向导入 ``apps.tk.views``；
内部 ``_lock`` 为严格叶子锁，绝不持锁调用预取器、``post`` 或视图渲染回调。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

import numpy as np

from core.foundation import Epoch
from core.reporting import (
    DEFAULT_RAW_FRAME_BUDGET_BYTES,
    CheckViewSelector,
    EvidenceFramePrefetcher,
    FrameDeliveryCallback,
    NormalizedCheck,
    RawFrameKey,
)

Post = Callable[[Callable[[], Any]], Any]


@dataclass(frozen=True)
class FrameLoadOutcome:
    """一次 ``load_targets`` 提交的同步结果：立即就绪的原帧与待后台投递的视角集合。"""

    ready: dict[str, np.ndarray | None]
    pending_views: frozenset[str]


class EvidenceFrameLoader:
    """管理单结果页实例的异步取帧、放大回读去重、代次防串图与生命周期关闭。"""

    def __init__(
        self,
        post: Post,
        *,
        max_bytes: int = DEFAULT_RAW_FRAME_BUDGET_BYTES,
    ) -> None:
        self._post = post
        self._prefetcher = EvidenceFramePrefetcher(max_bytes=max_bytes)
        self._lock = threading.Lock()
        self._selection_epoch = Epoch()
        self._zoom_epoch = Epoch()
        self._closed = False
        self._active_frame_req_id: int | None = None
        self._active_zoom_req_id: int | None = None
        self._pending_frame_views: set[str] = set()
        self._delivered_frame_views: set[str] = set()
        self._pending_zoom_view: str | None = None
        self._zoom_delivered = False

    @property
    def cache_bytes(self) -> int:
        return self._prefetcher.cache_bytes

    @property
    def max_bytes(self) -> int:
        return self._prefetcher.max_bytes

    @property
    def cached_frame_count(self) -> int:
        return self._prefetcher.cached_frame_count

    @property
    def is_loading(self) -> bool:
        with self._lock:
            return bool(self._pending_frame_views)

    @property
    def has_pending_zoom(self) -> bool:
        with self._lock:
            return self._pending_zoom_view is not None

    def is_view_loading(self, view: str) -> bool:
        """指定视角当前是否仍在等待异步取帧回投。"""
        with self._lock:
            return view in self._pending_frame_views

    def has_raw_frame(self, key: RawFrameKey) -> bool:
        return self._prefetcher.has_raw_frame(key)

    def resolve_target(
        self,
        record: Mapping[str, Any],
        view: str,
        frame_idx: int,
        video_dir: Path | None,
        *,
        video_paths: Mapping[str, Path | str] | None = None,
        cache_prefix: str = "",
    ) -> tuple[Path, RawFrameKey] | tuple[None, None]:
        """解析视图本地视频路径与原帧隔离键。"""
        return self._prefetcher.resolve_target(
            record,
            view,
            frame_idx,
            video_dir,
            video_paths=video_paths,
            cache_prefix=cache_prefix,
        )

    def _reset_zoom_locked(self) -> int | None:
        old_id = self._active_zoom_req_id
        self._active_zoom_req_id = None
        self._pending_zoom_view = None
        self._zoom_delivered = False
        return old_id

    def _cancel_ids(self, request_ids: Sequence[int]) -> None:
        for rid in request_ids:
            self._prefetcher.cancel_request(rid)

    def _clear_pending_locked(self) -> tuple[int, ...]:
        frame_id, self._active_frame_req_id = self._active_frame_req_id, None
        zoom_id = self._reset_zoom_locked()
        self._pending_frame_views.clear()
        self._delivered_frame_views.clear()
        return tuple(rid for rid in (frame_id, zoom_id) if rid is not None)

    def cancel_zoom(self) -> None:
        """作废在途放大请求并取消底层订阅（命中缓存或回退图快路径前调用）。"""
        with self._lock:
            self._zoom_epoch.advance()
            old_id = self._reset_zoom_locked()
        if old_id is not None:
            self._prefetcher.cancel_request(old_id)

    def begin_selection(self) -> None:
        """推进选择与放大代次并取消旧待决请求（仅由外部 reset_frames/show_empty 调用）。"""
        with self._lock:
            self._selection_epoch.advance()
            self._zoom_epoch.advance()
            old_ids = self._clear_pending_locked()
        self._cancel_ids(old_ids)

    def load_targets(
        self,
        *,
        record_identity: str,
        resolved_targets: Mapping[str, tuple[Path, RawFrameKey]],
        uncached_targets: Mapping[str, tuple[Path, RawFrameKey]],
        on_frame_ready: FrameDeliveryCallback,
        current_check_id: str | None = None,
    ) -> FrameLoadOutcome:
        """切换当前检查项并原子替换旧订阅；已命中缓存即刻返回，未命中异步投递主线程。"""
        with self._lock:
            if self._closed:
                return FrameLoadOutcome({}, frozenset())
            sel_stamp = self._selection_epoch.advance()
            self._zoom_epoch.advance()
            old_ids = self._clear_pending_locked()
            self._pending_frame_views = set(uncached_targets)
        all_keys = frozenset(raw_key for _, raw_key in resolved_targets.values())
        if not uncached_targets:
            self._cancel_ids(old_ids)
            self._prefetcher.ensure_session(
                record_identity, resolved_targets, protected_keys=all_keys
            )
            return FrameLoadOutcome({}, frozenset())

        def _deliver_on_ui(view: str, raw_bgr: np.ndarray | None) -> None:
            with self._lock:
                if (
                    self._closed
                    or not self._selection_epoch.is_current(sel_stamp)
                    or view in self._delivered_frame_views
                ):
                    return
                self._delivered_frame_views.add(view)
                self._pending_frame_views.discard(view)
                if not self._pending_frame_views:
                    self._active_frame_req_id = None
            on_frame_ready(view, raw_bgr)

        def _on_worker_view(view: str, raw_bgr: np.ndarray | None) -> None:
            with self._lock:
                if self._closed or not self._selection_epoch.is_current(sel_stamp):
                    return
            self._post(lambda v=view, frame=raw_bgr: _deliver_on_ui(v, frame))

        try:
            res = self._prefetcher.request_frames(
                uncached_targets,
                record_identity=record_identity,
                on_view_ready=_on_worker_view,
                current_check_id=current_check_id,
                session_targets=resolved_targets,
                protected_keys=all_keys,
                replace_request_ids=old_ids,
            )
        except Exception:
            with self._lock:
                if self._selection_epoch.is_current(sel_stamp):
                    self._pending_frame_views.clear()
            raise
        return self._reconcile_frame_result(sel_stamp, res.request_id, res.ready, res.pending_views)

    def _reconcile_frame_result(
        self,
        sel_stamp: int,
        request_id: int,
        res_ready: Mapping[str, np.ndarray | None],
        res_pending: frozenset[str],
    ) -> FrameLoadOutcome:
        stale = False
        ready: dict[str, np.ndarray | None] = {}
        pending: frozenset[str] = frozenset()
        with self._lock:
            if self._closed or not self._selection_epoch.is_current(sel_stamp):
                stale = True
            else:
                self._active_frame_req_id = request_id or None
                for view, raw_bgr in res_ready.items():
                    self._pending_frame_views.discard(view)
                    if view not in self._delivered_frame_views:
                        self._delivered_frame_views.add(view)
                        ready[view] = raw_bgr
                self._pending_frame_views = set(res_pending) - self._delivered_frame_views
                pending = frozenset(self._pending_frame_views)
                if not pending:
                    self._active_frame_req_id = None
        if stale:
            if request_id:
                self._prefetcher.cancel_request(request_id)
            return FrameLoadOutcome({}, frozenset())
        return FrameLoadOutcome(ready, pending)

    def request_zoom(
        self,
        view: str,
        video_path: Path,
        raw_key: RawFrameKey,
        on_zoom_ready: FrameDeliveryCallback,
    ) -> tuple[np.ndarray | None, bool]:
        """放大看图原帧读取：命中直接返回 ``(frame, False)``；驱逐时异步回读返回 ``(None, True)``。"""
        cached = self._prefetcher.get_cached_raw(raw_key)
        if cached is not None:
            self.cancel_zoom()
            return cached, False
        with self._lock:
            if self._closed:
                return None, False
            sel_stamp = self._selection_epoch.current
            zoom_stamp = self._zoom_epoch.advance()
            old_zoom_req = self._reset_zoom_locked()
            self._pending_zoom_view = view

        def _deliver_zoom_on_ui(v: str, raw_bgr: np.ndarray | None) -> None:
            with self._lock:
                if (
                    self._closed
                    or not self._selection_epoch.is_current(sel_stamp)
                    or not self._zoom_epoch.is_current(zoom_stamp)
                    or self._zoom_delivered
                ):
                    return
                self._zoom_delivered = True
                self._pending_zoom_view = None
                self._active_zoom_req_id = None
            if raw_bgr is not None:
                on_zoom_ready(v, raw_bgr)

        def _on_worker_zoom(v: str, raw_bgr: np.ndarray | None) -> None:
            with self._lock:
                if (
                    self._closed
                    or not self._selection_epoch.is_current(sel_stamp)
                    or not self._zoom_epoch.is_current(zoom_stamp)
                ):
                    return
            self._post(lambda vv=v, frame=raw_bgr: _deliver_zoom_on_ui(vv, frame))

        replace_ids = (old_zoom_req,) if old_zoom_req is not None else ()
        try:
            res = self._prefetcher.request_frames(
                {view: (video_path, raw_key)},
                record_identity=raw_key[0],
                on_view_ready=_on_worker_zoom,
                replace_request_ids=replace_ids,
                store_in_cache=False,
                update_current_protection=False,
            )
        except Exception:
            with self._lock:
                if (
                    self._selection_epoch.is_current(sel_stamp)
                    and self._zoom_epoch.is_current(zoom_stamp)
                    and not self._zoom_delivered
                ):
                    self._pending_zoom_view = None
            raise
        return self._reconcile_zoom_result(
            view, sel_stamp, zoom_stamp, res.request_id, res.ready, res.pending_views
        )

    def _reconcile_zoom_result(
        self,
        view: str,
        sel_stamp: int,
        zoom_stamp: int,
        request_id: int,
        res_ready: Mapping[str, np.ndarray | None],
        res_pending: frozenset[str],
    ) -> tuple[np.ndarray | None, bool]:
        stale = False
        with self._lock:
            current = (
                not self._closed
                and self._selection_epoch.is_current(sel_stamp)
                and self._zoom_epoch.is_current(zoom_stamp)
            )
            if not current:
                stale = True
            elif view in res_ready:
                if not self._zoom_delivered:
                    self._zoom_delivered = True
                    self._pending_zoom_view = None
                    return res_ready[view], False
                self._pending_zoom_view = None
                return None, False
            elif self._zoom_delivered:
                self._pending_zoom_view = None
                return None, False
            elif view in res_pending:
                self._active_zoom_req_id = request_id or None
                return None, True
            else:
                self._pending_zoom_view = None
                self._active_zoom_req_id = None
                return None, False
        if stale and request_id:
            self._prefetcher.cancel_request(request_id)
        return None, False

    def prefetch_checks(
        self,
        record: Mapping[str, Any],
        checks: Sequence[NormalizedCheck],
        catalog: Mapping[str, Mapping[str, Any]],
        video_dir: Path | None,
        *,
        views: Sequence[str],
        select_views: CheckViewSelector,
        video_paths: Mapping[str, Path | str] | None = None,
        cache_prefix: str = "",
        current_check_id: str | None = None,
    ) -> bool:
        """排入其余可见检查项的后台分批预取任务。"""
        return self._prefetcher.schedule_checks(
            record,
            checks,
            catalog,
            video_dir,
            views=views,
            select_views=select_views,
            video_paths=video_paths,
            cache_prefix=cache_prefix,
            current_check_id=current_check_id,
        )

    def reset(self) -> None:
        """切换记录或清空结果页：推进双代次、清空待决状态并重置预取器。"""
        with self._lock:
            self._selection_epoch.advance()
            self._zoom_epoch.advance()
            self._clear_pending_locked()
        self._prefetcher.reset()

    def close(self, timeout: float = 2.0) -> None:
        """关闭加载器：推进双代次、丢弃待决回调并回收后台预取线程。"""
        with self._lock:
            self._closed = True
            self._selection_epoch.advance()
            self._zoom_epoch.advance()
            self._clear_pending_locked()
        self._prefetcher.close(timeout=timeout)

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """等待在途及排队取帧/预取任务结束。"""
        return self._prefetcher.wait_idle(timeout=timeout)
