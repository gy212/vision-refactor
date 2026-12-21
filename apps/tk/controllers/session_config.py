# -*- coding: utf-8 -*-
"""实时会话的纯配置与站位端口：界面状态快照、会话配置组装、线程数与旋转计算、工作流站位检测端口。

本模块不依赖 ``tkinter``，供桌面会话控制器、视图默认项、工作流宿主与无头单元测试直接复用。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import os
from typing import Any

from core.foundation import EXAM_ROI, EXAM_ROI_ROTATE, PreferenceStore
from core.live import LiveControls, SessionConfig, camera_session, video_session
from core.media import PRIMARY, SECONDARY, CaptureSpec
from core.workflows import NORMAL

from apps.tk.controllers.shared_settings import commit_shared_roi, format_roi_summary

ROTATIONS = (0, 90, 180, 270)


def clamp_workers(n: int) -> int:
    """将离线线程数钳制到闭区间 [1, os.cpu_count()]；无法确定核心数时上界回退为 1。"""
    cpu = os.cpu_count()
    upper = cpu if cpu and cpu >= 1 else 1
    try:
        value = int(n)
    except (TypeError, ValueError):
        value = 1
    return min(max(value, 1), upper)


def default_workers() -> int:
    """主预览默认并行 worker 数：留 2 个核给 UI/采集/系统，上限 8（6 worker 已达 ~57fps，再多只换来内存占用）。"""
    cpu = os.cpu_count() or 4
    return max(2, min(8, cpu - 2))


def next_rotation_cw(degrees: int) -> int:
    """顺时针旋转 90°（0→90→180→270→0）；非法值按 0 处理。"""
    return ((degrees if degrees in ROTATIONS else 0) + 90) % 360


@dataclass(frozen=True)
class UiState:
    """开始时冻结的界面设置；模式要求经 ``ModeManager.session_settings`` 叠加在它上面。"""

    source: str
    pose_variant: str
    workers: int
    enable_hands: bool
    source2: str | None = None
    online_match_enabled: bool = True
    rotate: int = 0
    rotate2: int = 0
    record_skeleton: bool = False
    auto_compare: bool = True  # 双摄录制结束后是否自动比对；False 为仅录制
    capture_size: tuple[int, int] = NORMAL.requirements.fmt.size
    capture_policy: str = NORMAL.requirements.fmt.policy  # 驱动给不出请求尺寸时的处理（D-6、D-17）
    camera_names: tuple[tuple[int, str], ...] = ()  # 按编号记下的设备名（V-3）
    camera_device_ids: tuple[tuple[int, str], ...] = ()  # 按编号记下的规范化硬件标识


def session_spec(state: UiState, source: str) -> CaptureSpec:
    width, height = state.capture_size
    idx = int(source)
    return CaptureSpec(
        idx,
        int(width),
        int(height),
        expected_name=dict(state.camera_names).get(idx),
        policy=state.capture_policy,
        device_id=dict(state.camera_device_ids).get(idx),
    )


def session_config(state: UiState) -> SessionConfig:
    """把冻结的界面状态换成会话配置；四种循环的差异由设计文档 §8.2 的表决定。"""
    if not state.source.isdigit():
        return video_session(
            state.source,
            pose_variant=state.pose_variant,
            enable_hands=state.enable_hands,
            workers=state.workers,
        )
    cameras = {PRIMARY: session_spec(state, state.source)}
    if state.source2:
        cameras[SECONDARY] = session_spec(state, state.source2)
    return camera_session(
        cameras,
        pose_variant=state.pose_variant,
        enable_hands=state.enable_hands,
        workers=state.workers,
        skeleton=bool(state.record_skeleton),
        online_match=bool(state.online_match_enabled),
    )


class OccupancyPort:
    """工作流的站位检测端口（``OccupancyControl``）：按所有者武装会话内的站位检测。"""

    def __init__(self, controls: LiveControls, owner: str) -> None:
        self._controls = controls
        self._owner = owner

    def arm(self, armed: bool) -> None:
        self._controls.arm_occupancy(self._owner, bool(armed))

    def set_roi(self, roi) -> None:
        self._controls.set_roi(roi)


def save_shared_roi(
    roi: Sequence[object],
    *,
    controls: LiveControls,
    rotate: int | None = None,
    store: PreferenceStore | None = None,
) -> tuple[float, float, float, float]:
    """校验并严格保存练考共用的站位黄框 ROI 与主摄旋转角度，落盘成功后同步到 ``LiveControls``。"""
    resolved_rotate = controls.rotation_of(PRIMARY) if rotate is None else rotate
    coords = commit_shared_roi(roi, rotate=resolved_rotate, store=store)
    controls.set_roi(coords)
    return coords


def align_primary_rotation_from_prefs(
    controls: LiveControls,
    *,
    session_active: bool,
    store: PreferenceStore | None = None,
) -> int:
    """会话未运行时，若主摄尚未手动旋转且偏好保存了 ROI 旋转角，则自动对齐。"""
    current = int(controls.rotation_of(PRIMARY))
    if session_active or current != 0:
        return current
    saved = int((PreferenceStore() if store is None else store).get(EXAM_ROI_ROTATE))
    if saved in ROTATIONS and saved != 0:
        controls.rotation[PRIMARY].set(saved)
        return saved
    return current


def update_preview_roi_overlay(
    window: Any,
    *,
    editable: bool,
    roi: Sequence[float] | None = None,
    on_change: Any = None,
    show_readonly: bool = False,
    store: PreferenceStore | None = None,
) -> tuple[float, float, float, float]:
    """练考共用：按编辑/只读/关闭状态刷新主窗预览画布上的站位黄框。"""
    target = PreferenceStore() if store is None else store
    resolved = tuple(float(v) for v in (target.get(EXAM_ROI) if roi is None else roi))
    if hasattr(window, "preview"):
        window.preview.set_roi_editable(
            bool(editable),
            resolved,
            on_change=on_change if editable else None,
            show_readonly=show_readonly,
        )
    return resolved  # type: ignore[return-value]


def load_aligned_shared_roi(
    window: Any,
    controls: LiveControls,
    *,
    session_active: bool,
    show_readonly: bool = True,
    store: PreferenceStore | None = None,
) -> tuple[float, float, float, float]:
    """进入练考模式时对齐主摄旋转、读取共享 ``EXAM_ROI`` 并同步到控件与只读黄框。"""
    align_primary_rotation_from_prefs(controls, session_active=session_active, store=store)
    roi = update_preview_roi_overlay(
        window, editable=False, show_readonly=show_readonly, store=store
    )
    controls.set_roi(roi)
    return roi


class SharedRoiEditor:
    """练考共享站位黄框编辑器：管理编辑开关、对齐加载、偏好同步与拖拽写盘失败回滚。"""

    def __init__(
        self,
        window: Any,
        block: Any,
        controls: LiveControls,
        *,
        on_status: Callable[[str], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
        store: PreferenceStore | None = None,
        set_overlay: Callable[..., Any] | None = None,
        on_saved: Callable[[tuple[float, float, float, float]], None] | None = None,
        rotate_provider: Callable[[], int | None] | None = None,
        can_edit: Callable[[], bool] | None = None,
    ) -> None:
        self.window = window
        self.block = block
        self.controls = controls
        self._on_status = on_status
        self._on_error = on_error
        self.store = store
        self._set_overlay = set_overlay
        self._on_saved = on_saved
        self._rotate_provider = rotate_provider
        self._can_edit = can_edit
        self.editing = False

    def _apply_overlay(
        self,
        *,
        editable: bool,
        roi: Sequence[float] | None = None,
        on_change: Any = None,
        show_readonly: bool = False,
    ) -> tuple[float, float, float, float]:
        if self._set_overlay is not None:
            result = self._set_overlay(
                editable=bool(editable),
                roi=roi,
                on_change=on_change if editable else None,
                show_readonly=show_readonly,
            )
            if result is not None:
                return tuple(float(v) for v in result)  # type: ignore[return-value]
            if roi is not None:
                return tuple(float(v) for v in roi)  # type: ignore[return-value]
            return self.controls.occupancy.get().roi
        return update_preview_roi_overlay(
            self.window,
            editable=editable,
            roi=roi,
            on_change=on_change,
            show_readonly=show_readonly,
            store=self.store,
        )

    def sync(
        self,
        editable: bool,
        *,
        roi: Sequence[float] | None = None,
        show_readonly: bool = False,
    ) -> tuple[float, float, float, float]:
        """按编辑、只读或关闭状态同步控制按钮与主窗预览黄框叠加层。"""
        self.editing = bool(editable)
        if hasattr(self.block, "set_roi_editing"):
            self.block.set_roi_editing(self.editing)
        return self._apply_overlay(
            editable=self.editing,
            roi=roi,
            on_change=self.on_drag_changed if self.editing else None,
            show_readonly=show_readonly,
        )

    def load_aligned(
        self, *, session_active: bool, show_readonly: bool = True
    ) -> tuple[float, float, float, float]:
        """进入练考模式时对齐主摄旋转、读取共享 ROI 并复位为只读黄框。"""
        roi = load_aligned_shared_roi(
            self.window,
            self.controls,
            session_active=session_active,
            show_readonly=show_readonly,
            store=self.store,
        )
        self.editing = False
        if hasattr(self.block, "set_roi_editing"):
            self.block.set_roi_editing(False)
        return roi

    def sync_from_prefs(self) -> tuple[float, float, float, float]:
        """将偏好中最新保存的共享 ROI 同步到 ``LiveControls``（零写盘）。"""
        target = PreferenceStore() if self.store is None else self.store
        roi = target.get(EXAM_ROI)
        self.controls.set_roi(roi)
        return roi

    def on_drag_changed(
        self, roi_norm: Sequence[float]
    ) -> tuple[float, float, float, float] | None:
        """处理预览黄框拖拽提交；校验或写盘失败时回滚至内存已提交黄框并回调错误提示。"""
        if self._can_edit is not None and not self._can_edit():
            return None
        committed_roi = self.controls.occupancy.get().roi
        rotate = self._rotate_provider() if self._rotate_provider is not None else None
        try:
            saved = save_shared_roi(
                roi_norm, controls=self.controls, rotate=rotate, store=self.store
            )
        except (ValueError, OSError) as exc:
            self._apply_overlay(
                editable=self.editing,
                roi=committed_roi,
                on_change=self.on_drag_changed if self.editing else None,
                show_readonly=True,
            )
            if self._on_error is not None:
                self._on_error("站位黄框保存失败", str(exc))
            return None
        if self._on_saved is not None:
            self._on_saved(saved)
        if self._on_status is not None:
            self._on_status(f"站位黄框已更新：{format_roi_summary(saved)}")
        return saved
