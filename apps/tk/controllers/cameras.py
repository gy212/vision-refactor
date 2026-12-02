# -*- coding: utf-8 -*-
"""摄像头选择：后台枚举、正/侧下拉与偏好设备的恢复和持久化、按模式冻结采集规格，并经 ``CameraService`` 声明预热。

所有摄像头打开都经 ``CameraService`` 的池；枚举结果经 dispatcher 回到 Tk 线程，关窗后不再触碰控件。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from core.foundation import (
    CameraEndpointPref,
    CameraSelectionPref,
    load_camera_selection,
    save_camera_selection,
)
from core.live import CameraInput, FrameInput, SessionConfig, VideoFileInput
from core.media import (
    PRIMARY,
    SECONDARY,
    CameraService,
    CaptureSpec,
    ProcessCamera,
    apply_primary_selection,
    apply_secondary_selection,
    endpoint_from_device,
    pick_restored_labels,
    resolve_camera_selection,
)
from core.media import CameraDevice as CameraEntry
from core.workflows import ModeManager

from apps.tk.input_source import InputSourceState
from apps.tk.controllers.flags import LiveFlags

_logger = logging.getLogger(__name__)

NO_SECOND_CAMERA = "无（单摄像头）"  # 第二摄像头下拉的「不选」项（双摄双面视图，issue #57）
JOIN_TIMEOUT_S = 0.05  # 取消预热时每次 join 的片段，避免 Tk 主线程长时间无响应
RELEASE_WAIT_S = 3.0  # 关窗时等待采集进程真实退出的预算


def open_camera_process(
    index: int,
    *,
    width: int,
    height: int,
    stop_event: threading.Event,
    expected_name: str | None = None,
    expected_device_id: str | None = None,
    policy: str = "prefer",
) -> Any:
    """池的唯一打开入口：每路一个 spawn 采集进程（调用时解析模块级 ``ProcessCamera``）。"""
    kwargs: dict[str, Any] = {
        "width": width,
        "height": height,
        "stop_event": stop_event,
        "expected_name": expected_name,
        "policy": policy,
    }
    if expected_device_id is not None:
        kwargs["expected_device_id"] = expected_device_id
    return ProcessCamera(index, **kwargs)


def make_camera_service() -> CameraService:
    return CameraService(capture_factory=open_camera_process, join_timeout=JOIN_TIMEOUT_S)


class CameraController:
    """``view`` 是 ``CapturePanel``（下拉、刷新按钮、输入源提示）；``set_status`` 写状态栏。"""

    def __init__(
        self,
        view: Any,
        service: CameraService,
        *,
        modes: ModeManager,
        flags: LiveFlags,
        post: Callable[..., Any],
        session_active: Callable[[], bool],
        set_status: Callable[[str], None],
    ) -> None:
        self.view = view
        self.service = service
        self.modes = modes
        self.flags = flags
        self._post = post
        self._session_active = session_active
        self._set_status = set_status
        self.entries: list[CameraEntry] = []
        self.source = InputSourceState()
        self.preferred_selection: CameraSelectionPref = load_camera_selection()
        self._deferred_snapshot: tuple[list[CameraEntry], bool] | None = None
        self.enumerating = threading.Event()

    @property
    def preferred_primary(self) -> int | None:
        return self.preferred_selection.primary.index

    @preferred_primary.setter
    def preferred_primary(self, value: int | None) -> None:
        self.preferred_selection = replace(
            self.preferred_selection, primary=CameraEndpointPref(index=value)
        )

    @property
    def preferred_secondary(self) -> int | None:
        return self.preferred_selection.secondary.index

    @preferred_secondary.setter
    def preferred_secondary(self, value: int | None) -> None:
        self.preferred_selection = replace(
            self.preferred_selection, secondary=CameraEndpointPref(index=value)
        )

    # ------------------------------------------------------------------ 枚举
    def start_enumeration(self) -> None:
        """后台枚举可用摄像头；结果经 dispatcher 在 Tk 线程应用（兜底探测跳过池占用的设备，V-6）。"""
        if self.enumerating.is_set():
            return
        self.enumerating.set()
        self.set_refresh_enabled()
        self.view.camera_combo.configure(state="disabled")
        self.view.camera_combo_2.configure(state="disabled")
        self.service.refresh(
            on_done=lambda snapshot: self._post(
                lambda: self.apply_entries(list(snapshot.devices), snapshot.ok)
            )
        )

    def refresh(self) -> None:
        """刷新列表；会话中或枚举中忽略。刷新不放弃预热（V-6）。"""
        if self._session_active() or self.enumerating.is_set():
            return
        self.start_enumeration()

    def set_refresh_enabled(self) -> None:
        """仅当非枚举中且没有会话时启用刷新；双路有效且不同时启用一键互换。"""
        enabled = not self.enumerating.is_set() and not self._session_active()
        self.view.refresh_btn.configure(state="normal" if enabled else "disabled")
        swap_btn = getattr(self.view, "swap_btn", None)
        if swap_btn is not None:
            primary, secondary = self.selected_indices()
            can_swap = (
                enabled
                and primary is not None
                and secondary is not None
                and primary != secondary
                and self.label_for(primary) is not None
                and self.label_for(secondary) is not None
            )
            swap_btn.configure(state="normal" if can_swap else "disabled")

    def apply_pending_entries(self, *, rewarm: bool = True) -> bool:
        """会话结束后补应用运行期间到达的枚举结果；无缓存或会话仍活跃时返回 False。"""
        if self._deferred_snapshot is None or self._session_active():
            return False
        entries, ok = self._deferred_snapshot
        self._deferred_snapshot = None
        self.apply_entries(entries, ok, rewarm=rewarm)
        return True

    def apply_entries(self, entries: list[CameraEntry], ok: bool, *, rewarm: bool = True) -> None:
        """重建两个下拉并按硬件身份优先恢复偏好；会话活跃时仅缓存，不解锁控件或篡改当前源。"""
        try:
            if self._session_active():
                self._deferred_snapshot = (list(entries), bool(ok))
                return
            self._deferred_snapshot = None
            if not ok:
                self._set_status("刷新摄像头失败，已保留原有列表。")
                if self.entries:
                    self.view.camera_combo.configure(state="readonly")
                    self.view.camera_combo_2.configure(state="readonly")
                if rewarm:
                    self.sync_warmup()
                return
            self.entries = list(entries)
            if not entries:
                self._show_no_cameras()
                return
            labels = [entry.label for entry in entries]
            labels_2 = [NO_SECOND_CAMERA] + labels
            self.view.camera_combo.configure(values=labels, state="readonly")
            self.view.camera_combo_2.configure(values=labels_2, state="readonly")
            resolved = resolve_camera_selection(entries, self.preferred_selection)
            pri_label, sec_label = pick_restored_labels(
                entries,
                self.preferred_selection,
                resolved,
                current_primary=self.view.camera_choice.get(),
                current_secondary=self.view.camera_choice_2.get(),
                no_second_label=NO_SECOND_CAMERA,
            )
            self.view.camera_choice.set(pri_label)
            self.view.camera_choice_2.set(sec_label)
            # 两个选择都稳定后再统一同步预热，避免先按旧的第二路选择启动一次无效预热。
            self._select(pri_label, rewarm=rewarm)
            if resolved.notice:
                self._set_status(resolved.notice)
        finally:
            self.enumerating.clear()
            self.set_refresh_enabled()

    def _show_no_cameras(self) -> None:
        self.view.camera_combo.configure(values=[], state="disabled")
        self.view.camera_choice.set("")
        self.view.source_hint_var.set("未检测到可用摄像头")
        if self.source.kind == "camera":
            self.source.clear()
        self.release_warmups()
        self.view.camera_combo_2.configure(values=[NO_SECOND_CAMERA], state="disabled")
        self.view.camera_choice_2.set(NO_SECOND_CAMERA)

    # ------------------------------------------------------------------ 选择
    def _entry_for_label(self, label: str) -> CameraEntry | None:
        return next((entry for entry in self.entries if entry.label == label), None)

    def index_for(self, label: str) -> int | None:
        return next((entry.index for entry in self.entries if entry.label == label), None)

    def label_for(self, index: int | None) -> str | None:
        return next((entry.label for entry in self.entries if entry.index == index), None)

    def _select(self, label: str, *, rewarm: bool = True) -> None:
        index = self.index_for(label)
        if index is not None:
            self.source.select_camera(index)
            self.view.source_hint_var.set(self.source.hint_text())
            if rewarm:
                self.sync_warmup()

    def primary_selected(self) -> None:
        label = self.view.camera_choice.get()
        entry = self._entry_for_label(label)
        if entry is None:
            return
        self.preferred_selection, cleared = apply_primary_selection(
            self.preferred_selection, entry, self._entry_for_label(self.secondary_label())
        )
        if cleared or self.secondary_label() == label:
            self.view.camera_choice_2.set(NO_SECOND_CAMERA)
        self._select(label)
        save_camera_selection(self.preferred_selection)
        self.set_refresh_enabled()
        if cleared:
            self._set_status("正面摄像头已改选为原侧面设备，已清空侧面绑定，请重新选择侧面摄像头。")

    def secondary_selected(self) -> None:
        label = self.view.camera_choice_2.get()
        entry = self._entry_for_label(label)
        if label != NO_SECOND_CAMERA and entry is None:
            return
        primary_label = (self.view.camera_choice.get() or "").strip()
        chosen = None if label == NO_SECOND_CAMERA else entry
        next_pref, conflicted = apply_secondary_selection(
            self.preferred_selection, chosen, self._entry_for_label(primary_label)
        )
        if conflicted:
            sec = resolve_camera_selection(self.entries, self.preferred_selection).secondary.device
            restore = sec.label if sec and sec.label != primary_label else NO_SECOND_CAMERA
            self.view.camera_choice_2.set(restore)
            self.set_refresh_enabled()
            self._set_status(
                f"侧面摄像头不能与正面相同（「{label}」），已保留原绑定配置，请选择其他摄像头。"
            )
            return
        self.preferred_selection = next_pref
        save_camera_selection(self.preferred_selection)
        self.sync_warmup()
        self.set_refresh_enabled()

    def swap_cameras(self) -> bool:
        """一键互换正面（主摄）与侧面（侧摄）绑定，统一更新持久化偏好与预热。"""
        if self._session_active() or self.enumerating.is_set():
            return False
        pri_entry = self._entry_for_label((self.view.camera_choice.get() or "").strip())
        sec_entry = self._entry_for_label(self.secondary_label())
        if pri_entry is None or sec_entry is None or pri_entry.index == sec_entry.index:
            return False
        self.view.camera_choice.set(sec_entry.label)
        self.view.camera_choice_2.set(pri_entry.label)
        self.preferred_selection = CameraSelectionPref(
            primary=endpoint_from_device(sec_entry),
            secondary=endpoint_from_device(pri_entry),
        )
        self._select(sec_entry.label)
        save_camera_selection(self.preferred_selection)
        self.set_refresh_enabled()
        self._set_status(f"已互换正/侧摄像头：正面 → {sec_entry.label}，侧面 → {pri_entry.label}")
        return True

    def secondary_label(self) -> str:
        """第二路下拉的当前文本；未选为空串。"""
        label = (self.view.camera_choice_2.get() or "").strip()
        return "" if label == NO_SECOND_CAMERA else label

    def dual_selection_problem(self, role_label: str = "学生练习") -> str | None:
        """练习或考试需要正/侧双摄；返回缺少或冲突的选择，齐全返回 None。"""
        sec = self.secondary_label()
        if not sec:
            return f"{role_label}需要正/侧双摄像头，请选择第二摄像头（侧面）。"
        pri = (self.view.camera_choice.get() or "").strip()
        if not pri:
            return "请选择第一摄像头（正面）。"
        pri_idx = self.index_for(pri)
        sec_idx = self.index_for(sec)
        if pri == sec or (pri_idx is not None and pri_idx == sec_idx):
            return f"{role_label}需要两个不同的摄像头，第一与第二摄像头不能同选「{pri}」。"
        return None

    def selected_indices(self) -> tuple[int | None, int | None]:
        primary = (
            int(self.source.value)
            if self.source.kind == "camera" and self.source.value.isdigit()
            else None
        )
        label = self.secondary_label()
        secondary = self.index_for(label) if label else None
        if primary is None or secondary == primary:
            secondary = None
        return primary, secondary

    # ------------------------------------------------------------------ 采集规格与预热
    def capture_size(self) -> tuple[int, int]:
        """当前模式的请求尺寸；只在主线程构造 spec 时读取一次，随后冻结。"""
        return self.modes.current.requirements.fmt.size

    def capture_policy(self) -> str:
        """三种模式都严格要求 1080p，驱动给不出时失败并提示设备不支持（D-6、D-17）。"""
        return self.modes.current.requirements.fmt.policy

    def camera_names(self) -> tuple[tuple[int, str], ...]:
        """枚举得到的设备名，供打开时复核（V-3）；没有名称的设备不复核。"""
        return tuple(
            (entry.index, entry.name) for entry in self.entries if getattr(entry, "name", None)
        )

    def camera_device_ids(self) -> tuple[tuple[int, str], ...]:
        """枚举得到的规范化硬件标识，供打开复核与 ``capture.json`` 记录。"""
        return tuple(
            (entry.index, entry.device_id)
            for entry in self.entries
            if getattr(entry, "device_id", None)
        )

    def spec(self, index: int) -> CaptureSpec:
        width, height = self.capture_size()
        idx = int(index)
        return CaptureSpec(
            idx,
            width,
            height,
            expected_name=dict(self.camera_names()).get(idx),
            policy=self.capture_policy(),
            device_id=dict(self.camera_device_ids()).get(idx),
        )

    def sync_warmup(self, *, allow_running: bool = False) -> None:
        """按两个下拉和当前模式声明预热需求；配置一致则复用，不一致由池重新协商。"""
        if self.flags.closing or (self._session_active() and not allow_running):
            return
        primary, secondary = self.selected_indices()
        specs = {
            role: self.spec(index)
            for role, index in ((PRIMARY, primary), (SECONDARY, secondary))
            if index is not None
        }
        try:
            self.service.prepare(specs)
        except Exception as exc:
            self.release_warmups()
            self._set_status(f"摄像头预热失败：{exc}")

    def release_warmups(self) -> None:
        """放弃所有预热；释放在后台完成，重开同编号时由池等待真实释放。"""
        try:
            self.service.prepare({})
        except Exception:
            _logger.debug("释放摄像头预热失败", exc_info=True)

    def make_input(self, config: SessionConfig) -> FrameInput:
        """会话输入：视频文件直接读；摄像头只登记设备句柄，等待与接管在会话线程上进行。"""
        if config.is_file:
            return VideoFileInput(config.video_path)
        return CameraInput(self.service.open_stream(config.cameras))

    def close(self) -> None:
        """关窗：关闭池并在预算内等待采集进程真实退出；超时由诊断日志记录。"""
        try:
            self.service.close(RELEASE_WAIT_S)
        except Exception:
            _logger.warning("关闭摄像头服务失败", exc_info=True)
