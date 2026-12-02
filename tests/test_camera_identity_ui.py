# -*- coding: utf-8 -*-
"""摄像头硬件身份回绑、并发枚举锁控、双路预览视角标识与清画布、滚轮防护及一键互换的无头回归测试（WSL2 / Windows 通用）。"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from apps.tk.controllers import cameras as cameras_mod
from apps.tk.controllers.cameras import NO_SECOND_CAMERA, CameraController
from apps.tk.controllers.flags import LiveFlags
from apps.tk.controllers.session_config import UiState, session_config
from core.foundation import CameraEndpointPref, CameraSelectionPref
from core.live import LiveControls, SessionEvent, SessionOutcome
from core.media import (
    PRIMARY,
    SECONDARY,
    VIEW_LABELS,
    CameraDevice,
    CatalogSnapshot,
    CaptureSpec,
    enumerate_cameras,
)
from core.workflows import ModeManager
from tests.tk_headless_doubles import (
    FakeVar,
    FakeWidget,
    HeadlessTclError,
    isolated_tk_import_env,
)


class _SpyCaptureView:
    """无头 CapturePanel 替身：记录下拉值、状态、按钮状态与输入源提示。"""

    def __init__(self) -> None:
        self.camera_choice = FakeVar(value="")
        self.camera_choice_2 = FakeVar(value=NO_SECOND_CAMERA)
        self.source_hint_var = FakeVar(value="当前输入源：未选择")
        self.camera_combo = FakeWidget(state="readonly", values=[])
        self.camera_combo_2 = FakeWidget(state="readonly", values=[NO_SECOND_CAMERA])
        self.refresh_btn = FakeWidget(state="normal")
        self.swap_btn = FakeWidget(state="disabled")
        self.model_combo = FakeWidget(state="readonly")
        self.start_btn = FakeWidget(state="normal", text="开始")
        self.stop_btn = FakeWidget(state="disabled", text="停止")


class _FakeService:
    def __init__(self) -> None:
        self.refresh_callbacks: list[Any] = []
        self.prepared: list[dict[str, CaptureSpec]] = []

    def refresh(self, on_done=None):
        self.refresh_callbacks.append(on_done)
        return None

    def prepare(self, specs):
        self.prepared.append(dict(specs))


def _make_controller(
    *,
    active: list[bool] | None = None,
    preferred: CameraSelectionPref | None = None,
    monkeypatch: pytest.MonkeyPatch | None = None,
):
    view = _SpyCaptureView()
    service = _FakeService()
    statuses: list[str] = []
    posted: list[Any] = []
    session_flag = active if active is not None else [False]
    if monkeypatch is not None and preferred is not None:
        monkeypatch.setattr(cameras_mod, "load_camera_selection", lambda: preferred)
    controller = CameraController(
        view,
        service,
        modes=ModeManager(),
        flags=LiveFlags(),
        post=lambda cb: posted.append(cb) or True,
        session_active=lambda: session_flag[0],
        set_status=statuses.append,
    )
    return controller, view, service, statuses, posted, session_flag


# --------------------------------------------------------------------------- #
# Pillar 1 & 3：硬件身份回绑、首路非 None 保存、一键互换、并发枚举竞态
# --------------------------------------------------------------------------- #


def test_camera_controller_rebinds_swapped_same_name_cameras_by_device_id(monkeypatch):
    id_front = r"\\?\usb#vid_046d&pid_085c#7&front"
    id_side = r"\\?\usb#vid_046d&pid_085c#7&side"
    saved_pref = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, device_id=id_front, name="1080P USB Camera"),
        secondary=CameraEndpointPref(index=1, device_id=id_side, name="1080P USB Camera"),
    )
    ctrl, view, service, statuses, _posted, _active = _make_controller(
        preferred=saved_pref, monkeypatch=monkeypatch
    )

    swapped = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [("1080P USB Camera", id_side), ("1080P USB Camera", id_front)],
    )
    ctrl.apply_entries(swapped, True)

    # 发生 0↔1 编号漂移后，正面回绑到索引 1、侧面回绑到索引 0，绝不静默颠倒
    assert view.camera_choice.get() == swapped[1].label
    assert view.camera_choice_2.get() == swapped[0].label
    assert ctrl.selected_indices() == (1, 0)
    assert ctrl.spec(1).device_id == id_front
    assert ctrl.spec(0).device_id == id_side
    assert service.prepared[-1][PRIMARY].index == 1
    assert service.prepared[-1][PRIMARY].device_id == id_front
    assert service.prepared[-1][SECONDARY].index == 0
    assert service.prepared[-1][SECONDARY].device_id == id_side
    assert statuses and "互换" in statuses[-1]
    assert view.swap_btn.cget("state") == "normal"


def test_selecting_secondary_first_persists_current_primary_not_none(monkeypatch):
    ctrl, view, _service, _statuses, _posted, _active = _make_controller(
        preferred=CameraSelectionPref(), monkeypatch=monkeypatch
    )
    persisted: list[CameraSelectionPref] = []
    monkeypatch.setattr(cameras_mod, "save_camera_selection", persisted.append)

    entries = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [("USB Cam", r"\\?\usb#front"), ("USB Cam", r"\\?\usb#side")],
    )
    ctrl.apply_entries(entries, True)
    assert ctrl.preferred_selection == CameraSelectionPref()

    # 未显式点击第一路时直接选第二路，必须把当前第一路的索引+硬件 ID 一并落盘
    view.camera_choice_2.set(entries[1].label)
    ctrl.secondary_selected()

    assert len(persisted) == 1
    assert persisted[0].primary == CameraEndpointPref(
        index=0, device_id=r"\\?\usb#front", name="USB Cam"
    )
    assert persisted[0].secondary == CameraEndpointPref(
        index=1, device_id=r"\\?\usb#side", name="USB Cam"
    )


def test_camera_controller_blocks_same_device_dual_persistence_and_unplug_replug_lifecycle(
    monkeypatch,
):
    id_front = r"\\?\usb#vid_1#front"
    id_side = r"\\?\usb#vid_1#side"
    initial_pref = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, device_id=id_front, name="Cam"),
        secondary=CameraEndpointPref(index=1, device_id=id_side, name="Cam"),
    )

    # 触发 1：双摄在线时把第一路下拉改选为原侧摄 -> 清空侧摄持久化并置第二路为单摄，再刷新零误报
    ctrl, view, _service, statuses, _posted, _active = _make_controller(
        preferred=initial_pref, monkeypatch=monkeypatch
    )
    persisted: list[CameraSelectionPref] = []
    monkeypatch.setattr(cameras_mod, "save_camera_selection", persisted.append)

    both = enumerate_cameras(5, lambda _i: False, lambda: [("Cam", id_front), ("Cam", id_side)])
    ctrl.apply_entries(both, True)
    view.camera_choice.set(both[1].label)
    ctrl.primary_selected()

    assert len(persisted) == 1
    assert persisted[-1].primary == CameraEndpointPref(index=1, device_id=id_side, name="Cam")
    assert persisted[-1].secondary == CameraEndpointPref()
    assert view.camera_choice_2.get() == NO_SECOND_CAMERA
    assert view.swap_btn.cget("state") == "disabled"
    assert statuses and "已清空侧面绑定" in statuses[-1]

    statuses.clear()
    ctrl.apply_entries(both, True)
    assert view.camera_choice.get() == both[1].label
    assert view.camera_choice_2.get() == NO_SECOND_CAMERA
    assert statuses == []

    # 触发 2：拔掉前摄后单摄回退到原侧摄并点击第一路确认，随后重插双摄刷新 -> 不产生虚假硬件缺失告警
    ctrl2, view2, _svc2, statuses2, _p2, _a2 = _make_controller(
        preferred=initial_pref, monkeypatch=monkeypatch
    )
    persisted2: list[CameraSelectionPref] = []
    monkeypatch.setattr(cameras_mod, "save_camera_selection", persisted2.append)

    only_side = enumerate_cameras(5, lambda _i: False, lambda: [("Cam", id_side)])
    ctrl2.apply_entries(only_side, True)
    assert view2.camera_choice.get() == only_side[0].label
    assert view2.camera_choice_2.get() == NO_SECOND_CAMERA

    ctrl2.primary_selected()
    assert persisted2[-1].primary == CameraEndpointPref(index=0, device_id=id_side, name="Cam")
    assert persisted2[-1].secondary == CameraEndpointPref()
    assert "已清空侧面绑定" in statuses2[-1]

    statuses2.clear()
    ctrl2.apply_entries(both, True)
    assert view2.camera_choice.get() == both[1].label
    assert view2.camera_choice_2.get() == NO_SECOND_CAMERA
    assert all("未找到" not in msg for msg in statuses2)

    # 触发 3：副路选到与主路同一物理设备 -> 提示冲突、恢复副路下拉且不覆写有效持久化配置
    ctrl3, view3, _svc3, statuses3, _p3, _a3 = _make_controller(
        preferred=initial_pref, monkeypatch=monkeypatch
    )
    persisted3: list[CameraSelectionPref] = []
    monkeypatch.setattr(cameras_mod, "save_camera_selection", persisted3.append)

    ctrl3.apply_entries(both, True)
    view3.camera_choice_2.set(both[0].label)
    ctrl3.secondary_selected()

    assert persisted3 == []
    assert ctrl3.preferred_selection == initial_pref
    assert view3.camera_choice_2.get() == both[1].label
    assert statuses3 and "不能与正面相同" in statuses3[-1]

    # 无硬件 ID（纯索引/DSHOW 降级）场景同样阻断同索引双绑持久化
    no_id_pref = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, name="CamA"),
        secondary=CameraEndpointPref(index=1, name="CamB"),
    )
    ctrl4, view4, _svc4, statuses4, _p4, _a4 = _make_controller(
        preferred=no_id_pref, monkeypatch=monkeypatch
    )
    persisted4: list[CameraSelectionPref] = []
    monkeypatch.setattr(cameras_mod, "save_camera_selection", persisted4.append)

    no_id_entries = enumerate_cameras(5, lambda _i: False, lambda: [("CamA", None), ("CamB", None)])
    ctrl4.apply_entries(no_id_entries, True)
    view4.camera_choice_2.set(no_id_entries[0].label)
    ctrl4.secondary_selected()
    assert persisted4 == []
    assert view4.camera_choice_2.get() == no_id_entries[1].label
    assert "不能与正面相同" in statuses4[-1]

    view4.camera_choice.set(no_id_entries[1].label)
    ctrl4.primary_selected()
    assert len(persisted4) == 1
    assert persisted4[0].primary == CameraEndpointPref(index=1, name="CamB")
    assert persisted4[0].secondary == CameraEndpointPref()
    assert view4.camera_choice_2.get() == NO_SECOND_CAMERA


def test_same_model_unplugged_selection_preserves_other_slot_without_false_collision(monkeypatch):
    """同名双摄拔掉一台时，仅剩一台虽表现 name_unique=True，但不得被误判为另一路同物理设备。"""
    # 1. 同名双摄（侧摄未保存 device_id 或双方无 device_id），拔掉侧摄后重新确认主摄：保留未插侧摄偏好且不误报冲突
    for pref_same in (
        CameraSelectionPref(
            primary=CameraEndpointPref(index=0, device_id=r"\\?\usb#front", name="1080P USB"),
            secondary=CameraEndpointPref(index=1, name="1080P USB"),
        ),
        CameraSelectionPref(
            primary=CameraEndpointPref(index=0, name="1080P USB"),
            secondary=CameraEndpointPref(index=1, name="1080P USB"),
        ),
    ):
        ctrl, view, _svc, statuses, _p, _a = _make_controller(
            preferred=pref_same, monkeypatch=monkeypatch
        )
        persisted: list[CameraSelectionPref] = []
        monkeypatch.setattr(cameras_mod, "save_camera_selection", persisted.append)

        only_primary = enumerate_cameras(
            5, lambda _i: False, lambda: [("1080P USB", r"\\?\usb#front")]
        )
        ctrl.apply_entries(only_primary, True)
        statuses.clear()
        ctrl.primary_selected()

        assert len(persisted) == 1
        assert persisted[0].primary == CameraEndpointPref(
            index=0, device_id=r"\\?\usb#front", name="1080P USB"
        )
        assert persisted[0].secondary == pref_same.secondary
        assert statuses == []

    # 2. 同名双摄无 device_id，主摄当前连着其他型号、索引 1 为同名设备时允许选为侧摄
    pref_dup = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, name="1080P USB"),
        secondary=CameraEndpointPref(index=1, name="1080P USB"),
    )
    ctrl2, view2, _svc2, statuses2, _p2, _a2 = _make_controller(
        preferred=pref_dup, monkeypatch=monkeypatch
    )
    persisted2: list[CameraSelectionPref] = []
    monkeypatch.setattr(cameras_mod, "save_camera_selection", persisted2.append)

    mixed = enumerate_cameras(
        5, lambda _i: False, lambda: [("Other", r"\\?\usb#other"), ("1080P USB", r"\\?\usb#side")]
    )
    ctrl2.apply_entries(mixed, True)
    view2.camera_choice.set(mixed[0].label)
    view2.camera_choice_2.set(mixed[1].label)
    statuses2.clear()
    ctrl2.secondary_selected()

    assert len(persisted2) == 1
    assert persisted2[0].primary == pref_dup.primary
    assert persisted2[0].secondary == CameraEndpointPref(
        index=1, device_id=r"\\?\usb#side", name="1080P USB"
    )
    assert view2.camera_choice_2.get() == mixed[1].label
    assert statuses2 == []

    # 3. 对照：异型号双摄（name 不同）无 device_id 时，拔掉主摄后侧摄漂移至索引 0，主路确认仍清空重复侧摄
    pref_distinct = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, name="Front"),
        secondary=CameraEndpointPref(index=1, name="Side"),
    )
    ctrl3, _view3, _svc3, statuses3, _p3, _a3 = _make_controller(
        preferred=pref_distinct, monkeypatch=monkeypatch
    )
    persisted3: list[CameraSelectionPref] = []
    monkeypatch.setattr(cameras_mod, "save_camera_selection", persisted3.append)

    only_side_distinct = enumerate_cameras(5, lambda _i: False, lambda: [("Side", None)])
    ctrl3.apply_entries(only_side_distinct, True)
    statuses3.clear()
    ctrl3.primary_selected()
    assert persisted3[-1].primary == CameraEndpointPref(index=0, name="Side")
    assert persisted3[-1].secondary == CameraEndpointPref()
    assert statuses3 and "已清空侧面绑定" in statuses3[-1]


def test_swap_cameras_swaps_selection_persists_and_syncs_warmup(monkeypatch):
    ctrl, view, service, statuses, _posted, active = _make_controller(
        preferred=CameraSelectionPref(), monkeypatch=monkeypatch
    )
    persisted: list[CameraSelectionPref] = []
    monkeypatch.setattr(cameras_mod, "save_camera_selection", persisted.append)

    entries = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [("USB Cam", r"\\?\usb#a"), ("USB Cam", r"\\?\usb#b")],
    )
    ctrl.apply_entries(entries, True)
    # 单路状态禁止互换
    assert view.swap_btn.cget("state") == "disabled"
    assert ctrl.swap_cameras() is False

    view.camera_choice_2.set(entries[1].label)
    ctrl.secondary_selected()
    assert view.swap_btn.cget("state") == "normal"
    service.prepared.clear()
    persisted.clear()

    assert ctrl.swap_cameras() is True
    assert view.camera_choice.get() == entries[1].label
    assert view.camera_choice_2.get() == entries[0].label
    assert ctrl.selected_indices() == (1, 0)
    assert persisted[-1].primary.device_id == r"\\?\usb#b"
    assert persisted[-1].secondary.device_id == r"\\?\usb#a"
    assert service.prepared[-1][PRIMARY].index == 1
    assert service.prepared[-1][SECONDARY].index == 0
    assert statuses and "已互换正/侧摄像头" in statuses[-1]

    # 运行中拒绝互换
    active[0] = True
    ctrl.set_refresh_enabled()
    assert view.swap_btn.cget("state") == "disabled"
    assert ctrl.swap_cameras() is False


def test_concurrent_enumeration_disables_both_combos_and_defers_while_session_active(monkeypatch):
    ctrl, view, service, _statuses, posted, active = _make_controller(
        preferred=CameraSelectionPref(), monkeypatch=monkeypatch
    )
    initial = [
        CameraDevice(label="摄像头 0: Front", index=0, name="Front", device_id=r"\\?\usb#f"),
        CameraDevice(label="摄像头 1: Side", index=1, name="Side", device_id=r"\\?\usb#s"),
    ]
    ctrl.apply_entries(initial, True)
    view.camera_choice_2.set(initial[1].label)
    ctrl.secondary_selected()
    service.prepared.clear()

    # 1. 开始枚举时同步禁用两路下拉、刷新键与互换键
    ctrl.start_enumeration()
    assert ctrl.enumerating.is_set()
    assert view.camera_combo.cget("state") == "disabled"
    assert view.camera_combo_2.cget("state") == "disabled"
    assert view.refresh_btn.cget("state") == "disabled"
    assert view.swap_btn.cget("state") == "disabled"

    # 2. 枚举未返回前会话启动；后台回调到达时绝不解锁下拉或篡改运行中 self.source
    active[0] = True
    refreshed = [
        CameraDevice(label="摄像头 0: Side", index=0, name="Side", device_id=r"\\?\usb#s"),
        CameraDevice(label="摄像头 1: Front", index=1, name="Front", device_id=r"\\?\usb#f"),
    ]
    service.refresh_callbacks[-1](CatalogSnapshot(tuple(refreshed), ok=True))
    while posted:
        posted.pop(0)()

    assert not ctrl.enumerating.is_set()
    assert view.camera_combo.cget("state") == "disabled"
    assert view.camera_combo_2.cget("state") == "disabled"
    assert view.refresh_btn.cget("state") == "disabled"
    assert ctrl.source.value == "0"
    assert view.camera_choice.get() == "摄像头 0: Front"
    assert service.prepared == []

    # 3. 会话结束后补应用缓存结果：按硬件 ID 精确回绑并恢复 readonly
    active[0] = False
    assert ctrl.apply_pending_entries() is True
    assert view.camera_combo.cget("state") == "readonly"
    assert view.camera_combo_2.cget("state") == "readonly"
    assert ctrl.selected_indices() == (1, 0)
    assert view.camera_choice.get() == "摄像头 1: Front"
    assert view.camera_choice_2.get() == "摄像头 0: Side"
    assert ctrl.apply_pending_entries() is False


def test_failed_enumeration_restores_both_combos_when_idle(monkeypatch):
    ctrl, view, _service, statuses, _posted, _active = _make_controller(
        preferred=CameraSelectionPref(), monkeypatch=monkeypatch
    )
    ctrl.apply_entries(
        [CameraDevice(label="摄像头 0", index=0), CameraDevice(label="摄像头 1", index=1)], True
    )
    ctrl.start_enumeration()
    assert view.camera_combo.cget("state") == "disabled"
    assert view.camera_combo_2.cget("state") == "disabled"

    ctrl.apply_entries([], False)
    assert view.camera_combo.cget("state") == "readonly"
    assert view.camera_combo_2.cget("state") == "readonly"
    assert statuses[-1] == "刷新摄像头失败，已保留原有列表。"


def test_session_config_freezes_device_ids_into_capture_specs():
    state = UiState(
        source="1",
        source2="0",
        pose_variant="full",
        workers=2,
        enable_hands=False,
        camera_names=((1, "USB Cam"), (0, "USB Cam")),
        camera_device_ids=((1, r"\\?\USB#FRONT"), (0, r"\\?\USB#SIDE")),
    )
    cfg = session_config(state)
    assert cfg.cameras[PRIMARY].device_id == r"\\?\usb#front"
    assert cfg.cameras[SECONDARY].device_id == r"\\?\usb#side"


# --------------------------------------------------------------------------- #
# Pillar 2：预览视角标题、clear()、站位黄框视角词、滚轮防误切、会话停流联动
# --------------------------------------------------------------------------- #


class _SpyCanvas(FakeWidget):
    def __init__(self, master: Any = None, **kw: Any) -> None:
        super().__init__(master, **kw)
        self.next_id = 1
        self.items: dict[int, dict[str, Any]] = {}
        self.bindings: dict[str, Any] = {}
        self.scroll_calls: list[tuple[int, str]] = []

    def bind(self, seq: str, fn: Any) -> None:
        self.bindings[seq] = fn

    def create_image(self, x: float, y: float, **kw: Any) -> int:
        iid = self.next_id
        self.next_id += 1
        self.items[iid] = {"kind": "image", "coords": (x, y), **kw}
        return iid

    def create_text(self, x: float, y: float, **kw: Any) -> int:
        iid = self.next_id
        self.next_id += 1
        self.items[iid] = {"kind": "text", "coords": (x, y), **kw}
        return iid

    def create_rectangle(self, x0: float, y0: float, x1: float, y1: float, **kw: Any) -> int:
        iid = self.next_id
        self.next_id += 1
        self.items[iid] = {"kind": "rect", "coords": (x0, y0, x1, y1), **kw}
        return iid

    def coords(self, iid: int, *args: float) -> None:
        if iid in self.items:
            self.items[iid]["coords"] = args

    def itemconfigure(self, iid: int, **kw: Any) -> None:
        if iid in self.items:
            self.items[iid].update(kw)

    def delete(self, tag: str) -> None:
        for iid in [k for k, v in self.items.items() if v.get("tags") == tag]:
            del self.items[iid]

    def yview_scroll(self, units: int, what: str) -> None:
        self.scroll_calls.append((units, what))


def test_preview_surface_headers_roi_label_and_clear_in_headless_tk(monkeypatch, headless_tk):
    with headless_tk.modules("apps.tk.views.roi_overlay", "apps.tk.views.preview_surface") as (
        (_roi_mod, prev_mod),
        tcl_error,
    ):
        headless_tk.patch_widgets(prev_mod, tcl_error=tcl_error)
        canvases: list[_SpyCanvas] = []
        monkeypatch.setattr(
            prev_mod,
            "Canvas",
            lambda parent=None, **kw: canvases.append(_SpyCanvas(parent, **kw)) or canvases[-1],
        )
        monkeypatch.setattr(
            prev_mod.ImageTk,
            "PhotoImage",
            lambda img, **_kw: SimpleNamespace(width=img.width, height=img.height),
        )

        root = headless_tk.widget(tcl_error=tcl_error)
        surface = prev_mod.PreviewSurface(root)
        assert surface.role_headers[PRIMARY].text == f"{VIEW_LABELS['front']}（主摄）"
        assert surface.role_headers[SECONDARY].text == f"{VIEW_LABELS['side']}（侧摄）"

        canvas = canvases[0]
        canvas.bindings["<Configure>"](SimpleNamespace(width=800, height=600))
        surface.set_dual_visible(True)
        frame = np.zeros((450, 800, 3), dtype=np.uint8)
        surface.show(
            {PRIMARY: frame, SECONDARY: frame}, {PRIMARY: (1920, 1080), SECONDARY: (1920, 1080)}
        )
        surface.set_roi_editable(False, (0.2, 0.1, 0.8, 0.9), show_readonly=True)

        # 站位黄框包含“正面”视角提示语
        roi_texts = [
            item["text"]
            for item in canvas.items.values()
            if item["kind"] == "text" and item.get("tags") == "roi_overlay"
        ]
        assert roi_texts and VIEW_LABELS["front"] in roi_texts[0]

        # 画面显示时清空空态占位并绑定图像
        image_item = next(item for item in canvas.items.values() if item["kind"] == "image")
        assert image_item["image"] != ""
        assert surface.labels[SECONDARY].cget("image") != ""
        assert surface.labels[SECONDARY].cget("text") == ""

        # clear() 清理两路旧帧并恢复占位提示
        surface.clear()
        assert image_item["image"] == ""
        assert surface.labels[SECONDARY].cget("image") == ""
        assert VIEW_LABELS["side"] in surface.labels[SECONDARY].cget("text")
        empty_texts = [
            item["text"]
            for item in canvas.items.values()
            if item["kind"] == "text" and item.get("tags") != "roi_overlay"
        ]
        assert empty_texts and VIEW_LABELS["front"] in empty_texts[0]


def test_main_window_blocks_combobox_wheel_and_capture_panel_wires_swap(monkeypatch, headless_tk):
    with headless_tk.modules(
        "apps.tk.views.capture_panel",
        "apps.tk.views.main_window",
    ) as ((cap_mod, win_mod), tcl_error):
        headless_tk.patch_widgets(cap_mod, win_mod, tcl_error=tcl_error)

        class _RootWithClassBind(FakeWidget):
            def __init__(self) -> None:
                super().__init__(tcl_error=tcl_error)
                self.class_bindings: dict[tuple[str, str], Any] = {}

            def bind_class(self, cls_name: str, seq: str, fn: Any) -> None:
                self.class_bindings[(cls_name, seq)] = fn

        canvases: list[_SpyCanvas] = []
        monkeypatch.setattr(
            win_mod,
            "Canvas",
            lambda parent=None, **kw: canvases.append(_SpyCanvas(parent, **kw)) or canvases[-1],
        )
        monkeypatch.setattr(win_mod.ttk, "Separator", FakeWidget, raising=False)
        monkeypatch.setattr(
            win_mod.ttk, "Style", lambda: SimpleNamespace(theme_use=lambda _t: None), raising=False
        )
        for attr in ("RecordingPanel", "PracticeBlock", "ExamWorkspacePanel", "StatusPanel"):
            monkeypatch.setattr(
                win_mod,
                attr,
                lambda parent=None, **_kw: SimpleNamespace(
                    frame=FakeWidget(parent, tcl_error=tcl_error)
                ),
            )
        monkeypatch.setattr(
            win_mod,
            "PreviewSurface",
            lambda parent=None, **_kw: SimpleNamespace(
                frame=FakeWidget(parent, tcl_error=tcl_error)
            ),
        )
        monkeypatch.setattr(
            win_mod,
            "FeedbackResultPanel",
            lambda parent=None, **_kw: FakeWidget(parent, tcl_error=tcl_error),
        )

        root = _RootWithClassBind()
        win = win_mod.MainWindow(root, post=lambda cb: cb(), record_dir=".", templates=((), ()))

        # 1. CapturePanel 一键互换按钮成功接线
        swapped: list[bool] = []
        win.capture.connect(
            settings=lambda: None,
            refresh=lambda: None,
            swap=lambda: swapped.append(True),
            start=lambda: None,
            stop=lambda: None,
            camera_selected=lambda: None,
            camera_2_selected=lambda: None,
        )
        assert win.capture.swap_btn.attrs["command"] is not None
        win.capture.swap_btn.attrs["command"]()
        assert swapped == [True]

        # 2. MainWindow 构造期间自动注册 TCombobox 全部三类滚轮防护并转发至左侧栏滚动
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            assert ("TCombobox", seq) in root.class_bindings
        wheel_cb = root.class_bindings[("TCombobox", "<MouseWheel>")]
        combo_in_sidebar = win.capture.camera_combo
        combo_outside = FakeWidget(root, tcl_error=tcl_error)

        assert wheel_cb(SimpleNamespace(widget=combo_in_sidebar, delta=-120)) == "break"
        assert wheel_cb(SimpleNamespace(widget=combo_in_sidebar, delta=60)) == "break"
        assert (
            root.class_bindings[("TCombobox", "<Button-5>")](
                SimpleNamespace(widget=combo_in_sidebar, delta=0, num=5)
            )
            == "break"
        )
        assert win.left_canvas.scroll_calls == [(1, "units"), (-1, "units"), (1, "units")]

        # 侧栏外 combobox 仍返回 "break" 防止误切，且不误滚动主侧栏
        assert wheel_cb(SimpleNamespace(widget=combo_outside, delta=-120)) == "break"
        assert len(win.left_canvas.scroll_calls) == 3


def test_main_window_headless_import_leaves_feedback_panel_unpolluted_in_both_tk_modes(
    monkeypatch, headless_tk
):
    """P1-5 双分支回归：无 tkinter 与模拟真 tkinter 下 FeedbackResultPanel 均可继承且退出零污染。"""

    class _SimulatedRealTclError(Exception):
        """模拟 Windows 标准库 _tkinter.TclError。"""

    for simulated_err, expected_err in (
        (_SimulatedRealTclError, _SimulatedRealTclError),
        (None, HeadlessTclError),
    ):
        with isolated_tk_import_env(monkeypatch, simulated_tcl_error=simulated_err):
            with monkeypatch.context() as inner_mp:
                with headless_tk.modules(
                    "apps.tk.views.practice_result",
                    "apps.tk.views.main_window",
                ) as ((pr_mod, win_mod), tcl_error):
                    assert tcl_error is expected_err
                    assert issubclass(pr_mod.FeedbackResultPanel, FakeWidget)
                    assert win_mod.FeedbackResultPanel is pr_mod.FeedbackResultPanel

                    # 绑定异常类的子类在销毁后仍精确抛出当前激活 TclError
                    probe_widget = win_mod.ttk.Frame()
                    probe_widget.destroy()
                    with pytest.raises(expected_err):
                        probe_widget.winfo_exists()

                    # 用例内局部替换 FeedbackResultPanel，退场后必须完整恢复，严禁污染后续测试
                    inner_mp.setattr(
                        win_mod,
                        "FeedbackResultPanel",
                        lambda parent=None, **_kw: FakeWidget(parent, tcl_error=tcl_error),
                    )
                    assert win_mod.FeedbackResultPanel is not pr_mod.FeedbackResultPanel

            if simulated_err is not None:
                mw_after = sys.modules["apps.tk.views.main_window"]
                pr_after = sys.modules["apps.tk.views.practice_result"]
                assert mw_after.FeedbackResultPanel is pr_after.FeedbackResultPanel
            else:
                assert "apps.tk.views.main_window" not in sys.modules


def test_session_controller_clears_preview_and_applies_deferred_enum_on_end(headless_tk):
    with headless_tk.modules("apps.tk.controllers.session") as ((session_mod,), _tcl_error):
        ctrl, capture_view, _service, _statuses, _posted, active = _make_controller()
        active[0] = True
        ctrl.start_enumeration()
        new_entries = [
            CameraDevice(label="摄像头 0: Front", index=0, name="Front", device_id=r"\\?\usb#f"),
            CameraDevice(label="摄像头 1: Side", index=1, name="Side", device_id=r"\\?\usb#s"),
        ]
        # 会话活跃期间到达的枚举结果应先缓存，不得解锁下拉框
        ctrl.apply_entries(new_entries, True)
        assert capture_view.camera_combo.cget("state") == "disabled"
        assert capture_view.camera_combo_2.cget("state") == "disabled"

        preview_cleared: list[bool] = []
        status_var = FakeVar(value="")
        view = SimpleNamespace(
            capture=capture_view,
            status=SimpleNamespace(status_var=status_var),
            preview=SimpleNamespace(
                clear=lambda: preview_cleared.append(True),
                set_dual_visible=lambda _v: None,
            ),
            recording=SimpleNamespace(record_btn=FakeWidget()),
            compare_btn=FakeWidget(),
        )
        workflows = SimpleNamespace(session_ended=lambda *_a, **_k: None)
        recording = SimpleNamespace(session_running=lambda _r: None)
        session = session_mod.SessionController(
            view,
            controls=LiveControls(),
            cameras=ctrl,
            recording=recording,
            modes=ModeManager(),
            workflows=workflows,
            flags=LiveFlags(),
            post=lambda cb: cb() or True,
            set_exam_mode=lambda _v: None,
        )
        session.live = SimpleNamespace(
            token=1,
            config=SimpleNamespace(is_file=False, dual=True),
            active=lambda: active[0],
            is_current=lambda tok: tok == 1,
        )

        active[0] = False
        session.handle(SessionEvent("ended", 1, SessionOutcome("stopped", "已停止")))
        assert preview_cleared == [True]
        assert capture_view.camera_combo.cget("state") == "readonly"
        assert capture_view.camera_combo_2.cget("state") == "readonly"
        assert [e.index for e in ctrl.entries] == [0, 1]
