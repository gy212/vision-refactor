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
from apps.tk.input_source import InputRequest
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


def _entries(items):
    return enumerate_cameras(5, lambda _i: False, lambda: list(items))


def _ep(index: int | None = None, device_id: str | None = None, name: str | None = None):
    return CameraEndpointPref(index=index, device_id=device_id, name=name)


def _pref(primary: CameraEndpointPref, secondary: CameraEndpointPref | None = None):
    return CameraSelectionPref(primary=primary, secondary=secondary or CameraEndpointPref())


def _labels(view: _SpyCaptureView) -> tuple[str, str]:
    return view.camera_choice.get(), view.camera_choice_2.get()


def _states(*widgets: FakeWidget) -> tuple[str, ...]:
    return tuple(widget.cget("state") for widget in widgets)


def _persisting_controller(preferred: CameraSelectionPref, monkeypatch: pytest.MonkeyPatch):
    ctrl, view, _svc, statuses, _posted, _active = _make_controller(
        preferred=preferred, monkeypatch=monkeypatch
    )
    persisted: list[CameraSelectionPref] = []
    monkeypatch.setattr(cameras_mod, "save_camera_selection", persisted.append)
    return ctrl, view, statuses, persisted


# --------------------------------------------------------------------------- #
# Pillar 1 & 3：硬件身份回绑、首路非 None 保存、一键互换、并发枚举竞态
# --------------------------------------------------------------------------- #


def test_camera_controller_rebinds_swapped_same_name_cameras_by_device_id(monkeypatch):
    id_front = r"\\?\usb#vid_046d&pid_085c#7&front"
    id_side = r"\\?\usb#vid_046d&pid_085c#7&side"
    saved_pref = _pref(_ep(0, id_front, "1080P USB Camera"), _ep(1, id_side, "1080P USB Camera"))
    ctrl, view, service, statuses, _posted, _active = _make_controller(
        preferred=saved_pref, monkeypatch=monkeypatch
    )

    swapped = _entries([("1080P USB Camera", id_side), ("1080P USB Camera", id_front)])
    ctrl.apply_entries(swapped, True)

    # 发生 0↔1 编号漂移后，正面回绑到索引 1、侧面回绑到索引 0，绝不静默颠倒
    assert _labels(view) == (swapped[1].label, swapped[0].label)
    assert ctrl.selected_indices() == (1, 0)
    assert (ctrl.spec(1).device_id, ctrl.spec(0).device_id) == (id_front, id_side)
    prep = service.prepared[-1]
    assert (prep[PRIMARY].index, prep[PRIMARY].device_id) == (1, id_front)
    assert (prep[SECONDARY].index, prep[SECONDARY].device_id) == (0, id_side)
    assert statuses and "互换" in statuses[-1]
    assert view.swap_btn.cget("state") == "normal"


def test_selecting_secondary_first_persists_current_primary_not_none(monkeypatch):
    ctrl, view, _statuses, persisted = _persisting_controller(CameraSelectionPref(), monkeypatch)
    entries = _entries([("USB Cam", r"\\?\usb#front"), ("USB Cam", r"\\?\usb#side")])
    ctrl.apply_entries(entries, True)
    assert ctrl.preferred_selection == CameraSelectionPref()

    # 未显式点击第一路时直接选第二路，必须把当前第一路的索引+硬件 ID 一并落盘
    view.camera_choice_2.set(entries[1].label)
    ctrl.secondary_selected()

    assert persisted == [
        _pref(_ep(0, r"\\?\usb#front", "USB Cam"), _ep(1, r"\\?\usb#side", "USB Cam"))
    ]


def test_camera_controller_blocks_same_device_dual_persistence_and_unplug_replug_lifecycle(
    monkeypatch,
):
    id_front, id_side = r"\\?\usb#vid_1#front", r"\\?\usb#vid_1#side"
    initial_pref = _pref(_ep(0, id_front, "Cam"), _ep(1, id_side, "Cam"))

    # 触发 1：双摄在线时把第一路下拉改选为原侧摄 -> 清空侧摄持久化并置第二路为单摄，再刷新零误报
    ctrl, view, statuses, persisted = _persisting_controller(initial_pref, monkeypatch)
    both = _entries([("Cam", id_front), ("Cam", id_side)])
    ctrl.apply_entries(both, True)
    view.camera_choice.set(both[1].label)
    ctrl.primary_selected()

    assert persisted == [_pref(_ep(1, id_side, "Cam"))]
    assert view.camera_choice_2.get() == NO_SECOND_CAMERA
    assert view.swap_btn.cget("state") == "disabled"
    assert statuses and "已清空侧面绑定" in statuses[-1]

    statuses.clear()
    ctrl.apply_entries(both, True)
    assert _labels(view) == (both[1].label, NO_SECOND_CAMERA)
    assert statuses == []

    # 触发 2：拔掉前摄后单摄回退到原侧摄并点击第一路确认，随后重插双摄刷新 -> 不产生虚假硬件缺失告警
    ctrl2, view2, statuses2, persisted2 = _persisting_controller(initial_pref, monkeypatch)
    only_side = _entries([("Cam", id_side)])
    ctrl2.apply_entries(only_side, True)
    assert _labels(view2) == (only_side[0].label, NO_SECOND_CAMERA)

    ctrl2.primary_selected()
    assert persisted2 == [_pref(_ep(0, id_side, "Cam"))]
    assert "已清空侧面绑定" in statuses2[-1]

    statuses2.clear()
    ctrl2.apply_entries(both, True)
    assert _labels(view2) == (both[1].label, NO_SECOND_CAMERA)
    assert all("未找到" not in msg for msg in statuses2)

    # 触发 3：副路选到与主路同一物理设备 -> 提示冲突、恢复副路下拉且不覆写有效持久化配置
    ctrl3, view3, statuses3, persisted3 = _persisting_controller(initial_pref, monkeypatch)
    ctrl3.apply_entries(both, True)
    view3.camera_choice_2.set(both[0].label)
    ctrl3.secondary_selected()

    assert persisted3 == []
    assert ctrl3.preferred_selection == initial_pref
    assert view3.camera_choice_2.get() == both[1].label
    assert statuses3 and "不能与正面相同" in statuses3[-1]

    # 无硬件 ID（纯索引/DSHOW 降级）场景同样阻断同索引双绑持久化
    no_id_pref = _pref(_ep(0, None, "CamA"), _ep(1, None, "CamB"))
    ctrl4, view4, statuses4, persisted4 = _persisting_controller(no_id_pref, monkeypatch)
    no_id_entries = _entries([("CamA", None), ("CamB", None)])
    ctrl4.apply_entries(no_id_entries, True)
    view4.camera_choice_2.set(no_id_entries[0].label)
    ctrl4.secondary_selected()
    assert persisted4 == []
    assert view4.camera_choice_2.get() == no_id_entries[1].label
    assert "不能与正面相同" in statuses4[-1]

    view4.camera_choice.set(no_id_entries[1].label)
    ctrl4.primary_selected()
    assert persisted4 == [_pref(_ep(1, None, "CamB"))]
    assert view4.camera_choice_2.get() == NO_SECOND_CAMERA


def test_same_model_unplugged_selection_preserves_other_slot_without_false_collision(monkeypatch):
    """同名双摄拔掉一台时，仅剩一台虽表现 name_unique=True，但不得被误判为另一路同物理设备。"""
    # 1. 同名双摄（侧摄未保存 device_id 或双方无 device_id），拔掉侧摄后重新确认主摄：保留未插侧摄偏好且不误报冲突
    for pref_same in (
        _pref(_ep(0, r"\\?\usb#front", "1080P USB"), _ep(1, None, "1080P USB")),
        _pref(_ep(0, None, "1080P USB"), _ep(1, None, "1080P USB")),
    ):
        ctrl, _view, statuses, persisted = _persisting_controller(pref_same, monkeypatch)
        ctrl.apply_entries(_entries([("1080P USB", r"\\?\usb#front")]), True)
        statuses.clear()
        ctrl.primary_selected()
        assert persisted == [_pref(_ep(0, r"\\?\usb#front", "1080P USB"), pref_same.secondary)]
        assert statuses == []

    # 2. 同名双摄无 device_id，主摄当前连着其他型号、索引 1 为同名设备时允许选为侧摄
    pref_dup = _pref(_ep(0, None, "1080P USB"), _ep(1, None, "1080P USB"))
    ctrl2, view2, statuses2, persisted2 = _persisting_controller(pref_dup, monkeypatch)
    mixed = _entries([("Other", r"\\?\usb#other"), ("1080P USB", r"\\?\usb#side")])
    ctrl2.apply_entries(mixed, True)
    view2.camera_choice.set(mixed[0].label)
    view2.camera_choice_2.set(mixed[1].label)
    statuses2.clear()
    ctrl2.secondary_selected()

    assert persisted2 == [_pref(pref_dup.primary, _ep(1, r"\\?\usb#side", "1080P USB"))]
    assert view2.camera_choice_2.get() == mixed[1].label
    assert statuses2 == []

    # 3. 对照：异型号双摄（name 不同）无 device_id 时，拔掉主摄后侧摄漂移至索引 0，主路确认仍清空重复侧摄
    pref_distinct = _pref(_ep(0, None, "Front"), _ep(1, None, "Side"))
    ctrl3, _view3, statuses3, persisted3 = _persisting_controller(pref_distinct, monkeypatch)
    ctrl3.apply_entries(_entries([("Side", None)]), True)
    statuses3.clear()
    ctrl3.primary_selected()
    assert persisted3 == [_pref(_ep(0, None, "Side"))]
    assert statuses3 and "已清空侧面绑定" in statuses3[-1]


def test_same_name_offline_secondary_action_does_not_hijack_primary(monkeypatch):
    """同名双摄无硬件 ID 单路离线时，跨索引与默认 0/1 序操作另一路均不得锁死离线槽位硬件 ID。"""
    id_front, id_side, id_obs = r"\\?\usb#front", r"\\?\usb#side", r"\\?\obs#1"
    only_side = _entries([("1080P USB", id_side)])

    # 场景 1（逆序 1/0 与默认 0/1 序 C2）：拔正摄仅剩侧摄在 0，触发副摄选单摄 -> 保留主摄无 ID，次日双摄重连绝不静默颠倒
    for pref_case in (
        _pref(_ep(1, None, "1080P USB"), _ep(0, None, "1080P USB")),
        _pref(_ep(0, None, "1080P USB"), _ep(1, None, "1080P USB")),
    ):
        ctrl, view, statuses, persisted = _persisting_controller(pref_case, monkeypatch)
        ctrl.apply_entries(only_side, True)
        assert _labels(view) == (only_side[0].label, NO_SECOND_CAMERA)
        assert statuses and "未找到" in statuses[-1]
        statuses.clear()
        ctrl.secondary_selected()
        assert persisted == [_pref(pref_case.primary)]
        for next_items in (
            [("1080P USB", id_front), ("1080P USB", id_side)],
            [("1080P USB", id_side), ("1080P USB", id_front)],
        ):
            statuses.clear()
            next_entries = _entries(next_items)
            ctrl.apply_entries(next_entries, True)
            assert view.camera_choice.get() == next_entries[pref_case.primary.index].label
            assert statuses and "同名" in statuses[-1]

    # 场景 2（三摄 1/2 序与默认 0/1 序 C3/C4）：单路离线时双向选 OBS 均不锁死离线同名槽位
    for pref_obs in (
        _pref(_ep(1, None, "1080P USB"), _ep(2, None, "1080P USB")),
        _pref(_ep(0, None, "1080P USB"), _ep(1, None, "1080P USB")),
    ):
        ctrl2, view2, _s2, persisted2 = _persisting_controller(pref_obs, monkeypatch)
        side_obs = _entries([("1080P USB", id_side), ("OBS", id_obs)])
        ctrl2.apply_entries(side_obs, True)
        view2.camera_choice_2.set(side_obs[1].label)
        ctrl2.secondary_selected()
        assert persisted2 == [_pref(pref_obs.primary, _ep(1, id_obs, "OBS"))]

    pref_c4 = _pref(_ep(0, None, "1080P USB"), _ep(1, None, "1080P USB"))
    ctrl4, view4, _s4, persisted4 = _persisting_controller(pref_c4, monkeypatch)
    obs_front = _entries([("OBS", id_obs), ("1080P USB", id_front)])
    ctrl4.apply_entries(obs_front, True)
    view4.camera_choice.set(obs_front[0].label)
    ctrl4.primary_selected()
    assert persisted4 == [_pref(_ep(0, id_obs, "OBS"), pref_c4.secondary)]


def test_untouched_weak_other_slot_blocks_self_owned_device_hijack(monkeypatch):
    """未触碰弱/旧对端自动升级必须排除已归属本槽位的设备（C5/C6/C6b/C6c/C6d）。"""
    id_front, id_side, id_obs = r"\\?\usb#front", r"\\?\usb#side", r"\\?\obs#1"

    # C5（半升级同名）、C6（旧版纯索引+device_id 侧摄）与 C6b（旧版纯索引+唯一名侧摄）单摄回退
    for pref_case, lone_items in (
        (_pref(_ep(0, None, "1080P USB"), _ep(1, id_side, "1080P USB")), [("1080P USB", id_side)]),
        (_pref(_ep(0), _ep(1, id_side, "Side")), [("Side", id_side)]),
        (_pref(_ep(0), _ep(1, None, "Side")), [("Side", id_side)]),
    ):
        ctrl, view, _statuses, persisted = _persisting_controller(pref_case, monkeypatch)
        lone = _entries(lone_items)
        ctrl.apply_entries(lone, True)
        assert _labels(view) == (lone[0].label, NO_SECOND_CAMERA)
        ctrl.secondary_selected()
        assert persisted == [_pref(pref_case.primary)]

    # C6c：副摄选 OBS 时，不把已归属副摄的 Side 写入旧版纯索引主摄
    pref_c6c = _pref(_ep(0), _ep(1, id_side, "Side"))
    ctrl_c6c, view_c6c, _sc, persisted_c6c = _persisting_controller(pref_c6c, monkeypatch)
    side_obs = _entries([("Side", id_side), ("OBS", id_obs)])
    ctrl_c6c.apply_entries(side_obs, True)
    view_c6c.camera_choice.set(side_obs[0].label)
    view_c6c.camera_choice_2.set(side_obs[1].label)
    ctrl_c6c.secondary_selected()
    assert persisted_c6c == [_pref(_ep(0), _ep(1, id_obs, "OBS"))]

    # C6d：对称地，主摄选 OBS 时不把已归属主摄的 Front 写入旧版纯索引副摄
    pref_c6d = _pref(_ep(0, id_front, "Front"), _ep(1))
    ctrl_c6d, view_c6d, _sd, persisted_c6d = _persisting_controller(pref_c6d, monkeypatch)
    obs_front = _entries([("OBS", id_obs), ("Front", id_front)])
    ctrl_c6d.apply_entries(obs_front, True)
    view_c6d.camera_choice.set(obs_front[0].label)
    view_c6d.camera_choice_2.set(obs_front[1].label)
    ctrl_c6d.primary_selected()
    assert persisted_c6d == [_pref(_ep(0, id_obs, "OBS"), _ep(1))]


def test_weak_legacy_other_slot_handles_swapped_reconnect_and_hardware_drift(monkeypatch):
    """弱旧对端遇编号互换重连、单摄切换重选或单路离线漂移时，不再误判同设备冲突或误清离线对端。"""
    id_front, id_side, id_other = r"\\?\usb#front", r"\\?\usb#side", r"\\?\usb#other"

    # 场景 1：同名弱主摄 + 强侧摄在互换重连后直接确认副摄，及先切单摄再重选副摄均成功升级双摄
    pref_s1 = _pref(_ep(0, None, "1080P USB"), _ep(1, id_side, "1080P USB"))
    swapped = _entries([("1080P USB", id_side), ("1080P USB", id_front)])
    expected_s1 = _pref(_ep(1, id_front, "1080P USB"), _ep(0, id_side, "1080P USB"))

    ctrl1, view1, statuses1, persisted1 = _persisting_controller(pref_s1, monkeypatch)
    ctrl1.apply_entries(swapped, True)
    assert _labels(view1) == (swapped[1].label, swapped[0].label)
    statuses1.clear()
    ctrl1.secondary_selected()
    assert persisted1 == [expected_s1] and statuses1 == []

    ctrl1b, view1b, statuses1b, persisted1b = _persisting_controller(pref_s1, monkeypatch)
    ctrl1b.apply_entries(swapped, True)
    statuses1b.clear()
    view1b.camera_choice_2.set(NO_SECOND_CAMERA)
    ctrl1b.secondary_selected()
    view1b.camera_choice_2.set(swapped[0].label)
    ctrl1b.secondary_selected()
    assert view1b.camera_choice_2.get() == swapped[0].label
    assert persisted1b[-1] == expected_s1 and statuses1b == []

    # 场景 2：旧版纯索引主摄 + 强侧摄在互换双摄下切单摄后重选侧摄，自动升级主摄为 Front
    pref_s2 = _pref(_ep(0), _ep(1, id_side, "Side"))
    swapped_distinct = _entries([("Side", id_side), ("Front", id_front)])
    ctrl2, view2, statuses2, persisted2 = _persisting_controller(pref_s2, monkeypatch)
    ctrl2.apply_entries(swapped_distinct, True)
    assert _labels(view2) == (swapped_distinct[1].label, swapped_distinct[0].label)
    statuses2.clear()
    view2.camera_choice_2.set(NO_SECOND_CAMERA)
    ctrl2.secondary_selected()
    view2.camera_choice_2.set(swapped_distinct[0].label)
    ctrl2.secondary_selected()
    assert view2.camera_choice_2.get() == swapped_distinct[0].label
    assert persisted2[-1] == _pref(_ep(1, id_front, "Front"), _ep(0, id_side, "Side"))
    assert statuses2 == []

    # 场景 3-B1（副摄漂移、弱主摄离线）：更新副摄索引并保留离线主摄，绝不覆写为异型号 Other
    ctrl3a, view3a, statuses3a, persisted3a = _persisting_controller(pref_s1, monkeypatch)
    side_other = _entries([("1080P USB", id_side), ("Other", id_other)])
    ctrl3a.apply_entries(side_other, True)
    assert _labels(view3a) == (side_other[1].label, side_other[0].label)
    statuses3a.clear()
    ctrl3a.secondary_selected()
    assert persisted3a == [_pref(pref_s1.primary, _ep(0, id_side, "1080P USB"))]
    assert statuses3a == []

    # 场景 3-B2（主摄漂移、弱侧摄离线）：更新主摄索引并保留离线侧摄，绝不误清空
    pref_s3b = _pref(_ep(0, id_front, "1080P USB"), _ep(1, None, "1080P USB"))
    ctrl3b, view3b, statuses3b, persisted3b = _persisting_controller(pref_s3b, monkeypatch)
    other_front = _entries([("Other", id_other), ("1080P USB", id_front)])
    ctrl3b.apply_entries(other_front, True)
    assert _labels(view3b) == (other_front[1].label, NO_SECOND_CAMERA)
    statuses3b.clear()
    ctrl3b.primary_selected()
    assert persisted3b == [_pref(_ep(1, id_front, "1080P USB"), pref_s3b.secondary)]
    assert statuses3b == []


def test_swap_cameras_swaps_selection_persists_and_syncs_warmup(monkeypatch):
    ctrl, view, service, statuses, _posted, active = _make_controller(
        preferred=CameraSelectionPref(), monkeypatch=monkeypatch
    )
    persisted: list[CameraSelectionPref] = []
    monkeypatch.setattr(cameras_mod, "save_camera_selection", persisted.append)

    entries = _entries([("USB Cam", r"\\?\usb#a"), ("USB Cam", r"\\?\usb#b")])
    ctrl.apply_entries(entries, True)
    assert view.swap_btn.cget("state") == "disabled" and ctrl.swap_cameras() is False

    view.camera_choice_2.set(entries[1].label)
    ctrl.secondary_selected()
    assert view.swap_btn.cget("state") == "normal"
    service.prepared.clear()
    persisted.clear()

    assert ctrl.swap_cameras() is True
    assert _labels(view) == (entries[1].label, entries[0].label)
    assert ctrl.selected_indices() == (1, 0)
    assert (persisted[-1].primary.device_id, persisted[-1].secondary.device_id) == (
        r"\\?\usb#b",
        r"\\?\usb#a",
    )
    assert (service.prepared[-1][PRIMARY].index, service.prepared[-1][SECONDARY].index) == (1, 0)
    assert statuses and "已互换正/侧摄像头" in statuses[-1]

    # 运行中拒绝互换
    active[0] = True
    ctrl.set_refresh_enabled()
    assert view.swap_btn.cget("state") == "disabled" and ctrl.swap_cameras() is False


def test_concurrent_enumeration_disables_both_combos_and_defers_while_session_active(monkeypatch):
    ctrl, view, service, _statuses, posted, active = _make_controller(
        preferred=CameraSelectionPref(), monkeypatch=monkeypatch
    )
    initial = _entries([("Front", r"\\?\usb#f"), ("Side", r"\\?\usb#s")])
    ctrl.apply_entries(initial, True)
    view.camera_choice_2.set(initial[1].label)
    ctrl.secondary_selected()
    service.prepared.clear()

    # 1. 开始枚举时同步禁用两路下拉、刷新键与互换键
    ctrl.start_enumeration()
    assert ctrl.enumerating.is_set()
    assert (
        _states(view.camera_combo, view.camera_combo_2, view.refresh_btn, view.swap_btn)
        == ("disabled",) * 4
    )

    # 2. 枚举未返回前会话启动；后台回调到达时绝不解锁下拉或篡改运行中 self.source
    active[0] = True
    refreshed = _entries([("Side", r"\\?\usb#s"), ("Front", r"\\?\usb#f")])
    service.refresh_callbacks[-1](CatalogSnapshot(tuple(refreshed), ok=True))
    while posted:
        posted.pop(0)()

    assert not ctrl.enumerating.is_set()
    assert _states(view.camera_combo, view.camera_combo_2, view.refresh_btn) == ("disabled",) * 3
    assert ctrl.source.value == "0"
    assert view.camera_choice.get() == "摄像头 0: Front"
    assert service.prepared == []

    # 3. 会话结束后补应用缓存结果：按硬件 ID 精确回绑并恢复 readonly
    active[0] = False
    assert ctrl.apply_pending_entries() is True
    assert _states(view.camera_combo, view.camera_combo_2) == ("readonly", "readonly")
    assert ctrl.selected_indices() == (1, 0)
    assert _labels(view) == ("摄像头 1: Front", "摄像头 0: Side")
    assert ctrl.apply_pending_entries() is False


def test_failed_enumeration_restores_both_combos_when_idle(monkeypatch):
    ctrl, view, _service, statuses, _posted, _active = _make_controller(
        preferred=CameraSelectionPref(), monkeypatch=monkeypatch
    )
    ctrl.apply_entries(
        [CameraDevice(label="摄像头 0", index=0), CameraDevice(label="摄像头 1", index=1)], True
    )
    ctrl.start_enumeration()
    assert _states(view.camera_combo, view.camera_combo_2) == ("disabled", "disabled")

    ctrl.apply_entries([], False)
    assert _states(view.camera_combo, view.camera_combo_2) == ("readonly", "readonly")
    assert statuses[-1] == "刷新摄像头失败，已保留原有列表。"


def test_session_config_freezes_device_ids_into_capture_specs():
    pri = CameraDevice(label="Front", index=1, name="USB Cam", device_id=r"\\?\USB#FRONT")
    sec = CameraDevice(label="Side", index=0, name="USB Cam", device_id=r"\\?\USB#SIDE")
    req = InputRequest.camera(pri, sec)
    cfg = session_config(UiState(req, pose_variant="full", workers=2, enable_hands=False))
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

    def _add(self, kind: str, coords: tuple[float, ...], **kw: Any) -> int:
        iid = self.next_id
        self.next_id += 1
        self.items[iid] = {"kind": kind, "coords": coords, **kw}
        return iid

    def create_image(self, x: float, y: float, **kw: Any) -> int:
        return self._add("image", (x, y), **kw)

    def create_text(self, x: float, y: float, **kw: Any) -> int:
        return self._add("text", (x, y), **kw)

    def create_rectangle(self, x0: float, y0: float, x1: float, y1: float, **kw: Any) -> int:
        return self._add("rect", (x0, y0, x1, y1), **kw)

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

        def _panel(parent=None, **_kw):
            return SimpleNamespace(frame=FakeWidget(parent, tcl_error=tcl_error))

        for attr in (
            "RecordingPanel",
            "PracticeBlock",
            "ExamWorkspacePanel",
            "StatusPanel",
            "PreviewSurface",
        ):
            monkeypatch.setattr(win_mod, attr, _panel)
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
        new_entries = _entries([("Front", r"\\?\usb#f"), ("Side", r"\\?\usb#s")])
        # 会话活跃期间到达的枚举结果应先缓存，不得解锁下拉框
        ctrl.apply_entries(new_entries, True)
        assert _states(capture_view.camera_combo, capture_view.camera_combo_2) == (
            "disabled",
            "disabled",
        )

        preview_cleared: list[bool] = []
        view = SimpleNamespace(
            capture=capture_view,
            status=SimpleNamespace(status_var=FakeVar(value="")),
            preview=SimpleNamespace(
                clear=lambda: preview_cleared.append(True),
                set_dual_visible=lambda _v: None,
            ),
            recording=SimpleNamespace(record_btn=FakeWidget()),
            compare_btn=FakeWidget(),
        )
        session = session_mod.SessionController(
            view,
            controls=LiveControls(),
            cameras=ctrl,
            recording=SimpleNamespace(session_running=lambda _r: None),
            modes=ModeManager(),
            workflows=SimpleNamespace(session_ended=lambda *_a, **_k: None),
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
        assert _states(capture_view.camera_combo, capture_view.camera_combo_2) == (
            "readonly",
            "readonly",
        )
        assert [e.index for e in ctrl.entries] == [0, 1]
