# -*- coding: utf-8 -*-
"""摄像头枚举器测试：Property 1/2/3 属性测试 + probe_camera 示例测试。

probe 通过注入，不接触真实摄像头硬件，保证确定性。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest
from hypothesis import given, settings, strategies as st

# 确保仓库根目录在 sys.path 上（与项目其它入口一致）。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.foundation import CameraEndpointPref, CameraSelectionPref  # noqa: E402
from core.media import (  # noqa: E402
    apply_primary_selection,
    apply_secondary_selection,
    device_tag,
    endpoint_from_device,
    enrich_endpoint_pref,
    media_foundation_devices,
    pick_restored_labels,
    resolve_camera_selection,
    same_physical_endpoint,
)
from core.media.camera.devices import (  # noqa: E402
    SCAN_LIMIT_MAX,
    SCAN_LIMIT_MIN,
    CameraDevice as CameraEntry,
    clamp_scan_limit,
    enumerate_cameras,
    make_label,
    probe_camera,
)


def _clamp(n: int) -> int:
    return max(SCAN_LIMIT_MIN, min(n, SCAN_LIMIT_MAX))


# Feature: camera-dropdown-selection, Property 1: 枚举结果等于可用编号与扫描范围的交集（升序、去重）
@settings(max_examples=200)
@given(
    available=st.sets(st.integers(min_value=0, max_value=40)),
    scan_limit=st.integers(min_value=-10, max_value=50),
)
def test_property1_enumerate_equals_intersection(available: set[int], scan_limit: int) -> None:
    probe = lambda i: i in available  # noqa: E731
    no_names = lambda: []  # noqa: E731
    result = [e.index for e in enumerate_cameras(scan_limit, probe, no_names)]
    expected = sorted(i for i in available if 0 <= i <= _clamp(scan_limit))
    assert result == expected
    # 无设备名时 CameraEntry 的 label 回退为 make_label(index)。
    for e in enumerate_cameras(scan_limit, probe, no_names):
        assert isinstance(e, CameraEntry)
        assert e.label == make_label(e.index)


# Feature: camera-dropdown-selection, enumerate_cameras 注入设备名时 label 含友好名
# Feature: camera-dropdown-selection, 有设备清单时直接据清单生成条目（不 probe）
def test_enumerate_uses_device_names() -> None:
    # 有设备清单时（MF/pygrabber 枚举成功），直接据清单生成条目，
    # 不再逐个 cv2 probe（避免 MSMF 慢首帧误杀设备）。
    probe_calls: list[int] = []

    def probe(i: int) -> bool:
        probe_calls.append(i)
        return True

    names = lambda: ["前置摄像头", "USB 外接"]  # noqa: E731
    entries = enumerate_cameras(3, probe, names)
    assert [e.index for e in entries] == [0, 1]
    assert entries[0].label == "摄像头 0: 前置摄像头"
    assert entries[1].label == "摄像头 1: USB 外接"
    assert probe_calls == []  # 清单可用时不触发 probe


# Feature: camera-dropdown-selection, 设备清单条目数受 scan_limit 上限钳制
def test_enumerate_names_clamped_by_scan_limit() -> None:
    names = lambda: ["a", "b", "c", "d"]  # noqa: E731
    # clamp_scan_limit(1) == 1 → 仅保留 index 0、1
    entries = enumerate_cameras(1, lambda i: True, names)
    assert [e.index for e in entries] == [0, 1]
    assert [e.label for e in entries] == ["摄像头 0: a", "摄像头 1: b"]


# Feature: camera-dropdown-selection, 无设备清单时回退逐编号 probe 扫描
def test_enumerate_fallback_probe_when_no_names() -> None:
    available = {0, 2}
    probe = lambda i: i in available  # noqa: E731
    no_names = lambda: []  # noqa: E731
    entries = enumerate_cameras(5, probe, no_names)
    assert [e.index for e in entries] == [0, 2]
    assert [e.label for e in entries] == ["摄像头 0", "摄像头 2"]


# Feature: camera-dropdown-selection, Property 2: 扫描上限被钳制到 [1, 32]
@settings(max_examples=200, deadline=None)
@given(scan_limit=st.integers(min_value=-1000, max_value=1000))
def test_property2_scan_limit_clamped(scan_limit: int) -> None:
    probed: list[int] = []

    def spy(i: int) -> bool:
        probed.append(i)
        return False

    no_names = lambda: []  # noqa: E731
    enumerate_cameras(scan_limit, spy, no_names)
    assert probed  # 至少探测了一个编号
    assert min(probed) == 0
    assert max(probed) == _clamp(scan_limit)
    assert _clamp(scan_limit) == max(1, min(scan_limit, 32))


# Feature: camera-dropdown-selection, Property 3: 显示文本与编号一一对应且非空
@settings(max_examples=200)
@given(indices=st.lists(st.integers(min_value=0, max_value=1000), unique=True))
def test_property3_make_label_injective_nonempty(indices: list[int]) -> None:
    labels = [make_label(i) for i in indices]
    for lbl in labels:
        assert isinstance(lbl, str) and lbl.strip() != ""
    # 单射：不同编号产生不同文本。
    assert len(set(labels)) == len(indices)


# ---- probe_camera 示例测试（mock cv2.VideoCapture，不接触真实硬件） ----


def _make_cap(opened: bool, read_return):
    cap = mock.MagicMock()
    cap.isOpened.return_value = opened
    cap.read.return_value = read_return
    return cap


def test_probe_camera_not_opened() -> None:
    import numpy as np

    cap = _make_cap(False, (False, None))
    with mock.patch("cv2.VideoCapture", return_value=cap):
        assert probe_camera(0) is False
    cap.release.assert_called_once()


def test_probe_camera_opened_empty_frame() -> None:
    import numpy as np

    # frame 为 None
    cap1 = _make_cap(True, (True, None))
    with mock.patch("cv2.VideoCapture", return_value=cap1):
        assert probe_camera(0) is False
    cap1.release.assert_called_once()

    # frame 存在但 size==0
    empty = np.empty((0,), dtype="uint8")
    cap2 = _make_cap(True, (True, empty))
    with mock.patch("cv2.VideoCapture", return_value=cap2):
        assert probe_camera(0) is False
    cap2.release.assert_called_once()


def test_probe_camera_opened_valid_frame() -> None:
    import numpy as np

    frame = np.zeros((4, 4, 3), dtype="uint8")
    cap = _make_cap(True, (True, frame))
    with mock.patch("cv2.VideoCapture", return_value=cap):
        assert probe_camera(0) is True
    cap.release.assert_called_once()


def test_probe_camera_timeout() -> None:
    import time

    import numpy as np

    cap = mock.MagicMock()
    cap.isOpened.return_value = True

    def slow_read():
        time.sleep(5.0)
        return (True, np.zeros((4, 4, 3), dtype="uint8"))

    cap.read.side_effect = slow_read
    with mock.patch("cv2.VideoCapture", return_value=cap):
        # 超时阈值很短：应判不可用且不阻塞过久。
        start = time.perf_counter()
        result = probe_camera(0, timeout_s=0.2)
        elapsed = time.perf_counter() - start
    assert result is False
    assert elapsed < 2.0


def test_probe_camera_exception_released() -> None:
    cap = mock.MagicMock()
    cap.isOpened.return_value = True
    cap.read.side_effect = RuntimeError("driver error")
    with mock.patch("cv2.VideoCapture", return_value=cap):
        assert probe_camera(0) is False
    cap.release.assert_called_once()


# ---- 硬件标识（MF symbolic link）、同名双摄区分与回绑优先级 ----


def test_same_name_cameras_consume_name_unique_with_stable_device_tag() -> None:
    id_front = r"\\?\USB#VID_046D&PID_085C&MI_00#7&11111111&0&0000#{guid}\global"
    id_side = r"\\?\USB#VID_046D&PID_085C&MI_00#7&22222222&0&0000#{guid}\global"
    tag_front = device_tag(id_front)
    tag_side = device_tag(id_side)
    assert tag_front and tag_side and tag_front != tag_side
    # 大小写无关、跨次确定
    assert device_tag(id_front.lower()) == tag_front

    entries = enumerate_cameras(
        5,
        lambda _i: pytest.fail("no probe"),
        lambda: [
            ("1080P USB Camera", id_front),
            ("1080P USB Camera", id_side),
            ("Unique Cam", r"\\?\usb#3"),
        ],
    )
    assert [(e.index, e.name_unique, e.device_id) for e in entries] == [
        (0, False, id_front.lower()),
        (1, False, id_side.lower()),
        (2, True, r"\\?\usb#3"),
    ]
    assert entries[0].label == f"摄像头 0: 1080P USB Camera [ID:{tag_front}]"
    assert entries[1].label == f"摄像头 1: 1080P USB Camera [ID:{tag_side}]"
    # 唯一设备名不加冗余后缀
    assert entries[2].label == "摄像头 2: Unique Cam"

    # 发生 0↔1 编号漂移后，短标签仍然严格跟随物理硬件 ID
    swapped = enumerate_cameras(
        5,
        lambda _i: pytest.fail("no probe"),
        lambda: [("1080P USB Camera", id_side), ("1080P USB Camera", id_front)],
    )
    assert f"[ID:{tag_side}]" in swapped[0].label
    assert f"[ID:{tag_front}]" in swapped[1].label

    # 缺硬件 ID 的同名双摄（如 DSHOW 回退）同样消费 name_unique 标注（同名）
    no_id = enumerate_cameras(
        5, lambda _i: pytest.fail("no probe"), lambda: [("USB", None), ("USB", None)]
    )
    assert [e.label for e in no_id] == ["摄像头 0: USB（同名）", "摄像头 1: USB（同名）"]


def test_media_foundation_devices_safe_on_non_windows(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert media_foundation_devices() is None


def test_resolve_camera_selection_rebinds_by_device_id_after_index_swap() -> None:
    id_front = r"\\?\usb#vid_1#front"
    id_side = r"\\?\usb#vid_1#side"
    pref = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, device_id=id_front, name="1080P USB Camera"),
        secondary=CameraEndpointPref(index=1, device_id=id_side, name="1080P USB Camera"),
    )
    swapped_entries = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [("1080P USB Camera", id_side), ("1080P USB Camera", id_front)],
    )
    resolved = resolve_camera_selection(swapped_entries, pref)
    assert resolved.primary.device is not None and resolved.primary.device.index == 1
    assert resolved.primary.matched_by == "device_id" and resolved.primary.index_changed
    assert resolved.secondary.device is not None and resolved.secondary.device.index == 0
    assert resolved.secondary.matched_by == "device_id" and resolved.secondary.index_changed
    assert resolved.notice is not None and "互换" in resolved.notice


def test_resolve_camera_selection_unique_name_and_legacy_index_and_mismatch_guards() -> None:
    # 1. 硬件 ID 改变（换 USB 口）但设备名唯一：按唯一设备名回绑并提示编号变化
    pref_unique = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, device_id=r"\\?\usb#old_f", name="Logitech Front"),
        secondary=CameraEndpointPref(index=1, device_id=r"\\?\usb#old_s", name="Sony Side"),
    )
    moved_entries = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [
            ("Virtual Cam", r"\\?\virt#0"),
            ("Logitech Front", r"\\?\usb#new_f"),
            ("Sony Side", r"\\?\usb#new_s"),
        ],
    )
    res_moved = resolve_camera_selection(moved_entries, pref_unique)
    assert res_moved.primary.device is not None and res_moved.primary.device.index == 1
    assert res_moved.primary.matched_by == "unique_name"
    assert res_moved.secondary.device is not None and res_moved.secondary.device.index == 2
    assert res_moved.notice is not None and "编号变化" in res_moved.notice

    # 2. 旧版仅含整数索引配置：唯一名称静默兼容，同名双摄回退并明确警告
    pref_legacy = CameraSelectionPref(
        primary=CameraEndpointPref(index=0),
        secondary=CameraEndpointPref(index=1),
    )
    unique_entries = enumerate_cameras(5, lambda _i: False, lambda: ["Front", "Side"])
    res_legacy_ok = resolve_camera_selection(unique_entries, pref_legacy)
    assert (res_legacy_ok.primary.device.index, res_legacy_ok.secondary.device.index) == (0, 1)
    assert res_legacy_ok.notice is None

    dup_entries = enumerate_cameras(
        5, lambda _i: False, lambda: [("USB", r"\\?\usb#a"), ("USB", r"\\?\usb#b")]
    )
    res_legacy_dup = resolve_camera_selection(dup_entries, pref_legacy)
    assert (res_legacy_dup.primary.device.index, res_legacy_dup.secondary.device.index) == (0, 1)
    assert res_legacy_dup.primary.ambiguous and res_legacy_dup.notice is not None
    assert "同名" in res_legacy_dup.notice

    # 3. 已保存硬件 ID 的正面摄像头被拔出，原索引 0 上现为另一台新设备：绝不静默错绑
    pref_id = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, device_id=r"\\?\usb#front", name="USB"),
        secondary=CameraEndpointPref(index=1, device_id=r"\\?\usb#side", name="USB"),
    )
    replaced_entries = enumerate_cameras(
        5, lambda _i: False, lambda: [("USB", r"\\?\usb#side"), ("USB", r"\\?\usb#brand_new")]
    )
    res_replaced = resolve_camera_selection(replaced_entries, pref_id)
    assert res_replaced.secondary.device is not None and res_replaced.secondary.device.index == 0
    assert res_replaced.primary.device is None and res_replaced.primary.ambiguous
    assert res_replaced.notice is not None and "核对" in res_replaced.notice

    # pick_restored_labels 自动避开已被侧摄占用的索引 0，避免正/侧撞车
    pri_lbl, sec_lbl = pick_restored_labels(
        replaced_entries,
        pref_id,
        res_replaced,
        current_primary="",
        current_secondary="",
        no_second_label="无（单摄像头）",
    )
    assert sec_lbl == replaced_entries[0].label
    assert pri_lbl == replaced_entries[1].label

    # endpoint_from_device / enrich_endpoint_pref 补全旧偏好、同步同硬件 ID 漂移索引，且不覆写未插入设备
    enriched = enrich_endpoint_pref(CameraEndpointPref(index=0), dup_entries[0])
    assert enriched == endpoint_from_device(dup_entries[0])
    shifted_same_id = enrich_endpoint_pref(
        CameraEndpointPref(index=0, device_id=r"\\?\usb#b", name="USB"), dup_entries[1]
    )
    assert shifted_same_id == CameraEndpointPref(index=1, device_id=r"\\?\usb#b", name="USB")
    preserved = enrich_endpoint_pref(
        CameraEndpointPref(index=2, device_id=r"\\?\usb#gone"), dup_entries[0]
    )
    assert preserved == CameraEndpointPref(index=2, device_id=r"\\?\usb#gone")


def test_resolve_camera_selection_global_tiers_prevent_stealing_and_warn_on_dshow_fallback() -> (
    None
):
    id_front = r"\\?\usb#vid_1#front"
    id_side = r"\\?\usb#vid_1#side"
    id_other = r"\\?\usb#vid_2#other"
    pref = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, device_id=id_front, name="1080P USB Camera"),
        secondary=CameraEndpointPref(index=1, device_id=id_side, name="1080P USB Camera"),
    )

    # 1. 拔掉正面摄像头，仅剩另一型号 + 原侧面摄像头：primary 不得凭 unique_name 抢占 secondary 的精确 device_id
    with_other = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [("Other Cam", id_other), ("1080P USB Camera", id_side)],
    )
    res_with_other = resolve_camera_selection(with_other, pref)
    assert res_with_other.secondary.device is not None
    assert res_with_other.secondary.device.index == 1
    assert res_with_other.secondary.matched_by == "device_id"
    assert res_with_other.primary.device is None
    assert res_with_other.primary.ambiguous is True
    assert res_with_other.notice is not None and "核对" in res_with_other.notice

    # 2. 拔掉正面摄像头，全机仅剩原侧面一台：同样绝不把物理侧面当成 primary 抢占
    only_side = enumerate_cameras(5, lambda _i: False, lambda: [("1080P USB Camera", id_side)])
    res_only_side = resolve_camera_selection(only_side, pref)
    assert res_only_side.secondary.device is not None
    assert res_only_side.secondary.device.index == 0
    assert res_only_side.secondary.matched_by == "device_id"
    assert res_only_side.primary.device is None
    assert res_only_side.notice is not None and "核对" in res_only_side.notice

    # 3. 已存 MF 硬件 ID 的同名双摄在运行时降级为无硬件 ID（如 DSHOW 回退）：不得静默回退，必须明确提示
    dshow_fallback = enumerate_cameras(
        5, lambda _i: False, lambda: [("1080P USB Camera", None), ("1080P USB Camera", None)]
    )
    res_dshow = resolve_camera_selection(dshow_fallback, pref)
    assert res_dshow.primary.device is not None and res_dshow.primary.matched_by == "index"
    assert res_dshow.secondary.device is not None and res_dshow.secondary.matched_by == "index"
    assert res_dshow.primary.ambiguous and res_dshow.secondary.ambiguous
    assert res_dshow.notice is not None and "缺少硬件标识" in res_dshow.notice

    # 4. 同名无硬件 ID 偏好中拔掉一台仅剩一台：跳过 unique_name，仍标记歧义并提示原绑定未找到
    pref_dup_no_id = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, name="1080P USB Camera"),
        secondary=CameraEndpointPref(index=1, name="1080P USB Camera"),
    )
    lone_no_id = enumerate_cameras(5, lambda _i: False, lambda: [("1080P USB Camera", None)])
    res_lone = resolve_camera_selection(lone_no_id, pref_dup_no_id)
    assert res_lone.primary.matched_by == "index" and res_lone.primary.ambiguous
    assert res_lone.secondary.device is None
    assert res_lone.notice is not None and "未找到" in res_lone.notice and "核对" in res_lone.notice


def test_index_fallback_rejects_mismatched_saved_name_and_enrich_guards_upgrades() -> None:
    # A1：无 device_id 偏好中，原主摄拔出且索引 0 被异型号顶替 -> 拒绝静默错绑，提示未找到，且不覆写偏好
    pref_a1 = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, name="Logitech Front"),
        secondary=CameraEndpointPref(index=1, name="Sony Side"),
    )
    entries_a1 = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [("OBS Virtual Camera", r"\\?\obs#0"), ("Sony Side", r"\\?\sony#1")],
    )
    res_a1 = resolve_camera_selection(entries_a1, pref_a1)
    assert res_a1.primary.device is None
    assert res_a1.primary.matched_by == "none"
    assert res_a1.primary.ambiguous is True
    assert res_a1.secondary.device is not None and res_a1.secondary.device.index == 1
    assert res_a1.notice is not None and "原绑定摄像头未找到" in res_a1.notice
    assert enrich_endpoint_pref(pref_a1.primary, entries_a1[0]) == pref_a1.primary

    # A2：已存 device_id+name，运行时 MF 降级 DSHOW 且原主摄被异型号顶替 -> 拒绝绑定且不误报“同名”
    pref_a2 = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, device_id=r"\\?\usb#front", name="Logitech Front"),
        secondary=CameraEndpointPref(index=1, device_id=r"\\?\usb#side", name="Sony Side"),
    )
    entries_a2 = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [("OBS Virtual Camera", None), ("Sony Side", None)],
    )
    res_a2 = resolve_camera_selection(entries_a2, pref_a2)
    assert res_a2.primary.device is None and res_a2.primary.ambiguous is True
    assert res_a2.secondary.device is not None and res_a2.secondary.device.index == 1
    assert res_a2.notice is not None
    assert "原绑定摄像头未找到" in res_a2.notice
    assert "同名" not in res_a2.notice

    # A3：无 device_id 唯一名偏好在 MF 恢复后发生 0↔1 漂移 -> enrich_endpoint_pref 允许按唯一名同步升级
    pref_a3 = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, name="Front"),
        secondary=CameraEndpointPref(index=1, name="Side"),
    )
    entries_a3 = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [("Side", r"\\?\usb#side"), ("Front", r"\\?\usb#front")],
    )
    res_a3 = resolve_camera_selection(entries_a3, pref_a3)
    assert res_a3.primary.device is not None and res_a3.primary.device.index == 1
    assert res_a3.secondary.device is not None and res_a3.secondary.device.index == 0
    assert enrich_endpoint_pref(pref_a3.primary, res_a3.primary.device) == CameraEndpointPref(
        index=1, device_id=r"\\?\usb#front", name="Front"
    )

    # 同名多摄无 device_id 且双摄均在线（name_unique=False）：无论 allow_unique_name 取值均允许同索引升级、拒绝跨索引覆盖
    dup_entries = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [("USB Cam", r"\\?\usb#a"), ("USB Cam", r"\\?\usb#b")],
    )
    dup_pref = CameraEndpointPref(index=0, name="USB Cam")
    for allow_unique in (True, False):
        assert enrich_endpoint_pref(
            dup_pref, dup_entries[0], allow_unique_name=allow_unique
        ) == endpoint_from_device(dup_entries[0])
        assert enrich_endpoint_pref(dup_pref, dup_entries[1], allow_unique_name=allow_unique) == (
            dup_pref
        )

    # 同名双摄单路离线（设备当前表现为 name_unique=True）：allow_unique_name=False 同时阻断跨索引与同索引自动升级
    lone_side = enumerate_cameras(5, lambda _i: False, lambda: [("1080P USB", r"\\?\usb#side")])[0]
    assert lone_side.name_unique is True
    saved_slot_1 = CameraEndpointPref(index=1, name="1080P USB")
    assert enrich_endpoint_pref(saved_slot_1, lone_side, allow_unique_name=True) == (
        endpoint_from_device(lone_side)
    )
    assert enrich_endpoint_pref(saved_slot_1, lone_side, allow_unique_name=False) == saved_slot_1
    saved_slot_0 = CameraEndpointPref(index=0, name="1080P USB")
    assert enrich_endpoint_pref(saved_slot_0, lone_side, allow_unique_name=False) == saved_slot_0


def test_same_physical_endpoint_contracts() -> None:
    empty = CameraEndpointPref()
    id_a0 = CameraEndpointPref(index=0, device_id=r"\\?\usb#a", name="USB")
    id_a1 = CameraEndpointPref(index=1, device_id=r"\\?\usb#a", name="USB")
    id_b0 = CameraEndpointPref(index=0, device_id=r"\\?\usb#b", name="USB")
    weak_usb0 = CameraEndpointPref(index=0, name="USB")
    weak_other0 = CameraEndpointPref(index=0, name="Other")
    weak_idx0 = CameraEndpointPref(index=0)
    weak_idx1 = CameraEndpointPref(index=1)

    assert same_physical_endpoint(empty, id_a0) is False
    assert same_physical_endpoint(id_a0, empty) is False
    # 双方均有硬件 ID：只按 device_id 判等（跨索引同 ID 为真，同索引异 ID 为假）
    assert same_physical_endpoint(id_a0, id_a1) is True
    assert same_physical_endpoint(id_a0, id_b0) is False
    # 任一方缺硬件 ID：已知异型号必为假；名称兼容或缺失时按索引判等
    assert same_physical_endpoint(weak_other0, id_a0) is False
    assert same_physical_endpoint(weak_usb0, id_a0) is True
    assert same_physical_endpoint(weak_usb0, id_a1) is False
    assert same_physical_endpoint(weak_idx0, id_a0) is True
    assert same_physical_endpoint(weak_idx1, id_a0) is False


def test_apply_primary_and_secondary_selection_all_branches() -> None:
    id_front = r"\\?\usb#front"
    id_side = r"\\?\usb#side"
    id_other = r"\\?\usb#other"
    id_new = r"\\?\usb#brand_new"

    swapped = enumerate_cameras(
        5, lambda _i: False, lambda: [("1080P USB", id_side), ("1080P USB", id_front)]
    )
    lone_side = enumerate_cameras(5, lambda _i: False, lambda: [("1080P USB", id_side)])[0]
    side_plus_obs = enumerate_cameras(
        5, lambda _i: False, lambda: [("1080P USB", id_side), ("OBS", r"\\?\obs#1")]
    )
    side_plus_other = enumerate_cameras(
        5, lambda _i: False, lambda: [("1080P USB", id_side), ("Other", id_other)]
    )
    other_plus_front = enumerate_cameras(
        5, lambda _i: False, lambda: [("Other", id_other), ("1080P USB", id_front)]
    )
    distinct_swapped = enumerate_cameras(
        5, lambda _i: False, lambda: [("Side", id_side), ("Front", id_front)]
    )

    # 1. 在线对端直接冲突：主路清空副路，副路拒绝覆盖
    pref_ids = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, device_id=id_front, name="1080P USB"),
        secondary=CameraEndpointPref(index=1, device_id=id_side, name="1080P USB"),
    )
    res_p, cleared = apply_primary_selection(pref_ids, swapped[0], swapped[0])
    assert cleared is True
    assert res_p == CameraSelectionPref(
        primary=endpoint_from_device(swapped[0]), secondary=CameraEndpointPref()
    )
    res_s, conflicted = apply_secondary_selection(pref_ids, swapped[1], swapped[1])
    assert conflicted is True and res_s == pref_ids

    # 2. 同名双摄单路离线：操作副路（清空或选 OBS）不得将物理侧摄跨索引升级为主摄 ID
    pref_same_no_id = CameraSelectionPref(
        primary=CameraEndpointPref(index=1, name="1080P USB"),
        secondary=CameraEndpointPref(index=0, name="1080P USB"),
    )
    res_clear, conflict_clear = apply_secondary_selection(pref_same_no_id, None, lone_side)
    assert conflict_clear is False
    assert res_clear.primary == pref_same_no_id.primary
    assert res_clear.secondary == CameraEndpointPref()

    pref_three = CameraSelectionPref(
        primary=CameraEndpointPref(index=1, name="1080P USB"),
        secondary=CameraEndpointPref(index=2, name="1080P USB"),
    )
    res_obs, conflict_obs = apply_secondary_selection(
        pref_three, side_plus_obs[1], side_plus_obs[0]
    )
    assert conflict_obs is False
    assert res_obs.primary == pref_three.primary
    assert res_obs.secondary == endpoint_from_device(side_plus_obs[1])

    # 3. 弱旧对端 + 名称兼容在线对端（同名互换 / 旧版纯索引）：正/侧双向均升级在线对端并保存双摄
    pref_weak_pri = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, name="1080P USB"),
        secondary=CameraEndpointPref(index=1, device_id=id_side, name="1080P USB"),
    )
    res_swap_sec, conf_swap_sec = apply_secondary_selection(pref_weak_pri, swapped[0], swapped[1])
    assert conf_swap_sec is False
    assert res_swap_sec == CameraSelectionPref(
        primary=endpoint_from_device(swapped[1]), secondary=endpoint_from_device(swapped[0])
    )

    pref_weak_sec = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, device_id=id_front, name="1080P USB"),
        secondary=CameraEndpointPref(index=1, name="1080P USB"),
    )
    res_swap_pri, clr_swap_pri = apply_primary_selection(pref_weak_sec, swapped[1], swapped[0])
    assert clr_swap_pri is False
    assert res_swap_pri == CameraSelectionPref(
        primary=endpoint_from_device(swapped[1]), secondary=endpoint_from_device(swapped[0])
    )

    pref_legacy_idx = CameraSelectionPref(
        primary=CameraEndpointPref(index=0),
        secondary=CameraEndpointPref(),
    )
    res_legacy, conf_legacy = apply_secondary_selection(
        pref_legacy_idx, distinct_swapped[0], distinct_swapped[1]
    )
    assert conf_legacy is False
    assert res_legacy == CameraSelectionPref(
        primary=endpoint_from_device(distinct_swapped[1]),
        secondary=endpoint_from_device(distinct_swapped[0]),
    )

    # 4. 本槽位同硬件 ID 漂移到弱旧离线对端索引：保留离线对端且绝不覆写为异型号 Other
    res_b1, conf_b1 = apply_secondary_selection(
        pref_weak_pri, side_plus_other[0], side_plus_other[1]
    )
    assert conf_b1 is False
    assert res_b1.primary == pref_weak_pri.primary
    assert res_b1.secondary == endpoint_from_device(side_plus_other[0])

    res_b2, clr_b2 = apply_primary_selection(pref_weak_sec, other_plus_front[1], None)
    assert clr_b2 is False
    assert res_b2.primary == endpoint_from_device(other_plus_front[1])
    assert res_b2.secondary == pref_weak_sec.secondary

    # 5. 非本槽位硬件漂移的新设备撞离线弱旧对端 / 异型号唯一名撞离线对端：维持原拦截与清空语义
    brand_new_at_1 = enumerate_cameras(
        5, lambda _i: False, lambda: [("Other", id_other), ("1080P USB", id_new)]
    )[1]
    res_new, clr_new = apply_primary_selection(pref_weak_sec, brand_new_at_1, None)
    assert clr_new is True
    assert res_new == CameraSelectionPref(
        primary=endpoint_from_device(brand_new_at_1), secondary=CameraEndpointPref()
    )

    pref_distinct = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, name="Front"),
        secondary=CameraEndpointPref(index=1, name="Side"),
    )
    lone_distinct_side = enumerate_cameras(5, lambda _i: False, lambda: [("Side", None)])[0]
    res_dist, clr_dist = apply_primary_selection(pref_distinct, lone_distinct_side, None)
    assert clr_dist is True
    assert res_dist.secondary == CameraEndpointPref()


def test_apply_selection_blocks_default_offline_upgrade_and_self_owned_device_leak() -> None:
    id_front, id_side, id_obs = r"\\?\usb#front", r"\\?\usb#side", r"\\?\obs#1"

    def entries(items):
        return enumerate_cameras(5, lambda _i: False, lambda: list(items))

    ep = CameraEndpointPref
    pref_default = CameraSelectionPref(ep(0, None, "1080P USB"), ep(1, None, "1080P USB"))

    # 双同名均在线时（name_unique=False），默认 0/1 序确认副摄仍合法同索引升级双路硬件 ID
    both_online = entries([("1080P USB", id_front), ("1080P USB", id_side)])
    res_both, conf_both = apply_secondary_selection(pref_default, both_online[1], both_online[0])
    assert conf_both is False
    assert res_both == CameraSelectionPref(
        endpoint_from_device(both_online[0]), endpoint_from_device(both_online[1])
    )

    # C2/C3/C4：默认 0/1 同名双摄单路离线（name_unique=True）时，清空副摄或双向选 OBS 均不得锁死离线槽位
    lone_side = entries([("1080P USB", id_side)])[0]
    res_c2, conf_c2 = apply_secondary_selection(pref_default, None, lone_side)
    assert conf_c2 is False and res_c2 == CameraSelectionPref(pref_default.primary, ep())
    side_obs = entries([("1080P USB", id_side), ("OBS", id_obs)])
    res_c3, conf_c3 = apply_secondary_selection(pref_default, side_obs[1], side_obs[0])
    assert conf_c3 is False
    assert res_c3 == CameraSelectionPref(pref_default.primary, endpoint_from_device(side_obs[1]))
    obs_front = entries([("OBS", id_obs), ("1080P USB", id_front)])
    res_c4, clr_c4 = apply_primary_selection(pref_default, obs_front[0], obs_front[1])
    assert clr_c4 is False
    assert res_c4 == CameraSelectionPref(endpoint_from_device(obs_front[0]), pref_default.secondary)

    # C7：同名双摄单路离线遇无设备名 chosen 撞索引，_reconcile_other_endpoint 同样拦截绕过升级
    pref_c7 = CameraSelectionPref(ep(1, None, "1080P USB"), ep(2, None, "1080P USB"))
    unnamed_at_1 = CameraEntry(label="摄像头 1", index=1, name="", device_id=None, name_unique=True)
    res_c7, conf_c7 = apply_secondary_selection(pref_c7, unnamed_at_1, lone_side)
    assert conf_c7 is True and res_c7 == pref_c7
    unnamed_at_2 = CameraEntry(label="摄像头 2", index=2, name="", device_id=None, name_unique=True)
    res_c7_pri, clr_c7_pri = apply_primary_selection(pref_c7, unnamed_at_2, lone_side)
    assert clr_c7_pri is True
    assert res_c7_pri == CameraSelectionPref(endpoint_from_device(unnamed_at_2), ep())

    # C5/C6/C6b：半升级同名与旧版纯索引主摄配已知 device_id 或唯一名侧摄离线回退，不把已归属 self_pref 设备写入对端
    for pref_case, lone_dev in (
        (CameraSelectionPref(ep(0, None, "1080P USB"), ep(1, id_side, "1080P USB")), lone_side),
        (
            CameraSelectionPref(ep(0), ep(1, id_side, "Side")),
            entries([("Side", id_side)])[0],
        ),
        (
            CameraSelectionPref(ep(0), ep(1, None, "Side")),
            entries([("Side", id_side)])[0],
        ),
    ):
        res_none, conf_none = apply_secondary_selection(pref_case, None, lone_dev)
        assert conf_none is False
        assert res_none == CameraSelectionPref(pref_case.primary, ep())
        # 在线物理互斥仍对原始 active_other 生效，绝不放过同物理设备双绑
        res_same, conf_same = apply_secondary_selection(pref_case, lone_dev, lone_dev)
        assert conf_same is True and res_same == pref_case

    # C6c/C6d：非 None 双向选 OBS 不得把已知本槽位设备写入未触碰旧版纯索引对端
    pref_c6c = CameraSelectionPref(ep(0), ep(1, id_side, "Side"))
    side_obs_c6c = entries([("Side", id_side), ("OBS", id_obs)])
    res_c6c, conf_c6c = apply_secondary_selection(pref_c6c, side_obs_c6c[1], side_obs_c6c[0])
    assert conf_c6c is False
    assert res_c6c == CameraSelectionPref(ep(0), endpoint_from_device(side_obs_c6c[1]))

    pref_c6d = CameraSelectionPref(ep(0, id_front, "Front"), ep(1))
    obs_front_c6d = entries([("OBS", id_obs), ("Front", id_front)])
    res_c6d, clr_c6d = apply_primary_selection(pref_c6d, obs_front_c6d[0], obs_front_c6d[1])
    assert clr_c6d is False
    assert res_c6d == CameraSelectionPref(endpoint_from_device(obs_front_c6d[0]), ep(1))


def test_resolve_notice_priority_hardware_id_attribution_and_basis() -> None:
    # B1：主摄按硬件 ID 漂移恢复 + 侧摄落入同名歧义 -> 高危歧义提示不得被编号变化提示吞没
    pref_b1 = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, device_id=r"\\?\usb#front", name="Unique Front"),
        secondary=CameraEndpointPref(index=1, name="USB Cam"),
    )
    entries_b1 = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [
            ("USB Cam", r"\\?\usb#a"),
            ("USB Cam", r"\\?\usb#b"),
            ("Other", r"\\?\usb#c"),
            ("Unique Front", r"\\?\usb#front"),
        ],
    )
    res_b1 = resolve_camera_selection(entries_b1, pref_b1)
    assert res_b1.primary.index_changed is True
    assert res_b1.secondary.ambiguous is True
    assert res_b1.notice is not None
    assert "尚未保存硬件标识" in res_b1.notice
    assert "核对" in res_b1.notice

    # B2：双路均已存 device_id，仅主摄运行时缺符号链接 -> 提示当前缺少硬件标识而非“尚未保存”
    pref_b2 = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, device_id=r"\\?\usb#front", name="1080P USB"),
        secondary=CameraEndpointPref(index=1, device_id=r"\\?\usb#side", name="1080P USB"),
    )
    entries_b2 = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [("1080P USB", None), ("1080P USB", r"\\?\usb#side")],
    )
    res_b2 = resolve_camera_selection(entries_b2, pref_b2)
    assert res_b2.primary.ambiguous is True and res_b2.secondary.ambiguous is False
    assert res_b2.notice is not None
    assert "缺少硬件标识" in res_b2.notice
    assert "尚未保存" not in res_b2.notice

    # B3：主摄未变按 device_id 命中 + 侧摄漂移按 unique_name 恢复 -> 仅按发生漂移的槽位归因“设备名”
    pref_b3 = CameraSelectionPref(
        primary=CameraEndpointPref(index=0, device_id=r"\\?\usb#front", name="Front"),
        secondary=CameraEndpointPref(index=1, name="Side"),
    )
    entries_b3 = enumerate_cameras(
        5,
        lambda _i: False,
        lambda: [
            ("Front", r"\\?\usb#front"),
            ("Virtual", r"\\?\virt#1"),
            ("Side", None),
        ],
    )
    res_b3 = resolve_camera_selection(entries_b3, pref_b3)
    assert res_b3.primary.matched_by == "device_id" and not res_b3.primary.index_changed
    assert res_b3.secondary.matched_by == "unique_name" and res_b3.secondary.index_changed
    assert res_b3.notice is not None
    assert "设备名" in res_b3.notice
    assert "硬件标识" not in res_b3.notice


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
