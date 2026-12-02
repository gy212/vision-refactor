# -*- coding: utf-8 -*-
"""摄像头设备目录 ``DeviceCatalog``：枚举设备、生成设备身份（编号、名称、名称是否唯一），以及打开时的后端解析。

- 正常枚举只读 Media Foundation 设备名，不打开设备；顺序与 OpenCV ``CAP_MSMF`` 的编号一致。
- 设备名清单不可用时才逐编号探测兜底；兜底跳过本程序正在占用的设备并标为"使用中"（V-6），
  不打断池里的预热。
- ``backend_candidates`` 是后端解析的唯一实现，在采集子进程里调用。
"""

from __future__ import annotations

import logging
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Callable, Iterator

from core.foundation import normalize_camera_device_id
from core.foundation.tasks import TaskGroup
from core.media.camera.identity import device_tag

_logger = logging.getLogger(__name__)

# 扫描上限与探测超时（见 requirements.md 需求 1.5 / 1.7）
DEFAULT_SCAN_LIMIT = 5
SCAN_LIMIT_MIN = 1
SCAN_LIMIT_MAX = 32
PROBE_TIMEOUT_S = 2.0
BUSY_SUFFIX = "（使用中）"

_probe_tasks = TaskGroup("camera-probe")


@dataclass(frozen=True)
class CameraDevice:
    """设备身份，也是下拉菜单中的一个条目。"""

    label: str  # 面向用户的显示文本，如 "摄像头 0: 1080P USB Camera"
    index: int  # 采集后端使用的非负整数编号
    name: str | None = None  # 设备友好名；拿不到时为 None
    name_unique: bool = True  # 同名设备不止一台时为 False，此时名称不能区分正/侧
    busy: bool = False  # 兜底探测时被本程序占用而跳过（V-6）
    device_id: str | None = None  # 规范化的硬件唯一标识（如 Windows MF 符号链接）


@dataclass(frozen=True)
class CatalogSnapshot:
    """一次枚举的结果；``ok=False`` 表示枚举失败，调用方保留原列表。"""

    devices: tuple[CameraDevice, ...] = ()
    ok: bool = True

    def name_of(self, index: int) -> str | None:
        for device in self.devices:
            if device.index == index:
                return device.name
        return None

    def device_id_of(self, index: int) -> str | None:
        for device in self.devices:
            if device.index == index:
                return device.device_id
        return None


def make_label(
    index: int,
    name: str | None = None,
    *,
    busy: bool = False,
    device_id: str | None = None,
    name_unique: bool = True,
) -> str:
    """由编号（及可选设备名、唯一性与硬件标识）生成显示文本。需求 2.2。

    - 提供设备名时返回如 ``"摄像头 0: 1080P USB Camera"``；
    - 同名多摄（``name_unique=False``）且有硬件标识时追加稳定短标签 ``[ID:XXXXXX]``，
      缺少硬件标识时追加 ``（同名）``；
    - 缺省（拿不到设备名）时回退为 ``"摄像头 0"``；
    - 兜底探测跳过的占用设备追加"（使用中）"。
    编号与文本保持一一对应（同一组枚举内编号唯一即可保证文本唯一）。
    """
    clean = (name or "").strip()
    if clean:
        label = f"摄像头 {index}: {clean}"
        if not name_unique:
            tag = device_tag(device_id)
            label = f"{label} [ID:{tag}]" if tag else f"{label}（同名）"
    else:
        label = f"摄像头 {index}"
    return label + BUSY_SUFFIX if busy else label


# --------------------------------------------------------------------------- #
# Media Foundation 设备名与硬件符号链接
# --------------------------------------------------------------------------- #

_MF_VERSION = 0x00020070
_KEY_SRCTYPE = "{C60AC5FE-252A-478F-A0EF-BC8FA5F7CAD3}"
_VAL_VIDCAP = "{8AC3587A-4AE7-42D8-99E0-0A6013EEF90F}"
_KEY_FRIENDLY = "{60D0E559-52F8-4FA2-BBCE-ACDB34A8EC01}"
_KEY_SYMLINK = "{58F0AAD8-22BF-4F8A-BB3D-D2C4978C6E2F}"


class _MediaFoundation:
    """``MFEnumDeviceSources`` 所需的 ctypes 绑定与 COM vtable 调用。"""

    def __init__(self) -> None:
        import ctypes as C
        from ctypes import wintypes as W

        class GUID(C.Structure):
            _fields_ = [
                ("Data1", W.DWORD),
                ("Data2", W.WORD),
                ("Data3", W.WORD),
                ("Data4", C.c_ubyte * 8),
            ]

        self.C, self.W, self.GUID = C, W, GUID
        self.ole32 = C.windll.ole32
        self.mfplat = C.windll.mfplat
        self.mf = C.windll.mf
        self.ole32.CLSIDFromString.argtypes = [C.c_wchar_p, C.POINTER(GUID)]
        self.ole32.CoTaskMemFree.argtypes = [C.c_void_p]
        self.mfplat.MFStartup.argtypes = [C.c_ulong, C.c_ulong]
        self.mfplat.MFCreateAttributes.argtypes = [C.POINTER(C.c_void_p), C.c_uint32]
        self.mf.MFEnumDeviceSources.argtypes = [
            C.c_void_p,
            C.POINTER(C.POINTER(C.c_void_p)),
            C.POINTER(W.UINT),
        ]

    def guid(self, text: str):
        g = self.GUID()
        if self.ole32.CLSIDFromString(text, self.C.byref(g)) != 0:
            raise OSError("CLSIDFromString failed: " + text)
        return g

    def vcall(self, ptr, idx, argtypes, *args):
        # 通过 COM vtable 序号调用接口方法（ptr 为接口指针）。
        C = self.C
        vtbl = C.cast(ptr, C.POINTER(C.c_void_p))[0]
        fn = C.cast(vtbl, C.POINTER(C.c_void_p))[idx]
        proto = C.WINFUNCTYPE(C.c_long, C.c_void_p, *argtypes)
        return proto(fn)(ptr, *args)

    def _get_allocated_string(self, activate, key) -> str | None:
        """读取 ``IMFActivate`` 字符串属性（友好名或符号链接）并确保释放 COM 内存。"""
        C, W = self.C, self.W
        buf = C.c_wchar_p()
        length = W.UINT(0)
        # IMFActivate::GetAllocatedString = vtable index 13
        hr = self.vcall(
            activate,
            13,
            [C.c_void_p, C.POINTER(C.c_wchar_p), C.POINTER(W.UINT)],
            C.byref(key),
            C.byref(buf),
            C.byref(length),
        )
        try:
            return buf.value if hr == 0 and buf.value else None
        finally:
            raw_ptr = C.cast(buf, C.c_void_p)
            if raw_ptr.value:
                self.ole32.CoTaskMemFree(raw_ptr)

    def device_sources(self, devices, count: int) -> list[tuple[str, str | None]]:
        """逐个读取 ``IMFActivate`` 的友好名与硬件符号链接并释放接口。"""
        C = self.C
        key_friendly = self.guid(_KEY_FRIENDLY)
        key_symlink = self.guid(_KEY_SYMLINK)
        sources: list[tuple[str, str | None]] = []
        for i in range(count):
            activate = C.c_void_p(devices[i])
            try:
                name = self._get_allocated_string(activate, key_friendly) or ""
                symlink = normalize_camera_device_id(
                    self._get_allocated_string(activate, key_symlink)
                )
                sources.append((name, symlink))
            finally:
                # IUnknown::Release = vtable index 2
                self.vcall(activate, 2, [])
        return sources

    def enumerate_video_sources(self) -> list[tuple[str, str | None]] | None:
        """在已 ``MFStartup`` 的线程上枚举视频采集设备；任一步失败返回 None。"""
        C, W = self.C, self.W
        attrs = C.c_void_p()
        if self.mfplat.MFCreateAttributes(C.byref(attrs), 1) != 0 or not attrs:
            return None
        try:
            # IMFAttributes::SetGUID = vtable index 24
            if (
                self.vcall(
                    attrs,
                    24,
                    [C.c_void_p, C.c_void_p],
                    C.byref(self.guid(_KEY_SRCTYPE)),
                    C.byref(self.guid(_VAL_VIDCAP)),
                )
                != 0
            ):
                return None
            devices = C.POINTER(C.c_void_p)()
            count = W.UINT(0)
            if self.mf.MFEnumDeviceSources(attrs, C.byref(devices), C.byref(count)) != 0:
                return None
            try:
                return self.device_sources(devices, count.value)
            finally:
                self.ole32.CoTaskMemFree(C.cast(devices, C.c_void_p))
        finally:
            self.vcall(attrs, 2, [])  # IUnknown::Release


def media_foundation_devices() -> list[tuple[str, str | None]] | None:
    """用 Windows Media Foundation 枚举视频采集设备的 ``(友好名, 规范化硬件符号链接)`` 列表。

    返回顺序与 OpenCV ``CAP_MSMF`` 的设备 index 一致；仅 Windows 可用。成功时返回列表
    （可能为空，表示确无设备；单个设备缺少符号链接时第二项为 ``None``）；失败返回 ``None``。
    """
    if sys.platform != "win32":
        return None
    try:
        api = _MediaFoundation()
        # CoInitializeEx：S_OK(0)/S_FALSE(1) 均为本次成功初始化，需配对 Uninit；
        # RPC_E_CHANGED_MODE 等表示线程已被别处初始化，沿用且不由我们 Uninit。
        co_inited = api.ole32.CoInitializeEx(None, 0) in (0, 1)
        mf_started = False
        try:
            if api.mfplat.MFStartup(_MF_VERSION, 0) != 0:
                return None
            mf_started = True
            return api.enumerate_video_sources()
        finally:
            if mf_started:
                api.mfplat.MFShutdown()
            if co_inited:
                api.ole32.CoUninitialize()
    except Exception:
        _logger.debug("Media Foundation 摄像头设备枚举失败", exc_info=True)
        return None


def media_foundation_names() -> list[str] | None:
    """用 Windows Media Foundation 枚举视频采集设备的友好名列表。"""
    sources = media_foundation_devices()
    if sources is None:
        return None
    return [name for name, _device_id in sources]


def _directshow_names() -> list[str] | None:
    try:
        from pygrabber.dshow_graph import FilterGraph

        return list(FilterGraph().get_input_devices())
    except Exception:
        _logger.debug("DirectShow 摄像头名称枚举失败", exc_info=True)
        return None


def list_device_sources() -> list[tuple[str, str | None]]:
    """读取 ``(友好名, 规范化硬件标识)`` 列表，顺序与采集进程的设备 index 一致。

    优先走 Windows Media Foundation（同时拿到名称与硬件符号链接）；MF 不可用时回退
    pygrabber/DirectShow（硬件标识为 ``None``）。
    """
    sources = media_foundation_devices()
    if sources is not None:
        return sources
    return [(name, None) for name in (_directshow_names() or [])]


def list_device_names() -> list[str]:
    """读取摄像头友好名列表，顺序与采集进程的设备 index 一致。"""
    names = media_foundation_names()
    if names is not None:
        return names
    return _directshow_names() or []


def backend_candidates(index: int) -> Iterator[tuple[int, int]]:
    """按顺序给出 ``(cv2 后端, 后端内编号)``；后端解析只在这里做。

    MF 可用时先 ``CAP_MSMF``；设备名唯一且 DirectShow 里也唯一时再按名字找 DSHOW 编号。
    同名双摄不能确定对应关系时不跨后端猜编号，避免录错正/侧摄像头。
    MF 不可用时使用 DirectShow 顺序（与枚举的回退一致）。
    """
    import cv2

    names = media_foundation_names()
    if names is None:
        yield cv2.CAP_DSHOW, index
        return
    yield cv2.CAP_MSMF, index
    if index >= len(names) or names.count(names[index]) != 1:
        return
    directshow = _directshow_names()
    if directshow is not None and directshow.count(names[index]) == 1:
        yield cv2.CAP_DSHOW, directshow.index(names[index])


def device_name(index: int) -> str | None:
    """按采集后端的编号顺序取设备名；拿不到时返回 None（此时不做名称复核）。"""
    names = media_foundation_names()
    if names is None or index >= len(names):
        return None
    return names[index]


def device_identity(index: int) -> tuple[str | None, str | None]:
    """按 Media Foundation 编号顺序取 ``(设备友好名, 规范化硬件标识)``；不可用时返回 ``(None, None)``。"""
    sources = media_foundation_devices()
    if sources is None or index < 0 or index >= len(sources):
        return None, None
    name, dev_id = sources[index]
    clean = (name or "").strip() or None
    return clean, normalize_camera_device_id(dev_id)


def verify_camera_identity(
    index: int,
    *,
    expected_name: str | None = None,
    expected_device_id: str | None = None,
    observed: tuple[str | None, str | None] | None = None,
) -> tuple[str | None, str | None]:
    """打开前复核设备名与硬件标识，返回真实观测到的 ``(设备友好名, 规范化硬件标识)``。

    - ``observed`` 为 ``None`` 时仅执行一次 ``device_identity(index)``，消除重复 COM 枚举与 TOCTOU；
    - 任一项观测值为 ``None``（如非 Windows、MF 不可用或设备缺符号链接）时跳过该项比对并如实返回 ``None``。
    """
    if observed is None:
        actual_name, actual_id = device_identity(index)
    else:
        raw_name, raw_id = observed
        actual_name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None
        actual_id = normalize_camera_device_id(raw_id)

    clean_expected_name = (
        expected_name.strip() if isinstance(expected_name, str) and expected_name.strip() else None
    )
    if (
        clean_expected_name is not None
        and actual_name is not None
        and actual_name != clean_expected_name
    ):
        raise RuntimeError(
            f"摄像头 {index} 已不是所选设备（应为「{clean_expected_name}」，实际为「{actual_name}」），"
            "请刷新设备列表后重新选择"
        )

    clean_expected_id = normalize_camera_device_id(expected_device_id)
    if clean_expected_id is not None and actual_id is not None and actual_id != clean_expected_id:
        raise RuntimeError(
            f"摄像头 {index} 硬件标识已变化（可能发生编号漂移），请刷新设备列表后重新选择"
        )

    return actual_name, actual_id


# --------------------------------------------------------------------------- #
# 枚举
# --------------------------------------------------------------------------- #


def clamp_scan_limit(scan_limit: int) -> int:
    """将扫描上限钳制到 [SCAN_LIMIT_MIN, SCAN_LIMIT_MAX]。需求 1.7。"""
    return max(SCAN_LIMIT_MIN, min(int(scan_limit), SCAN_LIMIT_MAX))


def probe_camera(index: int, timeout_s: float = PROBE_TIMEOUT_S) -> bool:
    """探测单个编号是否可用（回退路径专用）。

    判定可用 = ``isOpened()`` 为真且能 ``read()`` 到非空帧；带超时与资源释放。
    需求 1.2、1.3、1.5、1.6。单测时可被替换。正常枚举不调用本函数：仅当
    Media Foundation / pygrabber 设备清单均不可用时，作逐编号扫描兜底。
    """
    import cv2  # 延迟导入，避免无 cv2 环境下导入本模块失败

    def _work(_token) -> bool:
        cap = None
        try:
            # 用 DSHOW（首帧快、与回退命名 pygrabber 的 DSHOW 顺序一致）。
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                return False
            ok, frame = cap.read()
            return bool(ok and frame is not None and getattr(frame, "size", 0) > 0)
        except Exception:
            # 驱动错误等：视为不可用（需求 1.3）。
            _logger.debug("探测摄像头 %d 失败", index, exc_info=True)
            return False
        finally:
            # 无论成功与否都释放资源（需求 1.6）。
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    _logger.debug("释放探测摄像头 %d 句柄失败", index, exc_info=True)

    handle = _probe_tasks.spawn(f"probe-{index}", _work, owner="catalog")
    if not handle.join(timeout_s):
        # 探测超时：判不可用并继续（需求 1.5）。守护线程会在打开/读取返回后自行释放资源。
        return False
    return bool(handle.result)


def _normalize_device_source(item: str | tuple[str, str | None]) -> tuple[str, str | None]:
    if isinstance(item, tuple):
        raw_name = item[0] if len(item) >= 1 and item[0] is not None else ""
        raw_id = item[1] if len(item) >= 2 else None
        return str(raw_name).strip(), normalize_camera_device_id(raw_id)
    return str(item or "").strip(), None


def enumerate_cameras(
    scan_limit: int = DEFAULT_SCAN_LIMIT,
    probe: Callable[[int], bool] = probe_camera,
    names: Callable[[], Sequence[str | tuple[str, str | None]]] = list_device_sources,
    busy: Callable[[int], bool] | None = None,
) -> list[CameraDevice]:
    """枚举可用摄像头，返回按 index 升序的设备列表。需求 1.1、1.4、1.7、1.8。

    1. **优先**：``names()`` 返回非空设备清单（支持 ``str`` 或 ``(name, device_id)``）时直接据清单
       生成条目，不逐编号探测（MSMF 逐个 open+read 既慢又波动，会误杀 1080P 等慢首帧设备）。条目数受
       ``scan_limit`` 上限钳制。
    2. **回退**：设备清单为空时，从 0 逐编号 ``probe`` 扫描至钳制后上限，用无名
       "摄像头 N" 命名兜底。``busy(index)`` 为真的编号是本程序正占用的设备，不探测，
       直接列为"使用中"（V-6）。
    """
    upper = clamp_scan_limit(scan_limit)
    try:
        raw_sources = list(names())
    except Exception:
        _logger.debug("枚举摄像头设备名称失败，回退逐编号探测", exc_info=True)
        raw_sources = []

    if raw_sources:
        parsed = [_normalize_device_source(item) for item in raw_sources]
        name_counts = Counter(name for name, _dev_id in parsed)
        return [
            CameraDevice(
                make_label(
                    index,
                    name,
                    device_id=dev_id,
                    name_unique=name_counts[name] == 1,
                ),
                index,
                name=name or None,
                name_unique=name_counts[name] == 1,
                device_id=dev_id,
            )
            for index, (name, dev_id) in enumerate(parsed)
            if index <= upper
        ]

    devices: list[CameraDevice] = []
    for index in range(0, upper + 1):
        if busy is not None and busy(index):
            devices.append(CameraDevice(make_label(index, busy=True), index, busy=True))
        elif probe(index):
            devices.append(CameraDevice(make_label(index, None), index))
    return devices


class DeviceCatalog:
    """最近一次枚举的结果与刷新入口；刷新是阻塞调用，由调用方放到后台执行。"""

    def __init__(
        self,
        *,
        scan_limit: int = DEFAULT_SCAN_LIMIT,
        probe: Callable[[int], bool] = probe_camera,
        names: Callable[[], Sequence[str | tuple[str, str | None]]] = list_device_sources,
    ) -> None:
        self._scan_limit = scan_limit
        self._probe = probe
        self._names = names
        self._snapshot = CatalogSnapshot()

    def snapshot(self) -> CatalogSnapshot:
        return self._snapshot

    def refresh(self, busy: Callable[[int], bool] | None = None) -> CatalogSnapshot:
        """重新枚举；失败时返回 ``ok=False`` 且保留上一次的结果。"""
        try:
            devices = enumerate_cameras(self._scan_limit, self._probe, self._names, busy)
        except Exception:
            _logger.warning("刷新摄像头设备目录失败，沿用上次结果", exc_info=True)
            return CatalogSnapshot(self._snapshot.devices, ok=False)
        self._snapshot = CatalogSnapshot(tuple(devices), ok=True)
        return self._snapshot


__all__ = [
    "BUSY_SUFFIX",
    "CameraDevice",
    "CatalogSnapshot",
    "DEFAULT_SCAN_LIMIT",
    "DeviceCatalog",
    "PROBE_TIMEOUT_S",
    "SCAN_LIMIT_MAX",
    "SCAN_LIMIT_MIN",
    "backend_candidates",
    "clamp_scan_limit",
    "device_identity",
    "device_name",
    "enumerate_cameras",
    "list_device_names",
    "list_device_sources",
    "make_label",
    "media_foundation_devices",
    "media_foundation_names",
    "probe_camera",
    "verify_camera_identity",
]
