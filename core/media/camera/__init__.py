# -*- coding: utf-8 -*-
"""摄像头子系统（L1）的公共 API：设备目录、采集规格、池、采集子进程、会话 reader 与 ``CameraService`` 门面。"""

from core.media.camera.capture_process import ProcessCamera
from core.media.camera.devices import (
    CameraDevice,
    CatalogSnapshot,
    DeviceCatalog,
    device_identity,
    enumerate_cameras,
    list_device_names,
    list_device_sources,
    make_label,
    media_foundation_devices,
    probe_camera,
    verify_camera_identity,
)
from core.media.camera.identity import (
    DEVICE_TAG_LENGTH,
    ResolvedCameraSelection,
    ResolvedSlot,
    apply_primary_selection,
    apply_secondary_selection,
    device_tag,
    endpoint_from_device,
    enrich_endpoint_pref,
    pick_restored_labels,
    resolve_camera_selection,
    same_physical_endpoint,
)
from core.media.camera.lease import CameraLease
from core.media.camera.pool import CameraPool
from core.media.camera.reader import CameraReadError, CaptureReader, FrameQueue, LatestSlot
from core.media.camera.service import (
    CameraService,
    CameraStream,
    RoleSpecs,
)
from core.media.camera.spec import (
    PRIMARY,
    ROLES,
    SECONDARY,
    CameraWarmupError,
    CameraWarmupStopped,
    CameraWarmupTimeout,
    CaptureSpec,
)

__all__ = [
    "CameraDevice",
    "CameraLease",
    "CameraPool",
    "CameraReadError",
    "CameraService",
    "CameraStream",
    "CameraWarmupError",
    "CameraWarmupStopped",
    "CameraWarmupTimeout",
    "CaptureReader",
    "CaptureSpec",
    "CatalogSnapshot",
    "DEVICE_TAG_LENGTH",
    "DeviceCatalog",
    "FrameQueue",
    "PRIMARY",
    "LatestSlot",
    "ProcessCamera",
    "ROLES",
    "ResolvedCameraSelection",
    "ResolvedSlot",
    "RoleSpecs",
    "SECONDARY",
    "apply_primary_selection",
    "apply_secondary_selection",
    "device_identity",
    "device_tag",
    "endpoint_from_device",
    "enrich_endpoint_pref",
    "enumerate_cameras",
    "list_device_names",
    "list_device_sources",
    "make_label",
    "media_foundation_devices",
    "pick_restored_labels",
    "probe_camera",
    "resolve_camera_selection",
    "same_physical_endpoint",
    "verify_camera_identity",
]
