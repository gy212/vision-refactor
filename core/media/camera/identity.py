# -*- coding: utf-8 -*-
"""摄像头硬件身份短标签与持久化选择回绑：按「硬件 device_id → 唯一设备名 → 旧版整数索引」优先级解析并生成漂移/歧义提示。"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from core.foundation import CameraEndpointPref, CameraSelectionPref, normalize_camera_device_id

if TYPE_CHECKING:
    from core.media.camera.devices import CameraDevice

DEVICE_TAG_LENGTH = 6


def device_tag(device_id: str | None) -> str | None:
    """将规范化硬件标识映射为确定性 6 位十六进制短标签，供同名双摄在下拉框肉眼区分。"""
    normalized = normalize_camera_device_id(device_id)
    if normalized is None:
        return None
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:DEVICE_TAG_LENGTH].upper()


@dataclass(frozen=True)
class ResolvedSlot:
    """单个机位（正面/侧面）在当前设备目录中的回绑结果。"""

    device: "CameraDevice | None" = None
    matched_by: str = "none"  # "device_id" | "unique_name" | "index" | "none"
    index_changed: bool = False
    ambiguous: bool = False


@dataclass(frozen=True)
class ResolvedCameraSelection:
    """主/侧双路回绑结果及可选状态栏提示（编号漂移/互换或同名歧义时非空）。"""

    primary: ResolvedSlot = ResolvedSlot()
    secondary: ResolvedSlot = ResolvedSlot()
    notice: str | None = None


def _clean_name(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _match_device_id(
    endpoint: CameraEndpointPref,
    entries: Sequence["CameraDevice"],
    id_counts: Counter[str],
    claimed: set[int],
) -> ResolvedSlot:
    if endpoint.empty or endpoint.device_id is None:
        return ResolvedSlot()
    count = id_counts.get(endpoint.device_id, 0)
    if count == 1:
        device = next(e for e in entries if e.device_id == endpoint.device_id)
        if device.index not in claimed:
            shifted = endpoint.index is not None and device.index != endpoint.index
            return ResolvedSlot(device=device, matched_by="device_id", index_changed=shifted)
        return ResolvedSlot(ambiguous=True)
    if count > 1:
        return ResolvedSlot(ambiguous=True)
    return ResolvedSlot()


def _match_unique_name(
    endpoint: CameraEndpointPref,
    current: ResolvedSlot,
    entries: Sequence["CameraDevice"],
    name_counts: Counter[str],
    claimed: set[int],
    *,
    same_saved_name: bool,
) -> ResolvedSlot:
    if current.device is not None or endpoint.empty or endpoint.name is None:
        return current
    if same_saved_name:
        return ResolvedSlot(ambiguous=current.ambiguous or endpoint.device_id is None)
    count = name_counts.get(endpoint.name, 0)
    if count == 1:
        device = next(e for e in entries if _clean_name(e.name) == endpoint.name)
        if device.index not in claimed:
            shifted = endpoint.index is not None and device.index != endpoint.index
            return ResolvedSlot(device=device, matched_by="unique_name", index_changed=shifted)
        return ResolvedSlot(ambiguous=True)
    if count > 1 and endpoint.device_id is None:
        return ResolvedSlot(ambiguous=True)
    return current


def _match_index_fallback(
    endpoint: CameraEndpointPref,
    current: ResolvedSlot,
    by_index: dict[int, "CameraDevice"],
    claimed: set[int],
    *,
    same_saved_name: bool,
) -> ResolvedSlot:
    if current.device is not None or endpoint.empty:
        return current
    if endpoint.index is None:
        return ResolvedSlot(ambiguous=current.ambiguous or endpoint.device_id is not None)
    cand = by_index.get(endpoint.index)
    if cand is None or cand.index in claimed:
        return ResolvedSlot(ambiguous=current.ambiguous or endpoint.device_id is not None)
    # 若保存了硬件 ID 且该索引上现为另一台不同硬件 ID 的设备，拒绝静默错绑。
    if (
        endpoint.device_id is not None
        and cand.device_id is not None
        and cand.device_id != endpoint.device_id
    ):
        return ResolvedSlot(ambiguous=True)
    degraded_without_id = endpoint.device_id is not None and cand.device_id is None
    ambiguous = current.ambiguous or not cand.name_unique or degraded_without_id or same_saved_name
    return ResolvedSlot(device=cand, matched_by="index", ambiguous=ambiguous)


def _build_notice(
    preferred: CameraSelectionPref,
    primary: ResolvedSlot,
    secondary: ResolvedSlot,
    entries: Sequence["CameraDevice"],
) -> str | None:
    unmatched_id = (preferred.primary.device_id is not None and primary.device is None) or (
        preferred.secondary.device_id is not None and secondary.device is None
    )
    if unmatched_id:
        return "原绑定摄像头未找到或硬件标识已变化，请在预览中核对正面/侧面机位。"

    swapped = (
        primary.device is not None
        and secondary.device is not None
        and preferred.primary.index is not None
        and preferred.secondary.index is not None
        and primary.device.index == preferred.secondary.index
        and secondary.device.index == preferred.primary.index
        and (primary.matched_by in ("device_id", "unique_name"))
        and (secondary.matched_by in ("device_id", "unique_name"))
    )
    if swapped:
        basis = (
            "硬件标识" if "device_id" in (primary.matched_by, secondary.matched_by) else "设备名"
        )
        return f"检测到摄像头编号已互换，已按{basis}自动恢复原正/侧机位。"

    if primary.index_changed or secondary.index_changed:
        basis = (
            "硬件标识" if "device_id" in (primary.matched_by, secondary.matched_by) else "设备名"
        )
        return f"检测到摄像头编号变化，已按{basis}自动恢复原机位。"

    if primary.ambiguous or secondary.ambiguous:
        has_hardware_ids = any(e.device_id is not None for e in entries)
        if has_hardware_ids:
            return "存在同名摄像头且尚未保存硬件标识，已按编号回退，请核对正/侧画面并重新选择保存。"
        return "存在同名摄像头且缺少硬件标识，已按编号回退，请在预览中确认正面/侧面机位。"

    return None


def resolve_camera_selection(
    entries: Sequence["CameraDevice"], preferred: CameraSelectionPref
) -> ResolvedCameraSelection:
    """按全局三层优先级（1.硬件 device_id → 2.唯一设备名 → 3.旧版整数索引）将偏好回绑到当前设备列表。"""
    if not entries or (preferred.primary.empty and preferred.secondary.empty):
        return ResolvedCameraSelection()

    id_counts = Counter(e.device_id for e in entries if e.device_id is not None)
    name_counts = Counter(n for e in entries if (n := _clean_name(e.name)) is not None)
    by_index = {e.index: e for e in entries}
    pri_name = _clean_name(preferred.primary.name)
    sec_name = _clean_name(preferred.secondary.name)
    same_saved_name = pri_name is not None and pri_name == sec_name

    # 第一层：全局先完成两路的精确硬件 device_id 匹配，绝不允许弱匹配抢占另一路的硬件绑定。
    claimed: set[int] = set()
    primary = _match_device_id(preferred.primary, entries, id_counts, claimed)
    if primary.device is not None:
        claimed.add(primary.device.index)
    secondary = _match_device_id(preferred.secondary, entries, id_counts, claimed)
    if secondary.device is not None:
        claimed.add(secondary.device.index)

    # 第二层：仅对未命中硬件 ID 的机位尝试唯一设备名（同名双摄跳过，防止仅剩一台时跨机位误绑）。
    primary = _match_unique_name(
        preferred.primary, primary, entries, name_counts, claimed, same_saved_name=same_saved_name
    )
    if primary.device is not None:
        claimed.add(primary.device.index)
    secondary = _match_unique_name(
        preferred.secondary,
        secondary,
        entries,
        name_counts,
        claimed,
        same_saved_name=same_saved_name,
    )
    if secondary.device is not None:
        claimed.add(secondary.device.index)

    # 第三层：旧版整数索引或无硬件 ID 降级回退（排除已被强匹配占用的索引）。
    primary = _match_index_fallback(
        preferred.primary, primary, by_index, claimed, same_saved_name=same_saved_name
    )
    if primary.device is not None:
        claimed.add(primary.device.index)
    secondary = _match_index_fallback(
        preferred.secondary, secondary, by_index, claimed, same_saved_name=same_saved_name
    )

    notice = _build_notice(preferred, primary, secondary, entries)
    return ResolvedCameraSelection(primary=primary, secondary=secondary, notice=notice)


def endpoint_from_device(device: "CameraDevice | None") -> CameraEndpointPref:
    """将当前枚举条目转换为可持久化的摄像头端点偏好。"""
    if device is None:
        return CameraEndpointPref()
    return CameraEndpointPref(index=device.index, device_id=device.device_id, name=device.name)


def enrich_endpoint_pref(
    existing: CameraEndpointPref, current_device: "CameraDevice | None"
) -> CameraEndpointPref:
    """补全空端点、升级旧版索引端点，或同步同硬件 ID 设备漂移后的最新索引，同时不覆盖未插入设备。"""
    if existing.empty:
        return endpoint_from_device(current_device)
    if current_device is not None:
        if existing.device_id is not None and current_device.device_id == existing.device_id:
            return endpoint_from_device(current_device)
        if existing.device_id is None and current_device.index == existing.index:
            return endpoint_from_device(current_device)
    return existing


def pick_restored_labels(
    entries: Sequence["CameraDevice"],
    preferred: CameraSelectionPref,
    resolved: ResolvedCameraSelection,
    *,
    current_primary: str,
    current_secondary: str,
    no_second_label: str,
) -> tuple[str, str]:
    """根据回绑结果与当前下拉文本确定最终主/侧展示文本，避免两路重复占用同一设备。"""
    labels = [entry.label for entry in entries]
    labels_2 = [no_second_label, *labels]
    if resolved.secondary.device is not None and resolved.secondary.device.label in labels_2:
        sec_label = resolved.secondary.device.label
    elif not preferred.secondary.empty:
        sec_label = no_second_label
    else:
        sec_label = current_secondary if current_secondary in labels_2 else no_second_label

    if resolved.primary.device is not None and resolved.primary.device.label in labels:
        pri_label = resolved.primary.device.label
    elif current_primary in labels and current_primary != sec_label:
        pri_label = current_primary
    else:
        pri_label = next((lbl for lbl in labels if lbl != sec_label), labels[0])

    if sec_label == pri_label:
        sec_label = no_second_label
    return pri_label, sec_label


__all__ = [
    "DEVICE_TAG_LENGTH",
    "ResolvedCameraSelection",
    "ResolvedSlot",
    "device_tag",
    "endpoint_from_device",
    "enrich_endpoint_pref",
    "pick_restored_labels",
    "resolve_camera_selection",
]
