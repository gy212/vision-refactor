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


def _has_saved_identity(endpoint: CameraEndpointPref) -> bool:
    return endpoint.device_id is not None or _clean_name(endpoint.name) is not None


def _recovery_basis(slots: Sequence[ResolvedSlot]) -> str:
    methods = {slot.matched_by for slot in slots}
    if methods == {"device_id"}:
        return "硬件标识"
    if methods == {"unique_name"}:
        return "设备名"
    return "硬件标识与设备名"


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
    has_identity = _has_saved_identity(endpoint)
    if endpoint.index is None:
        return ResolvedSlot(ambiguous=current.ambiguous or has_identity)
    cand = by_index.get(endpoint.index)
    if cand is None or cand.index in claimed:
        return ResolvedSlot(ambiguous=current.ambiguous or has_identity)
    # 若保存了硬件 ID 且该索引上现为另一台不同硬件 ID 的设备，拒绝静默错绑。
    if (
        endpoint.device_id is not None
        and cand.device_id is not None
        and cand.device_id != endpoint.device_id
    ):
        return ResolvedSlot(ambiguous=True)
    # 若保存了设备名且该索引上现为另一型号设备，同样拒绝静默错绑。
    saved_name = _clean_name(endpoint.name)
    cand_name = _clean_name(cand.name)
    if saved_name is not None and cand_name is not None and cand_name != saved_name:
        return ResolvedSlot(ambiguous=True)
    degraded_without_id = endpoint.device_id is not None and cand.device_id is None
    ambiguous = current.ambiguous or not cand.name_unique or degraded_without_id or same_saved_name
    return ResolvedSlot(device=cand, matched_by="index", ambiguous=ambiguous)


def _build_notice(
    preferred: CameraSelectionPref,
    primary: ResolvedSlot,
    secondary: ResolvedSlot,
    *,
    same_saved_name: bool,
) -> str | None:
    unmatched_saved = (_has_saved_identity(preferred.primary) and primary.device is None) or (
        _has_saved_identity(preferred.secondary) and secondary.device is None
    )
    if unmatched_saved:
        return "原绑定摄像头未找到或硬件标识已变化，请在预览中核对正面/侧面机位。"

    ambiguous_pairs = [
        (ep, slot)
        for ep, slot in ((preferred.primary, primary), (preferred.secondary, secondary))
        if slot.ambiguous
    ]
    if ambiguous_pairs:
        missing_current_id = any(
            slot.device is None or slot.device.device_id is None for _ep, slot in ambiguous_pairs
        )
        unsaved_id = any(ep.device_id is None for ep, _slot in ambiguous_pairs)
        has_same_name = same_saved_name or any(
            slot.device is not None and not slot.device.name_unique for _ep, slot in ambiguous_pairs
        )
        if missing_current_id:
            prefix = "存在同名摄像头且缺少硬件标识" if has_same_name else "当前摄像头缺少硬件标识"
            return f"{prefix}，已按编号回退，请在预览中确认正面/侧面机位。"
        if unsaved_id:
            return "存在同名摄像头且尚未保存硬件标识，已按编号回退，请核对正/侧画面并重新选择保存。"
        return "摄像头匹配存在歧义，已按编号回退，请在预览中核对正面/侧面机位。"

    swapped = (
        primary.device is not None
        and secondary.device is not None
        and preferred.primary.index is not None
        and preferred.secondary.index is not None
        and preferred.primary.index != preferred.secondary.index
        and primary.device.index == preferred.secondary.index
        and secondary.device.index == preferred.primary.index
        and (primary.matched_by in ("device_id", "unique_name"))
        and (secondary.matched_by in ("device_id", "unique_name"))
    )
    if swapped:
        basis = _recovery_basis((primary, secondary))
        return f"检测到摄像头编号已互换，已按{basis}自动恢复原正/侧机位。"

    changed_slots = [slot for slot in (primary, secondary) if slot.index_changed]
    if changed_slots:
        basis = _recovery_basis(changed_slots)
        return f"检测到摄像头编号变化，已按{basis}自动恢复原机位。"

    return None


def _same_saved_name(preferred: CameraSelectionPref) -> bool:
    pri_name = _clean_name(preferred.primary.name)
    sec_name = _clean_name(preferred.secondary.name)
    return pri_name is not None and pri_name == sec_name


def resolve_camera_selection(
    entries: Sequence["CameraDevice"], preferred: CameraSelectionPref
) -> ResolvedCameraSelection:
    """按全局三层优先级（1.硬件 device_id → 2.唯一设备名 → 3.旧版整数索引）将偏好回绑到当前设备列表。"""
    if not entries or (preferred.primary.empty and preferred.secondary.empty):
        return ResolvedCameraSelection()

    id_counts = Counter(e.device_id for e in entries if e.device_id is not None)
    name_counts = Counter(n for e in entries if (n := _clean_name(e.name)) is not None)
    by_index = {e.index: e for e in entries}
    same_saved_name = _same_saved_name(preferred)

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

    notice = _build_notice(preferred, primary, secondary, same_saved_name=same_saved_name)
    return ResolvedCameraSelection(primary=primary, secondary=secondary, notice=notice)


def endpoint_from_device(device: "CameraDevice | None") -> CameraEndpointPref:
    """将当前枚举条目转换为可持久化的摄像头端点偏好。"""
    if device is None:
        return CameraEndpointPref()
    return CameraEndpointPref(index=device.index, device_id=device.device_id, name=device.name)


def enrich_endpoint_pref(
    existing: CameraEndpointPref,
    current_device: "CameraDevice | None",
    *,
    allow_unique_name: bool = True,
) -> CameraEndpointPref:
    """补全空端点、升级旧版索引/设备名端点，或同步同硬件 ID 设备漂移后的最新索引，同时不覆盖未插入或异型号设备。"""
    if existing.empty:
        return endpoint_from_device(current_device)
    if current_device is None:
        return existing
    if existing.device_id is not None:
        if current_device.device_id == existing.device_id:
            return endpoint_from_device(current_device)
        return existing
    saved_name = _clean_name(existing.name)
    if saved_name is not None:
        if _clean_name(current_device.name) != saved_name:
            return existing
        if not allow_unique_name and current_device.name_unique:
            return existing
        if current_device.name_unique or current_device.index == existing.index:
            return endpoint_from_device(current_device)
        return existing
    if current_device.index == existing.index:
        return endpoint_from_device(current_device)
    return existing


def same_physical_endpoint(a: CameraEndpointPref, b: CameraEndpointPref) -> bool:
    """判断两个摄像头端点是否指向同一物理设备（双方均有非空硬件标识时比对 device_id，否则比对编号）。"""
    if a.empty or b.empty:
        return False
    if a.device_id is not None and b.device_id is not None:
        return a.device_id == b.device_id
    a_name = _clean_name(a.name)
    b_name = _clean_name(b.name)
    if a_name is not None and b_name is not None and a_name != b_name:
        return False
    return a.index is not None and a.index == b.index


def _same_unique_device(
    chosen: "CameraDevice | None", endpoint: CameraEndpointPref, *, same_saved_name: bool
) -> bool:
    if same_saved_name or chosen is None or endpoint.empty or not chosen.name_unique:
        return False
    if chosen.device_id is not None and endpoint.device_id is not None:
        return chosen.device_id == endpoint.device_id
    chosen_name = _clean_name(chosen.name)
    return chosen_name is not None and chosen_name == _clean_name(endpoint.name)


def _name_compatible_endpoint(endpoint: CameraEndpointPref, device: "CameraDevice") -> bool:
    saved_name = _clean_name(endpoint.name)
    return saved_name is None or saved_name == _clean_name(device.name)


def _belongs_to_saved_slot(
    device: "CameraDevice | None", endpoint: CameraEndpointPref, *, same_saved_name: bool
) -> bool:
    if device is None or endpoint.empty:
        return False
    if device.device_id is not None and endpoint.device_id is not None:
        return device.device_id == endpoint.device_id
    return _same_unique_device(device, endpoint, same_saved_name=same_saved_name)


def _safe_upgrade_candidate(
    active_other: "CameraDevice | None",
    self_pref: CameraEndpointPref,
    *,
    same_saved_name: bool,
) -> "CameraDevice | None":
    if active_other is None or _belongs_to_saved_slot(
        active_other, self_pref, same_saved_name=same_saved_name
    ):
        return None
    return active_other


def _reconcile_other_endpoint(
    *,
    self_pref: CameraEndpointPref,
    other_pref: CameraEndpointPref,
    chosen: "CameraDevice",
    active_other: "CameraDevice | None",
    same_saved_name: bool,
) -> tuple[CameraEndpointPref, bool]:
    """协调对端偏好：优先判定在线对端互斥，再区分弱旧对端可升级/本槽位硬件漂移与真实冲突。"""
    chosen_ep = endpoint_from_device(chosen)
    upgrade_other = _safe_upgrade_candidate(
        active_other, self_pref, same_saved_name=same_saved_name
    )
    other = enrich_endpoint_pref(other_pref, upgrade_other, allow_unique_name=not same_saved_name)
    active_other_ep = endpoint_from_device(active_other)
    if not active_other_ep.empty and same_physical_endpoint(active_other_ep, chosen_ep):
        return other, True
    collides_saved = same_physical_endpoint(other, chosen_ep) or _same_unique_device(
        chosen, other, same_saved_name=same_saved_name
    )
    if not collides_saved:
        return other, False
    if other.device_id is None:
        if (
            upgrade_other is not None
            and not (same_saved_name and upgrade_other.name_unique)
            and _name_compatible_endpoint(other, upgrade_other)
        ):
            return endpoint_from_device(upgrade_other), False
        if self_pref.device_id is not None and chosen_ep.device_id == self_pref.device_id:
            return other, False
    return other, True


def apply_primary_selection(
    preferred: CameraSelectionPref,
    chosen: "CameraDevice",
    current_secondary: "CameraDevice | None",
) -> tuple[CameraSelectionPref, bool]:
    """计算改选正面摄像头后的偏好并维持主/侧物理设备互斥（冲突时清空侧面持久化绑定）。"""
    primary = endpoint_from_device(chosen)
    secondary, conflicted = _reconcile_other_endpoint(
        self_pref=preferred.primary,
        other_pref=preferred.secondary,
        chosen=chosen,
        active_other=current_secondary,
        same_saved_name=_same_saved_name(preferred),
    )
    if conflicted:
        return CameraSelectionPref(primary=primary, secondary=CameraEndpointPref()), True
    return CameraSelectionPref(primary=primary, secondary=secondary), False


def apply_secondary_selection(
    preferred: CameraSelectionPref,
    chosen: "CameraDevice | None",
    current_primary: "CameraDevice | None",
) -> tuple[CameraSelectionPref, bool]:
    """计算改选侧面摄像头后的偏好；与正面指向同一物理设备时拒绝覆盖有效持久化配置。"""
    same_saved = _same_saved_name(preferred)
    if chosen is None:
        upgrade_primary = _safe_upgrade_candidate(
            current_primary, preferred.secondary, same_saved_name=same_saved
        )
        primary = enrich_endpoint_pref(
            preferred.primary, upgrade_primary, allow_unique_name=not same_saved
        )
        return CameraSelectionPref(primary=primary, secondary=CameraEndpointPref()), False
    primary, conflicted = _reconcile_other_endpoint(
        self_pref=preferred.secondary,
        other_pref=preferred.primary,
        chosen=chosen,
        active_other=current_primary,
        same_saved_name=same_saved,
    )
    if conflicted:
        return preferred, True
    return CameraSelectionPref(primary=primary, secondary=endpoint_from_device(chosen)), False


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
    "apply_primary_selection",
    "apply_secondary_selection",
    "device_tag",
    "endpoint_from_device",
    "enrich_endpoint_pref",
    "pick_restored_labels",
    "resolve_camera_selection",
    "same_physical_endpoint",
]
