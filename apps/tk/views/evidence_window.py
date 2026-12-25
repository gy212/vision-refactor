# -*- coding: utf-8 -*-
"""个人练习历史检查项的证据帧弹窗：复用公共报告模型选图、顺序抽帧并高亮测量关节。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from tkinter import Toplevel, ttk
from typing import Any

from core.media import SegmentLayout
from core.reporting import (
    EvidenceSelection,
    NormalizedCheck,
    NormalizedReportModel,
    annotate_evidence_frame,
    build_report_model,
    clean_text,
    evidence_caption,
    iter_planned_evidence_frames,
    parse_nonneg_int,
    plan_video_frame_reads,
    select_evidence,
)


def resolve_model_and_check(
    record: Mapping[str, Any],
    check: Mapping[str, Any] | NormalizedCheck,
    *,
    model: NormalizedReportModel | None = None,
) -> tuple[NormalizedCheck, dict[str, dict]]:
    """通过公共报告模型归一检查项与证据目录（兼容缺少 id/checks 的旧测试载荷与已构模型）。"""
    if isinstance(check, NormalizedCheck):
        built = model if model is not None else build_report_model(dict(record))
        return check, built.evidence_catalog
    check_id, raw_result = check.get("id"), record.get("result")
    result = dict(raw_result) if isinstance(raw_result, Mapping) else {}
    if isinstance(result.get("checks"), list) and clean_text(check_id):
        built = model if model is not None else build_report_model(dict(record))
        found = next((c for c in built.all_checks if c.id == check_id), None)
        if found is not None:
            return found, built.evidence_catalog
    fallback_id = clean_text(check_id, "__selected__")
    synthetic = {
        **dict(record),
        "result": {**result, "checks": [{**dict(check), "id": fallback_id}]},
    }
    built = build_report_model(synthetic)
    return built.all_checks[0], built.evidence_catalog


def _resolve_history_video(directory: Path, record: Mapping[str, Any], view: str) -> Path | None:
    videos = record.get("videos")
    name = videos.get(view) if isinstance(videos, dict) else None
    if not isinstance(name, str) or not name:
        return None
    return SegmentLayout.resolve_contained(directory, name)


def _prefetch_history_frames(
    selections: list[EvidenceSelection],
    catalog: dict[str, dict],
    record: Mapping[str, Any],
    directory: Path,
) -> tuple[dict[tuple[Path, int], Any], dict[str, Path | None]]:
    """按视频路径聚合所需帧号后升序单趟顺序抽帧，避免随机寻帧偏移与重复打开视频。"""
    resolved_paths: dict[str, Path | None] = {}
    requests: list[tuple[Path, int]] = []
    for sel in selections:
        ev = catalog.get(sel.ref)
        frame_idx = None if ev is None else parse_nonneg_int(ev.get("frame", 0))
        if ev is None or frame_idx is None:
            continue
        view = str(ev.get("view", sel.view))
        if view not in resolved_paths:
            resolved_paths[view] = _resolve_history_video(directory, record, view)
        if resolved_paths[view] is not None:
            requests.append((resolved_paths[view], frame_idx))
    plan = plan_video_frame_reads(requests)
    raw_frames = {(p, pos): bgr for p, pos, bgr in iter_planned_evidence_frames(plan)}
    return raw_frames, resolved_paths


def _grid_slots(selections: list[EvidenceSelection]) -> list[tuple[int, int, EvidenceSelection]]:
    """按 ``(repetition, phase_label)`` 成对排布（左列正面、右列侧面），保持公共选图顺序。"""
    groups: dict[tuple[int | None, str], list[EvidenceSelection]] = {}
    for sel in selections:
        groups.setdefault((sel.repetition, sel.phase_label), []).append(sel)
    slots: list[tuple[int, int, EvidenceSelection]] = []
    row = 0
    for group in groups.values():
        fronts = [s for s in group if s.view == "front"]
        sides = [s for s in group if s.view != "front"]
        rows_needed = max(len(fronts), len(sides))
        for offset in range(rows_needed):
            if offset < len(fronts):
                slots.append((row + offset, 0, fronts[offset]))
            if offset < len(sides):
                slots.append((row + offset, 1, sides[offset]))
        row += rows_needed
    return slots


def available_evidence_selections(
    record: Mapping[str, Any],
    check: Mapping[str, Any] | NormalizedCheck,
    *,
    model: NormalizedReportModel | None = None,
) -> tuple[NormalizedCheck, dict[str, dict], list[EvidenceSelection]]:
    """复用公共报告模型选图及目录成员判定，返回可用证据引用列表（不触发视频解码）。"""
    norm_check, catalog = resolve_model_and_check(record, check, model=model)
    selections = [sel for sel in select_evidence(norm_check, catalog) if sel.ref in catalog]
    return norm_check, catalog, selections


def has_available_evidence(
    record: Mapping[str, Any],
    check: Mapping[str, Any] | NormalizedCheck,
    *,
    model: NormalizedReportModel | None = None,
) -> bool:
    """判断检查项是否存在可供证据窗展示的有效证据引用（不触发视频解码）。"""
    _, _, selections = available_evidence_selections(record, check, model=model)
    return bool(selections)


class EvidenceWindow:
    """检查项的证据帧：复用公共报告模型选图、顺序抽帧并高亮测量关节。"""

    def __init__(
        self,
        root: Any,
        record: Mapping[str, Any],
        check: Mapping[str, Any] | NormalizedCheck,
        directory: Path,
        *,
        model: NormalizedReportModel | None = None,
    ) -> None:
        norm_check, catalog, selections = available_evidence_selections(record, check, model=model)
        window = self.window = Toplevel(root)
        window.title("证据帧 · " + (norm_check.name or "未命名检查项"))
        window._photos = []
        if not selections:
            msg = "该项没有足够有效证据帧，不能据此判断动作对错。"
            ttk.Label(window, text=msg, padding=20).pack()
            return
        raw_frames, resolved_paths = _prefetch_history_frames(
            selections, catalog, record, directory
        )
        for row, col, selected in _grid_slots(selections):
            ev = catalog[selected.ref]
            view = str(ev.get("view", selected.view))
            fi = parse_nonneg_int(ev.get("frame", 0))
            vp = resolved_paths.get(view)
            raw_bgr = raw_frames.get((vp, fi)) if vp is not None and fi is not None else None
            self._frame_panel(window, selected, ev, raw_bgr, row, col)

    @staticmethod
    def _frame_panel(
        window: Toplevel,
        selected: EvidenceSelection,
        ev: dict,
        raw_bgr: Any,
        row: int,
        col: int,
    ) -> None:
        import cv2
        from PIL import Image, ImageTk

        caption = evidence_caption(selected, ev)
        panel = ttk.Frame(window, padding=5)
        panel.grid(row=row, column=col)
        ttk.Label(panel, text=caption).pack()
        if raw_bgr is None:
            ttk.Label(panel, text="原视频已不可用").pack()
            return
        highlights = set(selected.highlight_joints) if selected.highlight_joints else None
        annotated = annotate_evidence_frame(
            raw_bgr,
            landmarks=ev.get("landmarks"),
            valid_mask=ev.get("validMask"),
            highlight_joints=highlights,
        )
        image = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        image.thumbnail((340, 260))
        photo = ImageTk.PhotoImage(image, master=window)
        window._photos.append(photo)
        ttk.Label(panel, image=photo).pack()
