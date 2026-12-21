# -*- coding: utf-8 -*-
"""个人练习历史窗口：按学号列出未到期记录、逐项检查与依据、教师复核、证据帧查看与补充分析。

记录读写经 ``PracticeAnalysis``（历史存储与分析任务）；窗口独立持有当前浏览选中的 ``selected_record``。
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from tkinter import StringVar, Text, Toplevel, messagebox, ttk
from typing import Any

from core.evaluation import STATE_LABELS
from core.media import SegmentLayout
from core.reporting import (
    REVIEW_LABELS,
    EvidenceSelection,
    NormalizedCheck,
    NormalizedReportModel,
    annotate_evidence_frame,
    build_and_format_report,
    build_practice_header,
    build_report_model,
    clean_text,
    evidence_caption,
    format_check_detail_text,
    format_report,
    iter_planned_evidence_frames,
    parse_nonneg_int,
    plan_video_frame_reads,
    select_evidence,
)

from apps.tk.controllers.practice_analysis import same_record_id
from apps.tk.views.widgets import focus_window, window_exists

_RETENTION_NOTE = (
    "已存副本与结果从首次导入/分析起保留14天；重分析不延长。外部原视频不由此模块删除。"
)


def check_state_text(check: Mapping[str, Any] | NormalizedCheck) -> str:
    if isinstance(check, NormalizedCheck):
        default_label = STATE_LABELS.get(check.status, STATE_LABELS["unable"])
        return REVIEW_LABELS.get(check.review, default_label)
    default_label = STATE_LABELS.get(check.get("status"), STATE_LABELS["unable"])
    return REVIEW_LABELS.get(check.get("review"), default_label)


def check_detail_text(
    record: Mapping[str, Any],
    check: Mapping[str, Any] | NormalizedCheck,
    *,
    model: NormalizedReportModel | None = None,
) -> str:
    """检查项的标准、出处、依据、分层测量数据与本地时间复核记录（复用公共报告模型）。"""
    if isinstance(check, NormalizedCheck):
        norm_check = check
        measurement_block = (
            check.measurements_summary
            if model is not None
            else format_check_detail_text(check, include_detail=True)
        )
    else:
        norm_check, _ = _resolve_model_and_check(record, check, model=model)
        measurement_block = norm_check.measurements_summary
    name = norm_check.name or "未命名检查项"
    standard = norm_check.standard or "未记录"
    source = norm_check.source or "未记录"
    reason = norm_check.reason or "暂无法判断"
    lines = [
        name,
        f"标准：{standard}",
        f"出处：{source}",
        f"依据：{reason}",
    ]
    if measurement_block:
        lines.append(measurement_block)
    if "倍上身长" in "\n".join(lines):
        lines.append("注：报告中“1 倍上身长”指肩到胯的躯干长度。")
    return "\n".join(lines)


class HistoryWindow:
    """``controls`` 提供 ``analysis``、``identity()``、``review_record``、``export``、``reanalyze``。"""

    def __init__(self, root: Any, controls: Any) -> None:
        self.controls = controls
        self.analysis = controls.analysis
        self.selected_record: dict | None = None
        self._selected_model: NormalizedReportModel | None = None
        self._rendered_check_id: str | None = None
        window = self.window = Toplevel(root)
        window.title("个人练习历史与教师复核")
        window.geometry("1040x760")
        window.minsize(760, 520)
        self.history_title = ttk.Label(window)
        self.history_title.pack(anchor="w", padx=12, pady=8)
        self.history_tree = ttk.Treeview(
            window, columns=("time", "action", "status"), show="headings", height=5
        )
        for col, label in (
            ("time", "记录时间"),
            ("action", "动作"),
            ("status", "结果"),
        ):
            self.history_tree.heading(col, text=label)
            self.history_tree.column(col, width=220)
        self.history_tree.pack(fill="x", padx=12)
        self.history_tree.bind("<<TreeviewSelect>>", self.select_record)
        buttons = ttk.Frame(window)
        buttons.pack(fill="x", padx=12, pady=8)
        ttk.Button(buttons, text="刷新", command=self.refresh).pack(side="left")
        ttk.Button(buttons, text="补充分析所选记录", command=self.reanalyze_selected).pack(
            side="left", padx=8
        )
        ttk.Button(buttons, text="导出当前记录", command=self.export_selected).pack(side="left")
        ttk.Button(buttons, text="查看证据帧", command=self.show_evidence).pack(side="left", padx=5)
        ttk.Label(window, text=_RETENTION_NOTE, wraplength=990).pack(anchor="w", padx=12)
        self._build_checks(window)
        self._build_review(window)
        self.detail = Text(window, height=9, wrap="word", state="disabled")
        self.detail.pack(fill="both", padx=12, pady=(0, 12))
        self.refresh()

    def _build_checks(self, window: Toplevel) -> None:
        check_frame = ttk.Frame(window)
        check_frame.pack(fill="both", expand=True, padx=12, pady=8)
        self.check_tree = ttk.Treeview(
            check_frame,
            columns=("phase", "part", "name", "state"),
            show="headings",
            height=10,
        )
        for col, label, width in (
            ("phase", "动作 / 阶段", 210),
            ("part", "身体部位", 125),
            ("name", "检查问题", 300),
            ("state", "状态", 150),
        ):
            self.check_tree.heading(col, text=label)
            self.check_tree.column(col, width=width)
        self.check_tree.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(check_frame, orient="vertical", command=self.check_tree.yview)
        scroll.pack(side="right", fill="y")
        self.check_tree.configure(yscrollcommand=scroll.set)
        self.check_tree.bind("<<TreeviewSelect>>", self.select_check)

    def _build_review(self, window: Toplevel) -> None:
        review = ttk.Labelframe(window, text="教师复核（请由任课教师操作）", padding=8)
        review.pack(fill="x", padx=12, pady=6)
        self.teacher = StringVar(window)
        self.review_reason = StringVar(window)
        ttk.Label(review, text="教师姓名").pack(side="left")
        ttk.Entry(review, textvariable=self.teacher, width=12).pack(side="left", padx=5)
        ttk.Label(review, text="原因（选填）").pack(side="left")
        ttk.Entry(review, textvariable=self.review_reason).pack(
            side="left", fill="x", expand=True, padx=5
        )
        ttk.Button(review, text="确认问题", command=lambda: self.review("confirmed")).pack(
            side="left", padx=3
        )
        ttk.Button(review, text="撤销问题", command=lambda: self.review("revoked")).pack(
            side="left"
        )

    def exists(self) -> bool:
        return window_exists(self.window)

    def lift(self) -> None:
        focus_window(self.window)

    def destroy(self) -> None:
        if self.exists():
            self.window.destroy()

    @staticmethod
    def _history_row_values(record: Mapping[str, Any]) -> tuple[str, str, str]:
        header = build_practice_header(record)
        raw_result = record.get("result")
        saved_summary = (
            clean_text(raw_result.get("summary")) if isinstance(raw_result, Mapping) else ""
        )
        return (header.created_at_local, header.action_label, saved_summary)

    def _populate_check_tree(self, model: NormalizedReportModel) -> None:
        for norm_check in model.all_checks:
            self.check_tree.insert(
                "",
                "end",
                iid=norm_check.id,
                values=(
                    f"{norm_check.segment_label} / {norm_check.phase_label}",
                    norm_check.body_part,
                    norm_check.name,
                    check_state_text(norm_check),
                ),
            )

    def _render_record(self, record: dict, *, preserve_check_id: str | None = None) -> None:
        if preserve_check_id is None:
            model, report_text = build_and_format_report(record)
            self.selected_record = record
            self._selected_model = model
            self._rendered_check_id = None
            self.check_tree.delete(*self.check_tree.get_children())
            self._populate_check_tree(model)
            self._detail(report_text)
            return
        model = build_report_model(record)
        matched = next((c for c in model.all_checks if c.id == preserve_check_id), None)
        detail_text = (
            check_detail_text(record, matched, model=model)
            if matched is not None
            else format_report(model, use_attached_summary=True)
        )
        self.selected_record = record
        self._selected_model = model
        self.check_tree.delete(*self.check_tree.get_children())
        self._populate_check_tree(model)
        if matched is not None:
            self._rendered_check_id = preserve_check_id
            self.check_tree.selection_set(preserve_check_id)
        else:
            self._rendered_check_id = None
        self._detail(detail_text)

    def refresh(self) -> None:
        if not self.exists() or self.analysis.busy:
            return
        try:
            student_id = self.controls.identity()["studentId"]
            records = self.analysis.history().list(student_id)
            prev_check_sel = self.check_tree.selection()
            prev_check_id = prev_check_sel[0] if prev_check_sel else None
            prev_record_id = self.selected_record.get("id") if self.selected_record else None
            self.history_title.configure(text=f"学号：{student_id} · {len(records)} 条未到期记录")
            self.history_tree.delete(*self.history_tree.get_children())
            for record in records:
                self.history_tree.insert(
                    "",
                    "end",
                    iid=record["id"],
                    values=self._history_row_values(record),
                )
            current = self.analysis.current
            target_id = prev_record_id
            if target_id is None and current:
                target_id = current["id"]
            matched = (
                next((r for r in records if r["id"] == target_id), None)
                if target_id is not None
                else None
            )
            if matched is not None:
                self._render_record(
                    matched,
                    preserve_check_id=prev_check_id if target_id == prev_record_id else None,
                )
                self.history_tree.selection_set(matched["id"])
            else:
                self.selected_record = None
                self._selected_model = None
                self._rendered_check_id = None
                self.check_tree.delete(*self.check_tree.get_children())
                self._detail("")
        except (OSError, ValueError) as exc:
            if self.exists():
                messagebox.showerror("读取历史失败", str(exc), parent=self.window)

    def select_record(self, _event: object = None) -> None:
        if not self.exists() or self.analysis.busy:
            return
        selection = self.history_tree.selection()
        if not selection or same_record_id(self.selected_record, {"id": selection[0]}):
            return
        try:
            record = self.analysis.history().get(selection[0])
            self._render_record(record)
        except (OSError, ValueError) as exc:
            if self.exists():
                messagebox.showerror("读取记录失败", str(exc), parent=self.window)

    def apply_record(self, record: dict) -> None:
        """用已保存的新修订就地更新历史列表摘要与当前同 ID 选中详情，零额外读盘。"""
        if not self.exists():
            return
        record_id = record.get("id")
        if isinstance(record_id, str) and record_id in self.history_tree.get_children():
            self.history_tree.item(record_id, values=self._history_row_values(record))
        if not same_record_id(self.selected_record, record):
            return
        selection = self.check_tree.selection()
        prev_check_id = selection[0] if selection else None
        self._render_record(record, preserve_check_id=prev_check_id)

    def export_selected(self) -> None:
        if self.selected_record is not None:
            self.controls.export(self.selected_record)

    def _detail(self, text: str) -> None:
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", text)
        self.detail.configure(state="disabled")

    def _selected_check(self) -> NormalizedCheck | None:
        selection = self.check_tree.selection()
        if not selection or self._selected_model is None:
            return None
        return next((c for c in self._selected_model.all_checks if c.id == selection[0]), None)

    def select_check(self, _event: object = None) -> None:
        selection = self.check_tree.selection()
        if not selection or self._selected_model is None or self.selected_record is None:
            self._rendered_check_id = None
            return
        check_id = selection[0]
        if check_id == self._rendered_check_id:
            return
        norm_check = next((c for c in self._selected_model.all_checks if c.id == check_id), None)
        if norm_check is None:
            self._rendered_check_id = None
            return
        self._rendered_check_id = check_id
        self._detail(
            check_detail_text(self.selected_record, norm_check, model=self._selected_model)
        )

    def review(self, decision: str) -> None:
        selected = self.selected_record
        if (
            not self.exists()
            or self.analysis.busy
            or not selected
            or not self.check_tree.selection()
        ):
            return
        try:
            self.controls.review_record(
                selected["id"],
                self.check_tree.selection()[0],
                decision,
                self.teacher.get(),
                self.review_reason.get(),
            )
        except (OSError, ValueError) as exc:
            if self.exists():
                messagebox.showerror("复核失败", str(exc), parent=self.window)

    def reanalyze_selected(self) -> None:
        if self.history_tree.selection():
            self.controls.reanalyze(self.history_tree.selection()[0])

    def show_evidence(self) -> None:
        check = self._selected_check()
        selected = self.selected_record
        if check is not None and selected is not None:
            EvidenceWindow(
                self.window.master,
                selected,
                check,
                (self.analysis.history().root / selected["id"]).resolve(),
                model=self._selected_model,
            )


def _resolve_model_and_check(
    record: Mapping[str, Any],
    check: Mapping[str, Any] | NormalizedCheck,
    *,
    model: NormalizedReportModel | None = None,
) -> tuple[NormalizedCheck, dict[str, dict]]:
    """通过公共报告模型归一检查项与证据目录（兼容缺少 id/checks 的旧测试载荷与已构模型）。"""
    if isinstance(check, NormalizedCheck):
        built = model if model is not None else build_report_model(dict(record))
        return check, built.evidence_catalog
    check_id = check.get("id")
    raw_result = record.get("result")
    result = dict(raw_result) if isinstance(raw_result, Mapping) else {}
    raw_checks = result.get("checks")
    if isinstance(raw_checks, list) and clean_text(check_id):
        built = model if model is not None else build_report_model(dict(record))
        found = next((c for c in built.all_checks if c.id == check_id), None)
        if found is not None:
            return found, built.evidence_catalog
    fallback_id = clean_text(check_id, "__selected__")
    synthetic = {
        **dict(record),
        "result": {
            **result,
            "checks": [{**dict(check), "id": fallback_id}],
        },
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
        if ev is None:
            continue
        frame_idx = parse_nonneg_int(ev.get("frame", 0))
        if frame_idx is None:
            continue
        view = str(ev.get("view", sel.view))
        if view not in resolved_paths:
            resolved_paths[view] = _resolve_history_video(directory, record, view)
        video_path = resolved_paths[view]
        if video_path is not None:
            requests.append((video_path, frame_idx))
    plan = plan_video_frame_reads(requests)
    raw_frames = {
        (video_path, pos): raw_bgr
        for video_path, pos, raw_bgr in iter_planned_evidence_frames(plan)
    }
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
        norm_check, catalog = _resolve_model_and_check(record, check, model=model)
        selections = [sel for sel in select_evidence(norm_check, catalog) if sel.ref in catalog]
        window = self.window = Toplevel(root)
        window.title("证据帧 · " + (norm_check.name or "未命名检查项"))
        window._photos = []
        if not selections:
            ttk.Label(
                window,
                text="该项没有足够有效证据帧，不能据此判断动作对错。",
                padding=20,
            ).pack()
            return
        raw_frames, resolved_paths = _prefetch_history_frames(
            selections, catalog, record, directory
        )
        for row, col, selected in _grid_slots(selections):
            ev = catalog[selected.ref]
            view = str(ev.get("view", selected.view))
            frame_idx = parse_nonneg_int(ev.get("frame", 0))
            video_path = resolved_paths.get(view)
            raw_bgr = (
                raw_frames.get((video_path, frame_idx))
                if video_path is not None and frame_idx is not None
                else None
            )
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
        annotated = annotate_evidence_frame(
            raw_bgr,
            landmarks=ev.get("landmarks"),
            valid_mask=ev.get("validMask"),
            highlight_joints=(
                set(selected.highlight_joints) if selected.highlight_joints else None
            ),
        )
        image = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        image.thumbnail((340, 260))
        photo = ImageTk.PhotoImage(image, master=window)
        window._photos.append(photo)
        ttk.Label(panel, image=photo).pack()
