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
from apps.tk.controllers.practice_history import (
    HistoryListRequest,
    PracticeHistoryLoader,
    history_row_values,
    select_history_target,
)
from apps.tk.views.widgets import focus_window, window_exists

_RETENTION_NOTE = (
    "已存副本与结果从首次导入/分析起保留14天；重分析不延长。外部原视频不由此模块删除。"
)
_LOADING_DETAIL_TEXT = "正在读取记录…"


def check_state_text(check: Mapping[str, Any] | NormalizedCheck) -> str:
    status = check.status if isinstance(check, NormalizedCheck) else check.get("status")
    review = check.review if isinstance(check, NormalizedCheck) else check.get("review")
    return REVIEW_LABELS.get(review, STATE_LABELS.get(status, STATE_LABELS["unable"]))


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
    lines = [
        norm_check.name or "未命名检查项",
        f"标准：{norm_check.standard or '未记录'}",
        f"出处：{norm_check.source or '未记录'}",
        f"依据：{norm_check.reason or '暂无法判断'}",
    ]
    if measurement_block:
        lines.append(measurement_block)
    if "倍上身长" in "\n".join(lines):
        lines.append("注：报告中“1 倍上身长”指肩到胯的躯干长度。")
    return "\n".join(lines)


class HistoryWindow:
    """``controls`` 提供 ``analysis``、``post``、``io_tasks``、``next_history_owner``、``exporting`` 等端口。"""

    def __init__(self, root: Any, controls: Any) -> None:
        self.controls, self.analysis = controls, controls.analysis
        self.selected_record: dict | None = None
        self._selected_model: NormalizedReportModel | None = None
        self._rendered_check_id = self._record_request_student_id = None
        self._awaiting_detail = False
        self._loader = PracticeHistoryLoader(
            post=controls.post,
            tasks=controls.io_tasks,
            owner=controls.next_history_owner(),
            history_provider=lambda: self.analysis.history(),
            on_list_loaded=self._apply_list_loaded,
            on_list_error=self._apply_list_error,
            on_record_loaded=self._apply_record_loaded,
            on_record_error=self._apply_record_error,
            on_cancelled=self._apply_load_cancelled,
        )
        win = self.window = Toplevel(root)
        win.title("个人练习历史与教师复核")
        win.geometry("1040x760")
        win.minsize(760, 520)
        win.protocol("WM_DELETE_WINDOW", self.destroy)
        win.bind("<Destroy>", self._on_destroy)
        self.history_title = ttk.Label(win)
        self.history_title.pack(anchor="w", padx=12, pady=8)
        cols = ("time", "action", "status")
        self.history_tree = ttk.Treeview(win, columns=cols, show="headings", height=5)
        for col, label in zip(cols, ("记录时间", "动作", "结果"), strict=True):
            self.history_tree.heading(col, text=label)
            self.history_tree.column(col, width=220)
        self.history_tree.pack(fill="x", padx=12)
        self.history_tree.bind("<<TreeviewSelect>>", self.select_record)
        bar = ttk.Frame(win)
        bar.pack(fill="x", padx=12, pady=8)
        ttk.Button(bar, text="刷新", command=self.refresh).pack(side="left")
        self.reanalyze_button = self._btn(bar, "补充分析所选记录", self.reanalyze_selected, 8)
        self.export_button = self._btn(bar, "导出当前记录", self.export_selected, 0)
        ttk.Button(bar, text="查看证据帧", command=self.show_evidence).pack(side="left", padx=5)
        ttk.Label(win, text=_RETENTION_NOTE, wraplength=990).pack(anchor="w", padx=12)
        self._build_checks(win)
        self._build_review(win)
        self.detail = Text(win, height=9, wrap="word", state="disabled")
        self.detail.pack(fill="both", padx=12, pady=(0, 12))
        self.refresh()

    @staticmethod
    def _btn(parent: Any, text: str, cmd: Any, padx: int = 0) -> ttk.Button:
        btn = ttk.Button(parent, text=text, command=cmd, state="disabled")
        btn.pack(side="left", padx=padx)
        return btn

    def _build_checks(self, win: Toplevel) -> None:
        frame = ttk.Frame(win)
        frame.pack(fill="both", expand=True, padx=12, pady=8)
        cols = ("phase", "part", "name", "state")
        self.check_tree = ttk.Treeview(frame, columns=cols, show="headings", height=10)
        for col, label, width in (
            ("phase", "动作 / 阶段", 210),
            ("part", "身体部位", 125),
            ("name", "检查问题", 300),
            ("state", "状态", 150),
        ):
            self.check_tree.heading(col, text=label)
            self.check_tree.column(col, width=width)
        self.check_tree.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(frame, orient="vertical", command=self.check_tree.yview)
        sb.pack(side="right", fill="y")
        self.check_tree.configure(yscrollcommand=sb.set)
        self.check_tree.bind("<<TreeviewSelect>>", self.select_check)

    def _build_review(self, win: Toplevel) -> None:
        box = ttk.Labelframe(win, text="教师复核（请由任课教师操作）", padding=8)
        box.pack(fill="x", padx=12, pady=6)
        self.teacher, self.review_reason = StringVar(win), StringVar(win)
        ttk.Label(box, text="教师姓名").pack(side="left")
        ttk.Entry(box, textvariable=self.teacher, width=12).pack(side="left", padx=5)
        ttk.Label(box, text="原因（选填）").pack(side="left")
        ttk.Entry(box, textvariable=self.review_reason).pack(side="left", fill="x", expand=True)
        self.confirm_button = self._btn(box, "确认问题", lambda: self.review("confirmed"), 3)
        self.revoke_button = self._btn(box, "撤销问题", lambda: self.review("revoked"), 0)

    def exists(self) -> bool:
        return window_exists(self.window)

    def lift(self) -> None:
        focus_window(self.window)

    def _on_destroy(self, event: object = None) -> None:
        if event is None or getattr(event, "widget", None) is self.window:
            self._loader.close()

    def destroy(self) -> None:
        self._loader.close()
        if self.exists():
            self.window.destroy()

    def wait_idle(self, timeout: float = 5.0) -> bool:
        return self._loader.wait_idle(timeout)

    def _is_loading(self) -> bool:
        return self._loader.loading_list or self._loader.loading_detail_id is not None

    def _can_act(self) -> bool:
        return self.exists() and not self.analysis.busy and not self._is_loading()

    def sync_action_states(self) -> None:
        if not self.exists():
            return
        ok = not self.analysis.busy and not self._is_loading()
        has_rec = ok and self.selected_record is not None
        exp = "normal" if has_rec and not self.controls.exporting else "disabled"
        rea = "normal" if ok and self.history_tree.selection() else "disabled"
        rev = "normal" if has_rec and self.check_tree.selection() else "disabled"
        self.export_button.configure(state=exp)
        self.reanalyze_button.configure(state=rea)
        self.confirm_button.configure(state=rev)
        self.revoke_button.configure(state=rev)

    def _clear_detail(self, text: str = "") -> None:
        self.selected_record = self._selected_model = self._rendered_check_id = None
        self._awaiting_detail = text == _LOADING_DETAIL_TEXT
        self.check_tree.delete(*self.check_tree.get_children())
        self._detail(text)

    def _stale_placeholder_idle(self) -> bool:
        idle = self.selected_record is None and self._loader.loading_detail_id is None
        return self.exists() and idle and self._awaiting_detail

    def _sync_tree_to_selected(self) -> None:
        if not self.exists():
            return
        rid = self.selected_record.get("id") if self.selected_record else None
        if isinstance(rid, str) and rid in self.history_tree.get_children():
            if self.history_tree.selection() != (rid,):
                self.history_tree.selection_set(rid)
            return
        self.history_tree.selection_set(())
        if self.selected_record is not None or self._awaiting_detail:
            self._clear_detail("")

    def recover_after_analysis(self) -> None:
        if not self.exists():
            return
        if (
            self.selected_record is None
            and self.history_tree.selection()
            and not self._is_loading()
        ):
            if self._current_student_id() is not None:
                return self.refresh()
            self._sync_tree_to_selected()
        elif self._stale_placeholder_idle():
            self._clear_detail("")
        self.sync_action_states()

    def _populate_check_tree(self, model: NormalizedReportModel) -> None:
        for c in model.all_checks:
            seg = f"{c.segment_label} / {c.phase_label}"
            self.check_tree.insert(
                "", "end", iid=c.id, values=(seg, c.body_part, c.name, check_state_text(c))
            )

    def _render_record(self, record: dict, *, preserve_check_id: str | None = None) -> None:
        matched: NormalizedCheck | None = None
        if preserve_check_id is None:
            model, detail_text = build_and_format_report(record)
        else:
            model = build_report_model(record)
            matched = next((c for c in model.all_checks if c.id == preserve_check_id), None)
            detail_text = (
                check_detail_text(record, matched, model=model)
                if matched is not None
                else format_report(model, use_attached_summary=True)
            )
        self.selected_record, self._selected_model = record, model
        self._awaiting_detail = False
        self._rendered_check_id = preserve_check_id if matched is not None else None
        self.check_tree.delete(*self.check_tree.get_children())
        self._populate_check_tree(model)
        if matched is not None:
            self.check_tree.selection_set(preserve_check_id)
        self._detail(detail_text)

    def _current_student_id(self) -> str | None:
        try:
            return str(self.controls.identity()["studentId"])
        except (OSError, ValueError):
            return None

    def _list_valid(self, request: HistoryListRequest) -> bool:
        ok = self.exists() and not self.analysis.busy
        return ok and self._current_student_id() == request.student_id

    def _record_valid(self, record_id: str, record_sid: Any = None) -> bool:
        sel = self.history_tree.selection() if self.exists() and not self.analysis.busy else ()
        cur = self._current_student_id() if sel and sel[0] == record_id else None
        req_sid = self._record_request_student_id
        return cur is not None and (
            (req_sid is None or cur.strip() == req_sid.strip())
            and (not isinstance(record_sid, str) or record_sid.strip() == cur.strip())
        )

    def refresh(self) -> None:
        if not self.exists() or self.analysis.busy:
            return
        try:
            student_id = self.controls.identity()["studentId"]
        except (OSError, ValueError) as exc:
            if self.exists():
                messagebox.showerror("读取历史失败", str(exc), parent=self.window)
            return
        tree_sel, chk_sel = self.history_tree.selection(), self.check_tree.selection()
        cur = self.analysis.current
        prev_id = self.selected_record.get("id") if self.selected_record else None
        if not isinstance(prev_id, str):
            prev_id = self._loader.loading_detail_id or (tree_sel[0] if tree_sel else None)
        fb_id = cur.get("id") if isinstance(cur, Mapping) else None
        fb_arg = fb_id if isinstance(fb_id, str) else None
        chk_arg = chk_sel[0] if chk_sel else None
        self._loader.request_list(HistoryListRequest(student_id, prev_id, chk_arg, fb_arg))
        self.sync_action_states()

    def _apply_list_loaded(self, request: HistoryListRequest, records: list[dict]) -> None:
        if not self._list_valid(request):
            return self.sync_action_states()
        title = f"学号：{request.student_id} · {len(records)} 条未到期记录"
        self.history_title.configure(text=title)
        self.history_tree.delete(*self.history_tree.get_children())
        for rec in records:
            self.history_tree.insert("", "end", iid=rec["id"], values=history_row_values(rec))
        matched, keep = select_history_target(
            records,
            prev_record_id=request.prev_record_id,
            fallback_record_id=request.fallback_record_id,
        )
        if matched is not None:
            self._render_record(matched, preserve_check_id=request.prev_check_id if keep else None)
            self.history_tree.selection_set(matched["id"])
        else:
            self._clear_detail("")
        self.sync_action_states()

    def _apply_list_error(self, request: HistoryListRequest, exc: Exception) -> None:
        ok = self._list_valid(request)
        self._sync_tree_to_selected()
        self.sync_action_states()
        if ok:
            messagebox.showerror("读取历史失败", str(exc), parent=self.window)

    def select_record(self, _event: object = None) -> None:
        if not self.exists() or self.analysis.busy or self._loader.loading_list:
            return
        sel = self.history_tree.selection()
        if not sel:
            self._loader.invalidate_detail()
            self._record_request_student_id = None
            self._clear_detail("")
            return self.sync_action_states()
        tid = sel[0]
        if (
            same_record_id(self.selected_record, {"id": tid})
            or tid == self._loader.loading_detail_id
        ):
            return
        sid = self._current_student_id()
        if sid is None:
            return
        self._record_request_student_id = sid
        self._clear_detail(_LOADING_DETAIL_TEXT)
        self._loader.request_record(tid)
        self.sync_action_states()

    def _apply_record_loaded(self, record_id: str, record: dict) -> None:
        if self._record_valid(record_id, record.get("studentId")):
            self._render_record(record)
        elif self._stale_placeholder_idle():
            self._clear_detail("")
        self.sync_action_states()

    def _apply_record_error(self, record_id: str, exc: Exception) -> None:
        ok = self._record_valid(record_id)
        if ok or self._stale_placeholder_idle():
            self._clear_detail("")
        self.sync_action_states()
        if ok:
            messagebox.showerror("读取记录失败", str(exc), parent=self.window)

    def _apply_load_cancelled(self, kind: str, _payload: Any) -> None:
        if kind == "list":
            self._sync_tree_to_selected()
        elif self._stale_placeholder_idle():
            self._clear_detail("")
        self.sync_action_states()

    def apply_record(self, record: dict) -> None:
        """用已保存的新修订就地更新历史列表摘要与当前同 ID 选中详情，零额外读盘。"""
        if not self.exists():
            return
        record_id = record.get("id")
        if isinstance(record_id, str) and record_id in self.history_tree.get_children():
            self.history_tree.item(record_id, values=history_row_values(record))
        if self._loader.loading_list or self._loader.has_pending_list:
            self.refresh()
        loading_same = isinstance(record_id, str) and self._loader.loading_detail_id == record_id
        if loading_same:
            self._loader.invalidate_detail()
        elif not same_record_id(self.selected_record, record):
            return
        sel = self.check_tree.selection()
        self._render_record(record, preserve_check_id=sel[0] if sel else None)
        self.sync_action_states()

    def export_selected(self) -> None:
        if self._can_act() and not self.controls.exporting and self.selected_record is not None:
            self.controls.export(self.selected_record)

    def _detail(self, text: str) -> None:
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", text)
        self.detail.configure(state="disabled")

    def _selected_check(self) -> NormalizedCheck | None:
        sel = self.check_tree.selection()
        if not sel or self._selected_model is None:
            return None
        return next((c for c in self._selected_model.all_checks if c.id == sel[0]), None)

    def select_check(self, _event: object = None) -> None:
        if self._is_loading():
            return
        sel = self.check_tree.selection()
        if not sel or self._selected_model is None or self.selected_record is None:
            self._rendered_check_id = None
            return self.sync_action_states()
        if sel[0] != self._rendered_check_id:
            chk = next((c for c in self._selected_model.all_checks if c.id == sel[0]), None)
            self._rendered_check_id = sel[0] if chk is not None else None
            if chk is not None:
                text = check_detail_text(self.selected_record, chk, model=self._selected_model)
                self._detail(text)
        self.sync_action_states()

    def review(self, decision: str) -> None:
        sel, selected = self.check_tree.selection(), self.selected_record
        if not self._can_act() or not selected or not sel:
            return
        try:
            self.controls.review_record(
                selected["id"], sel[0], decision, self.teacher.get(), self.review_reason.get()
            )
        except (OSError, ValueError) as exc:
            if self.exists():
                messagebox.showerror("复核失败", str(exc), parent=self.window)

    def reanalyze_selected(self) -> None:
        sel = self.history_tree.selection()
        if self._can_act() and sel:
            self.controls.reanalyze(sel[0])

    def show_evidence(self) -> None:
        if not self._can_act():
            return
        check, selected = self._selected_check(), self.selected_record
        if check is not None and selected is not None:
            root_dir = (self.analysis.history().root / selected["id"]).resolve()
            EvidenceWindow(
                self.window.master, selected, check, root_dir, model=self._selected_model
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
