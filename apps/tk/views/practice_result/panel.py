# -*- coding: utf-8 -*-
"""统一结果详情页容器（练习与考试共用）：组织头部、概览、多动作标签、阶段栏、检查列表、证据与复核和诊断区。

只消费 ``core.reporting`` 的报告模型与视图协议；复核、导出、历史、返回或再练一次交给注入的回调。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import logging
from pathlib import Path
import tkinter as tk
from tkinter import Canvas, messagebox, ttk
from typing import Any

from core.foundation import outputs_dir
from core.reporting import NormalizedCheck, NormalizedReportModel, build_report_model

from apps.tk.views.practice_result.action_bar import ActionBar
from apps.tk.views.practice_result.action_tabs import ActionTabBar
from apps.tk.views.practice_result.check_list import CheckList, filter_checks, initial_check_id
from apps.tk.views.practice_result.diagnostics import DiagnosticsAccordion
from apps.tk.views.practice_result.evidence_formatting import prioritize_visible_prefetch_checks
from apps.tk.views.practice_result.evidence_view import EvidenceView
from apps.tk.views.practice_result.exam_view_types import (
    ExamActionTab,
    ExamScoreBanner,
    build_exam_phases,
    filter_exam_checks,
    filter_exam_checks_by_action,
    initial_exam_check_id,
    read_check_exam_info,
    resolve_exam_action_tabs,
    resolve_exam_banner,
)
from apps.tk.views.practice_result.header import HeaderCard, HeadlineBanner
from apps.tk.views.practice_result.overview import OverviewCards
from apps.tk.views.practice_result.phase_bar import PhaseBar
from apps.tk.views.practice_result.review_box import ReviewBox
from apps.tk.views.practice_result.style import FONT, STYLE_A, label, load_status_icons

logger = logging.getLogger(__name__)

ReviewCallback = Callable[[str, str, str, str, str], None]  # (记录 id, 检查项 id, 结论, 教师, 说明)
ExamReviewCallback = Callable[
    [str, str, str | None, str], None
]  # (action, check_id, verdict_or_none, note)

_PRACTICE_TOP_TITLE = "学生练习动作问题分析结果"
_PRACTICE_TOP_SUBTITLE = "仅指出动作问题 · 不打分 · 供辅助教学使用"
_EXAM_TOP_TITLE = "考试动作评分与规则复核详情"


class FeedbackResultPanel(ttk.Frame):
    """Style A 散打统一结果详情页面板（同时支持学生练习与考试评判复核）。"""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        on_practice_again: Callable[[], None] | None = None,
        on_export_report: Callable[[dict], None] | None = None,
        on_view_history: Callable[[], None] | None = None,
        on_review_toggle: ReviewCallback | None = None,
        on_switch_to_preview: Callable[[], None] | None = None,
        history_root: Path | None = None,
        post: Callable[[Callable[[], Any]], Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(parent, **kwargs)
        self.on_practice_again = on_practice_again
        self.on_export_report = on_export_report
        self.on_view_history = on_view_history
        self.on_review_toggle = on_review_toggle
        self.history_root = history_root
        self._post = post

        self._mode = "practice"
        self._record: dict | None = None
        self._model: NormalizedReportModel | None = None
        self._record_dir: Path | None = None
        self._video_paths: dict[str, Path | str] | None = None
        self._check_meta: Mapping[str, Mapping[str, Any]] | None = None
        self._score_banner: ExamScoreBanner | None = None
        self._action_tabs: tuple[ExamActionTab, ...] = ()
        self._selected_action: str = "all"
        self._on_exam_review: ExamReviewCallback | None = None
        self._on_exam_export_html: Callable[[], None] | None = None
        self._on_exam_back: Callable[[], None] | None = None

        self._phase: str | None = None
        self._status_filter: str = "all"
        self._check_id: str | None = None
        self._icons = load_status_icons(self)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._preview_btn: tk.Button | None = None
        self._exam_top_buttons: list[tk.Button] = []
        self._exam_export_btn: tk.Button | None = None
        self._exam_export_enabled = True
        self._build_top_bar(on_switch_to_preview)
        self._content = self._build_scroll_area()
        self.header = HeaderCard(self._content)
        self.overview = OverviewCards(self._content, self._icons)
        self.headline = HeadlineBanner(self._content)
        self.action_tab_bar: ActionTabBar | None = None
        self.phase_bar = PhaseBar(self._content, self.select_phase)
        self._build_split(self._content)
        self.diagnostics = DiagnosticsAccordion(self._content)
        self.actions = ActionBar(
            self,
            on_history=self.view_history,
            on_export=self.export,
            on_practice_again=self.practice_again,
        )
        self.actions.frame.grid(row=2, column=0, sticky="ew")

    def _make_top_btn(
        self, text: str, command: Callable[[], None], relief: str, btn_padx: int
    ) -> tk.Button:
        return tk.Button(
            self._top_bar,
            text=text,
            font=(FONT, 9),
            bg=STYLE_A["bg_card"],
            fg=STYLE_A["accent_blue"],
            activebackground=STYLE_A["accent_blue_bg"],
            relief=relief,
            bd=1,
            padx=btn_padx,
            pady=2,
            cursor="hand2",
            command=command,
        )

    def _build_top_bar(self, on_switch_to_preview: Callable[[], None] | None) -> None:
        top_bar = self._top_bar = tk.Frame(self, bg=STYLE_A["bg_page"], pady=4, padx=8)
        top_bar.grid(row=0, column=0, sticky="ew")
        if on_switch_to_preview:
            self._preview_btn = self._make_top_btn(
                "📹 返回录制预览", on_switch_to_preview, "flat", 8
            )
            self._preview_btn.pack(side="left")
        self._top_title_lbl = label(
            top_bar, size=11, bold=True, bg=STYLE_A["bg_page"], text=_PRACTICE_TOP_TITLE
        )
        self._top_title_lbl.pack(side="left", padx=12)
        self._top_subtitle_lbl = label(
            top_bar,
            bg=STYLE_A["bg_page"],
            fg=STYLE_A["text_secondary"],
            text=_PRACTICE_TOP_SUBTITLE,
        )
        self._top_subtitle_lbl.pack(side="right")

    def _build_scroll_area(self) -> tk.Frame:
        """Canvas + 竖向滚动条的主内容区；鼠标在内容上时滚轮滚动。"""
        container = tk.Frame(self, bg=STYLE_A["bg_page"])
        container.grid(row=1, column=0, sticky="nsew")
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)
        canvas = Canvas(container, bg=STYLE_A["bg_page"], highlightthickness=0, borderwidth=0)
        canvas.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        canvas.configure(yscrollcommand=scroll.set)
        content = tk.Frame(canvas, bg=STYLE_A["bg_page"], padx=10, pady=8)
        window = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))

        def _on_mousewheel(event: Any) -> None:
            if event.delta:
                canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        content.bind("<Enter>", lambda _e: self.bind_all("<MouseWheel>", _on_mousewheel))
        content.bind("<Leave>", lambda _e: self.unbind_all("<MouseWheel>"))
        return content

    def _build_split(self, parent: tk.Misc) -> None:
        """左栏检查项列表（约 40%），右栏证据与复核（约 60%）。"""
        split = tk.Frame(parent, bg=STYLE_A["bg_page"])
        split.pack(fill="both", expand=True, pady=(0, 8))
        split.columnconfigure(0, weight=4)
        split.columnconfigure(1, weight=6)
        split.rowconfigure(0, weight=1)
        self.check_list = CheckList(split, self.select_status, self._on_tree_select)
        self.check_list.frame.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.evidence = EvidenceView(split, post=self._post)
        self.evidence.frame.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.review_box = ReviewBox(self.evidence.frame, self.review)

    # ------------------------------------------------------------------ 对外接口
    @property
    def mode(self) -> str:
        return self._mode

    @property
    def record(self) -> dict | None:
        return self._record

    @property
    def check_tree(self) -> ttk.Treeview:
        return self.check_list.tree

    @property
    def teacher_entry(self) -> ttk.Entry:
        return self.review_box.teacher_entry

    @property
    def reason_entry(self) -> ttk.Entry:
        return self.review_box.reason_entry

    @property
    def photo_count(self) -> int:
        return self.evidence.photo_count

    def _clear_exam_top_buttons(self) -> None:
        for btn in self._exam_top_buttons:
            btn.destroy()
        self._exam_top_buttons.clear()
        self._exam_export_btn = None

    def set_exam_export_enabled(self, enabled: bool) -> None:
        """同步考试详情页顶栏「导出 HTML 报告」按钮可用态。"""
        self._exam_export_enabled = bool(enabled)
        if self._exam_export_btn is not None:
            self._exam_export_btn.configure(state="normal" if enabled else "disabled")

    def _add_exam_top_btn(
        self, text: str, command: Callable[[], None], relief: str, btn_padx: int, **pack: Any
    ) -> tk.Button:
        before = self._top_subtitle_lbl if pack.get("side") == "right" else self._top_title_lbl
        btn = self._make_top_btn(text, command, relief, btn_padx)
        btn.pack(before=before, **pack)
        self._exam_top_buttons.append(btn)
        return btn

    def _configure_top_bar_for_mode(self, mode: str, subtitle: str = "") -> None:
        self._clear_exam_top_buttons()
        if mode == "exam":
            if self._preview_btn is not None:
                self._preview_btn.pack_forget()
            if self._on_exam_back is not None:
                self._add_exam_top_btn("返回成绩表", self._on_exam_back, "flat", 8, side="left")
            self._top_title_lbl.configure(text=_EXAM_TOP_TITLE)
            self._top_subtitle_lbl.configure(text=subtitle)
            if self._on_exam_export_html is not None:
                state = "normal" if self._exam_export_enabled else "disabled"
                btn = self._add_exam_top_btn(
                    "导出 HTML 报告",
                    self._on_exam_export_html,
                    "solid",
                    10,
                    side="right",
                    padx=(8, 0),
                )
                btn.configure(state=state)
                self._exam_export_btn = btn
            return
        if self._preview_btn is not None:
            self._preview_btn.pack(side="left", before=self._top_title_lbl)
        self._top_title_lbl.configure(text=_PRACTICE_TOP_TITLE)
        self._top_subtitle_lbl.configure(text=_PRACTICE_TOP_SUBTITLE)

    def _destroy_action_tab_bar(self) -> None:
        if self.action_tab_bar is not None:
            self.action_tab_bar.destroy()
            self.action_tab_bar = None

    def _ensure_mode(self, mode: str) -> None:
        if mode == self._mode:
            return
        self._mode = mode
        self.check_list.set_mode(mode)
        self.review_box.set_mode(mode, on_exam_decide=self.exam_review, on_zoom=self.zoom_evidence)
        self.actions.set_mode(mode)
        if mode == "practice":
            self._destroy_action_tab_bar()
            self._configure_top_bar_for_mode("practice")

    def set_record(self, record: dict, record_dir: Path | None = None) -> None:
        """加载已完成的学生动作分析记录并渲染全貌。"""
        self.clear()
        self._ensure_mode("practice")
        self._record = record
        self._record_dir = record_dir
        try:
            self._model = build_report_model(record)
        except Exception as exc:
            logger.error("Failed to build report model from record: %s", exc)
            self.headline.show_error(exc)
            return
        model = self._model
        self.header.show(model)
        self.overview.show(model)
        self.headline.show(model)
        self.phase_bar.render(model.phases, model.counts.total_checks, self._phase)
        self._refresh_checks()
        self.diagnostics.show(model, mode="practice")

    def set_exam_result(
        self,
        model: NormalizedReportModel,
        *,
        score_banner: ExamScoreBanner | None = None,
        action_tabs: Sequence[ExamActionTab] = (),
        on_exam_review: ExamReviewCallback | None = None,
        on_export_html: Callable[[], None] | None = None,
        on_back: Callable[[], None] | None = None,
        video_dir: Path | None = None,
        video_paths: Mapping[str, Path | str] | None = None,
        check_meta: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """以考试模式渲染统一结果页（支持成绩概览、多动作切换、三态筛选与考官复核改判）。"""
        self.clear()
        self._model = model
        self._record = {}
        self._record_dir = video_dir
        self._video_paths = dict(video_paths) if video_paths else None
        self._check_meta = check_meta
        self._on_exam_review = on_exam_review
        self._on_exam_export_html = on_export_html
        self._on_exam_back = on_back

        banner = self._score_banner = resolve_exam_banner(model, score_banner)
        tabs = self._action_tabs = resolve_exam_action_tabs(model, action_tabs, score_banner=banner)
        self._selected_action = tabs[0].action if tabs else "all"

        self._ensure_mode("exam")
        self._configure_top_bar_for_mode("exam", f"计分模式：{banner.scoring_mode_label}")
        self.header.show_exam(model, banner)
        self.overview.show_exam(banner)
        self.headline.show(model)
        if len(tabs) > 1:
            self.action_tab_bar = ActionTabBar(
                self._content, self.select_action, before=self.phase_bar.frame
            )
            self.action_tab_bar.render(tabs, self._selected_action)
        else:
            self._destroy_action_tab_bar()
        self._render_exam_phase_bar()
        self._refresh_checks()
        self.diagnostics.show(model, mode="exam")

    def clear(self) -> None:
        """重置结果面板内容与内部缓存，安全可重入。"""
        if self._mode == "exam":
            self._ensure_mode("practice")
        self._record = None
        self._model = None
        self._record_dir = None
        self._video_paths = None
        self._check_meta = None
        self._score_banner = None
        self._action_tabs = ()
        self._selected_action = "all"
        self._on_exam_review = None
        self._on_exam_export_html = None
        self._on_exam_back = None
        self._phase = None
        self._status_filter = "all"
        self._check_id = None
        self.header.clear()
        self.overview.clear()
        self.headline.clear()
        self.phase_bar.clear()
        self.check_list.clear()
        self.evidence.clear()
        self.review_box.clear()
        self.diagnostics.clear()
        self.actions.status_var.set("")

    def destroy(self) -> None:
        """释放所有 PhotoImage 引用、后台预取任务与控件树。"""
        self.evidence.close()
        self._icons.clear()
        super().destroy()

    def select_action(self, action: str) -> None:
        """考试模式下切换当前展示的动作标签页并刷新列表。"""
        if self._mode != "exam" or not self._model:
            return
        self._selected_action = action
        self._phase = None
        if self.action_tab_bar is not None:
            self.action_tab_bar.render(self._action_tabs, action)
        self._render_exam_phase_bar()
        self._refresh_checks()

    def select_phase(self, phase: str | None) -> None:
        """切换阶段或动作段筛选；``None`` 为全部阶段。"""
        self._phase = phase
        if self._model:
            if self._mode == "exam":
                self._render_exam_phase_bar()
            else:
                self.phase_bar.render(self._model.phases, self._model.counts.total_checks, phase)
        self._refresh_checks()

    def select_status(self, status: str) -> None:
        """切换状态分类筛选。"""
        self._status_filter = status
        self.check_list.highlight_filter(status)
        self._refresh_checks()

    def select_check(self, check_id: str) -> None:
        """选中检查项并显示其证据与依据。"""
        self.check_list.select(check_id)
        self._on_tree_select()

    def review(self, decision: str) -> None:
        """教师复核当前选中项：``confirmed`` 或 ``revoked``。"""
        if not self._check_id or not self._record:
            messagebox.showinfo("提示", "请先从左侧列表选择要复核的检查项。", parent=self)
            return
        teacher, reason = self.review_box.inputs()
        if self.on_review_toggle:
            self.on_review_toggle(self._record["id"], self._check_id, decision, teacher, reason)

    def exam_review(self, verdict_or_none: str | None) -> None:
        """考官复核改判当前选中项：触发 ``on_exam_review(action, check_id, verdict_or_none, note)``。"""
        if not self._check_id or not self._model:
            messagebox.showinfo("提示", "请先从左侧列表选择要复核的检查项。", parent=self)
            return
        check = next((c for c in self._model.all_checks if c.id == self._check_id), None)
        if check is None:
            return
        info = read_check_exam_info(check, self._check_meta)
        action = info.action or (
            self._selected_action if self._selected_action != "all" else self._model.header.action
        )
        note = self.review_box.exam_note()
        if self._on_exam_review is not None:
            self._on_exam_review(action, self._check_id, verdict_or_none, note)

    def zoom_evidence(self, view: str | None = None) -> Any:
        """放大查看当前检查项的证据帧。"""
        win = self.evidence.zoom_view(view)
        if win is None and not self.evidence.has_pending_zoom():
            msg = (
                "证据画面正在加载，请稍候再放大查看。"
                if self.evidence.is_loading_frames()
                else "当前检查项暂无可放大的有效证据画面。"
            )
            messagebox.showinfo("放大看图", msg, parent=self)
        return win

    def practice_again(self) -> None:
        if self.on_practice_again:
            self.on_practice_again()

    def view_history(self) -> None:
        if self.on_view_history:
            self.on_view_history()
        else:
            messagebox.showinfo(
                "提示", "可在主界面点击「个人历史」打开历史记录对话框。", parent=self
            )

    def export(self) -> None:
        if self._mode == "exam":
            if self._on_exam_export_html is not None:
                self._on_exam_export_html()
            return
        if not self._record:
            messagebox.showinfo("提示", "当前没有可导出的分析结果。", parent=self)
            return
        if self.on_export_report:
            self.on_export_report(self._record)

    # ------------------------------------------------------------------ 内部
    def _active_action_tab(self) -> ExamActionTab | None:
        return next((tab for tab in self._action_tabs if tab.action == self._selected_action), None)

    def _active_exam_checks(self) -> list[NormalizedCheck]:
        if not self._model:
            return []
        return filter_exam_checks_by_action(
            self._model.all_checks, self._active_action_tab(), check_meta=self._check_meta
        )

    def _render_exam_phase_bar(self) -> None:
        if not self._model:
            return
        active_checks = self._active_exam_checks()
        phases = build_exam_phases(active_checks, self._model.phases, check_meta=self._check_meta)
        self.phase_bar.render(phases, len(active_checks), self._phase)

    def _refresh_checks(self) -> None:
        """按当前动作/阶段与状态重建检查项列表，并默认选中首个问题或待复核项。"""
        if not self._model:
            return
        if self._mode == "exam":
            scoped = self._active_exam_checks()
            filtered = filter_exam_checks(
                scoped, self._phase, self._status_filter, check_meta=self._check_meta
            )
            include_action = len(self._action_tabs) > 1 and self._selected_action == "all"
            self.check_list.render_exam(
                filtered, include_action=include_action, check_meta=self._check_meta
            )
            target = initial_exam_check_id(
                scoped, self.check_list.shown_ids(), check_meta=self._check_meta
            )
        else:
            filtered = filter_checks(self._model.all_checks, self._phase, self._status_filter)
            self.check_list.render(filtered)
            target = initial_check_id(self._model.all_checks, self.check_list.shown_ids())
        if target is None:
            self._check_id = None
            self.evidence.show_empty("当前筛选下没有检查项目")
            if self._mode == "exam":
                self.review_box.clear()
            return
        self.select_check(target)
        self._prefetch_visible_checks(filtered, current_check_id=target)

    def _exam_cache_prefix(self) -> str:
        if not self._model:
            return "exam"
        header = self._model.header
        return (
            f"exam_{header.record_id}_{header.student_id}_"
            f"{header.student_name}_{header.attempt_index}_{header.created_at_utc}"
        )

    def _prefetch_visible_checks(
        self, checks: Sequence[NormalizedCheck], *, current_check_id: str | None
    ) -> None:
        if not self._model:
            return
        targets = prioritize_visible_prefetch_checks(
            checks, exam_mode=self._mode == "exam", check_meta=self._check_meta
        )
        if len(targets) <= 1:
            return
        if self._mode == "exam":
            self.evidence.prefetch_checks(
                self._record or {},
                targets,
                self._model.evidence_catalog,
                self._video_dir(),
                video_paths=self._video_paths,
                cache_prefix=self._exam_cache_prefix(),
                current_check_id=current_check_id,
            )
            return
        self.evidence.prefetch_checks(
            self._record or {},
            targets,
            self._model.evidence_catalog,
            self._video_dir(),
            current_check_id=current_check_id,
        )

    def _on_tree_select(self) -> None:
        check_id = self.check_list.selected_id()
        if not check_id or not self._model:
            return
        self._check_id = check_id
        check = next((c for c in self._model.all_checks if c.id == check_id), None)
        if not check:
            return
        if self._mode == "exam":
            info = read_check_exam_info(check, self._check_meta)
            self.evidence.show_exam_check(check, info)
            self.review_box.show_exam(check, info)
            self.evidence.load_frames(
                self._record or {},
                check,
                self._model.evidence_catalog,
                self._video_dir(),
                video_paths=self._video_paths,
                cache_prefix=self._exam_cache_prefix(),
            )
            return
        self.evidence.show_check(check)
        self.review_box.show(check)
        self.evidence.load_frames(
            self._record or {}, check, self._model.evidence_catalog, self._video_dir()
        )

    def _video_dir(self) -> Path | None:
        """录像所在的记录目录：优先显式目录，其次按练习历史根目录与记录 id 定位。"""
        if self._record_dir is not None and self._record_dir.is_dir():
            return self._record_dir
        record_id = (self._record or {}).get("id")
        if not record_id or not isinstance(record_id, str):
            return None
        root = (
            self.history_root
            if self.history_root is not None
            else outputs_dir() / "practice_feedback"
        )
        return (root / record_id).resolve()
