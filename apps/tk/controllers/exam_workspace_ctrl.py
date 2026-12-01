# -*- coding: utf-8 -*-
"""主窗内嵌考试工作台控制器：连接考前配置、共享规则弹窗、可视化 ROI、考场运行、复核详情与历史续考。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from core.evaluation import ExamScoringConfig
from core.foundation import EXAM_ROSTER_PATH, PreferenceStore
from core.workflows import (
    IDLE_PHASES,
    ExamResultRow,
    ExamScorebook,
    LoadedExamSession,
    exam_config_from_dict,
    list_exam_sessions,
    load_exam_session,
    write_import_template,
)

from apps.tk.controllers.exam import ExamController
from apps.tk.controllers.exam_display import candidate_texts, session_banner_text
from apps.tk.controllers.exam_review import ExamReviewController
from apps.tk.controllers.exam_rules import exam_start_guard
from apps.tk.controllers.exam_setup import ExamSetupController
from apps.tk.controllers.session_config import load_aligned_shared_roi, save_shared_roi


class ExamWorkspaceController:
    """内嵌考试工作台总协调器（同时实现 ``ExamView`` 与 ``ExamReviewHost`` 协议）。"""

    def __init__(
        self,
        host: Any,
        panel: Any,
        *,
        setup: ExamSetupController | None = None,
        restore: bool = True,
        announcer: Any = None,
    ) -> None:
        self.host = host
        self.panel = panel
        self.setup = setup or ExamSetupController()
        self._exited = False
        self.exam = ExamController(host, self, announcer=announcer, restore=False)
        self.exam.on_sync = self.sync_workspace
        self.review = ExamReviewController(self)
        self._bind_panel()
        self._load_initial_state(restore=restore)

    def _bind_panel(self) -> None:
        self.panel.connect(
            on_config_changed=self.on_config_changed,
            on_bind_template=self.on_bind_template,
            on_clear_template=self.on_clear_template,
            on_open_rules=self.on_open_rules,
            on_toggle_roi=self.on_toggle_roi,
            on_apply_advanced=self.on_apply_advanced,
            on_reset_timing=self.on_reset_timing,
            on_validate=self.on_validate,
            on_download_template=self.on_download_template,
            on_import_roster=self.on_import_roster,
            on_open_history=self.on_open_history,
            on_start=self.on_start,
            on_pause=lambda: self.exam.event("pause"),
            on_resume=lambda: self.exam.event("resume"),
            on_skip=lambda: self.exam.event("skip_current"),
            on_force_finish=lambda: self.exam.event("force_finish_current"),
            on_retest=self.on_retest,
            on_abort=lambda: self.exam.event("abort_exam"),
            on_open_detail=self.review.open_detail,
            on_export_excel=self.review.export_excel,
            on_export_html=self.review.export_row_html,
            on_export_batch_html=self.review.export_batch_html,
        )

    def _load_initial_state(self, *, restore: bool) -> None:
        self.panel.reset_workspace()
        cfg = self.setup.load_config()
        timing = self.setup.load_timing()
        self.exam.apply_timing_config(timing)
        self.panel.set_config(cfg)
        self.panel.set_timing(timing)
        if hasattr(self.host, "window") and self.host.window is not None:
            roi = load_aligned_shared_roi(
                self.host.window,
                self.host.controls,
                session_active=self.host.is_session_active(),
            )
        else:
            roi = self.setup.load_roi()
            self.host.controls.set_roi(roi)
        self.exam.roi = roi
        self.panel.set_roi(roi)
        if restore:
            self.exam.restore_roster(EXAM_ROSTER_PATH.read(PreferenceStore().raw()))
        self.sync_workspace()

    # ------------------------------------------------------------------ 配置、规则、ROI 与历史
    def on_config_changed(self, cfg: ExamScoringConfig) -> None:
        if self.exam.scorebook is None:
            self.setup.save_config(cfg, strict=False)

    def on_bind_template(self, action: str, view: str, path: Path) -> bool:
        try:
            updated = self.setup.bind_template(action, view, path)
        except ValueError as exc:
            self.error("模板无效", str(exc))
            return False
        self.panel.set_config(updated)
        self.panel.set_status("动作模板已绑定并校验通过")
        return True

    def on_clear_template(self, action: str, view: str) -> None:
        updated = self.setup.clear_template(action, view)
        self.panel.set_config(updated)

    def on_open_rules(self) -> None:
        cfg = self.setup.load_config()
        self.panel.open_rules_dialog(
            stance=cfg.stance,
            default_deduction=cfg.default_deduction,
            rule_deductions=cfg.rule_deductions,
            on_save_config=self._on_rules_saved,
            disabled_checks=cfg.disabled_checks,
        )

    def _on_rules_saved(
        self,
        disabled_ids: tuple[str, ...],
        default_deduction: float,
        rule_deductions: Mapping[str, float],
    ) -> None:
        updated = self.setup.save_shared_rules_and_deductions(
            disabled_ids,
            default_deduction=default_deduction,
            rule_deductions=rule_deductions,
        )
        self.panel.set_rules_summary(
            updated.disabled_checks, updated.default_deduction, updated.rule_deductions
        )
        self.host.on_shared_rules_saved()
        self.panel.set_status("已保存共享规则开关与扣分配置")

    def on_toggle_roi(self, editing: bool) -> None:
        roi = self.setup.load_roi()
        self.host.set_preview_roi(
            editable=bool(editing),
            roi=roi,
            on_change=self._on_preview_roi_changed,
            show_readonly=True,
        )

    def _on_preview_roi_changed(self, roi_norm: tuple[float, float, float, float]) -> None:
        saved = save_shared_roi(
            roi_norm,
            controls=self.host.controls,
            rotate=self.host.exam_primary_rotation(),
        )
        self.exam.roi = saved
        self.panel.set_roi(saved)
        self.panel.set_status(
            f"站位黄框已更新：({saved[0]:.2f}, {saved[1]:.2f})-({saved[2]:.2f}, {saved[3]:.2f})"
        )

    def on_apply_advanced(
        self, raw_timing: Mapping[str, object], raw_roi: Sequence[object]
    ) -> None:
        try:
            timing = self.setup.save_timing(raw_timing)
            roi = self.setup.save_roi(raw_roi, rotate=self.host.exam_primary_rotation())
        except ValueError as exc:
            self.error("高级参数无效", str(exc))
            return
        self.exam.apply_timing_config(timing)
        self.exam.roi = roi
        self.host.controls.set_roi(roi)
        self.panel.set_roi(roi)
        self.host.set_preview_roi(editable=False, roi=roi, show_readonly=True)
        self.panel.set_status("高级节拍与站位 ROI 参数已保存")

    def on_reset_timing(self) -> None:
        timing = self.setup.reset_timing()
        self.exam.apply_timing_config(timing)
        self.panel.set_timing(timing)
        self.panel.set_status("已恢复默认高级节拍参数")

    def on_validate(self, cfg: ExamScoringConfig) -> list[str]:
        saved = (
            self.setup.save_config(cfg, strict=False)
            if self.exam.scorebook is None
            else self._resolve_session_exam_config()
        )
        errors = exam_start_guard(
            self.exam.session, saved, can_resume=self.exam.can_resume_session()
        )
        for err in self.host.exam_preflight(exam_config=saved, auto_start_dual=True):
            if err not in errors:
                errors.append(err)
        return errors

    # ------------------------------------------------------------------ 名单、开考、重考、历史
    def on_download_template(self) -> None:
        path = self.panel.ask_save_template()
        if not path or not self.is_open():
            return
        write_import_template(path)
        self.info("完成", f"已保存：{path}")

    def on_import_roster(self) -> None:
        if not self.exam.can_import():
            return
        path = self.panel.ask_import_roster()
        if not path or not self.is_open():
            return
        self.review.close_detail()
        self.exam.import_roster(Path(path))
        self.panel.switch_tab("run")

    def _save_roi_for_start(self) -> bool:
        try:
            roi = self.setup.save_roi(
                self.panel.get_roi_raw(), rotate=self.host.exam_primary_rotation()
            )
        except ValueError as exc:
            self.error("ROI", str(exc))
            return False
        self.exam.roi = roi
        self.host.controls.set_roi(roi)
        self.panel.set_roi(roi)
        return True

    def _resolve_session_exam_config(self) -> ExamScoringConfig:
        if self.exam.scorebook is not None:
            raw = (
                self.exam.exam_config
                if self.exam.exam_config is not None
                else self.exam.scorebook.exam_config
            )
            if isinstance(raw, ExamScoringConfig):
                return raw
            if isinstance(raw, Mapping) and raw:
                return exam_config_from_dict(raw)
        return self.setup.load_config()

    def on_start(self, *, override_config: ExamScoringConfig | None = None) -> None:
        cfg = self._resolve_session_exam_config() if override_config is None else override_config
        if self.exam.scorebook is None:
            self.exam.apply_timing_config(self.setup.load_timing())
        if self.exam.start_exam(self._save_roi_for_start, exam_config=cfg, auto_start_dual=True):
            self.panel.switch_tab("run")
            self.sync_workspace()

    def on_retest(self) -> None:
        self.exam.retest(
            self._save_roi_for_start,
            config_provider=self._resolve_session_exam_config,
            auto_start_dual=True,
        )

    def on_open_history(self) -> None:
        if self.exam.session.phase not in IDLE_PHASES or self.exam.awaiting_dual_start:
            return
        rec_dir = self.host.exam_record_dir()
        self.panel.open_history_dialog(
            sessions=lambda: list_exam_sessions(self.host.exam_record_dir()),
            record_dir=rec_dir,
            on_open_review=self.open_history_for_review,
            on_resume=self.resume_history_session,
        )

    def _mount_loaded_for_review(self, loaded: LoadedExamSession) -> None:
        self.review.close_detail()
        self.exam.load_loaded_session(loaded, timing=None)
        if loaded.exam_config is not None:
            self.panel.set_config(loaded.exam_config)
        self.panel.set_timing(self.exam.session.config)
        self.panel.switch_tab("run")
        self.sync_workspace()
        msg = "；".join(loaded.warnings) if loaded.warnings else f"已打开历史场次：{loaded.run_id}"
        self.panel.set_status(msg)

    def open_history_for_review(self, run_dir: Path) -> None:
        self._mount_loaded_for_review(load_exam_session(run_dir))

    def resume_history_session(self, run_dir: Path) -> None:
        self.review.close_detail()
        loaded = load_exam_session(run_dir)
        self._mount_loaded_for_review(loaded)
        if not loaded.can_resume or not loaded.scorebook.pending_candidates():
            self.info("断点续考", "该场次暂无待考考生，已切换为历史复核模式。")
            return
        cfg = loaded.exam_config if loaded.exam_config is not None else self.setup.load_config()
        self.on_start(override_config=cfg)

    def sync_workspace(self) -> None:
        if not self.is_open():
            return
        sess = self.exam.session
        current_text, next_text = candidate_texts(sess)
        has_book = self.exam.scorebook is not None
        banner_cfg = self._resolve_session_exam_config() if has_book else self.exam.exam_config
        banner = session_banner_text(
            sess, has_scorebook=has_book, run_dir=self.exam.run_dir, exam_config=banner_cfg
        )
        self.panel.set_session_banner(banner)
        self.panel.set_phase(
            sess.phase,
            has_scorebook=has_book,
            can_resume=self.exam.can_resume_session(),
            current_text=current_text,
            next_text=next_text,
            starting=self.exam.awaiting_dual_start,
        )

    # ------------------------------------------------------------------ ExamView & ExamReviewHost
    def info(self, title: str, text: str) -> None:
        if self.is_open():
            self.panel.info(title, text)

    def error(self, title: str, text: str) -> None:
        if self.is_open():
            self.panel.error(title, text)

    def ask(self, title: str, text: str) -> bool:
        return bool(self.panel.ask(title, text)) if self.is_open() else False

    def set_phase(self, _text: str) -> None:
        self.sync_workspace()

    def set_status(self, text: str) -> None:
        self.panel.set_status(text)

    def set_present(self, text: str) -> None:
        self.panel.set_present(text.replace("占用：", "站位："))

    def set_announce(self, text: str) -> None:
        self.panel.set_announce(text)

    def set_roi(self, roi: tuple[float, float, float, float]) -> None:
        self.panel.set_roi(roi)

    def show_rows(self, rows: Sequence[ExamResultRow]) -> None:
        self.panel.set_rows(rows, has_scorebook=self.exam.scorebook is not None)

    def select_row(self, row_id: str) -> None:
        self.panel.select_row(row_id)

    def selected(self) -> tuple[str, str] | None:
        return self.panel.selected()

    def is_open(self) -> bool:
        return not self._exited and self.panel.is_open()

    def destroy(self) -> None:
        self._exited = True
        self.panel.close_dialogs()
        self.review.close_detail()
        self.host.set_preview_roi(editable=False, show_readonly=False)

    def scorebook(self) -> ExamScorebook | None:
        return self.exam.scorebook

    def run_dir(self) -> Path | None:
        return self.exam.run_dir

    def record_dir(self) -> Path:
        return self.host.exam_record_dir()

    def session_phase(self) -> str:
        return self.exam.session.phase

    def exam_config(self) -> ExamScoringConfig | Mapping[str, Any] | None:
        return self.exam.exam_config

    def is_alive(self) -> bool:
        return self.is_open() and not getattr(self.host.flags, "closing", False)

    def refresh_rows(self) -> None:
        self.exam.refresh_rows()

    def show_detail_page(self, model: Any, **kwargs: Any) -> None:
        self.host.show_detail_page(model, **kwargs)

    def show_preview_page(self) -> None:
        self.host.show_preview_page()

    def ask_export_excel(self, default_name: str, initial_dir: Path | None) -> str:
        return self.panel.ask_export_excel(default_name, initial_dir)

    def ask_export_html(self, default_name: str, initial_dir: Path | None) -> str:
        return self.panel.ask_export_html(default_name, initial_dir)

    def ask_export_batch_dir(self, initial_dir: Path | None) -> str:
        return self.panel.ask_export_batch_dir(initial_dir)
