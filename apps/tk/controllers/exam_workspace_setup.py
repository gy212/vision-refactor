# -*- coding: utf-8 -*-
"""考试工作台考前配置与共享设置编排：单提交者原子保存、开考前只读同步 ROI 与黄框拖拽回滚（无 ``tkinter`` 依赖）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from core.evaluation import ExamScoringConfig

from apps.tk.controllers import exam_rules as rules
from apps.tk.controllers.session_config import save_shared_roi
from apps.tk.controllers.shared_settings import RoiNorm, format_roi_summary

_T = TypeVar("_T")


class ExamWorkspaceSetupActions:
    """承接考试工作台的考前配置、共享规则弹窗、站位黄框拖拽、高级参数保存与开考只读同步。"""

    def __init__(
        self,
        workspace: Any,
        *,
        is_editable: Callable[[], bool],
        apply_roi: Callable[[RoiNorm], None],
        resolve_exam_config: Callable[[], ExamScoringConfig],
    ) -> None:
        self.workspace = workspace
        self._is_editable = is_editable
        self._apply_roi = apply_roi
        self._resolve_exam_config = resolve_exam_config

    def _run_save(self, title: str, action: Callable[[], _T]) -> _T | None:
        try:
            return action()
        except (ValueError, OSError) as exc:
            self.workspace.error(title, str(exc))
            return None

    def on_config_changed(self, cfg: ExamScoringConfig) -> None:
        if self._is_editable():
            self._run_save(
                "配置保存失败", lambda: self.workspace.setup.save_config(cfg, strict=True)
            )

    def on_bind_template(self, action: str, view: str, path: Path) -> bool:
        if not self._is_editable():
            return False
        updated = self._run_save(
            "模板无效", lambda: self.workspace.setup.bind_template(action, view, path)
        )
        if updated is None:
            return False
        self.workspace.panel.set_config(updated)
        self.workspace.panel.set_status("动作模板已绑定并校验通过")
        return True

    def on_clear_template(self, action: str, view: str) -> None:
        if not self._is_editable():
            return
        updated = self._run_save(
            "清除模板失败", lambda: self.workspace.setup.clear_template(action, view)
        )
        if updated is not None:
            self.workspace.panel.set_config(updated)

    def on_open_rules(self) -> None:
        if not self._is_editable():
            return
        cfg = self.workspace.setup.load_config()
        self.workspace.panel.open_rules_dialog(
            stance=cfg.stance,
            default_deduction=cfg.default_deduction,
            rule_deductions=cfg.rule_deductions,
            on_save_config=self.on_rules_saved,
            disabled_checks=cfg.disabled_checks,
        )

    def on_rules_saved(
        self,
        disabled_ids: tuple[str, ...],
        default_deduction: float,
        rule_deductions: Mapping[str, float],
    ) -> None:
        """共享规则与扣分唯一提交者：锁定期间拒写，落盘异常原样上抛给弹窗保草稿。"""
        if not self._is_editable():
            raise ValueError("当前场次配置已锁定，无法修改共享规则设置")
        updated = self.workspace.setup.save_shared_rules_and_deductions(
            disabled_ids,
            default_deduction=default_deduction,
            rule_deductions=rule_deductions,
        )
        self.workspace.panel.set_rules_summary(
            updated.disabled_checks, updated.default_deduction, updated.rule_deductions
        )
        self.workspace.host.on_shared_rules_saved()
        self.workspace.panel.set_status("已保存共享规则开关与扣分配置")

    def on_toggle_roi(self, editing: bool) -> None:
        if editing and not self._is_editable():
            return
        roi = self.workspace.setup.load_roi()
        self.workspace.host.set_preview_roi(
            editable=bool(editing),
            roi=roi,
            on_change=self.on_preview_roi_changed,
            show_readonly=True,
        )

    def on_preview_roi_changed(self, roi_norm: RoiNorm) -> None:
        if not self._is_editable():
            return
        setup = self.workspace.setup
        host = self.workspace.host
        exam = self.workspace.exam
        try:
            saved = save_shared_roi(
                roi_norm,
                controls=host.controls,
                rotate=host.exam_primary_rotation(),
                store=setup.store,
            )
        except (ValueError, OSError) as exc:
            host.set_preview_roi(
                editable=True,
                roi=exam.roi,
                on_change=self.on_preview_roi_changed,
                show_readonly=True,
            )
            self.workspace.error("站位黄框保存失败", str(exc))
            return
        exam.roi = saved
        self.workspace.panel.set_roi(saved)
        self.workspace.panel.set_status(f"站位黄框已更新：{format_roi_summary(saved)}")

    def on_apply_advanced(
        self, raw_timing: Mapping[str, object], raw_roi: Sequence[object]
    ) -> None:
        """先整组校验再单次原子写盘；失败时不改运行态也不重置面板未提交草稿。"""
        if not self._is_editable():
            return
        draft = self._run_save(
            "高级参数无效",
            lambda: self.workspace.setup.save_advanced(
                raw_timing, raw_roi, rotate=self.workspace.host.exam_primary_rotation()
            ),
        )
        if draft is None:
            return
        self.workspace.exam.apply_timing_config(draft.timing)
        self.workspace.panel.set_timing(draft.timing)
        self._apply_roi(draft.roi)
        self.workspace.host.set_preview_roi(editable=False, roi=draft.roi, show_readonly=True)
        self.workspace.panel.set_status("高级节拍与站位 ROI 参数已保存")

    def on_reset_timing(self) -> None:
        if not self._is_editable():
            return
        timing = self._run_save("恢复默认节拍失败", self.workspace.setup.reset_timing)
        if timing is None:
            return
        self.workspace.exam.apply_timing_config(timing)
        self.workspace.panel.set_timing(timing)
        self.workspace.panel.set_status("已恢复默认高级节拍参数")

    def on_validate(self, cfg: ExamScoringConfig) -> list[str]:
        if self._is_editable():
            try:
                saved = self.workspace.setup.save_config(cfg, strict=True)
            except (ValueError, OSError) as exc:
                return [str(exc)]
        else:
            saved = self._resolve_exam_config()
        return rules.collect_start_validation_errors(
            self.workspace.host,
            self.workspace.exam.session,
            saved,
            can_resume=self.workspace.exam.can_resume_session(),
        )

    def prepare_roi_for_start(self) -> bool:
        """开考/重考前只读同步已保存的高精度站位 ROI（零写盘，不抹掉未提交表单草稿）。"""
        roi = self.workspace.setup.load_roi()
        self.workspace.exam.roi = roi
        self.workspace.host.controls.set_roi(roi)
        return True
