# -*- coding: utf-8 -*-
"""考试考前配置视图区：12 类动作多选、动态模板绑定、计分模式与权重联动、左右式、规则扣分入口、黄框 ROI 开关与可折叠节拍设置。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from tkinter import BooleanVar, DoubleVar, StringVar, filedialog, messagebox, ttk
from typing import Any

from core.evaluation import (
    ACTIONS,
    STANCES,
    ActionTemplateBinding,
    ExamScoringConfig,
)
from core.live import DEFAULT_ROI
from core.workflows import ExamSessionConfig

from apps.tk.controllers import shared_settings as ss
from apps.tk.controllers.exam_setup import (
    EXAM_SCORING_MODE_LABELS,
    TIMING_FIELD_SPECS,
    action_sequence_summary,
    template_requirement_summary,
    validate_template_file,
)
from apps.tk.controllers.practice_checks import count_catalog_enabled_checks
from apps.tk.views.widgets import CollapsibleSection, window_exists


class ExamSetupSection:
    """考试工作台的考前配置面板（支持考中一键锁控 ``set_config_locked``）。"""

    def __init__(
        self,
        parent: Any,
        *,
        root: Any = None,
        config: ExamScoringConfig | None = None,
        timing: ExamSessionConfig | None = None,
        roi: Sequence[float] | None = None,
    ) -> None:
        self.root = root if root is not None else parent
        self.frame = ttk.Frame(parent)
        self._config = config or ExamScoringConfig()
        self._templates: dict[str, ActionTemplateBinding] = dict(self._config.templates)
        self._locked = False
        self._roi_editing = False
        self._updating_weights = False
        self._sim_weight_baseline_text = ""
        self._rule_weight_baseline_text = ""
        self._binding_widgets: list[Any] = []
        self.binding_rows: dict[str, dict[str, Any]] = {}
        self.action_vars: dict[str, BooleanVar] = {}
        self.action_checks: dict[str, ttk.Checkbutton] = {}
        self.mode_radios: dict[str, ttk.Radiobutton] = {}
        self.stance_radios: dict[str, ttk.Radiobutton] = {}
        self.timing_vars: dict[str, StringVar] = {}
        self.timing_entries: dict[str, ttk.Entry] = {}
        self.roi_vars: list[StringVar] = []
        self.roi_entries: list[ttk.Entry] = []
        self._callbacks: dict[str, Any] = {}

        self.action_summary_var = StringVar(self.root, value="")
        self.scoring_mode_var = StringVar(self.root, value=self._config.scoring_mode)
        self.stance_var = StringVar(self.root, value=self._config.stance)
        self.sim_pct_var = StringVar(self.root, value="")
        self.rule_pct_var = StringVar(self.root, value="")
        self.weight_scale_var = DoubleVar(
            self.root, value=float(self._config.similarity_weight) * 100.0
        )
        self.weight_summary_var = StringVar(self.root, value="")
        self.template_hint_var = StringVar(self.root, value="")
        self.roi_summary_var = StringVar(self.root, value="")
        self.validation_var = StringVar(self.root, value="")

        self._build_actions_box()
        self._build_mode_stance_box()
        self._build_templates_box()
        self._build_tools_box()
        self._build_advanced_box(timing or ExamSessionConfig(), roi or DEFAULT_ROI)
        self.set_config(self._config)

    def _build_actions_box(self) -> None:
        box = ttk.Labelframe(self.frame, text="① 考题选择（可多选，支持单动作或连打）", padding=8)
        box.pack(fill="x", pady=(0, 6))
        top = ttk.Frame(box)
        top.pack(fill="x", pady=(0, 4))
        ttk.Label(
            top, textvariable=self.action_summary_var, foreground="#1E3A8A", wraplength=340
        ).pack(side="left", fill="x", expand=True)
        self.clear_actions_btn = ttk.Button(top, text="清空", width=5, command=self._clear_actions)
        self.clear_actions_btn.pack(side="right", padx=(6, 0))

        grid = ttk.Frame(box)
        grid.pack(fill="x")
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        for idx, (action_id, label) in enumerate(ACTIONS.items()):
            var = BooleanVar(self.root, value=action_id in self._config.actions)
            self.action_vars[action_id] = var
            chk = ttk.Checkbutton(grid, text=label, variable=var, command=self._on_actions_changed)
            chk.grid(row=idx // 2, column=idx % 2, sticky="w", padx=(0, 6), pady=1)
            self.action_checks[action_id] = chk

    def _add_radios(
        self,
        parent: ttk.Frame,
        caption: str,
        options: Mapping[str, str],
        var: StringVar,
        store: dict[str, ttk.Radiobutton],
        padx: tuple[int, int],
    ) -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(0 if caption == "计分模式：" else 6, 0))
        ttk.Label(row, text=caption).pack(side="left")
        for val, text in options.items():
            rb = ttk.Radiobutton(
                row, text=text, value=val, variable=var, command=self._on_mode_or_stance_changed
            )
            rb.pack(side="left", padx=padx)
            store[val] = rb

    def _build_mode_stance_box(self) -> None:
        box = ttk.Labelframe(self.frame, text="② 计分模式、权重与实战式", padding=8)
        box.pack(fill="x", pady=(0, 6))
        self._add_radios(
            box,
            "计分模式：",
            EXAM_SCORING_MODE_LABELS,
            self.scoring_mode_var,
            self.mode_radios,
            (4, 6),
        )

        w_row = ttk.Frame(box)
        w_row.pack(fill="x", pady=(6, 0))
        ttk.Label(w_row, text="相似度%").pack(side="left")
        self.sim_entry = ttk.Entry(w_row, textvariable=self.sim_pct_var, width=5)
        self.sim_entry.pack(side="left", padx=(2, 6))
        self.weight_scale = ttk.Scale(
            w_row,
            from_=0.0,
            to=100.0,
            orient="horizontal",
            variable=self.weight_scale_var,
            command=self._on_weight_scale,
        )
        self.weight_scale.pack(side="left", fill="x", expand=True, padx=4)
        ttk.Label(w_row, text="规则%").pack(side="left")
        self.rule_entry = ttk.Entry(w_row, textvariable=self.rule_pct_var, width=5)
        self.rule_entry.pack(side="left", padx=(2, 0))
        for entry, is_sim in ((self.sim_entry, True), (self.rule_entry, False)):
            for seq in ("<FocusOut>", "<Return>"):
                entry.bind(seq, lambda _e, s=is_sim: self._apply_weight_entry(is_sim=s))

        ttk.Label(
            box, textvariable=self.weight_summary_var, foreground="#475569", wraplength=400
        ).pack(anchor="w", pady=(3, 0))
        self._add_radios(box, "全场实战式：", STANCES, self.stance_var, self.stance_radios, (4, 8))

    def _build_templates_box(self) -> None:
        box = ttk.Labelframe(self.frame, text="③ 动作模板绑定（.npz）", padding=8)
        box.pack(fill="x", pady=(0, 6))
        self.template_hint_label = ttk.Label(
            box, textvariable=self.template_hint_var, foreground="#475569", wraplength=400
        )
        self.template_hint_label.pack(anchor="w", pady=(0, 4))
        self.bindings_container = ttk.Frame(box)
        self.bindings_container.pack(fill="x")

    def _build_tools_box(self) -> None:
        box = ttk.Frame(self.frame)
        box.pack(fill="x", pady=(0, 6))
        row1 = ttk.Frame(box)
        row1.pack(fill="x")
        self.rules_btn = ttk.Button(
            row1, text="规则与扣分设置…", command=lambda: self._invoke("on_open_rules")
        )
        self.rules_btn.pack(side="left", fill="x", expand=True)
        self.roi_toggle_btn = ttk.Button(row1, text="框选站位黄框", command=self.toggle_roi_edit)
        self.roi_toggle_btn.pack(side="left", padx=(6, 0))
        self.validate_btn = ttk.Button(
            row1, text="校验开考条件", command=self._handle_validate_click
        )
        self.validate_btn.pack(side="left", padx=(6, 0))
        ttk.Label(box, textvariable=self.roi_summary_var, foreground="#475569").pack(
            anchor="w", pady=(4, 0)
        )
        ttk.Label(box, textvariable=self.validation_var, foreground="#B45309", wraplength=420).pack(
            anchor="w", pady=(2, 0)
        )

    def _build_advanced_box(self, timing: ExamSessionConfig, roi: Sequence[float]) -> None:
        self.advanced_section = CollapsibleSection(self.frame, "高级节拍与站位 ROI 设置", False)
        self.advanced_section.pack_header(fill="x", pady=(0, 4))
        body = self.advanced_section.content
        for spec in TIMING_FIELD_SPECS:
            row = ttk.Frame(body)
            row.pack(fill="x", pady=1)
            ttk.Label(row, text=spec.label, width=20, anchor="w").pack(side="left")
            var = StringVar(self.root, value=ss.format_timing_input(getattr(timing, spec.attr)))
            entry = ttk.Entry(row, textvariable=var, width=10)
            entry.pack(side="right")
            self.timing_vars[spec.attr] = var
            self.timing_entries[spec.attr] = entry

        roi_row = ttk.Frame(body)
        roi_row.pack(fill="x", pady=(6, 4))
        ttk.Label(roi_row, text="黄框 ROI：").pack(side="left")
        for idx, axis in enumerate(ss.ROI_AXIS_LABELS):
            ttk.Label(roi_row, text=axis).pack(side="left", padx=(4, 1))
            rvar = StringVar(self.root, value=ss.format_roi_input(float(roi[idx])))
            rentry = ttk.Entry(roi_row, textvariable=rvar, width=6)
            rentry.pack(side="left", padx=(0, 4))
            self.roi_vars.append(rvar)
            self.roi_entries.append(rentry)

        btn_row = ttk.Frame(body)
        btn_row.pack(fill="x", pady=(2, 0))
        self.apply_advanced_btn = ttk.Button(
            btn_row, text="保存高级参数", command=self._handle_apply_advanced
        )
        self.apply_advanced_btn.pack(side="left")
        self.reset_timing_btn = ttk.Button(
            btn_row, text="恢复默认节拍", command=self._handle_reset_timing
        )
        self.reset_timing_btn.pack(side="left", padx=(6, 0))
        self.set_roi(roi)

    def connect(self, **callbacks: Callable[..., Any] | None) -> None:
        """注册设置区回调（支持 ``on_config_changed``/``on_bind_template``/``on_clear_template``/``on_open_rules``/``on_toggle_roi``/``on_apply_advanced``/``on_reset_timing``/``on_validate``）。"""
        self._callbacks.update({k: v for k, v in callbacks.items() if v is not None})

    def _invoke(self, name: str, *args: Any) -> Any:
        cb = self._callbacks.get(name)
        return cb(*args) if cb is not None else None

    def is_open(self) -> bool:
        return window_exists(self.root)

    def selected_actions(self) -> tuple[str, ...]:
        return tuple(act for act in ACTIONS if self.action_vars[act].get())

    def get_config(self) -> ExamScoringConfig:
        """读取当前界面的完整考试评分配置快照。"""
        sim_w, rule_w = ss.resolve_config_weights(
            self.sim_pct_var.get(),
            self._sim_weight_baseline_text,
            self._config.similarity_weight,
            self._config.rule_weight,
        )
        return ExamScoringConfig(
            actions=self.selected_actions(),
            stance=self.stance_var.get() or "left",
            scoring_mode=(self.scoring_mode_var.get() or "hybrid"),  # type: ignore[arg-type]
            similarity_weight=sim_w,
            rule_weight=rule_w,
            default_deduction=self._config.default_deduction,
            rule_deductions=dict(self._config.rule_deductions),
            disabled_checks=tuple(self._config.disabled_checks),
            templates=dict(self._templates),
        )

    def _weight_pct_from_config(self, cfg: ExamScoringConfig) -> float:
        sw = ss.parse_finite_float(cfg.similarity_weight)
        rw = ss.parse_finite_float(cfg.rule_weight)
        total_w = (sw if sw is not None else 0.0) + (rw if rw is not None else 0.0)
        return ((sw / total_w) if (sw is not None and total_w > 0.0) else 0.4) * 100.0

    def sync_committed_config(self, cfg: ExamScoringConfig) -> None:
        """同步已提交配置快照与双权重基线，并在权重显示漂移时联动刷新控件。"""
        self._config, self._templates = cfg, dict(cfg.templates)
        pct = max(0.0, min(100.0, self._weight_pct_from_config(cfg)))
        sim_txt, rule_txt = ss.format_percent_input(pct), ss.format_percent_input(100.0 - pct)
        self._sim_weight_baseline_text, self._rule_weight_baseline_text = sim_txt, rule_txt
        cur_sim, cur_rule = self.sim_pct_var.get(), self.rule_pct_var.get()
        scale = ss.parse_finite_float(self.weight_scale_var.get())
        if ss.parse_finite_float(cur_sim) is not None and (
            (cur_sim, cur_rule) != (sim_txt, rule_txt) or scale is None or abs(scale - pct) > 1e-9
        ):
            self._sync_weight_vars(pct)

    def set_config(self, cfg: ExamScoringConfig) -> None:
        """从配置对象刷新全部考前配置控件。"""
        self._config = cfg
        self._templates = dict(cfg.templates)
        for act, var in self.action_vars.items():
            var.set(act in cfg.actions)
        self.scoring_mode_var.set(cfg.scoring_mode)
        self.stance_var.set(cfg.stance)
        self._sync_weight_vars(self._weight_pct_from_config(cfg))
        self._sim_weight_baseline_text = self.sim_pct_var.get().strip()
        self._rule_weight_baseline_text = self.rule_pct_var.get().strip()
        self.set_rules_summary(cfg.disabled_checks, cfg.default_deduction, cfg.rule_deductions)
        self._refresh_action_and_template_views()
        self._sync_weight_widget_states()

    def set_rules_summary(
        self,
        disabled_ids: Sequence[str],
        default_deduction: float,
        rule_deductions: Mapping[str, float],
    ) -> None:
        self._config = replace(
            self._config,
            disabled_checks=tuple(disabled_ids),
            default_deduction=float(default_deduction),
            rule_deductions=dict(rule_deductions),
        )
        enabled, total = count_catalog_enabled_checks(disabled_ids)
        extra = f" · {len(rule_deductions)}项自定义" if rule_deductions else ""
        self.rules_btn.configure(
            text=f"规则与扣分（开 {enabled}/{total} · 默认扣{ss.format_deduction_input(default_deduction)}分{extra}）…"
        )

    def set_timing(self, timing: ExamSessionConfig) -> None:
        for spec in TIMING_FIELD_SPECS:
            self.timing_vars[spec.attr].set(ss.format_timing_input(getattr(timing, spec.attr)))

    def get_timing_raw(self) -> dict[str, str]:
        return {attr: var.get().strip() for attr, var in self.timing_vars.items()}

    def set_roi(self, roi: Sequence[float]) -> None:
        for idx, var in enumerate(self.roi_vars):
            var.set(ss.format_roi_input(float(roi[idx])))
        self.roi_summary_var.set(f"站位黄框：{ss.format_roi_summary(roi)}")

    def get_roi_raw(self) -> tuple[str, ...]:
        return tuple(var.get().strip() for var in self.roi_vars)

    def set_roi_editing(self, editing: bool, *, notify: bool = False) -> None:
        self._roi_editing = bool(editing)
        self.roi_toggle_btn.configure(text="完成黄框框选" if self._roi_editing else "框选站位黄框")
        if notify:
            self._invoke("on_toggle_roi", self._roi_editing)

    def toggle_roi_edit(self) -> None:
        if not self._locked:
            self.set_roi_editing(not self._roi_editing, notify=True)

    def set_config_locked(self, locked: bool) -> None:
        """考中一次性锁定或解锁全部考前配置控件；锁定时自动退出黄框编辑态。"""
        self._locked = bool(locked)
        if self._locked and self._roi_editing:
            self.set_roi_editing(False, notify=True)
        state = "disabled" if self._locked else "normal"
        row_btns = [
            info[k]
            for info in self.binding_rows.values()
            for k in ("front_btn", "front_clear_btn", "side_btn", "side_clear_btn")
        ]
        for widget in (
            self.clear_actions_btn,
            self.rules_btn,
            self.roi_toggle_btn,
            self.validate_btn,
            self.apply_advanced_btn,
            self.reset_timing_btn,
            *self.action_checks.values(),
            *self.mode_radios.values(),
            *self.stance_radios.values(),
            *self.timing_entries.values(),
            *self.roi_entries,
            *row_btns,
        ):
            widget.configure(state=state)
        self._sync_weight_widget_states()

    def _apply_local_template(self, action: str, view: str, path: Path | None) -> None:
        prev = self._templates.get(action, ActionTemplateBinding(action))
        nf = path if view == "front" else prev.front_template
        ns = path if view == "side" else prev.side_template
        if nf is None and ns is None:
            self._templates.pop(action, None)
        else:
            self._templates[action] = ActionTemplateBinding(action, nf, ns)
        self._refresh_action_and_template_views()
        self._emit_config_changed()

    def bind_template_path(self, action: str, view: str, path: Path | str) -> bool:
        """校验并更新指定动作的正/侧模板绑定；锁定或失败返回 False。"""
        if self._locked or action not in ACTIONS or view not in ("front", "side"):
            return False
        if "on_bind_template" in self._callbacks:
            result = self._invoke("on_bind_template", action, view, Path(path))
            return True if result is None else bool(result)
        try:
            valid = validate_template_file(path)
        except ValueError as exc:
            if self.is_open():
                messagebox.showerror("模板无效", str(exc), parent=self.root)
            return False
        self._apply_local_template(action, view, valid)
        return True

    def clear_template_binding(self, action: str, view: str) -> None:
        if self._locked or action not in ACTIONS or view not in ("front", "side"):
            return
        if "on_clear_template" in self._callbacks:
            self._invoke("on_clear_template", action, view)
            return
        self._apply_local_template(action, view, None)

    def _clear_actions(self) -> None:
        if self._locked:
            return
        for var in self.action_vars.values():
            var.set(False)
        self._on_actions_changed()

    def _on_actions_changed(self) -> None:
        self._refresh_action_and_template_views()
        self._emit_config_changed()

    def _on_mode_or_stance_changed(self) -> None:
        self._refresh_action_and_template_views()
        self._sync_weight_widget_states()
        self._emit_config_changed()

    def _sync_weight_vars(self, sim_pct: float) -> None:
        self._updating_weights = True
        try:
            numeric = ss.parse_finite_float(sim_pct)
            if numeric is None:
                numeric = float(self._config.similarity_weight) * 100.0
            clamped = max(0.0, min(100.0, numeric))
            self.sim_pct_var.set(ss.format_percent_input(clamped))
            self.rule_pct_var.set(ss.format_percent_input(100.0 - clamped))
            self.weight_scale_var.set(clamped)
            self._refresh_weight_summary()
        finally:
            self._updating_weights = False

    def _refresh_weight_summary(self) -> None:
        mode = self.scoring_mode_var.get() or "hybrid"
        if mode == "rules_only":
            self.weight_summary_var.set("当前为纯规则扣分（规则分 100%，不计算模板相似度）")
        elif mode == "template_only":
            self.weight_summary_var.set("当前为仅模板打分（模板相似度 100%，不扣规则分）")
        else:
            self.weight_summary_var.set(
                f"当前权重：相似度 {self.sim_pct_var.get()}% + 规则 {self.rule_pct_var.get()}% = 100%"
            )

    def _sync_weight_widget_states(self) -> None:
        mode = self.scoring_mode_var.get() or "hybrid"
        state = "normal" if (not self._locked and mode == "hybrid") else "disabled"
        for widget in (self.sim_entry, self.rule_entry, self.weight_scale):
            widget.configure(state=state)
        self._refresh_weight_summary()

    def _apply_weight_pct(self, raw: object, *, is_sim: bool) -> None:
        numeric = ss.parse_finite_float(raw)
        if numeric is None:
            base = (
                ss.parse_finite_float(self._sim_weight_baseline_text)
                if self._sim_weight_baseline_text
                else None
            )
            self._sync_weight_vars(self.weight_scale_var.get() if base is None else base)
            return
        self._sim_weight_baseline_text = ""
        self._rule_weight_baseline_text = ""
        pct = numeric if is_sim else (100.0 - max(0.0, min(100.0, numeric)))
        self._sync_weight_vars(pct)
        self._emit_config_changed()

    def set_similarity_percent(self, sim_pct: float) -> None:
        """程序/滑块更新相似度百分比并联动规则占比保持和为 100%。"""
        self._apply_weight_pct(sim_pct, is_sim=True)

    def set_rule_percent(self, rule_pct: float) -> None:
        """程序/输入框更新规则百分比并联动相似度占比保持和为 100%。"""
        self._apply_weight_pct(rule_pct, is_sim=False)

    def _on_weight_scale(self, value: str) -> None:
        numeric = ss.parse_finite_float(value)
        if not self._updating_weights and not self._locked and numeric is not None:
            self.set_similarity_percent(round(numeric))

    def _apply_weight_entry(self, *, is_sim: bool) -> None:
        if self._updating_weights or self._locked:
            return
        raw = (self.sim_pct_var if is_sim else self.rule_pct_var).get().strip()
        baseline = self._sim_weight_baseline_text if is_sim else self._rule_weight_baseline_text
        if baseline and raw == baseline:
            return
        self._apply_weight_pct(raw, is_sim=is_sim)

    def _refresh_action_and_template_views(self) -> None:
        actions = self.selected_actions()
        mode = self.scoring_mode_var.get() or "hybrid"
        self.action_summary_var.set(action_sequence_summary(actions))
        needs_tpl, hint = template_requirement_summary(actions, mode)
        self.template_hint_var.set(hint)
        self.template_hint_label.configure(
            foreground="#0F766E" if (actions and not needs_tpl) else "#475569"
        )
        self._rebuild_binding_rows(actions)

    def _rebuild_binding_rows(self, actions: Sequence[str]) -> None:
        for widget in self._binding_widgets:
            widget.destroy()
        self._binding_widgets.clear()
        self.binding_rows.clear()
        if not actions:
            lbl = ttk.Label(
                self.bindings_container,
                text="勾选动作后，此处将显示对应的正/侧模板绑定项。",
                foreground="#64748B",
            )
            lbl.pack(anchor="w")
            self._binding_widgets.append(lbl)
            return
        btn_state = "disabled" if self._locked else "normal"
        for act in actions:
            binding = self._templates.get(act, ActionTemplateBinding(act))
            card = ttk.Frame(self.bindings_container)
            card.pack(fill="x", pady=(2, 4))
            self._binding_widgets.append(card)
            ttk.Label(card, text=ACTIONS.get(act, act), foreground="#1E293B", anchor="w").pack(
                fill="x"
            )
            row = ttk.Frame(card)
            row.pack(fill="x", pady=(1, 0))
            row.columnconfigure(0, weight=1)
            row.columnconfigure(3, weight=1)
            info: dict[str, Any] = {}
            views = (
                ("front", "正", "正面…", binding.front_template),
                ("side", "侧", "侧面…", binding.side_template),
            )
            for col_offset, (view, prefix, btn_lbl, path_val) in enumerate(views):
                base = col_offset * 3
                var = StringVar(
                    self.root, value=f"{prefix}:{path_val.name if path_val else '未绑定'}"
                )
                ttk.Label(row, textvariable=var, width=8, anchor="w", foreground="#334155").grid(
                    row=0, column=base, sticky="ew", padx=(0 if col_offset == 0 else 4, 2)
                )
                pick_btn = ttk.Button(
                    row,
                    text=btn_lbl,
                    width=5,
                    state=btn_state,
                    command=lambda a=act, v=view: self._pick_template(a, v),
                )
                pick_btn.grid(row=0, column=base + 1, padx=1)
                clr_btn = ttk.Button(
                    row,
                    text="清",
                    width=2,
                    state=btn_state,
                    command=lambda a=act, v=view: self.clear_template_binding(a, v),
                )
                clr_btn.grid(row=0, column=base + 2)
                info.update(
                    {f"{view}_var": var, f"{view}_btn": pick_btn, f"{view}_clear_btn": clr_btn}
                )
            self.binding_rows[act] = info

    def _pick_template(self, action: str, view: str) -> None:
        if self._locked or not self.is_open():
            return
        title = f"选择「{ACTIONS.get(action, action)}」{'正面' if view == 'front' else '侧面'}模板"
        chosen = filedialog.askopenfilename(
            title=title,
            filetypes=[("模板文件", "*.npz"), ("所有文件", "*.*")],
            parent=self.root,
        )
        if chosen and self.is_open() and not self._locked:
            self.bind_template_path(action, view, chosen)

    def _handle_apply_advanced(self) -> None:
        if not self._locked:
            self._invoke("on_apply_advanced", self.get_timing_raw(), self.get_roi_raw())

    def _handle_reset_timing(self) -> None:
        if self._locked:
            return
        if "on_reset_timing" in self._callbacks:
            self._invoke("on_reset_timing")
        else:
            self.set_timing(ExamSessionConfig())

    def _handle_validate_click(self) -> None:
        if "on_validate" not in self._callbacks:
            return
        errors = self._invoke("on_validate", self.get_config()) or []
        self.validation_var.set(
            "配置待完善：" + errors[0] if errors else "配置校验通过：满足开考条件。"
        )

    def _emit_config_changed(self) -> None:
        self.validation_var.set("")
        self._invoke("on_config_changed", self.get_config())
