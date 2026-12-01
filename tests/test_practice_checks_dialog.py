# -*- coding: utf-8 -*-
"""共享检查项开关 + 可选扣分值配置控制器与弹窗测试（兼容无头 WSL 与真实 Tk）。"""

from __future__ import annotations

import math

import pytest

from core.evaluation import catalog_checks
from core.foundation import load_practice_disabled_checks, save_practice_disabled_checks

from apps.tk.controllers.practice_checks import (
    DEFAULT_RULE_DEDUCTION,
    build_checks_save_payload,
    checks_summary_text,
    effective_rule_deduction,
    format_deduction_input,
    normalize_rule_deductions,
    parse_deduction_value,
    validate_deduction_config,
)


def test_parse_and_validate_deduction_helpers():
    assert parse_deduction_value("5") == 5.0
    assert parse_deduction_value(" 2.5 ") == 2.5
    assert parse_deduction_value("0") == 0.0
    assert parse_deduction_value("-0") == 0.0
    assert parse_deduction_value("", allow_blank=True) is None
    assert parse_deduction_value(None, allow_blank=True) is None

    for bad in ("", "   ", None, True, False, -1, "-0.5", "abc", math.nan, math.inf):
        with pytest.raises(ValueError):
            parse_deduction_value(bad, allow_blank=False)

    with pytest.raises(ValueError):
        parse_deduction_value("-3", allow_blank=True)

    assert format_deduction_input(None) == ""
    assert format_deduction_input(5.0) == "5"
    assert format_deduction_input(2.5) == "2.5"
    assert format_deduction_input(0.0) == "0"


def test_validate_deduction_config_and_save_payload():
    all_ids = [item["id"] for item in catalog_checks("left")]
    cid_a, cid_b = all_ids[0], all_ids[1]

    default_val, overrides = validate_deduction_config(
        "6.5",
        {cid_a: "10", cid_b: "   ", "unknown:id": "99"},
        valid_ids=all_ids,
        labels_by_id={cid_a: "规则甲"},
    )
    assert default_val == 6.5
    assert overrides == {cid_a: 10.0}
    assert effective_rule_deduction(cid_a, default_val, overrides) == 10.0
    assert effective_rule_deduction(cid_b, default_val, overrides) == 6.5

    # 单项含负数时报错并指明规则名
    with pytest.raises(ValueError, match="规则甲"):
        validate_deduction_config(
            "5",
            {cid_a: "-2"},
            valid_ids=all_ids,
            labels_by_id={cid_a: "规则甲"},
        )

    cleaned = normalize_rule_deductions({cid_a: 8.0, cid_b: -1.0, "stale": 3.0}, valid_ids=all_ids)
    assert cleaned == {cid_a: 8.0}

    disabled, d_val, d_map = build_checks_save_payload(
        all_ids,
        all_ids[1:],
        default_deduction="4",
        rule_deductions={cid_b: "0", cid_a: ""},
    )
    assert disabled == (cid_a,)
    assert d_val == 4.0
    assert d_map == {cid_b: 0.0}
    assert "留空用默认扣分" in checks_summary_text(148, 149, show_deductions=True)
    assert "练习动作" in checks_summary_text(148, 149, show_deductions=False)


def test_practice_checks_dialog_practice_vs_exam_deductions_headless(monkeypatch, headless_tk):
    with headless_tk.modules("apps.tk.views.practice_checks_dialog", "apps.tk.views.widgets") as (
        (dlg_mod, widgets_mod),
        tcl_error,
    ):
        headless_tk.patch_widgets(dlg_mod, widgets_mod, tcl_error=tcl_error)
        warnings: list[str] = []
        errors: list[str] = []
        infos: list[str] = []
        monkeypatch.setattr(
            dlg_mod.messagebox, "showwarning", lambda _t, m, **_k: warnings.append(m)
        )
        monkeypatch.setattr(dlg_mod.messagebox, "showerror", lambda _t, m, **_k: errors.append(m))
        monkeypatch.setattr(dlg_mod.messagebox, "showinfo", lambda _t, m, **_k: infos.append(m))

        # 1) 练习模式向下兼容：不建扣分输入框，0 参 on_saved 正常回调
        practice_saved: list[bool] = []
        dlg_p = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            stance="left",
            on_saved=lambda: practice_saved.append(True),
        )
        assert dlg_p.show_deductions is False
        assert dlg_p.default_deduction_var is None
        assert dlg_p.deduction_vars == {}
        cid0 = dlg_p.groups[0].items[0]["id"]
        dlg_p.vars[cid0].set(False)
        assert dlg_p.save() is True
        assert practice_saved == [True]
        assert load_practice_disabled_checks() == (cid0,)
        assert not dlg_p.is_open()

        # 2) 考试扣分模式：预填共享禁用列表与已有扣分，拦截负数且不破坏已保存禁用列表
        all_ids = [item["id"] for item in catalog_checks("left")]
        cid1, cid2 = all_ids[1], all_ids[2]
        captured_configs: list[tuple[tuple[str, ...], float, dict[str, float]]] = []
        dlg_e = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            stance="left",
            show_deductions=True,
            default_deduction=7.5,
            rule_deductions={cid1: 12.0},
            on_save_config=lambda d, dd, rm: captured_configs.append((d, dd, rm)),
        )
        assert dlg_e.show_deductions is True
        assert dlg_e.vars[cid0].get() is False  # 沿用共享禁用列表
        assert dlg_e.default_deduction_var is not None
        assert dlg_e.default_deduction_var.get() == "7.5"
        assert dlg_e.deduction_vars[cid1].get() == "12"
        assert dlg_e.deduction_vars[cid2].get() == ""

        # 默认扣分为负数时阻止保存并保留窗口与旧偏好
        dlg_e.default_deduction_var.set("-5")
        assert dlg_e.save() is False
        assert warnings and "大于或等于 0" in warnings[-1]
        assert dlg_e.is_open()
        assert captured_configs == []

        # 单项扣分非法字符时阻止保存
        dlg_e.default_deduction_var.set("5")
        dlg_e.deduction_vars[cid2].set("abc")
        assert dlg_e.save() is False
        assert warnings and "格式无效" in warnings[-1]
        assert dlg_e.is_open()

        # 扣分超过 100 分上限时阻止保存，不抛未捕获异常且不破坏共享禁用列表
        save_practice_disabled_checks((cid0,))
        dlg_e.deduction_vars[cid2].set("")
        dlg_e.default_deduction_var.set("150")
        dlg_e.vars[cid1].set(False)
        assert dlg_e.save() is False
        assert warnings and "0～100" in warnings[-1]
        assert load_practice_disabled_checks() == (cid0,)
        assert dlg_e.is_open()
        dlg_e.default_deduction_var.set("5")
        dlg_e.deduction_vars[cid2].set("120")
        assert dlg_e.save() is False
        assert "0～100" in warnings[-1]
        assert load_practice_disabled_checks() == (cid0,)
        dlg_e.vars[cid1].set(True)

        # 清空单项扣分并重新输入合法值后保存成功
        dlg_e.clear_custom_deductions()
        assert dlg_e.deduction_vars[cid1].get() == ""
        assert dlg_e.deduction_vars[cid2].get() == ""
        dlg_e.deduction_vars[cid1].set("8.5")
        dlg_e.deduction_vars[cid2].set("0")
        dlg_e.vars[cid2].set(False)
        assert dlg_e.save() is True
        assert not dlg_e.is_open()
        assert captured_configs == [((cid0, cid2), 5.0, {cid1: 8.5, cid2: 0.0})]
        assert load_practice_disabled_checks() == (cid0, cid2)

        # 3) 兼容仅传 3 参数 on_saved(disabled, default, map) 的调用方式
        three_arg_calls: list[tuple] = []
        dlg_compat = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            default_deduction=DEFAULT_RULE_DEDUCTION,
            on_saved=lambda d, dd, rm: three_arg_calls.append((d, dd, rm)),
        )
        dlg_compat.enable_all()
        assert dlg_compat.save() is True
        assert three_arg_calls == [((), DEFAULT_RULE_DEDUCTION, {})]

        # 4) 回调写盘抛出 OSError / ValueError 时报错/警告并自动回滚禁用列表、保持对话框打开
        save_practice_disabled_checks((cid0,))

        def _raise_os_err(*_a):
            raise OSError("磁盘已满")

        def _raise_val_err(*_a):
            raise ValueError("跨项校验失败")

        dlg_err = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            on_save_config=_raise_os_err,
        )
        dlg_err.vars[cid1].set(False)
        assert dlg_err.save() is False
        assert errors and "磁盘已满" in errors[-1]
        assert load_practice_disabled_checks() == (cid0,)
        assert dlg_err.is_open()
        dlg_err.close()

        dlg_val_err = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            on_save_config=_raise_val_err,
        )
        dlg_val_err.vars[cid2].set(False)
        assert dlg_val_err.save() is False
        assert warnings and "跨项校验失败" in warnings[-1]
        assert load_practice_disabled_checks() == (cid0,)
        assert dlg_val_err.is_open()
        dlg_val_err.close()

        # 5) [P1-27] 零开启+扣分回调 OSError：先回调失败并回滚再不弹「已保存」；弹窗期关窗一致落盘；回滚失败弹告警；取消零落盘
        monkeypatch.setattr(dlg_mod, "zero_enabled_actions", lambda _s: ["实战式"])
        infos.clear()
        errors.clear()
        dlg_zero_err = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            on_save_config=_raise_os_err,
        )
        dlg_zero_err.vars[cid1].set(False)
        assert dlg_zero_err.save() is False
        assert infos == [] and any("磁盘已满" in msg for msg in errors)
        assert load_practice_disabled_checks() == (cid0,)
        dlg_zero_err.close()

        # showinfo 期间关窗：保存与扣分回调均已完成、不丢不抛 TclError
        after_close_saved: list[tuple] = []
        dlg_close_info = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            on_save_config=lambda d, dd, rm: after_close_saved.append((d, dd, rm)),
        )
        dlg_close_info.vars[cid1].set(False)
        monkeypatch.setattr(
            dlg_mod.messagebox, "showinfo", lambda *_a, **_k: dlg_close_info.close()
        )
        assert dlg_close_info.save() is True
        assert len(after_close_saved) == 1 and not dlg_close_info.is_open()
        assert load_practice_disabled_checks() == (cid0, cid1)

        # 回滚本身抛 OSError 时明确弹错而非静默吞错
        errors.clear()
        save_practice_disabled_checks((cid0,))
        dlg_rb_err = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            on_save_config=_raise_os_err,
        )
        orig_save = dlg_mod.save_practice_disabled_checks

        def _fail_rollback(_ids):
            raise OSError("只读介质")

        monkeypatch.setattr(dlg_mod, "save_practice_disabled_checks", _fail_rollback)
        dlg_rb_err.vars[cid1].set(False)
        assert dlg_rb_err.save() is False
        assert any("只读介质" in msg for msg in errors)
        dlg_rb_err.close()

        # 取消/直接关窗不写盘
        monkeypatch.setattr(dlg_mod, "save_practice_disabled_checks", orig_save)
        orig_save((cid0,))
        dlg_cancel = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            on_save_config=lambda *_a: pytest.fail("取消不应触发保存回调"),
        )
        dlg_cancel.vars[cid2].set(False)
        dlg_cancel.close()
        assert load_practice_disabled_checks() == (cid0,)
