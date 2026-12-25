# -*- coding: utf-8 -*-
"""共享检查项开关 + 可选扣分值配置控制器与弹窗测试（兼容无头 WSL 与真实 Tk）。"""

from __future__ import annotations

import math

import pytest

from core.evaluation import catalog_checks
from core.foundation import (
    EXAM_DEFAULT_DEDUCTION,
    EXAM_RULE_DEDUCTIONS,
    PRACTICE_DISABLED_CHECKS,
    PreferenceStore,
    load_practice_disabled_checks,
    save_practice_disabled_checks,
)

from apps.tk.controllers.exam_setup import ExamSetupController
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


def _track_pref_updates(monkeypatch: pytest.MonkeyPatch) -> list[dict[object, object]]:
    writes: list[dict[object, object]] = []
    orig_update = PreferenceStore.update

    def _spy_update(self: PreferenceStore, values: dict[object, object], **kwargs: object) -> None:
        writes.append(dict(values))
        return orig_update(self, values, **kwargs)

    monkeypatch.setattr(PreferenceStore, "update", _spy_update)
    return writes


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
    summary_practice = checks_summary_text(148, 149, show_deductions=False)
    assert "练习动作" in summary_practice and "考试" in summary_practice


def test_practice_checks_dialog_single_committer_headless(monkeypatch, headless_tk):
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
        writes = _track_pref_updates(monkeypatch)
        store = PreferenceStore()
        setup = ExamSetupController(store)

        # 练习模式：仅单次写盘保存 PRACTICE_DISABLED_CHECKS 并回调 0 参 on_saved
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
        writes.clear()
        assert dlg_p.save() is True
        assert len(writes) == 1
        assert list(writes[0].keys()) == [PRACTICE_DISABLED_CHECKS]
        assert practice_saved == [True]
        assert load_practice_disabled_checks() == (cid0,)
        assert not dlg_p.is_open()

        # 考试扣分模式（spy 提交者）：校验失败与成功均零预写，仅由外部提交者决定落盘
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
        assert dlg_e.vars[cid0].get() is False
        assert dlg_e.default_deduction_var is not None
        assert dlg_e.default_deduction_var.get() == "7.5"
        assert dlg_e.deduction_vars[cid1].get() == "12"
        assert dlg_e.deduction_vars[cid2].get() == ""

        writes.clear()
        dlg_e.default_deduction_var.set("-5")
        assert dlg_e.save() is False
        assert warnings and "大于或等于 0" in warnings[-1]
        assert dlg_e.is_open()
        assert captured_configs == []
        assert writes == []

        dlg_e.default_deduction_var.set("5")
        dlg_e.deduction_vars[cid2].set("abc")
        assert dlg_e.save() is False
        assert warnings and "格式无效" in warnings[-1]
        assert dlg_e.is_open()
        assert writes == []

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
        assert writes == []
        dlg_e.vars[cid1].set(True)

        dlg_e.clear_custom_deductions()
        assert dlg_e.deduction_vars[cid1].get() == ""
        assert dlg_e.deduction_vars[cid2].get() == ""
        dlg_e.deduction_vars[cid1].set("8.5")
        dlg_e.deduction_vars[cid2].set("0")
        dlg_e.vars[cid2].set(False)
        assert dlg_e.save() is True
        assert not dlg_e.is_open()
        assert captured_configs == [((cid0, cid2), 5.0, {cid1: 8.5, cid2: 0.0})]
        assert writes == []
        assert load_practice_disabled_checks() == (cid0,)

        # 接入真实 ExamSetupController.save_shared_rules_and_deductions：三键单次原子写盘
        writes.clear()
        dlg_real = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            stance="left",
            show_deductions=True,
            default_deduction=5.0,
            on_save_config=lambda d, dd, rm: setup.save_shared_rules_and_deductions(
                d, default_deduction=dd, rule_deductions=rm
            ),
        )
        dlg_real.vars[cid2].set(False)
        assert dlg_real.default_deduction_var is not None
        dlg_real.default_deduction_var.set("6.5")
        dlg_real.deduction_vars[cid1].set("9")
        assert dlg_real.save() is True
        assert len(writes) == 1
        assert set(writes[0].keys()) == {
            PRACTICE_DISABLED_CHECKS,
            EXAM_DEFAULT_DEDUCTION,
            EXAM_RULE_DEDUCTIONS,
        }
        assert store.get(PRACTICE_DISABLED_CHECKS) == (cid0, cid2)
        assert store.get(EXAM_DEFAULT_DEDUCTION) == pytest.approx(6.5)
        assert store.get(EXAM_RULE_DEDUCTIONS) == {cid1: 9.0}

        # 3 参 on_saved 兼容路径：零预写，仅把校验结果交给外部回调
        writes.clear()
        three_arg_calls: list[tuple] = []
        dlg_compat = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            default_deduction=DEFAULT_RULE_DEDUCTION,
            on_saved=lambda d, dd, rm: three_arg_calls.append((d, dd, rm)),
        )
        dlg_compat.enable_all()
        assert dlg_compat.save() is True
        assert writes == []
        assert three_arg_calls == [((), DEFAULT_RULE_DEDUCTION, {})]

        # 独立弹窗无外部提交者：单次原子写入三键
        writes.clear()
        solo_saved: list[bool] = []
        dlg_solo = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            default_deduction=4.5,
            on_saved=lambda: solo_saved.append(True),
        )
        dlg_solo.vars[cid1].set(False)
        dlg_solo.deduction_vars[cid1].set("7")
        assert dlg_solo.save() is True
        assert len(writes) == 1
        assert solo_saved == [True]
        assert set(writes[0].keys()) == {
            PRACTICE_DISABLED_CHECKS,
            EXAM_DEFAULT_DEDUCTION,
            EXAM_RULE_DEDUCTIONS,
        }
        assert store.get(EXAM_DEFAULT_DEDUCTION) == pytest.approx(4.5)
        assert store.get(EXAM_RULE_DEDUCTIONS) == {cid1: 7.0}

        # 回调抛 OSError / ValueError：零预写、零回滚写盘、保持弹窗与草稿打开
        save_practice_disabled_checks((cid0,))
        writes.clear()
        errors.clear()
        warnings.clear()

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
        assert writes == []
        assert errors and "磁盘已满" in errors[-1]
        assert load_practice_disabled_checks() == (cid0,)
        assert dlg_err.is_open()
        assert dlg_err.vars[cid1].get() is False
        dlg_err.close()

        dlg_val_err = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            on_save_config=_raise_val_err,
        )
        dlg_val_err.vars[cid2].set(False)
        assert dlg_val_err.save() is False
        assert writes == []
        assert warnings and "跨项校验失败" in warnings[-1]
        assert load_practice_disabled_checks() == (cid0,)
        assert dlg_val_err.is_open()
        dlg_val_err.close()

        # 零开启动作且提交失败：不弹「已保存」，错误明确透出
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
        assert writes == []
        assert load_practice_disabled_checks() == (cid0,)
        dlg_zero_err.close()

        # showinfo 期间关窗：单次提交已完成且不抛 TclError
        writes.clear()
        dlg_close_info = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            on_save_config=lambda d, dd, rm: setup.save_shared_rules_and_deductions(
                d, default_deduction=dd, rule_deductions=rm
            ),
        )
        dlg_close_info.vars[cid1].set(False)
        monkeypatch.setattr(
            dlg_mod.messagebox, "showinfo", lambda *_a, **_k: dlg_close_info.close()
        )
        assert dlg_close_info.save() is True
        assert len(writes) == 1 and not dlg_close_info.is_open()
        assert load_practice_disabled_checks() == (cid0, cid1)

        # 真实 PreferenceStore.update 抛 OSError：无局部落盘、弹窗保留且报错
        save_practice_disabled_checks((cid0,))
        before_bytes = store.path().read_bytes()
        errors.clear()
        infos.clear()

        def _disk_full(_self: PreferenceStore, _vals: dict[object, object], **_kw: object) -> None:
            raise OSError("只读介质")

        monkeypatch.setattr(PreferenceStore, "update", _disk_full)
        dlg_io_err = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            on_save_config=lambda d, dd, rm: setup.save_shared_rules_and_deductions(
                d, default_deduction=dd, rule_deductions=rm
            ),
        )
        dlg_io_err.vars[cid1].set(False)
        assert dlg_io_err.save() is False
        assert any("只读介质" in msg for msg in errors)
        assert infos == []
        assert dlg_io_err.is_open()
        assert store.path().read_bytes() == before_bytes
        dlg_io_err.close()

        # 取消/直接关窗不写盘
        dlg_cancel = dlg_mod.PracticeChecksDialog(
            headless_tk.widget(tcl_error=tcl_error),
            show_deductions=True,
            on_save_config=lambda *_a: pytest.fail("取消不应触发保存回调"),
        )
        dlg_cancel.vars[cid2].set(False)
        dlg_cancel.close()
        assert store.path().read_bytes() == before_bytes
