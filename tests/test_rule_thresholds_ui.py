# -*- coding: utf-8 -*-
"""设置弹窗「规则参数」页签控制器、换算校验与关闭未保存确认流程测试（兼容无头 WSL 与桌面环境）。"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from core.evaluation import (
    RULE_THRESHOLD_SPECS,
    FeedbackConfig,
    feedback_config_path,
    load_feedback_config,
    threshold_spec,
)

from apps.tk.controllers.rule_thresholds import (
    RuleThresholdsController,
    format_default_and_range,
    format_threshold_input,
    parse_display_number,
)


def test_controller_loads_48_specs_and_counter_intuitive_roundtrips():
    ctrl = RuleThresholdsController()
    assert len(ctrl.specs) == 48
    assert len(ctrl.draft_texts) == 48
    grouped_keys = [spec.key for _gid, _glabel, items in ctrl.groups() for spec in items]
    assert grouped_keys == [spec.key for spec in RULE_THRESHOLD_SPECS]

    # 6 项反直觉参数的默认换算与格式提示
    assert ctrl.draft_texts["elbow_raise"] == "18"
    assert ctrl.draft_texts["punch_elbow_raise"] == "10"
    assert ctrl.draft_texts["stance_torso_frontal_ratio"] == "30"
    assert ctrl.draft_texts["hip_turn_width_ratio"] == "80"
    assert ctrl.draft_texts["hook_bend_tight_ratio"] == "50"
    assert ctrl.draft_texts["hook_bend_straight_ratio"] == "70"
    assert "默认 80°，范围 45°～125°" == format_default_and_range(
        threshold_spec("stance_elbow_min")
    )
    assert "默认 18%，范围 -50%～60%" == format_default_and_range(threshold_spec("elbow_raise"))
    assert "默认 0.34 倍上身长，范围 0.10～0.70 倍上身长" == format_default_and_range(
        threshold_spec("punch_recovery")
    )

    # 负百分比（抬肘高于肩）与侧身角往返保存
    ctrl.set_draft("elbow_raise", "-10")
    ctrl.set_draft("stance_torso_frontal_ratio", "45")
    ctrl.set_draft("hip_turn_width_ratio", "75")
    parsed, errors = ctrl.parse_and_validate()
    assert errors == []
    assert parsed["elbow_raise"] == pytest.approx(0.10)
    assert parsed["stance_torso_frontal_ratio"] == pytest.approx(1.0)
    assert parsed["hip_turn_width_ratio"] == pytest.approx(0.75)

    saved = ctrl.save()
    assert saved.elbow_raise == pytest.approx(0.10)
    assert saved.stance_torso_frontal_ratio == pytest.approx(1.0)
    assert saved.hip_turn_width_ratio == pytest.approx(0.75)

    reloaded = RuleThresholdsController()
    assert reloaded.draft_texts["elbow_raise"] == "-10"
    assert reloaded.draft_texts["stance_torso_frontal_ratio"] == "45"
    assert reloaded.draft_texts["hip_turn_width_ratio"] == "75"
    assert not reloaded.is_dirty()
    assert reloaded.customized_count() == 3

    # 手工高精度值加载不丢精度且不误报脏
    manual_ctrl = RuleThresholdsController(FeedbackConfig(stance_torso_frontal_ratio=2.0))
    assert not manual_ctrl.is_dirty()
    assert format_threshold_input(threshold_spec("stance_torso_frontal_ratio"), 2.0).startswith(
        "26.565"
    )


def test_controller_dirty_lifecycle_and_whitespace_tolerance():
    assert parse_display_number(" 80 ") == 80.0
    assert parse_display_number("-0") == 0.0
    for bad_num in ("", "   ", "abc", "1_0", "nan", "inf", True, False):
        assert parse_display_number(bad_num) is None

    ctrl = RuleThresholdsController()
    assert not ctrl.is_dirty()
    assert ctrl.customized_count() == 0
    assert "未保存更改会标星" in ctrl.status_text()

    # 仅改空白或等价数值格式不误报脏
    ctrl.set_draft("stance_elbow_min", " 80.0 ")
    ctrl.set_draft("stance_torso_frontal_ratio", " 30 ")
    assert not ctrl.is_item_dirty("stance_elbow_min")
    assert not ctrl.is_item_dirty("stance_torso_frontal_ratio")
    assert not ctrl.is_dirty()

    # 非法输入视作脏以便提示；改回基线恢复干净
    ctrl.set_draft("stance_elbow_min", "bad")
    assert ctrl.is_dirty()
    assert ctrl.is_item_dirty("stance_elbow_min")
    assert ctrl.is_item_invalid("stance_elbow_min")
    ctrl.set_draft("stance_elbow_min", "80")
    assert not ctrl.is_dirty()
    assert not ctrl.is_item_invalid("stance_elbow_min")

    # 修改 -> 改回原值 -> 修改并保存 -> 再改 -> 放弃修改
    ctrl.set_draft("stance_elbow_min", "75")
    assert ctrl.is_dirty()
    assert ctrl.is_modified_from_default("stance_elbow_min")
    assert ctrl.customized_count() == 1
    assert ctrl.status_text().startswith("* ")

    ctrl.set_draft("stance_elbow_min", "80")
    assert not ctrl.is_dirty()
    assert not ctrl.is_modified_from_default("stance_elbow_min")

    ctrl.set_draft("stance_elbow_min", "75")
    ctrl.save()
    assert not ctrl.is_dirty()
    assert ctrl.is_modified_from_default("stance_elbow_min")
    assert ctrl.customized_count() == 1

    ctrl.set_draft("stance_elbow_min", "70")
    assert ctrl.is_dirty()
    ctrl.discard_changes()
    assert not ctrl.is_dirty()
    assert ctrl.draft_texts["stance_elbow_min"] == "75"


def test_controller_validation_errors_and_cross_constraints():
    ctrl = RuleThresholdsController()
    ctrl.set_draft("stance_elbow_min", "")
    ctrl.set_draft("punch_elbow", "abc")
    ctrl.set_draft("guard_shoulder_drop", "0.90")
    ctrl.set_draft("stance_torso_frontal_ratio", "0")
    ctrl.set_draft("stance_knee_max", "180")

    _parsed, errors = ctrl.parse_and_validate()
    joined = "\n".join(errors)
    assert len(errors) == 5
    assert "前手肘角下限" in joined and "45°～125°" in joined
    assert "直拳打到时肘角下限" in joined and "135°～179°" in joined
    assert "护手掉肩上限" in joined and "0.02～0.4" in joined
    assert "最小侧身角" in joined and "10°～60°" in joined
    assert "双膝伸直夹角上限" in joined and "130～179.5" in joined

    with pytest.raises(ValueError, match="前手肘角下限"):
        ctrl.save()
    assert not feedback_config_path().exists()

    # 下限 >= 上限交叉约束（同时违背肘角与站距时一次报全）
    ctrl2 = RuleThresholdsController()
    ctrl2.set_draft("stance_elbow_min", "120")
    ctrl2.set_draft("stance_elbow_max", "110")
    ctrl2.set_draft("stance_width_min", "1.10")
    ctrl2.set_draft("stance_width_max", "1.00")
    _parsed2, cross_errors = ctrl2.parse_and_validate()
    cross_text = "\n".join(cross_errors)
    assert "前手肘角下限必须小于上限" in cross_text
    assert "两脚站距下限必须小于上限" in cross_text

    with pytest.raises(ValueError, match="必须小于上限"):
        ctrl2.save()
    assert not feedback_config_path().exists()


def test_controller_differential_save_preserves_manual_keys_and_reset_lifecycle():
    cfg_path = feedback_config_path()
    cfg_path.write_text(
        json.dumps({"sample_fps": 12.0, "pose_variant": "heavy"}, ensure_ascii=False),
        encoding="utf-8",
    )

    ctrl = RuleThresholdsController()
    assert ctrl.saved_config.sample_fps == 12.0
    ctrl.set_draft("stance_elbow_min", "72")
    ctrl.set_draft("elbow_raise", "-5")
    saved = ctrl.save()
    assert saved.sample_fps == 12.0
    assert saved.pose_variant == "heavy"

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw == {
        "sample_fps": 12.0,
        "pose_variant": "heavy",
        "stance_elbow_min": 72.0,
        "elbow_raise": 0.05,
    }

    # 重置仅移除阈值覆盖，保留手工非阈值键
    reset_cfg = ctrl.reset_to_defaults()
    assert reset_cfg.stance_elbow_min == pytest.approx(80.0)
    assert reset_cfg.elbow_raise == pytest.approx(-0.18)
    assert reset_cfg.sample_fps == 12.0
    assert not ctrl.is_dirty()
    assert ctrl.customized_count() == 0
    assert ctrl.draft_texts["stance_elbow_min"] == "80"
    assert ctrl.draft_texts["elbow_raise"] == "18"
    assert json.loads(cfg_path.read_text(encoding="utf-8")) == {
        "sample_fps": 12.0,
        "pose_variant": "heavy",
    }

    # 无非阈值手工键时，重置后清理配置文件
    cfg_path.unlink()
    clean_ctrl = RuleThresholdsController()
    clean_ctrl.set_draft("hook_shoulder_height", "0.25")
    clean_ctrl.save()
    assert cfg_path.is_file()
    clean_ctrl.reset_to_defaults()
    assert not cfg_path.exists()
    assert math.isclose(load_feedback_config().hook_shoulder_height, 0.20)

    # 分组与关键词筛选
    by_group = ctrl.filter_groups(group_id="guard_kick")
    assert len(by_group) == 1 and by_group[0][0] == "guard_kick"
    by_query = ctrl.filter_groups(query="侧身角")
    assert [spec.key for _g, _l, items in by_query for spec in items] == [
        "stance_torso_frontal_ratio"
    ]
    assert ctrl.filter_groups(query="不存在的参数关键词") == ()


def _patch_settings_dialog_factory(
    headless_tk: Any,
    dlg_mod: Any,
    tab_mod: Any,
    widgets_mod: Any,
    tcl_error: type[Exception],
) -> Any:
    base_widget = headless_tk.widget(tcl_error=tcl_error)

    class FakeNotebook(type(base_widget)):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.tabs: list[tuple[Any, str]] = []
            self.selected: Any = None

        def add(self, child: Any, *, text: str = "", **_kw: Any) -> None:
            self.tabs.append((child, text))
            if self.selected is None:
                self.selected = child

        def select(self, tab_id: Any = None) -> Any:
            if tab_id is None:
                return self.selected
            self.selected = tab_id
            return None

    headless_tk.patch_widgets(
        dlg_mod,
        tab_mod,
        widgets_mod,
        tcl_error=tcl_error,
        ttk_overrides={"Notebook": FakeNotebook},
    )
    return lambda: dlg_mod.SettingsDialog(
        headless_tk.widget(tcl_error=tcl_error),
        lambda cb: cb(),
        current_pose="lite",
        hands_enabled=True,
    )


def test_settings_dialog_tabs_and_close_confirm_branches(monkeypatch, headless_tk):
    with headless_tk.modules(
        "apps.tk.views.settings_dialog",
        "apps.tk.views.rule_thresholds_tab",
        "apps.tk.views.widgets",
    ) as ((dlg_mod, tab_mod, widgets_mod), tcl_error):
        make_dialog = _patch_settings_dialog_factory(
            headless_tk, dlg_mod, tab_mod, widgets_mod, tcl_error
        )

        # 1) Notebook 含「模型管理」与「规则参数」双页签，兼容既有模型状态汇总与无改直关
        dlg_clean = make_dialog()
        tab_titles = [text for _child, text in dlg_clean.notebook.tabs]
        assert tab_titles == ["模型管理", "规则参数"]
        assert "姿态模型：lite　手部检测：开启" in dlg_clean.current_model_var.get()
        assert len(dlg_clean.rule_thresholds_tab.entry_vars) == 48
        prompts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            dlg_mod.messagebox,
            "askyesnocancel",
            lambda t, m, **_k: prompts.append((t, m)) or False,
            raising=False,
        )
        assert dlg_clean.request_close() is True
        assert prompts == []
        assert not dlg_clean.is_open()

        # 2) 取消（None）：中止关闭、留在弹窗、保留未保存草稿
        dlg_cancel = make_dialog()
        dlg_cancel.rule_thresholds_tab.entry_vars["stance_elbow_min"].set("74")
        assert dlg_cancel.rule_thresholds_tab.is_dirty()
        monkeypatch.setattr(
            dlg_mod.messagebox,
            "askyesnocancel",
            lambda _t, _m, **_k: None,
            raising=False,
        )
        assert dlg_cancel.request_close() is False
        assert dlg_cancel.is_open()
        assert dlg_cancel.rule_thresholds_tab.entry_vars["stance_elbow_min"].get() == "74"
        assert not feedback_config_path().exists()

        # 3) 否（False）：放弃修改并关闭窗口，不落盘
        monkeypatch.setattr(
            dlg_mod.messagebox,
            "askyesnocancel",
            lambda _t, _m, **_k: False,
            raising=False,
        )
        assert dlg_cancel.request_close() is True
        assert not dlg_cancel.is_open()
        assert not feedback_config_path().exists()

        # 4) 是（True）但存在非法值：弹错并留在窗口，自动切回「规则参数」页
        dlg_invalid = make_dialog()
        dlg_invalid.notebook.select(dlg_invalid.models_tab)
        dlg_invalid.rule_thresholds_tab.set_value("stance_elbow_min", "999")
        errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            dlg_mod.messagebox,
            "askyesnocancel",
            lambda _t, _m, **_k: True,
            raising=False,
        )
        monkeypatch.setattr(
            tab_mod.messagebox,
            "showerror",
            lambda t, m, **_k: errors.append((t, m)),
            raising=False,
        )
        assert dlg_invalid.request_close() is False
        assert dlg_invalid.is_open()
        assert dlg_invalid.notebook.select() is dlg_invalid.rule_thresholds_tab.frame
        assert errors and "前手肘角下限" in errors[0][1]
        assert not feedback_config_path().exists()

        # 5) 修正为合法值后选 是（True）：差量保存并关闭窗口，磁盘生效
        dlg_invalid.rule_thresholds_tab.set_value("stance_elbow_min", "76")
        dlg_invalid.rule_thresholds_tab.set_value("elbow_raise", "22")
        assert dlg_invalid.close_btn.command() is True
        assert not dlg_invalid.is_open()
        saved_cfg = load_feedback_config()
        assert saved_cfg.stance_elbow_min == pytest.approx(76.0)
        assert saved_cfg.elbow_raise == pytest.approx(-0.22)

        # 6) 视图层筛选与一键恢复默认二次确认（点否保留自定义，点是恢复默认并清盘）
        dlg_reset = make_dialog()
        tab = dlg_reset.rule_thresholds_tab
        assert tab.entry_vars["stance_elbow_min"].get() == "76"
        tab.search_var.set("最小侧身角")
        tab.apply_filter()
        tab.clear_filter()
        monkeypatch.setattr(tab_mod.messagebox, "askyesno", lambda *_a, **_k: False, raising=False)
        assert tab.reset_defaults() is False
        assert tab.entry_vars["stance_elbow_min"].get() == "76"

        monkeypatch.setattr(tab_mod.messagebox, "askyesno", lambda *_a, **_k: True, raising=False)
        assert tab.reset_defaults() is True
        assert tab.entry_vars["stance_elbow_min"].get() == "80"
        assert not tab.is_dirty()
        assert not feedback_config_path().exists()
        assert dlg_reset.request_close() is True

        # 7) askyesnocancel 弹窗挂起期间若父窗口已被外部销毁，返回 True 且不抛 TclError
        destroyed_root = headless_tk.widget(tcl_error=tcl_error)
        dlg_destroyed = dlg_mod.SettingsDialog(
            destroyed_root,
            lambda cb: cb(),
            current_pose="lite",
            hands_enabled=True,
        )
        dlg_destroyed.rule_thresholds_tab.set_value("stance_elbow_min", "74")
        monkeypatch.setattr(
            dlg_mod.messagebox,
            "askyesnocancel",
            lambda *_a, **_k: destroyed_root.destroy() or True,
            raising=False,
        )
        assert dlg_destroyed.request_close() is True
        assert not dlg_destroyed.is_open()

        # 8) 超过 8 条校验错误时截断提示并提示剩余错误数；写盘 OSError 弹窗报错且保窗
        dlg_multi_err = make_dialog()
        multi_tab = dlg_multi_err.rule_thresholds_tab
        for spec in multi_tab.controller.specs[:10]:
            multi_tab.set_value(spec.key, "bad")
        multi_errors: list[str] = []
        monkeypatch.setattr(
            tab_mod.messagebox,
            "showerror",
            lambda _t, m, **_k: multi_errors.append(m),
            raising=False,
        )
        assert multi_tab.save() is False
        assert multi_errors and "另有 2 项错误" in multi_errors[-1]

        dlg_io_err = make_dialog()
        io_tab = dlg_io_err.rule_thresholds_tab
        io_tab.set_value("stance_elbow_min", "74")

        def fail_save():
            raise OSError("磁盘只读")

        monkeypatch.setattr(io_tab.controller, "save", fail_save)
        io_errors: list[str] = []
        monkeypatch.setattr(
            tab_mod.messagebox,
            "showerror",
            lambda _t, m, **_k: io_errors.append(m),
            raising=False,
        )
        assert io_tab.save() is False
        assert io_errors and "磁盘只读" in io_errors[-1]
        assert dlg_io_err.is_open()
        io_tab.discard_changes()
        assert dlg_io_err.request_close() is True


@pytest.mark.parametrize(
    ("corrupt_payload", "requires_overwrite"),
    [
        ("{broken json", True),
        (json.dumps({"stance_elbow_min": "oops"}), False),
        (json.dumps({"sample_fps": 12.0, "pose_variant": "ultra"}), True),
    ],
    ids=["broken_json", "invalid_threshold", "invalid_non_threshold_key"],
)
def test_controller_tolerates_corrupt_config_and_repairs_on_save(
    corrupt_payload: str, requires_overwrite: bool
):
    cfg_path = feedback_config_path()
    cfg_path.write_text(corrupt_payload, encoding="utf-8")

    ctrl = RuleThresholdsController()
    assert ctrl.load_error
    assert ctrl.saved_config == FeedbackConfig()
    assert ctrl.draft_texts["stance_elbow_min"] == "80"
    assert not ctrl.is_dirty()

    # 默认 overwrite_invalid=False：坏 JSON/非法非阈值键拒写且保留 load_error；显式传 True 才覆盖修复
    if requires_overwrite:
        with pytest.raises(ValueError):
            ctrl.save()
        assert cfg_path.read_text(encoding="utf-8") == corrupt_payload
        assert ctrl.load_error
        saved_default = ctrl.save(overwrite_invalid=True)
    else:
        saved_default = ctrl.save()
    assert saved_default == FeedbackConfig()
    assert ctrl.load_error == ""
    assert not cfg_path.exists()

    # 再次写入坏配置后修改并保存：含非法非阈值键/坏 JSON 仍需显式 overwrite_invalid=True 才落盘修复
    cfg_path.write_text(corrupt_payload, encoding="utf-8")
    reloaded = ctrl.reload()
    assert reloaded == FeedbackConfig()
    assert ctrl.load_error
    ctrl.set_draft("stance_elbow_min", "74")
    if requires_overwrite:
        with pytest.raises(ValueError):
            ctrl.save()
        assert cfg_path.read_text(encoding="utf-8") == corrupt_payload
        assert ctrl.load_error
        saved_custom = ctrl.save(overwrite_invalid=True)
    else:
        saved_custom = ctrl.save()
    assert saved_custom.stance_elbow_min == pytest.approx(74.0)
    assert ctrl.load_error == ""
    assert load_feedback_config().stance_elbow_min == pytest.approx(74.0)

    # reload() 回到健康文件后自动清空 load_error
    cfg_path.write_text(corrupt_payload, encoding="utf-8")
    ctrl.reload()
    assert ctrl.load_error
    cfg_path.unlink()
    ctrl.reload()
    assert ctrl.load_error == ""


def test_controller_tolerates_os_error_on_load(monkeypatch):
    def fail_load():
        raise OSError("权限不足")

    monkeypatch.setattr("apps.tk.controllers.rule_thresholds.load_feedback_config", fail_load)
    ctrl = RuleThresholdsController()
    assert "权限不足" in ctrl.load_error
    assert ctrl.saved_config == FeedbackConfig()
    assert ctrl.draft_texts["stance_elbow_min"] == "80"


@pytest.mark.parametrize(
    ("corrupt_payload", "requires_confirm"),
    [
        ("{broken json", True),
        (json.dumps({"stance_elbow_min": "oops"}), False),
        (json.dumps({"pose_variant": "ultra"}), True),
    ],
    ids=["broken_json", "invalid_threshold", "invalid_non_threshold_key"],
)
def test_settings_dialog_and_tab_recover_from_corrupt_config_on_open(
    monkeypatch, headless_tk, corrupt_payload: str, requires_confirm: bool
):
    cfg_path = feedback_config_path()
    cfg_path.write_text(corrupt_payload, encoding="utf-8")

    with headless_tk.modules(
        "apps.tk.views.settings_dialog",
        "apps.tk.views.rule_thresholds_tab",
        "apps.tk.views.widgets",
    ) as ((dlg_mod, tab_mod, widgets_mod), tcl_error):
        make_dialog = _patch_settings_dialog_factory(
            headless_tk, dlg_mod, tab_mod, widgets_mod, tcl_error
        )
        dlg = make_dialog()
        assert [title for _child, title in dlg.notebook.tabs] == ["模型管理", "规则参数"]
        assert "姿态模型：lite　手部检测：开启" in dlg.current_model_var.get()
        dlg.refresh_states()

        tab = dlg.rule_thresholds_tab
        assert tab.controller.load_error
        assert "检测到规则配置文件损坏" in tab.load_error_var.get()
        assert tab.controller.load_error in tab.load_error_var.get()
        assert tab.entry_vars["stance_elbow_min"].get() == "80"

        # 坏 JSON/非法非阈值键保存需经二次确认；确认后覆盖修复并隐藏告警条（仅阈值损坏可直接修复）
        tab.set_value("stance_elbow_min", "75")
        save_prompts: list[tuple[str, str]] = []
        if requires_confirm:
            monkeypatch.setattr(
                tab_mod.messagebox,
                "askyesno",
                lambda t, m, **_k: save_prompts.append((t, m)) or False,
                raising=False,
            )
            assert tab.save() is False
            assert len(save_prompts) == 1
            assert save_prompts[0][0] == "配置文件损坏"
            assert cfg_path.read_text(encoding="utf-8") == corrupt_payload
            assert tab.controller.load_error
            assert "检测到规则配置文件损坏" in tab.load_error_var.get()
            monkeypatch.setattr(
                tab_mod.messagebox,
                "askyesno",
                lambda t, m, **_k: save_prompts.append((t, m)) or True,
                raising=False,
            )
        else:
            monkeypatch.setattr(
                tab_mod.messagebox,
                "askyesno",
                lambda t, m, **_k: save_prompts.append((t, m)) or False,
                raising=False,
            )
        assert tab.save() is True
        assert len(save_prompts) == (2 if requires_confirm else 0)
        assert tab.controller.load_error == ""
        assert tab.load_error_var.get() == ""
        assert load_feedback_config().stance_elbow_min == pytest.approx(75.0)
        assert dlg.request_close() is True

        # 坏配置下打开后点「一键恢复出厂默认」按同口径二次确认后清空坏文件并隐藏告警条
        cfg_path.write_text(corrupt_payload, encoding="utf-8")
        dlg_reset = make_dialog()
        tab_reset = dlg_reset.rule_thresholds_tab
        assert tab_reset.controller.load_error
        assert "检测到规则配置文件损坏" in tab_reset.load_error_var.get()
        reset_prompts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            tab_mod.messagebox,
            "askyesno",
            lambda t, m, **_k: reset_prompts.append((t, m)) or True,
            raising=False,
        )
        assert tab_reset.reset_defaults() is True
        assert len(reset_prompts) == (2 if requires_confirm else 1)
        assert tab_reset.controller.load_error == ""
        assert tab_reset.load_error_var.get() == ""
        assert not cfg_path.exists()
        assert tab_reset.entry_vars["stance_elbow_min"].get() == "80"
        assert dlg_reset.request_close() is True


def test_preopen_invalid_manual_keys_save_confirm_matches_reset(monkeypatch, headless_tk):
    cfg_path = feedback_config_path()
    corrupt_payload = json.dumps({"sample_fps": 12.0, "pose_variant": "ultra"})
    cfg_path.write_text(corrupt_payload, encoding="utf-8")

    with headless_tk.modules(
        "apps.tk.views.settings_dialog",
        "apps.tk.views.rule_thresholds_tab",
        "apps.tk.views.widgets",
    ) as ((dlg_mod, tab_mod, widgets_mod), tcl_error):
        make_dialog = _patch_settings_dialog_factory(
            headless_tk, dlg_mod, tab_mod, widgets_mod, tcl_error
        )
        dlg = make_dialog()
        tab = dlg.rule_thresholds_tab
        assert tab.controller.load_error
        assert "检测到规则配置文件损坏" in tab.load_error_var.get()

        # 修改阈值后直接保存，点“否”不落盘、保留原文件（含 sample_fps）及 load_error
        tab.set_value("stance_elbow_min", "75")
        prompts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            tab_mod.messagebox,
            "askyesno",
            lambda t, m, **_k: prompts.append((t, m)) or False,
            raising=False,
        )
        assert tab.save() is False
        assert len(prompts) == 1
        assert prompts[0][0] == "配置文件损坏"
        assert "非阈值" in prompts[0][1] and "覆盖保存" in prompts[0][1]
        assert cfg_path.read_text(encoding="utf-8") == corrupt_payload
        assert tab.controller.load_error
        assert "检测到规则配置文件损坏" in tab.load_error_var.get()
        assert tab.is_dirty() and tab.entry_vars["stance_elbow_min"].get() == "75"

        # 关闭弹窗选“是保存”但取消覆盖（点“否”）：不关窗、不丢改动、保留原文件
        dlg.notebook.select(dlg.models_tab)
        monkeypatch.setattr(
            dlg_mod.messagebox, "askyesnocancel", lambda *_a, **_k: True, raising=False
        )
        assert dlg.request_close() is False
        assert dlg.is_open()
        assert dlg.notebook.select() is tab.frame
        assert cfg_path.read_text(encoding="utf-8") == corrupt_payload
        assert tab.controller.load_error
        assert tab.entry_vars["stance_elbow_min"].get() == "75"

        # 确认覆盖（点“是”）：完成修复写盘并清空 load_error、隐藏告警条
        prompts.clear()
        monkeypatch.setattr(
            tab_mod.messagebox,
            "askyesno",
            lambda t, m, **_k: prompts.append((t, m)) or True,
            raising=False,
        )
        assert tab.save() is True
        assert len(prompts) == 1
        assert tab.controller.load_error == ""
        assert tab.load_error_var.get() == ""
        assert not tab.is_dirty()
        assert json.loads(cfg_path.read_text(encoding="utf-8")) == {"stance_elbow_min": 75.0}
        assert dlg.request_close() is True

        # 与 reset_defaults() 确认口径完全一致：先确认重置、二次取消清盘时保留原文件与 load_error
        cfg_path.write_text(corrupt_payload, encoding="utf-8")
        dlg_reset = make_dialog()
        tab_reset = dlg_reset.rule_thresholds_tab
        reset_prompts: list[tuple[str, str]] = []
        answers = iter([True, False])
        monkeypatch.setattr(
            tab_mod.messagebox,
            "askyesno",
            lambda t, m, **_k: reset_prompts.append((t, m)) or next(answers),
            raising=False,
        )
        assert tab_reset.reset_defaults() is False
        assert len(reset_prompts) == 2
        assert reset_prompts[1][0] == "配置文件损坏"
        assert "非阈值" in reset_prompts[1][1]
        assert cfg_path.read_text(encoding="utf-8") == corrupt_payload
        assert tab_reset.controller.load_error
        assert "检测到规则配置文件损坏" in tab_reset.load_error_var.get()

        reset_prompts.clear()
        monkeypatch.setattr(
            tab_mod.messagebox,
            "askyesno",
            lambda t, m, **_k: reset_prompts.append((t, m)) or True,
            raising=False,
        )
        assert tab_reset.reset_defaults() is True
        assert len(reset_prompts) == 2
        assert not cfg_path.exists()
        assert tab_reset.controller.load_error == ""
        assert tab_reset.load_error_var.get() == ""
        assert dlg_reset.request_close() is True


@pytest.mark.parametrize(
    "corrupt_payload",
    [
        "{broken json",
        json.dumps({"pose_variant": "ultra"}),
    ],
    ids=["broken_json", "invalid_non_threshold_key"],
)
def test_post_open_corruption_reset_and_save_never_leak_value_error(
    monkeypatch, headless_tk, corrupt_payload: str
):
    cfg_path = feedback_config_path()

    # 1) 控制器层：开窗后磁盘文件被改坏，默认 reset/save 严格抛 ValueError；force=True 成功清理
    ctrl = RuleThresholdsController()
    assert ctrl.load_error == ""
    cfg_path.write_text(corrupt_payload, encoding="utf-8")
    with pytest.raises(ValueError):
        ctrl.save()
    with pytest.raises(ValueError):
        ctrl.reset_to_defaults()
    assert cfg_path.read_text(encoding="utf-8") == corrupt_payload

    reset_cfg = ctrl.reset_to_defaults(force=True)
    assert reset_cfg == FeedbackConfig()
    assert ctrl.load_error == ""
    assert not cfg_path.exists()

    # 2) 视图层：reset_defaults() / save() 捕获 ValueError 弹确认框，绝不向 Tk 主循环泄漏异常
    with headless_tk.modules(
        "apps.tk.views.settings_dialog",
        "apps.tk.views.rule_thresholds_tab",
        "apps.tk.views.widgets",
    ) as ((dlg_mod, tab_mod, widgets_mod), tcl_error):
        headless_tk.patch_widgets(dlg_mod, tab_mod, widgets_mod, tcl_error=tcl_error)
        tab = tab_mod.RuleThresholdsTab(headless_tk.widget(tcl_error=tcl_error))
        assert tab.load_error_var.get() == ""

        # 开窗后文件被写坏，重置二次确认点“是”后，坏文件确认框点“否”：保持不动、不抛错
        cfg_path.write_text(corrupt_payload, encoding="utf-8")
        answers = iter([True, False])
        prompts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            tab_mod.messagebox,
            "askyesno",
            lambda t, m, **_k: prompts.append((t, m)) or next(answers),
            raising=False,
        )
        assert tab.reset_defaults() is False
        assert len(prompts) == 2
        assert prompts[1][0] == "配置文件损坏"
        assert cfg_path.read_text(encoding="utf-8") == corrupt_payload

        # 坏文件确认框点“是”：强制清理损坏文件并恢复默认值
        prompts.clear()
        monkeypatch.setattr(
            tab_mod.messagebox,
            "askyesno",
            lambda t, m, **_k: prompts.append((t, m)) or True,
            raising=False,
        )
        assert tab.reset_defaults() is True
        assert len(prompts) == 2
        assert not cfg_path.exists()
        assert tab.controller.load_error == ""
        assert tab.load_error_var.get() == ""
        assert tab.entry_vars["stance_elbow_min"].get() == "80"

        # 强制清理阶段若仍遇 OSError：弹窗报错且不抛异常
        cfg_path.write_text(corrupt_payload, encoding="utf-8")
        real_reset = tab.controller.reset_to_defaults

        def fail_force_reset(*, force: bool = False):
            if force:
                raise OSError("文件被占用")
            return real_reset(force=force)

        monkeypatch.setattr(tab.controller, "reset_to_defaults", fail_force_reset)
        errors: list[tuple[str, str]] = []
        monkeypatch.setattr(
            tab_mod.messagebox,
            "showerror",
            lambda t, m, **_k: errors.append((t, m)),
            raising=False,
        )
        assert tab.reset_defaults() is False
        assert errors and "文件被占用" in errors[-1][1]
        assert cfg_path.read_text(encoding="utf-8") == corrupt_payload

        # 开窗后文件被写坏时保存：点“否”拒绝覆盖保留现场；点“是”覆盖修复
        monkeypatch.setattr(tab.controller, "reset_to_defaults", real_reset)
        tab.set_value("stance_elbow_min", "73")
        monkeypatch.setattr(tab_mod.messagebox, "askyesno", lambda *_a, **_k: False, raising=False)
        assert tab.save() is False
        assert cfg_path.read_text(encoding="utf-8") == corrupt_payload

        monkeypatch.setattr(tab_mod.messagebox, "askyesno", lambda *_a, **_k: True, raising=False)
        assert tab.save() is True
        assert load_feedback_config().stance_elbow_min == pytest.approx(73.0)
        assert tab.controller.load_error == ""
        assert tab.load_error_var.get() == ""
