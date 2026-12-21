# -*- coding: utf-8 -*-
"""core.foundation.prefs：保留未知键、非法值回退默认、旧键回退、并发写不丢键、偏好隔离。"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from core.foundation import (
    load_practice_disabled_checks,
    load_record_dir,
    parse_record_dir,
    paths,
    prefs,
    resolve_record_dir,
    save_practice_disabled_checks,
    save_record_dir,
)
from core.foundation.prefs import (
    CAMERA_SELECTION,
    DEFAULT_EXAM_ROI,
    EXAM_ACTION_TEMPLATES,
    EXAM_ACTIONS,
    EXAM_DEFAULT_DEDUCTION,
    EXAM_MIN_RECORD_S,
    EXAM_ROI,
    EXAM_ROSTER_PATH,
    EXAM_RULE_DEDUCTIONS,
    EXAM_RULE_WEIGHT,
    EXAM_SCORING_MODE,
    EXAM_SIMILARITY_WEIGHT,
    EXAM_STANCE,
    PRACTICE_DISABLED_CHECKS,
    RECORD_DIR,
    CameraEndpointPref,
    CameraSelectionPref,
    PreferenceStore,
    PrefKey,
    load_camera_selection,
    load_template_pools,
    normalize_camera_device_id,
    save_camera_selection,
    save_template_pools,
)


def _write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_update_preserves_unknown_keys(tmp_path):
    target = tmp_path / "user_prefs.json"
    _write(target, {"未知键": {"嵌套": [1, 2]}, "record_dir": "D:/rec"})
    store = PreferenceStore(lambda: target)

    store.set(EXAM_ROSTER_PATH, "D:/名单.xlsx")

    data = json.loads(target.read_text(encoding="utf-8"))
    assert data == {
        "未知键": {"嵌套": [1, 2]},
        "record_dir": "D:/rec",
        "exam_roster_path": "D:/名单.xlsx",
    }


@pytest.mark.parametrize(
    "raw",
    [
        [0.5, 0.1, 0.4, 0.9],  # x0 >= x1
        [0.2, 0.1, 0.8, 1.5],  # 越界
        [0.2, 0.1, 0.8],  # 少一个分量
        "0.2,0.1,0.8,0.9",
        None,
        {"x0": 0.2},
    ],
)
def test_invalid_roi_falls_back_to_default(tmp_path, raw):
    target = tmp_path / "user_prefs.json"
    _write(target, {"exam_roi_norm": raw})
    assert PreferenceStore(lambda: target).get(EXAM_ROI) == DEFAULT_EXAM_ROI


def test_valid_roi_roundtrip_is_written_as_list(tmp_path):
    target = tmp_path / "user_prefs.json"
    store = PreferenceStore(lambda: target)
    store.set(EXAM_ROI, (0.3, 0.2, 0.7, 0.9))
    assert json.loads(target.read_text(encoding="utf-8"))["exam_roi_norm"] == [
        0.3,
        0.2,
        0.7,
        0.9,
    ]
    assert store.get(EXAM_ROI) == (0.3, 0.2, 0.7, 0.9)


def test_invalid_float_and_corrupt_file_fall_back(tmp_path):
    target = tmp_path / "user_prefs.json"
    _write(target, {"exam_min_record_s": "abc"})
    assert PreferenceStore(lambda: target).get(EXAM_MIN_RECORD_S) == 3.0
    target.write_text("{not json", encoding="utf-8")
    assert PreferenceStore(lambda: target).raw() == {}
    _write(target, [1, 2, 3])
    assert PreferenceStore(lambda: target).get(EXAM_MIN_RECORD_S) == 3.0


def test_template_pools_fall_back_to_legacy_single_keys(tmp_path, monkeypatch):
    target = tmp_path / "user_prefs.json"
    monkeypatch.setattr(prefs, "_prefs_path", lambda: target)
    _write(
        target,
        {
            "auto_compare_front_template": " D:/front.npz ",
            "auto_compare_side_template": "",
            "auto_compare_side_templates": ["", "  "],
        },
    )
    assert load_template_pools() == ([Path("D:/front.npz")], [])

    save_template_pools(side=["D:/s1.npz", Path("D:/s2.npz")])
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["auto_compare_side_templates"] == ["D:/s1.npz", str(Path("D:/s2.npz"))]
    assert "auto_compare_front_templates" not in data  # 只写传入的一侧
    assert data["auto_compare_front_template"] == " D:/front.npz "  # 旧键只读不写，保留原值
    assert load_template_pools() == (
        [Path("D:/front.npz")],
        [Path("D:/s1.npz"), Path("D:/s2.npz")],
    )


def test_concurrent_writes_do_not_lose_keys(tmp_path):
    target = tmp_path / "user_prefs.json"
    keys = [PrefKey(f"k{i}", 0, int) for i in range(16)]
    start = threading.Barrier(len(keys))

    def worker(key: PrefKey[int], value: int) -> None:
        start.wait()
        for _ in range(5):
            PreferenceStore(lambda: target).set(key, value)

    threads = [threading.Thread(target=worker, args=(k, i + 1)) for i, k in enumerate(keys)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    data = json.loads(target.read_text(encoding="utf-8"))
    assert data == {f"k{i}": i + 1 for i in range(16)}


def test_unwritable_path_is_best_effort(tmp_path):
    store = PreferenceStore(lambda: tmp_path)  # 目标是目录，写不进去
    store.set(CAMERA_SELECTION, CameraSelectionPref(primary=CameraEndpointPref(index=1)))
    assert store.get(CAMERA_SELECTION) == CameraSelectionPref()


def test_prefs_path_is_resolved_on_every_call(tmp_path, monkeypatch):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    current = [first]
    monkeypatch.setattr(prefs, "_prefs_path", lambda: current[0])
    save_camera_selection(
        CameraSelectionPref(
            primary=CameraEndpointPref(index=1, device_id=r"\\?\USB#A", name="Front Cam"),
            secondary=CameraEndpointPref(index=0, device_id=r"\\?\USB#B", name="Side Cam"),
        )
    )
    current[0] = second
    assert load_camera_selection() == CameraSelectionPref()
    save_camera_selection(CameraSelectionPref(primary=CameraEndpointPref(index=2)))
    assert json.loads(first.read_text(encoding="utf-8"))["camera_selection"]["primary_index"] == 1
    assert json.loads(second.read_text(encoding="utf-8"))["camera_selection"]["primary_index"] == 2


def test_isolation_covers_all_keys_and_leaves_repo_prefs_untouched(tmp_path):
    """conftest 隔离下读写摄像头选择、模板池、考试 ROI，仓库根的 user_prefs.json 不被改动。"""
    real = paths.repo_root() / "user_prefs.json"
    before = real.read_bytes() if real.exists() else None

    expected_selection = CameraSelectionPref(
        primary=CameraEndpointPref(index=3, device_id=r"\\?\usb#front", name="USB Front"),
        secondary=CameraEndpointPref(index=1, device_id=r"\\?\usb#side", name="USB Side"),
    )
    save_camera_selection(expected_selection)
    save_template_pools(front=["D:/f.npz"], side=["D:/s.npz"])
    PreferenceStore().update({EXAM_ROI: (0.1, 0.1, 0.9, 0.9), EXAM_ROSTER_PATH: "D:/r.xlsx"})
    prefs.save_record_dir(tmp_path / "rec")

    assert load_camera_selection() == expected_selection
    assert load_template_pools() == ([Path("D:/f.npz")], [Path("D:/s.npz")])
    assert PreferenceStore().get(EXAM_ROI) == (0.1, 0.1, 0.9, 0.9)
    assert prefs._prefs_path() != real
    after = real.read_bytes() if real.exists() else None
    assert after == before


def test_pref_key_hash_and_set_get_with_unhashable_default(tmp_path):
    target = tmp_path / "user_prefs.json"
    store = PreferenceStore(lambda: target)
    key_a = PrefKey(
        "dict_pref",
        default={},
        parse=lambda raw: dict(raw) if isinstance(raw, dict) else {},
    )
    key_b = PrefKey("dict_pref", default={"other": 1}, parse=dict)

    assert hash(key_a) == hash(key_b)
    assert key_a == key_b

    store.set(key_a, {"a": 1})
    assert store.get(key_a) == {"a": 1}


def test_practice_disabled_checks_roundtrip_dedupe_and_reset(tmp_path):
    target = tmp_path / "user_prefs.json"
    store = PreferenceStore(lambda: target)

    assert load_practice_disabled_checks(store) == ()

    saved = save_practice_disabled_checks(
        [
            " stance:start:front:stance_elbow ",
            "",
            "  ",
            "front_straight:finish:front:punch_extension",
            "stance:start:front:stance_elbow",
        ],
        store=store,
    )
    assert saved == (
        "stance:start:front:stance_elbow",
        "front_straight:finish:front:punch_extension",
    )
    raw = json.loads(target.read_text(encoding="utf-8"))
    assert raw[PRACTICE_DISABLED_CHECKS.name] == [
        "stance:start:front:stance_elbow",
        "front_straight:finish:front:punch_extension",
    ]
    assert load_practice_disabled_checks(store) == saved

    reset = save_practice_disabled_checks((), store=store)
    assert reset == ()
    assert load_practice_disabled_checks(store) == ()


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("not-a-list", ()),
        (123, ()),
        (None, ()),
        ({"stance": ["a"]}, ()),
        ([123, None, True, "", "  ", " a:b ", "a:b", "c:d"], ("a:b", "c:d")),
    ],
)
def test_practice_disabled_checks_invalid_data_falls_back_safely(tmp_path, raw, expected):
    target = tmp_path / "user_prefs.json"
    _write(target, {"practice_disabled_checks": raw})
    assert load_practice_disabled_checks(PreferenceStore(lambda: target)) == expected


def test_practice_disabled_checks_top_level_exports_are_isolated():
    real = paths.repo_root() / "user_prefs.json"
    before = real.read_bytes() if real.exists() else None

    save_practice_disabled_checks(["stance:start:front:stance_elbow"])
    assert load_practice_disabled_checks() == ("stance:start:front:stance_elbow",)
    assert save_practice_disabled_checks(()) == ()
    assert load_practice_disabled_checks() == ()

    after = real.read_bytes() if real.exists() else None
    assert after == before


def test_save_practice_disabled_checks_raises_on_unwritable_path(tmp_path):
    store = PreferenceStore(lambda: tmp_path)  # 目标是目录，写不进去

    selection = CameraSelectionPref(primary=CameraEndpointPref(index=1))
    store.set(CAMERA_SELECTION, selection)
    assert store.get(CAMERA_SELECTION) == CameraSelectionPref()

    with pytest.raises(OSError):
        store.update({CAMERA_SELECTION: selection}, strict=True)
    with pytest.raises(OSError):
        save_practice_disabled_checks(["stance:start:front:stance_elbow"], store=store)


def test_exam_v2_prefs_defaults_and_roundtrip(tmp_path):
    target = tmp_path / "user_prefs.json"
    store = PreferenceStore(lambda: target)

    assert store.get(EXAM_SCORING_MODE) == "hybrid"
    assert store.get(EXAM_SIMILARITY_WEIGHT) == pytest.approx(0.4)
    assert store.get(EXAM_RULE_WEIGHT) == pytest.approx(0.6)
    assert store.get(EXAM_DEFAULT_DEDUCTION) == pytest.approx(5.0)
    assert store.get(EXAM_RULE_DEDUCTIONS) == {}
    assert store.get(EXAM_STANCE) == "left"
    assert store.get(EXAM_ACTIONS) == ()
    assert store.get(EXAM_ACTION_TEMPLATES) == {}

    store.update(
        {
            EXAM_SCORING_MODE: "rules_only",
            EXAM_SIMILARITY_WEIGHT: 0.25,
            EXAM_RULE_WEIGHT: 0.75,
            EXAM_DEFAULT_DEDUCTION: 8.5,
            EXAM_RULE_DEDUCTIONS: {"front_straight:punch:side:snap": 10, " ": 3},
            EXAM_STANCE: "right",
            EXAM_ACTIONS: ["front_straight", "front_low_kick", "front_straight", " "],
            EXAM_ACTION_TEMPLATES: {
                "front_straight": {
                    "front": tmp_path / "front.npz",
                    "side": "  /tmp/side.npz ",
                    "extra": "ignored",
                },
                "empty_action": {"front": "   "},
            },
        }
    )

    assert store.get(EXAM_SCORING_MODE) == "rules_only"
    assert store.get(EXAM_SIMILARITY_WEIGHT) == pytest.approx(0.25)
    assert store.get(EXAM_RULE_WEIGHT) == pytest.approx(0.75)
    assert store.get(EXAM_DEFAULT_DEDUCTION) == pytest.approx(8.5)
    assert store.get(EXAM_RULE_DEDUCTIONS) == {"front_straight:punch:side:snap": 10.0}
    assert store.get(EXAM_STANCE) == "right"
    assert store.get(EXAM_ACTIONS) == ("front_straight", "front_low_kick")
    assert store.get(EXAM_ACTION_TEMPLATES) == {
        "front_straight": {
            "front": str(tmp_path / "front.npz"),
            "side": "/tmp/side.npz",
        }
    }

    # 返回字典必须是副本，原地修改不能污染默认值
    deductions = store.get(EXAM_RULE_DEDUCTIONS)
    deductions["x"] = 99.0
    assert "x" not in store.get(EXAM_RULE_DEDUCTIONS)


def test_exam_v2_prefs_invalid_values_fall_back_safely(tmp_path):
    target = tmp_path / "user_prefs.json"
    _write(
        target,
        {
            "exam_scoring_mode": "unknown",
            "exam_similarity_weight": -0.5,
            "exam_rule_weight": True,
            "exam_default_deduction": 150.0,
            "exam_rule_deductions": {
                "good:id": 12.5,
                "neg:id": -1.0,
                "too_big:id": 101.0,
                "bool:id": True,
                "bad:id": "NaN",
            },
            "exam_stance": "center",
            "exam_actions": [123, True, " ", "hook_combo", "hook_combo"],
            "exam_action_templates": ["bad"],
        },
    )
    store = PreferenceStore(lambda: target)
    assert store.get(EXAM_SCORING_MODE) == "hybrid"
    assert store.get(EXAM_SIMILARITY_WEIGHT) == pytest.approx(0.4)
    assert store.get(EXAM_RULE_WEIGHT) == pytest.approx(0.6)
    assert store.get(EXAM_DEFAULT_DEDUCTION) == pytest.approx(5.0)
    assert store.get(EXAM_RULE_DEDUCTIONS) == {"good:id": 12.5}
    assert store.get(EXAM_STANCE) == "left"
    assert store.get(EXAM_ACTIONS) == ("hook_combo",)
    assert store.get(EXAM_ACTION_TEMPLATES) == {}

    _write(target, {"exam_similarity_weight": float("nan") if False else "nan"})
    assert store.get(EXAM_SIMILARITY_WEIGHT) == pytest.approx(0.4)


def test_camera_selection_backward_compatible_with_legacy_indices_and_roundtrip(tmp_path):
    target = tmp_path / "user_prefs.json"
    store = PreferenceStore(lambda: target)

    # 1. 旧版 user_prefs.json 仅含整数索引，必须 100% 向下兼容读取
    _write(target, {"camera_selection": {"primary_index": 2, "secondary_index": 1}})
    legacy = store.get(CAMERA_SELECTION)
    assert legacy == CameraSelectionPref(
        primary=CameraEndpointPref(index=2, device_id=None, name=None),
        secondary=CameraEndpointPref(index=1, device_id=None, name=None),
    )

    # 2. 新版持久化同时写出索引、规范化硬件 ID（统一小写去空白）与设备名
    rich = CameraSelectionPref(
        primary=CameraEndpointPref(
            index=0, device_id=r"  \\?\USB#VID_046D&PID_085C#7&AAA  ", name=" 1080P USB Camera "
        ),
        secondary=CameraEndpointPref(
            index=1, device_id=r"\\?\USB#VID_046D&PID_085C#7&BBB", name="1080P USB Camera"
        ),
    )
    store.set(CAMERA_SELECTION, rich)
    raw = json.loads(target.read_text(encoding="utf-8"))["camera_selection"]
    assert raw == {
        "primary_index": 0,
        "secondary_index": 1,
        "primary_device_id": r"\\?\usb#vid_046d&pid_085c#7&aaa",
        "primary_name": "1080P USB Camera",
        "secondary_device_id": r"\\?\usb#vid_046d&pid_085c#7&bbb",
        "secondary_name": "1080P USB Camera",
    }
    assert store.get(CAMERA_SELECTION) == rich

    # 3. 清空第二摄像头时清除残留 secondary_device_id / secondary_name，避免陈旧硬件绑定回魂
    single = CameraSelectionPref(primary=rich.primary, secondary=CameraEndpointPref())
    store.set(CAMERA_SELECTION, single)
    raw_single = json.loads(target.read_text(encoding="utf-8"))["camera_selection"]
    assert raw_single["secondary_index"] is None
    assert "secondary_device_id" not in raw_single
    assert "secondary_name" not in raw_single

    # 4. 非法字段安全回退，且非 CameraSelectionPref 写入快速失败
    _write(
        target,
        {
            "camera_selection": {
                "primary_index": True,
                "secondary_index": -3,
                "primary_device_id": "   ",
                "secondary_device_id": 123,
                "primary_name": 999,
            }
        },
    )
    assert store.get(CAMERA_SELECTION) == CameraSelectionPref()
    assert normalize_camera_device_id("  \\?\\USB#A ") == "\\?\\usb#a"
    assert normalize_camera_device_id("   ") is None
    assert normalize_camera_device_id(123) is None
    with pytest.raises(TypeError):
        store.set(CAMERA_SELECTION, (0, 1))  # type: ignore[arg-type]


def test_parse_record_dir_valid_and_invalid_classes(tmp_path):
    existing = tmp_path / "records"
    existing.mkdir()
    child = existing / "nested" / "pending"
    blocked = tmp_path / "file.txt"
    blocked.write_text("x", encoding="utf-8")

    assert parse_record_dir(existing) == existing
    assert parse_record_dir(f"  {existing}  ") == existing
    assert parse_record_dir(child) == child
    assert parse_record_dir(Path(".")) == Path(".")
    if os.name == "nt":
        extended_pending = rf"\\?\{tmp_path}\pending"
        assert parse_record_dir(extended_pending) == Path(extended_pending)

    for bad in (
        None,
        "",
        "   ",
        123,
        True,
        ["x"],
        "bad\x00dir",
        "bad\rdir",
        "bad\ndir",
        "bad\tdir",
        "bad<dir>",
        'bad"dir',
        "bad|dir",
        "bad?dir",
        "bad*dir",
        r"\\?\D:\bad?dir",
        r"\\?",
        r"\\?\UNC",
        "foo:bar",
        "D:/a:b",
        "D:",
        "D:sub",
        blocked,
        blocked / "sub",
    ):
        assert parse_record_dir(bad) is None, f"expected None for {bad!r}"


def test_parse_record_dir_synthetic_windows_paths_isolated(monkeypatch):
    synthetic = (
        r"D:\recordings",
        r"\\?\D:\rec",
        r"\\?\UNC\server\share\rec",
    )
    missing_calls: list[str] = []

    def missing_lstat(self: Path):
        missing_calls.append(str(self))
        raise FileNotFoundError(2, "No such file or directory", str(self))

    with monkeypatch.context() as mp:
        mp.setattr(Path, "lstat", missing_lstat)
        parsed = [parse_record_dir(raw) for raw in synthetic]
    assert parsed == [Path(raw) for raw in synthetic]
    assert all(str(Path(raw)) in missing_calls for raw in synthetic)

    def network_down_lstat(self: Path):
        raise OSError(1222, "The network is not present or not started", str(self))

    with monkeypatch.context() as mp:
        mp.setattr(Path, "lstat", network_down_lstat)
        candidate_err = [parse_record_dir(raw) for raw in synthetic]
    assert candidate_err == [None, None, None]

    parent_err_calls: list[str] = []

    def parent_network_down_lstat(self: Path):
        parent_err_calls.append(str(self))
        if len(parent_err_calls) == 1:
            raise FileNotFoundError(2, "No such file or directory", str(self))
        raise OSError(1222, "The network is not present or not started", str(self))

    with monkeypatch.context() as mp:
        mp.setattr(Path, "lstat", parent_network_down_lstat)
        parent_err = parse_record_dir(r"\\?\UNC\server\share\rec")
    assert parent_err is None
    assert len(parent_err_calls) == 2


def test_parse_record_dir_symlinks(tmp_path):
    target_dir = tmp_path / "target_dir"
    target_dir.mkdir()
    target_file = tmp_path / "target_file.txt"
    target_file.write_text("x", encoding="utf-8")
    link_dir = tmp_path / "link_dir"
    link_file = tmp_path / "link_file"
    broken = tmp_path / "broken_link"
    try:
        link_dir.symlink_to(target_dir, target_is_directory=True)
        link_file.symlink_to(target_file)
        broken.symlink_to(tmp_path / "missing_target")
    except (OSError, NotImplementedError):
        pytest.skip("无符号链接创建权限")

    assert parse_record_dir(link_dir) == link_dir
    assert parse_record_dir(link_file) is None
    assert parse_record_dir(broken) is None
    assert parse_record_dir(broken / "sub") is None


def test_resolve_record_dir_fallback_and_lazy_factory(tmp_path):
    existing = tmp_path / "ok"
    existing.mkdir()
    fallback_dir = tmp_path / "fallback"
    calls = 0

    def make_fallback() -> Path:
        nonlocal calls
        calls += 1
        return fallback_dir

    assert resolve_record_dir(existing, make_fallback) == (existing, True)
    assert calls == 0
    assert resolve_record_dir("", make_fallback) == (fallback_dir, False)
    assert calls == 1
    assert resolve_record_dir("bad<dir>", fallback_dir) == (fallback_dir, False)


def test_record_dir_pref_roundtrip_and_invalid_non_overwrite(tmp_path):
    real = paths.repo_root() / "user_prefs.json"
    before = real.read_bytes() if real.exists() else None
    dir_a = tmp_path / "dir_a"
    dir_a.mkdir()
    missing = tmp_path / "missing"
    blocked = tmp_path / "blocked.txt"
    blocked.write_text("x", encoding="utf-8")
    prefs_file = PreferenceStore().path()
    _write(prefs_file, {"keep_me": {"n": 1}})

    save_record_dir(f"  {dir_a}  ")
    data = json.loads(prefs_file.read_text(encoding="utf-8"))
    assert data == {"keep_me": {"n": 1}, "record_dir": str(dir_a)}
    assert PreferenceStore().get(RECORD_DIR) == str(dir_a)
    assert load_record_dir() == dir_a

    save_record_dir("   ")
    save_record_dir(blocked)
    assert json.loads(prefs_file.read_text(encoding="utf-8"))["record_dir"] == str(dir_a)
    assert load_record_dir() == dir_a

    for bad_saved in (123, "", "   ", str(missing), str(blocked)):
        _write(prefs_file, {"keep_me": {"n": 1}, "record_dir": bad_saved})
        assert load_record_dir() == paths.outputs_dir()

    after = real.read_bytes() if real.exists() else None
    assert after == before
