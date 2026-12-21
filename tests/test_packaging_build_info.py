# -*- coding: utf-8 -*-
"""P0b 打包：build_info、干净构建、交付目录与自检图标检查。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import types
from dataclasses import asdict
from pathlib import Path, PurePosixPath

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from apps.tk.build_info import load_build_info  # noqa: E402
from apps.tk.self_check import REPORT_TEMPLATES, check_feedback_icons  # noqa: E402
from core.evaluation import RULE_VERSION  # noqa: E402
from core.evaluation import FeedbackConfig  # noqa: E402
from core.pose import MEDIAPIPE_MODELS  # noqa: E402


def _load(name: str):
    path = _REPO_ROOT / "packaging" / "pyinstaller" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_vision_build_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_info = _load("build_info")
delivery = _load("delivery")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _git(tmp_path, "config", "user.name", "test")
    _git(tmp_path, "config", "core.autocrlf", "false")
    rule_file = tmp_path / build_info.RULE_VERSION_SOURCE
    rule_file.parent.mkdir(parents=True)
    rule_file.write_text('RULE_VERSION = "rule-v-test"\n', encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "keep.py").write_text("", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_clean_repo_passes_and_build_info_has_required_fields(repo: Path):
    model = repo / "m.task"
    model.write_bytes(b"model")
    (repo / ".gitignore").write_text("m.task\n", encoding="utf-8")  # 根目录文件不在打包路径内

    build_info.require_clean(repo)
    info = build_info.collect(repo, [model], pyinstaller_version="6.22.3")

    assert info["clean"] is True
    assert len(info["commit"]) == 40
    assert info["ruleVersion"] == "rule-v-test"
    assert info["models"] == {"m.task": hashlib.sha256(b"model").hexdigest()}
    assert info["pyinstaller"] == "6.22.3"
    assert (
        info["python"]
        == f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    assert info["builtAt"].endswith("+00:00")


@pytest.mark.parametrize("make_dirty", ["modified", "untracked"])
def test_dirty_source_refuses_build(repo: Path, make_dirty: str):
    if make_dirty == "modified":
        (repo / build_info.RULE_VERSION_SOURCE).write_text(
            'RULE_VERSION = "changed"\n', encoding="utf-8"
        )
    else:
        (repo / "core" / "new_module.py").write_text("", encoding="utf-8")  # v4 曾从未跟踪源码出包

    with pytest.raises(SystemExit, match="拒绝构建"):
        build_info.require_clean(repo)
    assert build_info.collect(repo, [], pyinstaller_version="x")["clean"] is False


def test_changes_outside_packaged_paths_do_not_block_build(repo: Path):
    (repo / "tests" / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "notes.md").write_text("", encoding="utf-8")

    assert build_info.dirty_entries(repo) == []
    assert build_info.require_clean(repo) is None
    assert build_info.collect(repo, [], pyinstaller_version="x")["clean"] is True


def test_real_rule_version_is_read_without_importing():
    assert build_info.read_rule_version(_REPO_ROOT) == RULE_VERSION


def test_delivery_assembles_exe_build_info_and_attachments(tmp_path: Path):
    exe = tmp_path / "vision_ui.exe"
    exe.write_bytes(b"exe")
    info = {"commit": "abcdef1234567890", "builtAt": "2026-10-03T12:00:00+00:00"}
    info_path = build_info.write(info, tmp_path / "build" / build_info.BUILD_INFO_NAME)

    target = delivery.assemble(exe, info_path, info, tmp_path / "dist")

    assert target.name == "vision_ui_20261003_abcdef1"
    names = {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()}
    assert {
        "vision_ui.exe",
        "build_info.json",
        "使用说明.txt",
        "feedback_config.example.json",
    } <= names
    assert any(name.startswith("第三方许可/") for name in names)
    assert json.loads((target / "build_info.json").read_text(encoding="utf-8")) == info


def test_feedback_config_example_matches_current_defaults():
    example = json.loads(
        (delivery.ATTACHMENTS_DIR / "feedback_config.example.json").read_text(encoding="utf-8")
    )
    defaults = asdict(FeedbackConfig())
    defaults.pop("pose_variant")  # 由界面的分析模型下拉框决定

    assert example == defaults
    FeedbackConfig(**example)


def test_source_tree_has_all_feedback_icons_and_no_build_info():
    assert check_feedback_icons(_REPO_ROOT) == 18
    assert len(list((_REPO_ROOT / "assets" / "feedback").glob("*.png"))) == 18
    assert load_build_info(_REPO_ROOT) is None


def test_missing_feedback_icon_is_reported(tmp_path: Path):
    (tmp_path / "assets" / "feedback").mkdir(parents=True)
    with pytest.raises(AssertionError, match="缺少结果页图标"):
        check_feedback_icons(tmp_path)


def _prepare_spec_stage_repo(
    tmp_path: Path, *, dirty: bool, drop_model_key: str | None
) -> tuple[Path, Path, dict[str, str]]:
    stage_root = tmp_path / "stage_repo"
    shutil.copytree(
        _REPO_ROOT / "packaging",
        stage_root / "packaging",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    stub_files = {
        build_info.RULE_VERSION_SOURCE: 'RULE_VERSION = "rule-v-test"\n',
        "apps/desktop_launcher.py": '"""stub launcher"""\n',
        "assets/feedback/stub.png": b"png",
        "core/reporting/html/templates/report.html": "<!doctype html>\n",
        "templates/online/直拳_左手.npz": b"npz",
        "templates/online/直拳_右手.npz": b"npz",
        ".gitignore": "models/\nbuild/\ndist/\n__pycache__/\n",
    }
    for rel, content in stub_files.items():
        target = stage_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")

    _git(stage_root, "init", "-q")
    _git(stage_root, "config", "user.email", "test@example.invalid")
    _git(stage_root, "config", "user.name", "test")
    _git(stage_root, "config", "core.autocrlf", "false")
    _git(stage_root, "add", "-A")
    _git(stage_root, "commit", "-q", "-m", "init")

    models_dir = stage_root / "models"
    models_dir.mkdir()
    model_hashes: dict[str, str] = {}
    for spec in MEDIAPIPE_MODELS:
        if spec.key == drop_model_key:
            continue
        payload = f"stub-model-{spec.key}".encode("utf-8")
        (models_dir / spec.filename).write_bytes(payload)
        model_hashes[spec.filename] = hashlib.sha256(payload).hexdigest()

    if dirty:
        (stage_root / build_info.RULE_VERSION_SOURCE).write_text(
            'RULE_VERSION = "changed"\n', encoding="utf-8"
        )

    fake_ffmpeg = tmp_path / "fake_ffmpeg"
    fake_ffmpeg.write_bytes(b"ffmpeg")
    return stage_root, fake_ffmpeg, model_hashes


def _install_spec_stubs(monkeypatch: pytest.MonkeyPatch, fake_ffmpeg: Path) -> None:
    pyinstaller_mod = types.ModuleType("PyInstaller")
    pyinstaller_mod.__version__ = "6.22.3"
    pyinstaller_mod.__path__ = []
    utils_mod = types.ModuleType("PyInstaller.utils")
    utils_mod.__path__ = []
    hooks_mod = types.ModuleType("PyInstaller.utils.hooks")
    hooks_mod.collect_all = lambda _pkg: ([], [], [])
    pyinstaller_mod.utils = utils_mod
    utils_mod.hooks = hooks_mod

    ffmpeg_mod = types.ModuleType("imageio_ffmpeg")
    ffmpeg_mod.get_ffmpeg_exe = lambda: str(fake_ffmpeg)

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "PyInstaller", pyinstaller_mod)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils.hooks", hooks_mod)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", ffmpeg_mod)


def _run_spec_in_temp_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    dirty: bool = False,
    drop_model_key: str | None = None,
) -> dict[str, object]:
    stage_root, fake_ffmpeg, model_hashes = _prepare_spec_stage_repo(
        tmp_path, dirty=dirty, drop_model_key=drop_model_key
    )
    _install_spec_stubs(monkeypatch, fake_ffmpeg)

    dist_dir = stage_root / "dist"
    captured: dict[str, object] = {}

    class _FakeAnalysis:
        def __init__(self, scripts, **kwargs):
            captured["scripts"] = list(scripts)
            captured["kwargs"] = kwargs
            self.pure = []
            self.scripts = list(scripts)
            self.binaries = list(kwargs.get("binaries", ()))
            self.datas = list(kwargs.get("datas", ()))

    class _FakePYZ:
        def __init__(self, pure):
            self.pure = pure

    class _FakeEXE:
        def __init__(self, *args, **kwargs):
            name = kwargs["name"]
            out_name = name if name.endswith(".exe") else f"{name}.exe"
            exe_path = dist_dir / out_name
            exe_path.parent.mkdir(parents=True, exist_ok=True)
            exe_path.write_bytes(b"fake-exe")

    spec_path = stage_root / "packaging" / "pyinstaller" / "app_ui_onefile.spec"
    namespace = {
        "__name__": "__main__",
        "SPECPATH": str(spec_path.parent),
        "DISTPATH": str(dist_dir),
        "Analysis": _FakeAnalysis,
        "PYZ": _FakePYZ,
        "EXE": _FakeEXE,
    }
    exec(compile(spec_path.read_text(encoding="utf-8"), str(spec_path), "exec"), namespace)
    return {
        "stage_root": stage_root,
        "fake_ffmpeg": fake_ffmpeg,
        "model_hashes": model_hashes,
        "captured": captured,
        "info": namespace.get("info"),
        "delivery_dir": namespace.get("delivery_dir"),
    }


def _assert_single_tk_spec() -> None:
    assert not list(_REPO_ROOT.glob("*.spec"))
    assert sorted(p.name for p in (_REPO_ROOT / "packaging" / "pyinstaller").glob("*.spec")) == [
        "app_ui_onefile.spec"
    ]


def test_single_tk_spec_executes_clean_build_bundles_required_resources_and_assembles_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _assert_single_tk_spec()
    result = _run_spec_in_temp_repo(tmp_path, monkeypatch)
    stage_root: Path = result["stage_root"]
    fake_ffmpeg: Path = result["fake_ffmpeg"]
    model_hashes: dict[str, str] = result["model_hashes"]
    captured: dict[str, object] = result["captured"]
    kwargs: dict[str, object] = captured["kwargs"]
    info: dict = result["info"]
    delivery_dir: Path | None = result["delivery_dir"]

    normalized_datas = {
        (Path(src).resolve(), PurePosixPath(dst.replace("\\", "/")).as_posix())
        for src, dst in kwargs["datas"]
    }
    static_entries = [
        ("assets/feedback", "assets/feedback"),
        ("core/reporting/html/templates", "core/reporting/html/templates"),
        ("templates/online/直拳_左手.npz", "templates/online"),
        ("templates/online/直拳_右手.npz", "templates/online"),
    ]
    expected_datas = {((stage_root / rel).resolve(), dst) for rel, dst in static_entries}
    expected_datas.add(((stage_root / "build" / build_info.BUILD_INFO_NAME).resolve(), "."))
    expected_datas.update(
        ((stage_root / "models" / spec.filename).resolve(), "models") for spec in MEDIAPIPE_MODELS
    )
    expected_datas.add((fake_ffmpeg.resolve(), "ffmpeg"))
    assert expected_datas <= normalized_datas

    for rel, _dst in static_entries:
        assert (_REPO_ROOT / rel).exists(), f"真实仓库缺少打包源：{rel}"
    assert check_feedback_icons(_REPO_ROOT) == 18
    report_tpl_dir = _REPO_ROOT / "core" / "reporting" / "html" / "templates"
    missing_tpls = [
        name for name in REPORT_TEMPLATES if not (report_tpl_dir / f"{name}.html").is_file()
    ]
    assert not missing_tpls, f"真实仓库缺少图文报告模板：{missing_tpls}"

    loaded_info = load_build_info(stage_root / "build")
    assert loaded_info == info
    assert loaded_info["clean"] is True
    assert loaded_info["ruleVersion"] == "rule-v-test"
    assert loaded_info["pyinstaller"] == "6.22.3"
    assert loaded_info["models"] == model_hashes
    assert len(loaded_info["models"]) == len(MEDIAPIPE_MODELS)

    entry_rel = "apps/desktop_launcher.py"
    hook_rel = "packaging/pyinstaller/pyi_rth_video_writer_alias.py"
    assert (stage_root / entry_rel).resolve() in {Path(p).resolve() for p in captured["scripts"]}
    assert (stage_root / hook_rel).resolve() in {Path(p).resolve() for p in kwargs["runtime_hooks"]}
    assert (_REPO_ROOT / entry_rel).is_file()
    assert (_REPO_ROOT / hook_rel).is_file()

    excludes = set(kwargs["excludes"])
    assert {"torch", "ultralytics", "core.pose.backends.yolo", "imageio_ffmpeg", "pytest"} <= (
        excludes
    )

    assert delivery_dir == stage_root / "dist" / delivery.delivery_name(info)
    assert delivery_dir.is_dir()
    assert (delivery_dir / "vision_ui.exe").is_file()
    assert load_build_info(delivery_dir) == info
    assert (delivery_dir / "使用说明.txt").is_file()
    assert (delivery_dir / "feedback_config.example.json").is_file()
    assert (delivery_dir / "第三方许可").is_dir()
    assert any((delivery_dir / "第三方许可").iterdir())


@pytest.mark.parametrize(
    ("dirty", "drop_model_key", "match"),
    [
        (True, None, "拒绝构建"),
        (False, "pose_lite", "离线打包缺少模型"),
    ],
)
def test_single_tk_spec_refuses_dirty_source_and_missing_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dirty: bool,
    drop_model_key: str | None,
    match: str,
):
    with pytest.raises(SystemExit, match=match):
        _run_spec_in_temp_repo(
            tmp_path,
            monkeypatch,
            dirty=dirty,
            drop_model_key=drop_model_key,
        )
    assert not (tmp_path / "stage_repo" / "dist").exists()


def test_every_runtime_requirement_has_a_license_in_delivery():
    licenses = delivery.ATTACHMENTS_DIR / "第三方许可"
    manifest = (licenses / "清单.txt").read_text(encoding="utf-8-sig")
    lines = (_REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    runtime = []
    for line in lines:
        if "测试依赖" in line:
            break
        if line.startswith("#") or not line.strip():
            continue
        runtime.append(line.split("==")[0].split(">=")[0].strip())
    for name in runtime + ["imageio-ffmpeg"]:
        files = list((licenses / name).glob("*"))
        assert files, f"第三方许可缺少 {name}"
        assert name in manifest
