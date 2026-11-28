import sys
from pathlib import Path

from core.foundation import paths


def test_offline_bundle_seeds_writable_data_without_overwriting_user_files(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    (bundle / "models").mkdir(parents=True)
    (bundle / "models" / "pose_landmarker_lite.task").write_bytes(b"bundled-model")
    (bundle / "templates" / "online").mkdir(parents=True)
    (bundle / "templates" / "online" / "example.npz").write_bytes(b"template")
    local = tmp_path / "用户 数据"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    assert paths.repo_root() == local / "VisionSanda"
    model = paths.models_dir() / "pose_landmarker_lite.task"
    assert model.read_bytes() == b"bundled-model"
    model.write_bytes(b"user-model")
    assert (paths.models_dir() / model.name).read_bytes() == b"user-model"
    model.write_bytes(b"")
    assert (paths.models_dir() / model.name).read_bytes() == b"bundled-model"
    assert (paths.templates_dir() / "online" / "example.npz").read_bytes() == b"template"
    assert paths.outputs_dir().is_dir()
    (bundle / "models" / "pose_landmarker_lite.task").unlink()
    (bundle / "models").rmdir()
    assert paths.repo_root() == Path(sys.executable).resolve().parent


def test_bundle_root_and_bundled_ffmpeg_follow_frozen_meipass(tmp_path, monkeypatch):
    from core.media import ffmpeg_executable

    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert paths.bundle_root() is None

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert paths.bundle_root() is None

    bundle = tmp_path / "meipass"
    bundled_exe = bundle / "ffmpeg" / "ffmpeg-win64.exe"
    bundled_exe.parent.mkdir(parents=True)
    bundled_exe.write_bytes(b"exe")
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    assert paths.bundle_root() == bundle

    ffmpeg_executable.cache_clear()
    try:
        assert ffmpeg_executable() == str(bundled_exe)
    finally:
        ffmpeg_executable.cache_clear()


def test_windows_unicode_model_uses_bytes(tmp_path, monkeypatch):
    from core.pose import engine as vision_pipeline  # P2：原 core/vision_pipeline.py

    model = tmp_path / "中文模型.task"
    model.write_bytes(b"model-data")
    monkeypatch.setattr(vision_pipeline.os, "name", "nt")
    options = vision_pipeline._base_options(model, delegate="cpu")
    assert options.model_asset_buffer == b"model-data"
    assert options.model_asset_path is None


def test_find_model_spec_and_is_model_installed(tmp_path):
    from core.pose import find_model_spec, is_model_installed

    heavy = find_model_spec("pose_heavy")
    hand = find_model_spec("hand")
    assert heavy is not None and heavy.filename == "pose_landmarker_heavy.task"
    assert hand is not None and hand.filename == "hand_landmarker.task"
    assert find_model_spec("nonexistent_model") is None

    assert is_model_installed("pose_heavy", directory=tmp_path) is False
    assert is_model_installed("nonexistent_model", directory=tmp_path) is False

    target = tmp_path / heavy.filename
    target.write_bytes(b"")
    assert is_model_installed("pose_heavy", directory=tmp_path) is False

    target.write_bytes(b"weights")
    assert is_model_installed("pose_heavy", directory=tmp_path) is True
