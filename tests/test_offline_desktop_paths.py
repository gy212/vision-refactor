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
    from core.pose import (
        find_model_spec,
        hand_model_spec,
        is_installed,
        is_model_installed,
        model_available,
        pose_model_spec,
    )

    heavy = find_model_spec("pose_heavy")
    hand = find_model_spec("hand")
    assert heavy is not None and heavy == pose_model_spec("heavy")
    assert hand is not None and hand == hand_model_spec()
    assert heavy.filename == "pose_landmarker_heavy.task"
    assert hand.filename == "hand_landmarker.task"
    assert find_model_spec("nonexistent_model") is None

    assert is_model_installed("pose_heavy", directory=tmp_path) is False
    assert is_model_installed("nonexistent_model", directory=tmp_path) is False
    assert model_available("heavy", tmp_path) is False
    assert model_available("typo", tmp_path) is False

    # 同名目录不得误判为已安装
    dir_decoy = tmp_path / heavy.filename
    dir_decoy.mkdir()
    assert is_model_installed("pose_heavy", directory=tmp_path) is False
    assert is_installed(heavy, directory=tmp_path) is False
    assert model_available("heavy", tmp_path) is False
    dir_decoy.rmdir()

    # 0 字节文件不得误判为已安装
    target = tmp_path / heavy.filename
    target.write_bytes(b"")
    assert is_model_installed("pose_heavy", directory=tmp_path) is False
    assert model_available("heavy", tmp_path) is False

    target.write_bytes(b"weights")
    assert is_model_installed("pose_heavy", directory=tmp_path) is True
    assert is_installed(heavy, directory=tmp_path) is True
    assert model_available("heavy", tmp_path) is True


def test_bench_annotate_yolo_rejects_zero_byte_hand_model(tmp_path, monkeypatch):
    import pytest
    from analysis import bench_annotate_yolo

    monkeypatch.setattr(bench_annotate_yolo, "YoloPoseAdapter", lambda **_kw: object())
    (tmp_path / "hand_landmarker.task").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="hand_landmarker.task"):
        bench_annotate_yolo.YoloPreviewAnnotator(
            model_path=tmp_path / "yolo.pt",
            models_dir=tmp_path,
            device="cpu",
            enable_hands=True,
            imgsz=640,
            half=False,
            adapter_warmup=False,
            warmup_shape=None,
            valid_conf_thr=0.5,
        )


def _fake_mediapipe():
    from types import SimpleNamespace

    return SimpleNamespace(
        tasks=SimpleNamespace(
            BaseOptions=lambda **kw: SimpleNamespace(**kw),
            vision=SimpleNamespace(
                RunningMode=SimpleNamespace(VIDEO="VIDEO", IMAGE="IMAGE"),
                PoseLandmarker=SimpleNamespace(
                    create_from_options=lambda opts: SimpleNamespace(opts=opts, close=lambda: None)
                ),
                PoseLandmarkerOptions=lambda **kw: SimpleNamespace(**kw),
                HandLandmarker=SimpleNamespace(
                    create_from_options=lambda opts: SimpleNamespace(opts=opts, close=lambda: None)
                ),
                HandLandmarkerOptions=lambda **kw: SimpleNamespace(**kw),
            ),
        )
    )


class _FakeResponse:
    def __init__(
        self,
        body: bytes,
        *,
        headers: dict[str, str] | None = None,
        error: BaseException | None = None,
    ):
        import io

        self._stream = io.BytesIO(body)
        self.headers = headers if headers is not None else {"Content-Length": str(len(body))}
        self._error = error

    def read(self, size: int = -1) -> bytes:
        chunk = self._stream.read(size)
        if not chunk and self._error is not None:
            raise self._error
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_create_engine_atomic_model_download_and_cleanup(tmp_path, monkeypatch):
    import threading
    import time
    import urllib.request
    import pytest
    from core.pose import (
        EngineSpec,
        ModelMissing,
        create_engine,
        download_model,
        engine as engine_mod,
        find_model_spec,
        pose_model_path,
    )

    monkeypatch.setattr(engine_mod, "mediapipe", _fake_mediapipe)
    target = pose_model_path("lite", tmp_path)
    assert target.name == "pose_landmarker_lite.task"

    # 0) 未知档位立即抛 ValueError，零网络请求
    def forbid_network(*_args, **_kwargs):
        raise AssertionError("offline / invalid-spec breach")

    monkeypatch.setattr(urllib.request, "build_opener", forbid_network)
    monkeypatch.setattr(urllib.request, "urlretrieve", forbid_network)
    with pytest.raises(ValueError, match="未知"):
        pose_model_path("typo", tmp_path)
    with pytest.raises(ValueError, match="未知"):
        create_engine(EngineSpec(pose_variant="typo"), models_dir=tmp_path, download=True)

    # 1) download=False：0 字节姿态模型或 enable_hands=True 缺手部模型时零联网立即抛 ModelMissing
    target.write_bytes(b"")
    with pytest.raises(ModelMissing):
        create_engine(EngineSpec(pose_variant="lite"), models_dir=tmp_path, download=False)
    target.write_bytes(b"valid-pose")
    with pytest.raises(ModelMissing) as hand_exc:
        create_engine(
            EngineSpec(pose_variant="lite", enable_hands=True),
            models_dir=tmp_path,
            download=False,
        )
    assert hand_exc.value.model_key == "hand"
    (tmp_path / "hand_landmarker.task").write_bytes(b"")
    with pytest.raises(ModelMissing) as hand_zero_exc:
        create_engine(
            EngineSpec(pose_variant="lite", enable_hands=True),
            models_dir=tmp_path,
            download=False,
        )
    assert hand_zero_exc.value.model_key == "hand"
    (tmp_path / "hand_landmarker.task").unlink()

    # 2) download_model 收到 Content-Length: 0 / 带空白截断头 / 无头空响应：抛 OSError 且不覆盖已有合法模型
    lite_spec = find_model_spec("pose_lite")
    assert lite_spec is not None
    for empty_headers, body, pattern in (
        ({"Content-Length": "0"}, b"", "为空"),
        ({"Content-Length": " 0 "}, b"", "为空"),
        ({}, b"", "为空"),
        ({"Content-Length": " 100 "}, b"partial", "不完整"),
    ):

        class _BadRespOpener:
            def open(self, req, timeout=None):
                assert timeout == 30.0
                return _FakeResponse(body, headers=empty_headers)

        monkeypatch.setattr(urllib.request, "build_opener", lambda *_a: _BadRespOpener())
        with pytest.raises(OSError, match=pattern):
            download_model(lite_spec, directory=tmp_path)
        assert target.read_bytes() == b"valid-pose"
        assert list(tmp_path.glob("*.tmp")) == []
    target.unlink()

    # 3) 中断异常：临时文件被清理且不留下目标文件
    class _FailingOpener:
        def open(self, req, timeout=None):
            return _FakeResponse(
                b"partial", headers={"Content-Length": "100"}, error=OSError("network dropped")
            )

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_a: _FailingOpener())
    with pytest.raises(OSError, match="network dropped"):
        create_engine(EngineSpec(pose_variant="lite"), models_dir=tmp_path, download=True)
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []

    # 4) 并发首次加载：受路径互斥锁保护仅下载 1 次，且携带 proxy/timeout 并原子落盘
    calls: list[tuple[str, float | None]] = []
    proxy_handlers: list[dict] = []

    class _SlowOkOpener:
        def open(self, req, timeout=None):
            calls.append((req.full_url, timeout))
            time.sleep(0.05)
            return _FakeResponse(b"valid-model-bytes")

    def build_tracking_opener(*handlers):
        for h in handlers:
            if hasattr(h, "proxies"):
                proxy_handlers.append(dict(h.proxies))
        return _SlowOkOpener()

    monkeypatch.setenv("VISION_MODEL_PROXY", "http://127.0.0.1:7879")
    monkeypatch.setattr(urllib.request, "build_opener", build_tracking_opener)
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            eng = create_engine(EngineSpec(pose_variant="lite"), models_dir=tmp_path, download=True)
            eng.close()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errors
    assert target.read_bytes() == b"valid-model-bytes"
    assert list(tmp_path.glob("*.tmp")) == []
    assert len(calls) == 1
    assert calls[0][1] == 30.0
    assert proxy_handlers == [{"http": "http://127.0.0.1:7879", "https": "http://127.0.0.1:7879"}]

    # 二次创建直接复用不再下载
    eng2 = create_engine(EngineSpec(pose_variant="lite"), models_dir=tmp_path, download=True)
    eng2.close()
    assert len(calls) == 1
