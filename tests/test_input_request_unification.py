# -*- coding: utf-8 -*-
"""统一输入请求构造、CLI 单次分类与打开释放闭环、Tk 预热/会话/基准同源的无头回归与反例证伪测试（Issue #129）。"""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import apps.cli.main as cli
import apps.tk.controllers.benchmark_load as benchmark_load_mod
import apps.tk.controllers.session_config as session_config_mod
import apps.tk.input_source as input_source_mod
import core.live.stages as live_stages
from apps.tk.controllers.benchmark_load import BenchmarkSessionLoad
from apps.tk.controllers.cameras import NO_SECOND_CAMERA, CameraController
from apps.tk.controllers.flags import LiveFlags
from apps.tk.controllers.session_config import UiState, session_config
from apps.tk.input_source import (
    InputRequest,
    InputSourceState,
    device_for_index,
    device_to_capture_spec,
    resolve_input_request,
    same_camera_device,
)
from core.foundation import CancelToken
from core.live import (
    LiveControls,
    SessionConfig,
    SessionEvent,
    SessionOutcome,
    SessionRunner,
    VideoFileInput,
    camera_session,
    video_session,
)
from core.media import (
    PRIMARY,
    SECONDARY,
    CameraDevice,
    CaptureSpec,
    is_h264_mp4,
    open_video,
    open_video_writer,
)
from core.workflows import EXAM, NORMAL, PRACTICE, ModeManager
from tests.tk_headless_doubles import FakeVar, FakeWidget


class StubPreviewView:
    """无头预览区替身，兼容 ``SessionController`` 与 ``BenchmarkSessionLoad``。"""

    def __init__(self) -> None:
        self.dual_visible = False

    def clear(self) -> None:
        return None

    def set_dual_visible(self, visible: bool) -> None:
        self.dual_visible = bool(visible)

    def size_of(self, _role: str) -> tuple[int, int]:
        return (640, 480)


class StubCameraStream:
    """最小摄像头流替身，可注入 ``wait_ready``、``close`` 与 ``specs`` 异常。"""

    def __init__(
        self,
        specs: dict[str, CaptureSpec],
        *,
        ready_error: BaseException | None = None,
        close_error: BaseException | None = None,
        specs_error: BaseException | None = None,
    ) -> None:
        self.saved_specs = dict(specs)
        self.ready_error = ready_error
        self.close_error = close_error
        self.specs_error = specs_error
        self.close_calls = 0

    @property
    def specs(self) -> dict[str, CaptureSpec]:
        if self.specs_error is not None:
            raise self.specs_error
        return dict(self.saved_specs)

    def wait_ready(self, _cancel: CancelToken) -> dict[str, Any]:
        if self.ready_error is not None:
            raise self.ready_error
        return {}

    def snapshot(self, after: dict[str, int]) -> None:
        return None

    def claim(self, _cancel: CancelToken) -> None:
        return None

    def actual_sizes(self) -> dict[str, tuple[int, int]]:
        return {role: (spec.width, spec.height) for role, spec in self.saved_specs.items()}

    def close(self, *, keep_warm: bool) -> None:
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


class StubCameraService:
    """记录预热规格、打开规格与关闭次数的摄像头服务替身。"""

    def __init__(
        self,
        *,
        open_error: BaseException | None = None,
        stream_factory: Any = None,
    ) -> None:
        self.prepared: list[dict[str, CaptureSpec]] = []
        self.opened_specs: list[dict[str, CaptureSpec]] = []
        self.close_calls = 0
        self.open_error = open_error
        self.stream_factory = stream_factory

    def prepare(self, specs: dict[str, CaptureSpec]) -> None:
        self.prepared.append(dict(specs))

    def open_stream(self, specs: dict[str, CaptureSpec]) -> Any:
        self.opened_specs.append(dict(specs))
        if self.open_error is not None:
            raise self.open_error
        if self.stream_factory is not None:
            return self.stream_factory(dict(specs))
        return StubCameraStream(dict(specs))

    def release_all(self) -> None:
        return None

    def close(self) -> None:
        self.close_calls += 1


class StubPoseEngine:
    """无模型假姿态引擎，支持实时推理与帧左上角高亮标注。"""

    def __init__(self) -> None:
        self.calls = 0

    def next_timestamp_ms(self, **_kwargs: Any) -> int:
        return self.calls * 33

    def infer(self, frame: np.ndarray, *, timestamp_ms: int | None = None):
        self.calls += 1
        return None, []

    def annotate(self, frame: np.ndarray, *, timestamp_ms: int | None = None):
        self.calls += 1
        out = frame.copy()
        out[:8, :8] = 240
        return out, []

    def close(self) -> None:
        return None


def make_tk_harness(
    headless_tk: Any,
    *,
    entries: list[CameraDevice] | None = None,
    second_label: str = NO_SECOND_CAMERA,
    auto_compare: bool = True,
) -> SimpleNamespace:
    """构建无头 ``CameraController`` 与 ``SessionController`` 组合。"""
    capture = SimpleNamespace(
        camera_choice=FakeVar(value=""),
        camera_choice_2=FakeVar(value=second_label),
        source_hint_var=FakeVar(value="当前输入源：未选择"),
        camera_combo=FakeWidget(state="readonly", values=[]),
        camera_combo_2=FakeWidget(state="readonly", values=[NO_SECOND_CAMERA]),
        refresh_btn=FakeWidget(state="normal"),
        swap_btn=FakeWidget(state="disabled"),
        model_combo=FakeWidget(state="readonly"),
        pose_var=FakeVar(value="full"),
        workers_var=FakeVar(value=2),
        enable_hands_var=FakeVar(value=False),
        start_btn=FakeWidget(state="normal", text="开始"),
        stop_btn=FakeWidget(state="disabled", text="停止"),
    )
    status = SimpleNamespace(
        status_var=FakeVar(value="就绪"),
        online_match_var=FakeVar(value=True),
        reset_for_start=lambda: None,
    )
    recording_view = SimpleNamespace(
        record_skeleton_var=FakeVar(value=False),
        auto_compare_var=FakeVar(value=auto_compare),
        record_btn=FakeWidget(state="disabled"),
    )
    window = SimpleNamespace(
        capture=capture,
        status=status,
        recording=recording_view,
        preview=StubPreviewView(),
        compare_btn=FakeWidget(state="normal"),
    )
    service, modes, flags = StubCameraService(), ModeManager(), LiveFlags()
    events: list[str] = []
    started_configs: list[SessionConfig] = []

    def post(fn: Any, *args: Any) -> Any:
        return fn(*args)

    def start_live(config: SessionConfig, *, start_click: float) -> str:
        events.append("live.start")
        started_configs.append(config)
        return "tok-1"

    live = SimpleNamespace(active=lambda: False, start=start_live, started_configs=started_configs)
    cameras = CameraController(
        capture,
        service,
        modes=modes,
        flags=flags,
        post=post,
        session_active=lambda: False,
        set_status=status.status_var.set,
    )
    cameras.entries = list(entries or [])
    with headless_tk.modules("apps.tk.controllers.session") as ((session_mod,), _tcl_error):
        session_cls = session_mod.SessionController
    session = session_cls(
        window,
        controls=LiveControls(),
        cameras=cameras,
        recording=SimpleNamespace(
            current_auto_compare=lambda: True, session_running=lambda _running: None
        ),
        modes=modes,
        workflows=SimpleNamespace(session_started=lambda _token: None),
        flags=flags,
        post=post,
        set_exam_mode=lambda _enabled: None,
    )
    session.live = live
    return SimpleNamespace(
        capture=capture,
        service=service,
        modes=modes,
        cameras=cameras,
        session=session,
        live=live,
        events=events,
    )


def make_synthetic_mp4(path: Path, *, frames: int = 6) -> Path:
    writer, actual, _codec = open_video_writer(path, fps=15.0, size=(64, 48))
    try:
        for i in range(frames):
            writer.write(np.full((48, 64, 3), 40 + i * 25, dtype=np.uint8))
    finally:
        writer.release()
    return actual


# ------------------------------------------------------------------ 1. 枚举漂移 0↔1


def test_index_drift_keeps_warmup_session_and_benchmark_specs_aligned(headless_tk) -> None:
    dev_a = CameraDevice("USB Cam (A)", 0, "USB Cam", name_unique=False, device_id=r"\\?\usb#a")
    dev_b = CameraDevice("USB Cam (B)", 1, "USB Cam", name_unique=False, device_id=r"\\?\usb#b")
    h = make_tk_harness(headless_tk, entries=[dev_a, dev_b], second_label=dev_b.label)

    # 枚举重排：硬件 A 从 0 漂移至 1，硬件 B 从 1 漂移至 0
    swapped_b = CameraDevice("USB Cam (B)", 0, "USB Cam", name_unique=False, device_id=r"\\?\usb#b")
    swapped_a = CameraDevice("USB Cam (A)", 1, "USB Cam", name_unique=False, device_id=r"\\?\usb#a")
    h.cameras.entries = [swapped_b, swapped_a]
    h.cameras.source.select_camera(1)
    h.capture.camera_choice.set(swapped_a.label)
    h.capture.camera_choice_2.set(swapped_b.label)

    h.cameras.sync_warmup()
    expected = {
        PRIMARY: CaptureSpec(1, 1920, 1080, "USB Cam", policy="require", device_id=r"\\?\usb#a"),
        SECONDARY: CaptureSpec(0, 1920, 1080, "USB Cam", policy="require", device_id=r"\\?\usb#b"),
    }
    assert h.service.prepared[-1] == expected
    assert session_config(h.modes.session_settings(h.session.collect_state())).cameras == expected
    assert {PRIMARY: h.cameras.spec(1), SECONDARY: h.cameras.spec(0)} == expected


# ------------------------------------------------------------------ 2. 同名双摄与硬件 ID 冲突边界


def test_duplicate_names_blank_ids_and_case_conflict_share_same_rule(headless_tk) -> None:
    same_name_a = CameraDevice("USB Cam", 0, "USB Cam", name_unique=False, device_id=r"\\?\USB#A")
    same_name_b = CameraDevice("USB Cam", 1, "USB Cam", name_unique=False, device_id=r"\\?\usb#b")
    assert not same_camera_device(same_name_a, same_name_b)

    blank_a = CameraDevice("USB Cam", 0, "USB Cam", name_unique=False, device_id="")
    blank_b = CameraDevice("USB Cam", 1, "USB Cam", name_unique=False, device_id="   ")
    assert not same_camera_device(blank_a, blank_b)
    req_blank = InputRequest.camera(blank_a, blank_b)
    assert req_blank.dual and req_blank.capture_specs(size=(1920, 1080))[PRIMARY].device_id is None

    # 不同索引但仅大小写/空白不同的硬件 ID 必须判为同设备
    alias_a = CameraDevice("Front", 0, "Cam", device_id=r"  \\?\USB#SAME  ")
    alias_b = CameraDevice("Side", 1, "Cam", device_id=r"\\?\usb#same")
    assert same_camera_device(alias_a, alias_b)
    with pytest.raises(ValueError, match="两个摄像头不能选同一个"):
        InputRequest.camera(alias_a, alias_b)

    h = make_tk_harness(headless_tk, entries=[alias_a, alias_b], second_label=alias_b.label)
    h.cameras.source.select_camera(0)
    h.capture.camera_choice.set(alias_a.label)
    h.cameras.sync_warmup()
    assert list(h.service.prepared[-1]) == [PRIMARY]
    with pytest.raises(ValueError, match="两个摄像头不能选同一个"):
        h.session.collect_state()
    problem = h.cameras.dual_selection_problem("双摄录制")
    assert problem is not None and "不能同选" in problem


# ------------------------------------------------------------------ 3. 缺名、非法源与单路模式


@pytest.mark.parametrize("bad_name", [None, "", "   "])
def test_missing_or_blank_name_normalizes_expected_name_to_none(bad_name) -> None:
    dev = CameraDevice("Cam 2", 2, bad_name, device_id=r"\\?\USB#DEV2")
    assert device_to_capture_spec(dev, size=(1280, 720), policy="require") == CaptureSpec(
        2, 1280, 720, expected_name=None, policy="require", device_id=r"\\?\usb#dev2"
    )


@pytest.mark.parametrize("raw_bad", ["-1", "abc", "²"])
def test_invalid_camera_value_returns_none_without_crashing(headless_tk, raw_bad: str) -> None:
    h = make_tk_harness(headless_tk, entries=[CameraDevice("摄像头 0", 0)])
    h.cameras.source.kind = "camera"
    h.cameras.source.value = raw_bad
    assert h.cameras.selected_indices() == (None, None)
    with pytest.raises(ValueError, match="请先选择摄像头或视频"):
        h.session.collect_state()


def test_device_for_index_fallback_and_input_request_invariants() -> None:
    fallback = device_for_index([], 3)
    assert fallback.index == 3 and fallback.name is None and fallback.device_id is None
    cam = CameraDevice("摄像头 0", 0)
    for kwargs in (
        {"kind": "camera", "primary_device": None},
        {"kind": "camera", "primary_device": cam, "video_path": Path("a.mp4")},
        {"kind": "video", "primary_device": cam, "video_path": Path("a.mp4")},
        {"kind": "bogus", "primary_device": cam},
    ):
        with pytest.raises(ValueError):
            InputRequest(**kwargs)
    for empty_path in ("", "   ", Path(""), Path(".")):
        with pytest.raises(ValueError):
            InputRequest.video(empty_path)


@pytest.mark.parametrize("secondary", [NO_SECOND_CAMERA, "已失效摄像头"])
def test_single_mode_and_stale_secondary_keep_auto_compare_true(
    headless_tk, secondary: str
) -> None:
    h = make_tk_harness(
        headless_tk,
        entries=[CameraDevice("摄像头 0", 0)],
        second_label=secondary,
        auto_compare=False,
    )
    h.cameras.source.select_camera(0)
    state = h.session.collect_state()
    assert not state.input_request.dual and state.input_request.secondary_ref is None
    assert state.auto_compare is True


# ------------------------------------------------------------------ 4. CLI 数值、数字文件名与反例证伪①②③


def test_parse_cli_source_distinguishes_camera_from_paths_and_rejects_bad_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "0").write_bytes(b"video-named-zero")
    monkeypatch.chdir(tmp_path)

    assert cli.parse_cli_source("0") == CaptureSpec(0)
    assert cli.parse_cli_source("1") == CaptureSpec(1)
    assert cli.parse_cli_source(0) == CaptureSpec(0)
    assert cli.parse_cli_source("./0") == Path("./0")
    assert cli.parse_cli_source(r".\0") == Path(r".\0")
    assert cli.parse_cli_source(Path("0")) == Path("0")
    assert cli.parse_cli_source("demo.mp4") == Path("demo.mp4")
    assert cli.parse_cli_source("²") == Path("²")

    for bad_type in (True, False, 1.5, object()):
        with pytest.raises(TypeError):
            cli.parse_cli_source(bad_type)
    for bad_val in (-1, "", "   ", Path(""), Path("."), Path("   ")):
        with pytest.raises(ValueError):
            cli.parse_cli_source(bad_val)


def test_cli_open_input_counterexamples_and_source_kind_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_services: list[StubCameraService] = []

    def fake_service() -> StubCameraService:
        svc = StubCameraService()
        created_services.append(svc)
        return svc

    monkeypatch.setattr(cli, "CameraService", fake_service)

    # 反例证伪 ①：名为 "0" 的视频会话不得误开 CameraService
    assert isinstance(cli.open_input(video_session("0")), VideoFileInput)
    assert created_services == []

    # 反例证伪 ②：摄像头会话必须完整透传 CaptureSpec，不得降级为裸 CaptureSpec(0)
    rich_spec = CaptureSpec(
        0, 1280, 720, expected_name="Front", policy="require", device_id=r"\\?\usb#f"
    )
    cam_input = cli.open_input(camera_session({PRIMARY: rich_spec}))
    try:
        assert len(created_services) == 1
        assert created_services[0].opened_specs == [{PRIMARY: rich_spec}]
    finally:
        cam_input.close(keep_warm=False)

    # 反例证伪 ③：open_input 拒裸字符串；SessionConfig 校验冲突与非法 source_kind
    with pytest.raises(TypeError):
        cli.open_input("0")
    for kwargs in (
        {"video_path": Path("0"), "source_kind": "camera"},
        {"cameras": {PRIMARY: CaptureSpec(0)}, "source_kind": "video"},
        {"cameras": {PRIMARY: CaptureSpec(0)}, "source_kind": "bogus"},
    ):
        with pytest.raises(ValueError):
            SessionConfig(**kwargs)
    for empty_video in ("", "   ", Path(""), Path(".")):
        with pytest.raises(ValueError):
            video_session(empty_video)


# ------------------------------------------------------------------ 5. CLI 三入口单次分类与 #137 视频导出


def test_cli_entrypoints_classify_once_and_derive_behavior_from_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    classify_calls: list[Any] = []
    real_parse = cli.parse_cli_source
    monkeypatch.setattr(
        cli, "parse_cli_source", lambda src: classify_calls.append(src) or real_parse(src)
    )
    monkeypatch.setattr(cli, "build_stages", lambda _cfg: (None, []))
    monkeypatch.setattr(cli, "open_input", lambda cfg: cfg)
    monkeypatch.setattr(cli.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cli.cv2, "waitKey", lambda _ms: ord("q"))

    titles: list[str] = []
    monkeypatch.setattr(cli.cv2, "imshow", lambda title, _img: titles.append(title))
    captured: list[SessionConfig] = []
    outcome_box: list[SessionOutcome] = [SessionOutcome("completed", None, frames=0)]
    packet = SimpleNamespace(out={PRIMARY: np.zeros((4, 4, 3), dtype=np.uint8)}, captured_at_ns=0)

    class FakeRunner:
        stats = {"captured": 0, "dropped": 0, "capture_started": 0.0, "capture_ended": 0.0}

        def __init__(self, config, _inp, _pose, _stages, _exp, _sink, on_event, *_a, display):
            captured.append(config)
            self.on_event = on_event
            self.display = display

        def run(self) -> SessionOutcome:
            self.on_event(SessionEvent("progress", 1, (1, 2)))
            self.display(packet)
            return outcome_box[0]

    monkeypatch.setattr(cli, "SessionRunner", FakeRunner)
    out = str(tmp_path / "out.mp4")

    cli.run(Path("0"), show=True, out_path=out)
    assert "1/2" in capsys.readouterr().out
    cli.run_parallel(Path("0"), show=True, out_path=out, workers=1)
    assert "1/2" in capsys.readouterr().out
    cli.run_parallel("0", show=True, out_path=out, workers=1)
    assert capsys.readouterr().out == ""
    cli.run_realtime_latest_frame_smoke(Path("0"), show=True, limit_frames=1)
    assert capsys.readouterr().out == ""

    assert classify_calls == [Path("0"), Path("0"), "0", Path("0")]
    assert captured[0].is_file and captured[1].is_file and captured[1].workers == 2
    assert not captured[2].is_file
    assert captured[3].is_file and captured[3].latest_frame is True
    assert titles == [cli.WINDOW_TITLE, cli.WINDOW_TITLE, cli.PARALLEL_TITLE, cli.SMOKE_TITLE]

    outcome_box[0] = SessionOutcome(outcome="failed", status="video-err")
    with pytest.raises(RuntimeError, match="video-err"):
        cli.run_parallel(Path("0"), show=False)
    with pytest.raises(RuntimeError, match="Realtime parallel inference worker failed"):
        cli.run_parallel("0", show=False)


def test_cli_file_run_exports_h264_mp4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = make_synthetic_mp4(tmp_path / "demo.mp4", frames=6)
    out = tmp_path / "out.mp4"
    monkeypatch.setattr(live_stages, "create_engine", lambda *_a, **_k: StubPoseEngine())

    cli.run(src, show=False, out_path=str(out), pose_variant="lite")

    assert is_h264_mp4(out)
    with open_video(out) as reader:
        assert sum(1 for _ in reader) == 6


# ------------------------------------------------------------------ 6. Tk 反例证伪④、快照时点与基准接管


def test_tk_select_video_zero_releases_warmups_and_ignores_secondary(headless_tk) -> None:
    h = make_tk_harness(headless_tk, entries=[CameraDevice("摄像头 1", 1)], second_label="摄像头 1")
    h.cameras.source.select_video("0")
    h.cameras.release_warmups = lambda: h.events.append("release")

    req = h.cameras.input_request(on_conflict="raise")
    assert req is not None and req.is_file and not req.dual
    assert req.video_path == Path("0") and req.secondary_ref is None

    h.session.start()
    assert h.events[:2] == ["release", "live.start"]
    started_cfg = h.live.started_configs[0]
    assert started_cfg.is_file and started_cfg.video_path == Path("0")


def test_tk_snapshot_isolation_mode_overlay_and_switching(headless_tk) -> None:
    dev0 = CameraDevice("Front", 0, "Front", device_id=r"\\?\usb#f")
    dev1 = CameraDevice("Side", 1, "Side", device_id=r"\\?\usb#s")
    h = make_tk_harness(headless_tk, entries=[dev0, dev1], second_label=dev1.label)

    h.cameras.source.select_camera(0)
    frozen = h.session.collect_state()
    # 冻结后再修改 entries：旧快照不得被污染，预热应读取新 entries
    h.cameras.entries = [
        CameraDevice("Front", 0, "Renamed", device_id=r"\\?\usb#new"),
        CameraDevice("Side", 1, "Side", device_id=r"\\?\usb#s"),
    ]
    assert session_config(frozen).cameras[PRIMARY].expected_name == "Front"
    h.cameras.sync_warmup()
    assert h.service.prepared[-1][PRIMARY].expected_name == "Renamed"

    custom = replace(
        frozen,
        capture_size=(1280, 720),
        capture_policy="prefer",
        record_skeleton=True,
        enable_hands=True,
        online_match_enabled=True,
        auto_compare=True,
    )
    expected_flags = {
        "normal": (True, True, True, True),
        "exam": (False, True, True, True),
        "practice": (False, False, False, False),
    }
    for mode in (NORMAL, EXAM, PRACTICE):
        h.modes.enter(mode)
        overlaid = h.modes.session_settings(custom)
        cfg = session_config(overlaid)
        assert cfg.cameras[PRIMARY].size == (1920, 1080)
        assert cfg.cameras[PRIMARY].policy == "require"
        assert cfg.cameras[SECONDARY].size == (1920, 1080)
        assert cfg.cameras[SECONDARY].policy == "require"
        assert (
            overlaid.record_skeleton,
            overlaid.enable_hands,
            overlaid.online_match_enabled,
            overlaid.auto_compare,
        ) == expected_flags[mode.name]
        exp_inf, exp_hands, _exp_match, _exp_auto = expected_flags[mode.name]
        assert cfg.inference is exp_inf
        assert cfg.enable_hands is exp_hands
        assert cfg.online_match is False
        h.modes.leave()

    h.cameras.source.select_video("clip.mp4")
    assert session_config(h.session.collect_state()).is_file
    h.cameras.source.select_camera(0)
    h.capture.camera_choice_2.set(NO_SECOND_CAMERA)
    assert not session_config(h.session.collect_state()).dual
    h.capture.camera_choice_2.set(dev1.label)
    assert session_config(h.session.collect_state()).dual


def test_benchmark_session_load_preserves_claimed_specs(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_configs: list[SessionConfig] = []

    class FakeManager:
        def __init__(self, *, on_event, **_kwargs: Any) -> None:
            self.on_event = on_event
            self.preview = None

        def start(self, config: SessionConfig) -> None:
            seen_configs.append(config)
            self.on_event(SessionEvent("running", 1))
            self.on_event(SessionEvent("ended", 1, SessionOutcome("completed", None, frames=3)))

        def stop(self, _owner: str) -> None:
            return None

        def wait_idle(self, _timeout: float) -> None:
            return None

    monkeypatch.setattr(benchmark_load_mod, "LiveSessionManager", FakeManager)
    base_cfg = camera_session({PRIMARY: CaptureSpec(0, 640, 480)})
    claimed = {
        PRIMARY: CaptureSpec(1, 1920, 1080, "Front", policy="require", device_id=r"\\?\usb#a")
    }
    load = BenchmarkSessionLoad(base_cfg, rotation_of=lambda _role: 0, preview=StubPreviewView())
    result = load(StubCameraStream(claimed), CancelToken(), lambda: None)

    assert len(seen_configs) == 1
    assert seen_configs[0].cameras == claimed and seen_configs[0].source_kind == "camera"
    assert seen_configs[0].loading_raw_preview is False
    assert result["error"] is None and result["frames"] == 3


# ------------------------------------------------------------------ 7. CLI 三处失败释放闭环与旧符号删净


def test_cli_failure_windows_close_private_camera_service_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = cli.build_session_config("0")

    # 窗口 ①：open_stream 抛错
    svc1 = StubCameraService(open_error=RuntimeError("open boom"))
    monkeypatch.setattr(cli, "CameraService", lambda: svc1)
    with pytest.raises(RuntimeError, match="open boom"):
        cli.open_input(cfg)
    assert svc1.close_calls == 1

    # 窗口 ①b：CameraInput 构造读取 stream.specs 抛错
    svc1b = StubCameraService(
        stream_factory=lambda specs: StubCameraStream(specs, specs_error=RuntimeError("specs boom"))
    )
    monkeypatch.setattr(cli, "CameraService", lambda: svc1b)
    with pytest.raises(RuntimeError, match="specs boom"):
        cli.open_input(cfg)
    assert svc1b.close_calls == 1

    # 窗口 ②：SessionRunner 构造抛错
    svc2 = StubCameraService()
    monkeypatch.setattr(cli, "CameraService", lambda: svc2)
    monkeypatch.setattr(cli, "build_stages", lambda _c: (None, []))

    def bad_runner(*_a: Any, **_kw: Any) -> SessionRunner:
        raise RuntimeError("runner init boom")

    monkeypatch.setattr(cli, "SessionRunner", bad_runner)
    with pytest.raises(RuntimeError, match="runner init boom"):
        cli.run("0", show=False)
    assert svc2.close_calls == 1

    # 窗口 ③：wait_ready 失败且 CameraInput.close 抛错，再叠加重复 close()
    streams3: list[StubCameraStream] = []

    def failing_stream(specs: dict[str, CaptureSpec]) -> StubCameraStream:
        st = StubCameraStream(
            specs, ready_error=RuntimeError("ready boom"), close_error=RuntimeError("close boom")
        )
        streams3.append(st)
        return st

    svc3 = StubCameraService(stream_factory=failing_stream)
    monkeypatch.setattr(cli, "CameraService", lambda: svc3)
    frame_input = cli.open_input(cfg)
    with pytest.raises(RuntimeError, match="ready boom"):
        frame_input.wait_ready(CancelToken())
    with pytest.raises(RuntimeError, match="close boom"):
        frame_input.close(keep_warm=True)
    frame_input.close(keep_warm=False)
    frame_input.close(keep_warm=True)
    assert streams3[0].close_calls == 1 and svc3.close_calls == 1


def test_old_symbols_removed_and_device_to_capture_spec_is_single_entry(
    headless_tk, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not hasattr(CameraController, "camera_names")
    assert not hasattr(CameraController, "camera_device_ids")
    assert not hasattr(session_config_mod, "session_spec")
    ui_field_names = {f.name for f in fields(UiState)}
    assert not (ui_field_names & {"source", "source2", "camera_names", "camera_device_ids"})
    assert "input_request" in ui_field_names

    src = InputSourceState()
    src.select_video("0")
    req = resolve_input_request(src, [CameraDevice("摄像头 0", 0)], secondary_label="摄像头 0")
    assert req is not None and req.is_file and req.video_path == Path("0")

    sentinel = CaptureSpec(7, 320, 240, "Sentinel", policy="prefer", device_id=r"\\?\usb#s")
    monkeypatch.setattr(
        input_source_mod,
        "device_to_capture_spec",
        lambda _dev, *, size, policy="prefer": sentinel,
    )
    h = make_tk_harness(
        headless_tk, entries=[CameraDevice("Front", 0, "Front", device_id=r"\\?\usb#f")]
    )
    h.cameras.source.select_camera(0)
    h.cameras.sync_warmup()
    assert h.service.prepared[-1][PRIMARY] == sentinel
    assert session_config(h.session.collect_state()).cameras[PRIMARY] == sentinel
    assert h.cameras.spec(0) == sentinel
