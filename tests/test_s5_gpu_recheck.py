# -*- coding: utf-8 -*-
"""S5 GPU recheck decision gate regression tests (YOLO migration Issue #23)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from analysis import (  # noqa: E402
    bench_annotate_cases,
    bench_annotate_fps,
    bench_annotate_metrics,
    bench_annotate_yolo,
)
from core.pose.backends.yolo import BODY_CORE_V1_VALID_INDICES, FrameResult, Landmark  # noqa: E402


def test_benchmark_env_only_writes_probe_json(tmp_path, monkeypatch):
    monkeypatch.setattr(
        bench_annotate_fps,
        "collect_env",
        lambda: {
            "python": "test",
            "opencv": "test",
            "torch_cuda_available": False,
        },
    )

    out_dir = tmp_path / "gpu_recheck"
    rc = bench_annotate_fps.main(["--out", str(out_dir), "--env-only"])

    assert rc == 0
    env_path = out_dir / "gpu_recheck_env.json"
    assert env_path.exists()
    env = json.loads(env_path.read_text(encoding="utf-8"))
    for key in ("python", "opencv", "torch_cuda_available"):
        assert key in env


def test_body_core_jitter_helper_uses_only_consecutive_full_valid_frames():
    row_0 = bench_annotate_yolo.body_core_xy_from_frame(_frame_with_shift(0.0), 0.6)
    row_1 = bench_annotate_yolo.body_core_xy_from_frame(_frame_with_shift(0.01), 0.6)
    assert row_0 is not None
    assert row_1 is not None

    jitter = bench_annotate_yolo.body_core_jitter_median([row_0, row_1, None, row_1])
    assert jitter == pytest.approx(0.01, abs=1e-6)


def test_csv_schema_contains_gpu_recheck_metric_fields(tmp_path):
    csv_path = tmp_path / "bench.csv"
    bench_annotate_metrics.write_csv(
        csv_path,
        [
            {
                "sample_id": "s",
                "case": "yolo_body_only",
                "backend": "yolo",
                "device": "cuda",
                "delegate": "pytorch",
                "active_delegate": "pytorch",
                "delegate_fallback_reason": None,
                "imgsz": 640,
                "half": True,
                "adapter_warmup": True,
                "warmup_shape": "640x640x3",
                "status": "ok",
                "frames": 1,
                "warmup_frames": 10,
                "timed_frames": 1,
                "peak_rss_mb": 100.0,
                "rss_delta_mb": 10.0,
                "timed_latency_ms_p50": 10.0,
                "timed_latency_ms_p90": 10.0,
                "timed_latency_ms_p99": 10.0,
                "yolo_raw_infer_latency_ms_p50": 8.0,
                "yolo_raw_infer_latency_ms_p90": 8.0,
                "yolo_raw_infer_latency_ms_p99": 8.0,
                "yolo_raw_infer_fps": 99.0,
                "yolo_miss_rate": 0.0,
                "yolo_body_core_jitter_median": 0.01,
                "max_persons": 1,
                "multi_person_frames": 0,
                "review_required": False,
                "gate_status": "ok",
            }
        ],
    )

    text = csv_path.read_text(encoding="utf-8-sig")
    assert "yolo_raw_infer_fps" in text
    assert "yolo_miss_rate" in text
    assert "warmup_frames" in text
    assert "active_delegate" in text
    assert "delegate_fallback_reason" in text
    assert "imgsz" in text
    assert "adapter_warmup" in text
    assert "warmup_shape" in text
    assert "timed_frames" in text
    assert "peak_rss_mb" in text
    assert "rss_delta_mb" in text
    assert "timed_latency_ms_p50" in text
    assert "yolo_raw_infer_latency_ms_p99" in text
    assert "max_persons" in text
    assert "review_required" in text
    assert "yolo_body_core_jitter_median" in text


def test_default_cases_keep_cpu_baseline_when_cuda_is_requested():
    cases = {case.name: case for case in bench_annotate_cases.default_cases("cuda")}

    assert cases["mediapipe_pose_only"].backend == "mediapipe"
    assert cases["mediapipe_pose_only"].device == "cpu"
    assert cases["mediapipe_pose_only"].delegate == "cpu"
    assert not cases["mediapipe_pose_only"].requires_cuda

    assert cases["yolo_cpu_body_only"].backend == "yolo"
    assert cases["yolo_cpu_body_only"].device == "cpu"
    assert cases["yolo_cpu_body_only"].delegate == "pytorch"
    assert not cases["yolo_cpu_body_only"].requires_cuda

    assert cases["yolo_body_only"].device == "cuda"
    assert cases["yolo_body_only"].requires_cuda
    assert cases["yolo_body_only"].imgsz == 640
    assert not cases["yolo_body_only"].half
    assert not cases["yolo_body_only"].adapter_warmup

    assert cases["yolo_body_only_fp16_640"].device == "cuda"
    assert cases["yolo_body_only_fp16_640"].requires_cuda
    assert cases["yolo_body_only_fp16_640"].imgsz == 640
    assert cases["yolo_body_only_fp16_640"].half
    assert cases["yolo_body_only_fp16_640"].adapter_warmup
    assert cases["yolo_body_only_fp16_640"].warmup_shape == (640, 640, 3)

    assert cases["yolo_body_only_fp16_512"].imgsz == 512
    assert cases["yolo_body_only_fp16_512"].half
    assert cases["yolo_body_only_fp16_512"].warmup_shape == (512, 512, 3)


def test_mediapipe_gpu_cases_are_explicit_opt_in():
    default_cases = {case.name: case for case in bench_annotate_cases.default_cases("cuda")}
    assert "mediapipe_gpu_pose_only" not in default_cases
    assert "mediapipe_gpu_pose_hands" not in default_cases

    gpu_cases = {
        case.name: case
        for case in bench_annotate_cases.default_cases("cuda", include_mediapipe_gpu=True)
    }

    assert gpu_cases["mediapipe_pose_only"].delegate == "cpu"
    assert gpu_cases["mediapipe_pose_hands"].delegate == "cpu"
    assert gpu_cases["mediapipe_gpu_pose_only"].backend == "mediapipe"
    assert gpu_cases["mediapipe_gpu_pose_only"].device == "gpu"
    assert gpu_cases["mediapipe_gpu_pose_only"].delegate == "gpu"
    assert gpu_cases["mediapipe_gpu_pose_only"].enable_hands is False
    assert gpu_cases["mediapipe_gpu_pose_hands"].delegate == "gpu"
    assert gpu_cases["mediapipe_gpu_pose_hands"].enable_hands is True
    assert not gpu_cases["mediapipe_gpu_pose_hands"].requires_cuda


def test_mediapipe_only_cli_filters_every_yolo_case(tmp_path):
    samples_path = tmp_path / "samples.json"
    samples_path.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "id": "missing",
                        "path": "missing.mp4",
                        "view": "front",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"

    exit_code = bench_annotate_fps.main(
        [
            "--samples",
            str(samples_path),
            "--asset-root",
            str(tmp_path),
            "--out",
            str(out_dir),
            "--include-mediapipe-gpu",
            "--mediapipe-only",
        ]
    )

    assert exit_code == 1
    payload = json.loads((out_dir / "annotate_fps_gpu_recheck.json").read_text(encoding="utf-8"))
    assert payload["mediapipe_only"] is True
    assert {record["case"] for record in payload["records"]} == {
        "mediapipe_pose_only",
        "mediapipe_pose_hands",
        "mediapipe_gpu_pose_only",
        "mediapipe_gpu_pose_hands",
    }
    assert {record["backend"] for record in payload["records"]} == {"mediapipe"}


def test_mediapipe_runner_passes_delegate_to_pipeline(tmp_path, monkeypatch):
    captured_cfgs = []

    class FakePipeline:
        def __init__(self, *, models_dir, cfg, **_kwargs) -> None:
            captured_cfgs.append(cfg)

    from core.pose import engine  # P2：构造统一经 create_engine

    monkeypatch.setattr(engine, "PoseEngine", FakePipeline)

    runner = bench_annotate_fps._make_runner(
        bench_annotate_cases.BenchCase("mediapipe_gpu_pose_only", "mediapipe", False, "gpu", "gpu"),
        models_dir=tmp_path,
        pose_variant="full",
        yolo_model=tmp_path / "model.pt",
        valid_conf_thr=0.6,
    )

    assert isinstance(runner, FakePipeline)
    assert captured_cfgs
    assert captured_cfgs[0].delegate == "gpu"
    assert captured_cfgs[0].enable_hands is False


def test_exported_yolo_model_delegate_is_inferred_from_suffix():
    assert bench_annotate_cases.infer_yolo_delegate(Path("yolo11n-pose.pt")) == "pytorch"
    assert bench_annotate_cases.infer_yolo_delegate(Path("yolo11n-pose.onnx")) == "onnxruntime"
    assert bench_annotate_cases.infer_yolo_delegate(Path("yolo11n-pose.engine")) == "tensorrt"


def test_exported_yolo_default_cases_skip_pytorch_only_fp16_variants():
    cases = {
        case.name: case
        for case in bench_annotate_cases.default_cases("cuda", yolo_delegate="onnxruntime")
    }

    assert cases["yolo_body_only"].delegate == "onnxruntime"
    assert cases["yolo_body_mp_hands"].delegate == "onnxruntime"
    assert "yolo_cpu_body_only" not in cases
    assert "yolo_cpu_body_mp_hands" not in cases
    assert "yolo_body_only_fp16_640" not in cases
    assert "yolo_body_mp_hands_fp16_640" not in cases
    assert "yolo_body_only_fp16_512" not in cases
    assert "yolo_body_mp_hands_fp16_512" not in cases


def test_timing_metrics_separate_warmup_and_timed_latency():
    warmup = bench_annotate_metrics.FrameLoopStats(
        frames=2,
        wall_sec=0.9,
        wall_latencies_sec=(0.5, 0.4),
        infer_latencies_sec=(0.3, 0.2),
    )
    timed = bench_annotate_metrics.FrameLoopStats(
        frames=3,
        wall_sec=0.06,
        wall_latencies_sec=(0.01, 0.02, 0.03),
        infer_latencies_sec=(0.004, 0.006, 0.008),
    )

    metrics = bench_annotate_metrics.timing_metrics(timed=timed, warmup=warmup)

    assert metrics["frames"] == 3
    assert metrics["timed_frames"] == 3
    assert metrics["warmup_frames"] == 2
    assert metrics["cold_first_infer_sec"] == 0.3
    assert metrics["cold_first_annotate_sec"] == 0.5
    assert metrics["annotate_fps"] == 50.0
    assert metrics["timed_latency_ms_p50"] == 20.0
    assert metrics["timed_latency_ms_p90"] == 28.0
    assert metrics["yolo_raw_infer_latency_ms_p50"] == 6.0


def test_frame_loop_records_peak_process_rss(monkeypatch):
    rss_values = iter((100, 120, 115))

    class FakeRunner:
        last_yolo_raw_infer_sec = None

        def annotate(self, frame, *, timestamp_ms: int) -> None:
            pass

    monkeypatch.setattr(bench_annotate_fps, "_process_rss_bytes", lambda: next(rss_values))

    stats = bench_annotate_fps._run_frame_loop(
        frames=[object(), object()],
        runner=FakeRunner(),
        fps_for_ts=30.0,
        frame_limit=None,
    )

    assert stats.peak_rss_bytes == 120


def test_bench_sample_yolo_warmup_is_reset_before_timed_metrics(tmp_path, monkeypatch):
    video_path = tmp_path / "sample.mp4"
    video_path.write_bytes(b"fake video")
    sample = bench_annotate_cases.Sample("s", video_path, expected_frames=2)
    calls: list[str] = []

    class FakeCap:
        def __init__(self, path: str) -> None:
            self.path = path
            self.index = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            return 30.0

        def read(self):
            if self.index >= 2:
                return False, None
            self.index += 1
            return True, object()

        def release(self) -> None:
            pass

    class FakeYoloRunner:
        last_yolo_raw_infer_sec: float | None = None
        active_delegate = "pytorch"
        delegate_fallback_reason = None

        def __init__(self) -> None:
            self.frames = 0
            self.yolo_raw_infer_sec = 0.0
            self.closed = False

        def warmup_raw_infer(self, frame) -> float:
            calls.append("warmup")
            self.frames += 1
            self.yolo_raw_infer_sec += 0.5
            self.last_yolo_raw_infer_sec = 0.5
            return 0.5

        def reset_metrics(self) -> None:
            calls.append("reset")
            self.frames = 0
            self.yolo_raw_infer_sec = 0.0
            self.last_yolo_raw_infer_sec = None

        def annotate(self, frame, *, timestamp_ms: int):
            calls.append(f"timed:{timestamp_ms}")
            self.frames += 1
            self.yolo_raw_infer_sec += 0.01
            self.last_yolo_raw_infer_sec = 0.01
            return frame

        def metrics(self) -> dict[str, float | None]:
            calls.append("metrics")
            return {
                "yolo_raw_infer_sec": round(self.yolo_raw_infer_sec, 4),
                "yolo_raw_infer_fps": round(self.frames / self.yolo_raw_infer_sec, 3),
                "yolo_miss_rate": 0.0,
                "yolo_body_core_full_valid_rate": 1.0,
                "yolo_body_core_missing_rate": 0.0,
                "yolo_body_core_jitter_median": 0.0,
                "max_persons": 1,
                "multi_person_frames": 0,
                "review_required": False,
                "gate_status": "ok",
            }

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)  # core.media 解码时取 cv2.VideoCapture
    monkeypatch.setattr(bench_annotate_fps, "time", _FakeTime())
    monkeypatch.setattr(
        bench_annotate_fps,
        "_make_runner",
        lambda *args, **kwargs: FakeYoloRunner(),
    )

    record = bench_annotate_fps.bench_sample(
        sample,
        bench_annotate_cases.BenchCase("yolo_body_only", "yolo", False, "cuda", "pytorch"),
        models_dir=tmp_path,
        pose_variant="full",
        yolo_model=tmp_path / "model.pt",
        limit_frames=1,
        warmup_frames=1,
        valid_conf_thr=0.6,
    )

    assert calls == ["warmup", "reset", "timed:0", "metrics"]
    assert record["status"] == "ok"
    assert record["warmup_frames"] == 1
    assert record["timed_frames"] == 1
    assert record["cold_first_infer_sec"] == 0.5
    assert record["yolo_raw_infer_sec"] == 0.01
    assert record["yolo_raw_infer_fps"] == 100.0
    assert record["yolo_raw_infer_latency_ms_p50"] == 10.0
    assert record["max_persons"] == 1
    assert record["multi_person_frames"] == 0
    assert record["review_required"] is False
    assert record["gate_status"] == "ok"

    json.dumps(
        {
            "status": "ok",
            "records": [record],
        },
        ensure_ascii=False,
    )
    for field in (
        "backend",
        "device",
        "delegate",
        "active_delegate",
        "delegate_fallback_reason",
        "imgsz",
        "half",
        "adapter_warmup",
        "warmup_shape",
        "warmup_frames",
        "timed_frames",
        "init_sec",
        "peak_rss_mb",
        "rss_delta_mb",
        "cold_first_infer_sec",
        "timed_latency_ms_p50",
        "timed_latency_ms_p90",
        "timed_latency_ms_p99",
        "yolo_raw_infer_latency_ms_p50",
        "yolo_raw_infer_latency_ms_p90",
        "yolo_raw_infer_latency_ms_p99",
        "yolo_raw_infer_fps",
        "yolo_miss_rate",
        "max_persons",
        "multi_person_frames",
        "review_required",
        "gate_status",
        "yolo_body_core_jitter_median",
    ):
        assert field in record


class _FakeTime:
    def __init__(self) -> None:
        self.value = 0.0

    def perf_counter(self) -> float:
        self.value += 0.01
        return self.value

    def strftime(self, fmt: str) -> str:
        return "2026-06-01 00:00:00"


def _frame_with_shift(shift: float) -> FrameResult:
    landmarks = [Landmark(x=0.0, y=0.0, confidence=None, synthetic=True) for _ in range(33)]
    for order, idx in enumerate(BODY_CORE_V1_VALID_INDICES):
        landmarks[idx] = Landmark(
            x=0.1 + shift + order * 0.001,
            y=0.2 + order * 0.001,
            confidence=0.9,
            synthetic=False,
        )
    return FrameResult(pose33=tuple(landmarks), meta={"num_persons": 1})


_LEGACY_TOP_KEYS = {
    "generated_at",
    "environment",
    "status",
    "requested_device",
    "include_mediapipe_gpu",
    "mediapipe_only",
    "warmup_frames",
    "samples_total",
    "records",
}
_SUMMARY_TOP_KEYS = {"status", "report_status", "run_status", "exit_code", "summary"}
_STUB_ENV = {"python": "test", "opencv": "test", "torch_cuda_available": False}


def _stub_env(monkeypatch) -> None:
    monkeypatch.setattr(bench_annotate_fps, "collect_env", lambda: dict(_STUB_ENV))


def _write_samples(tmp_path: Path, samples: list[dict[str, object]]) -> Path:
    path = tmp_path / "samples.json"
    path.write_text(json.dumps({"samples": samples}), encoding="utf-8")
    return path


def _run_main(tmp_path: Path, samples_path: Path, *extra: str) -> tuple[int, Path]:
    out_dir = tmp_path / "out"
    args = ["--samples", str(samples_path), "--asset-root", str(tmp_path), "--out", str(out_dir)]
    return bench_annotate_fps.main([*args, *extra]), out_dir


def _assert_summary(
    payload: dict[str, object],
    run_status: str,
    exit_code: int,
    *,
    counts: tuple[int, int, int, int, int],
    env_only: bool = False,
) -> None:
    total, ok, skipped, error, unknown = counts
    assert payload["report_status"] == "ok"
    assert payload["status"] == payload["run_status"] == run_status
    assert payload["exit_code"] == exit_code and type(payload["exit_code"]) is int
    assert payload["summary"] == {
        "report_status": "ok",
        "run_status": run_status,
        "exit_code": exit_code,
        "env_only": env_only,
        "records_total": total,
        "ok_count": ok,
        "skipped_count": skipped,
        "error_count": error,
        "unknown_count": unknown,
    }
    assert ok + skipped + error + unknown == total


@pytest.mark.parametrize(
    ("records", "env_only", "expected_status", "expected_exit", "counts"),
    [
        ([{"status": "ok"}, {"status": "ok"}], False, "ok", 0, (2, 2, 0, 0, 0)),
        ([{"status": "ok"}, {"status": "skipped"}], False, "partial_skipped", 1, (2, 1, 1, 0, 0)),
        ([{"status": "skipped"}, {"status": "skipped"}], False, "skipped", 1, (2, 0, 2, 0, 0)),
        ([{"status": "ok"}, {"status": "error"}], False, "partial_failure", 1, (2, 1, 0, 1, 0)),
        (
            [{"status": "ok"}, {"status": "error"}, {"status": "skipped"}],
            False,
            "partial_failure",
            1,
            (3, 1, 1, 1, 0),
        ),
        ([{"status": "error"}, {"status": "error"}], False, "failed", 1, (2, 0, 0, 2, 0)),
        ([{"status": "error"}, {"status": "skipped"}], False, "failed", 1, (2, 0, 1, 1, 0)),
        ([], False, "empty", 1, (0, 0, 0, 0, 0)),
        ([], True, "env_only", 0, (0, 0, 0, 0, 0)),
        ([{"status": "weird"}, {}], False, "failed", 1, (2, 0, 0, 0, 2)),
        (
            [{"status": "ok"}, {"status": "weird"}, {}],
            False,
            "partial_failure",
            1,
            (3, 1, 0, 0, 2),
        ),
    ],
)
def test_summarize_bench_run_status_and_counts(
    records, env_only, expected_status, expected_exit, counts
):
    summary = bench_annotate_metrics.summarize_bench_run((r for r in records), env_only=env_only)
    assert isinstance(summary, bench_annotate_metrics.BenchRunSummary)
    assert bench_annotate_metrics.RUN_STATUS_EXIT_CODES[expected_status] == expected_exit
    _assert_summary(
        summary.payload_fields(), expected_status, expected_exit, counts=counts, env_only=env_only
    )
    for key in (
        "exit_code",
        "records_total",
        "ok_count",
        "skipped_count",
        "error_count",
        "unknown_count",
    ):
        assert type(summary.to_dict()[key]) is int


def test_summarize_bench_run_rejects_invalid_inputs_and_exit_map_is_immutable():
    with pytest.raises(ValueError):
        bench_annotate_metrics.summarize_bench_run([{"status": "ok"}], env_only=True)
    for bad_records, bad_env_only in (
        ((), 1),
        ({"status": "ok"}, False),
        ("ok", False),
        (b"ok", False),
    ):
        with pytest.raises(TypeError):
            bench_annotate_metrics.summarize_bench_run(bad_records, env_only=bad_env_only)
    with pytest.raises(TypeError):
        bench_annotate_metrics.RUN_STATUS_EXIT_CODES["ok"] = 2


def test_main_all_ok_writes_consistent_summary_and_csv(tmp_path, monkeypatch):
    _stub_env(monkeypatch)
    (tmp_path / "ok.mp4").write_bytes(b"placeholder")
    samples_path = _write_samples(tmp_path, [{"id": "ok", "path": "ok.mp4"}])
    monkeypatch.setattr(
        bench_annotate_fps,
        "bench_sample",
        lambda sample, case, **_kw: {
            **bench_annotate_cases.case_record(sample, case, status="ok", error=""),
            "frames": 1,
            "timed_frames": 1,
        },
    )
    rc, out_dir = _run_main(tmp_path, samples_path, "--mediapipe-only")
    assert rc == 0
    payload = json.loads((out_dir / "annotate_fps_gpu_recheck.json").read_text(encoding="utf-8"))
    assert _LEGACY_TOP_KEYS | _SUMMARY_TOP_KEYS <= payload.keys()
    assert not (_SUMMARY_TOP_KEYS & payload["environment"].keys())
    assert json.loads((out_dir / "gpu_recheck_env.json").read_text(encoding="utf-8")) == _STUB_ENV
    _assert_summary(payload, "ok", 0, counts=(2, 2, 0, 0, 0))
    with (out_dir / "annotate_fps_gpu_recheck.csv").open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    assert tuple(reader.fieldnames or ()) == bench_annotate_metrics.CSV_COLUMNS
    assert len(rows) == 2 and {row["status"] for row in rows} == {"ok"}


@pytest.mark.parametrize(
    ("mode", "expected_err"),
    [("missing_video", "video_missing"), ("runner_exception", "Missing model")],
)
def test_main_partial_failure_missing_and_exception(tmp_path, monkeypatch, mode, expected_err):
    _stub_env(monkeypatch)
    (tmp_path / "a.mp4").write_bytes(b"placeholder")
    if mode == "runner_exception":
        (tmp_path / "b.mp4").write_bytes(b"placeholder")
    samples_path = _write_samples(
        tmp_path, [{"id": "a", "path": "a.mp4"}, {"id": "b", "path": "b.mp4"}]
    )

    def fake_bench_sample(sample, case, **_kw):
        if mode == "runner_exception" and sample.sample_id == "b":
            raise FileNotFoundError("Missing model")
        return bench_annotate_cases.case_record(sample, case, status="ok", error="")

    monkeypatch.setattr(bench_annotate_fps, "bench_sample", fake_bench_sample)
    rc, out_dir = _run_main(tmp_path, samples_path, "--mediapipe-only")
    assert rc == 1
    payload = json.loads((out_dir / "annotate_fps_gpu_recheck.json").read_text(encoding="utf-8"))
    _assert_summary(payload, "partial_failure", 1, counts=(4, 2, 0, 2, 0))
    errors = [rec for rec in payload["records"] if rec["status"] == "error"]
    assert len(errors) == 2 and all(expected_err in rec["error"] for rec in errors)
    required = {
        "sample_id",
        "video",
        "case",
        "backend",
        "hands",
        "device",
        "delegate",
        "imgsz",
        "half",
        "adapter_warmup",
        "warmup_shape",
        "status",
        "error",
    }
    assert all(required <= rec.keys() for rec in errors)


@pytest.mark.parametrize(
    ("filename", "content", "expected_err"),
    [("missing.mp4", None, "video_missing"), ("corrupt.mp4", b"not a video", "Cannot open video:")],
)
def test_main_all_failed_missing_and_corrupt_video(
    tmp_path, monkeypatch, filename, content, expected_err
):
    _stub_env(monkeypatch)
    if content is not None:
        (tmp_path / filename).write_bytes(content)
    samples_path = _write_samples(tmp_path, [{"id": "bad", "path": filename}])
    rc, out_dir = _run_main(tmp_path, samples_path, "--mediapipe-only")
    assert rc == 1
    payload = json.loads((out_dir / "annotate_fps_gpu_recheck.json").read_text(encoding="utf-8"))
    _assert_summary(payload, "failed", 1, counts=(2, 0, 0, 2, 0))
    assert all(
        rec["status"] == "error" and expected_err in rec["error"] for rec in payload["records"]
    )


@pytest.mark.parametrize("full_skip", [False, True])
def test_main_env_skipped_partial_and_full(tmp_path, monkeypatch, full_skip):
    _stub_env(monkeypatch)
    (tmp_path / "a.mp4").write_bytes(b"placeholder")
    samples_path = _write_samples(tmp_path, [{"id": "a", "path": "a.mp4"}])
    if full_skip:
        cuda_case = bench_annotate_cases.BenchCase(
            "yolo_cuda", "yolo", False, "cuda", "pytorch", requires_cuda=True
        )
        monkeypatch.setattr(bench_annotate_fps, "default_cases", lambda *_a, **_kw: [cuda_case])
    monkeypatch.setattr(
        bench_annotate_fps,
        "bench_sample",
        lambda sample, case, **_kw: bench_annotate_cases.case_record(
            sample, case, status="ok", error=""
        ),
    )
    rc, out_dir = _run_main(tmp_path, samples_path, "--device", "cuda")
    assert rc == 1
    payload = json.loads((out_dir / "annotate_fps_gpu_recheck.json").read_text(encoding="utf-8"))
    expected = ("skipped", (1, 0, 1, 0, 0)) if full_skip else ("partial_skipped", (10, 4, 6, 0, 0))
    _assert_summary(payload, expected[0], 1, counts=expected[1])
    skipped = [rec for rec in payload["records"] if rec["status"] == "skipped"]
    assert all(rec["error"] == "torch_cuda_unavailable" for rec in skipped)


def test_main_empty_samples_returns_failure(tmp_path, monkeypatch):
    _stub_env(monkeypatch)
    rc, out_dir = _run_main(tmp_path, _write_samples(tmp_path, []))
    assert rc == 1
    payload = json.loads((out_dir / "annotate_fps_gpu_recheck.json").read_text(encoding="utf-8"))
    assert payload["samples_total"] == 0 and payload["records"] == []
    _assert_summary(payload, "empty", 1, counts=(0, 0, 0, 0, 0))


@pytest.mark.parametrize("preexisting", [False, True])
def test_main_env_only_writes_summary_without_touching_reports(tmp_path, monkeypatch, preexisting):
    _stub_env(monkeypatch)
    out_dir = tmp_path / "out"
    json_path = out_dir / "annotate_fps_gpu_recheck.json"
    csv_path = out_dir / "annotate_fps_gpu_recheck.csv"
    if preexisting:
        out_dir.mkdir()
        json_path.write_bytes(b'{"old": 1}')
        csv_path.write_bytes(b"old,csv\n")
    rc = bench_annotate_fps.main(["--out", str(out_dir), "--env-only"])
    assert rc == 0
    env_payload = json.loads((out_dir / "gpu_recheck_env.json").read_text(encoding="utf-8"))
    assert all(env_payload[k] == v for k, v in _STUB_ENV.items())
    _assert_summary(env_payload, "env_only", 0, counts=(0, 0, 0, 0, 0), env_only=True)
    if preexisting:
        assert json_path.read_bytes() == b'{"old": 1}' and csv_path.read_bytes() == b"old,csv\n"
    else:
        assert not json_path.exists() and not csv_path.exists()


def test_main_invalid_args_and_missing_manifest(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        bench_annotate_fps.main(["--out", str(out_dir), "--pose-variant", "invalid"])
    assert exc.value.code == 2 and not out_dir.exists()
    _stub_env(monkeypatch)
    with pytest.raises(FileNotFoundError):
        bench_annotate_fps.main(["--samples", str(tmp_path / "nope.json"), "--out", str(out_dir)])
    assert not (out_dir / "annotate_fps_gpu_recheck.json").exists()
