# -*- coding: utf-8 -*-
"""artifact root 统一回归（YOLO 迁移 S1 / Issue #6 Part A）。

为什么需要它
------------
Issue #6 把散落各处的 ``Path(__file__).resolve().parent / "models|templates|outputs"``
统一收口到 ``core.foundation.paths``（原 ``core/paths.py``），三个顶层产物根一律锚定仓库根（``core/`` 的父目录）。
本测试验证：
  1. ``models_dir/templates_dir/outputs_dir`` 全部位于同一 ``repo_root()`` 下，
     且等于 ``<repo_root>/models|templates|outputs``；
  2. ``repo_root()`` 等于 ``core/__file__`` 的父父目录（即真正的仓库根）；
  3. 重定向 ``paths.repo_root`` 到隔离临时根并切换 CWD 后，空白根目录会创建
     ``models``/``templates``/``outputs``，且三类代表性生产消费入口均锚定临时根，
     不在 CWD 留下残留产物。

验收命令
--------
    .\\.venv\\Scripts\\python.exe -m pytest tests\\test_artifact_roots.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import core  # noqa: E402
from core.foundation import paths  # noqa: E402

_FIXTURE_RAW = _REPO_ROOT / "tests" / "fixtures" / "pose33_v3" / "front_src_raw.npz"


def _setup_redirected_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    fake_root = tmp_path / "artifact_root"
    work_cwd = tmp_path / "other_cwd"
    work_cwd.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: fake_root)
    monkeypatch.chdir(work_cwd)
    return fake_root, work_cwd


def _load_fixture_pose_sequence(video_path: Path, *, pose_variant: str = "lite"):
    from core.pose import FORMAL, EngineSpec, PoseSequence, SourceMeta
    from core.pose.validity import DEFAULT_VALID_CONF_THR, MEDIAPIPE_VALIDITY_POLICY

    raw = np.load(_FIXTURE_RAW)["landmarks"]
    count = int(raw.shape[0])
    return PoseSequence(
        landmarks=raw.astype(np.float64),
        detected=np.ones((count,), dtype=bool),
        decoded=np.ones((count,), dtype=bool),
        frame_index=np.arange(count, dtype=int),
        t_ms=np.round(np.arange(count) * 1000.0 / 30.0).astype(int),
        source_wh=np.tile(np.array([[640, 480]], dtype=int), (count, 1)),
        meta=SourceMeta(
            video=str(video_path),
            fps=30.0,
            fps_reported=30.0,
            frame_count=count,
            width=640,
            height=480,
            engine=EngineSpec(pose_variant=pose_variant),
            profile=FORMAL.name,
            tracking="sequential",
            validity_policy=MEDIAPIPE_VALIDITY_POLICY,
            valid_conf_thr=DEFAULT_VALID_CONF_THR,
            frames_scanned=count,
        ),
    )


# --------------------------------------------------------------------------- #
# 1) 三个根都在同一 repo_root 下，且路径精确相等
# --------------------------------------------------------------------------- #
def test_roots_under_same_repo_root():
    root = paths.repo_root()
    assert paths.models_dir() == root / "models"
    assert paths.templates_dir() == root / "templates"
    assert paths.outputs_dir() == root / "outputs"
    # 三者共享同一父目录（repo_root）
    assert paths.models_dir().parent == root
    assert paths.templates_dir().parent == root
    assert paths.outputs_dir().parent == root


def test_repo_root_is_parent_of_core_package():
    # repo_root 必须等于 core 包目录的父目录（即真正的仓库根）。
    core_file = Path(core.__file__).resolve()
    assert paths.repo_root() == core_file.parents[1]


def test_dirs_exist_after_resolve():
    # 解析后目录应已存在（mkdir(parents=True, exist_ok=True)）。
    assert paths.models_dir().is_dir()
    assert paths.templates_dir().is_dir()
    assert paths.outputs_dir().is_dir()


def test_resolve_creates_missing_artifact_dirs_under_redirected_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_root = tmp_path / "fresh_root"
    monkeypatch.setattr(paths, "repo_root", lambda: fake_root)
    for name, resolver in (
        ("models", paths.models_dir),
        ("templates", paths.templates_dir),
        ("outputs", paths.outputs_dir),
    ):
        target = fake_root / name
        assert not target.exists()
        resolved = resolver()
        assert resolved == target
        assert resolved.is_dir()


def test_models_consumers_resolve_under_redirected_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from core.pose import EngineSpec, ModelMissing, create_engine, model_available, pose_model_spec

    fake_root, work_cwd = _setup_redirected_root(tmp_path, monkeypatch)
    expected_model = fake_root / "models" / pose_model_spec("lite").filename

    assert not model_available("lite")
    with pytest.raises(ModelMissing) as exc_info:
        create_engine(EngineSpec(pose_variant="lite"), download=False, missing_hint="pose_path")
    assert str(expected_model) in exc_info.value.hint

    expected_model.parent.mkdir(parents=True, exist_ok=True)
    expected_model.write_bytes(b"stub-model")
    assert model_available("lite")
    assert list(work_cwd.iterdir()) == []


def test_templates_consumers_resolve_under_redirected_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import core.services.templates as services_templates
    from apps.cli import make_template, match_template
    from core.services import create_template_from_video, planned_template_paths

    fake_root, work_cwd = _setup_redirected_root(tmp_path, monkeypatch)
    expected_dir = fake_root / "templates"
    video = tmp_path / "直拳示例.mp4"
    video.write_bytes(b"video")

    def fake_extract(video_path, *_args, **kwargs):
        return _load_fixture_pose_sequence(Path(video_path), pose_variant="lite")

    monkeypatch.setattr(services_templates, "extract_pose_sequence", fake_extract)
    created = create_template_from_video(
        video, pose_variant="lite", auto_crop=False, validate_quality=False
    )
    assert created == expected_dir / f"{video.stem}_lite.npz"
    assert created.is_file()

    planned = planned_template_paths("测试动作", views=("front", "side"))
    assert set(planned.keys()) == {"front", "side"}
    assert all(p.parent == expected_dir for p in planned.values())

    cli_video = tmp_path / "命令行示例.mp4"
    cli_video.write_bytes(b"video")
    monkeypatch.setattr(
        sys,
        "argv",
        ["make_template.py", "--video", str(cli_video), "--pose", "lite", "--no-auto-crop"],
    )
    make_template.main()
    cli_tpl = expected_dir / f"{cli_video.stem}_lite.npz"
    assert cli_tpl.is_file()

    match_video = tmp_path / "待匹配视频.mp4"
    match_video.write_bytes(b"video")
    preview_payload = b"PREVIEW_STUB"

    def fake_write_preview(_video_path, *, out_path, **kwargs):
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(preview_payload)
        return target, "h264"

    monkeypatch.setattr(match_template, "extract_pose_sequence", fake_extract)
    monkeypatch.setattr(match_template, "write_pose_preview", fake_write_preview)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "match_template.py",
            "--template",
            str(created),
            "--video",
            str(match_video),
            "--preview",
        ],
    )
    match_template.main()
    preview_path = expected_dir / f"{match_video.stem}.match_{created.stem}.mp4"
    assert preview_path.is_file()
    assert preview_path.read_bytes() == preview_payload
    assert list(work_cwd.iterdir()) == []


def _check_export_skeleton_output(
    tmp_path: Path, outputs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from batch import batch_export_skeleton

    src_dir = tmp_path / "skel_src"
    src_dir.mkdir()
    (src_dir / "示例.mp4").write_bytes(b"video")

    def fake_extract(video_path, *_args, **kwargs):
        return _load_fixture_pose_sequence(Path(video_path), pose_variant="full")

    monkeypatch.setattr(batch_export_skeleton, "extract_pose_sequence", fake_extract)
    monkeypatch.setattr(
        sys, "argv", ["batch_export_skeleton.py", "--source_dir", str(src_dir), "--no_video"]
    )
    batch_export_skeleton.main()
    skel_dirs = list(outputs_root.glob("标准动作视频--分解版_骨架_*"))
    assert len(skel_dirs) == 1
    assert (skel_dirs[0] / "manifest.csv").is_file()
    assert list(skel_dirs[0].glob("*.npz"))


def _check_dual_compare_output(
    tmp_path: Path, outputs_root: Path, student_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from batch import batch_dual_compare
    from core.evaluation import DualCompareResult

    std_front = tmp_path / "front.mp4"
    std_side = tmp_path / "side.mp4"
    std_front.write_bytes(b"video")
    std_side.write_bytes(b"video")

    def fake_template_pair(_videos, *, out_paths, pose_variant="full", **kwargs):
        created = []
        for view, target in out_paths.items():
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                target,
                features=np.zeros((2, 22, 2), dtype=np.float32),
                meta=np.array(
                    {"pose_variant": pose_variant, "feature_layout": "pose33_v3"}, dtype=object
                ),
            )
            created.append(SimpleNamespace(view=view, path=Path(target)))
        return created

    def fake_compare(_scheme, front_tpl, side_tpl, video, *_extra, **kwargs):
        return DualCompareResult(
            front_template_path=Path(front_tpl),
            side_template_path=Path(side_tpl),
            video_path=Path(video),
            pose_variant="full",
            fps=30.0,
            front_score=0.8,
            side_score=0.8,
            combined_score=0.8,
            combined_percent=80,
            front_matches=[],
            side_matches=[],
        )

    monkeypatch.setattr(batch_dual_compare, "create_template_pair", fake_template_pair)
    monkeypatch.setattr(batch_dual_compare, "compare_dual", fake_compare)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch_dual_compare.py",
            "--front",
            str(std_front),
            "--side",
            str(std_side),
            "--student_dir",
            str(student_dir),
            "--workers",
            "1",
        ],
    )
    batch_dual_compare.main()
    dual_dirs = list(outputs_root.glob("dual_compare_*"))
    assert len(dual_dirs) == 1
    assert (dual_dirs[0] / "compare_results.csv").is_file()
    assert (dual_dirs[0] / "compare_results.jsonl").is_file()


def _check_tech_eval_output(
    outputs_root: Path, student_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from batch import batch_tech_eval
    from core.evaluation import IndicatorResult, TechEvalResult

    def fake_evaluate(path, **kwargs):
        ind = IndicatorResult(status="合格", reason="达标", backend="mediapipe")
        return TechEvalResult(
            video_path=Path(path),
            pose_variant="heavy",
            fps=30.0,
            view_mode="side",
            front_segment=None,
            side_segment=(0, 5),
            cog_final=ind,
            cog_side=ind,
            cog_front=ind,
            cog_com=None,
            retract_speed=ind,
            force_sequence=ind,
            wrist_angle=ind,
        )

    monkeypatch.setattr(batch_tech_eval, "evaluate_video_detail", fake_evaluate)
    monkeypatch.setattr(sys, "argv", ["batch_tech_eval.py", "--video_dir", str(student_dir)])
    batch_tech_eval.main()
    tech_dirs = list(outputs_root.glob("tech_eval_*"))
    assert len(tech_dirs) == 1
    assert (tech_dirs[0] / "tech_report.csv").is_file()


def test_outputs_consumers_resolve_under_redirected_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from core.foundation import load_record_dir
    from core.recording import RecordingController
    from core.services import HistoryStore

    fake_root, work_cwd = _setup_redirected_root(tmp_path, monkeypatch)
    outputs_root = fake_root / "outputs"
    student_dir = tmp_path / "students"
    student_dir.mkdir()
    (student_dir / "学员.mp4").write_bytes(b"video")

    _check_export_skeleton_output(tmp_path, outputs_root, monkeypatch)
    _check_dual_compare_output(tmp_path, outputs_root, student_dir, monkeypatch)
    _check_tech_eval_output(outputs_root, student_dir, monkeypatch)

    assert load_record_dir() == outputs_root
    assert HistoryStore().root == (outputs_root / "practice_feedback").resolve()

    captured_paths: list[Path] = []

    class _DummyWriter:
        def write(self, _frame) -> None:
            pass

        def release(self) -> None:
            pass

    def fake_writer_factory(path: Path, _fps: float, _size: tuple[int, int]):
        captured_paths.append(Path(path))
        return _DummyWriter(), Path(path), "stub"

    controller = RecordingController(writer_factory=fake_writer_factory)
    controller.begin_session(fps=30.0, size=(32, 32))
    controller.request_toggle()
    controller.write_frame(np.zeros((32, 32, 3), dtype=np.uint8))
    controller.close_session()
    assert len(captured_paths) == 1
    assert captured_paths[0].parent == outputs_root
    assert list(work_cwd.iterdir()) == []
