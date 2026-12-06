# -*- coding: utf-8 -*-
"""考试规则阈值快照冻结、持久化往返、评分隔离与续考/补考透传测试。"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from threading import Event
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from apps.tk.controllers.exam import ExamController
from core.evaluation import (
    ActionTemplateBinding,
    ExamScoringConfig,
    FeedbackConfig,
    apply_review_override,
    score_exam,
    validate_exam_scoring_config,
)
from core.evaluation.rules import feedback_config as feedback_cfg_mod
from core.evaluation.scoring import (
    exam_pool,
    exam_rule_config_from_snapshot,
    freeze_exam_rule_config,
)
from core.pose import Pose33RawSeries
from core.pose import landmarks as LM
from core.recording import (
    FinishedSegment,
    ProcessingPlan,
    SegmentFinalizer,
    SegmentMeta,
    SegmentRef,
    StepDeps,
    ViewRecording,
    dual_segment_steps,
)
from core.workflows import (
    EXAM,
    EXAM_SESSION_FILENAME,
    ExamCandidate,
    ExamScorebook,
    ExamSession,
    ExamSessionConfig,
    PlanSettings,
    PreflightContext,
    ScorebookRegistry,
    SegmentIntent,
    WorkflowPorts,
    build_segment_plan,
    exam_config_from_dict,
    exam_config_to_dict,
    load_exam_session,
    save_exam_session,
)


def _bind_feedback_config_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    cfg_path = tmp_path / "feedback_config.json"
    if hasattr(feedback_cfg_mod, "feedback_config_path"):
        monkeypatch.setattr(feedback_cfg_mod, "feedback_config_path", lambda: cfg_path)
    else:
        monkeypatch.setattr(feedback_cfg_mod, "repo_root", lambda: tmp_path)
    return cfg_path


def _write_disk_feedback_config(cfg_path: Path, payload: dict) -> None:
    cfg_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_dummy_template(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"pose_variant": "heavy", "feature_layout": "pose33_v3"}
    np.savez_compressed(
        path,
        features=np.zeros((5, 22, 2), np.float32),
        meta=np.array(meta, dtype=object),
    )
    return path


_PUNCH_JOINTS = [
    getattr(LM, k)
    for k in (
        "NOSE MOUTH_L MOUTH_R L_SHOULDER R_SHOULDER L_ELBOW R_ELBOW L_WRIST R_WRIST "
        "L_HIP R_HIP L_KNEE R_KNEE L_ANKLE R_ANKLE L_HEEL R_HEEL L_FOOT_INDEX R_FOOT_INDEX"
    ).split()
]
# fmt: off
_FRONT_XY = np.array([
    0.50, 0.16, 0.49, 0.19, 0.51, 0.19, 0.45, 0.28, 0.55, 0.28,
    0.43, 0.38, 0.57, 0.38, 0.47, 0.22, 0.53, 0.22, 0.46, 0.58,
    0.54, 0.58, 0.46, 0.74, 0.54, 0.74, 0.46, 0.90, 0.54, 0.90,
    0.46, 0.92, 0.54, 0.92, 0.47, 0.93, 0.53, 0.93,
], dtype=np.float32).reshape(-1, 2)
_SIDE_XY = np.array([
    0.55, 0.16, 0.54, 0.19, 0.54, 0.19, 0.50, 0.28, 0.50, 0.28,
    0.54, 0.36, 0.52, 0.36, 0.57, 0.22, 0.55, 0.22, 0.50, 0.58,
    0.50, 0.58, 0.56, 0.74, 0.45, 0.74, 0.59, 0.90, 0.42, 0.90,
    0.58, 0.92, 0.41, 0.92, 0.63, 0.92, 0.45, 0.92,
], dtype=np.float32).reshape(-1, 2)
# fmt: on


def _tilted_punch_series(view: str, *, tilt_dx: float = 0.08) -> Pose33RawSeries:
    """构造含前手直拳与可控躯干倾角的双视角合成序列，用于验证阈值快照真实生效。"""
    fps = 30.0
    n_frames = 60
    lm = np.zeros((n_frames, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 0.98
    lm[:, _PUNCH_JOINTS, :2] = _FRONT_XY if view == "front" else _SIDE_XY
    if view == "front":
        # 20..40 帧前手（左腕）在正面略微前移与护手位
        lm[20:40, LM.L_WRIST, :2] = (0.48, 0.26)
    else:
        # 20..40 帧前手直拳前伸，且肩部前倾 tilt_dx 触发 trunk_sagittal_lean_angle
        times = np.linspace(0.0, 1.0, 20, dtype=np.float32)
        reach = 0.24 * (1.0 - np.abs(2.0 * times - 1.0))
        lm[20:40, LM.L_WRIST, 0] += reach
        lm[20:40, LM.L_ELBOW, 0] += 0.5 * reach
        lm[20:40, [LM.L_SHOULDER, LM.R_SHOULDER], 0] += tilt_dx
    return Pose33RawSeries(
        landmarks=lm,
        meta={
            "video": f"{view}.mp4",
            "fps": fps,
            "frame_count": n_frames,
            "width": 720,
            "height": 720,
            "start_frame": 0,
            "valid_conf_thr": 0.5,
        },
    )


def test_freeze_exam_rule_config_contracts_validation_and_pickle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = _bind_feedback_config_path(monkeypatch, tmp_path)
    _write_disk_feedback_config(cfg_path, {"trunk_sagittal_lean_angle": 22.5, "min_valid": 4})

    base_rules = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")
    assert base_rules.rule_config is None

    frozen = freeze_exam_rule_config(base_rules)
    assert frozen.rule_config is not None
    assert isinstance(frozen.rule_config, dict)
    assert frozen.rule_config["trunk_sagittal_lean_angle"] == pytest.approx(22.5)
    assert frozen.rule_config["min_valid"] == 4
    restored = exam_rule_config_from_snapshot(frozen.rule_config)
    assert restored.trunk_sagittal_lean_angle == pytest.approx(22.5)
    assert restored.min_valid == 4

    # 幂等性：已有 rule_config 时不得再读盘或被后续修改覆盖
    _write_disk_feedback_config(cfg_path, {"trunk_sagittal_lean_angle": 5.0})
    frozen_again = freeze_exam_rule_config(frozen, FeedbackConfig(trunk_sagittal_lean_angle=35.0))
    assert frozen_again is frozen
    assert frozen_again.rule_config is not None
    assert frozen_again.rule_config["trunk_sagittal_lean_angle"] == pytest.approx(22.5)

    # template_only 不冻结 rule_config，也不读盘（即使磁盘文件损坏也不报错）
    cfg_path.write_text("{broken json", encoding="utf-8")
    tpl = _write_dummy_template(tmp_path / "tpl.npz")
    tpl_only = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", front_template=tpl)},
    )
    assert freeze_exam_rule_config(tpl_only) is tpl_only
    assert tpl_only.rule_config is None

    # MappingProxyType 输入规整与 pickle 往返（适配冻结 EXE 子进程）
    proxied = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="rules_only",
        rule_config=MappingProxyType({"trunk_sagittal_lean_angle": 18.0}),
    )
    assert type(proxied.rule_config) is dict
    unpickled = pickle.loads(pickle.dumps(frozen))
    assert unpickled == frozen

    # 负向等价类：非法快照结构、布尔值、未知键与越界数值均抛 ValueError
    for bad_snapshot in (
        "not_a_mapping",
        123,
        {"trunk_sagittal_lean_angle": True},
        {"unknown_threshold_field": 1.0},
        {"trunk_sagittal_lean_angle": -5.0},
        {"trunk_sagittal_lean_angle": float("nan")},
        {"return_distance": 0.5, "motion_distance": 0.2},
    ):
        with pytest.raises(ValueError):
            exam_rule_config_from_snapshot(bad_snapshot)  # type: ignore[arg-type]

    invalid_cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="rules_only",
        rule_config={"unknown_threshold_field": 1.0},
    )
    assert validate_exam_scoring_config(invalid_cfg)


def test_score_exam_uses_frozen_snapshot_and_ignores_disk_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = _bind_feedback_config_path(monkeypatch, tmp_path)
    front_s = _tilted_punch_series("front")
    side_s = _tilted_punch_series("side", tilt_dx=0.08)

    # 1. 开考时磁盘阈值为 45°（躯干前倾约 15°，判定通过）
    _write_disk_feedback_config(cfg_path, {"trunk_sagittal_lean_angle": 45.0})
    frozen_cfg = freeze_exam_rule_config(
        ExamScoringConfig(actions=("front_straight",), stance="left", scoring_mode="rules_only")
    )

    # 2. 开考后磁盘配置被改成极严的 5° 或直接损坏：score_exam 仍严格沿用冻结快照且不读盘
    _write_disk_feedback_config(cfg_path, {"trunk_sagittal_lean_angle": 5.0})
    monkeypatch.setattr(
        exam_pool,
        "load_feedback_config",
        lambda: (_ for _ in ()).throw(AssertionError("冻结快照存在时不得读盘")),
    )
    res_frozen = score_exam(
        Path("front.mp4"),
        Path("side.mp4"),
        frozen_cfg,
        raw_series=lambda v, **_k: front_s if "front" in Path(v).name else side_s,
        stop_evt=Event(),
    )
    assert res_frozen.exam_scoring is not None
    assert res_frozen.exam_scoring["rule_config"]["trunk_sagittal_lean_angle"] == pytest.approx(
        45.0
    )
    lean_checks = [
        c
        for c in res_frozen.exam_scoring["actions"][0]["checks"]
        if c["check_id"].endswith("::trunk_lean_sagittal")
    ]
    assert lean_checks and all(c["effective_status"] == "pass" for c in lean_checks)

    # 3. 对照：历史未冻结会话（rule_config=None）回退读盘，受磁盘 5° 阈值影响变为 violation
    monkeypatch.undo()
    cfg_path = _bind_feedback_config_path(monkeypatch, tmp_path)
    _write_disk_feedback_config(cfg_path, {"trunk_sagittal_lean_angle": 5.0})
    legacy_cfg = ExamScoringConfig(
        actions=("front_straight",), stance="left", scoring_mode="rules_only", rule_config=None
    )
    res_legacy = score_exam(
        Path("front.mp4"),
        Path("side.mp4"),
        legacy_cfg,
        raw_series=lambda v, **_k: front_s if "front" in Path(v).name else side_s,
        stop_evt=Event(),
    )
    assert res_legacy.exam_scoring is not None
    legacy_lean = [
        c
        for c in res_legacy.exam_scoring["actions"][0]["checks"]
        if c["check_id"].endswith("::trunk_lean_sagittal")
    ]
    assert legacy_lean and all(c["effective_status"] == "violation" for c in legacy_lean)
    assert res_legacy.combined_percent < res_frozen.combined_percent

    # 磁盘配置损坏时，未冻结路径 fail-fast 抛 ValueError；template_only 仍跳过读盘
    cfg_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="学生练习配置无效"):
        score_exam(
            Path("front.mp4"),
            Path("side.mp4"),
            legacy_cfg,
            raw_series=lambda v, **_k: front_s if "front" in Path(v).name else side_s,
            stop_evt=Event(),
        )
    tpl = _write_dummy_template(tmp_path / "tpl_only.npz")
    res_tpl = score_exam(
        Path("front.mp4"),
        Path("side.mp4"),
        ExamScoringConfig(
            actions=("front_straight",),
            scoring_mode="template_only",
            templates={
                "front_straight": ActionTemplateBinding("front_straight", front_template=tpl)
            },
        ),
        compare=lambda tpls, *_a, **_k: [
            SimpleNamespace(score=0.9, start_frame=0, end_frame=10) for _ in tpls
        ],
        raw_series=lambda *_a, **_k: pytest.fail("template_only 不应提取规则序列"),
        stop_evt=Event(),
    )
    assert res_tpl.combined_percent == 90


def test_records_persistence_review_and_result_json_roundtrip_rule_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = _bind_feedback_config_path(monkeypatch, tmp_path)
    _write_disk_feedback_config(cfg_path, {"trunk_sagittal_lean_angle": 33.0})

    frozen_cfg = freeze_exam_rule_config(
        ExamScoringConfig(actions=("front_straight",), stance="left", scoring_mode="rules_only")
    )
    as_dict = exam_config_to_dict(frozen_cfg)
    assert as_dict is not None and "rule_config" in as_dict
    assert as_dict["rule_config"]["trunk_sagittal_lean_angle"] == pytest.approx(33.0)
    assert exam_config_from_dict(as_dict) == frozen_cfg

    # 未冻结配置（rule_config=None）不额外写出 rule_config 键；旧快照缺键无损加载为 None
    legacy_cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")
    legacy_dict = exam_config_to_dict(legacy_cfg)
    assert legacy_dict is not None and "rule_config" not in legacy_dict
    assert exam_config_from_dict(legacy_dict) == legacy_cfg

    legacy_dir = tmp_path / "exam_legacy"
    legacy_book = ExamScorebook(
        path=legacy_dir / "成绩汇总.xlsx",
        run_dir=legacy_dir,
        exam_config=legacy_cfg,
        run_id="legacy",
    )
    legacy_book.load_candidates([ExamCandidate(1, "L1", "旧生")])
    snap_path = save_exam_session(legacy_dir, legacy_book, phase="aborted")
    legacy_book.close()
    raw_snap = json.loads(snap_path.read_text(encoding="utf-8"))
    assert "rule_config" not in raw_snap["exam_config"]
    loaded_legacy = load_exam_session(legacy_dir)
    assert loaded_legacy.exam_config is not None
    assert loaded_legacy.exam_config.rule_config is None
    loaded_legacy.scorebook.close()

    # 损坏的 rule_config 在加载时降级告警而不是静默忽略
    bad_dir = tmp_path / "exam_bad_rule_cfg"
    bad_dir.mkdir()
    (bad_dir / EXAM_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "run_id": "bad_rule",
                "exam_config": {
                    "actions": ["front_straight"],
                    "scoring_mode": "rules_only",
                    "rule_config": {"trunk_sagittal_lean_angle": -1.0},
                },
                "roster": [{"order": 1, "student_id": "S1", "name": "甲"}],
                "rows": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded_bad = load_exam_session(bad_dir)
    assert loaded_bad.exam_config is None
    assert any("exam_config" in w for w in loaded_bad.warnings)
    loaded_bad.scorebook.close()

    # result.json 透传 exam.exam_config.rule_config 与 result.exam_scoring.rule_config，且复核重算保留之
    ref = SegmentRef(
        stamp="20261205_120000_000001",
        views=("front", "side"),
        meta=SegmentMeta(
            base_dir=tmp_path,
            context=SegmentIntent(
                auto_compare=True,
                exam={"exam_run_id": "r_snap", "student_id": "S1", "student_name": "甲"},
                exam_config=frozen_cfg,
            ),
        ),
    )
    seg_dir = ref.directory
    assert seg_dir is not None
    seg_dir.mkdir(parents=True)
    front_mp4, side_mp4 = seg_dir / "front.mp4", seg_dir / "side.mp4"
    front_mp4.write_bytes(b"f")
    side_mp4.write_bytes(b"s")
    front_s = _tilted_punch_series("front")
    side_s = _tilted_punch_series("side", tilt_dx=0.08)

    seg = FinishedSegment(
        ref=ref,
        views={
            "front": ViewRecording(front_mp4, 60, None),
            "side": ViewRecording(side_mp4, 60, None),
        },
        started=True,
    )
    plan = build_segment_plan(seg, PlanSettings(record_skeleton=False, auto_compare=True))
    assert plan.result is not None and plan.result.exam_config is not None
    assert plan.result.exam_config["rule_config"]["trunk_sagittal_lean_angle"] == pytest.approx(
        33.0
    )

    custom_steps = dual_segment_steps(
        record_skeleton=False,
        auto_compare=True,
        deps=StepDeps(
            transcode=lambda p, _e: p,
            video_validator=lambda _p: True,
            model_available=lambda: True,
            raw_series=lambda v, **_k: front_s if "front" in Path(v).name else side_s,
        ),
        exam_config=frozen_cfg,
    )
    updates = []
    finalizer = SegmentFinalizer(on_update=updates.append)
    try:
        assert finalizer.submit(seg, ProcessingPlan(custom_steps, result=plan.result))
        assert finalizer.wait_idle(5.0)
    finally:
        finalizer.close(1.0)
    result_json = json.loads((seg_dir / "result.json").read_text(encoding="utf-8"))
    assert result_json["exam"]["exam_config"]["rule_config"][
        "trunk_sagittal_lean_angle"
    ] == pytest.approx(33.0)
    assert result_json["result"]["exam_scoring"]["rule_config"][
        "trunk_sagittal_lean_angle"
    ] == pytest.approx(33.0)

    # 考官复核改判（apply_review_override）必须保留 exam_scoring['rule_config']
    scored_payload = result_json["result"]["exam_scoring"]
    first_cid = scored_payload["actions"][0]["checks"][0]["check_id"]
    recalculated = apply_review_override(scored_payload["actions"][0]["checks"][0], None)
    assert recalculated["check_id"] == first_cid
    rev_book = ExamScorebook(path=None, exam_config=frozen_cfg)
    rev_book.load_candidates([ExamCandidate(1, "S1", "甲")])
    rev_book.update_row(
        rev_book.rows[0],
        status="completed",
        combined_percent=scored_payload["combined_percent"],
        combined_score=scored_payload["combined_score"],
        exam_scoring=scored_payload,
    )
    rev_book.apply_review_override(0, "front_straight", first_cid, "violation", "核对")
    assert rev_book.rows[0].exam_scoring is not None
    assert rev_book.rows[0].exam_scoring["rule_config"]["trunk_sagittal_lean_angle"] == (
        pytest.approx(33.0)
    )


def test_exam_session_freezes_on_start_and_preserves_across_resume_and_retest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = _bind_feedback_config_path(monkeypatch, tmp_path)
    _write_disk_feedback_config(cfg_path, {"trunk_sagittal_lean_angle": 42.0})

    c1 = ExamCandidate(1, "S1", "甲")
    c2 = ExamCandidate(2, "S2", "乙")
    unfrozen_cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")
    session = ExamSession(ExamSessionConfig(post_call_guard_s=0.0, inter_student_gap_s=0.0))
    session.load_roster([c1, c2])

    cmds = session.handle("start_exam", now=0.0, run_id="run_snap", exam_config=unfrozen_cfg)
    assert session.exam_config is not None
    assert session.exam_config.rule_config is not None
    assert session.exam_config.rule_config["trunk_sagittal_lean_angle"] == pytest.approx(42.0)
    assert any(c.kind == "ANNOUNCE" for c in cmds)

    run_dir = tmp_path / "exam_run_snap"
    book = ExamScorebook(
        path=run_dir / "成绩汇总.xlsx",
        run_dir=run_dir,
        exam_config=session.exam_config,
        run_id="run_snap",
    )
    book.load_candidates([c1, c2])
    session.rows = book.rows

    session.handle("tick", now=0.0)
    begin_cmds = session.handle("enter_stable", now=1.0)
    begin = next(c for c in begin_cmds if c.kind == "BEGIN_SEGMENT")
    assert begin.payload["exam_config"].rule_config["trunk_sagittal_lean_angle"] == pytest.approx(
        42.0
    )

    book.update_row(book.rows[0], status="completed", combined_percent=90, combined_score=0.9)
    session.handle("empty_stable", now=5.0)
    session.handle("record_stopped", now=5.1)
    session.handle("tick", now=5.1)
    session.handle("abort_exam", now=5.2)
    save_exam_session(run_dir, book, phase=session.phase, exam_config=session.exam_config)
    book.close()

    # 中断后磁盘配置被修改为 7.0°，且即使阻塞 load_feedback_config 也绝不重读盘
    _write_disk_feedback_config(cfg_path, {"trunk_sagittal_lean_angle": 7.0})
    loaded = load_exam_session(run_dir)
    assert loaded.exam_config is not None
    assert loaded.exam_config.rule_config is not None
    assert loaded.exam_config.rule_config["trunk_sagittal_lean_angle"] == pytest.approx(42.0)

    resumed = ExamSession.resume(
        loaded, config=ExamSessionConfig(post_call_guard_s=0.0, inter_student_gap_s=0.0)
    )
    assert resumed.exam_config == loaded.exam_config
    resumed.handle("start_exam", now=10.0)
    resumed.handle("tick", now=10.0)
    begin2_cmds = resumed.handle("enter_stable", now=11.0)
    begin2 = next(c for c in begin2_cmds if c.kind == "BEGIN_SEGMENT")
    assert begin2.payload["exam_config"].rule_config["trunk_sagittal_lean_angle"] == pytest.approx(
        42.0
    )

    # S2 完赛后追加补考，再次开考仍沿用 42.0° 快照
    loaded.scorebook.update_row(
        loaded.scorebook.rows[1], status="completed", combined_percent=85, combined_score=0.85
    )
    resumed.handle("empty_stable", now=15.0)
    resumed.handle("record_stopped", now=15.1)
    assert resumed.phase == "completed"

    retest_row = loaded.scorebook.append_retest(c1)
    resumed.rows = loaded.scorebook.rows
    resumed.queue_retest_row(retest_row)
    resumed.handle("start_exam", now=20.0)
    resumed.handle("tick", now=20.0)
    begin_retest = next(
        c for c in resumed.handle("enter_stable", now=21.0) if c.kind == "BEGIN_SEGMENT"
    )
    assert begin_retest.payload["exam_config"].rule_config[
        "trunk_sagittal_lean_angle"
    ] == pytest.approx(42.0)
    loaded.scorebook.close()

    # 历史无 rule_config 的会话在 resume 时保持 rule_config=None，不追溯偷读新磁盘阈值
    legacy_dir = tmp_path / "exam_legacy_resume"
    legacy_cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")
    legacy_book = ExamScorebook(
        path=legacy_dir / "成绩汇总.xlsx",
        run_dir=legacy_dir,
        exam_config=legacy_cfg,
        run_id="legacy_resume",
    )
    legacy_book.load_candidates([c1])
    save_exam_session(legacy_dir, legacy_book, phase="aborted")
    legacy_book.close()

    legacy_loaded = load_exam_session(legacy_dir)
    legacy_resumed = ExamSession.resume(
        legacy_loaded, config=ExamSessionConfig(post_call_guard_s=0.0, inter_student_gap_s=0.0)
    )
    legacy_resumed.handle("start_exam", now=0.0)
    assert legacy_resumed.exam_config is not None
    assert legacy_resumed.exam_config.rule_config is None
    legacy_loaded.scorebook.close()

    # 换新名单清空旧会话配置，允许下一场重新冻结
    resumed.load_roster([ExamCandidate(1, "NEW1", "新生")])
    assert resumed.exam_config is None


def _make_controller_harness(
    record_dir: Path, *, dual_ready: bool = True, fail_on_error: bool = False
) -> tuple[ExamController, SimpleNamespace, dict, ScorebookRegistry, SimpleNamespace]:
    record_dir.mkdir(parents=True, exist_ok=True)
    registry = ScorebookRegistry()
    state: dict = {
        "dual_ready": dual_ready,
        "session_active": dual_ready,
        "exam_mode": False,
        "manual_locked": False,
        "host_cfgs": [],
        "started_payloads": [],
        "statuses": [],
    }
    selection: list[str] = []
    errors_shown: list[tuple[str, str]] = []

    def _noop(*_a, **_k) -> None:
        return None

    def _on_error(title: str, msg: str) -> None:
        errors_shown.append((str(title), str(msg)))
        if fail_on_error:
            raise AssertionError(f"不应报错：{msg}")

    view_methods = dict.fromkeys(
        "info set_phase set_present set_announce set_roi show_rows destroy".split(),
        _noop,
    )
    view = SimpleNamespace(
        **view_methods,
        errors_shown=errors_shown,
        selection=selection,
        set_status=state["statuses"].append,
        error=_on_error,
        ask=lambda _t, _m: True,
        select_row=lambda rid: selection.__setitem__(slice(None), [rid]),
        selected=lambda: (selection[0], "S1") if selection else None,
        is_open=lambda: True,
    )
    host = SimpleNamespace(
        workflows=SimpleNamespace(activate=_noop, deactivate=_noop),
        exam_scorebooks=registry,
        exam_ports=lambda *, ui, announcer: WorkflowPorts(
            recorder=SimpleNamespace(
                start_segment=lambda payload, _cb: state["started_payloads"].append(dict(payload))
                or SimpleNamespace(segment_id="seg_1", directory=None),
                pause_segment=_noop,
                resume_segment=_noop,
                finish=_noop,
            ),
            occupancy=SimpleNamespace(arm=_noop, set_roi=_noop),
            announcer=announcer,
            ui=ui,
        ),
        exam_preflight=lambda *, exam_config=None, auto_start_dual=False: (
            EXAM.requirements.preflight(
                PreflightContext(
                    dual_active=state["dual_ready"],
                    recording_ready=state["dual_ready"],
                    exam_config=exam_config,
                    auto_start_dual=auto_start_dual,
                )
            )
        ),
        is_dual_ready=lambda: state["dual_ready"],
        is_session_active=lambda: state["session_active"],
        start_dual_session=lambda: state.__setitem__("session_active", True),
        stop_dual_session=lambda: state.update({"session_active": False, "dual_ready": False}),
        set_exam_scoring_config=state["host_cfgs"].append,
        set_exam_mode=lambda active: state.__setitem__("exam_mode", bool(active)),
        lock_manual_record=lambda locked: state.__setitem__("manual_locked", bool(locked)),
        exam_primary_rotation=lambda: 0,
        exam_record_dir=lambda: record_dir,
        post=lambda cb: cb(),
        exam_closed=_noop,
    )
    announcer = SimpleNamespace(announce=_noop, close=_noop)
    ctrl = ExamController(host, view, prefs={}, announcer=announcer, restore=False)
    ctrl.apply_timing_config(ExamSessionConfig(post_call_guard_s=0.0, inter_student_gap_s=0.0))
    return ctrl, view, state, registry, announcer


def test_exam_controller_end_to_end_freeze_persists_through_retest_and_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = _bind_feedback_config_path(monkeypatch, tmp_path)
    _write_disk_feedback_config(cfg_path, {"trunk_sagittal_lean_angle": 27.0})

    ctrl, view, state, registry, announcer = _make_controller_harness(tmp_path, fail_on_error=True)
    host_cfgs = state["host_cfgs"]
    started_payloads = state["started_payloads"]
    ctrl.replace_roster([ExamCandidate(1, "S1", "甲"), ExamCandidate(2, "S2", "乙")])

    raw_cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")
    assert ctrl.start_exam(lambda: True, exam_config=raw_cfg) is True
    assert ctrl.exam_config is not None
    assert ctrl.exam_config.rule_config is not None
    assert ctrl.exam_config.rule_config["trunk_sagittal_lean_angle"] == pytest.approx(27.0)
    assert host_cfgs[-1] == ctrl.exam_config
    assert ctrl.run_dir is not None

    disk_snap = json.loads((ctrl.run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8"))
    assert disk_snap["exam_config"]["rule_config"]["trunk_sagittal_lean_angle"] == pytest.approx(
        27.0
    )

    # 考生 S1 完成首轮后，中途修改磁盘阈值并中止，S2 仍处于 pending 可续考
    ctrl.dispatch(ctrl.session.handle("call_guard_elapsed", now=1.0))
    ctrl.dispatch(ctrl.session.handle("enter_stable", now=2.0))
    assert started_payloads[-1]["exam_config"] == ctrl.exam_config
    ctrl.dispatch(ctrl.session.handle("empty_stable", now=6.0))
    ctrl.dispatch(ctrl.session.handle("record_stopped", now=6.1))
    ctrl.scorebook.update_row(
        ctrl.session.rows[0], status="completed", combined_percent=88, combined_score=0.88
    )
    ctrl.dispatch(ctrl.session.handle("tick", now=6.2))
    assert ctrl.session.phase == "calling"

    _write_disk_feedback_config(cfg_path, {"trunk_sagittal_lean_angle": 9.0})
    ctrl.event("abort_exam")
    assert ctrl.session.phase == "aborted"
    saved_dir = ctrl.run_dir
    ctrl.close()

    # 重启加载断点续考，仍沿用开考冻结的 27.0° 快照完成 S2 与追加重考 S1
    ctrl2 = ExamController(ctrl.host, view, prefs={}, announcer=announcer, restore=False)
    loaded = load_exam_session(saved_dir)
    ctrl2.load_loaded_session(
        loaded, timing=ExamSessionConfig(post_call_guard_s=0.0, inter_student_gap_s=0.0)
    )
    assert ctrl2.start_exam(lambda: True, exam_config=loaded.exam_config) is True
    assert ctrl2.exam_config is not None
    assert ctrl2.exam_config.rule_config is not None
    assert ctrl2.exam_config.rule_config["trunk_sagittal_lean_angle"] == pytest.approx(27.0)

    ctrl2.dispatch(ctrl2.session.handle("call_guard_elapsed", now=8.0))
    ctrl2.dispatch(ctrl2.session.handle("enter_stable", now=9.0))
    assert started_payloads[-1]["exam_config"].rule_config[
        "trunk_sagittal_lean_angle"
    ] == pytest.approx(27.0)
    ctrl2.dispatch(ctrl2.session.handle("empty_stable", now=10.0))
    ctrl2.dispatch(ctrl2.session.handle("record_stopped", now=10.1))
    assert ctrl2.session.phase == "completed"
    ctrl2.scorebook.update_row(
        ctrl2.session.rows[1], status="completed", combined_percent=90, combined_score=0.90
    )

    ctrl2.view.select_row(ctrl2.session.rows[0].row_id)
    ctrl2.retest(lambda: True)
    assert ctrl2.session.phase == "calling"
    ctrl2.dispatch(ctrl2.session.handle("call_guard_elapsed", now=11.0))
    ctrl2.dispatch(ctrl2.session.handle("enter_stable", now=12.0))
    assert started_payloads[-1]["exam_config"].rule_config[
        "trunk_sagittal_lean_angle"
    ] == pytest.approx(27.0)
    ctrl2.close()
    registry.close_all()


def test_exam_preflight_blocks_corrupt_or_invalid_feedback_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = _bind_feedback_config_path(monkeypatch, tmp_path)
    tpl = _write_dummy_template(tmp_path / "tpl_preflight.npz")
    binding = {"front_straight": ActionTemplateBinding("front_straight", front_template=tpl)}
    rules_cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")
    hybrid_cfg = ExamScoringConfig(
        actions=("front_straight",), scoring_mode="hybrid", templates=binding
    )
    tpl_cfg = ExamScoringConfig(
        actions=("front_straight",), scoring_mode="template_only", templates=binding
    )
    frozen_cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="rules_only",
        rule_config={"trunk_sagittal_lean_angle": 25.0},
    )

    def _preflight(cfg: ExamScoringConfig, *, auto: bool = True) -> list[str]:
        return EXAM.requirements.preflight(
            PreflightContext(
                auto_start_dual=auto,
                dual_active=not auto,
                recording_ready=not auto,
                exam_config=cfg,
            )
        )

    cfg_path.write_text("{broken json", encoding="utf-8")
    for cfg, auto in ((rules_cfg, True), (hybrid_cfg, False)):
        errs = _preflight(cfg, auto=auto)
        assert errs and any("规则配置文件无效" in msg for msg in errs)
    assert _preflight(tpl_cfg) == [] and _preflight(frozen_cfg) == []

    _write_disk_feedback_config(cfg_path, {"trunk_sagittal_lean_angle": -5.0})
    bad_val_errs = _preflight(rules_cfg)
    assert bad_val_errs and any("规则配置文件无效" in msg for msg in bad_val_errs)

    cfg_path.unlink()
    cfg_path.mkdir()
    os_errs = _preflight(rules_cfg)
    assert os_errs and any("规则配置文件无效" in msg for msg in os_errs)


def test_exam_controller_freeze_failure_rolls_back_locks_and_preserves_phase(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = _bind_feedback_config_path(monkeypatch, tmp_path)
    raw_cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")

    for tag, init_phase, auto_dual, corrupt in (
        ("sync_ready", "ready", False, "{broken json"),
        ("sync_aborted", "aborted", False, '{"trunk_sagittal_lean_angle": -5.0}'),
        ("async_ready", "ready", True, "{broken json"),
        ("async_aborted", "aborted", True, '{"trunk_sagittal_lean_angle": -5.0}'),
    ):
        _write_disk_feedback_config(cfg_path, {"trunk_sagittal_lean_angle": 25.0})
        ctrl, view, st, reg, _ = _make_controller_harness(tmp_path / tag, dual_ready=not auto_dual)
        book = None
        if init_phase == "aborted":
            book = ExamScorebook(path=None)
            book.load_candidates([ExamCandidate(1, "S1", "甲")])
            ctrl.scorebook, ctrl.session.rows, ctrl.session.phase = book, book.rows, "aborted"
            assert ctrl.can_resume_session() is True
        else:
            ctrl.replace_roster([ExamCandidate(1, "S1", "甲")])
        if auto_dual:
            assert ctrl.start_exam(lambda: True, exam_config=raw_cfg, auto_start_dual=True) is True
            assert ctrl.awaiting_dual_start and st["exam_mode"] and st["manual_locked"]
            cfg_path.write_text(corrupt, encoding="utf-8")
            st["dual_ready"] = True
            ctrl.refresh()
        else:
            ok = ctrl.start_exam(
                lambda: cfg_path.write_text(corrupt, encoding="utf-8") is not None,
                exam_config=raw_cfg,
                auto_start_dual=False,
            )
            assert ok is False
        assert not ctrl.awaiting_dual_start and view.errors_shown
        assert view.errors_shown[-1][0] == "无法开考"
        assert st["statuses"][-1] == "开考失败，请检查规则配置文件"
        assert not st["exam_mode"] and not st["manual_locked"]
        assert ctrl.session.phase == init_phase
        if book is not None:
            book.close()
        reg.close_all()
