"""规则边界、证据门、历史生命周期与真实Tk入口的针对性回归。"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import pytest

from core.evaluation import ACTIONS, analyze_practice as analyze_feedback, build_checks
from core.reporting import (
    CheckMeasurementView,
    build_check_measurement_view,
    build_exam_report_model,
    build_report_model,
    format_check_detail_text,
    format_fusion,
    format_report,
    group_action_issues,
    render_report_text,
)
from core.evaluation import (
    FeedbackConfig,
    create_practice_engine as _pipeline,
    evaluate_series,
    extract_series,
    load_feedback_config,
    phase_windows,
)
from core.evaluation.rules.sanda_v5 import (
    default_front_weights as _default_front_weights,
    check_view_weights as _view_weights,
)
from core.foundation import contiguous_runs
from core.evaluation import practice as practice_mod
from core.evaluation import rule_checks as rule_checks_mod
from core.evaluation.rules import sanda_v5, feedback_config
from core.reporting import practice_report_renderers
from core.services import HistoryStore as FeedbackHistory, validate_identity


def _pumped(root):
    """真实 Tk 根上启动 UiDispatcher，返回其 ``post``；``root.update()`` 时排空。"""
    from apps.tk import UiDispatcher

    dispatcher = UiDispatcher(root)
    dispatcher.start()
    return dispatcher.post


def pose_series(n=32):
    lm = np.zeros((n, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 1
    points = {
        0: (0.5, 0.15),
        9: (0.47, 0.2),
        10: (0.53, 0.2),
        11: (0.4, 0.3),
        12: (0.6, 0.3),
        13: (0.4, 0.45),
        14: (0.6, 0.45),
        15: (0.55, 0.45),
        16: (0.75, 0.45),
        23: (0.43, 0.6),
        24: (0.57, 0.6),
        25: (0.4, 0.78),
        26: (0.6, 0.78),
        27: (0.35, 0.96),
        28: (0.65, 0.96),
        29: (0.38, 0.98),
        30: (0.68, 0.98),
        31: (0.3, 0.96),
        32: (0.6, 0.96),
    }
    for index, xy in points.items():
        lm[:, index, :2] = xy
    return {
        "landmarks": lm,
        "valid_mask": np.ones((n, 33), bool),
        "frames": list(range(n)),
        "times": [i / 12 for i in range(n)],
    }


def result(action="front_straight", stance="left"):
    return evaluate_series(action, stance, {"front": pose_series(), "side": pose_series()})


def fake_analyzer(action, stance, front, side, **kwargs):
    return result(action, stance)


def video(path: Path, frames: int = 16):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (96, 96))
    assert writer.isOpened()
    for i in range(frames):
        writer.write(np.full((96, 96, 3), (i * 10) % 256, dtype=np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("action", list(ACTIONS))
def test_catalog_covers_phases_sides_sources_and_no_scores(action):
    checks = build_checks(action, "left")
    assert len({c["id"] for c in checks}) == len(checks)
    assert checks[0]["phase"] == "start" and checks[-1]["phase"] == "end"
    assert all(c["source"] and c["standard"] and c["bodyPart"] for c in checks)
    assert all("score" not in c and "penalty" not in c for c in checks)
    right = build_checks(action, "right")
    assert next(c for c in checks if c["code"] == "stance_elbow")["bodyPart"].endswith("（左）")
    assert next(c for c in right if c["code"] == "stance_elbow")["bodyPart"].endswith("（右）")
    if action.endswith("combo"):
        segments = list(
            dict.fromkeys(c["segment"] for c in checks if c["phase"] in {"motion", "finish"})
        )
        assert segments[0].startswith("front_") and segments[1].startswith("rear_")


def test_rules_use_selected_front_arm_and_run_all_stance_checks():
    series = pose_series()
    series["landmarks"][:, 15, :2] = (0.4, 0.6)  # 左肘180度；右肘90度。
    left = evaluate_series("stance", "left", {"front": series, "side": series})
    right = evaluate_series("stance", "right", {"front": series, "side": series})
    get = lambda data, code: next(c for c in data["checks"] if c["code"] == code)
    assert get(left, "stance_elbow")["status"] == "candidate"
    assert get(right, "stance_elbow")["status"] == "not_observed"
    # D-3：拳峰高度、站距按原正式规则的相对量判定，不再待定。
    assert get(left, "stance_height")["status"] == "candidate"  # 前手腕低于鼻尖 1 倍躯干长
    assert get(left, "stance_width")["status"] == "candidate"  # 踝距/肩宽 = 1.5
    assert get(left, "stance_width")["fusion"]["method"] == "primary_view"
    assert left["backend"] == "mediapipe" and left["delegate"] == "cpu"
    assert not left["scoreAuthorized"]


def test_wrist_height_and_foot_width_use_shared_stance_measurements():
    """站姿看手腕与肩、脚尖脚跟间距；左右式选择自己的前手。"""
    series = pose_series()
    lm = series["landmarks"]
    lm[:, 15, :2] = (0.45, 0.17)  # 左腕与鼻尖纵向差 0.02（躯干 0.3），右腕仍低
    lm[:, [29, 31], 0], lm[:, [30, 32], 0] = 0.4, 0.6  # 脚尖脚跟间距等于肩宽
    get = lambda data, code: next(c for c in data["checks"] if c["code"] == code)
    left = evaluate_series("stance", "left", {"front": series, "side": series})
    assert get(left, "stance_height")["status"] == "not_observed"
    assert get(left, "stance_width")["status"] == "not_observed"
    right = evaluate_series("stance", "right", {"front": series, "side": series})
    assert get(right, "stance_height")["status"] == "candidate"  # 右式前手是低着的右手


def test_missing_landmarks_or_view_or_motion_are_not_a_pass():
    series = pose_series()
    series["valid_mask"][:] = False
    data = evaluate_series("front_straight", "left", {"front": series})
    assert data["needsRerecord"]
    assert all(c["status"] == "unable" for c in data["checks"])
    data = result()
    assert all(c["status"] == "unable" for c in data["checks"] if c["phase"] == "motion")


def _check(data, code="stance_elbow", phase="start"):
    return next(c for c in data["checks"] if c["code"] == code and c["phase"] == phase)


def test_elbow_uses_side_and_front_projection_cannot_veto_it():
    good, bad = pose_series(), pose_series()
    bad["landmarks"][:, 15, :2] = (0.4, 0.6)
    data = evaluate_series("stance", "left", {"front": bad, "side": good})
    check = _check(data)
    assert check["status"] == "not_observed"  # 正面投影异常不推翻更适用的侧面。
    assert check["fusion"]["support"] == pytest.approx(0.0)
    assert {m["view"] for m in check["measurements"]} == {"side"}
    assert {e["view"] for e in data["evidence"]} == {"front", "side"}
    reverse = evaluate_series("stance", "left", {"front": good, "side": bad})
    assert _check(reverse)["status"] == "candidate"
    assert _check(reverse)["fusion"]["support"] == pytest.approx(1.0)


def test_missing_or_occluded_view_is_not_promoted_to_full_weight():
    good, hidden = pose_series(), pose_series()
    hidden["valid_mask"][:, 13] = False
    for views in ({"front": good}, {"front": good, "side": hidden}):
        check = _check(evaluate_series("stance", "left", views))
        assert check["status"] == "unable"
        assert check["fusion"]["support"] is None
        assert not check["fusion"]["effectiveWeights"]
        if "side" in views:
            assert check["measurements"]  # 看不清的主判机位仍保存测量失败依据。


def test_primary_view_is_not_overridden_by_old_fusion_weights():
    front, side = pose_series(), pose_series()
    side["landmarks"][:, 15, :2] = (0.4, 0.6)
    weights = _default_front_weights()
    weights["stance"]["stance_elbow"] = 0.99
    cfg = FeedbackConfig(front_weights=weights)
    check = _check(evaluate_series("stance", "left", {"front": front, "side": side}, cfg))
    assert check["status"] == "candidate"
    assert check["fusion"]["effectiveWeights"] == {"side": 1.0}


def test_different_action_stages_are_not_fused():
    front, side = pose_series(), pose_series()
    side["times"] = [t + 2 for t in side["times"]]
    check = _check(evaluate_series("stance", "left", {"front": front, "side": side}))
    assert check["status"] == "unable" and "侧面录像未完整覆盖" in check["reason"]


def test_action_profiles_and_primary_view_limit_are_explicit():
    cfg = FeedbackConfig()
    values = [
        _view_weights({"segment": action, "code": "guard_low"}, cfg)["front"]
        for action in ("front_straight", "front_hook", "front_low_kick")
    ]
    assert values == [0.7, 0.75, 0.65]
    check = _check(result("stance"), "stance_torso")
    assert check["fusion"]["method"] == "primary_view"
    assert check["fusion"]["baseWeights"] == {"front": 1, "side": 0}
    formatted = format_fusion(check)
    assert "正面与侧面肩宽比：中位" in formatted
    assert "观察机位：正面" in formatted
    for noise in ("视角基础权重", "实际权重", "问题支持度", "不能称为双视角一致", "工程初值"):
        assert noise not in formatted


def test_weight_configuration_validation_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback_config, "repo_root", lambda: tmp_path)
    weights = _default_front_weights()
    weights["stance"]["stance_elbow"] = 0.25
    path = tmp_path / "feedback_config.json"
    path.write_text(json.dumps({"front_weights": weights}), encoding="utf-8")
    assert load_feedback_config().front_weights["stance"]["stance_elbow"] == 0.25
    for value in (0, 1, float("nan"), True):
        weights["stance"]["stance_elbow"] = value
        with pytest.raises(ValueError):
            FeedbackConfig(front_weights=weights)
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="配置无效"):
        load_feedback_config()
    data = result("stance")
    record = {
        "result": data,
        "studentId": "001",
        "studentName": "",
        "createdAt": "now",
        "expiresAt": "later",
    }
    report = format_report(record)
    assert "已检查未发现的问题项" in report
    assert "必要测量数据：" in report and "详细数据：" in report
    for noise in (
        "视角基础权重",
        "实际权重",
        "问题支持度",
        "不能称为双视角一致",
        "非成绩、非准确率",
    ):
        assert noise not in report


def test_same_video_cannot_be_used_as_both_cameras(tmp_path):
    source = tmp_path / "recording.mp4"
    source.write_bytes(b"fixture")
    store = FeedbackHistory(tmp_path / "history", renderers=practice_report_renderers())
    with pytest.raises(ValueError, match="同一个视频"):
        store.add(validate_identity("001", "", "stance", "left"), source, source)
    assert list(store.root.iterdir()) == []


def test_movement_windows_require_return_and_keep_observed_segments():
    series = pose_series(40)
    series["landmarks"][:, 0, 0] = 0.56
    # 每只手一次明确离开并回收：起峰后回到初始护位。
    for start, wrist in ((7, 15), (23, 16)):
        series["landmarks"][start : start + 7, wrist, 0] += np.array(
            [0.10, 0.16, 0.22, 0.28, 0.22, 0.16, 0.10]
        )
    windows = phase_windows(series, "straight_combo", "left", FeedbackConfig())
    assert windows[("front_straight", "finish")][1] == 10
    assert windows[("rear_straight", "finish")][1] == 26
    diagnostics = {}
    reversed_windows = phase_windows(
        series, "straight_combo", "right", FeedbackConfig(), diagnostics
    )
    assert "不完整" in diagnostics["reason"]
    assert ("front_straight", "finish") in reversed_windows
    assert ("rear_straight", "finish") in reversed_windows
    series["valid_mask"][10, 15] = False  # 短暂漏点保留原无效标记，可以识别前后已观测到的运动。
    assert ("front_straight", "motion") in phase_windows(
        series, "straight_combo", "left", FeedbackConfig()
    )
    assert not series["valid_mask"][10, 15]
    series["valid_mask"][9:13, 15] = False  # 长遮挡不能拼接成完整动作。
    assert ("front_straight", "motion") not in phase_windows(
        series, "straight_combo", "left", FeedbackConfig()
    )


def test_actual_video_sampling_uses_pipeline_and_does_not_repeat_lost_pose(tmp_path):
    from types import SimpleNamespace

    path = video(tmp_path / "front.avi")
    calls = []
    closed = []

    class Pipeline:
        def infer(self, frame, *, timestamp_ms):
            calls.append(timestamp_ms)
            if len(calls) == 2:
                return None, []
            return [SimpleNamespace(x=0.5, y=0.5, z=0, visibility=1) for _ in range(33)], []

        def close(self):
            closed.append(True)

    data = extract_series(path, FeedbackConfig(), lambda: False, Pipeline)
    assert data["frames"][0] == 0 and data["frames"][-1] == 15
    assert data["valid_mask"][0].all() and not data["valid_mask"][1].any()
    assert calls == sorted(set(calls)) and closed == [True]
    with pytest.raises(InterruptedError):
        analyze_feedback(
            "stance",
            "left",
            path,
            None,
            stopped=lambda: True,
            pipeline_factory=Pipeline,
        )


@pytest.mark.parametrize("variant", ["lite", "full", "heavy"])
def test_feedback_pipeline_uses_selected_cpu_model_without_hands(monkeypatch, tmp_path, variant):
    (tmp_path / f"pose_landmarker_{variant}.task").write_bytes(b"fixture")
    monkeypatch.setattr(practice_mod, "models_dir", lambda: tmp_path)
    captured = []
    from core.pose import engine  # P2：构造统一经 create_engine

    monkeypatch.setattr(engine, "PoseEngine", lambda **kw: captured.append(kw))
    _pipeline(FeedbackConfig(pose_variant=variant))
    config = captured[0]["cfg"]
    assert config.pose_variant == variant and config.delegate == "cpu" and not config.enable_hands
    assert FeedbackConfig().pose_variant == "full"


def test_feedback_pipeline_missing_model_keeps_message(monkeypatch, tmp_path):
    monkeypatch.setattr(practice_mod, "models_dir", lambda: tmp_path)
    with pytest.raises(FileNotFoundError, match="缺少 MediaPipe heavy，请在设置的模型管理中安装。"):
        _pipeline(FeedbackConfig(pose_variant="heavy"))


def test_completed_hip_turn_and_arm_swing_are_not_missing_actions():
    series = pose_series(32)
    series["landmarks"][8:16, 27, 1] -= np.array([0.10, 0.18, 0.24, 0.24, 0.22, 0.18, 0.12, 0.08])
    series["landmarks"][8:16, 25, 1] -= 0.12
    series["landmarks"][8:16, 31, 1] -= 0.20
    series["landmarks"][8:16, 15, :2] = (0.40, 0.60)  # 同侧臂下伸甩臂（180°）
    series["landmarks"][10, 24, 0] -= 0.05  # 高峰处正面两髋水平收窄
    data = evaluate_series("front_low_kick", "left", {"front": series, "side": series})
    by_code = {}
    for c in data["checks"]:
        if c["code"] in {"hip_turn", "arm_swing"}:
            by_code.setdefault(c["code"], []).append(c)
    assert by_code["arm_swing"] and all(c["status"] == "not_observed" for c in by_code["arm_swing"])
    assert by_code["hip_turn"] and all(c["status"] == "not_observed" for c in by_code["hip_turn"])


def test_personal_history_review_export_reanalysis_and_retention(tmp_path):
    now = [datetime(2026, 9, 18, tzinfo=timezone.utc)]
    store = FeedbackHistory(
        tmp_path / "history",
        clock=lambda: now[0],
        renderers=practice_report_renderers(),
    )
    source = tmp_path / "source.avi"
    source.write_bytes(b"mock video, inference is injected")
    identity = validate_identity("001", "张同学", "front_straight", "left")
    saved = store.add(identity, source, None, analyzer=fake_analyzer)
    assert store.list("002") == [] and len(store.list("001")) == 1
    issue = next(c for c in saved["result"]["checks"] if c["status"] == "candidate")
    changed = store.review(saved["id"], issue["id"], "confirmed", "李老师", "已核对")
    assert changed["result"]["reviewHistory"][-1]["before"] == "pending"
    out = store.export(saved["id"], tmp_path / "报告.html")
    assert "教师已确认" in out.read_text(encoding="utf-8")
    store.review(saved["id"], issue["id"], "revoked", "李老师", "误报")
    assert "教师已确认" not in format_report(store.get(saved["id"]))
    now[0] += timedelta(days=1)
    updated = store.reanalyze(saved["id"], analyzer=fake_analyzer)
    assert updated["expiresAt"] == saved["expiresAt"]
    assert len(updated["previousResults"]) == 1
    assert all(c["review"] == "pending" for c in updated["result"]["checks"])
    now[0] += timedelta(days=13)
    assert store.list("001") == []
    assert source.is_file() and not (store.root / saved["id"]).exists()


def test_cancel_failure_and_invalid_path_never_publish_history(tmp_path):
    store = FeedbackHistory(tmp_path / "history", renderers=practice_report_renderers())
    source = tmp_path / "source.mp4"
    source.write_bytes(b"mock")
    identity = validate_identity("001", "", "stance", "right")
    with pytest.raises(InterruptedError):
        store.add(identity, source, None, stopped=lambda: True)
    assert store.list("001") == [] and list(store.root.iterdir()) == []
    with pytest.raises(ValueError):
        store.get("../source")
    with pytest.raises(ValueError):
        validate_identity("../other", "", "stance", "left")
    saved = store.add(identity, source, None, analyzer=fake_analyzer)
    with pytest.raises(ValueError):
        store.export(saved["id"], store.root / "report.html")
    (store.root / saved["id"] / saved["videos"]["front"]).unlink()
    with pytest.raises(ValueError, match="原视频"):
        store.reanalyze(saved["id"], analyzer=fake_analyzer)


def test_real_tk_panel_background_analysis_history_and_identity_switch(tmp_path):
    tk = pytest.importorskip("tkinter")
    from apps.tk.views import PracticeControls

    root = tk.Tk()
    root.withdraw()
    messages, statuses = [], []
    busy = []
    controls = PracticeControls(
        root,
        root=root,
        post=_pumped(root),
        set_busy=busy.append,
        show_result=messages.append,
        set_status=statuses.append,
        can_analyze=lambda: True,
    )
    controls.analysis.store = FeedbackHistory(
        tmp_path / "history", renderers=practice_report_renderers()
    )
    controls.student_id.set("001")
    source = tmp_path / "source.mp4"
    source.write_bytes(b"mock")
    identity = controls.identity()
    try:
        controls.analysis.start(
            lambda: controls.history().add(identity, source, None, analyzer=fake_analyzer)
        )
        deadline = time.monotonic() + 5
        while controls.busy and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        assert not controls.busy and busy == [True, False]
        assert messages and "动作问题说明" in messages[-1]
        controls.open_history()
        hist, deadline = controls.history_window, time.monotonic() + 5
        while not hist.history_tree.get_children() and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        assert len(hist.history_tree.get_children()) == 1
        hist.history_tree.selection_set(controls.current["id"])
        while not hist.check_tree.get_children() and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        assert hist.check_tree.get_children()
        controls.student_id.set("002")
        assert controls.current is None and str(controls.export_button.cget("state")) == "disabled"
    finally:
        controls.close()
        root.destroy()


def test_late_cancel_does_not_write_or_replace_result(tmp_path):
    store = FeedbackHistory(tmp_path / "history", renderers=practice_report_renderers())
    source = tmp_path / "source.mp4"
    source.write_bytes(b"mock")
    identity = validate_identity("001", "", "stance", "left")
    stop = threading.Event()

    def cancel_after_inference(*args, **kwargs):
        stop.set()
        return fake_analyzer(*args, **kwargs)

    with pytest.raises(InterruptedError):
        store.add(identity, source, None, analyzer=cancel_after_inference, stopped=stop.is_set)
    assert store.list("001") == []
    stop.clear()
    saved = store.add(identity, source, None, analyzer=fake_analyzer)
    with pytest.raises(InterruptedError):
        store.reanalyze(saved["id"], analyzer=cancel_after_inference, stopped=stop.is_set)
    assert store.get(saved["id"])["revision"] == 1


@pytest.mark.parametrize("waiting", [False, True])
def test_practice_judges_identity_bound_at_recording_start(waiting, tmp_path):
    """评判用开录瞬间绑定的身份；开录后改学号不影响本段。等待到位时不评判。"""
    from types import SimpleNamespace
    from core.workflows import PracticeSession

    identity = validate_identity("recorded_student", "", "rear_low_kick", "right")
    current = {"identity": identity}
    practice = PracticeSession(lambda: current["identity"])
    practice.handle("start", now=0.0, session_ready=True)
    assert [c.kind for c in practice.handle("enter_stable", now=1.0)] == ["BEGIN_SEGMENT"]
    practice.handle(
        "record_started",
        now=1.0,
        segment=SimpleNamespace(segment_id="seg", directory=tmp_path),
    )
    current["identity"] = validate_identity("someone_else", "", "rear_low_kick", "right")
    practice.handle("end")
    front, side = tmp_path / "front.mp4", tmp_path / "side.mp4"
    front.write_bytes(b"x")
    side.write_bytes(b"x")
    practice.handle(
        "segment_update",
        update=SimpleNamespace(
            segment_id="seg",
            status="completed",
            message="",
            error_code=None,
            front_video=front,
            side_video=side,
        ),
    )
    assert practice.phase == "ready_to_judge"
    if waiting:
        practice.handle("start", now=2.0, session_ready=True)
    commands = practice.handle("judge")
    if waiting:
        assert commands == []
        return
    (command,) = commands
    assert command.kind == "START_ANALYSIS"
    assert command.payload["identity"] == identity
    assert (command.payload["front"], command.payload["side"]) == (front, side)
    practice.handle(
        "analysis_saved",
        token=command.payload["token"],
        student_id="recorded_student",
        record={"id": "saved_id"},
    )
    assert practice.record_id == "saved_id"


def test_corrupt_record_is_reported_without_deleting_unmanaged_files(tmp_path):
    store = FeedbackHistory(tmp_path / "history", renderers=practice_report_renderers())
    folder = store.root / ("a" * 32)
    folder.mkdir()
    (folder / "record.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="格式损坏"):
        store.list("001")
    assert (folder / "record.json").is_file()


def combo_series(n=80):
    series = pose_series(n)
    series["landmarks"][:, 0, 0] = 0.56  # 侧面向+x出拳，鼻位于髋前。
    series["times"] = [i / 30 for i in range(n)]
    for start, wrist in ((12, 15), (30, 16)):
        series["landmarks"][start : start + 5, wrist, 0] += [
            0.10,
            0.20,
            0.28,
            0.20,
            0.10,
        ]
    return series


def test_fast_combo_shared_timing_keeps_independent_measurements_and_masks():
    side = combo_series()
    front = pose_series(80)  # 正面投影不明显；同步侧面提供动作时间段。
    front["times"] = side["times"][:]
    data = evaluate_series("straight_combo", "left", {"front": front, "side": side})
    assert data["diagnostics"]["front"]["phaseSource"] == "side_synchronized_timing"
    check = next(
        c
        for c in data["checks"]
        if c["code"] == "shoulder_level" and c["segment"] == "front_straight"
    )
    assert check["status"] in {"candidate", "not_observed"}
    assert {m["view"] for m in check["measurements"]} == {"side"}
    assert all(m["values"] for m in check["measurements"])
    side["valid_mask"][11:19, 23] = False
    data = evaluate_series("straight_combo", "left", {"front": front, "side": side})
    check = next(
        c
        for c in data["checks"]
        if c["code"] == "shoulder_level" and c["segment"] == "front_straight"
    )
    assert check["status"] == "unable"  # 时间段可共享，主判画面缺少髋点，不能从另一面借。
    assert "侧面" in check["reason"] and "有效帧不足" in check["reason"]


def test_small_front_motion_gets_side_timing_in_practice_exam_and_paired_batch(
    tmp_path,
):
    """正面位移小、同步侧面看得清的直拳：练习、考试与 batch paired 用同一套同步相位，适用机位的结论一致（#21）。"""
    from types import SimpleNamespace

    from core.evaluation.matching import dual
    from core.evaluation.scoring import exam_pool
    from core.pose import Pose33RawSeries

    side = combo_series()
    front = pose_series(80)
    front["times"] = side["times"][:]
    check_id = "front_straight:finish:front:punch_extension"
    cfg = FeedbackConfig()

    def raw(series, view):  # 正方形画面：宽高比修正坐标即归一化坐标
        return Pose33RawSeries(
            landmarks=series["landmarks"].copy(),
            meta={
                "video": f"{view}.mp4",
                "fps": 30.0,
                "frame_count": 80,
                "width": 96,
                "height": 96,
                "start_frame": 0,
                "valid_conf_thr": 0.5,
            },
        )

    raws = {"front": raw(front, "front"), "side": raw(side, "side")}
    practice = next(
        c
        for c in evaluate_series("straight_combo", "left", {"front": front, "side": side}, cfg)[
            "checks"
        ]
        if c["id"] == check_id
    )
    practice_side = next(m for m in practice["measurements"] if m["view"] == "side")
    assert practice_side["validFrames"] == practice_side["totalFrames"] > 0

    def exam_side_check():
        names = {"front": ACTIONS["straight_combo"], "side": ACTIONS["straight_combo"]}
        tpls = {v: [tmp_path / v / f"{n}.npz"] for v, n in names.items()}

        def compare(templates, video, **_kwargs):
            return [SimpleNamespace(score=0.8, start_frame=0, end_frame=79) for _ in templates]

        res = exam_pool.score_exam_pools(
            tpls["front"],
            tpls["side"],
            Path("front.mp4"),
            Path("side.mp4"),
            compare=compare,
            raw_series=lambda video, **_k: raws[Path(video).stem],
            stop_evt=threading.Event(),
        )
        report = next(r for r in res.rule_checks if r["view"] == "side")
        return next(c for c in report["checks"] if c.check_id == check_id)

    def lazy(view):
        return lambda start, end: (raws[view].landmarks, dict(raws[view].meta))

    _batch_front, batch_side, _action_records = dual._synchronized_rules(
        lazy("front"),
        lazy("side"),
        action="straight_combo",
        stance="left",
        pose_variant="full",
        stop_evt=threading.Event(),
    )
    for check in (
        exam_side_check(),
        next(c for c in batch_side if c.check_id == check_id),
    ):
        assert check.skip_reason != "phase_not_found"
        assert (check.valid_frames, check.total_frames) == (
            practice_side["validFrames"],
            practice_side["totalFrames"],
        )
        assert check.violation_ratio == pytest.approx(practice_side["violationRatio"])


def test_occluded_far_side_does_not_block_visible_arm_but_hidden_arm_stays_unable():
    front, side = pose_series(), pose_series()
    side["valid_mask"][:, [12, 14, 16, 24]] = False
    data = evaluate_series("stance", "left", {"front": front, "side": side})
    assert _check(data)["status"] == "not_observed"
    assert _check(data, "stance_rear_guard")["status"] == "not_observed"
    front["valid_mask"][:, 14] = False
    assert (
        _check(
            evaluate_series("stance", "left", {"front": front, "side": side}),
            "stance_rear_guard",
        )["status"]
        == "unable"
    )
    record = {
        "result": data,
        "studentId": "test",
        "studentName": "",
        "createdAt": "now",
        "expiresAt": "later",
    }
    text = format_report(record)
    assert "右腕0%" in text and "关键点有效比例" in text and "前手肘角：中位" in text


def test_phase_search_ignores_lost_entry_and_exit_and_keeps_repeated_combos():
    series = combo_series(100)
    series["valid_mask"][:5] = False
    series["valid_mask"][-6:] = False
    for start, wrist in ((55, 15), (73, 16)):
        series["landmarks"][start : start + 5, wrist, 0] += [
            0.10,
            0.20,
            0.28,
            0.20,
            0.10,
        ]
    windows = phase_windows(series, "straight_combo", "left", FeedbackConfig())
    assert windows[("stance", "start")][0] >= 5
    assert windows[("stance", "end")][-1] < 94
    assert len(contiguous_runs(windows[("front_straight", "finish")])) == 2
    assert len(contiguous_runs(windows[("rear_straight", "finish")])) == 2


def test_shared_timestamps_are_not_guessed_from_separate_peak_detections():
    front, side = combo_series(), combo_series()
    side["times"] = [t + 0.2 for t in side["times"]]
    data = evaluate_series("straight_combo", "left", {"front": front, "side": side})
    assert data["alignment"]["sideOffsetSeconds"] == 0
    assert data["alignment"]["timingSource"] == "side"
    assert (
        data["diagnostics"]["front"]["projectedPhaseInstances"]
        == data["diagnostics"]["side"]["phaseInstances"]
    )
    for start, wrist in ((50, 15), (67, 16)):
        front["landmarks"][start : start + 5, wrist, 0] += [
            0.10,
            0.20,
            0.28,
            0.20,
            0.10,
        ]
    revised = evaluate_series("straight_combo", "left", {"front": front, "side": side})
    for view in ("front", "side"):
        observed = lambda result: [
            stage for stage in result["phaseWindows"][view] if stage["segment"] != "stance"
        ]
        assert observed(revised) == observed(data)
    assert revised["diagnostics"]["front"]["eventDetails"] == []


def test_target_view_motion_does_not_replace_shared_source_result():
    front, side = combo_series(), combo_series()
    front["landmarks"][30:35, 16, 0] = 0.75
    data = evaluate_series("straight_combo", "left", {"front": front, "side": side})
    assert data["diagnostics"]["front"]["phaseSource"] == "side_synchronized_timing"
    assert (
        data["diagnostics"]["front"]["projectedPhaseInstances"]
        == data["diagnostics"]["side"]["phaseInstances"]
    )
    assert data["phaseWindows"]["front"] == data["phaseWindows"]["side"]


def test_1080p_30fps_analysis_keeps_every_frame(tmp_path):
    path = tmp_path / "full-resolution.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1920, 1080))
    assert writer.isOpened()
    try:
        for _ in range(12):
            writer.write(np.zeros((1080, 1920, 3), np.uint8))
    finally:
        writer.release()
    seen = []

    class Pipeline:
        def infer(self, frame, *, timestamp_ms):
            seen.append((frame.shape, timestamp_ms))
            return None, []

        def close(self):
            pass

    series = extract_series(path, FeedbackConfig(), lambda: False, Pipeline)
    assert series["frames"] == list(range(12))
    assert all(shape == (1080, 1920, 3) for shape, _ in seen)
    assert series["capture"]["sourceFps"] == 30 and series["capture"]["stride"] == 1
    assert series["capture"]["analyzedFrames"] == 12 and not series["valid_mask"].any()


def test_real_tk_invalid_config_reports_analysis_not_started(tmp_path, monkeypatch):
    """feedback_config.json 损坏：analyze_recording 报错并返回 False，修好后重试能真正启动。"""
    tk = pytest.importorskip("tkinter")
    import apps.tk.controllers.practice_analysis as panel
    from apps.tk.views import PracticeControls

    root = tk.Tk()
    root.withdraw()
    messages, busy = [], []
    controls = PracticeControls(
        root,
        root=root,
        post=_pumped(root),
        set_busy=busy.append,
        show_result=messages.append,
        set_status=lambda _: None,
        can_analyze=lambda: True,
    )
    controls.analysis.store = FeedbackHistory(
        tmp_path / "history", renderers=practice_report_renderers()
    )
    controls.student_id.set("001")
    source = tmp_path / "source.mp4"
    source.write_bytes(b"mock")

    def broken_config():
        raise ValueError("feedback_config.json 格式错误")

    try:
        monkeypatch.setattr(panel, "load_feedback_config", broken_config)
        assert controls.analyze_recording(controls.identity(), source, None) is False
        assert messages == ["feedback_config.json 格式错误"] and busy == [] and not controls.busy
        monkeypatch.undo()
        monkeypatch.setattr(panel, "analyze_feedback", fake_analyzer)
        assert controls.analyze_recording(controls.identity(), source, None) is True
        assert busy == [True]
        deadline = time.monotonic() + 5
        while controls.busy and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        assert not controls.busy and busy == [True, False]
    finally:
        controls.close()
        root.destroy()


def test_real_tk_evidence_frames_and_model_choice(tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    import apps.tk.controllers.practice_analysis as panel
    from apps.tk.views import PracticeControls

    root = tk.Tk()
    root.withdraw()
    controls = PracticeControls(
        root,
        root=root,
        post=_pumped(root),
        set_busy=lambda _: None,
        show_result=lambda _: None,
        set_status=lambda _: None,
        can_analyze=lambda: True,
    )
    controls.analysis.store = FeedbackHistory(
        tmp_path / "history", renderers=practice_report_renderers()
    )
    controls.student_id.set("evidence-test")
    controls.action.set(ACTIONS["stance"])
    try:
        source = video(tmp_path / "source.avi", frames=32)
        side = video(tmp_path / "side.avi", frames=32)
        saved = controls.history().add(controls.identity(), source, side, analyzer=fake_analyzer)
        controls.set_current(saved)
        controls.open_history()
        hist, deadline = controls.history_window, time.monotonic() + 5
        while not hist.history_tree.get_children() and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        hist.history_tree.selection_set(saved["id"])
        while hist.selected_record is None and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        hist.check_tree.selection_set(_check(saved["result"], "stance_width")["id"])
        hist.show_evidence()
        root.update()
        window = next(
            w
            for w in root.winfo_children()
            if isinstance(w, tk.Toplevel) and w.title().startswith("证据帧")
        )
        assert len(window._photos) == 2
        captured = []
        monkeypatch.setattr(
            panel,
            "analyze_feedback",
            lambda *args, **kwargs: captured.append(kwargs["config"]),
        )
        controls.analysis_model.set("Lite（快速对比）")
        analyze = controls.analysis.analyzer(controls.analysis_model.get())
        controls.analysis_model.set("Full（精细分析）")
        analyze()
        assert captured[0].pose_variant == "lite"  # 主线程选择快照，不在工作线程读取Tk变量。
    finally:
        controls.close()
        root.destroy()


def test_history_export_uses_injected_renderers_only(tmp_path):
    renderers = {
        ".html": lambda record, root: f"{record['studentId']}|{root.name}",
    }
    store = FeedbackHistory(tmp_path / "history", renderers=renderers)
    source = tmp_path / "source.avi"
    source.write_bytes(b"mock video, inference is injected")
    saved = store.add(
        validate_identity("001", "张同学", "front_straight", "left"),
        source,
        None,
        analyzer=fake_analyzer,
    )

    report = store.export(saved["id"], tmp_path / "r.html")
    assert report.read_text(encoding="utf-8") == "001|history"

    with pytest.raises(ValueError, match="未配置 .htm 报告的生成方式"):
        store.export(saved["id"], tmp_path / "r.htm")


def test_upright_frames_before_the_stance_are_not_the_start_stance():
    """D-3：考生先直立（双手下垂）再摆实战式；起始实战式窗口只能落在手抬到护位之后。"""
    series = pose_series(n=40)
    lm = series["landmarks"]
    lm[:20, 15, :2] = (0.4, 0.6)  # 前 20 帧双手下垂到髋部高度（直立）
    lm[:20, 16, :2] = (0.6, 0.6)
    lm[:20, 13, :2] = (0.4, 0.45)
    lm[:20, 14, :2] = (0.6, 0.45)
    diagnostics = {}
    windows = phase_windows(series, "stance", "left", FeedbackConfig(), diagnostics)
    assert windows[("stance", "start")][0] >= 20
    upright_only = pose_series(n=40)
    upright_only["landmarks"][:] = lm[0]
    assert phase_windows(upright_only, "stance", "left", FeedbackConfig(), {}) == {}


@pytest.mark.parametrize("other_state", ["missing", "hidden", "different_time"])
@pytest.mark.parametrize("low", [False, True])
def test_front_only_check_does_not_require_the_other_view(other_state, low):
    front, side = pose_series(), pose_series()
    front["landmarks"][:, 15, 1] = 0.4 if low else 0.2
    views = {"front": front, "side": side}
    if other_state == "missing":
        del views["side"]
    elif other_state == "hidden":
        side["valid_mask"][:] = False
    else:
        side["times"] = [time + 2 for time in side["times"]]
    check = _check(evaluate_series("stance", "left", views), "stance_height")
    assert check["status"] == ("candidate" if low else "not_observed")
    assert {m["view"] for m in check["measurements"]} == {"front"}
    assert all(ref.startswith("front:") for ref in check["evidence"])
    front["valid_mask"][:] = False
    assert _check(evaluate_series("stance", "left", views), "stance_height")["status"] == "unable"


def test_measurement_display_strict_essential_detail_separation_and_modes():
    """必要测量数据只含物理量，详细数据含口径/帧率/范围/轮次；覆盖四种判定口径与多指标超标。"""
    # 1. frame_ratio + representativeValue + targetText
    elbow_check = {
        "id": "stance:start:front:stance_elbow",
        "code": "stance_elbow",
        "name": "前手肘角不在80°～135°",
        "standard": "前手自然架起微屈；判定：前手肘角保持在 80°～135°",
        "status": "candidate",
        "reason": "前手肘角实测中位 78.5°（要求 80°～135°）",
        "fusion": {"method": "primary_view", "baseWeights": {"front": 0.0, "side": 1.0}},
        "measurements": [
            {
                "view": "side",
                "validFrames": 18,
                "totalFrames": 20,
                "violationRatio": 0.72,
                "verdictMode": "frame_ratio",
                "triggerRatio": 0.30,
                "values": [
                    {
                        "name": "前手肘角",
                        "unit": "度",
                        "median": 78.5,
                        "min": 74.0,
                        "max": 85.0,
                        "targetText": "80°～135°",
                        "representativeValue": 76.2,
                        "verdictValue": 78.5,
                        "verdictLabel": "实测中位",
                        "exceeded": True,
                    }
                ],
            }
        ],
    }
    view = build_check_measurement_view(elbow_check)
    assert isinstance(view, CheckMeasurementView)
    assert view.essential_lines == ("前手肘角：78.5°（截图帧 76.2°；要求 80°～135°）",)
    assert view.detail_lines == (
        "观察机位：侧面",
        "判定口径：按有效帧超标占比判定（超标帧占比 ≥ 30% 判未达标）",
        "有效帧 18/20，超标帧占比 72%",
        "前手肘角：中位 78.5°，范围 74.0°～85.0°",
    )
    essential_only = format_check_detail_text(elbow_check, include_detail=False)
    assert "前手肘角：78.5°（截图帧 76.2°；要求 80°～135°）" in essential_only
    for forbidden in ("观察机位", "判定口径", "有效帧", "超标帧占比", "权重", "复核"):
        assert forbidden not in essential_only

    # 2. per_instance multi-rep: failing rep surfaces in essential, full rep list in detail
    unrecovered = {
        "id": "rear_straight:motion:side:punch_unrecovered",
        "code": "punch_unrecovered",
        "status": "candidate",
        "fusion": {"method": "primary_view", "baseWeights": {"front": 0.0, "side": 1.0}},
        "measurements": [
            {
                "view": "side",
                "validFrames": 30,
                "totalFrames": 30,
                "violationRatio": 0.33,
                "verdictMode": "per_instance",
                "triggerRatio": 0.50,
                "instances": [
                    {
                        "repetition": 1,
                        "passed": True,
                        "startTime": 0.50,
                        "endTime": 1.10,
                        "values": [
                            {
                                "name": "出拳峰值后滞留时长",
                                "unit": "秒",
                                "value": 0.10,
                                "targetText": "≤ 0.45 秒",
                                "exceeded": False,
                            }
                        ],
                    },
                    {
                        "repetition": 2,
                        "passed": False,
                        "startTime": 1.80,
                        "endTime": 2.65,
                        "values": [
                            {
                                "name": "出拳峰值后滞留时长",
                                "unit": "秒",
                                "value": 0.65,
                                "targetText": "≤ 0.45 秒",
                                "exceeded": True,
                            }
                        ],
                    },
                ],
                "values": [
                    {
                        "name": "出拳峰值后滞留时长",
                        "unit": "秒",
                        "median": 0.10,
                        "min": 0.10,
                        "max": 0.65,
                        "targetText": "≤ 0.45 秒",
                        "verdictValue": 0.65,
                        "verdictLabel": "超标轮次",
                        "exceeded": True,
                    }
                ],
            }
        ],
    }
    uview = build_check_measurement_view(unrecovered)
    assert uview.essential_lines == ("出拳峰值后滞留时长：第 2 次 0.65 秒（要求 ≤ 0.45 秒）",)
    assert "第 1 次（0.50s–1.10s）：0.10 秒（达标）" in uview.detail_lines
    assert "第 2 次（1.80s–2.65s）：0.65 秒（未达标）" in uview.detail_lines
    assert any("按每次动作单独统计" in line for line in uview.detail_lines)

    # 3. settled_tail + settledFrames & absence + multi-metric exceeded
    tail_check = {
        "id": "stance:end:front:guard_elbow",
        "code": "guard_elbow",
        "measurements": [
            {
                "view": "front",
                "validFrames": 20,
                "totalFrames": 20,
                "violationRatio": 0.70,
                "verdictMode": "settled_tail",
                "triggerRatio": 0.30,
                "settledFrames": 10,
                "values": [
                    {
                        "name": "肘在肩下距离",
                        "unit": "倍上身长",
                        "median": 0.10,
                        "min": 0.06,
                        "max": 0.14,
                        "targetText": "≥ 0.18 倍上身长",
                        "verdictValue": 0.10,
                    }
                ],
            }
        ],
    }
    tview = build_check_measurement_view(tail_check)
    assert tview.essential_lines == ("肘在肩下距离：0.10 倍上身长（要求 ≥ 0.18 倍上身长）",)
    assert any("稳定段 10 帧" in line for line in tview.detail_lines)
    assert any("稳定尾段 10 帧" in line for line in tview.detail_lines)

    knee_absence = {
        "id": "stance:start:side:stance_knee",
        "measurements": [
            {
                "view": "side",
                "validFrames": 12,
                "totalFrames": 12,
                "violationRatio": 1.0,
                "verdictMode": "absence",
                "values": [
                    {
                        "name": "左膝角",
                        "unit": "度",
                        "median": 165.0,
                        "min": 162.0,
                        "max": 168.0,
                        "targetText": "≤ 179°",
                        "verdictValue": 165.0,
                        "exceeded": False,
                    },
                    {
                        "name": "右膝角",
                        "unit": "度",
                        "median": 179.5,
                        "min": 179.2,
                        "max": 179.8,
                        "targetText": "≤ 179°",
                        "verdictValue": 179.5,
                        "exceeded": True,
                    },
                ],
            }
        ],
    }
    kview = build_check_measurement_view(knee_absence)
    assert kview.essential_lines == (
        "左膝角：165.0°（要求 ≤ 179°）",
        "右膝角：179.5°（要求 ≤ 179°；未达标）",
    )
    assert any("单次动作内至少须出现 1 帧达标" in line for line in kview.detail_lines)


def test_measurement_display_dual_view_legacy_unable_grouped_and_exam_parity():
    """双视角权重只进详细页；修复无 fusion 时丢失测量；合并检查项去重样板；考试复用同一 SSOT。"""
    dual_check = {
        "id": "front_hook:finish:front:shoulder_level",
        "code": "shoulder_level",
        "name": "摆拳高度未与肩平",
        "bodyPart": "前拳",
        "segment": "front_hook",
        "segmentLabel": "前手摆拳",
        "phase": "finish",
        "phaseLabel": "动作结束瞬间",
        "standard": "拳头与肩大致齐平；判定：拳肩高度差 ≤ 0.20 倍上身长",
        "status": "candidate",
        "reason": "正面与侧面均高于 0.20 倍上身长",
        "fusion": {
            "method": "weighted_support",
            "baseWeights": {"front": 0.6, "side": 0.4},
            "effectiveWeights": {"front": 0.6, "side": 0.4},
            "support": 1.0,
            "threshold": 0.5,
        },
        "measurements": [
            {
                "view": "front",
                "validFrames": 12,
                "totalFrames": 12,
                "violationRatio": 1.0,
                "values": [
                    {
                        "name": "拳肩高度差",
                        "unit": "倍上身长",
                        "median": 0.25,
                        "min": 0.21,
                        "max": 0.29,
                        "targetText": "≤ 0.20 倍上身长",
                        "verdictValue": 0.25,
                    }
                ],
            },
            {
                "view": "side",
                "validFrames": 10,
                "totalFrames": 10,
                "violationRatio": 0.90,
                "values": [
                    {
                        "name": "拳肩高度差",
                        "unit": "倍上身长",
                        "median": 0.22,
                        "min": 0.18,
                        "max": 0.25,
                        "targetText": "≤ 0.20 倍上身长",
                        "verdictValue": 0.22,
                    }
                ],
            },
        ],
    }
    dview = build_check_measurement_view(dual_check)
    assert dview.essential_lines == (
        "拳肩高度差（正面）：0.25 倍上身长（要求 ≤ 0.20 倍上身长）",
        "拳肩高度差（侧面）：0.22 倍上身长（要求 ≤ 0.20 倍上身长）",
    )
    assert all("权重" not in line and "支持度" not in line for line in dview.essential_lines)
    assert any("视角权重：基础 正面 60% / 侧面 40%" in line for line in dview.detail_lines)
    assert any(
        "实际权重：正面 60% / 侧面 40%；问题支持度 100%" in line for line in dview.detail_lines
    )
    assert all("工程初值" not in line and "非成绩" not in line for line in dview.detail_lines)

    # 旧版 schemaVersion=1 且 fusion=None：不丢 measurements，且无单视角权重套话；unable 无物理值时 essential 为空。
    motion_legacy = {
        "id": "rear_straight:motion:front:guard_back",
        "code": "guard_back",
        "name": "护手肘退到身后",
        "bodyPart": "前护手",
        "segment": "rear_straight",
        "segmentLabel": "后手直拳",
        "phase": "motion",
        "phaseLabel": "动作过程",
        "standard": "护手肘退到身后距离 ≤ 0.18 倍上身长",
        "status": "candidate",
        "review": "confirmed",
        "reason": "后拉过深",
        "fusion": None,
        "measurements": [
            {
                "view": "front",
                "validFrames": 14,
                "totalFrames": 16,
                "violationRatio": 0.75,
                "values": [
                    {
                        "name": "护手肘退到身后距离",
                        "unit": "倍上身长",
                        "median": 0.25,
                        "min": 0.15,
                        "max": 0.31,
                    }
                ],
            }
        ],
    }
    finish_legacy = {
        **motion_legacy,
        "id": "rear_straight:finish:front:guard_back",
        "phase": "finish",
        "phaseLabel": "动作结束瞬间",
        "review": "pending",
    }
    unable_legacy = {
        "id": "stance:end:front:stance_width",
        "code": "stance_width",
        "name": "站距",
        "segment": "stance",
        "phase": "end",
        "status": "unable",
        "reason": "左脚尖有效帧不足",
        "measurements": [
            {
                "view": "front",
                "validFrames": 0,
                "totalFrames": 7,
                "violationRatio": None,
                "values": [],
            }
        ],
    }
    record = {
        "id": "a" * 32,
        "studentId": "S1",
        "action": "rear_straight",
        "stance": "left",
        "createdAt": "2026-10-01T10:00:00Z",
        "result": {
            "schemaVersion": 1,
            "backend": "mediapipe",
            "checks": [motion_legacy, finish_legacy, unable_legacy],
            "reviewHistory": [
                {
                    "checkId": motion_legacy["id"],
                    "at": "2026-10-01T10:05:00Z",
                    "teacher": "李老师",
                    "after": "confirmed",
                    "reason": r"复核确认 D:\private\clip.mp4",
                }
            ],
        },
    }
    model = build_report_model(record)
    m0 = model.candidate_checks[0]
    assert m0.essential_lines == ("护手肘退到身后距离：中位 0.25（范围 0.15～0.31）倍上身长",)
    assert m0.detail_lines == ("观察机位：正面", "有效帧 14/16，超标帧占比 75%")
    assert m0.audit_lines and "2026-10-01T10:05:00Z" not in m0.audit_lines[0]
    assert "[已脱敏路径]" in m0.audit_lines[0] and r"D:\private" not in m0.audit_lines[0]
    assert model.unable_checks[0].essential_lines == ()
    assert model.unable_checks[0].detail_lines == (
        "观察机位：正面",
        "有效帧 0/7，超标帧占比 不可用",
    )

    grouped = group_action_issues(model.candidate_checks, "rear_straight")
    assert len(grouped) == 1
    assert grouped[0].detail_lines.count("观察机位：正面") == 1
    assert "动作过程" in grouped[0].essential_lines and "动作结束瞬间" in grouped[0].essential_lines
    assert grouped[0].audit_lines[0].startswith("动作过程：")

    # 文本模型与记录字典入口统一输出标准/依据/必要测量数据/详细数据/复核记录
    model_text = render_report_text(model)
    dict_text = format_report(record)
    for txt in (model_text, dict_text):
        assert "标准：" in txt and "依据：" in txt
        assert "必要测量数据：" in txt and "详细数据：" in txt and "复核记录：" in txt

    # 考试模型直接复用 build_check_measurement_view()
    exam_model = build_exam_report_model(
        {
            "scoring_mode": "rules_only",
            "combined_percent": 95,
            "actions": [
                {
                    "action": "front_hook",
                    "action_label": "前手摆拳",
                    "final_score": 0.95,
                    "checks": [
                        {
                            "check_id": dual_check["id"],
                            "action": "front_hook",
                            "action_label": "前手摆拳",
                            "phase": "finish",
                            "name": dual_check["name"],
                            "body_part": dual_check["bodyPart"],
                            "standard": dual_check["standard"],
                            "view": "any",
                            "machine_status": "violation",
                            "effective_status": "violation",
                            "deduction_points": 5.0,
                            "applied_deduction": 5.0,
                            "reason": dual_check["reason"],
                            "fusion": dual_check["fusion"],
                            "measurements": dual_check["measurements"],
                        }
                    ],
                }
            ],
        }
    )
    exam_chk = exam_model.candidate_checks[0]
    assert (exam_chk.essential_lines, exam_chk.detail_lines) == (
        dview.essential_lines,
        dview.detail_lines,
    )
    exam_text = render_report_text(exam_model)
    assert "拳肩高度差（正面）：0.25 倍上身长（要求 ≤ 0.20 倍上身长）" in exam_text
    assert "实际权重：正面 60% / 侧面 40%；问题支持度 100%" in exam_text
