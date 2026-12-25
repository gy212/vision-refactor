"""Unit tests for core.feedback_report and HTML export integration."""

from dataclasses import replace
import html
from pathlib import Path
import re

import cv2
import numpy as np
import pytest

from core.evaluation import ACTIONS, PHASES
from core.services import HistoryStore as FeedbackHistory
from core.reporting import (
    NormalizedCheck,
    PhaseTimelineItem,
    StatusCounts,
    build_check_measurement_view,
    build_report_model,
    extract_evidence_frame,
    format_check_detail_text,
    format_report,
    practice_report_renderers,
    render_model_html,
    render_report_text,
)
from core.reporting.html import generate_phase_timeline_svg, render_html_report


def make_synthetic_check(
    code: str = "stance_elbow",
    segment: str = "stance",
    phase: str = "start",
    role: str = "front",
    status: str = "candidate",
    review: str = "pending",
    reason: str = "前手大小臂夹角不足90°",
    evidence: list[str] | None = None,
) -> dict:
    eff_w = {} if status == "unable" else {"front": 0.5, "side": 0.5}
    sup = None if status == "unable" else 0.8
    vals = [dict(name="肘角", median=82.5, min=78.0, max=88.0, unit="°")]
    meas = [dict(view="front", validFrames=20, totalFrames=24, violationRatio=0.8, values=vals)]
    fus = dict(
        method="action_rule_quality_weighted_v1",
        baseWeights={"front": 0.5, "side": 0.5},
        effectiveWeights=eff_w,
        support=sup,
        threshold=0.5,
        calibrationStatus="unvalidated",
    )
    return {
        "id": f"{segment}:{phase}:{role}:{code}",
        "code": code,
        "name": f"测试问题-{code}",
        "bodyPart": "前侧臂肘（左）",
        "segment": segment,
        "segmentLabel": ACTIONS.get(segment, segment),
        "phase": phase,
        "phaseLabel": PHASES.get(phase, phase),
        "standard": "前手大小臂夹角90°～135°",
        "source": "武术散打得分点.docx",
        "status": status,
        "review": review,
        "reason": reason,
        "evidence": ["front:0"] if evidence is None else evidence,
        "measurements": meas,
        "fusion": fus,
    }


def make_synthetic_record(
    student_id: str = "001",
    student_name: str = "张同学",
    action: str = "straight_combo",
    stance: str = "left",
    checks: list[dict] | None = None,
    needs_rerecord: bool = False,
    evidence: list[dict] | None = None,
    videos: dict[str, str] | None = None,
) -> dict:
    if checks is None:
        checks = [
            make_synthetic_check("stance_elbow", phase="start", status="candidate"),
            make_synthetic_check("guard_low", "front_straight", "motion", status="not_observed"),
            make_synthetic_check(
                "guard_back", "rear_straight", "motion", status="unable", reason="侧面视角被遮挡"
            ),
            make_synthetic_check(
                "punch_extension",
                "front_straight",
                "finish",
                status="unable",
                reason="正面手肘关键点遮挡",
            ),
        ]

    if evidence is None:
        # 33 MediaPipe landmarks
        lms = [[0.5, 0.5, 0.0, 1.0] for _ in range(33)]
        # Add distinct position for wrist/elbow
        lms[11], lms[13], lms[15] = (
            [0.4, 0.3, 0.0, 1.0],
            [0.35, 0.45, 0.0, 1.0],
            [0.3, 0.4, 0.0, 1.0],
        )
        ev = dict(
            id="front:0",
            view="front",
            frame=0,
            timeSeconds=0.125,
            landmarks=lms,
            validMask=[True] * 33,
        )
        evidence = [ev]

    pw = [
        dict(segment=s, phase=p, ranges=[r])
        for s, p, r in (
            ("stance", "start", [0.0, 0.35]),
            ("front_straight", "motion", [0.35, 0.75]),
            ("front_straight", "finish", [0.70, 0.80]),
            ("rear_straight", "motion", [0.80, 1.20]),
            ("rear_straight", "finish", [1.15, 1.25]),
            ("stance", "end", [1.25, 1.60]),
        )
    ]
    diag_f = {"phaseSource": "own_view", "bodyValidFrames": 45, "totalFrames": 48, "reason": "正常"}
    diag_f["jointValidRatios"] = [1.0] * 33
    cap_f = {
        "width": 640,
        "height": 480,
        "sourceFps": 30.0,
        "sourceFrames": 48,
        "analyzedFrames": 48,
    }
    cap_f.update({"inferenceWidth": 256, "inferenceHeight": 256, "analysisSeconds": 0.5})
    return {
        "schemaVersion": 1,
        "id": "a" * 32,
        "studentId": student_id,
        "studentName": student_name,
        "action": action,
        "stance": stance,
        "createdAt": "2026-09-26T12:00:00Z",
        "expiresAt": "2026-10-10T12:00:00Z",
        "revision": 1,
        "status": "ready",
        "sourcePaths": {
            "front": "D:/CodeProject/vision/outputs/front.mp4",
            "side": "D:/CodeProject/vision/outputs/side.mp4",
        },
        "videos": videos or {"front": "front.mp4", "side": "side.mp4"},
        "result": {
            "schemaVersion": 1,
            "ruleVersion": "sanda-feedback-mediapipe-2026-09-20-v4",
            "action": action,
            "stance": stance,
            "backend": "mediapipe",
            "summary": "测试动作问题说明总结",
            "needsRerecord": needs_rerecord,
            "checks": checks,
            "evidence": evidence,
            "phaseWindows": {"front": pw},
            "diagnostics": {"front": diag_f},
            "capture": {"front": cap_f},
            "alignment": {"method": "action_peaks", "sideOffsetSeconds": 0.02, "reliable": True},
            "reviewHistory": [],
        },
    }


def make_dummy_video(path: Path, width: int = 120, height: int = 120, frames: int = 5) -> Path:
    """Create a minimal real OpenCV readable AVI/MP4 video file."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    out = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    for i in range(frames):
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:, :] = (i * 40 % 255, 100, 150)
        out.write(img)
    out.release()
    return path


# ---------------------------------------------------------------------------
# Test 1: Item Conservation Law and Review States
# ---------------------------------------------------------------------------


def test_status_counts_conservation_law():
    """Verify strict conservation invariant across all categories and teacher review transitions."""
    # 1. Initial synthetic record with 1 candidate, 1 not_observed, 2 unable
    rec = make_synthetic_record()
    model = build_report_model(rec)
    c = model.counts

    assert c.total_checks == 4
    assert c.candidate_count == 1
    assert c.unconfirmed_count == 1
    assert c.confirmed_count == 0
    assert c.revoked_count == 0
    assert c.not_observed_count == 1
    assert c.unable_count == 2
    assert c.verify_conservation()
    cand = model.candidate_checks[0]
    assert cand.essential_lines == ("肘角：中位 82.5°（范围 78.0°～88.0°）",)
    assert cand.detail_lines == ("观察机位：正面", "有效帧 20/24，超标帧占比 80%")
    assert cand.audit_lines == ()

    # 2. Teacher confirms the candidate
    rec["result"]["checks"][0]["review"] = "confirmed"
    model_conf = build_report_model(rec)
    c_conf = model_conf.counts
    assert c_conf.total_checks == 4
    assert c_conf.candidate_count == 1
    assert c_conf.confirmed_count == 1
    assert c_conf.unconfirmed_count == 0
    assert c_conf.revoked_count == 0
    assert c_conf.not_observed_count == 1
    assert c_conf.unable_count == 2
    assert c_conf.verify_conservation()

    # 3. Teacher revokes the candidate
    rec["result"]["checks"][0]["review"] = "revoked"
    model_rev = build_report_model(rec)
    c_rev = model_rev.counts
    assert c_rev.total_checks == 4
    assert c_rev.candidate_count == 0
    assert c_rev.unconfirmed_count == 0
    assert c_rev.confirmed_count == 0
    assert c_rev.revoked_count == 1
    # Revoked NEVER increases not_observed!
    assert c_rev.not_observed_count == 1
    assert c_rev.unable_count == 2
    assert c_rev.verify_conservation()
    assert len(model_rev.candidate_checks) == 0
    assert len(model_rev.revoked_checks) == 1


# ---------------------------------------------------------------------------
# Test 2: Priority Headline Hierarchy (Strict 3-State)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "specs,needs_rerecord,expected_title,expected_level",
    [
        ([("c1", "unable"), ("c2", "unable")], True, "本次未能完成有效判断", "error"),
        (
            [("c1", "not_observed"), ("c2", "unable")],
            False,
            "分析完成，部分项目暂无法判断",
            "warning",
        ),
        ([("c1", "candidate"), ("c2", "unable")], False, "分析完成，部分项目暂无法判断", "warning"),
        (
            [("c1", "candidate"), ("c2", "not_observed")],
            False,
            "发现疑似动作问题，请核对依据",
            "warning",
        ),
        (
            [("c1", "not_observed"), ("c2", "not_observed")],
            False,
            "已检查项目未发现问题",
            "success",
        ),
        ([("c1", "candidate", "revoked")], False, "候选问题已全部撤销", "info"),
    ],
)
def test_headline_priority_hierarchy(specs, needs_rerecord, expected_title, expected_level):
    checks = [
        make_synthetic_check(code=s[0], status=s[1], review=s[2] if len(s) > 2 else "pending")
        for s in specs
    ]
    rec = make_synthetic_record(checks=checks, needs_rerecord=needs_rerecord)
    model = build_report_model(rec)
    assert model.headline.title == expected_title
    assert model.headline.level == expected_level
    if needs_rerecord and expected_title != "本次未能完成有效判断":
        assert "请重新录制" in model.headline.subtitle


# ---------------------------------------------------------------------------
# Test 3: Prohibit Grading Artifacts
# ---------------------------------------------------------------------------


def test_prohibit_grading_artifacts():
    """Ensure no scores, penalty points, or pass rates exist in models or HTML report."""
    rec = make_synthetic_record()
    model = build_report_model(rec)
    html_text = render_html_report(rec)

    # Prohibit score patterns and penalty point displays
    assert not re.search(r"总分[：:\s]*\d+", html_text)
    assert not re.search(r"得分[：:\s]*\d+", html_text)
    assert not re.search(r"扣分[：:\s]*\d+", html_text)
    assert not re.search(r"扣\s*\d+\s*分", html_text)
    assert not re.search(r"合格率[：:\s]*\d+%", html_text)
    assert not re.search(r"准确率[：:\s]*\d+%", html_text)
    assert "<progress" not in html_text
    assert "评分进度条" not in html_text
    assert "动作得分" not in html_text
    for kw in ["得分", "扣分", "扣 2 分", "合格率", "准确率", "评分进度条", "动作得分"]:
        assert kw not in model.headline.title
        assert kw not in model.headline.subtitle


# ---------------------------------------------------------------------------
# Test 4: Same-Reason Grouping
# ---------------------------------------------------------------------------


def test_same_reason_grouping():
    """Group checks with identical reason within same phase/view into collapsible clusters."""
    checks = [
        make_synthetic_check(code="c1", phase="start", reason="缺少侧面录像"),
        make_synthetic_check(code="c2", phase="start", reason="缺少侧面录像"),
        make_synthetic_check(code="c3", phase="start", reason="缺少侧面录像"),
        make_synthetic_check(code="c4", phase="motion", reason="出拳未与肩平齐"),
    ]
    rec = make_synthetic_record(checks=checks)
    model = build_report_model(rec)

    groups = model.candidate_groups
    assert len(groups) == 2
    assert groups[0].count == 3
    assert groups[0].reason == "缺少侧面录像"
    assert len(groups[0].checks) == 3
    assert groups[1].count == 1
    assert groups[1].reason == "出拳未与肩平齐"


# ---------------------------------------------------------------------------
# Test 5: Legacy Record Compatibility
# ---------------------------------------------------------------------------


def test_legacy_record_compatibility():
    """Ensure legacy or degraded records missing fields normalize gracefully without error."""
    legacy_rec = {
        "id": "b" * 32,
        "studentId": "002",
        "studentName": "",
        "action": "stance",
        "stance": "right",
        "createdAt": "2026-09-20T10:00:00",  # Naive UTC string
        "result": {"backend": "unknown_legacy", "needsRerecord": False},
    }
    model = build_report_model(legacy_rec)
    assert model.header.student_id == "002"
    assert model.header.student_name == ""
    assert "旧版规则检查记录" in model.header.backend_description
    assert model.counts.total_checks == 0
    assert model.counts.verify_conservation()
    assert model.all_checks == []
    assert "未保存详细检查清单" in model.headline.subtitle
    assert len(model.phases) == 2
    assert model.phases[0].title == "开始实战式"
    assert model.phases[1].title == "结束实战式"

    html_output = render_html_report(legacy_rec)
    assert "散打学生练习分析图文报告" in html_output
    assert "002" in html_output


def test_legacy_pending_rule_and_trial_degrade_to_unable_cleanly():
    """存量旧版 record.json 含 status=pending_rule 或 availability=trial 时无损归入 unable、清洗试用标签且守恒。"""
    legacy_checks = [
        {
            **make_synthetic_check(code="hip_turn", segment="rear_low_kick", phase="motion"),
            "status": "pending_rule",
            "reason": "",
            "blockedReason": "旧版门禁未启用说明",
            "availability": {"state": "calibration_failed", "label": "样本验证未通过"},
        },
        {
            **make_synthetic_check(
                code="stance_torso", segment="stance", phase="start", status="candidate"
            ),
            "name": "躯干正向前方（试用）",
            "availability": {"state": "trial", "reason": "待补充样本"},
        },
        make_synthetic_check(
            code="arm_swing",
            segment="rear_low_kick",
            phase="finish",
            status="not_observed",
        ),
    ]
    rec = make_synthetic_record(action="rear_low_kick", checks=legacy_checks)
    rec["result"]["fusionMethod"] = "action_rule_quality_weighted_v1"

    model = build_report_model(rec)
    assert model.counts.verify_conservation()
    assert model.counts.total_checks == 3
    assert model.counts.unable_count == 1
    assert model.counts.candidate_count == 1
    assert model.counts.not_observed_count == 1

    degraded = model.unable_checks[0]
    assert degraded.status == "unable"
    assert degraded.status_display == "暂无法判断"
    assert degraded.reason == "旧版门禁未启用说明"

    cleaned_trial = model.candidate_checks[0]
    assert cleaned_trial.name == "躯干正向前方"
    assert "试用" not in cleaned_trial.status_display
    assert "试用检查" not in cleaned_trial.reason

    html_output = render_html_report(rec)
    assert "未自动检查" not in html_output
    assert "pill-pending" not in html_output
    assert "（试用）" not in html_output
    assert "暂无法判断的项目 (1项)" in html_output

    text_output = format_report(rec)
    assert "（试用）" not in text_output
    assert "试用说明" not in text_output
    assert "旧版门禁未启用说明" in text_output


# ---------------------------------------------------------------------------
# Test 6: Diagram-Design Compliant SVG Timeline
# ---------------------------------------------------------------------------


def test_phase_timeline_svg_conformance():
    """Verify inline SVG timeline complies strictly with diagram-design Process/Timeline rules."""
    rec = make_synthetic_record()
    model = build_report_model(rec)
    svg = generate_phase_timeline_svg(model.phases, model.counts)

    # 1. Structural requirements
    assert svg.startswith("<svg") and svg.strip().endswith("</svg>")
    assert 'role="img"' in svg
    assert 'aria-labelledby="flow-title flow-desc"' in svg
    assert '<title id="flow-title">' in svg
    assert '<desc id="flow-desc">' in svg

    # 2. 2px stroke, round caps/joins
    assert 'stroke-width="2"' in svg
    assert 'stroke-linecap="round"' in svg
    assert 'stroke-linejoin="round"' in svg

    # 3. No external fonts or URLs
    assert "http://" not in svg
    assert "https://" not in svg
    assert "fonts.googleapis.com" not in svg

    # 4. Correct stage labels rendered
    for p in model.phases:
        assert html.escape(p.title) in svg


# ---------------------------------------------------------------------------
# Test 7: Safe Evidence Frame Extraction
# ---------------------------------------------------------------------------


def test_safe_evidence_frame_extraction(tmp_path):
    """Verify OpenCV frame reading, height-normalized landmark coordinates, and boundary safety."""
    video_file = make_dummy_video(tmp_path / "test_video.avi", width=160, height=120, frames=10)

    landmarks = [[0.5, 0.4, 0.0, 1.0] for _ in range(33)]
    landmarks[13] = [0.3, 0.6, 0.0, 1.0]  # Elbow
    vmask = [True] * 33
    vmask[0] = False  # Nose invalid

    frame = extract_evidence_frame(
        video_file,
        frame_idx=2,
        landmarks=landmarks,
        valid_mask=vmask,
        highlight_joints={11, 13, 15},
    )
    assert frame is not None
    assert frame.shape == (120, 160, 3)

    # Verify height-normalized scaling calculation:
    # h = 120, point[13] = [0.3, 0.6] -> px = round(0.3 * 120) = 36, py = round(0.6 * 120) = 72
    assert frame[72, 36].tolist() != [0, 0, 0]

    missing = extract_evidence_frame(tmp_path / "non_existent.mp4", 0)
    assert missing is None

    symlink_path = tmp_path / "link.avi"
    try:
        symlink_path.symlink_to(video_file)
        assert extract_evidence_frame(symlink_path, 0) is None
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Test 8: Self-Contained Offline HTML Report & Image Embedding
# ---------------------------------------------------------------------------


def test_render_html_report_self_contained(tmp_path):
    """Verify HTML report is 100% offline, contains Base64 images, and embeds SVG."""
    record_id = "c" * 32
    history_root = tmp_path / "history"
    rec_dir = history_root / record_id
    rec_dir.mkdir(parents=True)
    video_path = rec_dir / "front.mp4"
    make_dummy_video(video_path, width=160, height=120, frames=5)

    rec = make_synthetic_record(videos={"front": "front.mp4", "side": "side.mp4"})
    rec["id"] = record_id

    html_text = render_html_report(rec, history_root=history_root, max_image_edge=160)

    # 1. Pure offline verification: zero external http/https requests
    assert "http://" not in html_text, "Found external http:// link in HTML report!"
    assert "https://" not in html_text, "Found external https:// link in HTML report!"
    assert "<script src" not in html_text, "Found external javascript tag in HTML report!"

    # 2. Base64 JPEG data URI embedded
    assert "data:image/jpeg;base64," in html_text

    # 3. Print style rules present
    assert "@media print" in html_text
    assert "A4 portrait" in html_text

    # 4. SVG icons and timeline present
    assert "<svg" in html_text
    assert "动作阶段时序流图" in html_text


# ---------------------------------------------------------------------------
# Test 9: HTML Escaping and Path Desensitization
# ---------------------------------------------------------------------------


def test_html_escaping_and_path_desensitization():
    """Verify strict HTML escaping against XSS and stripping of local machine paths."""
    malicious_name = '<script>alert("xss")</script>'
    malicious_reason = '"><img src=x onerror=alert(1)>'
    secret_path = "D:\\CodeProject\\vision\\internal\\secret.mp4"

    rec = make_synthetic_record(
        student_id="<img/onerror=1>",
        student_name=malicious_name,
        checks=[make_synthetic_check(code="stance_elbow", reason=malicious_reason)],
    )
    rec["result"]["diagnostics"]["front"]["reason"] = f"文件位于 {secret_path}"

    html_report = render_html_report(rec)

    # 1. No raw unescaped script tag
    assert "<script>" not in html_report
    assert "&lt;script&gt;" in html_report
    assert "&lt;img" in html_report

    # 2. Absolute machine path desensitized / not in rendered document
    assert "D:\\CodeProject\\vision\\internal" not in html_report
    assert "D:/CodeProject/vision/internal" not in html_report
    assert "[已脱敏路径]" in html_report


# ---------------------------------------------------------------------------
# Test 10: FeedbackHistory Export Integration
# ---------------------------------------------------------------------------


def test_feedback_history_export_html(tmp_path):
    """HTML 报告原子导出；不再接受 TXT，保留历史目录保护。"""
    history_root = tmp_path / "history"
    store = FeedbackHistory(history_root, renderers=practice_report_renderers())

    source_path = tmp_path / "source.mp4"
    make_dummy_video(source_path, width=80, height=80, frames=4)

    def dummy_analyzer(*args, **kwargs):
        res = make_synthetic_record()["result"]
        return res

    identity = {
        "studentId": "001",
        "studentName": "张同学",
        "action": "straight_combo",
        "stance": "left",
    }
    saved = store.add(identity, source_path, None, analyzer=dummy_analyzer)
    record_id = saved["id"]

    # 1. Export as .html
    out_html = tmp_path / "export_report.html"
    res_path = store.export(record_id, out_html)
    assert res_path == out_html
    assert out_html.is_file()
    html_content = out_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_content
    assert "散打学生练习分析图文报告" in html_content
    assert "张同学" in html_content

    # 即使手工填写扩展名，也不能再导出 TXT；失败不覆盖已有文件。
    for suffix in (".txt", ".pdf"):
        target = tmp_path / f"report{suffix}"
        target.write_text("原有内容", encoding="utf-8")
        with pytest.raises(ValueError, match="请选择 .html 图文报告文件"):
            store.export(record_id, target)
        assert target.read_text(encoding="utf-8") == "原有内容"

    # 4. Confinement: cannot export inside history root
    with pytest.raises(ValueError, match="受管历史目录之外"):
        store.export(record_id, history_root / "leak.html")


def test_legacy_pending_rule_with_needs_rerecord_false_does_not_prompt_rerecord():
    """旧历史记录 pending_rule 在 needsRerecord=False 时归入 unable，但不误导学生重录或归因遮挡。"""
    legacy_check = make_synthetic_check(
        code="hip_turn",
        segment="rear_low_kick",
        phase="motion",
        role="rear",
        status="pending_rule",
        reason="待核验",
    )
    legacy_record = make_synthetic_record(checks=[legacy_check], needs_rerecord=False)
    model = build_report_model(legacy_record)
    assert model.headline.needs_rerecord is False
    assert "未取得有效自动判定结论" in model.headline.subtitle
    assert "重新录制" not in model.headline.subtitle
    assert "未入画或遮挡" not in model.headline.subtitle

    rerecord_model = build_report_model(
        make_synthetic_record(
            checks=[make_synthetic_check(status="unable", reason="未检测到关键点")],
            needs_rerecord=True,
        )
    )
    assert rerecord_model.headline.needs_rerecord is True
    assert "重新录制" in rerecord_model.headline.subtitle


def test_format_report_handles_unknown_status_missing_labels_and_timeline_empty_phase():
    """纯文本报告在旧状态/缺省标签下不崩溃；时间轴 0 项阶段使用中性 '—' 而非绿色对勾。"""
    unknown_check = {
        "id": "rear_hook:motion:front:guard_low",
        "code": "guard_low",
        "name": "非手护位偏低（试用）",
        "status": "legacy_unknown_state",
        "review": "pending",
        "reason": "旧状态提示",
        "measurements": [],
    }
    text = format_report(
        {
            "action": "rear_hook",
            "stance": "left",
            "result": {"backend": "mediapipe", "checks": [unknown_check]},
        }
    )
    assert "（试用）" not in text
    assert "未完成判断的项目" in text
    assert "后手摆拳 / 动作过程 / 未指定部位：非手护位偏低" in text
    assert "依据：旧状态提示" in text

    svg = generate_phase_timeline_svg(
        [
            PhaseTimelineItem(
                segment="rear_hook",
                phase="prepare",
                title="后手摆拳 · 预摆",
                time_range_text="0.0s-0.4s",
                start_seconds=0.0,
                end_seconds=0.4,
                candidate_count=0,
                not_observed_count=0,
                unable_count=0,
            ),
            PhaseTimelineItem(
                segment="rear_hook",
                phase="motion",
                title="后手摆拳 · 过程",
                time_range_text="0.4s-1.0s",
                start_seconds=0.4,
                end_seconds=1.0,
                candidate_count=0,
                not_observed_count=1,
                unable_count=0,
            ),
        ],
        StatusCounts(
            total_checks=1,
            candidate_count=0,
            confirmed_count=0,
            unconfirmed_count=0,
            revoked_count=0,
            not_observed_count=1,
            unable_count=0,
        ),
    )
    assert "#F8FAFC" in svg
    assert ">—<" in svg
    assert ">✓<" in svg


def test_single_metric_overall_pass_keeps_total_and_verdict_label_clean():
    """P1-3 L4: 单指标多轮次总体通过保留总体实测值，并验证超标帧中位文案无冗余标点。"""
    val = {"name": "肘在肩下距离", "unit": "倍上身长", "median": 0.40, "min": 0.08, "max": 0.40}
    val.update({"targetText": "≥ 0.18 倍上身长", "representativeValue": 0.40, "verdictValue": 0.40})
    val.update({"verdictLabel": "实测中位", "exceeded": False})
    ok_item = {"name": "肘在肩下距离", "unit": "倍上身长", "value": 0.40, "exceeded": False}
    bad_item = {"name": "肘在肩下距离", "unit": "倍上身长", "value": 0.08, "exceeded": True}
    reps = [
        {"repetition": i, "passed": i != 2, "values": [bad_item if i == 2 else ok_item]}
        for i in (1, 2, 3)
    ]
    meas = {"view": "front", "verdictMode": "settled_tail", "triggerRatio": 0.30, "validFrames": 30}
    meas.update({"totalFrames": 30, "violationRatio": 0.20, "values": [val], "instances": reps})
    view = build_check_measurement_view(
        {
            "id": "rear_straight:motion:front:guard_elbow",
            "status": "not_observed",
            "measurements": [meas],
        }
    )
    assert view.essential_lines == (
        "肘在肩下距离：0.40 倍上身长（截图帧 0.40 倍上身长；要求 ≥ 0.18 倍上身长）",
    )
    assert "第 1 次：0.40 倍上身长（达标）" in view.detail_lines
    assert "第 2 次：0.08 倍上身长（未达标）" in view.detail_lines
    assert "第 3 次：0.40 倍上身长（达标）" in view.detail_lines

    viol_val = {**val, "min": 0.06, "max": 0.45, "representativeValue": 0.08, "verdictValue": 0.08}
    viol_val.update({"verdictLabel": "超标帧中位", "exceeded": True})
    viol_m = {
        "view": "front",
        "verdictMode": "frame_ratio",
        "triggerRatio": 0.30,
        "validFrames": 10,
    }
    viol_m.update({"totalFrames": 10, "violationRatio": 0.40, "values": [viol_val]})
    assert build_check_measurement_view({"measurements": [viol_m]}).essential_lines == (
        "肘在肩下距离：超标帧中位 0.08 倍上身长（截图帧 0.08 倍上身长；要求 ≥ 0.18 倍上身长）",
    )


def test_peak_reach_verdict_mode_and_single_normalized_check_ssot():
    """P1-6 L4 + P1-7: peak_reach 口径文案独立渲染；单条 NormalizedCheck 在模型/文本/HTML 间复用 SSOT。"""
    peak_m = {"view": "side", "verdictMode": "peak_reach", "validFrames": 8, "totalFrames": 8}
    peak_view = build_check_measurement_view({"measurements": [peak_m]})
    assert any("单次动作内至少有一帧达到红线即通过" in line for line in peak_view.detail_lines)
    assert all("按有效帧超标占比判定" not in line for line in peak_view.detail_lines)

    base = build_report_model(make_synthetic_record(checks=[]))
    nc = NormalizedCheck(
        id="stance:start:front:stance_elbow",
        code="stance_elbow",
        name="前手肘角",
        body_part="前侧臂肘（左）",
        segment="stance",
        segment_label="实战式",
        phase="start",
        phase_label="开始实战式",
        standard="前手自然架起微屈；判定：前手肘角保持在 80°～135°",
        source="",
        status="candidate",
        status_display="发现疑似问题",
        review="confirmed",
        review_display="教师已确认",
        reason="前手肘角实测中位 75.0°",
        measurements=[],
        fusion=None,
        audit_logs=[],
        members=(),
        essential_lines=("前手肘角：75.0°（要求 80°～135°）",),
        detail_lines=("观察机位：正面",),
        audit_lines=("2026-10-01 复核为「已确认」；原因：确认",),
    )
    mview = build_check_measurement_view(nc)
    assert (mview.essential_lines, mview.detail_lines, mview.audit_lines) == (
        nc.essential_lines,
        nc.detail_lines,
        nc.audit_lines,
    )
    detail_txt = format_check_detail_text(nc)
    assert "前手肘角：75.0°（要求 80°～135°）" in detail_txt and "观察机位：正面" in detail_txt
    model = replace(
        base, counts=StatusCounts(1, 1, 1, 0, 0, 0, 0), candidate_checks=[nc], all_checks=[nc]
    )
    assert "\n".join(f"  {line}" for line in detail_txt.splitlines()) in render_report_text(model)
    html_out = render_model_html(model)
    assert all(
        line in html_out for line in (*nc.essential_lines, *nc.detail_lines, *nc.audit_lines)
    )


def test_custom_threshold_notice_in_practice_model_and_text_equivalence_classes():
    """练习报告仅在存在有效自定义判定阈值偏离时显示换算后的中文摘要，默认/旧记录/坏载荷静默兼容。"""
    from dataclasses import asdict
    from core.evaluation import FeedbackConfig, evaluate_series, threshold_spec
    from core.evaluation.rules.sanda_v5 import default_front_weights
    from core.reporting import custom_threshold_summary, render_report_text
    from tests.test_action_feedback import pose_series

    # 1. 默认 / 无 config / 仅改非阈值字段 / 坏类型：均不展示自定义参数提示
    base_rec = make_synthetic_record()
    assert build_report_model(base_rec).header.custom_threshold_note == ""
    assert build_report_model(base_rec).header.custom_threshold_items == ()
    assert "自定义规则参数" not in format_report(base_rec)

    non_threshold_rec = make_synthetic_record()
    non_threshold_rec["result"]["config"] = asdict(
        FeedbackConfig(sample_fps=15.0, pose_variant="lite", min_valid=2)
    )
    assert build_report_model(non_threshold_rec).header.custom_threshold_note == ""
    assert "自定义规则参数" not in format_report(non_threshold_rec)

    # 2. Issue #81 之前落盘的完整旧默认快照（缺 4 个新键且仅含旧未使用类默认值）不误报
    legacy_full = asdict(FeedbackConfig())
    for new_key in (
        "hook_shoulder_height",
        "stance_elbow_max",
        "stance_rear_guard_max",
        "stance_torso_frontal_ratio",
    ):
        legacy_full.pop(new_key)
    legacy_full.update(
        {
            "stance_elbow_min": 90.0,
            "stance_knee_max": 170.0,
            "elbow_raise": 0.10,
            "punch_level_deviation": 5.0,
            "shoulder_height": 0.20,
            "front_weights": default_front_weights(),
        }
    )
    assert custom_threshold_summary(legacy_full) == ("", ())

    # 外部坏载荷降级不崩溃
    for bad_cfg in (
        "broken",
        {"stance_elbow_min": True, "elbow_raise": float("nan"), "stance_torso_frontal_ratio": -1.0},
    ):
        bad_rec = make_synthetic_record()
        bad_rec["result"]["config"] = bad_cfg
        assert build_report_model(bad_rec).header.custom_threshold_note == ""
        assert "自定义规则参数" not in format_report(bad_rec)

    # 3. 自定义 1 项角度 + 1 项反直觉侧身角 + 1 项反直觉百分比：模型、format_report 与 render_report_text 一致
    custom_cfg = FeedbackConfig(
        stance_elbow_min=85.0,
        elbow_raise=-0.12,
        stance_torso_frontal_ratio=threshold_spec("stance_torso_frontal_ratio").from_display(25.0),
    )
    custom_rec = make_synthetic_record()
    custom_rec["result"]["config"] = asdict(custom_cfg)
    model = build_report_model(custom_rec)
    assert model.header.custom_threshold_note == "本次使用自定义规则参数（已调整 3 项）"
    assert model.header.custom_threshold_items == (
        "前手肘角下限：85°（默认 80°）",
        "最小侧身角：25°（默认 30°）",
        "护手肘低于肩距离：12%（默认 18%）",
    )
    for text_out in (format_report(custom_rec), render_report_text(model)):
        assert "本次使用自定义规则参数（已调整 3 项）" in text_out
        assert "前手肘角下限：85°（默认 80°）" in text_out
        assert "最小侧身角：25°（默认 30°）" in text_out
        assert "护手肘低于肩距离：12%（默认 18%）" in text_out

    # 4. 正值抬肘（高过肩部）与真实 evaluate_series 端到端链路
    assert custom_threshold_summary({"elbow_raise": 0.10}) == (
        "本次使用自定义规则参数（已调整 1 项）",
        ("护手肘低于肩距离：-10%（高过肩部）（默认 18%）",),
    )
    eval_res = evaluate_series(
        "stance",
        "left",
        {"front": pose_series(), "side": pose_series()},
        FeedbackConfig(stance_elbow_min=85.0),
    )
    e2e_rec = make_synthetic_record(action="stance")
    e2e_rec["result"] = eval_res
    assert build_report_model(e2e_rec).header.custom_threshold_items == (
        "前手肘角下限：85°（默认 80°）",
    )
    assert "前手肘角下限：85°（默认 80°）" in format_report(e2e_rec)
