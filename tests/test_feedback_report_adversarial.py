# -*- coding: utf-8 -*-
"""Adversarial stress-test harness and security challenge for HTML report export in core/feedback_report.py.

Empirical verification of:
1. XSS immunity and attribute breakout resistance across all user and dynamic fields.
2. Windows and Unix absolute path desensitization across all fields and path types.
3. Offline 100% self-contained compliance (zero https?:// external requests).
4. Large evidence simulation (Base64 embedding cap, memory and size limits).
5. Corrupt file and malformed record resilience (graceful degradation without tracebacks).
"""

from __future__ import annotations

import base64
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image
import pytest

from core.reporting import (
    build_report_model,
)
from core.reporting.html import render_html_report, desensitize_paths, generate_phase_timeline_svg
from tests.test_feedback_html_export import make_html_test_record


ADVERSARIAL_XSS_PAYLOADS = [
    "<script>alert(1)</script>",
    "<img src=x onerror=alert(1)>",
    '"><svg onload=alert(1)>',
    "javascript:void(0)",
    "javascript:alert(1)",
    '"><script>alert(document.domain)</script>',
    "</title><script>alert(1)</script>",
    "</style><script>alert(1)</script>",
    '"><input onfocus=alert(1) autofocus>',
    '<iframe src="javascript:alert(1)">',
    "<body onload=alert(1)>",
    "--> <script>alert(1)</script>",
    '"><svg onload=alert(1)>',
    '"><div style="background-image: url(javascript:alert(1))">',
    "&lt;script&gt;alert(1)&lt;/script&gt;",
    "' onmouseover='alert(1)'",
    '" onfocus="alert(1)"',
    '<a href="javascript:alert(1)">click me</a>',
    '<svg><script xlink:href="data:text/javascript,alert(1)"/>',
    '"><details open ontoggle=alert(1)>',
]


RAW_WINDOWS_SECRET_PATH = r"D:\CodeProject\vision\outputs\practice_feedback\secret\video.mp4"
RAW_WINDOWS_SPACED_PATH = r"C:\Program Files\vision\outputs\practice_feedback\secret\video.mp4"
RAW_WINDOWS_USER_PATH = r"C:\Users\John Doe\AppData\Local\secret\video.mp4"
RAW_UNC_PATH = r"\\server\share\secret\video.mp4"
RAW_UNIX_PATH = "/home/ubuntu/secret/video.mp4"


class XSSAuditParser(HTMLParser):
    """Parses rendered HTML to detect any unescaped tags or active JavaScript event handlers."""

    def __init__(self):
        super().__init__()
        self.dangerous_tags: list[str] = []
        self.dangerous_attributes: list[tuple[str, str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        tag_lower = tag.lower()
        if tag_lower in {"script", "iframe", "object", "embed", "applet"}:
            self.dangerous_tags.append(tag)
        for attr, val in attrs:
            attr_lower = attr.lower()
            val_str = str(val or "").lower()
            if attr_lower.startswith("on"):
                self.dangerous_attributes.append((tag, attr, val or ""))
            elif val_str.startswith("javascript:") or "javascript:" in val_str:
                self.dangerous_attributes.append((tag, attr, val or ""))


def assert_no_xss_in_html(html_content: str):
    """Strictly assert that no dangerous tags or executable event handlers exist in HTML DOM."""
    parser = XSSAuditParser()
    parser.feed(html_content)
    assert len(parser.dangerous_tags) == 0, (
        f"XSS Failure: Found dangerous unescaped tags: {parser.dangerous_tags}"
    )
    assert len(parser.dangerous_attributes) == 0, (
        f"XSS Failure: Found dangerous executable attributes: {parser.dangerous_attributes}"
    )


# ===========================================================================
# 1. Adversarial XSS & Attribute Breakout Vectors
# ===========================================================================


class TestAdversarialXSS:
    """Stress-test all entry points for potential unescaped HTML/script execution."""

    @pytest.mark.parametrize("payload", ADVERSARIAL_XSS_PAYLOADS)
    def test_student_name_xss(self, payload: str):
        record = make_html_test_record(student_name=payload)
        out = render_html_report(record)
        assert_no_xss_in_html(out)

    @pytest.mark.parametrize("payload", ADVERSARIAL_XSS_PAYLOADS)
    def test_student_id_xss(self, payload: str):
        record = make_html_test_record(student_id=payload)
        out = render_html_report(record)
        assert_no_xss_in_html(out)

    @pytest.mark.parametrize("payload", ADVERSARIAL_XSS_PAYLOADS)
    def test_check_standard_xss(self, payload: str):
        record = make_html_test_record()
        record["result"]["checks"][0]["standard"] = payload
        out = render_html_report(record)
        assert_no_xss_in_html(out)

    @pytest.mark.parametrize("payload", ADVERSARIAL_XSS_PAYLOADS)
    def test_check_reason_xss(self, payload: str):
        record = make_html_test_record()
        record["result"]["checks"][0]["reason"] = payload
        out = render_html_report(record)
        assert_no_xss_in_html(out)

    @pytest.mark.parametrize("payload", ADVERSARIAL_XSS_PAYLOADS)
    def test_check_name_and_body_part_xss(self, payload: str):
        record = make_html_test_record()
        record["result"]["checks"][0]["name"] = payload
        record["result"]["checks"][0]["bodyPart"] = payload
        out = render_html_report(record)
        assert_no_xss_in_html(out)

    @pytest.mark.parametrize("payload", ADVERSARIAL_XSS_PAYLOADS)
    def test_action_and_stance_xss(self, payload: str):
        record = make_html_test_record(action=payload, stance=payload)
        out = render_html_report(record)
        assert_no_xss_in_html(out)

    @pytest.mark.parametrize("payload", ADVERSARIAL_XSS_PAYLOADS)
    def test_review_history_xss(self, payload: str):
        record = make_html_test_record()
        record["result"]["reviewHistory"] = [
            {
                "checkId": "front_straight:start:front:stance_elbow",
                "teacher": payload,
                "after": "confirmed",
                "at": "2026-09-26T14:00:00Z",
                "reason": payload,
            }
        ]
        out = render_html_report(record)
        assert_no_xss_in_html(out)


# ===========================================================================
# 2. Path Desensitization & Privacy Leak Vectors
# ===========================================================================


class TestPathDesensitization:
    """Challenge path desensitization across all fields and path types."""

    def test_desensitize_paths_unit_regex(self):
        """Test the pure desensitize_paths regex directly."""
        assert desensitize_paths(RAW_WINDOWS_SECRET_PATH) == "[已脱敏路径]"
        assert desensitize_paths(RAW_UNIX_PATH) == "[已脱敏路径]"

    def test_path_in_check_reason_desensitized(self):
        record = make_html_test_record()
        record["result"]["checks"][0]["reason"] = f"视频参考自 {RAW_WINDOWS_SECRET_PATH}"
        out = render_html_report(record)
        assert RAW_WINDOWS_SECRET_PATH not in out
        assert "[已脱敏路径]" in out

    def test_path_in_check_standard_desensitized(self):
        record = make_html_test_record()
        record["result"]["checks"][0]["standard"] = f"标准参见 {RAW_WINDOWS_SECRET_PATH}"
        out = render_html_report(record)
        assert RAW_WINDOWS_SECRET_PATH not in out
        assert "[已脱敏路径]" in out

    def test_path_with_spaces_leakage_discovery(self):
        """Verify desensitize_paths properly desensitizes paths with spaces."""
        res_spaced = desensitize_paths(RAW_WINDOWS_SPACED_PATH)
        res_user = desensitize_paths(RAW_WINDOWS_USER_PATH)
        assert res_spaced == "[已脱敏路径]"
        assert res_user == "[已脱敏路径]"

    def test_unc_path_leakage_discovery(self):
        """Verify desensitize_paths properly desensitizes UNC network paths."""
        res_unc = desensitize_paths(RAW_UNC_PATH)
        assert res_unc == "[已脱敏路径]"

    def test_path_in_student_name_leaks(self):
        """Verify student_name is passed through desensitize_paths."""
        record = make_html_test_record(student_name=RAW_WINDOWS_SECRET_PATH)
        out = render_html_report(record)
        assert RAW_WINDOWS_SECRET_PATH not in out
        assert "[已脱敏路径]" in out

    def test_path_in_student_id_leaks(self):
        """Verify student_id is passed through desensitize_paths."""
        record = make_html_test_record(student_id=RAW_WINDOWS_SECRET_PATH)
        out = render_html_report(record)
        assert RAW_WINDOWS_SECRET_PATH not in out
        assert "[已脱敏路径]" in out

    def test_path_in_check_name_leaks(self):
        """Verify check.name is passed through desensitize_paths."""
        record = make_html_test_record()
        record["result"]["checks"][0]["name"] = f"异常文件 {RAW_WINDOWS_SECRET_PATH}"
        out = render_html_report(record)
        assert RAW_WINDOWS_SECRET_PATH not in out
        assert "[已脱敏路径]" in out

    def test_path_in_review_teacher_leaks(self):
        """Verify reviewHistory teacher is passed through desensitize_paths."""
        record = make_html_test_record()
        record["result"]["reviewHistory"] = [
            {
                "checkId": "front_straight:start:front:stance_elbow",
                "teacher": RAW_WINDOWS_SECRET_PATH,
                "after": "confirmed",
                "at": "2026-09-26T14:00:00Z",
                "reason": "通过",
            }
        ]
        out = render_html_report(record)
        assert RAW_WINDOWS_SECRET_PATH not in out
        assert "[已脱敏路径]" in out

    def test_measurement_subpages_and_revoked_audit_xss_and_paths_sanitized(self):
        """必要/详细子页字段、unable 标准及 revoked 复核记录均须防 XSS 与本地路径泄漏。"""
        record = make_html_test_record()
        c0 = record["result"]["checks"][0]
        c0["measurements"] = [
            {
                "view": "front",
                "verdictMode": "per_instance",
                "validFrames": 10,
                "totalFrames": 12,
                "violationRatio": 0.5,
                "values": [
                    {
                        "name": f"<script>alert(1)</script> {RAW_WINDOWS_SECRET_PATH}",
                        "unit": "度",
                        "median": 75.0,
                        "min": 70.0,
                        "max": 80.0,
                        "targetText": f"≥ 80° <img src=x onerror=alert(1)> {RAW_UNIX_PATH}",
                        "representativeValue": 74.0,
                        "verdictValue": 75.0,
                        "verdictLabel": "最低",
                        "exceeded": True,
                    }
                ],
                "instances": [
                    {
                        "repetition": 1,
                        "passed": False,
                        "startTime": 0.2,
                        "endTime": 0.5,
                        "reason": f"<svg onload=alert(1)> {RAW_UNC_PATH}",
                    }
                ],
            }
        ]
        record["result"]["checks"][2]["standard"] = f"<b>标准</b> {RAW_WINDOWS_USER_PATH}"
        rev_chk = {**c0, "id": "front_straight:start:side:rev_probe", "review": "revoked"}
        record["result"]["checks"].append(rev_chk)
        record["result"]["reviewHistory"] = [
            {
                "checkId": "front_straight:start:side:rev_probe",
                "teacher": f"<script>t</script> {RAW_WINDOWS_SECRET_PATH}",
                "after": "revoked",
                "at": "",
                "reason": f'"><svg onload=alert(1)> {RAW_UNIX_PATH}',
            }
        ]
        out = render_html_report(record)
        assert_no_xss_in_html(out)
        for p in (RAW_WINDOWS_SECRET_PATH, RAW_WINDOWS_USER_PATH, RAW_UNC_PATH, RAW_UNIX_PATH):
            assert p not in out
        assert "[已脱敏路径]" in out


# ===========================================================================
# 3. Offline Zero-Network Compliance
# ===========================================================================


class TestOfflineZeroNetwork:
    """Verify zero external network calls or URL references across rendered HTML."""

    def test_rendered_html_has_strictly_zero_http_links(self):
        record = make_html_test_record()
        out = render_html_report(record)
        hits = re.findall(r"https?://", out, re.IGNORECASE)
        assert len(hits) == 0, f"Found unexpected external URLs: {hits}"

    def test_no_external_resources_in_svg(self):
        record = make_html_test_record()
        model = build_report_model(record)
        svg = generate_phase_timeline_svg(model.phases, model.counts)
        hits = re.findall(r"https?://", svg, re.IGNORECASE)
        assert len(hits) == 0, f"Found external URLs in SVG: {hits}"
        assert "xmlns" not in svg  # verify no external schema urls


# ===========================================================================
# 4. Large Evidence Simulation & Memory Robustness
# ===========================================================================


def _build_dual_large_record(tmp_path: Path, issue_count: int) -> tuple[Path, dict]:
    history_root = tmp_path / "history"
    rec_id = "e" * 32
    rec_dir = history_root / rec_id
    rec_dir.mkdir(parents=True)

    # Create real 1920x1080 front and side videos with distinct frames per issue
    for name, color_offset in (("front.mp4", 0), ("side.mp4", 80)):
        writer = cv2.VideoWriter(
            str(rec_dir / name), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 1080)
        )
        for i in range(issue_count):
            frame = np.full((1080, 1920, 3), (i * 7 + color_offset) % 255, dtype=np.uint8)
            writer.write(frame)
        writer.release()

    record = make_html_test_record()
    record["id"] = rec_id
    record["videos"] = {"front": "front.mp4", "side": "side.mp4"}

    evidence_list = []
    checks_list = []
    for i in range(issue_count):
        front_id = f"front:{i}"
        side_id = f"side:{i}"
        for view, ev_id in (("front", front_id), ("side", side_id)):
            evidence_list.append(
                {
                    "id": ev_id,
                    "view": view,
                    "frame": i,
                    "timeSeconds": i * 0.1,
                    "landmarks": [[0.5, 0.5, 0.0, 1.0]] * 33,
                    "validMask": [True] * 33,
                }
            )
        checks_list.append(
            {
                "id": f"check_large_{i}",
                "code": "stance_elbow",
                "name": f"大负荷测试项_{i}",
                "bodyPart": "手臂",
                "segment": "front_straight",
                "segmentLabel": "前手直拳",
                "phase": "motion",
                "phaseLabel": "动作过程",
                "standard": "测试标准",
                "status": "candidate",
                "review": "pending",
                "reason": f"疑似异常_{i}",
                "evidence": [front_id, side_id],
            }
        )

    record["result"]["evidence"] = evidence_list
    record["result"]["checks"] = checks_list
    return history_root, record


class TestLargeEvidenceSimulation:
    """Verify full dual-view embedding (front + side per issue), optional cap, and thumbnail downsampling."""

    def test_max_images_capping_and_thumbnail_downsampling(self, tmp_path: Path):
        issue_count = 30
        history_root, record = _build_dual_large_record(tmp_path, issue_count)

        # 默认不限张数：有多少问题就给多少组正侧双视角截图（30 项 × 正侧 = 60 张）
        out = render_html_report(record, history_root=history_root)

        b64_matches = re.findall(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)", out)
        assert len(b64_matches) == issue_count * 2, (
            f"Expected {issue_count * 2} embedded front+side images, got {len(b64_matches)}"
        )
        assert out.count("正面历史画面") == issue_count * 2  # alt + caption 各出现一次
        assert out.count("侧面历史画面") == issue_count * 2
        assert "图片数量已达上限" not in out
        assert "已省略次要截图" not in out

        # 校验真实解码后的缩略图长边不超过默认 max_image_edge=480（从 1920x1080 真实降采样）
        for encoded in (b64_matches[0], b64_matches[-1]):
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as img:
                assert max(img.size) <= 480
                assert img.size == (480, 270)

        # 显式传入 max_images=8 时仍按预算截断并展示准确省略说明；max_images=0 嵌入 0 张
        capped = render_html_report(record, history_root=history_root, max_images=8)
        capped_matches = re.findall(r"data:image/jpeg;base64,[A-Za-z0-9+/=]+", capped)
        assert len(capped_matches) == 8
        assert "图片数量已达上限，本阶段此机位图片已省略" in capped

        zero_capped = render_html_report(record, history_root=history_root, max_images=0)
        assert re.findall(r"data:image/jpeg;base64,[A-Za-z0-9+/=]+", zero_capped) == []
        assert "图片数量已达上限，本阶段此机位图片已省略" in zero_capped

    def test_shared_frame_decodes_once_per_video_in_single_ascending_pass(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """同一 (view, frame_idx) 叠加不同高亮关节不重复解码，每路视频仅单次打开并按升序取帧。"""
        from core.media import video_source as vs_mod
        from core.reporting import evidence as ev_mod

        history_root = tmp_path / "history_batch"
        rec_id = "e" * 32
        rec_dir = history_root / rec_id
        rec_dir.mkdir(parents=True)
        for view in ("front", "side"):
            vpath = rec_dir / f"{view}.mp4"
            writer = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
            for idx in range(25):
                frame = np.full((120, 160, 3), (idx * 8, 60, 120), dtype=np.uint8)
                writer.write(frame)
            writer.release()

        record = make_html_test_record()
        record["id"] = rec_id
        record["videos"] = {"front": "front.mp4", "side": "side.mp4"}
        lms = [[0.2 + 0.01 * j, 0.3 + 0.01 * j, 0.0, 1.0] for j in range(33)]
        record["result"]["evidence"] = [
            {
                "id": f"{view}:{f}",
                "view": view,
                "frame": f,
                "timeSeconds": f / 30.0,
                "landmarks": lms,
                "validMask": [True] * 33,
            }
            for view in ("front", "side")
            for f in (2, 5, 15)
        ]
        # 故意乱序且同一帧叠加不同 highlightJoints，验证单趟升序解帧 + .copy() 隔离
        specs = [
            ("c1", "front", 15, [11, 13, 15], "side", 15, []),
            ("c2", "front", 5, [11, 13, 15], "side", 5, []),
            ("c3", "front", 15, [23, 25, 27], "side", 15, [12, 14]),
            ("c4", "front", 2, [11, 12], "side", 2, []),
            ("c5", "front", 5, [23, 25, 27], "side", 5, [24, 26]),
        ]
        record["result"]["checks"] = [
            {
                "id": cid,
                "code": f"code_{cid}",
                "name": f"检查_{cid}",
                "bodyPart": "上肢",
                "segment": "front_straight",
                "segmentLabel": "前手直拳",
                "phase": "motion",
                "phaseLabel": "动作过程",
                "standard": "标准",
                "status": "candidate",
                "review": "pending",
                "reason": "原因",
                "evidence": [f"{v1}:{f1}", f"{v2}:{f2}"],
                "evidenceDetails": [
                    {
                        "ref": f"{v1}:{f1}",
                        "checkId": cid,
                        "phaseLabel": "动作过程",
                        "view": v1,
                        "highlightJoints": j1,
                        "purpose": "violation",
                        "weight": 1.0,
                    },
                    {
                        "ref": f"{v2}:{f2}",
                        "checkId": cid,
                        "phaseLabel": "动作过程",
                        "view": v2,
                        "highlightJoints": j2,
                        "purpose": "observation",
                        "referenceFor": f"{v1}:{f1}",
                        "weight": 0.0,
                    },
                ],
            }
            for cid, v1, f1, j1, v2, f2, j2 in specs
        ]

        opened: list[str] = []
        yielded: dict[str, list[int]] = {}
        orig_open = vs_mod.open_video
        orig_iter = ev_mod.iter_frames_at

        def spy_open(path, *args, **kwargs):
            opened.append(Path(path).name)
            return orig_open(path, *args, **kwargs)

        def spy_iter(path, indices):
            name = Path(path).name
            for idx, frame in orig_iter(path, indices):
                yielded.setdefault(name, []).append(idx)
                yield idx, frame

        monkeypatch.setattr(vs_mod, "open_video", spy_open)
        monkeypatch.setattr(
            ev_mod,
            "read_frame_at",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("批量报告不应退回单帧重开")),
        )
        monkeypatch.setattr(ev_mod, "iter_frames_at", spy_iter)

        html = render_html_report(record, history_root=history_root)
        uris = re.findall(r"data:image/jpeg;base64,[A-Za-z0-9+/=]+", html)
        assert len(uris) == 10
        assert sorted(opened) == ["front.mp4", "side.mp4"]
        assert yielded == {"front.mp4": [2, 5, 15], "side.mp4": [2, 5, 15]}
        # 同一帧叠加不同关节须产出不同 JPEG（原帧经 .copy() 隔离绘制）
        assert uris[0] != uris[4]


# ===========================================================================
# 5. Missing / Corrupt Video & Malformed Record Robustness
# ===========================================================================


class TestCorruptAndMissingFiles:
    """Verify graceful degradation when media or metadata are corrupt or missing."""

    def test_missing_video_file_graceful(self, tmp_path: Path):
        history_root = tmp_path / "empty_dir"
        history_root.mkdir(parents=True)
        record = make_html_test_record()
        record["id"] = "a" * 32
        record["videos"] = {"front": "nonexistent.mp4"}
        out = render_html_report(record, history_root=history_root)
        assert "原录像文件不可用" in out

    def test_zero_byte_video_file_graceful(self, tmp_path: Path):
        history_root = tmp_path / "history"
        rec_id = "b" * 32
        rec_dir = history_root / rec_id
        rec_dir.mkdir(parents=True)
        (rec_dir / "front.mp4").write_bytes(b"")

        record = make_html_test_record()
        record["id"] = rec_id
        record["videos"] = {"front": "front.mp4"}
        out = render_html_report(record, history_root=history_root)
        assert "截帧解码失败" in out or "原录像文件不可用" in out

    def test_corrupt_binary_video_file_graceful(self, tmp_path: Path):
        history_root = tmp_path / "history"
        rec_id = "c" * 32
        rec_dir = history_root / rec_id
        rec_dir.mkdir(parents=True)
        (rec_dir / "front.mp4").write_bytes(b"\x00\x01\x02\x03\xff\xfe\xfd" * 1000)

        record = make_html_test_record()
        record["id"] = rec_id
        record["videos"] = {"front": "front.mp4"}
        out = render_html_report(record, history_root=history_root)
        assert "截帧解码失败" in out or "原录像文件不可用" in out

    def test_directory_instead_of_video_graceful(self, tmp_path: Path):
        history_root = tmp_path / "history"
        rec_id = "d" * 32
        rec_dir = history_root / rec_id
        rec_dir.mkdir(parents=True)
        (rec_dir / "front.mp4").mkdir()

        record = make_html_test_record()
        record["id"] = rec_id
        record["videos"] = {"front": "front.mp4"}
        out = render_html_report(record, history_root=history_root)
        assert "原录像文件不可用" in out


class TestMalformedRecordRobustness:
    """Verify graceful handling without exceptions when encountering None or malformed types."""

    def test_null_student_id_graceful(self):
        record = make_html_test_record()
        record["studentId"] = None
        out = render_html_report(record)
        assert "未登记学号" in out

    def test_null_rule_version_graceful(self):
        record = make_html_test_record()
        record["result"]["ruleVersion"] = None
        out = render_html_report(record)
        assert out is not None

    def test_null_check_name_graceful(self):
        record = make_html_test_record()
        record["result"]["checks"][0]["name"] = None
        out = render_html_report(record)
        assert "未命名检查项" in out

    def test_null_check_body_part_graceful(self):
        record = make_html_test_record()
        record["result"]["checks"][0]["bodyPart"] = None
        out = render_html_report(record)
        assert "未指定部位" in out

    def test_null_review_history_fields_graceful(self):
        record = make_html_test_record()
        record["result"]["reviewHistory"] = [
            {
                "checkId": "front_straight:start:front:stance_elbow",
                "teacher": None,
                "after": "confirmed",
                "at": None,
                "reason": None,
            }
        ]
        out = render_html_report(record)
        assert out is not None

    def test_string_source_fps_graceful(self):
        record = make_html_test_record()
        record["result"]["capture"]["front"]["sourceFps"] = "invalid_fps"
        out = render_html_report(record)
        assert "0.0fps" in out

    @pytest.mark.parametrize(
        "bad_offset", ["invalid_offset", True, float("nan"), float("inf"), 10**400]
    )
    def test_string_side_offset_seconds_graceful(self, bad_offset):
        record = make_html_test_record()
        record["result"]["alignment"] = {
            "method": "dtw",
            "sideOffsetSeconds": bad_offset,
            "reliable": True,
        }
        out = render_html_report(record)
        # 异常或非有限偏移值须优雅省略，不崩溃、不回显脏值、也不伪造 0.000 偏移。
        assert "时间对应：对应方法未记录；可对应。" in out
        assert "侧面时间偏移" not in out
        assert "invalid_offset" not in out

        record["result"]["alignment"]["sideOffsetSeconds"] = 0.125
        valid_out = render_html_report(record)
        assert "侧面时间偏移0.125秒" in valid_out

    def test_malformed_revision_values_graceful(self):
        for bad_rev in (
            "not_an_int",
            json.loads('{"revision": Infinity}')["revision"],
            json.loads('{"revision": true}')["revision"],
            -1,
            0,
            1.5,
            "3.9",
            None,
        ):
            record = make_html_test_record()
            record["revision"] = bad_rev
            model = build_report_model(record)
            assert model.header.revision == 1
            out = render_html_report(record)
            assert "Rev 1" in out

        for good_rev, expected in ((2, 2), (3.0, 3), ("4", 4)):
            record = make_html_test_record()
            record["revision"] = good_rev
            assert build_report_model(record).header.revision == expected

    def test_extreme_iso_datetime_and_huge_float_graceful(self):
        from core.reporting.html.sanitize import safe_float
        from core.reporting.practice_types import format_local_datetime

        # 跨 [0001, 9999] 年界或 Windows 负纪元时间戳不得抛 OverflowError/OSError
        for raw in (
            "9999-12-31T23:59:59-05:00",
            "0001-01-01T00:00:00+14:00",
            "1900-01-01T00:00:00Z",
        ):
            formatted = format_local_datetime(raw)
            assert isinstance(formatted, str) and formatted
        record = make_html_test_record()
        record["createdAt"] = "9999-12-31T23:59:59-05:00"
        record["result"]["capture"]["front"]["sourceFps"] = 10**400
        out = render_html_report(record)
        assert "9999-12-31T23:59:59-05:00" in out
        assert "0.0fps" in out
        assert safe_float(10**400, 1.5) == 1.5
        assert safe_float(float("nan"), 1.5) == 1.5
        assert safe_float(True, 1.5) == 1.5

    def test_malformed_evidence_and_phase_ranges_overflow_graceful(self, tmp_path: Path):
        from core.media.video_source import iter_frames_at, open_video, read_frame_at
        from core.reporting.evidence import annotate_evidence_frame, is_valid_point
        from core.reporting.evidence_selection import EvidenceSelection, evidence_caption
        from core.reporting.practice_types import finite_float, parse_nonneg_int

        assert is_valid_point([10**400, 0.5]) is False
        assert is_valid_point([True, 0.5]) is False
        bool_pts = np.asarray(json.loads("[[true, false]]"))
        assert is_valid_point(bool_pts[0]) is False
        assert finite_float(np.bool_(True), allow_str=True) is None
        assert finite_float(b"0.5", allow_str=True) is None
        assert parse_nonneg_int(0) == 0
        assert parse_nonneg_int(3.0) == 3
        assert parse_nonneg_int("3") == 3
        for bad_int in (True, np.bool_(True), -1, 3.9, "3.9", float("inf"), b"3"):
            assert parse_nonneg_int(bad_int) is None
        blank = np.zeros((32, 32, 3), dtype=np.uint8)
        assert np.array_equal(annotate_evidence_frame(blank, landmarks=bool_pts), blank)
        assert is_valid_point([0.25, 0.75]) is True

        sel = EvidenceSelection("front:0", "c1", "动作", "front", (), "violation", 1.0, True)
        for bad_ts in (10**400, "bad", None, True, float("nan")):
            caption = evidence_caption(sel, {"timeSeconds": bad_ts, "frame": 0})
            assert "0.000s" in caption

        rec_id = "f" * 32
        rec_dir = tmp_path / rec_id
        rec_dir.mkdir()
        vpath = rec_dir / "front.mp4"
        writer = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
        for i in range(8):
            writer.write(np.full((48, 64, 3), i * 20, dtype=np.uint8))
        writer.release()

        # VideoSource.iter_at 仅接受非负非布尔整型（乱序去重升序产出），严禁将负数/布尔/小数伪造为第 0 帧
        with open_video(vpath) as src:
            assert [idx for idx, _frame in src.iter_at([5, 2, 5])] == [2, 5]
            with pytest.raises(ValueError):
                src.iter_at([5, 2, -3, 5])
            with pytest.raises(TypeError):
                src.iter_at([True, 2])
            with pytest.raises(TypeError):
                src.iter_at([2.9])
        with pytest.raises(ValueError):
            iter_frames_at(vpath, [-5])
        assert read_frame_at(vpath, -5) is None
        with pytest.raises(TypeError):
            read_frame_at(vpath, True)

        for bad_frame in (float("inf"), -5, 3.9, "3.9", True):
            record = make_html_test_record()
            record["id"] = rec_id
            record["videos"] = {"front": "front.mp4"}
            record["result"]["phaseWindows"] = {
                "front": [
                    {
                        "segment": "stance",
                        "phase": "start",
                        "ranges": [[10**400, 1.0], ["bad", 1.0], [float("nan"), 1.0]],
                    }
                ]
            }
            record["result"]["evidence"] = [
                {
                    "id": "front:bad",
                    "view": "front",
                    "frame": bad_frame,
                    "timeSeconds": 10**400,
                    "landmarks": [[10**400, 0.5]],
                    "validMask": [True],
                }
            ]
            record["result"]["checks"][0]["evidence"] = ["front:bad"]
            record["result"]["checks"][0]["evidenceDetails"] = [
                {
                    "ref": "front:bad",
                    "checkId": record["result"]["checks"][0]["id"],
                    "phaseLabel": "开始实战式",
                    "view": "front",
                    "highlightJoints": [],
                    "purpose": "violation",
                    "weight": 10**400,
                }
            ]
            html = render_html_report(record, history_root=tmp_path)
            assert "<!DOCTYPE html>" in html
            assert "data:image/jpeg;base64," not in html
            assert "截帧解码失败" in html
