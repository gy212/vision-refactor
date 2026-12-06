# -*- coding: utf-8 -*-
"""单文件离线 HTML 图文报告导出安全与自包含性自动化测试。

涵盖：
- Self-contained assertion: 严格零外部链接 (无 http://, https://, 无 CDN, 无外部网络字体, 无外部脚本)
- XSS 防御: 学员姓名、学号、动作标准、复核理由中包含恶意脚本或标签时严格经由 html.escape 转义
- 隐私防泄漏: 消除所有包含本地盘符与开发机绝对路径 (如 D:\\..., C:\\Users\\...)
- Base64 证据嵌入: 图像以 Data URI (data:image/jpeg;base64,...) 格式内嵌，尺寸熔断
- 打印样式支持: 包含 @media print、A4 纸张排版与分页防跨页规则
- 导出文件原子性与路径越界防护
"""

from __future__ import annotations

from html.parser import HTMLParser
import re
from typing import Any
from urllib.parse import urlsplit

import cv2
import numpy as np
import pytest

feedback_report = pytest.importorskip("core.reporting.html")
render_html_report = feedback_report.render_html_report
from core.reporting import build_report_model  # noqa: E402


# ---------------------------------------------------------------------------
# 测试固件构造辅助
# ---------------------------------------------------------------------------


def make_html_test_record(
    *,
    student_id: str = "001",
    student_name: str = "张同学",
    action: str = "front_straight",
    stance: str = "left",
    notes: str = "",
    needs_rerecord: bool = False,
    source_paths: dict[str, str] | None = None,
) -> dict[str, Any]:
    """生成用于 HTML 渲染测试的字典记录。"""
    if source_paths is None:
        source_paths = {
            "front": r"D:\CodeProject\vision\outputs\records\front.mp4",
            "side": r"C:\Users\tester\Videos\side.mp4",
        }

    checks = [
        {
            "id": "front_straight:start:front:stance_elbow",
            "code": "stance_elbow",
            "name": "前手肘角过大",
            "bodyPart": "前侧臂肘（左）",
            "segment": "front_straight",
            "segmentLabel": "前手直拳",
            "phase": "start",
            "phaseLabel": "开始实战式",
            "standard": "前臂与上臂夹角约90度",
            "source": "散打规范 表1",
            "status": "candidate",
            "review": "pending",
            "reason": "左肘角180度超过标准",
            "role": "front",
            "measurements": [
                {
                    "view": "front",
                    "validFrames": 25,
                    "totalFrames": 30,
                    "violationRatio": 0.8,
                    "support": 0.8,
                }
            ],
            "fusion": {
                "method": "action_rule_quality_weighted_v1",
                "baseWeights": {"front": 0.5, "side": 0.5},
                "support": 0.8,
                "threshold": 0.5,
                "effectiveWeights": {"front": 0.5, "side": 0.5},
            },
            "evidence": ["front:10"],
        },
        {
            "id": "front_straight:motion:front:guard_low",
            "code": "guard_low",
            "name": "出拳过程护手下落",
            "bodyPart": "后手（右）",
            "segment": "front_straight",
            "segmentLabel": "前手直拳",
            "phase": "motion",
            "phaseLabel": "动作过程",
            "standard": "护手保持在下颚附近",
            "source": "散打规范 表1",
            "status": "not_observed",
            "review": "pending",
            "reason": "护手保持在下颚附近",
            "role": "rear",
            "measurements": [],
            "fusion": None,
            "evidence": [],
        },
        {
            "id": "front_straight:finish:front:shoulder_level",
            "code": "shoulder_level",
            "name": "出拳击打高度不足",
            "bodyPart": "前拳（左）",
            "segment": "front_straight",
            "segmentLabel": "前手直拳",
            "phase": "finish",
            "phaseLabel": "动作结束瞬间",
            "standard": "出拳击打点与肩同高",
            "source": "散打规范 表1",
            "status": "unable",
            "review": "pending",
            "reason": "缺少侧面视角，无法准确判定肩平",
            "role": "front",
            "measurements": [],
            "fusion": None,
            "evidence": [],
        },
        {
            "id": "front_straight:finish:front:punch_extension",
            "code": "punch_extension",
            "name": "出拳未充分伸直",
            "bodyPart": "前侧臂肘（左）",
            "segment": "front_straight",
            "segmentLabel": "前手直拳",
            "phase": "finish",
            "phaseLabel": "动作结束瞬间",
            "standard": "击中瞬间手臂充分伸展",
            "source": "散打规范 表1",
            "status": "not_observed",
            "review": "pending",
            "reason": "击打瞬间手臂充分伸展",
            "role": "front",
            "measurements": [],
            "fusion": None,
            "evidence": [],
        },
    ]

    return {
        "schemaVersion": 1,
        "id": "f" * 32,
        "studentId": student_id,
        "studentName": student_name,
        "action": action,
        "stance": stance,
        "createdAt": "2026-09-26T14:00:00+00:00",
        "expiresAt": "2026-10-10T14:00:00+00:00",
        "revision": 1,
        "status": "ready",
        "sourcePaths": source_paths,
        "videos": {"front": "front.mp4", "side": "side.mp4"},
        "result": {
            "schemaVersion": 1,
            "ruleVersion": "sanda-feedback-mediapipe-2026-09-20-v4",
            "action": action,
            "stance": stance,
            "backend": "mediapipe",
            "poseVariant": "full",
            "delegate": "cpu",
            "needsRerecord": needs_rerecord,
            "checks": checks,
            "evidence": [
                {
                    "id": "front:10",
                    "view": "front",
                    "frame": 10,
                    "timeSeconds": 0.33,
                    "landmarks": [[0.5, 0.5, 0.0, 1.0] for _ in range(33)],
                    "validMask": [True] * 33,
                }
            ],
            "reviewHistory": [],
            "diagnostics": {
                "front": {
                    "totalFrames": 30,
                    "bodyValidFrames": 28,
                    "phaseSource": "own_view",
                    "reason": "",
                },
                "side": {
                    "totalFrames": 30,
                    "bodyValidFrames": 27,
                    "phaseSource": "own_view",
                    "reason": "",
                },
            },
            "phaseWindows": {
                "front": [
                    {"segment": "front_straight", "phase": "start", "ranges": [[0, 5]]},
                    {
                        "segment": "front_straight",
                        "phase": "motion",
                        "ranges": [[6, 18]],
                    },
                    {
                        "segment": "front_straight",
                        "phase": "finish",
                        "ranges": [[19, 23]],
                    },
                    {"segment": "front_straight", "phase": "end", "ranges": [[24, 29]]},
                ]
            },
            "capture": {
                "front": {"width": 1280, "height": 720, "sourceFps": 30},
                "side": {"width": 1280, "height": 720, "sourceFps": 30},
            },
        },
    }


# ===========================================================================
# 1. 纯自包含与零外链断言测试
# ===========================================================================


def test_html_report_strictly_zero_external_links():
    """断言导出的单文件 HTML 报告严格为 100% 离线自包含，零外部网络资源。

    严禁：
    - CDN 样式或脚本链接 (如 cdnjs, unpkg, jsdelivr 等)
    - 外部 Web 字体 (如 Google Fonts, fonts.googleapis.com, fonts.gstatic.com)
    - 外部图片 URL (http:// 或 https:// 或 //)
    - 外部脚本 (<script src="http...">)
    """
    record = make_html_test_record()
    html_content = render_html_report(record)

    assert isinstance(html_content, str)
    assert "<!DOCTYPE html>" in html_content or "<html" in html_content

    # 清理合法的 XML namespace 声明字符串 (http://www.w3.org/2000/svg)
    scrubbed = html_content.replace("http://www.w3.org/2000/svg", "")
    scrubbed = scrubbed.replace("http://www.w3.org/1999/xlink", "")

    class _AttrUrlCollector(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.urls: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            for attr, val in attrs:
                if attr in {"src", "href"} and val:
                    self.urls.append(val)

    collector = _AttrUrlCollector()
    collector.feed(html_content)
    for url in collector.urls:
        parsed = urlsplit(url)
        assert parsed.scheme in {"", "data"}, f"发现非自包含外链 scheme: {url}"
        assert parsed.netloc == "", f"发现外部域名/协议相对外链: {url}"

    # 严格断言零 http:// 与 https:// 与 // 协议链接
    assert "http://" not in scrubbed, "HTML 报告中检测到外部 http:// 链接！"
    assert "https://" not in scrubbed, "HTML 报告中检测到外部 https:// 链接！"
    assert 'src="//' not in scrubbed, "HTML 报告中检测到外部 // 无协议外链！"
    assert 'href="//' not in scrubbed, "HTML 报告中检测到外部 // 无协议外链！"

    # 严禁任何外部 script 引用
    assert "<script src" not in scrubbed
    # 严禁外部样式表引用
    assert '<link rel="stylesheet"' not in scrubbed


# ===========================================================================
# 2. XSS 注入防护与安全转义测试
# ===========================================================================


@pytest.mark.parametrize(
    "field_name, malicious_payload",
    [
        ("student_name", "<script>alert('xss_name')</script>"),
        ("student_name", '"><img src=x onerror=alert("img_xss")>'),
        ("student_name", "<svg/onload=alert('svg_xss')>"),
        ("student_id", "stu_01<script>confirm(1)</script>"),
    ],
)
def test_html_report_xss_sanitization(field_name, malicious_payload):
    """验证所有用户输入字段在渲染到 HTML 报告时均经过严格转义，杜绝 XSS。"""
    kwargs = {field_name: malicious_payload}
    record = make_html_test_record(**kwargs)
    html_content = render_html_report(record)

    # 严禁以未转义的原始 HTML 标签形式存在
    assert "<script" not in html_content
    assert "<img" not in html_content
    assert "<svg/onload=" not in html_content

    # 必须以合法转义实体形式存在
    assert (
        ("&lt;script&gt;" in html_content)
        or ("&lt;img" in html_content)
        or ("&lt;svg" in html_content)
    )


def test_html_report_check_reasons_and_standards_escaped():
    """验证规则检查项名称、标准和描述中即使包含 HTML 标签也安全转义。"""
    record = make_html_test_record()
    # 注入特殊字符到检查项
    record["result"]["checks"][0]["standard"] = "<b>严格肩平</b> & 击打高度 < 180cm"
    record["result"]["checks"][0]["reason"] = "<a href='javascript:alert(1)'>点击查看</a>"
    html_content = render_html_report(record)

    assert "<a href='javascript:alert" not in html_content
    assert "&lt;b&gt;严格肩平&lt;/b&gt;" in html_content or "&lt;b&gt;" in html_content
    assert "&amp;" in html_content or "&lt; 180cm" in html_content


# ===========================================================================
# 3. 隐私保护与本地绝对路径脱敏测试
# ===========================================================================


def test_html_report_privacy_no_absolute_paths():
    """断言导出的 HTML 报告绝不泄露用户本地或开发机的绝对机器物理路径。

    例如：
    - D:\\CodeProject\\vision\\...
    - C:\\Users\\tester\\...
    """
    record = make_html_test_record(
        source_paths={
            "front": r"D:\CodeProject\vision\outputs\records\front.mp4",
            "side": r"C:\Users\secret_user\Desktop\side.mp4",
        }
    )
    html_content = render_html_report(record)

    # 敏感物理路径脱敏断言
    assert "D:\\CodeProject" not in html_content
    assert "D:/CodeProject" not in html_content
    assert "C:\\Users" not in html_content
    assert "C:/Users" not in html_content
    assert "secret_user" not in html_content


# ===========================================================================
# 4. 证据图像 Base64 Data URI 嵌入测试
# ===========================================================================


def test_html_report_images_as_base64_data_uri(tmp_path):
    """验证当存在证据视频时，提取的证据帧以 Base64 Data URI 嵌入，无文件路径泄露。"""
    # 创建真实受管历史目录结构
    history_root = tmp_path / "practice_feedback"
    rec_id = "f" * 32
    rec_dir = history_root / rec_id
    rec_dir.mkdir(parents=True)

    # 写入小型测试视频
    vid_file = rec_dir / "front.mp4"
    writer = cv2.VideoWriter(str(vid_file), cv2.VideoWriter_fourcc(*"MJPG"), 10, (120, 90))
    for i in range(15):
        writer.write(np.full((90, 120, 3), i * 15, dtype=np.uint8))
    writer.release()

    record = make_html_test_record()
    record["id"] = rec_id
    record["videos"] = {"front": "front.mp4"}

    html_content = render_html_report(record, history_root=history_root)

    # 验证 Base64 嵌入标记
    assert "data:image/jpeg;base64," in html_content or "data:image/png;base64," in html_content

    # 严禁出现本地 file:// 或本地裸路径图片 src
    assert 'src="file://' not in html_content
    assert 'src="C:/' not in html_content
    assert 'src="D:/' not in html_content


def test_html_report_missing_video_shows_graceful_fallback(tmp_path):
    """验证当历史视频已被清理或缺失时，降级展示文字占位，不产生破损图片标签。"""
    history_root = tmp_path / "empty_history"
    history_root.mkdir(parents=True)

    record = make_html_test_record()
    html_content = render_html_report(record, history_root=history_root)

    # 验证不崩溃，且展示降级提示
    assert html_content is not None
    assert (
        ("原录像文件不可用" in html_content)
        or ("原视频已不可用" in html_content)
        or ("未包含" in html_content)
        or ("无关键点" in html_content)
        or ("不可用" in html_content)
    )


# ===========================================================================
# 5. A4 打印样式与排版优化测试
# ===========================================================================


def test_html_report_a4_print_styles():
    """验证 HTML 包含完备的 @media print 打印样式规范。"""
    record = make_html_test_record()
    html_content = render_html_report(record)

    # 打印媒体查询
    assert "@media print" in html_content

    # A4 页面设置
    assert ("size: A4" in html_content) or ("size:a4" in html_content)

    # 分页防截断规则
    assert ("page-break-inside: avoid" in html_content) or ("break-inside: avoid" in html_content)

    # 不打印元素隐藏 (如操作按钮)
    assert (".no-print" in html_content) or ("display: none" in html_content)


# ===========================================================================
# 6. 数据展示与规约一致性测试
# ===========================================================================


def test_html_report_data_consistency():
    """验证导出的 HTML 报告中的统计数值与 build_report_model 规约数据完全一致。"""
    record = make_html_test_record()
    model = build_report_model(record)
    html_content = render_html_report(record)

    # 验证学号、动作名称出现在 HTML 报告中
    assert model.header.student_id in html_content
    assert model.header.action_label in html_content

    # 验证主标题出现在报告中
    assert model.headline.title in html_content
    assert "未自动检查" not in html_content
    assert "pill-pending" not in html_content
    assert f"暂无法判断的项目 ({model.counts.unable_count}项)" in html_content

    # 验证内嵌 SVG 时序流图存在
    assert "<svg" in html_content
    assert "</svg>" in html_content


def test_diagnostics_frame_fields_xss_escaped_and_missing_frames_omitted():
    """诊断区 bodyValidFrames/totalFrames 严防 XSS；缺省时省略帧比而不伪造 0/0 帧。"""
    from core.reporting import render_exam_html

    payload = {
        "scoring_mode": "rules_only",
        "stance": "left",
        "combined_percent": 100,
        "diagnostics": {
            "front": {
                "bodyValidFrames": "<script>alert(1)</script>",
                "totalFrames": "<img src=x onerror=alert(2)>",
                "reason": "<b>正常</b>",
            },
            "side": {
                "bodyValidFrames": 12,
                "reason": "仅记录有效帧数",
            },
        },
        "actions": [
            {
                "action": "stance",
                "action_label": "实战式",
                "final_score": 1.0,
                "checks": [],
            }
        ],
    }
    html_out = render_exam_html(payload)

    assert "<script" not in html_out
    assert "<img" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;/&lt;img src=x onerror=alert(2)&gt;" in html_out
    assert "0/0 帧" not in html_out
    assert "可见躯干链 12/" not in html_out
    assert "仅记录有效帧数" in html_out

    class _TagAudit(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.bad: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag.lower() in {"script", "iframe", "img"}:
                self.bad.append(tag)
            for k, _ in attrs:
                if k.lower().startswith("on"):
                    self.bad.append(k)

    audit = _TagAudit()
    audit.feed(html_out)
    assert audit.bad == []


def test_pending_review_label_unknown_audit_fallback_and_unable_skip_reason():
    """pending 带备注显示待复核、未知码兜底已记录（非已撤销），且 unable 保留 skip_reason 死因。"""
    from dataclasses import replace
    from core.reporting import build_exam_report_model, render_exam_html, render_report_text

    std_text = "前手大小臂夹角应保持 90°～135°"

    def _chk(
        cid: str, status: str, review: dict[str, Any], skip_reason: str = ""
    ) -> dict[str, Any]:
        return {
            "check_id": cid,
            "action": "front_straight",
            "action_label": "前手直拳",
            "phase": "start" if "start" in cid else "motion",
            "name": "护肘检查",
            "body_part": "前侧臂肘",
            "standard": std_text,
            "description": std_text,
            "view": "front",
            "machine_status": status,
            "effective_status": status,
            "deduction_points": 5.0,
            "applied_deduction": 5.0 if status == "violation" else 0.0,
            "needs_review": status == "unable",
            "skip_reason": skip_reason,
            "review": review,
        }

    model = build_exam_report_model(
        {
            "scoring_mode": "rules_only",
            "combined_percent": 95,
            "actions": [
                {
                    "action": "front_straight",
                    "action_label": "前手直拳",
                    "final_score": 0.95,
                    "checks": [
                        _chk(
                            "stance:start:front:a",
                            "violation",
                            {"status": "pending", "note": "待复核录像"},
                        ),
                        _chk(
                            "front_straight:motion:side:b",
                            "unable",
                            {"status": "pending", "note": "疑似关键点遮挡"},
                            skip_reason="missing_landmarks",
                        ),
                        _chk(
                            "front_straight:finish:side:c",
                            "pass",
                            {"status": "pending", "note": "待抽检核对"},
                        ),
                    ],
                }
            ],
        }
    )
    assert model.unable_checks[0].reason == "后端缺少所需关键点，暂无法判断"
    html_out = render_exam_html(model)
    text_out = render_report_text(model)
    assert "已撤销" not in html_out and "已撤销" not in text_out
    for expected in (
        "待复核",
        "待复核录像",
        "疑似关键点遮挡",
        "待抽检核对",
        "后端缺少所需关键点，暂无法判断",
    ):
        assert expected in html_out and expected in text_out

    # 未知审计状态兜底“已记录”，不得回退“已撤销”
    unknown_check = replace(
        model.candidate_checks[0],
        audit_logs=[
            {"after": "custom_unknown", "teacher": "李考官", "reason": "备查留痕", "at": ""}
        ],
    )
    unknown_model = replace(
        model,
        candidate_checks=[unknown_check],
        all_checks=[unknown_check, *model.unable_checks, *model.not_observed_checks],
        action_sections=(
            replace(
                model.action_sections[0],
                checks=(unknown_check, *model.unable_checks, *model.not_observed_checks),
            ),
        ),
    )
    unk_html = render_exam_html(unknown_model)
    unk_text = render_report_text(unknown_model)
    assert "复核为「已记录」" in unk_html and "复核为「已记录」" in unk_text
    assert "已撤销" not in unk_html and "已撤销" not in unk_text


@pytest.mark.parametrize(("sim_w", "rule_w"), [(40.0, 60.0), (2.0, 3.0)])
def test_hybrid_non_unit_weights_rendered_as_normalized_percent(sim_w: float, rule_w: float):
    """非单位混合计分权重经 recalculate_exam_scores -> render_exam_html 必须显示归一化百分比。"""
    from core.evaluation import recalculate_exam_scores
    from core.reporting import render_exam_html

    scoring = recalculate_exam_scores(
        [{"action": "stance", "stance": "left", "similarity_score": 0.8, "checks": []}],
        scoring_mode="hybrid",
        similarity_weight=sim_w,
        rule_weight=rule_w,
    )
    html_out = render_exam_html(scoring)
    assert "权重 相似度 40% / 规则 60%" in html_out
    assert "4000%" not in html_out and "6000%" not in html_out
    no_eff = {
        k: v
        for k, v in scoring.items()
        if k not in {"effective_similarity_weight", "effective_rule_weight"}
    }
    assert "权重 相似度 40% / 规则 60%" in render_exam_html(no_eff)


def test_html_subpages_pure_css_tabs_unit_legend_and_flattened_unable():
    """验证纯 CSS 必要/详细子页、压平 unable 层级、revoked 复核记录与上身长页脚注释（练习+考试）。"""
    from core.reporting import render_exam_html

    def _guard_chk(phase: str, phase_label: str, review: str, median: float) -> dict[str, Any]:
        return {
            "id": f"front_straight:{phase}:front:guard_elbow",
            "code": "guard_elbow",
            "name": "护手肘抬高",
            "bodyPart": "护手臂肘（右）",
            "segment": "front_straight",
            "segmentLabel": "前手直拳",
            "phase": phase,
            "phaseLabel": phase_label,
            "standard": "护手侧手肘自然下垂护肋；判定：肘在肩下距离 ≥ 0.18 倍上身长",
            "status": "candidate",
            "review": review,
            "reason": f"肘在肩下距离实测中位 {median:.2f} 倍上身长（要求 ≥ 0.18 倍上身长）",
            "measurements": [
                {
                    "view": "front",
                    "verdictMode": "frame_ratio",
                    "triggerRatio": 0.3,
                    "validFrames": 10,
                    "totalFrames": 15,
                    "violationRatio": 0.5,
                    "values": [
                        {
                            "name": "肘在肩下距离",
                            "unit": "倍上身长",
                            "median": median,
                            "min": 0.05,
                            "max": 0.22,
                            "targetText": "≥ 0.18 倍上身长",
                            "representativeValue": 0.08,
                            "verdictValue": median,
                            "verdictLabel": "实测中位",
                            "exceeded": True,
                        }
                    ],
                }
            ],
            "evidence": ["front:10"],
        }

    record = make_html_test_record(action="front_straight")
    record["result"]["checks"] = [
        _guard_chk("motion", "动作过程", "pending", 0.10),
        _guard_chk("finish", "动作结束瞬间", "confirmed", 0.11),
        {
            "id": "stance:start:side:stance_elbow",
            "code": "stance_elbow",
            "name": "前手肘角",
            "bodyPart": "前侧臂肘（左）",
            "segment": "stance",
            "segmentLabel": "实战式",
            "phase": "start",
            "phaseLabel": "开始实战式",
            "standard": "前手肘角保持在 80°～135°",
            "status": "candidate",
            "review": "revoked",
            "reason": "前手肘角实测中位 76.0°",
        },
        {
            "id": "front_straight:finish:front:pivot_heel",
            "code": "pivot_heel",
            "name": "出拳未提跟蹬转",
            "bodyPart": "支撑脚（左）",
            "segment": "front_straight",
            "segmentLabel": "前手直拳",
            "phase": "finish",
            "phaseLabel": "动作结束瞬间",
            "standard": "发力脚提跟高度增量 ≥ 0.05 倍上身长",
            "status": "unable",
            "reason": "侧面：有效帧不足（0/5帧）",
            "measurements": [
                {
                    "view": "side",
                    "verdictMode": "absence",
                    "validFrames": 0,
                    "totalFrames": 5,
                    "violationRatio": None,
                    "values": [],
                }
            ],
            "evidence": ["front:10"],
        },
    ]
    record["result"]["reviewHistory"] = [
        {
            "checkId": "stance:start:side:stance_elbow",
            "teacher": "李教练",
            "after": "revoked",
            "at": "",
            "reason": "镜头斜视角误差",
        }
    ]

    practice_html = render_html_report(record)
    assert "<script" not in practice_html
    assert "注：报告中“1 倍上身长”指肩到胯的躯干长度。" in practice_html
    assert "查看所选画面与测量" not in practice_html
    assert "视角基础权重" not in practice_html and "不能称为双视角一致" not in practice_html
    assert ".tab-radio, .tab-label { display: none !important; }" in practice_html
    assert 'name="detail-tab-1" id="detail-tab-1-essential" checked' in practice_html
    assert 'name="detail-tab-2" id="detail-tab-2-essential" checked' in practice_html
    assert "measure-row-nested" in practice_html
    assert "未采集到有效物理测量值（详见无法判断原因）" in practice_html
    assert "镜头斜视角误差" in practice_html
    incomplete_block = practice_html.split('<section class="incomplete-section">', 1)[1].split(
        "</section>", 1
    )[0]
    assert incomplete_block.count("<details") == 1
    assert "<strong>标准：</strong>发力脚提跟高度增量 ≥ 0.05 倍上身长" in incomplete_block
    assert "暂无法判断：侧面：有效帧不足（0/5帧）" in incomplete_block

    exam_html = render_exam_html(
        {
            "scoring_mode": "rules_only",
            "combined_percent": 95,
            "actions": [
                {
                    "action": "front_straight",
                    "action_label": "前手直拳",
                    "final_score": 0.95,
                    "checks": [
                        {
                            "check_id": "stance:start:side:stance_elbow",
                            "action": "front_straight",
                            "phase": "start",
                            "name": "前手肘角",
                            "standard": "前手肘角保持在 80°～135°",
                            "view": "side",
                            "machine_status": "violation",
                            "effective_status": "pass",
                            "deduction_points": 5.0,
                            "applied_deduction": 0.0,
                            "review": {
                                "status": "revoked",
                                "reviewer": "张考官",
                                "note": "考官核对录像已撤销",
                            },
                        },
                        {
                            "check_id": "front_straight:finish:side:pivot_heel",
                            "action": "front_straight",
                            "phase": "finish",
                            "name": "提跟蹬转",
                            "standard": "提跟高度增量 ≥ 0.05 倍上身长",
                            "view": "side",
                            "machine_status": "unable",
                            "effective_status": "unable",
                            "needs_review": True,
                            "skip_reason": "insufficient_valid_frames",
                            "measurements": [
                                {
                                    "view": "side",
                                    "verdictMode": "absence",
                                    "validFrames": 0,
                                    "totalFrames": 5,
                                    "violationRatio": None,
                                    "values": [],
                                }
                            ],
                        },
                    ],
                }
            ],
        }
    )
    assert "<script" not in exam_html
    assert "注：报告中“1 倍上身长”指肩到胯的躯干长度。" in exam_html
    assert "查看所选画面与测量" not in exam_html
    assert "张考官" in exam_html and "考官核对录像已撤销" in exam_html
    assert "未采集到有效物理测量值（详见无法判断原因）" in exam_html
    assert 'name="detail-tab-1" id="detail-tab-1-essential" checked' in exam_html


def test_html_report_custom_threshold_notice_visibility_and_xss_safety():
    """HTML 报告在默认配置下零多余输出，自定义阈值时安全渲染中文明细并防 XSS 与路径泄漏。"""
    from dataclasses import asdict, replace
    from core.evaluation import FeedbackConfig
    from core.reporting import render_model_html

    default_rec = make_html_test_record()
    default_html = render_html_report(default_rec)
    assert "custom-threshold-notice" not in default_html
    assert "自定义规则参数" not in default_html

    default_rec["result"]["config"] = asdict(FeedbackConfig())
    assert "custom-threshold-notice" not in render_html_report(default_rec)

    custom_rec = make_html_test_record()
    custom_rec["result"]["config"] = asdict(
        FeedbackConfig(stance_elbow_min=85.0, elbow_raise=-0.12, punch_recovery=0.40)
    )
    custom_html = render_html_report(custom_rec)
    assert 'class="custom-threshold-notice"' in custom_html
    for expected in (
        "本次使用自定义规则参数（已调整 3 项）",
        "前手肘角下限：85°（默认 80°）",
        "护手肘低于肩距离：12%（默认 18%）",
        "护手与回防护颚距上限：0.40 倍上身长（默认 0.34 倍上身长）",
    ):
        assert expected in custom_html
    assert "http://" not in custom_html.replace("http://www.w3.org/2000/svg", "")
    assert "https://" not in custom_html
    notice_chunk = custom_html.split('class="custom-threshold-notice"', 1)[1].split(
        "</section>", 1
    )[0]
    for forbidden in ("得分", "扣分", "合格率", "准确率"):
        assert forbidden not in notice_chunk
    for pattern in (
        r"总分[：:\s]*\d+",
        r"得分[：:\s]*\d+",
        r"扣分[：:\s]*\d+",
        r"合格率[：:\s]*\d+%",
        r"准确率[：:\s]*\d+%",
    ):
        assert not re.search(pattern, custom_html)

    base_model = build_report_model(default_rec)
    malicious_model = replace(
        base_model,
        header=replace(
            base_model.header,
            custom_threshold_note=r"<script>alert(1)</script> D:\secret\cfg.json",
            custom_threshold_items=('"><img src=x onerror=alert(1)>', "/home/user/cfg.json"),
        ),
    )
    safe_html = render_model_html(malicious_model)
    assert "<script" not in safe_html
    assert "<img" not in safe_html
    assert r"D:\secret" not in safe_html
    assert "/home/user/cfg.json" not in safe_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in safe_html
    assert "&lt;img src=x onerror=alert(1)&gt;" in safe_html
    assert "[已脱敏路径]" in safe_html

    note_only_model = replace(
        base_model,
        header=replace(
            base_model.header, custom_threshold_note="仅摘要说明", custom_threshold_items=()
        ),
    )
    note_only_html = render_model_html(note_only_model)
    note_only_chunk = note_only_html.split('class="custom-threshold-notice"', 1)[1].split(
        "</section>", 1
    )[0]
    assert "仅摘要说明" in note_only_chunk
    assert "<ul" not in note_only_chunk


def test_html_report_candidate_heading_shows_raw_and_grouped_counts():
    """同段同规则合并后卡片数少于检查项数时，问题区标题须同时标明组数与合并前项数。"""
    record = make_html_test_record(action="step_straight_combo")
    motion = dict(record["result"]["checks"][0])
    motion.update(
        id="front_straight:motion:rear:guard_elbow",
        code="guard_elbow",
        name="非出拳侧抬肘",
        bodyPart="后手（右）",
        segment="front_straight",
        segmentLabel="前手直拳",
        phase="motion",
        phaseLabel="动作过程",
        status="candidate",
        evidence=["front:10"],
    )
    finish = dict(motion)
    finish.update(
        id="front_straight:finish:rear:guard_elbow",
        phase="finish",
        phaseLabel="动作结束瞬间",
    )
    standalone = dict(motion)
    standalone.update(
        id="rear_straight:motion:front:guard_jaw",
        code="guard_jaw",
        name="收手护颌偏低",
        bodyPart="前手（左）",
        segment="rear_straight",
        segmentLabel="后手直拳",
    )
    record["result"]["checks"] = [motion, finish, standalone]

    model = build_report_model(record)
    assert model.counts.candidate_count == 3
    grouped_html = render_html_report(record)
    assert "发现疑似问题：<strong>3</strong>项" in grouped_html
    assert "需要关注的问题项 (2 组 / 含 3 项)" in grouped_html

    record["result"]["checks"] = [motion, standalone]
    ungrouped_html = render_html_report(record)
    assert "需要关注的问题项 (2项)" in ungrouped_html
