# -*- coding: utf-8 -*-
"""考试离线 HTML 报告导航总览、SVG 唯一 ID、时间线防溢出、大图灯箱与占位去重专项测试。"""

from __future__ import annotations

import base64
from collections import Counter
from html.parser import HTMLParser
import io
from pathlib import Path
import re
from typing import Any
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from core.reporting import (
    PhaseTimelineItem,
    StatusCounts,
    build_exam_report_model,
    render_exam_html,
    render_html_report,
)
from core.reporting.html import generate_phase_timeline_svg
from tests.test_exam_reporting import (
    _make_exam_check,
    _make_shared_record,
    _make_single_exam_scoring,
)
from tests.test_feedback_report import make_dummy_video, make_synthetic_record


def _make_multi_action_exam_scoring() -> dict[str, Any]:
    c1 = _make_exam_check(
        "stance:start:front:stance_elbow",
        action="front_straight",
        action_label="前手直拳",
        phase="start",
        machine_status="violation",
        deduction_points=5.0,
        evidence_frame=1,
    )
    c2 = _make_exam_check(
        "front_straight:motion:side:guard_elbow",
        action="front_straight",
        action_label="前手直拳",
        phase="motion",
        name="出拳过程护肘外展",
        machine_status="unable",
        deduction_points=5.0,
        needs_review=True,
        skip_reason="insufficient_valid_frames",
        evidence_frame=2,
    )
    c3 = _make_exam_check(
        "stance:start:front:stance_elbow",
        action="step_straight_combo",
        action_label="上步前后手直拳组合",
        phase="start",
        machine_status="pass",
        deduction_points=5.0,
        evidence_frame=3,
    )
    c4 = _make_exam_check(
        "front_straight:motion:side:guard_elbow",
        action="step_straight_combo",
        action_label="上步前后手直拳组合",
        phase="motion",
        name="上步组合护肘外展",
        machine_status="violation",
        deduction_points=6.0,
        evidence_frame=4,
    )
    return {
        "scoring_mode": "hybrid",
        "stance": "left",
        "similarity_weight": 0.4,
        "rule_weight": 0.6,
        "similarity_score": 0.85,
        "rule_score": 0.945,
        "combined_score": 0.907,
        "combined_percent": 91,
        "violation_count": 2,
        "pass_count": 1,
        "unable_count": 1,
        "needs_review_count": 1,
        "total_deduction_points": 11.0,
        "actions": [
            {
                "action": "front_straight",
                "action_label": "前手直拳",
                "similarity_score": 0.82,
                "rule_score": 0.95,
                "final_score": 0.898,
                "total_deduction_points": 5.0,
                "violation_count": 1,
                "pass_count": 0,
                "unable_count": 1,
                "needs_review_count": 1,
                "checks": [c1, c2],
                "shared_action_record": _make_shared_record("front_straight"),
            },
            {
                "action": "step_straight_combo",
                "action_label": "上步前后手直拳组合",
                "similarity_score": 0.88,
                "rule_score": 0.94,
                "final_score": 0.916,
                "total_deduction_points": 6.0,
                "violation_count": 1,
                "pass_count": 1,
                "unable_count": 0,
                "needs_review_count": 0,
                "checks": [c3, c4],
                "shared_action_record": _make_shared_record("step_straight_combo"),
            },
            {
                "action": "stance",
                "action_label": "实战式",
                "similarity_score": None,
                "rule_score": 1.0,
                "final_score": 1.0,
                "total_deduction_points": 0.0,
                "violation_count": 0,
                "pass_count": 0,
                "unable_count": 0,
                "needs_review_count": 0,
                "checks": [],
            },
        ],
    }


class _AnchorAndIdCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.hrefs: list[str] = []
        self.section_ids: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.ids.append(elem_id)
            if tag == "section" and "action-section" in (attr_map.get("class") or ""):
                self.section_ids.append(elem_id)
        if tag == "a" and attr_map.get("href"):
            self.hrefs.append(attr_map["href"] or "")


def test_multi_action_overview_table_anchors_and_consolidated_counts():
    """多动作考试 HTML 渲染顶部总览索引表、有效双向锚点并消除顶卡与徽章栏计数重复。"""
    model = build_exam_report_model(_make_multi_action_exam_scoring(), student_id="S2026_NAV")
    html_out = render_exam_html(model)

    collector = _AnchorAndIdCollector()
    collector.feed(html_out)
    id_set = set(collector.ids)
    duplicates = [k for k, v in Counter(collector.ids).items() if v > 1]
    assert duplicates == [], f"发现重复 DOM id: {duplicates}"
    assert collector.section_ids == ["action-1", "action-2", "action-3"]
    assert "action-overview" in id_set

    # 所有内部锚点均有对应目标，零悬空锚点
    internal_targets = [h[1:] for h in collector.hrefs if h.startswith("#")]
    assert {"action-1", "action-2", "action-3", "action-overview"} <= set(internal_targets)
    for target in internal_targets:
        assert target in id_set, f"悬空锚点: #{target}"

    # 总览表包含各动作名称、分值、扣分与违规/通过/待复核计数
    overview_block = html_out.split('id="action-overview"', 1)[1].split("</section>", 1)[0]
    for expected in (
        'href="#action-1"',
        "动作 1：前手直拳",
        "89.8 分",
        "82.0 分",
        "95.0 分",
        "-5 分",
        'href="#action-2"',
        "动作 2：上步前后手直拳组合",
        "91.6 分",
        "-6 分",
        'href="#action-3"',
        "动作 3：实战式",
        "免模板",
    ):
        assert expected in overview_block

    # 顶部分数卡移除重复三态计数，待复核统一收敛到徽章栏
    score_card_block = html_out.split('class="exam-score-card"', 1)[1].split("</section>", 1)[0]
    assert "违规 / 通过 / 待复核" not in score_card_block
    assert "待复核：<strong>1</strong>项" in html_out

    # 单动作考试不渲染多动作总览表与返回总览链接
    single_html = render_exam_html(_make_single_exam_scoring())
    assert 'id="action-overview"' not in single_html
    assert "返回总览" not in single_html


def test_multi_action_inline_svgs_have_globally_unique_ids_and_valid_refs():
    """多动作报告中每个内联 SVG 均拥有全局唯一 DOM ID，且 marker/clipPath/aria 引用全部有效。"""
    model = build_exam_report_model(_make_multi_action_exam_scoring(), student_id="S2026_SVG")
    html_out = render_exam_html(model)

    svg_blocks = re.findall(r"<svg\b[^>]*>.*?</svg>", html_out, flags=re.DOTALL)
    # 至少包含 3 个动作时间线 SVG（可能另含状态小图标 SVG）
    timeline_svgs = [s for s in svg_blocks if "动作阶段时序流图" in s]
    assert len(timeline_svgs) == 3

    all_svg_ids: list[str] = []
    for idx, svg_text in enumerate(timeline_svgs, 1):
        root = ET.fromstring(svg_text)
        local_ids: set[str] = set()
        for elem in root.iter():
            eid = elem.attrib.get("id")
            if eid:
                local_ids.add(eid)
                all_svg_ids.append(eid)
        assert f"action-{idx}-flow-title" in local_ids
        assert f"action-{idx}-flow-desc" in local_ids
        labelled = (root.attrib.get("aria-labelledby") or "").split()
        assert set(labelled) == {f"action-{idx}-flow-title", f"action-{idx}-flow-desc"}
        for elem in root.iter():
            for attr_name in ("marker-end", "clip-path"):
                val = elem.attrib.get(attr_name, "")
                match = re.match(r"url\(#([^)]+)\)", val)
                if match:
                    assert match.group(1) in local_ids, f"SVG #{idx} 引用了不存在的 ID: {val}"

    assert len(all_svg_ids) == len(set(all_svg_ids)), f"发现重复 SVG ID: {all_svg_ids}"


def test_six_plus_chinese_phases_timeline_prevents_overflow():
    """6 个及以上中文长标题阶段的时间线自动拓宽节点并施加 clipPath 与 textLength 防溢出。"""
    titles = [
        "开始实战式站架准备",
        "上步前手直拳出拳过程",
        "上步前后手直拳连贯组合击打结束瞬间",
        "后手直拳转髋发力过程",
        "后手直拳击打结束瞬间",
        "快速收拳护颌回防过程",
        "结束实战式稳态还原",
    ]
    phases = [
        PhaseTimelineItem(
            segment="step_straight_combo",
            phase=f"p{i}",
            title=title,
            time_range_text=f"{i * 0.45:.2f}s–{(i + 1) * 0.45:.2f}s",
            start_seconds=i * 0.45,
            end_seconds=(i + 1) * 0.45,
            candidate_count=1 if i in {2, 4} else 0,
            unable_count=0,
            not_observed_count=1,
        )
        for i, title in enumerate(titles)
    ]
    counts = StatusCounts(
        total_checks=7,
        candidate_count=2,
        confirmed_count=0,
        unconfirmed_count=2,
        revoked_count=0,
        not_observed_count=5,
        unable_count=0,
    )
    svg = generate_phase_timeline_svg(phases, counts, id_prefix="action-2")
    root = ET.fromstring(svg)
    vb_parts = [int(x) for x in root.attrib["viewBox"].split()]
    assert vb_parts[2] > 800

    # 检查节点宽度、clipPath 与 textLength 约束
    clip_paths = {elem.attrib["id"]: elem for elem in root.iter() if elem.tag.endswith("clipPath")}
    assert len(clip_paths) == len(phases)
    for i in range(len(phases)):
        assert f"action-2-node-clip-{i}" in clip_paths

    title_texts = [
        elem
        for elem in root.iter()
        if elem.tag.endswith("text") and elem.attrib.get("font-size") == "12"
    ]
    assert len(title_texts) == len(phases)
    for elem in title_texts:
        assert elem.attrib.get("clip-path", "").startswith("url(#action-2-node-clip-")
    assert any("textLength" in elem.attrib for elem in title_texts)


def test_lightbox_zoom_900px_default_and_placeholder_caption_dedup(tmp_path: Path):
    """嵌入证据图启用 900px 默认尺寸、键盘可访问按钮触发与内联灯箱；缺帧占位不重复图注。"""
    # 1. 无嵌入图片时（占位卡片）：不输出 <dialog>/<script>，且图注只出现一次
    placeholder_html = render_exam_html(_make_single_exam_scoring())
    assert "<dialog" not in placeholder_html
    assert "<script" not in placeholder_html
    assert '<div class="evidence-placeholder">画面暂不可用</div>' in placeholder_html
    # 校验每个 evidence-box 中图注文本不会在 .evidence-placeholder 中重复
    placeholder_boxes = re.findall(
        r'<div class="evidence-placeholder">(.*?)</div>\s*<div class="evidence-caption">(.*?)</div>',
        placeholder_html,
        flags=re.DOTALL,
    )
    assert placeholder_boxes
    for box_label, caption_text in placeholder_boxes:
        assert box_label == "画面暂不可用"
        assert caption_text.strip() != ""
        assert box_label != caption_text

    # 2. 有真实 1920x1080 视频时：默认缩略图长边 900px，带键盘按钮触发器与 <dialog> 灯箱
    front_vid = tmp_path / "front_hd.mp4"
    side_vid = tmp_path / "side_hd.mp4"
    for vp in (front_vid, side_vid):
        writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 1080))
        for i in range(6):
            writer.write(np.full((1080, 1920, 3), 40 + i * 25, dtype=np.uint8))
        writer.release()

    html_with_imgs = render_exam_html(
        _make_single_exam_scoring(),
        video_paths={"front": front_vid, "side": side_vid},
    )
    assert '<dialog id="evidence-lightbox"' in html_with_imgs
    assert "data-lightbox-trigger" in html_with_imgs
    assert '<button type="button" class="evidence-zoom-trigger"' in html_with_imgs
    assert "dialog.evidence-lightbox" in html_with_imgs
    assert "button:not(.evidence-zoom-trigger)" in html_with_imgs
    assert "<script src" not in html_with_imgs
    scrubbed = html_with_imgs.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in scrubbed and "https://" not in scrubbed

    b64_matches = re.findall(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)", html_with_imgs)
    assert len(b64_matches) >= 3
    with Image.open(io.BytesIO(base64.b64decode(b64_matches[0]))) as img:
        assert img.size == (900, 506)

    # 练习报告嵌入真实视频时同样支持灯箱与按钮触发
    hist_root = tmp_path / "hist"
    rec_id = "a" * 32
    rec_dir = hist_root / rec_id
    rec_dir.mkdir(parents=True)
    make_dummy_video(rec_dir / "front.mp4", width=160, height=120, frames=6)
    practice_rec = make_synthetic_record(videos={"front": "front.mp4"})
    practice_rec["id"] = rec_id
    practice_html = render_html_report(practice_rec, history_root=hist_root)
    assert '<dialog id="evidence-lightbox"' in practice_html
    assert "data-lightbox-trigger" in practice_html
