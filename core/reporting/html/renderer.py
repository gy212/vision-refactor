# -*- coding: utf-8 -*-
"""学生练习与考试图文报告的共享渲染器：报告模型 + ``templates/`` 下的 HTML 模板 → 自包含的单文件离线报告。

不发起任何外部请求；所有动态文字经 ``safe_clean`` 脱敏与转义；证据帧默认按问题完整内嵌正侧代表画面
（按 ``max_image_edge`` 缩略编码为 Base64 JPEG，传入 ``max_images`` 时按公共优先级限额）；
样式表含 A4 打印规则。模板用 ``string.Template`` 的 ``${名字}`` 占位。
"""

from __future__ import annotations

from collections.abc import Mapping
import logging
from functools import lru_cache
from pathlib import Path
from string import Template

from core.media import VIEW_LABELS
from core.reporting.evidence import (
    annotate_evidence_frame,
    extract_evidence_frame,
    frame_to_data_uri,
    iter_evidence_raw_frames,
    resolve_explicit_video_path,
    resolve_record_video_path,
)
from core.reporting.evidence_selection import (
    EvidenceSelection,
    evidence_caption,
    prioritize_evidence,
    select_evidence,
)
from core.reporting.html.exam_sections import exam_template_fields
from core.reporting.html.icons import status_icon
from core.reporting.html import sanitize
from core.reporting.html.sanitize import format_audit_divs, safe_clean, safe_float
from core.reporting.html.timeline import generate_phase_timeline_svg
from core.reporting.issue_groups import group_action_issues
from core.reporting.timing_diagnostics import format_timing_diagnostics
from core.reporting.practice_model import build_report_model
from core.reporting.practice_types import (
    AUDIT_LABELS,
    REVIEW_LABELS,
    NormalizedCheck,
    NormalizedReportModel,
    parse_nonneg_int,
)

_logger = logging.getLogger(__name__)
_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
_DEFAULT_EXTRACT_EVIDENCE_FRAME = extract_evidence_frame


@lru_cache(maxsize=None)
def _template(name: str) -> Template:
    """读取模板；去掉结尾换行，并把 CRLF 统一成 LF（Windows 检出可能转换行尾）。"""
    text = (_TEMPLATE_DIR / f"{name}.html").read_text(encoding="utf-8").replace("\r\n", "\n")
    return Template(text[:-1] if text.endswith("\n") else text)


def _fill(template: str, /, **values: object) -> str:
    return _template(template).substitute(**values)


class _EvidenceEmbedder:
    """按报告尺寸上限（及可选数量上限）截取证据帧；按每路视频唯一帧号升序单趟流式解码并复用原帧。"""

    def __init__(
        self,
        record: dict,
        model: NormalizedReportModel,
        history_root: Path | None,
        max_image_edge: int,
        max_images: int | None,
        video_paths: Mapping[str, Path | str] | None = None,
    ) -> None:
        self._videos = record.get("videos", {})
        self._model = model
        self._root = history_root
        self._explicit_videos = dict(video_paths) if video_paths is not None else None
        self._has_video_source = (self._root is not None) or bool(self._explicit_videos)
        self._max_edge = max_image_edge
        self.max_images = max_images
        self._embedded = 0
        self._video_paths: dict[str, Path | None] = {}
        self._cache: dict[tuple[str, int, tuple[int, ...]], str] = {}
        self._failed_frames: set[tuple[str, int]] = set()
        self._failed_keys: set[tuple[str, int, tuple[int, ...]]] = set()
        self._prepared: dict[EvidenceSelection, tuple[str | None, str]] = {}

    @property
    def catalog(self) -> dict[str, dict]:
        """保存的共享画面目录。"""
        return self._model.evidence_catalog

    def _video_path(self, view: str) -> Path | None:
        if self._explicit_videos is not None:
            if view not in self._video_paths:
                self._video_paths[view] = resolve_explicit_video_path(self._explicit_videos, view)
            return self._video_paths[view]
        if self._root is None:
            return None
        if view not in self._video_paths:
            self._video_paths[view] = resolve_record_video_path(
                self._root, self._model.header.record_id, view, self._videos
            )
        return self._video_paths[view]

    def _collect_prefetch_batch(
        self, selections: list[EvidenceSelection]
    ) -> list[tuple[EvidenceSelection, dict, str, int, Path]]:
        batch: list[tuple[EvidenceSelection, dict, str, int, Path]] = []
        pending_keys: set[tuple[str, int, tuple[int, ...]]] = set()
        limit = None if self.max_images is None else self.max_images - self._embedded
        if limit is not None and limit <= 0:
            return batch
        for selected in selections:
            if selected in self._prepared:
                continue
            ev_data = self._model.evidence_catalog.get(selected.ref)
            if not ev_data:
                continue
            view = str(ev_data.get("view", "front"))
            frame_idx = parse_nonneg_int(ev_data.get("frame", 0))
            if frame_idx is None:
                caption = evidence_caption(selected, ev_data)
                self._prepared[selected] = (None, f"{caption}（截帧解码失败）")
                continue
            cache_key = (view, frame_idx, selected.highlight_joints)
            if (
                cache_key in self._cache
                or cache_key in self._failed_keys
                or (view, frame_idx) in self._failed_frames
            ):
                continue
            if limit is not None and cache_key not in pending_keys and len(pending_keys) >= limit:
                break
            video_path = self._video_path(view)
            if not video_path:
                caption = evidence_caption(selected, ev_data)
                self._prepared[selected] = (None, f"{caption}（原录像文件不可用）")
                continue
            if not video_path.is_file() or video_path.is_symlink():
                self._failed_frames.add((view, frame_idx))
                continue
            pending_keys.add(cache_key)
            batch.append((selected, ev_data, view, frame_idx, video_path))
        return batch

    def _prefetch_batch(self, batch: list[tuple[EvidenceSelection, dict, str, int, Path]]) -> None:
        grouped: dict[Path, dict[int, list[tuple[EvidenceSelection, dict, str, int]]]] = {}
        for selected, ev_data, view, frame_idx, video_path in batch:
            grouped.setdefault(video_path, {}).setdefault(frame_idx, []).append(
                (selected, ev_data, view, frame_idx)
            )
        for video_path, by_pos in grouped.items():
            decoded_positions: set[int] = set()
            for pos, raw_bgr in iter_evidence_raw_frames(video_path, sorted(by_pos)):
                decoded_positions.add(pos)
                for selected, ev_data, view, frame_idx in by_pos[pos]:
                    cache_key = (view, frame_idx, selected.highlight_joints)
                    if cache_key in self._cache:
                        continue
                    if self.max_images is not None and self._embedded >= self.max_images:
                        continue
                    try:
                        annotated = annotate_evidence_frame(
                            raw_bgr,
                            landmarks=ev_data.get("landmarks"),
                            valid_mask=ev_data.get("validMask"),
                            highlight_joints=(
                                set(selected.highlight_joints)
                                if selected.highlight_joints
                                else None
                            ),
                        )
                        self._cache[cache_key] = frame_to_data_uri(
                            annotated, max_edge=self._max_edge
                        )
                        self._embedded += 1
                    except Exception:
                        _logger.debug(
                            "绘制或编码证据帧失败：%s frame=%s",
                            video_path,
                            frame_idx,
                            exc_info=True,
                        )
                        self._failed_keys.add(cache_key)
            for pos, entries in by_pos.items():
                if pos not in decoded_positions:
                    for _, _, view, frame_idx in entries:
                        self._failed_frames.add((view, frame_idx))

    def data_uri(self, selected: EvidenceSelection) -> tuple[str | None, str]:
        """证据帧的 data URI 与图注；截不到时 URI 为 None，图注说明原因。"""
        if selected in self._prepared:
            return self._prepared[selected]
        ev_data = self._model.evidence_catalog.get(selected.ref)
        if not ev_data:
            return None, "未找到关联证据数据"
        caption = evidence_caption(selected, ev_data)
        if not self._has_video_source:
            missing_msg = (
                "未提供原录像文件，跳过截帧"
                if self._model.report_mode == "exam"
                else "未指定历史目录，跳过截帧"
            )
            return None, f"{caption}（{missing_msg}）"
        view = str(ev_data.get("view", "front"))
        frame_idx = parse_nonneg_int(ev_data.get("frame", 0))
        if frame_idx is None:
            return None, f"{caption}（截帧解码失败）"
        highlight_joints = selected.highlight_joints
        cache_key = (view, frame_idx, highlight_joints)
        if cache_key in self._cache:
            return self._cache[cache_key], caption
        if (view, frame_idx) in self._failed_frames or cache_key in self._failed_keys:
            return None, f"{caption}（截帧解码失败）"
        video_path = self._video_path(view)
        if not video_path:
            return None, f"{caption}（原录像文件不可用）"
        if self.max_images is not None and self._embedded >= self.max_images:
            return None, f"{caption}（图片数量已达上限，本阶段此机位图片已省略）"
        try:
            frame = extract_evidence_frame(
                video_path,
                frame_idx,
                landmarks=ev_data.get("landmarks"),
                valid_mask=ev_data.get("validMask"),
                highlight_joints=set(highlight_joints) if highlight_joints else None,
            )
            if frame is None:
                self._failed_frames.add((view, frame_idx))
                return None, f"{caption}（截帧解码失败）"
            data_uri = frame_to_data_uri(frame, max_edge=self._max_edge)
        except Exception:
            _logger.debug("提取或编码证据帧失败：%s frame=%s", video_path, frame_idx, exc_info=True)
            self._failed_keys.add(cache_key)
            return None, f"{caption}（截帧解码失败）"
        self._cache[cache_key] = data_uri
        self._embedded += 1
        return data_uri, caption

    def prepare(self, selections: list[EvidenceSelection]) -> None:
        """按公共选图顺序分配整份报告的名额，并按视频单趟升序批量取帧复用原帧。"""
        if self._has_video_source and extract_evidence_frame is _DEFAULT_EXTRACT_EVIDENCE_FRAME:
            while True:
                batch = self._collect_prefetch_batch(selections)
                if not batch:
                    break
                self._prefetch_batch(batch)
                if self.max_images is None or self._embedded >= self.max_images:
                    break
        for selected in selections:
            self._prepared[selected] = self.data_uri(selected)


def _count_pills(model: NormalizedReportModel) -> str:
    counts = model.counts
    pills = [
        (
            "count-pill pill-candidate",
            f"{status_icon('candidate', 16)} 发现疑似问题：<strong>{counts.candidate_count}</strong>项",
        ),
        (
            "count-pill pill-not-observed",
            f"{status_icon('not_observed', 16)} 已检查未发现：<strong>{counts.not_observed_count}</strong>项",
        ),
        (
            "count-pill pill-unable",
            f"{status_icon('unable', 16)} 暂无法判断：<strong>{counts.unable_count}</strong>项",
        ),
    ]
    lines = [_fill("count_pill", css_class=cls, content=content) for cls, content in pills]
    # 没有撤销项时保留一个空行，与旧版逐行拼接的输出逐字节一致
    lines.append(
        _fill(
            "count_pill",
            css_class="count-pill pill-revoked",
            content=f"{status_icon('revoked', 16)} {REVIEW_LABELS['revoked']}：<strong>{counts.revoked_count}</strong>项",
        )
        if counts.revoked_count > 0
        else ""
    )
    lines.append(
        _fill(
            "count_pill",
            css_class="count-pill",
            content=f"检查项总计：<strong>{counts.total_checks}</strong>项 (守恒)",
        )
    )
    return "\n".join(lines)


def _evidence_grid(check: NormalizedCheck, embedder: _EvidenceEmbedder) -> str:
    boxes = []
    for selected in select_evidence(check, embedder.catalog):
        data_uri, caption = embedder.data_uri(selected)
        if data_uri:
            boxes.append(_fill("evidence_image", src=data_uri, caption=safe_clean(caption)))
        else:
            boxes.append(_fill("evidence_placeholder", caption=safe_clean(caption)))
    return _fill("evidence_grid", boxes="\n".join(boxes))


_AUDIT_LABELS = AUDIT_LABELS


def _issue_details(check: NormalizedCheck, *, exam_mode: bool = False) -> str:
    lines = []
    for member in check.members:
        if exam_mode:
            review = member.review_display or "机判违规"
            ded = f"{member.applied_deduction:.1f}".rstrip("0").rstrip(".")
            lines.append(
                f"<div>{safe_clean(member.phase_label)}：{safe_clean(review)}（扣 {ded} 分）</div>"
            )
        else:
            review = member.review_display or "待教师复核"
            lines.append(f"<div>{safe_clean(member.phase_label)}：{safe_clean(review)}</div>")
    if check.measurements_summary:
        lines.extend(
            f"<div>{safe_clean(line)}</div>" for line in check.measurements_summary.split("\n")
        )
    if check.audit_logs:
        lines.append('<div style="margin-top: 8px; font-weight: 600;">复核历史记录：</div>')
        lines.extend(format_audit_divs(check.audit_logs))
    return _fill("issue_details", lines="".join(f"\n            {line}" for line in lines))


def _issue_card(idx: int, check: NormalizedCheck, embedder: _EvidenceEmbedder) -> str:
    extras = []
    if check.evidence_refs:
        extras.append(_evidence_grid(check, embedder))
    if check.measurements_summary or check.audit_logs or check.members:
        extras.append(_issue_details(check))
    review_badge = (
        f'<span class="issue-tag tag-confirmed">{REVIEW_LABELS["confirmed"]}</span>'
        if check.review == "confirmed"
        else '<span class="issue-tag tag-pending">待教师复核</span>'
    )
    return _fill(
        "issue_card",
        icon=status_icon("candidate", 18),
        index=idx,
        segment=safe_clean(check.segment_label),
        phase=safe_clean(check.phase_label),
        name=safe_clean(check.name),
        review_badge=review_badge,
        standard=safe_clean(check.standard or "无特定标准文本"),
        body_part=safe_clean(check.body_part),
        reason=safe_clean(check.reason),
        extras="".join(f"\n{block}" for block in extras),
    )


def _candidate_section(model: NormalizedReportModel, embedder: _EvidenceEmbedder) -> str:
    issues = group_action_issues(model.candidate_checks, model.header.action)
    cards = (
        "\n".join(_issue_card(i, c, embedder) for i, c in enumerate(issues, 1))
        if issues
        else _fill("no_candidates")
    )
    raw_count = len(model.candidate_checks)
    count_text = (
        f"{len(issues)} 组 / 含 {raw_count} 项" if len(issues) != raw_count else f"{len(issues)}项"
    )
    return _fill("candidate_section", count=count_text, cards=cards)


def _row_names(c: NormalizedCheck) -> dict[str, str]:
    return {
        "segment": safe_clean(c.segment_label),
        "phase": safe_clean(c.phase_label),
        "name": safe_clean(c.name),
    }


def _incomplete_details(check: NormalizedCheck, embedder: _EvidenceEmbedder) -> str:
    """无法判断仍展示原始取帧和已得到的测量，不冒充问题证据。"""
    if not check.evidence_refs and not check.measurements_summary and not check.audit_logs:
        return ""
    images = _evidence_grid(check, embedder) if check.evidence_refs else ""
    measurements = _issue_details(check) if (check.measurements_summary or check.audit_logs) else ""
    return (
        "\n              "
        + '<details style="flex-basis: 100%;"><summary>查看所选画面与测量</summary>'
        + images
        + measurements
        + "</details>"
    )


def _status_sections(model: NormalizedReportModel, embedder: _EvidenceEmbedder) -> list[str]:
    """暂无法判断、已检查未发现、教师已撤销三个折叠区，各自只在有项目时输出。"""
    sections = []
    if model.unable_checks:
        rows = [
            _fill(
                "incomplete_row",
                icon=status_icon("unable", 14),
                body_part=safe_clean(c.body_part),
                status=safe_clean(c.status_display),
                reason=safe_clean(c.reason),
                extras=_incomplete_details(c, embedder),
                **_row_names(c),
            )
            for c in model.unable_checks
        ]
        sections.append(
            _fill(
                "incomplete_section",
                open="open" if not model.candidate_checks else "",
                count=len(model.unable_checks),
                rows="\n".join(rows),
            )
        )
    if model.not_observed_checks:
        rows = [
            _fill(
                "not_observed_row",
                icon=status_icon("not_observed", 14),
                **_row_names(c),
            )
            for c in model.not_observed_checks
        ]
        sections.append(
            _fill(
                "not_observed_section",
                count=len(model.not_observed_checks),
                rows="\n".join(rows),
            )
        )
    if model.revoked_checks:
        rows = [
            _fill("revoked_row", icon=status_icon("revoked", 14), **_row_names(c))
            for c in model.revoked_checks
        ]
        sections.append(
            _fill("revoked_section", count=len(model.revoked_checks), rows="\n".join(rows))
        )
    return sections


def _diagnostics_section(model: NormalizedReportModel) -> str:
    lines = []
    is_multi_exam = model.report_mode == "exam" and len(model.action_sections) > 1
    omit_empty = is_multi_exam and not model.diagnostics and not model.capture
    for view, name in VIEW_LABELS.items():
        label = f"{name}录像"
        diag = model.diagnostics.get(view)
        cap = model.capture.get(view, {})
        if not diag and not cap:
            if not omit_empty:
                lines.append(f"<div>{label}：无元数据</div>")
            continue
        diag = diag if isinstance(diag, Mapping) else {}
        cap = cap if isinstance(cap, Mapping) else {}
        parts: list[str] = []
        if cap:
            fps_val = safe_float(cap.get("sourceFps"), 0.0)
            parts.append(
                safe_clean(f"录像{cap.get('width', 0)}×{cap.get('height', 0)} / {fps_val:.1f}fps")
            )
        elif model.report_mode != "exam":
            parts.append("未知规格")
        body_valid = diag.get("bodyValidFrames")
        total_frames = diag.get("totalFrames")
        if body_valid is not None and total_frames is not None:
            parts.append(f"可见躯干链 {safe_clean(body_valid)}/{safe_clean(total_frames)} 帧")
        reason = diag.get("reason", "正常")
        if reason != "" or model.report_mode != "exam" or not parts:
            parts.append(f"分段原因：{safe_clean(reason)}")
        lines.append(f"<div>{label}：{'；'.join(parts)}</div>")
    if omit_empty and any(sec.timing_diagnostics for sec in model.action_sections):
        lines.append("<div>各动作的录像分段与时序诊断见上方对应动作分区。</div>")
    lines.extend(
        f"<div>{safe_clean(line)}</div>"
        for line in format_timing_diagnostics(model.diagnostics, model.alignment)
    )
    return _fill(
        "diagnostics_section",
        backend=safe_clean(model.header.backend_description),
        lines="".join(f"\n          {line}" for line in lines),
    )


def _prepare_embedder(model: NormalizedReportModel, embedder: _EvidenceEmbedder) -> None:
    if model.report_mode == "exam" and model.action_sections:
        issues = [
            grouped
            for sec in model.action_sections
            for grouped in group_action_issues(
                [c for c in sec.checks if c.status == "violation"], sec.action
            )
        ]
    else:
        issues = group_action_issues(model.candidate_checks, model.header.action)
    selections = [
        selected
        for check in [*issues, *model.unable_checks]
        for selected in select_evidence(check, embedder.catalog)
    ]
    if embedder.max_images is not None:
        selections = prioritize_evidence(selections)
    embedder.prepare(selections)


def _practice_template_fields(
    model: NormalizedReportModel, embedder: _EvidenceEmbedder
) -> dict[str, object]:
    header = model.header
    student_id = safe_clean(header.student_id, "未登记学号")
    svg = generate_phase_timeline_svg(model.phases, model.counts)
    sections = [
        _candidate_section(model, embedder),
        *_status_sections(model, embedder),
        _diagnostics_section(model),
    ]
    return {
        "page_title": f"学生练习分析报告 - {student_id}",
        "extra_css": "",
        "report_heading": "散打学生练习分析图文报告",
        "student_label": "学员",
        "header_extra": "",
        "revision_line": f"记录版本：Rev {header.revision}",
        "score_summary_section": "",
        "count_pills": _count_pills(model),
        "timeline_section": (
            "    <!-- Diagram-Design Action Phase Timeline -->\n"
            '    <section class="timeline-section">\n'
            '      <div class="section-title">动作阶段时序流向图</div>\n'
            f"      {svg}\n"
            "    </section>"
        ),
        "sections": "\n".join(sections),
        "footer_id_text": f"记录ID：{safe_clean(header.record_id)}",
        "footer_disclaimer": "声明：本报告由规则与几何算法辅助生成，不计算成绩分值，评定结论需由专业教师核实。",
    }


def render_model_html(
    model: NormalizedReportModel,
    *,
    record: dict | None = None,
    history_root: Path | None = None,
    video_paths: Mapping[str, Path | str] | None = None,
    max_image_edge: int = 480,
    max_images: int | None = None,
) -> str:
    """将练习或考试共享报告模型渲染为 100% 离线自包含单文件 HTML。"""
    header = model.header
    embedder = _EvidenceEmbedder(
        record or {}, model, history_root, max_image_edge, max_images, video_paths=video_paths
    )
    _prepare_embedder(model, embedder)
    student_id = safe_clean(header.student_id, "未登记学号")
    student_display = (
        f"{student_id} · {safe_clean(header.student_name)}" if header.student_name else student_id
    )
    if model.report_mode == "exam":
        mode_fields = exam_template_fields(
            model,
            fill_fn=_fill,
            evidence_grid_fn=lambda c: _evidence_grid(c, embedder),
            issue_details_fn=lambda c: _issue_details(c, exam_mode=True),
            incomplete_details_fn=lambda c: _incomplete_details(c, embedder),
            diagnostics_section_html=_diagnostics_section(model),
        )
    else:
        mode_fields = _practice_template_fields(model, embedder)
    return _fill(
        "report",
        student_display=student_display,
        action_display=f"{safe_clean(header.action_label)} · {safe_clean(header.stance_label)}",
        time_display=safe_clean(header.created_at_local),
        rule_version=safe_clean(header.rule_version),
        headline_class=f"banner-{model.headline.status_tone}",
        headline_title=safe_clean(model.headline.title),
        headline_subtitle=safe_clean(model.headline.subtitle),
        custom_threshold_section=sanitize.format_custom_threshold_section(header, _fill),
        **mode_fields,
    )


def render_html_report(
    record: dict,
    *,
    history_root: Path | None = None,
    max_image_edge: int = 480,
    max_images: int | None = None,
) -> str:
    """Render 100% offline, self-contained single-file HTML graphic report."""
    return render_model_html(
        build_report_model(record),
        record=record,
        history_root=history_root,
        max_image_edge=max_image_edge,
        max_images=max_images,
    )
