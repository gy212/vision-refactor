# -*- coding: utf-8 -*-
"""学生练习与考试图文报告的共享渲染器：报告模型 + ``templates/`` 下的 HTML 模板 → 自包含的单文件离线报告。

不发起任何外部请求；所有动态文字经 ``safe_clean`` 脱敏与转义；证据帧默认按问题完整内嵌正侧代表画面
（按 ``max_image_edge`` 缩略编码为 Base64 JPEG，传入 ``max_images`` 时按公共优先级限额）；
样式表含 A4 打印规则。模板用 ``string.Template`` 的 ``${名字}`` 占位。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
import logging
from functools import lru_cache
from pathlib import Path
from string import Template

from core.evaluation.rules.instance_coverage import has_unmeasured_instances
from core.foundation.tasks import Cancelled, CancelToken
from core.media import VIEW_LABELS
from core.reporting.evidence import (
    annotate_evidence_frame,
    extract_evidence_frame,
    frame_to_data_uri,
    resolve_explicit_video_path,
    resolve_record_video_path,
)
from core.reporting.evidence_frames import (
    iter_planned_evidence_frames,
    plan_video_frame_reads,
)
from core.reporting.evidence_selection import (
    EvidenceSelection,
    evidence_caption,
    prioritize_evidence,
    select_evidence,
)
from core.reporting.html.exam_sections import exam_template_fields
from core.reporting.html import sanitize
from core.reporting.html.measurement_tabs import make_tab_id_allocator
from core.reporting.html.practice_sections import practice_template_fields
from core.reporting.html.sanitize import safe_clean, safe_float
from core.reporting.issue_groups import group_action_issues
from core.reporting.timing_diagnostics import format_timing_diagnostics
from core.reporting.practice_model import build_report_model
from core.reporting.practice_types import (
    NormalizedCheck,
    NormalizedReportModel,
    format_export_datetime,
    parse_nonneg_int,
)

_logger = logging.getLogger(__name__)
_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
_DEFAULT_EXTRACT_EVIDENCE_FRAME = extract_evidence_frame
DEFAULT_MAX_IMAGE_EDGE = 900

_LIGHTBOX_SECTION = (
    '  <dialog id="evidence-lightbox" class="evidence-lightbox no-print" '
    'aria-modal="true" aria-labelledby="evidence-lightbox-caption">\n'
    '    <div class="evidence-lightbox-frame">\n'
    '      <div class="evidence-lightbox-bar">\n'
    '        <div id="evidence-lightbox-caption" class="evidence-lightbox-caption"></div>\n'
    '        <button type="button" class="evidence-lightbox-close" aria-label="关闭大图">关闭 ×</button>\n'
    "      </div>\n"
    '      <div class="evidence-lightbox-body">\n'
    '        <img id="evidence-lightbox-img" src="" alt="">\n'
    "      </div>\n"
    "    </div>\n"
    "  </dialog>\n"
    "  <script>\n"
    "  (function () {\n"
    '    var dlg = document.getElementById("evidence-lightbox");\n'
    '    var img = document.getElementById("evidence-lightbox-img");\n'
    '    var cap = document.getElementById("evidence-lightbox-caption");\n'
    '    if (!dlg || !img || !cap || typeof dlg.showModal !== "function") return;\n'
    '    var closeBtn = dlg.querySelector(".evidence-lightbox-close");\n'
    '    document.addEventListener("click", function (e) {\n'
    '      var btn = e.target && e.target.closest ? e.target.closest("[data-lightbox-trigger]") : null;\n'
    "      if (!btn) return;\n"
    '      var thumb = btn.querySelector("img");\n'
    "      if (!thumb) return;\n"
    "      img.src = thumb.currentSrc || thumb.src;\n"
    '      img.alt = thumb.alt || "";\n'
    '      cap.textContent = thumb.alt || "";\n'
    "      if (!dlg.open) dlg.showModal();\n"
    "    });\n"
    '    if (closeBtn) closeBtn.addEventListener("click", function () { dlg.close(); });\n'
    '    dlg.addEventListener("click", function (e) {\n'
    "      if (e.target === dlg) dlg.close();\n"
    "    });\n"
    "  })();\n"
    "  </script>\n"
)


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
        cancel_token: CancelToken | None = None,
    ) -> None:
        self._videos = record.get("videos", {})
        self._model = model
        self._root = history_root
        self._explicit_videos = dict(video_paths) if video_paths is not None else None
        self._has_video_source = (self._root is not None) or bool(self._explicit_videos)
        self._max_edge = max_image_edge
        self.max_images = max_images
        self._cancel_token = cancel_token
        self._embedded = 0
        self.rendered_images = 0
        self._video_paths: dict[str, Path | None] = {}
        self._cache: dict[tuple[str, int, tuple[int, ...]], str] = {}
        self._failed_frames: set[tuple[str, int]] = set()
        self._failed_keys: set[tuple[str, int, tuple[int, ...]]] = set()
        self._prepared: dict[EvidenceSelection, tuple[str | None, str]] = {}

    def _check_cancel(self) -> None:
        if self._cancel_token is not None:
            self._cancel_token.raise_if_cancelled()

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
        by_target: dict[tuple[Path, int], list[tuple[EvidenceSelection, dict, str, int]]] = {}
        for selected, ev_data, view, frame_idx, video_path in batch:
            by_target.setdefault((video_path, frame_idx), []).append(
                (selected, ev_data, view, frame_idx)
            )
        plan = plan_video_frame_reads(by_target.keys())
        decoded_targets: set[tuple[Path, int]] = set()
        for video_path, pos, raw_bgr in iter_planned_evidence_frames(
            plan, cancel=self._cancel_token
        ):
            decoded_targets.add((video_path, pos))
            for selected, ev_data, view, frame_idx in by_target[(video_path, pos)]:
                self._check_cancel()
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
                            set(selected.highlight_joints) if selected.highlight_joints else None
                        ),
                    )
                    self._cache[cache_key] = frame_to_data_uri(annotated, max_edge=self._max_edge)
                    self._embedded += 1
                except Cancelled:
                    raise
                except Exception:
                    _logger.debug(
                        "绘制或编码证据帧失败：%s frame=%s",
                        video_path,
                        frame_idx,
                        exc_info=True,
                    )
                    self._failed_keys.add(cache_key)
        for target, entries in by_target.items():
            if target not in decoded_targets:
                for _, _, view, frame_idx in entries:
                    self._failed_frames.add((view, frame_idx))

    def data_uri(self, selected: EvidenceSelection) -> tuple[str | None, str]:
        """证据帧的 data URI 与图注；截不到时 URI 为 None，图注说明原因。"""
        self._check_cancel()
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
        self._check_cancel()
        try:
            frame = extract_evidence_frame(
                video_path,
                frame_idx,
                landmarks=ev_data.get("landmarks"),
                valid_mask=ev_data.get("validMask"),
                highlight_joints=set(highlight_joints) if highlight_joints else None,
                cancel=self._cancel_token,
            )
            if frame is None:
                self._failed_frames.add((view, frame_idx))
                return None, f"{caption}（截帧解码失败）"
            data_uri = frame_to_data_uri(frame, max_edge=self._max_edge)
        except Cancelled:
            raise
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
                self._check_cancel()
                batch = self._collect_prefetch_batch(selections)
                if not batch:
                    break
                self._prefetch_batch(batch)
                if self.max_images is None or self._embedded >= self.max_images:
                    break
        for selected in selections:
            self._check_cancel()
            self._prepared[selected] = self.data_uri(selected)


def _evidence_grid(check: NormalizedCheck, embedder: _EvidenceEmbedder) -> str:
    boxes = []
    for selected in select_evidence(check, embedder.catalog):
        data_uri, caption = embedder.data_uri(selected)
        if data_uri:
            embedder.rendered_images += 1
            boxes.append(_fill("evidence_image", src=data_uri, caption=safe_clean(caption)))
        else:
            boxes.append(_fill("evidence_placeholder", caption=safe_clean(caption)))
    return _fill("evidence_grid", boxes="\n".join(boxes))


def _diagnostics_section(model: NormalizedReportModel) -> str:
    lines = []
    is_multi_exam = model.report_mode == "exam" and len(model.action_sections) > 1
    omit_empty = is_multi_exam and not model.diagnostics and not model.capture
    for view, name in VIEW_LABELS.items():
        label = f"{name}录像"
        diag = model.diagnostics.get(view)
        cap = model.capture.get(view)
        diag = diag if isinstance(diag, Mapping) else {}
        cap = cap if isinstance(cap, Mapping) else {}
        if not diag and not cap:
            if not omit_empty:
                lines.append(f"<div>{label}：无元数据</div>")
            continue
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


def _group_report_issues(
    model: NormalizedReportModel, *, use_attached: bool
) -> tuple[list[NormalizedCheck], tuple[list[NormalizedCheck], ...], frozenset[int]]:
    if model.report_mode == "exam" and model.action_sections:
        sections: list[list[NormalizedCheck]] = []
        raw_ids: set[int] = set()
        for sec in model.action_sections:
            violations = [c for c in sec.checks if c.status == "violation"]
            raw_ids.update(id(c) for c in violations)
            sections.append(
                group_action_issues(violations, sec.action, use_attached=True)
                if use_attached
                else group_action_issues(violations, sec.action)
            )
        all_grouped = [issue for grp in sections for issue in grp]
        freshly_merged = frozenset(id(issue) for issue in all_grouped if id(issue) not in raw_ids)
        return all_grouped, tuple(sections), freshly_merged
    source_checks = (
        [c for c in model.all_checks if c.status == "violation"]
        if model.report_mode == "exam"
        else model.candidate_checks
    )
    raw_ids = {id(c) for c in source_checks}
    grouped = (
        group_action_issues(source_checks, model.header.action, use_attached=True)
        if use_attached
        else group_action_issues(source_checks, model.header.action)
    )
    freshly_merged = frozenset(id(issue) for issue in grouped if id(issue) not in raw_ids)
    sections_tuple = (grouped,) if model.report_mode == "exam" else ()
    return grouped, sections_tuple, freshly_merged


def _prepare_embedder(
    model: NormalizedReportModel,
    embedder: _EvidenceEmbedder,
    *,
    grouped_issues: Sequence[NormalizedCheck],
) -> None:
    unmeasured_passed = [
        c for c in model.not_observed_checks if has_unmeasured_instances(c.measurements)
    ]
    selections = [
        selected
        for check in [*grouped_issues, *model.unable_checks, *unmeasured_passed]
        for selected in select_evidence(check, embedder.catalog)
    ]
    if embedder.max_images is not None:
        selections = prioritize_evidence(selections)
    embedder.prepare(selections)


def render_model_html(
    model: NormalizedReportModel,
    *,
    record: dict | None = None,
    history_root: Path | None = None,
    video_paths: Mapping[str, Path | str] | None = None,
    max_image_edge: int = DEFAULT_MAX_IMAGE_EDGE,
    max_images: int | None = None,
    generated_at: datetime | str | None = None,
    use_attached_views: bool = False,
    cancel_token: CancelToken | None = None,
) -> str:
    """将练习或考试共享报告模型渲染为 100% 离线自包含单文件 HTML。"""
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    header = model.header
    embedder = _EvidenceEmbedder(
        record or {},
        model,
        history_root,
        max_image_edge,
        max_images,
        video_paths=video_paths,
        cancel_token=cancel_token,
    )
    all_grouped, exam_sections_grouped, freshly_merged_ids = _group_report_issues(
        model, use_attached=use_attached_views
    )
    _prepare_embedder(model, embedder, grouped_issues=all_grouped)
    embedder._check_cancel()
    student_id = safe_clean(header.student_id, "未登记学号")
    student_display = (
        f"{student_id} · {safe_clean(header.student_name)}" if header.student_name else student_id
    )
    next_tab_id = make_tab_id_allocator()
    if model.report_mode == "exam":
        mode_fields = exam_template_fields(
            model,
            fill_fn=_fill,
            evidence_grid_fn=lambda c: _evidence_grid(c, embedder),
            diagnostics_section_html=_diagnostics_section(model),
            next_tab_id=next_tab_id,
            grouped_violations_by_section=exam_sections_grouped,
            use_attached_views=use_attached_views,
            freshly_merged_ids=freshly_merged_ids,
        )
    else:
        mode_fields = practice_template_fields(
            model,
            fill_fn=_fill,
            evidence_grid_fn=lambda c: _evidence_grid(c, embedder),
            diagnostics_section_html=_diagnostics_section(model),
            next_tab_id=next_tab_id,
            grouped_issues=all_grouped,
            use_attached_views=use_attached_views,
            freshly_merged_ids=freshly_merged_ids,
        )
    gen_display = format_export_datetime(generated_at)
    footer_generated_part = f"报告生成时间：{safe_clean(gen_display)} · " if gen_display else ""
    embedder._check_cancel()
    return _fill(
        "report",
        student_display=student_display,
        action_display=f"{safe_clean(header.action_label)} · {safe_clean(header.stance_label)}",
        recorded_time_display=safe_clean(header.created_at_local),
        footer_generated_part=footer_generated_part,
        rule_version=safe_clean(header.rule_version),
        headline_class=f"banner-{model.headline.status_tone}",
        headline_title=safe_clean(model.headline.title),
        headline_subtitle=safe_clean(model.headline.subtitle),
        custom_threshold_section=sanitize.format_custom_threshold_section(header, _fill),
        lightbox_section=_LIGHTBOX_SECTION if embedder.rendered_images > 0 else "",
        **mode_fields,
    )


def render_html_report(
    record: dict,
    *,
    history_root: Path | None = None,
    max_image_edge: int = DEFAULT_MAX_IMAGE_EDGE,
    max_images: int | None = None,
    generated_at: datetime | str | None = None,
    cancel_token: CancelToken | None = None,
) -> str:
    """Render 100% offline, self-contained single-file HTML graphic report."""
    return render_model_html(
        build_report_model(record),
        record=record,
        history_root=history_root,
        max_image_edge=max_image_edge,
        max_images=max_images,
        generated_at=generated_at,
        use_attached_views=True,
        cancel_token=cancel_token,
    )
