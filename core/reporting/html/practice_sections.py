# -*- coding: utf-8 -*-
"""学生练习图文报告的计数徽章、问题卡与三态分区渲染，与考试分区对称复用共享 HTML 模板。"""

from __future__ import annotations

from collections.abc import Callable

from core.evaluation.rules.instance_coverage import has_unmeasured_instances
from core.reporting.html.icons import status_icon
from core.reporting.html.measurement_tabs import (
    check_has_details,
    render_incomplete_row,
    render_issue_details,
    render_revoked_row,
    render_unmeasured_pass_row,
    resolve_check_view,
)
from core.reporting.html.sanitize import safe_clean
from core.reporting.html.timeline import generate_phase_timeline_svg
from core.reporting.issue_groups import group_action_issues
from core.reporting.practice_types import (
    PRACTICE_REVIEW_PENDING_LABEL,
    REVIEW_LABELS,
    STATUS_LABELS,
    NormalizedCheck,
    NormalizedReportModel,
    format_revision_label,
)


def _count_pills(model: NormalizedReportModel, fill_fn: Callable[..., str]) -> str:
    counts = model.counts
    pills = [
        (
            "count-pill pill-candidate",
            f"{status_icon('candidate', 16)} {STATUS_LABELS['candidate']}：<strong>{counts.candidate_count}</strong>项",
        ),
        (
            "count-pill pill-not-observed",
            f"{status_icon('not_observed', 16)} {STATUS_LABELS['not_observed']}：<strong>{counts.not_observed_count}</strong>项",
        ),
        (
            "count-pill pill-unable",
            f"{status_icon('unable', 16)} {STATUS_LABELS['unable']}：<strong>{counts.unable_count}</strong>项",
        ),
    ]
    lines = [fill_fn("count_pill", css_class=cls, content=content) for cls, content in pills]
    # 没有撤销项时保留一个空行，与旧版逐行拼接的输出逐字节一致
    lines.append(
        fill_fn(
            "count_pill",
            css_class="count-pill pill-revoked",
            content=f"{status_icon('revoked', 16)} {REVIEW_LABELS['revoked']}：<strong>{counts.revoked_count}</strong>项",
        )
        if counts.revoked_count > 0
        else ""
    )
    lines.append(
        fill_fn(
            "count_pill",
            css_class="count-pill",
            content=f"检查项总计：<strong>{counts.total_checks}</strong>项",
        )
    )
    return "\n".join(lines)


def _issue_card(
    idx: int,
    check: NormalizedCheck,
    *,
    fill_fn: Callable[..., str],
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    next_tab_id: Callable[[], str],
    use_attached_view: bool = False,
) -> str:
    extras = []
    if check.evidence_refs:
        extras.append(evidence_grid_fn(check))
    mview = resolve_check_view(check, use_attached=use_attached_view)
    if check_has_details(check, mview):
        extras.append(
            render_issue_details(
                check,
                fill_fn=fill_fn,
                next_tab_id=next_tab_id,
                view=mview,
            )
        )
    review_badge = (
        f'<span class="issue-tag tag-confirmed">{REVIEW_LABELS["confirmed"]}</span>'
        if check.review == "confirmed"
        else f'<span class="issue-tag tag-pending">{PRACTICE_REVIEW_PENDING_LABEL}</span>'
    )
    return fill_fn(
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


def _candidate_section(
    model: NormalizedReportModel,
    *,
    fill_fn: Callable[..., str],
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    next_tab_id: Callable[[], str],
    grouped_issues: list[NormalizedCheck] | None = None,
    use_attached_views: bool = False,
    freshly_merged_ids: frozenset[int] = frozenset(),
) -> str:
    issues = (
        group_action_issues(model.candidate_checks, model.header.action)
        if grouped_issues is None
        else grouped_issues
    )
    cards = (
        "\n".join(
            _issue_card(
                i,
                c,
                fill_fn=fill_fn,
                evidence_grid_fn=evidence_grid_fn,
                next_tab_id=next_tab_id,
                use_attached_view=use_attached_views or (id(c) in freshly_merged_ids),
            )
            for i, c in enumerate(issues, 1)
        )
        if issues
        else fill_fn("no_candidates")
    )
    raw_count = len(model.candidate_checks)
    count_text = (
        f"{len(issues)} 组 / 含 {raw_count} 项" if len(issues) != raw_count else f"{len(issues)}项"
    )
    return fill_fn("candidate_section", count=count_text, cards=cards)


def _row_names(check: NormalizedCheck) -> dict[str, str]:
    return {
        "segment": safe_clean(check.segment_label),
        "phase": safe_clean(check.phase_label),
        "name": safe_clean(check.name),
    }


def _status_sections(
    model: NormalizedReportModel,
    *,
    fill_fn: Callable[..., str],
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    next_tab_id: Callable[[], str],
    use_attached_views: bool = False,
) -> list[str]:
    """暂无法判断、已检查未发现、教师已撤销三个折叠区，各自只在有项目时输出。"""
    sections = []
    if model.unable_checks:
        rows = [
            render_incomplete_row(
                c,
                fill_fn=fill_fn,
                evidence_grid_fn=evidence_grid_fn,
                next_tab_id=next_tab_id,
                exam_mode=False,
                use_attached_view=use_attached_views,
            )
            for c in model.unable_checks
        ]
        sections.append(
            fill_fn(
                "incomplete_section",
                open="open" if not model.candidate_checks else "",
                count=len(model.unable_checks),
                rows="\n".join(rows),
            )
        )
    if model.not_observed_checks:
        rows = [
            render_unmeasured_pass_row(
                c,
                evidence_grid_fn=evidence_grid_fn,
                next_tab_id=next_tab_id,
                exam_mode=False,
                use_attached_view=use_attached_views,
            )
            if has_unmeasured_instances(c.measurements)
            else fill_fn(
                "not_observed_row",
                icon=status_icon("not_observed", 14),
                **_row_names(c),
            )
            for c in model.not_observed_checks
        ]
        sections.append(
            fill_fn(
                "not_observed_section",
                count=len(model.not_observed_checks),
                rows="\n".join(rows),
            )
        )
    if model.revoked_checks:
        rows = [
            render_revoked_row(
                c,
                fill_fn=fill_fn,
                status_text="已由教师撤销",
                use_attached_view=use_attached_views,
            )
            for c in model.revoked_checks
        ]
        sections.append(
            fill_fn("revoked_section", count=len(model.revoked_checks), rows="\n".join(rows))
        )
    return sections


def practice_template_fields(
    model: NormalizedReportModel,
    *,
    fill_fn: Callable[..., str],
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    diagnostics_section_html: str,
    next_tab_id: Callable[[], str],
    grouped_issues: list[NormalizedCheck] | None = None,
    use_attached_views: bool = False,
    freshly_merged_ids: frozenset[int] = frozenset(),
) -> dict[str, object]:
    """组装练习图文报告模板所需的全部占位符字典。"""
    header = model.header
    student_id = safe_clean(header.student_id, "未登记学号")
    svg = generate_phase_timeline_svg(model.phases, model.counts)
    sections = [
        _candidate_section(
            model,
            fill_fn=fill_fn,
            evidence_grid_fn=evidence_grid_fn,
            next_tab_id=next_tab_id,
            grouped_issues=grouped_issues,
            use_attached_views=use_attached_views,
            freshly_merged_ids=freshly_merged_ids,
        ),
        *_status_sections(
            model,
            fill_fn=fill_fn,
            evidence_grid_fn=evidence_grid_fn,
            next_tab_id=next_tab_id,
            use_attached_views=use_attached_views,
        ),
        diagnostics_section_html,
    ]
    return {
        "page_title": f"学生练习分析报告 - {student_id}",
        "extra_css": "",
        "report_heading": "散打学生练习分析图文报告",
        "student_label": "学员",
        "header_extra": "",
        "revision_line": f"记录版本：{format_revision_label(header.revision)}",
        "score_summary_section": "",
        "count_pills": _count_pills(model, fill_fn),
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
