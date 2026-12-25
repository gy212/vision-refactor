# -*- coding: utf-8 -*-
"""考试图文报告的成绩摘要卡、多动作分区与违规/复核区块渲染，复用共享 HTML 模板与视觉令牌。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from string import Template

from core.evaluation.rules.instance_coverage import has_unmeasured_instances
from core.reporting.html.exam_overview import (
    EXAM_EXTRA_CSS,
    opt_score_text as _opt_score,
    pts_text as _pts,
    render_action_overview_table,
    render_exam_count_pills,
    render_exam_score_card,
)
from core.reporting.html.icons import status_icon
from core.reporting.html.measurement_tabs import (
    check_has_details,
    make_tab_id_allocator,
    render_audit_block,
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
    REVIEW_LABELS,
    STATUS_STYLE,
    ActionReportSection,
    NormalizedCheck,
    NormalizedReportModel,
    PhaseTimelineItem,
    StatusCounts,
)
from core.reporting.timing_diagnostics import build_phase_timeline, phase_windows_from_shared_record

_V_STYLE = STATUS_STYLE["violation"]


def _violation_badge_html(check: NormalizedCheck) -> str:
    ded_badge = (
        f'<span class="issue-tag deduction-badge">扣 {_pts(check.applied_deduction)} 分</span>'
    )
    if check.review == "adjudicated_violation":
        rev_badge = (
            f'<span class="issue-tag tag-violation">{REVIEW_LABELS["adjudicated_violation"]}</span>'
        )
    elif check.review == "confirmed":
        rev_badge = f'<span class="issue-tag tag-confirmed">{REVIEW_LABELS["confirmed"]}</span>'
    else:
        rev_badge = '<span class="issue-tag tag-violation">机判违规</span>'
    return ded_badge + rev_badge


def _render_violation_section(
    violations: list[NormalizedCheck],
    action: str,
    *,
    fill_fn: Callable[..., str],
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    next_tab_id: Callable[[], str],
    grouped_violations: list[NormalizedCheck] | None = None,
    use_attached_views: bool = False,
    freshly_merged_ids: frozenset[int] = frozenset(),
) -> str:
    issues = (
        group_action_issues(violations, action)
        if grouped_violations is None
        else grouped_violations
    )
    if issues:
        cards = []
        for idx, check in enumerate(issues, 1):
            extras = []
            if check.evidence_refs:
                extras.append(evidence_grid_fn(check))
            mview = resolve_check_view(
                check, use_attached=use_attached_views or (id(check) in freshly_merged_ids)
            )
            if check_has_details(check, mview):
                extras.append(
                    render_issue_details(
                        check,
                        fill_fn=fill_fn,
                        next_tab_id=next_tab_id,
                        exam_mode=True,
                        view=mview,
                    )
                )
            cards.append(
                fill_fn(
                    "issue_card",
                    icon=status_icon("violation", 18),
                    index=idx,
                    segment=safe_clean(check.segment_label),
                    phase=safe_clean(check.phase_label),
                    name=safe_clean(check.name),
                    review_badge=_violation_badge_html(check),
                    standard=safe_clean(check.standard or "依考试规则标准判定"),
                    body_part=safe_clean(check.body_part),
                    reason=safe_clean(check.reason),
                    extras="".join(f"\n{block}" for block in extras),
                )
            )
        body = "\n".join(cards)
    else:
        body = (
            '      <div class="issue-card" style="text-align: center; color: var(--color-muted); padding: 20px;">\n'
            "        本动作规则检查全部通过，未发现违规扣分项。\n"
            "      </div>"
        )
    return (
        '    <section class="issues-section">\n'
        f'      <div class="section-title">违规扣分项 ({len(issues)}项)</div>\n'
        f"{body}\n"
        "    </section>"
    )


def _unable_section(
    unable: list[NormalizedCheck],
    *,
    fill_fn: Callable[..., str],
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    next_tab_id: Callable[[], str],
    use_attached_views: bool = False,
) -> str:
    rows = [
        render_incomplete_row(
            c,
            fill_fn=fill_fn,
            evidence_grid_fn=evidence_grid_fn,
            next_tab_id=next_tab_id,
            exam_mode=True,
            use_attached_view=use_attached_views,
        )
        for c in unable
    ]
    return fill_fn("incomplete_section", open="open", count=len(unable), rows="\n".join(rows))


def _passed_section(
    passed: list[NormalizedCheck],
    *,
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    next_tab_id: Callable[[], str],
    use_attached_views: bool = False,
) -> str:
    rows = []
    for c in passed:
        if has_unmeasured_instances(c.measurements):
            rows.append(
                render_unmeasured_pass_row(
                    c,
                    evidence_grid_fn=evidence_grid_fn,
                    next_tab_id=next_tab_id,
                    exam_mode=True,
                    use_attached_view=use_attached_views,
                )
            )
            continue
        badge = (
            f'<span class="issue-tag tag-adjudicated-pass">{safe_clean(c.review_display)}</span>'
            if c.review_display
            else '<div style="color: var(--color-ok);">通过</div>'
        )
        notes_html = render_audit_block(
            c,
            extra_class="row-audit-block",
            indent="              ",
            view=resolve_check_view(c, use_attached=use_attached_views),
        )
        row_style = ' style="flex-wrap: wrap;"' if notes_html else ""
        notes_suffix = f"\n{notes_html}" if notes_html else ""
        rows.append(
            f'            <li class="item-row"{row_style}>\n'
            f"              <div>{status_icon('pass', 14)} <strong>{safe_clean(c.segment_label)}/{safe_clean(c.phase_label)}</strong> · {safe_clean(c.name)}</div>\n"
            f"              <div>{badge}</div>{notes_suffix}\n"
            "            </li>"
        )
    return (
        '    <section class="not-observed-section">\n'
        "      <details>\n"
        f"        <summary>通过的检查项 ({len(passed)}项)</summary>\n"
        '        <div class="details-content">\n'
        '          <ul class="item-list">\n'
        + "\n".join(rows)
        + "\n          </ul>\n        </div>\n      </details>\n    </section>"
    )


def _revoked_section(
    revoked: list[NormalizedCheck],
    *,
    fill_fn: Callable[..., str],
    use_attached_views: bool = False,
) -> str:
    rows = [
        render_revoked_row(
            c,
            fill_fn=fill_fn,
            status_text=f"已撤销（原扣 -{_pts(c.deduction_points)}分 → 0分）",
            use_attached_view=use_attached_views,
        )
        for c in revoked
    ]
    return (
        '    <section class="revoked-section">\n'
        "      <details open>\n"
        f"        <summary>已撤销违规的检查项 ({len(revoked)}项)</summary>\n"
        '        <div class="details-content">\n'
        '          <p style="margin-bottom: 8px; color: var(--color-subtle);">说明：以下检查项原为规则初判违规，经考官复核已撤销扣分，不计入总扣分。</p>\n'
        '          <ul class="item-list">\n'
        + "\n".join(rows)
        + "\n          </ul>\n        </div>\n      </details>\n    </section>"
    )


def _render_exam_status_sections(
    unable: list[NormalizedCheck],
    passed: list[NormalizedCheck],
    revoked: list[NormalizedCheck],
    *,
    fill_fn: Callable[..., str],
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    next_tab_id: Callable[[], str],
    use_attached_views: bool = False,
) -> list[str]:
    sections: list[str] = []
    if unable:
        sections.append(
            _unable_section(
                unable,
                fill_fn=fill_fn,
                evidence_grid_fn=evidence_grid_fn,
                next_tab_id=next_tab_id,
                use_attached_views=use_attached_views,
            )
        )
    if passed:
        sections.append(
            _passed_section(
                passed,
                evidence_grid_fn=evidence_grid_fn,
                next_tab_id=next_tab_id,
                use_attached_views=use_attached_views,
            )
        )
    if revoked:
        sections.append(
            _revoked_section(revoked, fill_fn=fill_fn, use_attached_views=use_attached_views)
        )
    return sections


def _action_timeline_html(section: ActionReportSection, *, action_index: int) -> str:
    checks = list(section.checks)
    pw = phase_windows_from_shared_record(section.shared_action_record)
    phases: list[PhaseTimelineItem] = build_phase_timeline(
        section.action or "stance",
        checks,
        pw,
        issue_statuses=("violation",),
        pass_statuses=("pass",),
    )
    counts = StatusCounts(
        total_checks=len(checks),
        candidate_count=section.violation_count,
        confirmed_count=0,
        unconfirmed_count=section.violation_count,
        revoked_count=0,
        not_observed_count=section.pass_count,
        unable_count=section.unable_count,
    )
    svg = generate_phase_timeline_svg(phases, counts, id_prefix=f"action-{action_index}")
    return (
        '      <section class="timeline-section">\n'
        '        <div class="section-title">动作阶段时序流向图</div>\n'
        f"        {svg}\n"
        "      </section>"
    )


def _render_single_action_body(
    checks: list[NormalizedCheck],
    action: str,
    *,
    fill_fn: Callable[..., str],
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    next_tab_id: Callable[[], str],
    grouped_violations: list[NormalizedCheck] | None = None,
    use_attached_views: bool = False,
    freshly_merged_ids: frozenset[int] = frozenset(),
) -> list[str]:
    violations = [c for c in checks if c.status == "violation"]
    unable = [c for c in checks if c.status == "unable"]
    passed = [c for c in checks if c.status == "pass" and c.review != "revoked"]
    revoked = [c for c in checks if c.status == "pass" and c.review == "revoked"]
    return [
        _render_violation_section(
            violations,
            action,
            fill_fn=fill_fn,
            evidence_grid_fn=evidence_grid_fn,
            next_tab_id=next_tab_id,
            grouped_violations=grouped_violations,
            use_attached_views=use_attached_views,
            freshly_merged_ids=freshly_merged_ids,
        ),
        *_render_exam_status_sections(
            unable,
            passed,
            revoked,
            fill_fn=fill_fn,
            evidence_grid_fn=evidence_grid_fn,
            next_tab_id=next_tab_id,
            use_attached_views=use_attached_views,
        ),
    ]


def _render_action_section(
    idx: int,
    sec: ActionReportSection,
    *,
    fill_fn: Callable[..., str],
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    next_tab_id: Callable[[], str],
    grouped: list[NormalizedCheck] | None,
    use_attached_views: bool,
    freshly_merged_ids: frozenset[int],
) -> str:
    sim_fallback = "不可用（无法判定）" if sec.similarity_unavailable else "免模板"
    sim_str = _opt_score(sec.similarity_percent, fallback=sim_fallback)
    rule_str = _opt_score(sec.rule_percent, fallback="—")
    final_str = _opt_score(sec.final_percent, fallback="暂无法评定")
    subscores = (
        f'<span class="action-subscore-pill">动作综合分：<strong>{safe_clean(final_str)}</strong></span>'
        f'<span class="action-subscore-pill">相似度：{safe_clean(sim_str)}</span>'
        f'<span class="action-subscore-pill">规则分：{safe_clean(rule_str)}</span>'
        f'<span class="action-subscore-pill" style="color: {_V_STYLE["fg"]};">扣分：-{_pts(sec.total_deduction_points)} 分</span>'
        f'<span class="action-subscore-pill">违规 {sec.violation_count} / 通过 {sec.pass_count} / 待复核 {sec.needs_review_count}</span>'
    )
    sec_note = sec.similarity_unavailable_reason or sec.similarity_note
    sec_note_html = (
        f'      <div style="margin-bottom: 10px; font-size: 12px; color: #92400E;">'
        f"模板相似度说明：{safe_clean(sec_note)}</div>\n"
        if sec_note
        else ""
    )
    inner_blocks = [
        _action_timeline_html(sec, action_index=idx),
        *_render_single_action_body(
            list(sec.checks),
            sec.action,
            fill_fn=fill_fn,
            evidence_grid_fn=evidence_grid_fn,
            next_tab_id=next_tab_id,
            grouped_violations=grouped,
            use_attached_views=use_attached_views,
            freshly_merged_ids=freshly_merged_ids,
        ),
    ]
    if sec.timing_diagnostics:
        td_lines = "".join(
            f"\n          <div>{safe_clean(line)}</div>" for line in sec.timing_diagnostics
        )
        inner_blocks.append(
            Template(
                '    <section class="diagnostics-section">\n'
                "      <details>\n"
                "        <summary>${title} 时序与分段诊断</summary>\n"
                '        <div class="details-content">${lines}\n        </div>\n'
                "      </details>\n"
                "    </section>"
            ).substitute(title=safe_clean(sec.action_label), lines=td_lines)
        )
    return (
        f'    <section id="action-{idx}" class="action-section">\n'
        f'      <div class="action-section-header">\n'
        f'        <div class="action-section-heading">\n'
        f'          <div class="action-section-title">动作 {idx}：{safe_clean(sec.action_label)}</div>\n'
        f'          <a class="back-to-top no-print" href="#action-overview">返回总览 ↑</a>\n'
        f"        </div>\n"
        f'        <div class="action-subscores">{subscores}</div>\n'
        "      </div>\n"
        f"{sec_note_html}" + "\n".join(inner_blocks) + "\n    </section>"
    )


def render_exam_sections(
    model: NormalizedReportModel,
    *,
    fill_fn: Callable[..., str],
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    diagnostics_section_html: str,
    next_tab_id: Callable[[], str] | None = None,
    grouped_violations_by_section: Sequence[list[NormalizedCheck]] | None = None,
    use_attached_views: bool = False,
    freshly_merged_ids: frozenset[int] = frozenset(),
) -> list[str]:
    """渲染考试正文：单动作直接展开，多动作按动作分区并附子分与分段诊断。"""
    tab_id_fn = make_tab_id_allocator() if next_tab_id is None else next_tab_id
    if len(model.action_sections) <= 1:
        action = model.action_sections[0].action if model.action_sections else model.header.action
        checks = (
            list(model.action_sections[0].checks) if model.action_sections else model.all_checks
        )
        grouped = (
            grouped_violations_by_section[0]
            if grouped_violations_by_section is not None and grouped_violations_by_section
            else None
        )
        blocks = _render_single_action_body(
            checks,
            action,
            fill_fn=fill_fn,
            evidence_grid_fn=evidence_grid_fn,
            next_tab_id=tab_id_fn,
            grouped_violations=grouped,
            use_attached_views=use_attached_views,
            freshly_merged_ids=freshly_merged_ids,
        )
        blocks.append(diagnostics_section_html)
        return blocks

    blocks: list[str] = [render_action_overview_table(model.action_sections)]
    for idx, sec in enumerate(model.action_sections, 1):
        grouped = (
            grouped_violations_by_section[idx - 1]
            if grouped_violations_by_section is not None
            and idx - 1 < len(grouped_violations_by_section)
            else None
        )
        blocks.append(
            _render_action_section(
                idx,
                sec,
                fill_fn=fill_fn,
                evidence_grid_fn=evidence_grid_fn,
                next_tab_id=tab_id_fn,
                grouped=grouped,
                use_attached_views=use_attached_views,
                freshly_merged_ids=freshly_merged_ids,
            )
        )
    blocks.append(diagnostics_section_html)
    return blocks


def exam_template_fields(
    model: NormalizedReportModel,
    *,
    fill_fn: Callable[..., str],
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    diagnostics_section_html: str,
    next_tab_id: Callable[[], str] | None = None,
    grouped_violations_by_section: Sequence[list[NormalizedCheck]] | None = None,
    use_attached_views: bool = False,
    freshly_merged_ids: frozenset[int] = frozenset(),
) -> dict[str, object]:
    """组装考试图文报告模板所需的全部占位符字典。"""
    header = model.header
    student_id = safe_clean(header.student_id, "未登记学号")
    header_extra = (
        f'\n        <div class="action-info">班级：{safe_clean(header.student_class)}</div>'
        if header.student_class
        else ""
    )
    revision_line = f"考试次数：第 {header.attempt_index} 次"
    if header.exam_run_id:
        revision_line += f" · 场次：{safe_clean(header.exam_run_id)}"
    score_card = (
        render_exam_score_card(model.exam_score_summary)
        if model.exam_score_summary is not None
        else ""
    )
    timeline_section = ""
    if len(model.action_sections) <= 1:
        svg = generate_phase_timeline_svg(model.phases, model.counts)
        timeline_section = (
            "    <!-- Diagram-Design Action Phase Timeline -->\n"
            '    <section class="timeline-section">\n'
            '      <div class="section-title">动作阶段时序流向图</div>\n'
            f"      {svg}\n"
            "    </section>"
        )
    footer_id = (
        f"场次：{safe_clean(header.exam_run_id)}"
        if header.exam_run_id
        else f"第 {header.attempt_index} 次考试"
    )
    sections = render_exam_sections(
        model,
        fill_fn=fill_fn,
        evidence_grid_fn=evidence_grid_fn,
        diagnostics_section_html=diagnostics_section_html,
        next_tab_id=next_tab_id,
        grouped_violations_by_section=grouped_violations_by_section,
        use_attached_views=use_attached_views,
        freshly_merged_ids=freshly_merged_ids,
    )
    return {
        "page_title": f"散打考试评定报告 - {student_id}",
        "extra_css": EXAM_EXTRA_CSS,
        "report_heading": "散打考试评定图文报告",
        "student_label": "考生",
        "header_extra": header_extra,
        "revision_line": revision_line,
        "score_summary_section": score_card,
        "count_pills": render_exam_count_pills(model, fill_fn),
        "timeline_section": timeline_section,
        "sections": "\n".join(sections),
        "footer_id_text": footer_id,
        "footer_disclaimer": "声明：本报告依据考试规则引擎与动作相似度比对结果生成，人工复核结论以考官最终确认记录为准。",
    }
