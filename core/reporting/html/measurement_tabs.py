# -*- coding: utf-8 -*-
"""练习与考试 HTML 报告共享测量子页（纯 CSS 零脚本必要数据/详细切换）、无法判断行与撤销审计渲染。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import count

from core.reporting import measurement_display
from core.reporting.html.icons import status_icon
from core.reporting.html.sanitize import safe_clean
from core.reporting.measurement_display import CheckMeasurementView
from core.reporting.practice_types import NormalizedCheck


def make_tab_id_allocator() -> Callable[[], str]:
    """为单份报告分配确定性且全局唯一的纯 CSS tab 组名（``detail-tab-1`` 起）。"""
    seq = count(1)

    def _next_id() -> str:
        return f"detail-tab-{next(seq)}"

    return _next_id


def resolve_check_view(
    check: NormalizedCheck, *, use_attached: bool = False
) -> CheckMeasurementView:
    """按需直接复用已附着测量展示行，或重新构建检查项测量视图。"""
    if use_attached:
        return CheckMeasurementView(
            essential_lines=check.essential_lines,
            detail_lines=check.detail_lines,
            audit_lines=check.audit_lines,
        )
    return measurement_display.build_check_measurement_view(check)


def check_has_details(
    check: NormalizedCheck,
    view: CheckMeasurementView | None = None,
) -> bool:
    """判断检查项是否存在测量数据、详细依据、分阶段复核或复核日志可渲染。"""
    resolved = measurement_display.build_check_measurement_view(check) if view is None else view
    return bool(
        resolved.essential_lines or resolved.detail_lines or resolved.audit_lines or check.members
    )


def _render_structured_lines(lines: Sequence[str], *, indent: str) -> list[str]:
    rendered: list[str] = []
    total = len(lines)
    for idx, raw in enumerate(lines):
        if not raw or not raw.strip():
            continue
        if raw.startswith("  "):
            rendered.append(
                f'{indent}<div class="measure-row measure-row-nested">{safe_clean(raw.lstrip())}</div>'
            )
        elif idx + 1 < total and lines[idx + 1].startswith("  "):
            rendered.append(
                f'{indent}<div class="measure-row measure-row-group">{safe_clean(raw)}</div>'
            )
        else:
            rendered.append(f'{indent}<div class="measure-row">{safe_clean(raw)}</div>')
    return rendered


def _member_status_block(check: NormalizedCheck, *, exam_mode: bool, indent: str) -> list[str]:
    if not check.members:
        return []
    rows = [
        f'{indent}<div class="audit-log-block">',
        f'{indent}  <div class="audit-log-title">分阶段复核状态：</div>',
    ]
    for member in check.members:
        if exam_mode:
            review = member.review_display or "机判违规"
            ded = f"{member.applied_deduction:.1f}".rstrip("0").rstrip(".")
            text = f"{member.phase_label}：{review}（扣 {ded} 分）"
        else:
            review = member.review_display or "待教师复核"
            text = f"{member.phase_label}：{review}"
        rows.append(f'{indent}  <div class="measure-row">• {safe_clean(text)}</div>')
    rows.append(f"{indent}</div>")
    return rows


def render_audit_block(
    check: NormalizedCheck,
    *,
    extra_class: str = "audit-log-block",
    indent: str = "",
    view: CheckMeasurementView | None = None,
) -> str:
    """将检查项的复核历史记录格式化为转义脱敏后的 HTML 区块。"""
    resolved = measurement_display.build_check_measurement_view(check) if view is None else view
    if not resolved.audit_lines:
        return ""
    lines = [
        f'{indent}<div class="{extra_class}">',
        f'{indent}  <div class="audit-log-title">复核历史记录：</div>',
        *(
            f'{indent}  <div class="measure-row">• {safe_clean(line)}</div>'
            for line in resolved.audit_lines
        ),
        f"{indent}</div>",
    ]
    return "\n".join(lines)


def render_measurement_tabs(
    check: NormalizedCheck,
    *,
    tab_group: str,
    exam_mode: bool = False,
    indent: str = "            ",
    view: CheckMeasurementView | None = None,
) -> str:
    """渲染纯 CSS 零脚本「必要数据 | 详细」双子页切换面板。"""
    resolved = measurement_display.build_check_measurement_view(check) if view is None else view
    row_indent = f"{indent}      "
    if resolved.essential_lines:
        essential_rows = _render_structured_lines(resolved.essential_lines, indent=row_indent)
    elif check.status == "unable":
        essential_rows = [
            f'{row_indent}<div class="measure-row measure-note">未采集到有效物理测量值（详见无法判断原因）</div>'
        ]
    else:
        essential_rows = [
            f'{row_indent}<div class="measure-row measure-note">未记录物理测量值（详见「详细」子页）</div>'
        ]

    detail_rows = _render_structured_lines(resolved.detail_lines, indent=row_indent)
    detail_rows.extend(_member_status_block(check, exam_mode=exam_mode, indent=row_indent))
    audit_html = render_audit_block(check, indent=row_indent, view=resolved)
    if audit_html:
        detail_rows.append(audit_html)
    if not detail_rows:
        detail_rows.append(
            f'{row_indent}<div class="measure-row measure-note">暂无额外详细数据</div>'
        )

    safe_group = safe_clean(tab_group)
    lines = [
        f'{indent}<div class="measurement-tabs">',
        f'{indent}  <input class="tab-radio tab-radio-essential" type="radio" name="{safe_group}" id="{safe_group}-essential" checked>',
        f'{indent}  <label class="tab-label" for="{safe_group}-essential">必要数据</label>',
        f'{indent}  <input class="tab-radio tab-radio-detail" type="radio" name="{safe_group}" id="{safe_group}-detail">',
        f'{indent}  <label class="tab-label" for="{safe_group}-detail">详细</label>',
        f'{indent}  <div class="tab-panels">',
        f'{indent}    <div class="tab-panel tab-panel-essential" data-print-title="必要数据">',
        *essential_rows,
        f"{indent}    </div>",
        f'{indent}    <div class="tab-panel tab-panel-detail" data-print-title="详细">',
        *detail_rows,
        f"{indent}    </div>",
        f"{indent}  </div>",
        f"{indent}</div>",
    ]
    return "\n".join(lines)


def render_issue_details(
    check: NormalizedCheck,
    *,
    fill_fn: Callable[..., str],
    next_tab_id: Callable[[], str],
    exam_mode: bool = False,
    view: CheckMeasurementView | None = None,
) -> str:
    """用共享 ``issue_details.html`` 外壳渲染内嵌纯 CSS「必要数据 | 详细」子页。"""
    tabs_html = render_measurement_tabs(
        check,
        tab_group=next_tab_id(),
        exam_mode=exam_mode,
        indent="            ",
        view=view,
    )
    return fill_fn("issue_details", tabs=tabs_html)


def render_incomplete_row(
    check: NormalizedCheck,
    *,
    fill_fn: Callable[..., str],
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    next_tab_id: Callable[[], str],
    exam_mode: bool = False,
    use_attached_view: bool = False,
) -> str:
    """渲染压平后的单层「暂无法判断」条目：标题、状态、标准、具体原因、截图及直接内嵌测量子页。"""
    view = resolve_check_view(check, use_attached=use_attached_view)
    status_html = f'<span class="issue-tag tag-unable">{safe_clean(check.status_display)}</span>'
    if exam_mode and check.needs_review:
        status_html += '<span class="issue-tag tag-review-needed">待复核</span>'
    standard_block = (
        f'\n              <div class="incomplete-standard"><strong>标准：</strong>{safe_clean(check.standard)}</div>'
        if check.standard.strip()
        else ""
    )
    extra_blocks: list[str] = []
    if check.evidence_refs:
        extra_blocks.append(evidence_grid_fn(check))
    if check_has_details(check, view):
        extra_blocks.append(
            render_measurement_tabs(
                check,
                tab_group=next_tab_id(),
                exam_mode=exam_mode,
                indent="              ",
                view=view,
            )
        )
    return fill_fn(
        "incomplete_row",
        icon=status_icon("unable", 14),
        segment=safe_clean(check.segment_label),
        phase=safe_clean(check.phase_label),
        name=safe_clean(check.name),
        body_part=safe_clean(check.body_part),
        status=status_html,
        standard_block=standard_block,
        reason=safe_clean(check.reason),
        extras="".join(f"\n{block}" for block in extra_blocks),
    )


def render_unmeasured_pass_row(
    check: NormalizedCheck,
    *,
    evidence_grid_fn: Callable[[NormalizedCheck], str],
    next_tab_id: Callable[[], str],
    exam_mode: bool = False,
    use_attached_view: bool = False,
) -> str:
    """渲染含缺测轮次的未见异常/通过检查项，展示实测与缺测依据、诊断图及测量子页。"""
    view = resolve_check_view(check, use_attached=use_attached_view)
    icon_name = "pass" if exam_mode else "not_observed"
    if exam_mode and check.review_display:
        badge = f'<span class="issue-tag tag-adjudicated-pass">{safe_clean(check.review_display)}</span>'
    elif exam_mode:
        badge = '<div style="color: var(--color-ok);">通过</div>'
    else:
        badge = '<div style="color: var(--color-ok);">已检查未发现</div>'
    extra_blocks: list[str] = []
    if check.evidence_refs:
        extra_blocks.append(evidence_grid_fn(check))
    if check_has_details(check, view):
        extra_blocks.append(
            render_measurement_tabs(
                check,
                tab_group=next_tab_id(),
                exam_mode=exam_mode,
                indent="              ",
                view=view,
            )
        )
    extras = "".join(f"\n{block}" for block in extra_blocks)
    return (
        '            <li class="item-row incomplete-row">\n'
        '              <div class="incomplete-head">\n'
        f"                <div>{status_icon(icon_name, 14)} <strong>{safe_clean(check.segment_label)}/{safe_clean(check.phase_label)}</strong> · {safe_clean(check.name)}</div>\n"
        f'                <div class="incomplete-status">{badge}</div>\n'
        "              </div>\n"
        f'              <div class="incomplete-reason">依据：{safe_clean(check.reason)}</div>{extras}\n'
        "            </li>"
    )


def render_revoked_row(
    check: NormalizedCheck,
    *,
    fill_fn: Callable[..., str],
    status_text: str,
    use_attached_view: bool = False,
) -> str:
    """渲染练习与考试共用的「已撤销」检查项行，并还原格式化复核历史记录。"""
    view = resolve_check_view(check, use_attached=use_attached_view)
    audit_html = render_audit_block(
        check, extra_class="row-audit-block", indent="              ", view=view
    )
    extras = f"\n{audit_html}" if audit_html else ""
    return fill_fn(
        "revoked_row",
        icon=status_icon("revoked", 14),
        segment=safe_clean(check.segment_label),
        phase=safe_clean(check.phase_label),
        name=safe_clean(check.name),
        status_text=safe_clean(status_text),
        extras=extras,
    )
