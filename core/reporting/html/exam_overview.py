# -*- coding: utf-8 -*-
"""考试图文报告的顶部成绩摘要卡、统计徽章、多动作总览表与专用样式表。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math

from core.reporting.html.icons import status_icon
from core.reporting.html.sanitize import safe_clean
from core.reporting.practice_types import (
    STATUS_STYLE,
    ActionReportSection,
    ExamScoreSummary,
    NormalizedReportModel,
)

_V_STYLE = STATUS_STYLE["violation"]
_P_STYLE = STATUS_STYLE["pass"]
_U_STYLE = STATUS_STYLE["unable"]

EXAM_EXTRA_CSS = (
    "    html { scroll-behavior: smooth; }\n"
    f"    .pill-violation {{ background: {_V_STYLE['bg']}; border-color: {_V_STYLE['border']}; color: {_V_STYLE['fg']}; }}\n"
    f"    .pill-pass {{ background: {_P_STYLE['bg']}; border-color: {_P_STYLE['border']}; color: {_P_STYLE['fg']}; }}\n"
    "    .pill-review { background: #FEF3C7; border-color: #FED7AA; color: #92400E; }\n"
    "    .exam-score-card { background: #F8FAFC; border: 1px solid var(--color-border); border-radius: 8px; padding: 16px 20px; margin-bottom: 16px; }\n"
    "    .exam-score-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }\n"
    "    .exam-score-title { font-size: 15px; font-weight: 700; color: var(--color-ink); }\n"
    "    .exam-mode-tag { font-size: 12px; font-weight: 600; padding: 2px 10px; border-radius: 4px; background: var(--color-primary-bg); color: var(--color-primary); border: 1px solid #BFDBFE; }\n"
    "    .exam-score-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }\n"
    "    .exam-metric { background: #FFFFFF; border: 1px solid var(--color-border); border-radius: 6px; padding: 10px 12px; }\n"
    "    .exam-metric-label { font-size: 12px; color: var(--color-subtle); }\n"
    "    .exam-metric-value { font-size: 18px; font-weight: 700; color: var(--color-ink); margin-top: 2px; }\n"
    f"    .exam-metric-deduction {{ color: {_V_STYLE['fg']}; }}\n"
    "    .action-overview-section { background: #FFFFFF; border: 1px solid var(--color-border); border-radius: 8px; padding: 16px 18px; margin-bottom: 22px; scroll-margin-top: 16px; }\n"
    "    .action-overview-wrap { overflow-x: auto; }\n"
    "    .action-overview-table { width: 100%; border-collapse: collapse; font-size: 13px; }\n"
    "    .action-overview-table th, .action-overview-table td { padding: 8px 10px; border-bottom: 1px solid #E5E7EB; text-align: right; white-space: nowrap; }\n"
    "    .action-overview-table th { font-size: 12px; font-weight: 600; color: var(--color-subtle); background: #F8FAFC; }\n"
    "    .action-overview-table th:first-child, .action-overview-table td:first-child { text-align: left; }\n"
    "    .action-overview-table tbody tr:hover { background: #F8FAFC; }\n"
    "    .action-overview-table tbody tr:last-child td { border-bottom: none; }\n"
    "    .action-jump-link { color: var(--color-primary); font-weight: 600; text-decoration: none; }\n"
    "    .action-jump-link:hover, .action-jump-link:focus-visible { text-decoration: underline; }\n"
    f"    .overview-deduction {{ color: {_V_STYLE['fg']}; font-weight: 600; }}\n"
    f"    .overview-violation {{ color: {_V_STYLE['fg']}; font-weight: 600; }}\n"
    f"    .overview-pass {{ color: {_P_STYLE['fg']}; font-weight: 600; }}\n"
    "    .overview-review { color: #92400E; font-weight: 600; }\n"
    "    .action-section { border: 1px solid var(--color-border); border-radius: 8px; padding: 18px; margin-bottom: 22px; background: #FAFBFD; scroll-margin-top: 16px; }\n"
    "    .action-section-header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; padding-bottom: 12px; margin-bottom: 14px; border-bottom: 1px solid var(--color-border); }\n"
    "    .action-section-heading { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }\n"
    "    .action-section-title { font-size: 16px; font-weight: 700; color: var(--color-ink); }\n"
    "    .back-to-top { font-size: 12px; color: var(--color-subtle); text-decoration: none; padding: 2px 8px; border-radius: 4px; border: 1px solid var(--color-border); background: #FFFFFF; }\n"
    "    .back-to-top:hover, .back-to-top:focus-visible { color: var(--color-primary); border-color: #BFDBFE; background: var(--color-primary-bg); }\n"
    "    .action-subscores { display: flex; gap: 8px; flex-wrap: wrap; font-size: 12px; }\n"
    "    .action-subscore-pill { background: #FFFFFF; border: 1px solid var(--color-border); border-radius: 4px; padding: 3px 8px; color: var(--color-ink); }\n"
    f"    .deduction-badge {{ background: {_V_STYLE['bg']}; color: {_V_STYLE['fg']}; border: 1px solid {_V_STYLE['border']}; margin-right: 6px; }}\n"
    f"    .tag-violation {{ background: {_V_STYLE['bg']}; color: {_V_STYLE['fg']}; border: 1px solid {_V_STYLE['border']}; }}\n"
    f"    .tag-adjudicated-pass {{ background: {_P_STYLE['bg']}; color: {_P_STYLE['fg']}; border: 1px solid {_P_STYLE['border']}; }}\n"
    "    .tag-review-needed { background: #FEF3C7; color: #92400E; border: 1px solid #FED7AA; margin-left: 6px; }\n"
)


def pts_text(points: float) -> str:
    """格式化扣分点数，去掉冗余尾随零。"""
    return f"{points:.1f}".rstrip("0").rstrip(".")


def opt_score_text(score: float | None, *, fallback: str) -> str:
    """格式化可选百分制分值，缺省时返回中文兜底文案。"""
    return fallback if score is None else f"{score:.1f} 分"


def render_exam_score_card(summary: ExamScoreSummary) -> str:
    """渲染考试顶部成绩摘要卡（聚焦四项核心分值，状态计数收敛至下方徽章栏）。"""
    sim_fallback = "不可用（无法判定）" if summary.similarity_unavailable else "免模板（不计）"
    sim_str = opt_score_text(summary.similarity_percent, fallback=sim_fallback)
    rule_str = opt_score_text(summary.rule_percent, fallback="—")
    combined_str = (
        "暂无法评定" if summary.combined_percent is None else f"{summary.combined_percent} 分"
    )
    weight_tag = ""
    if summary.scoring_mode == "hybrid":
        sim_w, rule_w = summary.similarity_weight, summary.rule_weight
        total_w = sim_w + rule_w
        if total_w > 0.0 and not math.isclose(total_w, 1.0, rel_tol=0.0, abs_tol=1e-6):
            sim_w, rule_w = sim_w / total_w, rule_w / total_w
        weight_tag = (
            f' <span class="exam-mode-tag">权重 相似度 {sim_w:.0%} / 规则 {rule_w:.0%}</span>'
        )
    note_text = summary.similarity_unavailable_reason or summary.similarity_note
    note_html = (
        f'      <div style="margin-top: 10px; font-size: 12px; color: #92400E;">'
        f"模板相似度说明：{safe_clean(note_text)}</div>\n"
        if note_text
        else ""
    )
    return (
        '    <section class="exam-score-card">\n'
        '      <div class="exam-score-head">\n'
        '        <div class="exam-score-title">考试成绩与规则统计摘要</div>\n'
        f'        <div><span class="exam-mode-tag">{safe_clean(summary.scoring_mode_label)}</span>{weight_tag}</div>\n'
        "      </div>\n"
        '      <div class="exam-score-grid">\n'
        f'        <div class="exam-metric"><div class="exam-metric-label">综合得分</div><div class="exam-metric-value">{safe_clean(combined_str)}</div></div>\n'
        f'        <div class="exam-metric"><div class="exam-metric-label">模板相似度分</div><div class="exam-metric-value">{safe_clean(sim_str)}</div></div>\n'
        f'        <div class="exam-metric"><div class="exam-metric-label">规则规范分</div><div class="exam-metric-value">{safe_clean(rule_str)}</div></div>\n'
        f'        <div class="exam-metric"><div class="exam-metric-label">规则总扣分</div><div class="exam-metric-value exam-metric-deduction">-{pts_text(summary.total_deduction_points)} 分</div></div>\n'
        "      </div>\n"
        f"{note_html}"
        "    </section>\n"
    )


def render_exam_count_pills(model: NormalizedReportModel, fill_fn: Callable[..., str]) -> str:
    """渲染考试三态与复核数量统计徽章（全报告唯一汇总计数区）。"""
    counts = model.counts
    pills = [
        (
            "count-pill pill-violation",
            f"{status_icon('violation', 16)} 违规扣分：<strong>{counts.candidate_count}</strong>项",
        ),
        (
            "count-pill pill-pass",
            f"{status_icon('pass', 16)} 通过：<strong>{counts.not_observed_count}</strong>项",
        ),
        (
            "count-pill pill-unable",
            f"{status_icon('unable', 16)} 暂无法判断：<strong>{counts.unable_count}</strong>项",
        ),
    ]
    lines = [fill_fn("count_pill", css_class=cls, content=content) for cls, content in pills]
    if counts.revoked_count > 0:
        lines.append(
            fill_fn(
                "count_pill",
                css_class="count-pill pill-revoked",
                content=f"{status_icon('revoked', 16)} 已撤销违规：<strong>{counts.revoked_count}</strong>项",
            )
        )
    review_count = (
        model.exam_score_summary.needs_review_count if model.exam_score_summary is not None else 0
    )
    if review_count > 0:
        lines.append(
            fill_fn(
                "count_pill",
                css_class="count-pill pill-review",
                content=f"待复核：<strong>{review_count}</strong>项",
            )
        )
    lines.append(
        fill_fn(
            "count_pill",
            css_class="count-pill",
            content=f"检查项总计：<strong>{counts.total_checks}</strong>项 (守恒)",
        )
    )
    return "\n".join(lines)


def render_action_overview_table(sections: Sequence[ActionReportSection]) -> str:
    """渲染多动作考试顶部总览索引表，每行可一键跳转至对应动作分区。"""
    rows: list[str] = []
    for idx, sec in enumerate(sections, 1):
        sim_fallback = "不可用（无法判定）" if sec.similarity_unavailable else "免模板"
        sim_str = opt_score_text(sec.similarity_percent, fallback=sim_fallback)
        rule_str = opt_score_text(sec.rule_percent, fallback="—")
        final_str = opt_score_text(sec.final_percent, fallback="暂无法评定")
        ded_cls = ' class="overview-deduction"' if sec.total_deduction_points > 0 else ""
        viol_cls = ' class="overview-violation"' if sec.violation_count > 0 else ""
        pass_cls = ' class="overview-pass"' if sec.pass_count > 0 else ""
        rev_cls = ' class="overview-review"' if sec.needs_review_count > 0 else ""
        rows.append(
            "            <tr>\n"
            f'              <td><a class="action-jump-link" href="#action-{idx}">动作 {idx}：{safe_clean(sec.action_label)}</a></td>\n'
            f"              <td><strong>{safe_clean(final_str)}</strong></td>\n"
            f"              <td>{safe_clean(sim_str)}</td>\n"
            f"              <td>{safe_clean(rule_str)}</td>\n"
            f"              <td{ded_cls}>-{pts_text(sec.total_deduction_points)} 分</td>\n"
            f"              <td{viol_cls}>{sec.violation_count}</td>\n"
            f"              <td{pass_cls}>{sec.pass_count}</td>\n"
            f"              <td{rev_cls}>{sec.needs_review_count}</td>\n"
            "            </tr>"
        )
    return (
        '    <section id="action-overview" class="action-overview-section" aria-label="各动作评定总览">\n'
        '      <div class="section-title">各动作评定总览（点击动作跳转详情）</div>\n'
        '      <div class="action-overview-wrap">\n'
        '        <table class="action-overview-table">\n'
        "          <thead>\n"
        "            <tr>\n"
        "              <th>动作</th>\n"
        "              <th>综合分</th>\n"
        "              <th>相似度分</th>\n"
        "              <th>规则分</th>\n"
        "              <th>扣分</th>\n"
        "              <th>违规</th>\n"
        "              <th>通过</th>\n"
        "              <th>待复核</th>\n"
        "            </tr>\n"
        "          </thead>\n"
        "          <tbody>\n" + "\n".join(rows) + "\n          </tbody>\n"
        "        </table>\n"
        "      </div>\n"
        "    </section>"
    )
