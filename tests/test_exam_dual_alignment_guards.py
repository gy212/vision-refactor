# -*- coding: utf-8 -*-
"""双摄对齐深水护栏回归：长起始护位/互补遮挡、单侧逐次保护与未对齐报告/持久化链路。"""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from apps.tk.controllers.exam_display import format_score_table_row
from core.evaluation import (
    ActionTemplateBinding,
    ExamScoringConfig,
    match_video_windows,
    recalculate_exam_scores,
    score_exam,
    score_exam_pools,
)
from core.pose.extract import pose_cache
from core.recording.steps import result_payload
from core.reporting import build_exam_report_model, render_exam_html, render_report_text
from core.workflows import ExamCandidate, ExamResultRow, ExamScorebook
from core.workflows.exam.persistence import load_exam_session
from core.workflows.exam.review_recalc import apply_row_review_override
from core.workflows.exam.registry import apply_segment_update
from tests.test_exam_dual_alignment import (
    _combo_punch_clip,
    _expected_dtw_score,
    _inject_pose_cache,
    _punch_clip,
    _save_tpl,
)
from tests.test_exam_pool_scoring import _synth_side_punch_clip


def _corrupt_es(
    *,
    mode: str = "template_only",
    unavail: object = True,
    reason: str = "伪造",
    act_unavail: object | None = None,
    act_reason: str | None = None,
    act_score: float | None = None,
) -> dict[str, object]:
    return {
        "status": "completed",
        "result": {
            "exam_scoring": {
                "scoring_mode": mode,
                "similarity_unavailable": unavail,
                "similarity_unavailable_reason": reason,
                "combined_score": None,
                "combined_percent": None,
                "actions": [
                    {
                        "action": "front_straight",
                        "stance": "left",
                        "final_score": act_score,
                        "similarity_score": act_score,
                        "similarity_unavailable": unavail if act_unavail is None else act_unavail,
                        "similarity_unavailable_reason": (
                            reason if act_reason is None else act_reason
                        ),
                        "checks": [],
                    }
                ],
            }
        },
    }


def _stance_clip(fps: float = 30.0, duration_s: float = 2.0) -> np.ndarray:
    """静态实战式轨迹（全程保持稳定护位，无动态出拳脉冲）。"""
    base = _punch_clip("front", fps=fps, duration_s=duration_s)[:1]
    return np.repeat(base, int(round(fps * duration_s)), axis=0)


def test_long_leading_guard_and_complementary_occlusion_cannot_fuse_cross_round_100(
    tmp_path: Path,
) -> None:
    """[P0-1] 长起始护位造成原始 DTW 重叠及互补遮挡无同时检出时，严禁跨轮合成满分；保留同轮对照。"""
    f_good = _punch_clip("front")
    s_good = _punch_clip("side")
    s_dev = _punch_clip("side", deviated=True)
    f_guard = np.repeat(f_good[:1], 60, axis=0)
    s_guard = np.repeat(s_good[:1], 60, axis=0)

    # 给两面模板各加 60 帧起始护位
    f_tpl, q_f = _save_tpl(tmp_path / "lg_f.npz", np.concatenate([f_guard, f_good]), view="front")
    s_tpl, q_s = _save_tpl(tmp_path / "lg_s.npz", np.concatenate([s_guard, s_good]), view="side")

    # 学员连续两轮（每轮 60 帧）：第 1 轮正面仅深度变化（平面保持护位）、侧面命中；第 2 轮正面命中、侧面偏离
    front_seq = np.concatenate([f_guard, f_good])
    side_seq = np.concatenate([s_good, s_dev])
    r1_dual = 0.5 * (
        _expected_dtw_score(q_f, front_seq[:60]) + _expected_dtw_score(q_s, side_seq[:60])
    )
    r2_dual = 0.5 * (
        _expected_dtw_score(q_f, front_seq[60:]) + _expected_dtw_score(q_s, side_seq[60:])
    )
    expected_best = max(r1_dual, r2_dual)
    assert r1_dual > r2_dual and expected_best < 0.995

    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )
    f_vid, s_vid = tmp_path / "lg_front.mp4", tmp_path / "lg_side.mp4"
    with pose_cache():
        _inject_pose_cache(f_vid, front_seq)
        _inject_pose_cache(s_vid, side_seq)
        res = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())

    assert res.combined_percent is not None and res.combined_percent < 100
    assert res.combined_score == pytest.approx(expected_best, abs=1e-4)
    assert res.front_segment is not None and res.front_segment[1] <= 59
    assert res.side_segment is not None and res.side_segment[1] <= 59
    assert res.exam_scoring is not None
    act = res.exam_scoring["actions"][0]
    align = act["dual_alignment"]
    assert align["status"] == "realigned"
    assert align["same_instance"] is True and align["conflict"] is True
    assert align["front"]["independent_segment"] == [0, 105]
    assert align["side"]["independent_segment"] == [0, 45]
    assert "动作阶段不相交" in act["alignment_note"]

    # 互补遮挡：正面仅第 0 帧与 60..119 帧检出，侧面仅 1..59 帧检出，两路零帧同时检出 -> 无法判定
    det_f = np.zeros(120, dtype=bool)
    det_f[0] = True
    det_f[60:] = True
    det_s = np.zeros(120, dtype=bool)
    det_s[1:60] = True
    with pose_cache():
        _inject_pose_cache(f_vid, front_seq, detected=det_f)
        _inject_pose_cache(s_vid, side_seq, detected=det_s)
        res_occ = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
    assert res_occ.combined_score is None and res_occ.combined_percent is None
    assert res_occ.exam_scoring is not None
    assert res_occ.exam_scoring["similarity_unavailable"] is True
    assert res_occ.exam_scoring["actions"][0]["dual_alignment"]["same_instance"] is False

    # 同轮奇偶帧交替互补遮挡（原始区间与核心阶段均重合，但共同检出率为 0%）-> 无法判定
    even_det = (np.arange(60) % 2) == 0
    odd_det = ~even_det
    with pose_cache():
        _inject_pose_cache(f_vid, f_good, detected=even_det)
        _inject_pose_cache(s_vid, s_good, detected=odd_det)
        res_alt = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
    assert res_alt.combined_score is None and res_alt.combined_percent is None
    assert res_alt.exam_scoring is not None
    assert res_alt.exam_scoring["similarity_unavailable"] is True
    alt_reason = res_alt.exam_scoring["similarity_unavailable_reason"]
    assert any(k in alt_reason for k in ("检出", "有效姿态", "覆盖"))

    # 异帧率（30 vs 60 fps）长起始护位：跨轮仍禁止拼满分，同轮仍得 100
    s_good60 = _punch_clip("side", fps=60.0)
    s_dev60 = _punch_clip("side", fps=60.0, deviated=True)
    s_guard60 = np.repeat(s_good60[:1], 120, axis=0)
    s_tpl60, _ = _save_tpl(
        tmp_path / "lg_s60.npz", np.concatenate([s_guard60, s_good60]), view="side", fps=60.0
    )
    cfg_fps = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl60)},
    )
    with pose_cache():
        _inject_pose_cache(f_vid, front_seq, fps=30.0)
        _inject_pose_cache(s_vid, np.concatenate([s_good60, s_dev60]), fps=60.0)
        res_fps = score_exam(f_vid, s_vid, cfg_fps, parallel=False, stop_evt=Event())
    assert res_fps.combined_percent is not None and res_fps.combined_percent < 100
    assert res_fps.front_segment is not None and res_fps.front_segment[1] <= 59
    assert res_fps.side_segment is not None and res_fps.side_segment[1] <= 119

    # 正向对照：同一轮中正面带 60 帧护位模板、侧面为裁剪核心模板 [12:48]，端点不同但核心同轮 -> 仍 100
    s_crop_tpl, _ = _save_tpl(tmp_path / "crop_s.npz", s_good[12:48], view="side")
    cfg_pos = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_crop_tpl)},
    )
    with pose_cache():
        _inject_pose_cache(f_vid, f_good)
        _inject_pose_cache(s_vid, s_good)
        res_pos = score_exam(f_vid, s_vid, cfg_pos, parallel=False, stop_evt=Event())
    assert res_pos.combined_percent == 100
    assert res_pos.front_segment != res_pos.side_segment
    assert res_pos.exam_scoring is not None
    assert res_pos.exam_scoring["actions"][0]["dual_alignment"]["status"] == "agreed"


def test_static_stance_preserves_static_semantics_and_blocks_complementary_occlusion(
    tmp_path: Path,
) -> None:
    """[P0-1] 静态实战式保留静态语义（无运动脉冲仍正常 100 分），同时拦截互补遮挡。"""
    clip = _stance_clip()
    f_tpl, _ = _save_tpl(tmp_path / "st_f.npz", clip, view="front")
    s_tpl, _ = _save_tpl(tmp_path / "st_s.npz", clip, view="side")
    cfg = ExamScoringConfig(
        actions=("stance",),
        scoring_mode="template_only",
        templates={"stance": ActionTemplateBinding("stance", f_tpl, s_tpl)},
    )
    f_vid, s_vid = tmp_path / "st_front.mp4", tmp_path / "st_side.mp4"

    with pose_cache():
        _inject_pose_cache(f_vid, clip)
        _inject_pose_cache(s_vid, clip)
        res_ok = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
    assert res_ok.combined_percent == 100
    assert res_ok.exam_scoring is not None
    assert res_ok.exam_scoring["actions"][0]["dual_alignment"]["status"] == "agreed"

    det_f = np.zeros(len(clip), dtype=bool)
    det_f[:30] = True
    det_s = ~det_f
    with pose_cache():
        _inject_pose_cache(f_vid, clip, detected=det_f)
        _inject_pose_cache(s_vid, clip, detected=det_s)
        res_occ = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
    assert res_occ.combined_score is None and res_occ.combined_percent is None
    assert res_occ.exam_scoring is not None
    assert res_occ.exam_scoring["similarity_unavailable"] is True

    # 静态动作奇偶交替（单侧各 50% 达标，但同时检出率 0%）专门命中共同检出护栏
    even_st = (np.arange(len(clip)) % 2) == 0
    odd_st = ~even_st
    with pose_cache():
        _inject_pose_cache(f_vid, clip, detected=even_st)
        _inject_pose_cache(s_vid, clip, detected=odd_st)
        res_alt_st = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
    assert res_alt_st.combined_score is None and res_alt_st.combined_percent is None
    assert res_alt_st.exam_scoring is not None
    alt_st_reason = res_alt_st.exam_scoring["similarity_unavailable_reason"]
    assert any(k in alt_st_reason for k in ("同时有效人体检出", "覆盖", "有效姿态"))


def test_one_sided_step_combo_repetitions_are_never_overwritten_by_truncated_partner(
    tmp_path: Path,
) -> None:
    """[P0-2] 一路完整切出逐次组合拳、另一路仅留开头 25 帧时，严禁覆盖已测侧逐次均分与选段。"""
    combo_full = _synth_side_punch_clip((1.5, 3.5), seconds=6.0)
    f_tpl, _ = _save_tpl(tmp_path / "上步前后手直拳组合_正面.npz", combo_full[40:75], view="front")
    s_tpl, _ = _save_tpl(tmp_path / "上步前后手直拳组合_侧面.npz", combo_full[40:75], view="side")
    f_vid, s_vid = tmp_path / "combo_f.mp4", tmp_path / "combo_s.mp4"

    # 1. template_only：侧面完整 180 帧、正面仅开头 25 帧
    cfg_tpl = ExamScoringConfig(
        actions=("step_straight_combo",),
        scoring_mode="template_only",
        templates={
            "step_straight_combo": ActionTemplateBinding("step_straight_combo", f_tpl, s_tpl)
        },
    )
    with pose_cache():
        _inject_pose_cache(f_vid, combo_full[:25])
        _inject_pose_cache(s_vid, combo_full)
        res_tpl = score_exam(f_vid, s_vid, cfg_tpl, parallel=False, stop_evt=Event())

    assert res_tpl.side_score == pytest.approx(1.0)
    assert res_tpl.combined_score is None and res_tpl.combined_percent is None
    assert res_tpl.exam_scoring is not None
    assert res_tpl.exam_scoring["similarity_unavailable"] is True
    act_tpl = res_tpl.exam_scoring["actions"][0]
    reps = act_tpl["repetitions"]
    assert len(reps) == 2
    assert act_tpl["side_score"] == pytest.approx(sum(r["score"] for r in reps) / len(reps))
    assert act_tpl["side_segment"] == (reps[0]["start"], reps[-1]["end"])
    assert res_tpl.side_segment == act_tpl["side_segment"]
    assert act_tpl["dual_alignment"]["same_instance"] is False
    assert "未覆盖任何一次动作实例" in act_tpl["alignment_note"]

    # 2. hybrid 模式：同样保留侧面 1.0 逐次均分与区间，综合分走已测规则暂定分且标待复核
    cfg_hyb = ExamScoringConfig(
        actions=("step_straight_combo",),
        scoring_mode="hybrid",
        templates={
            "step_straight_combo": ActionTemplateBinding("step_straight_combo", f_tpl, s_tpl)
        },
    )
    with pose_cache():
        _inject_pose_cache(f_vid, combo_full[:25])
        _inject_pose_cache(s_vid, combo_full)
        res_hyb = score_exam(f_vid, s_vid, cfg_hyb, parallel=False, stop_evt=Event())

    assert res_hyb.side_score == pytest.approx(1.0)
    assert res_hyb.side_segment == (reps[0]["start"], reps[-1]["end"])
    assert res_hyb.exam_scoring is not None
    assert res_hyb.exam_scoring["similarity_unavailable"] is True
    assert res_hyb.exam_scoring["template_needs_review"] is True
    assert res_hyb.exam_scoring["similarity_score"] is None
    assert res_hyb.combined_score == pytest.approx(res_hyb.exam_scoring["rule_score"])

    # 3. score_exam_pools 入口：同样保留侧面 1.0 与区间，不输出伪造 94 分
    with pose_cache():
        _inject_pose_cache(f_vid, combo_full[:25])
        _inject_pose_cache(s_vid, combo_full)
        res_pool = score_exam_pools(
            [f_tpl],
            [s_tpl],
            f_vid,
            s_vid,
            compare_windows=match_video_windows,
            parallel=False,
            stop_evt=Event(),
        )
    assert res_pool.side_score == pytest.approx(1.0)
    assert res_pool.side_segment == (reps[0]["start"], reps[-1]["end"])
    assert res_pool.combined_score is None and res_pool.combined_percent is None

    # 4. 正向对照：两机位均完整 180 帧仍得 100 分
    with pose_cache():
        _inject_pose_cache(f_vid, combo_full)
        _inject_pose_cache(s_vid, combo_full)
        res_full = score_exam(f_vid, s_vid, cfg_tpl, parallel=False, stop_evt=Event())
    assert res_full.combined_percent == 100
    assert res_full.front_score == pytest.approx(1.0)
    assert res_full.side_score == pytest.approx(1.0)


def test_unaligned_vs_genuine_low_score_reporting_recalc_and_persistence(tmp_path: Path) -> None:
    """[P1-1] 未对齐与真实低分彻底分离：验证模型/文本/HTML 展示双侧时段与原因、复核重算及持久化恢复。"""
    f_good, s_good = _punch_clip("front"), _punch_clip("side")
    f_tpl, _ = _save_tpl(tmp_path / "u_f.npz", f_good, view="front")
    s_tpl, _ = _save_tpl(tmp_path / "u_s.npz", s_good, view="side")
    f_seq = np.concatenate([f_good, f_good])
    s_seq = np.concatenate([s_good, s_good])
    det_f = np.zeros(120, dtype=bool)
    det_f[:60] = True
    det_s = np.zeros(120, dtype=bool)
    det_s[60:] = True

    cfg_tpl = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )
    f_vid, s_vid = tmp_path / "p11_f.mp4", tmp_path / "p11_s.mp4"
    with pose_cache():
        _inject_pose_cache(f_vid, f_seq, detected=det_f)
        _inject_pose_cache(s_vid, s_seq, detected=det_s)
        res = score_exam(f_vid, s_vid, cfg_tpl, parallel=False, stop_evt=Event())

    assert res.combined_score is None and res.combined_percent is None
    assert res.exam_scoring is not None
    es = res.exam_scoring
    assert es["similarity_unavailable"] is True
    assert es["template_needs_review"] is True

    # 1. 共享报告模型、纯文本与 HTML 均展示失败原因与双侧时段，绝不展示“评定完成（综合得分 0 分）”
    model = build_exam_report_model(es, student_id="S001", student_name="张三")
    assert model.exam_score_summary is not None
    assert model.exam_score_summary.combined_percent is None
    assert model.exam_score_summary.similarity_unavailable is True
    assert "0 分" not in model.headline.title
    assert "无法评定" in model.headline.title
    assert model.headline.status_tone == "unable"
    assert "0.00–" in model.exam_score_summary.similarity_unavailable_reason
    assert "侧面" in model.exam_score_summary.similarity_unavailable_reason

    txt = render_report_text(model)
    assert "综合得分：暂无法评定" in txt
    assert "相似度分：不可用（无法判定）" in txt
    assert "模板相似度说明：" in txt
    assert "0.00–" in txt and "侧面" in txt
    assert "综合得分：0 分" not in txt

    html = render_exam_html(model)
    assert "暂无法评定" in html
    assert "无法判定" in html
    assert "模板相似度说明：" in html
    assert "0.00–" in html and "侧面" in html

    # 2. 真实 0 分对照：不标 similarity_unavailable，仍正常展示 0 分
    genuine_zero = recalculate_exam_scores(
        [{"action": "front_straight", "stance": "left", "similarity_score": 0.0, "checks": []}],
        scoring_mode="template_only",
    )
    assert genuine_zero["combined_percent"] == 0
    assert "similarity_unavailable" not in genuine_zero
    zero_model = build_exam_report_model(genuine_zero, student_id="S002", student_name="李四")
    assert zero_model.exam_score_summary is not None
    assert zero_model.exam_score_summary.combined_percent == 0
    assert zero_model.exam_score_summary.similarity_unavailable is False
    assert "综合得分 0 分" in zero_model.headline.title
    assert "综合得分：0 分" in render_report_text(zero_model)
    assert "0 分" in render_exam_html(zero_model)

    # 3. 混合模式未对齐 + 考官复核重算：暂按规则分给暂定分，复核改判实时更新且保持相似度不可用
    hybrid_es = recalculate_exam_scores(
        [
            {
                "action": "front_straight",
                "stance": "left",
                "similarity_score": None,
                "similarity_unavailable": True,
                "similarity_unavailable_reason": es["similarity_unavailable_reason"],
                "dual_alignment": es["actions"][0]["dual_alignment"],
                "alignment_note": es["actions"][0]["alignment_note"],
                "checks": [
                    {
                        "check_id": "chk_1",
                        "code": "punch_extension",
                        "name": "出拳伸直",
                        "machine_status": "violation",
                        "effective_status": "violation",
                        "deduction_points": 10.0,
                        "applied_deduction": 10.0,
                        "needs_review": False,
                    }
                ],
            }
        ],
        scoring_mode="hybrid",
        default_deduction=10.0,
    )
    assert hybrid_es["combined_percent"] == 90
    assert hybrid_es["similarity_score"] is None
    assert hybrid_es["similarity_unavailable"] is True
    assert hybrid_es["template_needs_review"] is True
    hyb_model = build_exam_report_model(hybrid_es, student_id="S003", student_name="王五")
    assert "规则暂定分" in hyb_model.headline.subtitle
    assert "模板相似度说明：" in render_report_text(hyb_model)
    assert "模板相似度说明：" in render_exam_html(hyb_model)

    row_hyb = ExamResultRow(
        row_id="r-hyb",
        candidate=ExamCandidate(order=1, student_id="S003", name="王五"),
        status="completed",
        scoring_mode="hybrid",
        combined_score=hybrid_es["combined_score"],
        combined_percent=hybrid_es["combined_percent"],
        rule_score=hybrid_es["rule_score"],
        exam_scoring=hybrid_es,
    )
    apply_row_review_override(row_hyb, "front_straight", "chk_1", "pass", "人工核验通过")
    assert row_hyb.combined_percent == 100
    assert row_hyb.similarity_score is None
    assert row_hyb.exam_scoring is not None
    assert row_hyb.exam_scoring["similarity_unavailable"] is True

    # 4. 持久化回填与工作台行展示：显式不可用 result.json 正常恢复为 completed；损坏空分件一律拒收
    run_dir = tmp_path / "exam_run_p11"
    corrupt_cases = {
        "seg_missing_key": {"status": "completed", "result": {"combined_score": None}},
        "seg_str_false": _corrupt_es(unavail="false", act_unavail=True, reason="伪造"),
        "seg_hybrid_none": _corrupt_es(mode="hybrid", reason="混合模式不允许缺总分"),
        "seg_inconsistent_act": _corrupt_es(reason="不一致", act_score=0.9),
        "seg_empty_reason": _corrupt_es(reason="   ", act_reason=""),
    }
    seg_ok = run_dir / "seg_unavail"
    seg_ok.mkdir(parents=True)
    (seg_ok / "result.json").write_text(
        json.dumps({"status": "completed", "result": result_payload(res)}, ensure_ascii=False),
        encoding="utf-8",
    )
    for seg_id, payload in corrupt_cases.items():
        seg_dir = run_dir / seg_id
        seg_dir.mkdir(parents=True)
        (seg_dir / "result.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    book = ExamScorebook(run_id="run_p11", run_dir=run_dir)
    cands = [
        ExamCandidate(order=1, student_id="S001", name="张三"),
        *[
            ExamCandidate(order=i + 2, student_id=f"BAD{i}", name=f"损坏{i}")
            for i in range(len(corrupt_cases))
        ],
    ]
    book.load_candidates(cands)
    book.bind_segment(book.rows[0], segment_id="seg_unavail", segment_dir=str(seg_ok))
    book.update_row(book.rows[0], status="processing")
    for idx, seg_id in enumerate(corrupt_cases, 1):
        book.bind_segment(book.rows[idx], segment_id=seg_id, segment_dir=str(run_dir / seg_id))
        book.update_row(book.rows[idx], status="processing")
    book.save_session()
    book.close(flush=False)

    loaded = load_exam_session(run_dir)
    assert loaded is not None
    warnings = list(loaded.warnings)
    by_sid = {r.candidate.student_id: r for r in loaded.scorebook.rows}
    loaded.scorebook.close(flush=False)
    assert by_sid["S001"].status == "completed"
    assert by_sid["S001"].combined_percent is None
    assert by_sid["S001"].exam_scoring is not None
    assert by_sid["S001"].exam_scoring["similarity_unavailable"] is True
    assert any("覆盖" in w or "不相交" in w for w in by_sid["S001"].warnings)
    table_cols = format_score_table_row(by_sid["S001"])
    assert table_cols[4] == "不可用" and table_cols[7] == "—"

    for i in range(len(corrupt_cases)):
        assert by_sid[f"BAD{i}"].status == "processing"
    assert sum("缺少有效的综合成绩" in w for w in warnings) == len(corrupt_cases)

    # 5. apply_segment_update 回填 completed + None 综合分不崩溃、不变成 0 分
    book2 = ExamScorebook(run_id="run_p11_b", run_dir=tmp_path / "run_b")
    book2.load_candidates([ExamCandidate(order=1, student_id="S001", name="张三")])
    book2.bind_segment(book2.rows[0], segment_id="seg_live", segment_dir=None)
    book2.update_row(book2.rows[0], status="processing")

    class _Update:
        segment_id = "seg_live"
        status = "completed"
        front_score = res.front_score
        side_score = res.side_score
        combined_percent = None
        action_scores = res.action_scores
        exam_scoring = es

    updated = apply_segment_update(book2, _Update())
    book2.close(flush=False)
    assert updated is not None
    assert updated.status == "completed"
    assert updated.combined_percent is None and updated.combined_score is None
    assert updated.warnings

    # 6. 多动作连打含未对齐与重对齐动作时，文本与 HTML 各动作分区均保留冲突说明与时段
    multi_es = recalculate_exam_scores(
        [
            {
                "action": "front_straight",
                "stance": "left",
                "similarity_score": None,
                "similarity_unavailable": True,
                "similarity_unavailable_reason": es["similarity_unavailable_reason"],
                "dual_alignment": es["actions"][0]["dual_alignment"],
                "alignment_note": es["actions"][0]["alignment_note"],
                "checks": [],
            },
            {
                "action": "rear_straight",
                "stance": "left",
                "similarity_score": 0.92,
                "alignment_note": "正侧独立最佳匹配区间不相交（正面 2.00–3.50 秒，侧面 4.00–5.50 秒），已按侧面区间对齐",
                "checks": [],
            },
        ],
        scoring_mode="template_only",
    )
    multi_model = build_exam_report_model(multi_es, student_id="S005", student_name="孙七")
    assert "评定完成" not in multi_model.headline.title
    assert "部分动作" in multi_model.headline.title and "复核" in multi_model.headline.title
    assert "92 分" in multi_model.headline.title
    assert multi_model.headline.status_tone == "notice" and multi_model.headline.level == "warning"
    assert multi_es["similarity_unavailable_reason"] in multi_model.headline.subtitle
    multi_txt = render_report_text(multi_model)
    multi_html = render_exam_html(multi_model)
    assert "动作 1" in multi_txt and "动作 2" in multi_txt
    assert "无法判定" in multi_txt and "2.00–3.50 秒" in multi_txt
    assert "动作 1：" in multi_html and "动作 2：" in multi_html
    assert "无法判定" in multi_html and "2.00–3.50 秒" in multi_html


def test_tight_five_round_merged_burst_and_tail_never_forge_cross_round_100(
    tmp_path: Path,
) -> None:
    """[P0-1] 5 轮零间隔连打合并为宽簇 + 尾段双轮紧凑簇时，严禁跨轮拼出 100 分。"""
    f_good, f_dev = _punch_clip("front")[12:48], _punch_clip("front", deviated=True)[12:48]
    s_good, s_dev = _punch_clip("side")[12:48], _punch_clip("side", deviated=True)[12:48]
    f_tpl, q_f = _save_tpl(tmp_path / "tight_f.npz", f_good, view="front")
    s_tpl, q_s = _save_tpl(tmp_path / "tight_s.npz", s_good, view="side")
    tail_pause = np.repeat(f_good[:1], 30, axis=0)
    s_tail_pause = np.repeat(s_good[:1], 30, axis=0)
    # f_dev 为 [12:48] 切片，其中 4..32（原 16..44）为真实发力帧，禁止正面躲到前导护位 0..3
    expected_best = max(
        0.5 * (_expected_dtw_score(q_f, f_dev[4:33]) + _expected_dtw_score(q_s, s_good)),
        0.5 * (_expected_dtw_score(q_f, f_good) + _expected_dtw_score(q_s, s_dev)),
    )
    assert expected_best < 0.99

    # 前 5 轮零间隔合并为 1 个 5.8s 宽簇（正面第 5 轮标准、侧面第 1 轮标准）+ 尾簇内含 2 轮错位标准动作
    front_seq = np.concatenate([f_dev, f_dev, f_dev, f_dev, f_good, tail_pause, f_dev, f_good])
    side_seq = np.concatenate([s_good, s_dev, s_dev, s_dev, s_dev, s_tail_pause, s_good, s_dev])
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )
    f_vid, s_vid = tmp_path / "tight_f.mp4", tmp_path / "tight_s.mp4"
    with pose_cache():
        _inject_pose_cache(f_vid, front_seq)
        _inject_pose_cache(s_vid, side_seq)
        res = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())

    assert res.combined_percent is not None and res.combined_percent < 100
    assert res.combined_score == pytest.approx(expected_best, abs=1e-4)
    assert res.front_segment is not None and res.side_segment is not None
    assert min(res.front_segment[1], res.side_segment[1]) >= max(
        res.front_segment[0], res.side_segment[0]
    )
    assert res.exam_scoring is not None
    align = res.exam_scoring["actions"][0]["dual_alignment"]
    assert align["same_instance"] is True and align["conflict"] is True
    assert align["status"] == "realigned"


def test_multi_action_leading_guard_overlap_retains_matcher_and_realigns(tmp_path: Path) -> None:
    """[P0-2] 多动作中动作 1 含 60 帧起始护位重叠且顺序一致时，仍须启用子窗重匹配完成同次重对齐。"""
    f_a1 = _combo_punch_clip("front", rear_hand=False)
    s_a1 = _combo_punch_clip("side", rear_hand=False)
    s_a1_dev = _punch_clip("side", deviated=True)
    f_a2 = _combo_punch_clip("front", rear_hand=True)
    s_a2 = _combo_punch_clip("side", rear_hand=True)
    f_guard = np.repeat(f_a1[:1], 60, axis=0)
    s_guard = np.repeat(s_a1[:1], 60, axis=0)
    pause_f = np.repeat(f_a1[:1], 45, axis=0)
    pause_s = np.repeat(s_a1[:1], 45, axis=0)

    f_tpl1, q_f1 = _save_tpl(tmp_path / "ma_f1.npz", np.concatenate([f_guard, f_a1]), view="front")
    s_tpl1, q_s1 = _save_tpl(tmp_path / "ma_s1.npz", np.concatenate([s_guard, s_a1]), view="side")
    f_tpl2, _ = _save_tpl(tmp_path / "ma_f2.npz", f_a2, view="front")
    s_tpl2, _ = _save_tpl(tmp_path / "ma_s2.npz", s_a2, view="side")

    front_seq = np.concatenate([f_guard, f_a1, pause_f, f_a2])
    side_seq = np.concatenate([s_a1, s_a1_dev, pause_s, s_a2])
    expected_a1 = max(
        0.5 * (_expected_dtw_score(q_f1, f_guard) + _expected_dtw_score(q_s1, s_a1)),
        0.5 * (_expected_dtw_score(q_f1, f_a1) + _expected_dtw_score(q_s1, s_a1_dev)),
    )
    assert expected_a1 < 0.995

    cfg = ExamScoringConfig(
        actions=("front_straight", "rear_straight"),
        scoring_mode="template_only",
        templates={
            "front_straight": ActionTemplateBinding("front_straight", f_tpl1, s_tpl1),
            "rear_straight": ActionTemplateBinding("rear_straight", f_tpl2, s_tpl2),
        },
    )
    f_vid, s_vid = tmp_path / "ma_lg_f.mp4", tmp_path / "ma_lg_s.mp4"
    with pose_cache():
        _inject_pose_cache(f_vid, front_seq)
        _inject_pose_cache(s_vid, side_seq)
        res = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())

    assert res.exam_scoring is not None
    by_act = {a["action"]: a for a in res.exam_scoring["actions"]}
    act1, act2 = by_act["front_straight"], by_act["rear_straight"]
    assert act1["dual_alignment"]["status"] == "realigned"
    assert act1["dual_alignment"]["same_instance"] is True
    assert "未启用子窗重匹配" not in act1.get("alignment_note", "")
    assert act1["similarity_score"] == pytest.approx(expected_a1, abs=1e-4)
    assert act2["similarity_score"] == pytest.approx(1.0, abs=1e-4)
    assert res.combined_score == pytest.approx(0.5 * (expected_a1 + 1.0), abs=1e-4)


def test_dual_repetitions_enforces_simultaneous_detection_coverage(tmp_path: Path) -> None:
    """[P1-3] 组合拳双侧均有逐次窗但正面动作期零人体检出（靠补帧出分）时，必须拦下伪高分。"""
    combo_full = _synth_side_punch_clip((1.5, 3.5), seconds=6.0)
    f_tpl, _ = _save_tpl(tmp_path / "上步前后手直拳组合_正面.npz", combo_full[40:75], view="front")
    s_tpl, _ = _save_tpl(tmp_path / "上步前后手直拳组合_侧面.npz", combo_full[40:75], view="side")
    f_vid, s_vid = tmp_path / "dup_rep_f.mp4", tmp_path / "dup_rep_s.mp4"

    det_zero_act = np.ones(len(combo_full), dtype=bool)
    det_zero_act[20:] = False
    cfg_tpl = ExamScoringConfig(
        actions=("step_straight_combo",),
        scoring_mode="template_only",
        templates={
            "step_straight_combo": ActionTemplateBinding("step_straight_combo", f_tpl, s_tpl)
        },
    )
    with pose_cache():
        _inject_pose_cache(f_vid, combo_full, detected=det_zero_act)
        _inject_pose_cache(s_vid, combo_full)
        res_tpl = score_exam(f_vid, s_vid, cfg_tpl, parallel=False, stop_evt=Event())
        res_pool = score_exam_pools(
            [f_tpl],
            [s_tpl],
            f_vid,
            s_vid,
            compare_windows=match_video_windows,
            parallel=False,
            stop_evt=Event(),
        )
    # #98 合并后正面全程未检出直接标为不可用并回落有效侧面，同时附注缺测原因（不再用前填帧伪造正面分）
    assert res_tpl.front_score is None and res_tpl.side_score == pytest.approx(1.0)
    assert res_tpl.combined_score == pytest.approx(1.0)
    assert res_tpl.exam_scoring is not None
    assert "正面模板相似度不可用" in res_tpl.exam_scoring.get("similarity_note", "")
    assert res_pool.front_score is None and res_pool.side_score == pytest.approx(1.0)

    # 双侧逐次互补遮挡（正面仅见第 1 次、侧面仅见第 2 次）：两路各自有有效逐次分但 0 次同时覆盖 -> 拒收不可用
    det_f_r1 = np.ones(len(combo_full), dtype=bool)
    det_f_r1[90:] = False
    det_s_r2 = np.ones(len(combo_full), dtype=bool)
    det_s_r2[:90] = False
    with pose_cache():
        _inject_pose_cache(f_vid, combo_full, detected=det_f_r1)
        _inject_pose_cache(s_vid, combo_full, detected=det_s_r2)
        res_comp = score_exam(f_vid, s_vid, cfg_tpl, parallel=False, stop_evt=Event())
        res_comp_pool = score_exam_pools(
            [f_tpl],
            [s_tpl],
            f_vid,
            s_vid,
            compare_windows=match_video_windows,
            parallel=False,
            stop_evt=Event(),
        )
    assert res_comp.combined_score is None and res_comp.combined_percent is None
    assert res_comp.exam_scoring is not None
    assert res_comp.exam_scoring["similarity_unavailable"] is True
    assert res_comp.exam_scoring["actions"][0]["dual_alignment"]["same_instance"] is False
    assert res_comp_pool.combined_score is None and res_comp_pool.combined_percent is None

    # 仅第 1 次同时检出、第 2 次正面未检出：只按共同覆盖的第 1 次计双面分，且保留侧面 1.0
    det_first_only = np.ones(len(combo_full), dtype=bool)
    det_first_only[90:] = False
    with pose_cache():
        _inject_pose_cache(f_vid, combo_full, detected=det_first_only)
        _inject_pose_cache(s_vid, combo_full)
        res_part = score_exam(f_vid, s_vid, cfg_tpl, parallel=False, stop_evt=Event())
    assert res_part.combined_score is not None and res_part.side_score == pytest.approx(1.0)
    assert res_part.exam_scoring is not None
    align_p = res_part.exam_scoring["actions"][0]["dual_alignment"]
    assert align_p["same_instance"] is True and align_p["conflict"] is True
    assert align_p["covered_repetitions"] == 1 and align_p["total_repetitions"] == 2


def test_corrupt_str_false_and_saved_reviews_cannot_wash_into_completed(tmp_path: Path) -> None:
    """[P1-4] 字符串 'false' 与空原因损坏载荷即便行上带考官复核记录，也严禁被洗白成 completed。"""
    with pytest.raises(ValueError, match="缺少 similarity_score"):
        recalculate_exam_scores(
            [
                {
                    "action": "front_straight",
                    "stance": "left",
                    "similarity_score": None,
                    "similarity_unavailable": "false",
                    "checks": [],
                }
            ],
            scoring_mode="template_only",
        )
    fake_row = {
        "status": "completed",
        "exam_scoring": {
            "scoring_mode": "template_only",
            "similarity_unavailable": "false",
            "similarity_score": None,
            "combined_percent": None,
        },
    }
    assert format_score_table_row(fake_row)[4] != "不可用"

    run_dir = tmp_path / "exam_run_wash"
    bad_payloads = {
        "seg_str_false_rev": _corrupt_es(unavail="false", reason=""),
        "seg_empty_reason_rev": _corrupt_es(unavail=True, reason=""),
    }
    for seg_id, payload in bad_payloads.items():
        seg_dir = run_dir / seg_id
        seg_dir.mkdir(parents=True)
        (seg_dir / "result.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
    book = ExamScorebook(run_id="run_wash", run_dir=run_dir)
    book.load_candidates(
        [
            ExamCandidate(order=1, student_id="W1", name="损1"),
            ExamCandidate(order=2, student_id="W2", name="损2"),
        ]
    )
    for idx, seg_id in enumerate(bad_payloads):
        row = book.rows[idx]
        book.bind_segment(row, segment_id=seg_id, segment_dir=str(run_dir / seg_id))
        book.update_row(
            row,
            status="processing",
            reviews={"front_straight::chk_1": {"override_status": "pass", "note": "人工核验"}},
        )
    book.save_session()
    book.close(flush=False)

    loaded = load_exam_session(run_dir)
    assert loaded is not None
    by_sid = {r.candidate.student_id: r for r in loaded.scorebook.rows}
    loaded.scorebook.close(flush=False)
    assert by_sid["W1"].status == "processing" and by_sid["W2"].status == "processing"
    assert sum("缺少有效的综合成绩" in w for w in loaded.warnings) == 2
