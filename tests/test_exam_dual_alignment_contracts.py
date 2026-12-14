# -*- coding: utf-8 -*-
"""双摄对齐契约回归：起手调护位/双手起伏、多段组合分阶段核对、裁片起点逐次投影、混合缺分文案与统一有效掩码。"""

from __future__ import annotations

from pathlib import Path
from threading import Event

import numpy as np
from openpyxl import load_workbook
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
from core.evaluation.scoring.exam_action_phases import template_segment_cores
from core.evaluation.scoring.exam_pool import rule_target
from core.evaluation.scoring.exam_targets import evaluate_exam_actions
from core.pose import Pose33RawSeries, derive_valid_mask, normalize_pose_xy_v3_batch
from core.pose.extract import pose_cache
from core.pose.normalize import normalize_pose_body_core_v1
from core.reporting import build_exam_report_model, render_exam_html, render_report_text
from core.workflows import (
    EXPORT_HEADERS,
    RULE_SUMMARY_HEADERS,
    ExamCandidate,
    ExamScorebook,
    write_scorebook_xlsx,
)
from core.workflows.exam.registry import apply_segment_update
from tests.test_exam_dual_alignment import (
    _combo_punch_clip,
    _expected_dtw_score,
    _inject_pose_cache,
    _punch_clip,
    _save_tpl,
)
from tests.test_exam_pool_scoring import _synth_side_punch_clip


@pytest.mark.parametrize("raise_amp", [0.015, 0.15])
def test_guard_raise_before_settled_guard_blocks_cross_round_and_keeps_same_round(
    tmp_path: Path, raise_amp: float
) -> None:
    """[P0-1] 模板与学员起手抬手调整护位后静止再出拳，跨轮不得判 agreed 拼 100，同轮仍得 100。"""
    f_good = _punch_clip("front")
    s_good = _punch_clip("side")
    s_dev = _punch_clip("side", deviated=True)
    f_guard = np.repeat(f_good[:1], 60, axis=0)
    s_guard = np.repeat(s_good[:1], 60, axis=0)

    f_tpl_seq = np.concatenate([f_guard, f_good]).copy()
    s_tpl_seq = np.concatenate([s_guard, s_good]).copy()
    front_seq = np.concatenate([f_guard, f_good]).copy()
    side_seq = np.concatenate([s_good, s_dev]).copy()
    for arr in (f_tpl_seq, s_tpl_seq, front_seq, side_seq):
        arr[:15, 15:23:2, 1] += raise_amp * np.linspace(1, 0, 15)[:, None]

    f_tpl, q_f = _save_tpl(tmp_path / f"gr_f_{raise_amp}.npz", f_tpl_seq, view="front")
    s_tpl, q_s = _save_tpl(tmp_path / f"gr_s_{raise_amp}.npz", s_tpl_seq, view="side")
    r1_dual = 0.5 * (
        _expected_dtw_score(q_f, front_seq[:60]) + _expected_dtw_score(q_s, side_seq[:60])
    )
    r2_dual = 0.5 * (
        _expected_dtw_score(q_f, front_seq[60:]) + _expected_dtw_score(q_s, side_seq[60:])
    )
    expected_best = max(r1_dual, r2_dual)
    assert expected_best < 0.995

    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )
    f_vid, s_vid = tmp_path / f"gr_f_{raise_amp}.mp4", tmp_path / f"gr_s_{raise_amp}.mp4"
    with pose_cache():
        _inject_pose_cache(f_vid, front_seq)
        _inject_pose_cache(s_vid, side_seq)
        res_cross = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())

    assert res_cross.combined_percent is not None and res_cross.combined_percent < 100
    assert res_cross.combined_score == pytest.approx(expected_best, abs=1e-4)
    assert res_cross.front_segment is not None and res_cross.side_segment is not None
    if r1_dual >= r2_dual:
        assert res_cross.front_segment[1] <= 59 and res_cross.side_segment[1] <= 59
    else:
        assert res_cross.front_segment[0] >= 60 and res_cross.side_segment[0] >= 60
    assert res_cross.exam_scoring is not None
    align = res_cross.exam_scoring["actions"][0]["dual_alignment"]
    assert align["status"] == "realigned"
    assert align["same_instance"] is True and align["conflict"] is True

    # 同轮对照：正侧均起手调护位后同在第 2 轮出拳 -> 仍判 agreed 且得 100
    with pose_cache():
        _inject_pose_cache(f_vid, f_tpl_seq)
        _inject_pose_cache(s_vid, s_tpl_seq)
        res_same = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
    assert res_same.combined_percent == 100
    assert res_same.exam_scoring is not None
    assert res_same.exam_scoring["actions"][0]["dual_alignment"]["status"] == "agreed"

    # 混合模板同轮对照：正面起手调护位模板 + 侧面裁剪核心模板 [12:48]，同在第 2 轮出拳 -> 仍 100
    s_crop, _ = _save_tpl(tmp_path / f"gr_scrop_{raise_amp}.npz", s_good[12:48], view="side")
    cfg_mix = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_crop)},
    )
    with pose_cache():
        _inject_pose_cache(f_vid, f_tpl_seq)
        _inject_pose_cache(s_vid, s_tpl_seq)
        res_mix = score_exam(f_vid, s_vid, cfg_mix, parallel=False, stop_evt=Event())
    assert res_mix.combined_percent == 100
    assert res_mix.exam_scoring is not None
    assert res_mix.exam_scoring["actions"][0]["dual_alignment"]["status"] == "agreed"


def test_cropped_prep_start_ms_preserves_per_repetition_score_and_timestamps(
    tmp_path: Path,
) -> None:
    """[P1-1] 仅裁掉准备画面（start_ms=700）而两次动作完整在画面内时，三入口均保留满分且报告时间戳真实。"""
    combo_full = _synth_side_punch_clip((1.5, 3.5), seconds=6.0)
    f_tpl, _ = _save_tpl(tmp_path / "上步前后手直拳组合_正面.npz", combo_full[40:75], view="front")
    s_tpl, _ = _save_tpl(tmp_path / "上步前后手直拳组合_侧面.npz", combo_full[40:75], view="side")
    f_vid, s_vid = tmp_path / "crop_rep_f.mp4", tmp_path / "crop_rep_s.mp4"

    cfg_tpl = ExamScoringConfig(
        actions=("step_straight_combo",),
        scoring_mode="template_only",
        templates={
            "step_straight_combo": ActionTemplateBinding("step_straight_combo", f_tpl, s_tpl)
        },
    )
    cfg_hyb = ExamScoringConfig(
        actions=("step_straight_combo",),
        scoring_mode="hybrid",
        templates={
            "step_straight_combo": ActionTemplateBinding("step_straight_combo", f_tpl, s_tpl)
        },
    )

    with pose_cache():
        _inject_pose_cache(f_vid, combo_full[21:], fps=30.0, start_ms=700)
        _inject_pose_cache(s_vid, combo_full, fps=30.0, start_ms=0)
        res_pool = score_exam_pools(
            [f_tpl],
            [s_tpl],
            f_vid,
            s_vid,
            compare_windows=match_video_windows,
            parallel=False,
            stop_evt=Event(),
        )
        res_tpl = score_exam(f_vid, s_vid, cfg_tpl, parallel=False, stop_evt=Event())
        res_hyb = score_exam(f_vid, s_vid, cfg_hyb, parallel=False, stop_evt=Event())

    assert res_pool.combined_percent == 100
    assert res_pool.front_score == pytest.approx(1.0)
    assert res_pool.side_score == pytest.approx(1.0)
    assert res_pool.front_segment == (18, 105)
    assert res_pool.side_segment == (39, 126)

    assert res_tpl.combined_percent == 100
    assert res_tpl.front_score == pytest.approx(1.0)
    assert res_tpl.side_score == pytest.approx(1.0)
    assert res_tpl.exam_scoring is not None
    assert "similarity_unavailable" not in res_tpl.exam_scoring
    align_tpl = res_tpl.exam_scoring["actions"][0]["dual_alignment"]
    assert align_tpl["status"] == "agreed" and align_tpl["conflict"] is False
    assert align_tpl["front"]["seconds"] == pytest.approx([1.3, 4.2], abs=0.05)
    assert align_tpl["side"]["seconds"] == pytest.approx([1.3, 4.2], abs=0.05)

    assert res_hyb.exam_scoring is not None
    assert res_hyb.exam_scoring["similarity_score"] == pytest.approx(1.0)
    assert "similarity_unavailable" not in res_hyb.exam_scoring
    hyb_txt = render_report_text(build_exam_report_model(res_hyb.exam_scoring))
    assert "相似度分：100.0 分" in hyb_txt and "1.03" not in hyb_txt

    # 双侧均裁掉不同准备段（正面 start_ms=700、侧面 start_ms=300）：仍按原始时钟投影满分
    with pose_cache():
        _inject_pose_cache(f_vid, combo_full[21:], fps=30.0, start_ms=700)
        _inject_pose_cache(s_vid, combo_full[9:], fps=30.0, start_ms=300)
        res_both_crop = score_exam(f_vid, s_vid, cfg_tpl, parallel=False, stop_evt=Event())
    assert res_both_crop.combined_percent == 100
    assert res_both_crop.exam_scoring is not None
    align_bc = res_both_crop.exam_scoring["actions"][0]["dual_alignment"]
    assert align_bc["front"]["seconds"] == pytest.approx([1.3, 4.2], abs=0.05)
    assert align_bc["side"]["seconds"] == pytest.approx([1.3, 4.2], abs=0.05)


def test_partial_unavailable_workbench_and_excel_preserve_note_and_provisional_flag(
    tmp_path: Path,
) -> None:
    """[P1-2] 部分动作无法判定且带考生备注时，工作台 9 列与 Excel 读回均明确区分暂定满分与正常满分。"""
    f1, f2 = _combo_punch_clip("front", rear_hand=False), _combo_punch_clip("front", rear_hand=True)
    s1, s2 = _combo_punch_clip("side", rear_hand=False), _combo_punch_clip("side", rear_hand=True)
    pf1, _ = _save_tpl(tmp_path / "pf1.npz", f1, view="front")
    pf2, _ = _save_tpl(tmp_path / "pf2.npz", f2, view="front")
    ps1, _ = _save_tpl(tmp_path / "ps1.npz", s1, view="side")
    ps2, _ = _save_tpl(tmp_path / "ps2.npz", s2, view="side")
    f_multi = np.concatenate([f1, np.repeat(f1[:1], 45, axis=0), f2])
    s_multi = np.concatenate([s1, np.repeat(s1[:1], 45, axis=0), s2])

    det_f_part = np.ones(len(f_multi), dtype=bool)
    det_s_part = np.ones(len(s_multi), dtype=bool)
    det_f_part[:60] = (np.arange(60) % 2) == 0
    det_s_part[:60] = (np.arange(60) % 2) == 1

    cfg = ExamScoringConfig(
        actions=("front_straight", "rear_straight"),
        scoring_mode="template_only",
        templates={
            "front_straight": ActionTemplateBinding("front_straight", pf1, ps1),
            "rear_straight": ActionTemplateBinding("rear_straight", pf2, ps2),
        },
    )
    f_vid, s_vid = tmp_path / "part_f.mp4", tmp_path / "part_s.mp4"
    with pose_cache():
        _inject_pose_cache(f_vid, f_multi, detected=det_f_part)
        _inject_pose_cache(s_vid, s_multi, detected=det_s_part)
        res_part = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())
    with pose_cache():
        _inject_pose_cache(f_vid, f_multi)
        _inject_pose_cache(s_vid, s_multi)
        res_full = score_exam(f_vid, s_vid, cfg, parallel=False, stop_evt=Event())

    def _to_row(res_obj, run_name: str, sid: str):
        book = ExamScorebook(run_id=run_name, run_dir=tmp_path / run_name)
        book.load_candidates([ExamCandidate(order=1, student_id=sid, name="张三", note="转班")])
        book.bind_segment(book.rows[0], segment_id=f"seg_{sid}", segment_dir=None)
        book.update_row(book.rows[0], status="processing")

        class _Upd:
            segment_id = f"seg_{sid}"
            status = "completed"
            front_score = res_obj.front_score
            side_score = res_obj.side_score
            combined_percent = res_obj.combined_percent
            action_scores = res_obj.action_scores
            exam_scoring = res_obj.exam_scoring

        row = apply_segment_update(book, _Upd())
        book.close(flush=False)
        assert row is not None
        return row

    row_part = _to_row(res_part, "run_part", "S1")
    row_full = _to_row(res_full, "run_full", "S2")

    cols_part = format_score_table_row(row_part)
    cols_full = format_score_table_row(row_full)
    assert cols_part != cols_full
    assert cols_full[4:] == ("100.0%", "免规则", "免规则", "100分", "转班")
    assert cols_part[4] == "100.0%(部分暂计)"
    assert cols_part[5:7] == ("免规则", "免规则")
    assert cols_part[7] == "100分(暂定)"
    assert "转班" in cols_part[8] and "暂定分" in cols_part[8] and "前手直拳" in cols_part[8]

    # 单人台账导出 Excel 实际读回：保留列格式、原备注与规则计数，并标明缺分动作与待复核
    xlsx_part = tmp_path / "part.xlsx"
    xlsx_full = tmp_path / "full.xlsx"
    write_scorebook_xlsx(xlsx_part, [row_part])
    write_scorebook_xlsx(xlsx_full, [row_full])

    wb_p = load_workbook(xlsx_part)
    ws1_p, ws2_p = wb_p["成绩汇总"], wb_p["扣分明细"]
    h1_p = [c.value for c in next(ws1_p.iter_rows(min_row=1, max_row=1))]
    r1_p = [c.value for c in next(ws1_p.iter_rows(min_row=2, max_row=2))]
    r2_p = list(ws2_p.iter_rows(min_row=2, values_only=True))
    wb_p.close()

    assert h1_p[:17] == list(EXPORT_HEADERS)
    assert h1_p[17:19] == ["前手直拳分", "后手直拳分"]
    assert h1_p[19:] == list(RULE_SUMMARY_HEADERS)
    assert r1_p[4] == 100 and r1_p[7] == "completed" and r1_p[16] == "是"
    assert "转班" in str(r1_p[14]) and "暂定分" in str(r1_p[14]) and "前手直拳" in str(r1_p[14])
    assert r1_p[17] == "无法判定" and r1_p[18] == 100
    assert r1_p[23:] == [0, 0, 0, 0]  # 规则项计数保持按规则统计
    assert len(r2_p) == 1
    assert r2_p[0][5] == "前手直拳" and r2_p[0][7] == "模板相似度" and r2_p[0][11] == "待复核"

    wb_f = load_workbook(xlsx_full)
    r1_f = [c.value for c in next(wb_f["成绩汇总"].iter_rows(min_row=2, max_row=2))]
    r2_f = list(wb_f["扣分明细"].iter_rows(min_row=2, values_only=True))
    wb_f.close()
    assert r1_f[14] == "转班" and r1_f[17] == 100 and r1_f[18] == 100 and r2_f == []


def test_raw_pose_valid_mask_presence_never_changes_coverage_verdict(tmp_path: Path) -> None:
    """[P1-3] 相同原始姿态（全零、低置信度与正常检出）无论是否附带预计算 valid_mask，覆盖结论完全一致。"""
    f_tpl = _save_tpl(tmp_path / "vm_f.npz", _punch_clip("front"), view="front")[0]
    s_tpl = _save_tpl(tmp_path / "vm_s.npz", _punch_clip("side"), view="side")[0]
    cfg = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )
    f_det = {"front_straight": {"name": "前手直拳", "score": 1.0, "start": 0, "end": 45}}
    s_det = {"front_straight": {"name": "前手直拳", "score": 1.0, "start": 0, "end": 45}}
    side_ok = _punch_clip("side").copy()
    raw_side = Pose33RawSeries(side_ok, {"fps": 30.0})

    for vis_val, expect_agreed in ((0.0, False), (0.1, False), (1.0, True)):
        front_lm = _punch_clip("front").copy()
        front_lm[:, :, 3] = vis_val
        raw_omitted = Pose33RawSeries(front_lm, {"fps": 30.0})
        raw_explicit = Pose33RawSeries(
            front_lm, {"fps": 30.0, "valid_mask": derive_valid_mask(front_lm)}
        )
        in_omitted, _ = evaluate_exam_actions(
            cfg, f_det, s_det, raw_omitted, raw_side, None, target_fn=rule_target
        )
        in_explicit, _ = evaluate_exam_actions(
            cfg, f_det, s_det, raw_explicit, raw_side, None, target_fn=rule_target
        )
        assert in_omitted[0]["similarity_score"] == in_explicit[0]["similarity_score"]
        assert (
            in_omitted[0]["dual_alignment"]["status"] == in_explicit[0]["dual_alignment"]["status"]
        )
        if expect_agreed:
            assert in_omitted[0]["similarity_score"] == pytest.approx(1.0)
            assert in_omitted[0]["dual_alignment"]["status"] == "agreed"
        else:
            assert in_omitted[0]["similarity_score"] is None
            assert in_omitted[0]["similarity_unavailable"] is True
            assert in_omitted[0]["dual_alignment"]["status"] == "unresolved"

    # 无姿态数据时（raw=None）保留“无姿态数据”而非“确认无有效点”语义
    in_none, _ = evaluate_exam_actions(cfg, f_det, s_det, None, None, None, target_fn=rule_target)
    assert in_none[0]["similarity_score"] == pytest.approx(1.0)
    assert in_none[0]["dual_alignment"]["status"] == "agreed"


def _save_tpl_with_stance(
    path: Path, raw_clip: np.ndarray, *, view: str, stance: str = "left", fps: float = 30.0
) -> tuple[Path, np.ndarray]:
    feats = normalize_pose_xy_v3_batch(raw_clip)[0]
    np.savez(
        path,
        features=feats,
        meta=dict(
            pose_variant="heavy",
            feature_layout="pose33_v3",
            fps=float(fps),
            stance=stance,
            view=view,
        ),
    )
    return path, feats


def test_bilateral_prep_bob_returning_to_guard_blocks_cross_round_and_keeps_same_round(
    tmp_path: Path,
) -> None:
    """双手起手起伏再回护位、镜像收展或非发力肢体准备动作不得冒充出拳，跨轮禁拼满分、同轮留满分。"""
    f_good, s_good = _punch_clip("front"), _punch_clip("side")
    s_dev = _punch_clip("side", deviated=True)
    f_guard = np.repeat(f_good[:1], 60, axis=0)
    s_guard = np.repeat(s_good[:1], 60, axis=0)
    u = np.sin(np.linspace(0, np.pi, 45))[:, None]

    f_bob = np.repeat(f_good[:1], 45, axis=0).copy()
    s_bob = np.repeat(s_good[:1], 45, axis=0).copy()
    for arr in (f_bob, s_bob):
        arr[:, 15:23, 1] += 0.12 * u
        arr[:, 13:15, 1] += 0.06 * u

    f_tpl_seq = np.concatenate([f_bob, f_guard, f_good])
    s_tpl_seq = np.concatenate([s_bob, s_guard, s_good])
    front_seq = np.concatenate([f_bob, f_guard, f_good])
    side_seq = np.concatenate([s_bob, s_good, s_dev])

    f_tpl, q_f = _save_tpl(tmp_path / "bob_f.npz", f_tpl_seq, view="front")
    s_tpl, q_s = _save_tpl(tmp_path / "bob_s.npz", s_tpl_seq, view="side")
    f_tpl_cat, _ = _save_tpl(tmp_path / "前手直拳_正面.npz", f_tpl_seq, view="front")
    s_tpl_cat, _ = _save_tpl(tmp_path / "前手直拳_侧面.npz", s_tpl_seq, view="side")
    f_tpl_custom, _ = _save_tpl(tmp_path / "custom_正面.npz", f_tpl_seq, view="front")
    s_tpl_custom, _ = _save_tpl(tmp_path / "custom_侧面.npz", s_tpl_seq, view="side")

    r1_dual = 0.5 * (
        _expected_dtw_score(q_f, np.concatenate([f_bob, f_guard]))
        + _expected_dtw_score(q_s, np.concatenate([s_bob, s_good]))
    )
    r2_dual = 0.5 * (
        _expected_dtw_score(q_f, np.concatenate([f_bob, f_good]))
        + _expected_dtw_score(q_s, np.concatenate([s_bob, s_dev]))
    )
    assert r1_dual > r2_dual and r1_dual < 0.995

    fv, sv = tmp_path / "bob_f.mp4", tmp_path / "bob_s.mp4"
    for mode in ("template_only", "hybrid"):
        cfg = ExamScoringConfig(
            actions=("front_straight",),
            scoring_mode=mode,
            templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
        )
        with pose_cache():
            _inject_pose_cache(fv, front_seq)
            _inject_pose_cache(sv, side_seq)
            res = score_exam(fv, sv, cfg, parallel=False, stop_evt=Event())
        assert res.exam_scoring is not None
        assert res.exam_scoring["similarity_score"] == pytest.approx(r1_dual, abs=1e-4)
        align = res.exam_scoring["actions"][0]["dual_alignment"]
        assert align["status"] == "realigned"
        assert align["same_instance"] is True and align["conflict"] is True
        assert align["front"]["independent_active_seconds"] == pytest.approx([4.0, 5.0], abs=0.05)
        assert align["side"]["independent_active_seconds"] == pytest.approx([2.0, 3.0], abs=0.05)
        assert res.front_segment is not None and res.front_segment[1] <= 104
        assert res.side_segment == (0, 90)
        if mode == "template_only":
            assert res.combined_percent == 99

    for ft, st in ((f_tpl_cat, s_tpl_cat), (f_tpl_custom, s_tpl_custom)):
        with pose_cache():
            _inject_pose_cache(fv, front_seq)
            _inject_pose_cache(sv, side_seq)
            rp = score_exam_pools(
                [ft],
                [st],
                fv,
                sv,
                compare_windows=match_video_windows,
                parallel=False,
                stop_evt=Event(),
            )
        assert rp.combined_percent == 99
        assert rp.combined_score == pytest.approx(r1_dual, abs=1e-4)
        assert rp.side_segment == (0, 90)

    # 同轮对照：正侧均先双手起伏回护位再同轮出拳 -> 仍判 agreed 且得 100
    cfg_tpl = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", f_tpl, s_tpl)},
    )
    with pose_cache():
        _inject_pose_cache(fv, f_tpl_seq)
        _inject_pose_cache(sv, s_tpl_seq)
        res_same = score_exam(fv, sv, cfg_tpl, parallel=False, stop_evt=Event())
    assert res_same.combined_percent == 100
    assert res_same.exam_scoring is not None
    assert res_same.exam_scoring["actions"][0]["dual_alignment"]["status"] == "agreed"

    # 正面镜像收展 + 25% 左右非对称起伏 + 右式对照：跨轮均被拦截，同轮均留 100
    f_widen = np.repeat(f_good[:1], 45, axis=0).copy()
    s_widen = np.repeat(s_good[:1], 45, axis=0).copy()
    f_widen[:, 15:23:2, 0] -= 0.10 * u
    f_widen[:, 16:24:2, 0] += 0.10 * u
    f_widen[:, 15:23:2, 1] += 0.12 * u
    f_widen[:, 16:24:2, 1] += 0.09 * u
    s_widen[:, 15:23:2, 1] += 0.12 * u
    s_widen[:, 16:24:2, 1] += 0.09 * u
    fw_tpl, _ = _save_tpl(
        tmp_path / "wid_f.npz", np.concatenate([f_widen, f_guard, f_good]), view="front"
    )
    sw_tpl, _ = _save_tpl(
        tmp_path / "wid_s.npz", np.concatenate([s_widen, s_guard, s_good]), view="side"
    )
    cfg_w = ExamScoringConfig(
        actions=("front_straight",),
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", fw_tpl, sw_tpl)},
    )
    with pose_cache():
        _inject_pose_cache(fv, np.concatenate([f_widen, f_guard, f_good]))
        _inject_pose_cache(sv, np.concatenate([s_widen, s_good, s_dev]))
        res_w = score_exam(fv, sv, cfg_w, parallel=False, stop_evt=Event())
    assert res_w.combined_percent == 99 and res_w.side_segment == (0, 90)

    # 右式（右手前手）双手起伏跨轮与同轮对照
    rf_good, rs_good = _punch_clip("front", rear_hand=True), _punch_clip("side", rear_hand=True)
    rs_dev = _punch_clip("side", rear_hand=True, deviated=True)
    rf_guard, rs_guard = np.repeat(rf_good[:1], 60, axis=0), np.repeat(rs_good[:1], 60, axis=0)
    rf_bob, rs_bob = (
        np.repeat(rf_good[:1], 45, axis=0).copy(),
        np.repeat(rs_good[:1], 45, axis=0).copy(),
    )
    for arr in (rf_bob, rs_bob):
        arr[:, 15:23, 1] += 0.12 * u
        arr[:, 13:15, 1] += 0.06 * u
    rft, _ = _save_tpl_with_stance(
        tmp_path / "rs_f.npz",
        np.concatenate([rf_bob, rf_guard, rf_good]),
        view="front",
        stance="right",
    )
    rst, _ = _save_tpl_with_stance(
        tmp_path / "rs_s.npz",
        np.concatenate([rs_bob, rs_guard, rs_good]),
        view="side",
        stance="right",
    )
    cfg_r = ExamScoringConfig(
        actions=("front_straight",),
        stance="right",
        scoring_mode="template_only",
        templates={"front_straight": ActionTemplateBinding("front_straight", rft, rst)},
    )
    with pose_cache():
        _inject_pose_cache(fv, np.concatenate([rf_bob, rf_guard, rf_good]))
        _inject_pose_cache(sv, np.concatenate([rs_bob, rs_good, rs_dev]))
        res_r = score_exam(fv, sv, cfg_r, parallel=False, stop_evt=Event())
    assert res_r.combined_percent == 99 and res_r.side_segment == (0, 90)

    # body_core_v1（12点）与前低鞭腿（带双臂起伏准备）均能精确屏蔽准备段、定位真实发力段
    bc_feats = np.stack([normalize_pose_body_core_v1(fr) for fr in f_tpl_seq])
    bc_cores, _, _ = template_segment_cores(
        bc_feats,
        action="front_straight",
        stance="left",
        layout="body_core_v1",
        view="front",
        fps=30.0,
    )
    # 120 与 150 帧为零位移护位边界帧，真实发力核心应精确落在 121..149
    assert bc_cores == {"front_straight": (121, 149)}

    kick_raw = np.repeat(f_good[:1], 165, axis=0).copy()
    kick_raw[:45, 15:23, 1] += 0.12 * u
    k_curve = np.clip(1.0 - np.abs(np.arange(60) / 30.0 - 1.0) / 0.5, 0.0, 1.0).astype(np.float32)
    kick_raw[105:, 25, 0] += 0.12 * k_curve
    kick_raw[105:, 27:33:2, 0] += 0.22 * k_curve[:, None]
    kick_raw[105:, 27:33:2, 1] -= 0.10 * k_curve[:, None]
    kick_cores, _, _ = template_segment_cores(
        normalize_pose_xy_v3_batch(kick_raw)[0],
        action="front_low_kick",
        stance="left",
        layout="pose33_v3",
        view="side",
        fps=30.0,
    )
    assert kick_cores == {"front_low_kick": (121, 149)}


def test_multi_segment_combo_opposite_view_scaling_preserves_full_match_and_blocks_cross_round(
    tmp_path: Path,
) -> None:
    """前后手组合两面幅值排序不同时保留双拳完整同轮满分，且仍拦截跨轮与后手互补遮挡。"""
    ff = _combo_punch_clip("front", rear_hand=False)
    fr = _combo_punch_clip("front", rear_hand=True)
    sf = _combo_punch_clip("side", rear_hand=False)
    sr = _combo_punch_clip("side", rear_hand=True)
    fr = fr[:1] + 0.95 * (fr - fr[:1])
    sf = sf[:1] + 0.95 * (sf - sf[:1])
    f_combo = np.concatenate([ff, fr])
    s_combo = np.concatenate([sf, sr])

    cf, _ = _save_tpl(tmp_path / "sc_f.npz", f_combo, view="front")
    cs, _ = _save_tpl(tmp_path / "sc_s.npz", s_combo, view="side")
    cf_cat, _ = _save_tpl(tmp_path / "前后手直拳组合_正面.npz", f_combo, view="front")
    cs_cat, _ = _save_tpl(tmp_path / "前后手直拳组合_侧面.npz", s_combo, view="side")
    cf_u, _ = _save_tpl(tmp_path / "mycombo_正面.npz", f_combo, view="front")
    cs_u, _ = _save_tpl(tmp_path / "mycombo_侧面.npz", s_combo, view="side")

    fv, sv = tmp_path / "combo_sc_f.mp4", tmp_path / "combo_sc_s.mp4"
    for act_id in ("straight_combo", "hook_combo"):
        for mode in ("template_only", "hybrid"):
            cfg = ExamScoringConfig(
                actions=(act_id,),
                scoring_mode=mode,
                templates={act_id: ActionTemplateBinding(act_id, cf, cs)},
            )
            with pose_cache():
                _inject_pose_cache(fv, f_combo)
                _inject_pose_cache(sv, s_combo)
                res = score_exam(fv, sv, cfg, parallel=False, stop_evt=Event())
            assert res.exam_scoring is not None
            assert res.exam_scoring["similarity_score"] == pytest.approx(1.0, abs=1e-4)
            assert res.front_segment == (0, 105) and res.side_segment == (0, 105)
            align = res.exam_scoring["actions"][0]["dual_alignment"]
            assert align["status"] == "agreed" and align["conflict"] is False
            if mode == "template_only":
                assert res.combined_percent == 100

    for ft, st in ((cf_cat, cs_cat), (cf_u, cs_u)):
        with pose_cache():
            _inject_pose_cache(fv, f_combo)
            _inject_pose_cache(sv, s_combo)
            rp = score_exam_pools(
                [ft],
                [st],
                fv,
                sv,
                compare_windows=match_video_windows,
                parallel=False,
                stop_evt=Event(),
            )
        assert rp.combined_percent == 100
        assert rp.front_segment == (0, 105) and rp.side_segment == (0, 105)

    # 组合拳前置 45 帧双手起伏：同轮保留 100，跨轮禁止拼满分
    u = np.sin(np.linspace(0, np.pi, 45))[:, None]
    f_cbob = np.repeat(f_combo[:1], 45, axis=0).copy()
    s_cbob = np.repeat(s_combo[:1], 45, axis=0).copy()
    for arr in (f_cbob, s_cbob):
        arr[:, 15:23, 1] += 0.12 * u
        arr[:, 13:15, 1] += 0.06 * u
    cf_b, _ = _save_tpl(tmp_path / "scb_f.npz", np.concatenate([f_cbob, f_combo]), view="front")
    cs_b, _ = _save_tpl(tmp_path / "scb_s.npz", np.concatenate([s_cbob, s_combo]), view="side")
    cfg_b = ExamScoringConfig(
        actions=("straight_combo",),
        scoring_mode="template_only",
        templates={"straight_combo": ActionTemplateBinding("straight_combo", cf_b, cs_b)},
    )
    with pose_cache():
        _inject_pose_cache(fv, np.concatenate([f_cbob, f_combo]))
        _inject_pose_cache(sv, np.concatenate([s_cbob, s_combo]))
        res_b_same = score_exam(fv, sv, cfg_b, parallel=False, stop_evt=Event())
    assert res_b_same.combined_percent == 100
    assert res_b_same.front_segment == (0, 150) and res_b_same.side_segment == (0, 150)

    f_cguard = np.repeat(f_combo[:1], 120, axis=0)
    s_cdev = np.concatenate(
        [_punch_clip("side", deviated=True), _punch_clip("side", deviated=True, rear_hand=True)]
    )
    with pose_cache():
        _inject_pose_cache(fv, np.concatenate([f_cbob, f_cguard, f_combo]))
        _inject_pose_cache(sv, np.concatenate([s_cbob, s_combo, s_cdev]))
        res_b_cross = score_exam(fv, sv, cfg_b, parallel=False, stop_evt=Event())
    assert res_b_cross.combined_percent is not None and res_b_cross.combined_percent < 100
    assert res_b_cross.exam_scoring is not None
    assert res_b_cross.exam_scoring["actions"][0]["dual_alignment"]["status"] == "realigned"

    # 组合拳仅后手拳阶段奇偶交替互补遮挡（前手拳正常同检）-> 仍须在后手阶段拦下
    det_f = np.ones(len(f_combo), dtype=bool)
    det_s = np.ones(len(s_combo), dtype=bool)
    det_f[60:] = (np.arange(60) % 2) == 0
    det_s[60:] = (np.arange(60) % 2) == 1
    cfg_occ = ExamScoringConfig(
        actions=("straight_combo",),
        scoring_mode="template_only",
        templates={"straight_combo": ActionTemplateBinding("straight_combo", cf, cs)},
    )
    with pose_cache():
        _inject_pose_cache(fv, f_combo, detected=det_f)
        _inject_pose_cache(sv, s_combo, detected=det_s)
        res_occ = score_exam(fv, sv, cfg_occ, parallel=False, stop_evt=Event())
    assert res_occ.combined_score is None and res_occ.combined_percent is None
    assert res_occ.exam_scoring is not None
    assert res_occ.exam_scoring["similarity_unavailable"] is True


def test_hybrid_partial_vs_all_missing_similarity_report_wording() -> None:
    """混合模式部分动作缺模板分时须说明综合分仍含其余动作模板成绩，全缺分时保留规则暂定分口径。"""
    pass_chk = {
        "check_id": "chk_pass",
        "code": "punch_extension",
        "name": "出拳伸直",
        "machine_status": "pass",
        "effective_status": "pass",
        "deduction_points": 10.0,
        "applied_deduction": 0.0,
        "needs_review": False,
    }
    viol_chk = {
        **pass_chk,
        "check_id": "chk_viol",
        "machine_status": "violation",
        "effective_status": "violation",
        "applied_deduction": 10.0,
    }
    unavail_act = {
        "action": "front_straight",
        "stance": "left",
        "similarity_score": None,
        "similarity_unavailable": True,
        "similarity_unavailable_reason": "双摄无共同有效覆盖",
        "checks": [pass_chk],
    }
    avail_act = {
        "action": "rear_straight",
        "stance": "left",
        "similarity_score": 0.60,
        "checks": [pass_chk],
    }

    partial_pass = recalculate_exam_scores(
        [unavail_act, avail_act], scoring_mode="hybrid", default_deduction=10.0
    )
    assert partial_pass["combined_percent"] != round(partial_pass["rule_score"] * 100)
    m_pp = build_exam_report_model(partial_pass, student_id="H1", student_name="甲")
    assert "部分动作模板相似度不可用" in m_pp.headline.title
    assert "前手直拳" in m_pp.headline.subtitle
    assert "其余动作的模板成绩" in m_pp.headline.subtitle
    assert "当前综合分为规则暂定分" not in m_pp.headline.subtitle
    assert "其余动作的模板成绩" in render_report_text(m_pp)
    assert "其余动作的模板成绩" in render_exam_html(m_pp)

    partial_viol = recalculate_exam_scores(
        [{**unavail_act, "checks": [viol_chk]}, avail_act],
        scoring_mode="hybrid",
        default_deduction=10.0,
    )
    m_pv = build_exam_report_model(partial_viol, student_id="H2", student_name="乙")
    assert "前手直拳" in m_pv.headline.subtitle
    assert "其余动作的模板成绩" in m_pv.headline.subtitle
    assert "当前综合分为规则暂定分" not in m_pv.headline.subtitle

    all_missing = recalculate_exam_scores(
        [unavail_act, {**unavail_act, "action": "rear_straight"}],
        scoring_mode="hybrid",
        default_deduction=10.0,
    )
    m_all = build_exam_report_model(all_missing, student_id="H3", student_name="丙")
    assert "部分动作模板相似度不可用" not in m_all.headline.title
    assert "当前综合分为规则暂定分" in m_all.headline.subtitle
