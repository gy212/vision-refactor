# -*- coding: utf-8 -*-
"""考试系统无摄像头端到端模拟：工作流执行器 + 占用闸门 + 名单/裁剪 + 异常恢复。

用法（仓库根）:
  .\\.venv\\Scripts\\python.exe scripts/sim_exam_flow.py
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.evaluation import ExamScoringConfig
from core.workflows import (
    ExamCandidate,
    ExamResultRow,
    ExamScorebook,
    ExamSession,
    ExamSessionConfig,
    PresenceGate,
    PresenceGateConfig,
    align_frame_counts,
    close_scorebook_no_flush,
    export_exam_batch_html,
    import_roster_xlsx,
    load_exam_session,
    prepare_exam_pair,
    save_exam_session,
    write_import_template,
    write_scorebook_xlsx,
)
from scripts.exam_sim_harness import (
    ExamSimRuntime,
    SimReporter,
    next_call_or_done,
    sim_student,
    tick_until,
    wait_phase,
)

_S8_CFG = ExamSessionConfig(0.1, 0.1, 0.2, 0.3, 0.5)


def _advance_next_wait(runtime: ExamSimRuntime, t: float) -> float:
    t += 0.6
    runtime.tick(t)
    return wait_phase(runtime, t, {"wait_enter"})


def _verify_persisted_exam(
    reporter: SimReporter,
    score_path: Path,
    run_dir: Path,
    expected_run_id: str,
    expected_rows: list[tuple[str, str, int | None]],
) -> None:
    """在 ``close()`` 前独立回读 ``scores.xlsx`` 与 ``exam_session.json``。"""
    ok = score_path.is_file() and score_path.stat().st_size > 0
    reporter.check("scorebook xlsx exists", ok, str(score_path))
    if ok:
        wb = openpyxl.load_workbook(score_path, read_only=True)
        try:
            values = list(wb.active.iter_rows(values_only=True))
        finally:
            wb.close()
        actual = [(r[2], r[7], r[4]) for r in values[1:]]
        reporter.check("xlsx rows match", actual == expected_rows, str(actual))
    loaded = load_exam_session(run_dir)
    try:
        reporter.check("session json run_id", loaded.run_id == expected_run_id, repr(loaded.run_id))
        completed = [r for r in loaded.scorebook.rows if r.status == "completed"]
        seg_ids = [r.segment_id for r in completed if r.segment_id]
        want_done = sum(1 for _, st, _ in expected_rows if st == "completed")
        reporter.check(
            "session json completed rows",
            len(completed) == want_done and len(set(seg_ids)) == want_done,
            str(seg_ids),
        )
    finally:
        close_scorebook_no_flush(loaded.scorebook)


def scenario_1(reporter: SimReporter) -> None:
    reporter.log("\n=== SCENARIO 1: 3 人无人干预闭环 ===")
    cfg = ExamSessionConfig(1.5, 2.0, 0.8, 2.0, 3.0)
    cands = [
        ExamCandidate(i, f"202600{i}", n, "一班") for i, n in enumerate(("张三", "李四", "王五"), 1)
    ]
    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "exam_s1"
        score_path = run_dir / "scores.xlsx"
        with ExamSimRuntime.create(
            cfg, cands, score_path=score_path, run_dir=run_dir, run_id="sim_run", reporter=reporter
        ) as sim:
            t, t0_wall = 0.0, time.perf_counter()
            sim.start_exam(now=t, run_id="sim_run")
            reporter.check("phase after start", sim.session.phase == "calling", sim.session.phase)
            for i in range(3):
                t = wait_phase(sim, t, {"wait_enter", "completed"})
                if sim.session.phase == "completed":
                    break
                reporter.check(f"S{i + 1} wait_enter", sim.session.phase == "wait_enter")
                enter_at = t + 0.5
                t = sim_student(
                    sim, t0=t, enter_at=enter_at, leave_at=enter_at + cfg.enter_stable_s + 5.0
                )
                reporter.log(f"  student {i + 1} done at t={t:.1f}s phase={sim.session.phase}")
                t = tick_until(sim, t, 40, next_call_or_done, dt=0.1)
            t = tick_until(sim, t, 50, lambda s: s.phase == "completed", dt=0.1)
            wall = time.perf_counter() - t0_wall
            reporter.check("final phase completed", sim.session.phase == "completed")
            reporter.check("manual unlocked", not sim.ui.manual_locked)
            reporter.check("3 begins", len(sim.recorder.begins) == 3, str(sim.recorder.begins))
            reporter.check("3 ends non-discard", sum(not d for _, d, _ in sim.recorder.ends) == 3)
            reporter.check("3 bind calls", len(sim.scorebook.bind_calls) == 3)
            reporter.check("1 export flush", sim.scorebook.flush_calls == 1)
            completed = [r for r in sim.scorebook.rows if r.status == "completed"]
            detail = str([(r.candidate.name, r.combined_percent) for r in completed])
            reporter.check("3 completed scores", len(completed) == 3, detail)
            reporter.check("export status visible", any("成绩已写入" in s for s in sim.ui.statuses))
            expected = [(n, "completed", 83) for n in ("张三", "李四", "王五")]
            _verify_persisted_exam(reporter, score_path, run_dir, "sim_run", expected)
            reporter.log(f"  sim clock t={t:.1f}s wall={wall * 1000:.0f}ms")


def scenario_2(reporter: SimReporter) -> None:
    reporter.log("\n=== SCENARIO 2: skip / force_finish / 录制中 skip / 重考 ===")
    cfg = ExamSessionConfig(0.5, 0.5, 0.5, 1.0, 3.0)
    cands = [ExamCandidate(i, f"A{i}", n) for i, n in enumerate(("甲", "乙", "丙", "丁"), 1)]
    with ExamSimRuntime.create(cfg, cands, run_id="s2", reporter=reporter) as sim:
        sim.start_exam(now=0.0, run_id="s2")
        t = wait_phase(sim, 0.0, {"wait_enter"})
        reporter.check("S2 wait_enter for 甲", sim.session.phase == "wait_enter")
        sim.dispatch("skip_current", now=t)
        reporter.check("甲 skipped", sim.session.rows[0].status == "skipped")

        t = _advance_next_wait(sim, t)
        t = sim_student(sim, t0=t, enter_at=t + 0.2, leave_at=t + 0.5, force_finish=True)
        reporter.check("乙 force completed", sim.session.rows[1].status == "completed")

        t = _advance_next_wait(sim, t)
        t = sim_student(sim, t0=t, enter_at=t + 0.2, leave_at=t + 10.2, skip_while_recording=True)
        reporter.check("丙 skipped discard", sim.session.rows[2].status == "skipped")
        reporter.check("has discard end", any(d for _, d, _ in sim.recorder.ends))

        t = _advance_next_wait(sim, t)
        t = sim_student(sim, t0=t, enter_at=t + 0.3, leave_at=t + 4.8)
        t = tick_until(sim, t, 40, lambda s: s.phase == "completed", dt=0.1)
        reporter.check("S2 completed", sim.session.phase == "completed")
        reporter.check("3 bind calls (甲 unbound)", len(sim.scorebook.bind_calls) == 3)
        skip_ids = [rid for rid, f in sim.scorebook.update_calls if f.get("status") == "skipped"]
        reporter.check("丙 skipped via UPDATE_ROW", sim.session.rows[2].row_id in skip_ids)

        row = sim.queue_retest(cands[0])
        reporter.check(
            "retest attempt 2 ready", row.attempt_index == 2 and sim.session.phase == "ready"
        )


def scenario_3(reporter: SimReporter) -> None:
    reporter.log("\n=== SCENARIO 3: exam_clip 帧截齐 + 裁剪 ===")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        def write_vid(path: Path, n: int, move_range: tuple[int, int]) -> None:
            w, h = 80, 60
            wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
            for i in range(n):
                fr = np.zeros((h, w, 3), np.uint8)
                if move_range[0] <= i < move_range[1]:
                    fr[:] = (i % 50 + 20, 40, 40)
                    cv2.rectangle(fr, (i % 40, 10), (i % 40 + 20, 50), (200, 200, 200), -1)
                else:
                    fr[:] = (10, 10, 10)
                wr.write(fr)
            wr.release()

        front, side = root / "f.mp4", root / "s.mp4"
        write_vid(front, 90, (25, 65))
        write_vid(side, 85, (25, 65))
        n, _ = align_frame_counts(90, 85)
        reporter.check("align min", n == 85, str(n))
        t0 = time.perf_counter()
        clip = prepare_exam_pair(front, side, front_frames=90, side_frames=85, out_dir=root / "out")
        elapsed = time.perf_counter() - t0
        reporter.check("clip equal frames", clip.front_frames == clip.side_frames)
        reporter.check("clip non-empty", clip.front_frames > 0)
        reporter.check("clip files exist", clip.front_path.is_file() and clip.side_path.is_file())
        reporter.check("clip under 5s", elapsed < 5.0, f"{elapsed:.2f}s")
        reporter.log(
            f"  clip frames={clip.front_frames} elapsed={elapsed:.2f}s warnings={clip.warnings[:3]}"
        )


def scenario_4(reporter: SimReporter) -> None:
    reporter.log("\n=== SCENARIO 4: Excel 导入/导出 ===")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tpl = root / "tpl.xlsx"
        write_import_template(tpl)
        cands = import_roster_xlsx(tpl)
        reporter.check("import 2 rows", len(cands) == 2)
        out = root / "out.xlsx"
        rows = [
            ExamResultRow(
                candidate=cands[0],
                status="completed",
                front_score=0.8,
                side_score=0.9,
                combined_percent=85,
                combined_score=0.85,
            ),
            ExamResultRow(candidate=cands[1], status="skipped"),
        ]
        write_scorebook_xlsx(out, rows)
        reporter.check("export exists", out.is_file())


def _fast_runtime(n_students: int, reporter: SimReporter) -> ExamSimRuntime:
    cfg = ExamSessionConfig(0.3, 0.2, 0.3, 0.5, 1.0)
    cands = [ExamCandidate(i + 1, f"S{i + 1:03d}", f"学员{i + 1}") for i in range(n_students)]
    return ExamSimRuntime.create(
        cfg, cands, run_id="s5", reporter=reporter, quiet=(n_students > 10)
    )


def scenario_5(reporter: SimReporter, n_students: int = 50) -> None:
    reporter.log(f"\n=== SCENARIO 5: {n_students} 人快速模拟 ===")
    with _fast_runtime(n_students, reporter) as sim:
        t, t0 = 0.0, time.perf_counter()
        sim.start_exam(now=t, run_id="s5")
        for i in range(n_students):
            t = wait_phase(sim, t, {"wait_enter", "completed"}, limit=30)
            if sim.session.phase == "completed":
                break
            if sim.session.phase != "wait_enter":
                reporter.check(f"S5-{i + 1} wait_enter", False, sim.session.phase)
            enter_at = t + 0.15
            t = sim_student(sim, t0=t, enter_at=enter_at, leave_at=enter_at + 1.8, dt=0.05)
            t = tick_until(sim, t, 30, next_call_or_done, dt=0.05)
            if (i + 1) % 10 == 0 or (i + 1) == n_students:
                reporter.log(
                    f"  progress {i + 1}/{n_students} sim_t={t:.1f}s "
                    f"begins={len(sim.recorder.begins)} phase={sim.session.phase}"
                )
        t = tick_until(sim, t, 80, lambda s: s.phase == "completed", dt=0.05)
        wall = time.perf_counter() - t0
        reporter.check(f"{n_students}-person completed", sim.session.phase == "completed")
        reporter.check(f"{n_students} begins", len(sim.recorder.begins) == n_students)
        reporter.check(f"{n_students} bind calls", len(sim.scorebook.bind_calls) == n_students)
        reporter.check("s5 single export flush", sim.scorebook.flush_calls == 1)
        reporter.check(
            f"{n_students} completed rows",
            sum(r.status == "completed" for r in sim.scorebook.rows) == n_students,
        )
        wall_limit = 5.0 if n_students <= 10 else 30.0
        reporter.check(
            f"{n_students}-person wall < {wall_limit}s", wall < wall_limit, f"{wall:.3f}s"
        )
        per = wall / max(1, n_students)
        reporter.log(
            f"  sim t={t:.1f}s wall={wall * 1000:.0f}ms begins={len(sim.recorder.begins)} "
            f"per_student_wall={per * 1000:.2f}ms"
        )


def scenario_6(reporter: SimReporter) -> None:
    reporter.log("\n=== SCENARIO 6: 闸门防误触发 ===")
    gate = PresenceGate(PresenceGateConfig(enter_stable_s=0.8, empty_hold_s=2.0, min_record_s=3.0))
    gate.begin_wait_enter()
    ev = [
        e for tt in np.arange(0, 0.5, 0.1) for e in gate.update(True, float(tt), mode="wait_enter")
    ]
    ev.extend(gate.update(False, 0.5, mode="wait_enter"))
    reporter.check("no enter on flash", len(ev) == 0, str(ev))

    gate.begin_wait_enter()
    ev = [
        e for tt in np.arange(0, 1.0, 0.1) for e in gate.update(True, float(tt), mode="wait_enter")
    ]
    reporter.check("enter after 0.8s", any(e.kind == "enter_stable" for e in ev), str(ev))

    gate.begin_recording(0.0)
    ev = [e for tt in (0.5, 1.0, 1.5, 2.0, 2.5) for e in gate.update(False, tt, mode="recording")]
    reporter.check("no empty before min_record", not any(e.kind == "empty_stable" for e in ev))
    ev2 = gate.update(False, 3.0, mode="recording")
    reporter.check("empty at min_record+hold", any(e.kind == "empty_stable" for e in ev2))


def _sample_v2_scoring() -> dict[str, Any]:
    return {
        "scoring_mode": "rules_only",
        "stance": "left",
        "similarity_weight": 0.0,
        "rule_weight": 1.0,
        "similarity_score": None,
        "rule_score": 0.95,
        "combined_score": 0.95,
        "combined_percent": 95,
        "violation_count": 1,
        "pass_count": 2,
        "unable_count": 0,
        "needs_review_count": 0,
        "total_deduction_points": 5.0,
        "actions": [
            {
                "action": "front_straight",
                "action_label": "前手直拳",
                "similarity_score": None,
                "rule_score": 0.95,
                "final_score": 0.95,
                "total_deduction_points": 5.0,
                "violation_count": 1,
                "pass_count": 2,
                "unable_count": 0,
                "needs_review_count": 0,
                "checks": [
                    {
                        "check_id": "stance:start:front:stance_elbow",
                        "phase": "start",
                        "name": "前手肘角",
                        "machine_status": "violation",
                        "effective_status": "violation",
                        "deduction_points": 5.0,
                        "applied_deduction": 5.0,
                    }
                ],
            }
        ],
    }


def scenario_7(reporter: SimReporter) -> None:
    reporter.log("\n=== SCENARIO 7: v2 持久化续考 + 复核重算 + Excel/HTML 导出 ===")
    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "exam_sim_v2"
        cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")
        cands = [
            ExamCandidate(1, "V2_01", "赵一", "一班"),
            ExamCandidate(2, "V2_02", "钱二", "一班"),
        ]
        book = ExamScorebook(
            path=run_dir / "成绩汇总.xlsx", run_dir=run_dir, exam_config=cfg, run_id="sim_v2"
        )
        try:
            book.load_candidates(cands)
            book.update_row(
                book.rows[0],
                status="completed",
                combined_score=0.95,
                combined_percent=95,
                scoring_mode="rules_only",
                rule_score=0.95,
                violation_count=1,
                pass_count=2,
                total_deduction_points=5.0,
                action_scores={"前手直拳": 0.95},
                exam_scoring=_sample_v2_scoring(),
            )
            book.apply_review_override(
                0, "front_straight", "stance:start:front:stance_elbow", "pass", "撤销"
            )
            save_exam_session(run_dir, book, phase="aborted")
        finally:
            book.close()
        loaded = load_exam_session(run_dir)
        try:
            reporter.check(
                "v2 loaded resumable", loaded.can_resume and len(loaded.pending_queue) == 1
            )
            reporter.check(
                "v2 review score persisted", loaded.scorebook.rows[0].combined_percent == 100
            )
            resumed = ExamSession.resume(loaded)
            reporter.check(
                "v2 resumed at candidate 2", resumed.pointer == 1 and resumed.phase == "ready"
            )
            html_files = export_exam_batch_html(loaded.scorebook, run_dir / "html")
            reporter.check(
                "v2 batch html exported", len(html_files) == 1 and html_files[0].is_file()
            )
        finally:
            loaded.scorebook.close()


def _s8_runtime(
    reporter: SimReporter, cands: list[ExamCandidate], run_id: str, **kw: Any
) -> ExamSimRuntime:
    return ExamSimRuntime.create(_S8_CFG, cands, run_id=run_id, reporter=reporter, quiet=True, **kw)


def _trigger_enter_stable(sim: ExamSimRuntime, t: float) -> float:
    sim.presence(False, t)
    sim.presence(True, t + 0.1)
    sim.presence(True, t + 0.35)
    return t + 0.35


def _sim_async_confirm_and_retry(reporter: SimReporter) -> None:
    with _s8_runtime(
        reporter, [ExamCandidate(1, "S8_1", "周六")], "s8_retry", auto_confirm=False
    ) as sim:
        sim.start_exam(now=0.0, run_id="s8_retry")
        t = wait_phase(sim, 0.0, {"wait_enter"})
        sim.recorder.queue_immediate_failure("stopping")
        t = _trigger_enter_stable(sim, t)
        row = sim.session.rows[0]
        sb = sim.scorebook
        reporter.check(
            "sync begin failure retries",
            row.status == "failed" and row.error_code == "begin_failed" and not sb.bind_calls,
        )
        t = _trigger_enter_stable(sim, t + 0.1)
        p1 = sim.recorder.latest_pending()
        reporter.check(
            "no bind before confirm",
            not sb.bind_calls and row.segment_id is None and "考试开始" not in sim.announcer.texts,
        )
        p1.confirm("侧面：首帧写出超时")
        reporter.check(
            "async confirm failure keeps row",
            row.status == "failed"
            and row.error_message == "侧面：首帧写出超时"
            and sim.session.pointer == 0,
        )
        t = _trigger_enter_stable(sim, t + 0.1)
        p2 = sim.recorder.latest_pending()
        p1.confirm(None)
        reporter.check("stale confirm ignored", not sb.bind_calls and row.segment_id is None)
        p2.confirm(None)
        p2.confirm(None)
        rec_n = sum(f.get("status") == "recording" for _, f in sb.update_calls)
        reporter.check(
            "single bind and update",
            len(sb.bind_calls) == 1 and rec_n == 1 and row.segment_id == p2.segment.segment_id,
        )


def _sim_late_confirm_after_stop(reporter: SimReporter) -> None:
    cands = [ExamCandidate(1, "S8_2", "孙七"), ExamCandidate(2, "S8_3", "郑八")]
    with _s8_runtime(reporter, cands, "s8_stop", auto_confirm=False) as sim:
        sim.start_exam(now=0.0, run_id="s8_stop")
        t = _trigger_enter_stable(sim, wait_phase(sim, 0.0, {"wait_enter"}))
        p1 = sim.recorder.latest_pending()
        sim.dispatch("skip_current", now=t + 0.05)
        p1.confirm(None)
        p1.confirm("late error")
        t = _trigger_enter_stable(sim, wait_phase(sim, t + 0.2, {"wait_enter"}))
        p2 = sim.recorder.latest_pending()
        sim.stop_session(now=t + 0.05)
        p2.confirm(None)
        p2.confirm("late error")
        reporter.check(
            "late confirms after stop ignored",
            not sim.scorebook.bind_calls
            and "考试开始" not in sim.announcer.texts
            and sim.session.phase == "aborted"
            and not sim.ui.manual_locked,
        )


def _sim_recording_fail_and_export_retry(reporter: SimReporter) -> None:
    cands = [ExamCandidate(1, "S8_4", "陈九")]
    write_locked = True

    def controlled_write(path: Path, rows: list[ExamResultRow]) -> None:
        if write_locked:
            raise PermissionError("locked by excel")
        write_scorebook_xlsx(path, rows)

    with tempfile.TemporaryDirectory() as td:
        run_dir, score_path = Path(td) / "exam_s8", Path(td) / "exam_s8" / "scores.xlsx"
        with _s8_runtime(
            reporter,
            cands,
            "s8_export",
            score_path=score_path,
            run_dir=run_dir,
            write_fn=controlled_write,
            auto_score=False,
        ) as sim:
            sim.start_exam(now=0.0, run_id="s8_export")
            t = wait_phase(sim, 0.0, {"wait_enter"})
            t = sim_student(sim, t0=t, enter_at=t + 0.1, leave_at=t + 0.8)
            sim.fail_segment(
                sim.session.rows[0].segment_id or "",
                error_code="side_recording_failed",
                message="侧面录像失败",
            )
            retest = sim.queue_retest(cands[0])
            reporter.check(
                "post-record fail and retest ready",
                sim.session.rows[0].status == "failed"
                and retest.attempt_index == 2
                and sim.session.phase == "ready",
            )
            sim.start_exam(now=t + 0.1, run_id="s8_export")
            t = wait_phase(sim, t + 0.1, {"wait_enter"})
            t = sim_student(sim, t0=t, enter_at=t + 0.1, leave_at=t + 0.8)
            sim.complete_segment(retest.segment_id or "", combined_percent=91)
            sim.export_now()
            reporter.check(
                "export lock error visible",
                not score_path.exists()
                and "scorebook_locked" in (sim.scorebook.write_error or "")
                and any("scorebook_locked" in s for s in sim.ui.statuses),
            )
            write_locked = False
            sim.export_now()
            reporter.check(
                "export retry succeeds",
                sim.scorebook.write_error is None and "成绩已写入" in sim.ui.statuses[-1],
            )
            _verify_persisted_exam(
                reporter,
                score_path,
                run_dir,
                "s8_export",
                [("陈九", "failed", None), ("陈九", "completed", 91)],
            )


def scenario_8(reporter: SimReporter) -> None:
    reporter.log("\n=== SCENARIO 8: 异步确认 / 失败重试 / 晚到作废 / 导出失败 ===")
    _sim_async_confirm_and_retry(reporter)
    _sim_late_confirm_after_stop(reporter)
    _sim_recording_fail_and_export_retry(reporter)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="考试流程无摄像头模拟")
    parser.add_argument("--students", type=int, default=50, help="场景5压力测试人数（默认 50）")
    parser.add_argument("--only-stress", action="store_true", help="只跑场景5压力测试")
    args = parser.parse_args(argv)
    reporter = SimReporter()
    if not args.only_stress:
        scenario_1(reporter)
        scenario_2(reporter)
        scenario_3(reporter)
        scenario_4(reporter)
    scenario_5(reporter, n_students=max(1, int(args.students)))
    if not args.only_stress:
        scenario_6(reporter)
        scenario_7(reporter)
        scenario_8(reporter)
    reporter.log("\n" + "=" * 50)
    reporter.log(f"RESULT: {reporter.passed} passed, {reporter.failed} failed")
    if reporter.failed:
        return 1
    reporter.log("SIMULATION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
