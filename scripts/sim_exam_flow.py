# -*- coding: utf-8 -*-
"""考试系统无摄像头端到端模拟：状态机 + 占用闸门 + 名单/裁剪。

用法（仓库根）:
  .\\.venv\\Scripts\\python.exe scripts/sim_exam_flow.py
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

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
    export_exam_batch_html,
    import_roster_xlsx,
    load_exam_session,
    prepare_exam_pair,
    save_exam_session,
    write_import_template,
    write_scorebook_xlsx,
)
from scripts.exam_sim_harness import (
    SimApp,
    SimReporter,
    drive_commands,
    next_call_or_done,
    sim_student,
    tick_until,
    wait_phase,
)


def _make_exam(
    cfg: ExamSessionConfig,
    cands: list[ExamCandidate],
    *,
    score_path: Path | None = None,
    throttle_s: float = 0.1,
) -> tuple[ExamSession, ExamScorebook, SimApp, PresenceGate]:
    """按配置与名册初始化一场模拟考试（状态机、成绩簿、宿主替身、站位闸门）。"""
    session = ExamSession(cfg)
    session.load_roster(cands)
    scorebook = ExamScorebook(path=score_path, throttle_s=throttle_s)
    scorebook.load_candidates(cands)
    session.rows = scorebook.rows
    gate = PresenceGate(
        PresenceGateConfig(
            enter_stable_s=cfg.enter_stable_s,
            empty_hold_s=cfg.empty_hold_s,
            min_record_s=cfg.min_record_s,
        )
    )
    return session, scorebook, SimApp(), gate


def _advance_next_wait(session, app, scorebook, gate, t: float, reporter: SimReporter) -> float:
    t += 0.6
    drive_commands(session, session.handle("tick", now=t), app, scorebook, gate, t, reporter)
    return wait_phase(session, app, scorebook, gate, t, {"wait_enter"}, reporter)


def scenario_1(reporter: SimReporter) -> None:
    reporter.log("\n=== SCENARIO 1: 3 人无人干预闭环 ===")
    cfg = ExamSessionConfig(
        post_call_guard_s=1.5,
        inter_student_gap_s=2.0,
        enter_stable_s=0.8,
        empty_hold_s=2.0,
        min_record_s=3.0,
    )
    cands = [
        ExamCandidate(1, "2026001", "张三", "一班"),
        ExamCandidate(2, "2026002", "李四", "一班"),
        ExamCandidate(3, "2026003", "王五", "一班"),
    ]
    with tempfile.TemporaryDirectory() as td:
        score_path = Path(td) / "scores.xlsx"
        session, scorebook, app, gate = _make_exam(cfg, cands, score_path=score_path)
        t = 0.0
        t0_wall = time.perf_counter()
        cmds = session.handle("start_exam", now=t, run_id="sim_run")
        drive_commands(session, cmds, app, scorebook, gate, t, reporter)
        reporter.check("phase after start", session.phase == "calling", session.phase)

        for i in range(3):
            t = wait_phase(session, app, scorebook, gate, t, {"wait_enter", "completed"}, reporter)
            if session.phase == "completed":
                break
            reporter.check(f"S{i + 1} wait_enter", session.phase == "wait_enter", session.phase)
            enter_at = t + 0.5
            leave_at = enter_at + cfg.enter_stable_s + 5.0
            t = sim_student(
                session, app, gate, scorebook, reporter, t0=t, enter_at=enter_at, leave_at=leave_at
            )
            reporter.log(f"  student {i + 1} done at t={t:.1f}s phase={session.phase}")
            for _ in range(40):
                drive_commands(
                    session, session.handle("tick", now=t), app, scorebook, gate, t, reporter
                )
                if next_call_or_done(session):
                    break
                t += 0.1

        for _ in range(50):
            drive_commands(
                session, session.handle("tick", now=t), app, scorebook, gate, t, reporter
            )
            if session.phase == "completed":
                break
            t += 0.1

        wall = time.perf_counter() - t0_wall
        reporter.check("final phase completed", session.phase == "completed", session.phase)
        reporter.check("3 begins", len(app.begins) == 3, str(app.begins))
        non_discard = sum(1 for _, d, _ in app.ends if not d)
        reporter.check("3 ends non-discard", non_discard == 3, str(app.ends))
        completed = [r for r in scorebook.rows if r.status == "completed"]
        detail = str([(r.candidate.name, r.combined_percent) for r in completed])
        reporter.check("3 completed scores", len(completed) == 3, detail)
        scorebook.flush(timeout=2)
        ok = score_path.is_file() and score_path.stat().st_size > 0
        reporter.check(
            "scorebook written",
            ok,
            f"path={score_path} exists={score_path.is_file()} err={scorebook.write_error}",
        )
        scorebook.close()
        reporter.log(f"  sim clock t={t:.1f}s wall={wall * 1000:.0f}ms")


def scenario_2(reporter: SimReporter) -> None:
    reporter.log("\n=== SCENARIO 2: skip / force_finish / 录制中 skip / 重考 ===")
    cfg = ExamSessionConfig(
        post_call_guard_s=0.5,
        inter_student_gap_s=0.5,
        enter_stable_s=0.5,
        empty_hold_s=1.0,
        min_record_s=3.0,
    )
    cands = [
        ExamCandidate(1, "A1", "甲"),
        ExamCandidate(2, "A2", "乙"),
        ExamCandidate(3, "A3", "丙"),
        ExamCandidate(4, "A4", "丁"),
    ]
    session, scorebook, app, gate = _make_exam(cfg, cands)
    t = 0.0
    cmds = session.handle("start_exam", now=t, run_id="s2")
    drive_commands(session, cmds, app, scorebook, gate, t, reporter)

    t = wait_phase(session, app, scorebook, gate, t, {"wait_enter"}, reporter)
    reporter.check("S2 wait_enter for 甲", session.phase == "wait_enter", session.phase)
    drive_commands(
        session, session.handle("skip_current", now=t), app, scorebook, gate, t, reporter
    )
    reporter.check("甲 skipped", session.rows[0].status == "skipped", session.rows[0].status)

    t = _advance_next_wait(session, app, scorebook, gate, t, reporter)
    t = sim_student(
        session,
        app,
        gate,
        scorebook,
        reporter,
        t0=t,
        enter_at=t + 0.2,
        leave_at=t + 0.5,
        force_finish=True,
    )
    reporter.check(
        "乙 force completed", session.rows[1].status == "completed", session.rows[1].status
    )

    t = _advance_next_wait(session, app, scorebook, gate, t, reporter)
    enter_at = t + 0.2
    t = sim_student(
        session,
        app,
        gate,
        scorebook,
        reporter,
        t0=t,
        enter_at=enter_at,
        leave_at=enter_at + 10,
        skip_while_recording=True,
    )
    reporter.check(
        "丙 skipped discard", session.rows[2].status == "skipped", session.rows[2].status
    )
    reporter.check("has discard end", any(d for _, d, _ in app.ends), str(app.ends))

    t = _advance_next_wait(session, app, scorebook, gate, t, reporter)
    enter_at = t + 0.3
    t = sim_student(
        session, app, gate, scorebook, reporter, t0=t, enter_at=enter_at, leave_at=enter_at + 4.5
    )
    for _ in range(40):
        drive_commands(session, session.handle("tick", now=t), app, scorebook, gate, t, reporter)
        if session.phase == "completed":
            break
        t += 0.1
    reporter.check("S2 completed", session.phase == "completed", session.phase)

    row = scorebook.append_retest(cands[0])
    reporter.check("retest attempt 2", row.attempt_index == 2, str(row.attempt_index))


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
        reporter.check(
            "clip equal frames",
            clip.front_frames == clip.side_frames,
            f"{clip.front_frames}/{clip.side_frames}",
        )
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


def _fast_exam(n_students: int) -> tuple[ExamSession, ExamScorebook, SimApp, PresenceGate]:
    """场景 5 用的快节奏考试：缩短各段等待，名册为 n 个编号学员。"""
    cfg = ExamSessionConfig(
        post_call_guard_s=0.3,
        inter_student_gap_s=0.2,
        enter_stable_s=0.3,
        empty_hold_s=0.5,
        min_record_s=1.0,
    )
    cands = [ExamCandidate(i + 1, f"S{i + 1:03d}", f"学员{i + 1}") for i in range(n_students)]
    return _make_exam(cfg, cands)


def scenario_5(reporter: SimReporter, n_students: int = 50) -> None:
    reporter.log(f"\n=== SCENARIO 5: {n_students} 人快速模拟 ===")
    session, scorebook, app, gate = _fast_exam(n_students)
    t = 0.0
    t0 = time.perf_counter()
    quiet = n_students > 10
    drive_commands(
        session,
        session.handle("start_exam", now=t, run_id="s5"),
        app,
        scorebook,
        gate,
        t,
        reporter,
        quiet=quiet,
    )
    for i in range(n_students):
        t = wait_phase(
            session,
            app,
            scorebook,
            gate,
            t,
            {"wait_enter", "completed"},
            reporter,
            limit=30,
            quiet=quiet,
        )
        if session.phase == "completed":
            break
        if session.phase != "wait_enter":
            reporter.check(f"S5-{i + 1} wait_enter", False, session.phase)
        enter_at = t + 0.15
        leave_at = enter_at + 0.3 + 1.5
        t = sim_student(
            session,
            app,
            gate,
            scorebook,
            reporter,
            t0=t,
            enter_at=enter_at,
            leave_at=leave_at,
            dt=0.05,
            quiet=quiet,
        )
        t = tick_until(
            session, app, scorebook, gate, t, 30, next_call_or_done, reporter, quiet=quiet
        )
        if (i + 1) % 10 == 0 or (i + 1) == n_students:
            reporter.log(
                f"  progress {i + 1}/{n_students} sim_t={t:.1f}s "
                f"begins={len(app.begins)} phase={session.phase}"
            )
    t = tick_until(
        session,
        app,
        scorebook,
        gate,
        t,
        80,
        lambda s: s.phase == "completed",
        reporter,
        quiet=quiet,
    )
    wall = time.perf_counter() - t0
    reporter.check(f"{n_students}-person completed", session.phase == "completed", session.phase)
    reporter.check(f"{n_students} begins", len(app.begins) == n_students, str(len(app.begins)))
    reporter.check(
        f"{n_students} completed rows",
        sum(1 for r in scorebook.rows if r.status == "completed") == n_students,
    )
    wall_limit = 5.0 if n_students <= 10 else 30.0
    reporter.check(
        f"{n_students}-person wall < {wall_limit}s",
        wall < wall_limit,
        f"{wall:.3f}s",
    )
    per = wall / max(1, n_students)
    reporter.log(
        f"  sim t={t:.1f}s wall={wall * 1000:.0f}ms begins={len(app.begins)} "
        f"per_student_wall={per * 1000:.2f}ms"
    )


def scenario_6(reporter: SimReporter) -> None:
    reporter.log("\n=== SCENARIO 6: 闸门防误触发 ===")
    gate = PresenceGate(PresenceGateConfig(enter_stable_s=0.8, empty_hold_s=2.0, min_record_s=3.0))
    gate.begin_wait_enter()
    ev = []
    for tt in np.arange(0, 0.5, 0.1):
        ev.extend(gate.update(True, float(tt), mode="wait_enter"))
    ev.extend(gate.update(False, 0.5, mode="wait_enter"))
    reporter.check("no enter on flash", len(ev) == 0, str(ev))

    gate.begin_wait_enter()
    ev = []
    for tt in np.arange(0, 1.0, 0.1):
        ev.extend(gate.update(True, float(tt), mode="wait_enter"))
    reporter.check("enter after 0.8s", any(e.kind == "enter_stable" for e in ev), str(ev))

    gate.begin_recording(0.0)
    ev = []
    for tt in [0.5, 1.0, 1.5, 2.0, 2.5]:
        ev.extend(gate.update(False, float(tt), mode="recording"))
    reporter.check(
        "no empty before min_record", not any(e.kind == "empty_stable" for e in ev), str(ev)
    )
    ev2 = gate.update(False, 3.0, mode="recording")
    reporter.check("empty at min_record+hold", any(e.kind == "empty_stable" for e in ev2), str(ev2))


def scenario_7(reporter: SimReporter) -> None:
    reporter.log("\n=== SCENARIO 7: v2 持久化续考 + 复核重算 + Excel/HTML 导出 ===")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        run_dir = root / "exam_sim_v2"
        cfg = ExamScoringConfig(actions=("front_straight",), scoring_mode="rules_only")
        cands = [
            ExamCandidate(1, "V2_01", "赵一", "一班"),
            ExamCandidate(2, "V2_02", "钱二", "一班"),
        ]
        book = ExamScorebook(
            path=run_dir / "成绩汇总.xlsx", run_dir=run_dir, exam_config=cfg, run_id="sim_v2"
        )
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
            exam_scoring={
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
            },
        )
        book.apply_review_override(
            0, "front_straight", "stance:start:front:stance_elbow", "pass", "撤销"
        )
        save_exam_session(run_dir, book, phase="aborted")
        book.close()

        loaded = load_exam_session(run_dir)
        reporter.check("v2 loaded resumable", loaded.can_resume and len(loaded.pending_queue) == 1)
        reporter.check(
            "v2 review score persisted", loaded.scorebook.rows[0].combined_percent == 100
        )
        resumed = ExamSession.resume(loaded)
        reporter.check(
            "v2 resumed at candidate 2", resumed.pointer == 1 and resumed.phase == "ready"
        )
        html_files = export_exam_batch_html(loaded.scorebook, run_dir / "html")
        reporter.check("v2 batch html exported", len(html_files) == 1 and html_files[0].is_file())
        loaded.scorebook.close()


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
    reporter.log("\n" + "=" * 50)
    reporter.log(f"RESULT: {reporter.passed} passed, {reporter.failed} failed")
    if reporter.failed:
        return 1
    reporter.log("SIMULATION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
