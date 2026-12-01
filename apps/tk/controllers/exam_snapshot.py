# -*- coding: utf-8 -*-
"""考试控制器辅助：台账建立与移交、场次快照持久化、开考预检、ROI 校验与工作台文案格式化。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
import logging
from pathlib import Path
import time
from typing import Any

from core.foundation import EXAM_ROI, EXAM_ROI_ROTATE, PreferenceStore
from core.workflows import (
    IDLE_PHASES,
    ExamResultRow,
    ExamScorebook,
    ExamSession,
    ExamSessionConfig,
    PresenceGateConfig,
    PresenceRecordingCycle,
    exam_config_to_dict,
    save_exam_session,
)

from apps.tk.controllers.exam_rules import (
    NO_SCOREBOOK_TEXT,
    NO_SELECTION_TEXT,
    exam_start_guard,
    phase_label,
    retest_refusal,
    retest_resume_prompt,
    roi_problem,
    scoring_mode_label,
    start_refusal,
)

_logger = logging.getLogger(__name__)


def run_cleanup(step_name: str, fn: Callable[[], Any]) -> None:
    """执行收尾清理动作并在失败时记录告警，避免掩盖后续清理步骤。"""
    try:
        fn()
    except Exception:
        _logger.warning("考试控制器清理步骤失败：%s", step_name, exc_info=True)


def release_exam_locks(host: Any, occupancy: Any) -> None:
    """统一解除冻结考试配置、站位门控、考试模式与手动录制锁。"""
    if hasattr(host, "set_exam_scoring_config"):
        host.set_exam_scoring_config(None)
    for label, release in (
        ("disarm_occupancy", lambda: occupancy.arm(False)),
        ("exit_exam_mode", lambda: host.set_exam_mode(False)),
        ("unlock_manual_record", lambda: host.lock_manual_record(False)),
    ):
        run_cleanup(label, release)


def build_presence_cycle(timing: ExamSessionConfig) -> PresenceRecordingCycle:
    """按最新节拍配置构造进退场检测门控。"""
    return PresenceRecordingCycle(
        PresenceGateConfig(
            enter_stable_s=timing.enter_stable_s,
            empty_hold_s=timing.empty_hold_s,
            min_record_s=timing.min_record_s,
        )
    )


def session_state_signature(session: ExamSession) -> tuple[Any, ...]:
    """生成用于增量节流保存的场次状态签名。"""
    rows_sig = tuple((r.row_id, r.status, r.combined_percent, len(r.reviews)) for r in session.rows)
    return (session.phase, session.pointer, session.run_id, rows_sig)


def persist_exam_snapshot(
    run_dir: Path | None,
    scorebook: Any,
    session: ExamSession,
    *,
    exam_config: Any,
    last_sig: tuple[Any, ...] | None = None,
    force: bool = False,
) -> tuple[Any, ...] | None:
    """场次状态或台账行变更时自动原子写入 ``exam_session.json``。"""
    if run_dir is None or not isinstance(scorebook, ExamScorebook):
        return last_sig
    scorebook.session_phase = session.phase
    sig = session_state_signature(session)
    if not force and sig == last_sig:
        return last_sig
    try:
        save_exam_session(
            run_dir,
            scorebook,
            phase=session.phase,
            pending_queue=scorebook.pending_candidates(),
            exam_config=exam_config or scorebook.exam_config,
            run_id=session.run_id,
            session_config=asdict(session.config),
        )
    except Exception:
        _logger.warning("保存考试场次快照失败：%s", run_dir, exc_info=True)
    return sig


def ensure_exam_scorebook(
    host: Any,
    session: ExamSession,
    scorebook: Any,
    run_dir: Path | None,
    exam_config: Any,
) -> tuple[Any, Path | None, str]:
    """确保当前场次已创建或挂载台账，并同步注册到全局台账表。"""
    if scorebook is None:
        run_id = time.strftime("%Y%m%d_%H%M%S")
        run_dir = Path(host.exam_record_dir()) / f"exam_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        scorebook = ExamScorebook(
            path=run_dir / "成绩汇总.xlsx",
            run_dir=run_dir,
            exam_config=exam_config,
            roster=[r.candidate for r in session.rows],
            run_id=run_id,
            session_phase=session.phase,
        )
        scorebook.load_candidates([r.candidate for r in session.rows])
    else:
        run_id = session.run_id or time.strftime("%Y%m%d_%H%M%S")
        if isinstance(scorebook, ExamScorebook) and exam_config is not None:
            scorebook.exam_config = exam_config_to_dict(exam_config)
    session.rows = scorebook.rows
    host.exam_scorebooks.register(run_id, scorebook)
    return scorebook, run_dir, run_id


def hand_over_scorebook(host: Any, scorebook: Any) -> None:
    """将退出考试时的台账冲刷落盘；仍有后台评分行时转交独立宿主托管。"""
    run_cleanup("scorebook_flush", scorebook.flush)
    if any(row.status == "processing" for row in scorebook.rows):
        host.exam_scorebooks.detach(scorebook)
        return
    run_cleanup("scorebook_close", scorebook.close)


def save_validated_roi(
    values: Callable[[], Sequence[float]],
    *,
    host: Any,
    occupancy: Any,
    view: Any,
) -> tuple[float, float, float, float] | None:
    """校验、持久化并向站位检测器分发 ROI。"""
    try:
        roi = tuple(float(v) for v in values())
    except Exception:
        view.error("ROI", "ROI 数值无效")
        return None
    problem = roi_problem(roi)
    if problem:
        view.error("ROI", problem)
        return None
    try:
        rotate = int(host.exam_primary_rotation())
    except Exception:
        rotate = 0
    PreferenceStore().update({EXAM_ROI: roi, EXAM_ROI_ROTATE: rotate})
    view.set_roi(roi)
    occupancy.set_roi(roi)
    view.set_status("ROI 已保存")
    return roi  # type: ignore[return-value]


def preflight_and_guard_start(
    host: Any,
    session: ExamSession,
    *,
    exam_config: Any,
    auto_start_dual: bool,
    can_resume: bool,
) -> str | None:
    """汇总开考前配置检查与宿主前置检查；通过返回 None，否则返回首条错误。"""
    if exam_config is not None:
        if can_resume and session.phase == "aborted":
            session.phase = "ready"
        errors = exam_start_guard(session, exam_config, can_resume=can_resume)
        if errors:
            return errors[0]
        problems = host.exam_preflight(exam_config=exam_config, auto_start_dual=auto_start_dual)
        return problems[0] if problems else None
    refusal = start_refusal(session)
    if refusal:
        return refusal
    problems = host.exam_preflight()
    return problems[0] if problems else None


def resolve_retest_target(
    session: ExamSession,
    row_by_id: Mapping[str, ExamResultRow],
    selected: tuple[str, str] | None,
) -> ExamResultRow | None:
    """解析重考操作目标行：优先当前表格选中行，其次当前进行中考生。"""
    if selected is not None:
        row_id, student_id = selected
        row = row_by_id.get(row_id)
        if row is not None or not student_id:
            return row
        return next((r for r in session.rows if r.candidate.student_id == student_id), None)
    if session.current is not None and session.phase not in IDLE_PHASES:
        return session.current
    return None


def begin_dual_launch(controller: Any, run_id: str, exam_config: Any) -> bool:
    """挂起等待双摄会话就绪，并在就绪后自动切入 ``start_exam``。"""
    controller.set_pending_dual(run_id, exam_config)
    controller.host.set_exam_mode(True)
    controller.host.lock_manual_record(True)
    controller.status("正在拉起双摄，就绪后自动开始考试…")
    controller.notify_sync()
    try:
        controller.host.start_dual_session()
    except Exception as exc:
        cancel_dual_launch(controller, error_msg=f"双摄启动失败：{exc}")
        return False
    if not controller.is_alive():
        controller.clear_pending_dual()
        return False
    if controller.host.is_dual_ready():
        finish_dual_launch(controller)
    elif not controller.host.is_session_active():
        cancel_dual_launch(controller, error_msg="双摄未启动，请检查摄像头后重试")
        return False
    return True


def finish_dual_launch(controller: Any) -> None:
    """双摄就绪后消费挂起信息并正式启动考试状态机。"""
    pending = controller.pop_pending_dual()
    if pending is not None and controller.is_alive():
        controller.launch_exam_session(pending["run_id"])


def cancel_dual_launch(controller: Any, *, error_msg: str = "") -> None:
    """双摄未就绪或中途取消时撤销锁与模式并提示原因。"""
    controller.clear_pending_dual()
    release_exam_locks(controller.host, controller.executor.ports.occupancy)
    if error_msg and controller.is_alive():
        controller.alert("无法开考", error_msg, error=True)
    controller.notify_sync()


def execute_retest(
    controller: Any,
    save_roi: Callable[[], bool],
    *,
    config_provider: Callable[[], Any] | None = None,
    auto_start_dual: bool = False,
) -> None:
    """队尾追加同名重考行；若原场次已结束则询问是否立即继续开考。"""
    selected = controller.retest_target()
    if selected is None:
        controller.view.info("重考", NO_SELECTION_TEXT)
        return
    if controller.scorebook is None:
        controller.view.error("重考", NO_SCOREBOOK_TEXT)
        return
    cand = selected.candidate
    same = [r for r in controller.session.rows if r.candidate.student_id == cand.student_id]
    refusal = retest_refusal(selected, same)
    if refusal:
        controller.view.info("重考", refusal)
        return
    phase_before = controller.session.phase
    row = controller.scorebook.append_retest(cand)
    controller.session.rows = controller.scorebook.rows
    controller.session.queue_retest_row(row)
    controller.index_rows()
    controller.refresh_rows()
    controller.view.select_row(row.row_id)
    summary = f"已追加重考：{cand.name} 第{row.attempt_index}次（队尾，学号 {cand.student_id}）"
    controller.view.set_status(summary)
    controller.persist_session(force=True)
    if controller.session.phase == "ready" and phase_before in {"completed", "aborted"}:
        if controller.view.ask("重考已入队", retest_resume_prompt(summary, phase_before)):
            if controller.is_alive() and controller.scorebook is not None:
                cfg = config_provider() if config_provider is not None else controller.exam_config
                controller.start_exam(save_roi, exam_config=cfg, auto_start_dual=auto_start_dual)
        return
    if phase_before not in IDLE_PHASES:
        controller.view.info(
            "重考已入队",
            f"{summary}\n\n考试仍在进行：新行已排在名单最末尾，不会打断当前考生；轮到队尾时才会叫号。",
        )


def teardown_exam_session(controller: Any, *, abort_running: bool) -> None:
    """退出工作台或关闭主窗口时，按模式中止/停会、停播报、落盘并移交台账。"""
    controller.clear_pending_dual()
    try:
        if abort_running:
            if controller.session.phase not in IDLE_PHASES:
                controller.dispatch(controller.session.handle("abort_exam", now=time.monotonic()))
        else:
            controller.executor.dispatch(
                controller.session, "session_stopped", now=time.monotonic()
            )
    except Exception:
        if abort_running:
            run_cleanup(
                "discard_recording",
                lambda: controller.executor.ports.recorder.finish(discard=True),
            )
    release_exam_locks(controller.host, controller.executor.ports.occupancy)
    controller.close_announcer()
    if controller.scorebook is not None:
        controller.persist_session(force=True)
        if abort_running:
            hand_over_scorebook(controller.host, controller.scorebook)
        else:
            run_cleanup("scorebook_flush", controller.scorebook.flush)
            controller.host.exam_scorebooks.detach(controller.scorebook)
        controller.scorebook = None
    controller.finalize_detach()


def candidate_texts(controller: Any) -> tuple[str, str]:
    """格式化工作台顶部「当前考生 / 下一位」提示文案。"""
    sess = controller.session
    if sess.phase not in IDLE_PHASES and sess.current is not None:
        cand = sess.current.candidate
        suffix = f"（第{sess.current.attempt_index}次）" if sess.current.attempt_index > 1 else ""
        current_text = f"当前考生：{cand.order}号 {cand.name}（{cand.student_id}）{suffix}"
        nxt = next((r for r in sess.rows[sess.pointer + 1 :] if r.status == "pending"), None)
        next_text = (
            f"下一位：{nxt.candidate.order}号 {nxt.candidate.name}"
            if nxt is not None
            else "下一位：—（最后一位）"
        )
        return current_text, next_text
    nxt = next((r for r in sess.rows if r.status == "pending"), None)
    next_text = f"下一位：{nxt.candidate.order}号 {nxt.candidate.name}" if nxt else "下一位：—"
    return "当前考生：—", next_text


def session_banner_text(controller: Any, setup: Any) -> str:
    """格式化工作台顶部当前场次摘要横幅。"""
    sess = controller.session
    if controller.scorebook is not None:
        run_label = sess.run_id or (controller.run_dir.name if controller.run_dir else "当前场次")
        cfg = controller.exam_config or setup.load_config()
        return f"场次：{run_label} · {scoring_mode_label(cfg.scoring_mode)} · {phase_label(sess.phase)}"
    if sess.rows:
        return f"场次：未开始（已导入 {len(sess.rows)} 名考生）"
    return "场次：未开始（可先配置考题并导入名单）"
