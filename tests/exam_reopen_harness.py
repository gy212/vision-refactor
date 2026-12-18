# -*- coding: utf-8 -*-
"""考试重开与录后回填可控时序测试夹具：无头工作台、线程安全 UI 泵、可阻塞评分步骤与单写者跟踪器。"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import openpyxl
import pytest

from core.evaluation import ExamScoringConfig, recalculate_exam_scores
from core.foundation import Cancelled, CancelToken
from core.live import LiveControls
from core.recording import (
    FinishedSegment,
    ProcessingPlan,
    ResultSpec,
    SegmentMeta,
    SegmentRef,
    Terminal,
    ViewRecording,
)
from core.workflows import (
    EXAM_SESSION_FILENAME,
    ExamResultRow,
    ExamScorebook,
    ModeManager,
    ScorebookRegistry,
    WorkflowHost,
)
from tests.tk_headless_doubles import FakeWidget


class _VarStub:
    def __init__(self, value: Any = "") -> None:
        self.value = value

    def get(self) -> Any:
        return self.value

    def set(self, value: Any) -> None:
        self.value = value


class _TreeStub(FakeWidget):
    def __init__(self, master: Any = None, **kw: Any) -> None:
        super().__init__(master, **kw)
        self._items, self._order, self._sel = {}, [], ()

    def bind(self, _seq: str, _fn: Any) -> None:
        pass

    def insert(self, _p: str, _idx: str, *, iid: str = "", values: Any = (), **_kw: Any) -> str:
        key = str(iid or f"row_{len(self._order)}")
        self._items[key] = {"values": tuple(values)}
        if key not in self._order:
            self._order.append(key)
        return key

    def item(self, iid: str, option: str | None = None, **kw: Any) -> Any:
        if kw and iid in self._items:
            return self._items[iid].update(kw)
        return self._items[iid][option] if option else self._items[iid]

    def move(self, iid: str, _p: str, _idx: str) -> None:
        if iid in self._order:
            self._order.remove(iid)
            self._order.append(iid)

    def delete(self, *iids: Any) -> None:
        for iid in iids:
            self._items.pop(str(iid), None)
            if str(iid) in self._order:
                self._order.remove(str(iid))
        self._sel = tuple(s for s in self._sel if s in self._items)

    def get_children(self) -> tuple[str, ...]:
        return tuple(self._order)

    def selection_set(self, iid: str) -> None:
        self._sel = (str(iid),) if str(iid) in self._items else ()

    def selection(self) -> tuple[str, ...]:
        return self._sel


class QueuedDispatcher:
    """线程安全的无头 UI 投递器，模拟 ``UiDispatcher`` 的 ``post`` / ``pump`` / 关窗语义。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: deque[Any] = deque()
        self.closed = False
        self.destroyed = False

    def post(self, cb: Any, *, during_close: bool = False) -> bool:
        with self._lock:
            if self.destroyed or (self.closed and not during_close):
                return False
            self._queue.append(cb)
            return True

    def close(self) -> None:
        with self._lock:
            self.closed = True

    def destroy(self) -> None:
        with self._lock:
            self.closed = True
            self.destroyed = True
            self._queue.clear()

    def pump(self) -> int:
        ran = 0
        while True:
            with self._lock:
                if not self._queue:
                    return ran
                cb = self._queue.popleft()
            cb()
            ran += 1


class GatedScoreStep:
    """可控时序录后评分步骤：进入 analysis 线后阻塞在 ``release`` 事件上，支持取消与提交保护。"""

    lane = "analysis"

    def __init__(
        self,
        result_payload: dict[str, Any],
        *,
        commit_before_wait: bool = False,
    ) -> None:
        self.result_payload = result_payload
        self.commit_before_wait = commit_before_wait
        self.started = threading.Event()
        self.release = threading.Event()

    def run(self, ctx: Any, token: CancelToken) -> Terminal:
        ctx.publish("comparing", "后台评分中")
        if self.commit_before_wait:
            ctx.commit_point()
        self.started.set()
        while not self.release.wait(timeout=0.01):
            if token.cancelled or ctx.stop_evt.is_set():
                raise Cancelled(token.reason)
        if token.cancelled or ctx.stop_evt.is_set():
            raise Cancelled(token.reason)
        return Terminal("completed", "后台评分完成", result=dict(self.result_payload))


class WriterTracker:
    """跟踪原生 ``ExamScorebook`` 构造、并发活跃写者数与 ``flush`` 次数（保持原生 flush 契约）。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._lock = threading.Lock()
        self.created: list[ExamScorebook] = []
        self._live: dict[int, tuple[ExamScorebook, str | None]] = {}
        self._max_concurrent: dict[str, int] = {}
        self._flush_counts: dict[int, int] = {}

        orig_init = ExamScorebook.__init__
        orig_close = ExamScorebook.close
        orig_flush = ExamScorebook.flush
        tracker = self

        def _tracked_init(book: ExamScorebook, *args: Any, **kwargs: Any) -> None:
            orig_init(book, *args, **kwargs)
            key = tracker.dir_key(book)
            with tracker._lock:
                tracker.created.append(book)
                if key is not None:
                    tracker._live[id(book)] = (book, key)
                    cur = sum(1 for _, k in tracker._live.values() if k == key)
                    tracker._max_concurrent[key] = max(tracker._max_concurrent.get(key, 0), cur)

        def _tracked_close(book: ExamScorebook, *args: Any, **kwargs: Any) -> None:
            try:
                orig_close(book, *args, **kwargs)
            finally:
                with tracker._lock:
                    tracker._live.pop(id(book), None)

        def _tracked_flush(book: ExamScorebook, *args: Any, **kwargs: Any) -> None:
            with tracker._lock:
                tracker._flush_counts[id(book)] = tracker._flush_counts.get(id(book), 0) + 1
            orig_flush(book, *args, **kwargs)

        monkeypatch.setattr(ExamScorebook, "__init__", _tracked_init)
        monkeypatch.setattr(ExamScorebook, "close", _tracked_close)
        monkeypatch.setattr(ExamScorebook, "flush", _tracked_flush)

    @staticmethod
    def dir_key(book: ExamScorebook) -> str | None:
        target = book.run_dir or (book.path.parent if book.path is not None else None)
        if target is None:
            return None
        return os.path.normcase(str(Path(target).resolve(strict=False)))

    @property
    def created_count(self) -> int:
        with self._lock:
            return len(self.created)

    @property
    def live_count(self) -> int:
        with self._lock:
            return len(self._live)

    def max_concurrent_for(self, run_dir: Path) -> int:
        key = os.path.normcase(str(run_dir.resolve(strict=False)))
        with self._lock:
            return self._max_concurrent.get(key, 0)

    def flush_count(self, book: ExamScorebook) -> int:
        with self._lock:
            return self._flush_counts.get(id(book), 0)

    def reset_flush_count(self, book: ExamScorebook) -> None:
        with self._lock:
            self._flush_counts[id(book)] = 0

    def close_live(self) -> None:
        with self._lock:
            books = [book for book, _ in self._live.values()]
        for book in books:
            try:
                book.close(flush=False)
            except Exception:
                pass


def scoring_payload(cfg: ExamScoringConfig, *, violation: bool = False) -> dict[str, Any]:
    return recalculate_exam_scores(
        [
            {
                "action": cfg.actions[0],
                "checks": [
                    {
                        "check_id": "chk_stance",
                        "label": "站架稳",
                        "phase": "hold",
                        "machine_status": "violation" if violation else "pass",
                        "deduction_points": cfg.default_deduction,
                    }
                ],
            }
        ],
        scoring_mode=cfg.scoring_mode,
        default_deduction=cfg.default_deduction,
        stance=cfg.stance,
    )


def result_payload(
    cfg: ExamScoringConfig, seg_dir: Path, *, violation: bool = False
) -> dict[str, Any]:
    scoring = scoring_payload(cfg, violation=violation)
    front_v = seg_dir / "front_exam.mp4"
    side_v = seg_dir / "side_exam.mp4"
    front_v.write_bytes(b"front")
    side_v.write_bytes(b"side")
    return {
        "front_score": None,
        "side_score": None,
        "combined_score": scoring["combined_score"],
        "combined_percent": scoring["combined_percent"],
        "action_scores": [],
        "exam_scoring": scoring,
        "front_video_path": str(front_v),
        "side_video_path": str(side_v),
    }


def read_disk_state(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    snap = json.loads((run_dir / EXAM_SESSION_FILENAME).read_text(encoding="utf-8-sig"))
    wb = openpyxl.load_workbook(run_dir / "成绩汇总.xlsx")
    try:
        ws = wb["成绩汇总"]
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()
    headers = [str(h or "") for h in rows[0]]
    return snap, [dict(zip(headers, r)) for r in rows[1:]]


def make_exam_segment_ref(record_dir: Path, stamp: str) -> SegmentRef:
    return SegmentRef(
        stamp=stamp,
        views=("front", "side"),
        meta=SegmentMeta(base_dir=record_dir),
    )


def submit_gated_exam_job(
    env: Any,
    *,
    run_id: str,
    row: ExamResultRow,
    seg_ref: SegmentRef,
    cfg: ExamScoringConfig,
    violation: bool = False,
    commit_before_wait: bool = False,
) -> tuple[GatedScoreStep, dict[str, Any]]:
    seg_dir = seg_ref.directory
    assert seg_dir is not None
    seg_dir.mkdir(parents=True, exist_ok=True)
    res_payload = result_payload(cfg, seg_dir, violation=violation)
    front_v = Path(res_payload["front_video_path"])
    side_v = Path(res_payload["side_video_path"])
    step = GatedScoreStep(res_payload, commit_before_wait=commit_before_wait)
    steps = getattr(env, "steps", None)
    if isinstance(steps, list):
        steps.append(step)
    seg = FinishedSegment(
        ref=seg_ref,
        views={
            "front": ViewRecording(front_v, 30.0, None),
            "side": ViewRecording(side_v, 30.0, None),
        },
        started=True,
    )
    plan = ProcessingPlan(
        steps=(step,),
        result=ResultSpec(
            auto_compare=True,
            exam={
                "exam_run_id": run_id,
                "student_id": row.candidate.student_id,
                "student_name": row.candidate.name,
                "student_order": row.candidate.order,
                "attempt_index": row.attempt_index,
            },
            exam_config=cfg,
        ),
        close_budget_s=2.0,
    )
    assert env.recording.service.finalizer.submit(seg, plan) is True
    assert step.started.wait(timeout=5.0)
    return step, res_payload


def drive_record_to_processing(
    ep: Any,
    *,
    seg_ref: SegmentRef,
    now_base: float = 10.0,
) -> ExamResultRow:
    """推动 ``ExamSession`` 真实经历叫号→到位→绑定片段→离场提交，使当前考生进入 ``processing``。"""
    seg_dir = seg_ref.directory
    assert seg_dir is not None
    seg_dir.mkdir(parents=True, exist_ok=True)
    cur = ep.session.current
    assert cur is not None
    ep.dispatch(ep.session.handle("call_guard_elapsed", now=now_base))
    ep.dispatch(ep.session.handle("enter_stable", now=now_base + 1.0))
    ep.dispatch(ep.session.handle("record_started", now=now_base + 1.1, segment=seg_ref))
    ep.dispatch(ep.session.handle("empty_stable", now=now_base + 5.0))
    ep.dispatch(ep.session.handle("record_stopped", now=now_base + 5.1))
    return cur


@contextmanager
def reopen_stack(
    monkeypatch: pytest.MonkeyPatch,
    headless_tk: Any,
    tmp_path: Path,
):
    mods_tuple = (
        "apps.tk.views.widgets",
        "apps.tk.views.exam_workspace.setup_section",
        "apps.tk.views.exam_workspace.run_section",
        "apps.tk.views.exam_workspace.history_dialog",
        "apps.tk.views.exam_workspace.panel",
        "apps.tk.views.practice_checks_dialog",
    )
    with monkeypatch.context() as mp:
        tracker = WriterTracker(mp)
        with headless_tk.modules(*mods_tuple) as (mods, tcl_error):
            import apps.tk.controllers.exam_host as exam_host_mod
            from apps.tk.controllers.exam_host import ExamHostAdapter
            from apps.tk.controllers.flags import LiveFlags
            from apps.tk.controllers.recording import RecordingController

            def noop(*_a: Any, **_k: Any) -> None:
                return None

            orig_ws_ctrl = exam_host_mod.ExamWorkspaceController

            def _headless_ws_ctrl(*args: Any, **kwargs: Any) -> Any:
                kwargs.setdefault("announcer", SimpleNamespace(announce=noop, close=noop))
                return orig_ws_ctrl(*args, **kwargs)

            mp.setattr(exam_host_mod, "ExamWorkspaceController", _headless_ws_ctrl)
            mp.setattr(
                "apps.tk.controllers.recording_status.model_installed", lambda *_a, **_k: True
            )
            panel_mod = mods[4]
            headless_tk.patch_widgets(
                *mods,
                tcl_error=tcl_error,
                ttk_overrides={
                    "Treeview": lambda m=None, **kw: _TreeStub(m, tcl_error=tcl_error, **kw)
                },
            )
            alerts: list[tuple[str, str, str]] = []
            for m in (mods[1], mods[3], panel_mod, mods[5]):
                mp.setattr(
                    m.messagebox,
                    "showinfo",
                    lambda t, s, **_k: alerts.append(("info", str(t), str(s))),
                )
                mp.setattr(
                    m.messagebox,
                    "showerror",
                    lambda t, s, **_k: alerts.append(("error", str(t), str(s))),
                )
                mp.setattr(m.messagebox, "askyesno", lambda *_a, **_k: True)

            root = headless_tk.widget(tcl_error=tcl_error)
            record_dir = tmp_path / "recordings"
            record_dir.mkdir(parents=True, exist_ok=True)
            scorebooks, modes, controls = ScorebookRegistry(), ModeManager(), LiveControls()
            workflows = WorkflowHost(scorebooks)
            flags = LiveFlags(recording_ready=False, dual_active=False)
            dispatcher = QueuedDispatcher()

            rec_panel = SimpleNamespace(
                **{
                    k: _VarStub(v)
                    for k, v in dict(
                        record_dir_var=str(record_dir),
                        auto_var=False,
                        auto_scale_var=100.0,
                        auto_compare_var=False,
                        auto_compare_scale_var=0.0,
                        auto_compare_hint_var="",
                        record_skeleton_var=False,
                        status_var="",
                    ).items()
                },
                front_pool=SimpleNamespace(set=noop),
                side_pool=SimpleNamespace(set=noop),
                pool_paths=lambda _v: (),
                set_pool_status=noop,
                is_open=lambda: True,
                set_manual_locked=noop,
                set_record_state=noop,
                set_auto_enabled=noop,
                set_can_record=noop,
                set_controls_state=noop,
                record_stop_btn=SimpleNamespace(configure=noop),
            )
            status_view = SimpleNamespace(show_compare=noop, recording_status_var=_VarStub(""))
            result_panel = SimpleNamespace(
                clear=noop,
                grid_remove=noop,
                set_exam_result=noop,
                select_check=noop,
                check_tree=SimpleNamespace(get_children=lambda: ()),
            )
            ws_panel = panel_mod.ExamWorkspacePanel(root, root=root)
            window = SimpleNamespace(
                root=root,
                preview=SimpleNamespace(frame=FakeWidget(root), set_roi_editable=noop),
                result_panel=result_panel,
                recording=rec_panel,
                status=status_view,
                exam_workspace=ws_panel,
                practice=SimpleNamespace(controls=SimpleNamespace(refresh_checks_button=noop)),
                show_exam=noop,
                show_exam_result_page=noop,
                show_preview_page=noop,
            )
            session_state = {"active": False}

            def start_session() -> None:
                session_state["active"] = True
                flags.dual_active = flags.recording_ready = True

            def stop_session() -> None:
                session_state["active"] = flags.dual_active = flags.recording_ready = False

            host = ExamHostAdapter(
                root,
                workflows=workflows,
                scorebooks=scorebooks,
                modes=modes,
                controls=controls,
                flags=flags,
                post=dispatcher.post,
                session_active=lambda: session_state["active"],
            )
            recording = RecordingController(
                window,
                workflows=workflows,
                modes=modes,
                flags=flags,
                post=dispatcher.post,
                session_live=lambda: controls,
                exam_open=lambda: host.exam_panel is not None,
                record_dir=record_dir,
            )
            recording.build_service()
            mp.setattr(recording, "start_segment", lambda *_a, **_k: SimpleNamespace(ok=True))
            mp.setattr(recording, "finish", lambda *, discard=False: None)
            host.attach(
                window,
                SimpleNamespace(
                    start=start_session,
                    stop=stop_session,
                    active=lambda: session_state["active"],
                    live_now=lambda: controls,
                ),
                SimpleNamespace(
                    dual_selection_problem=lambda role_label="考试模式": None, sync_warmup=noop
                ),
                recording,
            )
            steps: list[GatedScoreStep] = []
            env = SimpleNamespace(
                root=root,
                host=host,
                recording=recording,
                scorebooks=scorebooks,
                workflows=workflows,
                ws_panel=ws_panel,
                record_dir=record_dir,
                alerts=alerts,
                flags=flags,
                dispatcher=dispatcher,
                pump=dispatcher.pump,
                tracker=tracker,
                steps=steps,
            )
            try:
                yield env
            finally:
                for step in steps:
                    step.release.set()
                try:
                    recording.service.finalizer.close(2.0)
                finally:
                    dispatcher.pump()
                    if host.exam_panel is not None:
                        try:
                            host.exam_panel.close()
                        except Exception:
                            pass
                    scorebooks.close_all()
                    tracker.close_live()
