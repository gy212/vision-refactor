# -*- coding: utf-8 -*-
"""结果页证据帧放大窗口生命周期回归测试：无头高保真替身与隐藏真 Tk 双轨验证。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
import gc
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import weakref

import cv2
import numpy as np
import pytest

from core.reporting import NormalizedReportModel, build_report_model
from tests.tk_headless_doubles import (
    FakeWidget,
    active_tcl_error,
    isolated_fake_tk_views,
    make_fake_tk,
)

_VIEW_MOD = "apps.tk.views.practice_result.evidence_view"
_PANEL_MOD = "apps.tk.views.practice_result.panel"
_LMS = [[0.2, 0.2 + i * 0.01, 0.0, 1.0] for i in range(33)]


class _SimTkState:
    """无头高保真 Tk 环境共享状态：模拟 Tcl 图片表与故障注入。"""

    def __init__(self, tcl_error: type[Exception]) -> None:
        self.tcl_error = tcl_error
        self.tcl_images: set[str] = set()
        self.photo_seq = 0
        self.fail_photo_once = False
        self.fail_winfo_ids: set[int] = set()
        self.fail_destroy_ids: set[int] = set()


class _SimPhotoImage:
    """模拟 PIL.ImageTk.PhotoImage：支持弱引用，创建登记/析构移除 Tcl 图片名。"""

    def __init__(self, img: Any, state: _SimTkState) -> None:
        self._state = state
        self.name = ""
        if state.fail_photo_once:
            state.fail_photo_once = False
            raise RuntimeError("photo boom")
        state.photo_seq += 1
        self.name = f"pyimage{state.photo_seq}"
        self.width, self.height = img.width, img.height
        state.tcl_images.add(self.name)

    def __str__(self) -> str:
        return self.name

    def __del__(self) -> None:
        if self.name:
            self._state.tcl_images.discard(self.name)


def _strip_image_obj(kwargs: dict[str, Any]) -> dict[str, Any]:
    out = dict(kwargs)
    if "image" in out:
        out["image"] = "" if out["image"] is None else str(out["image"])
    return out


class _SimWidget(FakeWidget):
    """高保真 Tk 控件替身：幂等 destroy、子控件冒泡、协议关闭、不强持有图片。"""

    _widget_kind = "widget"

    def __init__(self, master: Any = None, *, state: _SimTkState, **kwargs: Any) -> None:
        super().__init__(master, tcl_error=state.tcl_error, **_strip_image_obj(kwargs))
        self._state = state
        self.kind = self._widget_kind
        self.bindings: dict[str, Any] = {}
        self.protocols: dict[str, Any] = {}
        self.rows: dict[str, dict[str, Any]] = {}
        self.row_order: list[str] = []
        self.selected: tuple[str, ...] = ()
        self.text_buf = ""

    def title(self, value: str | None = None) -> str:
        if value is not None:
            self.attrs["title"] = value
        return str(self.attrs.get("title", ""))

    def configure(self, **kw: Any) -> None:
        self.attrs.update(_strip_image_obj(kw))

    def cget(self, key: str) -> Any:
        if key == "text" and self.attrs.get("textvariable") is not None:
            return self.attrs["textvariable"].get()
        return self.attrs.get(key, "")

    def bind(self, seq: str, fn: Any) -> None:
        """刻意仅收 2 个位置参数，守住既有替身契约（禁止传 add='+'）。"""
        self.bindings[seq] = fn

    def protocol(self, name: str, func: Any = None) -> str:
        if func is not None:
            self.protocols[name] = func
        return ""

    def trigger_protocol(self, name: str) -> None:
        cb = self.protocols.get(name)
        if cb is not None:
            cb()

    def winfo_exists(self) -> bool:
        if id(self) in self._state.fail_winfo_ids:
            raise self._state.tcl_error("winfo failed")
        return self.alive

    def destroy(self) -> None:
        if id(self) in self._state.fail_destroy_ids:
            raise self._state.tcl_error("destroy failed")
        if not self.alive:
            return
        self.alive = False
        for child in list(self.children):
            child.destroy()
        event, cur = SimpleNamespace(widget=self), self
        while isinstance(cur, _SimWidget):
            if (cb := cur.bindings.get("<Destroy>")) is not None:
                cb(event)
            cur = cur.master
        if isinstance(self.master, _SimWidget) and self in self.master.children:
            self.master.children.remove(self)
        self.bindings.clear()
        self.protocols.clear()

    def invoke(self) -> Any:
        return self.command() if self.command is not None else None

    def insert(self, *args: Any, **kw: Any) -> Any:
        if self.kind in {"text", "entry"}:
            self.text_buf += str(args[1] if len(args) > 1 else "")
            return None
        iid = str(kw.get("iid", ""))
        self.rows[iid] = {"values": tuple(kw.get("values", ())), "tags": tuple(kw.get("tags", ()))}
        if iid not in self.row_order:
            self.row_order.append(iid)
        return iid

    def delete(self, *items: Any) -> None:
        if self.kind in {"text", "entry"}:
            self.text_buf = ""
            return
        for iid in items:
            self.rows.pop(iid, None)
            if iid in self.row_order:
                self.row_order.remove(iid)
        self.selected = tuple(s for s in self.selected if s in self.rows)

    def get_children(self) -> tuple[str, ...]:
        return tuple(self.row_order)

    def item(self, iid: str, option: str | None = None) -> Any:
        return self.rows[iid][option] if option else self.rows[iid]

    def selection_set(self, iid: str) -> None:
        self.selected = (iid,) if iid in self.rows else ()

    def selection(self) -> tuple[str, ...]:
        return self.selected

    def get(self, *_a: Any) -> str:
        return self.text_buf


@contextmanager
def _sim_tk_env(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Any, _SimTkState, Any, Any, Any]]:
    state = _SimTkState(active_tcl_error())
    tk_mod = make_fake_tk(state.tcl_error)

    def cls(kind: str) -> type[_SimWidget]:
        return type(
            f"_W_{kind}",
            (_SimWidget,),
            {
                "_widget_kind": kind,
                "__init__": lambda self, master=None, **kw: _SimWidget.__init__(
                    self, master, state=state, **kw
                ),
            },
        )

    tk_mod.Misc, tk_mod.Tk = _SimWidget, cls("tk")
    for name in ("Frame", "Button", "Label", "Canvas", "Text", "Toplevel", "Scrollbar", "Listbox"):
        setattr(tk_mod, name, cls(name.lower()))
    for name in ("Frame", "Label", "Button", "Entry", "Scrollbar", "Treeview"):
        setattr(tk_mod.ttk, name, cls(name.lower()))
    with isolated_fake_tk_views(
        monkeypatch,
        tk_mod,
        _VIEW_MOD,
        _PANEL_MOD,
        photo_image_factory=lambda img, **_kw: _SimPhotoImage(img, state),
    ) as (ev_mod, panel_mod):
        yield tk_mod, state, ev_mod, panel_mod, tk_mod.Tk(None)


def _setup_videos(tmp_path: Path, name: str, bgr: tuple[int, int, int]) -> Path:
    rec_dir = tmp_path / name
    rec_dir.mkdir(parents=True, exist_ok=True)
    for fname, color in (("front.avi", bgr), ("side.avi", (bgr[2], bgr[1], bgr[0]))):
        writer = cv2.VideoWriter(
            str(rec_dir / fname), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 32)
        )
        assert writer.isOpened()
        for _ in range(4):
            writer.write(np.full((32, 32, 3), color, dtype=np.uint8))
        writer.release()
    return rec_dir


def _ev_detail(ref: str, cid: str, *, ref_for: str = "") -> dict[str, Any]:
    view = ref.partition(":")[0]
    item: dict[str, Any] = {
        "ref": ref,
        "checkId": cid,
        "phase": "motion",
        "phaseLabel": "动作过程",
        "view": view,
        "purpose": "reference" if ref_for else "violation",
        "repetition": 1,
        "weight": 1.0,
        "highlightJoints": [11],
    }
    if ref_for:
        item["referenceFor"] = ref_for
    return item


def _practice_record(rec_id: str, sid: str) -> dict[str, Any]:
    checks = [
        {
            "id": cid,
            "code": f"c{idx}",
            "name": f"项{idx}",
            "bodyPart": "前手",
            "segment": "front_straight",
            "segmentLabel": "前手直拳",
            "phase": "motion",
            "phaseLabel": "动作过程",
            "standard": "标准",
            "source": "规范",
            "status": "candidate",
            "review": "pending",
            "reason": "证据",
            "evidence": ["front:0", "side:0"],
            "evidenceDetails": [
                _ev_detail("front:0", cid),
                _ev_detail("side:0", cid, ref_for="front:0"),
            ],
        }
        for idx, cid in enumerate(
            ("front_straight:motion:front:a", "front_straight:motion:front:b")
        )
    ]
    return {
        "schemaVersion": 1,
        "id": rec_id,
        "studentId": sid,
        "studentName": f"学员{sid}",
        "action": "straight_combo",
        "stance": "left",
        "createdAt": "2026-12-20T04:00:00Z",
        "expiresAt": "2027-01-03T04:00:00Z",
        "revision": 1,
        "videos": {"front": "front.avi", "side": "side.avi"},
        "result": {
            "schemaVersion": 1,
            "action": "straight_combo",
            "stance": "left",
            "backend": "mediapipe",
            "needsRerecord": False,
            "checks": checks,
            "evidence": [
                {
                    "id": f"{v}:0",
                    "view": v,
                    "frame": 0,
                    "timeSeconds": 0.0,
                    "landmarks": _LMS,
                    "validMask": [True] * 33,
                }
                for v in ("front", "side")
            ],
            "reviewHistory": [],
        },
    }


def _exam_model() -> NormalizedReportModel:
    base = build_report_model(_practice_record("3" * 32, "E1"))
    cid = "stance:motion:front:guard"
    chk = replace(
        base.all_checks[0],
        id=cid,
        status="violation",
        segment="stance",
        segment_label="实战式",
        evidence_details=[
            _ev_detail("front:0", cid),
            _ev_detail("side:0", cid, ref_for="front:0"),
        ],
    )
    for k, v in (
        ("action", "stance"),
        ("action_label", "实战式"),
        ("machine_status", "violation"),
        ("deduction_points", 5.0),
        ("applied_deduction", 5.0),
        ("needs_review", False),
    ):
        setattr(chk, k, v)
    return replace(base, all_checks=[chk])


def _load_frames(view: Any, rec_dir: Path, rec_id: str) -> None:
    record = _practice_record(rec_id, rec_id)
    model = build_report_model(record)
    view.load_frames(record, model.all_checks[0], model.evidence_catalog, rec_dir)
    assert view.wait_prefetch_idle(timeout=5.0)


def _tcl_images(root: Any) -> set[str]:
    return set(root.tk.splitlist(root.tk.call("image", "names")))


@pytest.fixture(name="hidden_tk")
def _hidden_tk_fixture() -> Iterator[tuple[Any, Any]]:
    tk = pytest.importorskip("tkinter")
    root = tk.Tk()
    root.withdraw()
    try:
        yield tk, root
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass


# ---------------------------------------------------------------------------
# 轨道 A：无头高保真 Tk 生命周期替身（WSL2 与 Windows 均实跑）
# ---------------------------------------------------------------------------


def test_headless_single_open_and_destroy_releases_photo_and_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rec_dir = _setup_videos(tmp_path, "single", (40, 80, 200))
    with _sim_tk_env(monkeypatch) as (_tk, state, ev_mod, _panel_mod, root):
        view = ev_mod.EvidenceView(root)
        _load_frames(view, rec_dir, "a" * 32)
        thumb_base = set(state.tcl_images)
        win = view.zoom_view("front")
        photo_ref, photo_name, win_ref = (
            weakref.ref(win.zoom_photo),
            str(win.zoom_photo),
            weakref.ref(win),
        )
        assert view.zoom_window_count == 1
        assert win.zoom_photo is not None
        assert len(state.tcl_images) == len(thumb_base) + 1
        win.destroy()
        gc.collect()
        assert view.zoom_window_count == 0
        assert win.zoom_photo is None
        assert photo_ref() is None
        assert photo_name not in state.tcl_images
        assert state.tcl_images == thumb_base
        del win
        gc.collect()
        assert win_ref() is None


def test_headless_wm_delete_window_closes_idempotently(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rec_dir = _setup_videos(tmp_path, "wm_del", (60, 120, 180))
    with _sim_tk_env(monkeypatch) as (_tk, state, ev_mod, _panel_mod, root):
        view = ev_mod.EvidenceView(root)
        _load_frames(view, rec_dir, "b" * 32)
        thumb_base = set(state.tcl_images)
        win = view.zoom_view("front")
        photo_ref, win_ref = weakref.ref(win.zoom_photo), weakref.ref(win)
        win.trigger_protocol("WM_DELETE_WINDOW")
        gc.collect()
        assert win not in view.frame.children
        assert view.zoom_window_count == 0
        assert win.zoom_photo is None
        assert photo_ref() is None
        assert state.tcl_images == thumb_base
        win.destroy()
        win.trigger_protocol("WM_DELETE_WINDOW")
        assert view.zoom_window_count == 0
        del win
        gc.collect()
        assert win_ref() is None


def test_headless_child_destroy_bubble_and_empty_event_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rec_dir = _setup_videos(tmp_path, "bubble", (30, 180, 90))
    with _sim_tk_env(monkeypatch) as (tk_mod, state, ev_mod, _panel_mod, root):
        view = ev_mod.EvidenceView(root)
        _load_frames(view, rec_dir, "c" * 32)
        win = view.zoom_view("front")
        photo_ref, photo_name = weakref.ref(win.zoom_photo), str(win.zoom_photo)
        tk_mod.Frame(win).destroy()
        on_destroy = win.bindings["<Destroy>"]
        on_destroy(None)
        on_destroy(SimpleNamespace())
        assert win.winfo_exists()
        assert view.zoom_window_count == 1
        assert win.zoom_photo is photo_ref()
        assert photo_name in state.tcl_images
        win.destroy()


def test_headless_twelve_open_close_cycles_no_leak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rec_dir = _setup_videos(tmp_path, "cycles", (150, 70, 50))
    with _sim_tk_env(monkeypatch) as (_tk, state, ev_mod, _panel_mod, root):
        view = ev_mod.EvidenceView(root)
        _load_frames(view, rec_dir, "d" * 32)
        thumb_base = set(state.tcl_images)
        for idx in range(12):
            win = view.zoom_view("front")
            assert view.zoom_window_count == 1
            if idx % 2 == 0:
                win.destroy()
            else:
                win.trigger_protocol("WM_DELETE_WINDOW")
            del win
        gc.collect()
        assert view.zoom_window_count == 0
        assert state.tcl_images == thumb_base
        assert [c for c in view.frame.children if c.kind == "toplevel"] == []


def test_headless_multi_window_partial_close_and_record_switch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    d1, d2, d3 = (
        _setup_videos(tmp_path, "r1", (20, 60, 220)),
        _setup_videos(tmp_path, "r2", (20, 220, 60)),
        _setup_videos(tmp_path, "e3", (220, 60, 20)),
    )
    with _sim_tk_env(monkeypatch) as (_tk, state, _ev_mod, panel_mod, root):
        panel = panel_mod.FeedbackResultPanel(root)
        panel_base = set(state.tcl_images)
        panel.set_record(_practice_record("1" * 32, "S1"), record_dir=d1)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        w_f, w_s = panel.evidence.zoom_view("front"), panel.evidence.zoom_view("side")
        panel.select_check("front_straight:motion:front:b")
        w_o = panel.evidence.zoom_view("front")
        assert w_o is w_f
        assert panel.evidence.zoom_window_count == 2
        names = {str(w.zoom_photo) for w in (w_f, w_s)}
        refs = [weakref.ref(w.zoom_photo) for w in (w_f, w_s)]
        w_f.destroy()
        gc.collect()
        assert panel.evidence.zoom_window_count == 1
        assert w_s.winfo_exists()
        assert str(w_s.zoom_photo) in state.tcl_images
        panel.set_record(_practice_record("2" * 32, "S2"), record_dir=d2)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        gc.collect()
        assert not w_s.winfo_exists()
        assert panel.evidence.zoom_window_count == 0
        assert names.isdisjoint(state.tcl_images)
        assert all(r() is None for r in refs)
        p2a, p2b = panel.evidence.zoom_view("front"), panel.evidence.zoom_view("side")
        p2_names = {str(p2a.zoom_photo), str(p2b.zoom_photo)}
        p2_refs = [weakref.ref(p2a.zoom_photo), weakref.ref(p2b.zoom_photo)]
        panel.set_exam_result(
            _exam_model(),
            video_paths={"front": d3 / "front.avi", "side": d3 / "side.avi"},
            video_dir=d3,
        )
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        gc.collect()
        assert not p2a.winfo_exists() and not p2b.winfo_exists()
        assert panel.evidence.zoom_window_count == 0
        assert p2_names.isdisjoint(state.tcl_images)
        assert all(r() is None for r in p2_refs)
        panel.evidence.zoom_view("front")
        panel.clear()
        gc.collect()
        assert panel.evidence.zoom_window_count == 0
        assert state.tcl_images == panel_base


def test_headless_destroy_parent_page_and_panel_releases_all(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rec_dir = _setup_videos(tmp_path, "parent_close", (100, 140, 220))
    with _sim_tk_env(monkeypatch) as (tk_mod, state, ev_mod, panel_mod, root):
        page = tk_mod.Frame(root)
        base_ev = set(state.tcl_images)
        view = ev_mod.EvidenceView(page)
        _load_frames(view, rec_dir, "e" * 32)
        view.zoom_view("front")
        view.zoom_view("side")
        page.destroy()
        gc.collect()
        assert view.zoom_window_count == 0
        assert view.photo_count == 0
        assert all(box.photo is None for box in view.boxes.values())
        assert state.tcl_images == base_ev
        page2 = tk_mod.Frame(root)
        base_panel = set(state.tcl_images)
        panel = panel_mod.FeedbackResultPanel(page2)
        panel.set_record(_practice_record("f" * 32, "S3"), record_dir=rec_dir)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        panel.evidence.zoom_view("front")
        panel.evidence.zoom_view("side")
        panel.destroy()
        page2.destroy()
        gc.collect()
        assert panel.evidence.zoom_window_count == 0
        assert panel.evidence.photo_count == 0
        assert all(box.photo is None for box in panel.evidence.boxes.values())
        assert state.tcl_images == base_panel


def test_headless_idempotent_cleanup_fault_isolation_and_partial_open_rollback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rec_dir = _setup_videos(tmp_path, "faults", (90, 90, 240))
    with _sim_tk_env(monkeypatch) as (_tk, state, ev_mod, _panel_mod, root):
        view = ev_mod.EvidenceView(root)
        _load_frames(view, rec_dir, "0" * 32)
        w1 = view.zoom_view("front")
        w2 = view.zoom_view("side")
        assert view.zoom_view("front") is w1
        w3 = view._zoom_windows.open(
            view.frame,
            "额外视角",
            np.full((32, 32, 3), (90, 90, 240), dtype=np.uint8),
            view_key="extra",
        )
        state.fail_winfo_ids.add(id(w1))
        state.fail_destroy_ids.add(id(w2))
        view.clear()
        assert view.zoom_window_count == 0
        assert not w3.winfo_exists()
        assert w1.zoom_photo is None and w2.zoom_photo is None and w3.zoom_photo is None
        state.fail_winfo_ids.clear()
        state.fail_destroy_ids.clear()
        w1.destroy()
        w2.destroy()
        _load_frames(view, rec_dir, "0" * 32)
        before_err = set(state.tcl_images)
        state.fail_photo_once = True
        with pytest.raises(RuntimeError, match="photo boom"):
            view.zoom_view("front")
        assert view.zoom_window_count == 0
        assert state.tcl_images == before_err
        assert [c for c in view.frame.children if c.kind == "toplevel"] == []
        win = view.zoom_view("front")
        cb = win.bindings["<Destroy>"]
        view.clear()
        view.clear()
        view.close()
        view.close()
        cb(SimpleNamespace(widget=win))
        assert view.zoom_window_count == 0


# ---------------------------------------------------------------------------
# 轨道 B：真实隐藏 Tk 端到端闭环（Windows 实跑，WSL2 自动 importorskip）
# ---------------------------------------------------------------------------


@contextmanager
def _real_view(root: Any, tmp_path: Path, name: str, bgr: tuple[int, int, int]) -> Iterator[Any]:
    from apps.tk.views.practice_result.evidence_view import EvidenceView

    view = EvidenceView(root)
    try:
        _load_frames(view, _setup_videos(tmp_path, name, bgr), name.ljust(32, "0"))
        root.update()
        yield view
    finally:
        view.close()


def test_real_tk_single_open_destroy_and_wm_delete_release(
    hidden_tk: tuple[Any, Any], tmp_path: Path
) -> None:
    _tk, root = hidden_tk
    with _real_view(root, tmp_path, "rtk1", (40, 100, 220)) as view:
        baseline = _tcl_images(root)
        win = view.zoom_view("front")
        pref, pname = weakref.ref(win.zoom_photo), str(win.zoom_photo)
        win.destroy()
        root.update()
        gc.collect()
        assert view.zoom_window_count == 0 and win.winfo_exists() == 0
        assert win.zoom_photo is None and pref() is None
        assert pname not in _tcl_images(root) and _tcl_images(root) == baseline
        win2 = view.zoom_view("front")
        pref2, pname2 = weakref.ref(win2.zoom_photo), str(win2.zoom_photo)
        cmd = win2.protocol("WM_DELETE_WINDOW")
        assert cmd
        win2.tk.eval(cmd)
        root.update()
        gc.collect()
        assert view.zoom_window_count == 0 and win2.winfo_exists() == 0
        assert win2.zoom_photo is None and pref2() is None
        assert pname2 not in _tcl_images(root) and _tcl_images(root) == baseline


def test_real_tk_child_destroy_bubble_preserves_window(
    hidden_tk: tuple[Any, Any], tmp_path: Path
) -> None:
    tk, root = hidden_tk
    with _real_view(root, tmp_path, "rtk2", (50, 200, 80)) as view:
        win = view.zoom_view("front")
        pref, pname = weakref.ref(win.zoom_photo), str(win.zoom_photo)
        tk.Frame(win).destroy()
        root.update()
        assert win.winfo_exists() == 1 and view.zoom_window_count == 1
        assert win.zoom_photo is pref() and pname in _tcl_images(root)


def test_real_tk_twelve_open_close_cycles_no_leak(
    hidden_tk: tuple[Any, Any], tmp_path: Path
) -> None:
    _tk, root = hidden_tk
    with _real_view(root, tmp_path, "rtk3", (180, 90, 40)) as view:
        baseline = _tcl_images(root)
        for idx in range(12):
            win = view.zoom_view("front")
            if idx % 2 == 0:
                win.destroy()
            else:
                cmd = win.protocol("WM_DELETE_WINDOW")
                assert cmd
                win.tk.eval(cmd)
            del win
        root.update()
        gc.collect()
        assert view.zoom_window_count == 0 and _tcl_images(root) == baseline


def test_real_tk_multi_window_partial_close_record_switch_and_clear(
    hidden_tk: tuple[Any, Any], tmp_path: Path
) -> None:
    _tk, root = hidden_tk
    from apps.tk.views.practice_result import FeedbackResultPanel

    d1, d2 = (
        _setup_videos(tmp_path, "rr1", (20, 80, 220)),
        _setup_videos(tmp_path, "rr2", (20, 220, 80)),
    )
    panel = FeedbackResultPanel(root)
    try:
        root.update()
        panel_base = _tcl_images(root)
        panel.set_record(_practice_record("1" * 32, "R1"), record_dir=d1)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        w1, w2 = panel.evidence.zoom_view("front"), panel.evidence.zoom_view("side")
        n1, n2 = str(w1.zoom_photo), str(w2.zoom_photo)
        zoom_refs = (weakref.ref(w1.zoom_photo), weakref.ref(w2.zoom_photo))
        w1.destroy()
        root.update()
        gc.collect()
        assert w2.winfo_exists() == 1 and panel.evidence.zoom_window_count == 1
        assert n1 not in _tcl_images(root) and n2 in _tcl_images(root)
        panel.set_record(_practice_record("2" * 32, "R2"), record_dir=d2)
        assert panel.evidence.wait_prefetch_idle(timeout=5.0)
        root.update()
        gc.collect()
        assert w2.winfo_exists() == 0 and panel.evidence.zoom_window_count == 0
        assert {n1, n2}.isdisjoint(_tcl_images(root)) and all(r() is None for r in zoom_refs)
        panel.clear()
        root.update()
        gc.collect()
        assert _tcl_images(root) == panel_base
    finally:
        panel.destroy()


def test_real_tk_destroy_parent_page_releases_all(
    hidden_tk: tuple[Any, Any], tmp_path: Path
) -> None:
    tk, root = hidden_tk
    from apps.tk.views.practice_result.evidence_view import EvidenceView

    before_page = _tcl_images(root)
    page = tk.Frame(root)
    view = EvidenceView(page)
    _load_frames(view, _setup_videos(tmp_path, "rpage", (120, 60, 200)), "d" * 32)
    view.zoom_view("front")
    view.zoom_view("side")
    page.destroy()
    root.update()
    gc.collect()
    assert view.zoom_window_count == 0
    assert view.photo_count == 0
    assert _tcl_images(root) == before_page
    view.close()
