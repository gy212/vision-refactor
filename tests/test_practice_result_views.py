# -*- coding: utf-8 -*-
"""练习结果页与历史证据窗的无头双环境测试：同次正侧配对、顺序抽帧、动作段精准筛选与历史复用。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from core.media import video_source as vs_mod
from core.reporting import EvidenceSelection, build_report_model, evidence as report_ev_mod
from tests.tk_headless_doubles import (
    FakeVar,
    HeadlessTclError,
    active_tcl_error,
    restore_imported_modules,
)


class _Widget:
    """支持子部件追踪、网格坐标、Treeview 行管理与 Button.invoke() 的无头 Tk 替身。"""

    _widget_kind = "widget"
    _LAYOUT_KWARGS = frozenset(
        {"before", "after", "side", "fill", "expand", "in_", "ipadx", "ipady"}
    )

    def __init__(
        self,
        master: Any = None,
        *,
        text: str = "",
        textvariable: Any = None,
        command: Any = None,
        **kwargs: Any,
    ) -> None:
        bad = [k for k in kwargs if k in self._LAYOUT_KWARGS]
        if bad:
            raise ValueError(f'unknown option "-{bad[0]}" in {self._widget_kind} constructor')
        self.master, self.kind, self.command = master, self._widget_kind, command
        self.attrs: dict[str, Any] = {**kwargs, "text": text}
        if textvariable is not None:
            self.attrs["textvariable"] = textvariable
        self.children: list[_Widget] = []
        self.alive, self.grid_pos = True, None
        self.rows: dict[str, dict[str, Any]] = {}
        self.row_order: list[str] = []
        self.selected: tuple[str, ...] = ()
        self.text_buf = self.entry_val = ""
        if isinstance(master, _Widget):
            master.children.append(self)

    def __getattr__(self, _name: str):
        return lambda *_a, **_k: self

    def winfo_children(self) -> list[_Widget]:
        return [c for c in self.children if c.alive]

    def winfo_exists(self) -> bool:
        return self.alive

    def title(self, value: str | None = None) -> str:
        if value is not None:
            self.attrs["title"] = value
        return str(self.attrs.get("title", ""))

    def configure(self, **kw: Any) -> None:
        self.attrs.update(kw)

    def cget(self, key: str) -> Any:
        if key == "text" and self.attrs.get("textvariable") is not None:
            return self.attrs["textvariable"].get()
        return self.attrs.get(key, "")

    def grid(self, **kw: Any) -> None:
        if "row" in kw or "column" in kw:
            self.grid_pos = (int(kw.get("row", 0)), int(kw.get("column", 0)))

    def destroy(self) -> None:
        self.alive = False
        for child in list(self.children):
            child.destroy()
        if isinstance(self.master, _Widget) and self in self.master.children:
            self.master.children.remove(self)

    def invoke(self) -> Any:
        return self.command() if self.command is not None else None

    def insert(self, *args: Any, **kwargs: Any) -> Any:
        if self.kind in {"text", "entry"}:
            val = str(args[1] if len(args) > 1 else "")
            if self.kind == "text":
                self.text_buf += val
            else:
                self.entry_val += val
            return None
        iid = str(kwargs.get("iid", ""))
        self.rows[iid] = {
            "values": tuple(kwargs.get("values", ())),
            "tags": tuple(kwargs.get("tags", ())),
        }
        if iid not in self.row_order:
            self.row_order.append(iid)
        return iid

    def delete(self, *items: Any) -> None:
        if self.kind in {"text", "entry"}:
            self.text_buf = self.entry_val = ""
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
        return self.entry_val if self.kind == "entry" else self.text_buf


def _subclass(kind: str) -> type[_Widget]:
    return type(f"_Widget_{kind}", (_Widget,), {"_widget_kind": kind})


def _fake_tk_namespace(tcl_error: type[Exception]) -> tuple[ModuleType, ModuleType, ModuleType]:
    ttk_mod = ModuleType("tkinter.ttk")
    for name in (
        "Frame Labelframe Label Button Entry Combobox Checkbutton "
        "Scale Progressbar Radiobutton Spinbox Scrollbar Treeview"
    ).split():
        setattr(ttk_mod, name, _subclass(name.lower()))
    mb_mod = ModuleType("tkinter.messagebox")
    for fn in ("showinfo", "showerror", "showwarning"):
        setattr(mb_mod, fn, lambda *_a, **_k: None)
    mb_mod.askyesno = lambda *_a, **_k: False
    tk_mod = ModuleType("tkinter")
    tk_mod.TclError, tk_mod.Misc, tk_mod.Tk = tcl_error, _Widget, _subclass("tk")
    for var_name in ("StringVar", "BooleanVar", "DoubleVar", "IntVar"):
        setattr(tk_mod, var_name, FakeVar)
    for name in ("Listbox", "Frame", "Button", "Label", "Canvas", "Text", "Toplevel", "Scrollbar"):
        setattr(tk_mod, name, _subclass(name.lower()))
    tk_mod.ttk, tk_mod.messagebox, tk_mod.filedialog = (
        ttk_mod,
        mb_mod,
        ModuleType("tkinter.filedialog"),
    )
    return tk_mod, ttk_mod, mb_mod


@contextmanager
def _headless_views(
    monkeypatch: pytest.MonkeyPatch, *names: str
) -> Iterator[tuple[tuple[Any, ...], _Widget, list[np.ndarray]]]:
    rendered_arrays: list[np.ndarray] = []

    def _fake_photo(img, **_kw):
        rendered_arrays.append(np.asarray(img))
        return SimpleNamespace(width=img.width, height=img.height)

    try:
        import tkinter
    except ImportError:
        tkinter = None

    if tkinter is not None:
        mods = tuple(importlib.import_module(n) for n in names)
        tk_mod, ttk_mod, mb_mod = _fake_tk_namespace(active_tcl_error())
        _patch_loaded_mods(monkeypatch, mods, tk_mod, ttk_mod, mb_mod)
        monkeypatch.setattr("PIL.ImageTk.PhotoImage", _fake_photo)
        yield mods, _subclass("frame")(None), rendered_arrays
        return

    with restore_imported_modules(), monkeypatch.context() as mp:
        tk_mod, ttk_mod, mb_mod = _fake_tk_namespace(HeadlessTclError)
        mp.setitem(sys.modules, "tkinter", tk_mod)
        mp.setitem(sys.modules, "tkinter.ttk", ttk_mod)
        mp.setitem(sys.modules, "tkinter.messagebox", mb_mod)
        mp.setitem(sys.modules, "tkinter.filedialog", tk_mod.filedialog)
        mods = tuple(importlib.import_module(n) for n in names)
        _patch_loaded_mods(monkeypatch, mods, tk_mod, ttk_mod, mb_mod)
        mp.setattr("PIL.ImageTk.PhotoImage", _fake_photo)
        yield mods, _subclass("frame")(None), rendered_arrays


def _patch_loaded_mods(
    monkeypatch: pytest.MonkeyPatch,
    mods: tuple[Any, ...],
    tk_mod: ModuleType,
    ttk_mod: ModuleType,
    mb_mod: ModuleType,
) -> None:
    attr_map = {
        "tk": tk_mod,
        "ttk": ttk_mod,
        "messagebox": mb_mod,
        "StringVar": FakeVar,
        "Canvas": tk_mod.Canvas,
        "Text": tk_mod.Text,
        "Toplevel": tk_mod.Toplevel,
    }
    for mod in mods:
        for attr, val in attr_map.items():
            if hasattr(mod, attr):
                monkeypatch.setattr(mod, attr, val)


def _write_indexed_avi(path: Path, frames: int = 8) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (120, 100))
    assert writer.isOpened()
    for idx in range(frames):
        # BGR 第 0 通道唯一标识帧号，供校验顺序抽帧精确命中目标帧
        writer.write(np.full((100, 120, 3), (20 + idx * 25, 60, 80), dtype=np.uint8))
    writer.release()
    return path


_PANEL_MODS = tuple(
    f"apps.tk.views.practice_result.{n}"
    for n in (
        "exam_view_types style header overview action_tabs phase_bar "
        "check_list evidence_view review_box diagnostics action_bar panel"
    ).split()
)


def _ev_item(view: str, frame: int, lms: list[list[float]]) -> dict[str, Any]:
    return {
        "id": f"{view}:{frame}",
        "view": view,
        "frame": frame,
        "timeSeconds": frame / 10.0,
        "landmarks": lms,
        "validMask": [True] * 33,
    }


def _chk(spec: tuple[str, ...]) -> dict[str, Any]:
    segment, segment_label, phase, phase_label, code, name, body_part, status, reason = spec
    role = (
        "both"
        if segment == "step_footwork"
        else ("rear" if segment == "front_straight" and code == "guard_low" else "front")
    )
    return {
        "id": f"{segment}:{phase}:{role}:{code}",
        "code": code,
        "name": name,
        "bodyPart": body_part,
        "segment": segment,
        "segmentLabel": segment_label,
        "phase": phase,
        "phaseLabel": phase_label,
        "standard": "动作规范",
        "source": "散打规范",
        "status": status,
        "review": "pending",
        "reason": reason,
        "evidence": [],
    }


def _detail(
    ref: str,
    check_id: str,
    *,
    purpose: str = "violation",
    rep: int | None = 1,
    joints: list[int] | None = None,
    ref_for: str = "",
    representative: bool | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "ref": ref,
        "checkId": check_id,
        "phase": "motion",
        "phaseLabel": "动作过程",
        "view": ref.partition(":")[0],
        "purpose": purpose,
        "repetition": rep,
        "weight": 1.0,
        "highlightJoints": [13] if joints is None else joints,
    }
    if ref_for:
        item["referenceFor"] = ref_for
    if representative is not None:
        item["representative"] = representative
    return item


def _spy_sequential_only(
    monkeypatch: pytest.MonkeyPatch, err_msg: str
) -> list[tuple[str, list[int]]]:
    calls: list[tuple[str, list[int]]] = []
    orig_iter = report_ev_mod.iter_frames_at

    def spy_iter(path, indices):
        pos_list = list(indices)
        calls.append((Path(path).name, pos_list))
        return orig_iter(path, pos_list)

    def forbid_seek(*_a, **_k):
        raise AssertionError(err_msg)

    monkeypatch.setattr(report_ev_mod, "iter_frames_at", spy_iter)
    monkeypatch.setattr(vs_mod, "iter_frames_at", spy_iter)
    monkeypatch.setattr(report_ev_mod, "read_frame_at", forbid_seek)
    monkeypatch.setattr(vs_mod, "read_frame_at", forbid_seek)
    return calls


def _combo_record() -> dict[str, Any]:
    raw_specs = (
        "stance|实战式|start|开始实战式|stance_elbow|前手肘角过大|前侧臂肘（左）|not_observed|符合标准",
        "front_straight|前手直拳|motion|动作过程|guard_low|护手位置偏低|后手（右）|candidate|前手出拳时后手下落",
        "front_straight|前手直拳|finish|动作结束瞬间|punch_extension|前手未充分伸展|前臂（左）|not_observed|伸展充分",
        "rear_straight|后手直拳|motion|动作过程|guard_low|护手位置偏低|前手（左）|candidate|后手出拳时前手下落",
        "step_footwork|上步步法|motion|动作过程|step_feet_together|上步双脚并步过近|双脚|candidate|步距过窄",
        "stance|实战式|end|结束实战式|stance_knee|结束实战式双膝过直|双腿膝关节|unable|膝点遮挡",
    )
    checks = [_chk(tuple(row.split("|"))) for row in raw_specs]
    return {
        "schemaVersion": 1,
        "id": "d" * 32,
        "studentId": "001",
        "studentName": "张同学",
        "action": "step_straight_combo",
        "stance": "left",
        "createdAt": "2026-12-01T10:00:00Z",
        "expiresAt": "2026-12-15T10:00:00Z",
        "revision": 1,
        "videos": {"front": "front.avi", "side": "side.avi"},
        "result": {
            "schemaVersion": 1,
            "action": "step_straight_combo",
            "stance": "left",
            "backend": "mediapipe",
            "needsRerecord": False,
            "checks": checks,
            "evidence": [],
            "phaseWindows": {
                "side": [
                    {"segment": "stance", "phase": "start", "ranges": [[0.0, 0.3]]},
                    {"segment": "front_straight", "phase": "motion", "ranges": [[0.4, 0.8]]},
                    {"segment": "rear_straight", "phase": "motion", "ranges": [[0.9, 1.3]]},
                    {"segment": "step_footwork", "phase": "motion", "ranges": [[0.35, 1.35]]},
                    {"segment": "stance", "phase": "end", "ranges": [[1.5, 1.8]]},
                ]
            },
            "reviewHistory": [],
        },
    }


def _sel(ref: str, *, rep: int | None, phase_label: str = "动作过程") -> EvidenceSelection:
    return EvidenceSelection(
        ref=ref,
        check_id="front_straight:motion:rear:guard_low",
        phase_label=phase_label,
        view=ref.partition(":")[0],
        highlight_joints=(12, 14, 16),
        purpose="violation",
        weight=1.0,
        metadata_recorded=True,
        repetition=rep,
        phase="motion",
    )


def test_evidence_view_pairs_same_repetition_and_never_cross_mixes(monkeypatch):
    with _headless_views(monkeypatch, "apps.tk.views.practice_result.evidence_view") as (
        (ev_mod,),
        _root,
        _imgs,
    ):
        catalog = {
            "side:1": {"id": "side:1", "view": "side", "frame": 1, "timeSeconds": 0.1},
            "front:1": {"id": "front:1", "view": "front", "frame": 1, "timeSeconds": 0.1},
            "side:2": {"id": "side:2", "view": "side", "frame": 2, "timeSeconds": 0.2},
            "front:2": {"id": "front:2", "view": "front", "frame": 2, "timeSeconds": 0.2},
        }

        # 1) 触发场景：第 1 次仅侧面有图，第 2 次正侧都有图 -> 如实展示第 1 次单视角，绝不拼第 2 次正面
        picked, counts = ev_mod.pair_view_selections(
            [_sel("side:1", rep=1), _sel("front:2", rep=2), _sel("side:2", rep=2)],
            catalog,
        )
        assert {v: s.ref for v, s in picked.items()} == {"side": "side:1"}
        assert counts == {"front": 1, "side": 2}

        # 2) 同级场景（兼容旧优先级排序）：即使 side:2 排在 front:1 之前，同组第 1 次仍成对配对
        picked_pair, _ = ev_mod.pair_view_selections(
            [_sel("side:1", rep=1), _sel("side:2", rep=2), _sel("front:1", rep=1)],
            catalog,
        )
        assert {v: s.ref for v, s in picked_pair.items()} == {"side": "side:1", "front": "front:1"}

        # 3) 同级场景（同次不同阶段不混拼）
        picked_phase, _ = ev_mod.pair_view_selections(
            [
                _sel("side:1", rep=1, phase_label="动作过程"),
                _sel("front:2", rep=1, phase_label="动作结束瞬间"),
            ],
            catalog,
        )
        assert {v: s.ref for v, s in picked_phase.items()} == {"side": "side:1"}

        # 4) 负向边界：catalog 缺失引用或无有效图时安全返回空
        picked_empty, counts_empty = ev_mod.pair_view_selections([_sel("side:404", rep=1)], catalog)
        assert picked_empty == {} and counts_empty == {"front": 0, "side": 0}

        # 5) 兼容 test_evidence_contract 中的 5 参数 _show_evidence 替身契约
        stub_calls: list[tuple[str, str]] = []
        boxes = {
            v: SimpleNamespace(
                view=v, view_label=v, title_var=FakeVar(""), show_text=lambda _t: None
            )
            for v in ("front", "side")
        }
        panel_stub = SimpleNamespace(
            boxes=boxes,
            reset_frames=lambda: None,
            _show_evidence=lambda box, _rec, sel, _ev, _dir: stub_calls.append((box.view, sel.ref)),
        )
        record = _combo_record()
        chk = record["result"]["checks"][1]
        chk["evidence"] = ["side:1", "front:2"]
        chk["evidenceDetails"] = [
            _detail("side:1", chk["id"], rep=1),
            _detail("front:2", chk["id"], rep=2),
        ]
        record["result"]["evidence"] = [catalog["side:1"], catalog["front:2"]]
        model = build_report_model(record)
        ev_mod.EvidenceView.load_frames(
            panel_stub, record, model.all_checks[1], model.evidence_catalog, Path.cwd()
        )
        assert stub_calls == [("side", "side:1")]

        # 6) 端到端在真实 EvidenceView 实例上验证“第1次仅侧面有图、第2次正侧都有图”如实展示单视角
        view = ev_mod.EvidenceView(_root)
        chk["evidence"] = ["side:1", "front:2", "side:2"]
        chk["evidenceDetails"] = [
            _detail("side:1", chk["id"], rep=1),
            _detail("front:2", chk["id"], purpose="reference", ref_for="side:2", rep=2),
            _detail("side:2", chk["id"], rep=2),
        ]
        record["result"]["evidence"] = [catalog["side:1"], catalog["front:2"], catalog["side:2"]]
        model2 = build_report_model(record)
        view.load_frames(record, model2.all_checks[1], model2.evidence_catalog, None)
        assert view.boxes["front"].image_label.cget("text") == "本次无正面有效证据帧"
        assert "其余1张代表画面见导出报告" in view.boxes["front"].title_var.get()
        side_title = view.boxes["side"].title_var.get()
        assert "第1次" in side_title and "动作过程" in side_title and "侧面问题依据" in side_title
        assert "第1帧" in side_title and "其余1张代表画面见导出报告" in side_title


def test_evidence_view_uses_sequential_iter_frames_and_rejects_bad_frame(
    monkeypatch, tmp_path: Path
):
    front_vid = _write_indexed_avi(tmp_path / "front.avi", frames=6)
    side_vid = _write_indexed_avi(tmp_path / "side.avi", frames=6)
    calls = _spy_sequential_only(monkeypatch, "结果页禁止调用随机寻帧 read_frame_at")

    with _headless_views(monkeypatch, *_PANEL_MODS) as (mods, root, rendered_imgs):
        ev_mod = mods[7]
        view = ev_mod.EvidenceView(root)
        lms = [[0.5, 0.5, 0.0, 1.0] for _ in range(33)]
        lms[13] = [0.4, 0.5, 0.0, 1.0]
        record = _combo_record()
        check_dict = record["result"]["checks"][1]
        check_dict["evidence"] = ["front:3", "side:2"]
        check_dict["evidenceDetails"] = [
            _detail("front:3", check_dict["id"], rep=1),
            _detail("side:2", check_dict["id"], purpose="reference", ref_for="front:3", rep=1),
        ]
        record["result"]["evidence"] = [_ev_item("front", 3, lms), _ev_item("side", 2, lms)]
        model = build_report_model(record)
        view.load_frames(
            record,
            model.all_checks[1],
            model.evidence_catalog,
            None,
            video_paths={"front": front_vid, "side": side_vid},
            cache_prefix="seq_test",
        )
        assert sorted(calls) == [("front.avi", [3]), ("side.avi", [2])]
        assert len(rendered_imgs) == 2
        assert view.has_zoomable_frames()
        # 检验取到第 3 帧底色（B=95）与第 2 帧底色（B=70）及高亮关节绘制（并非全黑/错帧）
        assert view._raw_cache["seq_test_front_3_(13,)"][0, 0, 0] in range(90, 102)
        assert view._raw_cache["seq_test_side_2_(13,)"][0, 0, 0] in range(65, 77)
        assert view.zoom_view("front") is not None

        # 帧号解析边界：复用 parse_nonneg_int，接收 "5"/5.0 并拒绝 -1/True/False
        f_chk = SimpleNamespace(
            **{
                **vars(model.all_checks[1]),
                "evidence_refs": ["front:f"],
                "evidence_details": [_detail("front:f", check_dict["id"], rep=1, joints=[13])],
                "members": (),
            }
        )
        for idx, raw_frame in enumerate(("5", 5.0)):
            cat = {"front:f": {**_ev_item("front", 5, lms), "id": "front:f", "frame": raw_frame}}
            view.load_frames(
                record,
                f_chk,
                cat,
                None,
                video_paths={"front": front_vid},
                cache_prefix=f"f{idx}",
            )
            assert view._raw_cache[f"f{idx}_front_5_(13,)"][0, 0, 0] in range(140, 152)
        calls_before_bad = len(calls)
        for bad_frame in (-1, True, False):
            view.boxes["front"].show_text("待刷新")
            bad_cat = {"front:f": {"id": "front:f", "view": "front", "frame": bad_frame}}
            view.load_frames(
                record,
                f_chk,
                bad_cat,
                None,
                video_paths={"front": front_vid},
                cache_prefix="bad_test",
            )
            assert view.boxes["front"].image_label.cget("text") == "原视频不可用或无法解码"
        assert len(calls) == calls_before_bad


def test_phase_bar_segment_filter_and_check_list_arm_labels(monkeypatch):
    with _headless_views(monkeypatch, *_PANEL_MODS) as (mods, root, _imgs):
        style_mod = mods[1]
        panel_mod = mods[-1]
        panel = panel_mod.FeedbackResultPanel(root)
        record = _combo_record()
        panel.set_record(record)

        # 1) 多段列表标题须区分前/后手同名项，实战式起止不冗余贴段名
        rows = {
            iid: panel.check_tree.item(iid, "values")[0] for iid in panel.check_tree.get_children()
        }
        assert rows["front_straight:motion:rear:guard_low"] == "[前手直拳 · 动作过程] 护手位置偏低"
        assert rows["rear_straight:motion:front:guard_low"] == "[后手直拳 · 动作过程] 护手位置偏低"
        assert (
            rows["step_footwork:motion:both:step_feet_together"]
            == "[上步步法 · 动作过程] 上步双脚并步过近"
        )
        assert rows["stance:start:front:stance_elbow"] == "[开始实战式] 前手肘角过大"
        assert rows["stance:end:front:stance_knee"] == "[结束实战式] 结束实战式双膝过直"

        # 2) 点击各个动作段按钮精准筛选且只高亮当前段按钮
        def _phase_btns() -> dict[str, Any]:
            return {str(b.cget("text")): b for b in panel.phase_bar.buttons_frame.winfo_children()}

        active_bg, inactive_bg = style_mod.STYLE_A["accent_blue_bg"], style_mod.STYLE_A["bg_card"]

        _phase_btns()["前手直拳 ★"].invoke()
        assert panel.check_tree.get_children() == (
            "front_straight:motion:rear:guard_low",
            "front_straight:finish:front:punch_extension",
        )
        b_front = _phase_btns()
        assert b_front["前手直拳 ★"].cget("bg") == active_bg
        assert b_front["后手直拳 ★"].cget("bg") == inactive_bg
        assert b_front["上步步法 ★"].cget("bg") == inactive_bg

        b_front["后手直拳 ★"].invoke()
        assert panel.check_tree.get_children() == ("rear_straight:motion:front:guard_low",)
        b_rear = _phase_btns()
        assert b_rear["后手直拳 ★"].cget("bg") == active_bg
        assert b_rear["前手直拳 ★"].cget("bg") == inactive_bg

        b_rear["上步步法 ★"].invoke()
        assert panel.check_tree.get_children() == ("step_footwork:motion:both:step_feet_together",)

        # 3) 起止实战式正常筛选；叠加状态筛选正常；未知阶段键安全不崩溃
        _phase_btns()["开始实战式"].invoke()
        assert panel.check_tree.get_children() == ("stance:start:front:stance_elbow",)

        _phase_btns()["结束实战式"].invoke()
        assert panel.check_tree.get_children() == ("stance:end:front:stance_knee",)

        panel.select_phase("front_straight")
        panel.select_status("candidate")
        assert panel.check_tree.get_children() == ("front_straight:motion:rear:guard_low",)

        panel.select_phase("segment")
        assert panel.check_tree.get_children() == ()
        assert panel.evidence.name_var.get() == "当前筛选下没有检查项目"

        # 4) 考试模式回归：动作阶段仍按具体 phase 正常筛选与高亮
        from tests.test_exam_result_panel import _exam_check, _exam_model

        ex_start = _exam_check(
            "stance:start:front:elbow",
            action="stance",
            action_label="实战式",
            phase="start",
            phase_label="开始实战式",
            status="violation",
        )
        ex_motion = _exam_check(
            "front_straight:motion:side:guard",
            action="front_straight",
            action_label="前手直拳",
            phase="motion",
            phase_label="动作过程",
            status="unable",
        )
        ex_model = _exam_model([ex_start, ex_motion])
        panel.set_exam_result(ex_model)
        panel.select_phase("motion")
        assert panel.check_tree.get_children() == (ex_motion.id,)
        panel.select_phase(None)
        assert set(panel.check_tree.get_children()) == {ex_start.id, ex_motion.id}


def test_history_evidence_window_reuses_shared_selection_and_sequential_decode(
    monkeypatch, tmp_path: Path
):
    rec_dir = tmp_path / ("e" * 32)
    rec_dir.mkdir(parents=True)
    _write_indexed_avi(rec_dir / "front.avi", frames=12)
    _write_indexed_avi(rec_dir / "side.avi", frames=12)
    calls = _spy_sequential_only(monkeypatch, "历史窗禁止调用随机寻帧 read_frame_at")

    with _headless_views(
        monkeypatch, "apps.tk.views.widgets", "apps.tk.views.practice_history"
    ) as ((_w_mod, hist_mod), root, rendered_imgs):
        lms = [[0.5, 0.5, 0.0, 1.0] for _ in range(33)]
        lms[15] = [0.3, 0.4, 0.0, 1.0]
        check_id = "rear_straight:motion:front:guard_low"
        # 4 次重复（共 8 张选图，突破旧 [:3] 硬截上限），第 1 次含非代表帧与 representative=True 峰值帧
        details: list[dict[str, Any]] = [
            _detail("side:1", check_id, rep=1, joints=[15], representative=False)
        ]
        for rep, frame in ((1, 2), (2, 4), (3, 6), (4, 8)):
            details.extend(
                [
                    _detail(f"side:{frame}", check_id, rep=rep, joints=[15], representative=True),
                    _detail(
                        f"front:{frame}",
                        check_id,
                        purpose="reference",
                        ref_for=f"side:{frame}",
                        rep=rep,
                        joints=[15],
                    ),
                ]
            )
        evidence_catalog = [_ev_item(v, f, lms) for f in (1, 2, 4, 6, 8) for v in ("front", "side")]
        check_spec = (
            "rear_straight",
            "后手直拳",
            "motion",
            "动作过程",
            "guard_low",
            "护手位置偏低（试用）",
            "前手（左）",
            "candidate",
            "护手低于标准",
        )
        check_dict = {
            **_chk(check_spec),
            "id": check_id,
            "evidence": [d["ref"] for d in details],
            "evidenceDetails": details,
        }
        record = {
            "id": "e" * 32,
            "action": "step_straight_combo",
            "stance": "left",
            "videos": {"front": "front.avi", "side": "side.avi"},
            "result": {"schemaVersion": 1, "checks": [check_dict], "evidence": evidence_catalog},
        }
        win = hist_mod.EvidenceWindow(root, record, check_dict, rec_dir)
        assert win.window.title() == "证据帧 · 护手位置偏低"
        # 4 次 × 正侧 2 帧 = 8 张图（旧 [:3] 会丢第 4 次；且不包含非代表帧 side:1）
        assert len(win.window._photos) == 8
        assert len(rendered_imgs) == 8
        # 每路视频仅单趟按升序帧号顺序解码，且跳过了非代表帧 1
        assert sorted(calls) == [("front.avi", [2, 4, 6, 8]), ("side.avi", [2, 4, 6, 8])]

        def _win_labels(win_obj: Any) -> list[str]:
            return [
                c.cget("text")
                for p in win_obj.winfo_children()
                for c in p.winfo_children()
                if getattr(c, "kind", "") == "label"
            ]

        label_texts = _win_labels(win.window)
        assert any(
            "第4次" in text and "动作过程" in text and "第8帧" in text for text in label_texts
        )
        assert not any("第1帧" in text for text in label_texts)
        # 网格按左列正面(col=0)、右列侧面(col=1)成对排布
        panels = [c for c in win.window.winfo_children() if c.grid_pos is not None]
        assert {(p.grid_pos[0], p.grid_pos[1]) for p in panels} == {
            (r, c) for r in range(4) for c in (0, 1)
        }
        # 校验调用了公共 annotate_evidence_frame 绘制红色高亮关键点（不再只是纯绿点）
        first_rgb = rendered_imgs[0]
        py, px = round(0.4 * 100), round(0.3 * 100)
        assert first_rgb[py, px, 0] > 200  # RGB 中 R 通道高亮（来自 BGR (14, 64, 235)）

        # 负向边界：旧版无 id/无证据记录安全降级
        empty_win = hist_mod.EvidenceWindow(
            root,
            {"result": {"evidence": []}},
            {"name": "抬手过慢（试用）", "evidence": []},
            rec_dir,
        )
        assert empty_win.window.title() == "证据帧 · 抬手过慢"
        assert empty_win.window._photos == []

        # 负向边界：符号链接视频被安全拒绝并降级显示不可用提示
        symlink_dir = tmp_path / ("f" * 32)
        symlink_dir.mkdir()
        try:
            (symlink_dir / "front.avi").symlink_to(rec_dir / "front.avi")
            (symlink_dir / "side.avi").symlink_to(rec_dir / "side.avi")
        except OSError:
            pass
        else:
            sym_win = hist_mod.EvidenceWindow(root, record, check_dict, symlink_dir)
            assert sym_win.window._photos == []
            assert "原视频已不可用" in _win_labels(sym_win.window)

        # 帧号解析边界：历史窗复用 parse_nonneg_int，接收 "5"/5.0 并拒绝 -1/True/False
        f_detail = _detail("front:f", check_id, rep=1, joints=[15])
        for frame_val, valid in (
            ("5", True),
            (5.0, True),
            (-1, False),
            (True, False),
            (False, False),
        ):
            calls_n, imgs_n = len(calls), len(rendered_imgs)
            f_chk_dict = {**check_dict, "evidence": ["front:f"], "evidenceDetails": [f_detail]}
            f_rec = {
                **record,
                "result": {
                    "schemaVersion": 1,
                    "checks": [f_chk_dict],
                    "evidence": [
                        {**_ev_item("front", 5, lms), "id": "front:f", "frame": frame_val}
                    ],
                },
            }
            w = hist_mod.EvidenceWindow(root, f_rec, f_chk_dict, rec_dir)
            assert len(w.window._photos) == (1 if valid else 0)
            assert len(calls) == calls_n + (1 if valid else 0)
            if valid:
                assert calls[-1] == ("front.avi", [5])
                assert rendered_imgs[imgs_n][0, 0, 2] in range(140, 152)
            else:
                assert "原视频已不可用" in _win_labels(w.window)
