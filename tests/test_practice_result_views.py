# -*- coding: utf-8 -*-
"""结果页证据区、诊断折叠区与练习历史弹窗的分层测量展示无头测试。"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import importlib
import sys
from types import SimpleNamespace

import pytest

from core.reporting import (
    NormalizedCheck,
    StatusCounts,
    build_check_measurement_view,
    build_report_model,
    format_check_detail_text,
    format_local_datetime,
    render_model_html,
    render_report_text,
)
from tests.tk_headless_doubles import (
    FakeVar,
    HeadlessTclError,
    active_tcl_error,
    headless_tk_modules,
    make_fake_tk,
    restore_imported_modules,
)


class _PackedWidget:
    """记录 pack/grid 显隐、Treeview 行、Text 缓冲与 Button 回调的轻量无头替身。"""

    def __init__(
        self,
        master=None,
        *,
        text: str = "",
        textvariable=None,
        command=None,
        **kwargs,
    ) -> None:
        self.master = master
        self.command = command
        self.attrs = dict(kwargs, text=text)
        if textvariable is not None:
            self.attrs["textvariable"] = textvariable
        self.children: list[_PackedWidget] = []
        self.alive = True
        self.packed = False
        self.rows: dict[str, tuple[tuple, tuple]] = {}
        self.order: list[str] = []
        self.selected: tuple[str, ...] = ()
        self.text_buf = ""
        self.entry_val = ""
        if isinstance(master, _PackedWidget):
            master.children.append(self)

    def __getattr__(self, _name: str):
        return lambda *_a, **_k: self

    def winfo_children(self):
        return [c for c in self.children if c.alive]

    def winfo_exists(self) -> bool:
        return self.alive

    def configure(self, **kw) -> None:
        self.attrs.update(kw)

    def cget(self, key: str):
        if key == "text" and self.attrs.get("textvariable") is not None:
            return self.attrs["textvariable"].get()
        return self.attrs.get(key, "")

    def pack(self, **_kw) -> None:
        self.packed = True

    def pack_forget(self) -> None:
        self.packed = False

    def grid(self, **_kw) -> None:
        self.packed = True

    def grid_remove(self) -> None:
        self.packed = False

    def destroy(self) -> None:
        self.alive = False
        for child in list(self.children):
            child.destroy()

    def invoke(self):
        return self.command() if self.command is not None else None

    def insert(self, *args, **kwargs):
        if "iid" in kwargs or "values" in kwargs:
            iid = str(kwargs.get("iid", ""))
            self.rows[iid] = (tuple(kwargs.get("values", ())), tuple(kwargs.get("tags", ())))
            if iid not in self.order:
                self.order.append(iid)
            return iid
        chunk = str(args[1] if len(args) > 1 else "")
        self.text_buf += chunk
        self.entry_val += chunk
        return None

    def delete(self, *items) -> None:
        if items == ("1.0", "end") or items == (0, "end"):
            self.text_buf = ""
            self.entry_val = ""
            return
        for iid in items:
            self.rows.pop(iid, None)
            if iid in self.order:
                self.order.remove(iid)
        self.selected = tuple(s for s in self.selected if s in self.rows)

    def get_children(self) -> tuple[str, ...]:
        return tuple(self.order)

    def item(self, iid: str, option: str | None = None):
        values, tags = self.rows[iid]
        data = {"values": values, "tags": tags}
        return data[option] if option else data

    def selection_set(self, iid: str) -> None:
        self.selected = (iid,) if iid in self.rows else ()

    def selection(self) -> tuple[str, ...]:
        return self.selected

    def get(self, *_args) -> str:
        return self.text_buf or self.entry_val


@contextmanager
def _headless_view_modules(monkeypatch: pytest.MonkeyPatch, *names: str):
    """在无 tkinter 或有 tkinter 环境下统一加载目标 Tk 视图模块并返回包级代理根。"""

    def _kind(cls_name: str):
        return type(f"_Fake{cls_name}", (_PackedWidget,), {})

    tk_mod = make_fake_tk(active_tcl_error() if "tkinter" in sys.modules else HeadlessTclError)
    tk_mod.Misc = _PackedWidget
    for attr in (
        "Tk",
        "Toplevel",
        "Frame",
        "Label",
        "Button",
        "Canvas",
        "Text",
        "Scrollbar",
        "Listbox",
    ):
        setattr(tk_mod, attr, _kind(attr))
    for attr in ("Frame", "Labelframe", "Label", "Button", "Entry", "Scrollbar", "Treeview"):
        setattr(tk_mod.ttk, attr, _kind(attr))

    with restore_imported_modules(), monkeypatch.context() as mp:
        try:
            import tkinter as real_tk
        except ImportError:
            real_tk = None
        if real_tk is None:
            mp.setitem(sys.modules, "tkinter", tk_mod)
            mp.setitem(sys.modules, "tkinter.ttk", tk_mod.ttk)
            mp.setitem(sys.modules, "tkinter.filedialog", tk_mod.filedialog)
            mp.setitem(sys.modules, "tkinter.messagebox", tk_mod.messagebox)
        mods = [importlib.import_module(name) for name in names]
        for mod in mods:
            for attr, val in (
                ("tk", tk_mod),
                ("ttk", tk_mod.ttk),
                ("messagebox", tk_mod.messagebox),
                ("StringVar", FakeVar),
                ("Text", tk_mod.Text),
                ("Canvas", tk_mod.Canvas),
                ("Toplevel", tk_mod.Toplevel),
            ):
                if hasattr(mod, attr):
                    mp.setattr(mod, attr, val)
        yield tuple(mods), _PackedWidget()


def _walk_packed_texts(widget: _PackedWidget) -> list[str]:
    if not widget.packed:
        return []
    out = [str(widget.cget("text"))] if widget.cget("text") else []
    for child in widget.winfo_children():
        out.extend(_walk_packed_texts(child))
    return out


def _layered_record() -> dict:
    """构造含结构化必要数据、多轮次、双视角、无法判断与本地时区复核记录的测试样本。"""
    rec = {
        "schemaVersion": 1,
        "id": "c" * 32,
        "studentId": "001",
        "studentName": "张同学",
        "action": "straight_combo",
        "stance": "left",
        "createdAt": "2026-10-01T10:00:00Z",
        "expiresAt": "2026-10-10T12:00:00+00:00",
        "revision": 1,
        "status": "ready",
        "sourcePaths": {"front": "front.mp4", "side": "side.mp4"},
        "videos": {"front": "front.mp4", "side": "side.mp4"},
        "result": {
            "schemaVersion": 1,
            "ruleVersion": "sanda-feedback-mediapipe-2026-09-20-v4",
            "action": "straight_combo",
            "stance": "left",
            "backend": "mediapipe",
            "poseVariant": "full",
            "delegate": "cpu",
            "needsRerecord": False,
            "evidence": [],
        },
    }
    rec["result"]["diagnostics"] = {
        "front": {
            "phaseSource": "own_view",
            "bodyValidFrames": 18,
            "totalFrames": 20,
            "jointValidRatios": [0.40 if i == 15 else 0.55 if i == 32 else 1.0 for i in range(33)],
            "reason": "已检测到动作",
        },
        "side": {
            "phaseSource": "front_synchronized_timing",
            "bodyValidFrames": 20,
            "totalFrames": 20,
            "jointValidRatios": [1.0] * 33,
            "reason": "已检测到动作",
        },
    }
    rec["result"]["capture"] = {
        "front": {"width": 1280, "height": 720, "sourceFps": 30.0},
        "side": {"width": 1280, "height": 720, "sourceFps": 30.0},
    }
    rec["result"]["alignment"] = {
        "method": "shared_clock",
        "sideOffsetSeconds": 0.125,
        "reliable": True,
        "timingSource": "front",
        "sourceSelection": {"reason": "正面关键点更完整"},
        "eventCounts": {"front": {"front_straight": 1}},
    }
    rec["result"]["reviewHistory"] = [
        {
            "checkId": "stance:end:front:guard_elbow",
            "at": "2026-10-01T10:05:00Z",
            "teacher": "李老师",
            "after": "confirmed",
            "reason": r"核对无误 D:\private\clip.mp4",
        }
    ]
    rec["result"]["checks"] = [
        {
            "id": "stance:end:front:guard_elbow",
            "code": "guard_elbow",
            "name": "护手肘抬高",
            "bodyPart": "护手肘",
            "segment": "stance",
            "segmentLabel": "实战式",
            "phase": "end",
            "phaseLabel": "结束实战式",
            "standard": "护手侧手肘自然下垂护肋；判定：肘在肩下距离 ≥ 0.18 倍上身长",
            "source": "散打教学规范",
            "status": "candidate",
            "review": "confirmed",
            "reason": "肘在肩下距离实测中位 0.10 倍上身长（要求 ≥ 0.18 倍上身长）",
            "fusion": {
                "method": "primary_view",
                "baseWeights": {"front": 1.0, "side": 0.0},
            },
            "measurements": [
                {
                    "view": "front",
                    "validFrames": 18,
                    "totalFrames": 20,
                    "violationRatio": 0.75,
                    "verdictMode": "settled_tail",
                    "triggerRatio": 0.30,
                    "settledFrames": 10,
                    "values": [
                        {
                            "name": "肘在肩下距离",
                            "unit": "倍上身长",
                            "median": 0.10,
                            "min": 0.06,
                            "max": 0.14,
                            "targetText": "≥ 0.18 倍上身长",
                            "representativeValue": 0.08,
                            "verdictValue": 0.10,
                        }
                    ],
                }
            ],
            "evidence": [],
        },
        {
            "id": "front_hook:finish:front:shoulder_level",
            "code": "shoulder_level",
            "name": "摆拳高度未与肩平",
            "bodyPart": "前拳",
            "segment": "front_hook",
            "segmentLabel": "前手摆拳",
            "phase": "finish",
            "phaseLabel": "动作结束瞬间",
            "standard": "摆拳打到瞬间拳头与肩大致齐平；判定：拳肩高度差 ≤ 0.20 倍上身长",
            "source": "散打教学规范",
            "status": "candidate",
            "review": "pending",
            "reason": "正侧拳肩高度差均超出 0.20 倍上身长",
            "fusion": {
                "method": "weighted_support",
                "baseWeights": {"front": 0.6, "side": 0.4},
                "effectiveWeights": {"front": 0.6, "side": 0.4},
                "support": 1.0,
            },
            "measurements": [
                {
                    "view": "front",
                    "validFrames": 12,
                    "totalFrames": 12,
                    "violationRatio": 1.0,
                    "values": [
                        {
                            "name": "拳肩高度差",
                            "unit": "倍上身长",
                            "median": 0.25,
                            "min": 0.21,
                            "max": 0.29,
                            "targetText": "≤ 0.20 倍上身长",
                            "verdictValue": 0.25,
                        }
                    ],
                },
                {
                    "view": "side",
                    "validFrames": 10,
                    "totalFrames": 10,
                    "violationRatio": 0.90,
                    "values": [
                        {
                            "name": "拳肩高度差",
                            "unit": "倍上身长",
                            "median": 0.22,
                            "min": 0.18,
                            "max": 0.25,
                            "targetText": "≤ 0.20 倍上身长",
                            "verdictValue": 0.22,
                        }
                    ],
                },
            ],
            "evidence": [],
        },
        {
            "id": "stance:start:side:stance_width",
            "code": "stance_width",
            "name": "站距不足",
            "bodyPart": "双脚",
            "segment": "stance",
            "segmentLabel": "实战式",
            "phase": "start",
            "phaseLabel": "开始实战式",
            "standard": "两脚站距大致与肩同宽；判定：两脚站距与肩宽比保持在 0.70～1.35 倍肩宽",
            "source": "散打教学规范",
            "status": "unable",
            "review": "pending",
            "reason": "左脚尖有效帧不足",
            "measurements": [
                {
                    "view": "front",
                    "validFrames": 0,
                    "totalFrames": 7,
                    "violationRatio": None,
                    "values": [],
                }
            ],
            "evidence": [],
        },
        {
            "id": "stance:start:front:stance_elbow",
            "code": "stance_elbow",
            "name": "前手肘角",
            "bodyPart": "前肘",
            "segment": "stance",
            "segmentLabel": "实战式",
            "phase": "start",
            "phaseLabel": "开始实战式",
            "standard": "前手自然架起微屈；判定：前手肘角保持在 80°～135°",
            "source": "散打教学规范",
            "status": "not_observed",
            "review": "pending",
            "reason": "前手肘角保持在要求区间内",
            "measurements": [],
            "evidence": [],
        },
    ]
    return rec


def test_evidence_display_content_layers_essential_vs_detail_and_audit(monkeypatch):
    """纯逻辑分层：默认块只留标准/依据/必要物理量，详细数据与复核日志全部隔离到 detail_text。"""
    model = build_report_model(_layered_record())
    with headless_tk_modules(monkeypatch, "apps.tk.views.practice_result.evidence_view") as (
        (ev_mod,),
        _,
    ):
        cand = next(c for c in model.all_checks if c.id == "stance:end:front:guard_elbow")
        c_view = ev_mod.build_evidence_display_content(cand)
        assert c_view.standard_text == (
            "动作标准：护手侧手肘自然下垂护肋；判定：肘在肩下距离 ≥ 0.18 倍上身长（出处：散打教学规范）"
        )
        assert (
            c_view.reason_text
            == "判定依据：肘在肩下距离实测中位 0.10 倍上身长（要求 ≥ 0.18 倍上身长）"
        )
        assert "必要测量数据：" in c_view.essential_text
        assert (
            "肘在肩下距离：0.10 倍上身长（截图帧 0.08 倍上身长；要求 ≥ 0.18 倍上身长）"
            in c_view.essential_text
        )
        for noise in ("观察机位", "有效帧", "超标帧占比", "视角权重", "稳定段", "复核"):
            assert noise not in c_view.essential_text
            assert noise not in c_view.reason_text
        assert c_view.has_details is True
        assert "详细数据：" in c_view.detail_text and "稳定尾段 10 帧" in c_view.detail_text
        assert "视角权重" not in c_view.detail_text
        assert "复核记录：" in c_view.detail_text
        assert format_local_datetime("2026-10-01T10:05:00Z") in c_view.detail_text
        assert "2026-10-01T10:05:00Z" not in c_view.detail_text
        assert r"D:\private" not in c_view.detail_text and "[已脱敏路径]" in c_view.detail_text
        assert "1 倍上身长" in c_view.unit_note

        unable = next(c for c in model.all_checks if c.id == "stance:start:side:stance_width")
        u_view = ev_mod.build_evidence_display_content(unable)
        assert u_view.essential_text == ""
        assert u_view.has_details is True
        assert "有效帧 0/7，超标帧占比 不可用" in u_view.detail_text

        degree_only = next(c for c in model.all_checks if c.id == "stance:start:front:stance_elbow")
        d_view = ev_mod.build_evidence_display_content(degree_only)
        assert d_view.unit_note == ""
        assert d_view.has_details is False


def test_evidence_view_toggle_hides_detail_until_expanded_and_resets_on_switch(monkeypatch):
    """控件级无头实测：默认仅展示必要测量数据，点击展开后显现详细与复核，切项自动收起复位。"""
    mod_names = (
        "apps.tk.views.practice_result.exam_view_types",
        "apps.tk.views.practice_result.style",
        "apps.tk.views.practice_result.header",
        "apps.tk.views.practice_result.overview",
        "apps.tk.views.practice_result.action_tabs",
        "apps.tk.views.practice_result.phase_bar",
        "apps.tk.views.practice_result.check_list",
        "apps.tk.views.practice_result.evidence_view",
        "apps.tk.views.practice_result.review_box",
        "apps.tk.views.practice_result.diagnostics",
        "apps.tk.views.practice_result.action_bar",
        "apps.tk.views.practice_result.panel",
    )
    record = _layered_record()
    with _headless_view_modules(monkeypatch, *mod_names) as (mods, root_box):
        evt_mod, panel_mod = mods[0], mods[-1]
        panel = panel_mod.FeedbackResultPanel(root_box)
        panel.pack()
        panel.set_record(record)

        # 默认选中首项候选问题（guard_elbow）：折叠状态仅可见必要数据，不含详细/复核噪声
        assert panel.evidence.detail_expanded is False
        assert "展开详细数据与复核日志" in str(panel.evidence.detail_toggle_btn.cget("text"))
        collapsed_text = "\n".join(_walk_packed_texts(panel.evidence.frame))
        assert "动作标准：" in collapsed_text and "判定依据：" in collapsed_text
        assert "必要测量数据：" in collapsed_text
        assert "肘在肩下距离：0.10 倍上身长" in collapsed_text
        assert "1 倍上身长" in collapsed_text
        for hidden in ("详细数据：", "有效帧 18/20", "复核记录：", "2026-10-01T10:05:00Z"):
            assert hidden not in collapsed_text

        # 点击展开详细数据与复核日志
        panel.evidence.detail_toggle_btn.invoke()
        assert panel.evidence.detail_expanded is True
        assert "收起详细数据与复核日志" in str(panel.evidence.detail_toggle_btn.cget("text"))
        expanded_text = "\n".join(_walk_packed_texts(panel.evidence.frame))
        assert "详细数据：" in expanded_text and "有效帧 18/20" in expanded_text
        assert "复核记录：" in expanded_text and "由 李老师 复核为「已确认」" in expanded_text
        assert "视角权重" not in expanded_text

        # 切换到无法判断项（无必要物理量，有详细帧数）：自动收起旧详情，再展开新详情
        panel.select_check("stance:start:side:stance_width")
        assert panel.evidence.detail_expanded is False
        assert "展开详细数据与复核日志" in str(panel.evidence.detail_toggle_btn.cget("text"))
        unable_collapsed = "\n".join(_walk_packed_texts(panel.evidence.frame))
        assert "必要测量数据：" not in unable_collapsed
        assert "有效帧 18/20" not in unable_collapsed
        panel.evidence.detail_toggle_btn.invoke()
        assert "有效帧 0/7，超标帧占比 不可用" in "\n".join(
            _walk_packed_texts(panel.evidence.frame)
        )

        # 切换到无任何详情的未见异常项：隐藏展开按钮
        panel.select_check("stance:start:front:stance_elbow")
        assert panel.evidence.detail_expanded is False
        assert panel.evidence.detail_toggle_btn.packed is False

        # 考试模式同样走同一分层并随切项收起
        exam_chk = build_report_model(record).candidate_checks[0]
        panel.evidence.detail_expanded = True
        panel.evidence.show_exam_check(
            exam_chk,
            evt_mod.read_check_exam_info(exam_chk),
        )
        assert panel.evidence.detail_expanded is False
        assert "肘在肩下距离：0.10 倍上身长" in "\n".join(_walk_packed_texts(panel.evidence.frame))


def test_diagnostics_header_matches_displayed_lines_and_handles_missing(monkeypatch):
    """诊断折叠标题只承诺实际展示的字段，并补齐关键点比例与时间对应/分段信息。"""
    with _headless_view_modules(monkeypatch, "apps.tk.views.practice_result.diagnostics") as (
        (diag_mod,),
        root_box,
    ):
        header = diag_mod.COLLAPSED_HEADER_TEXT
        assert "对齐残差" not in header and "测量数据" not in header
        assert "分辨率与帧率" in header and "关键点比例" in header and "时间对应与分段" in header

        model = build_report_model(_layered_record())
        lines = "\n".join(diag_mod.diagnostics_lines(model))
        assert "1280×720" in lines and "30.0" in lines
        assert "可见肩髋链 18/20 帧" in lines
        assert "【正面关键点比例】核心点均值" in lines
        assert "左腕 40%" in lines and "右脚尖 55%" in lines
        assert "时间对应：共同采集时钟；侧面时间偏移0.125秒；可对应。" in lines
        assert "1 倍上身长" in lines

        old_rec = _layered_record()
        old_rec["result"]["diagnostics"] = {}
        old_rec["result"]["capture"] = {}
        old_rec["result"]["alignment"] = {}
        old_lines = "\n".join(diag_mod.diagnostics_lines(build_report_model(old_rec)))
        assert "【正面关键点比例】未记录" in old_lines
        assert "【时间对应与分段】未记录" in old_lines
        assert "98%" not in old_lines and "95%" not in old_lines and "正常" not in old_lines

        acc = diag_mod.DiagnosticsAccordion(root_box)
        assert acc.expanded is False
        assert acc.toggle_btn.cget("text") == diag_mod.COLLAPSED_HEADER_TEXT
        assert acc.content.packed is False
        acc.show(model)
        assert "左腕 40%" in acc.text.get("1.0", "end")
        acc.toggle_btn.invoke()
        assert acc.expanded is True and acc.content.packed is True
        assert acc.toggle_btn.cget("text") == diag_mod.EXPANDED_HEADER_TEXT
        acc.clear()
        assert acc.expanded is False and acc.content.packed is False


def test_single_normalized_check_ssot_across_all_surfaces(monkeypatch):
    """P1-7: 单条 NormalizedCheck 在无原始字段时，5 处渲染共用 build_check_measurement_view 唯一事实来源。"""
    nc = NormalizedCheck(
        id="stance:start:front:stance_elbow",
        code="stance_elbow",
        name="前手肘角",
        body_part="前侧臂肘（左）",
        segment="stance",
        segment_label="实战式",
        phase="start",
        phase_label="开始实战式",
        standard="前手自然架起微屈；判定：前手肘角保持在 80°～135°",
        source="",
        status="candidate",
        status_display="发现疑似问题",
        review="confirmed",
        review_display="教师已确认",
        reason="前手肘角实测中位 75.0°",
        measurements=[],
        fusion=None,
        audit_logs=[],
        members=(),
        essential_lines=("前手肘角：75.0°（要求 80°～135°）",),
        detail_lines=("观察机位：正面",),
        audit_lines=("2026-10-01 复核为「已确认」；原因：确认",),
    )
    mview = build_check_measurement_view(nc)
    assert mview.essential_lines == nc.essential_lines
    assert mview.detail_lines == nc.detail_lines
    assert mview.audit_lines == nc.audit_lines

    detail_txt = format_check_detail_text(nc)
    expected_detail = (
        "必要测量数据：\n  前手肘角：75.0°（要求 80°～135°）\n"
        "详细数据：\n  观察机位：正面\n"
        "复核记录：\n  2026-10-01 复核为「已确认」；原因：确认"
    )
    assert detail_txt == expected_detail

    base = build_report_model(_layered_record())
    model = replace(
        base,
        counts=StatusCounts(
            total_checks=1,
            candidate_count=1,
            confirmed_count=1,
            unconfirmed_count=0,
            revoked_count=0,
            not_observed_count=0,
            unable_count=0,
        ),
        candidate_checks=[nc],
        revoked_checks=[],
        not_observed_checks=[],
        unable_checks=[],
        all_checks=[nc],
    )
    report_txt = render_report_text(model)
    indented = "\n".join(f"  {line}" for line in expected_detail.splitlines())
    assert indented in report_txt

    report_html = render_model_html(model)
    ess_panel = report_html.split('class="tab-panel tab-panel-essential"', 1)[1].split(
        'class="tab-panel tab-panel-detail"', 1
    )[0]
    det_panel = report_html.split('class="tab-panel tab-panel-detail"', 1)[1].split(
        "</div>\n              </div>", 1
    )[0]
    assert "前手肘角：75.0°（要求 80°～135°）" in ess_panel
    assert "观察机位：正面" in det_panel
    assert "2026-10-01 复核为「已确认」；原因：确认" in det_panel

    with headless_tk_modules(monkeypatch, "apps.tk.views.practice_result.evidence_view") as (
        (ev_mod,),
        _,
    ):
        ev = ev_mod.build_evidence_display_content(nc)
        assert ev.essential_text == "必要测量数据：\n  前手肘角：75.0°（要求 80°～135°）"
        assert ev.detail_text == (
            "详细数据：\n  观察机位：正面\n复核记录：\n  2026-10-01 复核为「已确认」；原因：确认"
        )

    with_raw = replace(
        nc,
        measurements=[
            {
                "view": "side",
                "validFrames": 5,
                "totalFrames": 5,
                "violationRatio": 1.0,
                "values": [
                    {"name": "前手肘角", "unit": "度", "median": 65.0, "min": 65.0, "max": 65.0}
                ],
            }
        ],
    )
    assert build_check_measurement_view(with_raw).detail_lines[0] == "观察机位：侧面"


def test_practice_history_check_detail_and_local_timestamps(monkeypatch):
    """历史弹窗明细复用共享分层格式，标准/出处/依据/必要/详细/本地时间复核齐全且无单视角权重套话。"""
    record = _layered_record()
    checks = {c["id"]: c for c in record["result"]["checks"]}
    with _headless_view_modules(monkeypatch, "apps.tk.views.practice_history") as (
        (hist_mod,),
        root_box,
    ):
        single_text = hist_mod.check_detail_text(record, checks["stance:end:front:guard_elbow"])
        assert "标准：护手侧手肘自然下垂护肋；判定：肘在肩下距离 ≥ 0.18 倍上身长" in single_text
        assert "出处：散打教学规范" in single_text
        assert "依据：肘在肩下距离实测中位 0.10 倍上身长（要求 ≥ 0.18 倍上身长）" in single_text
        assert "必要测量数据：\n  肘在肩下距离：0.10 倍上身长" in single_text
        assert "详细数据：\n  观察机位：正面" in single_text
        assert "有效帧 18/20（其中稳定尾段 10 帧），超标帧占比 75%" in single_text
        assert "复核记录：\n  " + format_local_datetime("2026-10-01T10:05:00Z") in single_text
        assert "由 李老师 复核为「已确认」" in single_text
        for forbidden in (
            "2026-10-01T10:05:00Z",
            r"D:\private",
            "视角基础权重",
            "实际权重",
            "工程初值",
            "不能称为双视角一致",
        ):
            assert forbidden not in single_text

        dual_text = hist_mod.check_detail_text(
            record, checks["front_hook:finish:front:shoulder_level"]
        )
        assert "拳肩高度差（正面）：0.25 倍上身长（要求 ≤ 0.20 倍上身长）" in dual_text
        assert "视角权重：基础 正面 60% / 侧面 40%" in dual_text
        assert "实际权重：正面 60% / 侧面 40%；问题支持度 100%" in dual_text

        # HistoryWindow.refresh() 列表时间统一转为本地时间
        record["result"]["summary"] = "发现疑似问题"
        fake_store = SimpleNamespace(list=lambda _sid: [record], get=lambda _rid: record)
        controls = SimpleNamespace(
            identity=lambda: {"studentId": "001"},
            analysis=SimpleNamespace(busy=False, current=None, history=lambda: fake_store),
            export=lambda: None,
            reanalyze=lambda _rid: None,
            set_current=lambda _rec: None,
            show_result=lambda _txt: None,
        )
        win = hist_mod.HistoryWindow(root_box, controls)
        row_values = win.history_tree.item(record["id"], "values")
        assert row_values[0] == format_local_datetime("2026-10-01T10:00:00Z")
        assert "2026-10-01T10:00:00Z" not in row_values[0] and " UTC" not in row_values[0]
