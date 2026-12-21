# -*- coding: utf-8 -*-
"""学生练习双复核入口统一同步、历史独立选择与异步 Treeview 刷新回归测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from core.reporting import REVIEW_LABELS

from tests.practice_ownership_harness import CAND_ID, PracticeHarness, build_harness, neutral_result


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """为复核同步与历史刷新测试提供隔离的无头练习闭环测试台。"""
    with build_harness(tmp_path, monkeypatch) as h:
        yield h


def _assert_five_views(
    h: PracticeHarness, *, record_id: str, revision: int, status_text: str, check_review: str
) -> None:
    session, hist = h.controller.practice, h.controls.history_window
    assert session is not None and hist is not None
    records = (h.controls.current, session.current_record, h.panel.record, hist.selected_record)
    for rec in records:
        assert rec is not None and rec["id"] == record_id and rec["revision"] == revision
        chk = next(c for c in rec["result"]["checks"] if c["id"] == CAND_ID)
        assert chk["review"] == check_review
    assert status_text in h.block.result_text
    assert status_text in hist.detail.get("1.0", "end")


def test_t4_review_from_result_panel_syncs_all_views_and_html(harness: PracticeHarness):
    """T4：双窗同开同一记录时，从结果页复核仅写盘一次、零额外读盘并同步五处与三份 HTML。"""
    h = harness
    h.seed_ready_recording("001", "学员甲", segment_id="t4")
    h.judge_and_drain(lambda *_a, **_k: neutral_result("复核前摘要"))
    assert h.panel.record is not None
    rec_id = h.panel.record["id"]
    h.open_and_select_history(rec_id)

    h.store.reset_counts()
    h.controls.analysis.busy = True
    h.controller.review(rec_id, CAND_ID, "confirmed", "王老师", "忙态应拦截")
    assert h.store.review_calls == []
    h.controls.analysis.busy = False

    h.store.reset_counts()
    h.controller.review(rec_id, CAND_ID, "confirmed", "王老师", "确认理由")
    assert len(h.store.review_calls) == 1 and h.store.get_calls == [rec_id]
    _assert_five_views(
        h, record_id=rec_id, revision=2, status_text="已确认", check_review="confirmed"
    )
    h.assert_exports_contain("t4", rec_id, "Rev 2", "已确认", "王老师")


def test_t5_review_from_history_window_syncs_all_views_and_html(harness: PracticeHarness):
    """T5：双窗同开同一记录时，从历史窗撤销复核仅写盘一次、零额外读盘并同步五处与三份 HTML。"""
    h = harness
    h.seed_ready_recording("001", "学员甲", segment_id="t5")
    h.judge_and_drain(lambda *_a, **_k: neutral_result("历史复核摘要"))
    assert h.panel.record is not None
    rec_id = h.panel.record["id"]
    h.controller.review(rec_id, CAND_ID, "confirmed", "王老师", "先确认")

    hist = h.open_and_select_history(rec_id)
    hist.check_tree.selection_set(CAND_ID)
    hist.check_tree.drain_events()
    hist.teacher.set("李老师")
    hist.review_reason.set("撤销理由")
    h.store.reset_counts()
    hist.review("revoked")
    assert len(h.store.review_calls) == 1 and h.store.get_calls == [rec_id]
    _assert_five_views(
        h, record_id=rec_id, revision=3, status_text="已撤销", check_review="revoked"
    )
    assert hist.check_tree.item(CAND_ID, "values")[3] == REVIEW_LABELS["revoked"]
    h.assert_exports_contain("t5", rec_id, "Rev 3", "已撤销", "李老师")


def test_t6_history_independence_cross_review_reanalyze_and_exam_isolation(
    harness: PracticeHarness, monkeypatch: pytest.MonkeyPatch
):
    """T6：历史选择独立、跨记录复核互不干扰、空选防回退、重分析同 ID 同步与考试模式隔离。"""
    h = harness
    h.set_identity("001", "学员甲")
    rec1 = h.add_stored_record("001", "学员甲", "记录一", tag="t6_r1")
    rec2 = h.add_stored_record("001", "学员甲", "记录二", tag="t6_r2")
    session = h.controller.practice
    assert session is not None
    session.record_id, session.current_record = rec1["id"], rec1
    h.controller.show_result(rec1)

    hist = h.open_and_select_history(rec2["id"])
    assert h.controls.current["id"] == rec1["id"] and "记录一" in h.block.result_text
    assert session.record_id == rec1["id"] and h.panel.record["id"] == rec1["id"]

    h.controller.review(rec1["id"], CAND_ID, "confirmed", "王老师", "评一")
    assert h.panel.record["revision"] == 2 and session.current_record["revision"] == 2
    assert h.controls.current["revision"] == 2 and "已确认" in h.block.result_text
    assert hist.selected_record["id"] == rec2["id"] and hist.selected_record["revision"] == 1

    hist.check_tree.selection_set(CAND_ID)
    hist.check_tree.drain_events()
    hist.teacher.set("赵老师")
    hist.review_reason.set("评二")
    hist.review("revoked")
    assert hist.selected_record["id"] == rec2["id"] and hist.selected_record["revision"] == 2
    assert h.panel.record["id"] == rec1["id"] and h.panel.record["revision"] == 2
    assert h.controls.current["id"] == rec1["id"] and "记录一" in h.block.result_text

    for entry, keep, drop in (
        ("result", rec1["id"], rec2["id"]),
        ("toolbar", rec1["id"], rec2["id"]),
        ("history", rec2["id"], rec1["id"]),
    ):
        html = h.export_html(entry, filename=f"t6_{entry}.html")
        assert keep in html and "Rev 2" in html and drop not in html

    h.store.reset_counts()
    detail_before = hist.detail.get("1.0", "end")
    hist.refresh()
    assert hist.history_tree.drain_events() >= 1
    hist.check_tree.drain_events()
    assert (hist.selected_record["id"], hist.check_tree.selection()) == (rec2["id"], (CAND_ID,))
    assert hist.detail.get("1.0", "end") == detail_before
    assert h.store.get_calls == []
    assert h.controls.current["id"] == rec1["id"]

    h.store.reset_counts()
    h.run_and_drain(
        lambda: h.controls.reanalyze(rec2["id"]),
        lambda *_a, **_k: neutral_result("记录二再分析"),
    )
    assert hist.selected_record["id"] == rec2["id"] and hist.selected_record["revision"] == 3
    assert hist.check_tree.selection() == (CAND_ID,)
    assert h.store.list_calls == [] and len(h.store.get_calls) == 3
    assert h.panel.record["id"] == rec1["id"] and h.panel.record["revision"] == 2

    h.run_and_drain(
        lambda: h.controls.reanalyze(rec1["id"]),
        lambda *_a, **_k: neutral_result("记录一再分析"),
    )
    assert h.panel.record["id"] == rec1["id"] and h.panel.record["revision"] == 3
    assert h.controls.current["revision"] == 3 and session.current_record["revision"] == 3
    assert "记录一再分析" in h.block.result_text
    assert hist.selected_record["id"] == rec2["id"] and hist.selected_record["revision"] == 3

    export_calls: list[Any] = []
    with monkeypatch.context() as mp:
        mp.setattr(h.controls, "export", lambda rec=None: export_calls.append(rec))
        mp.setattr(h.store, "list", lambda _sid: [])
        hist.refresh()
        hist.history_tree.drain_events()
        assert hist.selected_record is None and h.controls.current["id"] == rec1["id"]
        hist.export_selected()
        assert export_calls == []

    exam_marker = {"id": rec1["id"], "exam": True}
    h.panel.set_exam_marker(exam_marker)
    h.controller.review(rec1["id"], CAND_ID, "confirmed", "王老师", "不影响考试")
    assert h.panel.mode == "exam" and h.panel.record == exam_marker


def test_history_refresh_async_select_preserves_focus_updates_revision_and_switches(
    harness: PracticeHarness, monkeypatch: pytest.MonkeyPatch
):
    """异步 ``<<TreeviewSelect>>`` 下刷新保留检查项焦点/详情/零读盘，更新修订与跨记录切换仍正确。"""
    h = harness
    h.set_identity("001", "学员甲")
    rec1 = h.add_stored_record("001", "学员甲", "历史一摘要", tag="hs_r1")
    rec2 = h.add_stored_record("001", "学员甲", "历史二摘要", tag="hs_r2")
    hist = h.open_and_select_history(rec1["id"])
    hist.check_tree.selection_set(CAND_ID)
    hist.check_tree.drain_events()
    detail_before = hist.detail.get("1.0", "end")
    assert "中性检查项甲" in detail_before and "历史一摘要" not in detail_before

    h.store.reset_counts()
    hist.refresh()
    assert hist.history_tree.drain_events() >= 1
    hist.check_tree.drain_events()
    assert hist.check_tree.selection() == (CAND_ID,)
    assert hist.detail.get("1.0", "end") == detail_before
    assert h.store.get_calls == []

    h.store.review(rec1["id"], CAND_ID, "confirmed", "周老师", "磁盘新修订")
    h.store.reset_counts()
    hist.refresh()
    assert hist.history_tree.drain_events() >= 1
    hist.check_tree.drain_events()
    assert hist.selected_record["id"] == rec1["id"] and hist.selected_record["revision"] == 2
    assert hist.check_tree.selection() == (CAND_ID,)
    assert "已确认" in hist.detail.get("1.0", "end")
    assert h.store.get_calls == []

    h.store.reset_counts()
    hist.history_tree.selection_set(rec2["id"])
    assert hist.history_tree.drain_events() == 1
    assert h.store.get_calls == [rec2["id"]]
    assert hist.selected_record["id"] == rec2["id"]
    assert hist.check_tree.selection() == ()
    assert "历史二摘要" in hist.detail.get("1.0", "end")

    h.store.reset_counts()
    with monkeypatch.context() as mp:
        mp.setattr(h.store, "list", lambda _sid: [rec1])
        hist.refresh()
        assert hist.history_tree.drain_events() >= 1
        assert hist.selected_record is None
        assert hist.check_tree.selection() == ()
        assert hist.detail.get("1.0", "end") == ""
        assert h.store.get_calls == []
