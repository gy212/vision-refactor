# -*- coding: utf-8 -*-
"""学生练习结果归属确认与代次/学号/状态栏拦截的无头闭环回归测试。"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from apps.tk.controllers.practice_analysis import (
    ANALYZING_TEXT,
    CANCELLED_TEXT,
    NO_RESULT_TEXT,
    SKIPPED_SAVED_TEXT,
    SKIPPED_STALE_TEXT,
)
from tests.practice_ownership_harness import PracticeHarness, build_harness, neutral_result


def _assert_terminal_status(status: str, expected: str, *forbidden: str) -> None:
    assert status == expected
    assert status != ANALYZING_TEXT
    assert not status.startswith("正在取消")
    for text in forbidden:
        assert text not in status


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """为归属与状态栏测试提供隔离的无头练习闭环测试台。"""
    with build_harness(tmp_path, monkeypatch) as h:
        yield h


def test_t1_identity_unchanged_publishes_and_exports_rev1(harness: PracticeHarness):
    """T1：身份不变（含空白归一化）在会话确认后统一发布，并经三入口导出 Rev 1 HTML。"""
    h = harness
    h.seed_ready_recording("001", "学员甲", segment_id="t1")
    h.controls.student_id.set_silent(" 001 ")
    h.analyzer_fn = lambda *_a, **_k: neutral_result("主链路摘要")

    h.controller.judge()
    h.wait_posts(1)
    assert h.controls.current is None and h.panel.record is None
    assert "主链路摘要" not in h.block.result_text and h.controls.busy is True

    h.drain_posts()
    session = h.controller.practice
    assert session is not None
    disk = h.store.list("001")
    assert len(disk) == 1
    rec_id = disk[0]["id"]
    assert (disk[0]["schemaVersion"], disk[0]["studentId"], disk[0]["revision"]) == (
        1,
        "001",
        1,
    )
    assert session.current_record and session.current_record["id"] == rec_id
    assert session.phase == "showing_result" and "001" in h.block.result_text
    assert "主链路摘要" in h.block.result_text and h.controls.current["id"] == rec_id
    assert h.block.status_var.get() == "问题说明已保存"
    assert h.controls.export_button.cget("state") == "normal"
    assert (h.panel.record["id"], h.panel.record["revision"]) == (rec_id, 1)
    h.assert_idle()

    h.open_and_select_history(rec_id)
    h.assert_exports_contain("t1", rec_id, "Rev 1", "001")


def test_t2_switch_student_after_stop_preserves_ownership_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T2：停录换人保留原片归属、新学号零接收且状态栏与忙态必恢复；切回原人覆盖至 Rev 2。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.seed_ready_recording("001", "学员甲", segment_id="t2")
        h.set_identity("002", "学员乙")
        h.judge_and_drain(lambda *_a, **_k: neutral_result("甲的原片摘要"))
        session = h.controller.practice
        assert session is not None
        rec_a = h.store.list("001")[0]
        assert (rec_a["schemaVersion"], rec_a["studentId"], rec_a["revision"]) == (1, "001", 1)
        assert session.identity and session.identity["studentId"] == "001"
        assert session.record_id == rec_a["id"] and h.store.list("002") == []
        assert h.controls.current is None and h.panel.record is None
        assert session.current_record is None and "甲的原片摘要" not in h.block.result_text
        _assert_terminal_status(h.block.status_var.get(), SKIPPED_SAVED_TEXT, "甲的原片摘要")
        assert h.controls.export_button.cget("state") == "disabled"
        h.assert_idle()

        def fail_analyzer(*_a: Any, **_k: Any) -> dict[str, Any]:
            raise RuntimeError("分析失败")

        text_before = h.block.result_text
        h.judge_and_drain(fail_analyzer)
        _assert_terminal_status(h.block.status_var.get(), SKIPPED_STALE_TEXT, "分析失败")
        assert h.block.result_text == text_before
        h.assert_idle()

        h.set_identity("001", "学员甲")
        h.judge_and_drain(lambda *_a, **_k: neutral_result("回评摘要"))
        assert (h.controls.current["id"], h.controls.current["revision"]) == (rec_a["id"], 2)
        assert (h.panel.record["id"], h.panel.record["revision"]) == (rec_a["id"], 2)
        assert h.block.status_var.get() == "问题说明已保存"
        assert "回评摘要" in h.block.result_text
        h.open_and_select_history(rec_a["id"])
        h.assert_exports_contain("t2", rec_a["id"], "Rev 2")


def test_t3_mid_analysis_switch_queued_invalidate_and_cancel_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T3(a-c)：进行中换学号、已入队未执行前作废、取消后迟到完成并重试成功。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.seed_ready_recording("001", "学员甲", segment_id="t3a")
        entered, release = threading.Event(), threading.Event()

        def gated(*_a: Any, **_k: Any) -> dict[str, Any]:
            entered.set()
            assert release.wait(timeout=5.0)
            return neutral_result("进行中旧结果")

        h.analyzer_fn = gated
        h.controller.judge()
        assert entered.wait(timeout=5.0)
        h.set_identity("002", "学员乙")
        release.set()
        h.wait_posts(1)
        h.drain_posts()
        assert h.controls.current is None and h.panel.record is None
        assert "进行中旧结果" not in h.block.result_text and not h.controls.busy
        _assert_terminal_status(h.block.status_var.get(), SKIPPED_STALE_TEXT, "进行中旧结果")

        h.set_identity("001", "学员甲")
        for label, cancel_fn, expected_status in (
            ("入队作废结果", h.controls.analysis.invalidate, SKIPPED_STALE_TEXT),
            ("取消后迟到结果", h.controls.cancel, CANCELLED_TEXT),
        ):
            h.analyzer_fn = lambda *_a, _t=label, **_k: neutral_result(_t)
            expected = h.posted_count + 1
            h.controller.judge()
            h.wait_posts(expected)
            cancel_fn()
            h.drain_posts()
            assert h.controls.current is None and label not in h.block.result_text
            _assert_terminal_status(h.block.status_var.get(), expected_status, label)
            assert not h.controls.busy

        h.judge_and_drain(lambda *_a, **_k: neutral_result("重试成功摘要"))
        assert h.controls.current and h.controls.current["studentId"] == "001"
        assert h.block.status_var.get() == "问题说明已保存"
        assert "重试成功摘要" in h.block.result_text and not h.controls.busy


def test_t3_no_trace_race_duplicate_token_and_stale_record_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T3(d,f)：无 trace 学号竞态、同 token 重复投递与旧 token ``record_saved`` 晚到拦截。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.seed_ready_recording("001", "学员甲", segment_id="t3d")
        h.analyzer_fn = lambda *_a, **_k: neutral_result("无通知竞态结果")
        h.controller.judge()
        h.wait_posts(1)
        h.controls.student_id.set_silent("002")
        h.drain_posts()
        session = h.controller.practice
        assert session is not None
        assert h.controls.current is None and h.panel.record is None
        assert session.current_record is None and session.active_token is None
        _assert_terminal_status(h.block.status_var.get(), SKIPPED_SAVED_TEXT, "无通知竞态结果")
        assert not h.controls.busy

        h.controls.student_id.set_silent("001")
        h.judge_and_drain(lambda *_a, **_k: neutral_result("正常发布结果"))
        first_token, first_rec_id = session.token, h.panel.record["id"]
        expected_rev, before_count = h.panel.record["revision"], len(h.panel.history)
        assert expected_rev == 2
        h.controller.analysis_saved(
            token=first_token, student_id="001", record={**h.panel.record, "revision": 99}
        )
        assert len(h.panel.history) == before_count and h.panel.record["revision"] == expected_rev

        h.controller.dispatch("record_saved", record_id="f" * 32, token=first_token - 1)
        assert session.record_id == first_rec_id
        h.controller.judge()
        assert session.active_token == first_token + 1
        h.controller.dispatch("record_saved", record_id="e" * 32, token=first_token)
        assert session.record_id == first_rec_id
        h.wait_posts(3)
        h.drain_posts()


def test_t3_sibling_entries_on_saved_error_and_closed_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T3(e,g)：导入/重分析/直接 ``start`` 换学号（含无 trace）隔离，回调抛错与关窗后忙态必恢复。"""
    with build_harness(tmp_path, monkeypatch) as h:
        h.set_identity("001", "学员甲")
        front, side = h.make_videos("t3e")
        existing = h.add_stored_record("001", "学员甲", "历史原摘要", tag="t3e_hist")

        def _trigger_import() -> None:
            h.controls.import_video()
            dlg = h.controls.import_dialog
            assert dlg is not None
            dlg.front_var.set(str(front))
            dlg.side_var.set(str(side))
            assert dlg.confirm() is True

        for label, trigger in (
            ("导入旧结果", _trigger_import),
            ("重分析旧结果", lambda: h.controls.reanalyze(existing["id"])),
            (
                "直接任务旧结果",
                lambda: h.controls.analysis.start(
                    lambda: {**existing, "result": neutral_result("直接任务旧结果")},
                    expected_student_id="001",
                ),
            ),
        ):
            h.set_identity("001", "学员甲")
            expected = h.posted_count + 1
            h.analyzer_fn = lambda *_a, _t=label, **_k: neutral_result(_t)
            trigger()
            h.wait_posts(expected)
            h.set_identity("002", "学员乙")
            h.drain_posts()
            assert h.controls.current is None and label not in h.block.result_text
            _assert_terminal_status(h.block.status_var.get(), SKIPPED_STALE_TEXT, label)
            assert not h.controls.busy

        h.set_identity("001", "学员甲")
        assert (
            h.controls.analysis.start(
                lambda: {**existing, "result": neutral_result("静默切换旧结果")},
                expected_student_id="001",
            )
            is True
        )
        h.wait_posts(4)
        h.controls.student_id.set_silent("002")
        h.drain_posts()
        assert h.controls.current is None and "静默切换旧结果" not in h.block.result_text
        _assert_terminal_status(h.block.status_var.get(), SKIPPED_SAVED_TEXT, "静默切换旧结果")
        h.assert_idle()

        h.set_identity("001", "学员甲")
        assert h.controls.analysis.start(lambda: None) is True
        h.wait_posts(5)
        h.drain_posts()
        _assert_terminal_status(h.block.status_var.get(), NO_RESULT_TEXT)
        h.assert_idle()

        def boom(_rec: dict[str, Any]) -> None:
            raise RuntimeError("on_saved 失败")

        assert h.controls.analysis.start(lambda: existing, on_saved=boom) is True
        h.wait_posts(6)
        with pytest.raises(RuntimeError, match="on_saved 失败"):
            h.drain_posts()
        h.assert_idle()
        assert h.controls.analysis.start(lambda: existing) is True
        h.wait_posts(7)
        h.controls.close()
        h.drain_posts()
        assert not h.controls.analysis.busy
