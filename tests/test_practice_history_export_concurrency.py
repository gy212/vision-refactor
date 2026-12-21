"""HistoryStore 锁外导出、引用计数延迟清理、同目标防并发与取消契约测试。"""

from __future__ import annotations

import builtins
from collections import Counter
from datetime import datetime, timedelta, timezone
import io
import json
import logging
import os
from pathlib import Path
import shutil
import threading
from typing import Any

import pytest

from core.foundation import CancelToken, Cancelled
from core.reporting import practice_report_renderers
from core.services import HistoryStore, validate_identity
import core.services.practice_history as history_mod

_BASE = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
_IDENTITY = validate_identity("001", "张同学", "stance", "left")
_WAIT_TIMEOUT_S = 5.0


def _make_video(directory: Path, name: str, data: bytes = b"video-bytes") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(data)
    return path


def _stub_result(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
    return {
        "schemaVersion": 1,
        "action": "stance",
        "stance": "left",
        "summary": "初始摘要",
        "checks": [
            {
                "id": "cand-1",
                "title": "前膝角度",
                "status": "candidate",
                "review": "pending",
                "detail": "疑似偏大",
            }
        ],
        "reviewHistory": [],
    }


def _simple_html(record: dict[str, Any], root: Path) -> str:
    video_name = record["videos"].get("front")
    video_bytes = b""
    if video_name is not None:
        video_bytes = (root / record["id"] / video_name).read_bytes()
    notes = ",".join(item["reason"] for item in record["result"]["reviewHistory"])
    return f"<html><body>Rev {record['revision']}|{notes}|{video_bytes.decode()}</body></html>"


def _spawn(target) -> tuple[threading.Thread, list[Any], list[BaseException]]:
    values: list[Any] = []
    errors: list[BaseException] = []

    def runner() -> None:
        try:
            values.append(target())
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=runner, name="test-history-export", daemon=True)
    thread.start()
    return thread, values, errors


def _join(thread: threading.Thread) -> None:
    thread.join(timeout=_WAIT_TIMEOUT_S)
    assert not thread.is_alive()


def test_slow_render_does_not_block_concurrent_ops_and_keeps_snapshot(tmp_path: Path):
    base_html = practice_report_renderers()[".html"]
    entered, release = threading.Event(), threading.Event()
    gate_armed = [True]

    def gated_html(record: dict[str, Any], root: Path) -> str:
        if gate_armed[0]:
            entered.set()
            assert release.wait(timeout=_WAIT_TIMEOUT_S)
        return base_html(record, root)

    store = HistoryStore(
        tmp_path / "history",
        clock=lambda: _BASE,
        renderers={".html": gated_html},
    )
    src1 = _make_video(tmp_path / "src", "front1.mp4", b"clip-1")
    src2 = _make_video(tmp_path / "src", "front2.mp4", b"clip-2")
    saved = store.add(_IDENTITY, src1, None, analyzer=_stub_result)
    out = tmp_path / "rev1.html"

    worker, values, errors = _spawn(lambda: store.export(saved["id"], out))
    try:
        assert entered.wait(timeout=_WAIT_TIMEOUT_S)
        assert [row["id"] for row in store.list("001")] == [saved["id"]]
        assert store.get(saved["id"])["revision"] == 1
        reviewed = store.review(saved["id"], "cand-1", "confirmed", "李老师", "并发复核")
        assert reviewed["revision"] == 2
        added = store.add(_IDENTITY, src2, None, analyzer=_stub_result)
        assert added["id"] != saved["id"]
        store.cleanup()
    finally:
        release.set()
        _join(worker)

    assert errors == [] and values == [out.resolve()]
    html = out.read_text(encoding="utf-8")
    assert "Rev 1" in html and "教师已确认" not in html and "并发复核" not in html
    latest = store.get(saved["id"])
    assert latest["revision"] == 2
    assert latest["result"]["reviewHistory"][-1]["reason"] == "并发复核"


def test_slow_atomic_write_does_not_block_concurrent_review_and_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    entered, release = threading.Event(), threading.Event()
    orig_write = history_mod.atomic_write_text

    def gated_write(path: Path, text: str, *args: Any, **kwargs: Any) -> None:
        entered.set()
        assert release.wait(timeout=_WAIT_TIMEOUT_S)
        orig_write(path, text, *args, **kwargs)

    monkeypatch.setattr(history_mod, "atomic_write_text", gated_write)
    store = HistoryStore(
        tmp_path / "history", clock=lambda: _BASE, renderers={".html": _simple_html}
    )
    src = _make_video(tmp_path / "src", "front.mp4", b"origin")
    saved = store.add(_IDENTITY, src, None, analyzer=_stub_result)
    out = tmp_path / "slow_write.html"

    worker, values, errors = _spawn(lambda: store.export(saved["id"], out))
    try:
        assert entered.wait(timeout=_WAIT_TIMEOUT_S)
        assert len(store.list("001")) == 1
        reviewed = store.review(saved["id"], "cand-1", "confirmed", "王老师", "写盘期间复核")
        assert reviewed["revision"] == 2
    finally:
        release.set()
        _join(worker)

    assert errors == [] and values == [out.resolve()]
    assert "Rev 1||origin" in out.read_text(encoding="utf-8")


def test_export_expected_revision_match_mismatch_and_bool_rejected(tmp_path: Path):
    store = HistoryStore(
        tmp_path / "history", clock=lambda: _BASE, renderers={".html": _simple_html}
    )
    src = _make_video(tmp_path / "src", "front.mp4", b"rev-data")
    saved = store.add(_IDENTITY, src, None, analyzer=_stub_result)

    out_ok = tmp_path / "ok_rev1.html"
    assert store.export(saved["id"], out_ok, expected_revision=1) == out_ok.resolve()
    assert "Rev 1|" in out_ok.read_text(encoding="utf-8")

    out_bool = tmp_path / "bool.html"
    with pytest.raises(ValueError, match="历史记录已更新"):
        store.export(saved["id"], out_bool, expected_revision=True)
    assert not out_bool.exists()

    store.review(saved["id"], "cand-1", "confirmed", "李老师", "升修订")
    out_stale = tmp_path / "stale.html"
    with pytest.raises(ValueError, match="历史记录已更新"):
        store.export(saved["id"], out_stale, expected_revision=1)
    assert not out_stale.exists()

    bool_rid = "b" * 32
    bool_dir = store.root / bool_rid
    bool_dir.mkdir(parents=True)
    (bool_dir / "record.json").write_text(
        json.dumps(
            {**saved, "id": bool_rid, "revision": True},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_manifest_bool = tmp_path / "manifest_bool.html"
    with pytest.raises(ValueError, match="历史记录已更新"):
        store.export(bool_rid, out_manifest_bool, expected_revision=1)
    assert not out_manifest_bool.exists()

    out_compat = tmp_path / "compat.html"
    assert store.export(saved["id"], out_compat) == out_compat.resolve()
    assert "Rev 2|升修订|" in out_compat.read_text(encoding="utf-8")


def test_dual_concurrent_exports_refcount_pins_expired_record(tmp_path: Path):
    now = [_BASE]
    entered_a, release_a = threading.Event(), threading.Event()
    entered_b, release_b = threading.Event(), threading.Event()
    gate_lock = threading.Lock()
    entered_count = [0]

    def dual_gated_html(record: dict[str, Any], root: Path) -> str:
        with gate_lock:
            entered_count[0] += 1
            slot = entered_count[0]
        if slot == 1:
            entered_a.set()
            assert release_a.wait(timeout=_WAIT_TIMEOUT_S)
        else:
            entered_b.set()
            assert release_b.wait(timeout=_WAIT_TIMEOUT_S)
        return _simple_html(record, root)

    store = HistoryStore(
        tmp_path / "history",
        clock=lambda: now[0],
        renderers={".html": dual_gated_html},
    )
    src = _make_video(tmp_path / "src", "front.mp4", b"pinned-video")
    saved = store.add(_IDENTITY, src, None, analyzer=_stub_result)
    entry_dir = store.root / saved["id"]
    out_a, out_b = tmp_path / "a.html", tmp_path / "b.html"

    worker_a, values_a, errors_a = _spawn(lambda: store.export(saved["id"], out_a))
    worker_b, values_b, errors_b = _spawn(lambda: store.export(saved["id"], out_b))
    try:
        assert entered_a.wait(timeout=_WAIT_TIMEOUT_S)
        assert entered_b.wait(timeout=_WAIT_TIMEOUT_S)

        now[0] = _BASE + timedelta(days=15)
        store.cleanup()
        assert store.list("001") == []
        with pytest.raises(ValueError, match="记录已超过两周保留期"):
            store.get(saved["id"])
        assert (entry_dir / "front.mp4").is_file()

        release_a.set()
        _join(worker_a)
        assert errors_a == [] and values_a == [out_a.resolve()]
        assert (entry_dir / "front.mp4").is_file()

        release_b.set()
        _join(worker_b)
    finally:
        release_a.set()
        release_b.set()
        _join(worker_a)
        _join(worker_b)

    assert errors_b == [] and values_b == [out_b.resolve()]
    assert "pinned-video" in out_a.read_text(encoding="utf-8")
    assert "pinned-video" in out_b.read_text(encoding="utf-8")
    assert not entry_dir.exists()
    assert src.read_bytes() == b"pinned-video"


def test_deferred_prune_survives_clock_rollback_and_retries_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    now = [_BASE]
    entered, release = threading.Event(), threading.Event()
    gate_armed = [True]

    def maybe_gated_html(record: dict[str, Any], root: Path) -> str:
        if gate_armed[0]:
            entered.set()
            assert release.wait(timeout=_WAIT_TIMEOUT_S)
        return _simple_html(record, root)

    store = HistoryStore(
        tmp_path / "history",
        clock=lambda: now[0],
        renderers={".html": maybe_gated_html},
    )
    src_old = _make_video(tmp_path / "src", "old.mp4", b"old-clip")
    src_new = _make_video(tmp_path / "src", "new.mp4", b"new-clip")
    old_rec = store.add(_IDENTITY, src_old, None, analyzer=_stub_result)
    now[0] = _BASE + timedelta(days=2)
    new_rec = store.add(_IDENTITY, src_new, None, analyzer=_stub_result)
    now[0] = _BASE
    old_dir = store.root / old_rec["id"]
    target = tmp_path / "shared.html"

    orig_rmtree = shutil.rmtree
    fail_delete = [True]

    def flaky_rmtree(path: Any, *args: Any, **kwargs: Any) -> Any:
        if fail_delete[0] and Path(path) == old_dir:
            raise PermissionError("busy dir")
        return orig_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", flaky_rmtree)
    worker, values, errors = _spawn(lambda: store.export(old_rec["id"], target))
    try:
        assert entered.wait(timeout=_WAIT_TIMEOUT_S)
        now[0] = _BASE + timedelta(days=15)
        store.cleanup()
        now[0] = _BASE
        assert [row["id"] for row in store.list("001")] == [new_rec["id"]]
        with pytest.raises(ValueError, match="记录已超过两周保留期"):
            store.get(old_rec["id"])
        assert old_dir.is_dir()
        with caplog.at_level(logging.WARNING):
            release.set()
            _join(worker)
    finally:
        release.set()
        _join(worker)

    assert errors == [] and values == [target.resolve()]
    assert "old-clip" in target.read_text(encoding="utf-8")
    assert any("busy dir" in rec.message for rec in caplog.records)
    assert old_dir.is_dir()

    # 释放后目标路径可立即重用，且时钟回拨状态下仍保持过期不可复活并支持后续重试删除。
    gate_armed[0] = False
    assert store.export(new_rec["id"], target) == target.resolve()
    assert "new-clip" in target.read_text(encoding="utf-8")
    with pytest.raises(PermissionError, match="busy dir"):
        store.cleanup()
    with pytest.raises(PermissionError, match="busy dir"):
        store.get(old_rec["id"])
    assert old_dir.is_dir()

    fail_delete[0] = False
    store.cleanup()
    assert not old_dir.exists()
    assert [row["id"] for row in store.list("001")] == [new_rec["id"]]
    assert src_old.read_bytes() == b"old-clip"


def test_same_target_concurrent_export_rejected_and_alias_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    entered, release = threading.Event(), threading.Event()
    gate_armed = [True]

    def gated_once(record: dict[str, Any], root: Path) -> str:
        if gate_armed[0]:
            gate_armed[0] = False
            entered.set()
            assert release.wait(timeout=_WAIT_TIMEOUT_S)
        return _simple_html(record, root)

    store = HistoryStore(tmp_path / "history", clock=lambda: _BASE, renderers={".html": gated_once})
    src = _make_video(tmp_path / "src", "front.mp4", b"same-dst")
    saved = store.add(_IDENTITY, src, None, analyzer=_stub_result)
    out = tmp_path / "out.html"
    alias_rel = tmp_path / "sub" / ".." / "out.html"
    alias_case = tmp_path / "OUT.HTML"
    out2 = tmp_path / "out2.html"

    monkeypatch.setattr(os.path, "normcase", lambda p: p.lower())
    worker, values, errors = _spawn(lambda: store.export(saved["id"], out, expected_revision=1))
    try:
        assert entered.wait(timeout=_WAIT_TIMEOUT_S)
        store.review(saved["id"], "cand-1", "confirmed", "王老师", "并发复核二")

        with pytest.raises(ValueError, match="正在导出中"):
            store.export(saved["id"], out, expected_revision=2)
        with pytest.raises(ValueError, match="正在导出中"):
            store.export(saved["id"], alias_rel, expected_revision=2)
        with pytest.raises(ValueError, match="正在导出中"):
            store.export(saved["id"], alias_case, expected_revision=2)

        assert store.export(saved["id"], out2, expected_revision=2) == out2.resolve()
        assert "Rev 2|并发复核二|" in out2.read_text(encoding="utf-8")
    finally:
        release.set()
        _join(worker)

    assert errors == [] and values == [out.resolve()]
    assert "Rev 1||" in out.read_text(encoding="utf-8")
    assert store.export(saved["id"], out, expected_revision=2) == out.resolve()
    assert "Rev 2|并发复核二|" in out.read_text(encoding="utf-8")


def test_export_cancel_token_before_render_and_before_write(tmp_path: Path):
    now = [_BASE]
    entered, release = threading.Event(), threading.Event()
    calls: list[str] = []

    def gated_html(record: dict[str, Any], root: Path) -> str:
        calls.append(record["id"])
        if len(calls) == 1:
            entered.set()
            assert release.wait(timeout=_WAIT_TIMEOUT_S)
        return _simple_html(record, root)

    store = HistoryStore(
        tmp_path / "history",
        clock=lambda: now[0],
        renderers={".html": gated_html},
    )
    src = _make_video(tmp_path / "src", "front.mp4", b"cancel-clip")
    saved = store.add(_IDENTITY, src, None, analyzer=_stub_result)
    out = tmp_path / "cancelled.html"

    pre_token = CancelToken()
    pre_token.cancel("app_close")
    with pytest.raises(Cancelled) as pre_exc:
        store.export(saved["id"], out, cancel_token=pre_token)
    assert pre_exc.value.reason == "app_close"
    assert calls == [] and not out.exists()

    mid_token = CancelToken()
    worker, _values, errors = _spawn(lambda: store.export(saved["id"], out, cancel_token=mid_token))
    try:
        assert entered.wait(timeout=_WAIT_TIMEOUT_S)
        mid_token.cancel("app_close")
    finally:
        release.set()
        _join(worker)

    assert len(errors) == 1 and isinstance(errors[0], Cancelled)
    assert errors[0].reason == "app_close"
    assert not out.exists()
    assert list(tmp_path.glob("*.tmp")) == []

    # 取消释放后可立即重试同一路径，且过期 pin 在取消后同样立即回收。
    assert store.export(saved["id"], out) == out.resolve()
    assert out.is_file()

    exp_out = tmp_path / "expired_cancel.html"
    exp_token = CancelToken()
    entry_dir = store.root / saved["id"]
    calls.clear()
    entered.clear()
    release.clear()
    worker2, _values2, errors2 = _spawn(
        lambda: store.export(saved["id"], exp_out, cancel_token=exp_token)
    )
    try:
        assert entered.wait(timeout=_WAIT_TIMEOUT_S)
        now[0] = _BASE + timedelta(days=15)
        store.cleanup()
        assert entry_dir.is_dir()
        exp_token.cancel("app_close")
    finally:
        release.set()
        _join(worker2)

    assert len(errors2) == 1 and isinstance(errors2[0], Cancelled)
    assert not exp_out.exists() and not entry_dir.exists()


def test_reanalyze_pins_expired_record_until_finish(tmp_path: Path):
    now = [_BASE]
    entered, release = threading.Event(), threading.Event()
    observed_bytes: list[bytes] = []

    def gated_analyzer(action: str, stance: str, front: Path | None, side: Path | None, **_k):
        assert front is not None
        entered.set()
        assert release.wait(timeout=_WAIT_TIMEOUT_S)
        observed_bytes.append(front.read_bytes())
        return _stub_result()

    store = HistoryStore(tmp_path / "history", clock=lambda: now[0])
    src = _make_video(tmp_path / "src", "front.mp4", b"reanalyze-clip")
    saved = store.add(_IDENTITY, src, None, analyzer=_stub_result)
    entry_dir = store.root / saved["id"]

    worker, _values, errors = _spawn(lambda: store.reanalyze(saved["id"], analyzer=gated_analyzer))
    try:
        assert entered.wait(timeout=_WAIT_TIMEOUT_S)
        now[0] = _BASE + timedelta(days=15)
        store.cleanup()
        assert store.list("001") == []
        assert (entry_dir / "front.mp4").is_file()
    finally:
        release.set()
        _join(worker)

    assert observed_bytes == [b"reanalyze-clip"]
    assert len(errors) == 1 and isinstance(errors[0], ValueError)
    assert "超过两周保留期" in str(errors[0])
    assert not entry_dir.exists()
    assert src.read_bytes() == b"reanalyze-clip"


def test_source_path_alias_protection_and_single_scan_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store = HistoryStore(
        tmp_path / "history", clock=lambda: _BASE, renderers={".html": _simple_html}
    )
    src_html = _make_video(tmp_path / "src", "origin.html", b"keep-origin")
    rid = "a" * 32
    entry_dir = store.root / rid
    entry_dir.mkdir(parents=True)
    (entry_dir / "record.json").write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "id": rid,
                "studentId": "001",
                "studentName": "张同学",
                "action": "stance",
                "stance": "left",
                "createdAt": _BASE.isoformat(),
                "expiresAt": (_BASE + timedelta(days=14)).isoformat(),
                "revision": 1,
                "sourcePaths": {"front": str(src_html.resolve())},
                "videos": {},
                "result": _stub_result(),
                "previousResults": [],
                "status": "ready",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rel_alias = src_html.parent / "nested" / ".." / src_html.name
    with pytest.raises(ValueError, match="不能覆盖原视频"):
        store.export(rid, rel_alias)
    with monkeypatch.context() as ctx:
        ctx.setattr(os.path, "normcase", lambda p: p.lower())
        with pytest.raises(ValueError, match="不能覆盖原视频"):
            store.export(rid, src_html.parent / "ORIGIN.HTML")
    assert src_html.read_bytes() == b"keep-origin"

    manifest_reads: list[str] = []
    root_scans = [0]
    resolved_root = store.root.resolve()
    orig_open, orig_scandir, orig_listdir = io.open, os.scandir, os.listdir

    def counting_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any):
        if isinstance(file, (str, os.PathLike)) and isinstance(mode, str) and "r" in mode:
            path_obj = Path(os.path.abspath(os.fspath(file)))
            if path_obj.name == "record.json" and path_obj.parent.parent == resolved_root:
                manifest_reads.append(path_obj.parent.name)
        return orig_open(file, mode, *args, **kwargs)

    def counting_scandir(path: Any = "."):
        if isinstance(path, (str, os.PathLike)) and Path(path).resolve() == resolved_root:
            root_scans[0] += 1
        return orig_scandir(path)

    def counting_listdir(path: Any = "."):
        if isinstance(path, (str, os.PathLike)) and Path(path).resolve() == resolved_root:
            root_scans[0] += 1
        return orig_listdir(path)

    with monkeypatch.context() as ctx:
        ctx.setattr(io, "open", counting_open)
        ctx.setattr(builtins, "open", counting_open)
        ctx.setattr(os, "scandir", counting_scandir)
        ctx.setattr(os, "listdir", counting_listdir)
        rows = store.list("001")

    assert [row["id"] for row in rows] == [rid]
    assert root_scans[0] == 1
    assert Counter(manifest_reads) == {rid: 1}


def test_deferred_prune_retries_empty_dir_after_rmdir_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    now = [_BASE]
    orig_rmdir = os.rmdir
    fail_targets: set[Path] = set()
    monkeypatch.setattr(
        os,
        "rmdir",
        lambda path, *a, **k: (
            (_ for _ in ()).throw(PermissionError("dir handle busy"))
            if Path(path) in fail_targets
            else orig_rmdir(path, *a, **k)
        ),
    )

    def leave_empty_dir(name: str, recover_via: str) -> None:
        entered, release = threading.Event(), threading.Event()
        armed = [True]

        def gated(record: dict[str, Any], root: Path) -> str:
            if armed[0]:
                armed[0] = False
                entered.set()
                assert release.wait(timeout=_WAIT_TIMEOUT_S)
            return _simple_html(record, root)

        store = HistoryStore(
            tmp_path / f"h_{name}", clock=lambda: now[0], renderers={".html": gated}
        )
        src = _make_video(tmp_path / f"src_{name}", "front.mp4", b"win-rmdir")
        now[0] = _BASE
        saved = store.add(_IDENTITY, src, None, analyzer=_stub_result)
        rec_dir = store.root / saved["id"]
        out = tmp_path / f"{name}.html"
        worker, values, errors = _spawn(lambda: store.export(saved["id"], out))
        try:
            assert entered.wait(timeout=_WAIT_TIMEOUT_S)
            now[0] = _BASE + timedelta(days=15)
            store.cleanup()
            fail_targets.add(rec_dir)
            with caplog.at_level(logging.WARNING):
                release.set()
                _join(worker)
        finally:
            release.set()
            _join(worker)

        assert errors == [] and values == [out.resolve()]
        assert rec_dir.is_dir() and not (rec_dir / "record.json").exists()
        assert any("dir handle busy" in rec.message for rec in caplog.records)

        with pytest.raises(PermissionError, match="dir handle busy"):
            store.cleanup()
        assert rec_dir.is_dir()

        fail_targets.discard(rec_dir)
        if recover_via == "cleanup":
            store.cleanup()
        else:
            assert store.list("001") == []
        assert not rec_dir.exists()
        assert src.read_bytes() == b"win-rmdir"

    leave_empty_dir("cleanup", "cleanup")
    leave_empty_dir("list", "list")
