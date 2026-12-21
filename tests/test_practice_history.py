"""练习历史 HistoryStore 单次扫描、边界防护与公开契约回归测试。"""

from __future__ import annotations

import builtins
from collections import Counter
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import shutil
import threading
from uuid import uuid4

import numpy as np
import pytest

from core.evaluation import evaluate_series
from core.reporting import practice_report_renderers
from core.services import HistoryStore, validate_identity

_BASE = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
_IDENTITY = validate_identity("001", "张同学", "stance", "left")
_POSE_POINTS = (
    (0, 0.5, 0.15), (9, 0.47, 0.2), (10, 0.53, 0.2), (11, 0.4, 0.3), (12, 0.6, 0.3),
    (13, 0.4, 0.45), (14, 0.6, 0.45), (15, 0.4, 0.6), (16, 0.75, 0.45), (23, 0.43, 0.6),
    (24, 0.57, 0.6), (25, 0.4, 0.78), (26, 0.6, 0.78), (27, 0.35, 0.96), (28, 0.65, 0.96),
    (29, 0.38, 0.98), (30, 0.68, 0.98), (31, 0.3, 0.96), (32, 0.6, 0.96),
)  # fmt: skip


def _try_symlink(link: Path, target: Path) -> bool:
    try:
        link.symlink_to(target)
    except OSError:
        return False
    return True


def _pose_series(n: int = 16) -> dict:
    lm = np.zeros((n, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 1.0
    for idx, x, y in _POSE_POINTS:
        lm[:, idx, :2] = (x, y)
    return {
        "landmarks": lm,
        "valid_mask": np.ones((n, 33), bool),
        "frames": list(range(n)),
        "times": [i / 12 for i in range(n)],
    }


def _real_stance_result(action: str, stance: str, front, side, **kwargs) -> dict:
    return evaluate_series(action, stance, {"front": _pose_series(), "side": _pose_series()})


def _make_source(directory: Path, name: str, content: bytes = b"video-bytes") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(content)
    return path


def _make_record(record_id: str, **overrides) -> dict:
    payload: dict = {
        "schemaVersion": 1,
        "id": record_id,
        "studentId": "001",
        "studentName": "张同学",
        "action": "front_straight",
        "stance": "left",
        "createdAt": _BASE.isoformat(),
        "expiresAt": (_BASE + timedelta(days=14)).isoformat(),
        "revision": 1,
        "sourcePaths": {},
        "videos": {},
        "result": {"checks": [], "reviewHistory": []},
        "previousResults": [],
        "status": "ready",
    }
    payload.update(overrides)
    return payload


def _write_record(
    root: Path,
    payload: object,
    *,
    record_id: str | None = None,
    video_name: str | None = None,
    raw_bytes: bytes | None = None,
) -> str:
    rid = record_id or uuid4().hex
    entry_dir = root / rid
    entry_dir.mkdir(parents=True, exist_ok=True)
    manifest = entry_dir / "record.json"
    if raw_bytes is not None:
        manifest.write_bytes(raw_bytes)
    else:
        manifest.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    if video_name is not None:
        (entry_dir / video_name).write_bytes(b"managed-copy")
    return rid


class _IoTracker:
    def __init__(self) -> None:
        self.manifest_reads: list[str] = []
        self.extra_reads: list[str] = []
        self.root_scans = 0

    def reset(self) -> None:
        self.manifest_reads.clear()
        self.extra_reads.clear()
        self.root_scans = 0

    @property
    def total_manifest_reads(self) -> int:
        return len(self.manifest_reads)

    def counts_by_id(self) -> dict[str, int]:
        return dict(Counter(self.manifest_reads))


def _instrument_io(
    monkeypatch: pytest.MonkeyPatch, root: Path, extra_paths: tuple[Path, ...] = ()
) -> _IoTracker:
    resolved_root = root.resolve()
    tracked_extra = {str(p.resolve()) for p in extra_paths} | {
        os.path.abspath(os.fspath(p)) for p in extra_paths
    }
    tracker = _IoTracker()
    orig_open, orig_scandir, orig_listdir = io.open, os.scandir, os.listdir

    def record_root_scan(path) -> None:
        if isinstance(path, (str, os.PathLike)):
            try:
                if Path(path).resolve() == resolved_root:
                    tracker.root_scans += 1
            except OSError:
                pass

    def counting_open(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and isinstance(mode, str) and "r" in mode:
            abs_path = os.path.abspath(os.fspath(file))
            path_obj = Path(abs_path)
            if path_obj.name == "record.json" and path_obj.parent.parent == resolved_root:
                tracker.manifest_reads.append(path_obj.parent.name)
            if abs_path in tracked_extra:
                tracker.extra_reads.append(abs_path)
            elif tracked_extra and path_obj.name == "record.json":
                try:
                    resolved = str(path_obj.resolve())
                except OSError:
                    resolved = ""
                if resolved in tracked_extra:
                    tracker.extra_reads.append(resolved)
        return orig_open(file, mode, *args, **kwargs)

    def counting_scandir(path="."):
        record_root_scan(path)
        return orig_scandir(path)

    def counting_listdir(path="."):
        record_root_scan(path)
        return orig_listdir(path)

    monkeypatch.setattr(io, "open", counting_open)
    monkeypatch.setattr(builtins, "open", counting_open)
    monkeypatch.setattr(os, "scandir", counting_scandir)
    monkeypatch.setattr(os, "listdir", counting_listdir)
    return tracker


def test_list_empty_and_five_records_read_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = HistoryStore(tmp_path / "history", clock=lambda: _BASE)
    tracker = _instrument_io(monkeypatch, store.root)

    assert store.list("001") == []
    assert tracker.total_manifest_reads == 0
    assert tracker.root_scans == 1

    expected_result = {"checks": [{"id": "k1", "status": "not_observed"}], "note": "kept"}
    expected_diag = {"timing": "single-pass"}
    ids: list[str] = []
    target_id = ""
    for index, student_id in enumerate(("001", "002", "003", "004", "005")):
        created = _BASE - timedelta(minutes=index)
        rid = uuid4().hex
        extra = (
            {"result": expected_result, "diagnostics": expected_diag} if student_id == "001" else {}
        )
        _write_record(
            store.root,
            _make_record(
                rid,
                studentId=student_id,
                createdAt=created.isoformat(),
                expiresAt=(created + timedelta(days=14)).isoformat(),
                **extra,
            ),
            record_id=rid,
        )
        ids.append(rid)
        if student_id == "001":
            target_id = rid

    expected_counts = {rid: 1 for rid in ids}
    tracker.reset()
    rows = store.list("001")
    assert [row["id"] for row in rows] == [target_id]
    assert rows[0]["schemaVersion"] == 1
    assert rows[0]["result"] == expected_result
    assert rows[0]["diagnostics"] == expected_diag
    assert tracker.total_manifest_reads == 5
    assert tracker.counts_by_id() == expected_counts
    assert tracker.root_scans == 1

    for missing in ("999", ""):
        tracker.reset()
        assert store.list(missing) == []
        assert tracker.total_manifest_reads == 5
        assert tracker.counts_by_id() == expected_counts
        assert tracker.root_scans == 1


def test_list_filters_by_status_and_all_students(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = HistoryStore(tmp_path / "history", clock=lambda: _BASE)
    r1_ready, r1_run, r2_ready, r2_run, r3_ready = (uuid4().hex for _ in range(5))
    specs = (
        (r1_ready, "001", "ready"),
        (r1_run, "001", "analyzing"),
        (r2_ready, "002", "ready"),
        (r2_run, "002", "analyzing"),
        (r3_ready, "003", "ready"),
    )
    for idx, (rid, sid, status) in enumerate(specs):
        created = (_BASE - timedelta(seconds=idx)).isoformat()
        _write_record(
            store.root,
            _make_record(rid, studentId=sid, status=status, createdAt=created),
            record_id=rid,
        )
    expected_counts = {rid: 1 for rid, _, _ in specs}
    tracker = _instrument_io(monkeypatch, store.root)

    cases = (
        (lambda: store.list("001"), {r1_ready}),
        (lambda: store.list("001", status="analyzing"), {r1_run}),
        (lambda: store.list("001", status=None), {r1_ready, r1_run}),
        (lambda: store.list(), {r1_ready, r2_ready, r3_ready}),
        (lambda: store.list(None), {r1_ready, r2_ready, r3_ready}),
        (lambda: store.list(None, status=None), {r1_ready, r1_run, r2_ready, r2_run, r3_ready}),
        (lambda: store.list(""), set()),
    )
    for query, expected_ids in cases:
        tracker.reset()
        assert {row["id"] for row in query()} == expected_ids
        assert tracker.total_manifest_reads == 5
        assert tracker.counts_by_id() == expected_counts
        assert tracker.root_scans == 1


def test_list_prunes_mixed_expired_and_protects_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store = HistoryStore(tmp_path / "history", clock=lambda: _BASE)
    tz8 = timezone(timedelta(hours=8))
    specs = (
        ("past", "ready", _BASE - timedelta(seconds=1)),
        ("exact", "ready", _BASE.astimezone(tz8)),
        ("residue", "analyzing", _BASE - timedelta(hours=1)),
        ("plus_us", "ready", _BASE + timedelta(microseconds=1)),
        ("plus_tz", "ready", (_BASE + timedelta(seconds=1)).astimezone(tz8)),
    )
    sources = {
        name: _make_source(tmp_path / "src", f"{name}.mp4", name.encode()) for name, _, _ in specs
    }
    ids: dict[str, str] = {}
    for name, status, expires_at in specs:
        rid = uuid4().hex
        ids[name] = rid
        _write_record(
            store.root,
            _make_record(
                rid,
                status=status,
                expiresAt=expires_at.isoformat(),
                videos={"front": "front.mp4"},
                sourcePaths={"front": str(sources[name].resolve())},
            ),
            record_id=rid,
            video_name="front.mp4",
        )

    tracker = _instrument_io(monkeypatch, store.root)
    rows = store.list("001")
    assert {row["id"] for row in rows} == {ids["plus_us"], ids["plus_tz"]}
    assert tracker.total_manifest_reads == 5
    assert tracker.counts_by_id() == {rid: 1 for rid in ids.values()}
    assert tracker.root_scans == 1
    assert all(not (store.root / ids[name]).exists() for name in ("past", "exact", "residue"))
    assert all((store.root / ids[name]).is_dir() for name in ("plus_us", "plus_tz"))
    assert all(path.read_bytes() == name.encode() for name, path in sources.items())

    tracker.reset()
    assert {row["id"] for row in store.list("001")} == {ids["plus_us"], ids["plus_tz"]}
    assert tracker.total_manifest_reads == 2
    assert tracker.root_scans == 1


def test_list_sorts_by_utc_created_at_and_breaks_ties_by_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store = HistoryStore(tmp_path / "history", clock=lambda: _BASE)
    tie_low = "0" * 31 + "1"
    tie_high = "f" * 32
    entries = (
        ("a" * 32, "2026-12-01T18:00:00.500000+08:00"),
        ("b" * 32, "2026-12-01T10:00:01Z"),
        ("c" * 32, "2026-12-01T10:00:00.750000+00:00"),
        ("d" * 32, "2026-12-01T10:00:00.250000"),
        ("e" * 32, "2026-12-01T09:59:59+00:00"),
        (tie_low, "2026-12-01T18:00:00.600000+08:00"),
        (tie_high, "2026-12-01T10:00:00.600000Z"),
    )
    for rid, created_at in entries:
        _write_record(store.root, _make_record(rid, createdAt=created_at), record_id=rid)
    expected = ["b" * 32, "c" * 32, tie_high, tie_low, "a" * 32, "d" * 32, "e" * 32]
    assert [row["id"] for row in store.list("001")] == expected

    orig_iterdir = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: iter(list(orig_iterdir(self))[::-1]))
    assert [row["id"] for row in store.list("001")] == expected


def test_unmanaged_entries_and_symlinks_are_safe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = HistoryStore(tmp_path / "history", clock=lambda: _BASE)
    healthy_id = _write_record(store.root, _make_record("1" * 32), record_id="1" * 32)
    expired_iso = (_BASE - timedelta(days=1)).isoformat()

    notes = store.root / "notes.txt"
    notes.write_text("keep", encoding="utf-8")
    backup_id = _write_record(
        store.root, _make_record("backup_old", expiresAt=expired_iso), record_id="backup_old"
    )
    upper_id = _write_record(
        store.root, _make_record("a" * 32, expiresAt=expired_iso), record_id="A" * 32
    )
    hex_file = store.root / ("b" * 32)
    hex_file.write_bytes(b"not-a-dir")
    empty_hex = store.root / ("c" * 32)
    empty_hex.mkdir()
    dir_manifest = store.root / ("d" * 32) / "record.json"
    dir_manifest.mkdir(parents=True)

    ext_dir_id = "e" * 32
    ext_dir = tmp_path / "external_expired"
    ext_dir.mkdir()
    ext_dir_manifest = ext_dir / "record.json"
    ext_dir_manifest.write_text(
        json.dumps(_make_record(ext_dir_id, expiresAt=expired_iso)), encoding="utf-8"
    )
    dir_sym_ok = _try_symlink(store.root / ext_dir_id, ext_dir)

    tracker = _instrument_io(monkeypatch, store.root, extra_paths=(ext_dir_manifest,))
    assert [row["id"] for row in store.list("001")] == [healthy_id]
    assert tracker.total_manifest_reads == 1
    assert tracker.counts_by_id() == {healthy_id: 1}
    assert tracker.root_scans == 1
    assert tracker.extra_reads == []
    for kept in (notes, store.root / backup_id, store.root / upper_id, hex_file, empty_hex):
        assert kept.exists()
    assert dir_manifest.is_dir() and ext_dir_manifest.is_file()

    if dir_sym_ok:
        tracker.reset()
        with pytest.raises(ValueError, match="历史记录路径越界"):
            store.get(ext_dir_id)
        assert tracker.extra_reads == [] and ext_dir_manifest.is_file()

    file_sym_id = "f" * 32
    ext_manifest = tmp_path / "ext_record.json"
    ext_manifest.write_text(
        json.dumps(_make_record(file_sym_id, expiresAt=expired_iso)), encoding="utf-8"
    )
    file_sym_dir = store.root / file_sym_id
    file_sym_dir.mkdir()
    if _try_symlink(file_sym_dir / "record.json", ext_manifest):
        file_tracker = _instrument_io(monkeypatch, store.root, extra_paths=(ext_manifest,))
        with pytest.raises(ValueError, match="历史记录路径越界"):
            store.list("001")
        with pytest.raises(ValueError, match="历史记录路径越界"):
            store.get(file_sym_id)
        assert file_tracker.extra_reads == []
        assert file_sym_dir.is_dir() and ext_manifest.is_file()


@pytest.mark.parametrize(
    ("raw_bytes", "overrides"),
    [
        (b"{broken", None),
        (b"\xff\xfe\x00", None),
        (b"[]", None),
        (None, {"id": "0" * 32}),
        (None, {"schemaVersion": 2}),
        (None, {"schemaVersion": True}),
        (None, {"studentId": "../evil"}),
        (None, {"studentName": "张\n三"}),
        (None, {"expiresAt": "2026-12-15T12:00:00"}),
        (None, {"__drop__": "createdAt"}),
        (None, {"createdAt": "not-a-date"}),
        (None, {"createdAt": 12345}),
        (None, {"videos": []}),
        (None, {"sourcePaths": "invalid"}),
    ],
)
def test_corrupt_manifests_fail_without_deleting(
    tmp_path: Path, raw_bytes: bytes | None, overrides: dict | None
):
    store = HistoryStore(tmp_path / "history", clock=lambda: _BASE)
    rid = "2" * 32
    if raw_bytes is not None:
        _write_record(store.root, None, record_id=rid, raw_bytes=raw_bytes)
    else:
        payload = _make_record(rid)
        assert overrides is not None
        if "__drop__" in overrides:
            payload.pop(overrides["__drop__"])
        else:
            payload.update(overrides)
        _write_record(store.root, payload, record_id=rid)

    with pytest.raises(ValueError, match="格式损坏"):
        store.list("001")
    assert (store.root / rid / "record.json").is_file()


def test_expired_delete_failure_propagates_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store = HistoryStore(tmp_path / "history", clock=lambda: _BASE)
    source = _make_source(tmp_path / "sources", "front.mp4", b"origin-bytes")
    expired_iso = (_BASE - timedelta(seconds=10)).isoformat()
    orig_unlink, orig_rmtree = Path.unlink, shutil.rmtree

    def assert_retry(rid: str, patch_target, attr: str, wrapper, message: str) -> None:
        _write_record(
            store.root,
            _make_record(
                rid,
                expiresAt=expired_iso,
                videos={"front": "front.mp4"},
                sourcePaths={"front": str(source.resolve())},
            ),
            record_id=rid,
            video_name="front.mp4",
        )
        entry_dir = store.root / rid
        with monkeypatch.context() as ctx:
            ctx.setattr(patch_target, attr, wrapper(entry_dir))
            with pytest.raises(PermissionError, match=message):
                store.list("001")
            with pytest.raises(PermissionError, match=message):
                store.cleanup()
            assert (entry_dir / "record.json").is_file()
        assert store.list("001") == []
        assert not entry_dir.exists()
        assert source.read_bytes() == b"origin-bytes"

    def fail_unlink(entry_dir: Path):
        def _blocked(self: Path, missing_ok: bool = False):
            if self == entry_dir / "front.mp4":
                raise PermissionError("file locked")
            return orig_unlink(self, missing_ok=missing_ok)

        return _blocked

    def fail_rmtree(entry_dir: Path):
        def _blocked(path, *args, **kwargs):
            if Path(path) == entry_dir:
                raise PermissionError("dir busy")
            return orig_rmtree(path, *args, **kwargs)

        return _blocked

    assert_retry("3" * 32, Path, "unlink", fail_unlink, "file locked")
    assert_retry("4" * 32, shutil, "rmtree", fail_rmtree, "dir busy")


def test_concurrent_cancel_rollback_during_list(tmp_path: Path):
    store = HistoryStore(tmp_path / "history", clock=lambda: _BASE)
    source = _make_source(tmp_path / "sources", "clip.mp4", b"origin-clip")
    entered, release_cancel, cancel, worker_done = (threading.Event() for _ in range(4))
    worker_errors: list[BaseException] = []
    reader_errors: list[BaseException] = []

    def gated_analyzer(action, stance, front, side, **kwargs):
        entered.set()
        assert release_cancel.wait(timeout=5.0)
        return {"checks": [], "reviewHistory": []}

    def run_add() -> None:
        try:
            store.add(_IDENTITY, source, None, stopped=cancel.is_set, analyzer=gated_analyzer)
        except BaseException as exc:
            worker_errors.append(exc)
        finally:
            worker_done.set()

    def run_reader() -> None:
        try:
            while not worker_done.is_set():
                store.list("001")
                store.list("001", status="analyzing")
        except BaseException as exc:
            reader_errors.append(exc)

    worker = threading.Thread(target=run_add, name="test-history-add")
    worker.start()
    assert entered.wait(timeout=5.0)
    assert store.list("001") == []
    in_flight = store.list("001", status="analyzing")
    assert len(in_flight) == 1 and in_flight[0]["status"] == "analyzing"

    reader = threading.Thread(target=run_reader, name="test-history-reader")
    reader.start()
    cancel.set()
    release_cancel.set()
    worker.join(timeout=5.0)
    reader.join(timeout=5.0)

    assert not worker.is_alive() and not reader.is_alive()
    assert len(worker_errors) == 1 and isinstance(worker_errors[0], InterruptedError)
    assert reader_errors == [] and list(store.root.iterdir()) == []
    assert store.list("001", status=None) == [] and source.read_bytes() == b"origin-clip"


def test_public_lifecycle_and_expired_get_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    now = [_BASE]
    store = HistoryStore(
        tmp_path / "history", clock=lambda: now[0], renderers=practice_report_renderers()
    )
    source = _make_source(tmp_path / "sources", "front.avi", b"origin-avi")
    saved = store.add(_IDENTITY, source, None, analyzer=_real_stance_result)
    assert [row["id"] for row in store.list("001")] == [saved["id"]]
    assert store.get(saved["id"])["revision"] == 1

    issue = next(c for c in saved["result"]["checks"] if c["status"] == "candidate")
    reviewed = store.review(saved["id"], issue["id"], "confirmed", "李老师", "核对确认")
    assert reviewed["revision"] == 2
    assert reviewed["result"]["reviewHistory"][-1]["after"] == "confirmed"

    report_path = tmp_path / "report.html"
    exported = store.export(saved["id"], report_path)
    assert exported == report_path.resolve()
    assert "教师已确认" in exported.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="受管历史目录之外"):
        store.export(saved["id"], store.root / "inside.html")
    with pytest.raises(ValueError, match="请选择 .html 图文报告文件"):
        store.export(saved["id"], source)
    html_src = _make_source(tmp_path / "sources", "origin.html", b"keep-html")
    html_src_id = _write_record(
        store.root,
        _make_record(
            "6" * 32,
            createdAt=now[0].isoformat(),
            expiresAt=(now[0] + timedelta(days=14)).isoformat(),
            sourcePaths={"front": str(html_src.resolve())},
        ),
        record_id="6" * 32,
    )
    with pytest.raises(ValueError, match="不能覆盖原视频"):
        store.export(html_src_id, html_src)
    assert html_src.read_bytes() == b"keep-html"

    now[0] += timedelta(days=1)
    reanalyzed = store.reanalyze(saved["id"], analyzer=_real_stance_result)
    assert reanalyzed["revision"] == 3 and reanalyzed["expiresAt"] == saved["expiresAt"]
    assert len(reanalyzed["previousResults"]) == 1

    corrupt_id = _write_record(store.root, None, record_id="5" * 32, raw_bytes=b"{bad")
    now[0] += timedelta(days=13)
    tracker = _instrument_io(monkeypatch, store.root)
    with pytest.raises(ValueError, match="记录已超过两周保留期"):
        store.get(saved["id"])
    assert tracker.total_manifest_reads == 1
    assert tracker.counts_by_id() == {saved["id"]: 1}
    assert not (store.root / saved["id"]).exists()
    assert (store.root / corrupt_id / "record.json").is_file()
    assert source.read_bytes() == b"origin-avi"
