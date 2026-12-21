# -*- coding: utf-8 -*-
"""批处理暂存边界契约与单文件清理容错测试（Issue #133）。"""

from __future__ import annotations

import csv
import json
import logging
import os
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from batch import staged_publish
from batch.raw_skeleton_staging import RawSkeletonStager
from core.foundation import atomic_io


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or ()), list(reader)


def _assert_no_tmp_or_bak(root: Path) -> None:
    assert not [p for p in root.rglob("*") if p.suffix in {".tmp", ".bak"}]


def _fail_unlink_for(monkeypatch: pytest.MonkeyPatch, target: Path, exc: OSError) -> list[Path]:
    real_unlink = Path.unlink
    failed_paths: list[Path] = []
    target_resolved = target.resolve(strict=False)

    def wrapped_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.resolve(strict=False) == target_resolved:
            failed_paths.append(self)
            raise exc
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", wrapped_unlink)
    return failed_paths


def test_t9_publish_group_and_stager_boundary_contracts(tmp_path: Path) -> None:
    with staged_publish.BatchPublishGroup() as group:
        assert group.stage_csv(tmp_path / "skip.csv", [], fieldnames=None) is None
        assert (
            group.stage_csv(tmp_path / "hdr.csv", [], fieldnames=("a", "b")) == tmp_path / "hdr.csv"
        )
        committed = group.commit()
    assert not (tmp_path / "skip.csv").exists() and committed == [tmp_path / "hdr.csv"]
    assert _read_csv(tmp_path / "hdr.csv") == (["a", "b"], [])

    with pytest.raises(TypeError):
        with staged_publish.BatchPublishGroup() as group:
            group.stage_csv(tmp_path / "bad.csv", [], fieldnames="ab")
    dir_t = tmp_path / "as_dir"
    dir_t.mkdir()
    with pytest.raises(IsADirectoryError):
        with staged_publish.BatchPublishGroup() as group:
            group.stage_jsonl(dir_t, [{"k": 1}])
    dup_t = tmp_path / "dup.jsonl"
    with pytest.raises(ValueError):
        with staged_publish.BatchPublishGroup() as group:
            group.stage_jsonl(dup_t, [{"k": 1}])
            group.stage_jsonl(dup_t, [{"k": 2}])
            group.commit()
    _assert_no_tmp_or_bak(tmp_path)

    ext_tmp = tmp_path / "ext.tmp"
    ext_tmp.write_bytes(b"staged")
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        with staged_publish.BatchPublishGroup(stop_evt=stop) as group:
            group.add_staged([(ext_tmp, tmp_path / "dst.npz")])
    assert not ext_tmp.exists()

    stager = RawSkeletonStager(tmp_path / "skel")
    src, dst = stager.stage("same.npz", np.zeros((1, 2, 3), np.float32), {"ok": True})
    assert stager.resolve_in_order([(src, dst), (src, dst)]) == [(src, dst)] and src.exists()
    stager.cleanup()
    assert not src.exists()


def test_publish_group_cleanup_dir_keeps_primary_error_and_deletes_valid_tmp(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bad_dir = tmp_path / "not_a_file_dir"
    bad_dir.mkdir()
    caplog.set_level(logging.WARNING, logger="batch.staged_publish")

    with pytest.raises(FileNotFoundError):
        with staged_publish.BatchPublishGroup() as group:
            group.add_staged([(bad_dir, tmp_path / "bad.npz")])
            group.stage_jsonl(tmp_path / "report.jsonl", [{"k": 1}])
            group.commit()

    assert bad_dir.is_dir()
    assert not list(tmp_path.glob("*.tmp"))
    assert any(
        record.levelno == logging.WARNING and str(bad_dir) in record.getMessage()
        for record in caplog.records
    )

    caplog.clear()
    group.cleanup()
    assert caplog.records == []


@pytest.mark.parametrize("outer_kind", ["interrupted", "permission"])
def test_publish_group_cleanup_tolerates_unlink_permission_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    outer_kind: str,
) -> None:
    first_tmp = tmp_path / "first.tmp"
    second_tmp = tmp_path / "second.tmp"
    first_tmp.write_bytes(b"first")
    second_tmp.write_bytes(b"second")
    target_csv = tmp_path / "compare_results.csv"
    real_replace = os.replace
    failed = _fail_unlink_for(
        monkeypatch, first_tmp, PermissionError(13, "av lock", str(first_tmp))
    )
    caplog.set_level(logging.WARNING, logger="batch.staged_publish")

    if outer_kind == "interrupted":
        stop = Event()
        stop.set()
        with pytest.raises(InterruptedError):
            with staged_publish.BatchPublishGroup(stop_evt=stop) as group:
                group.add_staged(
                    [
                        (first_tmp, tmp_path / "a.npz"),
                        (second_tmp, tmp_path / "b.npz"),
                    ]
                )
    else:

        def lock_csv(src: Path | str, dst: Path | str) -> None:
            if Path(dst) == target_csv:
                raise PermissionError(13, "locked csv", str(dst))
            real_replace(src, dst)

        monkeypatch.setattr(atomic_io.os, "replace", lock_csv)
        with pytest.raises(PermissionError, match="locked csv"):
            with staged_publish.BatchPublishGroup() as group:
                group.stage_csv(target_csv, [{"k": "v"}], fieldnames=("k",))
                group.add_staged(
                    [
                        (first_tmp, tmp_path / "a.npz"),
                        (second_tmp, tmp_path / "b.npz"),
                    ]
                )
                group.commit()

    assert failed == [first_tmp]
    assert first_tmp.exists()
    assert not second_tmp.exists()
    assert not target_csv.exists()
    assert not list(tmp_path.glob("_tmp_*.tmp"))
    assert any(
        record.levelno == logging.WARNING
        and str(first_tmp) in record.getMessage()
        and "av lock" in record.getMessage()
        for record in caplog.records
    )


def test_raw_skeleton_stager_cleanup_preserves_outer_error_and_deletes_rest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stager = RawSkeletonStager(tmp_path / "skel")
    arr = np.zeros((1, 2, 3), np.float32)
    src1, _dst1 = stager.stage("s1.npz", arr, {"idx": 1})
    src2, _dst2 = stager.stage("s2.npz", arr, {"idx": 2})
    src3, _dst3 = stager.stage("s3.npz", arr, {"idx": 3})
    failed = _fail_unlink_for(monkeypatch, src1, PermissionError(13, "av lock", str(src1)))
    caplog.set_level(logging.WARNING, logger="batch.raw_skeleton_staging")

    with pytest.raises(InterruptedError, match="cancelled"):
        try:
            raise InterruptedError("cancelled")
        finally:
            stager.cleanup()

    assert failed == [src1]
    assert src1.exists()
    assert not src2.exists() and not src3.exists()
    assert any(
        record.levelno == logging.WARNING
        and str(src1) in record.getMessage()
        and "av lock" in record.getMessage()
        for record in caplog.records
    )

    caplog.clear()
    stager.cleanup()
    assert caplog.records == []


def test_raw_skeleton_stager_resolve_in_order_tolerates_old_src_unlink_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stager = RawSkeletonStager(tmp_path / "skel")
    old_src, dst = stager.stage(
        "alice_front_raw_full.npz", np.full((1, 2, 3), 1.0, np.float32), {"source_name": "a.avi"}
    )
    new_src, _dst2 = stager.stage(
        "alice_front_raw_full.npz", np.full((1, 2, 3), 2.0, np.float32), {"source_name": "a.mp4"}
    )
    failed = _fail_unlink_for(monkeypatch, old_src, PermissionError(13, "av lock", str(old_src)))
    caplog.set_level(logging.WARNING, logger="batch.raw_skeleton_staging")

    resolved = stager.resolve_in_order([(old_src, dst), (new_src, dst)])

    assert resolved == [(new_src, dst)]
    assert failed == [old_src]
    assert old_src.exists() and new_src.exists()
    assert any(
        record.levelno == logging.WARNING
        and str(old_src) in record.getMessage()
        and "av lock" in record.getMessage()
        for record in caplog.records
    )

    with staged_publish.BatchPublishGroup() as group:
        group.add_staged(resolved)
        group.stage_jsonl(tmp_path / "report.jsonl", [{"ok": True}])
        group.commit()
    with np.load(dst, allow_pickle=True) as data:
        assert dict(data["meta"].item())["source_name"] == "a.mp4"
    assert [
        json.loads(line) for line in (tmp_path / "report.jsonl").read_text("utf-8").splitlines()
    ] == [{"ok": True}]
