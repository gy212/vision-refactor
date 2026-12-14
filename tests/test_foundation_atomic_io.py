# -*- coding: utf-8 -*-
"""core.foundation.atomic_io：原子替换、目标被占用时有界重试、失败不留半截文件。"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from core.foundation import atomic_io
from core.foundation.atomic_io import (
    JsonUtf8Chunks,
    atomic_commit_staged,
    atomic_replace_many,
    atomic_target,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    replace_file,
)


def _leftovers(directory: Path, keep: set[str]) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name not in keep)


def test_writers_roundtrip_and_leave_no_temporary(tmp_path):
    atomic_write_bytes(tmp_path / "a.bin", b"\x00\x01")
    atomic_write_text(tmp_path / "b.txt", "中文", encoding="utf-8-sig")
    atomic_write_json(tmp_path / "c.json", {"键": [1, 2]})
    atomic_write_json(tmp_path / "d.json", {"k": 1}, trailing_newline=True)
    assert (tmp_path / "a.bin").read_bytes() == b"\x00\x01"
    assert (tmp_path / "b.txt").read_bytes().startswith(b"\xef\xbb\xbf")
    assert (tmp_path / "c.json").read_text(encoding="utf-8") == json.dumps(
        {"键": [1, 2]}, ensure_ascii=False, indent=2
    )
    assert (tmp_path / "d.json").read_text(encoding="utf-8").endswith("}\n")
    assert _leftovers(tmp_path, {"a.bin", "b.txt", "c.json", "d.json"}) == []


def test_overwrite_replaces_whole_file(tmp_path):
    target = tmp_path / "t.json"
    target.write_text("x" * 10_000, encoding="utf-8")
    atomic_write_json(target, {"short": True})
    assert json.loads(target.read_text(encoding="utf-8")) == {"short": True}


def test_permission_error_is_retried_a_bounded_number_of_times(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.write_bytes(b"new")
    calls = []
    real_replace = os.replace

    def flaky(a, b):
        calls.append((Path(a).name, Path(b).name))
        if len(calls) < 3:
            raise PermissionError("busy")
        real_replace(a, b)

    monkeypatch.setattr(atomic_io.os, "replace", flaky)
    replace_file(src, dst, delay_s=0)
    assert calls == [("src", "dst")] * 3
    assert dst.read_bytes() == b"new" and not src.exists()


def test_persistent_lock_raises_and_leaves_target_and_no_temporary(tmp_path, monkeypatch):
    target = tmp_path / "成绩.xlsx"
    target.write_bytes(b"old")
    attempts = []

    def locked(a, b):
        attempts.append(Path(b).name)
        raise PermissionError("locked by Excel")

    def no_copy(*_a, **_k):
        raise AssertionError("旧文件挪不开时不得就地覆盖")

    monkeypatch.setattr(atomic_io.os, "replace", locked)
    monkeypatch.setattr(atomic_io.shutil, "copy2", no_copy)
    with pytest.raises(PermissionError):
        atomic_write_bytes(target, b"new")
    # retries+1 次直接替换，再试一次挪 .bak；之后放弃
    assert attempts.count("成绩.xlsx") == atomic_io.REPLACE_RETRIES + 1
    assert attempts.count("成绩.xlsx.bak") == 1
    assert target.read_bytes() == b"old"
    assert _leftovers(tmp_path, {"成绩.xlsx"}) == []


def _block_temporary_replace(monkeypatch):
    """临时文件 → 目标的替换一直被占用，其它 os.replace（挪 .bak、还原）照常。"""
    real_replace = os.replace

    def fake(a, b):
        if Path(a).name.startswith("_tmp_"):
            raise PermissionError("source held by scanner")
        real_replace(a, b)

    monkeypatch.setattr(atomic_io.os, "replace", fake)


def _partial_copy(src, dst, **_kwargs):
    Path(dst).write_bytes(b"NE")
    raise OSError(28, "No space left on device")


def test_partial_copy_after_moving_old_aside_restores_old(tmp_path, monkeypatch):
    target = tmp_path / "成绩.xlsx"
    target.write_bytes(b"OLD-GOOD")
    _block_temporary_replace(monkeypatch)
    monkeypatch.setattr(atomic_io.shutil, "copy2", _partial_copy)
    with pytest.raises(PermissionError):
        atomic_write_bytes(target, b"NEW" * 100)
    assert target.read_bytes() == b"OLD-GOOD"
    assert _leftovers(tmp_path, {"成绩.xlsx"}) == []


def test_partial_copy_without_old_file_leaves_nothing(tmp_path, monkeypatch):
    target = tmp_path / "result.json"
    _block_temporary_replace(monkeypatch)
    monkeypatch.setattr(atomic_io.shutil, "copy2", _partial_copy)
    with pytest.raises(PermissionError):
        atomic_write_bytes(target, b"{}")
    assert _leftovers(tmp_path, set()) == []


def test_copy_fallback_succeeds_and_removes_bak(tmp_path, monkeypatch):
    target = tmp_path / "record.json"
    target.write_bytes(b"old")
    _block_temporary_replace(monkeypatch)
    atomic_write_bytes(target, b"new")
    assert target.read_bytes() == b"new"
    assert _leftovers(tmp_path, {"record.json"}) == []


def test_text_writers_match_path_write_text_bytes(tmp_path):
    """换行随平台转换，与原先的 write_text / 文本模式临时文件逐字节一致（Windows 为 CRLF）。"""
    text = "第一行\n第二行\n"
    (tmp_path / "ref.txt").write_text(text, encoding="utf-8-sig")
    atomic_write_text(tmp_path / "new.txt", text, encoding="utf-8-sig")
    assert (tmp_path / "new.txt").read_bytes() == (tmp_path / "ref.txt").read_bytes()
    data = {"键": [1, 2]}
    (tmp_path / "ref.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    atomic_write_json(tmp_path / "new.json", data, trailing_newline=True)
    assert (tmp_path / "new.json").read_bytes() == (tmp_path / "ref.json").read_bytes()


def test_exception_inside_atomic_target_keeps_old_file(tmp_path):
    target = tmp_path / "record.json"
    target.write_text("old", encoding="utf-8")
    with pytest.raises(RuntimeError):
        with atomic_target(target) as tmp:
            tmp.write_text("half", encoding="utf-8")
            raise RuntimeError("boom")
    assert target.read_text(encoding="utf-8") == "old"
    assert _leftovers(tmp_path, {"record.json"}) == []


def test_atomic_target_without_output_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        with atomic_target(tmp_path / "x.txt"):
            pass
    assert not (tmp_path / "x.txt").exists()


def test_temporary_is_ascii_and_invisible_to_suffix_scans(tmp_path):
    """残片不能匹配目标后缀，否则 ``*.npz`` 模板库等扫描会把半截文件当正式文件读。"""
    with atomic_target(tmp_path / "直拳_左手.npz") as tmp:
        assert tmp.parent == tmp_path and tmp.suffix == ".tmp" and tmp.name.isascii()
        tmp.write_bytes(b"x")
        assert list(tmp_path.glob("*.npz")) == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows 下打开中的文件不能被 os.replace 覆盖")
def test_real_open_handle_released_during_retry(tmp_path, monkeypatch):
    target = tmp_path / "busy.json"
    target.write_text("old", encoding="utf-8")
    handle = open(target, "rb")
    monkeypatch.setattr(atomic_io, "REPLACE_RETRY_DELAY_S", 0.05)
    threading.Timer(0.08, handle.close).start()
    started = time.monotonic()
    replace_file(_write(tmp_path / "_new", b'"new"'), target, retries=20, delay_s=0.05)
    assert time.monotonic() - started < 2.0
    assert target.read_text(encoding="utf-8") == '"new"'
    assert _leftovers(tmp_path, {"busy.json"}) == []


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def test_atomic_replace_many_retries_transient_permission_error_on_commit(tmp_path, monkeypatch):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"old-a")
    b.write_bytes(b"old-b")
    monkeypatch.setattr(atomic_io, "REPLACE_RETRY_DELAY_S", 0.0)
    real_replace = os.replace
    transient = 0

    def flaky(src, dst):
        nonlocal transient
        if Path(dst) == b and Path(src).name.startswith("_tmp_") and transient < 2:
            transient += 1
            raise PermissionError("transient lock")
        real_replace(src, dst)

    monkeypatch.setattr(atomic_io.os, "replace", flaky)
    with atomic_replace_many([a, b]) as (ta, tb):
        ta.write_bytes(b"new-a")
        tb.write_bytes(b"new-b")

    assert transient == 2
    assert a.read_bytes() == b"new-a" and b.read_bytes() == b"new-b"
    assert _leftovers(tmp_path, {"a.bin", "b.bin"}) == []


def test_atomic_replace_many_rollback_retries_permission_error_and_cleans_bak(
    tmp_path, monkeypatch
):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"old-a")
    b.write_bytes(b"old-b")
    monkeypatch.setattr(atomic_io, "REPLACE_RETRY_DELAY_S", 0.0)
    real_replace = os.replace
    rollback_attempts = 0

    def flaky_rollback(src, dst):
        nonlocal rollback_attempts
        if Path(dst) == b and Path(src).name.startswith("_tmp_"):
            raise OSError("commit failure on b")
        if Path(src).suffix == ".bak" and Path(dst) == a and rollback_attempts < 2:
            rollback_attempts += 1
            raise PermissionError("antivirus holding target during rollback")
        real_replace(src, dst)

    monkeypatch.setattr(atomic_io.os, "replace", flaky_rollback)
    with pytest.raises(OSError, match="commit failure on b"):
        with atomic_replace_many([a, b]) as (ta, tb):
            ta.write_bytes(b"new-a")
            tb.write_bytes(b"new-b")

    assert rollback_attempts == 2
    assert a.read_bytes() == b"old-a" and b.read_bytes() == b"old-b"
    assert _leftovers(tmp_path, {"a.bin", "b.bin"}) == []


def test_atomic_replace_many_and_commit_staged_validate_missing_dir_and_duplicates(
    tmp_path, monkeypatch
):
    existing = tmp_path / "keep.npz"
    existing.write_bytes(b"old")

    with pytest.raises(FileNotFoundError):
        with atomic_replace_many([existing, tmp_path / "second.npz"]) as (ta, _tb):
            ta.write_bytes(b"half")
    assert existing.read_bytes() == b"old"
    assert _leftovers(tmp_path, {"keep.npz"}) == []

    with pytest.raises(FileNotFoundError):
        atomic_commit_staged([(tmp_path / "missing.tmp", tmp_path / "out.npz")])

    subdir = tmp_path / "adir"
    subdir.mkdir()
    with pytest.raises(IsADirectoryError):
        with atomic_replace_many([subdir]):
            pass
    src_file = _write(tmp_path / "src.tmp", b"data")
    with pytest.raises(IsADirectoryError):
        atomic_commit_staged([(src_file, subdir)])

    monkeypatch.setattr(atomic_io.os.path, "normcase", str.lower)
    for pair_targets in (
        [tmp_path / "dup.npz", tmp_path / "dup.npz"],
        [tmp_path / "same.npz", tmp_path / "SAME.NPZ"],
    ):
        with pytest.raises(ValueError):
            with atomic_replace_many(pair_targets):
                pass
        with pytest.raises(ValueError):
            atomic_commit_staged([(src_file, t) for t in pair_targets])


def test_atomic_write_json_chunks_matches_json_bytes_and_preserves_old_on_failure(
    tmp_path, monkeypatch
):
    data = {"键": [1, 2], "nested": {"msg": "line1\nline2"}}
    expected_text = json.dumps(data, ensure_ascii=False, indent=2)

    for linesep, suffix in (("\n", "lf"), ("\r\n", "crlf")):
        target = tmp_path / f"stream_{suffix}.json"
        body = expected_text.replace("\n", linesep).encode("utf-8")
        chunks = JsonUtf8Chunks(chunks=(body[:11], b"", body[11:]), linesep=linesep)
        atomic_write_json(target, chunks, trailing_newline=True)
        assert target.read_bytes() == body + linesep.encode("ascii")
        assert json.loads(target.read_text(encoding="utf-8")) == data

    # 写满失败时保留旧文件且不残留临时文件
    protected = tmp_path / "protected.json"
    atomic_write_json(protected, {"v": 1}, trailing_newline=True)
    before = protected.read_bytes()

    real_replace = atomic_io.replace_file

    def fail_replace(src, dst, **kw):
        if Path(dst) == protected:
            raise OSError(28, "No space left on device")
        return real_replace(src, dst, **kw)

    monkeypatch.setattr(atomic_io, "replace_file", fail_replace)
    with pytest.raises(OSError, match="No space left on device"):
        atomic_write_json(
            protected,
            JsonUtf8Chunks(chunks=(b'{"v": 2}',), linesep="\n"),
            trailing_newline=True,
        )
    assert protected.read_bytes() == before
    assert _leftovers(tmp_path, {"stream_lf.json", "stream_crlf.json", "protected.json"}) == []


def test_atomic_commit_staged_cancellation_rolls_back_across_all_rollbackable_points(
    tmp_path, monkeypatch
):
    """fsync、PermissionError 重试（备份前与替换中）、两路间以及 on_commit 临界点取消均可完整恢复双原件。"""
    from core.foundation.tasks import Cancelled, CancelToken

    # 1. 首次 fsync 期间取消：不移动任何目标，无 .bak 残留
    t1, t2 = _write(tmp_path / "f1.mp4", b"raw1"), _write(tmp_path / "f2.mp4", b"raw2")
    s1, s2 = _write(tmp_path / "s1.tmp", b"new1"), _write(tmp_path / "s2.tmp", b"new2")
    tok = CancelToken()
    real_fsync = atomic_io.os.fsync

    def cancel_on_first_fsync(fd: int) -> None:
        real_fsync(fd)
        tok.cancel("app_close")

    monkeypatch.setattr(atomic_io.os, "fsync", cancel_on_first_fsync)
    with pytest.raises(Cancelled):
        atomic_commit_staged([(s1, t1), (s2, t2)], check_cancelled=tok.raise_if_cancelled)
    assert t1.read_bytes() == b"raw1" and t2.read_bytes() == b"raw2"
    assert not list(tmp_path.glob("_bak_*.bak"))
    monkeypatch.setattr(atomic_io.os, "fsync", real_fsync)

    # 2. 首次 dst->bak 遇 PermissionError 重试间隙取消后再解锁：立即中止，绝不继续覆盖
    tok = CancelToken()
    locked = [True]
    real_replace = atomic_io.os.replace

    def locked_first_bak(src, dst) -> None:
        if Path(src) == t1 and locked[0]:
            raise PermissionError(13, "WinError 32", str(src), str(dst))
        real_replace(src, dst)

    def cancel_then_unlock(_delay: float) -> None:
        tok.cancel("app_close")
        locked[0] = False

    monkeypatch.setattr(atomic_io.os, "replace", locked_first_bak)
    with pytest.raises(Cancelled):
        atomic_commit_staged(
            [(s1, t1), (s2, t2)],
            check_cancelled=tok.raise_if_cancelled,
            wait_retry=cancel_then_unlock,
        )
    assert t1.read_bytes() == b"raw1" and t2.read_bytes() == b"raw2"
    assert not list(tmp_path.glob("_bak_*.bak"))

    # 3. dst->bak 完成后，src->dst 遇 PermissionError 重试间隙取消后再解锁：必须还原该路 bak
    tok = CancelToken()
    locked[0] = True

    def locked_src_to_dst(src, dst) -> None:
        if Path(src) == s1 and Path(dst) == t1 and locked[0]:
            raise PermissionError(13, "WinError 32", str(src), str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(atomic_io.os, "replace", locked_src_to_dst)
    with pytest.raises(Cancelled):
        atomic_commit_staged(
            [(s1, t1), (s2, t2)],
            check_cancelled=tok.raise_if_cancelled,
            wait_retry=cancel_then_unlock,
        )
    assert t1.read_bytes() == b"raw1" and t2.read_bytes() == b"raw2"
    assert not list(tmp_path.glob("_bak_*.bak"))
    monkeypatch.setattr(atomic_io.os, "replace", real_replace)

    # 4. 两路均已替换但备份尚未删除，在 on_commit 临界点拒绝提交：两路完整回滚且无 .bak 残留
    def reject_commit() -> None:
        assert t1.read_bytes() == b"new1" and t2.read_bytes() == b"new2"
        raise Cancelled("app_close")

    with pytest.raises(Cancelled):
        atomic_commit_staged([(s1, t1), (s2, t2)], on_commit=reject_commit)
    assert t1.read_bytes() == b"raw1" and t2.read_bytes() == b"raw2"
    assert not list(tmp_path.glob("_bak_*.bak"))
