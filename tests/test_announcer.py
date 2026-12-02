# -*- coding: utf-8 -*-
"""Windows 常驻预热语音播报子进程复用、UTF-8 流读取契约与关闭竞态防回退回归测试。"""

from __future__ import annotations

import io
import threading

from core.workflows import Announcer


def test_announcer_windows_persistent_worker_reuses_single_process(monkeypatch):
    from core.workflows import announcer as announcer_mod

    written: list[str] = []
    spawned: list[list[str]] = []
    done = threading.Event()

    class _FakeStdin(io.StringIO):
        def write(self, s: str) -> int:
            written.append(s)
            if len(written) >= 2:
                done.set()
            return super().write(s)

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _FakeStdin()
            self.closed = False
            self.terminated = False

        def poll(self):
            return 0 if self.closed else None

        def wait(self, timeout=None):
            self.closed = True
            return 0

        def terminate(self):
            self.terminated = True
            self.closed = True

    procs: list[_FakeProc] = []

    def fake_popen(cmd, **_kw):
        spawned.append(cmd)
        proc = _FakeProc()
        procs.append(proc)
        return proc

    monkeypatch.setattr(announcer_mod.sys, "platform", "win32")
    monkeypatch.setattr(announcer_mod.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(announcer_mod.subprocess, "Popen", fake_popen)

    speaker = Announcer()
    try:
        speaker.announce("开始")
        speaker.announce("结束")
        assert done.wait(timeout=3.0)
    finally:
        speaker.close()

    assert len(spawned) == 1  # 只预热启动一次常驻 PowerShell，不再逐句冷启动
    assert written == ["开始\n", "结束\n"]
    assert procs[0].closed is True


def test_announcer_windows_close_never_falls_back_and_uses_utf8_stream_reader(monkeypatch):
    from core.workflows import announcer as announcer_mod

    spawned: list[list[str]] = []
    fallback_calls: list[str] = []
    fallback_done = threading.Event()
    writing = threading.Event()
    stdin_closed = threading.Event()

    def fake_fallback(text: str) -> None:
        fallback_calls.append(text)
        fallback_done.set()

    monkeypatch.setattr(announcer_mod.sys, "platform", "win32")
    monkeypatch.setattr(announcer_mod.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(announcer_mod, "_default_windows_speak", fake_fallback)

    # 场景 1：close() 与 write() 竞态关闭 stdin，已关闭态绝不拉起 60s 阻塞回退
    class _RacingStdin:
        def write(self, _s: str) -> int:
            writing.set()
            stdin_closed.wait(timeout=2.0)
            raise ValueError("I/O operation on closed file")

        def flush(self) -> None:
            pass

        def close(self) -> None:
            stdin_closed.set()

    class _FakeProc:
        def __init__(self, stdin_obj) -> None:
            self.stdin = stdin_obj

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

    def fake_popen_racing(cmd, **_kw):
        spawned.append(cmd)
        return _FakeProc(_RacingStdin())

    monkeypatch.setattr(announcer_mod.subprocess, "Popen", fake_popen_racing)
    speaker = Announcer()
    speaker.announce("开始")
    assert writing.wait(timeout=2.0)
    speaker.close()
    assert fallback_calls == []
    script = " ".join(spawned[0])
    assert "InputEncoding" not in script
    assert (
        "OpenStandardInput" in script and "StreamReader" in script and "Encoding]::UTF8" in script
    )

    # 场景 2：未关闭时子进程意外断管（BrokenPipeError），正常回退一次单次播报
    class _BrokenStdin:
        def write(self, _s: str) -> int:
            raise BrokenPipeError("broken pipe")

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        announcer_mod.subprocess, "Popen", lambda *_a, **_kw: _FakeProc(_BrokenStdin())
    )
    speaker2 = Announcer()
    try:
        speaker2.announce("结束")
        assert fallback_done.wait(timeout=2.0)
    finally:
        speaker2.close()
    assert fallback_calls == ["结束"]
