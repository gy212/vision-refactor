# -*- coding: utf-8 -*-
"""异步语音播报队列：考试叫号与学生练习的"开始/结束"共用；播报失败时静默降级（界面另行显示文案）。

P7 从 ``core/exam_announcer.py`` 迁入，后台线程改由 ``foundation.tasks.TaskGroup`` 管理。
"""

from __future__ import annotations

import logging
import queue
import subprocess
import sys
import threading
from collections.abc import Callable

from core.foundation.tasks import CancelToken, TaskGroup

_logger = logging.getLogger(__name__)
# 各播报器的后台朗读线程
_SPEAKERS = TaskGroup("announcer")


_PERSISTENT_PS_SCRIPT = (
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "$r = New-Object System.IO.StreamReader("
    "[Console]::OpenStandardInput(), [System.Text.Encoding]::UTF8); "
    "while (($line = $r.ReadLine()) -ne $null) { "
    "if ($line.Length -gt 0) { $s.Speak($line) } "
    "}"
)


class _WindowsSpeechWorker:
    """常驻预热 Windows System.Speech 子进程，消除每次播报重复冷启动 PowerShell 的 0.8~1.5s 延迟。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._closed = False

    def warm(self) -> bool:
        with self._lock:
            if self._closed:
                return False
            if self._proc is not None and self._proc.poll() is None:
                return True
            stale, self._proc = self._proc, None
        if stale is not None:
            self._teardown(stale)
        try:
            proc = subprocess.Popen(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-WindowStyle",
                    "Hidden",
                    "-Command",
                    _PERSISTENT_PS_SCRIPT,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
        except Exception:
            _logger.debug("预热常驻语音子进程失败，将回退单次播报", exc_info=True)
            return False
        with self._lock:
            if self._closed:
                self._teardown(proc)
                return False
            self._proc = proc
            return proc.stdin is not None

    def speak(self, text: str) -> None:
        clean = text.replace("\r", " ").replace("\n", " ").strip()
        if not clean:
            return
        with self._lock:
            if self._closed:
                return
        if self.warm():
            with self._lock:
                if self._closed:
                    return
                proc = self._proc
            if proc is not None and proc.stdin is not None:
                try:
                    proc.stdin.write(clean + "\n")
                    proc.stdin.flush()
                    return
                except Exception:
                    with self._lock:
                        if self._closed:
                            return
                    _logger.debug("常驻语音子进程写入失败，回退单次播报", exc_info=True)
                    self._drop(proc)
        with self._lock:
            if self._closed:
                return
        _default_windows_speak(clean)

    def _drop(self, target: subprocess.Popen[str]) -> None:
        with self._lock:
            if self._proc is target:
                self._proc = None
        self._teardown(target)

    @staticmethod
    def _teardown(proc: subprocess.Popen[str]) -> None:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            _logger.debug("关闭语音子进程 stdin 失败", exc_info=True)
        try:
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                _logger.debug("终止语音子进程失败", exc_info=True)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            proc, self._proc = self._proc, None
        if proc is not None:
            self._teardown(proc)


class Announcer:
    def __init__(
        self,
        *,
        speak_fn: Callable[[str], None] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> None:
        self._worker: _WindowsSpeechWorker | None = (
            _WindowsSpeechWorker() if speak_fn is None and sys.platform == "win32" else None
        )
        if speak_fn is not None:
            self._speak_fn = speak_fn
        elif self._worker is not None:
            self._speak_fn = self._worker.speak
        else:
            self._speak_fn = _default_windows_speak
        self._on_text = on_text
        self._q: queue.Queue[str | None] = queue.Queue()
        self._task = _SPEAKERS.spawn("speak", self._loop, owner=f"announcer-{id(self):x}")

    def announce(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if self._on_text is not None:
            try:
                self._on_text(text)
            except Exception:
                _logger.debug("播报文案回调执行失败", exc_info=True)
        self._q.put(text)

    def close(self) -> None:
        self._task.token.cancel("closed")
        self._q.put(None)
        if self._worker is not None:
            self._worker.close()
        self._task.join(timeout=2.0)

    def _loop(self, token: CancelToken) -> None:
        if self._worker is not None:
            self._worker.warm()
        try:
            while not token.cancelled:
                try:
                    item = self._q.get(timeout=0.3)
                except queue.Empty:
                    continue
                if item is None:
                    return
                try:
                    self._speak_fn(item)
                except Exception:
                    _logger.debug("语音播报失败，已降级忽略", exc_info=True)
        finally:
            if self._worker is not None:
                self._worker.close()


def _default_windows_speak(text: str) -> None:
    """尽量用 Windows System.Speech；失败则忽略。"""
    # 转义单引号
    safe = text.replace("'", "''")
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.Speak('{safe}')"
    )
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-WindowStyle",
            "Hidden",
            "-Command",
            ps,
        ],
        check=False,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        timeout=60,
    )
