# -*- coding: utf-8 -*-
"""core.foundation.diag：行格式、取值转义、关键字字段、stderr 与 desktop.log 两种出口、写失败静默。"""

from __future__ import annotations

import io
import json
import re
import sys
from datetime import datetime

from core.foundation import diag, paths


_FIELD = re.compile(r'([^\s=]+)=("(?:\\.|[^"\\])*"|\S+)(?:\s|$)')


def _parse(line: str) -> dict[str, str]:
    """按"单词或 JSON 字符串"规则切分；整行必须被完整覆盖。"""
    fields, pos = {}, 0
    while pos < len(line):
        match = _FIELD.match(line, pos)
        assert match, f"无法解析：{line[pos:]!r}"
        fields[match.group(1)] = match.group(2)
        pos = match.end()
    return fields


def test_format_line_orders_fields_and_skips_none():
    line = diag.format_line(
        "device.state",
        {
            "role": "front",
            "device": 0,
            "from_": "opening",
            "to": "ready",
            "lease": None,
            "elapsed_ms": 12.5,
        },
        ts=datetime(2026, 10, 4, 9, 30, 1, 234000),
    )
    assert line == (
        "ts=2026-10-04T09:30:01.234 event=device.state role=front device=0 "
        "from=opening to=ready elapsed_ms=12.5"
    )


def test_values_with_spaces_or_quotes_are_json_strings():
    line = diag.format_line(
        "camera.error",
        {
            "device": "USB Camera 2",
            "error": 'open "failed"=1',
            "requested": {"w": 1280, "h": 720},
            "actual": {"name": "USB Cam", "fps": 30},
            "ok": False,
            "empty": "",
            "名称": "前置",
        },
    )
    fields = _parse(line)
    assert json.loads(fields["device"]) == "USB Camera 2"
    assert json.loads(fields["error"]) == 'open "failed"=1'
    assert json.loads(fields["requested"]) == {"w": 1280, "h": 720}
    assert json.loads(json.loads(fields["actual"])) == {"name": "USB Cam", "fps": 30}
    assert fields["ok"] == "false" and fields["empty"] == '""' and fields["名称"] == "前置"
    assert "\n" not in diag.format_line("x", {"error": "a\nb"})


def test_event_writes_one_line_to_stderr(monkeypatch):
    buffer = io.StringIO()
    monkeypatch.setattr(sys, "stderr", buffer)
    diag.event("session.end", session="s1", cancel="user_stop")
    lines = buffer.getvalue().splitlines()
    assert len(lines) == 1
    fields = _parse(lines[0])
    assert fields["event"] == "session.end" and fields["cancel"] == "user_stop"


def test_event_appends_desktop_log_without_stderr(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    diag.event("camera.ready", role="side")
    diag.event("camera.ready", role="front")
    assert not (tmp_path / "desktop.log").exists()
    lines = (tmp_path / "outputs" / "desktop.log").read_text(encoding="utf-8").splitlines()
    assert [_parse(line)["role"] for line in lines] == ["side", "front"]


def test_event_source_mode_writes_outputs_dir_without_touching_repo_root(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    custom_outputs = tmp_path / "nested" / "outputs"
    monkeypatch.setattr(paths, "outputs_dir", lambda: custom_outputs)
    diag.event("source.probe", ok=True)
    assert not (paths.repo_root() / "desktop.log").exists()
    lines = (custom_outputs / "desktop.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and _parse(lines[0])["event"] == "source.probe"


def test_event_frozen_writes_repo_root_desktop_log(monkeypatch, tmp_path):
    bundle = tmp_path / "bundle"
    (bundle / "models").mkdir(parents=True)
    local = tmp_path / "local"
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    diag.event("frozen.probe", ok=True)
    log_file = local / "VisionSanda" / "desktop.log"
    assert log_file.is_file()
    assert not (local / "VisionSanda" / "outputs" / "desktop.log").exists()
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and _parse(lines[0])["event"] == "frozen.probe"


def test_event_never_raises(monkeypatch):
    attempts: list[str] = []

    class Broken(io.StringIO):
        def write(self, text):
            attempts.append(text)
            raise OSError("disk full")

    monkeypatch.setattr(sys, "stderr", Broken())
    assert diag.event("finalize.state", stage="write") is None
    assert len(attempts) == 1
    assert "event=finalize.state" in attempts[0] and "stage=write" in attempts[0]


def test_event_handles_closed_stderr_and_debug_closed_stream_handler(monkeypatch, tmp_path):
    import logging

    closed = io.StringIO()
    closed.close()
    monkeypatch.setattr(sys, "stderr", closed)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)

    # 1) 非冻结源码态 stderr 已关闭时自动改写 <outputs_dir>/desktop.log，绝不写仓库根
    assert diag.event("probe.fallback", ok=True) is None
    assert not (tmp_path / "desktop.log").exists()
    lines = (tmp_path / "outputs" / "desktop.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and _parse(lines[0])["event"] == "probe.fallback"

    # 2) 连 desktop.log 也写入失败且根 Logger 挂有已关闭的 DEBUG StreamHandler 时，ValueError 不得逃逸
    bad_root = tmp_path / "blocked"
    (bad_root / "outputs" / "desktop.log").mkdir(parents=True)
    monkeypatch.setattr(paths, "repo_root", lambda: bad_root)
    handler = logging.StreamHandler(closed)
    handler.setLevel(logging.DEBUG)
    root_logger = logging.getLogger()
    old_level = root_logger.level
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.DEBUG)
    try:
        assert diag.event("probe.double_fail") is None
    finally:
        root_logger.removeHandler(handler)
        root_logger.setLevel(old_level)

    # 3) 不含 .closed 属性的极简自定义流对象也能正常写出，不因 AttributeError 丢事件
    written: list[str] = []

    class MinimalStream:
        def write(self, text: str) -> int:
            written.append(text)
            return len(text)

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stderr", MinimalStream())
    diag.event("probe.minimal", ok=True)
    assert len(written) == 1 and "event=probe.minimal" in written[0]
