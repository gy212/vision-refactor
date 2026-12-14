"""VideoSource.iter_at / iter_frames_at / read_at 的游标复位、取消中断与帧索引契约测试。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from core.foundation.tasks import CancelToken, Cancelled
from core.media import iter_frames_at, open_video, read_frame_at
from core.media import video_source as vs_mod


def _write_brightness_video(path: Path, fourcc: str, frames: int = 8) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 30.0, (64, 48))
    assert writer.isOpened()
    for i in range(frames):
        writer.write(np.full((48, 64, 3), i * 25, dtype=np.uint8))
    writer.release()
    return path


def _baseline_frames(path: Path) -> list[np.ndarray]:
    with open_video(path) as src:
        return [frame.bgr.copy() for frame in src]


@pytest.mark.parametrize(("ext", "fourcc"), [("avi", "MJPG"), ("mp4", "mp4v")])
def test_iter_at_resets_cursor_across_repeated_calls_and_after_read_at(
    tmp_path: Path, ext: str, fourcc: str
):
    video = _write_brightness_video(tmp_path / f"seq.{ext}", fourcc)
    expected = _baseline_frames(video)

    with open_video(video) as src:
        first = list(src.iter_at([2]))
        assert len(first) == 1 and first[0][0] == 2
        assert np.array_equal(first[0][1], expected[2])
        assert src.frames_scanned == 3

        second = list(src.iter_at([1, 2]))
        assert [idx for idx, _ in second] == [1, 2]
        assert np.array_equal(second[0][1], expected[1])
        assert np.array_equal(second[1][1], expected[2])
        assert src.frames_scanned == 6

        # read_at（含成功取帧与越界读空）后再调用 iter_at 仍严格从第 0 帧起步
        single = src.read_at(5)
        assert single is not None and np.array_equal(single, expected[5])
        assert src.read_at(99) is None

        third = list(src.iter_at([0, 4]))
        assert [idx for idx, _ in third] == [0, 4]
        assert np.array_equal(third[0][1], expected[0])
        assert np.array_equal(third[1][1], expected[4])

    # 常规迭代耗尽后再调用 iter_at 也能可靠归零
    with open_video(video) as src:
        assert len(list(src)) == len(expected)
        reused = list(src.iter_at([1, 6]))
        assert [idx for idx, _ in reused] == [1, 6]
        assert np.array_equal(reused[0][1], expected[1])
        assert np.array_equal(reused[1][1], expected[6])


@pytest.mark.parametrize("bad_mode", ["set_false", "stale_pos"])
def test_iter_at_reopens_capture_when_rewind_seek_unreliable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_mode: str
):
    video = _write_brightness_video(tmp_path / "unreliable_seek.avi", "MJPG")
    expected = _baseline_frames(video)
    real_cap = vs_mod.cv2.VideoCapture
    open_count = 0

    class _FlakySeekCapture:
        def __init__(self, path: str) -> None:
            nonlocal open_count
            open_count += 1
            self._inner = real_cap(path)

        def set(self, prop: int, value: float) -> bool:
            if prop == cv2.CAP_PROP_POS_FRAMES and value == 0.0:
                if bad_mode == "set_false":
                    return False
                self._inner.set(prop, value)
                return True
            return self._inner.set(prop, value)

        def get(self, prop: int) -> float:
            if bad_mode == "stale_pos" and prop == cv2.CAP_PROP_POS_FRAMES:
                return 3.0 if open_count == 1 else 0.0
            return self._inner.get(prop)

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    monkeypatch.setattr(vs_mod.cv2, "VideoCapture", _FlakySeekCapture)
    with open_video(video) as src:
        first = list(src.iter_at([2]))
        assert len(first) == 1 and np.array_equal(first[0][1], expected[2])
        second = list(src.iter_at([0, 2]))
        assert [idx for idx, _ in second] == [0, 2]
        assert np.array_equal(second[0][1], expected[0])
        assert np.array_equal(second[1][1], expected[2])
    assert open_count >= 2


def test_iter_at_honors_cancel_token(tmp_path: Path):
    video = _write_brightness_video(tmp_path / "cancel.avi", "MJPG")

    pre_cancelled = CancelToken()
    pre_cancelled.cancel("before_start")
    with open_video(video, cancel=pre_cancelled) as src:
        with pytest.raises(Cancelled) as exc_info:
            list(src.iter_at([0, 2]))
        assert exc_info.value.reason == "before_start"

    mid_token = CancelToken()
    with open_video(video, cancel=mid_token) as src:
        stream = src.iter_at([0, 2, 5])
        idx, _ = next(stream)
        assert idx == 0
        mid_token.cancel("user_stop")
        with pytest.raises(Cancelled) as mid_exc:
            next(stream)
        assert mid_exc.value.reason == "user_stop"


@pytest.mark.parametrize(
    "bad_index",
    [True, False, np.bool_(True), np.bool_(False), 2.9, 2.0, float("inf"), "2", b"2", None],
)
def test_frame_apis_reject_non_integral_indices(tmp_path: Path, bad_index: object):
    video = _write_brightness_video(tmp_path / "types.avi", "MJPG", frames=4)

    with open_video(video) as src:
        with pytest.raises(TypeError):
            src.iter_at([bad_index])  # type: ignore[list-item]
        with pytest.raises(TypeError):
            src.read_at(bad_index)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        iter_frames_at(video, [bad_index])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        read_frame_at(video, bad_index)  # type: ignore[arg-type]


@pytest.mark.parametrize("neg_index", [-1, -5, np.int64(-3)])
def test_frame_apis_handle_negative_indices_without_clamping_to_zero(
    tmp_path: Path, neg_index: object
):
    video = _write_brightness_video(tmp_path / "neg.avi", "MJPG", frames=4)

    with open_video(video) as src:
        with pytest.raises(ValueError):
            src.iter_at([neg_index])  # type: ignore[list-item]
        assert src.read_at(neg_index) is None  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        iter_frames_at(video, [neg_index])  # type: ignore[list-item]
    assert read_frame_at(video, neg_index) is None  # type: ignore[arg-type]


def test_frame_apis_accept_valid_numpy_integral_and_empty_iter(tmp_path: Path):
    video = _write_brightness_video(tmp_path / "valid.avi", "MJPG", frames=5)
    expected = _baseline_frames(video)

    assert list(iter_frames_at(video, [])) == []
    got = list(iter_frames_at(video, [np.int64(3), 1, np.int64(3)]))
    assert [idx for idx, _ in got] == [1, 3]
    assert np.array_equal(got[0][1], expected[1])
    assert np.array_equal(got[1][1], expected[3])

    single = read_frame_at(video, np.int64(2))
    assert single is not None and np.array_equal(single, expected[2])


def test_iter_frames_at_honors_cancel_token(tmp_path: Path):
    video = _write_brightness_video(tmp_path / "iter_cancel.avi", "MJPG", frames=8)

    pre_cancelled = CancelToken()
    pre_cancelled.cancel("before_open")
    with pytest.raises(Cancelled) as pre_exc:
        list(iter_frames_at(video, [1, 3, 5], cancel=pre_cancelled))
    assert pre_exc.value.reason == "before_open"

    mid_token = CancelToken()
    stream = iter_frames_at(video, [0, 3, 6], cancel=mid_token)
    idx, _ = next(stream)
    assert idx == 0
    mid_token.cancel("mid_scan")
    with pytest.raises(Cancelled) as mid_exc:
        next(stream)
    assert mid_exc.value.reason == "mid_scan"
