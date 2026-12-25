# -*- coding: utf-8 -*-
"""模型清单、唯一就位判定与原子下载管理（供推理引擎与 UI「设置 → 模型管理」共用）。

为什么需要它
------------
打包成单文件 exe 后，模型文件不再随程序分发。用户首次使用前需要把模型文件放到
可执行文件同级的 ``models/`` 目录下（见 ``core.foundation.paths.models_dir()``）。
本模块集中维护：

- 每个自动下载模型的官方下载地址（MediaPipe 使用 Google 官方资产）。
- YOLO 档位的能力展示与手动安装边界。
- 模型在本地的目标路径与唯一「是否已安装」判据（非目录、非空文件）。
- 带超时、代理、进程内按目标路径互斥锁、0 字节与长度校验、进度回调、可中断的原子下载实现
  （通过 ``atomic_target`` 写唯一临时文件后原子替换，避免并发写冲突与损坏已有模型）。

约束
----
- 仅依赖标准库 + ``core.foundation``，不导入 mediapipe / cv2 等重依赖，便于 UI 早期加载与单测。
- 下载源固定使用官方直链；未显式传入 ``proxy`` 且未设置 ``VISION_MODEL_PROXY`` 时交由标准库读取
  ``HTTP_PROXY`` / ``HTTPS_PROXY`` / 系统代理并在无代理环境下直连，显式设 ``VISION_MODEL_PROXY=""``
  或传入 ``proxy=""`` 时强制禁用代理直连。
"""

from __future__ import annotations

import logging
import os
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable

from core.foundation.atomic_io import atomic_target
from core.foundation.paths import models_dir

_logger = logging.getLogger(__name__)
_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.Lock] = {}

# MediaPipe 官方模型资产基址。
_MP_BASE = "https://storage.googleapis.com/mediapipe-models"

# 进度回调签名：progress_cb(downloaded_bytes, total_bytes_or_None)。
ProgressCb = Callable[[int, int | None], None]


@dataclass(frozen=True)
class ModelSpec:
    """单个可下载模型的描述。

    - key:       稳定标识（用于 UI 选择 / 日志）。
    - filename:  落盘到 ``models/`` 下的文件名（与 ``core.pose.engine`` 加载时一致）。
    - url:       官方下载直链；不可自动下载档位可为空。
    - label:     UI 显示名。
    - approx_mb: 体积估计（仅用于 UI 提示，可为 None）。
    """

    key: str
    filename: str
    url: str
    label: str
    approx_mb: float | None = None
    category: str = "mediapipe"
    profile: str = ""
    downloadable: bool = True
    installed_supported: bool = True
    default_route_eligible: bool = True
    note: str = ""


MEDIAPIPE_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="pose_lite",
        filename="pose_landmarker_lite.task",
        url=f"{_MP_BASE}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
        label="人体姿态 - lite（轻量，最快）",
        approx_mb=5.5,
        profile="pose_lite",
    ),
    ModelSpec(
        key="pose_full",
        filename="pose_landmarker_full.task",
        url=f"{_MP_BASE}/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
        label="人体姿态 - full（默认，均衡）",
        approx_mb=9.0,
        profile="pose_full",
    ),
    ModelSpec(
        key="pose_heavy",
        filename="pose_landmarker_heavy.task",
        url=f"{_MP_BASE}/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
        label="人体姿态 - heavy（最准，最慢）",
        approx_mb=29.2,
        profile="pose_heavy",
    ),
    ModelSpec(
        key="hand",
        filename="hand_landmarker.task",
        url=f"{_MP_BASE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
        label="手部关键点 - hand_landmarker（V 手势 / 手部骨架）",
        approx_mb=7.5,
        profile="hand",
    ),
)

YOLO_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="yolo26n",
        filename="yolo26n-pose.pt",
        url="",
        label="YOLO26n pose（实时 body-only 预览档）",
        category="yolo",
        profile="yolo26n/s",
        downloadable=False,
        installed_supported=False,
        default_route_eligible=True,
        note="当前安装版 sidecar 不打包 YOLO runtime；仅显示能力状态，后续接入下载/依赖策略。",
    ),
    ModelSpec(
        key="yolo26s",
        filename="yolo26s-pose.pt",
        url="",
        label="YOLO26s pose（实时 body-only 预览档）",
        category="yolo",
        profile="yolo26n/s",
        downloadable=False,
        installed_supported=False,
        default_route_eligible=True,
        note="当前安装版 sidecar 不打包 YOLO runtime；仅显示能力状态，后续接入下载/依赖策略。",
    ),
    ModelSpec(
        key="yolo26l",
        filename="yolo26l-pose.pt",
        url="",
        label="YOLO26L pose（离线高质量 body-only 分析档）",
        category="yolo",
        profile="yolo26l",
        downloadable=False,
        installed_supported=False,
        default_route_eligible=True,
        note="当前安装版 sidecar 不打包 YOLO runtime；缺失时返回结构化下载/安装错误，不静默回退。",
    ),
    ModelSpec(
        key="yolo26x",
        filename="yolo26x-pose.pt",
        url="",
        label="YOLO26X pose（实验档，不进入默认路由）",
        category="yolo",
        profile="yolo26x",
        downloadable=False,
        installed_supported=False,
        default_route_eligible=False,
        note="实验档，不进入默认路由。",
    ),
)

MODEL_SPECS: tuple[ModelSpec, ...] = MEDIAPIPE_MODELS + YOLO_MODELS


def find_model_spec(
    key: str, *, specs: tuple[ModelSpec, ...] = MEDIAPIPE_MODELS
) -> ModelSpec | None:
    """按稳定模型键（如 ``pose_heavy``、``hand``）从清单查找 ``ModelSpec``，未找到返回 None。"""
    return next((spec for spec in specs if spec.key == key), None)


def pose_model_spec(variant: str) -> ModelSpec:
    """按姿态档位名（lite/full/heavy）解析唯一 ``ModelSpec``，未知档位立即报错。"""
    norm = (variant or "").strip().lower()
    spec = find_model_spec(f"pose_{norm}")
    if spec is None:
        raise ValueError(f"未知的 MediaPipe 姿态模型档位：{variant!r}（仅支持 lite/full/heavy）")
    return spec


def hand_model_spec() -> ModelSpec:
    """返回手部关键点模型声明。"""
    spec = find_model_spec("hand")
    if spec is None:
        raise RuntimeError("MEDIAPIPE_MODELS 缺少 hand 模型声明")
    return spec


def model_path(spec: ModelSpec, *, directory: Path | None = None) -> Path:
    """返回模型在本地 ``models/``（或指定目录）下的目标路径。"""
    base = models_dir() if directory is None else Path(directory)
    return base / spec.filename


def _is_nonempty_file(path: Path) -> bool:
    """模型就位的唯一判据：必须是普通文件且字节数大于 0（拒绝同名目录与空文件）。"""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _path_lock(dest: Path) -> threading.Lock:
    key = os.path.normcase(str(dest.resolve(strict=False)))
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock


def is_installed(spec: ModelSpec, *, directory: Path | None = None) -> bool:
    """模型是否已安装（普通文件存在且非空）。"""
    return _is_nonempty_file(model_path(spec, directory=directory))


def is_model_installed(key: str, *, directory: Path | None = None) -> bool:
    """按模型键查询 MediaPipe 模型是否已安装（可选指定自定义目录）。"""
    spec = find_model_spec(key)
    if spec is None:
        return False
    return is_installed(spec, directory=directory)


def installed_size_mb(spec: ModelSpec, *, directory: Path | None = None) -> float | None:
    """返回已安装模型的大小（MB）；未安装返回 None。"""
    p = model_path(spec, directory=directory)
    try:
        if p.is_file():
            size = p.stat().st_size
            if size > 0:
                return round(size / (1024 * 1024), 1)
    except OSError:
        return None
    return None


def _download_locked(
    spec: ModelSpec,
    dest: Path,
    *,
    progress_cb: ProgressCb | None,
    should_stop: Callable[[], bool] | None,
    chunk_size: int,
    timeout: float,
    proxy: str | None,
) -> Path:
    if not bool(spec.downloadable) or not spec.url:
        raise RuntimeError(f"{spec.key} 暂不支持自动下载；{spec.note or '请按文档手动安装模型。'}")
    if dest.is_dir():
        raise IsADirectoryError(f"模型目标路径是目录：{dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(spec.url, headers={"User-Agent": "vision-ui/1.0"})
    opener = _url_opener(proxy=proxy)
    with atomic_target(dest) as temporary:
        with opener.open(req, timeout=timeout) as resp:  # nosec - official model asset
            cl = resp.headers.get("Content-Length")
            cl_text = cl.strip() if isinstance(cl, str) else ""
            total = int(cl_text) if cl_text.isdigit() else None
            if total == 0:
                raise OSError(f"下载的模型文件为空：{dest}")
            downloaded = 0
            if progress_cb:
                progress_cb(0, total)
            with open(temporary, "wb") as fh:
                while True:
                    if should_stop is not None and should_stop():
                        raise InterruptedError("下载已取消")
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb:
                        progress_cb(downloaded, total)
            if total is not None and downloaded != total:
                raise OSError(f"下载不完整：期望 {total} 字节，实际 {downloaded} 字节")
            if downloaded <= 0:
                raise OSError(f"下载的模型文件为空：{dest}")
    return dest


def download_model(
    spec: ModelSpec,
    *,
    directory: Path | None = None,
    progress_cb: ProgressCb | None = None,
    should_stop: Callable[[], bool] | None = None,
    chunk_size: int = 64 * 1024,
    timeout: float = 30.0,
    proxy: str | None = None,
) -> Path:
    """下载单个模型到 ``models/``（或指定目录）。

    - 在按目标路径隔离的互斥锁内经 ``atomic_target`` 写唯一临时文件后原子替换，
      避免并发冲突与异常/0 字节空响应覆盖已有合法模型。
    - ``progress_cb(downloaded, total)``：total 可能为 None（服务器未返回 Content-Length）。
    - ``should_stop()`` 返回 True 时中断下载并清理临时文件，抛出 ``InterruptedError``。
    """
    dest = model_path(spec, directory=directory)
    with _path_lock(dest):
        return _download_locked(
            spec,
            dest,
            progress_cb=progress_cb,
            should_stop=should_stop,
            chunk_size=chunk_size,
            timeout=timeout,
            proxy=proxy,
        )


def ensure_model_installed(
    spec: ModelSpec,
    *,
    directory: Path | None = None,
    progress_cb: ProgressCb | None = None,
    should_stop: Callable[[], bool] | None = None,
    chunk_size: int = 64 * 1024,
    timeout: float = 30.0,
    proxy: str | None = None,
) -> Path:
    """确保模型已就位：若已有非空文件直接返回，否则加路径互斥锁二次校验后单次原子下载。"""
    dest = model_path(spec, directory=directory)
    if _is_nonempty_file(dest):
        return dest
    with _path_lock(dest):
        if _is_nonempty_file(dest):
            return dest
        _logger.info("正在下载模型至：%s", dest)
        return _download_locked(
            spec,
            dest,
            progress_cb=progress_cb,
            should_stop=should_stop,
            chunk_size=chunk_size,
            timeout=timeout,
            proxy=proxy,
        )


def model_download_proxy() -> str | None:
    """返回 ``VISION_MODEL_PROXY`` 环境变量（未设置返回 ``None``，设为空串或空白返回 ``""``）。"""
    value = os.environ.get("VISION_MODEL_PROXY")
    return None if value is None else value.strip()


def _url_opener(*, proxy: str | None) -> urllib.request.OpenerDirector:
    proxy_value = model_download_proxy() if proxy is None else proxy.strip()
    if proxy_value is None:
        return urllib.request.build_opener()
    if proxy_value:
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_value, "https": proxy_value})
        )
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))
