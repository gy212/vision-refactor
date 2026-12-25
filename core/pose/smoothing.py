# -*- coding: utf-8 -*-
"""预览专用骨架平滑（One Euro 滤波）。

只作用于**实时预览绘制**，绝不回流 raw 序列 / 模板匹配 / 规则评分 / tech_eval / golden。
设计约束（与项目硬规则对齐）：

- 滤波器持有跨帧状态，因此只能在「按帧序重排后的单线程边界」调用，不能塞进 ``annotate()``，
  更不能塞进并行 worker（每个 worker 只看到乱序帧子集，状态会被污染）。
- 只平滑 ``visibility >= vis_thr`` 的**有效点**；低于阈值的点原样透传（draw 本就跳过低可见点），
  **不 hold、不补点、不改写 visibility**——缺失点不得伪造成有效点。
- 点从无效→重新有效时重置该点滤波器，避免用 gap 前的陈旧状态外推。

One Euro 比固定 EMA 更适合动作识别：静止时强平滑，快速动作（出拳/踢腿）时自动放松，
减少峰值被抹平与拖影。参数 ``beta`` 是控制快动作拖影的主旋钮。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SmoothedLandmark:
    """平滑后关键点；属性与 MediaPipe ``NormalizedLandmark`` 对齐（``.x/.y/.z/.visibility``），
    供 ``visibility`` / ``classify_pose_actions`` / ``draw_skeleton`` 透明消费。"""

    x: float
    y: float
    z: float
    visibility: float


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class PreviewLandmarkSmoother:
    """对 pose 关键点做 One Euro 平滑，**仅供预览绘制**。

    用法（单线程重排出口）::

        smoother = PreviewLandmarkSmoother()
        smoothed = smoother.feed(pose_landmarks, timestamp_ms=ts)  # 喂 raw，拿平滑后的点
        # 用 smoothed 绘制；raw pose_landmarks 仍用于评分/序列，互不影响

    v1 只平滑 33 个 pose 点（索引稳定）。hands 不在此处理。
    """

    # ponytail: 初值，现场调 beta 控出拳拖影；min_cutoff 调静止抖动。单位：cutoff=Hz、dt=秒。
    # beta 需 ~1–2 量级才在出拳时真正抬高 cutoff 跟手；<0.1 退化成固定 min_cutoff 强平滑（~5 帧可见滞后）。
    def __init__(
        self,
        *,
        min_cutoff: float = 1.0,
        beta: float = 2.0,
        d_cutoff: float = 1.0,
        vis_thr: float = 0.3,  # ponytail: 对齐 draw_skeleton 的 0.3 绘制门限——画什么就平滑什么
        num_points: int = 33,
    ) -> None:
        self._min_cutoff = float(min_cutoff)
        self._beta = float(beta)
        self._d_cutoff = float(d_cutoff)
        self.vis_thr = float(vis_thr)
        self._n = int(num_points)
        self._x_hat = np.zeros((self._n, 3), dtype=np.float64)
        self._dx_hat = np.zeros((self._n, 3), dtype=np.float64)
        self._init = np.zeros((self._n,), dtype=bool)
        self._all_init = False
        self._prev_ms: float | None = None

    def reset(self) -> None:
        self._x_hat.fill(0.0)
        self._dx_hat.fill(0.0)
        self._init.fill(False)
        self._all_init = False
        self._prev_ms = None

    def _filter_step(
        self, x: np.ndarray, x_prev: np.ndarray, dx_prev: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        dx = (x - x_prev) / dt
        a_d = _alpha(self._d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * dx_prev
        cutoff = self._min_cutoff + self._beta * np.abs(dx_hat)
        tau = 1.0 / (2.0 * math.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)
        x_hat = a * x + (1.0 - a) * x_prev
        return x_hat, dx_hat

    def feed(self, pose_landmarks, *, timestamp_ms: float | int | None):
        """喂入一帧 raw landmarks，返回平滑后的列表（与输入等长）。

        - ``pose_landmarks is None``（整体丢失）→ 重置全部状态并返回 None。
        - 有效点（``visibility >= vis_thr``）→ 平滑 x/y/z，返回 :class:`SmoothedLandmark`。
        - 低可见点 → 原样透传 raw 对象（不改 visibility、不补点），并重置该点滤波器状态。
        """
        if pose_landmarks is None:
            self.reset()
            return None

        prev = self._prev_ms
        self._prev_ms = float(timestamp_ms) if timestamp_ms is not None else None
        if prev is None or timestamp_ms is None:
            dt = 1.0 / 30.0
        else:
            dt = (float(timestamp_ms) - prev) / 1000.0
            if dt <= 0.0:
                dt = 1e-3  # ponytail: clamp 非单调/重复时间戳；One Euro 需 dt>0

        raw_list = (
            pose_landmarks if isinstance(pose_landmarks, (list, tuple)) else list(pose_landmarks)
        )
        m = min(len(raw_list), self._n)
        if m == 0:
            return list(raw_list)

        vis_thr = self.vis_thr
        vis_vals = [float(getattr(raw_list[i], "visibility", 1.0)) for i in range(m)]
        all_vis = all(v >= vis_thr for v in vis_vals)

        if all_vis and m == self._n and self._all_init:
            x = np.array(
                [(lm.x, lm.y, getattr(lm, "z", 0.0)) for lm in raw_list[:m]],
                dtype=np.float64,
            )
            x_hat, dx_hat = self._filter_step(x, self._x_hat, self._dx_hat, dt)
            self._x_hat = x_hat
            self._dx_hat = dx_hat
            out = [
                SmoothedLandmark(sx, sy, sz, v) for (sx, sy, sz), v in zip(x_hat.tolist(), vis_vals)
            ]
            if len(raw_list) > m:
                out.extend(raw_list[m:])
            return out

        out = list(raw_list)
        vis_arr = np.asarray(vis_vals, dtype=np.float64)
        visible = vis_arr >= vis_thr
        inv_idx = np.flatnonzero(~visible)
        if inv_idx.size > 0:
            self._init[inv_idx] = False
            self._x_hat[inv_idx] = 0.0
            self._dx_hat[inv_idx] = 0.0
            self._all_init = False

        vis_idx = np.flatnonzero(visible)
        if vis_idx.size == 0:
            return out

        vis_py = vis_idx.tolist()
        xyz = np.array(
            [(raw_list[i].x, raw_list[i].y, getattr(raw_list[i], "z", 0.0)) for i in vis_py],
            dtype=np.float64,
        )
        is_init = self._init[vis_idx]
        first = ~is_init
        if first.any():
            f_idx = vis_idx[first]
            self._x_hat[f_idx] = xyz[first]
            self._dx_hat[f_idx] = 0.0
            self._init[f_idx] = True
        if is_init.any():
            c_idx = vis_idx[is_init]
            x_hat, dx_hat = self._filter_step(
                xyz[is_init], self._x_hat[c_idx], self._dx_hat[c_idx], dt
            )
            self._x_hat[c_idx] = x_hat
            self._dx_hat[c_idx] = dx_hat

        self._all_init = bool(self._init.all())
        for idx, (sx, sy, sz) in zip(vis_py, self._x_hat[vis_idx].tolist()):
            out[idx] = SmoothedLandmark(sx, sy, sz, vis_vals[idx])
        return out
