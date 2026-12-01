# -*- coding: utf-8 -*-
"""正侧视角权重表：类型、校验与归一化（设计文档 §3 第 41 项）。

练习证据融合（``FeedbackConfig.front_weights``）与考试 ``view="any"`` 检查项正侧融合共用这里的权重读取，
均按检查项基础权重与有效帧比例计算支持度。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Literal

ViewWeights = Mapping[str, float]  # {"front": w, "side": w}
FrontWeightTable = Mapping[
    str, Mapping[str, float]
]  # 动作族 → {"default": w, 检查项: w}；值为正面权重
FAMILIES = ("stance", "straight", "hook", "kick")


@dataclass(frozen=True)
class WeightedSupportResult:
    """正侧加权支持度三态融合输出：``decision`` 为 ``'violation' | 'pass' | 'unable'``。"""

    decision: Literal["violation", "pass", "unable"]
    effective_weights: dict[str, float]
    support: float | None
    zero_weight: bool = False


def fuse_weighted_support(
    observations: Mapping[str, tuple[bool, float]],
    threshold: float,
) -> WeightedSupportResult:
    """练习与考试共用的正侧加权支持度三态融合纯函数。

    ``observations`` 为 ``{view: (是否触发违规/疑问, 基础权重 * 有效帧比例)}``；
    ``threshold`` 为支持度判定阈值（须满足 ``0.5 < threshold <= 1.0``）。
    """
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or not 0.5 < float(threshold) <= 1.0
    ):
        raise ValueError(f"融合支持阈值必须大于 0.5 且不超过 1.0，当前为 {threshold!r}")
    thr = float(threshold)
    cleaned: dict[str, tuple[bool, float]] = {}
    for view, (issue, raw_weight) in observations.items():
        if (
            isinstance(raw_weight, bool)
            or not isinstance(raw_weight, (int, float))
            or not math.isfinite(float(raw_weight))
            or float(raw_weight) < 0.0
        ):
            raise ValueError(f"视角 {view!r} 的有效权重必须为非负有限数字，当前为 {raw_weight!r}")
        cleaned[str(view)] = (bool(issue), float(raw_weight))

    total = sum(weight for _issue, weight in cleaned.values())
    if total <= 0.0:
        return WeightedSupportResult(
            decision="unable", effective_weights={}, support=None, zero_weight=True
        )
    effective = {view: weight / total for view, (_issue, weight) in cleaned.items()}
    support = float(
        sum(effective[view] * (1.0 if issue else 0.0) for view, (issue, _weight) in cleaned.items())
    )
    if support >= thr - 1e-9:
        decision: Literal["violation", "pass", "unable"] = "violation"
    elif support <= 1.0 - thr + 1e-9:
        decision = "pass"
    else:
        decision = "unable"
    return WeightedSupportResult(
        decision=decision,
        effective_weights=effective,
        support=support,
        zero_weight=False,
    )


def normalized_pair(weights: ViewWeights) -> tuple[float, float] | None:
    """``{"front", "side"}`` 归一成和为 1 的 ``(正面, 侧面)``；两者之和不为正时为 None（不合并）。"""
    w_front = float(weights.get("front", 0.0))
    w_side = float(weights.get("side", 0.0))
    total = w_front + w_side
    if total <= 0:
        return None
    return w_front / total, w_side / total


def family_of(segment: str) -> str:
    """练习动作段所属的权重族：实战式、踢腿/垫步、摆拳、其余按直拳。"""
    if segment == "stance":
        return "stance"
    if segment == "pad_step" or "kick" in segment:
        return "kick"
    return "hook" if "hook" in segment else "straight"


def check_front_weights(table, known_codes) -> None:
    """练习的正面权重表：四个动作族齐全，每族有 ``default`` 且只用已知检查项，值在 (0, 1) 内（侧面 = 1 - 正面）。"""
    if not isinstance(table, dict) or set(table) != set(FAMILIES):
        raise ValueError("视角权重必须包含 stance/straight/hook/kick 四类")
    for weights in table.values():
        if (
            not isinstance(weights, dict)
            or "default" not in weights
            or set(weights) - {"default", *known_codes}
        ):
            raise ValueError("视角权重必须包含default且使用已知检查项名称")
        if any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or not 0 < v < 1
            for v in weights.values()
        ):
            raise ValueError("双视角的正面权重必须大于0且小于1，侧面权重为1减正面权重")


def practice_view_weights(
    code: str, segment: str, table: FrontWeightTable, primary_view: Mapping[str, str]
) -> dict[str, float]:
    """练习检查项的正侧权重：只适用单视角公式的项为 1/0，其余取动作族里该项（缺省 ``default``）的正面权重。"""
    if code in primary_view:
        return {view: float(view == primary_view[code]) for view in ("front", "side")}
    weights = table[family_of(segment)]
    front = weights.get(code, weights["default"])
    return {"front": front, "side": 1 - front}
