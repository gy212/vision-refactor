# -*- coding: utf-8 -*-
"""规则的声明结构：``RuleSpec``（一条规则）、``RuleProfile``（一套规则目录）、判定上下文、聚合方式与结构化结论（设计文档 §7.2）。

唯一的规则目录 ``sanda_v5``（D-3）用 ``PhaseVerdict``：在 ``RuleContext`` 给出的相位窗口里取帧，以起始护位为基线逐帧测量，
单视角结论为 ``violation``/``pass``/``unable``；练习正侧融合后的 ``candidate``/``not_observed``
由 ``evaluation/practice.py`` 写入检查项。``unable`` 带结构化原因 ``skip_reason``（后端缺点、有效帧不足、未找到阶段），
下游判断只读结构化字段（YOLO 迁移 S4 / Issue #11）。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

RuleState = Literal["pass", "violation", "not_observed", "unable", "candidate"]
SkipReason = Literal["missing_landmarks", "insufficient_valid_frames", "phase_not_found"]

RULE_STATE_PASS: RuleState = "pass"
RULE_STATE_VIOLATION: RuleState = "violation"
RULE_STATE_NOT_OBSERVED: RuleState = "not_observed"
RULE_STATE_UNABLE: RuleState = "unable"
RULE_STATE_CANDIDATE: RuleState = "candidate"

SKIP_MISSING_LANDMARKS: SkipReason = "missing_landmarks"
SKIP_INSUFFICIENT_VALID_FRAMES: SkipReason = "insufficient_valid_frames"
SKIP_PHASE_NOT_FOUND: SkipReason = "phase_not_found"


@dataclass(frozen=True)
class RuleContext:
    """一次判定的上下文：视角、动作、左右式、相位窗口与基线。

    ``phase_windows`` 以 ``"segment:phase"`` 为键给出序列帧下标；``baseline`` 是起始护位的帧下标；
    ``params`` 是阈值配置（``FeedbackConfig``）；``paired_torso`` 是本视角时间轴上
    同步双机位的肩线投影比与有效掩码，单路入口不提供；``phase_coverage``
    保存唯一来源每次阶段在各机位的实际时间覆盖，缺失实例不得用其余次数代替。
    """

    view: str
    action: str
    stance: str = ""
    phase_windows: Mapping[str, np.ndarray] = field(default_factory=dict)
    baseline: np.ndarray | None = None
    params: Any = None
    paired_torso: tuple[np.ndarray, np.ndarray] | None = None
    # 真实阶段实例：scope -> ((已检测次数, 序列帧下标), ...)，仅用于保留证据来源。
    phase_instances: Mapping[str, tuple[tuple[int, np.ndarray], ...]] = field(default_factory=dict)
    phase_coverage: Mapping[str, dict] = field(default_factory=dict)
    # 单项测量记录实际失败步骤，由规则引擎为每次调用单独创建。
    measurement_issues: list[str] = field(default_factory=list)
    times: np.ndarray | None = None
    event_details: tuple[dict, ...] = ()
    combo_pairs: tuple[dict, ...] = ()
    repetitions: tuple[dict, ...] = ()


# 相位判定：输入窗口内关键点与掩码、基线关键点与掩码、上下文，返回 (问题帧, 有效帧, {测量名: (逐帧值, 单位)})。
PhaseCheck = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray, RuleContext],
    tuple[np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, str]]],
]


@dataclass(frozen=True)
class PhaseVerdict:
    """相位窗口内的单视角判定。

    窗口短于 ``min_valid`` 帧为未找到阶段；有效帧少于 ``min_valid`` 或占比低于 ``valid_ratio`` 为 ``unable``；
    问题帧占有效帧比例 ≥ ``trigger_ratio`` 为 ``violation``。``absence=True`` 的项（"未做某动作"）
    在无次分组时需整窗有效帧全部有问题才算 ``violation``，在存在逐次重复切片时任一次有效帧全都有问题即算 ``violation``。
    ``per_instance=True`` 的按次标量项按每次重复切片独立校核有效帧门槛与违规比例：任一次有效且违规则判 ``violation``，
    无违规但存在任一次有效帧不足时退回 ``unable``，禁止其余正常次数跨次稀释遮挡伪造通过。
    ``settled_tail`` 为 ``(0, 1]`` 比例时按定型尾窗收敛聚合：全窗有效帧仍须满足准入门槛，但违规占比仅统计
    有效帧末尾 ``settled_tail`` 区间（至少 ``min_valid`` 帧），避免动作/站姿收敛前过渡帧触发抢判。
    """

    min_valid: int
    valid_ratio: float
    trigger_ratio: float
    absence: bool = False
    per_instance: bool = False
    settled_tail: float | None = None


@dataclass(frozen=True)
class RuleSpec:
    code: str
    title: str
    check: PhaseCheck
    required: tuple[
        int, ...
    ]  # 所需关键点（BlazePose33），声明能力契约与缺点判定；须与 check 内的取点一致
    view: Literal["front", "side", "any"]
    scope: str  # 相位窗口 "segment:phase"
    aggregation: PhaseVerdict
    authorization: Literal["scored", "candidate"] = "scored"
    source: str = ""  # 依据：文档与行号
    strategy: str = ""  # 实际测量与判法的命名策略，随保存结果留存
    highlight_joints: tuple[int, ...] = ()  # 本检查的被测部位和必要参照点
    required_views: tuple[str, ...] = ()  # 公式的原始数据依赖；空元组表示当前观察面
    evidence_joints_by_view: Mapping[str, tuple[int, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class RuleProfile:
    name: str
    rules: tuple[RuleSpec, ...]


@dataclass(frozen=True)
class RuleEvidence:
    """一张证据在阶段实例内的来源；同帧可以分别属于相邻两次动作。"""

    frame: int
    repetition: int | None = None
    purpose: Literal["violation", "observation", "diagnostic"] = "observation"
    representative: bool = False


@dataclass(frozen=True)
class RuleOutcome:
    """一条规则在一路视角上的结论；``detail`` 保存停用或共享阶段不完整的具体原因。"""

    spec: RuleSpec
    state: RuleState
    skip_reason: SkipReason | None
    violation_ratio: float
    valid_frames: int
    total_frames: int
    detail: str = ""
    missing_landmarks: tuple[str, ...] = ()
    # 证据帧（序列帧下标，首/中/末代表帧）与测量值摘要（名称、单位、中位数、最小、最大及实测依据）。
    evidence_frames: tuple[int, ...] = ()
    measurements: tuple[dict, ...] = ()
    evidence_instances: tuple[RuleEvidence, ...] = ()
    verdict_mode: str = "frame_ratio"
    trigger_ratio: float = 0.0
    settled_frames: int | None = None
    instances: tuple[dict, ...] = ()
