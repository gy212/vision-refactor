"""按已确认的拳法事件生成预摆与收回护位窗口，不包含收拳路径。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from core.evaluation.motion_events import MotionEvent
from core.evaluation.phase_instances import PhaseInstance, phase_instance
from core.evaluation.stance_windows import select_settled_window

PREPARE_SECONDS = 0.4
RECOVERY_SETTLE_SECONDS = 0.8


def punch_detail_windows(
    times: np.ndarray,
    punches: list[MotionEvent],
    stable: list[np.ndarray],
    *,
    segment: str,
    phase_instances: list[PhaseInstance],
    preceding_ends: Sequence[int | None] | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """每次拳法出拳前0.4秒查预摆，收回后0.8秒内取收敛后的稳定护位中段。

    起点由该手前伸事件给出；有下一次出拳时不得跨入下一次准备或动作。
    组合拳中若提供同次前手结束帧上界，后手准备窗不得回退侵入前手区间；紧贴无空隙时不生成错位准备帧。
    没有及时稳定的护位就不生成窗口，由规则引擎报告证据不足。
    """
    prepare, recovered = [], []
    previous_end = -1
    for index, punch in enumerate(punches):
        start, end = punch.start, punch.end
        floor = max(previous_end + 1, int(np.searchsorted(times, times[start] - PREPARE_SECONDS)))
        if preceding_ends is not None and index < len(preceding_ends):
            bound = preceding_ends[index]
            if bound is not None:
                floor = max(floor, int(bound) + 1)
        prep_indices = np.arange(floor, start)
        if len(prep_indices):
            prepare.append(prep_indices)
            phase_instances.append(
                phase_instance(segment, "prepare", index + 1, prep_indices, times)
            )

        if punch.ending != "returned":
            previous_end = end
            continue
        deadline = times[end] + RECOVERY_SETTLE_SECONDS
        if index + 1 < len(punches):
            deadline = min(deadline, times[punches[index + 1].start] - PREPARE_SECONDS)
        candidates = [
            window for window in stable if window[0] >= end and times[window[-1]] <= deadline
        ]
        chosen = select_settled_window(candidates)
        if chosen is not None:
            recovered.append(chosen)
            phase_instances.append(phase_instance(segment, "recovered", index + 1, chosen, times))
        previous_end = end

    windows = {}
    for phase, parts in (("prepare", prepare), ("recovered", recovered)):
        if parts:
            windows[(segment, phase)] = np.unique(np.concatenate(parts))
    return windows
