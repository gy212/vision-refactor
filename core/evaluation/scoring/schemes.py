# -*- coding: utf-8 -*-
"""计分方案登记：任何入口按名字选用现存的三种正式计分方案（设计文档 §7.6，D-4）。

| 方案 | 算法 | 使用者 |
|---|---|---|
| ``EXAM_POOL`` | 按配置显式绑定动作与模板，支持规则扣分/混合加权/纯模板相似度、左右式镜像与多动作切片 | Tk 考试与普通双摄录后自动比对；``services.score_segment`` 离线复算 |
| ``DUAL_STREAM`` | 正侧两路各自多次匹配，规则只报告不扣分 | ``batch_dual_compare --paired``（研究用） |
| ``DUAL_TEMPLATE`` | 单视频按视角自动切分后做双模板比对，规则只报告不扣分 | ``batch_dual_compare``（非 paired）、golden、离线剖析 |

D-4 未决：三种方案并存，batch 参数不变（``--paired`` 用 ``DUAL_STREAM``，非 paired 用 ``DUAL_TEMPLATE``，
不加 ``--scheme``）；建议的 ``--scheme exam_pool`` 等批准后单独提 PR。
CompareWindow 与 ``match_template`` CLI 直接用 ``match_templates``，不属于这三种方案。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scheme:
    name: str
    summary: str


EXAM_POOL = Scheme(
    "exam_pool",
    "按动作与模板显式评分，支持规则扣分、混合加权与左右式镜像匹配",
)
DUAL_STREAM = Scheme("dual_stream", "正侧两路各自多次匹配，规则只报告不扣分")
DUAL_TEMPLATE = Scheme("dual_template", "单视频按视角切分后双模板比对，规则只报告不扣分")
SCHEMES = {s.name: s for s in (EXAM_POOL, DUAL_STREAM, DUAL_TEMPLATE)}


def scheme(name: str) -> Scheme:
    try:
        return SCHEMES[name]
    except KeyError:
        raise ValueError(f"未知的计分方案 {name!r}，可选：{', '.join(SCHEMES)}") from None
