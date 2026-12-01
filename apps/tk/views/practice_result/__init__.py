# -*- coding: utf-8 -*-
"""统一结果详情页（练习与考试共用）：导出结果面板、考试视图协议数据类与 Style A 令牌。"""

from apps.tk.views.practice_result.exam_view_types import (
    ExamActionTab,
    ExamReviewAction,
    ExamScoreBanner,
)
from apps.tk.views.practice_result.panel import FeedbackResultPanel
from apps.tk.views.practice_result.style import STYLE_A

__all__ = [
    "ExamActionTab",
    "ExamReviewAction",
    "ExamScoreBanner",
    "FeedbackResultPanel",
    "STYLE_A",
]
