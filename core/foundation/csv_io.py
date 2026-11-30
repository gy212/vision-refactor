# -*- coding: utf-8 -*-
"""通用 UTF-8-SIG 字典列表 CSV 写出的唯一实现（供 batch 与 analysis 跨入口共用）。"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal


def write_dict_csv(
    path: Path | str,
    rows: Iterable[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
    *,
    extrasaction: Literal["raise", "ignore"] = "raise",
) -> None:
    """将字典行写为 UTF-8-SIG（Excel 可直接打开）CSV。

    - 自动创建缺失的父目录。
    - ``fieldnames is None`` 时按首次出现顺序合并全部行的键；若 ``rows`` 为空则不写出无表头空文件。
    - 显式传入 ``fieldnames`` 时即使 ``rows`` 为空也会写出带 UTF-8-SIG BOM 的表头。
    - 默认 ``extrasaction="raise"`` 严格暴露字段名拼写错误；需要投影子集列时显式传 ``"ignore"``。
    """
    if isinstance(fieldnames, (str, bytes)):
        raise TypeError("fieldnames 必须为列名序列（如 Sequence[str]），不能直接传字符串")
    row_list = list(rows)
    if fieldnames is None:
        if not row_list:
            return
        cols: list[str] = []
        seen: set[str] = set()
        for row in row_list:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    cols.append(key)
    else:
        cols = list(fieldnames)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction=extrasaction)
        writer.writeheader()
        writer.writerows(row_list)
