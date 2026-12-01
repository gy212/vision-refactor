# -*- coding: utf-8 -*-
"""Excel 成绩汇总降级恢复：当旧目录缺少或损坏 ``exam_session.json`` 时逐行容错恢复台账行。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from core.workflows.exam.boundary import parse_finite_int
from core.workflows.exam.records import VALID_ROW_STATUSES, ExamCandidate, ExamResultRow


def _xlsx_cell(values: Sequence[Any], idx: Mapping[str, int], col: str) -> Any:
    pos = idx.get(col)
    if pos is None or pos < 0 or pos >= len(values):
        return None
    return values[pos]


def recover_rows_from_xlsx(xlsx_path: Path, warnings: list[str]) -> list[ExamResultRow]:
    """从 ``成绩汇总.xlsx`` 降级恢复考生台账行，单行异常隔离跳过并记录告警。"""
    if not xlsx_path.is_file():
        return []
    try:
        from openpyxl import load_workbook

        wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    except Exception as exc:
        warnings.append(f"成绩汇总 Excel 降级读取失败：{exc}")
        return []
    try:
        ws = wb[wb.sheetnames[0]]
        it = ws.iter_rows(values_only=True)
        headers = [str(v or "").strip() for v in next(it, ())]
        idx = {name: i for i, name in enumerate(headers) if name}
        if not {"序号", "学号", "姓名"} <= set(idx):
            return []
        recovered: list[ExamResultRow] = []
        for row_no, values in enumerate(it, start=2):
            if not values or all(v is None or str(v).strip() == "" for v in values):
                continue
            try:
                sid = str(_xlsx_cell(values, idx, "学号") or "").strip()
                name = str(_xlsx_cell(values, idx, "姓名") or "").strip()
                if not sid or not name:
                    continue
                order = parse_finite_int(_xlsx_cell(values, idx, "序号"), min_val=1)
                if order is None:
                    order = len(recovered) + 1
                cand = ExamCandidate(
                    order=order,
                    student_id=sid,
                    name=name,
                    class_name=str(_xlsx_cell(values, idx, "班级") or ""),
                    note=str(_xlsx_cell(values, idx, "备注") or ""),
                )
                status_val = str(_xlsx_cell(values, idx, "状态") or "pending")
                if status_val not in VALID_ROW_STATUSES:
                    status_val = "pending"
                pct = parse_finite_int(_xlsx_cell(values, idx, "综合分"), min_val=0, max_val=100)
                seg_id = str(_xlsx_cell(values, idx, "片段ID") or "")
                seg_dir = str(_xlsx_cell(values, idx, "录制目录") or "")
                attempt = parse_finite_int(_xlsx_cell(values, idx, "尝试次数"), min_val=1) or 1
                scoring_raw = _xlsx_cell(values, idx, "是否计分行")
                recovered.append(
                    ExamResultRow(
                        candidate=cand,
                        status=status_val,  # type: ignore[arg-type]
                        segment_id=seg_id or None,
                        segment_dir=seg_dir or None,
                        combined_percent=pct,
                        combined_score=(pct / 100.0) if pct is not None else None,
                        attempt_index=attempt,
                        is_scoring_row=(str(scoring_raw or "是") == "是")
                        if "是否计分行" in idx
                        else True,
                    )
                )
            except (ValueError, TypeError, OverflowError, IndexError) as exc:
                warnings.append(f"成绩汇总 Excel 第 {row_no} 行解析失败，已跳过：{exc}")
        return recovered
    except Exception as exc:
        warnings.append(f"成绩汇总 Excel 解析异常：{exc}")
        return []
    finally:
        wb.close()
