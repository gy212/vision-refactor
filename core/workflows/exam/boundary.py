# -*- coding: utf-8 -*-
"""考试持久化边界校验与路径重定位：安全解析外部数值/容器（排 bool/NaN/Inf/裸字符串）及迁移目录重定位。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
from pathlib import Path
from typing import Any

from core.evaluation import unit_score_to_percent
from core.media.segment_layout import SegmentLayout

_SESSION_CONFIG_KEYS: tuple[str, ...] = (
    "post_call_guard_s",
    "inter_student_gap_s",
    "enter_stable_s",
    "empty_hold_s",
    "min_record_s",
)


def parse_finite_float(
    value: Any,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    allow_str: bool = True,
) -> float | None:
    """将外部值解析为有限浮点数；拒绝 ``bool``、``NaN``、``Infinity`` 及越界值。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    elif allow_str and isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            num = float(text)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(num):
        return None
    if min_val is not None and num < min_val:
        return None
    if max_val is not None and num > max_val:
        return None
    return num


def parse_finite_int(
    value: Any,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
    allow_str: bool = True,
) -> int | None:
    """将外部值解析为有限整数；拒绝 ``bool``、``NaN``、``Infinity``、非整数小数及越界值。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        num = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        num = int(value)
    elif allow_str and isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            num = int(text)
        except ValueError:
            try:
                fval = float(text)
            except ValueError:
                return None
            if not math.isfinite(fval) or not fval.is_integer():
                return None
            num = int(fval)
    else:
        return None
    if min_val is not None and num < min_val:
        return None
    if max_val is not None and num > max_val:
        return None
    return num


def parse_unit_score(value: Any) -> float | None:
    """将外部单位制分数解析为 ``[0.0, 1.0]`` 有限浮点数。"""
    return parse_finite_float(value, min_val=0.0, max_val=1.0)


def parse_exam_score_pair(
    raw_score: Any,
    raw_percent: Any,
    *,
    label: str,
    warnings: list[str] | None = None,
) -> tuple[float | None, int | None]:
    """按 ``[0.0, 1.0]`` 与 ``[0, 100]`` 域边界解析综合分与百分制分，越界或非法值置空并记告警。"""
    comb = parse_unit_score(raw_score)
    pct = parse_finite_int(raw_percent, min_val=0, max_val=100)
    if raw_score is not None and comb is None and warnings is not None:
        warnings.append(f"{label} combined_score 无效或越界（{raw_score!r}），已忽略")
    if raw_percent is not None and pct is None and warnings is not None:
        warnings.append(f"{label} combined_percent 无效或越界（{raw_percent!r}），已忽略")
    return comb, pct


def merge_unique_warnings(existing: Iterable[str], extras: Iterable[str]) -> list[str]:
    """按出现顺序去重合并非空告警文本。"""
    out = list(existing)
    for msg in extras:
        text = str(msg or "").strip()
        if text and text not in out:
            out.append(text)
    return out


def collect_similarity_warnings(
    scoring_dict: Mapping[str, Any],
    existing: Iterable[str] = (),
) -> list[str]:
    """提取并去重合并 ``exam_scoring`` 中的模板不可用说明、对齐冲突与单视角备注。"""
    extras = (
        str(scoring_dict.get(k) or "").strip()
        for k in ("similarity_unavailable_reason", "similarity_note", "alignment_note")
    )
    return merge_unique_warnings(existing, extras)


def resolve_exam_score_pair(
    raw_score: Any,
    raw_percent: Any,
    *,
    label: str,
    allow_unavailable: bool,
    derive_percent: bool = True,
    warnings: list[str] | None = None,
) -> tuple[float | None, int | None, bool]:
    """解析并补齐综合分对，返回 ``(comb, pct, accepted)``；缺分且非显式不可用时拒收并记告警。"""
    comb, pct = parse_exam_score_pair(raw_score, raw_percent, label=label, warnings=warnings)
    if comb is None and pct is None:
        if raw_score is None and raw_percent is None and allow_unavailable:
            return None, None, True
        if warnings is not None:
            warnings.append(f"{label} 缺少有效的综合成绩，已拒绝改写为 completed")
        return None, None, False
    if comb is None and pct is not None:
        comb = float(pct) / 100.0
    elif derive_percent and pct is None and comb is not None:
        pct = unit_score_to_percent(comb)
    return comb, pct, True


def is_explicit_unavailable_exam_scoring(scoring_dict: Mapping[str, Any]) -> bool:
    """严格校验 ``exam_scoring`` 是否为合法的显式无分记录（仅允许 ``template_only`` 且各字段一致）。"""
    if str(scoring_dict.get("scoring_mode") or "").strip() != "template_only":
        return False
    if scoring_dict.get("similarity_unavailable") is not True:
        return False
    if "combined_score" not in scoring_dict or scoring_dict["combined_score"] is not None:
        return False
    if "combined_percent" not in scoring_dict or scoring_dict["combined_percent"] is not None:
        return False
    actions = safe_seq(scoring_dict.get("actions"))
    if not actions:
        return False
    top_reason = str(
        scoring_dict.get("similarity_unavailable_reason")
        or scoring_dict.get("alignment_note")
        or ""
    ).strip()
    act_reasons: list[str] = []
    for item in actions:
        if not isinstance(item, Mapping):
            return False
        if "final_score" not in item or item["final_score"] is not None:
            return False
        if item.get("similarity_score") is not None or item.get("score") is not None:
            return False
        if item.get("similarity_unavailable") is not True and item.get("available") is not False:
            return False
        r = str(
            item.get("similarity_unavailable_reason")
            or item.get("unavailable_reason")
            or item.get("alignment_note")
            or ""
        ).strip()
        if r:
            act_reasons.append(r)
    return bool(top_reason or act_reasons)


def resolve_exam_scoring_pair(
    scoring_dict: Mapping[str, Any],
    *,
    label: str,
    warnings: list[str] | None = None,
) -> tuple[float | None, int | None, bool]:
    """按显式无分契约校验 ``exam_scoring`` 载荷中的 ``(combined_score, combined_percent)``。"""
    return resolve_exam_score_pair(
        scoring_dict.get("combined_score"),
        scoring_dict.get("combined_percent"),
        label=label,
        allow_unavailable=is_explicit_unavailable_exam_scoring(scoring_dict),
        warnings=warnings,
    )


def is_explicit_unavailable_actions(result: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """无 ``exam_scoring`` 时严格校验 ``result`` 显式空分键与全部 ``action_scores`` 不可用状态及原因。"""
    if "combined_score" not in result or result["combined_score"] is not None:
        return False, []
    if "combined_percent" not in result or result["combined_percent"] is not None:
        return False, []
    items = safe_seq(result.get("action_scores"))
    if not items:
        return False, []
    reasons: list[str] = []
    for item in items:
        if not isinstance(item, Mapping):
            return False, []
        align = item.get("dual_alignment")
        align_unres = isinstance(align, Mapping) and align.get("same_instance") is False
        if "score" not in item or (item["score"] is not None and not align_unres):
            return False, []
        explicit = (
            item.get("available") is False
            or item.get("similarity_unavailable") is True
            or align_unres
        )
        reason = str(
            item.get("unavailable_reason")
            or item.get("similarity_unavailable_reason")
            or (item.get("alignment_note") if align_unres else "")
            or ""
        ).strip()
        if not explicit or not reason:
            return False, []
        if reason not in reasons:
            reasons.append(reason)
    return True, reasons


def extract_action_scores(
    raw_actions: Any,
    *,
    action_labels: Mapping[str, str] | None = None,
    score_key: str = "score",
) -> dict[str, float]:
    """提取 ``[0.0, 1.0]`` 动作子分映射，过滤空动作键与无效分值。"""
    out: dict[str, float] = {}
    if isinstance(raw_actions, Mapping):
        for k, v in raw_actions.items():
            key = str(k).strip()
            score_val = parse_unit_score(v)
            if key and score_val is not None:
                out[key] = score_val
        return out
    for item in safe_seq(raw_actions):
        if not isinstance(item, Mapping):
            continue
        if action_labels is not None:
            act_id = str(item.get("action") or "")
            label = str(item.get("action_label") or action_labels.get(act_id, "")).strip()
        else:
            label = str(item.get("name") or "").strip()
        score_val = parse_unit_score(item.get(score_key))
        if label and score_val is not None:
            out[label] = score_val
    return out


def safe_seq(value: Any) -> list[Any]:
    """仅解包真实列表/元组/非字符串序列；拒绝裸字符串、字节串、映射与标量。"""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, Mapping)):
        return list(value)
    return []


def safe_seq_checked(
    value: Any,
    *,
    field_name: str,
    warnings: list[str] | None = None,
) -> tuple[list[Any], bool]:
    """校验容器字段为序列，非法容器记录告警并返回 ``([], False)``。"""
    if value is None:
        return [], True
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, Mapping)):
        return list(value), True
    if warnings is not None:
        warnings.append(f"{field_name} 字段格式无效，已忽略")
    return [], False


def require_nonneg_float(value: Any, label: str, *, max_val: float | None = None) -> float:
    """要求外部数值为有限非负浮点数；非法时抛出 ``ValueError``。"""
    parsed = parse_finite_float(value, min_val=0.0, max_val=max_val)
    if parsed is None:
        raise ValueError(f"{label} 必须为有效的非负有限数字：{value!r}")
    return parsed


def require_str_seq(raw: Any, label: str) -> list[str]:
    """要求外部容器为非字符串的可迭代序列并提取非空字符串列表。"""
    if raw is None:
        return []
    if isinstance(raw, (str, bytes, bytearray, Mapping)) or not isinstance(raw, Iterable):
        raise TypeError(f"{label} 必须为字符串序列")
    return [str(item).strip() for item in raw if str(item).strip()]


def sanitize_session_config(
    raw: Any,
    *,
    warnings: list[str] | None = None,
) -> dict[str, float]:
    """清洗持久化中的 ``session_config`` 字典，仅保留有限非负节拍参数并告警丢弃非法字段。"""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        if warnings is not None:
            warnings.append("session_config 格式无效，已忽略")
        return {}
    cleaned: dict[str, float] = {}
    for key in _SESSION_CONFIG_KEYS:
        if key not in raw:
            continue
        parsed = parse_finite_float(raw.get(key), min_val=0.0)
        if parsed is None:
            if warnings is not None:
                warnings.append(f"session_config.{key} 无效（{raw.get(key)!r}），已忽略")
        else:
            cleaned[key] = parsed
    return cleaned


def parse_session_config(
    raw: Any,
    defaults: Mapping[str, float],
    *,
    warnings: list[str] | None = None,
) -> dict[str, float]:
    """校验并清洗 ``session_config`` 定时参数，非法值回退默认并记录告警。"""
    cleaned = {k: float(v) for k, v in defaults.items()}
    if raw is None:
        return cleaned
    if not isinstance(raw, Mapping):
        if warnings is not None:
            warnings.append("session_config 格式无效，已回退默认节拍参数")
        return cleaned
    for key in _SESSION_CONFIG_KEYS:
        if key not in raw:
            continue
        parsed = parse_finite_float(raw.get(key), min_val=0.0)
        if parsed is None:
            if warnings is not None:
                warnings.append(f"session_config.{key} 无效（{raw.get(key)!r}），已回退默认")
        else:
            cleaned[key] = parsed
    return cleaned


def _is_abs_path(raw_text: str) -> bool:
    norm = raw_text.replace("\\", "/")
    return (
        Path(raw_text).is_absolute()
        or Path(norm).is_absolute()
        or (len(norm) >= 2 and norm[0].isalpha() and norm[1] == ":")
        or norm.startswith("//")
    )


def _record_root(run_dir: Path) -> Path:
    res_run = run_dir.resolve(strict=False)
    return res_run.parent if res_run.parent != res_run else res_run


def _resolve_relative_contained(base: Path, rel_text: str, boundary: Path) -> Path | None:
    parts = [p for p in rel_text.replace("\\", "/").split("/") if p and p != "."]
    if any(p == "\x00" or "\x00" in p for p in parts):
        return None
    if parts and (":" in parts[0]):
        return None
    cur = base.resolve(strict=False)
    res_boundary = boundary.resolve(strict=False)
    for part in parts:
        nxt = cur / part
        try:
            if nxt.is_symlink():
                return None
        except OSError:
            return None
        cur = nxt.resolve(strict=False)
        if not cur.is_relative_to(res_boundary):
            return None
    return cur


def _tail_parts(raw_text: str) -> tuple[str, ...]:
    normalized = raw_text.replace("\\", "/")
    out: list[str] = []
    for part in normalized.split("/"):
        if not part or part in {".", ".."} or ":" in part or "\x00" in part:
            continue
        out.append(part)
    return tuple(out)


def _contained_dir(base: Path, parts: tuple[str, ...], boundary: Path) -> Path | None:
    cur = base.resolve(strict=False)
    res_boundary = boundary.resolve(strict=False)
    for part in parts:
        candidate = SegmentLayout.child(cur, part)
        if candidate is None:
            return None
        try:
            if candidate.is_symlink():
                return None
            resolved = candidate.resolve(strict=False)
        except OSError:
            return None
        if resolved.parent != cur or not resolved.is_relative_to(res_boundary):
            return None
        cur = resolved
    return cur if cur.is_dir() else None


def portable_exam_path(raw: str | None, *, run_dir: Path | None) -> str | None:
    """相对 ``run_dir`` 或其录制根目录可达时转为 POSIX 相对路径，否则保留原值。"""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or run_dir is None:
        return text
    normalized = text.replace("\\", "/")
    candidate = Path(normalized)
    res_run = Path(run_dir).resolve(strict=False)
    res_root = _record_root(res_run)
    if not _is_abs_path(text):
        if _resolve_relative_contained(res_run, normalized, res_root) is not None:
            return normalized
        return text
    res_target = candidate.resolve(strict=False)
    if res_target == res_run:
        return "."
    if res_target.is_relative_to(res_run):
        return res_target.relative_to(res_run).as_posix()
    if res_root != res_run and res_target.is_relative_to(res_root):
        return (".." / res_target.relative_to(res_root)).as_posix()
    return text


def relocate_exam_segment_dir(
    raw: str | None,
    *,
    segment_id: str | None = None,
    run_dir: Path | None = None,
) -> str | None:
    """解析或安全重定位片段目录（目录整体迁移后仍可定位，并拦截路径穿越）。"""
    text = str(raw).strip() if raw is not None else ""
    if not text and not segment_id:
        return raw
    if run_dir is None:
        return raw
    res_run = Path(run_dir).resolve(strict=False)
    res_root = _record_root(res_run)

    if text:
        norm = text.replace("\\", "/")
        p = Path(text)
        if not _is_abs_path(text):
            for base in (res_run, res_root):
                hit = _resolve_relative_contained(base, norm, res_root)
                if hit is not None and hit.is_dir():
                    return str(hit)
            return None
        try:
            if p.is_dir() and not p.is_symlink():
                return str(p)
        except OSError:
            pass
        parts = _tail_parts(text)
        for k in (3, 2, 1):
            if len(parts) < k:
                continue
            tail = parts[-k:]
            for base in (res_run, res_root):
                hit = _contained_dir(base, tail, res_root)
                if hit is not None:
                    return str(hit)
        if parts and parts[-1] == res_run.name and res_run.is_dir():
            return str(res_run)

    if segment_id and SegmentLayout.child(res_run, segment_id) is not None:
        for candidate_parts in _segment_id_candidates(segment_id):
            bases = (res_run,) if len(candidate_parts) == 1 else (res_root,)
            for base in bases:
                hit = _contained_dir(base, candidate_parts, res_root)
                if hit is not None:
                    return str(hit)
            if len(candidate_parts) == 1:
                hit = _contained_dir(res_root, candidate_parts, res_root)
                if hit is not None:
                    return str(hit)
    return raw


def _segment_id_candidates(segment_id: str) -> tuple[tuple[str, ...], ...]:
    if segment_id.startswith("record_"):
        day = segment_id.removeprefix("record_")[:8]
        if len(day) == 8 and day.isdigit():
            return ((segment_id,), (day, segment_id))
    return ((segment_id,),)


def relocate_exam_video_path(
    raw: str | None,
    *,
    run_dir: Path | None = None,
    segment_dir: str | None = None,
    segment_id: str | None = None,
) -> str:
    """解析或安全重定位正/侧视频文件路径（带防越界与防符号链接校验）。"""
    text = str(raw).strip() if raw is not None else ""
    if not text:
        return ""
    if run_dir is None and not segment_dir:
        return text

    res_run = Path(run_dir).resolve(strict=False) if run_dir is not None else None
    res_root = _record_root(res_run) if res_run is not None else None
    norm = text.replace("\\", "/")
    p = Path(text)

    if not _is_abs_path(text):
        if res_run is not None and res_root is not None:
            for base in (res_run, res_root):
                hit = _resolve_relative_contained(base, norm, res_root)
                if hit is not None and hit.is_file():
                    return str(hit)
        if segment_dir:
            seg_path = Path(segment_dir)
            hit = _resolve_relative_contained(seg_path, norm, res_root or seg_path)
            if hit is not None and hit.is_file():
                return str(hit)
        return ""

    try:
        if p.is_file() and not p.is_symlink():
            return str(p)
    except OSError:
        pass

    parts = _tail_parts(text)
    filename = parts[-1] if parts else ""
    if segment_dir and filename:
        seg_hit = SegmentLayout.resolve_contained(Path(segment_dir), filename)
        if seg_hit is not None:
            return str(seg_hit)
    if res_run is not None and res_root is not None:
        for k in (3, 2, 1):
            if len(parts) < k:
                continue
            tail = parts[-k:]
            for base in (res_run, res_root):
                hit = SegmentLayout.resolve_contained(base, *tail)
                if hit is not None and hit.resolve(strict=False).is_relative_to(res_root):
                    return str(hit)
        if segment_id and filename:
            for seg_parts in _segment_id_candidates(segment_id):
                base = res_run if len(seg_parts) == 1 else res_root
                hit = SegmentLayout.resolve_contained(base, *seg_parts, filename)
                if hit is not None and hit.resolve(strict=False).is_relative_to(res_root):
                    return str(hit)
                if len(seg_parts) == 1:
                    hit = SegmentLayout.resolve_contained(res_root, *seg_parts, filename)
                    if hit is not None and hit.resolve(strict=False).is_relative_to(res_root):
                        return str(hit)
    return text
