# -*- coding: utf-8 -*-
"""用户偏好的唯一读写：``user_prefs.json`` 的键集中定义在这里，读改写在进程内锁下原子替换。

- 键名与 JSON 结构沿用现状（用户数据兼容）；未知键原样保留。
- 每个键的 ``parse`` 负责校验与旧格式迁移，非法值回退 ``default``，读取永不抛异常。
- 写入尽力而为：文件不可写时静默放弃，与原先三套实现一致。
- 偏好文件路径只由 ``_prefs_path()`` 提供，每次读写都现取；``tests/conftest.py`` 把它钉到临时文件。
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar

from core.foundation import paths
from core.foundation.atomic_io import atomic_write_json

T = TypeVar("T")


def _prefs_path() -> Path:
    return paths.repo_root() / "user_prefs.json"


def _identity(value: Any) -> Any:
    return value


@dataclass(frozen=True)
class PrefKey(Generic[T]):
    """一个顶层键：``parse`` 把 JSON 值转成 T（非法值返回 ``default``），``dump`` 把 T 转回 JSON 值。"""

    name: str
    default: T = field(compare=False)
    parse: Callable[[Any], T] = field(compare=False)
    dump: Callable[[T], Any] = field(default=_identity, compare=False)
    fallback: "PrefKey[T] | None" = field(
        default=None, compare=False
    )  # 本键缺失或为默认值时改读的旧格式键

    def read(self, raw: Mapping[str, Any]) -> T:
        value = self.default
        if self.name in raw:
            try:
                value = self.parse(raw[self.name])
            except (TypeError, ValueError, KeyError, IndexError):
                value = self.default
        if self.fallback is not None and value == self.default:
            return self.fallback.read(raw)
        return dict(value) if isinstance(value, dict) else value


class PreferenceStore:
    """偏好文件的读改写。锁是类级的：同一进程内的所有实例共用，并发写不丢键。"""

    _lock = threading.RLock()

    def __init__(self, path_fn: Callable[[], Path] | None = None) -> None:
        self._path_fn = path_fn

    def path(self) -> Path:
        return self._path_fn() if self._path_fn is not None else _prefs_path()

    def raw(self) -> dict[str, Any]:
        """整份偏好；文件缺失、损坏或顶层不是对象时为空。"""
        try:
            data = json.loads(self.path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return dict(data) if isinstance(data, dict) else {}

    def get(self, key: PrefKey[T]) -> T:
        return key.read(self.raw())

    def set(self, key: PrefKey[T], value: T, *, strict: bool = False) -> None:
        self.update({key: value}, strict=strict)

    def update(self, values: Mapping[PrefKey[Any], Any], *, strict: bool = False) -> None:
        """一次读改写写入多个键，其余键（含未知键）保留。"""
        with self._lock:
            data = self.raw()
            for key, value in values.items():
                data[key.name] = key.dump(value)
            try:
                atomic_write_json(self.path(), data)
            except OSError:
                if strict:
                    raise


# --------------------------------------------------------------------------- #
# 键定义（JSON 顶层键名沿用现状）
# --------------------------------------------------------------------------- #


def _camera_index(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def normalize_camera_device_id(value: Any) -> str | None:
    """规范化摄像头硬件标识（去首尾空白并统一小写）；非字符串或空串返回 None。"""
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    return text or None


def _camera_name(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


@dataclass(frozen=True)
class CameraEndpointPref:
    """单路摄像头持久化身份：硬件标识优先，其次设备友好名，最后整数索引。"""

    index: int | None = None
    device_id: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "index", _camera_index(self.index))
        object.__setattr__(self, "device_id", normalize_camera_device_id(self.device_id))
        object.__setattr__(self, "name", _camera_name(self.name))

    @property
    def empty(self) -> bool:
        return self.index is None and self.device_id is None and self.name is None


@dataclass(frozen=True)
class CameraSelectionPref:
    """主/侧双路摄像头持久化选择，严格兼容旧版仅含整数索引的 ``camera_selection``。"""

    primary: CameraEndpointPref = CameraEndpointPref()
    secondary: CameraEndpointPref = CameraEndpointPref()


def _parse_camera_selection(raw: Any) -> CameraSelectionPref:
    if not isinstance(raw, Mapping):
        return CameraSelectionPref()
    return CameraSelectionPref(
        primary=CameraEndpointPref(
            index=raw.get("primary_index"),
            device_id=raw.get("primary_device_id"),
            name=raw.get("primary_name"),
        ),
        secondary=CameraEndpointPref(
            index=raw.get("secondary_index"),
            device_id=raw.get("secondary_device_id"),
            name=raw.get("secondary_name"),
        ),
    )


def _dump_camera_selection(value: CameraSelectionPref) -> dict[str, Any]:
    if not isinstance(value, CameraSelectionPref):
        raise TypeError("camera_selection 须为 CameraSelectionPref")
    out: dict[str, Any] = {
        "primary_index": value.primary.index,
        "secondary_index": value.secondary.index,
    }
    if value.primary.device_id is not None:
        out["primary_device_id"] = value.primary.device_id
    if value.primary.name is not None:
        out["primary_name"] = value.primary.name
    if value.secondary.device_id is not None:
        out["secondary_device_id"] = value.secondary.device_id
    if value.secondary.name is not None:
        out["secondary_name"] = value.secondary.name
    return out


def _parse_text(raw: Any) -> str:
    return str(raw or "").strip()


def _parse_path_list(raw: Any) -> tuple[Path, ...]:
    if not isinstance(raw, list):
        return ()
    return tuple(Path(str(p).strip()) for p in raw if str(p).strip())


def _parse_single_path(raw: Any) -> tuple[Path, ...]:
    text = _parse_text(raw)
    return (Path(text),) if text else ()


def _dump_path_list(value: Any) -> list[str]:
    return [str(p) for p in value]


DEFAULT_EXAM_ROI = (0.2, 0.1, 0.8, 0.95)


def _parse_roi(raw: Any) -> tuple[float, float, float, float]:
    """归一化 ROI (x0, y0, x1, y1)，须满足 0≤x0<x1≤1 且 0≤y0<y1≤1；否则回退默认。"""
    x0, y0, x1, y1 = (float(v) for v in raw)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("invalid ROI")
    return x0, y0, x1, y1


def _float_key(name: str, default: float) -> PrefKey[float]:
    return PrefKey(name, default, float)


def _normalize_check_ids(items: Iterable[Any]) -> tuple[str, ...]:
    """提取非空字符串并按首次出现顺序去重。"""
    cleaned = (item.strip() for item in items if isinstance(item, str))
    return tuple(dict.fromkeys(item for item in cleaned if item))


def _parse_disabled_checks(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    return _normalize_check_ids(raw)


def _dump_str_list(value: Any) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        return []
    return list(_normalize_check_ids(value))


_VALID_EXAM_SCORING_MODES = frozenset({"rules_only", "hybrid", "template_only"})
_VALID_EXAM_STANCES = frozenset({"left", "right"})


def _parse_choice(raw: Any, allowed: frozenset[str], label: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"invalid {label}")
    text = raw.strip()
    if text not in allowed:
        raise ValueError(f"invalid {label}")
    return text


def _parse_bounded_float(
    raw: Any, *, min_value: float = 0.0, max_value: float | None = None
) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError("invalid numeric value")
    val = float(raw)
    if not math.isfinite(val) or val < min_value:
        raise ValueError("numeric value out of range")
    if max_value is not None and val > max_value:
        raise ValueError("numeric value out of range")
    return val


def _normalize_rule_deductions(raw: Any) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for check_id, points in raw.items():
        if not isinstance(check_id, str):
            continue
        cid = check_id.strip()
        if not cid:
            continue
        try:
            out[cid] = _parse_bounded_float(points, min_value=0.0, max_value=100.0)
        except (TypeError, ValueError):
            continue
    return out


def _normalize_action_templates(raw: Any) -> dict[str, dict[str, str]]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, dict[str, str]] = {}
    for action_id, binding in raw.items():
        if not isinstance(action_id, str) or not isinstance(binding, Mapping):
            continue
        action = action_id.strip()
        if not action:
            continue
        entry: dict[str, str] = {}
        for view in ("front", "side"):
            path_val = binding.get(view)
            if isinstance(path_val, bool) or not isinstance(path_val, (str, Path)):
                continue
            text = str(path_val).strip()
            if text:
                entry[view] = text
        if entry:
            out[action] = entry
    return out


def _is_existing_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _has_illegal_record_dir_chars(text: str) -> bool:
    """按控制字符 → 剥离 Windows 扩展前缀 → 非法字符 → 非盘符冒号的顺序校验录制根目录文本。"""
    if any(ord(ch) < 32 for ch in text):
        return True
    upper = text.upper()
    if upper.startswith("\\\\?\\UNC\\") or upper == "\\\\?\\UNC":
        body = text[8:]
    elif upper.startswith("\\\\?\\"):
        body = text[4:]
    else:
        body = text
    if not body or any(ch in '<>"|?*' for ch in body):
        return True
    has_drive = (
        len(body) >= 3
        and body[0].isascii()
        and body[0].isalpha()
        and body[1] == ":"
        and body[2] in ("/", "\\")
    )
    rest = body[2:] if has_drive else body
    return ":" in rest


def parse_record_dir(raw: Path | str | None) -> Path | None:
    """校验录制根目录（允许尚未创建但祖先为有效目录的路径与相对路径）；非法或空值返回 None。"""
    if not isinstance(raw, (str, Path)):
        return None
    text = str(raw).strip()
    if not text or _has_illegal_record_dir_chars(text):
        return None
    candidate = Path(text)
    try:
        candidate.lstat()
    except FileNotFoundError:
        for parent in candidate.parents:
            try:
                parent.lstat()
            except FileNotFoundError:
                continue
            except OSError:
                return None
            return candidate if _is_existing_dir(parent) else None
        return candidate
    except OSError:
        return None
    return candidate if _is_existing_dir(candidate) else None


def resolve_record_dir(
    raw: Path | str | None, fallback: Path | Callable[[], Path]
) -> tuple[Path, bool]:
    """解析录制根目录；为空或非法时惰性回退到 ``fallback``，返回 ``(路径, 是否来自输入)``。"""
    parsed = parse_record_dir(raw)
    if parsed is not None:
        return parsed, True
    base = fallback() if callable(fallback) else fallback
    return Path(base), False


def _parse_record_dir_pref(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    parsed = parse_record_dir(raw)
    return str(parsed) if parsed is not None else ""


CAMERA_SELECTION: PrefKey[CameraSelectionPref] = PrefKey(
    "camera_selection",
    CameraSelectionPref(),
    _parse_camera_selection,
    _dump_camera_selection,
)
RECORD_DIR: PrefKey[str] = PrefKey("record_dir", "", _parse_record_dir_pref, str)

# 一条龙/考试的正、侧模板池；旧的单值键只读不写，作为列表键缺失时的回退。
FRONT_TEMPLATE_LEGACY: PrefKey[tuple[Path, ...]] = PrefKey(
    "auto_compare_front_template", (), _parse_single_path
)
SIDE_TEMPLATE_LEGACY: PrefKey[tuple[Path, ...]] = PrefKey(
    "auto_compare_side_template", (), _parse_single_path
)
FRONT_TEMPLATES: PrefKey[tuple[Path, ...]] = PrefKey(
    "auto_compare_front_templates",
    (),
    _parse_path_list,
    _dump_path_list,
    FRONT_TEMPLATE_LEGACY,
)
SIDE_TEMPLATES: PrefKey[tuple[Path, ...]] = PrefKey(
    "auto_compare_side_templates",
    (),
    _parse_path_list,
    _dump_path_list,
    SIDE_TEMPLATE_LEGACY,
)

EXAM_ROSTER_PATH: PrefKey[str] = PrefKey("exam_roster_path", "", _parse_text, str)
EXAM_ROI: PrefKey[tuple[float, float, float, float]] = PrefKey(
    "exam_roi_norm", DEFAULT_EXAM_ROI, _parse_roi, list
)
EXAM_ROI_ROTATE: PrefKey[int] = PrefKey("exam_roi_rotate", 0, int)
EXAM_POST_CALL_GUARD_S = _float_key("exam_post_call_guard_s", 1.5)
EXAM_INTER_STUDENT_GAP_S = _float_key("exam_inter_student_gap_s", 2.0)
EXAM_ENTER_STABLE_S = _float_key("exam_enter_stable_s", 0.8)
EXAM_EMPTY_HOLD_S = _float_key("exam_empty_hold_s", 2.0)
EXAM_MIN_RECORD_S = _float_key("exam_min_record_s", 3.0)
PRACTICE_DISABLED_CHECKS: PrefKey[tuple[str, ...]] = PrefKey(
    "practice_disabled_checks", (), _parse_disabled_checks, list
)


def _parse_scoring_mode(raw: Any) -> str:
    return _parse_choice(raw, _VALID_EXAM_SCORING_MODES, "exam scoring mode")


def _parse_stance(raw: Any) -> str:
    return _parse_choice(raw, _VALID_EXAM_STANCES, "exam stance")


def _parse_nonneg_float(raw: Any) -> float:
    return _parse_bounded_float(raw, min_value=0.0)


def _parse_deduction(raw: Any) -> float:
    return _parse_bounded_float(raw, min_value=0.0, max_value=100.0)


EXAM_SCORING_MODE: PrefKey[str] = PrefKey(
    "exam_scoring_mode", "hybrid", _parse_scoring_mode, _parse_scoring_mode
)
EXAM_SIMILARITY_WEIGHT: PrefKey[float] = PrefKey(
    "exam_similarity_weight", 0.4, _parse_nonneg_float, _parse_nonneg_float
)
EXAM_RULE_WEIGHT: PrefKey[float] = PrefKey(
    "exam_rule_weight", 0.6, _parse_nonneg_float, _parse_nonneg_float
)
EXAM_DEFAULT_DEDUCTION: PrefKey[float] = PrefKey(
    "exam_default_deduction", 5.0, _parse_deduction, _parse_deduction
)
EXAM_RULE_DEDUCTIONS: PrefKey[dict[str, float]] = PrefKey(
    "exam_rule_deductions", {}, _normalize_rule_deductions, _normalize_rule_deductions
)
EXAM_STANCE: PrefKey[str] = PrefKey("exam_stance", "left", _parse_stance, _parse_stance)
EXAM_ACTIONS: PrefKey[tuple[str, ...]] = PrefKey(
    "exam_actions", (), _parse_disabled_checks, _dump_str_list
)
EXAM_ACTION_TEMPLATES: PrefKey[dict[str, dict[str, str]]] = PrefKey(
    "exam_action_templates", {}, _normalize_action_templates, _normalize_action_templates
)


# --------------------------------------------------------------------------- #
# 常用读写（原 core/paths.py 与 apps/recording_postprocess.py 的公开函数）
# --------------------------------------------------------------------------- #


def load_camera_selection() -> CameraSelectionPref:
    """读取主/侧摄像头持久化身份；旧版仅含整数索引或损坏配置均可向下兼容解析。"""
    return PreferenceStore().get(CAMERA_SELECTION)


def save_camera_selection(selection: CameraSelectionPref) -> None:
    """持久化主/侧摄像头身份并保留其他用户偏好。"""
    PreferenceStore().set(CAMERA_SELECTION, selection)


def load_record_dir() -> Path:
    """读取用户上次选择的录制保存目录；无记录、非法或目录已不存在时回退 ``outputs_dir()``。"""
    saved = PreferenceStore().get(RECORD_DIR)
    parsed = parse_record_dir(saved)
    if parsed is not None and _is_existing_dir(parsed):
        return parsed
    return paths.outputs_dir()


def save_record_dir(directory: Path | str) -> None:
    """持久化录制保存目录（非法值静默忽略；尽力而为，写盘失败静默）。"""
    parsed = parse_record_dir(directory)
    if parsed is None:
        return
    PreferenceStore().set(RECORD_DIR, str(parsed))


def load_template_pools() -> tuple[list[Path], list[Path]]:
    """正、侧模板池；列表键缺失时回落旧单值键，都缺为空列表（由调用方决定是否用默认模板）。"""
    store = PreferenceStore()
    raw = store.raw()
    return list(FRONT_TEMPLATES.read(raw)), list(SIDE_TEMPLATES.read(raw))


def save_template_pools(
    front: list[Path | str] | None = None,
    side: list[Path | str] | None = None,
) -> None:
    """持久化模板池，只写传入的一侧（尽力而为，失败静默）。"""
    values: dict[PrefKey[Any], Any] = {}
    if front is not None:
        values[FRONT_TEMPLATES] = tuple(front)
    if side is not None:
        values[SIDE_TEMPLATES] = tuple(side)
    if values:
        PreferenceStore().update(values)


def load_practice_disabled_checks(
    store: PreferenceStore | None = None,
) -> tuple[str, ...]:
    """读取学生练习全局关闭的检查项 ID；默认空元组表示全部开启。"""
    target = PreferenceStore() if store is None else store
    return target.get(PRACTICE_DISABLED_CHECKS)


def save_practice_disabled_checks(
    disabled_ids: Iterable[str], *, store: PreferenceStore | None = None
) -> tuple[str, ...]:
    """持久化学生练习全局关闭的检查项 ID（仅保留非空字符串并保序去重，写盘失败抛 OSError）。"""
    normalized = _normalize_check_ids(disabled_ids)
    target = PreferenceStore() if store is None else store
    target.set(PRACTICE_DISABLED_CHECKS, normalized, strict=True)
    return normalized
