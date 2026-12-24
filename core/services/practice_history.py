"""学生练习历史 ``HistoryStore``：受管目录里的练习记录、视频副本、复核与报告导出（只删除本模块导入的副本，永不删除外部原视频）。

导出报告的渲染器由调用方注入（``core.reporting.practice_report_renderers()``），本模块只做路径校验与原子落盘，
不导入 ``reporting``。P4 从 ``core/feedback_history.py`` 迁入。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import re
import shutil
import threading
from uuid import uuid4

from core.evaluation import ACTIONS, STANCES, analyze_practice
from core.foundation import CancelToken
from core.foundation.atomic_io import (
    DEFAULT_EXPORT_TARGET_GUARD,
    ExportTargetGuard,
    atomic_write_json,
    atomic_write_text,
    normalize_path_key,
)
from core.media.segment_layout import VIDEO_SUFFIXES


_RECORD_ID_RE = re.compile(r"[0-9a-f]{32}")
_MANIFEST_NAME = "record.json"
_logger = logging.getLogger(__name__)


def _parse_created_at(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("invalid createdAt")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def validate_identity(student_id: str, student_name: str, action: str, stance: str) -> dict:
    if not isinstance(student_id, str) or not re.fullmatch(r"[\w.-]{1,64}", student_id.strip()):
        raise ValueError("请填写学号（1～64位字母、数字、汉字、点、下划线或短横线）")
    if (
        not isinstance(student_name, str)
        or len(student_name.strip()) > 80
        or any(ord(c) < 32 for c in student_name)
    ):
        raise ValueError("姓名不超过80字，不能包含换行或控制字符")
    if (
        not isinstance(action, str)
        or not isinstance(stance, str)
        or action not in ACTIONS
        or stance not in STANCES
    ):
        raise ValueError("请选择动作和左式/右式")
    return {
        "studentId": student_id.strip(),
        "studentName": student_name.strip(),
        "action": action,
        "stance": stance,
    }


class HistoryStore:
    def __init__(
        self,
        root: Path | None = None,
        *,
        clock=None,
        renderers: Mapping[str, Callable[[dict, Path], str]] | None = None,
        export_targets: ExportTargetGuard | None = None,
    ):
        """``renderers``：导出扩展名 → ``(记录, 历史根目录) -> 报告全文``，由调用方注入（见 ``core.reporting``）。"""
        if root is None:
            from core.foundation.paths import outputs_dir

            root = outputs_dir() / "practice_feedback"
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.renderers = dict(renderers or {})
        # ponytail: 一个桌面进程共享此锁；多进程同时使用时改为SQLite事务。
        self._lock = threading.RLock()
        self._pinned_records: dict[str, int] = {}
        self._deferred_prune: set[str] = set()
        self._export_targets: ExportTargetGuard = (
            export_targets if export_targets is not None else DEFAULT_EXPORT_TARGET_GUARD
        )

    def _pin_record_locked(self, record_id: str) -> None:
        self._pinned_records[record_id] = self._pinned_records.get(record_id, 0) + 1

    def _prune_if_unpinned_locked(self, record_id: str) -> None:
        if self._pinned_records.get(record_id, 0) > 0:
            self._deferred_prune.add(record_id)
            return
        self._remove_managed_dir(record_id)
        self._deferred_prune.discard(record_id)

    def _unpin_and_try_prune_locked(self, record_id: str) -> None:
        count = self._pinned_records.get(record_id, 0)
        if count <= 1:
            self._pinned_records.pop(record_id, None)
        else:
            self._pinned_records[record_id] = count - 1
            return
        if record_id not in self._deferred_prune:
            return
        try:
            self._remove_managed_dir(record_id)
        except OSError as exc:
            _logger.warning(
                "延迟清理过期历史记录失败（将在后续清理中重试）：%s (%s)",
                record_id,
                exc,
            )
        else:
            self._deferred_prune.discard(record_id)

    def _release_pin(self, record_id: str) -> None:
        with self._lock:
            self._unpin_and_try_prune_locked(record_id)

    def _release_export_resources(self, record_id: str, lease_id: int) -> None:
        self._export_targets.release(lease_id)
        with self._lock:
            self._unpin_and_try_prune_locked(record_id)

    def _directory(self, record_id: str) -> Path:
        if not isinstance(record_id, str) or not _RECORD_ID_RE.fullmatch(record_id):
            raise ValueError("无效历史记录编号")
        path = self.root / record_id
        if path.is_symlink() or path.resolve().parent != self.root:
            raise ValueError("历史记录路径越界")
        return path

    def _read_entry(self, record_id: str) -> tuple[dict, datetime, datetime]:
        directory = self._directory(record_id)
        manifest = directory / _MANIFEST_NAME
        if manifest.is_symlink() or manifest.resolve().parent != directory:
            raise ValueError("历史记录路径越界")
        try:
            record = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(record, dict) or record.get("id") != record_id:
                raise ValueError("bad record header")
            version = record.get("schemaVersion")
            if isinstance(version, bool) or version != 1:
                raise ValueError("bad schema version")
            validate_identity(
                record["studentId"],
                record["studentName"],
                record["action"],
                record["stance"],
            )
            expires_raw = record["expiresAt"]
            if not isinstance(expires_raw, str):
                raise ValueError("invalid expiresAt")
            expires_at = datetime.fromisoformat(expires_raw)
            if expires_at.tzinfo is None:
                raise ValueError("missing timezone")
            created_at = _parse_created_at(record["createdAt"])
            if not isinstance(record["videos"], dict) or not isinstance(
                record["sourcePaths"], dict
            ):
                raise ValueError("bad videos")
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"历史记录格式损坏：{record_id}") from exc
        return record, expires_at, created_at

    def _read(self, record_id: str) -> dict:
        return self._read_entry(record_id)[0]

    def _write(self, record: dict) -> None:
        atomic_write_json(self._directory(record["id"]) / _MANIFEST_NAME, record)

    def _remove_managed_dir(self, record_id: str) -> None:
        target = self._directory(record_id)
        try:
            entries = list(target.iterdir())
        except FileNotFoundError:
            return
        for child in entries:
            if child.name == _MANIFEST_NAME:
                continue
            try:
                if child.is_symlink() or not child.is_dir():
                    child.unlink()
                else:
                    shutil.rmtree(child)
            except FileNotFoundError:
                continue
        try:
            shutil.rmtree(target)
        except FileNotFoundError:
            return

    def _scan_and_prune(
        self,
        *,
        match: Callable[[dict], bool] | None = None,
    ) -> list[tuple[datetime, str, dict]]:
        now = self.clock()
        matched: list[tuple[datetime, str, dict]] = []
        for rid in sorted(self._deferred_prune):
            self._prune_if_unpinned_locked(rid)
        for path in sorted(self.root.iterdir(), key=lambda item: item.name):
            if not _RECORD_ID_RE.fullmatch(path.name):
                continue
            if path.is_symlink() or not path.is_dir():
                continue
            manifest = path / _MANIFEST_NAME
            if not manifest.is_symlink() and not manifest.is_file():
                continue
            record, expires_at, created_at = self._read_entry(path.name)
            if expires_at <= now or record["id"] in self._deferred_prune:
                self._prune_if_unpinned_locked(record["id"])
                continue
            if match is not None and match(record):
                matched.append((created_at, record["id"], record))
        return matched

    def cleanup(self) -> None:
        """到期时仅清理带合法本模块清单的受管目录；损坏记录显式报错。"""
        with self._lock:
            self._scan_and_prune(match=None)

    def list(
        self,
        student_id: str | None = None,
        *,
        status: str | None = "ready",
    ) -> list[dict]:
        """单次扫描并清理到期记录，按学号和状态筛选后按创建时间降序返回。"""
        with self._lock:
            matched = self._scan_and_prune(
                match=lambda record: (
                    (student_id is None or record["studentId"] == student_id)
                    and (status is None or record.get("status") == status)
                )
            )
            matched.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return [record for _, _, record in matched]

    def get(self, record_id: str) -> dict:
        with self._lock:
            record, expires_at, _ = self._read_entry(record_id)
            if expires_at <= self.clock() or record["id"] in self._deferred_prune:
                self._prune_if_unpinned_locked(record["id"])
                raise ValueError("记录已超过两周保留期")
            if record.get("status") != "ready":
                raise ValueError("该记录的分析尚未完成")
            return record

    def add(
        self,
        identity: dict,
        front: Path | None,
        side: Path | None,
        *,
        stopped=lambda: False,
        analyzer=analyze_practice,
    ) -> dict:
        identity = validate_identity(
            identity["studentId"], identity["studentName"], identity["action"], identity["stance"]
        )
        sources = {
            k: Path(v).resolve() for k, v in (("front", front), ("side", side)) if v is not None
        }
        if not sources or any(
            not p.is_file() or p.suffix.lower() not in VIDEO_SUFFIXES for p in sources.values()
        ):
            raise ValueError("请选择仍然存在的正面或侧面视频")
        if len(sources) == 2 and sources["front"].samefile(sources["side"]):
            raise ValueError("正侧面不能使用同一个视频，请选择同次录制的两路视频")
        self.cleanup()
        created = self.clock()
        record_id = uuid4().hex
        directory = self._directory(record_id)
        directory.mkdir()
        try:
            record = {
                "schemaVersion": 1,
                "id": record_id,
                **identity,
                "createdAt": created.isoformat(),
                "expiresAt": (created + timedelta(days=14)).isoformat(),
                "revision": 1,
                "sourcePaths": {k: str(v) for k, v in sources.items()},
                "videos": {},
                "result": None,
                "previousResults": [],
                "status": "analyzing",
            }
            # 先记保留期限，进程意外退出留下的副本也能在到期后被清理。
            with self._lock:
                self._write(record)
            videos = {}
            for view, source in sources.items():
                if stopped():
                    raise InterruptedError("分析已取消")
                target = directory / (view + source.suffix.lower())
                shutil.copyfile(source, target)
                videos[view] = target.name
            result = analyzer(
                identity["action"],
                identity["stance"],
                directory / videos["front"] if "front" in videos else None,
                directory / videos["side"] if "side" in videos else None,
                stopped=stopped,
            )
            if stopped():
                raise InterruptedError("分析已取消")
            record.update(videos=videos, result=result, status="ready")
            with self._lock:
                self._write(record)
            return record
        except BaseException:
            with self._lock:
                self._remove_managed_dir(record_id)
            raise

    def reanalyze(
        self, record_id: str, *, stopped=lambda: False, analyzer=analyze_practice
    ) -> dict:
        with self._lock:
            record = self.get(record_id)
            self._pin_record_locked(record_id)
        try:
            directory = self._directory(record_id)
            videos = {}
            for view, name in record["videos"].items():
                path = directory / name
                if path.resolve().parent != directory or path.is_symlink():
                    raise ValueError("历史视频路径越界")
                if path.is_file():
                    videos[view] = path
            if not videos:
                raise ValueError("历史原视频已不存在，无法补充分析；请重新录制")
            result = analyzer(
                record["action"],
                record["stance"],
                videos.get("front"),
                videos.get("side"),
                stopped=stopped,
            )
            with self._lock:
                current = self.get(record_id)
                if stopped():
                    raise InterruptedError("分析已取消")
                if current["revision"] != record["revision"]:
                    raise ValueError("分析期间记录已被复核，请重新打开记录后再试")
                current["previousResults"].append(
                    {"replacedAt": self.clock().isoformat(), "result": current["result"]}
                )
                current["result"] = result
                current["revision"] += 1
                self._write(current)
                return current
        finally:
            self._release_pin(record_id)

    def review(
        self, record_id: str, check_id: str, decision: str, teacher: str, reason: str
    ) -> dict:
        teacher, reason = teacher.strip(), reason.strip()
        if (
            decision not in {"confirmed", "revoked"}
            or not teacher
            or len(teacher) > 80
            or len(reason) > 300
        ):
            raise ValueError("请选择确认/撤销，填写教师姓名（最多80字），原因最多300字")
        if any(ord(c) < 32 for c in teacher + reason):
            raise ValueError("复核姓名和原因不能包含控制字符")
        with self._lock:
            record = self.get(record_id)
            check = next((c for c in record["result"]["checks"] if c["id"] == check_id), None)
            if check is None or check["status"] != "candidate":
                raise ValueError("只能确认或撤销已识别的候选问题")
            record["result"]["reviewHistory"].append(
                {
                    "checkId": check_id,
                    "before": check["review"],
                    "after": decision,
                    "teacher": teacher,
                    "reason": reason,
                    "at": self.clock().isoformat(),
                }
            )
            check["review"] = decision
            record["revision"] += 1
            self._write(record)
            return record

    def _prepare_export_locked(
        self,
        record_id: str,
        destination: Path,
        *,
        expected_revision: int | None,
        cancel_token: CancelToken | None,
    ) -> tuple[dict, Path, int, Callable[[dict, Path], str]]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        record = copy.deepcopy(self.get(record_id))
        if expected_revision is not None:
            current_rev = record.get("revision")
            if (
                isinstance(expected_revision, bool)
                or isinstance(current_rev, bool)
                or current_rev != expected_revision
            ):
                raise ValueError(
                    f"历史记录已更新（当前修订 Rev {current_rev}，目标 Rev {expected_revision}），请重新导出"
                )
        resolved = Path(destination).resolve()
        ext = resolved.suffix.lower()
        if ext not in {".html", ".htm"}:
            raise ValueError("请选择 .html 图文报告文件")
        if resolved == self.root or self.root in resolved.parents:
            raise ValueError("请将导出报告保存在受管历史目录之外")
        dest_key = normalize_path_key(resolved)
        if dest_key in {normalize_path_key(p) for p in record["sourcePaths"].values()}:
            raise ValueError("不能覆盖原视频")
        renderer = self.renderers.get(ext)
        if renderer is None:
            raise ValueError(f"未配置 {ext} 报告的生成方式")
        lease_id = self._export_targets.try_acquire(resolved, is_dir=False)
        if lease_id is None:
            raise ValueError("该目标文件正在导出中，请稍候或选择其他路径")
        self._pin_record_locked(record_id)
        return record, resolved, lease_id, renderer

    def export(
        self,
        record_id: str,
        destination: Path,
        *,
        expected_revision: int | None = None,
        cancel_token: CancelToken | None = None,
    ) -> Path:
        """锁内固定快照与导出目标并登记 pin，锁外渲染并原子落盘，收尾统一释放并尝试延迟清理。"""
        with self._lock:
            record, resolved, lease_id, renderer = self._prepare_export_locked(
                record_id,
                destination,
                expected_revision=expected_revision,
                cancel_token=cancel_token,
            )
        try:
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            text = renderer(record, self.root)
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            atomic_write_text(resolved, text)
            return resolved
        finally:
            self._release_export_resources(record_id, lease_id)
