"""检查相对 Git 基线新增或修改的 Python 文件格式（基于 ruff.toml）。"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PYTHON_PATHSPECS: tuple[str, ...] = ("*.py", "*.pyi")
MAX_BATCH_FILES = 100
MAX_BATCH_CHARS = 8000


class CommandError(RuntimeError):
    """外部命令（git）执行失败，携带原始退出码。"""

    def __init__(self, message: str, *, returncode: int) -> None:
        super().__init__(message)
        self.returncode = returncode


def _is_positive_int(value: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def resolve_base(base: str, *, root: Path = ROOT) -> str:
    """解析 Git 比较基线；全 0 SHA（首次推送）自动改用 Git 空树对象。"""
    if not base or not base.strip():
        raise ValueError("Git 比较基线不能为空")
    if set(base) == {"0"}:
        result = subprocess.run(
            ["git", "hash-object", "-t", "tree", "--stdin"],
            cwd=root,
            input=b"",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if result.returncode != 0:
            err = result.stderr.decode("utf-8", errors="replace").strip()
            raise CommandError(
                f"解析 Git 空树失败（退出码 {result.returncode}）：{err}",
                returncode=result.returncode,
            )
        return result.stdout.decode("utf-8").strip()
    return base


def changed_python_files(
    base: str,
    *,
    head: str | None = None,
    root: Path = ROOT,
) -> list[str]:
    """返回相对 ``base`` 新增、复制、修改或重命名的 ``.py`` / ``.pyi`` 路径（排除删除）。"""
    if head is not None and not head.strip():
        raise ValueError("比较终点 --head 不能为空")
    resolved_base = resolve_base(base, root=root)
    command = ["git", "diff", "--name-only", "-z", "--diff-filter=ACMR", resolved_base]
    if head is not None:
        command.append(head)
    command.extend(["--", *PYTHON_PATHSPECS])
    result = subprocess.run(
        command,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        err = result.stderr.decode("utf-8", errors="replace").strip()
        raise CommandError(
            f"git diff 执行失败（退出码 {result.returncode}）：{err}",
            returncode=result.returncode,
        )
    return [raw.decode("utf-8") for raw in result.stdout.split(b"\0") if raw]


def iter_path_batches(
    paths: Sequence[str],
    *,
    max_files: int = MAX_BATCH_FILES,
    max_chars: int = MAX_BATCH_CHARS,
) -> Iterator[list[str]]:
    """按文件数与字符数上限分批，避免 Windows 命令行长度超限。"""
    if not _is_positive_int(max_files):
        raise ValueError(f"max_files 必须为正整数，收到：{max_files!r}")
    if not _is_positive_int(max_chars):
        raise ValueError(f"max_chars 必须为正整数，收到：{max_chars!r}")
    batch: list[str] = []
    batch_chars = 0
    for path in paths:
        item_chars = len(path) + 1
        if batch and (len(batch) >= max_files or batch_chars + item_chars > max_chars):
            yield batch
            batch = []
            batch_chars = 0
        batch.append(path)
        batch_chars += item_chars
    if batch:
        yield batch


def check_format(
    base: str,
    *,
    head: str | None = None,
    root: Path = ROOT,
    python_executable: str = sys.executable,
    max_files: int = MAX_BATCH_FILES,
    max_chars: int = MAX_BATCH_CHARS,
) -> int:
    """对增量变更的 Python 文件执行 ``ruff format --check --diff`` 并返回退出码。"""
    paths = changed_python_files(base, head=head, root=root)
    if not paths:
        print("No changed Python files to format-check.")
        return 0
    exit_code = 0
    for batch in iter_path_batches(paths, max_files=max_files, max_chars=max_chars):
        result = subprocess.run(
            [python_executable, "-m", "ruff", "format", "--check", "--diff", "--", *batch],
            cwd=root,
            check=False,
        )
        if result.returncode != 0 and exit_code == 0:
            exit_code = result.returncode
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Git 比较基线，例如 origin/main；全 0 SHA 自动改用空树")
    parser.add_argument("--head", help="比较终点（如 HEAD）；省略时包含工作区的已跟踪改动")
    parser.add_argument("--root", type=Path, default=ROOT, help="待检查的 Git 仓库根目录")
    args = parser.parse_args(argv)
    try:
        return check_format(args.base, head=args.head, root=args.root)
    except ValueError as exc:
        print(f"参数错误：{exc}", file=sys.stderr)
        return 2
    except CommandError as exc:
        print(str(exc), file=sys.stderr)
        return exc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
