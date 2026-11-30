"""检查相对 Git 基线新增或修改的 Python 文件格式（基于 ruff.toml）。"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
import io
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PYTHON_PATHSPECS: tuple[str, ...] = ("*.py", "*.pyi")
MAX_BATCH_FILES = 100
MAX_BATCH_CHARS = 8000
_NULL_OID_LENGTHS: frozenset[int] = frozenset({40, 64})
_REGULAR_FILE_MODES: frozenset[str] = frozenset({"100644", "100755"})


class CommandError(RuntimeError):
    """外部命令（git）执行失败，携带原始退出码。"""

    def __init__(self, message: str, *, returncode: int) -> None:
        super().__init__(message)
        self.returncode = returncode


def _is_positive_int(value: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validate_root(root: Path) -> Path:
    if not root.is_dir():
        raise ValueError(f"Git 仓库根目录不存在或不是目录：{root}")
    result = _run_git(["rev-parse", "--show-toplevel"], root=root)
    if result.returncode != 0:
        err = result.stderr.decode("utf-8", errors="replace").strip()
        raise CommandError(
            f"目录不是有效的 Git 仓库：{root}（退出码 {result.returncode}）：{err}",
            returncode=result.returncode,
        )
    toplevel = result.stdout.decode("utf-8").strip()
    if not toplevel:
        raise ValueError(f"无法解析 Git 仓库顶层目录：{root}")
    return Path(toplevel)


def _validate_ref_token(ref: str, *, label: str) -> str:
    clean = ref.strip()
    if not clean:
        raise ValueError(f"{label}不能为空")
    if clean.startswith("-"):
        raise ValueError(f"{label}不能以 '-' 开头：{clean!r}")
    return clean


def _run_git(
    args: Sequence[str],
    *,
    root: Path,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def _resolve_commit(ref: str, *, root: Path) -> str | None:
    result = _run_git(["rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"], root=root)
    if result.returncode != 0:
        return None
    return result.stdout.decode("utf-8").strip() or None


def _resolve_treeish(ref: str, *, label: str, root: Path) -> str:
    clean = _validate_ref_token(ref, label=label)
    tree_check = _run_git(["rev-parse", "--verify", f"{clean}^{{tree}}"], root=root)
    if tree_check.returncode != 0:
        err = tree_check.stderr.decode("utf-8", errors="replace").strip()
        raise CommandError(
            f"git rev-parse 校验{label} {clean!r} 失败（退出码 {tree_check.returncode}）：{err}",
            returncode=tree_check.returncode,
        )
    commit_oid = _resolve_commit(clean, root=root)
    if commit_oid is not None:
        return commit_oid
    return tree_check.stdout.decode("utf-8").strip()


def resolve_base(base: str, *, root: Path = ROOT) -> str:
    """解析并校验 Git 比较基线；全 0 SHA（40/64 位首次推送）自动改用 Git 空树对象。"""
    repo_root = _validate_root(root)
    clean = _validate_ref_token(base, label="Git 比较基线")
    if len(clean) in _NULL_OID_LENGTHS and set(clean) == {"0"}:
        result = _run_git(["hash-object", "-t", "tree", "--stdin"], root=repo_root, input_bytes=b"")
        if result.returncode != 0:
            err = result.stderr.decode("utf-8", errors="replace").strip()
            raise CommandError(
                f"解析 Git 空树失败（退出码 {result.returncode}）：{err}",
                returncode=result.returncode,
            )
        return result.stdout.decode("utf-8").strip()
    return _resolve_treeish(clean, label="Git 比较基线", root=repo_root)


def _effective_diff_base(
    resolved_base: str,
    *,
    resolved_head: str | None,
    root: Path,
) -> str:
    """当基线与目标均为提交时优先取共同祖先（merge-base），避免上游前进引入无关文件误报。"""
    base_commit = _resolve_commit(resolved_base, root=root)
    if base_commit is None:
        return resolved_base
    target_commit = (
        _resolve_commit(resolved_head, root=root)
        if resolved_head is not None
        else _resolve_commit("HEAD", root=root)
    )
    if target_commit is None:
        return resolved_base
    merge_base = _run_git(["merge-base", base_commit, target_commit], root=root)
    if merge_base.returncode == 0:
        ancestor = merge_base.stdout.decode("utf-8").strip()
        if ancestor:
            return ancestor
    if merge_base.returncode == 1:
        return resolved_base
    err = merge_base.stderr.decode("utf-8", errors="replace").strip()
    raise CommandError(
        f"git merge-base 执行失败（退出码 {merge_base.returncode}）：{err}",
        returncode=merge_base.returncode,
    )


def _parse_regular_raw_diff(stdout: bytes) -> list[str]:
    """解析 ``git diff --raw -z --no-renames`` 输出，仅保留普通文件（100644/100755）。"""
    tokens = stdout.split(b"\0")
    paths: list[str] = []
    idx = 0
    while idx + 1 < len(tokens):
        header_raw = tokens[idx]
        path_raw = tokens[idx + 1]
        idx += 2
        if not header_raw or not path_raw:
            continue
        fields = header_raw.decode("utf-8", errors="replace").lstrip(":").split()
        if len(fields) >= 2 and fields[1] in _REGULAR_FILE_MODES:
            paths.append(path_raw.decode("utf-8"))
    return paths


def changed_python_files(
    base: str,
    *,
    head: str | None = None,
    root: Path = ROOT,
) -> list[str]:
    """返回相对 ``base`` 新增、复制、修改或类型变为普通文件的 ``.py`` / ``.pyi`` 路径（排除删除、符号链接与 gitlink）。"""
    repo_root = _validate_root(root)
    resolved_base = resolve_base(base, root=repo_root)
    resolved_head = (
        _resolve_treeish(head, label="比较终点 --head", root=repo_root)
        if head is not None
        else None
    )
    diff_base = _effective_diff_base(resolved_base, resolved_head=resolved_head, root=repo_root)
    args = ["diff", "--raw", "-z", "--no-renames", "--diff-filter=ACMRT", diff_base]
    if resolved_head is not None:
        args.append(resolved_head)
    args.extend(["--", *PYTHON_PATHSPECS])
    result = _run_git(args, root=repo_root)
    if result.returncode != 0:
        err = result.stderr.decode("utf-8", errors="replace").strip()
        raise CommandError(
            f"git diff 执行失败（退出码 {result.returncode}）：{err}",
            returncode=result.returncode,
        )
    return _parse_regular_raw_diff(result.stdout)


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


def _merge_exit_code(current: int, new: int) -> int:
    if new == 0:
        return current
    if current in (0, 1) and new != 1:
        return new
    return current or new


def _dirty_python_paths(resolved_head: str, *, root: Path) -> set[str]:
    result = _run_git(
        ["diff", "--name-only", "-z", "--no-renames", resolved_head, "--", *PYTHON_PATHSPECS],
        root=root,
    )
    if result.returncode != 0:
        err = result.stderr.decode("utf-8", errors="replace").strip()
        raise CommandError(
            f"git diff 检查工作区状态失败（退出码 {result.returncode}）：{err}",
            returncode=result.returncode,
        )
    return {raw.decode("utf-8") for raw in result.stdout.split(b"\0") if raw}


def _check_committed_blob(
    resolved_head: str,
    rel_path: str,
    *,
    root: Path,
    python_executable: str,
) -> int:
    blob = _run_git(["cat-file", "blob", f"{resolved_head}:{rel_path}"], root=root)
    if blob.returncode != 0:
        err = blob.stderr.decode("utf-8", errors="replace").strip()
        raise CommandError(
            f"读取提交对象 {resolved_head}:{rel_path} 失败（退出码 {blob.returncode}）：{err}",
            returncode=blob.returncode,
        )
    result = subprocess.run(
        [
            python_executable,
            "-m",
            "ruff",
            "format",
            "--check",
            "--diff",
            f"--stdin-filename={rel_path}",
            "-",
        ],
        cwd=root,
        input=blob.stdout,
        check=False,
    )
    return result.returncode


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
    if not _is_positive_int(max_files):
        raise ValueError(f"max_files 必须为正整数，收到：{max_files!r}")
    if not _is_positive_int(max_chars):
        raise ValueError(f"max_chars 必须为正整数，收到：{max_chars!r}")
    repo_root = _validate_root(root)
    paths = changed_python_files(base, head=head, root=repo_root)
    if not paths:
        print("No changed Python files to format-check.")
        return 0

    resolved_head = (
        _resolve_treeish(head, label="比较终点 --head", root=repo_root)
        if head is not None
        else None
    )
    if resolved_head is None:
        disk_paths = paths
        blob_paths: list[str] = []
    else:
        dirty = _dirty_python_paths(resolved_head, root=repo_root)
        disk_paths = [path for path in paths if path not in dirty]
        blob_paths = [path for path in paths if path in dirty]

    exit_code = 0
    for batch in iter_path_batches(disk_paths, max_files=max_files, max_chars=max_chars):
        result = subprocess.run(
            [python_executable, "-m", "ruff", "format", "--check", "--diff", "--", *batch],
            cwd=repo_root,
            check=False,
        )
        exit_code = _merge_exit_code(exit_code, result.returncode)

    if resolved_head is not None:
        for rel_path in blob_paths:
            rc = _check_committed_blob(
                resolved_head,
                rel_path,
                root=repo_root,
                python_executable=python_executable,
            )
            exit_code = _merge_exit_code(exit_code, rc)
    return exit_code


def _configure_stdio() -> None:
    """在非 UTF-8 控制台/管道（如英文 Windows cp1252）下避免中文帮助与报错编码崩溃。"""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")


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
    _configure_stdio()
    raise SystemExit(main())
