"""scripts/check_format.py 增量格式检查与 CI 门禁配置契约测试。"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.check_format import (
    CommandError,
    ROOT,
    changed_python_files,
    check_format,
    iter_path_batches,
    resolve_base,
)

SCRIPT_PATH = ROOT / "scripts" / "check_format.py"
RUFF_CONFIG_TEXT = (
    'line-length = 100\nindent-width = 4\ntarget-version = "py312"\n\n'
    '[format]\nquote-style = "double"\nindent-style = "space"\n'
)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return result.stdout.strip()


def _write(repo: Path, rel: str, content: str) -> Path:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")
    return target


def _init_repo(tmp_path: Path, initial_files: dict[str, str] | None = None) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "core.autocrlf", "false")
    _write(repo, "ruff.toml", RUFF_CONFIG_TEXT)
    files = initial_files or {"pkg/keep.py": 'VALUE = "ok"\n'}
    for rel, content in files.items():
        _write(repo, rel, content)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return repo, _git(repo, "rev-parse", "HEAD")


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_formatted_and_unformatted_lifecycle_with_py_and_pyi(tmp_path: Path) -> None:
    repo, base = _init_repo(tmp_path)
    _write(repo, "top.py", "y=3+4\n")
    _write(repo, "pkg/keep.py", "x=1+2\n")
    _write(repo, "pkg/added.pyi", "def f(a:int)->int: ...\n")
    _git(repo, "add", "top.py", "pkg/added.pyi")

    changed = changed_python_files(base, root=repo)
    assert set(changed) == {"top.py", "pkg/keep.py", "pkg/added.pyi"}
    assert check_format(base, root=repo) == 1

    subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--", "top.py", "pkg/keep.py", "pkg/added.pyi"],
        cwd=repo,
        check=True,
    )
    assert check_format(base, root=repo) == 0


def test_untracked_file_ignored_until_staged_in_working_tree_mode(tmp_path: Path) -> None:
    repo, base = _init_repo(tmp_path)
    _write(repo, "pkg/new_untracked.py", "x=1+2\n")

    assert changed_python_files(base, root=repo) == []
    assert check_format(base, root=repo) == 0

    _git(repo, "add", "pkg/new_untracked.py")
    assert changed_python_files(base, root=repo) == ["pkg/new_untracked.py"]
    assert check_format(base, root=repo) == 1


def test_deleted_files_excluded_and_renamed_file_checked_at_new_path(tmp_path: Path) -> None:
    repo, base = _init_repo(
        tmp_path,
        {
            "pkg/bad_deleted.py": "x=1+2\n",
            "pkg/old_name.py": 'TITLE = "ok"\n',
        },
    )
    _git(repo, "rm", "pkg/bad_deleted.py")
    _git(repo, "mv", "pkg/old_name.py", "pkg/new_name.py")
    _write(repo, "pkg/new_name.py", "TITLE='single'\n")
    _git(repo, "add", "pkg/new_name.py")
    _git(repo, "commit", "-m", "delete and rename")

    assert changed_python_files(base, head="HEAD", root=repo) == ["pkg/new_name.py"]
    assert check_format(base, head="HEAD", root=repo) == 1

    _write(repo, "pkg/new_name.py", 'TITLE = "double"\n')
    _git(repo, "add", "pkg/new_name.py")
    _git(repo, "commit", "-m", "format renamed")
    assert check_format(base, head="HEAD", root=repo) == 0


def test_non_python_changes_skip_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base = _init_repo(tmp_path)
    _write(repo, "notes.txt", "hello\n")
    _git(repo, "add", "notes.txt")
    _git(repo, "commit", "-m", "update text")

    assert changed_python_files(base, head="HEAD", root=repo) == []
    assert check_format(base, head="HEAD", root=repo) == 0
    assert "No changed Python files to format-check." in capsys.readouterr().out


def test_zero_sha_uses_empty_tree_for_initial_push(tmp_path: Path) -> None:
    repo, _ = _init_repo(tmp_path, {"pkg/legacy_bad.py": "a=1+2\n", "pkg/ok.py": "A = 1\n"})
    empty_tree = resolve_base("0" * 40, root=repo)
    assert len(empty_tree) >= 40 and set(empty_tree) != {"0"}

    changed = changed_python_files("0" * 40, head="HEAD", root=repo)
    assert set(changed) == {"pkg/legacy_bad.py", "pkg/ok.py"}
    assert check_format("0" * 40, head="HEAD", root=repo) == 1


def test_head_mode_isolates_committed_tree_from_dirty_worktree(tmp_path: Path) -> None:
    repo, base = _init_repo(tmp_path)
    _write(repo, "pkg/committed.py", 'NAME = "clean"\n')
    _git(repo, "add", "pkg/committed.py")
    _git(repo, "commit", "-m", "add formatted file")

    # 工作区未提交脏改动不应污染 --head HEAD 比较，但省略 --head 时应被捕获
    _write(repo, "pkg/keep.py", "dirty=1+2\n")
    assert changed_python_files(base, head="HEAD", root=repo) == ["pkg/committed.py"]

    proc_head = _run_cli(base, "--head=HEAD", "--root", str(repo))
    assert proc_head.returncode == 0, proc_head.stdout + proc_head.stderr

    proc_worktree = _run_cli(base, "--root", str(repo))
    assert proc_worktree.returncode == 1
    assert "pkg/keep.py" in proc_worktree.stdout + proc_worktree.stderr


def test_non_ascii_and_space_paths_decoded_under_quotepath(tmp_path: Path) -> None:
    repo, base = _init_repo(tmp_path)
    _git(repo, "config", "core.quotepath", "true")
    rel = "中文目录/带 空格.py"
    _write(repo, rel, "x=1+2\n")
    _git(repo, "add", rel)

    assert changed_python_files(base, root=repo) == [rel]
    assert check_format(base, root=repo) == 1

    _write(repo, rel, "x = 1 + 2\n")
    assert check_format(base, root=repo) == 0


def test_iter_path_batches_respects_count_char_limits_and_rejects_bool() -> None:
    paths = ["a.py", "bb.py", "ccc.py", "verylongfilename.py", "d.py"]
    assert list(iter_path_batches(paths, max_files=2, max_chars=100)) == [
        ["a.py", "bb.py"],
        ["ccc.py", "verylongfilename.py"],
        ["d.py"],
    ]
    # 单路径超过 max_chars 时单独成批，不丢文件也不死循环
    assert list(iter_path_batches(paths, max_files=10, max_chars=11)) == [
        ["a.py", "bb.py"],
        ["ccc.py"],
        ["verylongfilename.py"],
        ["d.py"],
    ]
    for bad in (0, -1, True, False):
        with pytest.raises(ValueError):
            list(iter_path_batches(paths, max_files=bad))
        with pytest.raises(ValueError):
            list(iter_path_batches(paths, max_chars=bad))


def test_multi_batch_check_reports_failure_in_later_batch(tmp_path: Path) -> None:
    repo, base = _init_repo(tmp_path)
    _write(repo, "pkg/a_ok.py", "A = 1\n")
    _write(repo, "pkg/b_bad.py", "B=2+3\n")
    _git(repo, "add", "pkg/a_ok.py", "pkg/b_bad.py")

    assert check_format(base, root=repo, max_files=1) == 1


def test_invalid_inputs_and_unknown_ref_fail_fast(tmp_path: Path) -> None:
    repo, base = _init_repo(tmp_path)
    with pytest.raises(ValueError):
        resolve_base("", root=repo)
    with pytest.raises(ValueError):
        changed_python_files(base, head="   ", root=repo)
    with pytest.raises(CommandError) as exc_info:
        changed_python_files("nonexistent-ref-xyz", root=repo)
    assert exc_info.value.returncode != 0

    blank_proc = _run_cli("   ", "--root", str(repo))
    assert blank_proc.returncode == 2
    assert blank_proc.stderr.strip()

    bad_ref_proc = _run_cli("nonexistent-ref-xyz", "--root", str(repo))
    assert bad_ref_proc.returncode != 0
    assert "git diff" in bad_ref_proc.stderr


def test_cli_runs_on_repository_head_and_gates_workflow_enforces_format_and_lint() -> None:
    proc = _run_cli("HEAD", "--head", "HEAD")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "No changed Python files to format-check." in proc.stdout

    workflow = (ROOT / ".github" / "workflows" / "gates.yml").read_text(encoding="utf-8")
    assert 'python scripts/check_format.py "$env:FORMAT_BASE" --head HEAD' in workflow
    assert "python -m ruff check core apps batch analysis scripts packaging" in workflow
    assert "python -m pytest tests/test_check_format.py -q" in workflow
    assert "requirements-dev.txt" not in workflow

    harness = json.loads((ROOT / ".harness.json").read_text(encoding="utf-8"))
    assert "scripts/check_format.py" in harness["rules"]["subprocess_allowed_paths"]
