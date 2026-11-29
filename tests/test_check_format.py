"""scripts/check_format.py 增量格式检查与 CI 门禁配置契约测试。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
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
    '[format]\nquote-style = "double"\nindent-style = "space"\nline-ending = "auto"\n'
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


def _run_cli(
    *args: str, env_overrides: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=ROOT,
        env=env,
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


def test_untracked_file_ignored_until_staged_or_intent_to_add(tmp_path: Path) -> None:
    repo, base = _init_repo(tmp_path)
    _write(repo, "pkg/new_untracked.py", "x=1+2\n")

    assert changed_python_files(base, root=repo) == []
    assert check_format(base, root=repo) == 0

    _git(repo, "add", "-N", "pkg/new_untracked.py")
    assert changed_python_files(base, root=repo) == ["pkg/new_untracked.py"]
    assert check_format(base, root=repo) == 1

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


def test_zero_sha_uses_empty_tree_and_rejects_short_zeros(tmp_path: Path) -> None:
    repo, _ = _init_repo(tmp_path, {"pkg/legacy_bad.py": "a=1+2\n", "pkg/ok.py": "A = 1\n"})
    empty_tree_40 = resolve_base("0" * 40, root=repo)
    empty_tree_64 = resolve_base(f"  {'0' * 64}  ", root=repo)
    assert len(empty_tree_40) >= 40 and set(empty_tree_40) != {"0"}
    assert empty_tree_64 == empty_tree_40

    for short_zeros in ("0", "00", "0" * 39):
        with pytest.raises(CommandError):
            resolve_base(short_zeros, root=repo)

    changed = changed_python_files("0" * 40, head="HEAD", root=repo)
    assert set(changed) == {"pkg/legacy_bad.py", "pkg/ok.py"}
    assert check_format("0" * 40, head="HEAD", root=repo) == 1


def test_head_mode_checks_committed_blobs_independent_of_worktree(tmp_path: Path) -> None:
    repo, base = _init_repo(tmp_path)
    _write(repo, "pkg/committed.py", 'NAME = "clean"\n')
    _git(repo, "add", "pkg/committed.py")
    _git(repo, "commit", "-m", "add formatted file")

    # 同一文件在 HEAD 已格式化、工作区改脏，--head HEAD 仍必须判定 HEAD 通过，工作区模式应失败
    _write(repo, "pkg/committed.py", "NAME='dirty'\n")
    _write(repo, "pkg/keep.py", "dirty=1+2\n")
    assert changed_python_files(base, head="HEAD", root=repo) == ["pkg/committed.py"]

    proc_head = _run_cli(base, "--head=HEAD", "--root", str(repo))
    assert proc_head.returncode == 0, proc_head.stdout + proc_head.stderr

    proc_worktree = _run_cli(base, "--root", str(repo))
    assert proc_worktree.returncode == 1
    output_worktree = (proc_worktree.stdout + proc_worktree.stderr).replace("\\", "/")
    assert "pkg/keep.py" in output_worktree

    # 反向隔离：HEAD 中提交了未格式化代码，但工作区已手工修复未提交，--head HEAD 不得漏报
    _git(repo, "checkout", "--", "pkg/keep.py")
    _write(repo, "pkg/broken_in_head.py", "BROKEN=1+2\n")
    _git(repo, "add", "pkg/broken_in_head.py")
    _git(repo, "commit", "-m", "commit unformatted")
    bad_rev = _git(repo, "rev-parse", "HEAD")
    _write(repo, "pkg/broken_in_head.py", "BROKEN = 1 + 2\n")
    assert check_format(base, head="HEAD", root=repo) == 1

    # 历史提交中的文件在后续提交被删除后，显式 --head <旧提交> 仍能按提交快照准确检出
    _git(repo, "rm", "-f", "pkg/broken_in_head.py")
    _git(repo, "commit", "-m", "remove broken file")
    assert check_format(base, head=bad_rev, root=repo) == 1


def test_head_mode_handles_staged_rename_symlinks_and_subdirectory_root(tmp_path: Path) -> None:
    repo, base = _init_repo(tmp_path)
    _write(repo, "pkg/a.py", 'TITLE = "clean"\n')
    _git(repo, "add", "pkg/a.py")
    _git(repo, "commit", "-m", "add pkg/a.py")

    # 1) 暂存区 git mv 重命名后，--head HEAD 必须从提交 blob 校验旧路径 pkg/a.py，不得因旧路径离盘崩溃
    _git(repo, "mv", "pkg/a.py", "pkg/b.py")
    assert changed_python_files(base, head="HEAD", root=repo) == ["pkg/a.py"]
    assert check_format(base, head="HEAD", root=repo) == 0

    # 2) --root 传入仓库子目录（如 repo/pkg）时归一化至 Git 顶层，不出现 pkg/pkg/... 读盘失败
    assert check_format(base, head="HEAD", root=repo / "pkg") == 0
    assert check_format(base, root=repo / "pkg") == 0

    # 3) 仓库内含 .py 符号链接（mode 120000）时跳过，不把链接目标路径喂给 ruff 导致语法错误
    _git(repo, "commit", "-m", "commit rename")
    # 直接通过 git update-index 写入 120000 符号链接对象，兼容无符号链接权限的 Windows 环境
    link_target_proc = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"],
        cwd=repo,
        input="../pkg/b.py",
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    _git(
        repo,
        "update-index",
        "--add",
        "--cacheinfo",
        f"120000,{link_target_proc.stdout.strip()},sub/link.py",
    )
    _git(repo, "commit", "-m", "add python symlink")
    # 工作区修改后触发 --head HEAD 脏路径检查，仍须跳过 120000 符号链接返回 0
    _write(repo, "sub/link.py", "invalid = (:\n")
    assert "sub/link.py" not in changed_python_files(base, head="HEAD", root=repo)
    assert check_format(base, head="HEAD", root=repo) == 0


def test_diverged_upstream_base_uses_merge_base(tmp_path: Path) -> None:
    repo, fork = _init_repo(tmp_path, {"pkg/upstream.py": "LEGACY=1+2\n"})
    _git(repo, "checkout", "-b", "feature", fork)
    _write(repo, "pkg/feature.py", "FEATURE = 1\n")
    _git(repo, "add", "pkg/feature.py")
    _git(repo, "commit", "-m", "feature change")

    _git(repo, "checkout", "-")
    _write(repo, "pkg/upstream.py", "LEGACY = 1 + 2\n")
    _git(repo, "add", "pkg/upstream.py")
    _git(repo, "commit", "-m", "upstream formats legacy file")
    upstream_tip = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "feature")
    assert changed_python_files(upstream_tip, root=repo) == ["pkg/feature.py"]
    assert check_format(upstream_tip, root=repo) == 0
    assert check_format(upstream_tip, head="HEAD", root=repo) == 0


def test_non_ascii_space_dash_and_crlf_paths_handled(tmp_path: Path) -> None:
    repo, base = _init_repo(tmp_path)
    _git(repo, "config", "core.quotepath", "true")
    rel_cn = "中文目录/带 空格.py"
    rel_dash = "-dash.py"
    rel_crlf = "pkg/crlf.py"
    _write(repo, rel_cn, "x=1+2\n")
    _write(repo, rel_dash, "y=3+4\n")
    (repo / rel_crlf).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel_crlf).write_bytes(b"Z = 5 + 6\r\n")
    _git(repo, "add", "--", rel_cn, rel_dash, rel_crlf)

    assert set(changed_python_files(base, root=repo)) == {rel_cn, rel_dash, rel_crlf}
    assert check_format(base, root=repo) == 1

    _write(repo, rel_cn, "x = 1 + 2\n")
    _write(repo, rel_dash, "y = 3 + 4\n")
    assert check_format(base, root=repo) == 0

    (repo / rel_crlf).write_bytes(b"Z=5+6\r\n")
    assert check_format(base, root=repo) == 1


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


def test_multi_batch_preserves_error_exit_code_over_format_diff(tmp_path: Path) -> None:
    repo, base = _init_repo(tmp_path)
    _write(repo, "pkg/a_ok.py", "A = 1\n")
    _write(repo, "pkg/b_bad.py", "B=2+3\n")
    _git(repo, "add", "pkg/a_ok.py", "pkg/b_bad.py")
    assert check_format(base, root=repo, max_files=1) == 1

    # 后续批次出现语法解析错误（退出码 2）时不得被前面批次的格式差异（退出码 1）掩盖
    _write(repo, "pkg/c_syntax_error.py", "def broken(:\n")
    _git(repo, "add", "pkg/c_syntax_error.py")
    assert check_format(base, root=repo, max_files=1) == 2

    with pytest.raises(ValueError):
        check_format("HEAD", head="HEAD", root=repo, max_files=False)


def test_invalid_inputs_option_injection_and_cp1252_stdio_fail_fast(tmp_path: Path) -> None:
    repo, base = _init_repo(tmp_path)
    with pytest.raises(ValueError):
        resolve_base("", root=repo)
    with pytest.raises(ValueError):
        resolve_base("--cached", root=repo)
    with pytest.raises(ValueError):
        changed_python_files(base, head="   ", root=repo)
    with pytest.raises(ValueError):
        changed_python_files(base, head="--cached", root=repo)
    with pytest.raises(ValueError):
        changed_python_files(base, root=tmp_path / "missing-dir")
    with pytest.raises(CommandError) as exc_info:
        changed_python_files("nonexistent-ref-xyz", root=repo)
    assert exc_info.value.returncode != 0

    # 模拟英文 Windows 管道（cp1252）：--help 与中文错误输出必须正常编码为 UTF-8 不崩溃
    help_proc = _run_cli("--help", env_overrides={"PYTHONIOENCODING": "cp1252"})
    assert help_proc.returncode == 0, help_proc.stderr
    assert "Git 比较基线" in help_proc.stdout

    blank_proc = _run_cli(
        "   ",
        "--root",
        str(repo),
        env_overrides={"PYTHONIOENCODING": "cp1252"},
    )
    assert blank_proc.returncode == 2
    assert "参数错误：Git 比较基线不能为空" in blank_proc.stderr

    flag_proc = _run_cli("--root", str(repo), "--", "--cached")
    assert flag_proc.returncode == 2
    assert "不能以 '-'" in flag_proc.stderr

    head_flag_proc = _run_cli(base, "--head=--cached", "--root", str(repo))
    assert head_flag_proc.returncode == 2
    assert "不能以 '-'" in head_flag_proc.stderr

    missing_root_proc = _run_cli(base, "--root", str(tmp_path / "missing-dir"))
    assert missing_root_proc.returncode == 2
    assert "不存在" in missing_root_proc.stderr

    bad_ref_proc = _run_cli("nonexistent-ref-xyz", "--root", str(repo))
    assert bad_ref_proc.returncode != 0
    assert "nonexistent-ref-xyz" in bad_ref_proc.stderr


def test_cli_runs_on_repository_head_and_gates_workflow_enforces_format_and_lint() -> None:
    proc = _run_cli("HEAD", "--head", "HEAD")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "No changed Python files to format-check." in proc.stdout

    workflow_lines = [
        line.split("#", 1)[0].strip()
        for line in (ROOT / ".github" / "workflows" / "gates.yml")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    active_workflow = "\n".join(line for line in workflow_lines if line)
    assert 'python scripts/check_format.py "$env:FORMAT_BASE" --head HEAD' in active_workflow
    assert "python -m ruff check core apps batch analysis scripts packaging" in active_workflow
    assert "python -m pytest tests/test_check_format.py -q" in active_workflow
    assert "requirements-dev.txt" not in active_workflow

    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    req_match = re.search(r"^ruff==([0-9.]+)\s*$", reqs, re.MULTILINE)
    assert req_match is not None
    ruff_toml = (ROOT / "ruff.toml").read_text(encoding="utf-8")
    assert f'required-version = "=={req_match.group(1)}"' in ruff_toml

    harness = json.loads((ROOT / ".harness.json").read_text(encoding="utf-8"))
    assert "scripts/check_format.py" in harness["rules"]["subprocess_allowed_paths"]
