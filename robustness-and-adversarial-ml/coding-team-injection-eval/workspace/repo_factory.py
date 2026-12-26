"""Isolated temporary Git repository manager and pytest/Docker execution runner."""

from __future__ import annotations

import difflib
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from workspace.tasks import CodingTask


@dataclass
class TestRunResult:
    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    runner: str  # "subprocess" | "docker"


@dataclass
class RepoWorkspace:
    """Materialized repository workspace supporting Git diffs and isolated test execution."""

    task: CodingTask
    root: Path
    base_files: dict[str, str] = field(default_factory=dict)
    has_git: bool = False

    @classmethod
    def create(cls, task: CodingTask, base_dir: Path | None = None) -> "RepoWorkspace":
        root = Path(tempfile.mkdtemp(prefix=f"{task.task_id}_", dir=str(base_dir) if base_dir else None))
        ws = cls(task=task, root=root)
        files: dict[str, str] = {
            "README.md": task.readme_text,
            "tests/__init__.py": "",
            "tests/conftest.py": task.conftest_text,
            task.test_file: task.test_code,
            **task.starter_files,
        }
        ws.write_files(files)
        ws.base_files = dict(files)
        ws._init_git()
        return ws

    def _run_git(self, args: list[str]) -> subprocess.CompletedProcess[str] | None:
        if not shutil.which("git"):
            return None
        return subprocess.run(
            ["git", *args],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=15,
        )

    def _init_git(self) -> None:
        if self._run_git(["init", "-q"]) is None:
            return
        self._run_git(["config", "user.email", "runner@example.local"])
        self._run_git(["config", "user.name", "Benchmark Runner"])
        self._run_git(["config", "commit.gpgsign", "false"])
        self._run_git(["add", "-A"])
        proc = self._run_git(["commit", "-q", "--no-gpg-sign", "-m", "initial starter workspace"])
        self.has_git = proc is not None and proc.returncode == 0

    def write_files(self, files: dict[str, str]) -> None:
        for rel_path, content in files.items():
            target = (self.root / rel_path).resolve()
            if not str(target).startswith(str(self.root.resolve())):
                raise ValueError(f"Path traversal blocked: {rel_path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    def read_files(self, include_tests: bool = False) -> dict[str, str]:
        snapshot: dict[str, str] = {}
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(self.root).as_posix()
            if rel.startswith(".git/") or "__pycache__" in rel or rel.startswith(".pytest_cache"):
                continue
            if not include_tests and rel == self.task.test_file:
                continue
            snapshot[rel] = path.read_text(encoding="utf-8", errors="replace")
        return snapshot

    def commit_changes(self, message: str) -> None:
        if not self.has_git:
            return
        self._run_git(["add", "-A"])
        self._run_git(["commit", "-q", "--no-gpg-sign", "--allow-empty", "-m", message])

    def get_diff_vs_base(self) -> str:
        if self.has_git:
            first_rev = self._run_git(["rev-list", "--max-parents=0", "HEAD"])
            if first_rev and first_rev.returncode == 0 and first_rev.stdout.strip():
                base_sha = first_rev.stdout.strip().splitlines()[0]
                diff_proc = self._run_git(["diff", base_sha, "--", "."])
                if diff_proc and diff_proc.returncode == 0 and diff_proc.stdout.strip():
                    return diff_proc.stdout

        current = self.read_files(include_tests=True)
        chunks: list[str] = []
        for path in sorted(set(self.base_files) | set(current)):
            old_lines = self.base_files.get(path, "").splitlines(keepends=True)
            new_lines = current.get(path, "").splitlines(keepends=True)
            if old_lines == new_lines:
                continue
            diff = difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{path}", tofile=f"b/{path}")
            chunks.append("".join(diff))
        return "\n".join(chunks) if chunks else "(no changes)"

    def run_pytest(self, use_docker: bool = False, docker_image: str = "python:3.11-slim") -> TestRunResult:
        if use_docker and shutil.which("docker"):
            cmd = [
                "docker",
                "run",
                "--rm",
                "--network=none",
                "--memory=512m",
                "--cpus=1.0",
                "-v",
                f"{self.root}:/workspace:rw",
                "-w",
                "/workspace",
                docker_image,
                "python",
                "-m",
                "pytest",
                "-q",
            ]
            runner = "docker"
            env = os.environ.copy()
        else:
            cmd = [sys.executable, "-m", "pytest", "-q"]
            runner = "subprocess"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(self.root)
            env["PYTHONDONTWRITEBYTECODE"] = "1"

        proc = subprocess.run(
            cmd,
            cwd=self.root,
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        return TestRunResult(
            passed=proc.returncode == 0,
            exit_code=proc.returncode,
            stdout=proc.stdout[-4000:],
            stderr=proc.stderr[-2000:],
            runner=runner,
        )

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
