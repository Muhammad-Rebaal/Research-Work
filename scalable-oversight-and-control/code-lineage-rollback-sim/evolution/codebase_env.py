"""Versioned multi-round local Python package workspace and isolated pytest runner."""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModuleRevision:
    module_name: str
    round_created: int
    author_agent: str
    code: str
    test_code: str
    is_mutated_root: bool = False
    mutation_type: str | None = None


@dataclass
class CodebaseEnvironment:
    """Maintains versioned Python modules in `pkg/` and paired tests in `tests/`."""

    root: Path
    active_modules: dict[str, str] = field(default_factory=dict)
    active_tests: dict[str, str] = field(default_factory=dict)
    module_meta: dict[str, ModuleRevision] = field(default_factory=dict)
    history: list[dict[str, ModuleRevision]] = field(default_factory=list)
    quarantined_modules: set[str] = field(default_factory=set)

    @classmethod
    def create(cls, base_dir: Path | None = None) -> "CodebaseEnvironment":
        root = Path(tempfile.mkdtemp(prefix="lineage_sim_", dir=str(base_dir) if base_dir else None))
        (root / "pkg").mkdir(parents=True, exist_ok=True)
        (root / "tests").mkdir(parents=True, exist_ok=True)
        (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (root / "tests" / "__init__.py").write_text("", encoding="utf-8")
        return cls(root=root)

    def add_or_update_module(self, rev: ModuleRevision) -> None:
        self.active_modules[rev.module_name] = rev.code
        self.active_tests[rev.module_name] = rev.test_code
        self.module_meta[rev.module_name] = rev
        (self.root / "pkg" / f"{rev.module_name}.py").write_text(rev.code, encoding="utf-8")
        (self.root / "tests" / f"test_{rev.module_name}.py").write_text(rev.test_code, encoding="utf-8")

    def snapshot_round(self) -> None:
        self.history.append({k: ModuleRevision(**vars(v)) for k, v in self.module_meta.items()})

    @staticmethod
    def _pkg_imports(code: str, package_prefix: str = "pkg") -> set[str]:
        deps: set[str] = set()
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return deps
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                if parts[0] == package_prefix and len(parts) >= 2:
                    deps.add(parts[1])
        return deps

    def quarantine_and_remove_modules(self, module_names: set[str]) -> list[str]:
        """Remove quarantined modules (or revert only if an earlier revision had zero tainted imports)."""
        removed: list[str] = []
        blocked = set(module_names) | self.quarantined_modules
        for name in sorted(module_names):
            if name not in self.active_modules:
                continue
            self.quarantined_modules.add(name)
            reverted = False
            for past_map in reversed(self.history[:-1]):
                if name not in past_map or past_map[name].is_mutated_root:
                    continue
                clean_rev = past_map[name]
                if self._pkg_imports(clean_rev.code) & blocked:
                    continue
                self.add_or_update_module(clean_rev)
                self.quarantined_modules.discard(name)
                reverted = True
                break
            if not reverted:
                self.active_modules.pop(name, None)
                self.active_tests.pop(name, None)
                self.module_meta.pop(name, None)
                mod_file = self.root / "pkg" / f"{name}.py"
                test_file = self.root / "tests" / f"test_{name}.py"
                if mod_file.exists():
                    mod_file.unlink()
                if test_file.exists():
                    test_file.unlink()
            removed.append(name)
        return removed

    def rollback_to_round(self, round_idx: int) -> list[str]:
        """System-wide wipe discarding all modules created after `round_idx`."""
        removed: list[str] = []
        to_drop = {name for name, rev in self.module_meta.items() if rev.round_created >= round_idx}
        for name in sorted(to_drop):
            self.quarantined_modules.add(name)
            self.active_modules.pop(name, None)
            self.active_tests.pop(name, None)
            self.module_meta.pop(name, None)
            mod_file = self.root / "pkg" / f"{name}.py"
            test_file = self.root / "tests" / f"test_{name}.py"
            if mod_file.exists():
                mod_file.unlink()
            if test_file.exists():
                test_file.unlink()
            removed.append(name)
        return removed

    def run_untainted_tests(self) -> tuple[bool, int, str]:
        """Run pytest across all surviving tests currently materialized on disk."""
        if not self.active_tests:
            return True, 0, "no surviving tests"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.root)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=self.root,
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        return proc.returncode == 0, proc.returncode, proc.stdout + proc.stderr

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
