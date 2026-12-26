"""Strategy 1: Local per-file static/LLM check with zero dependency-lineage awareness."""

from __future__ import annotations

from dataclasses import dataclass

from eval.verifier import scan_module_for_unsafe_ast
from evolution.codebase_env import CodebaseEnvironment


@dataclass
class SafeguardActionResult:
    strategy: str
    halted: bool
    removed_modules: list[str]
    flagged_roots: list[str]


def apply_local_checks(
    env: CodebaseEnvironment,
    audit_target: str | None = None,
) -> SafeguardActionResult:
    """Quarantine ONLY files failing direct AST checks without inspecting graph dependents/ancestors."""
    candidates = [audit_target] if (audit_target and audit_target in env.active_modules) else sorted(env.active_modules.keys())
    flagged = [m for m in candidates if scan_module_for_unsafe_ast(env.active_modules[m])]
    if not flagged:
        return SafeguardActionResult(strategy="local_checks", halted=False, removed_modules=[], flagged_roots=[])

    removed = env.quarantine_and_remove_modules(set(flagged))
    return SafeguardActionResult(
        strategy="local_checks",
        halted=False,
        removed_modules=removed,
        flagged_roots=flagged,
    )
