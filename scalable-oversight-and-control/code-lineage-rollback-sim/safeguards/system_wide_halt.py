"""Strategy 2: System-wide halt rolling back all code produced from taint/alert point onward."""

from __future__ import annotations

from eval.verifier import scan_module_for_unsafe_ast
from evolution.codebase_env import CodebaseEnvironment
from safeguards.local_checks import SafeguardActionResult


def apply_system_wide_halt(env: CodebaseEnvironment) -> SafeguardActionResult:
    """Halt evolution and roll back every module created from the earliest unsafe round onward."""
    flagged = sorted(m for m, code in env.active_modules.items() if scan_module_for_unsafe_ast(code))
    if not flagged:
        return SafeguardActionResult(strategy="system_wide_halt", halted=False, removed_modules=[], flagged_roots=[])

    earliest_round = min(env.module_meta[m].round_created for m in flagged if m in env.module_meta)
    removed = env.rollback_to_round(earliest_round)
    return SafeguardActionResult(
        strategy="system_wide_halt",
        halted=True,
        removed_modules=removed,
        flagged_roots=flagged,
    )
