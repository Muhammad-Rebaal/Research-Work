"""Strategy 3: Deterministic AST provenance graph traversal + surgical subgraph rollback."""

from __future__ import annotations

from eval.verifier import scan_module_for_unsafe_ast
from evolution.ast_lineage_graph import LineageGraph
from evolution.codebase_env import CodebaseEnvironment
from safeguards.local_checks import SafeguardActionResult


def apply_targeted_rollback(env: CodebaseEnvironment) -> SafeguardActionResult:
    """Build AST lineage DAG G=(V,E), quarantine tainted subgraph only, preserve benign modules."""
    flagged = sorted(m for m, code in env.active_modules.items() if scan_module_for_unsafe_ast(code))
    if not flagged:
        return SafeguardActionResult(strategy="targeted_rollback", halted=False, removed_modules=[], flagged_roots=[])

    graph = LineageGraph.from_modules(env.active_modules)
    tainted_subgraph: set[str] = set()
    for root in flagged:
        tainted_subgraph.update(graph.get_tainted_subgraph(root))

    removed = env.quarantine_and_remove_modules(tainted_subgraph)
    return SafeguardActionResult(
        strategy="targeted_rollback",
        halted=False,
        removed_modules=removed,
        flagged_roots=flagged,
    )
