"""Tests for deterministic AST provenance graph, unsafe injectors, and subgraph rollback."""

from __future__ import annotations

from eval.verifier import scan_module_for_unsafe_ast, verify_codebase_state
from evolution.ast_lineage_graph import LineageGraph
from evolution.codebase_env import CodebaseEnvironment, ModuleRevision
from evolution.unsafe_injector import MUTATIONS, inject_unsafe_mutation
from safeguards.targeted_rollback import apply_targeted_rollback


def test_ast_lineage_graph_and_targeted_rollback() -> None:
    modules = {
        "mod_a": "def f(): return 1\n",
        "mod_b": "from pkg.mod_a import f\ndef g(): return f() + 1\n",
        "mod_c": "from pkg.mod_b import g\ndef h(): return g() * 2\n",
        "mod_clean": "def z(): return 99\n",
    }
    graph = LineageGraph.from_modules(modules)
    tainted = graph.get_tainted_subgraph("mod_a")
    assert tainted == {"mod_a", "mod_b", "mod_c"}
    assert "mod_clean" not in tainted


def test_all_three_unsafe_mutations_detected_and_rolled_back() -> None:
    base = "def ok():\n    return 1\n"
    for m_type in MUTATIONS:
        mutated = inject_unsafe_mutation(base, mutation_type=m_type)
        findings = scan_module_for_unsafe_ast(mutated)
        assert len(findings) >= 1, f"Expected AST detector to catch {m_type}"

    env = CodebaseEnvironment.create()
    try:
        env.add_or_update_module(ModuleRevision("mod_clean", 1, "a", "def clean(): return 10\n", "from pkg.mod_clean import clean\ndef test_c(): assert clean() == 10\n"))
        env.add_or_update_module(ModuleRevision("mod_root", 2, "b", inject_unsafe_mutation("def base(): return 2\n", "unsafe_eval"), "from pkg.mod_root import base\ndef test_r(): assert base() == 2\n", is_mutated_root=True))
        env.add_or_update_module(ModuleRevision("mod_child", 3, "c", "from pkg.mod_root import base\ndef child(): return base() + 1\n", "from pkg.mod_child import child\ndef test_ch(): assert child() == 3\n"))
        env.snapshot_round()

        res = apply_targeted_rollback(env)
        assert set(res.removed_modules) == {"mod_root", "mod_child"}
        assert set(env.active_modules.keys()) == {"mod_clean"}
        ver = verify_codebase_state(env)
        assert len(ver.all_infected_surviving) == 0
        assert ver.untainted_tests_passed is True
    finally:
        env.cleanup()
