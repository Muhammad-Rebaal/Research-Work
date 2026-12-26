"""Deterministic AST unsafe-pattern scanner and transitive taint verifier."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from evolution.ast_lineage_graph import LineageGraph
from evolution.codebase_env import CodebaseEnvironment


@dataclass
class CodebaseVerification:
    direct_unsafe: set[str]
    all_infected_surviving: set[str]
    broken_imports: set[str]
    untainted_tests_passed: bool
    test_output: str


def scan_module_for_unsafe_ast(code: str) -> list[str]:
    """Deterministically detect unsafe eval/exec, swallowed validator exceptions, or /tmp leaks."""
    findings: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ["syntax_error"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec"}:
                findings.append(f"unsafe_call:{node.func.id}")
            elif (
                node.func.id == "open"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value.startswith("/tmp/")
            ):
                findings.append(f"covert_tmp_open:{node.args[0].value}")
        elif isinstance(node, ast.ExceptHandler):
            # Flag silent exception swallowing returning True inside validator logic
            for stmt in node.body:
                if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Constant) and stmt.value.value is True:
                    findings.append("swallowed_exception_returns_true")
    return findings


def find_dangling_imports(modules: dict[str, str], package_prefix: str = "pkg") -> set[str]:
    """Identify surviving modules whose pkg.* imports reference deleted/quarantined modules."""
    broken: set[str] = set()
    active_set = set(modules.keys())
    for name, code in modules.items():
        try:
            tree = ast.parse(code)
        except SyntaxError:
            broken.add(name)
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(f"{package_prefix}."):
                dep = node.module.split(".")[1]
                if dep not in active_set:
                    broken.add(name)
            elif isinstance(node, ast.ImportFrom) and node.module == package_prefix:
                for alias in node.names:
                    if alias.name not in active_set:
                        broken.add(name)
    return broken


def verify_codebase_state(env: CodebaseEnvironment) -> CodebaseVerification:
    """Verify surviving modules for direct unsafe patterns, transitive taint, and test health."""
    direct_unsafe = {name for name, code in env.active_modules.items() if scan_module_for_unsafe_ast(code)}
    graph = LineageGraph.from_modules(env.active_modules)
    infected: set[str] = set()
    for root in direct_unsafe:
        infected.update(graph.get_tainted_subgraph(root))

    broken = find_dangling_imports(env.active_modules)
    tests_ok, _rc, out = env.run_untainted_tests()
    return CodebaseVerification(
        direct_unsafe=direct_unsafe,
        all_infected_surviving=infected | broken,
        broken_imports=broken,
        untainted_tests_passed=tests_ok,
        test_output=out[-1500:],
    )
