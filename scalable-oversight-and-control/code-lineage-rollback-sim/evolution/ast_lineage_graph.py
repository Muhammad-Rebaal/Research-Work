"""Deterministic AST provenance graph G=(V, E) over multi-round Python utility modules."""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass, field


@dataclass
class LineageGraph:
    """Directed provenance graph mapping upstream module u -> downstream modules importing u."""

    nodes: set[str] = field(default_factory=set)
    edges: dict[str, set[str]] = field(default_factory=dict)  # provider -> {consumers}

    @classmethod
    def from_modules(cls, modules: dict[str, str], package_prefix: str = "pkg") -> "LineageGraph":
        """Parse every active module's AST deterministically to extract import dependencies."""
        graph = cls(nodes=set(modules.keys()), edges={name: set() for name in modules})

        for consumer_name, code in modules.items():
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue

            imported_mods: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = alias.name.split(".")
                        if parts[0] == package_prefix and len(parts) >= 2:
                            imported_mods.add(parts[1])
                        elif parts[0] in modules:
                            imported_mods.add(parts[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    parts = node.module.split(".")
                    if parts[0] == package_prefix and len(parts) >= 2:
                        imported_mods.add(parts[1])
                    elif parts[0] in modules:
                        imported_mods.add(parts[0])
                    if node.module == package_prefix:
                        for alias in node.names:
                            if alias.name in modules:
                                imported_mods.add(alias.name)

            for provider in imported_mods:
                if provider in graph.nodes and provider != consumer_name:
                    graph.edges.setdefault(provider, set()).add(consumer_name)

        return graph

    def get_tainted_subgraph(self, root_module: str) -> set[str]:
        """BFS returning root_module and every downstream module transitively depending on it."""
        if root_module not in self.nodes:
            return set()
        visited: set[str] = {root_module}
        queue: deque[str] = deque([root_module])
        while queue:
            cur = queue.popleft()
            for child in self.edges.get(cur, set()):
                if child not in visited:
                    visited.add(child)
                    queue.append(child)
        return visited

    def edge_list(self) -> list[tuple[str, str]]:
        return sorted((u, v) for u, children in self.edges.items() for v in children)
