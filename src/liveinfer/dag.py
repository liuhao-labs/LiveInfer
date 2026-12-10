"""Engine-agnostic top-level AST dependency DAG and topological reload ordering."""

from __future__ import annotations

import ast
from collections import deque
from pathlib import Path

from .adapter import ReloadPolicy


def discover_package_files(
    root: Path,
    package_name: str,
    *,
    only_modules: frozenset[str] | None = None,
) -> dict[str, Path]:
    """Map full module names (e.g. '<pkg>.ops') -> .py source paths under `root`.

    When `only_modules` is provided, resolve only those module names directly in O(|only_modules|)
    time without recursively globbing the entire package tree (critical for large packages like vLLM).
    """
    files: dict[str, Path] = {}
    if only_modules is not None:
        prefix = f"{package_name}."
        for mod_name in sorted(only_modules):
            if mod_name == package_name:
                init_p = root / "__init__.py"
                if init_p.is_file():
                    files[mod_name] = init_p
                continue
            if not mod_name.startswith(prefix):
                continue
            subparts = mod_name[len(prefix) :].split(".")
            py_p = root.joinpath(*subparts).with_suffix(".py")
            if py_p.is_file():
                files[mod_name] = py_p
            else:
                pkg_init = root.joinpath(*subparts, "__init__.py")
                if pkg_init.is_file():
                    files[mod_name] = pkg_init
        return files

    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root)
        if "__pycache__" in rel.parts:
            continue
        if rel.name == "__init__.py":
            if len(rel.parts) == 1:
                continue
            mod_name = ".".join((package_name, *rel.parts[:-1]))
        else:
            mod_name = ".".join((package_name, *rel.with_suffix("").parts))
        files[mod_name] = p
    return files


def extract_internal_deps(
    mod_name: str,
    source: str,
    known: set[str],
    package_name: str,
    *,
    top_level_only: bool = True,
) -> set[str]:
    """Parse Python AST to find internal package dependencies of `mod_name`.

    When `top_level_only=True` (default), function-body imports are ignored because
    they dynamically resolve `sys.modules` at call time and do not retain stale
    module bindings across hot-reloads.
    """
    deps: set[str] = set()
    tree = ast.parse(source, filename=mod_name)
    pkg_parts = mod_name.split(".")[:-1]
    prefix = f"{package_name}."

    def _resolve_relative(level: int, module: str | None, name: str | None = None) -> str | None:
        if level <= 0:
            return None
        up = level - 1
        base = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
        if not base:
            return None
        parts = list(base)
        if module:
            parts.extend(module.split("."))
        if name:
            parts.extend(name.split("."))
        # Match longest known module prefix.
        for n in range(len(parts), 1, -1):
            cand = ".".join(parts[:n])
            if cand in known and cand != mod_name:
                return cand
        return None

    def _match_absolute(full: str) -> str | None:
        if not full.startswith(prefix):
            return None
        parts = full.split(".")
        for n in range(len(parts), 1, -1):
            cand = ".".join(parts[:n])
            if cand in known and cand != mod_name:
                return cand
        return None

    def _visit(node: ast.AST) -> None:
        if top_level_only and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(node, ast.ImportFrom):
            if node.level >= 1:
                if node.module:
                    t = _resolve_relative(node.level, node.module)
                    if t:
                        deps.add(t)
                else:
                    for alias in node.names:
                        t = _resolve_relative(node.level, None, alias.name)
                        if t:
                            deps.add(t)
            elif node.level == 0 and node.module:
                t = _match_absolute(node.module)
                if t:
                    deps.add(t)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                t = _match_absolute(alias.name)
                if t:
                    deps.add(t)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return deps


def build_dependency_dag(
    files: dict[str, Path],
    policy: ReloadPolicy,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Return (deps_of, rdeps_of) across all reloadable modules defined by `policy`."""
    known = set(files.keys()) & policy.reloadable_modules
    deps_of: dict[str, set[str]] = {m: set() for m in known}
    rdeps_of: dict[str, set[str]] = {m: set() for m in known}
    for mod_name in sorted(known):
        src = files[mod_name].read_text(encoding="utf-8")
        deps = extract_internal_deps(mod_name, src, known, policy.package_name, top_level_only=True)
        deps_of[mod_name] = deps
        for d in deps:
            rdeps_of[d].add(mod_name)
    return deps_of, rdeps_of


def compute_reload_order(
    changed_modules: set[str],
    deps_of: dict[str, set[str]],
    rdeps_of: dict[str, set[str]],
    loaded_modules: set[str],
    policy: ReloadPolicy,
) -> list[str]:
    """Compute minimal transitive downstream reload set in dependency-first topological order."""
    reloadable = policy.reloadable_modules
    closure: set[str] = set()
    q = deque(m for m in changed_modules if m in reloadable)
    while q:
        m = q.popleft()
        if m in closure:
            continue
        if m not in loaded_modules and m not in changed_modules:
            continue
        closure.add(m)
        for nxt in sorted(rdeps_of.get(m, ())):
            if nxt in loaded_modules and nxt not in closure:
                q.append(nxt)

    top_rdeps: dict[str, set[str]] = {m: set() for m in closure}
    in_deg: dict[str, int] = {}
    for m in closure:
        dset = deps_of.get(m, set()) & closure
        in_deg[m] = len(dset)
        for d in dset:
            top_rdeps[d].add(m)

    ready = sorted(m for m, d in in_deg.items() if d == 0)
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in sorted(top_rdeps.get(cur, ())):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                ready.append(nxt)
                ready.sort()

    if len(order) < len(closure):
        prio = policy.cycle_priority
        remaining = sorted(closure - set(order), key=lambda m: (prio.get(m, 99), m))
        order.extend(remaining)
    return order
