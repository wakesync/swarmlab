#!/usr/bin/env python3
"""Check runtime safety and telemetry network boundaries."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path
from typing import cast

FORBIDDEN_CONTRACT_CALLS = {"__import__", "importlib.import_module", "os.system", "os.popen"}

# Network modules allowed only in specific files of a layer.
NETWORK_MODULES = ("urllib", "http", "socket", "ssl", "httpx", "requests")
NETWORK_ALLOWED_FILES = {"telemetry": frozenset({"src/swarmlab/telemetry/r2_publisher.py"})}
SKIP_DIRS = {".git", ".venv", ".build", ".runs", "__pycache__", ".pytest_cache", ".ruff_cache"}


def _call_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return f"{func.value.id}.{func.attr}"
    return ""


def _import_names(node: ast.Import | ast.ImportFrom, package: str) -> Iterator[str]:
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
        return

    module = node.module or ""
    if node.level:
        module = resolve_name("." * node.level + module, package)
    yield module
    yield from (f"{module}.{alias.name}" for alias in node.names)


def _runtime_checks(tree: ast.Module, relative: Path) -> Iterator[str]:
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    aliases: dict[str, str] = {}
    scopes = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)

    def enclosing(node: ast.AST) -> ast.AST:
        while node in parents:
            node = parents[node]
            if isinstance(node, scopes):
                break
        return node

    callbacks: dict[tuple[ast.AST, str], ast.FunctionDef] = {}
    for item in ast.walk(tree):
        if isinstance(item, ast.FunctionDef):
            callbacks[enclosing(item), item.name] = item
        if isinstance(item, (ast.Import, ast.ImportFrom)):
            prefix = f"{item.module}." if isinstance(item, ast.ImportFrom) else ""
            for alias in item.names:
                aliases[alias.asname or alias.name] = prefix + alias.name

    def name(call: ast.Call) -> str:
        root, sep, attr = _call_name(call.func).partition(".")
        return aliases.get(root, root) + sep + attr

    def cleanup(body: list[ast.stmt], optional: set[str]) -> set[str]:
        """Conservative must-close analysis. Never credit a conditional-only close."""
        closed: set[str] = set()
        for stmt in body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                if name(call) == "os.close" and call.args:
                    closed.add(ast.unparse(call.args[0]))
            elif isinstance(stmt, ast.If):
                yes = cleanup(stmt.body, optional)
                no = cleanup(stmt.orelse, optional)
                closed.update(yes & no)
                for fd in yes & optional:
                    if ast.unparse(stmt.test) == f"{fd} is not None":
                        closed.add(fd)
            elif isinstance(stmt, ast.Try):
                closed.update(cleanup(stmt.finalbody, optional))
            elif (
                isinstance(stmt, ast.With)
                and len(stmt.items) == 1
                and ast.unparse(stmt.items[0].context_expr) == "contextlib.suppress(OSError)"
            ):
                closed.update(cleanup(stmt.body, optional))
            if any(
                isinstance(x, (ast.Return, ast.Raise, ast.Break, ast.Continue))
                for x in ast.walk(stmt)
            ):
                break
        return closed

    def stable(tree: ast.AST, fd: str) -> bool:
        # Conservatively reject even conditional bindings anywhere in the protected scope.
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and node.id == fd
            ):
                return False
            if isinstance(node, ast.alias) and (node.asname or node.name.split(".")[0]) == fd:
                return False
            if getattr(node, "name", None) == fd or getattr(node, "rest", None) == fd:
                return False
        return True

    def dispatched(fn: ast.FunctionDef) -> bool:
        # Fleet's reader is claimed once under a lock. Validate both owners,
        # not merely the presence of a close somewhere in the dispatcher.
        claim = callbacks.get((fn, "claim_reader"))
        worker = callbacks.get((fn, "dispatch"))
        return bool(
            claim
            and worker
            and [ast.unparse(stmt) for stmt in claim.body]
            == [
                "nonlocal owner",
                "with reader_lock:\n"
                "    previous_owner = owner\n"
                "    owner = lifecycle.claim_reader(owner, claimant)\n"
                "    return reader if previous_owner != owner else None",
            ]
            and len(worker.body) == 3
            and ast.unparse(worker.body[0]) == "reader = claim_reader('dispatcher')"
            and ast.unparse(worker.body[1]) == "if reader is None:\n    return"
            and isinstance(worker.body[2], ast.Try)
            and stable(worker.body[2], "reader")
            and "reader" in cleanup(worker.body[2].finalbody, set())
        )

    def guarded(call: ast.Call) -> bool:
        statement = parents[call]
        if not isinstance(statement, ast.Assign):
            return False
        targets = {
            ast.unparse(t)
            for t in ast.walk(statement.targets[0])
            if isinstance(t, (ast.Name, ast.Attribute)) and isinstance(t.ctx, ast.Store)
        }
        if len(targets) != 2:
            return False
        guards: list[ast.Try] = []
        child: ast.AST = statement
        while child in parents:
            parent = parents[child]
            if isinstance(parent, ast.Try) and (child in parent.body or child in parent.orelse):
                guards.append(parent)
            if child is statement:
                for _, body in ast.iter_fields(parent):
                    if isinstance(body, list) and statement in body:
                        siblings = cast(list[object], body)
                        following = siblings[siblings.index(statement) + 1 :][:2]
                        if (
                            len(following) == 2
                            and isinstance(parent, ast.FunctionDef)
                            and isinstance(following[0], ast.Assign)
                            and ast.unparse(following[0]) == "owner = 'none'"
                            and dispatched(parent)
                            and isinstance(following[1], ast.Try)
                        ):
                            outer = following[1]
                            if len(outer.finalbody) == 1 and isinstance(
                                outer.finalbody[0], ast.Try
                            ):
                                tail = outer.finalbody[0].finalbody
                                if (
                                    len(tail) == 4
                                    and ast.unparse(tail[2])
                                    == "unclaimed = claim_reader('cleanup')"
                                    and stable(tail[3], "unclaimed")
                                    and stable(outer, "reader")
                                    and "unclaimed" in cleanup(tail[3:], {"unclaimed"})
                                    and "writer" in cleanup(tail[:2], set())
                                ):
                                    return targets == {"reader", "writer"}
                        if following and isinstance(following[0], ast.Try):
                            # Only descend into a guard entered after allocation.
                            outer = following[0]
                            guards.append(outer)
                            if outer.body and isinstance(outer.body[0], ast.Try):
                                guards.append(outer.body[0])
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                break
            child = parent
        closed: set[str] = set()
        for guard in guards:
            # A transferred descriptor may be None only after the handoff
            # to the temporary that is immediately closed (model_adapter).
            optional = {
                fd
                for fd in targets
                if len(guard.body) >= 2
                and ast.unparse(guard.body[-2]) == f"fd, {fd} = ({fd}, None)"
                and ast.unparse(guard.body[-1]) == "os.close(fd)"
            }
            closed.update(cleanup(guard.finalbody, optional))
        return targets <= closed

    def lookup_keys(expr: ast.expr) -> Iterator[tuple[ast.AST, str]]:
        key = _call_name(expr)
        scope = local = enclosing(expr)
        if key.startswith(("self.", "cls.")):
            # Share attributes across methods only within the nearest class.
            while scope is not tree and not isinstance(scope, ast.ClassDef):
                scope = enclosing(scope)
            yield scope, key.split(".", 1)[1]
            return
        while True:
            if not isinstance(scope, ast.ClassDef) or scope is local:
                yield scope, key
            if scope is tree:
                return
            scope = enclosing(scope)

    constructors = {
        f"{module}.{kind}"
        for module in ("threading", "multiprocessing", "asyncio")
        for kind in ("Lock", "RLock", "Condition", "Semaphore", "BoundedSemaphore")
    }
    bindings: dict[tuple[ast.AST, str], list[ast.expr]] = {}
    for item in ast.walk(tree):
        if isinstance(item, (ast.Assign, ast.AnnAssign)) and item.value:
            for target in item.targets if isinstance(item, ast.Assign) else [item.target]:
                if isinstance(target, (ast.Name, ast.Attribute)):
                    bindings.setdefault(next(lookup_keys(target)), []).append(item.value)

    def is_lock(expr: ast.expr, seen: set[ast.expr]) -> bool:
        if expr in seen:
            return False
        seen.add(expr)
        if isinstance(expr, ast.Call):
            return name(expr) in constructors
        key = _call_name(expr)
        if "lock" in key.lower():
            return True
        for binding in lookup_keys(expr):
            if binding in bindings:
                return any(is_lock(value, seen) for value in bindings[binding])
        return False

    def resolve(expr: ast.expr, seen: set[ast.expr]) -> Iterator[ast.FunctionDef]:
        if expr in seen or not _call_name(expr):
            return
        seen.add(expr)
        for binding in lookup_keys(expr):
            if binding in callbacks:
                yield callbacks[binding]
            for value in bindings.get(binding, []):
                yield from resolve(value, seen)
            if binding in callbacks or binding in bindings:
                return

    def locks(node: ast.AST, follow: bool = True) -> bool:
        """Inspect handler body and direct local/module helpers, not transitive calls."""
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "acquire":
                return True
            if follow and any(locks(helper, False) for helper in resolve(node.func, set())):
                return True
        if isinstance(node, ast.withitem) and is_lock(node.context_expr, set()):
            return True
        return any(
            locks(child, follow)
            for child in ast.iter_child_nodes(node)
            if not isinstance(child, scopes)
        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if name(node) == "os.pipe" and not guarded(node):
            yield f"{relative}:{node.lineno}: os.pipe requires immediate try/finally closing both descriptors"
        if name(node) == "signal.signal" and len(node.args) >= 2:
            handler = node.args[1]
            if locks(handler) or any(locks(cb) for cb in resolve(handler, set())):
                yield f"{relative}:{node.lineno}: signal handler must not acquire locks"


def check_runtime(root: Path) -> list[str]:
    violations: list[str] = []
    src = root / "src"
    for path in sorted((src / "swarmlab").rglob("*.py")):
        relative = path.relative_to(root)
        parts = path.relative_to(src).parts
        if any(part in SKIP_DIRS for part in parts):
            continue
        layer = parts[1] if len(parts) > 2 else path.stem
        forbidden: tuple[str, ...] = ()
        if (
            layer in NETWORK_ALLOWED_FILES
            and relative.as_posix() not in NETWORK_ALLOWED_FILES[layer]
        ):
            forbidden = NETWORK_MODULES
        try:
            tree = ast.parse(path.read_bytes(), filename=str(relative))
        except SyntaxError as exc:
            violations.append(f"{relative}:{exc.lineno}: {exc.msg}")
            continue

        package = ".".join(parts[:-1])
        violations.extend(_runtime_checks(tree, relative))
        for node in ast.walk(tree):
            # Preserve syntactic coverage independent of lexical import order.
            if layer in {"core", "contracts", "telemetry"} and isinstance(node, ast.Call):
                call = _call_name(node.func)
                if call in FORBIDDEN_CONTRACT_CALLS:
                    violations.append(f"{relative}:{node.lineno}: {layer} cannot call {call}")
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            try:
                names = tuple(_import_names(node, package))
            except ImportError:
                violations.append(f"{relative}:{node.lineno}: invalid relative import")
                continue
            for name in forbidden:
                if any(target == name or target.startswith(f"{name}.") for target in names):
                    violations.append(f"{relative}:{node.lineno}: {layer} cannot import {name}")
    return violations


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    violations = check_runtime(root)
    for violation in violations:
        print(violation)
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
