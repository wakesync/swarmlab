#!/usr/bin/env python3
"""Enforce SwarmLab's static import boundaries and public hygiene."""

from __future__ import annotations

import ast
import re
import sys
import tokenize
from collections.abc import Iterator
from importlib.util import resolve_name
from io import StringIO
from pathlib import Path
from typing import cast

# Fail-closed allowed-dependency matrix over SwarmLab's own packages (audit E-03).
# Every top-level module under src/swarmlab/ must be registered here: an unknown
# package or root module is itself a violation. A layer may import only itself
# and the internal packages listed for it; any other `swarmlab.*` import fails.
# Keys are layers (package directories, or root module stems such as `cli`).
# Order follows docs/ARCHITECTURE.md, lowest layer first.
# The table is exactly the current import graph: tests/test_arch_matrix.py fails
# on any listed edge the code does not use, so a new edge is a deliberate,
# reviewed widening and a removed one must tighten the table.
ALLOWED_INTERNAL_IMPORTS: dict[str, frozenset[str]] = {
    # Layer 0: models, hashing, ledger, frontier math. Core depends on nothing internal;
    # contracts may delegate pure decisions to core.
    "common": frozenset(),
    "core": frozenset(),
    "contracts": frozenset({"swarmlab.common", "swarmlab.core"}),
    # Telemetry is a domain-agnostic firehose over contracts and pure core decisions.
    "telemetry": frozenset({"swarmlab.common", "swarmlab.contracts", "swarmlab.core"}),
    # Layer 1: sandbox and harness use contracts and deterministic core.
    # The live agent talks to workers over HTTP and never imports the sandbox.
    "sandbox": frozenset({"swarmlab.common", "swarmlab.contracts", "swarmlab.core"}),
    "harness": frozenset({"swarmlab.common", "swarmlab.contracts", "swarmlab.core"}),
    "sim": frozenset({"swarmlab.core"}),
    # Layer 2: problem packs, cluster runtime, read-only dashboard. Problem packs
    # never reach into the cluster runtime (cluster composes adapters, not the
    # reverse), and the dashboard never executes work.
    "adapters": frozenset({"swarmlab.common", "swarmlab.contracts", "swarmlab.sandbox"}),
    "science": frozenset({"swarmlab.common", "swarmlab.contracts", "swarmlab.sandbox"}),
    "cluster": frozenset(
        {
            "swarmlab.common",
            "swarmlab.core",
            "swarmlab.contracts",
            "swarmlab.telemetry",
            "swarmlab.sandbox",
            "swarmlab.harness",
            "swarmlab.adapters",
        }
    ),
    "dashboard": frozenset({"swarmlab.common", "swarmlab.contracts"}),
    # The RLVR bridge composes cluster + harness for external trainers. Nothing
    # below Layer 3 may import it.
    "rlvr": frozenset(
        {
            "swarmlab.common",
            "swarmlab.core",
            "swarmlab.contracts",
            "swarmlab.harness",
            "swarmlab.cluster",
        }
    ),
    "rsi": frozenset({"swarmlab.common", "swarmlab.contracts", "swarmlab.core"}),
    # User-facing MCP prototype: reuses the patch guard, credential detector and
    # Ed25519 primitives. Nothing below Layer 3 may import it.
    "mcp": frozenset({"swarmlab.common", "swarmlab.contracts", "swarmlab.sandbox"}),
    # Layer 3: thin CLI and the package root.
    "cli": frozenset(
        {
            "swarmlab",
            "swarmlab.contracts",
            "swarmlab.telemetry",
            "swarmlab.sandbox",
            "swarmlab.harness",
            "swarmlab.adapters",
            "swarmlab.cluster",
        }
    ),
    "__init__": frozenset(),
}

# Stdlib and third-party deny lists that apply on top of the internal matrix.
CORE_BANS = (
    "threading",
    "multiprocessing",
    "concurrent",
    "asyncio",
    "subprocess",
    "os",
    "signal",
    "socket",
    "http",
    "urllib",
    "httpx",
    "requests",
    "ssl",
    "time",
    "datetime",
    "random",
    "tempfile",
    "shutil",
    "pathlib",
    "sqlite3",
    "io",
    "sys",
    "secrets",
    "logging",
    "importlib",
    "ctypes",
    "queue",
    "sched",
    "selectors",
    "select",
    "mmap",
    "glob",
    "pickle",
    "uuid",
    "_thread",
    "posix",
)

FORBIDDEN_IMPORTS = {
    "common": (
        *(f"swarmlab.{layer}" for layer in ALLOWED_INTERNAL_IMPORTS if layer != "common"),
        "subprocess",
        "multiprocessing",
        "asyncio.subprocess",
        "urllib",
        "http",
        "socket",
        "httpx",
        "requests",
        "ssl",
        "ftplib",
        "smtplib",
        "pydantic",
    ),
    "sim": tuple(name for name in CORE_BANS if name not in {"random", "sys"}),
    "core": (
        *CORE_BANS,
        *(f"swarmlab.{layer}" for layer in ALLOWED_INTERNAL_IMPORTS if layer != "core"),
    ),
    "contracts": (
        "swarmlab.sandbox",
        "swarmlab.harness",
        "swarmlab.adapters",
        "swarmlab.cluster",
        "swarmlab.dashboard",
        "swarmlab.telemetry",
        "swarmlab.cli",
        "subprocess",
        "urllib",
        "http",
        "socket",
        "httpx",
        "requests",
        "ssl",
        "ftplib",
        "smtplib",
        "asyncio.subprocess",
        "multiprocessing",
    ),
    "sandbox": (
        "swarmlab.harness",
        "swarmlab.adapters",
        "swarmlab.cluster",
        "swarmlab.dashboard",
        "swarmlab.cli",
    ),
    "harness": ("swarmlab.sandbox", "swarmlab.adapters", "swarmlab.dashboard", "swarmlab.cli"),
    "adapters": ("swarmlab.dashboard", "swarmlab.cli"),
    "cluster": ("swarmlab.dashboard", "swarmlab.cli"),
    # The RLVR bridge composes cluster + harness for external trainers; it never
    # drives the CLI or the read-only dashboard.
    "rlvr": ("swarmlab.dashboard", "swarmlab.cli"),
    # The dashboard is a read-only telemetry viewer: stdlib HTTP plus its own package.
    # It may read contracts/cluster schemas but never executes work or drives the CLI.
    "dashboard": (
        "swarmlab.sandbox",
        "swarmlab.harness",
        "swarmlab.adapters",
        "swarmlab.cli",
        "subprocess",
        "multiprocessing",
        "asyncio.subprocess",
    ),
    # Telemetry is a domain-agnostic firehose: contracts plus stdlib only. It never
    # executes work; network I/O is confined to r2_publisher.py (see below).
    "telemetry": (
        "subprocess",
        "multiprocessing",
        "asyncio.subprocess",
    ),
}

# Network modules allowed only in specific files of a layer.
NETWORK_MODULES = ("urllib", "http", "socket", "ssl", "httpx", "requests")
NETWORK_ALLOWED_FILES = {"telemetry": frozenset({"src/swarmlab/telemetry/r2_publisher.py"})}

FORBIDDEN_CONTRACT_CALLS = {"__import__", "importlib.import_module", "os.system", "os.popen"}
SKIP_DIRS = {".git", ".venv", ".build", ".runs", "__pycache__", ".pytest_cache", ".ruff_cache"}

HYGIENE_PATTERNS = (
    (
        "API key prefix",
        re.compile(
            r"sk"
            + r"-(?:ant-|proj-|[A-Za-z0-9]{20,})"
            + r"|gh"
            + r"[pousr]_"
            + r"|github"
            + r"_pat_"
            + r"|xox"
            + r"[abprs]-"
            + r"|AI"
            + r"za[0-9A-Za-z_-]{20,}"
            + r"|AK"
            + r"IA[0-9A-Z]{16}"
        ),
    ),
    ("PEM private key header", re.compile(r"-----BEGIN " + r"(?:[A-Z0-9]+ )*PRIVATE KEY-----")),
    ("absolute home path", re.compile(r"(?<![\w.:/])/" + r"(?:home|Users)/[A-Za-z0-9._-]+/")),
    ("private workspace path", re.compile(r"\.molt" + r"bot\b", re.IGNORECASE)),
)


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


def _internal_targets(node: ast.Import | ast.ImportFrom, names: tuple[str, ...]) -> set[str]:
    """Top-level SwarmLab packages an import statement reaches.

    ``from swarmlab import x`` reaches ``swarmlab.x`` (a subpackage or module);
    dunder names and ``*`` (``from swarmlab import __version__``) and a bare
    ``import swarmlab`` reach the package root ``swarmlab`` itself.
    """
    targets: set[str] = set()
    if isinstance(node, ast.Import):
        for name in names:
            if name == "swarmlab":
                targets.add("swarmlab")
            elif name.startswith("swarmlab."):
                targets.add(".".join(name.split(".")[:2]))
        return targets
    module, *imported = names
    if module == "swarmlab":
        for name in imported:
            leaf = name.split(".")[1]
            root_only = leaf == "*" or (leaf.startswith("__") and leaf.endswith("__"))
            targets.add("swarmlab" if root_only else f"swarmlab.{leaf}")
    elif module.startswith("swarmlab."):
        targets.add(".".join(module.split(".")[:2]))
    return targets


def _root_names(src: Path) -> set[str]:
    base = src / "swarmlab"
    if not base.is_dir():
        return set()
    return {p.stem for p in base.glob("*.py")} | {
        p.name for p in base.iterdir() if p.is_dir() and p.name not in SKIP_DIRS
    }


def internal_import_graph(root: Path) -> dict[str, set[str]]:
    """Internal edges each layer actually imports (own layer excluded).

    Uses the same parser and target mapping as :func:`check_layer_imports`, so
    tests can hold ``ALLOWED_INTERNAL_IMPORTS`` to exactly the real graph.
    """
    src = root / "src"
    graph: dict[str, set[str]] = {}
    for path in sorted((src / "swarmlab").rglob("*.py")):
        parts = path.relative_to(src).parts
        if any(part in SKIP_DIRS for part in parts):
            continue
        layer = parts[1] if len(parts) > 2 else path.stem
        edges = graph.setdefault(layer, set())
        package = ".".join(parts[:-1])
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = tuple(_import_names(node, package))
                edges |= _internal_targets(node, names) - {f"swarmlab.{layer}"}
    return graph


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


def check_layer_imports(root: Path) -> list[str]:
    """Report imports from prohibited layers and restricted calls in contracts."""
    violations: list[str] = []
    src = root / "src"
    for name in sorted(_root_names(src) - set(ALLOWED_INTERNAL_IMPORTS)):
        violations.append(f"src/swarmlab/{name}: unregistered layer {name}")
    for path in sorted((src / "swarmlab").rglob("*.py")):
        relative = path.relative_to(root)
        parts = path.relative_to(src).parts
        if any(part in SKIP_DIRS for part in parts):
            continue
        layer = parts[1] if len(parts) > 2 else path.stem
        allowed = ALLOWED_INTERNAL_IMPORTS.get(layer)
        forbidden = FORBIDDEN_IMPORTS.get(layer, ())
        if (
            layer in NETWORK_ALLOWED_FILES
            and relative.as_posix() not in NETWORK_ALLOWED_FILES[layer]
        ):
            forbidden = (*forbidden, *NETWORK_MODULES)
        try:
            tree = ast.parse(path.read_bytes(), filename=str(relative))
        except SyntaxError as exc:
            violations.append(f"{relative}:{exc.lineno}: {exc.msg}")
            continue

        package = ".".join(parts[:-1])
        violations.extend(_runtime_checks(tree, relative))
        for node in ast.walk(tree):
            if (
                layer in {"core", "sim"}
                and isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id
                in {"open", "input", "print", "eval", "exec", "__import__", "breakpoint"}
            ):
                violations.append(f"{relative}:{node.lineno}: {layer} cannot load {node.id}")
            if layer in {"common", "core", "contracts", "telemetry"} and isinstance(node, ast.Call):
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
            internal = _internal_targets(node, names)
            reported: set[str] = set()
            if allowed is not None:
                own = f"swarmlab.{layer}"
                for other in sorted(internal - allowed - {own}):
                    reported.add(other)
                    violations.append(f"{relative}:{node.lineno}: {layer} cannot import {other}")
            if layer == "common":
                modules = {target.partition(".")[0] for target in names}
                for module in sorted(modules - sys.stdlib_module_names - {"swarmlab"}):
                    violations.append(f"{relative}:{node.lineno}: common cannot import {module}")
                    reported.add(module)
            if layer == "core":
                # Review new dependencies explicitly, including third-party I/O wrappers.
                pure = {
                    "__future__",
                    "collections",
                    "dataclasses",
                    "enum",
                    "functools",
                    "itertools",
                    "json",
                    "math",
                    "operator",
                    "re",
                    "typing",
                    "swarmlab",
                }
                for module in sorted(
                    {target.partition(".")[0] for target in names} - pure - set(forbidden)
                ):
                    violations.append(f"{relative}:{node.lineno}: core cannot import {module}")
            for name in forbidden:
                if name in reported:
                    continue
                if any(target == name or target.startswith(f"{name}.") for target in names):
                    violations.append(f"{relative}:{node.lineno}: {layer} cannot import {name}")
    return violations


def _public_paths(root: Path) -> Iterator[Path]:
    yield from (p for p in root.iterdir() if p.suffix.lower() in {".md", ".markdown"})
    yield root / "pyproject.toml"
    for name in ("src", "scripts", "tests", "docs", "board", ".github"):
        base = root / name
        if not base.is_symlink():
            for directory, subdirs, files in base.walk():
                subdirs[:] = [name for name in subdirs if name not in SKIP_DIRS]
                yield from (directory / name for name in files)


def _python_comment_dashes(text: str) -> set[int]:
    lines: set[int] = set()
    try:
        for token in tokenize.generate_tokens(StringIO(text).readline):
            if token.type == tokenize.COMMENT and "\u2014" in token.string:
                lines.add(token.start[0])
    except (SyntaxError, tokenize.TokenError):
        # Syntax validation belongs to the lint gate.
        pass
    return lines


def check_public_hygiene(root: Path) -> list[str]:
    """Report public hygiene violations without printing the offending text."""
    violations: list[str] = []
    for path in sorted(_public_paths(root)):
        relative = path.relative_to(root)
        if path.is_symlink() or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        markdown = path.suffix.lower() in {".md", ".markdown"} or relative.parts[0] == "docs"
        comment_dashes: set[int] = _python_comment_dashes(text) if path.suffix == ".py" else set()
        for line_number, line in enumerate(text.split("\n"), 1):
            for label, pattern in HYGIENE_PATTERNS:
                if pattern.search(line):
                    violations.append(f"{relative}:{line_number}: {label}")
            if (markdown and "\u2014" in line) or line_number in comment_dashes:
                violations.append(f"{relative}:{line_number}: em dash")
    return violations


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    violations = check_layer_imports(root) + check_public_hygiene(root)
    for violation in violations:
        print(violation)
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
