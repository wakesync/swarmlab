#!/usr/bin/env python3
"""Enforce SwarmLab's static import boundaries and public hygiene."""

from __future__ import annotations

import ast
import re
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
    # Layer 0: models, hashing, ledger, frontier math. Depends on nothing internal.
    "core": frozenset(),
    "contracts": frozenset(),
    # Telemetry is a domain-agnostic firehose over contracts only.
    "telemetry": frozenset({"swarmlab.contracts"}),
    # Layer 1: sandbox and harness are siblings over contracts only.
    # The live agent talks to workers over HTTP and never imports the sandbox.
    "sandbox": frozenset({"swarmlab.contracts"}),
    "harness": frozenset({"swarmlab.contracts"}),
    # Layer 2: problem packs, cluster runtime, read-only dashboard. Problem packs
    # never reach into the cluster runtime (cluster composes adapters, not the
    # reverse), and the dashboard never executes work.
    "adapters": frozenset({"swarmlab.contracts", "swarmlab.sandbox"}),
    "cluster": frozenset(
        {
            "swarmlab.contracts",
            "swarmlab.telemetry",
            "swarmlab.sandbox",
            "swarmlab.harness",
            "swarmlab.adapters",
        }
    ),
    "dashboard": frozenset({"swarmlab.contracts"}),
    # The RLVR bridge composes cluster + harness for external trainers. Nothing
    # below Layer 3 may import it.
    "rlvr": frozenset({"swarmlab.contracts", "swarmlab.harness", "swarmlab.cluster"}),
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
FORBIDDEN_IMPORTS = {
    "core": (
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
    callbacks: dict[str, list[ast.FunctionDef]] = {}
    for item in ast.walk(tree):
        if isinstance(item, ast.FunctionDef):
            callbacks.setdefault(item.name, []).append(item)
        if isinstance(item, (ast.Import, ast.ImportFrom)):
            prefix = f"{item.module}." if isinstance(item, ast.ImportFrom) else ""
            for alias in item.names:
                aliases[alias.asname or alias.name] = prefix + alias.name

    def name(call: ast.Call) -> str:
        root, sep, attr = _call_name(call.func).partition(".")
        return aliases.get(root, root) + sep + attr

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
            if isinstance(parent, ast.Try) and child in parent.body:
                guards.append(parent)
            if child is statement:
                for _, body in ast.iter_fields(parent):
                    if isinstance(body, list) and statement in body:
                        siblings = cast(list[object], body)
                        following = siblings[siblings.index(statement) + 1 :][:1]
                        if following and isinstance(following[0], ast.Try):
                            guards.append(following[0])
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                break
            child = parent
        # The subreaper wraps the writer in an immediate inner try.
        for guard in guards.copy():
            if guard.body and isinstance(guard.body[0], ast.Try):
                guards.append(guard.body[0])
        closed = {
            ast.unparse(node.args[0])
            for guard in guards
            for stmt in guard.finalbody
            for node in ast.walk(stmt)
            if isinstance(node, ast.Call) and name(node) == "os.close" and node.args
        }
        return targets <= closed

    def locks(node: ast.AST) -> bool:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "acquire"
        ):
            return True
        if isinstance(node, ast.withitem) and _call_name(node.context_expr).lower().endswith(
            "lock"
        ):
            return True
        return any(
            locks(child)
            for child in ast.iter_child_nodes(node)
            if not isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
            )
        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if name(node) == "os.pipe" and not guarded(node):
            yield f"{relative}:{node.lineno}: os.pipe requires immediate try/finally closing both descriptors"
        if name(node) == "signal.signal" and len(node.args) >= 2:
            handler = node.args[1]
            key = handler.attr if isinstance(handler, ast.Attribute) else _call_name(handler)
            if locks(handler) or any(locks(fn) for fn in callbacks.get(key, [])):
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
                layer == "core"
                and isinstance(node, ast.Call)
                and _call_name(node.func) in {"open", "input", "print", "eval", "exec"}
            ):
                violations.append(
                    f"{relative}:{node.lineno}: core cannot call {_call_name(node.func)}"
                )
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
            internal = _internal_targets(node, names)
            reported: set[str] = set()
            if allowed is not None:
                own = f"swarmlab.{layer}"
                for other in sorted(internal - allowed - {own}):
                    reported.add(other)
                    violations.append(f"{relative}:{node.lineno}: {layer} cannot import {other}")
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
