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

FORBIDDEN_IMPORTS = {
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


def check_layer_imports(root: Path) -> list[str]:
    """Report imports from prohibited layers and restricted calls in contracts."""
    violations: list[str] = []
    src = root / "src"
    for path in sorted((src / "swarmlab").rglob("*.py")):
        relative = path.relative_to(root)
        parts = path.relative_to(src).parts
        layer = parts[1] if len(parts) > 2 else path.stem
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
        for node in ast.walk(tree):
            if layer in {"contracts", "telemetry"} and isinstance(node, ast.Call):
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
            if layer == "telemetry":
                internal = {
                    ".".join(target.split(".")[:2])
                    for target in names
                    if target.startswith("swarmlab.")
                }
                if isinstance(node, ast.Import) and "swarmlab" in names:
                    internal.add("swarmlab")
                for other in sorted(internal - {"swarmlab.telemetry", "swarmlab.contracts"}):
                    violations.append(f"{relative}:{node.lineno}: telemetry cannot import {other}")
            for name in forbidden:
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
