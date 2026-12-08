#!/usr/bin/env python3
"""Enforce SwarmLab's static import boundaries and public hygiene."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

FORBIDDEN_IMPORTS = {
    "contracts": (
        "swarmlab.sandbox",
        "swarmlab.harness",
        "swarmlab.adapters",
        "swarmlab.cli",
        "subprocess",
        "urllib",
        "http",
        "socket",
    ),
    "sandbox": ("swarmlab.harness", "swarmlab.adapters", "swarmlab.cli"),
    "harness": ("swarmlab.sandbox", "swarmlab.adapters", "swarmlab.cli"),
    "adapters": ("swarmlab.cli",),
}

HYGIENE_PATTERNS = (
    ("API key prefix", re.compile(r"sk-ant-|ghp_|gho_|github_pat_|AKIA[0-9A-Z]{16}")),
    ("PEM private key header", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")),
    ("absolute home path", re.compile(r"/(?:home|Users)/[\w.-]+/")),
)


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
    """Report imports from prohibited layers or standard library modules."""
    violations: list[str] = []
    src = root / "src"
    for path in sorted((src / "swarmlab").rglob("*.py")):
        relative = path.relative_to(root)
        parts = path.relative_to(src).parts
        layer = parts[1] if len(parts) > 2 else path.stem
        forbidden = FORBIDDEN_IMPORTS.get(layer, ())
        try:
            tree = ast.parse(path.read_bytes(), filename=str(relative))
        except SyntaxError as exc:
            violations.append(f"{relative}:{exc.lineno}: {exc.msg}")
            continue

        package = ".".join(parts[:-1])
        for node in ast.walk(tree):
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


def check_public_hygiene(root: Path) -> list[str]:
    """Report public hygiene violations without printing the offending text."""
    violations: list[str] = []
    paths = [
        root / name
        for name in ("README.md", "AGENTS.md", "CONTRIBUTING.md", "SECURITY.md", "NOTICE.md")
    ]
    for directory in ("src", "scripts", "docs", "board"):
        paths.extend((root / directory).rglob("*"))
    for path in sorted(paths):
        relative = path.relative_to(root)
        if (
            not path.is_file()
            or path.is_symlink()
            or relative.as_posix()
            in {
                "scripts/arch_lint.py",
                "tests/test_arch_lint.py",
            }
        ):
            continue
        markdown = path.suffix.lower() in {".md", ".markdown"} or relative.parts[0] == "docs"
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            for label, pattern in HYGIENE_PATTERNS:
                if pattern.search(line):
                    violations.append(f"{relative}:{line_number}: {label}")
            if markdown and "\u2014" in line:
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
