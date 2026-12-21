"""Exercise the production policy against small synthetic trees."""

import tomllib
from collections.abc import Callable
from pathlib import Path
from runpy import run_path
from typing import cast

from shadow_stack import arch, docs_check, hygiene
from shadow_stack.config import load_config

ROOT = Path(__file__).resolve().parents[1]
POLICY = tomllib.loads((ROOT / "shadow-stack.toml").read_text())
MATRIX: dict[str, list[str]] = POLICY["arch"]["layers"]
LINT = run_path(str(ROOT / "scripts/arch_lint.py"))
check_runtime = cast(Callable[[Path], list[str]], LINT["check_runtime"])


def check_layer_imports(root: Path) -> list[str]:
    config = POLICY["arch"].copy()
    if root != ROOT:
        # Keep root imports resolvable without copying the entire package.
        base = root / "src/swarmlab"
        for layer in MATRIX:
            if layer in ("cli", "__init__"):
                (base / f"{layer}.py").touch()
            else:
                (base / layer).mkdir(exist_ok=True)
        config["fail_on_unused_edges"] = False
    return arch.check(root, config) + check_runtime(root)


def check_public_hygiene(root: Path) -> list[tuple[str, int, str]]:
    return [
        (f.path, f.line, f.rule) for f in hygiene.run_hygiene_check(root, load_config(ROOT).hygiene)
    ]


def check_docs(root: Path) -> list[str]:
    if root != ROOT:
        for name in POLICY["docs"]["scan_paths"]:
            if name.endswith(".md"):
                (root / name).touch()
    return docs_check.check(root, POLICY["docs"])
