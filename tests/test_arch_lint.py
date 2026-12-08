"""Exercise architecture, hygiene, and docs checks on synthetic trees."""

from collections.abc import Callable
from pathlib import Path
from runpy import run_path
from typing import cast

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _check(script: str, function: str) -> Callable[[Path], list[str]]:
    return cast(Callable[[Path], list[str]], run_path(str(ROOT / "scripts" / script))[function])


check_layer_imports = _check("arch_lint.py", "check_layer_imports")
check_public_hygiene = _check("arch_lint.py", "check_public_hygiene")
check_docs = _check("docs_check.py", "check_docs")


def _write(root: Path, name: str, body: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def test_repo_architecture_and_public_hygiene() -> None:
    assert check_layer_imports(ROOT) == []
    assert check_public_hygiene(ROOT) == []


@pytest.mark.parametrize(
    ("layer", "statement", "blocked"),
    [
        ("contracts", "import urllib.parse as url", "urllib"),
        ("contracts", "from .. import sandbox as sb", "swarmlab.sandbox"),
        ("sandbox", "from swarmlab import harness", "swarmlab.harness"),
        ("harness", "from swarmlab.sandbox import Backend", "swarmlab.sandbox"),
        ("adapters", "import swarmlab.cli", "swarmlab.cli"),
    ],
)
def test_forbidden_import(tmp_path: Path, layer: str, statement: str, blocked: str) -> None:
    name = f"src/swarmlab/{layer}/module.py"
    _write(tmp_path, name, f"# module\n{statement}\n")
    assert check_layer_imports(tmp_path) == [f"{name}:2: {layer} cannot import {blocked}"]


def test_allowed_imports(tmp_path: Path) -> None:
    _write(tmp_path, "src/swarmlab/harness/nested/mod.py", "from ...contracts import Task\n")
    _write(tmp_path, "src/swarmlab/contracts/mod.py", "import http_helpers\n# import http\n")
    assert check_layer_imports(tmp_path) == []


def test_public_hygiene(tmp_path: Path) -> None:
    prefixes = [
        "sk" + "-ant-",
        "gh" + "p_",
        "gh" + "o_",
        "github" + "_pat_",
        "AK" + "IA" + "X" * 16,
    ]
    pem = "-----BEGIN " + "OPENSSH PRIVATE KEY-----"
    home = "/" + "home" + "/example/config"
    mac_home = "/" + "Users" + "/example/config"
    lines = [*prefixes, pem, home, mac_home, chr(0x2014)]
    _write(tmp_path, "board/nested/notes.md", "\n".join(lines))
    _write(tmp_path, "src/module.py", f"# {chr(0x2014)}")
    _write(tmp_path, "scripts/arch_lint.py", "\n".join(lines))
    labels = ["API key prefix"] * 5 + [
        "PEM private key header",
        "absolute home path",
        "absolute home path",
        "em dash",
    ]
    assert check_public_hygiene(tmp_path) == [
        f"board/nested/notes.md:{i}: {label}" for i, label in enumerate(labels, 1)
    ]


def test_docs_resolve_relative_links(tmp_path: Path) -> None:
    _write(tmp_path, "README.md", '[Guide](docs/guide%20page.md#topic "title")\n[Board](board/)\n')
    _write(tmp_path, "docs/ARCHITECTURE.md", "[Home](../README.md)\n")
    _write(tmp_path, "docs/guide page.md", "[Topic](#topic)\n[External](https://example.com)\n")
    _write(tmp_path, "board/sub/tasks.md", "```md\n[Example](missing.md)\n```\n")
    assert check_docs(tmp_path) == []


def test_docs_report_broken_and_unlinked_pages(tmp_path: Path) -> None:
    _write(tmp_path, "README.md", "[Architecture][arch]\n[arch]: docs/ARCHITECTURE.md\n")
    _write(tmp_path, "docs/ARCHITECTURE.md", "[Missing](missing.md)\n")
    _write(tmp_path, "docs/nested/unlinked.md", "# Unlinked\n")
    _write(tmp_path, "board/tasks.md", "[Not an index](../docs/nested/unlinked.md)\n")
    assert check_docs(tmp_path) == [
        "docs/ARCHITECTURE.md:1: broken local link: missing.md",
        "docs/nested/unlinked.md: not linked from README.md, docs/ARCHITECTURE.md, CONTRIBUTING.md",
    ]
