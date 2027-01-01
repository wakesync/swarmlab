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
        ("contracts", "import httpx", "httpx"),
        ("contracts", "import requests", "requests"),
        ("contracts", "import ssl", "ssl"),
        ("contracts", "import ftplib", "ftplib"),
        ("contracts", "import smtplib", "smtplib"),
        ("contracts", "import asyncio.subprocess", "asyncio.subprocess"),
        ("contracts", "from asyncio import subprocess", "asyncio.subprocess"),
        ("contracts", "import multiprocessing", "multiprocessing"),
        ("contracts", "from .. import sandbox as sb", "swarmlab.sandbox"),
        ("contracts", "import swarmlab.cluster", "swarmlab.cluster"),
        ("sandbox", "from swarmlab import harness", "swarmlab.harness"),
        ("sandbox", "from swarmlab.cluster import coordinator", "swarmlab.cluster"),
        ("harness", "from swarmlab.sandbox import Backend", "swarmlab.sandbox"),
        ("adapters", "import swarmlab.cli", "swarmlab.cli"),
        ("cluster", "import swarmlab.cli", "swarmlab.cli"),
        ("dashboard", "import swarmlab.cli", "swarmlab.cli"),
        ("dashboard", "from swarmlab.sandbox import runner", "swarmlab.sandbox"),
        ("dashboard", "from swarmlab import harness", "swarmlab.harness"),
        ("dashboard", "import swarmlab.adapters.base", "swarmlab.adapters"),
        ("dashboard", "from .. import cli", "swarmlab.cli"),
        ("dashboard", "import subprocess", "subprocess"),
        ("contracts", "from swarmlab.dashboard import server", "swarmlab.dashboard"),
        ("sandbox", "import swarmlab.dashboard", "swarmlab.dashboard"),
        ("harness", "from swarmlab.dashboard.server import ProxySource", "swarmlab.dashboard"),
        ("adapters", "from ..dashboard import demo", "swarmlab.dashboard"),
        ("cluster", "from swarmlab.dashboard import DashboardServer", "swarmlab.dashboard"),
        ("contracts", "from swarmlab.telemetry import SwarmEvent", "swarmlab.telemetry"),
        ("telemetry", "from swarmlab import harness", "swarmlab.harness"),
        ("telemetry", "import swarmlab.sandbox", "swarmlab.sandbox"),
        ("telemetry", "from swarmlab.adapters import base", "swarmlab.adapters"),
        ("telemetry", "from ..dashboard import demo", "swarmlab.dashboard"),
        ("telemetry", "import swarmlab.cli", "swarmlab.cli"),
        ("telemetry", "import swarmlab.cluster", "swarmlab.cluster"),
        ("telemetry", "from .. import future_layer", "swarmlab.future_layer"),
        ("telemetry", "import subprocess", "subprocess"),
        ("telemetry", "import multiprocessing", "multiprocessing"),
        ("telemetry", "from asyncio import subprocess", "asyncio.subprocess"),
        ("telemetry", "import urllib.request", "urllib"),
        ("telemetry", "import socket", "socket"),
    ],
)
def test_forbidden_import(tmp_path: Path, layer: str, statement: str, blocked: str) -> None:
    name = f"src/swarmlab/{layer}/module.py"
    _write(tmp_path, name, f"# module\n{statement}\n")
    assert check_layer_imports(tmp_path) == [f"{name}:2: {layer} cannot import {blocked}"]


def test_allowed_imports(tmp_path: Path) -> None:
    _write(tmp_path, "src/swarmlab/harness/nested/mod.py", "from ...contracts import Task\n")
    _write(tmp_path, "src/swarmlab/contracts/mod.py", "import http_helpers\n# import http\n")
    _write(
        tmp_path,
        "src/swarmlab/dashboard/server.py",
        "import urllib.request\nimport http.server\nimport socket\n"
        "from swarmlab.dashboard.demo import ClusterSimulator\n"
        "from swarmlab.contracts import MetricDirection\n",
    )
    assert check_layer_imports(tmp_path) == []
    # The read-only dashboard may not pull in the cluster runtime (audit E-03 R1).
    _write(tmp_path, "src/swarmlab/dashboard/x.py", "from swarmlab.cluster.config import F\n")
    assert check_layer_imports(tmp_path) == [
        "src/swarmlab/dashboard/x.py:1: dashboard cannot import swarmlab.cluster"
    ]


def test_telemetry_network_confined_to_r2_publisher(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/swarmlab/telemetry/r2_publisher.py",
        "import urllib.request\nimport hmac\nfrom swarmlab.contracts import canonical_json\n",
    )
    assert check_layer_imports(tmp_path) == []
    _write(tmp_path, "src/swarmlab/telemetry/r2_publisher.py", "import subprocess\n")
    assert check_layer_imports(tmp_path) == [
        "src/swarmlab/telemetry/r2_publisher.py:1: telemetry cannot import subprocess"
    ]


def test_dashboard_layer_registered() -> None:
    rules = cast(
        dict[str, tuple[str, ...]],
        run_path(str(ROOT / "scripts" / "arch_lint.py"))["FORBIDDEN_IMPORTS"],
    )
    assert {"swarmlab.cli", "swarmlab.sandbox"} <= set(rules["dashboard"])
    for layer in ("contracts", "sandbox", "harness", "adapters", "cluster"):
        assert "swarmlab.dashboard" in rules[layer], layer


@pytest.mark.parametrize("call", ["__import__", "importlib.import_module", "os.system", "os.popen"])
def test_forbidden_contract_call(tmp_path: Path, call: str) -> None:
    name = "src/swarmlab/contracts/module.py"
    statement = f"{call}('example')\n"
    _write(tmp_path, name, statement)
    _write(tmp_path, "src/swarmlab/adapters/module.py", statement)
    assert check_layer_imports(tmp_path) == [f"{name}:1: contracts cannot call {call}"]


def test_public_hygiene(tmp_path: Path) -> None:
    prefixes = [
        "sk" + "-ant-",
        "sk" + "-proj-",
        "sk" + "-" + "X" * 20,
        *("gh" + suffix + "_" for suffix in "sur"),
        *("xox" + suffix + "-" for suffix in "abprs"),
        "AI" + "za" + "X" * 20,
        "gh" + "p_",
        "gh" + "o_",
        "github" + "_pat_",
        "AK" + "IA" + "X" * 16,
    ]
    pem = "-----BEGIN " + "OPENSSH PRIVATE KEY-----"
    home = "/" + "home" + "/example/config"
    mac_home = "/" + "Users" + "/example/config"
    workspace = 'Path.home() / ".molt' + 'bot/projects/example"'
    lines = [*prefixes, pem, home, mac_home, workspace, chr(0x2014)]
    _write(tmp_path, "board/nested/notes.md", "\n".join(lines))
    labels = ["API key prefix"] * len(prefixes) + [
        "PEM private key header",
        "absolute home path",
        "absolute home path",
        "private workspace path",
        "em dash",
    ]
    assert check_public_hygiene(tmp_path) == [
        f"board/nested/notes.md:{i}: {label}" for i, label in enumerate(labels, 1)
    ]


@pytest.mark.parametrize(
    "name",
    [
        "CLAUDE.md",
        "OTHER.markdown",
        "pyproject.toml",
        ".github/workflows/ci.yml",
        "src/module.py",
        "scripts/arch_lint.py",
        "tests/test_arch_lint.py",
        "docs/notes.md",
    ],
)
def test_public_hygiene_scan_coverage(tmp_path: Path, name: str) -> None:
    _write(tmp_path, name, "# " + "gh" + "p_")
    assert check_public_hygiene(tmp_path) == [f"{name}:1: API key prefix"]


def test_python_comment_dash_and_url(tmp_path: Path) -> None:
    dash = chr(0x2014)
    home = "/ho" + "me/"
    _write(tmp_path, "src/module.py", f'url = "https://example.com{home}foo/bar{dash}"\n# {dash}\n')
    _write(tmp_path, "src/__pycache__/ignored.md", dash)
    assert check_public_hygiene(tmp_path) == ["src/module.py:2: em dash"]


def test_docs_resolve_relative_links(tmp_path: Path) -> None:
    _write(tmp_path, "README.md", '[Guide](docs/guide%20page.md#topic "title")\n[Board](board/)\n')
    _write(tmp_path, "docs/ARCHITECTURE.md", "[Home](../README.md)\n")
    _write(tmp_path, "docs/guide page.md", "[Topic](#topic)\n[External](https://example.com)\n")
    _write(
        tmp_path,
        "board/sub/tasks.md",
        "```md\n[Example](missing.md)\n```\n\n    [Example](also-missing.md)\n",
    )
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


@pytest.mark.parametrize(
    "statement",
    ["import urllib.request", '__import__("socket")', 'importlib.import_module("socket")'],
)
def test_nested_publisher_has_no_exemption(tmp_path: Path, statement: str) -> None:
    _write(tmp_path, "src/swarmlab/telemetry/nested/r2_publisher.py", statement)
    assert len(check_layer_imports(tmp_path)) == 1
