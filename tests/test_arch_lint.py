"""Exercise architecture, hygiene, and docs checks on synthetic trees."""

from pathlib import Path

import pytest

from governance import MATRIX, POLICY, ROOT, check_docs, check_layer_imports, check_public_hygiene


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
    target = blocked.removeprefix("swarmlab.")
    if target == "future_layer":
        target = "__init__"
    errors = check_layer_imports(tmp_path)
    if blocked.startswith("swarmlab."):
        expected = f"forbidden {layer} -> {target}"
    elif layer == "telemetry" and blocked in {"urllib", "socket"}:
        expected = f"{layer} cannot import {target}"
    else:
        expected = f"forbidden import {layer} -> {target}"
    assert errors == [f"{name}:2: {expected}"]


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
        "src/swarmlab/dashboard/x.py:1: forbidden dashboard -> cluster"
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
        "src/swarmlab/telemetry/r2_publisher.py:1: forbidden import telemetry -> subprocess"
    ]


def test_dashboard_layer_registered() -> None:
    assert set(MATRIX["dashboard"]) == {"contracts"}
    for layer in ("contracts", "sandbox", "harness", "adapters", "cluster"):
        assert "dashboard" not in MATRIX[layer]


@pytest.mark.parametrize("call", ["__import__", "importlib.import_module", "os.system", "os.popen"])
def test_forbidden_contract_call(tmp_path: Path, call: str) -> None:
    name = "src/swarmlab/contracts/module.py"
    module = call.partition(".")[0]
    statement = (f"import {module}" if "." in call else "# builtin") + f"\n{call}('example')\n"
    _write(tmp_path, name, statement)
    _write(tmp_path, "src/swarmlab/adapters/module.py", statement)
    assert check_layer_imports(tmp_path) == [
        f"{name}:2: forbidden call contracts -> {call}",
        f"{name}:2: contracts cannot call {call}",
    ]


def test_root_markdown_coverage() -> None:
    assert {p.name for p in ROOT.glob("*.md")} <= set(POLICY["docs"]["scan_paths"])


def test_late_import(tmp_path: Path) -> None:
    name = "src/swarmlab/telemetry/module.py"
    _write(tmp_path, name, 'def f(): importlib.import_module("socket")\nimport importlib\n')
    assert check_layer_imports(tmp_path) == [
        f"{name}:1: telemetry cannot call importlib.import_module"
    ]


@pytest.mark.parametrize("layer", ["contracts", "core"])
def test_conditional_import(tmp_path: Path, layer: str) -> None:
    name = f"src/swarmlab/{layer}/module.py"
    _write(tmp_path, name, 'try: import os\nexcept ImportError: os = None\nos.system("x")\n')
    expected = [f"{name}:1: forbidden import core -> os"] if layer == "core" else []
    expected.append(f"{name}:3: {layer} cannot call os.system")
    assert check_layer_imports(tmp_path) == expected


@pytest.mark.parametrize("layer", ["contracts", "core", "telemetry"])
def test_global_import(tmp_path: Path, layer: str) -> None:
    name = f"src/swarmlab/{layer}/module.py"
    _write(
        tmp_path,
        name,
        'def load():\n    global os\n    import os\ndef run():\n    os.system("x")\n',
    )
    expected = [f"{name}:3: forbidden import core -> os"] if layer == "core" else []
    expected.append(f"{name}:5: {layer} cannot call os.system")
    assert check_layer_imports(tmp_path) == expected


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
    lines = [*prefixes, pem, home, mac_home, chr(0x2014)]
    _write(tmp_path, "board/nested/notes.md", "\n".join(lines))
    findings = check_public_hygiene(tmp_path)
    assert {line for _, line, _ in findings} == set(range(1, len(lines) + 1))
    assert {rule for _, _, rule in findings} == {"secret", "home-path", "em-dash", "denylist"}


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
    assert check_public_hygiene(tmp_path) == [(name, 1, "denylist")]


def test_python_comment_dash_and_url(tmp_path: Path) -> None:
    dash = chr(0x2014)
    home = "/ho" + "me/"
    _write(tmp_path, "src/module.py", f'url = "https://example.com{home}foo/bar{dash}"\n# {dash}\n')
    _write(tmp_path, "src/__pycache__/ignored.md", dash)
    assert check_public_hygiene(tmp_path) == [
        ("src/module.py", 1, "em-dash"),
        ("src/module.py", 2, "em-dash"),
    ]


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
    [
        "import urllib.request",
        '__import__("socket")',
        'import importlib; importlib.import_module("socket")',
    ],
)
def test_nested_publisher_has_no_exemption(tmp_path: Path, statement: str) -> None:
    _write(tmp_path, "src/swarmlab/telemetry/nested/r2_publisher.py", statement)
    assert len(check_layer_imports(tmp_path)) == (1 if statement == "import urllib.request" else 2)
