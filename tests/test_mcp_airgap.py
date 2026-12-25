"""Check import side effects without inheriting pytest's module cache."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "sandbox.patch_guard",
        "mcp.server",
        "mcp.service",
        "mcp.receipts",
        "mcp.prescreen",
        "mcp.join_cli",
        "mcp.board_signer",
        "mcp.attested",
    ],
)
def test_import_airgap(module: str) -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    probe = """
import importlib
import sys
sys.path.insert(0, sys.argv[1])
importlib.import_module('swarmlab.' + sys.argv[2])
forbidden = {'swarmlab.cluster', 'swarmlab.harness'}
loaded = sorted(name for name in sys.modules if '.'.join(name.split('.')[:2]) in forbidden)
assert not loaded, loaded
"""
    subprocess.run(
        [sys.executable, "-B", "-I", "-", str(src), module], input=probe, text=True, check=True
    )
