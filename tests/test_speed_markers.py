"""Speed markers from tests/conftest.py (audit E-08)."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from runpy import run_path
from typing import cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
is_slow = cast(Callable[[str], bool], run_path(str(ROOT / "tests" / "conftest.py"))["is_slow"])


@pytest.mark.parametrize(
    ("nodeid", "slow"),
    [
        ("tests/test_firecracker_cluster.py::test_anything", True),
        ("tests/test_quint_specs.py::test_lifecycle_simulations", True),
        ("tests/test_dashboard.py::test_proxy_refuses_upstream_redirects[301]", True),
        ("tests/test_frontier_properties.py::test_permutation_invariance", True),
        ("tests/test_dashboard.py::test_render_static_html", False),
        ("tests/test_contracts_ledger.py::test_roundtrip", False),
        ("tests/test_speed_markers.py::test_classification", False),
    ],
)
def test_classification(nodeid: str, slow: bool) -> None:
    assert is_slow(nodeid) is slow


def test_every_item_gets_exactly_one_speed_marker(request: pytest.FixtureRequest) -> None:
    node = cast(pytest.Item, getattr(request, "node"))  # noqa: B009
    names = {mark.name for mark in node.iter_markers()}
    assert len(names & {"fast", "slow"}) == 1


class _Item:
    """Just enough of pytest.Item for pytest_collection_modifyitems."""

    def __init__(self, nodeid: str, *explicit: str) -> None:
        self.nodeid = nodeid
        self.marks = set(explicit)

    def get_closest_marker(self, name: str) -> object:
        return name if name in self.marks else None

    def add_marker(self, mark: pytest.MarkDecorator) -> None:
        self.marks.add(mark.name)


@pytest.mark.parametrize("explicit", ["fast", "slow"])
@pytest.mark.parametrize(
    "nodeid",
    ["tests/test_firecracker_cluster.py::test_x", "tests/test_contracts_ledger.py::test_x"],
)
def test_explicit_marker_wins_over_table(explicit: str, nodeid: str) -> None:
    modify = run_path(str(ROOT / "tests" / "conftest.py"))["pytest_collection_modifyitems"]
    item = _Item(nodeid, explicit)
    modify(None, [item])
    assert item.marks == {explicit}


@pytest.mark.slow
def test_markers_registered_and_fast_subset_excludes_slow() -> None:
    """``-m fast`` and ``-m slow`` partition the collected suite (strict markers)."""

    def collect(expr: str) -> set[str]:
        proc = subprocess.run(
            (
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "--collect-only",
                # Drop the configured -q so one -q lists node ids (-qq only counts).
                "-o",
                "addopts=",
                "-q",
                "--strict-markers",
                "-p",
                "no:cacheprovider",
                "-m",
                expr,
                "tests/test_speed_markers.py",
                "tests/test_gateway_lease.py",
            ),
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        return {line for line in proc.stdout.splitlines() if "::" in line}

    fast, slow, everything = collect("fast"), collect("slow"), collect("fast or slow")
    assert fast and slow
    assert fast.isdisjoint(slow) and fast | slow == everything
    assert any("through_real_gateway" in item for item in slow)
    assert not any("through_real_gateway" in item for item in fast)
