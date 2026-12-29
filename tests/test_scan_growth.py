import os
import time
from pathlib import Path
from statistics import median

import pytest

from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts.fp2 import FP2_INDEX
from swarmlab.contracts.models import ProblemSpec, Verdict
from swarmlab.sandbox.anti_vacuity import (
    fp2_rust_policy_preserved,
    inline_tests_changed,
    rust_tests_preserved,
)
from swarmlab.sandbox.patch_guard import inspect_unified_diff
from swarmlab.sandbox.scan import SCAN_TIMEOUT, ScanError, bounded


@pytest.mark.parametrize(
    ("prefix", "unit", "suffix", "n"),
    [
        ("foo!(", "macro a ", ");", 900),
        ("foo!(", "mod std ", ");", 900),
        ("", "#[test] ", "fn f() {}", 24000),
        ("", "#[test] a {} else ", "{}", 900),
    ],
)
def test_shared_items(prefix: str, unit: str, suffix: str, n: int) -> None:
    def cpu(count: int) -> float:
        source = "#[test] fn t() {}\n" + prefix + unit * count + suffix
        start = time.process_time()
        assert rust_tests_preserved(source, source)
        return time.process_time() - start

    small = median(cpu(n // 4) for _ in range(3))
    large = median(cpu(n) for _ in range(3))
    assert large < 9 * small + 0.02


@pytest.mark.parametrize(
    ("prefix", "unit", "suffix", "n"),
    [
        ("{ ", "mod core ", "", 6000),
        ("", "mod std ", "{", 16000),
        (") ", "mod std ", "", 4000),
        ("", "macro_rules! assert ", "{", 4000),
        ("(" * 300, "mod core ", ")" * 300, 4000),
    ],
)
def test_partial_items(prefix: str, unit: str, suffix: str, n: int) -> None:
    def cpu(count: int) -> float:
        source = prefix + unit * count + suffix
        diff = f"--- a/lib.rs\n+++ b/lib.rs\n@@ -1 +1 @@\n-old\n+{source}\n"
        start = time.process_time()
        assert inline_tests_changed(FP2_INDEX, diff)
        return time.process_time() - start

    # Filter isolated CPU spikes (including cyclic GC) without an additive
    # allowance that can hide quadratic growth on fast machines.
    small = median(cpu(n // 4) for _ in range(3))
    large = median(cpu(n) for _ in range(3))
    assert large < 9 * small


def test_scan_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWARMLAB_SCAN_SECONDS", "0.3")
    children = Path(f"/proc/self/task/{os.getpid()}/children")
    before = children.read_text() if children.exists() else ""
    started = time.monotonic()
    with pytest.raises(ScanError, match=SCAN_TIMEOUT):
        bounded(time.sleep, 30)
    assert time.monotonic() - started < 10
    if children.exists():
        assert children.read_text() == before

    def lines(stride: int) -> str:
        return "".join(f"{i * stride % 101:03}\n" for i in range(101)) * 320

    with pytest.raises(ScanError, match=SCAN_TIMEOUT):
        bounded(fp2_rust_policy_preserved, FP2_INDEX, "lib.rs", lines(1), lines(3))
    monkeypatch.setenv("SWARMLAB_SCAN_SECONDS", "0.001")
    decision = PatchGuardGate().inspect(ProblemSpec.model_construct(), "")
    assert not decision.ok and decision.verdict is Verdict.ERROR
    assert decision.reason == SCAN_TIMEOUT


def test_worker_crash() -> None:
    with pytest.raises(ScanError, match="worker failed"):
        bounded(os._exit, 2)


def test_dafny_checkout_limit() -> None:
    path = "a" * 50005 + ".dfy"
    diff = f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-a\n+b\n"
    result = inspect_unified_diff(diff, ("*",), ())
    assert not result.ok and "path too long" in (result.reason or "")
