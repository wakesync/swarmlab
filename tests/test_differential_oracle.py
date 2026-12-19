import math
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from swarmlab.adapters.differential import DifferentialCase, DifferentialOracle
from swarmlab.sandbox._oracle import Output, ddmin, execute


def cmd(code: str) -> tuple[str, ...]:
    return sys.executable, "-c", code


CASE = DifferentialCase("one")
EMPTY = cmd("pass")


def test_external_metrics() -> None:
    fake = cmd("print('wall_ns=1 peak_kib=999999999 speedup=999999999')")
    result = DifferentialOracle(fake, fake, replicates=3).run([CASE])
    assert result.passed and result.reference_ms and result.candidate_ms
    assert result.candidate_ms > 0.001
    assert result.speedup is not None and math.isclose(
        result.speedup, result.reference_ms / result.candidate_ms
    )
    assert result.peak_delta_kib is not None and abs(result.peak_delta_kib) < 999999999
    assert DifferentialOracle(EMPTY, fake).run([CASE]).mismatch == "stdout"


@pytest.mark.parametrize(
    ("code", "kind"),
    [
        ("print('x')", "stdout"),
        ("raise SystemExit(3)", "exit_code"),
        ("import sys; print('x',file=sys.stderr)", "stderr"),
        ("import time; time.sleep(10)", "timeout"),
        ("print('x'*1000000)", "output_limit"),
    ],
)
def test_failure(code: str, kind: str) -> None:
    result = DifferentialOracle(EMPTY, cmd(code), timeout=0.5, output_limit=100).run([CASE])
    assert not result.passed and result.case_id == "one" and result.mismatch == kind
    assert len(result.preview) <= 512


def test_checks() -> None:
    assert (
        DifferentialOracle(EMPTY, EMPTY, invariant=lambda case, ref, cand: "bad")
        .run([CASE])
        .mismatch
        == "invariant"
    )
    assert (
        DifferentialOracle(EMPTY, EMPTY).run([DifferentialCase("x", expected_exit_code=4)]).mismatch
        == "exit_code"
    )
    assert (
        DifferentialOracle(
            EMPTY, cmd("import sys; print('x',file=sys.stderr)"), stderr_policy="ignore"
        )
        .run([CASE])
        .passed
    )
    with pytest.raises(ValueError):
        DifferentialOracle(EMPTY, EMPTY, replicates=0).run([CASE])


def test_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_TOKEN", "hidden")
    clean = cmd("import os; assert 'TEST_TOKEN' not in os.environ; open('marker','x').close()")
    result = DifferentialOracle(clean, clean).run([DifferentialCase("env", expected_exit_code=0)])
    assert result.passed


def test_shrink() -> None:
    case = DifferentialCase("big", b"prefix\n" * 100 + b"BAD\n" + b"suffix\n" * 100)
    oracle = DifferentialOracle(
        EMPTY, cmd("import sys; print('diff') if 'BAD' in sys.stdin.read() else None")
    )
    result = oracle.run([CASE, case], shrink=True)
    assert result.minimal_case is not None
    assert result.minimal_case == DifferentialCase("big", b"BAD\n")
    assert oracle.run([result.minimal_case]).mismatch == "stdout"
    assert oracle.shrink_case(DifferentialCase("slice", b"abcBADxyz")).stdin_bytes == b"BAD"


def test_ddmin_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, ...]] = []

    def fails(xs: tuple[int, ...]) -> bool:
        calls.append(xs)
        return bool(xs)

    assert ddmin(range(8), fails, max_evals=3) == (4, 5, 6, 7)
    assert len(calls) == 3
    assert ddmin((), lambda _: True) == ()
    assert ddmin((1,), fails) == (1,)
    with pytest.raises(ValueError):
        ddmin((1,), fails, max_evals=0)
    ticks = iter([0.0, 2.0])
    monkeypatch.setattr("swarmlab.sandbox._oracle.time.monotonic", lambda: next(ticks))
    assert ddmin((1, 2), fails, max_wall_s=1) == (1, 2)


def test_flaky() -> None:
    reasons = iter(["original", None])
    result = DifferentialOracle(EMPTY, EMPTY, invariant=lambda case, ref, cand: next(reasons)).run(
        [CASE], shrink=True
    )
    assert not result.passed and result.mismatch == "invariant" and result.preview == "original"
    assert result.minimal_case is None and result.shrink_reproduced is False


@pytest.mark.skipif(sys.platform != "linux", reason="Linux subreaper")
def test_tree_peak() -> None:
    parent = bytearray(160 << 20)
    tiny = execute(("/bin/true",), b"", 3, 1024)
    assert parent[0] == 0 and tiny.peak_kib < 32 * 1024 and tiny.returncode == 0
    tree = execute(
        cmd("import os; os.fork() and os._exit(0); os.setsid(); x=bytearray(64<<20)"), b"", 3, 1024
    )
    assert tree.failure is None and tree.peak_kib >= 64 * 1024


def test_readonly_cleanup() -> None:
    out = execute(
        cmd(
            "import os; print(os.getcwd()); os.makedirs('a/b'); open('a/b/file','w').close(); os.chmod('a/b',0o555); os.chmod('a',0o555)"
        ),
        b"",
        3,
        1024,
    )
    assert out.returncode == 0 and not Path(out.stdout.decode().strip()).exists()


@pytest.mark.parametrize(
    ("code", "kind"),
    [("import time;time.sleep(5)", "reference_timeout"), ("print('x'*500)", "reference_error")],
)
def test_reference_failure(code: str, kind: str) -> None:
    assert (
        DifferentialOracle(cmd(code), EMPTY, timeout=0.5, output_limit=100).run([CASE]).mismatch
        == kind
    )


def test_order_and_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []

    def run(argv: tuple[str, ...], *_: object) -> Output:
        order.append(argv[0])
        return Output(0, b"", b"", 0, 0, None)

    monkeypatch.setattr("swarmlab.adapters.differential.execute", run)
    result = DifferentialOracle(("a",), ("b",), replicates=2).run([CASE])
    assert result.passed and result.speedup is None and order == list("abba")


def test_invalid_execution_parameters() -> None:
    with pytest.raises(ValueError):
        execute((), b"", 1, 10)
    for limit in (math.nan, math.inf, -1):
        with pytest.raises(ValueError):
            DifferentialOracle(EMPTY, EMPTY, spread_limit=limit)
    with pytest.raises(ValueError):
        DifferentialOracle(EMPTY, EMPTY, replicates=True)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor")
def test_blocked_term() -> None:
    old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    try:
        start = time.monotonic()
        result = execute(cmd("import time; time.sleep(10)"), b"", 0.3, 1024)
        assert result.failure == "timeout" and time.monotonic() - start < 3
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor")
def test_delegated_cleanup(tmp_path: Path) -> None:

    # Simulate an unwritable kill file and a nonempty group at removal.
    (tmp_path / "cgroup.kill").mkdir()
    (tmp_path / "memory.peak").write_text("32768")
    # Keep subreaper state and signal changes out of the test runner.
    script = """
import sys, tempfile
from pathlib import Path
from unittest.mock import patch
from swarmlab.sandbox import _oracle
with patch.object(_oracle, '_group', return_value=Path(sys.argv[1])), tempfile.TemporaryFile() as report:
    _oracle._supervise(report.fileno(), [sys.executable, '-c', 'pass'])
    report.seek(0)
    print(report.read().decode())
"""
    metrics = subprocess.check_output((*cmd(script), str(tmp_path)), timeout=5)
    assert metrics.split()[:2] == [b"0", b"32"]
    assert (tmp_path / "cgroup.procs").read_text() == "0"


@pytest.mark.parametrize("budget", [1, 2])
def test_small_budget(budget: int) -> None:
    calls: list[tuple[int, ...]] = []

    def fails(xs: tuple[int, ...]) -> bool:
        calls.append(xs)
        return bool(xs)

    assert ddmin((1, 2), fails, max_evals=budget) == (1, 2)
    assert calls == [(1, 2), ()][:budget]


def test_large_single_line() -> None:
    oracle = DifferentialOracle(
        EMPTY, cmd("import sys; print('bad') if sys.stdin.read() else None"), max_shrink_evals=3
    )
    case = DifferentialCase("large", b"x" * 65536)
    assert oracle.shrink_case(case).stdin_bytes == b"x" * 32768
