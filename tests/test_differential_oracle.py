import sys

import pytest

from swarmlab.adapters.differential import DifferentialCase, DifferentialOracle


def cmd(code: str) -> tuple[str, ...]:
    return sys.executable, "-c", code


CASE = DifferentialCase("one")
EMPTY = cmd("pass")


def test_external_metrics() -> None:
    fake = cmd("print('wall_ns=1 peak_kib=999999999 speedup=999999999')")
    result = DifferentialOracle(fake, fake, replicates=3).run([CASE])
    assert result.passed and result.reference_ms and result.candidate_ms
    assert result.candidate_ms > 0.001
    assert result.speedup == pytest.approx(result.reference_ms / result.candidate_ms)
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
