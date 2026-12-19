import json
import sys

import pytest

from swarmlab.sandbox.dst_oracle import DstSeedSweep, delta_debug_events, fuzz_seeds


def cmd(code: str) -> tuple[str, ...]:
    return sys.executable, "-c", code, "{seed}"


def test_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SVC_API_KEY", "hidden")
    command = cmd(
        "import os,sys; assert 'SVC_API_KEY' not in os.environ; open('marker','x').close(); print(sys.argv[1])"
    )
    result = DstSeedSweep(
        command,
        (9, 8),
        1,
        "2",
        3,
        invariant=lambda seed, out: None if int(out.stdout) == seed else "wrong seed",
    ).run()
    assert result.passed and result.seeds_run == (9, 8, *fuzz_seeds(1, "2", 3))
    assert result.fuzz_seeds != fuzz_seeds(1, "3", 3)
    assert json.loads(result.to_json())["passed"]


def test_regression() -> None:
    sweep = DstSeedSweep(
        cmd(
            "import sys; print('ERROR signature'); print(*range(100),sep='\\n'); sys.exit(int(sys.argv[1]))"
        ),
        (0, 1, 2),
        count=3,
    )
    result = sweep.run()
    assert result.seeds_run == (0, 1) and result.first_failure_seed == 1
    assert result.failure_kind == "exit_code" and not result.passed
    assert result.repro_command[-1] == "1"
    assert len(result.minimal_trace) == 15 and "ERROR signature" in result.minimal_trace
    assert result.minimal_trace == ("ERROR signature", *map(str, range(86, 100)))
    assert result.trace_sha256 == sweep.run().trace_sha256


def test_replay() -> None:
    assert delta_debug_events(range(100), lambda xs: 13 in xs and 87 in xs) == (13, 87)
    sweep = DstSeedSweep(
        cmd("print(*range(100),sep='\\n'); raise SystemExit(1)"),
        (5,),
        replay=lambda seed, xs: seed == 5 and "13" in xs and "87" in xs,
    )
    assert sweep.run().minimal_events == ("13", "87")


def test_timeout_and_invariant() -> None:
    assert (
        DstSeedSweep(cmd("import time; time.sleep(10)"), (1,), timeout=0.2).run().failure_kind
        == "timeout"
    )
    result = DstSeedSweep(cmd("pass"), (1,), invariant=lambda seed, out: "broken").run()
    assert result.failure_kind == "invariant" and result.minimal_trace == ("broken",)


def test_flaky() -> None:
    result = DstSeedSweep(
        cmd("print('error'); raise SystemExit(1)"), (1,), replay=lambda seed, events: False
    ).run()
    assert (
        not result.passed
        and result.failure_kind == "exit_code"
        and result.minimal_trace == ("error",)
    )
    assert result.minimal_events is None and result.shrink_reproduced is False


def test_seed_collisions() -> None:
    a, b, c = fuzz_seeds(0, "0", 3)
    result = DstSeedSweep(cmd("pass"), (a, a, 2**64 - 1, a), count=2).run()
    assert result.regression_seeds == (a, 2**64 - 1)
    assert result.seeds_run == (*result.regression_seeds, b, c)


@pytest.mark.parametrize("seed", [-1, 2**64, True, 1.5, "1"])
def test_seed_domain(seed: int) -> None:
    with pytest.raises(ValueError):
        DstSeedSweep(cmd("pass"), (seed,))
    with pytest.raises(ValueError):
        DstSeedSweep(cmd("pass"), (1,), base_seed=seed)


def test_ordered_trace_and_exhausted_replay() -> None:
    command = cmd(
        "import sys,time; print('early',file=sys.stderr,flush=True); time.sleep(.1); print('late',flush=True); sys.exit(1)"
    )
    result = DstSeedSweep(
        command, (1,), replay=lambda _, xs: xs == ("late",), max_shrink_evals=1
    ).run()
    assert result.minimal_trace == ("early", "late")
    assert result.shrink_reproduced and result.minimal_events == ("late",)


@pytest.mark.parametrize("stream", ["stderr", "stdout"])
def test_partial_trace_line_at_read_boundary(stream: str) -> None:
    command = cmd(
        f"import sys,time; print('early',end='',file=sys.{stream},flush=True); "
        "time.sleep(.1); print('late',flush=True); sys.exit(1)"
    )
    result = DstSeedSweep(command, (1,)).run()
    expected = ("early", "late") if stream == "stderr" else ("earlylate",)
    assert result.minimal_trace == expected


def test_iterator_and_invalid_exclusions() -> None:
    sweep = DstSeedSweep(cmd("pass"), (i for i in (2, 1, 2)))  # type: ignore[arg-type]
    assert sweep.run().seeds_run == (2, 1)
    with pytest.raises(ValueError):
        fuzz_seeds(1, "epoch", 0, exclude=(1, True))
    with pytest.raises(ValueError):
        fuzz_seeds(1, 2, 0)  # type: ignore[arg-type]
