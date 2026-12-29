import os
import random
import subprocess
import sys

import pytest

from swarmlab.core import adapter_subreaper as sub
from swarmlab.core import durable_recovery as disk
from swarmlab.core import harness_grounding as ground
from swarmlab.core import sandbox_witness as witness
from swarmlab.core import srps_harness_rsi as rsi
from swarmlab.sim.dst_adapter_recovery import MAX_EVENTS, MAX_STEPS, InvariantFailure, Simulation


def test_coverage_and_chunked_replay() -> None:
    state = random.getstate()
    a = Simulation(1)
    a.run(128)
    b = Simulation(1)
    b.run(64)
    b.run(64)
    assert state == random.getstate()
    assert (a.clock, a.counts, a.event_trace_digest) == (b.clock, b.counts, b.event_trace_digest)
    assert len(bytes.fromhex(a.event_trace_digest)) == 32
    assert {
        "stage ceiling",
        "stage losses",
        "train rejection",
        "status mismatch",
        "non-pass metric",
        "cut",
        "damaged",
        "restore",
        "execute_rollback",
        "stop",
        *(
            "mutant." + f
            for f in (
                "accept",
                "reject",
                "inconclusive",
                "cut",
                "timeout",
                "killed",
                "weaker",
                "raised",
            )
        ),
    } <= a.counts.keys()
    assert Simulation(1).event_trace_digest != Simulation(2).event_trace_digest
    assert 0 < a.clock <= 128 * MAX_EVENTS * 3


def test_process_replay() -> None:
    script = "from swarmlab.sim.dst_adapter_recovery import Simulation; s=Simulation(71); s.run(80); print(s.event_trace_digest)"
    s = Simulation(71)
    s.run(80)
    for salt in ("1", "724"):
        assert (
            subprocess.check_output(
                [sys.executable, "-B", "-c", script],
                env={**os.environ, "PYTHONHASHSEED": salt},
                text=True,
                timeout=20,
            ).strip()
            == s.event_trace_digest
        )


@pytest.mark.parametrize("value", [True, False, -1, 1.0, 2**64])
def test_bounds(value: int) -> None:
    with pytest.raises(ValueError, match="seed"):
        Simulation(value)
    with pytest.raises(ValueError, match="steps"):
        Simulation(0).run(value)


def test_cumulative_bounds() -> None:
    s = Simulation(0)
    s.run(1)
    for n in (0, MAX_STEPS, MAX_STEPS + 1):
        with pytest.raises(ValueError, match="steps"):
            s.run(n)
    s.events = MAX_EVENTS
    with pytest.raises(AssertionError, match=r"event bound$"):
        s.event("overflow")


@pytest.mark.parametrize(
    ("module", "function", "result", "reason"),
    [
        (sub, "should_signal_group", True, "inv_no_stale_pgid_signal"),
        (witness, "exit_class", "nonzero", "docker cleanup"),
        (witness, "run_observation", "zero", "mutant evidence"),
        (ground, "first_mismatch", None, "observation identity"),
        (ground, "reward_class", "improving", "reward identity"),
        (rsi, "admit_proposer_splits", True, "inv_proposer_blinded"),
        (rsi, "admit_harness_promotion", None, "train rejection"),
        (rsi, "visible_result", "PASS", "inv_proposer_blinded"),
    ],
)
def test_mutants(
    monkeypatch: pytest.MonkeyPatch, module: object, function: str, result: object, reason: str
) -> None:
    def weak(*args: object, **kwargs: object) -> object:
        return result

    monkeypatch.setattr(module, function, weak)
    s = Simulation(1)
    with pytest.raises(AssertionError) as failure:
        s.run(64)
    assert str(failure.value).split(") ", 1)[1].split(":", 1)[0] == reason


@pytest.mark.parametrize(
    "failure", [AssertionError("bad"), ValueError("bad"), KeyError("bad"), IndexError("bad")]
)
def test_context(monkeypatch: pytest.MonkeyPatch, failure: Exception) -> None:
    def broken(*args: object) -> None:
        raise failure

    monkeypatch.setattr(disk, "apply", broken)
    s = Simulation(7)
    with pytest.raises(AssertionError) as caught:
        s.run(1)
    assert caught.value.__cause__ is failure
    assert (
        str(caught.value)
        == f"(seed=7, step=1, tick={s.clock}, digest={s.event_trace_digest}) {failure}"
    )


def test_overspend(monkeypatch: pytest.MonkeyPatch) -> None:
    admit = disk.admit

    def weak(state: disk.Round, request: disk.Request, rules: disk.Rules) -> tuple[disk.Fact, ...]:
        if isinstance(request, disk.Reserve):
            return (disk.Reserved(request.agent, request.ceiling),)
        return admit(state, request, rules)

    monkeypatch.setattr(disk, "admit", weak)
    with pytest.raises(AssertionError, match=r"\) budget cap$"):
        Simulation(2).run(1)


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (sub.AdapterSubreaperState(p_read_closed=2), "inv_no_double_close"),
        (sub.AdapterSubreaperState(phase="settled"), "inv_pipes_closed_on_settle"),
        (
            sub.AdapterSubreaperState(outcome="ok", target_exit="nonzero"),
            "inv_exit_status_preserved",
        ),
        (sub.AdapterSubreaperState(stale_pgid_signal=True), "inv_no_stale_pgid_signal"),
    ],
)
def test_exact_adapter_oracle(
    monkeypatch: pytest.MonkeyPatch, bad: sub.AdapterSubreaperState, reason: str
) -> None:
    def corrupt(state: sub.AdapterSubreaperState, event: sub.Event) -> sub.AdapterSubreaperState:
        return bad

    monkeypatch.setattr(sub, "transition", corrupt)
    s = Simulation(4)
    with pytest.raises(AssertionError) as caught:
        s.run(1)
    assert (
        str(caught.value)
        == f"(seed=4, step=1, tick={s.clock}, digest={s.event_trace_digest}) {reason}"
    )


def test_direct_context() -> None:
    s = Simulation(9)
    with pytest.raises(InvariantFailure) as caught:
        s.require(False, "probe")
    assert str(caught.value) == f"(seed=9, step=0, tick=0, digest={s.event_trace_digest}) probe"


@pytest.mark.parametrize("reason", ["stage ceiling", "stage losses"])
def test_stage_guard_mutant(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    admit = disk.admit

    def weak(state: disk.Round, request: disk.Request, rules: disk.Rules) -> tuple[disk.Fact, ...]:
        if isinstance(request, disk.Stage) and (
            request.cost > 3 if reason == "stage ceiling" else request.losses != state.losses
        ):
            return (disk.Settled(request.agent, "staged", request.cost),)
        return admit(state, request, rules)

    monkeypatch.setattr(disk, "admit", weak)
    with pytest.raises(InvariantFailure, match=reason):
        Simulation(2).recovery()


def test_false_improvement(monkeypatch: pytest.MonkeyPatch) -> None:
    classify = ground.reward_class

    def weak(verdict: str, **flags: bool) -> str:
        if verdict == "rejected_vacuous" and flags["improving"]:
            return "improving"
        return classify(verdict, **flags)

    monkeypatch.setattr(ground, "reward_class", weak)
    with pytest.raises(InvariantFailure, match="non-pass metric"):
        Simulation(2).grounding("rejected_vacuous")
