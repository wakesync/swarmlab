import os
import random
import subprocess
import sys
from dataclasses import replace

import pytest

from swarmlab.core import hibernation as vm
from swarmlab.core import multi_host_witness_quorum as q
from swarmlab.core import relay
from swarmlab.core import rlvr_env as env
from swarmlab.core import rlvr_session as session
from swarmlab.sim.dst_relay_rlvr_quorum import MAX_EVENTS, MAX_STEPS, InvariantFailure, Simulation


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
        "nvme retry",
        "recorded stop",
        "interrupted batch",
        "env.tick",
        "env.close",
        "env.fail",
        "vote.retry",
        "drift",
    } <= a.counts.keys()
    assert Simulation(1).event_trace_digest != Simulation(2).event_trace_digest
    assert 0 < a.clock <= 128 * MAX_EVENTS * 3


def test_process_replay() -> None:
    script = "from swarmlab.sim.dst_relay_rlvr_quorum import Simulation; s=Simulation(71); s.run(80); print(s.event_trace_digest)"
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


def test_event_bound() -> None:
    s = Simulation(0)
    s.events = MAX_EVENTS
    with pytest.raises(InvariantFailure, match=r"event bound$"):
        s.event("overflow")


@pytest.mark.parametrize(
    ("module", "method", "reason"),
    [
        (relay, "can_promote_frontier", "partial quorum"),
        (q.Booking, "matches", "booking identity"),
        (q, "capacity", "inv_capacity"),
        (q, "retry_post", "ambiguous resend"),
        (vm, "check_hibernation_eligibility", "witness sleep"),
    ],
)
def test_policy_mutants(
    monkeypatch: pytest.MonkeyPatch, module: object, method: str, reason: str
) -> None:
    def allow(*args: object, **kwargs: object) -> object:
        return vm.EligibilityDenial.ELIGIBLE if module is vm else True

    monkeypatch.setattr(module, method, allow)
    check_failure(reason)


def check_failure(reason: str) -> None:
    s = Simulation(1)
    with pytest.raises(InvariantFailure) as caught:
        s.run(64)
    assert (
        str(caught.value)
        == f"(seed=1, step={s.steps}, tick={s.clock}, digest={s.event_trace_digest}) {reason}"
    )


def test_half_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    step = session.Lifecycle.step

    def weak(
        model: session.Lifecycle, state: session.Session, action: tuple[str, int]
    ) -> session.Session:
        return replace(step(model, state, action), slots=(1, 0))

    monkeypatch.setattr(session.Lifecycle, "step", weak)
    check_failure("atomic slots")


def test_lost_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    transition = env.transition

    def weak(state: env.Env, op: str, *, limit: int) -> env.Outcome:
        out = transition(state, op, limit=limit)
        if op == "fail" and state.call == "publish":
            return env.Outcome(True, replace(out.post, evidence="none"))
        return out

    monkeypatch.setattr(env, "transition", weak)
    check_failure("saved evidence")


def test_context(monkeypatch: pytest.MonkeyPatch) -> None:
    failure = ValueError("unexpected")

    def broken(*args: object) -> None:
        raise failure

    monkeypatch.setattr(relay, "select_seed", broken)
    s = Simulation(7)
    with pytest.raises(InvariantFailure) as caught:
        s.run(1)
    assert caught.value.__cause__ is failure
    assert (
        str(caught.value)
        == f"(seed=7, step=1, tick={s.clock}, digest={s.event_trace_digest}) unexpected"
    )
