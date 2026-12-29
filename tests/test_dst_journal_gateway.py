import os
import random
import subprocess
import sys
from dataclasses import replace

import pytest

from swarmlab.core import firecracker_thin_handoff as handoff
from swarmlab.core import gateway_lease as lease
from swarmlab.core import inference_gateway as inference
from swarmlab.core import thin_storage as thin
from swarmlab.core import ticket_issuer_outbox as outbox
from swarmlab.sim.dst_journal_gateway import MAX_EVENTS, MAX_STEPS, Simulation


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
    assert 0 < a.clock <= 128 * MAX_EVENTS * 3
    assert a.counts["boot"] == a.counts["vmm.exit"]
    assert a.counts["disk.delete"] == 128
    assert a.counts["turn.disconnect"] > a.counts["turn.large"] > 0
    assert (
        set(
            [
                "journal.lost",
                "journal.restore",
                "journal.restore_both",
                "fork",
                "turn.bind",
                "turn.rotate",
                "turn.preempt",
                "turn.conflict",
                "draining_stop",
                "escalated",
                "create_fail",
                "bind_fail",
                "clean",
                "uncertain",
                "disk.busy",
                "daemon.restart",
                "maintenance",
            ]
        )
        <= a.counts.keys()
    )
    c = Simulation(2)
    c.run(128)
    assert c.event_trace_digest != a.event_trace_digest


def test_process_replay() -> None:
    script = "from swarmlab.sim.dst_journal_gateway import Simulation; s=Simulation(71); s.run(80); print(s.event_trace_digest)"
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
    with pytest.raises(AssertionError, match=r" event bound$"):
        s.event("overflow")


@pytest.mark.parametrize(
    ("link", "reason"),
    [
        (outbox.Link(local=(1, 2)), "inv_one_unacknowledged_write"),
        (outbox.Link(history=frozenset({(1,)})), "inv_issuer_history_linear"),
        (outbox.Link(anchor=(1,)), "inv_anchor_in_journal"),
        (outbox.Link(acked=frozenset({1})), "inv_acked_rows_stored"),
        (outbox.Link(reordered=True), "inv_retry_same_batch"),
        (outbox.Link(queue=(1,) * (outbox.MAX_ROWS + 1)), "queue bound"),
    ],
)
def test_link_oracles(link: outbox.Link, reason: str) -> None:
    s = Simulation(9)
    s.link = link
    with pytest.raises(AssertionError) as failure:
        s.journal("reply")
    assert (
        str(failure.value)
        == f"(seed=9, step=0, tick={s.clock}, digest={s.event_trace_digest}) {reason}"
    )


@pytest.mark.parametrize(
    ("module", "function", "result", "reason"),
    [
        (outbox, "may_append", True, "inv_one_unacknowledged_write"),
        (inference, "charge", 0, "charge accounting"),
        (inference, "fence", 0, "authenticated reservation"),
        (inference, "finish", "publish", "cache publication"),
        (inference, "claim", 200, "replay fence"),
    ],
)
def test_behavioral_mutants(
    monkeypatch: pytest.MonkeyPatch, module: object, function: str, result: object, reason: str
) -> None:
    def weakened(*args: object, **kwargs: object) -> object:
        return result

    monkeypatch.setattr(module, function, weakened)
    reports: list[str] = []
    for _ in range(2):
        with pytest.raises(AssertionError) as failure:
            Simulation(1).run(64)
        reports.append(str(failure.value))
        assert reports[-1].split(") ", 1)[1] == reason
    assert reports[0] == reports[1]


@pytest.mark.parametrize("op", ["delete", "unmap"])
def test_no_live_retirement(op: str) -> None:
    s = Simulation(11)
    s.attached = True
    with pytest.raises(AssertionError, match=r" live VMM retirement$"):
        s.disk(op)


@pytest.mark.parametrize(
    "error", [ValueError, AssertionError, KeyError, IndexError, handoff.HandoffError]
)
def test_reducer_failure(monkeypatch: pytest.MonkeyPatch, error: type[Exception]) -> None:
    def broken(*args: object) -> None:
        raise error("refusal")

    monkeypatch.setattr(handoff, "advance", broken)
    s = Simulation(11)
    assert s.event_trace_digest != Simulation(12).event_trace_digest
    with pytest.raises(AssertionError) as caught:
        s.run(1)
    assert isinstance(caught.value.__cause__, error)
    assert (
        str(caught.value)
        == f"(seed=11, step=1, tick={s.clock}, digest={s.event_trace_digest}) {caught.value.__cause__}"
    )


@pytest.mark.parametrize("reason", ["disabled unmap", "premature boot", "pin while closing"])
def test_guard_mutants(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    advance = thin.advance
    boot = handoff.advance
    transition = lease.transition

    def unsafe_disk(s: thin.State, op: str, i: int = 0, owner: str = "") -> thin.State:
        if op == "unmap":
            return s.update(replace(s.get(i), mapped=False))
        return advance(s, op, i, owner)

    def unsafe_boot(h: handoff.Handoff, op: str, disk: int = 0) -> handoff.Handoff:
        if op == "boot" and h.phase == "staged":
            h = boot(h, "allow")
        return boot(h, op, disk)

    def unsafe_pin(
        s: lease.Slot, event: str, generation: int, *, limit: int, key: str = ""
    ) -> lease.Slot:
        if event == "pin" and s.phase == "closing":
            s = replace(s, phase="open")
        return transition(s, event, generation, limit=limit, key=key)

    if reason == "disabled unmap":
        monkeypatch.setattr(thin, "advance", unsafe_disk)
    elif reason == "premature boot":
        monkeypatch.setattr(handoff, "advance", unsafe_boot)
    else:
        monkeypatch.setattr(lease, "transition", unsafe_pin)
    with pytest.raises(AssertionError) as failure:
        Simulation(1).run(64)
    assert str(failure.value).split(") ", 1)[1] == reason
