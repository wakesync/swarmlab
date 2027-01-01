"""Check both directions of the fixed step relation, including crash boundaries."""

import json
import os
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from swarmlab.core.itf import load_itf_trace, replay_itf_trace
from swarmlab.core.jobticket import Journal, Lifecycle, Ticket


def successors(s: Journal) -> Iterator[Journal]:
    """Independent relational transcription: generate outcomes, not reducer commands."""
    yield s
    keys = (1, 2)

    def journal(k: int, t: Ticket) -> tuple[Ticket, ...]:
        return (t, s.tickets[1]) if k == 1 else (s.tickets[0], t)

    now = s.now + 1

    def advance(t: Ticket) -> Ticket:
        if s.online:
            if t.phase == "held" and now >= 6:
                return replace(t, phase="released", returns=1)
            if t.phase in ("running", "committed") and now >= t.deadline:
                return replace(t, phase="closing")
        return t

    if now <= 13:
        ticks = tuple(map(advance, s.tickets))
        live = frozenset(i for i in s.vms if ticks[i - 1].deadline > now)
        yield replace(
            s,
            now=now,
            tickets=ticks,
            slots=frozenset(i for i in s.slots if ticks[i - 1].phase != "released"),
            vms=live,
            killed=s.killed or live != s.vms,
        )
    if s.epoch < 4:
        if s.online:
            yield replace(s, online=False, slots=frozenset())
        else:
            recovered: list[Ticket] = []
            for i, t in enumerate(s.tickets, 1):
                if t.phase == "held":
                    t = replace(t, phase="released", returns=1)
                if t.phase == "committed" or (t.phase == "running" and i not in s.vms):
                    t = replace(t, phase="pending_review")
                recovered.append(t)
            yield replace(
                s,
                online=True,
                epoch=s.epoch + 1,
                tickets=tuple(recovered),
                slots=frozenset(
                    i for i in keys if recovered[i - 1].phase in ("running", "closing")
                ),
                vms=frozenset(i for i in s.vms if recovered[i - 1].phase == "running"),
            )
    if not s.online:
        return
    for k, t in enumerate(s.tickets, 1):
        if t.phase == "issued" and s.now in range(1, 6) and not s.slots:
            held = Ticket(phase="held", heldAt=s.now, deadline=s.now + 7, execId=s.epoch * 10 + k)
            yield replace(s, tickets=journal(k, held), slots=frozenset({k}))
        if t.phase == "held":
            yield replace(
                s, tickets=journal(k, replace(t, phase="released", returns=1)), slots=frozenset()
            )
            yield replace(s, tickets=journal(k, replace(t, phase="committed", committedAt=s.now)))
        if t.phase == "committed":
            if not t.launches:
                yield replace(
                    s, tickets=journal(k, replace(t, launches=1)), pending=s.pending | {k}
                )
            if k in s.vms:
                yield replace(s, tickets=journal(k, replace(t, phase="running")))
        if t.phase in ("running", "committed"):
            yield replace(s, tickets=journal(k, replace(t, phase="closing")))
        if t.phase == "closing":
            yield replace(
                s,
                tickets=journal(k, replace(t, phase="finalized")),
                slots=frozenset(),
                vms=frozenset(),
                receipts=s.receipts | {(k, t.execId), (k, t.execId + 1)},
            )
        if k in s.pending:
            if t.phase == "committed" and t.execId == 10 * s.epoch + k and s.now < t.deadline:
                yield replace(s, pending=s.pending - {k}, vms=frozenset({k}))
            else:
                yield replace(
                    s,
                    pending=s.pending - {k},
                    rejectedLaunch=s.rejectedLaunch or t.execId < 10 * s.epoch,
                )
    for k, e in s.receipts:
        t = s.tickets[k - 1]
        if e != t.execId:
            yield replace(s, rejectedReceipt=True, receipts=s.receipts - {(k, e)})
        else:
            paid = replace(
                t,
                deliveries=t.deliveries + 1,
                phase="settled",
                paidId=e,
                paidEpoch=s.epoch if not t.settlements else t.paidEpoch,
                returns=1,
                settlements=1,
            )
            yield replace(
                s, tickets=journal(k, paid), duplicate=s.duplicate or 0 <= t.paidEpoch < s.epoch
            )


def parity(s: Journal) -> set[Journal]:
    machine = Lifecycle()
    actual = {machine.step(s, a) for a in machine.actions(s)}
    assert actual == set(successors(s))
    assert len(s.slots) <= 1 and len(s.vms) <= 1
    if s.online:
        assert s.slots == {
            i
            for i, t in enumerate(s.tickets, 1)
            if t.phase in ("held", "committed", "running", "closing")
        }
    for i, t in enumerate(s.tickets, 1):
        assert not t.premature and t.launches <= 1
        assert t.committedAt < 0 or (
            1 <= t.heldAt <= t.committedAt < 6 and t.phase not in ("issued", "held", "released")
        )
        assert t.heldAt < 0 or (1 <= t.heldAt < 6 and t.deadline == t.heldAt + 7)
        assert t.settlements == int(t.phase == "settled") and t.returns == int(
            t.phase in ("released", "settled")
        )
        assert not t.settlements or t.paidId == t.execId
        if i in s.vms:
            assert (
                s.now < t.deadline
                and t.phase in ("committed", "running", "closing")
                and (not s.online or i in s.slots)
            )
    return actual


def control(s: Journal) -> tuple[object, ...]:
    # A finite quotient: retain every guard input, including epoch comparisons
    # and live deadlines. Effect counters (notably unbounded deliveries), exact
    # IDs and sticky witness flags are outputs, never enabling conditions.
    # Compare *concrete* successors before grouping their future behavior.
    return (
        s.now,
        s.epoch,
        s.online,
        s.slots,
        s.vms,
        s.pending,
        tuple(
            (
                t.phase,
                t.launches if t.phase == "committed" else 0,
                t.deadline if t.phase in ("held", "committed", "running") or k in s.vms else 0,
                k in s.pending and t.execId // 10 < s.epoch,
                t.phase == "settled" and t.paidEpoch < s.epoch,
                (k, t.execId + 1) in s.receipts,
            )
            for k, t in enumerate(s.tickets, 1)
        ),
    )


def test_held_deadline_survives_commit() -> None:
    step = Lifecycle().step
    tick = ("tick", 0)
    hold = ("hold", 1)
    start = step(Journal(), tick)
    early = step(step(start, hold), tick)
    late = step(step(start, tick), hold)
    assert control(early) != control(late)
    assert [step(s, ("commit", 1)).get(1).deadline for s in (early, late)] == [8, 9]


def test_exhaustive_control_graph() -> None:
    seen = {control(Journal()): Journal()}
    witnesses = {"killed", "duplicate", "rejectedLaunch", "rejectedReceipt"}
    checked = 0
    todo = [Journal()]
    phases: set[str] = set()
    while todo:
        state = todo.pop()
        phases.update(t.phase for t in state.tickets)
        for successor in parity(state):
            witnesses = {name for name in witnesses if not getattr(successor, name)}
            key = control(successor)
            if key not in seen:
                seen[key] = successor
                todo.append(successor)
            elif checked < 512 and successor != seen[key]:
                # Bound extra parity calls on distinct concrete histories that collide.
                assert {control(n) for n in parity(successor)} == {
                    control(n) for n in parity(seen[key])
                }
                checked += 1
    assert checked and not witnesses
    print(f"{len(seen)} control states")
    assert phases == {
        "issued",
        "held",
        "released",
        "committed",
        "running",
        "closing",
        "finalized",
        "settled",
        "pending_review",
    }


SPEC = Path(__file__).resolve().parents[1] / "specs/quint/jobticket_lifecycle.qnt"
INVARIANTS = re.findall(r"\bval (inv_\w+)\s*=", SPEC.read_text())


def simulate(path: Path, *options: str, spec: Path = SPEC) -> subprocess.CompletedProcess[str]:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint
    assert len(INVARIANTS) == 8
    env = dict(os.environ, NO_COLOR="1")
    env.pop("FORCE_COLOR", None)
    return subprocess.run(
        [
            quint,
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-steps=40",
            "--verbosity=1",
            f"--out-itf={path}",
            *options,
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=90,
        check=False,
    )


def test_seeded(tmp_path: Path) -> None:
    proc = simulate(
        tmp_path / "trace_{seq}.json",
        "--n-traces=100",
        "--max-samples=100",
        "--invariants",
        *INVARIANTS,
    )
    assert proc.returncode == 0, proc.stdout
    paths = list(tmp_path.glob("*.json"))
    assert len(paths) == 100
    for path in paths:
        text = path.read_text()
        assert len(json.loads(text)["states"]) == 41
        replay_itf_trace(Lifecycle(), text, visit=parity)


# Observe the full outgoing relation at the source of each sampled step. Keep
# the extra state out of normal simulations and counterexample traces.
PROBE = """
module probe {
  import jobticket_lifecycle.*
  var edges: Set[State]
  action start = all { init, edges' = Set() }
  action observe = all { step, edges' = successors("fixed") }
}
"""


def test_quint_successors(tmp_path: Path) -> None:
    spec = tmp_path / "probe.qnt"
    spec.write_text(SPEC.read_text() + PROBE)
    proc = simulate(
        tmp_path / "edge_{seq}.json",
        "--init=start",
        "--step=observe",
        "--n-traces=50",
        "--max-samples=50",
        "--invariants",
        *INVARIANTS,
        spec=spec,
    )
    assert proc.returncode == 0, proc.stdout
    paths = list(tmp_path.glob("edge_*.json"))
    assert len(paths) == 50
    machine = Lifecycle()
    covered: set[str] = set()
    positions: Counter[str] = Counter()
    for path in paths:
        text = path.read_text()
        trace = json.loads(text)
        states: list[Journal] = []
        # Replay only the journal. The auxiliary field on row i+1 describes
        # every possible next journal from row i, not just the chosen one.
        journals = [{"s": row["s"]} for row in trace["states"]]
        replay_itf_trace(
            machine, json.dumps({"vars": ["s"], "states": journals}), visit=states.append
        )
        assert len(states) == 41
        for state, row in zip(states[:-1], load_itf_trace(text)[1:], strict=True):
            actions = list(machine.actions(state))
            due = state.now + 1
            if state.online and any(
                t.phase in ("committed", "running") and t.deadline == due for t in state.tickets
            ):
                positions["ticket_due"] += 1
            if (
                state.online
                and not state.vms
                and any(
                    t.phase == "committed" and t.launches == 0 and t.deadline == due
                    for t in state.tickets
                )
            ):
                positions["unlaunched_due"] += 1
            if (
                ("restart", 0) in actions
                and state.now >= 6
                and any(t.phase == "held" for t in state.tickets)
            ):
                positions["restart_expired_hold"] += 1
            for k in state.vms:
                ticket = state.get(k)
                if ticket.deadline == due:
                    positions["online_due" if state.online else "offline_due"] += 1
                if ("restart", 0) in actions and ticket.phase in ("running", "committed"):
                    positions[f"restart_{ticket.phase}"] += 1
            covered.update(op for op, _ in actions)
            candidates = {machine.step(state, a) for a in actions}
            projected = [machine.project(candidate) for candidate in candidates]
            expected = load_itf_trace(json.dumps({"vars": ["s"], "states": projected}))
            assert frozenset(item["s"] for item in expected) == row["edges"], state
    print(f"Sampled source positions: {positions}")
    assert set(positions) == {
        "ticket_due",
        "unlaunched_due",
        "restart_expired_hold",
        "online_due",
        "offline_due",
        "restart_running",
        "restart_committed",
    }
    assert covered == {
        "idle",
        "tick",
        "restart",
        "crash",
        "hold",
        "release",
        "commit",
        "launch",
        "complete",
        "running",
        "closing",
        "finalize",
        "deliver",
        "conflict",
    }


@pytest.mark.parametrize(
    ("step", "inv"),
    [
        ("buggyStep", "commit_before_launch"),
        ("unfencedStep", "launch_authority"),
        ("wrongReceiptStep", "receipt_identity"),
        ("doubleSettleStep", "single_settlement"),
        ("retryLaunchStep", "at_most_one_launch"),
        ("refundCommittedStep", "no_release_after_commit"),
        ("leakSlotStep", "capacity_accounting"),
        ("extendDeadlineStep", "deadlines"),
    ],
)
def test_guarded_counterexamples(tmp_path: Path, step: str, inv: str) -> None:
    path = tmp_path / "bad.json"
    proc = simulate(path, "--max-samples=2000", f"--step={step}", "--invariants", *INVARIANTS)
    assert proc.returncode == 1, proc.stdout
    assert "[violation]" in proc.stdout and "error: Invariant violated" in proc.stdout
    failures = re.findall(r"^\s*\N{CROSS MARK} (\w+)$", proc.stdout, re.MULTILINE)
    assert failures == [f"inv_{inv}"], proc.stdout
    text = path.read_text()
    trace = json.loads(text)
    assert trace["#meta"]["status"] == "violation"
    last = len(trace["states"]) - 1
    assert last > 0
    with pytest.raises(ValueError, match=f"step {last}: s"):
        replay_itf_trace(Lifecycle(), text, visit=parity)
