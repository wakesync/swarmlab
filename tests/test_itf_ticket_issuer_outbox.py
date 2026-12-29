"""Replay Quint paths and compare every event, including refused events, at each edge."""

import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from swarmlab.core import ticket_issuer_outbox as core
from swarmlab.core.itf import load_itf_trace, replay_itf_trace

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/ticket_issuer_outbox_lifecycle.qnt"
# Export the complete event relation from the *previous* state alongside each sample.
OBSERVE = """
  var jobs: Set[{event: Event, post: Job}]
  var links: Set[{event: Event, post: Link}]
  action begin = all { init, jobs' = Set(), links' = Set() }
  action observe = all {
    step,
    jobs' = jobEvents.map(e => {event: e, post: jobStep(s.job, e, "none")}),
    links' = linkEvents.map(e => {event: e, post: linkStep(s.link, e, "none")})
  }
}
"""


def relation(machine: core.Lifecycle, state: core.Protocol) -> dict[str, Any]:
    rows: dict[str, list[Any]] = {"jobs": [], "links": []}
    for lane, event in machine.actions(state):
        post: Any = machine.project(machine.step(state, (lane, event)))["s"]
        rows[lane + "s"].append({"event": {"op": event[0], "n": event[1]}, "post": post[lane]})
    return {name: {"#set": entries} for name, entries in rows.items()}


def test_bidirectional(tmp_path: Path) -> None:
    spec = tmp_path / SPEC.name
    spec.write_text(SPEC.read_text().rstrip().removesuffix("}") + OBSERVE)
    quint = shutil.which("quint") or str(Path.home() / ".npm-global/bin/quint")
    subprocess.run(
        [
            quint,
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-samples=24",
            "--max-steps=40",
            "--n-traces=24",
            f"--out-itf={tmp_path}/trace_{{seq}}.json",
            "--verbosity=0",
            "--init=begin",
            "--step=observe",
        ],
        check=True,
        timeout=90,
    )
    paths = list(tmp_path.glob("*.json"))
    assert len(paths) == 24
    machine = core.Lifecycle()
    seen: set[core.Protocol] = set()
    for path in paths:
        text = path.read_text()
        trace = load_itf_trace(text)
        states: list[core.Protocol] = []
        projected = {"vars": ["s"], "states": [{"s": r["s"]} for r in json.loads(text)["states"]]}
        replay_itf_trace(machine, json.dumps(projected), visit=states.append)
        assert len(states) == 41
        seen.update(states)
        for pre, row in zip(states[:-1], trace[1:], strict=True):
            expected = {"vars": ["jobs", "links"], "states": [relation(machine, pre)]}
            assert load_itf_trace(json.dumps(expected))[0] == {k: row[k] for k in ("jobs", "links")}
    assert all(all(core.invariants(s).values()) for s in seen)
    assert any(s.job.launches for s in seen)
    assert any(s.link.restored for s in seen)


@pytest.mark.parametrize(
    ("guard", "result", "path", "violation"),
    [
        ("reclaimable", True, "request publish expire sweep", "inv_published_never_reclaimed"),
        (
            "may_dispatch",
            True,
            "request publish hold commit dispatch create arm spawn",
            "inv_launch_after_stored_commit",
        ),
        (
            "missing_child_fate",
            core.AMBIGUOUS,
            "request publish hold commit close crash restart finalize",
            "inv_undispatched_not_ambiguous",
        ),
        (
            "adoptable",
            True,
            "request publish hold commit send dispatch create arm spawn record run crash restart open",
            "inv_open_after_reconcile",
        ),
        (
            "needs_teardown",
            False,
            "request publish hold commit send dispatch create arm spawn record supervisor",
            "inv_no_orphan_child",
        ),
        ("may_append", True, "append append", "inv_one_unacknowledged_write"),
    ],
)
def test_guard_mutants(
    monkeypatch: pytest.MonkeyPatch, guard: str, result: object, path: str, violation: str
) -> None:
    machine = core.Lifecycle()

    def walk() -> dict[str, bool]:
        state = machine.initial()
        for op in path.split():
            event = (op, int(op in ("request", "publish")))
            state = machine.step(state, ("link" if op == "append" else "job", event))
        return core.invariants(state)

    assert all(walk().values())

    def mutant(*args: object, **kwargs: object) -> object:
        return result

    def ignore_publication(state: str, published: bool, now: int, exp: int) -> bool:
        return state == "open" and now >= exp

    monkeypatch.setattr(core, guard, ignore_publication if guard == "reclaimable" else mutant)
    assert {name for name, ok in walk().items() if not ok} == {violation}


# Independently transcribe the fixed Quint relation as guarded successor sets. This
# exhausts the two reachable projections separately: neither reads the other lane.
def job_posts(j: core.Job) -> set[core.Job]:
    posts = {j}

    def add(**changes: Any) -> None:
        posts.add(replace(j, **changes))

    cancel = j.expired and j.grant == "open" and not j.wire
    if cancel:
        add(grant="cancelled")
    for c in (1, 2):
        if c in j.signers:
            add(signers=j.signers - {c})
            if cancel:
                add(signers=j.signers - {c}, grant="cancelled")
            elif not j.wire and not j.expired:
                add(signers=j.signers - {c}, wire=c, given=frozenset({c}))
        if not j.wire and not cancel and j.grant in ("none", "open"):
            add(signers=j.signers | {c}, grant="open")
    if j.grant != "none":
        add(expired=True)
    if j.wire:
        add(late=not j.late)
        if j.pin == "active":
            add(pin="retired")
            if j.evidence != "none":
                add(
                    pin="quarantined_conflict",
                    grant="conflict_held" if j.grant == "open" else j.grant,
                )
    live = j.adm in ("committed", "running", "closing")
    if j.mode in ("open", "recover"):
        add(mode="down", go=False)
        if j.adm == "held":
            add(adm="released", tomb=True, endRow="pending")
        if live:
            fate = {"gone": "ambiguous_maybe_ran", "failed": "never_started", "exited": "ran"}.get(
                j.child
            )
            if j.child == "none":
                if not j.dispatched:
                    fate = "never_started"
                elif j.mode == "recover":
                    fate = "ambiguous_maybe_ran"
            if fate:
                add(adm="closing", go=False)
                if j.adm == "closing":
                    add(adm="finalized", report=fate, endRow="pending")
    if j.mode == "open":
        if j.adm == "none" and not j.tomb and j.wire:
            if not j.late:
                add(adm="held", owner=j.epoch)
            elif j.grant == "open" and j.expired:
                add(tomb=True, endRow="pending")
        if j.adm == "held" and not j.late:
            add(adm="committed", commitRow="pending")
        if j.go:
            add(dispatched=j.epoch, go=False)
        if j.child == "running" and j.adm == "committed":
            add(adm="running")
        if j.commitRow == "pending" or j.endRow == "pending":
            if j.grant in ("released", "settled"):
                if j.commitRow == "pending":
                    add(commitRow="acked")
                if j.endRow == "pending":
                    add(endRow="acked", adm=j.adm if j.tomb else "settled")
            elif j.pin == "retired":
                add(mode="retired", go=False)
            elif j.grant == "open":
                if j.commitRow == "pending":
                    add(evidence="commit")
                    add(evidence="commit", commitRow="acked", go=j.adm == "committed")
                if j.endRow == "pending" and j.tomb:
                    for status in ("pending", "acked"):
                        add(evidence="release", settles=1, grant="released", endRow=status)
                elif j.endRow == "pending" and j.evidence == "commit":
                    if j.report == "ambiguous_maybe_ran":
                        add(grant="conflict_held")
                    else:
                        add(grant="settled", settles=1)
                        add(grant="settled", settles=1, endRow="acked", adm="settled")
    if j.mode == "recover" and not live and j.adm != "held":
        add(mode="open")
    if j.mode == "down" and j.epoch < 3 and j.child not in ("intent_recorded", "spawn_armed"):
        n = j.epoch + 1
        if j.pin == "active":
            add(
                epoch=n,
                fence=n,
                mode="recover",
                child="exited" if j.alive else j.child,
                alive=False,
                owner=n if live or j.adm == "held" else j.owner,
            )
        else:
            add(epoch=n, fence=n, mode="retired" if j.pin == "retired" else "down")
    if j.child == "none" and j.dispatched == j.fence:
        add(child="intent_recorded")
    if j.child == "intent_recorded":
        add(child="failed")
        add(child="spawn_armed")
    if j.child == "spawn_armed":
        if j.alive:
            add(child="running")
        else:
            add(alive=True, launches=1)
    if j.child == "running":
        add(child="exited", alive=False)
    restart = {"intent_recorded": "failed", "spawn_armed": "gone", "running": "gone"}
    add(
        child=restart.get(j.child, j.child),
        alive=False,
        mode="retired" if j.mode == "retired" else "down",
        go=False,
    )
    return posts


def link_posts(x: core.Link) -> set[core.Link]:
    posts = {x}
    n = len(x.local)
    if not x.restored:
        for k in range(n):
            old = x.local[:k]
            for cp in (old, x.checkpoint):
                posts.add(
                    replace(
                        x,
                        local=old,
                        checkpoint=cp,
                        anchor=(),
                        queue=old,
                        acked=frozenset(),
                        retry=(),
                        restored=True,
                    )
                )
    if x.retired:
        return posts
    if x.local != x.checkpoint:
        if x.local[:-1] == x.checkpoint and n:
            posts.add(replace(x, checkpoint=x.local))
        else:
            posts.add(replace(x, retired=True, anchor=()))
        return posts
    posts.add(replace(x, anchor=()))
    if n < 3:
        row = (11 if x.restored else 1) + n
        posts.add(replace(x, local=(*x.local, row), queue=(*x.queue, row)))
    if not n:
        return posts
    batch = x.queue[:1]
    conflict = any(len(h) == n and h != x.local for h in x.history)
    y = replace(x, retry=batch, conflictSeen=x.conflictSeen or conflict)
    if x.forked or conflict:
        posts.update(replace(y, forked=True, retired=b) for b in (False, True))
    elif x.hw != x.anchor:
        posts.add(y)
        posts.add(
            replace(y, anchor=x.hw) if x.local[: len(x.hw)] == x.hw else replace(y, retired=True)
        )
    else:
        y = replace(y, history=x.history | {x.local}, hw=x.local)
        posts.add(replace(y, retry=(), anchor=x.local, queue=x.queue[1:] + batch))
        lost = replace(y, stored=x.stored | frozenset(batch))
        posts.add(lost)
        posts.add(
            replace(
                lost, retry=(), anchor=x.local, queue=x.queue[1:], acked=x.acked | frozenset(batch)
            )
        )
    return posts


def exhaust[S](
    initial: S,
    events: tuple[core.Event, ...],
    step: Callable[[S, core.Event], S],
    oracle: Callable[[S], set[S]],
    wrap: Callable[[S], core.Protocol],
) -> int:
    pending = [initial]
    seen = {initial}
    while pending:
        s = pending.pop()
        assert all(core.invariants(wrap(s)).values())
        expected = oracle(s)
        actual = {step(s, e) for e in events}
        assert actual == expected, (s, actual - expected, expected - actual)
        pending.extend(actual - seen)
        seen.update(actual)
    return len(seen)


def test_reachable_relation() -> None:
    assert (
        exhaust(
            core.Job(), core.JOB_EVENTS, core.job_step, job_posts, lambda j: core.Protocol(job=j)
        )
        == 30656
    )
    assert (
        exhaust(
            core.Link(),
            core.LINK_EVENTS,
            core.link_step,
            link_posts,
            lambda x: core.Protocol(link=x),
        )
        >= 7704
    )


# Restrict the scheduler, not the transitions: the reference Store exposes an
# atomic finish instead of the protected worker's separate close/finalize writes.
DISK = """
  action disk = {
    nondet lose = Set(0, 1).oneOf()
    val j = s.job
    val e = if (j.commitRow == "pending") {op: "send", n: lose}
      else if (j.endRow == "pending") {op: "send", n: 2 + lose}
      else progress(j)
    s' = s.with("job", jobStep(j, e, "none"))
  }
}
"""


def test_disk_replay(tmp_path: Path) -> None:
    from test_jobticket_codec import load
    from test_jobticket_e2e_crash import Integration
    from test_jobticket_issuer import D, E, U
    from test_jobticket_redemption import Signer

    spec = tmp_path / SPEC.name
    spec.write_text(SPEC.read_text().rstrip().removesuffix("}") + DISK)
    quint = shutil.which("quint") or str(Path.home() / ".npm-global/bin/quint")
    subprocess.run(
        [
            quint,
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-samples=8",
            "--n-traces=8",
            "--max-steps=24",
            "--step=disk",
            f"--out-itf={tmp_path}/disk_{{seq}}.json",
            "--verbosity=0",
        ],
        check=True,
        timeout=90,
    )
    paths = list(tmp_path.glob("disk_*.json"))
    assert len(paths) == 8
    losses: set[str] = set()
    for path in paths:
        states: list[core.Protocol] = []
        replay_itf_trace(core.Lifecycle(), path.read_text(), visit=states.append)
        rig = Integration()
        try:
            rig.setUp()
            rig.worker()
            store = rig.s
            attempt = "a" * 32
            for before, after in pairwise(states):
                j, k = before.job, after.job
                if not k.wire:
                    continue
                if j.adm != k.adm and k.adm == "held":
                    store.hold(rig.p, load("r1"), attempt)
                if j.adm == "held" and k.adm == "committed":
                    assert store.commit(rig.p, attempt, load("e1")["exec"], lambda p, r: True) == E
                if j.adm == "closing" and k.adm == "finalized":
                    store.finalize(load("u1"), Signer("receipt"))
                    rig.now = load("d1")["ts"]
                if "pending" in (j.commitRow, j.endRow):
                    offered = E if j.commitRow == "pending" else U
                    assert [r["wire"] for r in rig.out.batch().values()] == [offered]
                    if (j.commitRow, j.endRow) == (k.commitRow, k.endRow):

                        def drop(
                            a: Any, h: tuple[int, str], w: list[str], rig: Integration = rig
                        ) -> dict[str, Any]:
                            rig.peer(a, h, w)
                            raise TimeoutError

                        with pytest.raises(TimeoutError):
                            rig.out.step(drop)
                        losses.add(offered)
                        rig.restart()
                    else:
                        allowed = rig.out.step(rig.peer)
                        if rig.replies[-1]["continuity"] == "stale_anchor":
                            assert not allowed
                            allowed = rig.out.step(rig.peer)
                        assert bool(allowed) == k.go
                assert rig.rows("SELECT state FROM tickets") == [(k.grant,)]
                assert rig.rows("SELECT count(*) FROM settlements") == [(k.settles,)]
                rows = dict(store.sql("SELECT wire,status FROM outbox"))
                assert rows == {w: v for w, v in [(E, k.commitRow), (U, k.endRow)] if v != "none"}
                if k.adm == "settled":
                    assert store.sql("SELECT state FROM admissions").fetchone()[0] == "settled"
                    assert (
                        store.sql("SELECT ack FROM outbox WHERE kind='receipt'").fetchone()[0] == D
                    )
            assert states[-1].job.adm == "settled"
        finally:
            rig.doCleanups()
    assert losses == {E, U}
