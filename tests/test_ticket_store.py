import multiprocessing
import os
import signal
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from swarmlab.cluster import ticket_store
from swarmlab.cluster.ticket_store import EDGES, Entry, State, TicketStore, overlap, transition
from swarmlab.contracts.work_ticket import WorkTicket, decode_ticket, load_ticket_payloads

FIXTURE = Path(__file__).parent / "fixtures/work_tickets/swarmlab-v1.yaml"
TICKETS = tuple(decode_ticket(p) for _, p in load_ticket_payloads(FIXTURE))
SHA = "a" * 40


def prepare(store: TicketStore, tickets: tuple[WorkTicket, ...] = TICKETS) -> None:
    store.seed(tickets)
    for e in store.entries():
        store.advance(e, State.READY)


def take(store: TicketStore) -> Entry:
    e = store.claim()
    assert e
    return e


def test_graph() -> None:
    assert Path(ticket_store.__file__).resolve().is_relative_to(FIXTURE.parents[3] / "src")
    for source in State:
        for target in State:
            if target in EDGES[source]:
                assert transition(source, target) == target
            else:
                with pytest.raises(ValueError):
                    transition(source, target)
    assert overlap("Tests", "tests/test_x.py") and not overlap("tests", "tests2")


def test_concurrent(tmp_path: Path) -> None:
    db = tmp_path / "run"
    paths = ("pkg", "PKG/a", "pkg/A", "Pkg/b") * 3 + tuple(f"other/{i}" for i in range(8))
    tickets: list[WorkTicket] = []
    for i, path in enumerate(paths):
        test = f"tests/test_t{i}.py"
        argv = ("pytest", test)
        tickets.append(
            replace(
                TICKETS[0],
                id=f"T{i + 10}",
                owned_files=(path, test),
                check=argv,
                proof=replace(TICKETS[0].proof, command=("pytest", test + "::test_fix")),
            )
        )
    prepare(TicketStore(db), tuple(tickets))
    barrier = Barrier(20)

    def race(_: int) -> Entry | None:
        store = TicketStore(db)
        barrier.wait(timeout=30)
        return store.claim()

    with ThreadPoolExecutor(20) as pool:
        winners = [e for e in pool.map(race, range(20)) if e]
    assert len(winners) == 9
    assert {e.ticket.id for e in winners} == {
        e.ticket.id for e in TicketStore(db).entries() if e.locked
    }


def test_restart_and_dependency(tmp_path: Path) -> None:
    db = tmp_path / "run"
    store = TicketStore(db)
    prepare(store, TICKETS[:2])
    assert take(store).ticket.id == "T01"
    for state in (State.CHECKING, State.REVIEW, State.MERGE_READY, State.BATCHED, State.MERGED):
        store = TicketStore(db)
        store.recover()
        first, second = store.entries()
        assert first.locked and not second.locked and store.claim() is None
        store.advance(first, state, patch=SHA)
    assert not TicketStore(db).entries()[0].locked
    assert take(store).ticket.id == "T02"


def test_fixture_and_pressure(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "run")
    prepare(store)
    for _ in range(8):
        e = take(store)
        assert e.ticket.id != "T02"
        assert e.strong == (e.ticket.id in {"T08", "T09", "T10"})
        store.advance(e, State.CHECKING, patch=SHA)
        checking = next(x for x in store.entries() if x.state == State.CHECKING)
        store.advance(checking, State.REVIEW)
    assert store.claim() is None
    store.advance(store.entries()[0], State.HELD)
    assert take(store).ticket.id == "T10"


def test_retry(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "run")
    prepare(store, TICKETS[:1])
    for i in range(3):
        e = take(store)
        assert e.branch == f"ticket/T01/{i + 1}" and e.strong == (i == 2)
        assert e.feedback == ("bad test" if i else "")
        store.retry(e, "bad test")
    assert store.entries()[0].state == State.HELD and not store.entries()[0].locked


def test_expiry(tmp_path: Path) -> None:
    now = 0
    db = tmp_path / "run"

    def clock() -> float:
        return now

    store = TicketStore(db, clock=clock)
    prepare(store, TICKETS[:1])
    for i in range(3):
        e = take(store)
        assert e.failures == 0 and e.infra == i
        assert store.intent(e, str(i), "vm")
        now += 480
        store = TicketStore(db, clock=clock)
        assert store.recover().sessions == (str(i),)
        store.cleaned(str(i))
        assert not store.recover().sessions
        assert store.entries()[0].locked == (i < 2)
        with pytest.raises(ValueError):
            store.advance(e, State.FAILED)
    assert store.entries()[0].state == State.HELD


def test_sensitive_and_stop_with_patch(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "run")
    prepare(store, TICKETS[7:])
    first = take(store)
    assert first.strong
    store.retry(first, "review failure")
    assert store.entries()[0].state == State.HELD
    second = take(store)
    store.advance(second, State.CHECKING, patch=SHA)
    staged = store.entries()[1]
    assert store.intent(staged, "check", "vm")
    assert store.stop_all().sessions == ("check",)
    assert staged.locked and staged.patch == SHA and store.entries()[1] == staged
    assert not store.intent(staged, "push", "push")


def test_dependency_without_overlap(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "run")
    prepare(store, (TICKETS[0], replace(TICKETS[2], depends_on=("T01",))))
    store.advance(take(store), State.FAILED)
    assert not store.entries()[0].locked and store.claim() is None


def test_stop_and_reserve(tmp_path: Path) -> None:
    db = tmp_path / "run"
    store = TicketStore(db, strong_calls=1, run_cents=401)
    prepare(store)
    e = take(store)
    assert store.intent(e, "session", "vm")
    assert not store.intent(e, "too-high", "model", cents=401)
    assert store.intent(e, "call", "model", cents=399, strong=True)
    store = TicketStore(db)
    assert not store.intent(e, "call", "model", cents=1)
    assert not store.intent(e, "strong", "model", cents=1, strong=True)
    assert store.claim(3) is None
    assert store.claim(2)
    assert not store.intent(e, "extra", "model", cents=1)
    (tmp_path / "STOP").touch()
    assert not store.intent(e, "stop", "model", cents=1)
    assert store.stop_all().sessions == ("session",)
    assert all(not x.locked for x in store.entries()) and TicketStore(db).claim() is None


@pytest.mark.parametrize("remote", [SHA, None, "b" * 40])
def test_push(tmp_path: Path, remote: str | None) -> None:
    db = tmp_path / "run"
    store = TicketStore(db)
    prepare(store, TICKETS[:1])
    e = take(store)
    store.advance(e, State.CHECKING, patch=SHA)
    staged = store.entries()[0]
    assert store.intent(staged, "push", "push")
    store = TicketStore(db)
    assert store.recover().pushes == (("push", e.branch, SHA),)
    with pytest.raises(ValueError):
        store.advance(staged, State.REVIEW)
    store.reconcile("push", remote)
    assert not store.recover().pushes
    expected = {None: State.CHECKING, SHA: State.REVIEW}.get(remote, State.HELD)
    assert store.entries()[0].state == expected


PAIR = (TICKETS[0], TICKETS[2])


def test_live_cleanup(tmp_path: Path) -> None:
    now = 0
    store = TicketStore(tmp_path / "run", clock=lambda: now)
    prepare(store, PAIR)
    assert store.intent(take(store), "agent", "vm")
    store.advance(take(store), State.CHECKING, patch=SHA)
    assert store.intent(store.entries()[1], "check", "vm")
    now = 480
    assert take(store).generation == 2
    assert store.recover().sessions == ("agent",)
    assert store.recover(restart=True).sessions == ("agent", "check")


@pytest.mark.parametrize("dollars", [True, False])
def test_exhausted_unlocks(tmp_path: Path, dollars: bool) -> None:
    store = TicketStore(tmp_path / "run", strong_calls=0)
    prepare(store, (TICKETS[0], replace(TICKETS[1], depends_on=())))
    if not dollars:
        store.retry(take(store), "first")
    e = take(store)
    assert store.intent(e, "call", "model", cents=400 if dollars else 1)
    store.retry(e, "failure")
    held = store.entries()[0]
    assert held.state == State.HELD and not held.locked and "exhausted" in held.feedback
    assert take(store).ticket.id == "T02"


def test_partial_budget_unlocks_overlap(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "run", run_cents=420)
    prepare(store, (TICKETS[0], replace(TICKETS[1], depends_on=()), TICKETS[2]))
    assert store.claim(421) is None
    e = store.claim(30)
    assert e and e.ticket.id == "T01"
    for i in range(13):
        assert store.intent(e, str(i), "model", cents=30)
    store.retry(e, "needs work")
    assert store.entries()[0].locked
    other = store.claim(30)
    assert other and other.ticket.id == "T02"
    held = store.entries()[0]
    assert held.state == State.HELD and not held.locked
    assert store.claim(30) is None and store.entries()[2].state == State.READY


def test_downstream_ignores_terminal_dependents(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "run")
    prepare(
        store,
        (
            *TICKETS[:3],
            replace(TICKETS[3], depends_on=("T01",)),
            replace(TICKETS[4], depends_on=("T03",)),
        ),
    )
    store.advance(store.entries()[1], State.FAILED)
    store.advance(store.entries()[3], State.HELD)
    assert take(store).ticket.id == "T03"


def test_pressure_then_exhaustion(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "run", run_calls=1)
    prepare(store, PAIR)
    store.retry(take(store), "oops")
    e = take(store)
    assert store.claim() is None and store.entries()[1].state == State.READY
    assert store.intent(e, "spent", "model", cents=1)
    assert store.claim() is None and store.entries()[1].state == State.HELD


def test_phase_limits(tmp_path: Path) -> None:
    db = tmp_path / "run"
    store = TicketStore(db, review_calls=1)
    prepare(store, TICKETS[:1])
    for attempt in range(2):
        e = take(store)
        for i in range(e.ticket.budget.turns):
            assert store.intent(e, f"{attempt}/{i}", "model", cents=1)
        assert not store.intent(e, "extra", "model", cents=1)
        store.advance(e, State.CHECKING, patch=SHA)
        store.advance(store.entries()[0], State.REVIEW)
        review = store.entries()[0]
        assert store.intent(review, f"review{attempt}", "model", cents=1)
        assert not TicketStore(db).intent(review, "more", "model", cents=1)
        store.retry(review, "revise")


def test_sticky_stop(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "run")
    prepare(store, (*PAIR, TICKETS[3]))
    a, b, c = take(store), take(store), take(store)
    store.retry(c, "retry")
    store.stop_file.touch()
    with pytest.raises(ValueError, match="stopped"):
        store.advance(a, State.CHECKING, patch=SHA)
    store.stop_file.unlink()
    with pytest.raises(ValueError, match="stopped"):
        store.retry(b, "fail")
    assert store.recover().stopped and store.stop_all().stopped
    assert not any(e.locked for e in store.entries())


def test_rework(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "run")
    prepare(store, TICKETS[:1])
    sha = "b" * 64
    store.advance(take(store), State.CHECKING, patch=sha)
    assert store.intent(store.entries()[0], "push", "push")
    store.reconcile("push", sha)
    store.advance(store.entries()[0], State.MERGE_READY)
    store.advance(store.entries()[0], State.CHECKING, patch=sha)
    for state in (State.REVIEW, State.MERGE_READY, State.BATCHED):
        store.advance(store.entries()[0], state)
    store.retry(store.entries()[0], "batch")
    store.advance(take(store), State.HELD)
    store.requeue(store.entries()[0])
    e = take(store)
    assert e.generation == 3 and not e.failures


def test_validation(tmp_path: Path) -> None:
    assert overlap("pkg/", "PKG/file")
    for bad in (True, -1, 1.5, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            TicketStore(tmp_path / "run", backlog=bad)  # type: ignore[arg-type]
    store = TicketStore(tmp_path / "run")
    with pytest.raises(ValueError):
        store.seed(TICKETS[:1], open_pr_files=TICKETS[0].owned_files)
    prepare(store, TICKETS[:1])
    e = take(store)
    with pytest.raises(ValueError):
        store.intent(e, "vm", "vm", strong=True)
    with pytest.raises(ValueError):
        store.intent(e, "vm", "vm", cents=1)
    with pytest.raises(ValueError):
        store.intent(e, "call", "model", cents=-1)


def test_cold_open(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("fork")
    barrier = ctx.Barrier(20)

    def open_db() -> None:
        barrier.wait(timeout=30)
        TicketStore(tmp_path / "run")

    workers = [ctx.Process(target=open_db) for _ in range(20)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert all(worker.exitcode == 0 for worker in workers)
    with sqlite3.connect(tmp_path / "run") as db:
        assert db.execute("SELECT count(*) FROM run").fetchone() == (1,)


def test_sigkill(tmp_path: Path) -> None:
    path = tmp_path / "run"
    prepare(TicketStore(path), TICKETS[:1])

    class CrashStore(TicketStore):
        @staticmethod
        def _move(db: sqlite3.Connection, e: Entry, target: State, retain: bool = False) -> None:
            TicketStore._move(db, e, target, retain)
            if target == State.CHECKING:
                os.kill(os.getpid(), signal.SIGKILL)

    def crash() -> None:
        store = CrashStore(path)
        e = take(store)
        assert store.intent(e, "agent", "vm")
        store.advance(e, State.CHECKING, patch=SHA)

    worker = multiprocessing.get_context("fork").Process(target=crash)
    worker.start()
    worker.join()
    assert worker.exitcode == -signal.SIGKILL
    store = TicketStore(path)
    e = store.entries()[0]
    assert e.state == State.LEASED and e.locked and e.generation == 1 and not e.patch
    assert not store.recover(restart=True).sessions
    assert store.stop_all().sessions == ("agent",)


def test_r3_strict_lease_and_generation_fencing(tmp_path: Path) -> None:
    now = 1000.0
    db = tmp_path / "run"

    def clock() -> float:
        return now

    store = TicketStore(db, clock=clock)
    prepare(store, TICKETS[:1])
    entry = take(store)
    assert store.intent(entry, "m1", "model", cents=1)

    # (a) Expired writer calling retry(entry, "late") MUST be fenced with ValueError("stale entry").
    now = entry.expires + 100.0
    with pytest.raises(ValueError, match="stale entry"):
        store.retry(entry, "late")
    with pytest.raises(ValueError, match="stale entry"):
        store.retry(entry, "late", infrastructure=True)
    with pytest.raises(ValueError, match="stale entry"):
        store.reconcile_model_cost(entry, "m1", 5)

    # (b) Stale entry from earlier generation after retry/advance MUST be fenced on reconcile_model_cost.
    now = 1000.0
    store2 = TicketStore(tmp_path / "run2", clock=clock)
    prepare(store2, TICKETS[:1])
    old_entry = store2.claim(lease_seconds=TICKETS[0].budget.wall_seconds + 60)
    assert old_entry is not None
    assert abs(old_entry.expires - (1000.0 + TICKETS[0].budget.wall_seconds + 60.0)) < 1e-9
    assert store2.intent(old_entry, "m1", "model", cents=1)
    assert store2.reconcile_model_cost(old_entry, "m1", 2) is True

    # After retry, old_entry is stale and MUST NOT mutate model charges.
    store2.retry(old_entry, "first failure", infrastructure=False)
    with pytest.raises(ValueError, match="stale entry"):
        store2.reconcile_model_cost(old_entry, "m1", 99)

    # After advance to CHECKING, the old LEASED entry is also stale.
    entry2 = take(store2)
    assert store2.intent(entry2, "m2", "model", cents=1)
    store2.advance(entry2, State.CHECKING, patch=SHA)
    with pytest.raises(ValueError, match="stale entry"):
        store2.reconcile_model_cost(entry2, "m2", 50)
    # Even the current CHECKING entry cannot reconcile model cost outside LEASED/REVIEW.
    checking_entry = store2.entries()[0]
    with pytest.raises(ValueError, match="stale entry"):
        store2.reconcile_model_cost(checking_entry, "m2", 50)


def test_r3_legacy_intents_table_migrates_remote_id(tmp_path: Path) -> None:
    db = tmp_path / "legacy.sqlite"
    with sqlite3.connect(db) as conn:
        conn.executescript(
            """
            CREATE TABLE run(stopped INTEGER, backlog INTEGER, strong INTEGER,
                cents INTEGER, calls INTEGER, reviews INTEGER DEFAULT 10);
            INSERT INTO run VALUES(0, 8, 100, 4000, 1000, 10);
            CREATE TABLE tickets(id TEXT PRIMARY KEY, body TEXT, admitted REAL,
                state TEXT DEFAULT 'draft', generation INTEGER DEFAULT 0,
                failures INTEGER DEFAULT 0, infra INTEGER DEFAULT 0,
                feedback TEXT DEFAULT '', expires REAL DEFAULT 0,
                locked INTEGER DEFAULT 0, patch TEXT DEFAULT '',
                reserve INTEGER DEFAULT 0, premium INTEGER DEFAULT 0);
            CREATE TABLE intents(key TEXT PRIMARY KEY, id TEXT, generation INTEGER,
                kind TEXT, branch TEXT, sha TEXT, cents INTEGER, strong INTEGER, status TEXT);
            """
        )
    store = TicketStore(db)
    prepare(store, TICKETS[:1])
    e = take(store)
    assert store.intent(e, "vm/T01/1/agent", "vm")
    store.bind_remote_session(e, "vm/T01/1/agent", "vm-migrated-1")
    assert store.remote_session_id("vm/T01/1/agent") == "vm-migrated-1"
    store.retry(e, "retry", infrastructure=True)
    assert store.pending_remote_sessions() == (("vm/T01/1/agent", "vm-migrated-1"),)


def test_r4_record_late_model_cost_persists_without_state_transition(tmp_path: Path) -> None:
    now = 1000.0
    db = tmp_path / "run"

    def clock() -> float:
        return now

    store = TicketStore(db, clock=clock)
    prepare(store, TICKETS[:1])
    entry = take(store)
    assert store.intent(entry, "m1", "model", cents=1)

    # Lease explicitly expires before the slow model call finishes.
    now = entry.expires + 100.0
    # Strict fencing still blocks reconcile_model_cost, retry, and advance.
    with pytest.raises(ValueError, match="stale entry"):
        store.reconcile_model_cost(entry, "m1", 50)
    with pytest.raises(ValueError, match="stale entry"):
        store.retry(entry, "late")
    with pytest.raises(ValueError, match="stale entry"):
        store.advance(entry, State.CHECKING, patch=SHA)

    # record_late_model_cost persists the 50 cents without altering ticket state.
    assert store.record_late_model_cost(entry, "m1", 50) is True
    with sqlite3.connect(db) as conn:
        cents = conn.execute("SELECT cents FROM intents WHERE key='m1'").fetchone()[0]
    assert cents == 50
    # Ticket row was NOT transitioned by record_late_model_cost.
    assert store.entries()[0].state == State.LEASED
    # Cannot decrease recorded cost or write unknown intent keys.
    assert store.record_late_model_cost(entry, "m1", 10) is True
    with sqlite3.connect(db) as conn:
        cents_after = conn.execute("SELECT cents FROM intents WHERE key='m1'").fetchone()[0]
    assert cents_after == 50
    with pytest.raises(ValueError, match="unknown model intent"):
        store.record_late_model_cost(entry, "unknown-key", 50)
    # Strict fencing on retry()/advance() remains 100% intact.
    with pytest.raises(ValueError, match="stale entry"):
        store.retry(entry, "still stale")
    with pytest.raises(ValueError, match="stale entry"):
        store.advance(entry, State.CHECKING, patch=SHA)


def test_model_settlement_seals_refunds(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "run", run_cents=40)
    prepare(store, TICKETS[:1])
    e = take(store)
    assert store.intent(e, "a", "model", cents=30)
    assert not store.intent(e, "b", "model", cents=20)
    assert store.reconcile_model_cost(e, "a", 2)
    assert store.intent(e, "b", "model", cents=20)
    assert store.reconcile_model_cost(e, "b", 20)
    for key in ("a", "b"):
        assert store.reconcile_model_cost(e, key, 0)
    assert [c.cents for c in store.charges()] == [2, 20]
    assert not store.reconcile_model_cost(e, "b", 41)
    assert store.charges()[1].cents == 41


def test_crashed_model_reservation_survives_recovery(tmp_path: Path) -> None:
    path = tmp_path / "run"
    store = TicketStore(path, clock=lambda: 1000.0)
    prepare(store, TICKETS[:1])
    e = take(store)
    assert store.intent(e, "m", "model", cents=30)
    reopened = TicketStore(path, clock=lambda: e.expires + 1)
    with pytest.raises(ValueError, match="stale entry"):
        reopened.reconcile_model_cost(e, "m", 0)
    reopened.recover()
    reopened.release_unbilled_model(e, "m")
    assert reopened.record_late_model_cost(e, "m", 1)
    assert reopened.charges()[0].cents == 30
