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
        assert not store.recover().sessions and not store.entries()[0].locked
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
