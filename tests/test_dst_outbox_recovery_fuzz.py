"""Clean process-boundary restarts, not mid-transaction SIGKILL/WAL crashes.

Only schedules, not production nonces, are seeded.
"""

from __future__ import annotations

import os
import random
from collections import Counter
from contextlib import ExitStack
from socketserver import BaseServer
from threading import Thread

import pytest

import test_jobticket_e2e_crash as http
from swarmlab.cluster.supervisor import SupervisorServer
from swarmlab.cluster.ticket_issuer import Obj
from swarmlab.cluster.ticket_issuer_http import server
from swarmlab.cluster.ticket_verify import Pin, admit
from swarmlab.contracts.ticket import decode, digest, ticket_id
from test_external_contributor_quorum_e2e import open_node
from test_jobticket_codec import load
from test_jobticket_evidence import wire
from test_jobticket_issuer import AUD, OWNER, POLICY, SPEC, SPKI, T, pub
from test_jobticket_redemption import Signer


def serve(stack: ExitStack, service: BaseServer) -> None:
    stack.callback(service.server_close)
    thread = Thread(target=service.serve_forever, args=(0.005,))
    thread.start()
    stack.callback(thread.join)
    stack.callback(service.shutdown)


def listen(ledger: http.Integration, stack: ExitStack) -> None:
    previous = os.environ.get("SWARMLAB_GRANTS_ENABLED")
    os.environ["SWARMLAB_GRANTS_ENABLED"] = "true"
    try:
        listener = server(
            lambda: ledger.issuer,
            lambda h: OWNER if h.headers.get("Authorization") == "agent" else None,
            lambda h: SPKI if h.headers.get("Authorization") == "node" else None,
        )
    finally:
        if previous is None:
            del os.environ["SWARMLAB_GRANTS_ENABLED"]
        else:
            os.environ["SWARMLAB_GRANTS_ENABLED"] = previous
    serve(stack, listener)
    ledger.port = listener.server_port


def boot(ledger: http.Integration, stack: ExitStack) -> None:
    root = ledger.path.parent
    serve(
        stack,
        SupervisorServer(
            root / "sock",
            root / "supervisor.db",
            load("e1")["inc"],
            bytes(32),
            ("/bin/false",),
            allow_unverified_host_for_tests=True,
        ),
    )
    open_node(ledger)
    stack.callback(ledger.s.db.close)


def campaign(
    seed: int, counts: Counter[str], ledger: http.Integration, issuer: ExitStack, node: ExitStack
) -> None:
    rng = random.Random(seed)
    conflict = seed % 4 == 0
    ledger.setUp()
    ledger.replies = []
    listen(ledger, issuer)
    boot(ledger, node)
    pin = Pin(pub("ticket"), 0, T["exp"], T["exp"], "active", "ticket", POLICY)
    pins = {(T["iss"], T["kid"]): pin}
    grants = [
        ledger.issuer.issue(OWNER, f"{i:032x}", SPEC)
        for i in rng.sample(range(1, 100), 1 if conflict else rng.randint(2, 4))
    ]
    ledger.now += 2
    rng.shuffle(grants)
    receipts: list[Obj] = []
    commits: dict[str, str] = {}
    for i, grant in enumerate(grants, 1):
        tid = ticket_id(decode(grant)[0])
        request = load("r1") | dict(ticket=tid)
        p = admit(grant, pins, POLICY, OWNER, request, ledger.now)
        handle = f"{i:032x}"
        execution = f"{i + 100:032x}"
        ledger.s.hold(p, request, handle)
        if rng.randrange(4) == 0:
            issuer.close()
            ledger.restart()
            listen(ledger, issuer)
            counts["issuer"] += 1
            assert not ledger.rows("SELECT tid FROM settlements")
        evidence = ledger.s.commit(
            p,
            handle,
            execution,
            lambda g, r, token=grant: admit(token, pins, POLICY, OWNER, r, ledger.now) == g,
        )
        commits[tid] = digest("sce1", decode(evidence, "sce1")[0])
        receipts.append(load("u1") | dict(ticket=tid, exec=execution))

    def lose(a: Obj | None, h: tuple[int, str], objects: list[str]) -> Obj:
        assert objects
        reply = ledger.peer(a, h, objects)
        assert reply["continuity"] == "ok"
        raise TimeoutError("response lost after durable write")

    def recover_anchor(pending: set[str]) -> None:
        old = ledger.out.anchor
        assert not ledger.out.step(ledger.peer)
        reply = ledger.replies[-1]
        assert reply["continuity"] == "stale_anchor"
        assert reply["results"] == []
        assert ledger.out.anchor == reply["hw"] != old
        assert set(ledger.out.batch()) == pending
        counts["stale_anchor"] += 1

    if seed % 2:
        with pytest.raises(TimeoutError):
            ledger.out.step(lose)
        counts["commit_drops"] += 1
        recover_anchor(set(commits.values()))
    assert ledger.out.step(ledger.peer) == set(commits.values())
    if seed % 2:
        assert ledger.replies[-1]["continuity"] == "ok"
        assert {r["status"] for r in ledger.replies[-1]["results"]} == {"duplicate"}
        counts["commit_duplicates"] += len(commits)
    ledger.now = load("d1")["ts"]
    rng.shuffle(receipts)
    expected = {u["ticket"]: digest("sur1", u) for u in receipts}
    for u in receipts:
        ledger.s.finalize(u, Signer("receipt"))
    decisions: dict[str, str] = {}
    conflict_acks = []
    by_id = {oid: tid for tid, oid in expected.items()}

    def check() -> None:
        rows = ledger.rows("SELECT tid,oid,wire,d FROM settlements")
        assert len(rows) == len({r[0] for r in rows})
        assert decisions.keys() <= {r[0] for r in rows}
        for tid, oid, raw, d in rows:
            assert not conflict
            assert oid == expected[tid] == digest("sur1", decode(raw, "sur1")[0])
            ack = decode(d, "ssa1")[0]
            assert (ack["ticket"], ack["path"], ack["evidence"], ack["commit"]) == (
                tid,
                "settled",
                oid,
                commits[tid],
            )
            assert decisions.setdefault(tid, d) == d
        if conflict_acks:
            assert ledger.rows("SELECT * FROM conflict_acks") == conflict_acks
            assert set(ledger.out.batch()) == set(expected.values())
            assert ledger.rows("SELECT state FROM tickets") == [("conflict_held",)]
            assert ledger.issuer.hw(AUD)["pin_status"] == "quarantined_conflict"
        for tid, state, ack in ledger.s.sql(
            "SELECT ticket_id,status,ack FROM outbox WHERE kind='receipt'"
        ):
            if state == "acked":
                assert ack == decisions[tid]

    if conflict:
        wrong = wire("sur1", receipts[0] | dict(exec="0" * 32), "receipt")
        reply = ledger.peer(ledger.out.anchor, ledger.s.head(), [wrong])
        assert reply["results"][0]["status"] == "conflict_held"
        ledger.out.prefix(reply["hw"])
        conflict_acks = ledger.rows("SELECT * FROM conflict_acks")
        assert len(conflict_acks) == 1
        check()

    def restart(kind: str) -> None:
        if kind == "issuer":
            issuer.close()
            ledger.restart()
            listen(ledger, issuer)
        else:
            epoch = ledger.s.epoch
            assert ledger.s.sql("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
            node.close()
            boot(ledger, node)
            assert ledger.s.epoch == epoch + 1
        counts[kind] += 1
        check()

    def partial(a: Obj | None, h: tuple[int, str], objects: list[str]) -> Obj:
        reply = ledger.peer(a, h, objects)
        assert len(reply["results"]) == len(objects) > 1
        return reply | dict(results=reply["results"][:-1])

    def reordered(a: Obj | None, h: tuple[int, str], objects: list[str]) -> Obj:
        return ledger.peer(a, h, list(reversed(objects)))

    if rng.randrange(2):
        restart(rng.choice(["issuer", "node"]))
    with pytest.raises(TimeoutError):
        ledger.out.step(lose)
    counts["drops"] += 1
    check()
    assert len(decisions) == (0 if conflict else len(expected))
    # A node takeover can advance the high-water mark even on a held conflict.
    stale = ledger.call(http.NODE + "hw")["hw"] != ledger.out.anchor
    if not conflict:
        assert stale
    if stale:
        recover_anchor(set(expected.values()))
        counts["conflict_stale_anchor" if conflict else "receipt_stale_anchor"] += 1
    actions = ["issuer", "node", "duplicate"] + ([] if conflict else ["partial"])
    rng.shuffle(actions)
    for action in actions:
        if action in ("issuer", "node"):
            restart(action)
            continue
        if action == "partial":
            with pytest.raises(ValueError, match="invalid ticket contract"):
                ledger.out.step(partial)
            assert set(ledger.out.batch()) == set(expected.values())
        else:
            objects = [r["wire"] for r in ledger.out.batch().values()]
            rng.shuffle(objects)
            reply = ledger.peer(ledger.out.anchor, ledger.s.head(), objects)
            assert len(reply["results"]) == len(expected)
            for result in reply["results"]:
                assert result["status"] == ("conflict_held" if conflict else "decided")
                if not conflict:
                    assert result["d"] == decisions[by_id[result["id"]]]
            ledger.out.prefix(reply["hw"])
        counts[action] += 1
        check()
    if not conflict:
        # Keep the envelope intact but lose one signed decision. Only that row retries.
        missing = rng.choice(list(expected.values()))

        def incomplete(a: Obj | None, h: tuple[int, str], objects: list[str]) -> Obj:
            reply = reordered(a, h, objects)
            for result in reply["results"]:
                if result["id"] == missing:
                    del result["d"]
            return reply

        assert not ledger.out.step(incomplete)
        assert set(ledger.out.batch()) == {missing}
        check()
        counts["partial_ack"] += 1
        restart(rng.choice(["issuer", "node"]))
    for _ in range(2):
        assert not ledger.out.step(reordered)
        check()
    states = [r[0] for r in ledger.s.sql("SELECT state FROM admissions")]
    if conflict:
        assert states == ["finalized"]
        assert ledger.out.alerts
        counts["held"] += 1
    else:
        assert states == ["settled"] * len(expected)
        assert not ledger.out.batch()
        restart("issuer")
        before = ledger.rows("SELECT * FROM settlements ORDER BY tid")
        wires = [row[0] for row in ledger.rows("SELECT wire FROM settlements")]
        replay = ledger.peer(ledger.out.anchor, ledger.s.head(), wires)
        assert replay["continuity"] == "ok"
        assert {r["id"] for r in replay["results"]} == set(expected.values())
        for result in replay["results"]:
            assert result["status"] == "decided"
            assert result["d"] == decisions[by_id[result["id"]]]
        assert ledger.rows("SELECT * FROM settlements ORDER BY tid") == before
        assert not ledger.out.batch()
        check()
        counts["settled_replays"] += len(wires)
        counts["settled"] += len(decisions)


@pytest.mark.slow
def test_dst_outbox_recovery_fuzz() -> None:
    counts: Counter[str] = Counter()
    for seed in (*range(12), 16):
        ledger = http.Integration()
        try:
            with ExitStack() as issuer, ExitStack() as node:
                campaign(seed, counts, ledger, issuer, node)
        except BaseException as exc:
            exc.add_note(f"outbox seed={seed}")
            try:
                assert ledger.doCleanups()
            except Exception as cleanup:
                exc.add_note(f"cleanup failed: {cleanup!r}")
            raise
        else:
            assert ledger.doCleanups()
    assert all(
        counts[k] > 0
        for k in (
            "issuer",
            "node",
            "duplicate",
            "partial",
            "partial_ack",
            "drops",
            "commit_drops",
            "commit_duplicates",
            "settled_replays",
            "stale_anchor",
            "conflict_stale_anchor",
            "receipt_stale_anchor",
            "held",
            "settled",
        )
    )
