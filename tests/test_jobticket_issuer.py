from __future__ import annotations

import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

from swarmlab.cluster.ticket_issuer import (
    ISS,
    SCHEMA,
    SCHEMA_VERSION,
    ChangedSpec,
    ManagedKey,
    Obj,
    TicketIssuer,
)
from swarmlab.cluster.ticket_verify import Policy
from swarmlab.contracts.ticket import MAX, decode, ticket_id
from test_jobticket_codec import ed, load, seed
from test_jobticket_evidence import wire
from test_jobticket_redemption import Signer

T = load("t1")
AUD = T["aud"]
OWNER = T["sub"]
SPKI = "a" * 64
SPEC = {k: T[k] for k in ("aud", "profile", "work", "limits", "net")}
KEY = "a" * 32
E = wire("sce1", load("e1"), "evidence")
N = wire("snr1", load("n1"), "evidence")
U = wire("sur1", load("u1"), "receipt")
D = wire("ssa1", load("d1"), "ack")
ANCHOR: Obj = dict(lsn=10, chain="a" * 64)
HEAD = ANCHOR | dict(epoch=3)
POLICY = Policy(
    AUD,
    frozenset([OWNER]),
    frozenset([(T["work"]["repo"], T["work"]["commit"], T["work"]["workload"])]),
    load("r1")["manifest"],
    1,
    T["limits"],
)


def pub(name: str):
    return ed.public_key_from_seed(seed(name))


class Ledger(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "issuer.db"
        self.now = T["iat"]
        self.ticket = ManagedKey(T["kid"], pub("ticket"), Signer("ticket"))
        self.ack = ManagedKey(load("d1")["kid"], pub("ack"), Signer("ack"))
        self.restart()
        self.issuer.pin(
            AUD, SPKI, (load("e1")["kid"], pub("evidence")), (load("u1")["kid"], pub("receipt")), 30
        )
        self.issuer.authorize(POLICY)
        for scope in (ISS, OWNER, "global"):
            self.issuer.quota(scope, (10, MAX, MAX), (20, MAX, MAX))

    def restart(self):
        self.issuer = TicketIssuer(self.path, self.ticket, self.ack, lambda: self.now)

    def grant(self):
        with patch("secrets.token_hex", return_value=T["nonce"]):
            value = self.issuer.issue(OWNER, KEY, SPEC)
        self.assertEqual(value, wire("sjt1", T, "ticket"))
        self.now = load("d1")["ts"]
        self.issuer.batch(AUD, None, HEAD, [])
        return value

    def send(self, w: str) -> Obj:
        return self.issuer.batch(AUD, ANCHOR, HEAD, [w])["results"][0]

    def rows(self, sql: str):
        with self.issuer.tx(False) as db:
            return [tuple(r) for r in db.execute(sql)]


class IssuerTests(Ledger):
    def test_grant_race_and_caps(self):
        self.issuer.quota(OWNER, (1, MAX, MAX), (1, MAX, MAX))
        with ThreadPoolExecutor(8) as pool:

            def issue(_: int):
                return self.issuer.issue(OWNER, KEY, SPEC)

            values = list(pool.map(issue, range(32)))
        self.assertEqual(len(set(values)), 1)
        self.assertRaises(ChangedSpec, self.issuer.issue, OWNER, KEY, SPEC | dict(profile="other"))
        self.now += 86400
        self.assertRaises(ValueError, self.issuer.issue, OWNER, "b" * 32, SPEC)
        self.assertEqual(self.issuer.issue(OWNER, KEY, SPEC), values[0])
        self.assertEqual(self.rows("SELECT cpu,mem FROM tickets"), [(1800000, 1843200000)])

    def test_distinct_key_quota_race(self):
        # Independent reservations compete for the last outstanding/daily slot.
        self.issuer.quota(OWNER, (1, MAX, MAX), (1, MAX, MAX))
        n = 16
        barrier = threading.Barrier(n)

        def issue(i: int) -> str | None:
            barrier.wait()
            try:
                return self.issuer.issue(OWNER, format(i, "032x"), SPEC)
            except ValueError:
                return None

        with ThreadPoolExecutor(n) as pool:
            values = list(pool.map(issue, range(n)))
        granted = [v for v in values if v]
        self.assertEqual(len(granted), 1)
        self.assertEqual(values.count(None), n - 1)
        self.assertEqual(self.rows("SELECT count(*),count(wire) FROM tickets"), [(1, 1)])
        self.assertEqual(self.rows("SELECT wire FROM tickets"), [(granted[0],)])

    def test_unpublished_hold_reclaimed(self):
        # Signer failure leaves wire NULL. No client retry follows.
        self.issuer.quota(OWNER, (1, MAX, MAX), (1, MAX, MAX))
        with patch.object(self.ticket.signer, "sign", side_effect=RuntimeError):
            self.assertRaises(RuntimeError, self.issuer.issue, OWNER, KEY, SPEC)
        self.assertEqual(self.rows("SELECT state,wire FROM tickets"), [("open", None)])
        self.assertRaises(ValueError, self.issuer.issue, OWNER, "b" * 32, SPEC)
        self.now = T["exp"]
        fresh = self.issuer.issue(OWNER, "b" * 32, SPEC)
        self.assertEqual(
            self.rows("SELECT request_key,state,wire IS NULL FROM tickets ORDER BY request_key"),
            [(KEY, "cancelled", 1), ("b" * 32, "open", 0)],
        )
        # The idempotency record survives: same terms refused, changed terms still 409.
        self.assertRaises(ValueError, self.issuer.issue, OWNER, KEY, SPEC)
        self.assertRaises(ChangedSpec, self.issuer.issue, OWNER, KEY, SPEC | dict(profile="x"))
        self.assertEqual(
            self.rows("SELECT state,wire FROM tickets WHERE request_key='" + KEY + "'"),
            [("cancelled", None)],
        )
        self.assertEqual(self.issuer.issue(OWNER, "b" * 32, SPEC), fresh)
        self.assertRaises(ValueError, self.issuer.issue, OWNER, "c" * 32, SPEC)

    def test_pre_cancelled_schema_refused(self):
        legacy = SCHEMA.replace(",'cancelled'", "").replace(
            " CHECK(state!='cancelled' OR wire IS NULL),", ""
        )
        self.path = self.path.with_name("legacy.db")
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(legacy)
        with self.assertRaisesRegex(RuntimeError, "unversioned issuer"):
            self.restart()

    def test_schema_version_and_reformatted_ddl(self):
        self.assertEqual(self.rows("PRAGMA user_version"), [(SCHEMA_VERSION,)])
        self.path = self.path.with_name("formatted.db")
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(SCHEMA.replace("tickets(tid", "tickets( /* id */ tid"))
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self.restart()
        self.restart()

    def test_reject_partial_and_future_without_changes(self):
        for version, error in [
            (0, "unversioned issuer"),
            (-1, "unsupported issuer user_version -1"),
            (99, "unsupported issuer user_version 99"),
        ]:
            with self.subTest(version=version):
                self.path = self.path.with_name(f"partial-{version}.db")
                with closing(sqlite3.connect(self.path)) as db:
                    db.execute("CREATE TABLE unrelated(x)")
                    db.execute(f"PRAGMA user_version = {version}")
                before = self.path.read_bytes()
                with self.assertRaisesRegex(RuntimeError, error):
                    self.restart()
                self.assertEqual(self.path.read_bytes(), before)

    def test_incomplete_v1_schema_rejected_on_open(self):
        self.ack = ManagedKey("new-ack", ed.public_key_from_seed(bytes(32)), Signer("ack"))

        def snapshot():
            return (
                self.rows("SELECT * FROM issuer_keys ORDER BY kid"),
                self.rows("PRAGMA user_version"),
                self.rows("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"),
            )

        with closing(sqlite3.connect(self.path)) as db:
            db.execute("DROP TABLE conflict_acks")
            before = snapshot()
            with self.assertRaisesRegex(
                RuntimeError, "issuer schema v1: missing table conflict_acks"
            ):
                self.restart()
            self.assertEqual(snapshot(), before)
            db.execute("CREATE TABLE conflict_acks(cid, payload, sign_state)")
            before = snapshot()
            with self.assertRaisesRegex(RuntimeError, "conflict_acks missing columns .*'d'"):
                self.restart()
            self.assertEqual(snapshot(), before)

    def check_wal_transition(self, code: int, message: str, *, persistent: bool = False):
        self.path = self.path.with_name("fresh.db")
        error = sqlite3.OperationalError(message)
        error.sqlite_errorcode = code
        attempts = 0

        class Connection(sqlite3.Connection):
            def execute(self, sql: str, parameters: Any = (), /):
                nonlocal attempts
                if sql == "PRAGMA journal_mode=WAL":
                    attempts += 1
                    if attempts > 2:
                        raise AssertionError("WAL retry exceeded the simulated deadline")
                    if persistent or attempts == 1:
                        raise error
                return super().execute(sql, parameters)

        with patch("sqlite3.connect", partial(sqlite3.connect, factory=Connection)):
            if persistent:
                with patch("swarmlab.cluster.ticket_issuer.time") as clock:
                    clock.monotonic.side_effect = [100, 129.99, 130]
                    with self.assertRaises(sqlite3.OperationalError) as caught:
                        self.restart()
                    self.assertIs(caught.exception, error)
                    self.assertEqual(attempts, 2)
                    clock.sleep.assert_called_once_with(0.01)
            elif code == sqlite3.SQLITE_BUSY:
                self.restart()
                self.assertEqual(attempts, 2)
                self.assertEqual(self.rows("PRAGMA journal_mode"), [("wal",)])
            else:
                with self.assertRaises(sqlite3.OperationalError) as caught:
                    self.restart()
                self.assertIs(caught.exception, error)
                self.assertEqual(attempts, 1)

    def test_wal_transition_retries_busy(self):
        self.check_wal_transition(sqlite3.SQLITE_BUSY, "database is locked")

    def test_wal_transition_stops_at_deadline(self):
        self.check_wal_transition(sqlite3.SQLITE_BUSY, "database is locked", persistent=True)

    def test_wal_transition_propagates_io_error(self):
        self.check_wal_transition(sqlite3.SQLITE_IOERR, "disk I/O error")

    def test_concurrent_fresh_open(self):
        self.path = self.path.with_name("race.db")
        start = threading.Barrier(4, timeout=10)

        def open_issuer() -> TicketIssuer:
            start.wait()
            return TicketIssuer(self.path, self.ticket, self.ack, lambda: self.now)

        with ThreadPoolExecutor(max_workers=start.parties) as pool:
            futures = [pool.submit(open_issuer) for _ in range(start.parties)]
            for future in futures:
                future.result()
        self.restart()
        self.assertEqual(self.rows("PRAGMA integrity_check"), [("ok",)])
        self.assertEqual(self.rows("PRAGMA user_version"), [(SCHEMA_VERSION,)])
        self.assertEqual(self.rows("SELECT count(*) FROM issuer_keys"), [(2,)])

    def test_schema_initialization_rolls_back(self):
        self.path = self.path.with_name("failed.db")
        with patch("swarmlab.cluster.ticket_issuer.SCHEMA", SCHEMA + "INVALID;"):
            self.assertRaises(sqlite3.OperationalError, self.restart)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone(), (0,))
            self.assertEqual(db.execute("SELECT name FROM sqlite_master").fetchall(), [])

    def test_expiry_between_sweep_and_publish(self):
        self.issuer.quota(OWNER, (1, MAX, MAX), (1, MAX, MAX))
        sweep = self.issuer.sweep

        def advance():
            sweep()
            if self.rows("SELECT exp FROM tickets"):
                self.now = T["exp"]

        with patch.object(self.issuer, "sweep", side_effect=advance):
            self.assertRaises(ValueError, self.issuer.issue, OWNER, KEY, SPEC)
        self.assertEqual(self.rows("SELECT state,wire FROM tickets"), [("cancelled", None)])
        self.issuer.issue(OWNER, "b" * 32, SPEC)

    def test_concurrent_ack_signatures(self):
        self.grant()
        self.send(E)
        sign = self.ack.signer.sign
        scalar, prefix = ed._expand_seed(seed("ack"))

        def race(message: bytes) -> bytes:
            # Let another W5b win while this caller is outside the transaction.
            with patch.object(self.ack.signer, "sign", side_effect=sign):
                self.assertEqual(self.issuer.decision(AUD, ticket_id(T))["d"], D)
            with patch.object(ed, "_expand_seed", return_value=(scalar, prefix[::-1])):
                other = sign(message)
            self.assertNotEqual(other, decode(D, "ssa1")[1])
            self.assertTrue(ed.verify(self.ack.public, message, other))
            return other

        with patch.object(self.ack.signer, "sign", side_effect=race):
            self.assertEqual(self.send(U)["d"], D)
        self.assertEqual(self.rows("SELECT d FROM settlements"), [(D,)])

    def test_invalid_saved_ack_rejected_on_race_and_replay(self):
        self.grant()
        self.send(E)
        self.assertEqual(self.send(U)["d"], D)
        payload = load("d1")
        sign = self.ack.signer.sign
        for kind, invalid in [
            ("signature", wire("ssa1", payload, "ticket")),
            ("payload", wire("ssa1", payload | dict(ts=payload["ts"] + 1), "ack")),
        ]:
            with self.subTest(kind=kind):
                with self.issuer.tx() as db:
                    db.execute("UPDATE settlements SET sign_state='pending_sign',d=NULL")

                def race(message: bytes, invalid: str = invalid) -> bytes:
                    with self.issuer.tx() as db:
                        db.execute("UPDATE settlements SET sign_state='ready',d=?", (invalid,))
                    return sign(message)

                with patch.object(self.ack.signer, "sign", side_effect=race) as signer:
                    self.assertRaises(ValueError, self.issuer.decision, AUD, ticket_id(T))
                    signer.assert_called_once()
                self.assertEqual(self.rows("SELECT d FROM settlements"), [(invalid,)])
                self.assertRaises(ValueError, self.issuer.decision, AUD, ticket_id(T))

    def test_ready_ack_needs_only_retired_public_key(self):
        self.grant()
        self.send(E)
        self.assertEqual(self.send(U)["d"], D)
        replacement = ManagedKey("new-ack", ed.public_key_from_seed(bytes(32)), Signer("ack"))
        rotated = TicketIssuer(self.path, self.ticket, replacement, lambda: self.now)
        self.assertEqual(rotated.decision(AUD, ticket_id(T))["d"], D)

    def test_late_signer_after_cancel(self):
        self.issuer.quota(OWNER, (1, MAX, MAX), (1, MAX, MAX))
        real = Signer("ticket")

        def slow(message: bytes) -> bytes:
            self.now = T["exp"] + 1
            return real.sign(message)

        with (
            patch("secrets.token_hex", return_value=T["nonce"]),
            patch.object(self.ticket.signer, "sign", side_effect=slow),
        ):
            self.assertRaises(ValueError, self.issuer.issue, OWNER, KEY, SPEC)
        self.assertEqual(self.rows("SELECT state,wire FROM tickets"), [("cancelled", None)])
        decision = self.issuer.decision(AUD, ticket_id(T))
        self.assertEqual((decision["status"], decision["d"]), ("cancelled", None))
        self.assertRaises(ValueError, self.issuer.issue, OWNER, KEY, SPEC)
        self.issuer.issue(OWNER, "b" * 32, SPEC)
        self.assertEqual(
            self.rows("SELECT state,wire IS NULL FROM tickets ORDER BY request_key"),
            [("cancelled", 1), ("open", 0)],
        )
        # Evidence for a never-published ticket is refused outright.
        self.issuer.batch(AUD, None, HEAD, [])
        self.assertEqual(self.send(E)["status"], "invalid")

    def test_published_not_reclaimed(self):
        self.issuer.quota(OWNER, (1, MAX, MAX), (MAX, MAX, MAX))
        self.grant()
        self.now = T["exp"] + 1
        self.assertRaises(ValueError, self.issuer.issue, OWNER, "b" * 32, SPEC)
        self.assertEqual(self.rows("SELECT state FROM tickets"), [("open",)])

    def test_denied(self):
        for change in (
            dict(sub=OWNER),
            dict(profile="session"),
            dict(limits=T["limits"] | dict(infer_tokens=1)),
            dict(net=dict(mode="direct")),
        ):
            self.assertRaises(ValueError, self.issuer.issue, OWNER, KEY, SPEC | change)
        self.assertRaises(ValueError, self.issuer.issue, "steward:other", KEY, SPEC)
        self.issuer.quota("global", (1, 1, MAX), (1, MAX, MAX))
        self.assertRaises(ValueError, self.issuer.issue, OWNER, KEY, SPEC)
        self.assertFalse(self.rows("SELECT * FROM tickets"))

    def test_reordered_and_concurrent(self):
        self.grant()
        transient = self.send(U)
        self.assertEqual(transient["status"], "conflict_held")
        self.assertEqual(self.send(U), transient)
        self.assertEqual(self.issuer.decision(AUD, ticket_id(T))["status"], "open")
        self.assertEqual(self.send(E)["status"], "stored")
        self.assertEqual(self.send(E)["status"], "duplicate")
        with ThreadPoolExecutor(8) as pool:
            for r in pool.map(self.send, [U] * 32):
                self.assertEqual((r["status"], r["d"]), ("decided", D))
        self.restart()
        self.assertEqual(self.send(E)["d"], D)
        self.assertEqual(
            self.rows("SELECT cpu,mem,state FROM tickets"), [(96462, 48231 * 2048, "settled")]
        )
        self.assertEqual(self.rows("SELECT d FROM settlements"), [(D,)])
        other = wire("sur1", load("u1") | dict(ts=self.now), "receipt")
        self.now = T["exp"] + 1
        for w in (other, N, U, E, other):
            r = self.send(w)
            self.assertEqual((r["status"], r["d"]), ("settled_with_conflict", D))
        self.assertEqual(self.rows("SELECT count(*) FROM conflicts"), [(3,)])

    def test_conflict_precedence(self):
        self.grant()
        self.send(E)
        self.now = T["exp"] + 1
        d = self.send(N)["d"]
        for w in (E, N, U):
            r = self.send(w)
            self.assertEqual((r["status"], r["d"]), ("conflict_held", d))
        self.assertFalse(self.rows("SELECT * FROM settlements"))
        self.assertRaises(ValueError, self.issuer.issue, OWNER, "b" * 32, SPEC)
        self.issuer.retire(AUD)
        self.assertEqual(self.issuer.decision(AUD, ticket_id(T))["d"], d)

    def test_expiry_and_query(self):
        ticket = self.grant()
        self.assertEqual(self.send(N)["status"], "invalid")
        self.now = T["exp"] + 1
        q = self.issuer.batch(AUD, ANCHOR, HEAD, [])["queries"]
        self.assertEqual(q, [dict(ticket=ticket, q=ticket_id(T))])
        busy = dict(q=ticket_id(T), status="busy", retry_s=5)
        self.assertFalse(self.issuer.batch(AUD, ANCHOR, HEAD, [], [busy])["queries"])
        self.now += 5
        self.assertEqual(self.issuer.batch(AUD, ANCHOR, HEAD, [])["queries"], q)
        d = self.send(N)["d"]
        self.assertEqual(decode(d, "ssa1")[0]["path"], "released")
        self.assertEqual(self.send(E)["status"], "released_with_conflict")
        self.assertEqual(self.send(N)["d"], d)

    def test_bad_signatures_and_skew(self):
        self.grant()
        for tag, name in [("sce1", "e1"), ("snr1", "n1"), ("sur1", "u1")]:
            self.assertEqual(self.send(wire(tag, load(name), "ticket"))["status"], "invalid")
        n = load("n1") | dict(reason="released_precommit", attempt="e" * 32, ts=T["iat"] - 10)
        for change in (
            dict(ts=T["iat"] - 31),
            dict(kid="other"),
            dict(nonce="b" * 32),
            dict(aud=AUD.replace("robot-cluster", "other")),
        ):
            self.assertEqual(self.send(wire("snr1", n | change, "evidence"))["status"], "invalid")
        self.assertFalse(self.rows("SELECT * FROM evidence"))
        self.assertEqual(self.send(wire("snr1", n, "evidence"))["status"], "decided")

    def test_continuity(self):
        self.grant()
        h = dict(lsn=14, chain="e" * 64, epoch=4)
        self.assertRaises(ValueError, self.issuer.batch, AUD, ANCHOR, h, [E] * 17)
        self.assertIs(self.issuer.batch(AUD, ANCHOR, h, [])["fork_quarantined"], False)
        for a in (None, ANCHOR):
            r = self.issuer.batch(AUD, a, h, [E])
            self.assertEqual((r["continuity"], r["hw"], r["results"]), ("stale_anchor", h, []))
        self.assertFalse(self.rows("SELECT * FROM evidence"))
        r = self.issuer.batch(AUD, ANCHOR, HEAD | dict(epoch=4), [E])
        self.assertEqual(r["error"], "pin_quarantined_fork")
        self.assertEqual(self.issuer.batch(AUD, None, h, []), r)

    def test_wrong_exec(self):
        self.grant()
        self.send(E)
        r = self.send(wire("sur1", load("u1") | dict(exec="0" * 32), "receipt"))
        self.assertEqual(r["status"], "conflict_held")
        self.assertEqual(self.send(E)["d"], r["d"])
        self.assertEqual(self.issuer.hw(AUD)["pin_status"], "quarantined_conflict")

    def test_partial(self):
        self.grant()
        self.send(E)
        self.assertEqual(
            self.send(wire("sur1", load("u1") | dict(measure="partial"), "receipt"))["status"],
            "conflict_held",
        )
        self.assertEqual(
            self.rows("SELECT reason,cpu FROM tickets"), [("invalid_measurement", 1800000)]
        )

    def test_racing_release(self):
        self.grant()
        self.now = T["exp"] + 1
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(self.send, [E, N]))
        self.assertEqual(len(self.rows("SELECT * FROM evidence")), 1)
        self.assertIn(self.send(E)["status"], ("conflict_held", "released_with_conflict"))
        self.assertEqual(self.issuer.hw(AUD)["pin_status"], "quarantined_conflict")
