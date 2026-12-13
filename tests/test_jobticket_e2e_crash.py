from __future__ import annotations

import json
import os
import sqlite3
from http.client import HTTPConnection
from threading import Thread
from unittest.mock import patch

from swarmlab.cluster.evidence_outbox import Outbox
from swarmlab.cluster.redemption import Store
from swarmlab.cluster.ticket_issuer import Obj
from swarmlab.cluster.ticket_issuer_http import server
from swarmlab.cluster.ticket_verify import Pin, admit
from swarmlab.contracts.ticket import decode, ticket_id
from test_jobticket_codec import load
from test_jobticket_issuer import (
    ANCHOR,
    AUD,
    HEAD,
    KEY,
    OWNER,
    POLICY,
    SPEC,
    SPKI,
    D,
    E,
    Ledger,
    N,
    T,
    U,
    pub,
)
from test_jobticket_redemption import Signer, Supervisor

NODE = "/swarmlab/node/"
GET = "/swarmlab/tickets/" + ticket_id(T) + "/decision"


class Integration(Ledger):
    def start(self, enabled: bool = True):
        with patch.dict(os.environ, SWARMLAB_GRANTS_ENABLED=str(enabled).lower()):
            http = server(
                lambda: self.issuer,
                lambda h: OWNER if h.headers.get("Authorization") == "agent" else None,
                lambda h: SPKI if h.headers.get("Authorization") == "node" else None,
            )
        self.port = http.server_port
        thread = Thread(target=http.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(http.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(http.shutdown)

    def call(self, path: str, data: Obj | None = None, code: int = 200, role: str = "node") -> Obj:
        client = HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            client.request(
                "GET" if data is None else "POST",
                path,
                None if data is None else json.dumps(data),
                {"Authorization": role, "Idempotency-Key": KEY},
            )
            reply = client.getresponse()
            self.assertEqual(reply.status, code)
            return json.loads(reply.read())
        finally:
            client.close()

    def worker(self):
        self.start()
        with patch("secrets.token_hex", return_value=T["nonce"]):
            value = self.call("/swarmlab/grants", SPEC, role="agent")["ticket"]
        self.now += 2
        pin = Pin(pub("ticket"), 0, T["exp"], T["exp"], "active", "ticket", POLICY)
        self.p = admit(value, {(T["iss"], T["kid"]): pin}, POLICY, OWNER, load("r1"), self.now)
        e = load("e1")
        self.s = Store(
            self.path.with_name("node.db"),
            e["inc"],
            0,
            Supervisor(),
            Signer("evidence"),
            e["kid"],
            lambda: self.now,
        )
        self.addCleanup(self.s.db.close)
        for _ in range(3):
            self.s.takeover("boot", "sup", lambda _: True)
        self.out = Outbox(self.s, {(T["iss"], self.ack.kid): pub("ack")})
        self.replies: list[Obj] = []

    def commit(self, p: Obj, execution: str):
        attempt = "a" * 32
        self.s.hold(p, load("r1") | dict(ticket=ticket_id(p)), attempt)
        return self.s.commit(p, attempt, execution, lambda p, r: True)

    def peer(self, a: Obj | None, h: tuple[int, str], w: list[str]) -> Obj:
        anchor = None if a is None else dict(lsn=a["lsn"], chain=a["chain"])
        reply = self.call(
            NODE + "evidence",
            dict(anchor=anchor, head=dict(epoch=self.s.epoch, lsn=h[0], chain=h[1]), objects=w),
        )
        self.replies.append(reply)
        return reply

    def test_http(self):
        self.worker()
        self.assertEqual(self.commit(self.p, load("e1")["exec"]), E)
        self.assertEqual(self.out.step(self.peer), {load("d1")["commit"]})
        self.s.finalize(load("u1"), Signer("receipt"))
        self.now = load("d1")["ts"]

        def drop(a: Obj | None, h: tuple[int, str], w: list[str]) -> Obj:
            self.peer(a, h, w)
            raise TimeoutError

        self.assertRaises(TimeoutError, self.out.step, drop)
        self.assertEqual(self.out.step(self.peer), set())
        self.assertEqual(self.replies[-1]["continuity"], "stale_anchor")
        self.assertEqual(self.out.step(self.peer), set())
        self.assertEqual(self.call(GET)["d"], D)
        self.assertEqual(self.s.sql("SELECT state FROM admissions").fetchone()[0], "settled")
        self.assertEqual(self.s.sql("SELECT ack FROM outbox WHERE kind='receipt'").fetchone()[0], D)
        self.assertEqual(self.peer(self.out.anchor, self.s.head(), [E, U])["results"][0]["d"], D)

    def test_gate(self):
        self.start(False)
        self.call(NODE + "hw", code=404)
        self.call("/swarmlab/grants", SPEC, 404, "agent")
        self.start()
        self.call(NODE + "hw", code=403, role="agent")
        self.call("/swarmlab/grants", SPEC, 403)
        self.call(GET, code=404)
        self.call(NODE + "poll", dict(anchor=None, head=HEAD, objects=[E]), 400)

    def pending(self, replay: bool, conflict: bool = False):
        self.grant()
        self.send(E)
        if conflict:
            self.now = T["exp"] + 1
        obj = N if conflict else U
        with patch.object(self.ack.signer, "sign", side_effect=RuntimeError("halt")):
            self.assertRaises(RuntimeError, self.send, obj)
        self.restart()
        self.start()
        table = "conflict_acks" if conflict else "settlements"
        before = self.rows("SELECT * FROM tickets")
        pin = self.issuer.hw(AUD)
        raw, state, d = self.rows("SELECT payload,sign_state,d FROM " + table)[0]
        self.assertEqual((state, d), ("pending_sign", None))
        db = sqlite3.connect(self.path, isolation_level=None)
        self.addCleanup(db.close)

        def version():
            return db.execute("PRAGMA data_version").fetchone()[0]

        def fetch():
            if replay:
                return self.call(NODE + "evidence", dict(anchor=ANCHOR, head=HEAD, objects=[obj]))[
                    "results"
                ][0]["d"]
            return self.call(GET)["d"]

        v = version()
        saved = fetch()
        self.assertEqual(version(), v + 1)
        self.assertEqual(
            self.rows("SELECT payload,sign_state,d FROM " + table), [(raw, "ready", saved)]
        )
        if not conflict:
            self.assertEqual(saved, D)
        self.assertEqual(fetch(), saved)
        self.assertEqual(self.call(GET)["d"], saved)
        self.assertEqual(version(), v + 1)
        self.assertEqual(before, self.rows("SELECT * FROM tickets"))
        self.assertEqual(pin, self.issuer.hw(AUD))

    def test_get_recovery(self):
        self.pending(False)

    def test_replay_recovery(self):
        self.pending(True)

    def test_conflict_recovery(self):
        self.pending(False, True)

    def test_grant_recovery(self):
        with patch.object(self.ticket.signer, "sign", side_effect=RuntimeError):
            self.assertRaises(RuntimeError, self.issuer.issue, OWNER, KEY, SPEC)
        frozen = self.rows("SELECT nonce,payload FROM tickets")
        self.restart()
        self.now += 10
        p = decode(self.issuer.issue(OWNER, KEY, SPEC))[0]
        self.assertEqual((p["nonce"], p["iat"]), (frozen[0][0], T["iat"]))
        self.assertEqual(frozen, self.rows("SELECT nonce,payload FROM tickets"))

    def mixed(self, terminal: bool):
        self.worker()
        other = decode(self.issuer.issue(OWNER, "b" * 32, SPEC))[0]
        tid = ticket_id(other)
        execution = "b" * 32
        if terminal:
            self.commit(other, execution)
            self.out.step(self.peer)
            self.s.finalize(load("u1") | dict(ticket=tid, exec=execution), Signer("receipt"))
            # Lose the HTTP response after U2 commits. Restore only the anchor.
            u = self.s.sql("SELECT wire FROM outbox WHERE kind='receipt'").fetchone()[0]
            prior = self.peer(self.out.anchor, self.s.head(), [u])
            self.out.prefix(prior["hw"])
        self.commit(self.p, load("e1")["exec"])
        if not terminal:
            self.commit(other, execution)
        apply = self.issuer._object

        def interrupt(aud: str, epoch: int, w: str):
            result = apply(aud, epoch, w)
            if w == E:
                if terminal:
                    self.issuer.retire(AUD)
                else:
                    hw = self.issuer.hw(AUD)["hw"]
                    self.issuer.batch(AUD, None, hw | dict(chain="0" * 64), [])
            return result

        with patch.object(self.issuer, "_object", side_effect=interrupt):
            self.assertEqual(self.out.step(self.peer), set())
        reply = self.replies[-1]
        self.assertIs(reply["fork_quarantined"], True)
        self.assertTrue(self.out.retired)
        self.assertEqual(
            [r["status"] for r in reply["results"]],
            ["stored", "decided" if terminal else "fork_quarantined"],
        )
        self.assertEqual(
            self.s.sql("SELECT status FROM outbox WHERE id=?", (load("d1")["commit"],)).fetchone()[
                0
            ],
            "pending",
        )
        if terminal:
            self.assertEqual(
                self.s.sql("SELECT state FROM admissions WHERE ticket_id=?", (tid,)).fetchone()[0],
                "settled",
            )
            self.assertEqual(
                self.call("/swarmlab/tickets/" + tid + "/decision")["d"], reply["results"][1]["d"]
            )
        else:
            self.assertEqual(self.rows("SELECT tid FROM evidence"), [(ticket_id(T),)])
        self.assertRaises(ValueError, self.out.step, self.peer)
        self.assertEqual(
            self.call(NODE + "evidence", dict(anchor=None, head=HEAD, objects=[E]), 409)["results"],
            [],
        )

    def test_retired_terminal_suffix(self):
        self.mixed(True)

    def test_fork_open_suffix(self):
        self.mixed(False)
