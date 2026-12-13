from __future__ import annotations

import sqlite3
from collections.abc import Callable
from typing import Any

from swarmlab.cluster.evidence_outbox import Outbox, ProtocolError
from swarmlab.contracts.ticket import (
    canonical_bytes,
    decode,
    digest,
    encode,
    signed_bytes,
    strict,
    ticket_id,
)
from test_jobticket_codec import ed, load, seed
from test_jobticket_redemption import Fixture, Signer


def wire(tag: str, p: dict[str, Any], key: str):
    return encode(p, Signer(key).sign(signed_bytes(tag, p)), tag)


class Peer:
    """In-process issuer double. W5 commits independently of W5b."""

    def __init__(self):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.sql = self.db.execute
        self.sql("CREATE TABLE decisions(ticket PRIMARY KEY,payload,state,wire)")
        self.quota = 0
        self.retired = False
        self.stored: set[str] = set()
        self.retire_after_first = False
        self.calls: list[list[str]] = []
        self.batch_flag = True

    def freeze(self, d: dict[str, Any]):
        self.sql(
            "INSERT INTO decisions VALUES(?,?,'pending_sign',NULL)",
            (d["ticket"], canonical_bytes(d)),
        )
        self.quota += 1

    def decision(self, tid: str) -> str:
        row = self.sql("SELECT payload,state,wire FROM decisions WHERE ticket=?", (tid,)).fetchone()
        if not row:
            raise KeyError(tid)
        payload, state, saved = row
        if state == "ready":
            return saved
        value = wire("ssa1", strict(payload), "ack")
        self.sql(
            "UPDATE decisions SET state='ready',wire=? WHERE ticket=? AND payload=? AND state='pending_sign'",
            (value, tid, payload),
        )
        return self.sql("SELECT wire FROM decisions WHERE ticket=?", (tid,)).fetchone()[0]

    def __call__(self, anchor: Any, head: tuple[int, str], wires: list[str]) -> dict[str, Any]:
        if self.retired:
            return {"continuity": "fork_quarantined"}
        self.calls.append(wires)
        results: list[dict[str, Any]] = []
        for value in wires:
            tag = value.split(".")[0]
            obj, _ = decode(value, tag)
            tid = obj["ticket"]
            oid = digest(tag, obj)
            match = self.sql("SELECT payload FROM decisions WHERE ticket=?", (tid,)).fetchone()
            saved = strict(match[0]) if match else {}
            if oid in (saved.get("evidence"), saved.get("commit")):
                # §7.1: E replayed after settlement returns the stored settled D.
                result = dict(status="decided", d=self.decision(tid))
            elif self.retired:
                result = dict(status="fork_quarantined")
            elif tag == "sce1":
                result = dict(status="duplicate" if oid in self.stored else "stored")
                self.stored.add(oid)
            elif (
                tag == "sur1"
                and load("d1")["commit"] in self.stored
                and oid == load("d1")["evidence"]
            ):
                self.freeze(load("d1"))
                result = dict(status="decided", d=self.decision(tid))
            else:
                result = dict(status="conflict_held")
            results.append(dict(id=oid, **result))
            if self.retire_after_first:
                self.retired = True
        return dict(
            continuity="ok",
            hw=None,
            results=results,
            fork_quarantined=self.retired and self.batch_flag,
        )


class Evidence(Fixture):
    def setUp(self):
        super().setUp()
        self.peer = Peer()
        self.addCleanup(self.peer.db.close)
        d = load("d1")
        self.client = Outbox(self.s, {(d["iss"], d["kid"]): ed.public_key_from_seed(seed("ack"))})

    def test_signature_only(self):
        d = load("d1")
        for replay in (False, True):
            peer = Peer()
            self.addCleanup(peer.db.close)
            peer.freeze(d)

            def fetch(peer: Peer = peer, replay: bool = replay):
                if replay:
                    return peer(None, (0, ""), [wire("sur1", load("u1"), "receipt")])["results"][0][
                        "d"
                    ]
                return peer.decision(d["ticket"])

            before = peer.db.total_changes
            first = fetch()
            self.assertEqual(peer.db.total_changes, before + 1)
            self.assertEqual(first, fetch())
            self.assertEqual(peer.db.total_changes, before + 1)
            self.assertEqual(peer.quota, 1)
            self.assertEqual(peer.stored, set())
            self.assertEqual(
                peer.sql("SELECT payload FROM decisions").fetchone()[0], canonical_bytes(d)
            )

    def test_retry(self):
        self.commit()
        self.s.finalize(load("u1"), Signer("receipt"))
        calls: list[list[str]] = []
        replies: list[dict[str, Any]] = []

        def drop(a: Any, h: Any, w: list[str]):
            calls.append(w)
            replies.append(self.peer(a, h, w))
            if len(calls) == 1:
                raise TimeoutError
            return replies[-1]

        self.assertRaises(TimeoutError, self.client.step, drop)
        self.assertEqual(self.client.step(drop), set())
        self.assertEqual(calls[0], calls[1])
        d = load("d1")
        self.assertEqual(
            [(x["id"], x["status"]) for x in replies[0]["results"]],
            [(d["commit"], "stored"), (d["evidence"], "decided")],
        )
        self.assertEqual(
            [(x["id"], x["status"]) for x in replies[1]["results"]],
            [(d["commit"], "decided"), (d["evidence"], "decided")],
        )
        saved = self.peer.decision(d["ticket"])
        self.assertTrue(all(x["d"] == saved for x in replies[1]["results"]))
        self.assertEqual(decode(saved, "ssa1")[0], d)
        self.assertEqual(self.peer.quota, 1)
        self.assertEqual(self.s.sql("SELECT state FROM admissions").fetchone()[0], "settled")
        self.assertEqual(
            [
                tuple(r)
                for r in self.s.sql("SELECT id,status,ack FROM outbox ORDER BY kind!='commit'")
            ],
            [(d["commit"], "acked", saved), (d["evidence"], "acked", saved)],
        )
        self.assertEqual(self.client.alerts, set())

    def test_invalid_d(self):
        self.commit()
        self.s.finalize(load("u1"), Signer("receipt"))

        def corrupt(a: Any, h: Any, w: list[str]):
            reply = self.peer(a, h, w)
            reply["results"][1]["d"] = wire("ssa1", load("d1") | {"nonce": "0" * 32}, "ack")
            return reply

        self.client.step(corrupt)
        self.assertEqual(self.s.sql("SELECT state FROM admissions").fetchone()[0], "finalized")
        self.client.step(self.peer)
        self.assertEqual(self.s.sql("SELECT state FROM admissions").fetchone()[0], "settled")

    def receipt_row(self):
        u = load("u1")
        return self.s.sql(
            "SELECT status,wire,ack FROM outbox WHERE id=?", (digest("sur1", u),)
        ).fetchone()

    def rewrite(self, change: Callable[[dict[str, Any]], None]):
        """Wrap the peer, letting change(result) rewrite the U result in place."""
        uid = digest("sur1", load("u1"))

        def send(a: Any, h: Any, w: list[str]):
            reply = self.peer(a, h, w)
            for result in reply["results"]:
                if result["id"] == uid:
                    change(result)
            return reply

        return send

    def test_conflict_without_d(self):
        self.commit()
        self.s.finalize(load("u1"), Signer("receipt"))
        before = self.receipt_row()

        def drop(result: dict[str, Any]):
            result["status"] = "settled_with_conflict"
            del result["d"]

        self.client.step(self.rewrite(drop))
        self.assertEqual(tuple(self.receipt_row()), ("pending", before["wire"], None))
        self.assertEqual(self.s.sql("SELECT state FROM admissions").fetchone()[0], "finalized")
        self.assertIn(digest("sur1", load("u1")), self.client.alerts)
        self.client.step(self.rewrite(lambda r: r.update(status="settled_with_conflict")))
        row = self.receipt_row()
        self.assertEqual((row["status"], row["wire"]), ("acked", before["wire"]))
        self.assertEqual(decode(row["ack"], "ssa1")[0], load("d1"))
        self.assertEqual(self.s.sql("SELECT state FROM admissions").fetchone()[0], "settled")

    def test_conflict_secondary_parks(self):
        self.commit()
        self.s.finalize(load("u1"), Signer("receipt"))
        held = {k: v for k, v in load("d1").items() if k not in ("commit", "exec")}
        informational = wire("ssa1", held | {"path": "conflict_held", "evidence": "f" * 64}, "ack")
        self.client.step(
            self.rewrite(lambda r: r.update(status="settled_with_conflict", d=informational))
        )
        self.assertEqual(self.receipt_row()["status"], "pending")
        other = wire("ssa1", load("d1") | {"evidence": "f" * 64}, "ack")
        self.client.step(self.rewrite(lambda r: r.update(status="settled_with_conflict", d=other)))
        self.assertEqual(self.receipt_row()["status"], "quarantined")
        self.assertEqual(self.s.sql("SELECT state FROM admissions").fetchone()[0], "finalized")
        self.assertIn(digest("sur1", load("u1")), self.client.alerts)

    def answer(self, d: str | None, status: str = "decided"):
        """Issuer reply: E rows stored, every other row gets the given D."""

        def send(a: Any, h: Any, w: list[str]) -> dict[str, Any]:
            results: list[dict[str, Any]] = []
            for value in w:
                tag = value.split(".")[0]
                oid = digest(tag, decode(value, tag)[0])
                if tag == "sce1":
                    results.append(dict(id=oid, status="stored"))
                else:
                    results.append(dict(id=oid, status=status, d=d))
            return dict(continuity="ok", hw=None, results=results, fork_quarantined=False)

        return send

    def test_w6_rejects(self):
        self.commit()
        self.s.finalize(load("u1"), Signer("receipt"))
        d = load("d1")
        good = wire("ssa1", d, "ack")
        payload = good.rsplit(".", 1)[0]
        settled = {k: v for k, v in d.items() if k not in ("commit", "exec")}
        before = self.receipt_row()
        bad = {
            "bad signature": payload + "." + good.rsplit(".", 1)[1][::-1],
            "foreign signature": encode(d, ed.sign(seed("ack"), b"other"), "ssa1"),
            "wrong key": wire("ssa1", d, "receipt"),
            "unknown kid": wire("ssa1", d | {"kid": "sa-other"}, "ack"),
            "evidence": wire("ssa1", d | {"evidence": "e" * 64}, "ack"),
            "path": wire("ssa1", settled | {"path": "released"}, "ack"),
            "commit": wire("ssa1", d | {"commit": "c" * 64}, "ack"),
            "exec": wire("ssa1", d | {"exec": "e" * 32}, "ack"),
            "ticket": wire("ssa1", d | {"ticket": "a" * 64}, "ack"),
            "conflict_held path": wire("ssa1", settled | {"path": "conflict_held"}, "ack"),
            "missing": None,
        }
        for status in ("decided", "settled_with_conflict"):
            for name, value in bad.items():
                if name == "evidence" and status != "decided":
                    continue  # a verified D for other evidence parks, see test_conflict_secondary_parks
                with self.subTest(name=name, status=status):
                    self.client.alerts.clear()
                    self.client.step(self.answer(value, status))
                    self.assertEqual(tuple(self.receipt_row()), ("pending", before["wire"], None))
                    self.assertEqual(
                        self.s.sql("SELECT state FROM admissions").fetchone()[0], "finalized"
                    )
                    self.assertIn(d["evidence"], self.client.alerts)
        self.client.step(self.answer(good))
        self.assertEqual(tuple(self.receipt_row()), ("acked", before["wire"], good))
        self.assertEqual(self.s.sql("SELECT state FROM admissions").fetchone()[0], "settled")

    def test_w6_released(self):
        self.now = self.p["exp"] + 1
        n = decode(self.s.release(self.p), "snr1")[0]
        nid = digest("snr1", n)
        row = self.s.sql("SELECT wire FROM outbox WHERE id=?", (nid,)).fetchone()[0]
        base = {k: v for k, v in load("d1").items() if k not in ("commit", "exec")}
        released = base | {"path": "released", "evidence": nid}
        for value in (
            wire("ssa1", released | {"evidence": "e" * 64}, "ack"),
            wire("ssa1", released, "receipt"),
            wire("ssa1", load("d1") | {"evidence": nid}, "ack"),
            wire("ssa1", released | {"nonce": "f" * 32}, "ack"),
        ):
            self.client.step(self.answer(value))
            self.assertEqual(
                tuple(
                    self.s.sql("SELECT status,wire,ack FROM outbox WHERE id=?", (nid,)).fetchone()
                ),
                ("pending", row, None),
            )
        good = wire("ssa1", released, "ack")
        self.client.step(self.answer(good))
        self.assertEqual(
            tuple(self.s.sql("SELECT status,wire,ack FROM outbox WHERE id=?", (nid,)).fetchone()),
            ("acked", row, good),
        )

    def test_released_conflict_secondary_parks(self):
        self.now = self.p["exp"] + 1
        nid = digest("snr1", decode(self.s.release(self.p), "snr1")[0])
        base = {k: v for k, v in load("d1").items() if k not in ("commit", "exec")}
        other = wire("ssa1", base | {"path": "released", "evidence": "e" * 64}, "ack")
        self.client.step(self.answer(other, "released_with_conflict"))
        self.assertEqual(
            self.s.sql("SELECT status FROM outbox WHERE id=?", (nid,)).fetchone()[0], "quarantined"
        )
        self.assertIn(nid, self.client.alerts)
        self.assertEqual(self.client.step(self.answer(other)), set())

    def extra(self, i: int):
        """Commit a further K (distinct nonce and exec). Returns its payload and exec."""
        p = self.p | {"nonce": f"{i:032x}"}
        tid = ticket_id(p)
        self.s.hold(p, load("r1") | {"ticket": tid}, self.attempt)
        execution = f"{i:032x}"
        self.s.commit(p, self.attempt, execution, lambda p, r: True)
        return p, execution

    def test_batch_bound(self):
        self.commit()
        self.s.finalize(load("u1"), Signer("receipt"))
        for i in range(1, 16):
            self.extra(0x100 + i)
        stored = dict(self.s.sql("SELECT id,wire FROM outbox").fetchall())
        kinds = dict(self.s.sql("SELECT wire,kind FROM outbox").fetchall())
        self.assertEqual(len(stored), 17)
        calls: list[list[str]] = []

        def send(a: Any, h: Any, w: list[str]):
            self.assertLessEqual(len(w), 16)
            calls.append(w)
            if len(calls) == 1:
                raise TimeoutError
            return self.peer(a, h, w)

        self.assertRaises(TimeoutError, self.client.step, send)
        self.assertEqual(len(self.client.step(send)), 16)
        self.assertEqual(self.client.step(send), set())
        self.assertEqual([len(w) for w in calls], [16, 16, 1])
        self.assertEqual(calls[0], calls[1])
        self.assertEqual([kinds[w] for w in calls[1]], ["commit"] * 16)
        self.assertEqual(kinds[calls[2][0]], "receipt")
        self.assertEqual(sorted(calls[1] + calls[2]), sorted(stored.values()))
        self.assertEqual(dict(self.s.sql("SELECT id,wire FROM outbox").fetchall()), stored)
        self.assertEqual(
            self.s.sql("SELECT count(*) FROM outbox WHERE status!='acked'").fetchone()[0], 0
        )
        self.assertEqual(
            self.s.sql(
                "SELECT state FROM admissions WHERE ticket_id=?", (load("u1")["ticket"],)
            ).fetchone()[0],
            "settled",
        )

    def test_held_batch_rotates(self):
        # 17 E rows, peer holds the first 16 and stores the 17th, plus one U row behind them.
        self.commit()
        self.s.finalize(load("u1"), Signer("receipt"))
        for i in range(1, 17):
            self.extra(0x100 + i)
        rows = self.s.sql("SELECT id,wire,kind FROM outbox ORDER BY rowid").fetchall()
        before = {r["id"]: r["wire"] for r in rows}
        commits = [r["wire"] for r in rows if r["kind"] == "commit"]
        receipt = next(r["wire"] for r in rows if r["kind"] == "receipt")
        self.assertEqual(len(commits), 17)
        held, last = set(commits[:16]), commits[16]
        calls: list[list[str]] = []
        drop = {2}

        def send(a: Any, h: Any, w: list[str]):
            calls.append(w)
            self.assertLessEqual(len(w), 16)
            results: list[dict[str, Any]] = []
            for value in w:
                tag = value.split(".")[0]
                oid = digest(tag, decode(value, tag)[0])
                status = "conflict_held" if value in held or tag != "sce1" else "stored"
                results.append(dict(id=oid, status=status))
            if len(calls) in drop:
                raise TimeoutError
            return dict(continuity="ok", hw=None, results=results, fork_quarantined=False)

        lid = next(k for k, v in before.items() if v == last)
        self.assertEqual(self.client.step(send), set())
        self.assertEqual(calls[0], commits[:16])
        # Lost reply on the second request: the retry is byte-identical.
        self.assertRaises(TimeoutError, self.client.step, send)
        self.assertEqual(self.client.step(send), {lid})
        self.assertEqual(calls[1], calls[2])
        # Bound: row 17 reaches the peer on completed step ceil(17/16) = 2.
        self.assertEqual(calls[2][0], last)
        self.assertEqual(len(calls[2]), 16)
        for _ in range(3):
            self.assertEqual(self.client.step(send), set())
        # Held rows are re-offered: each was offered in the first completed step and again
        # within the next ceil(16/16) = 1 step after the last E row was acked.
        self.assertEqual(set(calls[3]), held)
        self.assertEqual(set(calls[4]), held)
        # E first: U is never sent while 16 E rows are pending.
        self.assertFalse(any(receipt in w for w in calls))
        status = dict(self.s.sql("SELECT id,status FROM outbox").fetchall())
        self.assertEqual(status.pop(lid), "acked")
        self.assertEqual(set(status.values()), {"pending"})
        self.assertEqual(dict(self.s.sql("SELECT id,wire FROM outbox").fetchall()), before)
        self.assertEqual(
            self.s.sql("SELECT count(*) FROM outbox WHERE ack IS NOT NULL").fetchone()[0], 0
        )

    def test_offers_legacy_db(self):
        # An outbox DB from before outbox_offers opens cleanly, every row counts as unoffered.
        self.commit()
        self.s.finalize(load("u1"), Signer("receipt"))
        self.s.sql("DROP TABLE outbox_offers")
        self.s.db.close()
        self.s = self.connect(self.s.epoch)
        self.addCleanup(self.s.db.close)
        self.client.store = self.s
        self.assertEqual(self.client.step(self.peer), {load("d1")["commit"]})
        self.assertEqual(
            self.s.sql("SELECT count(*) FROM outbox WHERE status!='acked'").fetchone()[0], 0
        )
        self.assertEqual(self.s.sql("SELECT count(*) FROM outbox_offers").fetchone()[0], 0)

    def mixed(self, replay: bool, batch_flag: bool = True):
        """E1 for open K1 first, then a K2 object, with the pin retired after object 1."""
        self.commit()
        p = self.p | {"nonce": "1" * 32}
        tid = ticket_id(p)
        self.s.hold(p, load("r1") | {"ticket": tid}, self.attempt)
        execution = "b" * 32
        self.s.commit(p, self.attempt, execution, lambda p, r: True)
        eid = self.s.sql("SELECT id FROM commit_evidence WHERE ticket_id=?", (tid,)).fetchone()[0]
        uid = None
        if replay:
            u = load("u1") | {"ticket": tid, "exec": execution}
            self.s.finalize(u, Signer("receipt"))
            uid = digest("sur1", u)
            with self.s.tx("N", "prior stored E2"):
                self.s.sql("UPDATE outbox SET status='acked' WHERE id=?", (eid,))
            self.peer.freeze(
                load("d1")
                | {
                    "nonce": p["nonce"],
                    "ticket": tid,
                    "exec": execution,
                    "commit": eid,
                    "evidence": uid,
                }
            )
        second = uid if replay else eid
        before = dict(self.s.sql("SELECT id,wire FROM outbox").fetchall())
        self.peer.retire_after_first = True
        self.peer.batch_flag = batch_flag

        def send(a: Any, h: Any, w: list[str]):
            reply = self.peer(a, h, w)
            self.assertEqual(reply["fork_quarantined"], batch_flag)
            self.assertEqual(
                [(x["id"], x["status"]) for x in reply["results"]],
                [
                    (load("d1")["commit"], "stored"),
                    (second, "decided" if replay else "fork_quarantined"),
                ],
            )
            return reply

        self.assertEqual(self.client.step(send), set())
        self.assertTrue(self.client.retired)
        self.assertRaises(ValueError, self.client.step, send)
        self.assertEqual(len(self.peer.calls), 1)
        outbox = {
            r[0]: (r[1], r[2], r[3]) for r in self.s.sql("SELECT id,status,wire,ack FROM outbox")
        }
        self.assertEqual({k: v[1] for k, v in outbox.items()}, before)
        self.assertEqual(outbox[load("d1")["commit"]][0], "pending")
        state = self.s.sql("SELECT state FROM admissions WHERE ticket_id=?", (tid,)).fetchone()[0]
        if replay:
            saved = self.peer.decision(tid)
            self.assertEqual(outbox[second][0::2], ("acked", saved))
            self.assertEqual(state, "settled")
        else:
            self.assertEqual(outbox[second], ("pending", before[second], None))
            self.assertEqual(state, "committed")

    def test_retire_replay(self):
        # Batch flag only: no per-object fork_quarantined in the results.
        self.mixed(True)

    def test_retire_open(self):
        self.mixed(False)

    def test_retire_open_object_signal(self):
        # Per-object fork_quarantined only: the batch flag is false.
        self.mixed(False, batch_flag=False)

    def test_batch_flag_required(self):
        self.commit()
        before = dict(self.s.sql("SELECT id,wire FROM outbox").fetchall())
        head = self.s.head()
        for value in (None, 0, "false"):
            with self.subTest(value=value):

                def send(a: Any, h: Any, w: list[str], value: Any = value):
                    reply = self.peer(a, h, w)
                    if value is None:
                        del reply["fork_quarantined"]
                    else:
                        reply["fork_quarantined"] = value
                    return reply

                with self.assertRaisesRegex(ProtocolError, "fork_quarantined"):
                    self.client.step(send)
                self.assertFalse(self.client.retired)
                self.assertEqual(self.s.head(), head)
                self.assertEqual(
                    dict(
                        self.s.sql("SELECT id,wire FROM outbox WHERE status='pending'").fetchall()
                    ),
                    before,
                )
        self.assertEqual(self.client.step(self.peer), set(before))

    def test_empty_stale(self):
        n, chain = self.s.head()
        hw: dict[str, Any] = dict(epoch=3, lsn=n, chain=chain)

        def stale(*args: Any):
            return dict(continuity="stale_anchor", hw=hw, results=[])

        self.client.step(stale)
        self.assertEqual(self.client.anchor, hw)
        hw["chain"] = "0" * 64
        self.assertRaises(ValueError, self.client.step, stale)
        self.assertTrue(self.client.retired)
