"""One retry step for a checkpointed worker. Transport provided by caller."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from typing import Any

from swarmlab.contracts.ticket import decode, require, signed_bytes
from swarmlab.core import ticket_issuer_outbox as protocol

from .ed25519 import verify
from .redemption import Store, cas

STATUSES = {
    "stored",
    "duplicate",
    "decided",
    "conflict_held",
    "fork_quarantined",
    "settled_with_conflict",
    "released_with_conflict",
    "invalid",
}

MAX_BATCH = 16  # §7.3: at most 16 objects per request


# Local send queue (outbox_queue): unjournaled, grants nothing, only orders requests.
PRUNE = "DELETE FROM outbox_queue WHERE id NOT IN (SELECT id FROM outbox WHERE status='pending')"
TAIL = "SELECT COALESCE(MAX(seq),0) FROM outbox_queue"


class ProtocolError(ValueError):
    """Issuer reply outside the contract. Nothing was applied; rows stay eligible."""


class Outbox:
    def __init__(self, store: Store, pins: dict[tuple[str, str], bytes]):
        self.store = store
        self.pins = pins
        self.anchor = None
        self.retired = False
        self.alerts: set[str] = set()

    def prefix(self, hw: dict[str, Any] | None):
        if hw is not None:
            row = self.store.sql(
                "SELECT chain FROM journal_chain WHERE lsn=?", (hw["lsn"],)
            ).fetchone()
            if (
                not row
                or protocol.anchor_step(
                    (hw["lsn"], hw["chain"], hw["epoch"]), row[0], self.store.epoch
                )
                == "diverged"
            ):
                self.retired = True
                raise ValueError("divergent journal")
            self.anchor = hw

    def step(self, peer: Callable[..., dict[str, Any]]) -> set[str]:
        s = self.store
        require(not self.retired)
        rows = self.batch()
        head = s.head()
        require(s.supervisor.checkpoint(s.epoch, head))
        reply = peer(self.anchor, head, [r["wire"] for r in rows.values()])
        continuity = reply["continuity"]
        require(continuity in ("ok", "stale_anchor", "fork_quarantined"))
        if continuity == "fork_quarantined":
            self.retired = True
            return set()
        if continuity == "ok" and type(reply.get("fork_quarantined")) is not bool:
            # Required batch field (docs/design/jobticket-v7-p2-resolutions.md, P2-b).
            raise ProtocolError("issuer reply lacks required boolean fork_quarantined")
        self.prefix(reply["hw"])
        if continuity == "stale_anchor":
            require(reply["hw"] and not reply["results"])
            return set()
        results = reply["results"]
        self.retired = reply["fork_quarantined"] or any(
            x["status"] == "fork_quarantined" for x in results
        )
        require(len(results) == len(rows) and {x["id"] for x in results} == rows.keys())
        require(all(x["status"] in STATUSES for x in results))
        allowed: set[str] = set()
        for result in results:
            oid, status = result["id"], result["status"]
            row = rows[oid]
            step = protocol.reply_step(row["kind"], status, self.retired)
            if step == "authorize":
                with s.tx("N", "stored"):
                    cas(
                        s.sql(
                            "UPDATE outbox SET status='acked' WHERE id=? AND status='pending'",
                            (oid,),
                        )
                    )
                allowed.add(oid)
            elif step == "decide":
                if status != "decided":
                    self.alerts.add(oid)
                try:
                    d = self.check(row, result.get("d"))
                except (ValueError, KeyError):
                    # Unusable D: log only, the row stays eligible with the same bytes.
                    self.alerts.add(oid)
                    continue
                decision = protocol.decision_step(
                    status, d["path"], self.matches(row, d), self.retired
                )
                if decision == "ack":
                    try:
                        self.ack(row, d, result["d"])
                    except (ValueError, KeyError):
                        # Failed W6 check or local transaction: nothing changed, stays eligible.
                        self.alerts.add(oid)
                elif decision == "park":
                    # Verified terminal D for another object of this K: this row is the
                    # conflicting secondary submission. Park it for operator review.
                    self.alerts.add(oid)
                    with s.tx("N", "park"):
                        cas(
                            s.sql(
                                "UPDATE outbox SET status='quarantined' WHERE id=? AND status='pending' AND wire=?",
                                (oid, row["wire"]),
                            )
                        )
                else:
                    self.alerts.add(oid)
            elif step == "alert":
                self.alerts.add(oid)
        self.rotate(rows)
        return allowed

    def batch(self) -> dict[str, sqlite3.Row]:
        """Pick the next batch: E first across classes, FIFO by queue position within a class.

        Pending rows without a queue position (new arrivals, or every row of a DB from before
        outbox_queue) are appended at the tail in insertion order, so no row is ever placed
        ahead of an already queued row of its class. This is the only queue change before a
        completed reply. A retry after any incomplete exchange therefore never reorders the
        still pending rows of the failed request, and a full batch of E rows is resent
        identically even when new rows arrived in between. A new arrival can only take a
        slot it is entitled to: the end of a batch that was not full, or, for a new E row,
        behind the queued E rows and ahead of the rows of the other classes (E first)."""
        db = self.store.db
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(PRUNE)
            tail = db.execute(TAIL).fetchone()[0]
            fresh = db.execute(
                "SELECT id FROM outbox WHERE status='pending'"
                " AND id NOT IN (SELECT id FROM outbox_queue) ORDER BY rowid"
            ).fetchall()
            db.executemany(
                "INSERT INTO outbox_queue(id,seq) VALUES(?,?)",
                [(r[0], tail + i) for i, r in enumerate(fresh, 1)],
            )
            return {
                r["id"]: r
                for r in db.execute(
                    "SELECT outbox.* FROM outbox JOIN outbox_queue USING(id)"
                    " WHERE status='pending' ORDER BY kind!='commit', seq LIMIT ?",
                    (MAX_BATCH,),
                )
            }

    def rotate(self, rows: dict[str, sqlite3.Row]):
        """Move offered rows that are still pending to the tail, in batch order.

        Only reached after a fully applied reply. Rows that arrived during the exchange are
        not queued yet, so they join behind the rotated rows on the next step. No row ever
        gains a row ahead of it in its class, and each completed step that does not offer an
        E row clears 16 E rows from ahead of it. So an E row at rank k among pending E rows
        (when appended or rotated) is offered within ceil(k/16) completed steps, whatever
        arrives later. Other classes keep the same FIFO order in the slots E leaves free."""
        db = self.store.db
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(PRUNE)
            tail = db.execute(TAIL).fetchone()[0]
            db.executemany(
                "UPDATE outbox_queue SET seq=? WHERE id=?",
                [(tail + i, oid) for i, oid in enumerate(rows, 1)],
            )

    def binding(self, row: sqlite3.Row) -> tuple[str, str]:
        table = "tombstones" if row["kind"] == "nonredemption" else "admissions"
        found = self.store.sql(
            "SELECT issuer_id,nonce FROM " + table + " WHERE ticket_id=?", (row["ticket_id"],)
        ).fetchone()
        require(found)
        return found[0], found[1]

    def check(self, row: sqlite3.Row, wire: Any) -> dict[str, Any]:
        """Verify D under the pinned ACK key and bind it to this row's K. Writes nothing."""
        d, sig = decode(wire, "ssa1")
        key = self.pins[d["iss"], d["kid"]]
        require(verify(key, signed_bytes("ssa1", d), sig))
        require((d["iss"], d["nonce"]) == self.binding(row) and d["ticket"] == row["ticket_id"])
        return d

    @staticmethod
    def matches(row: sqlite3.Row, d: dict[str, Any]) -> bool:
        if row["kind"] == "commit":
            # §7.1: E replayed after settlement gets the stored settled D, keyed by D.commit.
            return d["path"] == "settled" and d["commit"] == row["id"]
        return d["evidence"] == row["id"]

    def ack(self, row: sqlite3.Row, d: dict[str, Any], wire: str):
        s = self.store
        tid = row["ticket_id"]
        require(self.matches(row, d))
        with s.tx("N", "W6"):
            if row["kind"] == "commit":
                # Terminal for this E row only. Never a CREATE authorization.
                require(
                    s.sql(
                        "SELECT 1 FROM admissions WHERE ticket_id=? AND issuer_id=? AND nonce=? AND execution_id=? AND state IN ('finalized','settled') AND EXISTS(SELECT 1 FROM receipts WHERE ticket_id=? AND id=?)",
                        (tid, d["iss"], d["nonce"], d["exec"], tid, d["evidence"]),
                    ).fetchone()
                )
            elif row["kind"] == "receipt":
                require(d["path"] == "settled")
                cas(
                    s.sql(
                        "UPDATE admissions SET state='settled' WHERE ticket_id=? AND issuer_id=? AND nonce=? AND state='finalized' AND execution_id=? AND EXISTS(SELECT 1 FROM commit_evidence WHERE ticket_id=? AND id=?)",
                        (tid, d["iss"], d["nonce"], d["exec"], tid, d["commit"]),
                    )
                )
            else:
                require(row["kind"] == "nonredemption" and d["path"] == "released")
                require(
                    s.sql(
                        "SELECT 1 FROM tombstones WHERE ticket_id=? AND issuer_id=? AND nonce=?",
                        (tid, d["iss"], d["nonce"]),
                    ).fetchone()
                )
            cas(
                s.sql(
                    "UPDATE outbox SET status='acked',ack=? WHERE id=? AND status='pending' AND wire=?",
                    (wire, row["id"], row["wire"]),
                )
            )
