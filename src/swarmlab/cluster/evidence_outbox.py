"""One retry step for a checkpointed worker. Transport provided by caller."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from typing import Any

from swarmlab.contracts.ticket import decode, require, signed_bytes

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
TERMINAL = ("decided", "settled_with_conflict", "released_with_conflict")
MAX_BATCH = 16  # §7.3: at most 16 objects per request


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
            if not row or row[0] != hw["chain"] or hw["epoch"] > self.store.epoch:
                self.retired = True
                raise ValueError("divergent journal")
            self.anchor = hw

    def step(self, peer: Callable[..., dict[str, Any]]) -> set[str]:
        s = self.store
        require(not self.retired)
        # E first across classes. Within a class, least-offered first, so held rows rotate
        # and every pending row of a class is offered within ceil(pending/16) completed
        # steps. A row with no offers entry (including every row of an older DB) counts 0.
        rows = {
            r["id"]: r
            for r in s.sql(
                "SELECT outbox.* FROM outbox LEFT JOIN outbox_offers USING(id) WHERE status='pending'"
                " ORDER BY kind!='commit', COALESCE(offered,0), outbox.rowid LIMIT ?",
                (MAX_BATCH,),
            )
        }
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
            if status in ("stored", "duplicate") and row["kind"] == "commit" and not self.retired:
                with s.tx("N", "stored"):
                    cas(
                        s.sql(
                            "UPDATE outbox SET status='acked' WHERE id=? AND status='pending'",
                            (oid,),
                        )
                    )
                allowed.add(oid)
            elif status in TERMINAL:
                if status != "decided":
                    self.alerts.add(oid)
                try:
                    d = self.check(row, result.get("d"))
                except (ValueError, KeyError):
                    # Unusable D: log only, the row stays eligible with the same bytes.
                    self.alerts.add(oid)
                    continue
                if self.matches(row, d):
                    try:
                        self.ack(row, d, result["d"])
                    except (ValueError, KeyError):
                        # Failed W6 check or local transaction: nothing changed, stays eligible.
                        self.alerts.add(oid)
                elif status != "decided" and d["path"] != "conflict_held" and not self.retired:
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
            elif status != "stored":
                self.alerts.add(oid)
        self.offered(rows)
        return allowed

    def offered(self, rows: dict[str, sqlite3.Row]):
        """Count one completed offer per row. Only reached after a fully applied reply, so a
        timeout, lost reply or protocol error resends the same rows in the same order."""
        db = self.store.db
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.executemany(
                "INSERT INTO outbox_offers(id,offered) VALUES(?,1)"
                " ON CONFLICT(id) DO UPDATE SET offered=offered+1",
                [(oid,) for oid in rows],
            )
            db.execute(
                "DELETE FROM outbox_offers WHERE id NOT IN (SELECT id FROM outbox WHERE status='pending')"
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
