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
MAX_BATCH = 16  # §7.3: at most 16 objects per request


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
        rows = {
            r["id"]: r
            for r in s.sql(
                "SELECT * FROM outbox WHERE status='pending' ORDER BY kind!='commit', rowid LIMIT ?",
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
            elif status in ("decided", "settled_with_conflict", "released_with_conflict"):
                if status != "decided":
                    self.alerts.add(oid)
                try:
                    self.ack(row, result["d"])
                except (ValueError, KeyError):
                    self.alerts.add(oid)
                    if status != "decided" and not self.retired:
                        with s.tx("N", "park"):
                            cas(
                                s.sql(
                                    "UPDATE outbox SET status='quarantined' WHERE id=? AND status='pending'",
                                    (oid,),
                                )
                            )
            elif status != "stored":
                self.alerts.add(oid)
        return allowed

    def ack(self, row: sqlite3.Row, wire: str):
        s = self.store
        d, sig = decode(wire, "ssa1")
        key = self.pins[d["iss"], d["kid"]]
        require(verify(key, signed_bytes("ssa1", d), sig))
        tid = row["ticket_id"]
        require(d["ticket"] == tid and d["evidence"] == row["id"])
        with s.tx("N", "W6"):
            if row["kind"] == "receipt":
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
