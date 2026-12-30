"""Full-read worker journal oracle, independent of the delta capture."""

import hashlib
import json
from contextlib import contextmanager
from typing import Any

from swarmlab.cluster.redemption import Store
from swarmlab.contracts.ticket import MAX, require
from swarmlab.core import ticket_issuer_outbox as protocol

DOMAIN = b"swarmlab.journal-chain.v1\n"


def packed(value: Any):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha(value: bytes):
    return hashlib.sha256(value).hexdigest()


def snapshot(self: Store):
    # Reference implementation: derive the write set from stable row images.
    # outbox_queue is local send scheduling only (FIFO positions, no evidence, no
    # authority) and is deliberately outside the journal.
    result: dict[tuple[str, tuple[Any, ...]], str] = {}
    for table in (
        "writer",
        "admissions",
        "permits",
        "tombstones",
        "commit_evidence",
        "transitions",
        "receipts",
        "outbox",
    ):
        for row in self.sql("SELECT * FROM " + table):
            key = tuple(row)[: 2 if table == "tombstones" else 1]
            result[table, key] = sha(packed(dict(row)))
    return result


class Reference(Store):
    def _install_capture(self) -> None:
        pass

    @contextmanager
    def tx(self, guard: str, event: str):
        with self.db:
            self.sql("BEGIN IMMEDIATE")
            w = self.sql("SELECT * FROM writer").fetchone()
            require(
                protocol.writable(
                    guard, w["epoch"] == self.epoch, w["fence_acked"], w["admission_open"]
                )
            )
            n, prev = self.head()
            require(n < MAX)
            before = snapshot(self)
            yield
            self.sql("INSERT INTO transitions VALUES(?,?)", (n + 1, event))
            after = snapshot(self)
            require(before.keys() <= after.keys())
            rows = sorted((t, k, v) for (t, k), v in after.items() if before.get((t, k)) != v)
            self.rows = rows
            tx = sha(packed({"rows": rows}))
            chain = sha(
                DOMAIN + bytes.fromhex(prev) + (n + 1).to_bytes(8, "big") + bytes.fromhex(tx)
            )
            require(self.head() == (n, prev))
            self.sql("INSERT INTO journal_chain VALUES(?,?,?)", (n + 1, chain, tx))
        if guard != "T":
            require(self.supervisor.checkpoint(self.epoch, (n + 1, chain)))
