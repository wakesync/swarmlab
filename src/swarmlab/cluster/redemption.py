"""Worker journal. One connection per writer thread. No guest creation here."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

from swarmlab.contracts.ticket import (
    MAX,
    canonical_bytes,
    digest,
    encode,
    request_digest,
    require,
    signed_bytes,
    strict,
    ticket_id,
)
from swarmlab.core import ticket_issuer_outbox as protocol

from .ticket_verify import window


class Signer(Protocol):
    def sign(self, message: bytes) -> bytes: ...


class Supervisor(Protocol):
    def fence(self, epoch: int, head: tuple[int, str]) -> tuple[int, str]: ...
    def checkpoint(self, epoch: int, head: tuple[int, str]) -> bool: ...


SCHEMA = """
CREATE TABLE IF NOT EXISTS writer(id INTEGER PRIMARY KEY CHECK(id=1), incarnation, epoch, fence_acked, admission_open, sup_boot, boot_id);
CREATE TABLE IF NOT EXISTS admissions(ticket_id TEXT PRIMARY KEY,issuer_id,nonce,owner,hold_epoch,commit_epoch,owner_epoch,launch_digest,execution_id UNIQUE,state,attempt,request,UNIQUE(issuer_id,nonce));
CREATE TABLE IF NOT EXISTS journal_chain(lsn INTEGER PRIMARY KEY,chain,tx_digest);
CREATE TABLE IF NOT EXISTS permits(execution_id TEXT PRIMARY KEY,epoch,launch_digest);
CREATE TABLE IF NOT EXISTS tombstones(issuer_id,nonce,ticket_id UNIQUE,n_payload,sign_state,PRIMARY KEY(issuer_id,nonce));
CREATE TABLE IF NOT EXISTS commit_evidence(ticket_id TEXT PRIMARY KEY,id UNIQUE,wire);
CREATE TABLE IF NOT EXISTS transitions(lsn INTEGER PRIMARY KEY,event);
CREATE TABLE IF NOT EXISTS receipts(ticket_id TEXT PRIMARY KEY,id UNIQUE,wire);
CREATE TABLE IF NOT EXISTS outbox(id TEXT PRIMARY KEY,ticket_id,kind,wire,status,ack,UNIQUE(ticket_id,kind));
CREATE TABLE IF NOT EXISTS outbox_queue(id TEXT PRIMARY KEY,seq INTEGER NOT NULL UNIQUE);
"""
DOMAIN = b"swarmlab.journal-chain.v1\n"


def sha(data: bytes):
    return hashlib.sha256(data).hexdigest()


def packed(value: Any):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def cas(cursor: sqlite3.Cursor):
    require(cursor.rowcount == 1)


class Store:
    def __init__(
        self,
        path: Path,
        inc: str,
        epoch: int,
        supervisor: Supervisor,
        signer: Signer,
        kid: str,
        clock: Callable[[], int],
        early: int = 0,
    ):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.sql = self.db.execute
        require(self.sql("PRAGMA journal_mode=WAL").fetchone()[0] == "wal")
        self.sql("PRAGMA synchronous=FULL")
        self.sql("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self.inc, self.epoch, self.supervisor = inc, epoch, supervisor
        self.signer, self.kid, self.clock, self.early = signer, kid, clock, early
        with self.db:
            self.sql("BEGIN IMMEDIATE")
            if not self.sql("SELECT 1 FROM writer").fetchone():
                self.sql("INSERT INTO writer VALUES(1,?,0,0,0,NULL,NULL)", (inc,))
                self.sql(
                    "INSERT INTO journal_chain VALUES(0,?,NULL)", (sha(DOMAIN + inc.encode()),)
                )
            require(self.sql("SELECT incarnation FROM writer").fetchone()[0] == inc)

    def head(self) -> tuple[int, str]:
        return tuple(
            self.sql("SELECT lsn,chain FROM journal_chain ORDER BY lsn DESC LIMIT 1").fetchone()
        )

    def snapshot(self):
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
            before = self.snapshot()
            yield
            self.sql("INSERT INTO transitions VALUES(?,?)", (n + 1, event))
            after = self.snapshot()
            require(before.keys() <= after.keys())
            rows = sorted((t, k, v) for (t, k), v in after.items() if before.get((t, k)) != v)
            tx = sha(packed({"rows": rows}))
            chain = sha(
                DOMAIN + bytes.fromhex(prev) + (n + 1).to_bytes(8, "big") + bytes.fromhex(tx)
            )
            require(self.head() == (n, prev))
            self.sql("INSERT INTO journal_chain VALUES(?,?,?)", (n + 1, chain, tx))
        if guard != "T":
            require(self.supervisor.checkpoint(self.epoch, (n + 1, chain)))

    def takeover(self, boot: str, sup_boot: str, continuity: Callable[[tuple[int, str]], bool]):
        with self.tx("T", "takeover"):
            self.sql(
                "UPDATE writer SET epoch=epoch+1,fence_acked=0,admission_open=0,boot_id=?,sup_boot=?",
                (boot, sup_boot),
            )
        self.epoch += 1
        ack = self.supervisor.fence(self.epoch, self.head())
        with self.tx("I", "install"):
            require(ack == (self.epoch, sup_boot))
            self.sql("UPDATE writer SET fence_acked=1")
        require(continuity(self.head()))
        with self.tx("R", "reconcile"):
            # Live executions need the independent adoption protocol; fail closed.
            require(
                protocol.adoptable(
                    {r[0] for r in self.sql("SELECT DISTINCT state FROM admissions")}
                )
            )
            self.sql("UPDATE admissions SET owner_epoch=?", (self.epoch,))
        with self.tx("O", "open"):
            self.sql("UPDATE writer SET admission_open=1")

    def hold(self, p: dict[str, Any], r: dict[str, Any], attempt: str):
        tid = ticket_id(p)
        with self.tx("N", "hold"):
            window(p, self.clock(), self.early)
            require(
                p["aud"].endswith(":" + self.inc) and r["owner"] == p["sub"] and r["ticket"] == tid
            )
            require(
                not self.sql(
                    "SELECT 1 FROM tombstones WHERE issuer_id=? AND nonce=?", (p["iss"], p["nonce"])
                ).fetchone()
            )
            request_digest(r)
            self.sql(
                "INSERT INTO admissions VALUES(?,?,?,?,?,NULL,?,NULL,NULL,'held',?,?)",
                (
                    tid,
                    p["iss"],
                    p["nonce"],
                    p["sub"],
                    self.epoch,
                    self.epoch,
                    attempt,
                    canonical_bytes(r).decode(),
                ),
            )

    def base(self, p: dict[str, Any]) -> dict[str, Any]:
        require(p["aud"].endswith(":" + self.inc))
        return dict(
            v=1,
            iss=p["iss"],
            nonce=p["nonce"],
            ticket=ticket_id(p),
            aud=p["aud"],
            node=p["aud"].split(":")[2],
            inc=self.inc,
            kid=self.kid,
            epoch=self.epoch,
            ts=self.clock(),
        )

    def queue(self, kind: str, tag: str, obj: dict[str, Any], wire: str):
        oid = digest(tag, obj)
        self.sql(
            "INSERT INTO outbox VALUES(?,?,?,?,'pending',NULL)", (oid, obj["ticket"], kind, wire)
        )
        return oid

    def commit(
        self,
        p: dict[str, Any],
        attempt: str,
        execution: str,
        recheck: Callable[[dict[str, Any], dict[str, Any]], bool],
    ):
        e = self.base(p)
        tid = e["ticket"]
        row = self.sql("SELECT request FROM admissions WHERE ticket_id=?", (tid,)).fetchone()
        require(row)
        r = strict(row[0].encode())
        launch = dict(
            epoch=self.epoch,
            exec=execution,
            ticket=tid,
            request=request_digest(r),
            manifest=r["manifest"],
        )
        e.update(
            exec=execution, sub=p["sub"], request=launch["request"], launch=digest("launch", launch)
        )
        window(p, e["ts"], self.early)
        wire = encode(e, self.signer.sign(signed_bytes("sce1", e)), "sce1")
        with self.tx("N", "commit"):
            require(recheck(p, r))
            window(p, self.clock(), self.early)
            cas(
                self.sql(
                    "UPDATE admissions SET state='committed',execution_id=?,commit_epoch=?,launch_digest=? WHERE ticket_id=? AND state='held' AND attempt=? AND owner_epoch=?",
                    (execution, self.epoch, e["launch"], tid, attempt, self.epoch),
                )
            )
            self.sql("INSERT INTO permits VALUES(?,?,?)", (execution, self.epoch, e["launch"]))
            oid = self.queue("commit", "sce1", e, wire)
            self.sql("INSERT INTO commit_evidence VALUES(?,?,?)", (tid, oid, wire))
        return wire

    def release(self, p: dict[str, Any], attempt: str | None = None):
        with self.tx("N", "release"):
            n = self.base(p)
            tid = n["ticket"]
            if attempt is None:
                require(n["ts"] >= p["exp"])
                require(
                    not self.sql(
                        "SELECT 1 FROM admissions WHERE issuer_id=? AND nonce=?",
                        (p["iss"], p["nonce"]),
                    ).fetchone()
                )
                n.update(reason="expired_unpresented")
            else:
                require(n["ts"] >= p["iat"] - self.early)
                cas(
                    self.sql(
                        "UPDATE admissions SET state='released' WHERE ticket_id=? AND state='held' AND owner_epoch=? AND attempt=?",
                        (tid, self.epoch, attempt),
                    )
                )
                n.update(reason="released_precommit", attempt=attempt)
            signed_bytes("snr1", n)
            self.sql(
                "INSERT INTO tombstones VALUES(?,?,?,?,'pending_sign')",
                (p["iss"], p["nonce"], tid, canonical_bytes(n).decode()),
            )
        return self.finish_n(tid)

    def finish_n(self, tid: str):
        raw = self.sql("SELECT n_payload FROM tombstones WHERE ticket_id=?", (tid,)).fetchone()[0]
        n = strict(raw.encode())
        wire = encode(n, self.signer.sign(signed_bytes("snr1", n)), "snr1")
        with self.tx("N", "sign N"):
            cas(
                self.sql(
                    "UPDATE tombstones SET sign_state='ready' WHERE ticket_id=? AND n_payload=? AND sign_state='pending_sign'",
                    (tid, raw),
                )
            )
            self.queue("nonredemption", "snr1", n, wire)
        return wire

    def finalize(self, u: dict[str, Any], receipt_signer: Signer):
        wire = encode(u, receipt_signer.sign(signed_bytes("sur1", u)), "sur1")
        with self.tx("N", "finalize"):
            cas(
                self.sql(
                    "UPDATE admissions SET state='finalized' WHERE state='committed' AND ticket_id=? AND execution_id=? AND owner_epoch=?",
                    (u["ticket"], u["exec"], self.epoch),
                )
            )
            oid = self.queue("receipt", "sur1", u, wire)
            self.sql("INSERT INTO receipts VALUES(?,?,?)", (u["ticket"], oid, wire))
