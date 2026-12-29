"""Phase 1 single-authority ledger. BEGIN IMMEDIATE serializes the entire
ledger rather than individual pin -> K rows. Each object commits separately.
Managed signers never run in a database transaction. No launch API.
"""

from __future__ import annotations

import re
import secrets
import sqlite3
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from swarmlab.contracts.ticket import (
    ID,
    LIMITS,
    MAX,
    canonical_bytes,
    decode,
    digest,
    encode,
    fields,
    require,
    signed_bytes,
    strict,
    ticket_id,
)
from swarmlab.core import ticket_issuer_outbox as protocol

from .ed25519 import verify
from .redemption import Signer, cas, sha
from .ticket_verify import PROFILES, Policy, window

Obj = dict[str, Any]
ISS = "steward-grants"
PROFILE = "fp-verify-v1"
STOP = protocol.STOPPED_PINS
SCHEMA_VERSION = 1
_REQUIRED_COLUMNS = {
    "issuer_keys": "kid purpose pub",
    "pins": "aud inc channel ekid epub rkid rpub skew status lsn",
    "history": "aud lsn epoch chain",
    "entitlements": "owner aud work manifest version limits_blob",
    "caps": "scope n cpu mem day_n day_cpu day_mem",
    "tickets": (
        "tid nonce owner request_key spec aud manifest version payload wire exp day cpu mem "
        "state cid reason retry"
    ),
    "evidence": "tid oid tag execution wire",
    "settlements": "tid oid wire payload sign_state d",
    "conflicts": "cid tid oid reason wire",
    "conflict_acks": "cid payload sign_state d",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS issuer_keys(kid TEXT PRIMARY KEY,purpose,pub UNIQUE);
CREATE TABLE IF NOT EXISTS pins(aud TEXT PRIMARY KEY,inc UNIQUE,channel UNIQUE,ekid,epub,rkid,rpub,skew,status,lsn);
CREATE TABLE IF NOT EXISTS history(aud REFERENCES pins,lsn,epoch,chain,PRIMARY KEY(aud,lsn));
CREATE TABLE IF NOT EXISTS entitlements(owner,aud REFERENCES pins,work,manifest,version,limits_blob,PRIMARY KEY(owner,aud,work));
CREATE TABLE IF NOT EXISTS caps(scope TEXT PRIMARY KEY,n,cpu,mem,day_n,day_cpu,day_mem);
-- One issuer: nonce alone is unique. The ticket row is also its quota hold.
-- 'cancelled' is terminal: an expired hold that was never published (wire IS NULL).
CREATE TABLE IF NOT EXISTS tickets(tid TEXT PRIMARY KEY,nonce UNIQUE,owner,request_key,spec,aud REFERENCES pins,manifest,version,payload,wire,exp,day,cpu,mem,state DEFAULT 'open',cid,reason,retry DEFAULT 0,
 UNIQUE(owner,request_key), CHECK(state IN ('open','conflict_held','settled','released','cancelled')),
 CHECK(state!='cancelled' OR wire IS NULL),
 CHECK((state='conflict_held')=(cid IS NOT NULL AND reason IS NOT NULL)));
CREATE TABLE IF NOT EXISTS evidence(tid TEXT PRIMARY KEY REFERENCES tickets,oid UNIQUE,tag,execution,wire,
 CHECK((tag='sce1' AND execution IS NOT NULL) OR (tag='snr1' AND execution IS NULL)));
CREATE TABLE IF NOT EXISTS settlements(tid TEXT PRIMARY KEY REFERENCES tickets,oid UNIQUE,wire,payload,sign_state DEFAULT 'pending_sign',d);
CREATE TABLE IF NOT EXISTS conflicts(cid TEXT PRIMARY KEY,tid REFERENCES tickets,oid,reason,wire,UNIQUE(tid,oid,reason));
CREATE TABLE IF NOT EXISTS conflict_acks(cid TEXT PRIMARY KEY REFERENCES conflicts,payload,sign_state DEFAULT 'pending_sign',d);
"""


@dataclass(frozen=True)
class ManagedKey:
    kid: str
    public: bytes
    signer: Signer

    def wire(self, tag: str, raw: bytes) -> str:
        p = strict(raw)
        require(p["kid"] == self.kid)
        msg = signed_bytes(tag, p)
        sig = self.signer.sign(msg)
        if not verify(self.public, msg, sig):
            raise RuntimeError("managed signature mismatch")
        return encode(p, sig, tag)


class ChangedSpec(ValueError):
    """Idempotency key already used for different terms."""


class StrandedAck(RuntimeError):
    """A pending_sign ACK names a kid whose signer is not in the key ring."""


class _NeedsWrite(Exception):
    """A read-only pass found a state change; rerun under BEGIN IMMEDIATE."""


def position(x: Obj, head: bool):
    fields(x, "lsn chain epoch" if head else "lsn chain")
    require(type(x["chain"]) is str and re.fullmatch("[0-9a-f]{64}", x["chain"]))
    require(type(x["lsn"]) is int and 0 <= x["lsn"] <= MAX)
    if head:
        require(type(x["epoch"]) is int and 1 <= x["epoch"] <= MAX)


def measured(u: Obj, p: Obj) -> bool:
    a = u["used"]
    limits = p["limits"]
    sizes = ("vcpus", "mem_mib", "work_mib")
    if u["measure"] != "complete" or any(
        a[k] for k in ("infer_tokens", "infer_unreconciled", "egress_bytes", "egress_requests")
    ):
        return False
    if not a["run_ms"] <= a["elapsed_ms"] <= 1000 * limits["runtime_s"]:
        return False
    if u["exit"] == "launch_failed":
        return not any(a[k] for k in (*sizes, "run_ms", "overrun_ms"))
    return all(LIMITS[k][0] <= a[k] <= limits[k] for k in sizes) and (
        not a["overrun_ms"] or (u["exit"] == "timeout" and "result" not in u)
    )


class TicketIssuer:
    def __init__(
        self,
        path: Path,
        ticket: ManagedKey,
        ack: ManagedKey,
        clock: Callable[[], int],
        retired_acks: Iterable[ManagedKey] = (),
    ):
        """`ack` signs new decisions. `retired_acks` only finish W5b for pending
        rows frozen under an earlier ACK kid; each must already be on this ledger.
        """
        self.path, self.ticket, self.ack, self.clock = path, ticket, ack, clock
        retired = tuple(retired_acks)
        self.acks = {k.kid: k for k in (*retired, ack)}
        require(len(self.acks) == len(retired) + 1 and ticket.kid not in self.acks)
        require(len({ticket.public, *(k.public for k in self.acks.values())}) == len(self.acks) + 1)
        for key in (ticket, *self.acks.values()):
            require(len(key.public) == 32 and re.fullmatch(ID, key.kid))
        with self.tx() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise RuntimeError(
                        "unversioned issuer database is not empty; migration required"
                    )
                # executescript would implicitly commit the initialization transaction.
                statement = ""
                for line in SCHEMA.splitlines(keepends=True):
                    statement += line
                    if sqlite3.complete_statement(statement):
                        db.execute(statement)
                        statement = ""
                if statement.strip():
                    raise RuntimeError("incomplete issuer schema statement")
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            elif version != SCHEMA_VERSION:
                raise RuntimeError(
                    f"unsupported issuer user_version {version}; expected {SCHEMA_VERSION}"
                )
            # Lightweight v1 guard: required tables and column names only. A hand-built
            # DB stamped v1 is not checked for primary keys, defaults, column types,
            # indexes, triggers, or CHECK, UNIQUE and FOREIGN KEY constraints.
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for table, columns in _REQUIRED_COLUMNS.items():
                if table not in tables:
                    raise RuntimeError(f"issuer schema v{SCHEMA_VERSION}: missing table {table}")
                actual = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
                missing = set(columns.split()) - actual
                if missing:
                    raise RuntimeError(
                        f"issuer schema v{SCHEMA_VERSION}: {table} missing columns {sorted(missing)}"
                    )
            for purpose, key in [("ticket", ticket), ("ack", ack)]:
                prior = db.execute(
                    "SELECT purpose,pub FROM issuer_keys WHERE kid=?", (key.kid,)
                ).fetchone()
                if prior:
                    require(tuple(prior) == (purpose, key.public))
                else:
                    require(
                        not db.execute(
                            "SELECT 1 FROM pins WHERE ? IN (epub,rpub)", (key.public,)
                        ).fetchone()
                    )
                    db.execute(
                        "INSERT INTO issuer_keys VALUES(?,?,?)", (key.kid, purpose, key.public)
                    )
            for key in retired:
                prior = db.execute(
                    "SELECT purpose,pub FROM issuer_keys WHERE kid=?", (key.kid,)
                ).fetchone()
                require(prior and tuple(prior) == ("ack", key.public))
            # Fail closed: refuse a rotation that would strand a frozen W5a payload.
            for table in ("settlements", "conflict_acks"):
                for (raw,) in db.execute(
                    f"SELECT payload FROM {table} WHERE sign_state='pending_sign'"
                ).fetchall():
                    kid = strict(raw)["kid"]
                    if kid not in self.acks:
                        raise StrandedAck(f"pending {table} ACK needs retired kid {kid!r}")

        # Journal mode persists and cannot be changed inside the transaction.
        # Concurrent openers can get SQLITE_BUSY on the WAL lock upgrade
        # without invoking SQLite's busy handler. Retry only that transition.
        # A final attempt near the 30s deadline can still spend 30s in SQLite's
        # busy handler (connect timeout), so the transition can take about 60s.
        deadline = time.monotonic() + 30
        with closing(sqlite3.connect(path, timeout=30)) as db:
            while True:
                try:
                    require(db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal")
                    break
                except sqlite3.OperationalError as exc:
                    if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)

    @contextmanager
    def tx(self, write: bool = True) -> Generator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=30, isolation_level=None)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def pin(
        self,
        aud: str,
        channel: str,
        evidence: tuple[str, bytes],
        receipt: tuple[str, bytes],
        skew: int = 0,
    ):
        require(
            re.fullmatch(f"swarmlab:{ID}:{ID}:[0-9a-f]{{16}}", aud) and aud.split(":")[2] != "queue"
        )
        require(re.fullmatch("[0-9a-f]{64}", channel) and type(skew) is int and 0 <= skew <= 30)
        managed = {self.ticket.public, *(k.public for k in self.acks.values())}
        require(len(managed | {evidence[1], receipt[1]}) == len(managed) + 2)
        for kid, key in (evidence, receipt):
            require(re.fullmatch(ID, kid) and len(key) == 32)
        with self.tx() as db:
            require(
                not db.execute(
                    "SELECT 1 FROM issuer_keys WHERE pub IN (?,?)", (evidence[1], receipt[1])
                ).fetchone()
            )
            db.execute(
                "INSERT INTO pins VALUES(?,?,?,?,?,?,?,?,'active',NULL)",
                (aud, aud.split(":")[-1], channel, *evidence, *receipt, skew),
            )

    def channel(self, spki: str) -> str:
        with self.tx(False) as db:
            row = db.execute("SELECT aud FROM pins WHERE channel=?", (spki,)).fetchone()
            if not row:
                raise PermissionError
            return row[0]

    def retire(self, aud: str):
        with self.tx() as db:
            cas(db.execute("UPDATE pins SET status='retired' WHERE aud=?", (aud,)))

    def authorize(self, policy: Policy):
        require(re.fullmatch("[0-9a-f]{64}", policy.manifest))
        fields(policy.ceilings, " ".join(LIMITS))
        with self.tx() as db:
            db.execute("DELETE FROM entitlements WHERE aud=?", (policy.audience,))
            for owner in policy.owners:
                for repo, commit, workload in policy.revisions:
                    work = canonical_bytes(dict(repo=repo, commit=commit, workload=workload))
                    db.execute(
                        "INSERT INTO entitlements VALUES(?,?,?,?,?,?)",
                        (
                            owner,
                            policy.audience,
                            work,
                            policy.manifest,
                            policy.version,
                            canonical_bytes(policy.ceilings),
                        ),
                    )

    def quota(self, scope: str, outstanding: tuple[int, int, int], daily: tuple[int, int, int]):
        """Tickets, vCPU-ms, MiB-ms. Other dimensions fixed at zero."""
        require(all(type(n) is int and 0 <= n <= MAX for n in (*outstanding, *daily)))
        with self.tx() as db:
            db.execute(
                "INSERT OR REPLACE INTO caps VALUES(?,?,?,?,?,?,?)", (scope, *outstanding, *daily)
            )

    @staticmethod
    def _reserve(db: sqlite3.Connection, owner: str, day: int, cpu: int, mem: int):
        for scope in ("global", ISS, owner):
            cap = db.execute("SELECT * FROM caps WHERE scope=?", (scope,)).fetchone()
            require(cap)
            for offset, predicate, args in [
                (1, "state IN ('open','conflict_held')", ()),
                (4, "day=? AND state NOT IN ('released','cancelled')", (day,)),
            ]:
                totals = db.execute(
                    "SELECT count(*),coalesce(sum(cpu),0),coalesce(sum(mem),0) FROM tickets WHERE "
                    + predicate
                    + " AND (? OR owner=?)",
                    (*args, scope != owner, owner),
                ).fetchone()
                require(all(totals[i] + v <= cap[offset + i] for i, v in enumerate((1, cpu, mem))))

    def sweep(self):
        """Explicit expiry sweep for unpublished holds."""
        with self.tx() as db:
            self._reclaim(db, self.clock())

    @staticmethod
    def _reclaim(db: sqlite3.Connection, now: int):
        """Cancel expired holds that were never published. A published ticket is
        never reclaimed on expiry alone; it waits for evidence or a query answer.
        The row stays, so its idempotency key keeps refusing reuse.
        """
        db.execute(
            "UPDATE tickets SET state='cancelled' WHERE state='open' AND wire IS NULL AND exp<=?",
            (now,),
        )

    def issue(self, owner: str, key: str, spec: Obj) -> str:
        fields(spec, "aud work profile limits net")
        require(re.fullmatch("[0-9a-f]{32,128}", key))
        raw_spec = canonical_bytes(spec | {"sub": owner})
        fingerprint = sha(b"swarmlab.grant-spec.v1\n" + raw_spec)
        terms = strict(raw_spec)
        aud = terms["aud"]
        require(type(aud) is str)
        # Committed separately so a refusal below never rolls back the cancel.
        self.sweep()
        with self.tx() as db:
            now = self.clock()
            self._reclaim(db, now)
            pin = self._pin(db, aud)
            ent = db.execute(
                "SELECT * FROM entitlements WHERE owner=? AND aud=? AND work=?",
                (owner, aud, canonical_bytes(terms["work"])),
            ).fetchone()
            prior = db.execute(
                "SELECT * FROM tickets WHERE owner=? AND request_key=?", (owner, key)
            ).fetchone()
            step = protocol.grant_step(
                prior["state"] if prior else None,
                bool(prior and prior["wire"]),
                not prior or prior["spec"] == fingerprint,
            )
            if step == "changed":
                raise ChangedSpec
            require(ent and pin["status"] == "active" and terms["profile"] == PROFILE)
            if prior:
                if step == "replay":
                    return prior["wire"]
                require(step == "sign")
                require(prior["manifest"] == ent["manifest"] and prior["version"] == ent["version"])
                require(all(terms["limits"][k] <= strict(ent["limits_blob"])[k] for k in LIMITS))
                raw = prior["payload"]
            else:
                p: Obj = dict(
                    v=1,
                    iss=ISS,
                    kid=self.ticket.kid,
                    kind="verify",
                    nonce=secrets.token_hex(16),
                    iat=now,
                    nbf=now,
                    exp=now + 300,
                    **terms,
                )
                tid = ticket_id(p)
                raw = canonical_bytes(p)
                limits = p["limits"]
                ceilings = strict(ent["limits_blob"])
                require(
                    limits["op_timeout_s"] == 600
                    and all(limits[k] <= min(ceilings[k], PROFILES[PROFILE][k]) for k in LIMITS)
                )
                day = now // 86400
                ms = limits["runtime_s"] * 1000
                cpu, mem = ms * limits["vcpus"], ms * limits["mem_mib"]
                self._reserve(db, owner, day, cpu, mem)
                db.execute(
                    "INSERT INTO tickets(tid,nonce,owner,request_key,spec,aud,manifest,version,payload,exp,day,cpu,mem) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        tid,
                        p["nonce"],
                        owner,
                        key,
                        fingerprint,
                        aud,
                        ent["manifest"],
                        ent["version"],
                        raw,
                        p["exp"],
                        day,
                        cpu,
                        mem,
                    ),
                )
        wire = self.ticket.wire("sjt1", raw)
        # A slow signer may return after its hold expired. Commit the cancel on
        # its own, so the refusal below cannot roll it back.
        self.sweep()
        with self.tx() as db:
            require(self._pin(db, aud)["status"] == "active")
            require(
                db.execute(
                    "SELECT * FROM entitlements WHERE owner=? AND aud=? AND work=?",
                    (owner, aud, ent["work"]),
                ).fetchone()
                == ent
            )
            now = self.clock()
            published = db.execute(
                "UPDATE tickets SET wire=? WHERE payload=? AND wire IS NULL AND state='open' AND exp > ?",
                (wire, raw, now),
            )
            if not published.rowcount:
                self._reclaim(db, now)
            saved = db.execute("SELECT wire FROM tickets WHERE payload=?", (raw,)).fetchone()[0]
        # Commit cancellation before refusing; a concurrent publisher may have won instead.
        require(saved)
        return saved

    @staticmethod
    def _pin(db: sqlite3.Connection, aud: str) -> sqlite3.Row:
        pin = db.execute("SELECT * FROM pins WHERE aud=?", (aud,)).fetchone()
        if not pin:
            raise PermissionError
        return pin

    @staticmethod
    def _history(db: sqlite3.Connection, aud: str, lsn: int) -> Obj | None:
        row = db.execute(
            "SELECT lsn,epoch,chain FROM history WHERE aud=? AND lsn=?", (aud, lsn)
        ).fetchone()
        return dict(row) if row else None

    def hw(self, aud: str) -> Obj:
        with self.tx(False) as db:
            pin = self._pin(db, aud)
            return dict(
                status="ok", pin_status=pin["status"], hw=self._history(db, aud, pin["lsn"])
            )

    def _advance(self, aud: str, anchor: Obj | None, head: Obj) -> Obj:
        position(head, True)
        if anchor is not None:
            position(anchor, False)
        # P2-a: a matching replay needs no write, so it never takes the write lock.
        with self.tx(False) as db:
            reply = self._continuity(db, aud, anchor, head, False)
        if reply is None:
            with self.tx() as db:
                reply = self._continuity(db, aud, anchor, head, True)
        require(reply is not None)
        return reply or {}

    def _continuity(
        self, db: sqlite3.Connection, aud: str, anchor: Obj | None, head: Obj, write: bool
    ) -> Obj | None:
        """Returns None when a write is required; rerun inside BEGIN IMMEDIATE."""
        pin = self._pin(db, aud)
        status = pin["status"]
        hw = self._history(db, aud, pin["lsn"])
        reply: Obj = dict(hw=hw, results=[], queries=[])
        known = self._history(db, aud, head["lsn"])

        def position_of(row: Obj) -> protocol.Head:
            return row["lsn"], row["chain"], row["epoch"]

        hist = self._history(db, aud, anchor["lsn"]) if anchor and hw else None
        verdict = protocol.continuity(
            status,
            position_of(hw) if hw else None,
            position_of(known) if known else None,
            (anchor["lsn"], anchor["chain"]) if anchor else None,
            position_of(hist) if hist else None,
            position_of(head),
        )
        if verdict in ("stopped", "fork"):
            if status not in STOP:
                if not write:
                    return None
                status = "quarantined_fork"
                db.execute("UPDATE pins SET status=? WHERE aud=?", (status, aud))
            return reply | dict(continuity="fork_quarantined", error="pin_" + status)
        if verdict == "stale":
            return reply | dict(continuity="stale_anchor")
        if verdict == "advance":
            if not write:
                return None
            cas(
                db.execute(
                    "UPDATE pins SET lsn=? WHERE aud=? AND lsn IS ?",
                    (head["lsn"], aud, pin["lsn"]),
                )
            )
            db.execute(
                "INSERT INTO history VALUES(?,?,?,?)",
                (aud, head["lsn"], head["epoch"], head["chain"]),
            )
        return reply | dict(continuity="ok", hw=head, fork_quarantined=False)

    @staticmethod
    def _verify_stored_ack(db: sqlite3.Connection, row: sqlite3.Row) -> str:
        wire = row["d"]
        require(isinstance(wire, str))
        payload, signature = decode(wire, "ssa1")
        require(canonical_bytes(payload) == row["payload"])
        # Ready ACKs outlive their private signers, but not their registered public keys.
        key = db.execute(
            "SELECT pub FROM issuer_keys WHERE purpose='ack' AND kid=?", (payload["kid"],)
        ).fetchone()
        require(key and verify(key[0], signed_bytes("ssa1", payload), signature))
        return wire

    def _finish(self, tid: str, cid: str | None) -> str:
        # W5b is the only write permitted on decision retrieval, even after retirement.
        table, where, key = (
            ("conflict_acks", "cid=?", cid) if cid else ("settlements", "tid=?", tid)
        )
        query = f"SELECT * FROM {table} WHERE {where}"
        with self.tx(False) as db:
            row = db.execute(query, (key,)).fetchone()
            require(row)
            if row["sign_state"] == "ready":
                # Fail closed. Only an operator may reset a confirmed bad d to NULL
                # with sign_state='pending_sign' after verifying the frozen payload.
                # See docs/design/jobticket-v7-p2-resolutions.md for recovery.
                return self._verify_stored_ack(db, row)
            require(row["sign_state"] == "pending_sign")
            raw = row["payload"]
        # The frozen payload names its signer; never rewrite it to the active kid.
        signer = self.acks.get(strict(raw)["kid"])
        if signer is None:
            raise StrandedAck("pending ACK signer unavailable")
        wire = signer.wire("ssa1", raw)
        with self.tx() as db:
            db.execute(
                f"UPDATE {table} SET d=?,sign_state='ready' WHERE {where} AND payload=? AND sign_state='pending_sign'",
                (wire, key, raw),
            )
            saved = db.execute(query, (key,)).fetchone()
            require(saved and saved["sign_state"] == "ready" and saved["payload"] == raw)
            if saved["d"] == wire:
                return wire  # ManagedKey.wire already verified our signature.
            return self._verify_stored_ack(db, saved)

    @staticmethod
    def _status(db: sqlite3.Connection, t: sqlite3.Row) -> str:
        state = t["state"]
        if state in ("open", "conflict_held", "cancelled"):
            return state
        conflict = db.execute(
            "SELECT 1 FROM conflicts WHERE tid=? AND reason!='missing_commit'", (t["tid"],)
        ).fetchone()
        return state + "_with_conflict" if conflict else "decided"

    def decision(self, aud: str, tid: str) -> Obj:
        with self.tx(False) as db:
            pin = self._pin(db, aud)
            t = db.execute("SELECT * FROM tickets WHERE tid=? AND aud=?", (tid, aud)).fetchone()
            if not t:
                raise KeyError(tid)
            status = self._status(db, t)
        return dict(
            ticket_id=tid,
            hold_state=t["state"],
            pin_status=pin["status"],
            status=status,
            d=None if status in ("open", "cancelled") else self._finish(tid, t["cid"]),
        )

    def _verify(self, pin: sqlite3.Row, t: sqlite3.Row, tag: str, x: Obj, sig: bytes, epoch: int):
        require(t and t["wire"] and x["iss"] == ISS and t["aud"] == pin["aud"])
        p = strict(t["payload"])
        require(p["aud"].endswith(":" + x["node"] + ":" + x["inc"]))
        purpose = "r" if tag == "sur1" else "e"
        require(
            x["kid"] == pin[purpose + "kid"]
            and verify(pin[purpose + "pub"], signed_bytes(tag, x), sig)
        )
        if tag == "sur1":
            require(x["kind"] == p["kind"] and x["profile"] == p["profile"])
            return
        require(x["aud"] == t["aud"] and x["nonce"] == t["nonce"] and 1 <= x["epoch"] <= epoch)
        if tag == "sce1":
            window(p, x["ts"], pin["skew"])
            launch = {k: x[k] for k in ("epoch", "exec", "request", "ticket")}
            require(
                x["sub"] == t["owner"]
                and x["launch"] == digest("launch", launch | dict(manifest=t["manifest"]))
            )
        elif x["reason"] == "expired_unpresented":
            require(min(x["ts"], self.clock()) >= t["exp"])
        else:
            require(x["ts"] >= p["iat"] - pin["skew"])

    def _apply(
        self,
        db: sqlite3.Connection,
        pin: sqlite3.Row,
        t: sqlite3.Row,
        tag: str,
        x: Obj,
        oid: str,
        wire: str,
        write: bool = True,
    ) -> tuple[str, str | None]:
        """With write=False no DML runs: an idempotent no-op is skipped after a
        probe, and any real change raises _NeedsWrite (P2-a).
        """

        def dml(
            sql: str,
            args: tuple[Any, ...],
            probe: tuple[str, str] | None = None,
            exact: bool = False,
        ):
            if write:
                cursor = db.execute(sql, args)
                if exact:
                    cas(cursor)
            elif not (probe and db.execute(probe[0], (probe[1],)).fetchone()):
                raise _NeedsWrite

        tid = t["tid"]
        state = t["state"]
        e = db.execute("SELECT * FROM evidence WHERE tid=?", (tid,)).fetchone()
        terminal = state in protocol.CLOSED_HOLDS
        saved = (
            db.execute("SELECT oid FROM settlements WHERE tid=?", (tid,)).fetchone()[0]
            if terminal
            else None
        )
        kind = {"sur1": "receipt", "sce1": "commit"}.get(tag, "nonredemption")
        taken = (
            kind == "commit"
            and not e
            and pin["status"] not in STOP
            and bool(
                db.execute(
                    "SELECT 1 FROM evidence JOIN tickets USING(tid) WHERE aud=? AND execution=?",
                    (t["aud"], x["exec"]),
                ).fetchone()
            )
        )
        submission = protocol.Submission(
            kind,
            state,
            pin["status"],
            evidenced=bool(e),
            same_evidence=bool(e and oid == e["oid"]),
            decided_by=oid == saved,
            same_exec=kind != "receipt" or not e or x["exec"] == e["execution"],
            exec_taken=taken,
        )
        outcome, reason = protocol.judge(submission)
        if outcome == "replay":
            return self._status(db, t), None
        if outcome == "stopped":
            return "fork_quarantined", None
        if outcome == "held":
            return state, t["cid"]
        if outcome == "settle" and not measured(x, strict(t["payload"])):
            reason = "invalid_measurement"
        now = self.clock()
        d: Obj = dict(
            v=1, iss=ISS, kid=self.ack.kid, nonce=t["nonce"], ticket=tid, evidence=oid, ts=now
        )
        if reason:
            cid = sha((oid + ":" + reason).encode())
            dml(
                "INSERT OR IGNORE INTO conflicts VALUES(?,?,?,?,?)",
                (cid, tid, oid, reason, wire),
                ("SELECT 1 FROM conflicts WHERE cid=?", cid),
            )
            if protocol.quarantines(reason, pin["status"]):
                dml("UPDATE pins SET status='quarantined_conflict' WHERE aud=?", (t["aud"],))
            if terminal:
                return state + "_with_conflict", None
            if state == "conflict_held":
                return state, t["cid"]
            if protocol.moves_to_conflict(state, reason):
                dml(
                    "UPDATE tickets SET state='conflict_held',cid=?,reason=? WHERE tid=? AND state='open'",
                    (cid, reason, tid),
                    exact=True,
                )
            dml(
                "INSERT OR IGNORE INTO conflict_acks(cid,payload) VALUES(?,?)",
                (cid, canonical_bytes(d | dict(path="conflict_held"))),
                ("SELECT 1 FROM conflict_acks WHERE cid=?", cid),
            )
            return "conflict_held", cid
        if tag != "sur1":
            if e:
                return "duplicate", None
            dml("INSERT INTO evidence VALUES(?,?,?,?,?)", (tid, oid, tag, x.get("exec"), wire))
            if tag == "sce1":
                return "stored", None
            d.update(path="released")
            cpu = mem = 0
        else:
            d.update(path="settled", commit=e["oid"], exec=e["execution"])
            a = x["used"]
            cpu = a["elapsed_ms"] * a["vcpus"]
            mem = a["elapsed_ms"] * a["mem_mib"]
        dml(
            "UPDATE tickets SET state=?,cpu=?,mem=? WHERE tid=? AND state='open'",
            (d["path"], cpu, mem, tid),
            exact=True,
        )
        db.execute(
            "INSERT INTO settlements(tid,oid,wire,payload) VALUES(?,?,?,?)",
            (tid, oid, wire, canonical_bytes(d)),
        )
        return "decided", None

    def _object(self, aud: str, epoch: int, wire: str) -> Obj:
        tag = wire.partition(".")[0]
        try:
            require(tag in ("sce1", "sur1", "snr1"))
            x, sig = decode(wire, tag)
            oid = digest(tag, x)
        except (ValueError, TypeError, KeyError):
            return dict(id=sha(wire.encode()), status="invalid")
        tid = x["ticket"]
        # Read-only first: a matching replay is answered without a write lock.
        outcome: tuple[str, str | None] | None = None
        for write in (False, True):
            with self.tx(write) as db:
                pin = self._pin(db, aud)
                t = db.execute("SELECT * FROM tickets WHERE tid=?", (tid,)).fetchone()
                try:
                    self._verify(pin, t, tag, x, sig, epoch)
                except ValueError:
                    return dict(id=oid, status="invalid")
                try:
                    outcome = self._apply(db, pin, t, tag, x, oid, wire, write)
                except _NeedsWrite:
                    continue
            break
        require(outcome)
        status, cid = outcome or ("", None)
        result: Obj = dict(id=oid, status=status)
        if status not in ("stored", "duplicate", "fork_quarantined"):
            result["d"] = self._finish(tid, cid)
        return result

    def batch(
        self,
        aud: str,
        anchor: Obj | None,
        head: Obj,
        objects: list[str],
        answers: list[Obj] | None = None,
    ) -> Obj:
        require(
            type(objects) is list
            and len(objects) <= 16
            and all(type(w) is str and w.isascii() and len(w) <= 8192 for w in objects)
        )
        if answers is not None:
            require(type(answers) is list and len(answers) <= 16)
            for a in answers:
                fields(a, "q status retry_s")
                require(
                    type(a["q"]) is str
                    and a["status"] in ("busy", "offline", "not_expired")
                    and type(a["retry_s"]) is int
                    and 0 <= a["retry_s"] <= 86400
                )
        reply = self._advance(aud, anchor, head)
        if reply["continuity"] != "ok":
            return reply
        results = [self._object(aud, head["epoch"], w) for w in objects]
        reply["results"] = results
        with self.tx(bool(answers)) as db:
            pin = self._pin(db, aud)
            # Both stop states are irreversible, so this final read covers even
            # a terminal-only suffix with no per-object refusal (P2-b).
            if pin["status"] in STOP:
                reply["fork_quarantined"] = True
                return reply
            now = self.clock()
            for a in answers or []:
                db.execute(
                    "UPDATE tickets SET retry=? WHERE tid=? AND aud=? AND state='open' AND exp<=? AND NOT EXISTS(SELECT 1 FROM evidence WHERE tid=tickets.tid)",
                    (now + a["retry_s"], a["q"], aud, now),
                )
            reply["queries"] = [
                dict(q=r[0], ticket=r[1])
                for r in db.execute(
                    "SELECT tid,wire FROM tickets WHERE aud=? AND wire IS NOT NULL AND exp<=? AND retry<=? AND state='open' AND NOT EXISTS(SELECT 1 FROM evidence WHERE tid=tickets.tid) ORDER BY retry,exp LIMIT 16",
                    (aud, now, now),
                )
            ]
            # A later object can close the same K or quarantine the whole pin.
            # Never let an earlier provisional E authorize CREATE in that case.
            refresh: list[int] = []
            for i, r in enumerate(results):
                if r["status"] not in ("stored", "duplicate"):
                    continue
                t = db.execute(
                    "SELECT tickets.* FROM tickets JOIN evidence USING(tid) WHERE oid=?", (r["id"],)
                ).fetchone()
                if t["state"] != "open" or pin["status"] != "active":
                    refresh.append(i)
        for i in refresh:
            results[i] = self._object(aud, head["epoch"], objects[i])
        if refresh:
            reply["fork_quarantined"] = self.hw(aud)["pin_status"] in STOP
        return reply
