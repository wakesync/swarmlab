"""SQLite WAL state: leases, commitments, submissions, receipts and leaderboards.

A lease moves ``leased -> committed -> revealed -> queued -> running -> verified|rejected``, or
to ``expired`` from leased, committed or revealed. Every move is a compare-and-swap inside a
``BEGIN IMMEDIATE`` transaction, so servers sharing one database cannot double-credit.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import sqlite3
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from swarmlab.contracts import (
    Verdict,
    canonical_json,
    canonical_sha256,
    compute_marginal_delta,
    is_strict_improvement,
)
from swarmlab.mcp.models import BountySpec, Limits, McpError, SubmissionState
from swarmlab.mcp.receipts import McpReceipt, load_receipt

ClaimResult = Literal["started", "busy", "not_queued"]

SCHEMA_VERSION = 2
# Rows that pending() loads at once. A 256 KiB patch can grow sixfold in JSON, so a batch
# stays near 24 MiB.
PENDING_BATCH = 16
_MAX_ROWID = 2**63 - 1
_HOUR = 3600.0
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS bounties (bounty_id TEXT PRIMARY KEY, spec_sha256 TEXT NOT NULL,"
    " spec_json TEXT NOT NULL, current_best REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS leases (lease_id TEXT PRIMARY KEY,"
    " bounty_id TEXT NOT NULL REFERENCES bounties(bounty_id), contributor_id TEXT NOT NULL,"
    " state TEXT NOT NULL CHECK (state IN ('leased','committed','revealed','queued','running','pending','verified',"
    "'rejected','expired')), created_at REAL NOT NULL, expires_at REAL NOT NULL, worker_id TEXT, heartbeat_at REAL, pending_json TEXT)",
    "CREATE INDEX IF NOT EXISTS leases_by_state ON leases(state, expires_at)",
    "CREATE TABLE IF NOT EXISTS commitments (lease_id TEXT PRIMARY KEY REFERENCES leases(lease_id),"
    " commit_hash TEXT NOT NULL UNIQUE, committed_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS submissions (submission_id TEXT PRIMARY KEY,"
    " lease_id TEXT NOT NULL UNIQUE REFERENCES leases(lease_id), patch_sha256 TEXT NOT NULL,"
    " revealed_at REAL NOT NULL, attempt_json TEXT, witness_attempts INTEGER NOT NULL DEFAULT 0)",
    "CREATE TABLE IF NOT EXISTS receipts (receipt_id TEXT PRIMARY KEY,"
    " submission_id TEXT NOT NULL UNIQUE REFERENCES submissions(submission_id),"
    " receipt_json TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS open_arena (receipt_id TEXT PRIMARY KEY"
    " REFERENCES receipts(receipt_id), contributor_id TEXT NOT NULL, log_score REAL NOT NULL,"
    " security_accepted INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS attested_evals (record_id TEXT PRIMARY KEY,"
    " record_json TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS quota_events (contributor_id TEXT NOT NULL, kind TEXT NOT NULL,"
    " at REAL NOT NULL)",
    "CREATE INDEX IF NOT EXISTS quota_by_key ON quota_events(contributor_id, kind, at)",
    # What all replicates of a 'pending' result support. A new table, so that older servers can
    # still open the database. Rows that they parked have no entry.
    "CREATE TABLE IF NOT EXISTS pending_quorums (lease_id TEXT PRIMARY KEY"
    " REFERENCES leases(lease_id), evidence_level INTEGER NOT NULL,"
    " security_acceptance INTEGER NOT NULL)",
)
_WRITE_ACTIONS = frozenset(
    {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE, sqlite3.SQLITE_DROP_TABLE}
)
_SUBMISSION_SQL = (
    "SELECT s.submission_id, s.lease_id, s.patch_sha256, s.revealed_at, s.attempt_json,"
    " l.pending_json, l.worker_id, l.heartbeat_at, l.expires_at, s.witness_attempts,"
    " l.bounty_id, l.contributor_id, l.state, c.commit_hash, c.rowid AS position,"
    " r.receipt_json, q.evidence_level AS quorum_level, q.security_acceptance AS quorum_accepted"
    " FROM submissions s JOIN leases l USING (lease_id)"
    " JOIN commitments c USING (lease_id) LEFT JOIN receipts r USING (submission_id)"
    " LEFT JOIN pending_quorums q ON q.lease_id = s.lease_id WHERE "
)


def _authorize(
    action: int, arg1: str | None, arg2: str | None, database: str | None, trigger: str | None
) -> int:
    """Deny every server connection write access to the attested table."""
    del database, trigger
    if action in _WRITE_ACTIONS and arg1 == "attested_evals":
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_ALTER_TABLE and arg2 == "attested_evals":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


@dataclass(frozen=True)
class Lease:
    lease_id: str
    bounty_id: str
    contributor_id: str
    state: str
    expires_at: float


@dataclass(frozen=True)
class QuorumSummary:
    """The weakest evidence among the replicates, not only that of the median one."""

    evidence_level: int
    security_acceptance: bool


@dataclass(frozen=True)
class Submission:
    submission_id: str
    lease_id: str
    bounty_id: str
    contributor_id: str
    state: SubmissionState
    commit_hash: str
    patch_sha256: str
    revealed_at: float
    attempt_json: str | None
    witness_attempts: int
    receipt: McpReceipt | None
    worker_id: str | None
    heartbeat_at: float | None
    running_lease_expires_at: float | None = None
    # Only for a 'pending' result, and None if an older server parked it.
    quorum: QuorumSummary | None = None


@dataclass(frozen=True)
class ArenaRow:
    contributor_id: str
    log_improvement_score: float
    frontier_advances: int
    verified_passes: int
    security_accepted_advances: int


def _submission(row: sqlite3.Row) -> Submission:
    raw = row["receipt_json"]
    return Submission(
        submission_id=str(row["submission_id"]),
        lease_id=str(row["lease_id"]),
        bounty_id=str(row["bounty_id"]),
        contributor_id=str(row["contributor_id"]),
        state=cast(SubmissionState, row["state"]),
        commit_hash=str(row["commit_hash"]),
        patch_sha256=str(row["patch_sha256"]),
        revealed_at=float(row["revealed_at"]),
        attempt_json=None if row["attempt_json"] is None else str(row["attempt_json"]),
        witness_attempts=int(row["witness_attempts"]),
        worker_id=row["worker_id"],
        heartbeat_at=row["heartbeat_at"],
        running_lease_expires_at=(
            float(row["expires_at"]) if str(row["state"]) == "running" else None
        ),
        receipt=None if raw is None else load_receipt(str(raw)),
        quorum=(
            None
            if row["quorum_level"] is None
            else QuorumSummary(row["quorum_level"], row["quorum_accepted"] == 1)
        ),
    )


def _cas(conn: sqlite3.Connection, lease_id: str, old: str, new: str) -> bool:
    cur = conn.execute(
        "UPDATE leases SET state = ? WHERE lease_id = ? AND state = ?", (new, lease_id, old)
    )
    return cur.rowcount == 1


class McpStore:
    """One short-lived connection per operation, so it is safe to share across threads."""

    def __init__(
        self, path: Path, receipt_public_key_hex: str, *, running_lease_ttl_s: int = 120
    ) -> None:
        self.path = path
        self.receipt_public_key_hex = receipt_public_key_hex
        self._running_lease_ttl_s = running_lease_ttl_s
        with contextlib.closing(sqlite3.connect(path, timeout=5.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
        with self._tx(guarded=False) as conn:
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version not in (0, SCHEMA_VERSION):
                raise ValueError(f"unsupported MCP state schema version {version}")
            for statement in _SCHEMA:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.execute(
                "INSERT OR IGNORE INTO meta VALUES ('receipt_public_key', ?)",
                (receipt_public_key_hex,),
            )
            stored = conn.execute(
                "SELECT value FROM meta WHERE key = 'receipt_public_key'"
            ).fetchone()
            if str(stored[0]) != receipt_public_key_hex:
                raise ValueError("receipt key does not match the one bound to this database")

    @contextlib.contextmanager
    def _tx(self, *, guarded: bool = True) -> Generator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=5.0, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            if guarded:
                conn.set_authorizer(_authorize)
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    def add_bounty(self, spec: BountySpec) -> None:
        """Register a bounty. A stored bounty can never change underneath its scores."""
        digest = canonical_sha256(spec)
        with self._tx() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO bounties VALUES (?, ?, ?, ?)",
                (spec.bounty_id, digest, canonical_json(spec), spec.baseline),
            )
            row = conn.execute(
                "SELECT spec_sha256 FROM bounties WHERE bounty_id = ?", (spec.bounty_id,)
            ).fetchone()
            if str(row[0]) != digest:
                raise ValueError(f"bounty {spec.bounty_id!r} differs from the stored one")

    def current_best(self) -> dict[str, float]:
        with self._tx() as conn:
            rows = conn.execute("SELECT bounty_id, current_best FROM bounties").fetchall()
        return {str(row[0]): float(row[1]) for row in rows}

    @staticmethod
    def _charge_quota(
        conn: sqlite3.Connection, contributor_id: str, kind: str, limit: int, now: float
    ) -> None:
        conn.execute("DELETE FROM quota_events WHERE at <= ?", (now - _HOUR,))
        used = conn.execute(
            "SELECT COUNT(*) FROM quota_events WHERE contributor_id = ? AND kind = ?",
            (contributor_id, kind),
        ).fetchone()[0]
        if int(used) >= limit:
            raise McpError("rate_limited", f"hourly {kind} limit reached")
        conn.execute("INSERT INTO quota_events VALUES (?, ?, ?)", (contributor_id, kind, now))

    def charge_quota(self, contributor_id: str, kind: str, limit: int, now: float) -> None:
        """Count one call against an hourly limit, whether or not the call later succeeds."""
        with self._tx() as conn:
            self._charge_quota(conn, contributor_id, kind, limit, now)

    def claim(self, lease: Lease, now: float, limits: Limits) -> None:
        with self._tx() as conn:
            self._expire(conn, now)
            active = "SELECT COUNT(*) FROM leases WHERE state IN ('leased','committed','revealed','queued','running')"
            own = conn.execute(active + " AND contributor_id = ?", (lease.contributor_id,))
            if int(own.fetchone()[0]) >= limits.active_leases_per_contributor:
                raise McpError("lease_limit", "too many active leases for this contributor")
            if int(conn.execute(active).fetchone()[0]) >= limits.active_leases_total:
                raise McpError("server_busy", "too many active leases on this server")
            conn.execute(
                "INSERT INTO leases VALUES (?, ?, ?, 'leased', ?, ?,NULL,NULL,NULL)",
                (lease.lease_id, lease.bounty_id, lease.contributor_id, now, lease.expires_at),
            )

    @staticmethod
    def _expire(conn: sqlite3.Connection, now: float) -> None:
        conn.execute(
            "UPDATE leases SET state = 'expired' WHERE state IN ('leased','committed','revealed')"
            " AND expires_at <= ?",
            (now,),
        )

    @staticmethod
    def _owned_lease(
        conn: sqlite3.Connection, lease_id: str, contributor_id: str, now: float
    ) -> Lease:
        row = conn.execute("SELECT * FROM leases WHERE lease_id = ?", (lease_id,)).fetchone()
        # One message for both cases: do not confirm that someone else's lease exists.
        if row is None or str(row["contributor_id"]) != contributor_id:
            raise McpError("unknown_lease", "no such lease for this contributor")
        state = str(row["state"])
        expires_at = float(row["expires_at"])
        if state == "expired" or (state in ("leased", "committed") and expires_at <= now):
            raise McpError("lease_expired", "the lease has expired")
        return Lease(lease_id, str(row["bounty_id"]), contributor_id, state, expires_at)

    def require_lease(self, lease_id: str, contributor_id: str, now: float) -> Lease:
        with self._tx() as conn:
            return self._owned_lease(conn, lease_id, contributor_id, now)

    def commit(
        self, lease_id: str, contributor_id: str, commit_hash: str, now: float, reveal_seconds: int
    ) -> bool:
        """Record a commitment. Returns False when this exact call was already recorded."""
        with self._tx() as conn:
            lease = self._owned_lease(conn, lease_id, contributor_id, now)
            if lease.state == "committed":
                row = conn.execute(
                    "SELECT commit_hash FROM commitments WHERE lease_id = ?", (lease_id,)
                ).fetchone()
                if hmac.compare_digest(str(row[0]), commit_hash):
                    return False
            if lease.state != "leased":
                raise McpError("already_committed", "this lease already has a commitment")
            try:
                conn.execute(
                    "INSERT INTO commitments VALUES (?, ?, ?)", (lease_id, commit_hash, now)
                )
            except sqlite3.IntegrityError as exc:
                raise McpError("commitment_reused", "this commitment was already used") from exc
            _cas(conn, lease_id, "leased", "committed")
            conn.execute(
                "UPDATE leases SET expires_at=min(expires_at,?) WHERE lease_id=?",
                (now + reveal_seconds, lease_id),
            )
            return True

    def reveal(
        self,
        lease_id: str,
        contributor_id: str,
        commit_hash: str,
        patch_sha256: str,
        submission_id: str,
        now: float,
        *,
        hourly_limit: int | None = None,
    ) -> Submission:
        """Open the commitment. A retry of the same reveal returns the same submission."""
        with self._tx() as conn:
            lease = self._owned_lease(conn, lease_id, contributor_id, now)
            row = conn.execute(
                "SELECT commit_hash FROM commitments WHERE lease_id = ?", (lease_id,)
            ).fetchone()
            if row is None:
                raise McpError("not_committed", "commit the patch hash before submitting it")
            if not hmac.compare_digest(str(row[0]), commit_hash):
                raise McpError("commitment_mismatch", "patch and nonce do not match the commitment")
            if lease.state == "committed":
                if hourly_limit is not None:
                    self._charge_quota(conn, contributor_id, "submission", hourly_limit, now)
                conn.execute(
                    "INSERT INTO submissions (submission_id, lease_id, patch_sha256, revealed_at)"
                    " VALUES (?, ?, ?, ?)",
                    (submission_id, lease_id, patch_sha256, now),
                )
                _cas(conn, lease_id, "committed", "revealed")
            found = conn.execute(_SUBMISSION_SQL + "s.lease_id = ?", (lease_id,)).fetchone()
            return _submission(found)

    def expire(self, now: float) -> None:
        with self._tx() as conn:
            self._expire(conn, now)

    def enqueue(
        self, submission: Submission, attempt_json: str, limits: Limits, now: float
    ) -> bool:
        """Move a screened submission into the Witness queue. A lost race is a no-op."""
        with self._tx() as conn:
            self._expire(conn, now)
            if not _cas(conn, submission.lease_id, "revealed", "queued"):
                return False
            queued = conn.execute(
                "SELECT COUNT(*) FROM leases WHERE state IN ('queued','running')"
            ).fetchone()
            if int(queued[0]) > limits.max_queued:
                raise McpError("queue_full", "the Witness queue is full; send this call again")
            # Any accepted submission can end up in 'pending', so count it from here on.
            waiting = conn.execute(
                "SELECT COUNT(*) FROM leases WHERE bounty_id = ?"
                " AND state IN ('queued','running','pending')",
                (submission.bounty_id,),
            ).fetchone()
            if int(waiting[0]) > limits.max_waiting_per_bounty and self._has_earlier(
                conn, submission
            ):
                raise McpError(
                    "pending_full",
                    "too many submissions to this bounty wait for a receipt; send this call again",
                )
            conn.execute(
                "UPDATE submissions SET attempt_json = ? WHERE submission_id = ?",
                (attempt_json, submission.submission_id),
            )
            return True

    @staticmethod
    def _has_earlier(conn: sqlite3.Connection, submission: Submission) -> bool:
        """Whether an earlier commitment to the same bounty is still open.

        Without one, a submission never becomes 'pending', and the others may be waiting
        for it. Refusing it would hold them up until its lease expires.
        """
        row = conn.execute(
            "SELECT 1 FROM commitments c JOIN leases l USING (lease_id) WHERE l.bounty_id = ?"
            " AND c.rowid < (SELECT rowid FROM commitments WHERE lease_id = ?)"
            " AND l.state IN ('committed','revealed','queued','running','pending') LIMIT 1",
            (submission.bounty_id, submission.lease_id),
        ).fetchone()
        return row is not None

    def claim_submission(
        self,
        sub: Submission,
        worker: str,
        now: float,
        ttl: int,
        *,
        max_running: int | None = None,
    ) -> ClaimResult:
        """Atomically transition one queued submission to ``running`` under an optional cap."""
        with self._tx() as conn:
            row = conn.execute(
                "SELECT l.state, s.witness_attempts FROM leases l"
                " JOIN submissions s USING (lease_id) WHERE l.lease_id = ?",
                (sub.lease_id,),
            ).fetchone()
            if (
                row is None
                or str(row["state"]) != "queued"
                or int(row["witness_attempts"]) != sub.witness_attempts
            ):
                return "not_queued"
            if max_running is not None:
                running = int(
                    conn.execute("SELECT COUNT(*) FROM leases WHERE state = 'running'").fetchone()[
                        0
                    ]
                )
                if running >= max_running:
                    return "busy"
            updated = conn.execute(
                "UPDATE leases SET state='running', worker_id=?, heartbeat_at=?, expires_at=?"
                " WHERE lease_id=? AND state='queued'",
                (worker, now, now + ttl, sub.lease_id),
            ).rowcount
            return "started" if updated == 1 else "not_queued"

    def claim_next_submission(
        self,
        worker: str,
        now: float,
        bounties: Mapping[str, BountySpec],
        *,
        max_running: int | None = None,
    ) -> Submission | None:
        """Atomically claim the oldest queued submission for an offered bounty."""
        with self._tx() as conn:
            if max_running is not None:
                running = int(
                    conn.execute("SELECT COUNT(*) FROM leases WHERE state = 'running'").fetchone()[
                        0
                    ]
                )
                if running >= max_running:
                    return None
            rows = conn.execute(
                "SELECT s.lease_id, l.bounty_id FROM submissions s"
                " JOIN leases l USING (lease_id)"
                " WHERE l.state = 'queued' ORDER BY s.revealed_at, s.submission_id"
            ).fetchall()
            for row in rows:
                bounty_id = str(row["bounty_id"])
                if bounty_id not in bounties:
                    continue
                lease_id = str(row["lease_id"])
                ttl = bounties[bounty_id].verification_seconds
                updated = conn.execute(
                    "UPDATE leases SET state='running', worker_id=?, heartbeat_at=?, expires_at=?"
                    " WHERE lease_id=? AND state='queued'",
                    (worker, now, now + ttl, lease_id),
                ).rowcount
                if updated == 1:
                    found = conn.execute(_SUBMISSION_SQL + "s.lease_id = ?", (lease_id,)).fetchone()
                    return _submission(found)
            return None

    def running_count(self) -> int:
        with self._tx() as conn:
            return int(
                conn.execute("SELECT COUNT(*) FROM leases WHERE state = 'running'").fetchone()[0]
            )

    def running_workers(self) -> set[str]:
        with self._tx() as conn:
            rows = conn.execute("SELECT worker_id FROM leases WHERE state = 'running'").fetchall()
        return {str(row[0]) for row in rows}

    def start(
        self,
        sub: Submission,
        worker: str,
        now: float,
        ttl: int,
        *,
        max_running: int | None = None,
    ) -> bool:
        return self.claim_submission(sub, worker, now, ttl, max_running=max_running) == "started"

    def _heartbeat_ttl(
        self,
        conn: sqlite3.Connection,
        bounty_id: str,
        *,
        running_lease_ttl_s: int | None = None,
        bounties: Mapping[str, BountySpec] | None = None,
    ) -> int:
        ttl_limit = (
            self._running_lease_ttl_s if running_lease_ttl_s is None else running_lease_ttl_s
        )
        if bounties is not None:
            spec = bounties.get(bounty_id)
            return min(spec.verification_seconds, ttl_limit) if spec is not None else ttl_limit
        row = conn.execute(
            "SELECT spec_json FROM bounties WHERE bounty_id = ?",
            (bounty_id,),
        ).fetchone()
        if row is None:
            return ttl_limit
        spec_data = json.loads(str(row["spec_json"]))
        verification_seconds = spec_data.get("verification_seconds")
        if isinstance(verification_seconds, int) and not isinstance(verification_seconds, bool):
            return min(verification_seconds, ttl_limit)
        return ttl_limit

    def heartbeat(
        self,
        lease: str,
        worker: str,
        now: float,
        *,
        running_lease_ttl_s: int | None = None,
        bounties: Mapping[str, BountySpec] | None = None,
    ) -> bool:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT bounty_id FROM leases WHERE lease_id = ?",
                (lease,),
            ).fetchone()
            if row is None:
                return False
            heartbeat_ttl = self._heartbeat_ttl(
                conn,
                str(row["bounty_id"]),
                running_lease_ttl_s=running_lease_ttl_s,
                bounties=bounties,
            )
            cur = conn.execute(
                "UPDATE leases SET heartbeat_at=? WHERE lease_id=? AND state='running'"
                " AND worker_id=? AND expires_at>? AND heartbeat_at IS NOT NULL"
                " AND (? - heartbeat_at) < ?",
                (now, lease, worker, now, now, heartbeat_ttl),
            )
            return cur.rowcount == 1

    def heartbeat_submission(
        self,
        submission_id: str,
        worker_id: str,
        now: float,
        *,
        running_lease_ttl_s: int | None = None,
        bounties: Mapping[str, BountySpec] | None = None,
    ) -> bool:
        """Refresh liveness for an actively running submission owned by ``worker_id``."""
        with self._tx() as conn:
            row = conn.execute(
                "SELECT l.lease_id, l.bounty_id FROM submissions s"
                " JOIN leases l USING (lease_id) WHERE s.submission_id = ?",
                (submission_id,),
            ).fetchone()
            if row is None:
                return False
            heartbeat_ttl = self._heartbeat_ttl(
                conn,
                str(row["bounty_id"]),
                running_lease_ttl_s=running_lease_ttl_s,
                bounties=bounties,
            )
            cur = conn.execute(
                "UPDATE leases SET heartbeat_at=? WHERE lease_id=? AND state='running'"
                " AND worker_id=? AND expires_at>? AND heartbeat_at IS NOT NULL"
                " AND (? - heartbeat_at) < ?",
                (now, str(row["lease_id"]), worker_id, now, now, heartbeat_ttl),
            )
            return cur.rowcount == 1

    def requeue(self, sub: Submission) -> bool:
        """Give the submission back. Returns False if this worker no longer owns it."""
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE leases SET state='queued',worker_id=NULL,heartbeat_at=NULL WHERE lease_id=? AND state='running' AND worker_id=?",
                (sub.lease_id, sub.worker_id),
            )
            return cur.rowcount == 1

    def last_commitment(self) -> int:
        with self._tx() as conn:
            row = conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM commitments").fetchone()
            return int(row[0])

    def pending(self, after: int = 0, until: int = _MAX_ROWID) -> list[tuple[int, Submission, str]]:
        """The next batch in commit order, from positions above ``after`` up to ``until``."""
        with self._tx() as conn:
            # Choose the rows first, so that sorting does not read every waiting patch.
            rows = conn.execute(
                _SUBMISSION_SQL + "s.lease_id IN (SELECT c.lease_id FROM commitments c"
                " JOIN leases l USING (lease_id) WHERE l.state='pending' AND c.rowid > ?"
                " AND c.rowid <= ? ORDER BY c.rowid LIMIT ?) ORDER BY c.rowid",
                (after, until, PENDING_BATCH),
            ).fetchall()
            return [(int(r["position"]), _submission(r), str(r["pending_json"])) for r in rows]

    def note_witness_failure(self, sub: Submission) -> int:
        with self._tx() as conn:
            submission_id = sub.submission_id
            conn.execute(
                "UPDATE submissions SET witness_attempts = witness_attempts + 1"
                " WHERE submission_id = ? AND lease_id IN (SELECT lease_id FROM leases WHERE state='running' AND worker_id=?)",
                (submission_id, sub.worker_id),
            )
            row = conn.execute(
                "SELECT witness_attempts FROM submissions WHERE submission_id = ?",
                (submission_id,),
            ).fetchone()
            return int(row[0])

    def finalize(
        self,
        submission: Submission,
        old_state: str,
        spec: BountySpec,
        build: Callable[[float, bool], McpReceipt],
        evidence: str | None,
        now: float,
        *,
        running_lease_ttl_s: int | None = None,
        allow_deadline_timeout: bool = False,
        quorum: QuorumSummary | None = None,
    ) -> Submission:
        """Score against the frontier and store the receipt, in one transaction.

        ``build`` receives the current best metric and returns the signed receipt. If
        another process finished first, or the worker's running lease expired, its result
        is rejected and the current row is returned unchanged.
        """
        ttl_limit = (
            self._running_lease_ttl_s if running_lease_ttl_s is None else running_lease_ttl_s
        )
        with self._tx() as conn:
            self._expire(conn, now)
            row = conn.execute(
                "SELECT b.current_best, l.state, l.worker_id, l.heartbeat_at, l.expires_at"
                " FROM bounties b JOIN leases l USING (bounty_id)"
                " WHERE l.lease_id = ?",
                (submission.lease_id,),
            ).fetchone()
            heartbeat_ttl = min(spec.verification_seconds, ttl_limit)
            lease_valid = old_state != "running" or (
                row["worker_id"] == submission.worker_id
                and row["heartbeat_at"] is not None
                and now - float(row["heartbeat_at"]) < heartbeat_ttl
                and (
                    float(row["expires_at"]) > now or (allow_deadline_timeout and evidence is None)
                )
            )
            if str(row["state"]) == old_state and lease_valid:
                best = float(row["current_best"])
                # Earliest-commitment priority: commitments are serialized under BEGIN IMMEDIATE
                # (monotonic commitments.rowid). Opaque or same-patch earlier commitments can still
                # claim priority, so never sign a provisional award before they reveal, fail or
                # expire; park the later verified result in 'pending' and settle in commit order.
                blocked = (
                    evidence is not None
                    and conn.execute(
                        "SELECT 1 FROM commitments c JOIN leases l USING(lease_id) LEFT JOIN submissions s USING(lease_id) WHERE l.bounty_id=? AND c.rowid < (SELECT rowid FROM commitments WHERE lease_id=?) AND l.state IN ('committed','revealed','queued','running','pending') AND (l.state='pending' OR s.patch_sha256 IS NULL OR s.patch_sha256=?) LIMIT 1",
                        (spec.bounty_id, submission.lease_id, submission.patch_sha256),
                    ).fetchone()
                )
                if blocked:
                    conn.execute(
                        "UPDATE leases SET state='pending', pending_json=?, worker_id=NULL,"
                        " heartbeat_at=NULL WHERE lease_id=?",
                        (evidence, submission.lease_id),
                    )
                    if quorum is not None:
                        conn.execute(
                            "INSERT OR REPLACE INTO pending_quorums VALUES (?, ?, ?)",
                            (
                                submission.lease_id,
                                int(quorum.evidence_level),
                                int(quorum.security_acceptance),
                            ),
                        )
                    return _submission(
                        conn.execute(
                            _SUBMISSION_SQL + "s.lease_id=?", (submission.lease_id,)
                        ).fetchone()
                    )
                duplicate = conn.execute(
                    "SELECT 1 FROM submissions JOIN leases USING(lease_id) JOIN receipts USING(submission_id) JOIN open_arena USING(receipt_id) WHERE bounty_id=? AND patch_sha256=? LIMIT 1",
                    (spec.bounty_id, submission.patch_sha256),
                ).fetchone()
                receipt = build(best, duplicate is None)
                passed = receipt.verdict is Verdict.PASS
                if (
                    spec.executes_code
                    and not receipt.security_acceptance
                    and (passed or receipt.log_improvement_score > 0 or receipt.marginal_delta > 0)
                ):
                    raise McpError(
                        "sandbox_not_accepted",
                        "code-execution bounty requires security_acceptance=True",
                    )
                if duplicate is not None and (
                    receipt.log_improvement_score > 0 or receipt.marginal_delta > 0
                ):
                    raise McpError(
                        "duplicate_credit", "duplicate patch cannot earn frontier credit"
                    )
                metric = receipt.candidate_metric
                above_noise = not spec.timed or (
                    metric is not None
                    and compute_marginal_delta(spec.direction, best, metric)
                    > best * spec.noise_floor_ratio
                )
                if not above_noise and (
                    receipt.log_improvement_score > 0 or receipt.marginal_delta > 0
                ):
                    raise McpError(
                        "below_noise_floor",
                        "timed improvement below noise floor cannot earn frontier credit",
                    )
                conn.execute(
                    "INSERT INTO receipts VALUES (?, ?, ?)",
                    (receipt.receipt_id, submission.submission_id, receipt.model_dump_json()),
                )
                if passed:
                    assert metric is not None
                    conn.execute(
                        "INSERT INTO open_arena VALUES (?, ?, ?, ?)",
                        (
                            receipt.receipt_id,
                            receipt.contributor_id,
                            receipt.log_improvement_score,
                            int(receipt.security_acceptance),
                        ),
                    )
                    if (
                        duplicate is None
                        and receipt.log_improvement_score > 0
                        and (not spec.executes_code or receipt.security_acceptance)
                        and above_noise
                        and is_strict_improvement(spec.direction, best, metric)
                    ):
                        conn.execute(
                            "UPDATE bounties SET current_best = ? WHERE bounty_id = ?",
                            (metric, spec.bounty_id),
                        )
                _cas(conn, submission.lease_id, old_state, "verified" if passed else "rejected")
                conn.execute(
                    "UPDATE leases SET worker_id=NULL, heartbeat_at=NULL, pending_json=NULL"
                    " WHERE lease_id=?",
                    (submission.lease_id,),
                )
                conn.execute("DELETE FROM pending_quorums WHERE lease_id=?", (submission.lease_id,))
            found = conn.execute(
                _SUBMISSION_SQL + "s.submission_id = ?", (submission.submission_id,)
            ).fetchone()
            return _submission(found)

    def find(
        self, *, submission_id: str | None = None, receipt_id: str | None = None
    ) -> Submission | None:
        column, value = (
            ("s.submission_id", submission_id)
            if submission_id is not None
            else ("r.receipt_id", receipt_id)
        )
        with self._tx() as conn:
            row = conn.execute(_SUBMISSION_SQL + column + " = ?", (value,)).fetchone()
        return None if row is None else _submission(row)

    def reclaim(
        self,
        now: float,
        *,
        active_worker_ids: set[str],
        bounties: Mapping[str, BountySpec],
        running_lease_ttl_s: int | None = None,
    ) -> list[Submission]:
        """Fence orphaned or lease-expired workers and charge each crash exactly once."""
        ttl_limit = (
            self._running_lease_ttl_s if running_lease_ttl_s is None else running_lease_ttl_s
        )
        reclaimed: list[Submission] = []
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT lease_id,worker_id,expires_at,heartbeat_at,bounty_id FROM leases WHERE state='running'"
            ).fetchall()
            for lease, token, deadline, beat, bounty_id in rows:
                spec = bounties.get(bounty_id)
                heartbeat_ttl = (
                    min(spec.verification_seconds, ttl_limit) if spec is not None else ttl_limit
                )
                fresh = beat is not None and now - float(beat) < heartbeat_ttl
                if float(deadline) > now and fresh:
                    if token in active_worker_ids:
                        continue
                    pid, sep, _ = (token or "").partition(":")
                    if pid != str(os.getpid()):
                        if not sep or not pid.isdecimal() or os.name != "posix":
                            continue
                        try:
                            os.kill(int(pid), 0)
                        except ProcessLookupError:
                            pass
                        except PermissionError:
                            continue
                        else:
                            continue
                conn.execute(
                    "UPDATE leases SET state='queued',worker_id=NULL,heartbeat_at=NULL WHERE lease_id=?",
                    (lease,),
                )
                conn.execute(
                    "UPDATE submissions SET witness_attempts=witness_attempts+1 WHERE lease_id=?",
                    (lease,),
                )
                reclaimed.append(
                    _submission(conn.execute(_SUBMISSION_SQL + "s.lease_id=?", (lease,)).fetchone())
                )
        return reclaimed

    def settled(self, sub: Submission) -> bool:
        with self._tx() as conn:
            return (
                conn.execute(
                    "SELECT 1 FROM submissions JOIN leases USING(lease_id) JOIN commitments c USING(lease_id)"
                    " WHERE bounty_id=? AND patch_sha256=? AND (state='verified' OR"
                    " (state='pending' AND c.rowid < (SELECT rowid FROM commitments WHERE lease_id=?))) LIMIT 1",
                    (sub.bounty_id, sub.patch_sha256, sub.lease_id),
                ).fetchone()
                is not None
            )

    def queued(self) -> list[Submission]:
        with self._tx() as conn:
            rows = conn.execute(
                _SUBMISSION_SQL + "l.state = 'queued' ORDER BY s.revealed_at, s.submission_id"
            ).fetchall()
        return [_submission(row) for row in rows]

    def open_arena(self, limit: int) -> list[ArenaRow]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT contributor_id, SUM(log_score) AS score, SUM(log_score > 0) AS advances,"
                " COUNT(*) AS passes, SUM(log_score > 0 AND security_accepted) AS secure"
                " FROM open_arena GROUP BY contributor_id"
                " ORDER BY score DESC, contributor_id LIMIT ?",
                (limit,),
            ).fetchall()
        return [ArenaRow(str(r[0]), float(r[1]), int(r[2]), int(r[3]), int(r[4])) for r in rows]

    def attested_json(self) -> list[str]:
        with self._tx() as conn:
            rows = conn.execute("SELECT record_json FROM attested_evals").fetchall()
        return [str(row[0]) for row in rows]
