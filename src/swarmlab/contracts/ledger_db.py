"""Short SQLite transactions shared by local ledger processes.

Local disk only. The database uses the rollback journal, not WAL: supported
interpreters still link SQLite releases with the upstream WAL-reset corruption
bug, which needs exactly this workload (several connections writing at once).
With ``synchronous=EXTRA`` a transaction is durable once ``COMMIT`` returns: the
database is synced, the journal is unlinked and its directory is synced.
"""

from __future__ import annotations

import json
import random
import secrets
import sqlite3
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Final

DB_NAME = "ledger.sqlite3"
# Import, export and stop replay all hold their selected records in memory.
MAX_RECORD_BYTES: Final[int] = 64 * 1024 * 1024
MAX_LEDGER_BYTES: Final[int] = 4 * 1024 * 1024 * 1024
SCHEMA_VERSION = "1"
# Version 1 plus the ``stops`` table. Older code would hand a stopped patch another
# draw, and it refuses this version. A ledger moves here with its first stop.
STOP_SCHEMA_VERSION = "2"
_INVALID_STOP = "invalid quorum stop record"
_AUDIT_KEY = "secret:audit"
SNAPSHOT_LOCK_TIMEOUT_REASON = "snapshot_lock_timeout"
LEDGER_UNAVAILABLE_REASON = "ledger_unavailable"
DEFAULT_LOCK_TIMEOUT_S = 15.0
STARTUP_LOCK_TIMEOUT_S = 60.0
PUBLICATION_LOCK_TIMEOUT_S = 300.0

SCHEMA = (
    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "CREATE TABLE records (kind TEXT NOT NULL, id TEXT NOT NULL, body BLOB NOT NULL, "
    "PRIMARY KEY (kind, id))",
    # Repeated receipt ids are separate observations, so order and count matter.
    "CREATE TABLE batches (seq INTEGER PRIMARY KEY, publication_id TEXT NOT NULL UNIQUE, "
    "problem_id TEXT NOT NULL, attempt_id TEXT NOT NULL, receipt_ids TEXT NOT NULL, "
    "decision TEXT NOT NULL)",
    "CREATE INDEX batches_by_problem ON batches (problem_id, seq)",
    "CREATE INDEX batches_by_attempt ON batches (attempt_id, seq)",
    "CREATE TABLE niches (name TEXT PRIMARY KEY, body BLOB NOT NULL)",
)


class LedgerUnavailableError(OSError):
    """The ledger could not be read or committed. Never a candidate verdict."""

    reason = LEDGER_UNAVAILABLE_REASON
    # True when COMMIT itself failed, so only a lookup can tell if it landed.
    uncertain = False


class SnapshotLockTimeoutError(LedgerUnavailableError, TimeoutError):
    """Bounded wait for another ledger process expired."""

    reason = SNAPSHOT_LOCK_TIMEOUT_REASON


class LedgerDatabaseError(ValueError):
    """The database is corrupt, unsafe or from an unsupported schema."""


class LedgerNotMigratedError(LedgerDatabaseError):
    """No committed schema yet: the one-file-per-record layout is still the authority."""


def _busy(exc: sqlite3.Error) -> bool:
    code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
    return code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def _translate(exc: sqlite3.Error) -> Exception:
    if _busy(exc):
        return SnapshotLockTimeoutError(f"ledger database busy: {exc}")
    if isinstance(exc, sqlite3.OperationalError):
        return LedgerUnavailableError(f"ledger database unavailable: {exc}")
    return LedgerDatabaseError(f"invalid ledger database: {exc}")


def has_schema(db: sqlite3.Connection) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone() is not None


def _meta(db: sqlite3.Connection, key: str) -> str | None:
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return None if row is None else str(row[0])


def connect(path: Path, *, create: bool = False) -> sqlite3.Connection:
    """Open one connection. Callers own waiting, so SQLite never sleeps for us."""
    if path.is_symlink():
        raise LedgerDatabaseError(f"ledger database must not be a symlink: {path}")
    mode = "rwc" if create else "rw"
    try:
        return sqlite3.connect(
            f"{path.absolute().as_uri()}?mode={mode}", uri=True, isolation_level=None, timeout=0
        )
    except sqlite3.Error as exc:
        raise _translate(exc) from exc


@contextmanager
def transaction(
    root: Path,
    *,
    write: bool = False,
    timeout: float = DEFAULT_LOCK_TIMEOUT_S,
    check: Callable[[], None] | None = None,
    create: bool = False,
    before_commit: Callable[[], None] | None = None,
) -> Generator[sqlite3.Connection]:
    """Run one transaction. ``check`` may raise to cancel at any point before COMMIT.

    ``before_commit`` runs before every COMMIT try, including busy retries, and may
    raise to roll the transaction back.
    ``create`` permits a database without a schema, so an import can fill it.
    """
    deadline = time.monotonic() + timeout

    def wait(step: Callable[[], None]) -> None:
        delay = 0.002
        while True:
            if check is not None:
                check()
            try:
                step()
                return
            except sqlite3.Error as exc:
                remaining = deadline - time.monotonic()
                if not _busy(exc):
                    raise
                if remaining <= 0:
                    raise SnapshotLockTimeoutError(
                        f"timed out after {timeout}s waiting for {root / DB_NAME}"
                    ) from exc
            time.sleep(min(remaining, delay * random.uniform(0.5, 1.5)))
            delay = min(0.05, delay * 1.5)

    db = connect(root / DB_NAME, create=create)

    def check_journal() -> None:
        if db.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
            raise LedgerDatabaseError(f"unexpected journal mode in {root / DB_NAME}")

    def begin() -> None:
        if not db.in_transaction:
            # This pragma reads the schema, so it can be busy like any other read.
            db.execute("PRAGMA synchronous=EXTRA")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        # A deferred BEGIN takes no lock. This read does, and pins the snapshot.
        if not has_schema(db):
            if create:
                check_journal()  # An existing empty WAL database must not get a schema.
                return
            raise LedgerNotMigratedError(f"no ledger schema in {root / DB_NAME}")
        if _meta(db, "schema") not in (SCHEMA_VERSION, STOP_SCHEMA_VERSION):
            raise LedgerDatabaseError(f"unsupported ledger schema in {root / DB_NAME}")
        check_journal()

    def commit() -> None:
        if before_commit is not None:
            before_commit()
        try:
            db.execute("COMMIT")
        except sqlite3.Error as exc:
            if _busy(exc):
                raise  # Still open. Readers drain, then the same COMMIT is retried.
            failure = _translate(exc)
            if isinstance(failure, LedgerUnavailableError):
                failure.uncertain = True
            raise failure from exc

    try:
        wait(begin)
        yield db
        if write:
            wait(commit)
    except sqlite3.Error as exc:
        raise _translate(exc) from exc
    finally:
        # Closing an open transaction rolls it back.
        db.close()


def append_batch(
    db: sqlite3.Connection,
    publication_id: str,
    problem_id: str,
    attempt_id: str,
    receipt_ids: Sequence[str],
    decision: str = "{}",
) -> int:
    """Append one ordered batch and return its position.

    ``decision`` is an audit label, never an input.
    """
    cursor = db.execute(
        "INSERT INTO batches (publication_id, problem_id, attempt_id, receipt_ids, decision) "
        "VALUES (?, ?, ?, ?, ?)",
        (publication_id, problem_id, attempt_id, json.dumps(list(receipt_ids)), decision),
    )
    assert cursor.lastrowid is not None
    return cursor.lastrowid


def _check_stops(db: sqlite3.Connection, after: int, extra: int = 0) -> None:
    # Count malformed rows as over budget. CASE is lazy: length() only sees
    # blobs, for which SQLite needs just the size, not the payload. total()
    # cannot overflow like sum() and is exact up to our 4 GiB budget.
    total = db.execute(
        "SELECT total(CASE WHEN typeof(seq) != 'integer' OR typeof(body) != 'blob' THEN :bad "
        "WHEN length(body) <= :limit THEN length(body) ELSE :bad END) FROM stops "
        "WHERE :after <= 0 OR typeof(seq) != 'integer' OR seq > :after",
        {"bad": MAX_LEDGER_BYTES + 1, "limit": MAX_RECORD_BYTES, "after": after},
    ).fetchone()[0]
    if total + extra > MAX_LEDGER_BYTES:
        raise LedgerDatabaseError(_INVALID_STOP)


def save_stop(db: sqlite3.Connection, seq: int, body: bytes) -> None:
    """Mark batch ``seq`` as deliberately stopped, in the transaction that appends it."""
    if len(body) > MAX_RECORD_BYTES:
        raise LedgerDatabaseError(_INVALID_STOP)
    if _meta(db, "schema") == SCHEMA_VERSION:
        db.execute("CREATE TABLE stops (seq INTEGER PRIMARY KEY, body BLOB NOT NULL)")
        db.execute("UPDATE meta SET value=? WHERE key='schema'", (STOP_SCHEMA_VERSION,))
    else:
        # Do not publish a stop that would make the next full replay unreadable.
        _check_stops(db, 0, len(body))
    db.execute("INSERT INTO stops VALUES (?, ?)", (seq, body))


def load_stops(db: sqlite3.Connection, after: int = 0) -> dict[int, bytes]:
    """Stop records by batch position, at most 64 MiB each and 4 GiB in total.

    A full scan (``after <= 0``) omits the lower bound so stops moved to
    nonpositive sequence numbers are never silently skipped.
    """
    # Pin the same snapshot for validation and fetch even in autocommit mode.
    outer = db.in_transaction
    db.execute("SAVEPOINT read_stops")
    try:
        stops: dict[int, bytes] = {}
        if _meta(db, "schema") != SCHEMA_VERSION:
            _check_stops(db, max(0, after))
            if after > 0:
                stops = dict(db.execute("SELECT seq, body FROM stops WHERE seq > ?", (after,)))
            else:
                stops = dict(db.execute("SELECT seq, body FROM stops"))
        db.execute("RELEASE read_stops")
        return stops
    except BaseException:
        # SQLite may have rolled everything back already, for example on an I/O error.
        # On a damaged file RELEASE can fail and keep our own transaction open.
        with suppress(sqlite3.Error):
            db.execute("RELEASE read_stops" if outer else "ROLLBACK")
        raise


def audit_key(root: Path, *, check: Callable[[], None] | None = None) -> bytes:
    """Random key shared by every coordinator on this ledger. Never log or export it."""
    with transaction(root, check=check, timeout=PUBLICATION_LOCK_TIMEOUT_S) as db:
        found = _meta(db, _AUDIT_KEY)
    if found is None:
        with transaction(root, write=True, check=check, timeout=PUBLICATION_LOCK_TIMEOUT_S) as db:
            # A racing coordinator may have stored one first.
            db.execute(
                "INSERT OR IGNORE INTO meta VALUES (?, ?)", (_AUDIT_KEY, secrets.token_hex(32))
            )
            found = _meta(db, _AUDIT_KEY)
    assert found is not None
    return bytes.fromhex(found)


def load_niche(db: sqlite3.Connection, name: str) -> bytes | None:
    row = db.execute("SELECT body FROM niches WHERE name=?", (name,)).fetchone()
    return None if row is None else bytes(row[0])


def save_niche(db: sqlite3.Connection, name: str, body: bytes) -> None:
    db.execute("INSERT OR REPLACE INTO niches VALUES (?, ?)", (name, body))


def lock_timeout(exc: BaseException) -> str | None:
    """Infrastructure reason for a ledger failure or any SQLite busy error, else None."""
    if isinstance(exc, LedgerUnavailableError):
        return exc.reason
    if isinstance(exc, sqlite3.Error) and _busy(exc):
        return SNAPSHOT_LOCK_TIMEOUT_REASON
    return None
