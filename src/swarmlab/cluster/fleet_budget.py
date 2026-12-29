"""Fleet accounting: commit the ceiling before admission, refund only on evidence.

The ledger write lock serializes enrollment only. Thereafter the lock order
is meter -> companion SQLite; neither calls out to the runner or a child.
A process never needs to decide whether a peer with open calls has died.
Only the originating meter can reconcile its own precharges.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import sqlite3
import threading
from collections import Counter
from collections.abc import Generator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from pathlib import Path
from typing import cast

from swarmlab.cluster.fleet_board import FleetBoardConfig
from swarmlab.contracts.board import BoardValidationError
from swarmlab.contracts.ledger_db import (
    DB_NAME,
    STARTUP_LOCK_TIMEOUT_S,
    LedgerUnavailableError,
    SnapshotLockTimeoutError,
    lock_timeout,
    transaction,
)
from swarmlab.harness.live_agent import BudgetMeter


class FleetBudgetError(ValueError):
    """Accounting is unavailable or inconsistent; never start another paid call."""


def _known(path: Path | None, run_id: str, *, board: FleetBoardConfig | None = None) -> bool:
    try:
        return _read_evidence(path, run_id, board=board)
    except sqlite3.Error as exc:
        if _busy(exc):
            raise SnapshotLockTimeoutError(f"fleet budget enrollment busy: {path}") from exc
        raise FleetBudgetError(f"cannot check prior fleet runs in {path}") from exc


def _read_evidence(
    path: Path | None, run_id: str, *, board: FleetBoardConfig | None = None
) -> bool:
    table = "board_meta" if board else "runs"
    if path is None or not path.exists():
        return False
    with closing(
        sqlite3.connect(
            path.absolute().as_uri() + "?mode=ro", uri=True, timeout=STARTUP_LOCK_TIMEOUT_S
        )
    ) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
            return False
        if board:
            row = db.execute(
                "SELECT pubkey_hex FROM board_meta WHERE run_id=?", (run_id,)
            ).fetchone()
            if row and not hmac.compare_digest(str(row[0]), board.keypair.public_key_hex):
                raise BoardValidationError("board keypair does not match persisted run pubkey")
            return row is not None
        return db.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone() is not None


def _legacy_files(run_id: str, status: Path | None, journals: Path | None) -> bool:
    if status is not None:
        snapshots = status.parent / f"{status.name}.runs"
        for path in chain((status,), snapshots.glob("*.json")):
            try:
                data = json.loads(path.read_bytes())
            except FileNotFoundError:
                continue  # Another runner can prune its snapshot concurrently.
            except ValueError as exc:
                raise FleetBudgetError(f"cannot check prior fleet status in {path}") from exc
            if isinstance(data, dict) and cast(dict[str, object], data).get("run_id") == run_id:
                return True
    if journals is not None and journals.exists():
        pattern = re.compile(rf"{re.escape(run_id)}-[0-9a-f]{{8}}-[0-9]+\.jsonl")
        return any(pattern.fullmatch(path.name) for path in journals.iterdir())
    return False


def _busy(exc: sqlite3.Error) -> bool:
    return lock_timeout(exc) is not None or str(exc).lower() in {
        "database is locked",
        "database table is locked",
        "database is busy",
    }


@dataclass
class _Balance:
    # Exact sums of the decimal USD inputs, including tiny amounts and refunds.
    cap: Fraction
    spent: Fraction = Fraction()
    held: Fraction = Fraction()
    calls: int = 0
    overrun: Fraction = Fraction()

    def encode(self) -> str:
        return f"{self.cap} {self.spent} {self.held} {self.calls} {self.overrun}"

    @classmethod
    def decode(cls, text: str) -> _Balance:
        cap, spent, held, calls, overrun = text.split()
        return cls(Fraction(cap), Fraction(spent), Fraction(held), int(calls), Fraction(overrun))


class FleetBudget(BudgetMeter):
    """Shared root meter. Unknown outcomes are already held in the durable total."""

    def __init__(
        self,
        root: Path,
        run_id: str,
        cap: float,
        *,
        board: FleetBoardConfig | None,
        telemetry: Path | None,
        status: Path | None = None,
        journals: Path | None = None,
    ) -> None:
        super().__init__(cap)
        self._mutex = threading.Lock()
        self._pid = os.getpid()
        self._open: Counter[Fraction] = Counter()
        self._pending = Fraction()
        self._path = (
            root.absolute()
            / f"{DB_NAME}.fleet-budget-{hashlib.sha256(run_id.encode()).hexdigest()}.sqlite3"
        )
        self._key = f"fleet-budget-v1:{run_id}"
        try:
            with transaction(root, write=True, timeout=STARTUP_LOCK_TIMEOUT_S) as ledger:
                known_board = board and _known(board.db_path, run_id, board=board)
                row = ledger.execute("SELECT value FROM meta WHERE key=?", (self._key,)).fetchone()
                if row is None:
                    if self._path.exists():
                        raise self._invalid("unfinished enrollment or lost budget identity")
                    if (
                        known_board
                        or _known(telemetry, run_id)
                        or _legacy_files(run_id, status, journals)
                    ):
                        raise self._invalid("older run without a budget record or lost record")
                    self._identity = secrets.token_hex(32)
                    ledger.execute("INSERT INTO meta VALUES (?,?)", (self._key, self._identity))
                    # A crash before the ledger commit leaves an orphan, never a reset.
                    self._path.touch(exist_ok=False)
                else:
                    self._identity = str(row[0])
                with self._balance(create=row is None, write=True) as balance:
                    balance.cap = Fraction(str(cap))
        except LedgerUnavailableError:
            raise
        except OSError as exc:
            if isinstance(exc, FileExistsError):
                raise self._invalid("unfinished enrollment or lost budget identity") from exc
            raise FleetBudgetError(f"cannot initialize fleet budget {self._path}: {exc}") from exc

    def _invalid(self, cause: str) -> FleetBudgetError:
        return FleetBudgetError(f"{self._key}: {cause}: {self._path}; use a new --run-id")

    def _digest(self, text: str) -> str:
        return hashlib.sha256(f"{self._key}:{self._identity}:{text}".encode()).hexdigest()

    @contextmanager
    def _balance(self, *, create: bool = False, write: bool = False) -> Generator[_Balance]:
        if os.getpid() != self._pid:
            raise FleetBudgetError("reopen fleet budget after fork")
        try:
            if self._path.is_symlink():
                raise self._invalid("fleet budget must not be a symlink")
            with closing(
                sqlite3.connect(
                    self._path.as_uri() + "?mode=rw",
                    uri=True,
                    isolation_level=None,
                    timeout=STARTUP_LOCK_TIMEOUT_S,
                )
            ) as db:
                db.execute("PRAGMA synchronous=EXTRA")
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                if db.execute("PRAGMA journal_mode").fetchone() != ("delete",):
                    raise self._invalid("unexpected fleet budget journal mode")
                if create:
                    db.execute(
                        "CREATE TABLE budget (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL, digest TEXT NOT NULL) STRICT"
                    )
                    previous = None
                    state = _Balance(Fraction())
                else:
                    row = db.execute("SELECT body,digest FROM budget WHERE id=1").fetchone()
                    if not row or not isinstance(row[0], str) or self._digest(row[0]) != row[1]:
                        raise self._invalid("missing, damaged or foreign budget record")
                    previous = row[0]
                    state = _Balance.decode(previous)
                yield state
                if write and (body := state.encode()) != previous:
                    changed = db.execute(
                        "INSERT OR REPLACE INTO budget VALUES (1,?,?)", (body, self._digest(body))
                    )
                    if changed.rowcount != 1:
                        raise FleetBudgetError("fleet budget write did not land")
                db.execute("COMMIT")
        except (sqlite3.Error, OSError) as exc:
            if isinstance(exc, sqlite3.Error) and _busy(exc):
                raise SnapshotLockTimeoutError(f"fleet budget busy: {self._path}") from exc
            raise self._invalid("lost or unreadable budget record") from exc

    def _snapshot(self) -> _Balance:
        with self._mutex, self._balance() as state:
            state.spent -= self._pending
            state.held -= self._pending
            state.calls -= self._open.total()
            return state

    def status(self) -> dict[str, float | int]:
        with self._mutex, self._balance() as state:
            return {
                "cap_usd": float(state.cap),
                "spent_usd": round(float(state.spent - self._pending), 8),
                "remaining_usd": round(max(0.0, float(state.cap - state.spent)), 8),
                "held_calls": state.calls - self._open.total(),
                "overrun_usd": float(state.overrun),
            }

    def stop_reason(self, *, starting: bool) -> str | None:
        state = self._snapshot()
        if state.overrun:
            return "cluster budget overrun"
        if state.spent >= state.cap and (not starting or state.cap or state.spent):
            return "cluster budget exhausted"
        return None

    @property
    def cap_usd(self) -> float:
        return float(self._snapshot().cap)

    @property
    def spent_usd(self) -> float:
        return float(self._snapshot().spent)

    @property
    def reserved_usd(self) -> float:
        with self._mutex:
            return float(self._pending)

    @property
    def held_usd(self) -> float:
        return float(self._snapshot().held)

    @property
    def held_calls(self) -> int:
        return self._snapshot().calls

    @property
    def overrun_usd(self) -> float:
        return float(self._snapshot().overrun)

    @property
    def remaining_usd(self) -> float:
        with self._balance() as state:
            return max(0.0, float(state.cap - state.spent))

    @property
    def exhausted(self) -> bool:
        state = self._snapshot()
        return state.spent >= state.cap or state.overrun > 0

    def reserve(self, amount_usd: float) -> bool:
        if not math.isfinite(amount_usd) or amount_usd < 0:
            raise ValueError("reservation must be finite and non-negative")
        amount = Fraction(str(amount_usd))
        with self._mutex:
            with self._balance(write=True) as state:
                if state.overrun or state.spent + amount > state.cap:
                    return False
                state.spent += amount
                state.held += amount
                state.calls += 1
            self._open[amount] += 1
            self._pending += amount
        return True

    def _book(self, reserved: float, actual: float | None) -> None:
        amount = Fraction(str(reserved))
        with self._mutex:
            if not self._open[amount]:
                raise FleetBudgetError("no matching fleet budget reservation")
            # Consume ownership before attempting a refund. Even an uncertain
            # COMMIT cannot be retried against this precharge.
            self._open[amount] -= 1
            if not self._open[amount]:
                del self._open[amount]
            self._pending -= amount
            if actual is None:
                return
            delta = Fraction(str(actual)) - amount
            try:
                # SQLite's busy handler retries lock acquisition within the
                # timeout. Never replay a refund after an uncertain COMMIT.
                with self._balance(write=True) as state:
                    state.spent += delta
                    state.held -= amount
                    state.calls -= 1
                    if delta > 0:
                        state.overrun += delta
            except SnapshotLockTimeoutError as exc:
                if delta > 0:
                    raise  # An overrun cannot be covered by the ceiling.
                busy = str(exc)
            else:
                return
        logging.getLogger(__name__).warning(
            "%s; reconciliation timed out, retaining full ceiling of %s USD", busy, reserved
        )

    def settle(self, reserved_usd: float, actual_usd: float) -> None:
        if not math.isfinite(actual_usd) or actual_usd < 0:
            self.hold(reserved_usd)
        else:
            self._book(reserved_usd, actual_usd)

    def release(self, reserved_usd: float) -> None:
        self._book(reserved_usd, 0.0)

    def hold(self, reserved_usd: float) -> None:
        self._book(reserved_usd, None)
