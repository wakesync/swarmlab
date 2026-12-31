"""Fleet accounting: commit the ceiling before admission, refund only on evidence.

Takeover locks the meter, ledger, budget, then boards in path order. Board
commits fence old handles before budget COMMIT admits the new runner.
Subsequent charges need only the meter and budget; ledger observers never
acquire the meter mutex while checking their epoch.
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
import time
from collections import Counter
from collections.abc import Generator
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import chain
from pathlib import Path
from typing import cast

from swarmlab.cluster.coordinator import claim_runner
from swarmlab.cluster.fleet_board import FleetBoardConfig
from swarmlab.contracts.board import BoardValidationError, RunnerReplacedError
from swarmlab.contracts.ledger_db import (
    DB_NAME,
    STARTUP_LOCK_TIMEOUT_S,
    LedgerUnavailableError,
    SnapshotLockTimeoutError,
    lock_timeout,
    transaction,
)
from swarmlab.core.cluster_coordinator import current_runner
from swarmlab.harness.live_agent import BudgetMeter

_READ_TIMEOUT_S = 2.0
RUNNER_REPLACED = "runner replaced"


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
            except (ValueError, RecursionError, OSError) as exc:
                raise FleetBudgetError(
                    f"cannot check prior fleet status in {path}; move the unreadable file "
                    "aside or use another --status-path"
                ) from exc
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


class TakeoverError(FleetBudgetError):
    """This start did not become the runner. Nothing was admitted."""


@dataclass
class _Balance:
    # Exact sums of the decimal USD inputs, including tiny amounts and refunds.
    cap: Fraction
    spent: Fraction = Fraction()
    held: Fraction = Fraction()
    calls: int = 0
    overrun: Fraction = Fraction()
    epoch: int = 0  # Of the runner that may reserve.
    board: str = "-"  # Its board database as hex, so a successor without it still fences it.
    reserved: Fraction = Fraction()  # Local snapshot only, never serialized.

    @property
    def remaining(self) -> float:
        return max(0.0, float(self.cap - self.spent - self.reserved))

    def reconcile(self, amount: Fraction, delta: Fraction) -> None:
        self.spent += delta
        self.held -= amount
        self.calls -= 1
        if delta > 0:
            self.overrun += delta

    def encode(self) -> str:
        return f"{self.cap} {self.spent} {self.held} {self.calls} {self.overrun} {self.epoch} {self.board}"

    @classmethod
    def decode(cls, text: str) -> _Balance:
        cap, spent, held, calls, overrun, *owner = text.split()
        epoch, board = owner or ("0", "-")  # A record from before runner epochs.
        if not re.fullmatch(r"[0-9]{1,18}", epoch) or not re.fullmatch(
            r"-|2f((?!00)[0-9a-f]{2})+", board
        ):
            raise ValueError("invalid runner fields")
        if int(epoch) == 0 and board != "-":
            raise ValueError("unclaimed budget names a board")
        amounts = Fraction(cap), Fraction(spent), Fraction(held), int(calls), Fraction(overrun)
        return cls(*amounts, int(epoch), board)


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
        self._run_id, self._root = run_id, root
        # Bound once. A link that changes later cannot split claim, record and store.
        self.board = (
            replace(board, db_path=Path(os.path.realpath(board.db_path))) if board else None
        )
        self._epoch: int | None = None
        self._takeover_failed = False
        self._new_cap = Fraction(str(cap))
        self._open: Counter[Fraction] = Counter()
        self._pending = Fraction()
        self._revision = 0
        # A failed COMMIT may have landed. Never merge an uncertain delta
        # with a later database read or replay it. Keep a local projection
        # from the last confirmed precharge for the terminal status instead.
        self._unconfirmed = Fraction()
        self._last: _Balance
        self._path = (
            root.absolute()
            / f"{DB_NAME}.fleet-budget-{hashlib.sha256(run_id.encode()).hexdigest()}.sqlite3"
        )
        self._key = f"fleet-budget-v1:{run_id}"
        try:
            with transaction(root, write=True, timeout=STARTUP_LOCK_TIMEOUT_S) as ledger:
                known_board = self.board and _known(self.board.db_path, run_id, board=self.board)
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
                with self._balance(create=row is None, write=row is None) as balance:
                    if row is None:
                        balance.cap = self._new_cap
                self._last = balance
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
    def _balance(
        self, *, create: bool = False, write: bool = False, timeout: float | None = None
    ) -> Generator[_Balance]:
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
                    timeout=STARTUP_LOCK_TIMEOUT_S if timeout is None else timeout,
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
                    if (
                        not row
                        or not isinstance(row[0], str)
                        or not isinstance(row[1], str)
                        or not row[1].isascii()
                        or not hmac.compare_digest(self._digest(row[0]), row[1])
                    ):
                        raise self._invalid("missing, damaged or foreign budget record")
                    previous = row[0]
                    try:
                        state = _Balance.decode(previous)
                    except (ValueError, ZeroDivisionError) as exc:
                        raise self._invalid("malformed budget record") from exc
                yield state
                if write and (body := state.encode()) != previous:
                    changed = db.execute(
                        "INSERT OR REPLACE INTO budget VALUES (1,?,?)", (body, self._digest(body))
                    )
                    if changed.rowcount != 1:
                        raise FleetBudgetError("fleet budget write did not land")
                db.execute("COMMIT")
        except SnapshotLockTimeoutError:
            raise
        except (sqlite3.Error, OSError) as exc:
            if isinstance(exc, sqlite3.Error) and _busy(exc):
                raise SnapshotLockTimeoutError(f"fleet budget busy: {self._path}") from exc
            raise self._invalid("lost or unreadable budget record") from exc

    def _snapshot(self, *, required: bool) -> _Balance:
        # Optimistic first read: never hold up a settlement for an ordinary
        # observation. Close SQLite before reacquiring the mutex (writers take
        # the mutex first). If local accounting moved, serialize exactly one
        # fresh read so continuous writers cannot starve the observer.
        deadline = time.monotonic() + (STARTUP_LOCK_TIMEOUT_S if required else _READ_TIMEOUT_S)

        def remaining() -> float:
            left = deadline - time.monotonic()
            if left <= 0:
                raise SnapshotLockTimeoutError(f"fleet budget busy: {self._path}")
            return left

        def acquire() -> None:
            # The deadline bounds waiting, not use of an already completed read.
            if self._mutex.acquire(blocking=False):
                return
            if not self._mutex.acquire(timeout=remaining()):
                raise SnapshotLockTimeoutError(f"fleet budget busy: {self._path}")

        acquire()
        try:
            if self._unconfirmed:
                return self._project(self._last)
            revision = self._revision
        finally:
            self._mutex.release()
        with self._balance(timeout=remaining()) as state:
            pass
        acquire()
        try:
            if revision == self._revision:
                return self._project(state)
            if self._unconfirmed:
                return self._project(self._last)
            with self._balance(timeout=remaining()) as fresh:
                return self._project(fresh)
        finally:
            self._mutex.release()

    def _project(self, state: _Balance) -> _Balance:
        return replace(
            state,
            spent=state.spent - self._pending,
            held=state.held - self._pending,
            calls=state.calls - self._open.total(),
            reserved=self._pending,
        )

    def status(self, *, required: bool = True) -> dict[str, float | int]:
        state = self._snapshot(required=required)
        return {
            "cap_usd": float(state.cap),
            "spent_usd": round(float(state.spent), 8),
            "remaining_usd": round(state.remaining, 8),
            "held_calls": state.calls,
            "overrun_usd": float(state.overrun),
        }

    def stop_reason(self, *, starting: bool, required: bool = True) -> str | None:
        state = self._snapshot(required=required)
        if state.overrun:
            return "cluster budget overrun"
        if self._epoch is not None and state.epoch != self._epoch:
            return RUNNER_REPLACED
        if state.spent >= state.cap and (not starting or state.cap or state.spent):
            return "cluster budget exhausted"
        return None

    @property
    def cap_usd(self) -> float:
        return float(self._snapshot(required=True).cap)

    @property
    def spent_usd(self) -> float:
        return float(self._snapshot(required=True).spent)

    @property
    def reserved_usd(self) -> float:
        with self._mutex:
            return float(self._pending)

    @property
    def held_usd(self) -> float:
        return float(self._snapshot(required=True).held)

    @property
    def held_calls(self) -> int:
        return self._snapshot(required=True).calls

    @property
    def overrun_usd(self) -> float:
        return float(self._snapshot(required=True).overrun)

    @property
    def remaining_usd(self) -> float:
        return self._snapshot(required=True).remaining

    @property
    def exhausted(self) -> bool:
        state = self._snapshot(required=True)
        return state.spent >= state.cap or state.overrun > 0

    def take_over(self) -> int:
        """Become the only runner of this run, at most once per meter."""
        with self._mutex:
            if self._epoch is None:
                with self._owned():
                    pass
            elif self.replaced():
                raise RunnerReplacedError(f"runner replaced: epoch {self._epoch} of {self._key}")
            assert self._epoch is not None
            return self._epoch

    @contextmanager
    def _owned(self) -> Generator[_Balance]:
        """Write transaction of the runner. The first one also takes over, in the same COMMIT."""
        if self._epoch is not None:
            with self._balance(write=True) as state:
                yield state
            return
        if self._takeover_failed:
            raise TakeoverError(f"{self._key}: an earlier takeover did not finish; start again")
        self._takeover_failed = True  # Cleared only by a confirmed COMMIT.
        try:
            # The ledger lock first, as in enrollment: an old runner that checked its epoch
            # inside a ledger transaction has committed before the takeover, or sees it.
            with (
                transaction(self._root, write=True, timeout=STARTUP_LOCK_TIMEOUT_S),
                self._balance(write=True) as state,
            ):
                epoch = self._claim(state)
                yield state
        except BoardValidationError as exc:
            raise TakeoverError(f"{exc}; restore it or use a new --run-id") from exc
        except FleetBudgetError as exc:
            raise TakeoverError(f"takeover not confirmed: {exc}") from exc
        self._takeover_failed, self._epoch = False, epoch

    def _claim(self, state: _Balance) -> int:
        # All board locks, then the checks, then the board commits, then the budget commit.
        owner = hashlib.sha256(f"runner-board:{self._identity}".encode()).hexdigest()
        previous = None if state.board == "-" else Path(os.fsdecode(bytes.fromhex(state.board)))
        own = self.board
        paths = {path for path in (previous, own and own.db_path) if path}
        # By identity, not by name: a second lock on the same file would wait for itself.
        files = [f.stat() for f in (self._root / DB_NAME, self._path, *paths) if f.exists()]
        if len({(f.st_dev, f.st_ino) for f in files}) < len(files):
            raise BoardValidationError("boards, ledger and budget must be different files")
        state.epoch = claim_runner(
            paths,
            self._run_id,
            state.epoch,
            owner,
            previous=previous,
            check=lambda: own and _known(own.db_path, self._run_id, board=own),
        )
        state.board = os.fsencode(own.db_path).hex() if own else "-"
        state.cap = self._new_cap
        return state.epoch

    def replaced(self, *, timeout: float = _READ_TIMEOUT_S) -> bool:
        """Confirmed loss only. A busy read raises and proves nothing. Takes no mutex."""
        with self._balance(timeout=timeout) as state:
            return self._epoch is not None and not current_runner(state.epoch, self._epoch)

    def reserve(self, amount_usd: float) -> bool:
        if not math.isfinite(amount_usd) or amount_usd < 0:
            raise ValueError("reservation must be finite and non-negative")
        amount = Fraction(str(amount_usd))
        with self._mutex:
            if self._unconfirmed:
                return False
            with self._owned() as state:
                current = self._epoch is None or current_runner(state.epoch, self._epoch)
                if not current or state.overrun or state.spent + amount > state.cap:
                    return False
                state.spent += amount
                state.held += amount
                state.calls += 1
            self._revision += 1
            self._last = state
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
            self._revision += 1
            self._open[amount] -= 1
            if not self._open[amount]:
                del self._open[amount]
            self._pending -= amount
            if actual is None:
                return
            delta = Fraction(str(actual)) - amount
            excess = max(Fraction(), delta)
            self._unconfirmed += excess
            if excess:
                self._last.reconcile(amount, delta)
            try:
                # Never replay a refund or excess after an uncertain COMMIT.
                with self._balance(write=True) as state:
                    state.reconcile(amount, delta)
            except (SnapshotLockTimeoutError, FleetBudgetError) as exc:
                if not excess and not isinstance(exc, SnapshotLockTimeoutError):
                    raise
                failure = str(exc)
            else:
                self._unconfirmed -= excess
                if not self._unconfirmed:
                    self._last = state
                elif not excess:
                    self._last.reconcile(amount, delta)
                return
        if excess:
            logging.getLogger(__name__).error(
                "%s; unconfirmed provider overrun of %s USD; stopping this fleet meter",
                failure,
                float(excess),
            )
        else:
            logging.getLogger(__name__).warning(
                "%s; reconciliation timed out, retaining full ceiling of %s USD", failure, reserved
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
