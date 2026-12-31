"""Cleanup for explicit SQLite transactions, including failures at BEGIN and COMMIT."""

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager, nullcontext, suppress


class TransactionGuard:
    """One per connection. The caller holds any store lock through cleanup."""

    broken = False

    @contextmanager
    def transaction(self, db: sqlite3.Connection, *, write: bool = True) -> Generator[None]:
        if self.broken:
            raise RuntimeError("store is unusable after failed rollback")
        if db.in_transaction:  # Never undo an outer transaction on a nested BEGIN.
            raise sqlite3.OperationalError("cannot start a transaction within a transaction")
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield
            db.execute("COMMIT")
        except BaseException as cause:
            self.broken = True
            try:
                if db.in_transaction:  # SQLite may already have rolled back.
                    db.execute("ROLLBACK")
                self.broken = False
            except Exception as undo:
                cause.add_note(f"ROLLBACK failed: {undo!r}")
            finally:
                if self.broken:
                    self.close(db)
            raise

    def close(self, db: sqlite3.Connection) -> None:
        # Keep the cause, but let a new KeyboardInterrupt or SystemExit propagate.
        with suppress(Exception) if self.broken else nullcontext():
            db.close()
