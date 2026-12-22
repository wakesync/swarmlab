"""One-time import of the file ledger into SQLite, and export back to files.

The import only reads the old files. It fills the database in one transaction,
so a crash leaves no schema and the files stay the authority. Racing starters
serialize on the write lock and the losers find a finished import.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

from swarmlab.contracts.frontier import receipt_replay_key
from swarmlab.contracts.hashing import sha256_text
from swarmlab.contracts.ledger import DB_KINDS, LedgerIntegrityError, LedgerStore
from swarmlab.contracts.ledger_db import (
    DB_NAME,
    SCHEMA,
    SCHEMA_VERSION,
    STARTUP_LOCK_TIMEOUT_S,
    LedgerNotMigratedError,
    append_batch,
    has_schema,
    transaction,
)
from swarmlab.contracts.models import VerificationReceipt

RELAY_DIR = "relay"
ARTIFACT_DIRS = ("trajectories", "transcripts")
_BATCHES = TypeAdapter(list[list[str]])


def _relay_files(root: Path) -> dict[str, str]:
    base = root / RELAY_DIR
    if not base.is_dir():
        return {}
    return {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted(base.glob("*.json"))
        if not path.name.startswith(".")
    }


def _ordered_batches(
    name: str, text: str | None, receipts: Mapping[str, VerificationReceipt], attempts: set[str]
) -> list[list[str]]:
    """Published order first, then unpublished receipts by replay key, as before."""
    try:
        batches = [] if text is None else _BATCHES.validate_json(text, strict=True)
    except ValueError as exc:
        raise ValueError(f"Invalid relay batches: {name}.json") from exc
    if any(not batch or any(rid not in receipts for rid in batch) for batch in batches):
        raise ValueError(f"Invalid relay batches: {name}.json")
    known = {rid for batch in batches for rid in batch}
    batches.extend(
        [r.receipt_id]
        for r in sorted(receipts.values(), key=receipt_replay_key)
        if r.receipt_id not in known and r.attempt_id in attempts
    )
    return batches


def _imported(db: sqlite3.Connection) -> tuple[set[tuple[str, str]], dict[str, str]]:
    records = db.execute("SELECT kind, id FROM records").fetchall()
    relay = db.execute("SELECT key, value FROM meta WHERE key LIKE 'relay:%'").fetchall()
    return {(row[0], row[1]) for row in records}, dict(relay)


def _check_old_layout(root: Path, imported: tuple[set[tuple[str, str]], dict[str, str]]) -> None:
    """Refuse a ledger that an older runner wrote to after the import."""
    stored, seen = imported
    for kind in DB_KINDS:
        names = {p.stem for p in (root / kind).glob("*.json") if not p.name.startswith(".")}
        if extra := sorted(name for name in names if (kind, name) not in stored):
            raise LedgerIntegrityError(
                f"{len(extra)} {kind} files (first {extra[0]!r}) were written after the import; "
                "stop all older runners and see docs/LEDGER_TRANSACTIONS.md"
            )
    for name, text in _relay_files(root).items():
        if seen.get(f"relay:{name}") != sha256_text(text):
            raise LedgerIntegrityError(
                f"relay/{name}.json changed after the import; "
                "stop all older runners and see docs/LEDGER_TRANSACTIONS.md"
            )


def ensure_ledger(
    root: Path,
    *,
    timeout: float = STARTUP_LOCK_TIMEOUT_S,
    check: Callable[[], None] | None = None,
    audit: bool = False,
) -> None:
    """Import the file ledger once. ``audit`` also checks for older writers."""
    if (root / DB_NAME).exists():
        try:
            with transaction(root, timeout=timeout, check=check) as db:
                imported = _imported(db) if audit else None
            if imported is not None:
                _check_old_layout(root, imported)
            return
        except LedgerNotMigratedError:
            pass
    # Read and validate everything before taking the write lock.
    store = LedgerStore(root)
    problems, attempts, receipts = (
        store.list_problems(),
        store.list_attempts(),
        store.list_receipts(),
    )
    relay = _relay_files(root)
    batches = {
        pid: _ordered_batches(
            pid,
            relay.get(pid),
            {r.receipt_id: r for r in receipts if r.problem_id == pid},
            {a.attempt_id for a in attempts if a.problem_id == pid},
        )
        for pid in sorted({r.problem_id for r in receipts} | set(relay))
    }
    owner = {r.receipt_id: r.attempt_id for r in receipts}
    root.mkdir(parents=True, exist_ok=True)
    with transaction(root, write=True, timeout=timeout, check=check, create=True) as db:
        if has_schema(db):
            return
        for statement in SCHEMA:
            db.execute(statement)
        db.execute("INSERT INTO meta VALUES ('schema', ?)", (SCHEMA_VERSION,))
        for name, text in relay.items():
            db.execute("INSERT INTO meta VALUES (?, ?)", (f"relay:{name}", sha256_text(text)))
        # The original bytes are kept, including optional fields that were absent.
        for path in (
            *(store.problem_path(p.problem_id) for p in problems),
            *(store.attempt_path(a.attempt_id) for a in attempts),
            *(store.receipt_path(r.receipt_id) for r in receipts),
        ):
            db.execute(
                "INSERT INTO records VALUES (?, ?, ?)",
                (path.parent.name, path.stem, path.read_bytes()),
            )
        for pid, rows in batches.items():
            for index, batch in enumerate(rows):
                append_batch(
                    db, f"import:{pid}:{index}", pid, owner[batch[0]], batch, '{"imported":true}'
                )
        # A file written while we were reading rolls the import back instead of being lost.
        _check_old_layout(root, _imported(db))


def export_ledger(root: Path, out: Path) -> None:
    """Write the one-file-per-record layout to ``out``, which must be new or empty."""
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"export directory is not empty: {out}")
    with transaction(root) as db:
        records = db.execute("SELECT kind, id, body FROM records").fetchall()
        batches = db.execute("SELECT problem_id, receipt_ids FROM batches ORDER BY seq").fetchall()
        niches = db.execute("SELECT name, body FROM niches").fetchall()
    out.mkdir(parents=True, exist_ok=True)
    store = LedgerStore(out)
    paths = {
        "problems": store.problem_path,
        "attempts": store.attempt_path,
        "receipts": store.receipt_path,
    }
    for kind, record_id, body in records:
        path = paths[kind](record_id)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(body)
    relay: dict[str, list[list[str]]] = {}
    for problem_id, receipt_ids in batches:
        relay.setdefault(problem_id, []).append(json.loads(receipt_ids))
    for problem_id, rows in relay.items():
        path = out / RELAY_DIR / f"{problem_id}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(rows), encoding="utf-8")
    for name, body in niches:
        # Custom archive paths outside the ledger are exported by file name.
        (out / Path(name).name).write_bytes(body)
    for kind in ARTIFACT_DIRS:
        if (root / kind).is_dir():
            # Artifacts are immutable, so a view can share them.
            shutil.copytree(root / kind, out / kind, copy_function=_link_or_copy)


def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst, follow_symlinks=False)
    except OSError:
        shutil.copy2(src, dst, follow_symlinks=False)


@contextmanager
def file_view(root: Path) -> Generator[Path]:
    """Yield a directory in the file layout for readers that parse files directly."""
    if root.is_symlink() or not (root / DB_NAME).exists():
        yield root
        return
    with TemporaryDirectory(prefix="swarmlab-ledger-") as tmp:
        view = Path(tmp) / "ledger"
        try:
            export_ledger(root, view)
        except LedgerNotMigratedError:
            view = root
        yield view
