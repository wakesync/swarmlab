"""One-time import of the file ledger into SQLite, and export back to files.

The import only reads the old files. It fills the database in one transaction,
so a crash leaves no schema and the files stay the authority. Racing starters
serialize on the write lock and the losers find a finished import.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from collections.abc import Callable, Collection, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

from swarmlab.contracts.frontier import receipt_replay_key
from swarmlab.contracts.ledger import (
    ATTEMPTS_DIR,
    DB_KINDS,
    PROBLEMS_DIR,
    RECEIPTS_DIR,
    LedgerIntegrityError,
    LedgerStore,
    attempt_id_matches_content,
    receipt_id_matches_content,
    validate_record_id,
)
from swarmlab.contracts.ledger_db import (
    DB_NAME,
    SCHEMA,
    SCHEMA_VERSION,
    STARTUP_LOCK_TIMEOUT_S,
    LedgerNotMigratedError,
    append_batch,
    has_schema,
    load_stops,
    transaction,
)
from swarmlab.contracts.models import Attempt, ProblemSpec, VerificationReceipt

RELAY_DIR = "relay"
ARTIFACT_DIRS = ("trajectories", "transcripts")
_BATCHES = TypeAdapter(list[list[str]])
# Import manifest rows in ``meta``: relative path of an imported file -> content hash.
_MANIFEST = "import:"
_OLDER_RUNNERS = "stop all older runners and see docs/LEDGER_TRANSACTIONS.md"


def _old_files(root: Path) -> dict[str, Path]:
    """Every file the import covers, keyed by its path relative to the ledger."""
    return {
        f"{kind}/{path.name}": path
        for kind in (*DB_KINDS, RELAY_DIR)
        if (root / kind).is_dir()
        for path in sorted((root / kind).glob("*.json"))
        if path.is_file() and not path.name.startswith(".")
    }


def _stamps(root: Path) -> dict[str, tuple[int, int, int, int]]:
    """Cheap change detector that never reads file contents."""
    stats = {name: path.stat() for name, path in _old_files(root).items()}
    return {
        name: (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        for name, info in stats.items()
    }


def _digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _decode(
    bodies: Mapping[str, bytes],
) -> tuple[list[Attempt], list[VerificationReceipt], dict[str, str]]:
    """Validate captured files exactly as :class:`LedgerStore` validates them on read."""
    attempts: list[Attempt] = []
    receipts: list[VerificationReceipt] = []
    relay: dict[str, str] = {}
    for name, raw in bodies.items():
        path = Path(name)
        matches = True
        if path.parent.name == PROBLEMS_DIR:
            declared = LedgerStore.decode(path, raw, ProblemSpec).problem_id
        elif path.parent.name == ATTEMPTS_DIR:
            attempt = LedgerStore.decode(path, raw, Attempt)
            attempts.append(attempt)
            declared, matches = attempt.attempt_id, attempt_id_matches_content(attempt)
        elif path.parent.name == RECEIPTS_DIR:
            receipt = LedgerStore.decode(path, raw, VerificationReceipt)
            receipts.append(receipt)
            declared, matches = receipt.receipt_id, receipt_id_matches_content(receipt)
        else:
            relay[path.stem] = raw.decode("utf-8")
            continue
        if path.stem != validate_record_id(declared):
            raise LedgerIntegrityError(f"record {name} declares id {declared!r}")
        if not matches:
            raise LedgerIntegrityError(f"record {name} does not match its content hash")
    return attempts, receipts, relay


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


def _manifest(db: sqlite3.Connection) -> dict[str, str]:
    rows = db.execute("SELECT key, value FROM meta WHERE key LIKE ?", (f"{_MANIFEST}%",))
    return {str(key).removeprefix(_MANIFEST): str(value) for key, value in rows.fetchall()}


def _check_old_layout(root: Path, manifest: Mapping[str, str]) -> None:
    """Refuse a ledger whose old files were added, edited or deleted after the import."""
    current = {name: _digest(path.read_bytes()) for name, path in _old_files(root).items()}
    changed = sorted(
        name for name in manifest.keys() | current.keys() if manifest.get(name) != current.get(name)
    )
    if changed:
        first = changed[0]
        how = "deleted" if first not in current else "added" if first not in manifest else "edited"
        raise LedgerIntegrityError(
            f"{len(changed)} old ledger files changed after the import "
            f"(first {first!r} was {how}); {_OLDER_RUNNERS}"
        )


def ensure_ledger(
    root: Path,
    *,
    timeout: float = STARTUP_LOCK_TIMEOUT_S,
    check: Callable[[], None] | None = None,
    audit: bool = False,
) -> None:
    """Import the file ledger once. ``audit`` also compares the old files with the import."""
    if (root / DB_NAME).exists():
        try:
            with transaction(root, timeout=timeout, check=check) as db:
                manifest = _manifest(db) if audit else None
            if manifest is not None:
                _check_old_layout(root, manifest)
            return
        except LedgerNotMigratedError:
            pass
    # Read and validate everything once, before taking the write lock. The captured
    # bytes are what gets validated, stored and hashed.
    stamps = _stamps(root)
    bodies = {name: path.read_bytes() for name, path in _old_files(root).items()}
    attempts, receipts, relay = _decode(bodies)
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
    manifest = {name: _digest(raw) for name, raw in bodies.items()}
    root.mkdir(parents=True, exist_ok=True)
    lost_race = False

    def unchanged() -> None:
        # A file written since the capture rolls the import back instead of being lost.
        if not lost_race and _stamps(root) != stamps:
            raise LedgerIntegrityError(
                f"old ledger files changed during the import; {_OLDER_RUNNERS}"
            )

    with transaction(
        root, write=True, timeout=timeout, check=check, create=True, before_commit=unchanged
    ) as db:
        lost_race = has_schema(db)
        if lost_race:
            manifest = _manifest(db)
        else:
            for statement in SCHEMA:
                db.execute(statement)
            db.execute("INSERT INTO meta VALUES ('schema', ?)", (SCHEMA_VERSION,))
            for name, digest in manifest.items():
                db.execute("INSERT INTO meta VALUES (?, ?)", (f"{_MANIFEST}{name}", digest))
            # The original bytes are kept, including optional fields that were absent.
            for name, raw in bodies.items():
                path = Path(name)
                if path.parent.name in DB_KINDS:
                    db.execute(
                        "INSERT INTO records VALUES (?, ?, ?)", (path.parent.name, path.stem, raw)
                    )
            for pid, rows in batches.items():
                for index, batch in enumerate(rows):
                    append_batch(
                        db,
                        f"import:{pid}:{index}",
                        pid,
                        owner[batch[0]],
                        batch,
                        '{"imported":true}',
                    )
    # Files can still change between the last check and COMMIT, so the winner audits too.
    if audit:
        _check_old_layout(root, manifest)


def _niche_conflict(name: str, names: Collection[str]) -> str | None:
    """Why an archive key cannot become a file under an export directory, else None."""
    if "\x00" in name or "\\" in name:
        return "is not a safe relative path"
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or ".." in path.parts or str(path) != name:
        return "is not a safe relative path"
    top = path.parts[0]
    if top in (*DB_KINDS, RELAY_DIR, *ARTIFACT_DIRS) or top.startswith(DB_NAME):
        return "collides with a reserved ledger path"
    if any(str(parent) in names for parent in path.parents):
        return "collides with another niche archive"
    return None


def _write_new(out: Path, name: str, body: bytes) -> None:
    """Create ``out/name`` without following a symlink or replacing a file."""
    parent = out
    for part in PurePosixPath(name).parts[:-1]:
        parent = parent / part
        if parent.is_symlink():
            raise ValueError(f"export path must not contain a symlink: {parent}")
        parent.mkdir(exist_ok=True)
    with (out / name).open("xb") as handle:
        handle.write(body)


@dataclass(frozen=True)
class ExportResult:
    """What an export left out, read in the same transaction as what it wrote."""

    skipped_niches: list[str]
    dropped_stops: list[str]


def _stopped(db: sqlite3.Connection) -> list[str]:
    """Attempts whose quorum was deliberately stopped, in publication order."""
    stops = load_stops(db)
    rows = db.execute("SELECT seq, attempt_id FROM batches ORDER BY seq").fetchall()
    return [str(attempt_id) for seq, attempt_id in rows if seq in stops]


def export_ledger(
    root: Path, out: Path, *, skip_unsafe_niches: bool = False, drop_stops: bool = False
) -> ExportResult:
    """Write the one-file-per-record layout to ``out``, which must be new or empty.

    Niche archives keep their path relative to the ledger. A key that is unsafe or
    collides, such as the absolute path of an archive outside the ledger, raises
    ``ValueError`` before anything is written. ``skip_unsafe_niches`` leaves those
    archives out instead and reports their keys.

    The file layout cannot hold a stop record, so a reader of the export would let a
    stopped patch be measured again. That raises too, unless ``drop_stops`` accepts it.
    The attempts affected are then reported.
    """
    if out.is_symlink():
        raise ValueError(f"export directory must not be a symlink: {out}")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"export directory is not empty: {out}")
    with transaction(root) as db:
        records = db.execute("SELECT kind, id, body FROM records").fetchall()
        batches = db.execute("SELECT problem_id, receipt_ids FROM batches ORDER BY seq").fetchall()
        rows = db.execute("SELECT name, body FROM niches ORDER BY name").fetchall()
        stopped = _stopped(db)
    if stopped and not drop_stops:
        raise ValueError(
            f"cannot export {len(stopped)} stopped quorums: the file layout would let those "
            "patches be measured again (accept with --drop-stops)"
        )
    niches = {str(name): bytes(body) for name, body in rows}
    skipped: list[str] = []
    for name in niches:
        if (reason := _niche_conflict(name, niches)) is not None:
            if not skip_unsafe_niches:
                raise ValueError(f"cannot export niche archive {name!r}: it {reason}")
            skipped.append(name)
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
    for problem_id, published in relay.items():
        path = out / RELAY_DIR / f"{problem_id}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(published), encoding="utf-8")
    for name, body in niches.items():
        if name not in skipped:
            _write_new(out, name, body)
    for kind in ARTIFACT_DIRS:
        if (root / kind).is_dir():
            # Artifacts are immutable, so a view can share them.
            shutil.copytree(root / kind, out / kind, copy_function=_link_or_copy)
    return ExportResult(skipped, stopped)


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
            # File readers never open niche archives, so one outside the ledger is no error.
            # They also never decide whether a patch may be measured again.
            export_ledger(root, view, skip_unsafe_niches=True, drop_stops=True)
        except LedgerNotMigratedError:
            view = root
        yield view
