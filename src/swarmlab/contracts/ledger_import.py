"""One-time import of the file ledger into SQLite, and export back to files.

The import only reads the old files. It fills the database in one transaction,
so a crash leaves no schema and the files stay the authority. Racing starters
serialize on the write lock and the losers find a finished import.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import sqlite3
import stat
from collections.abc import Callable, Collection, Generator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Final, cast

from pydantic import TypeAdapter

from swarmlab.contracts._bounded import (
    MAX_FILE_BYTES,
    open_nofollow,
    read_exact,
    regular_stream,
    scan,
    sync_directory,
    write_new,
)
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
# Per directory on import, per table on export.
MAX_ENTRIES: Final[int] = 1_000_000
MAX_RECORD_BYTES: Final[int] = 64 * 1024 * 1024
# An import and an export both hold the whole ledger in memory.
MAX_LEDGER_BYTES: Final[int] = 4 * 1024 * 1024 * 1024
MAX_ARTIFACT_DEPTH: Final[int] = 16
MAX_TIMEOUT_S: Final[float] = 86_400.0
_BATCHES = TypeAdapter(list[list[str]])
_RECEIPT_IDS = TypeAdapter(list[str])
# Import manifest rows in ``meta``: relative path of an imported file -> content hash.
_MANIFEST = "import:"
_OLDER_RUNNERS = "stop all older runners and see docs/LEDGER_TRANSACTIONS.md"


def _has_directory(path: Path) -> bool:
    """False if ``path`` is absent. Anything but a real directory is refused."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode):
        raise LedgerIntegrityError(f"ledger path is not a directory: {path}")
    return True


def _old_files(root: Path) -> dict[str, Path]:
    """Every file the import covers, keyed by its path relative to the ledger.

    A symlink, FIFO or directory under a record name is refused, not skipped, so
    evidence cannot silently go missing. So is a record directory that is not one.
    """
    found: dict[str, Path] = {}
    for kind in (*DB_KINDS, RELAY_DIR):
        if not _has_directory(root / kind):
            continue
        try:
            entries = scan(root / kind, MAX_ENTRIES)
        except ValueError as exc:
            raise LedgerIntegrityError(str(exc)) from exc
        for entry in entries:
            if entry.name.startswith(".") or not entry.name.endswith(".json"):
                continue
            name = f"{kind}/{entry.name}"
            if not entry.is_file(follow_symlinks=False):
                raise LedgerIntegrityError(f"record {name} is not a regular file")
            found[name] = root / kind / entry.name
    return found


def _stamps(root: Path) -> dict[str, tuple[int, int, int, int]]:
    """Cheap change detector that never reads file contents."""
    stats = {name: path.lstat() for name, path in _old_files(root).items()}
    return {
        name: (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        for name, info in stats.items()
    }


def _digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _read_record(path: Path) -> bytes:
    try:
        return read_exact(path, MAX_RECORD_BYTES)
    except ValueError as exc:
        raise LedgerIntegrityError(str(exc)) from exc


def _capture(root: Path, stamps: Mapping[str, tuple[int, int, int, int]]) -> dict[str, bytes]:
    """Read every old file, after checking the total size without reading any."""
    if sum(size for _, size, _, _ in stamps.values()) > MAX_LEDGER_BYTES:
        raise LedgerIntegrityError(f"old ledger files exceed {MAX_LEDGER_BYTES} bytes")
    bodies: dict[str, bytes] = {}
    total = 0
    for name, path in _old_files(root).items():
        bodies[name] = _read_record(path)
        total += len(bodies[name])
        if total > MAX_LEDGER_BYTES:
            raise LedgerIntegrityError(f"old ledger files exceed {MAX_LEDGER_BYTES} bytes")
    return bodies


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
    current = {name: _digest(_read_record(path)) for name, path in _old_files(root).items()}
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
    # A NaN deadline never expires, so it would wait forever. NaN fails this comparison.
    seconds = cast(object, timeout)
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, int | float)
        or not 0 <= seconds <= MAX_TIMEOUT_S
    ):
        raise ValueError(f"timeout must be a number of seconds in [0, {MAX_TIMEOUT_S}]")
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
    bodies = _capture(root, stamps)
    attempts, receipts, relay = _decode(bodies)
    # Grouped once, so the work does not grow with problems times records.
    receipts_of: dict[str, dict[str, VerificationReceipt]] = {}
    for receipt in receipts:
        receipts_of.setdefault(receipt.problem_id, {})[receipt.receipt_id] = receipt
    attempts_of: dict[str, set[str]] = {}
    for attempt in attempts:
        attempts_of.setdefault(attempt.problem_id, set()).add(attempt.attempt_id)
    batches = {
        pid: _ordered_batches(
            pid, relay.get(pid), receipts_of.get(pid, {}), attempts_of.get(pid, set())
        )
        for pid in sorted(receipts_of.keys() | relay.keys())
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


def _write_new(out: Path, name: str, body: bytes, *, durable: bool = True) -> None:
    """Create ``out/name`` without following a symlink or replacing a file."""
    parent = out
    for part in PurePosixPath(name).parts[:-1]:
        parent = parent / part
        if parent.is_symlink():
            raise ValueError(f"export path must not contain a symlink: {parent}")
        parent.mkdir(exist_ok=True)
    write_new(out / name, body, durable=durable)


def _check_table_sizes(db: sqlite3.Connection) -> None:
    """Bound every row and the total an export loads, before loading any of them."""
    total = 0
    for table, column in (("records", "body"), ("batches", "receipt_ids"), ("niches", "body")):
        # ``length`` counts characters of text, but never reads the content of a blob.
        count, size, largest = db.execute(
            "SELECT count(*), coalesce(sum(size), 0), coalesce(max(size), 0) FROM ("
            f"SELECT CASE typeof({column}) WHEN 'blob' THEN length({column}) "
            f"ELSE length(CAST({column} AS BLOB)) END AS size FROM {table})"
        ).fetchone()
        if largest > MAX_RECORD_BYTES:
            raise ValueError(f"a row in {table} exceeds {MAX_RECORD_BYTES} bytes")
        total += int(size)
        if count > MAX_ENTRIES or total > MAX_LEDGER_BYTES:
            raise ValueError(
                f"ledger exceeds {MAX_ENTRIES} rows in {table} or {MAX_LEDGER_BYTES} bytes"
            )


def _blob(value: object, label: str) -> bytes:
    # SQLite columns are untyped, and ``bytes(n)`` would allocate ``n`` zero bytes.
    if not isinstance(value, bytes):
        raise LedgerIntegrityError(f"{label} is not stored as bytes")
    return value


@contextmanager
def _staged(out: Path, *, durable: bool) -> Generator[Path]:
    """Yield a sibling directory that becomes ``out`` only if the block succeeds.

    The rename replaces nothing but an empty directory, so an interrupted export
    is never mistaken for a complete ledger.
    """
    out = out.absolute()
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / f".{secrets.token_hex(16)}.export"
    try:
        permissions = out.lstat().st_mode & 0o7777
    except FileNotFoundError:
        permissions = None
    stage.mkdir(mode=0o700 if permissions is not None else 0o777)
    try:
        yield stage
        if permissions is not None:
            stage.chmod(permissions)
        if durable:
            for folder, _, _ in os.walk(stage):
                sync_directory(Path(folder))
        os.rename(stage, out)
    except BaseException:
        with suppress(OSError):
            stage.chmod(0o700, follow_symlinks=False)
        shutil.rmtree(stage, ignore_errors=True)
        raise
    if durable:
        sync_directory(out.parent.resolve())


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
    root: Path,
    out: Path,
    *,
    skip_unsafe_niches: bool = False,
    drop_stops: bool = False,
    durable: bool = True,
) -> ExportResult:
    """Write the one-file-per-record layout to ``out``, which must be new or empty.

    ``out`` appears complete or not at all. ``durable`` also syncs it to disk.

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
    if out.exists():
        if any(out.iterdir()):
            raise ValueError(f"export directory is not empty: {out}")
        if out.samefile(Path.cwd()):
            # Replacing it would leave the caller's shell in a deleted directory.
            raise ValueError("export directory must not be the current directory")
    with transaction(root) as db:
        _check_table_sizes(db)
        records = db.execute("SELECT kind, id, body FROM records").fetchall()
        batches = db.execute("SELECT problem_id, receipt_ids FROM batches ORDER BY seq").fetchall()
        rows = db.execute("SELECT name, body FROM niches ORDER BY name").fetchall()
        stopped = _stopped(db)
    if stopped and not drop_stops:
        raise ValueError(
            f"cannot export {len(stopped)} stopped quorums: the file layout would let those "
            "patches be measured again (accept with --drop-stops)"
        )
    niches = {str(name): _blob(body, f"niche archive {name!r}") for name, body in rows}
    skipped: list[str] = []
    for name in niches:
        if (reason := _niche_conflict(name, niches)) is not None:
            if not skip_unsafe_niches:
                raise ValueError(f"cannot export niche archive {name!r}: it {reason}")
            skipped.append(name)
    # Every stored name is checked before anything is written.
    files: dict[str, bytes] = {}
    for kind, record_id, body in records:
        if kind not in DB_KINDS:
            raise LedgerIntegrityError(f"unknown record kind {kind!r}")
        name = f"{kind}/{validate_record_id(str(record_id))}.json"
        files[name] = _blob(body, f"record {name}")
    relay: dict[str, list[str]] = {}
    relay_bytes: dict[str, int] = {}
    for problem_id, receipt_ids in batches:
        try:
            published = _RECEIPT_IDS.validate_json(receipt_ids, strict=True)
        except ValueError as exc:
            raise LedgerIntegrityError(f"corrupt batch of problem {problem_id!r}") from exc
        name = f"{RELAY_DIR}/{validate_record_id(str(problem_id))}.json"
        batch = json.dumps(published)  # ASCII, so characters are bytes.
        # Two bytes for the separator, or for the outer brackets of the first batch.
        relay_bytes[name] = relay_bytes.get(name, 0) + len(batch) + 2
        if relay_bytes[name] > MAX_RECORD_BYTES:
            raise ValueError(f"relay file {name} exceeds {MAX_RECORD_BYTES} bytes")
        relay.setdefault(name, []).append(batch)
    files.update((name, f"[{', '.join(parts)}]".encode()) for name, parts in relay.items())
    files.update((name, body) for name, body in niches.items() if name not in skipped)
    # Everything assembled here counts: records, relay separators and niche archives.
    if sum(map(len, files.values())) > MAX_LEDGER_BYTES:
        raise LedgerIntegrityError(f"exported ledger files exceed {MAX_LEDGER_BYTES} bytes")
    with _staged(out, durable=durable) as stage:
        for name, body in files.items():
            _write_new(stage, name, body, durable=durable)
        for kind in ARTIFACT_DIRS:
            if _has_directory(root / kind):
                _share_tree(root / kind, stage / kind, durable=durable)
    return ExportResult(skipped, stopped)


def _share_tree(source: Path, target: Path, *, durable: bool) -> None:
    """Share a tree of regular files. A symlink or special file inside it is refused."""
    left = MAX_ENTRIES
    pending = [(source, target, 1)]
    while pending:
        folder, out, depth = pending.pop()
        if depth > MAX_ARTIFACT_DEPTH:
            raise ValueError(f"artifact directory is nested too deeply: {folder}")
        out.mkdir()
        entries = scan(folder, left)
        left -= len(entries)
        for entry in entries:
            path = folder / entry.name
            if entry.is_dir(follow_symlinks=False):
                pending.append((path, out / entry.name, depth + 1))
            elif entry.is_file(follow_symlinks=False):
                _link_or_copy(path, out / entry.name, durable=durable)
            else:
                raise ValueError(f"artifact is not a regular file: {path}")


def _link_or_copy(src: Path, dst: Path, *, durable: bool) -> None:
    # Artifacts are immutable, so a view can share them.
    try:
        os.link(src, dst, follow_symlinks=False)
    except FileExistsError:
        raise
    except OSError:
        with (
            regular_stream(open_nofollow(src), src, MAX_FILE_BYTES) as (stream, size),
            dst.open("xb") as handle,
        ):
            # One byte past the size is enough to see a file that is still growing.
            left = size + 1
            while left and (chunk := stream.read(min(left, 1 << 20))):
                handle.write(chunk)
                left -= len(chunk)
            if left != 1:
                raise ValueError(f"file changed while it was read: {src}") from None
            if durable:
                handle.flush()
                os.fsync(handle.fileno())
        shutil.copystat(src, dst, follow_symlinks=False)
    else:
        if not stat.S_ISREG(dst.lstat().st_mode):
            raise ValueError(f"artifact is not a regular file: {src}")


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
            export_ledger(root, view, skip_unsafe_niches=True, drop_stops=True, durable=False)
        except LedgerNotMigratedError:
            view = root
        yield view
