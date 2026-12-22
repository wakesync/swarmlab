"""Append-only, one-file-per-record ledger for SwarmLab contracts.

Layout under a ledger root directory::

    problems/<problem_id>.json
    attempts/<attempt_id>.json
    receipts/<receipt_id>.json
    trajectories/<trajectory_id>.jsonl

Every record is stored as canonical JSON (see ``swarmlab.contracts.hashing``)
followed by a single newline. Writes are no-clobber: a record is first written
to a private temporary file and then hard-linked into place, which fails
atomically if the target already exists. Writing an identical record twice is
an idempotent no-op; writing a different payload under an existing identifier
raises :class:`LedgerIntegrityError`.

Once ``ledger.sqlite3`` holds a committed schema it is the authority for
problems, attempts and receipts, with the same canonical bytes and the same
checks. Trajectories are optional artifacts and always stay files.

This module performs local filesystem I/O only: no subprocesses, no network.
"""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path

from pydantic import BaseModel, ValidationError

from swarmlab.contracts.hashing import (
    canonical_json,
    compute_attempt_id,
    compute_receipt_id,
    compute_trajectory_id,
)
from swarmlab.contracts.ledger_db import (
    DB_NAME,
    LedgerNotMigratedError,
    append_batch,
    transaction,
)
from swarmlab.contracts.models import (
    Attempt,
    ProblemSpec,
    TrajectoryRecord,
    VerificationReceipt,
)

__all__ = [
    "LedgerError",
    "LedgerIntegrityError",
    "LedgerStore",
    "LineageCycleError",
    "RecordNotFoundError",
    "UnsafeRecordIdError",
    "attempt_id_matches_content",
    "receipt_id_matches_content",
    "trajectory_id_matches_content",
    "validate_lineage",
    "validate_record_id",
]

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

PROBLEMS_DIR = "problems"
ATTEMPTS_DIR = "attempts"
RECEIPTS_DIR = "receipts"
TRAJECTORIES_DIR = "trajectories"
DB_KINDS = (PROBLEMS_DIR, ATTEMPTS_DIR, RECEIPTS_DIR)


class LedgerError(Exception):
    """Base class for ledger failures."""


class LedgerIntegrityError(LedgerError):
    """Raised when stored or supplied records violate ledger integrity."""


class LineageCycleError(LedgerIntegrityError):
    """Raised when ``parent_attempt_id`` links form a self-loop or cycle."""


class UnsafeRecordIdError(LedgerError, ValueError):
    """Raised when a record identifier is not safe to use as a file name."""


class RecordNotFoundError(LedgerError, KeyError):
    """Raised when a requested record does not exist in the ledger."""


def validate_record_id(record_id: str) -> str:
    """Return ``record_id`` unchanged if it is a safe single path component.

    Rejects empty strings, path separators (``/`` and ``\\``), parent
    references (``..``), NUL bytes, leading dots, and anything outside
    ``[A-Za-z0-9._-]`` (max 128 characters).
    """
    if not record_id:
        raise UnsafeRecordIdError("record id must be non-empty")
    if "/" in record_id or "\\" in record_id:
        raise UnsafeRecordIdError(f"record id contains a path separator: {record_id!r}")
    if ".." in record_id:
        raise UnsafeRecordIdError(f"record id contains a parent reference: {record_id!r}")
    if not _SAFE_ID.fullmatch(record_id):
        raise UnsafeRecordIdError(f"record id has unsafe characters: {record_id!r}")
    return record_id


def attempt_id_matches_content(attempt: Attempt) -> bool:
    """Return True when ``attempt.attempt_id`` equals its content-addressed hash."""
    return attempt.attempt_id == compute_attempt_id(attempt)


def receipt_id_matches_content(receipt: VerificationReceipt) -> bool:
    """Return True when ``receipt.receipt_id`` equals its content-addressed hash."""
    return receipt.receipt_id == compute_receipt_id(receipt)


def trajectory_id_matches_content(trajectory: TrajectoryRecord) -> bool:
    """Return True when ``trajectory.trajectory_id`` equals its content-addressed hash."""
    return trajectory.trajectory_id == compute_trajectory_id(trajectory)


def validate_lineage(attempts: Sequence[Attempt]) -> None:
    """Validate ``parent_attempt_id`` links across ``attempts``.

    Checks, in order:

    1. Duplicate ``attempt_id`` values with different content raise
       :class:`LedgerIntegrityError` (identical duplicates are tolerated).
    2. A self-referencing parent raises :class:`LineageCycleError`.
    3. A parent that is absent from ``attempts`` raises
       :class:`LedgerIntegrityError`. The check is scoped to the problems
       present in ``attempts``: pass every attempt of a problem together.
    4. A parent that belongs to a different problem raises
       :class:`LedgerIntegrityError`.
    5. Any longer cycle raises :class:`LineageCycleError`.
    """
    by_id: dict[str, Attempt] = {}
    for attempt in attempts:
        existing = by_id.get(attempt.attempt_id)
        if existing is not None and existing != attempt:
            raise LedgerIntegrityError(
                f"conflicting attempts share attempt_id {attempt.attempt_id!r}"
            )
        by_id[attempt.attempt_id] = attempt

    for attempt_id in sorted(by_id):
        attempt = by_id[attempt_id]
        parent_id = attempt.parent_attempt_id
        if parent_id is None:
            continue
        if parent_id == attempt_id:
            raise LineageCycleError(f"attempt {attempt_id!r} lists itself as parent")
        parent = by_id.get(parent_id)
        if parent is None:
            raise LedgerIntegrityError(
                f"attempt {attempt_id!r} references missing parent {parent_id!r}"
            )
        if parent.problem_id != attempt.problem_id:
            raise LedgerIntegrityError(
                f"attempt {attempt_id!r} (problem {attempt.problem_id!r}) references parent "
                f"{parent_id!r} from problem {parent.problem_id!r}"
            )

    # Every node has at most one parent, so walking parent links from each node
    # either terminates at a root or revisits a node on the current path.
    settled: set[str] = set()
    for start in sorted(by_id):
        path: list[str] = []
        on_path: set[str] = set()
        node: str | None = start
        while node is not None and node not in settled:
            if node in on_path:
                cycle = [*path[path.index(node) :], node]
                raise LineageCycleError("lineage cycle detected: " + " -> ".join(cycle))
            path.append(node)
            on_path.add(node)
            node = by_id[node].parent_attempt_id
        settled.update(path)


# Only additive, None-defaulted fields may be absent from historical records.
_OPTIONAL_OMITTABLE_FIELDS: dict[type[BaseModel], set[str]] = {
    VerificationReceipt: {"host_telemetry"},
}


class LedgerStore:
    """Filesystem-backed append-only ledger with content-addressed idempotency.

    ``verify_content_ids`` defaults to True (fail closed). When True, attempts, receipts, and trajectories
    are rejected unless their identifier equals the hash computed by
    ``swarmlab.contracts.hashing``. The check runs on every save and on every
    read (``load_*`` and ``list_*``), so a stored record whose fields were
    edited while its identifier was left unchanged raises
    :class:`LedgerIntegrityError` instead of being returned. Pass
    ``verify_content_ids=False`` only for forensic inspection of a ledger whose
    records are already known to be inconsistent.

    Content identifiers exclude observational timestamps, so a replay that
    reproduces the same evidence at a later ``verified_at`` maps to the same
    identifier. The ledger keeps the first stored payload and rejects the
    replay as a conflicting write (first verified record wins).
    """

    def __init__(self, root: str | os.PathLike[str], *, verify_content_ids: bool = True) -> None:
        self._root = Path(root)
        self._verify_content_ids = verify_content_ids

    @property
    def root(self) -> Path:
        """Ledger root directory."""
        return self._root

    # Paths -----------------------------------------------------------------

    def _dir(self, kind: str) -> Path:
        return self._root / kind

    def _path(self, kind: str, record_id: str, suffix: str) -> Path:
        return self._dir(kind) / f"{validate_record_id(record_id)}{suffix}"

    def problem_path(self, problem_id: str) -> Path:
        """Path of the file that stores ``problem_id``."""
        return self._path(PROBLEMS_DIR, problem_id, ".json")

    def attempt_path(self, attempt_id: str) -> Path:
        """Path of the file that stores ``attempt_id``."""
        return self._path(ATTEMPTS_DIR, attempt_id, ".json")

    def receipt_path(self, receipt_id: str) -> Path:
        """Path of the file that stores ``receipt_id``."""
        return self._path(RECEIPTS_DIR, receipt_id, ".json")

    def trajectory_path(self, trajectory_id: str) -> Path:
        """Path of the file that stores ``trajectory_id``."""
        return self._path(TRAJECTORIES_DIR, trajectory_id, ".jsonl")

    # Low-level I/O ---------------------------------------------------------

    @staticmethod
    def _encode(record: BaseModel, *, omit: set[str] | None = None) -> bytes:
        data = record.model_dump(mode="python", exclude=omit)
        return (canonical_json(data) + "\n").encode("utf-8")

    def _in_db(self, kind: str) -> bool:
        return kind in DB_KINDS and (self._root / DB_NAME).exists()

    def _rows(self, kind: str, record_id: str | None = None) -> list[tuple[str, bytes]] | None:
        """Stored rows, or None while the file layout is still the authority."""
        if not self._in_db(kind):
            return None
        sql = "SELECT id, body FROM records WHERE kind=?"
        params: tuple[str, ...] = (kind,)
        if record_id is not None:
            sql, params = sql + " AND id=?", (kind, record_id)
        try:
            with transaction(self._root) as db:
                rows = db.execute(sql + " ORDER BY id", params).fetchall()
        except LedgerNotMigratedError:
            return None
        return [(str(row[0]), bytes(row[1])) for row in rows]

    @staticmethod
    def encode(record: BaseModel) -> bytes:
        """Canonical stored bytes, computed before any lock is taken."""
        return LedgerStore._encode(record)

    @staticmethod
    def put_record(db: sqlite3.Connection, path: Path, record: BaseModel, payload: bytes) -> bool:
        """Insert into an open write transaction. False if identical content exists."""
        key = (path.parent.name, path.stem)
        row = db.execute("SELECT body FROM records WHERE kind=? AND id=?", key).fetchone()
        if row is None:
            db.execute("INSERT INTO records VALUES (?, ?, ?)", (*key, payload))
            return True
        LedgerStore._check_existing(path, bytes(row[0]), payload, type(record))
        return False

    def _write_once(self, path: Path, record: BaseModel) -> Path:
        payload = self._encode(record)
        if self._in_db(path.parent.name):
            try:
                with transaction(self._root, write=True) as db:
                    inserted = self.put_record(db, path, record, payload)
                    if inserted and isinstance(record, VerificationReceipt):
                        # A receipt saved on its own is a one-sample publication.
                        append_batch(
                            db,
                            f"receipt:{record.receipt_id}",
                            record.problem_id,
                            record.attempt_id,
                            [record.receipt_id],
                        )
                return path
            except LedgerNotMigratedError:
                pass
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            self._check_existing(path, path.read_bytes(), payload, type(record))
            return path
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".part", dir=path.parent)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(tmp_path, path)
            except FileExistsError:
                self._check_existing(path, path.read_bytes(), payload, type(record))
        finally:
            tmp_path.unlink(missing_ok=True)
        return path

    @staticmethod
    def _check_existing(path: Path, raw: bytes, payload: bytes, model: type[BaseModel]) -> None:
        # Validate historical bytes before comparing full current payloads, not just IDs.
        existing = LedgerStore.decode(path, raw, model)
        if LedgerStore._encode(existing) != payload:
            raise LedgerIntegrityError(
                f"refusing to overwrite {path.parent.name}/{path.name} with a different payload"
            )

    def _read[M: BaseModel](self, path: Path, model: type[M]) -> M:
        rows = self._rows(path.parent.name, path.stem)
        if rows == [] or (rows is None and not path.is_file()):
            raise RecordNotFoundError(f"{path.parent.name}/{path.name}")
        return self.decode(path, rows[0][1] if rows else path.read_bytes(), model)

    @staticmethod
    def decode[M: BaseModel](path: Path, raw: bytes, model: type[M]) -> M:
        """Validate stored bytes for the record named by ``path``."""
        try:
            record = model.model_validate_json(raw)
        except ValidationError as exc:
            raise LedgerIntegrityError(
                f"corrupt record {path.parent.name}/{path.name}: {exc}"
            ) from exc
        omitted = {
            field
            for field in _OPTIONAL_OMITTABLE_FIELDS.get(model, set())
            if field not in record.model_fields_set and getattr(record, field) is None
        }
        if LedgerStore._encode(record, omit=omitted) != raw:
            raise LedgerIntegrityError(
                f"record {path.parent.name}/{path.name} is not in canonical form"
            )
        return record

    def _iter_dir[M: BaseModel](
        self, kind: str, suffix: str, model: type[M]
    ) -> Iterator[tuple[Path, M]]:
        rows = self._rows(kind)
        if rows is not None:
            for record_id, raw in rows:
                path = self._path(kind, record_id, suffix)
                yield path, self.decode(path, raw, model)
            return
        for path in self._files(kind, suffix):
            yield path, self.decode(path, path.read_bytes(), model)

    def _files(self, kind: str, suffix: str) -> list[Path]:
        directory = self._dir(kind)
        if not directory.is_dir():
            return []
        return [
            path
            for path in sorted(directory.iterdir(), key=lambda p: p.name)
            if path.is_file() and not path.name.startswith(".") and path.suffix == suffix
        ]

    def record_ids(self, kind: str, suffix: str) -> list[str]:
        """Stored identifiers of one kind, without decoding the records."""
        rows = self._rows(kind)
        if rows is not None:
            return [record_id for record_id, _ in rows]
        return [path.stem for path in self._files(kind, suffix)]

    @staticmethod
    def _check_name(path: Path, record_id: str) -> None:
        if path.stem != record_id:
            raise LedgerIntegrityError(
                f"record {path.parent.name}/{path.name} declares id {record_id!r}"
            )

    def _verify_attempt(self, attempt: Attempt) -> None:
        if self._verify_content_ids and not attempt_id_matches_content(attempt):
            raise LedgerIntegrityError(
                f"attempt_id {attempt.attempt_id!r} does not match its content hash"
            )

    def _verify_receipt(self, receipt: VerificationReceipt) -> None:
        if self._verify_content_ids and not receipt_id_matches_content(receipt):
            raise LedgerIntegrityError(
                f"receipt_id {receipt.receipt_id!r} does not match its content hash"
            )

    def _verify_trajectory(self, trajectory: TrajectoryRecord) -> None:
        if self._verify_content_ids and not trajectory_id_matches_content(trajectory):
            raise LedgerIntegrityError(
                f"trajectory_id {trajectory.trajectory_id!r} does not match its content hash"
            )

    # Problems --------------------------------------------------------------

    def save_problem(self, problem: ProblemSpec) -> Path:
        """Persist ``problem``; idempotent for identical content."""
        return self._write_once(self.problem_path(problem.problem_id), problem)

    def load_problem(self, problem_id: str) -> ProblemSpec:
        """Load a problem by id."""
        path = self.problem_path(problem_id)
        problem = self._read(path, ProblemSpec)
        self._check_name(path, problem.problem_id)
        return problem

    def list_problems(self) -> list[ProblemSpec]:
        """All problems sorted by ``problem_id``."""
        problems: list[ProblemSpec] = []
        for path, problem in self._iter_dir(PROBLEMS_DIR, ".json", ProblemSpec):
            self._check_name(path, problem.problem_id)
            problems.append(problem)
        return sorted(problems, key=lambda p: p.problem_id)

    # Attempts --------------------------------------------------------------

    def save_attempt(self, attempt: Attempt) -> Path:
        """Persist ``attempt``; idempotent for identical content."""
        path = self.attempt_path(attempt.attempt_id)
        self._verify_attempt(attempt)
        return self._write_once(path, attempt)

    def load_attempt(self, attempt_id: str) -> Attempt:
        """Load an attempt by id."""
        path = self.attempt_path(attempt_id)
        attempt = self._read(path, Attempt)
        self._check_name(path, attempt.attempt_id)
        self._verify_attempt(attempt)
        return attempt

    def list_attempts(self, problem_id: str | None = None) -> list[Attempt]:
        """Attempts sorted by ``attempt_id``, optionally filtered by problem."""
        out: list[Attempt] = []
        for path, attempt in self._iter_dir(ATTEMPTS_DIR, ".json", Attempt):
            self._check_name(path, attempt.attempt_id)
            self._verify_attempt(attempt)
            if problem_id is None or attempt.problem_id == problem_id:
                out.append(attempt)
        return sorted(out, key=lambda a: a.attempt_id)

    # Receipts --------------------------------------------------------------

    def save_receipt(self, receipt: VerificationReceipt) -> Path:
        """Persist ``receipt``; idempotent for identical content."""
        path = self.receipt_path(receipt.receipt_id)
        self._verify_receipt(receipt)
        return self._write_once(path, receipt)

    def load_receipt(self, receipt_id: str) -> VerificationReceipt:
        """Load a receipt by id."""
        path = self.receipt_path(receipt_id)
        receipt = self._read(path, VerificationReceipt)
        self._check_name(path, receipt.receipt_id)
        self._verify_receipt(receipt)
        return receipt

    def list_receipts(
        self, problem_id: str | None = None, attempt_id: str | None = None
    ) -> list[VerificationReceipt]:
        """Receipts sorted by ``receipt_id``, optionally filtered."""
        out: list[VerificationReceipt] = []
        for path, receipt in self._iter_dir(RECEIPTS_DIR, ".json", VerificationReceipt):
            self._check_name(path, receipt.receipt_id)
            self._verify_receipt(receipt)
            if problem_id is not None and receipt.problem_id != problem_id:
                continue
            if attempt_id is not None and receipt.attempt_id != attempt_id:
                continue
            out.append(receipt)
        return sorted(out, key=lambda r: r.receipt_id)

    # Trajectories ----------------------------------------------------------

    def save_trajectory(self, trajectory: TrajectoryRecord) -> Path:
        """Persist ``trajectory`` as a single-line JSONL file; idempotent."""
        path = self.trajectory_path(trajectory.trajectory_id)
        self._verify_trajectory(trajectory)
        return self._write_once(path, trajectory)

    def load_trajectory(self, trajectory_id: str) -> TrajectoryRecord:
        """Load a trajectory by id."""
        path = self.trajectory_path(trajectory_id)
        trajectory = self._read(path, TrajectoryRecord)
        self._check_name(path, trajectory.trajectory_id)
        self._verify_trajectory(trajectory)
        return trajectory

    def list_trajectories(self, problem_id: str | None = None) -> list[TrajectoryRecord]:
        """Trajectories sorted by ``trajectory_id``, optionally filtered by problem."""
        out: list[TrajectoryRecord] = []
        for path, trajectory in self._iter_dir(TRAJECTORIES_DIR, ".jsonl", TrajectoryRecord):
            self._check_name(path, trajectory.trajectory_id)
            self._verify_trajectory(trajectory)
            if problem_id is None or trajectory.problem_id == problem_id:
                out.append(trajectory)
        return sorted(out, key=lambda t: t.trajectory_id)

    # Integrity -------------------------------------------------------------

    def validate_lineage(self, problem_id: str | None = None) -> None:
        """Run :func:`validate_lineage` over stored attempts, per problem."""
        attempts = self.list_attempts(problem_id)
        problem_ids = sorted({a.problem_id for a in attempts})
        for pid in problem_ids:
            validate_lineage([a for a in attempts if a.problem_id == pid])
