"""SQLite WAL backed append-only SwarmEvent store.

``TelemetryStore`` is the coordinator-side firehose sink. It allocates a strict
monotonic per-run ``seq`` (1, 2, 3, ...) inside an ``IMMEDIATE`` transaction so
concurrent writers on the same database never collide or repeat a number. A gap is
deliberate: the writer lost events there (see ``contracts/telemetry_stream.py``).
Every stored row keeps its canonical event JSON and ``event_sha256``; reads
re-validate the digest, so on-disk tampering surfaces as an error.
"""

from __future__ import annotations

import os
import re
import secrets
import sqlite3
import stat
import time
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from pydantic import ValidationError

from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.contracts.hashing import canonical_json
from swarmlab.telemetry.limits import validation_message
from swarmlab.telemetry.schema import (
    RUN_ID_PATTERN,
    EventKind,
    SourceRuntime,
    SwarmEvent,
    build_event,
    check_attestation,
)

__all__ = [
    "ITER_BATCH_SIZE",
    "MAX_EVENT_JSON_BYTES",
    "MAX_WAL_RETRIES",
    "TelemetryStore",
    "TelemetryStoreError",
]

MAX_WAL_RETRIES = 1500
MAX_EVENT_JSON_BYTES = 1 << 20
MAX_INT64 = (1 << 63) - 1
ITER_BATCH_SIZE = 1024
_RUN_ID_RE = re.compile(RUN_ID_PATTERN)


class TelemetryStoreError(RuntimeError):
    """Raised when the store is misused or its contents fail validation."""


_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        next_seq INTEGER NOT NULL CHECK (next_seq >= 1)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS run_provenance (
        run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
        source_runtime TEXT NOT NULL,
        openswarm_attestation_note TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
        seq INTEGER NOT NULL CHECK (seq >= 1),
        tick INTEGER NOT NULL CHECK (tick >= 0),
        kind TEXT NOT NULL,
        event_json TEXT NOT NULL,
        event_sha256 TEXT NOT NULL,
        PRIMARY KEY (run_id, seq)
    ) WITHOUT ROWID
    """,
)


class TelemetryStore:
    """Append-only, per-run monotonic SwarmEvent store backed by SQLite in WAL mode."""

    def __init__(self, path: Path | str) -> None:
        raw_path = str(path)
        if "\x00" in raw_path:
            raise TelemetryStoreError("invalid store path")
        self._path = Path(path)
        connect_path = raw_path
        if raw_path != ":memory:":
            if not self._path.name or self._path.name in (".", ".."):
                raise TelemetryStoreError("invalid store path")
            if self._path.is_symlink():
                raise TelemetryStoreError("refusing symlinked store path")
            resolved_parent = self._path.parent.resolve()
            resolved_target = resolved_parent / self._path.name
            if resolved_target.is_symlink():
                raise TelemetryStoreError("refusing symlinked store path")
            resolved_parent.mkdir(parents=True, exist_ok=True)
            connect_path = str(resolved_target)
        # Autocommit mode: transactions are opened explicitly with BEGIN IMMEDIATE.
        self._db = sqlite3.connect(connect_path, isolation_level=None, timeout=30.0)
        self._broken = False  # Set for good if a failed append could not be undone.
        try:
            # Simultaneous first opens can return SQLITE_BUSY during the WAL switch
            # without invoking SQLite's normal busy handler.
            deadline = time.monotonic() + 30.0
            for attempt in range(MAX_WAL_RETRIES):
                try:
                    self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
                    break
                except sqlite3.OperationalError as exc:
                    if (
                        exc.sqlite_errorcode != sqlite3.SQLITE_BUSY
                        or time.monotonic() >= deadline
                        or attempt == MAX_WAL_RETRIES - 1
                    ):
                        raise
                    time.sleep(0.02)
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            for statement in _SCHEMA:
                self._conn.execute(statement)
        except BaseException:
            self._conn.close()
            raise

    @property
    def _conn(self) -> sqlite3.Connection:
        """The only way to the connection, so that nothing uses it once it is broken."""
        if self._broken:
            raise TelemetryStoreError("store is unusable: a failed append could not be undone")
        return self._db

    @property
    def path(self) -> Path:
        """Filesystem path of the SQLite database."""
        return self._path

    def pragma(self, name: str) -> object:
        """Return the current value of a read-only PRAGMA (for diagnostics and tests)."""
        if name not in {"journal_mode", "synchronous", "foreign_keys"}:
            raise TelemetryStoreError(f"unsupported pragma query: {name}")
        row = self._conn.execute(f"PRAGMA {name}").fetchone()
        return None if row is None else row[0]

    def close(self) -> None:
        """Close the underlying connection. On a broken store an ordinary error is not raised."""
        with suppress(Exception) if self._broken else nullcontext():
            self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def provenance(self, run_id: str) -> tuple[SourceRuntime, str | None]:
        row = self._conn.execute(
            "SELECT source_runtime, openswarm_attestation_note FROM run_provenance WHERE run_id=?",
            (run_id,),
        ).fetchone()
        if row is None:
            # Pre-provenance databases could hold either native or imported rows.
            # A missing record is not proof of Firecracker execution.
            raise TelemetryStoreError("missing run or unrecorded run provenance")
        try:
            runtime = SourceRuntime(row[0])
            check_attestation(runtime, row[1])
        except ValueError:
            raise TelemetryStoreError("invalid stored provenance") from None
        return runtime, row[1]

    @contextmanager
    def atomic_import(
        self, run_id: str, runtime: SourceRuntime, note: str | None
    ) -> Generator[None, None, None]:
        """Reserve an empty run and commit its rows together or not at all."""
        if type(run_id) is not str or not _RUN_ID_RE.fullmatch(run_id):
            raise TelemetryStoreError("invalid run_id")
        if type(runtime) is not SourceRuntime:
            raise TelemetryStoreError("invalid source runtime")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            check_attestation(runtime, note)
            if self._conn.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone():
                raise TelemetryStoreError("run already imported or has events")
            self._conn.execute("INSERT INTO runs VALUES (?, 1)", (run_id,))
            self._conn.execute(
                "INSERT INTO run_provenance VALUES (?, ?, ?)", (run_id, runtime.value, note)
            )
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise

    def append(
        self,
        run_id: str,
        *,
        kind: EventKind | str,
        tick: int,
        ts_ms: int,
        payload: Mapping[str, Any] | None = None,
        node_id: str | None = None,
        vm_id: str | None = None,
        agent_id: str | None = None,
        cohort: str | None = None,
        model_id: str | None = None,
        lost: int = 0,
        opening: bool = False,
    ) -> SwarmEvent:
        """Allocate the next ``seq`` for ``run_id``, hash, persist, and return the event.

        ``lost`` leaves that many numbers unused: the gap is the lasting mark of lost events.
        ``opening`` is for the first event of a writer. It leaves one more number unused if the
        run's last event is not a clean finish: a previous writer may have lost events or
        overlapped this writer. The width of a gap is no exact count.
        """
        if type(lost) is not int or not 0 <= lost <= MAX_INT64:
            raise TelemetryStoreError("lost must be an int between 0 and MAX_INT64")
        if (
            type(tick) is bool
            or type(ts_ms) is bool
            or (type(tick) is int and tick > MAX_INT64)
            or (type(ts_ms) is int and ts_ms > MAX_INT64)
        ):
            raise TelemetryStoreError("integer field out of bounds")
        standalone = not self._conn.in_transaction
        try:
            if standalone:
                self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                "SELECT next_seq FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            seq = (1 if row is None else int(row[0])) + lost
            if opening and self._unfinished(run_id):
                seq += 1
            if seq < 1 or seq >= MAX_INT64:
                raise TelemetryStoreError("sequence limit exceeded")
            event = build_event(
                run_id=run_id,
                seq=seq,
                tick=tick,
                ts_ms=ts_ms,
                kind=kind,
                payload=dict(payload) if payload is not None else None,
                node_id=node_id,
                vm_id=vm_id,
                agent_id=agent_id,
                cohort=cohort,
                model_id=model_id,
            )
            event_json = canonical_json(event.model_dump(mode="json"))
            if len(event_json.encode("utf-8")) > MAX_EVENT_JSON_BYTES:
                raise TelemetryStoreError("event payload exceeds byte limit")
            if row is None:
                self._conn.execute("INSERT INTO runs VALUES (?, ?)", (run_id, seq + 1))
                self._conn.execute(
                    "INSERT INTO run_provenance VALUES (?, ?, NULL)",
                    (run_id, SourceRuntime.SWARMLAB_FIRECRACKER.value),
                )
            else:
                self._conn.execute(
                    "UPDATE runs SET next_seq = ? WHERE run_id = ?", (seq + 1, run_id)
                )
            self._conn.execute(
                "INSERT INTO events (run_id, seq, tick, kind, event_json, event_sha256) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    seq,
                    event.tick,
                    event.kind.value,
                    event_json,
                    event.event_sha256,
                ),
            )
            if standalone:
                self._conn.execute("COMMIT")
        except BaseException:
            if standalone:
                self._undo()
            raise
        return event

    def _unfinished(self, run_id: str) -> bool:
        """A replaced runner can finish before its successor stores even one event."""
        row = self._conn.execute(
            "SELECT event_json, event_sha256 FROM events WHERE run_id = ? "
            "ORDER BY seq DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        if row is None:
            return False
        last = self._decode(row[0], row[1], expected_run_id=run_id)
        return (
            last.kind is not EventKind.RUN_LIFECYCLE
            or last.payload.get("phase") != "finished"
            or last.payload.get("replaced") is True
        )

    def _undo(self) -> None:
        """End a failed standalone append, or give up the store.

        Otherwise every later append would join the open transaction and vanish with it. After
        some errors SQLite has already rolled back by itself.

        The caller then raises the cause. An ordinary error in here never replaces it. A new
        KeyboardInterrupt or SystemExit does, with the cause as its context, and leaves the store
        unusable.
        """
        self._broken = True  # Before anything that can fail, and lifted only after success.
        try:
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
        except Exception:
            with suppress(Exception):
                self._db.close()  # Discards the transaction.
        else:
            self._broken = False

    @staticmethod
    def _decode(
        event_json: str,
        event_sha256: str,
        *,
        expected_run_id: str | None = None,
        expected_seq: int | None = None,
        expected_tick: int | None = None,
        expected_kind: str | None = None,
    ) -> SwarmEvent:
        if type(event_json) is not str or len(event_json.encode("utf-8")) > MAX_EVENT_JSON_BYTES:
            raise TelemetryStoreError("stored event exceeds byte limit")
        try:
            parsed = loads_strict_json(event_json)
        except ValueError:
            raise TelemetryStoreError("invalid stored event JSON") from None
        if not isinstance(parsed, dict):
            raise TelemetryStoreError("stored event must be a JSON object")
        try:
            event = SwarmEvent.model_validate(parsed)
        except ValidationError as exc:
            raise TelemetryStoreError(validation_message("stored event", exc)) from None
        if event.event_sha256 != event_sha256:
            raise TelemetryStoreError("stored event digest column does not match event body")
        if (
            (expected_run_id is not None and event.run_id != expected_run_id)
            or (expected_seq is not None and event.seq != expected_seq)
            or (expected_tick is not None and event.tick != expected_tick)
            or (expected_kind is not None and event.kind.value != expected_kind)
        ):
            raise TelemetryStoreError("stored event columns do not match event body")
        return event

    def iter_events(
        self, run_id: str, after_seq: int = 0, limit: int | None = None
    ) -> Iterator[SwarmEvent]:
        """Yield validated events for ``run_id`` with ``seq > after_seq`` in seq order.

        Captures the snapshot upper bound ``MAX(seq)`` at call time so events
        appended during iteration are not yielded by the active iterator.
        """
        if type(after_seq) is not int or not 0 <= after_seq <= MAX_INT64:
            raise TelemetryStoreError("after_seq must be an int between 0 and MAX_INT64")
        if limit is not None and (type(limit) is not int or not 0 <= limit <= MAX_INT64):
            raise TelemetryStoreError("limit must be an int between 0 and MAX_INT64")
        max_seq = self.latest_seq(run_id)
        if max_seq <= after_seq or limit == 0:
            return iter(())
        return self._stream_events(run_id, after_seq, max_seq, limit)

    def _stream_events(
        self, run_id: str, after_seq: int, max_seq: int, limit: int | None
    ) -> Iterator[SwarmEvent]:
        sql = (
            "SELECT seq, run_id, tick, kind, event_json, event_sha256 "
            "FROM events WHERE run_id = ? AND seq > ? AND seq <= ? "
            "ORDER BY seq ASC LIMIT ?"
        )
        last_seq = after_seq
        remaining = limit
        while last_seq < max_seq:
            batch_size = ITER_BATCH_SIZE if remaining is None else min(ITER_BATCH_SIZE, remaining)
            if batch_size <= 0:
                break
            cursor = self._conn.execute(sql, (run_id, last_seq, max_seq, batch_size))
            try:
                rows = cursor.fetchall()
            finally:
                cursor.close()
            if not rows:
                break
            for row_seq, row_run_id, row_tick, row_kind, event_json, event_sha256 in rows:
                event = self._decode(
                    event_json,
                    event_sha256,
                    expected_run_id=row_run_id,
                    expected_seq=row_seq,
                    expected_tick=row_tick,
                    expected_kind=row_kind,
                )
                if event.seq <= last_seq:
                    raise TelemetryStoreError("non-monotonic stored event sequence")
                last_seq = event.seq
                if remaining is not None:
                    remaining -= 1
                yield event
            if len(rows) < batch_size or (remaining is not None and remaining <= 0):
                break

    def count_events(self, run_id: str) -> int:
        """Number of events stored for ``run_id``."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM events WHERE run_id = ?", (run_id,)
        ).fetchone()
        return 0 if row is None else int(row[0])

    def latest_seq(self, run_id: str) -> int:
        """Highest allocated ``seq`` for ``run_id`` (0 when the run has no events)."""
        row = self._conn.execute(
            "SELECT MAX(seq) FROM events WHERE run_id = ?", (run_id,)
        ).fetchone()
        return 0 if row is None or row[0] is None else int(row[0])

    def run_ids(self) -> tuple[str, ...]:
        """All run identifiers with at least one allocated ``seq``, sorted."""
        rows: list[tuple[str]] = self._conn.execute(
            "SELECT run_id FROM runs ORDER BY run_id"
        ).fetchall()
        return tuple(row[0] for row in rows)

    def export_ndjson(self, run_id: str, out_path: Path | str) -> int:
        """Mirror a run's raw (unscrubbed) events to NDJSON for local debugging.

        This mirror is NOT a public export: it is not scrubbed. Use the flusher
        for anything that leaves the coordinator. The output file is published
        atomically with owner-only permissions (``0o600``).
        """
        raw_out = str(out_path)
        if "\x00" in raw_out:
            raise TelemetryStoreError("invalid export path")
        target = Path(out_path)
        if not target.name or target.name in (".", ".."):
            raise TelemetryStoreError("invalid export path")
        if target.is_symlink():
            raise TelemetryStoreError("refusing symlinked export path")
        resolved_parent = target.parent.resolve()
        resolved_target = resolved_parent / target.name
        if resolved_target.is_symlink():
            raise TelemetryStoreError("refusing symlinked export path")
        resolved_parent.mkdir(parents=True, exist_ok=True)
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
        try:
            parent_fd = os.open(resolved_parent, dir_flags)
        except OSError as exc:
            raise TelemetryStoreError("inaccessible export directory") from exc
        tmp_name = f".{target.name}.{secrets.token_hex(12)}.tmp"
        count = 0
        try:
            try:
                existing = os.stat(target.name, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if not stat.S_ISREG(existing.st_mode):
                    raise TelemetryStoreError("refusing non-regular export path")
            fd = os.open(
                tmp_name,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                0o600,
                dir_fd=parent_fd,
            )
            try:
                try:
                    handle = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
                except BaseException:
                    os.close(fd)
                    raise
                with handle:
                    for event in self.iter_events(run_id):
                        handle.write(canonical_json(event.model_dump(mode="json")))
                        handle.write("\n")
                        count += 1
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                os.fsync(parent_fd)
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(tmp_name, dir_fd=parent_fd)
        finally:
            os.close(parent_fd)
        return count
