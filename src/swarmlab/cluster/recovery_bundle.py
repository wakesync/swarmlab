"""Private portable checkpoint bundles, distinct from scrubbed public DVR exports.

The manifest is the last atomic write. Immutable chunks contain the exact
journal, including the unsealed tail and outstanding cost reservations. Cold
restore replays through normal admission checks and compares every generated
event, rather than trusting serialized SQLite or a saved budget balance.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from swarmlab.cluster.resume import RoundJournal, RunConfig, Turn
from swarmlab.contracts.hashing import canonical_json_bytes, canonical_sha256
from swarmlab.telemetry.artifacts import canonical_gzip, decode_gzip
from swarmlab.telemetry.checkpoint import PRIVATE_MARKER, RecoveryFiles, digest
from swarmlab.telemetry.limits import confined, directory_fd
from swarmlab.telemetry.schema import Counter, Digest, EventKind, Identifier, SwarmEvent

MAX_EVENTS = 100_000
MAX_BYTES = 128 << 20
CHUNK_BYTES = 8 << 20


class RecoveryManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    format: Literal["swarmlab.private-checkpoint.v1"] = "swarmlab.private-checkpoint.v1"
    run_id: Identifier
    chunks: tuple[Digest, ...] = Field(min_length=1, max_length=MAX_EVENTS)
    event_count: Counter = Field(ge=1, le=MAX_EVENTS)
    barrier_seq: Counter
    history_sha256: Digest
    snapshot_sha256: Digest
    summary_sha256: Digest
    manifest_sha256: Digest

    @model_validator(mode="after")
    def _integrity(self) -> Self:
        if self.manifest_sha256 != canonical_sha256(
            self.model_dump(mode="json", exclude={"manifest_sha256"})
        ):
            raise ValueError("checkpoint manifest digest mismatch")
        return self


def _chunk(sha: str) -> Path:
    return Path("chunks") / (sha + ".ndjson.gz")


def _leftover(parent: int, name: str) -> bool:
    """A regular file under the exact temporary name of an interrupted write_atomic."""
    return re.fullmatch(r"\.bundle-[0-9a-f]{32}", name) is not None and stat.S_ISREG(
        os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
    )


def export_checkpoint(journal: RoundJournal, root: Path) -> RecoveryManifest:
    """Snapshot WAL rows and immutable blobs consistently, even mid-round."""
    if journal.in_transaction:
        raise ValueError("checkpoint requires a committed journal")
    files = RecoveryFiles(root)
    directory = confined(files.anchor, files.relative)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("checkpoint requires an owner-only directory")
    with directory_fd(files.anchor, files.relative) as parent:
        fcntl.flock(parent, fcntl.LOCK_EX)
        entries = os.listdir(parent)
        # A crash before the marker leaves only its temporary file, which stays as it is.
        if PRIVATE_MARKER not in entries and not all(_leftover(parent, e) for e in entries):
            raise ValueError("refusing to mix private and existing artifacts")
        previous = None
        if "manifest.json" in entries:
            previous = RecoveryManifest.model_validate_json(
                files.read(Path("manifest.json"), 2 << 20), strict=True
            )
        events, summary = _history(journal, previous)
        # The first file. A refused history leaves none.
        files.write(Path(PRIVATE_MARKER), journal.config.run_id.encode(), immutable=True)
        return _export(journal, files, previous, events, summary)


def _barrier(events: list[SwarmEvent] | tuple[SwarmEvent, ...]) -> SwarmEvent:
    return next(
        (e for e in reversed(events) if e.payload.get("phase") == "round_checkpoint"), events[0]
    )


def _snapshot_path(sha: str) -> Path:
    return Path("snapshots") / (sha + ".json.gz")


def _history(
    journal: RoundJournal, previous: RecoveryManifest | None
) -> tuple[tuple[SwarmEvent, ...], dict[str, Any]]:
    """Read one consistent snapshot. Refuse a damaged or rewound one."""
    with journal.transaction():
        events = journal.snapshot_events(max_events=MAX_EVENTS, max_bytes=MAX_BYTES)
        summary = journal.summary_in_transaction()
    if previous and (
        previous.run_id != journal.config.run_id or len(events) < previous.event_count
    ):
        raise ValueError("checkpoint would rewind published history")
    if not events:
        raise ValueError("checkpoint requires a journal with events")
    if any(e.seq != position for position, e in enumerate(events, 1)):
        raise ValueError("checkpoint requires consecutive events")
    return events, summary


def _export(
    journal: RoundJournal,
    files: RecoveryFiles,
    previous: RecoveryManifest | None,
    events: tuple[SwarmEvent, ...],
    summary: dict[str, Any],
) -> RecoveryManifest:
    history = hashlib.sha256()
    chunks: list[str] = []
    buf = bytearray()
    copied: set[str] = set()
    size = 0

    def flush() -> None:
        data = canonical_gzip(bytes(buf))
        sha = digest(data)
        files.write(_chunk(sha), data, immutable=True)
        chunks.append(sha)
        buf.clear()

    for position, e in enumerate(events, 1):
        line = canonical_json_bytes(e) + b"\n"
        history.update(line)
        if (
            previous
            and position == previous.event_count
            and history.hexdigest() != previous.history_sha256
        ):
            raise ValueError("checkpoint would fork published history")
        if len(line) > CHUNK_BYTES:
            raise ValueError("checkpoint event byte limit exceeded")
        if buf and len(buf) + len(line) > CHUNK_BYTES:
            flush()
        buf.extend(line)
        size += len(line)
        if e.kind is EventKind.LLM_TURN:
            sha = Turn.model_validate(e.payload).patch_sha256
            if sha not in copied:
                patch = journal.files.patch(sha)
                size += len(patch)
                files.put_patch(patch)
                copied.add(sha)
        if size > MAX_BYTES:
            raise ValueError("checkpoint byte limit exceeded")
    flush()
    barrier = _barrier(events)
    snapshot = canonical_gzip(canonical_json_bytes(barrier))
    snapshot_sha = digest(snapshot)
    files.write(_snapshot_path(snapshot_sha), snapshot, immutable=True)
    fields = {
        "format": "swarmlab.private-checkpoint.v1",
        "run_id": journal.config.run_id,
        "event_count": len(events),
        "chunks": chunks,
        "barrier_seq": barrier.seq,
        "history_sha256": history.hexdigest(),
        "snapshot_sha256": snapshot_sha,
        "summary_sha256": canonical_sha256(summary),
    }
    manifest = RecoveryManifest.model_validate(
        {**fields, "manifest_sha256": canonical_sha256(fields)}
    )
    raw = canonical_json_bytes(manifest)
    files.write(Path("manifests") / (manifest.manifest_sha256 + ".json"), raw, immutable=True)
    files.write(Path("manifest.json"), raw)
    return manifest


def _read(root: Path) -> tuple[RecoveryFiles, RecoveryManifest, list[SwarmEvent], int]:
    path = Path("manifest.json")
    pinned: str | None = None
    if root.name == "manifest.json":
        root = root.parent
    elif root.parent.name == "manifests" and re.fullmatch(r"[0-9a-f]{64}\.json", root.name):
        pinned = root.stem
        path = Path("manifests") / root.name
        root = root.parent.parent
    files = RecoveryFiles(root)
    raw = files.read(path, 2 << 20)
    m = RecoveryManifest.model_validate_json(raw, strict=True)
    if pinned is not None and pinned != m.manifest_sha256:
        raise ValueError("pinned manifest identity mismatch")
    if raw != canonical_json_bytes(m):
        raise ValueError("noncanonical manifest")
    events: list[SwarmEvent] = []
    history = hashlib.sha256()
    size = 0
    for sha in m.chunks:
        compressed = files.read(_chunk(sha), CHUNK_BYTES + 65536)
        if digest(compressed) != sha:
            raise ValueError("chunk digest mismatch")
        data = decode_gzip(compressed, min(CHUNK_BYTES, MAX_BYTES - size))
        history.update(data)
        size += len(data)
        if not data or not data.endswith(b"\n"):
            raise ValueError("incomplete event chunk")
        for line in data[:-1].split(b"\n"):
            if len(events) >= m.event_count:
                raise ValueError("too many events")
            e = SwarmEvent.model_validate_json(line, strict=True)
            if e.seq != len(events) + 1 or e.run_id != m.run_id or canonical_json_bytes(e) != line:
                raise ValueError("invalid event ordering, encoding or identity")
            events.append(e)
    if len(events) != m.event_count or history.hexdigest() != m.history_sha256:
        raise ValueError("incomplete or divergent journal")
    barrier = _barrier(events)
    snapshot = files.read(_snapshot_path(m.snapshot_sha256), CHUNK_BYTES + 65536)
    if (
        digest(snapshot) != m.snapshot_sha256
        or m.barrier_seq != barrier.seq
        or decode_gzip(snapshot, CHUNK_BYTES) != canonical_json_bytes(barrier)
    ):
        raise ValueError("checkpoint snapshot mismatch")
    return files, m, events, size


def _replay(
    files: RecoveryFiles,
    summary_sha256: str,
    events: list[SwarmEvent] | tuple[SwarmEvent, ...],
    size: int,
    journal: RoundJournal,
) -> None:
    def consume(offset: int) -> int:
        generated = journal.events_after(offset)
        if not generated or tuple(events[offset : offset + len(generated)]) != generated:
            raise ValueError("journal replay mismatch")
        return offset + len(generated)

    i = consume(0)
    patches: set[str] = set()
    while i < len(events):
        e = events[i]
        p = e.payload
        phase = p.get("phase")
        if e.kind is EventKind.LLM_TURN:
            t = Turn.model_validate(p)
            patch = files.patch(t.patch_sha256)
            if t.patch_sha256 not in patches:
                size += len(patch)
                patches.add(t.patch_sha256)
                if size > MAX_BYTES:
                    raise ValueError("checkpoint byte limit exceeded")
            journal.stage(t, patch)
        elif e.kind is EventKind.BOARD_POST or (
            e.kind is EventKind.RUN_LIFECYCLE and phase == "round_checkpoint"
        ):
            journal.seal()
        elif e.kind is EventKind.RUN_LIFECYCLE and phase == "turn_terminal" and e.agent_id:
            if not {"status", "cost_micro"} <= p.keys():
                raise ValueError("missing terminal outcome")
            journal.terminal(e.tick, e.agent_id, p["status"], p["cost_micro"])
        elif (
            e.kind is EventKind.RUN_LIFECYCLE
            and phase == "turn_reserved"
            and e.agent_id is not None
        ):
            if "ceiling_micro" not in p:
                raise ValueError("missing reservation ceiling")
            journal.reserve(e.tick, e.agent_id, p["ceiling_micro"])
        elif e.kind is EventKind.RUN_LIFECYCLE and phase == "paused_preemption":
            journal.pause(p["lost_backend_id"], p["reason"])
        elif e.kind is EventKind.RUN_LIFECYCLE and phase in (
            "sku_transition",
            "resumed_checkpoint",
        ):
            mixed = phase == "sku_transition"
            index = i + int(mixed)
            if (
                index >= len(events)
                or events[index].kind is not EventKind.RUN_LIFECYCLE
                or events[index].payload.get("phase") != "resumed_checkpoint"
            ):
                raise ValueError("missing resume event")
            rep = events[index].payload
            journal.replace(
                rep["replacement_backend_id"],
                rep["gpu_sku"],
                rep["resumed_from_manifest_sha256"],
                allow_mixed_sku=mixed,
            )
        else:
            raise ValueError("invalid replay operation")
        i = consume(i)
    if canonical_sha256(journal.summary()) != summary_sha256:
        raise ValueError("checkpoint summary mismatch")


def verify_local(journal: RoundJournal) -> dict[str, Any]:
    """Verify even sealed history and blobs before reporting local pending work."""
    with journal.transaction():
        events = journal.snapshot_events(max_events=MAX_EVENTS, max_bytes=MAX_BYTES)
        summary = journal.summary_in_transaction()
    with tempfile.TemporaryDirectory() as tmp:
        replay = RoundJournal(Path(tmp) / "journal", journal.config)
        try:
            size = sum(len(canonical_json_bytes(e)) + 1 for e in events)
            with replay.transaction():
                _replay(journal.files, canonical_sha256(summary), events, size, replay)
        finally:
            replay.close()
    return summary


def recover(
    bundle: Path, *, run_id: str | None = None, destination: Path | None = None
) -> dict[str, Any]:
    """Verify in disposable storage; publish the restored journal only on success."""
    files, m, events, size = _read(bundle)
    if run_id is not None and run_id != m.run_id:
        raise ValueError("requested run differs from checkpoint")
    if events[0].payload.get("phase") != "round_run_started":
        raise ValueError("missing run configuration")
    config = RunConfig.model_validate(events[0].payload.get("config"))
    parent = destination.parent if destination is not None else None
    if parent is not None:
        if ".." in parent.parts or any(
            p.is_symlink() for p in (parent, *parent.absolute().parents)
        ):
            raise ValueError("symlinked recovery destination")
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        staged = Path(tmp) / "journal"
        journal = RoundJournal(staged, config)
        try:
            with journal.transaction():
                _replay(files, m.summary_sha256, events, size, journal)
            result = journal.summary()
        finally:
            journal.close()
        if destination is not None:
            if destination.exists() or destination.is_symlink():
                raise ValueError("refusing to overwrite existing journal")
            with directory_fd(destination.parent, Path()) as fd:
                os.rename(staged, destination.name, dst_dir_fd=fd)
                os.fsync(fd)
    return {
        **result,
        "manifest_sha256": m.manifest_sha256,
        "events_verified": len(events),
        "oracle": "file_sha256_v1",
    }
