"""Deterministic gzip chunk and keyframe flusher for DVR telemetry bundles.

Bundle layout under ``<out>/runs/<run_id>/``::

    chunks/000001.ndjson.gz     canonical-JSON SwarmEvents, one per line
    keyframes/000001.json.gz    folded DVR state at the last event of chunk 1
    manifest.json               written LAST, binds every chunk/keyframe SHA-256

Guarantees:

- **Fail-closed scrubbing.** Every event passes through
  :func:`project_event_for_export` before it is written, and the projected
  event plus every keyframe string are re-scanned; any remaining hit raises
  :class:`TelemetryLeakError` before the manifest is written.
- **Byte-identical output.** Events and keyframes are serialized as canonical
  JSON and compressed with ``gzip.compress(..., mtime=0)``, so flushing the same
  events twice yields identical bytes and identical manifest digests.
- **Manifest last.** Any previous manifest is removed first and the new one is
  only written after every chunk and keyframe is durable, so a reader that sees
  a manifest sees a complete bundle.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from swarmlab.contracts.hashing import canonical_json, canonical_json_bytes
from swarmlab.telemetry.schema import (
    BOARD_TAIL_LIMIT,
    ChunkRef,
    DetailLevel,
    EventKind,
    KeyframeRef,
    KeyframeSnapshot,
    RunManifest,
    SourceRuntime,
    SwarmEvent,
)
from swarmlab.telemetry.scrubber import (
    event_leak_count,
    find_leaks,
    project_event_for_export,
)

__all__ = [
    "DEFAULT_MAX_EVENTS_PER_CHUNK",
    "MANIFEST_NAME",
    "BundleVerificationError",
    "TelemetryLeakError",
    "VerifiedBundle",
    "bundle_run_dir",
    "flush_bundle",
    "fold_keyframe",
    "load_and_verify_bundle",
]

DEFAULT_MAX_EVENTS_PER_CHUNK = 5000
MANIFEST_NAME = "manifest.json"
_STALE_ARTIFACT = re.compile(r"^[0-9]{6}\.(?:ndjson|json)\.gz$")


class TelemetryLeakError(ValueError):
    """Raised when scrubbed output still contains sensitive content."""


class BundleVerificationError(ValueError):
    """Raised when a bundle on disk fails digest, schema, or ordering checks."""


@dataclass(frozen=True)
class VerifiedBundle:
    """A bundle whose manifest, chunk/keyframe digests, and event hashes all verified."""

    manifest: RunManifest
    events: tuple[SwarmEvent, ...]
    keyframes: tuple[KeyframeSnapshot, ...]


def bundle_run_dir(bundle_dir: Path | str, run_id: str) -> Path:
    """Directory that holds ``run_id``'s chunks, keyframes, and manifest."""
    return Path(bundle_dir) / "runs" / run_id


def _gzip(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=9, mtime=0)


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def _iter_strings(value: object) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in cast("Mapping[object, object]", value).items():
            yield str(key)
            yield from _iter_strings(item)
    elif isinstance(value, list | tuple):
        for item in cast("Sequence[object]", value):
            yield from _iter_strings(item)


def _empty_state() -> dict[str, Any]:
    return {"vms": {}, "cohorts": {}, "frontier": {}, "board_tail": [], "run_state": {}}


def _fold(state: dict[str, Any], event: SwarmEvent) -> None:
    vms = cast("dict[str, dict[str, Any]]", state["vms"])
    cohorts = cast("dict[str, dict[str, Any]]", state["cohorts"])
    frontier = cast("dict[str, dict[str, Any]]", state["frontier"])
    board_tail = cast("list[dict[str, Any]]", state["board_tail"])
    run_state = cast("dict[str, Any]", state["run_state"])
    payload = event.payload
    if event.cohort is not None:
        entry = cohorts.setdefault(event.cohort, {"events": 0, "agents": []})
        entry["events"] = int(entry["events"]) + 1
        entry["last_tick"] = event.tick
        agents = cast("list[str]", entry["agents"])
        if event.agent_id is not None and event.agent_id not in agents:
            agents.append(event.agent_id)
            agents.sort()
    if event.kind is EventKind.VM_LIFECYCLE and event.vm_id is not None:
        vms[event.vm_id] = {
            "state": payload.get("state"),
            "node_id": event.node_id,
            "agent_id": event.agent_id,
            "cohort": event.cohort,
            "model_id": event.model_id,
            "tick": event.tick,
            "seq": event.seq,
        }
    elif event.kind is EventKind.FRONTIER_UPDATE:
        problem = payload.get("problem_id")
        key = problem if isinstance(problem, str) and problem else "default"
        frontier[key] = {**payload, "tick": event.tick, "seq": event.seq}
    elif event.kind is EventKind.BOARD_POST:
        board_tail.append(
            {**payload, "agent_id": event.agent_id, "tick": event.tick, "seq": event.seq}
        )
        del board_tail[:-BOARD_TAIL_LIMIT]
    elif event.kind is EventKind.RUN_LIFECYCLE:
        run_state.update(payload)
        run_state["tick"] = event.tick
        run_state["seq"] = event.seq


def fold_keyframe(
    run_id: str, index: int, events: Iterable[SwarmEvent], state: dict[str, Any] | None = None
) -> tuple[KeyframeSnapshot, dict[str, Any]]:
    """Fold ``events`` into DVR state and snapshot it at the last event.

    ``state`` carries the fold forward across chunks; the updated state is
    returned alongside the snapshot.
    """
    current = state if state is not None else _empty_state()
    last: SwarmEvent | None = None
    for event in events:
        _fold(current, event)
        last = event
    if last is None:
        raise ValueError("cannot snapshot a keyframe without events")
    # Round-trip through canonical JSON so the snapshot owns an independent copy.
    frozen = cast("dict[str, Any]", json.loads(canonical_json(current)))
    snapshot = KeyframeSnapshot(
        run_id=run_id,
        index=index,
        tick=last.tick,
        seq=last.seq,
        vms=frozen["vms"],
        cohorts=frozen["cohorts"],
        frontier=frozen["frontier"],
        board_tail=tuple(frozen["board_tail"]),
        run_state=frozen["run_state"],
    )
    return snapshot, current


def _clear_previous(run_dir: Path) -> None:
    manifest = run_dir / MANIFEST_NAME
    if manifest.is_symlink() or manifest.exists():
        manifest.unlink()
    for sub in ("chunks", "keyframes"):
        directory = run_dir / sub
        if directory.is_symlink():
            raise BundleVerificationError(f"refusing to write through symlinked {sub}/")
        if not directory.is_dir():
            continue
        for child in directory.iterdir():
            if child.is_file() and _STALE_ARTIFACT.match(child.name):
                child.unlink()


def flush_bundle(
    events: Iterable[SwarmEvent],
    out_dir: Path | str,
    run_id: str,
    *,
    detail_level: DetailLevel | str = DetailLevel.SUMMARY_ONLY,
    source_runtime: SourceRuntime | str = SourceRuntime.SWARMLAB_FIRECRACKER,
    max_events_per_chunk: int = DEFAULT_MAX_EVENTS_PER_CHUNK,
    extra_secrets: Sequence[str] = (),
    openswarm_attestation_note: str | None = None,
) -> RunManifest:
    """Scrub, chunk, keyframe, and write a deterministic bundle; return its manifest."""
    if max_events_per_chunk < 1:
        raise ValueError("max_events_per_chunk must be >= 1")
    level = DetailLevel(detail_level)
    runtime = SourceRuntime(source_runtime)
    secrets = tuple(extra_secrets)

    projected: list[SwarmEvent] = []
    previous_seq = 0
    for event in events:
        if event.run_id != run_id:
            raise ValueError(f"event seq {event.seq} belongs to a different run")
        if event.seq <= previous_seq:
            raise ValueError("events must be supplied in strictly increasing seq order")
        previous_seq = event.seq
        public = project_event_for_export(event, level, secrets)
        if event_leak_count(public, secrets):
            raise TelemetryLeakError(f"event seq {event.seq} still leaks after scrubbing")
        projected.append(public)

    run_dir = bundle_run_dir(out_dir, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    _clear_previous(run_dir)

    chunk_refs: list[ChunkRef] = []
    keyframe_refs: list[KeyframeRef] = []
    state: dict[str, Any] | None = None
    for index, start in enumerate(range(0, len(projected), max_events_per_chunk), 1):
        batch = projected[start : start + max_events_per_chunk]
        body = "".join(canonical_json(item.model_dump(mode="json")) + "\n" for item in batch)
        chunk_bytes = _gzip(body.encode("utf-8"))
        chunk_path = f"chunks/{index:06d}.ndjson.gz"
        _write_atomic(run_dir / chunk_path, chunk_bytes)
        chunk_refs.append(
            ChunkRef(
                index=index,
                path=chunk_path,
                first_seq=batch[0].seq,
                last_seq=batch[-1].seq,
                first_tick=min(item.tick for item in batch),
                last_tick=max(item.tick for item in batch),
                event_count=len(batch),
                sha256=hashlib.sha256(chunk_bytes).hexdigest(),
                bytes=len(chunk_bytes),
            )
        )

        snapshot, state = fold_keyframe(run_id, index, batch, state)
        snapshot_json = snapshot.model_dump(mode="json")
        if any(find_leaks(text, secrets) for text in _iter_strings(snapshot_json)):
            raise TelemetryLeakError(f"keyframe {index} leaks after scrubbing")
        keyframe_bytes = _gzip(canonical_json_bytes(snapshot_json))
        keyframe_path = f"keyframes/{index:06d}.json.gz"
        _write_atomic(run_dir / keyframe_path, keyframe_bytes)
        keyframe_refs.append(
            KeyframeRef(
                index=index,
                path=keyframe_path,
                tick=snapshot.tick,
                seq=snapshot.seq,
                sha256=hashlib.sha256(keyframe_bytes).hexdigest(),
                bytes=len(keyframe_bytes),
            )
        )

    manifest = RunManifest.build(
        run_id=run_id,
        detail_level=level,
        source_runtime=runtime,
        event_count=len(projected),
        chunks=tuple(chunk_refs),
        keyframes=tuple(keyframe_refs),
        openswarm_attestation_note=openswarm_attestation_note,
    )
    manifest_bytes = (
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    _write_atomic(run_dir / MANIFEST_NAME, manifest_bytes)
    return manifest


def _read_regular(run_dir: Path, relative: str) -> bytes:
    path = run_dir / relative
    if path.is_symlink() or not path.is_file():
        raise BundleVerificationError(f"missing or non-regular bundle file: {relative}")
    return path.read_bytes()


def _decompress(data: bytes, relative: str) -> bytes:
    try:
        return gzip.decompress(data)
    except (OSError, EOFError) as exc:
        raise BundleVerificationError(f"{relative} is not valid gzip") from exc


def load_and_verify_bundle(bundle_dir: Path | str, run_id: str) -> VerifiedBundle:
    """Load ``run_id``'s bundle and verify every digest, event hash, and ordering rule."""
    run_dir = bundle_run_dir(bundle_dir, run_id)
    try:
        manifest = RunManifest.model_validate_json(_read_regular(run_dir, MANIFEST_NAME))
    except ValueError as exc:
        if isinstance(exc, BundleVerificationError):
            raise
        raise BundleVerificationError(f"invalid manifest: {exc}") from exc
    if manifest.run_id != run_id:
        raise BundleVerificationError("manifest run_id does not match the requested run")

    events: list[SwarmEvent] = []
    previous_seq = 0
    for ref in manifest.chunks:
        data = _read_regular(run_dir, ref.path)
        if len(data) != ref.bytes or hashlib.sha256(data).hexdigest() != ref.sha256:
            raise BundleVerificationError(f"{ref.path} digest mismatch")
        lines = _decompress(data, ref.path).decode("utf-8").splitlines()
        if len(lines) != ref.event_count:
            raise BundleVerificationError(f"{ref.path} event count mismatch")
        for line in lines:
            try:
                event = SwarmEvent.model_validate_json(line)
            except ValueError as exc:
                raise BundleVerificationError(f"{ref.path} has an invalid event: {exc}") from exc
            if event.run_id != run_id:
                raise BundleVerificationError(f"{ref.path} contains a foreign run event")
            if event.seq <= previous_seq or not ref.first_seq <= event.seq <= ref.last_seq:
                raise BundleVerificationError(f"{ref.path} breaks seq ordering")
            if canonical_json(event.model_dump(mode="json")) != line:
                raise BundleVerificationError(f"{ref.path} has a non-canonical event line")
            if event_leak_count(event):
                raise BundleVerificationError(f"{ref.path} contains unscrubbed content")
            previous_seq = event.seq
            events.append(event)

    keyframes: list[KeyframeSnapshot] = []
    for kref in manifest.keyframes:
        data = _read_regular(run_dir, kref.path)
        if len(data) != kref.bytes or hashlib.sha256(data).hexdigest() != kref.sha256:
            raise BundleVerificationError(f"{kref.path} digest mismatch")
        try:
            snapshot = KeyframeSnapshot.model_validate_json(_decompress(data, kref.path))
        except ValueError as exc:
            if isinstance(exc, BundleVerificationError):
                raise
            raise BundleVerificationError(f"{kref.path} is invalid: {exc}") from exc
        if (snapshot.run_id, snapshot.tick, snapshot.seq, snapshot.index) != (
            run_id,
            kref.tick,
            kref.seq,
            kref.index,
        ):
            raise BundleVerificationError(f"{kref.path} does not match its manifest entry")
        keyframes.append(snapshot)

    return VerifiedBundle(manifest=manifest, events=tuple(events), keyframes=tuple(keyframes))
