"""Deterministic gzip chunk and keyframe flusher for DVR telemetry bundles.

Bundle layout under ``<out>/runs/<run_id>/``::

    chunks/000001-<sha256>.ndjson.gz     canonical-JSON SwarmEvents, one per line
    keyframes/000001-<sha256>.json.gz    folded DVR state at the last event of chunk 1
    manifest.json               written LAST, binds every chunk/keyframe SHA-256

Guarantees:

- **Fail-closed scrubbing.** Every event passes through
  :func:`project_event_for_export` before it is written, and the projected
  event plus every keyframe string are re-scanned; any remaining hit raises
  :class:`TelemetryLeakError` before the manifest is written.
- **Byte-identical output.** Events and keyframes are serialized as canonical
  JSON and framed with a fixed 10-byte gzip header (MTIME=0, FLG=0, XFL=2,
  OS=255), so flushing the same events twice yields identical bytes and
  identical manifest digests across Python versions and operating systems.
- **Manifest last.** Replace the old manifest only after writing the new immutable
  artifacts. Readers take a shared generation lock until their snapshot is complete.
"""

from __future__ import annotations

import bisect
import fcntl
import hashlib
import io
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from pydantic import ValidationError

from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.contracts.hashing import canonical_json, canonical_json_bytes
from swarmlab.telemetry.artifacts import BundleVerificationError
from swarmlab.telemetry.artifacts import canonical_gzip as _gzip
from swarmlab.telemetry.artifacts import decode_gzip as _decompress
from swarmlab.telemetry.artifacts import write_atomic as _write_atomic
from swarmlab.telemetry.checkpoint import PRIVATE_MARKER
from swarmlab.telemetry.limits import (
    confined,
    directory_fd,
    read_artifact,
    validation_message,
)
from swarmlab.telemetry.schema import (
    BOARD_TAIL_LIMIT,
    RUN_ID_PATTERN,
    ChunkRef,
    DetailLevel,
    EventKind,
    KeyframeRef,
    KeyframeSnapshot,
    RunManifest,
    SourceRuntime,
    SwarmEvent,
    check_attestation,
)
from swarmlab.telemetry.scrubber import (
    TelemetryScrubError,
    event_leak_count,
    find_leaks,
    project_event_for_export,
    summary_id,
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
MAX_MANIFEST_BYTES = 2 << 20
MAX_COMPRESSED_CHUNK_BYTES = 8 << 20
MAX_DECOMPRESSED_CHUNK_BYTES = 16 << 20
MAX_KEYFRAME_BYTES = 4 << 20
MAX_VERIFIED_EVENTS = 50000
MAX_BUNDLE_BYTES = 64 << 20
MAX_STRING_DEPTH = 64
MAX_KEYFRAME_VMS = MAX_VERIFIED_EVENTS
MAX_KEYFRAME_COHORTS = 1024
MAX_KEYFRAME_FRONTIER = MAX_VERIFIED_EVENTS
MAX_STALE_ARTIFACTS = 100_000

_STALE_ARTIFACT = re.compile(r"^[0-9]{6}(?:-[a-f0-9]{64})?\.(?:ndjson|json)\.gz$")


class TelemetryLeakError(ValueError):
    """Raised when scrubbed output still contains sensitive content."""


@dataclass(frozen=True)
class VerifiedBundle:
    """A bundle whose manifest, chunk/keyframe digests, and event hashes all verified."""

    artifacts: Mapping[str, bytes]
    manifest: RunManifest
    events: tuple[SwarmEvent, ...]
    keyframes: tuple[KeyframeSnapshot, ...]


def bundle_run_dir(bundle_dir: Path | str, run_id: str) -> Path:
    """Directory that holds ``run_id``'s chunks, keyframes, and manifest."""
    if not re.fullmatch(RUN_ID_PATTERN, run_id) or ".." in run_id or find_leaks(run_id):
        raise BundleVerificationError("invalid run_id")
    return _safe(Path(bundle_dir), Path("runs") / run_id)


def _safe(root: Path, relative: Path) -> Path:
    try:
        return confined(root, relative)
    except ValueError as exc:
        raise BundleVerificationError(str(exc)) from None


def _iter_strings(value: object, _depth: int = 0) -> Iterable[str]:
    if _depth > MAX_STRING_DEPTH:
        raise ValueError("payload nesting depth exceeded")
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in cast("Mapping[object, object]", value).items():
            yield str(key)
            yield from _iter_strings(item, _depth + 1)
    elif isinstance(value, list | tuple):
        for item in cast("Sequence[object]", value):
            yield from _iter_strings(item, _depth + 1)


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
        if event.cohort not in cohorts and len(cohorts) >= MAX_KEYFRAME_COHORTS:
            raise ValueError("keyframe cohort cardinality limit exceeded")
        entry = cohorts.setdefault(event.cohort, {"events": 0, "agents": []})
        entry["events"] = int(entry["events"]) + 1
        entry["last_tick"] = event.tick
        agents = cast("list[str]", entry["agents"])
        if event.agent_id is not None:
            pos = bisect.bisect_left(agents, event.agent_id)
            if pos == len(agents) or agents[pos] != event.agent_id:
                if len(agents) >= MAX_KEYFRAME_VMS:
                    raise ValueError("keyframe cohort agent cardinality limit exceeded")
                agents.insert(pos, event.agent_id)
    if event.kind is EventKind.VM_LIFECYCLE and event.vm_id is not None:
        if event.vm_id not in vms and len(vms) >= MAX_KEYFRAME_VMS:
            raise ValueError("keyframe vm cardinality limit exceeded")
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
        if key not in frontier and len(frontier) >= MAX_KEYFRAME_FRONTIER:
            raise ValueError("keyframe frontier cardinality limit exceeded")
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
    if type(index) is not int or not 1 <= index <= MAX_VERIFIED_EVENTS:
        raise ValueError("keyframe index out of bounds")
    current = state if state is not None else _empty_state()
    last: SwarmEvent | None = None
    for count, event in enumerate(events, 1):
        if count > MAX_VERIFIED_EVENTS:
            raise ValueError("keyframe event budget exceeded")
        _fold(current, event)
        last = event
    if last is None:
        raise ValueError("cannot snapshot a keyframe without events")
    # Round-trip through canonical JSON so the snapshot owns an independent copy.
    frozen = cast("dict[str, Any]", loads_strict_json(canonical_json(current)))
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


def _has_entry(parent_fd: int, name: str) -> bool:
    try:
        os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        return True
    except FileNotFoundError:
        return False


def _clear_previous(root: Path, run: Path, keep: set[str]) -> None:
    """Remove superseded chunk/keyframe files after manifest publication.

    Runs only after the new manifest is atomically published, so raising on
    ``MAX_STALE_ARTIFACTS`` signals a post-publish cleanup error without losing
    or rolling back the newly published bundle.
    """
    for sub in ("chunks", "keyframes"):
        if not _safe(root, run / sub).exists():
            continue
        with directory_fd(root, run / sub) as parent:
            stale: list[str] = []
            seen = 0
            with os.scandir(parent) as entries:
                for entry in entries:
                    seen += 1
                    if seen > MAX_STALE_ARTIFACTS:
                        raise BundleVerificationError("stale artifact directory limit exceeded")
                    name = entry.name
                    if _STALE_ARTIFACT.fullmatch(name) and f"{sub}/{name}" not in keep:
                        stale.append(name)
            for name in stale:
                os.unlink(name, dir_fd=parent)


def _artifact_exists(root: Path, relative: Path) -> bool:
    try:
        with directory_fd(root, relative.parent) as parent:
            os.stat(relative.name, dir_fd=parent, follow_symlinks=False)
            return True
    except FileNotFoundError:
        return False


def _read_manifest_state(root: Path, run: Path) -> tuple[str, bytes | None]:
    try:
        with directory_fd(root, run) as parent:
            try:
                os.stat(MANIFEST_NAME, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                return ("absent", None)
        return ("present", read_artifact(root, run / MANIFEST_NAME, MAX_MANIFEST_BYTES))
    except (OSError, ValueError):
        return ("unknown", None)


def _manifest_artifact_paths(manifest_bytes: bytes | None) -> frozenset[str]:
    if manifest_bytes is None:
        return frozenset()
    try:
        loads_strict_json(manifest_bytes.decode("utf-8"))
        manifest = RunManifest.model_validate_json(manifest_bytes, strict=True)
    except (UnicodeDecodeError, ValueError, ValidationError):
        return frozenset()
    return frozenset(ref.path for ref in (*manifest.chunks, *manifest.keyframes))


def _cleanup_created(
    root: Path,
    run: Path,
    created: Sequence[str],
    *,
    protected: frozenset[str] = frozenset(),
) -> None:
    for relative in created:
        if relative in protected:
            continue
        rel_path = run / relative
        with suppress(OSError, ValueError), directory_fd(root, rel_path.parent) as parent:
            os.unlink(rel_path.name, dir_fd=parent)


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
    level = DetailLevel(detail_level)
    public_id = summary_id("run_id", run_id) if level is DetailLevel.SUMMARY_ONLY else run_id
    bundle_run_dir(out_dir, run_id)
    run_dir = bundle_run_dir(out_dir, public_id)
    root = Path(out_dir)
    if (
        type(max_events_per_chunk) is not int
        or not 1 <= max_events_per_chunk <= MAX_VERIFIED_EVENTS
    ):
        raise ValueError("max_events_per_chunk must be an int between 1 and MAX_VERIFIED_EVENTS")
    if isinstance(extra_secrets, str | bytes):
        raise ValueError("extra_secrets must be a sequence of strings")
    runtime = SourceRuntime(source_runtime)
    secrets = tuple(extra_secrets)

    if find_leaks(run_id, secrets):
        raise TelemetryLeakError("sensitive run_id")
    check_attestation(runtime, openswarm_attestation_note)
    if openswarm_attestation_note and find_leaks(openswarm_attestation_note, secrets):
        raise TelemetryLeakError("sensitive attestation note")
    projected_size = 0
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
        projected_size += len(canonical_json_bytes(public.model_dump(mode="json"))) + 1
        if projected_size > MAX_BUNDLE_BYTES:
            raise ValueError("bundle byte budget exceeded")
        if len(projected) >= MAX_VERIFIED_EVENTS:
            raise ValueError("bundle event budget exceeded")
        projected.append(public)

    for sub in ("chunks", "keyframes", MANIFEST_NAME):
        _safe(root, (run_dir / sub).relative_to(root))
    run = run_dir.relative_to(root)
    with directory_fd(root, run, create=True) as parent:
        fcntl.flock(parent, fcntl.LOCK_EX)
        if _has_entry(parent, PRIVATE_MARKER):
            raise BundleVerificationError("refusing to publish into a private checkpoint directory")
        return _write_generation(
            root,
            run,
            public_id,
            projected,
            level,
            runtime,
            max_events_per_chunk,
            secrets,
            openswarm_attestation_note,
        )


def _write_generation(
    root: Path,
    run: Path,
    run_id: str,
    projected: list[SwarmEvent],
    level: DetailLevel,
    runtime: SourceRuntime,
    max_events_per_chunk: int,
    secrets: Sequence[str],
    openswarm_attestation_note: str | None,
) -> RunManifest:
    budget = MAX_BUNDLE_BYTES
    chunk_refs: list[ChunkRef] = []
    keyframe_refs: list[KeyframeRef] = []
    created: list[str] = []
    state: dict[str, Any] | None = None
    manifest_attempted = False
    prior_manifest = _read_manifest_state(root, run)
    prior_artifacts = _manifest_artifact_paths(prior_manifest[1])
    manifest_bytes: bytes | None = None
    try:
        for index, start in enumerate(range(0, len(projected), max_events_per_chunk), 1):
            batch = projected[start : start + max_events_per_chunk]
            body = "".join(canonical_json(item.model_dump(mode="json")) + "\n" for item in batch)
            raw = body.encode("utf-8")
            if len(raw) > MAX_DECOMPRESSED_CHUNK_BYTES:
                raise ValueError("chunk byte budget exceeded")
            chunk_bytes = _gzip(raw)
            budget -= len(raw) + len(chunk_bytes)
            if len(chunk_bytes) > MAX_COMPRESSED_CHUNK_BYTES or budget < 0:
                raise ValueError("bundle byte budget exceeded")
            chunk_path = f"chunks/{index:06d}-{hashlib.sha256(chunk_bytes).hexdigest()}.ndjson.gz"
            existed = _artifact_exists(root, run / chunk_path)
            if not existed and chunk_path not in prior_artifacts:
                created.append(chunk_path)
            _write_atomic(root, run / chunk_path, chunk_bytes)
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
            raw = canonical_json_bytes(snapshot_json)
            if len(raw) > MAX_KEYFRAME_BYTES:
                raise ValueError("keyframe byte budget exceeded")
            keyframe_bytes = _gzip(raw)
            budget -= len(raw) + len(keyframe_bytes)
            if len(keyframe_bytes) > MAX_COMPRESSED_CHUNK_BYTES or budget < 0:
                raise ValueError("bundle byte budget exceeded")
            keyframe_path = (
                f"keyframes/{index:06d}-{hashlib.sha256(keyframe_bytes).hexdigest()}.json.gz"
            )
            existed = _artifact_exists(root, run / keyframe_path)
            if not existed and keyframe_path not in prior_artifacts:
                created.append(keyframe_path)
            _write_atomic(root, run / keyframe_path, keyframe_bytes)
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
        manifest_bytes = _manifest_bytes(manifest)
        if len(manifest_bytes) > min(MAX_MANIFEST_BYTES, budget):
            raise ValueError("manifest byte budget exceeded")
        manifest_attempted = True
        _write_atomic(root, run / MANIFEST_NAME, manifest_bytes)
    except BaseException:
        if not manifest_attempted:
            _cleanup_created(root, run, created, protected=prior_artifacts)
        elif prior_manifest[0] != "unknown":
            current_manifest = _read_manifest_state(root, run)
            if current_manifest == prior_manifest and current_manifest != (
                "present",
                manifest_bytes,
            ):
                _cleanup_created(root, run, created, protected=prior_artifacts)
        raise
    # Runs post-publish: exceeding MAX_STALE_ARTIFACTS raises a cleanup error
    # without rolling back or losing the newly published bundle.
    _clear_previous(root, run, {ref.path for ref in (*chunk_refs, *keyframe_refs)})
    return manifest


def _manifest_bytes(manifest: RunManifest) -> bytes:
    return (json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _read_regular(root: Path, path: Path, limit: int) -> bytes:
    try:
        return read_artifact(root, path.relative_to(root), limit)
    except ValueError as exc:
        raise BundleVerificationError(str(exc)) from None


def load_and_verify_bundle(bundle_dir: Path | str, run_id: str) -> VerifiedBundle:
    root = Path(bundle_dir)
    run_dir = bundle_run_dir(root, run_id)
    try:
        with directory_fd(root, run_dir.relative_to(root)) as parent:
            fcntl.flock(parent, fcntl.LOCK_SH)
            if _has_entry(parent, PRIVATE_MARKER):
                raise BundleVerificationError("private checkpoint is not a public DVR bundle")
            return _verify(root, run_dir, run_id)
    except OSError:
        raise BundleVerificationError("missing or inaccessible bundle") from None


def _verify(root: Path, run_dir: Path, run_id: str) -> VerifiedBundle:
    artifacts = {MANIFEST_NAME: _read_regular(root, run_dir / MANIFEST_NAME, MAX_MANIFEST_BYTES)}
    try:
        loads_strict_json(artifacts[MANIFEST_NAME].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise BundleVerificationError("invalid manifest") from None
    try:
        manifest = RunManifest.model_validate_json(artifacts[MANIFEST_NAME], strict=True)
    except ValidationError as exc:
        raise BundleVerificationError(validation_message("manifest", exc)) from None
    if artifacts[MANIFEST_NAME] != _manifest_bytes(manifest):
        raise BundleVerificationError("non-canonical manifest")
    if manifest.run_id != run_id or len(manifest.chunks) != len(manifest.keyframes):
        raise BundleVerificationError("manifest run or keyframe count mismatch")
    if manifest.event_count > MAX_VERIFIED_EVENTS:
        raise BundleVerificationError("bundle event budget exceeded")
    if manifest.detail_level is DetailLevel.SUMMARY_ONLY:
        try:
            summary_id("run_id", run_id, verify=True)
        except TelemetryScrubError:
            raise BundleVerificationError("unscrubbed summary identifier") from None
    events: list[SwarmEvent] = []
    keyframes: list[KeyframeSnapshot] = []
    state = _empty_state()
    budget = MAX_BUNDLE_BYTES - len(artifacts[MANIFEST_NAME])
    for ref, kref in zip(manifest.chunks, manifest.keyframes, strict=True):
        bodies: list[bytes] = []
        for item, directory, suffix, limit in (
            (ref, "chunks", "ndjson", MAX_DECOMPRESSED_CHUNK_BYTES),
            (kref, "keyframes", "json", MAX_KEYFRAME_BYTES),
        ):
            if budget < 0:
                raise BundleVerificationError("bundle byte budget exceeded")
            expected = f"{directory}/{item.index:06d}-{item.sha256}.{suffix}.gz"
            if item.path != expected:
                raise BundleVerificationError("artifact path digest mismatch")
            data = _read_regular(root, run_dir / expected, min(MAX_COMPRESSED_CHUNK_BYTES, budget))
            if len(data) != item.bytes or hashlib.sha256(data).hexdigest() != item.sha256:
                raise BundleVerificationError("artifact digest mismatch")
            artifacts[expected] = data
            budget -= len(data)
            if budget < 0:
                raise BundleVerificationError("bundle byte budget exceeded")
            raw = _decompress(data, min(limit, budget))
            budget -= len(raw)
            bodies.append(raw)
        batch: list[SwarmEvent] = []
        for index, line in enumerate(io.BytesIO(bodies[0]), 1):
            if index > ref.event_count or len(events) >= MAX_VERIFIED_EVENTS:
                raise BundleVerificationError("bundle event budget exceeded")
            try:
                loads_strict_json(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise BundleVerificationError(f"invalid event at record {index}") from None
            try:
                event = SwarmEvent.model_validate_json(line, strict=True)
            except ValidationError as exc:
                raise BundleVerificationError(validation_message("event", exc, index)) from None
            try:
                projected = project_event_for_export(event, manifest.detail_level, verify=True)
            except TelemetryScrubError:
                raise BundleVerificationError("unscrubbed or disallowed event content") from None
            if event_leak_count(event) or projected != event:
                raise BundleVerificationError("unscrubbed or disallowed event content")
            if line != canonical_json_bytes(event.model_dump(mode="json")) + b"\n":
                raise BundleVerificationError("non-canonical event")
            if event.run_id != run_id or (events and event.seq <= events[-1].seq):
                raise BundleVerificationError("event run or order mismatch")
            events.append(event)
            batch.append(event)
        if not batch or (
            len(batch),
            batch[0].seq,
            batch[-1].seq,
            min(e.tick for e in batch),
            max(e.tick for e in batch),
        ) != (ref.event_count, ref.first_seq, ref.last_seq, ref.first_tick, ref.last_tick):
            raise BundleVerificationError("chunk metadata mismatch")
        try:
            loads_strict_json(bodies[1].decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise BundleVerificationError("invalid keyframe JSON") from None
        try:
            snapshot, state = fold_keyframe(run_id, ref.index, batch, state)
        except ValueError as exc:
            raise BundleVerificationError(str(exc)) from None
        fields = snapshot.model_dump(mode="json")
        if (
            (snapshot.seq, snapshot.tick) != (kref.seq, kref.tick)
            or canonical_json_bytes(fields) != bodies[1]
            or any(find_leaks(t) for t in _iter_strings(fields))
        ):
            raise BundleVerificationError("keyframe does not match folded state")
        keyframes.append(snapshot)
    if len(events) != manifest.event_count or len(keyframes) != len(manifest.keyframes):
        raise BundleVerificationError("manifest event or keyframe count mismatch")
    return VerifiedBundle(MappingProxyType(artifacts), manifest, tuple(events), tuple(keyframes))
