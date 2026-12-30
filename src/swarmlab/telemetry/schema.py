"""Frozen SwarmEvent v1 telemetry contracts.

Every event carries ``event_sha256``: the canonical SHA-256
(:func:`swarmlab.contracts.hashing.canonical_sha256`) of the event with the
``event_sha256`` field itself excluded. Construction validates the digest, so
an event whose payload or envelope was edited after hashing cannot be built.
Use :func:`build_event` to mint a new event with a correct digest.

Bundle manifests carry ``manifest_sha256`` computed the same way over the
manifest minus its own digest field.

This module is pure: no subprocesses, no network I/O, no filesystem access.
"""

from __future__ import annotations

import hashlib
import re
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.telemetry._support_bounded import MAX_FILE_BYTES, MAX_INT64, check_tree

__all__ = [
    "BOARD_TAIL_LIMIT",
    "CHUNK_PATH_PATTERN",
    "KEYFRAME_PATH_PATTERN",
    "RUN_ID_PATTERN",
    "SCHEMA_VERSION",
    "ChunkRef",
    "DetailLevel",
    "EventKind",
    "KeyframeRef",
    "KeyframeSnapshot",
    "RunManifest",
    "SourceRuntime",
    "SwarmEvent",
    "build_event",
    "compute_event_sha256",
    "compute_manifest_sha256",
]

OPENSWARM_ATTESTATION_NOTE = (
    "Imported from an OpenSwarm public run export for DVR playback only. Public "
    "exports are not OpenSwarm Witness replay evidence and do not substitute for "
    "Witness verification; no SwarmLab oracle credit is derived from them."
)


def check_attestation(runtime: SourceRuntime, note: str | None) -> None:
    expected = OPENSWARM_ATTESTATION_NOTE if runtime is SourceRuntime.OPENSWARM_NATIVE else None
    if note != expected:
        raise ValueError("invalid OpenSwarm attestation")


SCHEMA_VERSION = 1
PRIVATE_JOURNAL_NODE = "swarmlab.private-round-journal.v1"
# Run identifiers become object-store path segments, so they are restricted to a
# conservative path-safe alphabet with no separators or dot-only names.
RUN_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
CHUNK_PATH_PATTERN = r"^chunks/[0-9]{6}-[0-9a-f]{64}\.ndjson\.gz$"
KEYFRAME_PATH_PATTERN = r"^keyframes/[0-9]{6}-[0-9a-f]{64}\.json\.gz$"
BOARD_TAIL_LIMIT = 32

# Generous ceilings: a private journal event may hold a whole 8 MiB workspace.
MAX_PAYLOAD_DEPTH = 128
MAX_PAYLOAD_NODES = 4 << 20
MAX_PAYLOAD_CHARS = 64 << 20
MAX_IDENTITY_CHARS = 1024
MAX_MANIFEST_REFS = 100_000
MAX_ROUND_AGENTS = 4096

_SHA256_PATTERN = r"^[0-9a-f]{64}$"


def _reject_bool(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("expected a number, not a boolean")
    return value


def _check_bounds(value: object) -> None:
    check_tree(value, depth=MAX_PAYLOAD_DEPTH, nodes=MAX_PAYLOAD_NODES, chars=MAX_PAYLOAD_CHARS)


type _Int64 = Annotated[int, BeforeValidator(_reject_bool), Field(le=MAX_INT64)]
type _Finite = Annotated[float, BeforeValidator(_reject_bool), Field(allow_inf_nan=False)]
type _Identity = Annotated[str, Field(max_length=MAX_IDENTITY_CHARS)]


class DetailLevel(StrEnum):
    """How much payload detail a public export retains."""

    FULL = "full"
    SUMMARY_ONLY = "summary_only"


class SourceRuntime(StrEnum):
    """Runtime that produced the telemetry stream."""

    SWARMLAB_FIRECRACKER = "swarmlab_firecracker"
    OPENSWARM_NATIVE = "openswarm_native"
    SYNTHETIC = "synthetic"


class EventKind(StrEnum):
    """Domain-agnostic SwarmEvent kinds.

    ``arena.signal`` carries world-defined observations (actions, refusals,
    scores, frames, message metadata) imported from OpenSwarm worlds per the
    interop mapping; it never grants SwarmLab oracle credit.
    """

    RUN_LIFECYCLE = "run.lifecycle"
    VM_LIFECYCLE = "vm.lifecycle"
    LLM_TURN = "llm.turn"
    TOOL_EXEC = "tool.exec"
    BOARD_POST = "board.post"
    BOARD_READ = "board.read"
    ORACLE_VERDICT = "oracle.verdict"
    FRONTIER_UPDATE = "frontier.update"
    LEG_COMPLETED = "leg.completed"
    METRIC_SAMPLE = "metric.sample"
    ARENA_SIGNAL = "arena.signal"


_FROZEN = ConfigDict(frozen=True, extra="forbid")


def compute_event_sha256(event_fields: dict[str, Any]) -> str:
    """Canonical SHA-256 of an event mapping with ``event_sha256`` excluded."""
    preimage = {key: value for key, value in event_fields.items() if key != "event_sha256"}
    _check_bounds(preimage)
    return canonical_sha256(preimage)


def compute_manifest_sha256(manifest_fields: dict[str, Any]) -> str:
    """Canonical SHA-256 of a manifest mapping with ``manifest_sha256`` excluded."""
    preimage = {key: value for key, value in manifest_fields.items() if key != "manifest_sha256"}
    _check_bounds(preimage)
    return canonical_sha256(preimage)


type Digest = Annotated[str, Field(strict=True, pattern=_SHA256_PATTERN)]
type Identifier = Annotated[str, Field(strict=True, pattern=RUN_ID_PATTERN)]
type Counter = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]
type ReproducibilityTier = Literal[
    "execution_exact", "strict_inference", "execution_exact_mixed_sku"
]


def _index(value: int) -> int:
    if type(value) is not int or not 0 <= value <= 2**64 - 1:
        raise ValueError("expected an unsigned 64-bit integer")
    return value


def turn_seed(run_seed: int, agent_id: str, round_idx: int, turn_idx: int = 0) -> int:
    if not re.fullmatch(RUN_ID_PATTERN, agent_id):
        raise ValueError("invalid agent identifier")
    frame = f"{_index(run_seed)}:{agent_id}:{_index(round_idx)}:{_index(turn_idx)}"
    return int.from_bytes(hashlib.sha256(frame.encode()).digest()[:8], "little")


def turn_key(
    run_id: str, agent_id: str, round_idx: int, turn_idx: int, prompt_sha256: str, seed: int
) -> str:
    """Length-unambiguous canonical JSON framing of the six identity fields."""
    if not all(re.fullmatch(RUN_ID_PATTERN, name) for name in (run_id, agent_id)):
        raise ValueError("invalid turn identity")
    if not re.fullmatch(_SHA256_PATTERN, prompt_sha256):
        raise ValueError("invalid prompt digest")
    return canonical_sha256(
        (run_id, agent_id, _index(round_idx), _index(turn_idx), prompt_sha256, _index(seed))
    )


class RoundCheckpoint(BaseModel):
    model_config = _FROZEN
    phase: Literal["round_checkpoint"] = "round_checkpoint"
    round_idx: Counter
    board_seq_watermark: Counter
    frontier_sha256: Digest
    agent_workspaces: dict[Identifier, Digest] = Field(max_length=MAX_ROUND_AGENTS)
    spent_micro: Counter
    preemption_count: Counter


class PausedPreemption(BaseModel):
    model_config = _FROZEN
    phase: Literal["paused_preemption"] = "paused_preemption"
    round_idx: Counter
    pending_agents: tuple[Identifier, ...] = Field(max_length=MAX_ROUND_AGENTS)
    lost_backend_id: Identifier
    reason: str = Field(min_length=1, max_length=256)


class ResumedCheckpoint(BaseModel):
    model_config = _FROZEN
    phase: Literal["resumed_checkpoint"] = "resumed_checkpoint"
    from_round_idx: Counter
    resumed_from_manifest_sha256: Digest
    replacement_backend_id: Identifier
    gpu_sku: Identifier


class SkuTransition(BaseModel):
    model_config = _FROZEN
    phase: Literal["sku_transition"] = "sku_transition"
    from_sku: Identifier
    to_sku: Identifier
    reproducibility_tier: Literal["execution_exact_mixed_sku"] = "execution_exact_mixed_sku"


_LIFECYCLE: dict[str, type[BaseModel]] = {
    "round_checkpoint": RoundCheckpoint,
    "paused_preemption": PausedPreemption,
    "resumed_checkpoint": ResumedCheckpoint,
    "sku_transition": SkuTransition,
}


class SwarmEvent(BaseModel):
    """One telemetry event in a run's append-only stream (schema v1).

    Identity fields are nullable: run-scoped events and imported rows whose
    source does not pin an identity leave them ``None`` rather than inventing one.
    """

    model_config = _FROZEN

    schema_version: Literal[1] = 1
    run_id: str = Field(pattern=RUN_ID_PATTERN)
    seq: _Int64 = Field(ge=1)
    tick: _Int64 = Field(ge=0)
    ts_ms: _Int64 = Field(ge=0)
    node_id: _Identity | None = None
    vm_id: _Identity | None = None
    agent_id: _Identity | None = None
    cohort: _Identity | None = None
    model_id: _Identity | None = None
    kind: EventKind
    payload: dict[str, Any] = Field(default_factory=dict[str, Any])
    event_sha256: str = Field(pattern=_SHA256_PATTERN)

    @model_validator(mode="after")
    def _check_digest(self) -> Self:
        _check_bounds(self.payload)  # Before anything recursive reads the payload.
        phase = self.payload.get("phase")
        if self.kind is EventKind.RUN_LIFECYCLE and isinstance(phase, str) and phase in _LIFECYCLE:
            _LIFECYCLE[phase].model_validate(self.payload)
        expected = compute_event_sha256(self.model_dump(mode="json"))
        if self.event_sha256 != expected:
            raise ValueError("event_sha256 does not match the canonical event digest")
        return self

    def unsigned_fields(self) -> dict[str, Any]:
        """Return the event as a JSON-mode mapping without ``event_sha256``."""
        return self.model_dump(mode="json", exclude={"event_sha256"})


def build_event(
    *,
    run_id: str,
    seq: int,
    tick: int,
    ts_ms: int,
    kind: EventKind | str,
    payload: dict[str, Any] | None = None,
    node_id: str | None = None,
    vm_id: str | None = None,
    agent_id: str | None = None,
    cohort: str | None = None,
    model_id: str | None = None,
) -> SwarmEvent:
    """Build a :class:`SwarmEvent` with a deterministic ``event_sha256``."""
    fields: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "seq": seq,
        "tick": tick,
        "ts_ms": ts_ms,
        "node_id": node_id,
        "vm_id": vm_id,
        "agent_id": agent_id,
        "cohort": cohort,
        "model_id": model_id,
        "kind": EventKind(kind),
        "payload": dict(payload) if payload is not None else {},
    }
    fields["event_sha256"] = compute_event_sha256(fields)
    return SwarmEvent.model_validate(fields)


class ChunkRef(BaseModel):
    """Content-addressed reference to one gzip NDJSON event chunk."""

    model_config = _FROZEN

    index: _Int64 = Field(ge=1)
    path: str = Field(pattern=CHUNK_PATH_PATTERN)
    first_seq: _Int64 = Field(ge=1)
    last_seq: _Int64 = Field(ge=1)
    first_tick: _Int64 = Field(ge=0)
    last_tick: _Int64 = Field(ge=0)
    event_count: _Int64 = Field(ge=1)
    sha256: str = Field(pattern=_SHA256_PATTERN)
    bytes: _Int64 = Field(ge=1, le=MAX_FILE_BYTES)

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if self.last_seq < self.first_seq:
            raise ValueError("chunk last_seq precedes first_seq")
        if self.event_count > self.last_seq - self.first_seq + 1:
            raise ValueError("chunk event_count exceeds its seq range")
        return self


class KeyframeRef(BaseModel):
    """Content-addressed reference to one gzip JSON keyframe snapshot."""

    model_config = _FROZEN

    index: _Int64 = Field(ge=1)
    path: str = Field(pattern=KEYFRAME_PATH_PATTERN)
    tick: _Int64 = Field(ge=0)
    seq: _Int64 = Field(ge=1)
    sha256: str = Field(pattern=_SHA256_PATTERN)
    bytes: _Int64 = Field(ge=1, le=MAX_FILE_BYTES)


class KeyframeSnapshot(BaseModel):
    """Full folded DVR state as of ``(tick, seq)`` so playback can seek without replaying."""

    model_config = _FROZEN

    schema_version: Literal[1] = 1
    run_id: str = Field(pattern=RUN_ID_PATTERN)
    index: _Int64 = Field(ge=1)
    tick: _Int64 = Field(ge=0)
    seq: _Int64 = Field(ge=1)
    vms: dict[str, dict[str, Any]] = Field(default_factory=dict[str, dict[str, Any]])
    cohorts: dict[str, dict[str, Any]] = Field(default_factory=dict[str, dict[str, Any]])
    frontier: dict[str, dict[str, Any]] = Field(default_factory=dict[str, dict[str, Any]])
    board_tail: tuple[dict[str, Any], ...] = Field(default=(), max_length=BOARD_TAIL_LIMIT)
    run_state: dict[str, Any] = Field(default_factory=dict[str, Any])

    @model_validator(mode="after")
    def _check_state(self) -> Self:
        _check_bounds((self.vms, self.cohorts, self.frontier, self.board_tail, self.run_state))
        return self


class RunManifest(BaseModel):
    """Bundle manifest, written and uploaded LAST, binding every chunk and keyframe digest."""

    model_config = _FROZEN

    schema_version: Literal[1] = 1
    run_id: str = Field(pattern=RUN_ID_PATTERN)
    codec: Literal["gzip"] = "gzip"
    detail_level: DetailLevel
    source_runtime: SourceRuntime
    event_count: _Int64 = Field(ge=0)
    chunks: tuple[ChunkRef, ...] = Field(default=(), max_length=MAX_MANIFEST_REFS)
    keyframes: tuple[KeyframeRef, ...] = Field(default=(), max_length=MAX_MANIFEST_REFS)
    scrubbed: Literal[True] = True
    openswarm_attestation_note: _Identity | None = None
    manifest_sha256: str = Field(pattern=_SHA256_PATTERN)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        check_attestation(self.source_runtime, self.openswarm_attestation_note)
        if self.manifest_sha256 != compute_manifest_sha256(self.model_dump(mode="json")):
            raise ValueError("manifest_sha256 does not match the canonical manifest digest")
        if sum(chunk.event_count for chunk in self.chunks) != self.event_count:
            raise ValueError("manifest event_count does not equal the sum of chunk counts")
        for expected, chunk in enumerate(self.chunks, 1):
            if chunk.index != expected:
                raise ValueError("chunk indexes must be contiguous from 1")
        for expected, keyframe in enumerate(self.keyframes, 1):
            if keyframe.index != expected:
                raise ValueError("keyframe indexes must be contiguous from 1")
        for previous, current in zip(self.chunks, self.chunks[1:], strict=False):
            if current.first_seq <= previous.last_seq:
                raise ValueError("chunk seq ranges must be strictly increasing")
        return self

    @classmethod
    def build(
        cls,
        *,
        run_id: str,
        detail_level: DetailLevel,
        source_runtime: SourceRuntime,
        event_count: int,
        chunks: tuple[ChunkRef, ...] = (),
        keyframes: tuple[KeyframeRef, ...] = (),
        openswarm_attestation_note: str | None = None,
    ) -> RunManifest:
        """Construct a manifest, computing ``manifest_sha256`` deterministically."""
        if len(chunks) > MAX_MANIFEST_REFS or len(keyframes) > MAX_MANIFEST_REFS:
            raise ValueError("manifest reference limit exceeded")
        fields: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "codec": "gzip",
            "detail_level": DetailLevel(detail_level).value,
            "source_runtime": SourceRuntime(source_runtime).value,
            "event_count": event_count,
            "chunks": [chunk.model_dump(mode="json") for chunk in chunks],
            "keyframes": [keyframe.model_dump(mode="json") for keyframe in keyframes],
            "scrubbed": True,
            "openswarm_attestation_note": openswarm_attestation_note,
        }
        fields["manifest_sha256"] = compute_manifest_sha256(fields)
        return cls.model_validate(fields)


class LegRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    leg_id: _Identity
    attempt_id: _Identity | None
    parent_attempt_id: _Identity | None
    seed_attempt_id: _Identity | None
    seed_score: _Finite | None
    leg_best: _Finite | None
    improved: bool
    spent_usd: _Finite
    stop_reason: _Identity
    hint_tier: Literal["tight", "medium", "bold"] | None
    handoff: Literal["code", "code+summary", "code+notes", "none"]

    @model_validator(mode="after")
    def lineage(self) -> Self:
        if self.parent_attempt_id != self.seed_attempt_id or (
            self.handoff == "none" and self.seed_attempt_id
        ):
            raise ValueError("invalid relay lineage")
        return self
