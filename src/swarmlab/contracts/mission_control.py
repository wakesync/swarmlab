"""Public Mission Control contracts, canonical hashing, and fail-closed leak gate.

This Layer-0 module defines the strict schemas shared by the public web projection,
edge validation, and local dashboard:

- ``swarmlab.mission.v1`` (:class:`MissionDocument`)
- ``swarmlab.pulse.v1`` (:class:`PulseDocument`)
- ``swarmlab.exhibit.v1`` (:class:`ExhibitDocument`)
- ``swarmlab.exhibit-vocabulary.v1`` (:class:`PublicVocabulary`)

It is pure: no subprocesses, no network I/O, and no filesystem writes.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Annotated, Final, Literal, NamedTuple, Protocol, Self, cast

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    field_validator,
    model_validator,
)

from swarmlab.contracts.hashing import canonical_json_bytes
from swarmlab.contracts.secret_guard import (
    classify_credential_key,
    detect_credential,
    normalize_for_detection,
)

__all__ = [
    "EXHIBIT_SCHEMA_V1",
    "MAX_EXHIBIT_BYTES",
    "MAX_MISSION_BYTES",
    "MAX_MISSION_CURVE_POINTS",
    "MAX_PULSE_BYTES",
    "MAX_VOCABULARY_BYTES",
    "MISSION_SCHEMA_V1",
    "PULSE_SCHEMA_V1",
    "VOCABULARY_SCHEMA_V1",
    "CountProgress",
    "CurvePoint",
    "CurveSeries",
    "EvidenceLabel",
    "ExhibitDocument",
    "ExhibitSignatureCheck",
    "ExhibitStage",
    "Fact",
    "FormalSummary",
    "LeakFinding",
    "MissionDocument",
    "OpenItem",
    "PackCard",
    "PublicLeakError",
    "PublicVocabulary",
    "PulseDocument",
    "PulseGateway",
    "PulseNodes",
    "PulseRun",
    "PulseSandboxes",
    "PulseStorage",
    "PulseWitness",
    "ScaleRung",
    "SoloVsSwarmSpotlight",
    "SourceRecord",
    "SpineEdge",
    "SpineNode",
    "VerticalCard",
    "VocabularyEntry",
    "WorkStatus",
    "assert_public_safe",
    "canonical_mission_bytes",
    "mission_sha256",
    "parse_exhibit_document",
    "parse_mission_document",
    "parse_public_vocabulary",
    "parse_pulse_document",
    "scan_public_payload",
]

MISSION_SCHEMA_V1: Final[Literal["swarmlab.mission.v1"]] = "swarmlab.mission.v1"
PULSE_SCHEMA_V1: Final[Literal["swarmlab.pulse.v1"]] = "swarmlab.pulse.v1"
EXHIBIT_SCHEMA_V1: Final[Literal["swarmlab.exhibit.v1"]] = "swarmlab.exhibit.v1"
VOCABULARY_SCHEMA_V1: Final[Literal["swarmlab.exhibit-vocabulary.v1"]] = (
    "swarmlab.exhibit-vocabulary.v1"
)

MAX_MISSION_BYTES: Final[int] = 512 * 1024
MAX_PULSE_BYTES: Final[int] = 16 * 1024
MAX_EXHIBIT_BYTES: Final[int] = 64 * 1024
MAX_VOCABULARY_BYTES: Final[int] = 64 * 1024
MAX_MISSION_CURVE_POINTS: Final[int] = 2_048

_MAX_SCAN_DEPTH: Final[int] = 32
# Even with all 2,048 points, 2,048 stages, 2,048 open items and all
# reference lists populated, the bounded v1 models contain fewer than 80k nodes.
_MAX_SCAN_NODES: Final[int] = 131_072
_MAX_PERCENT_DECODE_PASSES: Final[int] = 4

type EvidenceLabel = Literal["RECEIPT", "LIVE", "CALIBRATION", "TARGET"]
type WorkStatus = Literal["FORMALIZED", "VERIFIED", "LIVE_RUNNING", "NEXT"]
type OpenItemStatus = Literal["queued", "in_progress", "blocked", "blocked_on_go", "deferred"]
type SourceKind = Literal["scorecard", "receipt", "log", "manifest", "benchmark", "report"]
type Direction = Literal["minimize", "maximize"]

type Sha256Hex = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
type Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")]
type NodeAlias = Annotated[str, Field(pattern=r"^node-(?:0[1-9]|[1-9][0-9])$")]
type NonEmptyText = Annotated[str, Field(min_length=1, max_length=2048, pattern=r"\S")]

_ISO_DATE_RE: Final[re.Pattern[str]] = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_UTC_TS_RE: Final[re.Pattern[str]] = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$"
)
_HTTPS_URL_RE: Final[re.Pattern[str]] = re.compile(r"^https://[^\s]+$")


def _validate_iso_utc_timestamp(value: str) -> str:
    if not _ISO_UTC_TS_RE.fullmatch(value):
        raise ValueError("timestamp must be UTC ISO-8601 ending in 'Z'")
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("invalid UTC ISO-8601 timestamp") from exc
    return value


def _validate_iso_date_or_timestamp(value: str) -> str:
    if _ISO_DATE_RE.fullmatch(value):
        try:
            datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("invalid ISO-8601 date") from exc
        return value
    return _validate_iso_utc_timestamp(value)


def _list_to_tuple(value: object) -> object:
    if isinstance(value, list):
        return tuple(cast(list[object], value))
    return value


type TupleOf[T] = Annotated[tuple[T, ...], BeforeValidator(_list_to_tuple)]


_PERCENT_BYTE_RE: Final[re.Pattern[str]] = re.compile(r"(?:%[0-9A-Fa-f]{2})+")


def _percent_decode_once(text: str) -> str:
    if "%" not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        hex_digits = raw.replace("%", "")
        return bytes.fromhex(hex_digits).decode("utf-8", errors="replace")

    return _PERCENT_BYTE_RE.sub(_replace, text)


def _decode_text_views(text: str) -> tuple[list[str], bool]:
    """Alternately percent-decode and escape-decode up to ``_MAX_PERCENT_DECODE_PASSES`` passes.

    Returns ``(unique_views, too_deep)``. If either encoding continues to change
    after the bounded pass budget, ``too_deep`` is True so callers fail closed.
    """
    views: list[str] = [text]
    if "%" not in text and "\\" not in text:
        return views, False

    view = text
    too_deep = False
    for _ in range(_MAX_PERCENT_DECODE_PASSES):
        step = view
        if "%" in step:
            pct = _percent_decode_once(step)
            if pct != step:
                step = pct
                if step not in views:
                    views.append(step)
        if "\\" in step:
            esc, esc_too_deep = normalize_for_detection(step)
            too_deep = too_deep or esc_too_deep
            if esc != step:
                step = esc
                if step not in views:
                    views.append(step)
        if step == view:
            return views, too_deep
        view = step

    probe = _percent_decode_once(view) if "%" in view else view
    if probe != view:
        return views, True
    if "\\" in probe:
        esc_probe, esc_too_deep = normalize_for_detection(probe)
        if esc_too_deep or esc_probe != probe:
            return views, True
    return views, too_deep


def _reject_non_finite(value: int | float) -> int | float:
    if isinstance(value, bool):
        raise ValueError("boolean values are not valid numeric measurements")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite float values are not allowed")
    return value


class _StrictRecord(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        populate_by_name=True,
        serialize_by_alias=True,
        hide_input_in_errors=True,
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_unknown_fields(cls, data: object) -> object:
        # hide_input_in_errors hides values, but extra-field locations can still echo keys.
        if isinstance(data, Mapping):
            fields = cls.model_fields
            for key in cast(Mapping[object, object], data):
                if not isinstance(key, str) or (
                    key not in fields and not any(f.alias == key for f in fields.values())
                ):
                    raise ValueError("unexpected field <key>")
            return cast(Mapping[object, object], data)
        return data


class SourceRecord(_StrictRecord):
    """Hashed source document backing one or more mission facts."""

    id: Identifier
    kind: SourceKind
    as_of: str
    sha256: Sha256Hex
    public_url: Annotated[str, Field(max_length=2048)] | None = None

    @field_validator("as_of")
    @classmethod
    def _check_as_of(cls, value: str) -> str:
        return _validate_iso_date_or_timestamp(value)

    @field_validator("public_url")
    @classmethod
    def _check_public_url(cls, value: str | None) -> str | None:
        if value is not None and not _HTTPS_URL_RE.fullmatch(value):
            raise ValueError("public_url must be a valid https:// URL without whitespace")
        return value


class Fact(_StrictRecord):
    """Single published metric or claim bound to mandatory provenance."""

    id: Identifier
    value: int | float | str | None
    label: EvidenceLabel
    title: NonEmptyText | None = None
    unit: NonEmptyText | None = None
    baseline: int | float | None = None
    direction: Direction | None = None
    source_id: Identifier | None = None
    digest: Sha256Hex | None = None
    date: str | None = None
    scope: NonEmptyText | None = None
    sampled_at: str | None = None
    caveat: NonEmptyText | None = None
    replacement_condition: NonEmptyText | None = None
    null_reason: NonEmptyText | None = None
    review_after_days: PositiveInt | None = None

    @field_validator("value")
    @classmethod
    def _check_value(cls, value: int | float | str | None) -> int | float | str | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("fact value cannot be a boolean")
        if isinstance(value, (int, float)):
            return _reject_non_finite(value)
        if not value.strip():
            raise ValueError("string fact value must be non-empty")
        if len(value) > 2048:
            raise ValueError("string fact value exceeds 2048 characters")
        return value

    @field_validator("baseline")
    @classmethod
    def _check_baseline(cls, value: int | float | None) -> int | float | None:
        if value is None:
            return None
        return _reject_non_finite(value)

    @field_validator("date")
    @classmethod
    def _check_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_iso_date_or_timestamp(value)

    @field_validator("sampled_at")
    @classmethod
    def _check_sampled_at(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_iso_utc_timestamp(value)

    @model_validator(mode="after")
    def _check_provenance(self) -> Self:
        if self.value is None and self.null_reason is None:
            raise ValueError("missing fact value requires a non-empty null_reason")

        if self.label == "RECEIPT":
            if self.digest is None:
                raise ValueError("RECEIPT fact requires digest")
            if self.date is None:
                raise ValueError("RECEIPT fact requires date")
            if self.scope is None:
                raise ValueError("RECEIPT fact requires scope")
            if self.sampled_at is not None:
                raise ValueError("RECEIPT fact cannot carry sampled_at")
            if self.replacement_condition is not None:
                raise ValueError("RECEIPT fact cannot carry replacement_condition")
        elif self.label == "LIVE":
            if self.sampled_at is None:
                raise ValueError("LIVE fact requires sampled_at")
            if self.replacement_condition is not None:
                raise ValueError("LIVE fact cannot carry replacement_condition")
        elif self.label == "CALIBRATION":
            if self.digest is None:
                raise ValueError("CALIBRATION fact requires digest")
            if self.date is None:
                raise ValueError("CALIBRATION fact requires date")
            if self.scope is None:
                raise ValueError("CALIBRATION fact requires scope")
            if self.caveat is None:
                raise ValueError("CALIBRATION fact requires caveat")
            if self.sampled_at is not None:
                raise ValueError("CALIBRATION fact cannot carry sampled_at")
            if self.replacement_condition is not None:
                raise ValueError("CALIBRATION fact cannot carry replacement_condition")
        elif self.label == "TARGET":
            if self.replacement_condition is None:
                raise ValueError("TARGET fact requires replacement_condition")
            if self.baseline is not None:
                raise ValueError("TARGET fact cannot carry an observed baseline")
            if self.sampled_at is not None:
                raise ValueError("TARGET fact cannot carry sampled_at")

        return self


class FormalSummary(_StrictRecord):
    """Formal verification counts kept strictly distinct from Quint spec file count."""

    items_done: NonNegativeInt
    items_total: NonNegativeInt
    spec_files: NonNegativeInt
    fault_total: NonNegativeInt | None = None
    fault_total_reason: NonEmptyText | None = None

    @model_validator(mode="after")
    def _check_bounds(self) -> Self:
        if self.items_done > self.items_total:
            raise ValueError("items_done cannot exceed items_total")
        if self.fault_total is None and self.fault_total_reason is None:
            raise ValueError("null fault_total requires fault_total_reason")
        return self


class CountProgress(_StrictRecord):
    """Simple done/total counter."""

    done: NonNegativeInt
    total: NonNegativeInt

    @model_validator(mode="after")
    def _check_bounds(self) -> Self:
        if self.done > self.total:
            raise ValueError("done cannot exceed total")
        return self


class OpenItem(_StrictRecord):
    """Reviewed public representation of an open tracker item."""

    id: Identifier
    status: OpenItemStatus
    public_title: NonEmptyText


class SpineNode(_StrictRecord):
    """Node on the Living RSI Spine diagram."""

    id: Identifier
    kind: Literal["vertical", "pipeline", "loop_target", "bedrock"]
    title: NonEmptyText
    summary: NonEmptyText
    statuses: TupleOf[WorkStatus] = Field(min_length=1, max_length=4)
    vertical_id: Identifier | None = None
    strongest_result: NonEmptyText | None = None
    main_limitation: NonEmptyText | None = None
    blocker: NonEmptyText | None = None
    fact_ids: TupleOf[Identifier] = Field(default=(), max_length=64)


class SpineEdge(_StrictRecord):
    """Directed edge between two Spine nodes."""

    from_node: Identifier = Field(alias="from")
    to_node: Identifier = Field(alias="to")
    state: Literal["verified_flow", "planned", "open_gap"]
    label: NonEmptyText | None = None
    fact_ids: TupleOf[Identifier] = Field(default=(), max_length=64)


class VerticalCard(_StrictRecord):
    """Public summary card for one SwarmLab vertical."""

    id: Identifier
    slug: Identifier
    title: NonEmptyText
    description: NonEmptyText
    statuses: TupleOf[WorkStatus] = Field(min_length=1, max_length=4)
    formal: CountProgress
    shipped: CountProgress
    shipped_label: NonEmptyText = "Engineering items shipped"
    strongest_result: NonEmptyText
    main_limitation: NonEmptyText
    open_items: TupleOf[OpenItem] = Field(default=(), max_length=64)
    fact_ids: TupleOf[Identifier] = Field(default=(), max_length=64)


class PackCard(_StrictRecord):
    """Benchmark pack entry in the Verticals and Packs Atlas."""

    id: Identifier
    title: NonEmptyText
    task_summary: NonEmptyText
    vertical_ids: TupleOf[Identifier] = Field(min_length=1, max_length=8)
    stage: Literal["Defined", "Baseline", "Verified result", "Repeated", "Next"]
    status: WorkStatus
    honest_frontier: NonEmptyText
    caveat: NonEmptyText
    next_step: NonEmptyText
    source_pin: NonEmptyText | None = None
    fact_ids: TupleOf[Identifier] = Field(default=(), max_length=64)


class ScaleRung(_StrictRecord):
    """Single rung on the Scale Ladder."""

    id: Identifier
    order: int = Field(ge=1, le=16)
    title: NonEmptyText
    subtitle: NonEmptyText
    status: WorkStatus
    question: NonEmptyText
    entry_gate: NonEmptyText
    exit_gate: NonEmptyText
    limits: TupleOf[NonEmptyText] = Field(default=(), max_length=32)
    fact_ids: TupleOf[Identifier] = Field(default=(), max_length=64)


class CurvePoint(_StrictRecord):
    """Single observed point on a frontier curve."""

    x: int | float
    y: int | float
    fact_id: Identifier
    label: NonEmptyText | None = None

    @field_validator("x", "y")
    @classmethod
    def _check_finite(cls, value: int | float) -> int | float:
        return _reject_non_finite(value)


class CurveSeries(_StrictRecord):
    """Single-pin verified frontier series."""

    id: Identifier
    title: NonEmptyText
    problem_id: Identifier
    source_pin: NonEmptyText
    metric: NonEmptyText
    unit: NonEmptyText
    direction: Direction
    x_label: NonEmptyText
    points: TupleOf[CurvePoint] = Field(default=(), max_length=512)


class ExhibitStage(_StrictRecord):
    """Stage inside a Swarm Theatre exhibit."""

    kind: Literal["patch", "sandbox", "rerun", "checks", "receipt", "frontier"]
    title: NonEmptyText | None = None
    node: NodeAlias | None = None
    fact_id: Identifier | None = None
    first_seq: NonNegativeInt | None = None
    last_seq: NonNegativeInt | None = None

    @model_validator(mode="after")
    def _check_seq(self) -> Self:
        if (
            self.first_seq is not None
            and self.last_seq is not None
            and self.first_seq > self.last_seq
        ):
            raise ValueError("first_seq cannot exceed last_seq")
        return self


class ExhibitSignatureCheck(_StrictRecord):
    """Signature verification metadata for an exhibit."""

    checked_by: Literal["publisher", "browser", "unverified"]
    key_pinned: bool
    browser_verifiable: bool


class ExhibitDocument(_StrictRecord):
    """``swarmlab.exhibit.v1`` recorded verification walkthrough."""

    schema_id: Literal["swarmlab.exhibit.v1"] = Field(default=EXHIBIT_SCHEMA_V1, alias="schema")
    id: Identifier
    title: NonEmptyText
    dvr_manifest_sha256: Sha256Hex | None = None
    attempt_public_id: Identifier
    patch_sha256: Sha256Hex
    source_pin: NonEmptyText | None = None
    recorded_at: str | None = None
    stages: TupleOf[ExhibitStage] = Field(min_length=1, max_length=64)
    signature_check: ExhibitSignatureCheck
    shows: TupleOf[NonEmptyText] = Field(default=(), max_length=32)
    does_not_show: TupleOf[NonEmptyText] = Field(default=(), max_length=32)

    @field_validator("recorded_at")
    @classmethod
    def _check_recorded_at(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_iso_date_or_timestamp(value)

    @model_validator(mode="after")
    def _check_size_cap(self) -> Self:
        raw = canonical_mission_bytes(self)
        if len(raw) > MAX_EXHIBIT_BYTES:
            raise ValueError(f"exhibit document exceeds {MAX_EXHIBIT_BYTES} bytes")
        return self


class VocabularyEntry(_StrictRecord):
    """Reviewed public label for one hashed name in a ``summary_only`` DVR bundle.

    ``field`` is part of the hash, so a problem and a metric with the same name have
    different ids. No other hashed field (nodes, agents, models) may be given a label.
    """

    field: Literal["problem_id", "name"]
    id: Annotated[str, Field(pattern=r"^id-[0-9a-f]{24}$")]
    # One line of printable ASCII: no control, bidi or look-alike characters.
    label: Annotated[str, Field(pattern=r"^[!-~](?:[ -~]{0,78}[!-~])?$")]


class PublicVocabulary(_StrictRecord):
    """``swarmlab.exhibit-vocabulary.v1`` labels for the hashed names of one DVR bundle."""

    schema_id: Literal["swarmlab.exhibit-vocabulary.v1"] = Field(
        default=VOCABULARY_SCHEMA_V1, alias="schema"
    )
    entries: TupleOf[VocabularyEntry] = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def _check_unique(self) -> Self:
        if len({(e.field, e.id) for e in self.entries}) != len(self.entries):
            raise ValueError("duplicate vocabulary id")
        if len({(e.field, e.label) for e in self.entries}) != len(self.entries):
            raise ValueError("two vocabulary ids share one label")
        raw = canonical_mission_bytes(self)
        if len(raw) > MAX_VOCABULARY_BYTES:
            raise ValueError(f"public vocabulary exceeds {MAX_VOCABULARY_BYTES} bytes")
        return self


class PulseNodes(_StrictRecord):
    """Aggregated node reachability for ``swarmlab.pulse.v1``."""

    expected: NonNegativeInt
    reachable: NonNegativeInt
    on_target_build: NonNegativeInt | None = None

    @model_validator(mode="after")
    def _check_counts(self) -> Self:
        if self.reachable > self.expected:
            raise ValueError("reachable cannot exceed expected")
        if self.on_target_build is not None and self.on_target_build > self.expected:
            raise ValueError("on_target_build cannot exceed expected")
        return self


class PulseSandboxes(_StrictRecord):
    """Aggregated sandbox slot occupancy for ``swarmlab.pulse.v1``."""

    active_exec_slots: NonNegativeInt
    max_active_exec_slots: NonNegativeInt
    logical_sessions: NonNegativeInt | None = None
    hibernated_session_slots: NonNegativeInt | None = None
    wake_queue_depth: NonNegativeInt | None = None
    hibernation_reporting_nodes: NonNegativeInt = 0


class PulseStorage(_StrictRecord):
    """Worst-case storage state across reporting nodes."""

    worst_state: Literal["ok", "warn", "degraded", "critical", "unknown"]
    reporting_nodes: NonNegativeInt


class PulseWitness(_StrictRecord):
    """Fleet-wide Witness activity summary."""

    active_verifies: NonNegativeInt
    available_slots: NonNegativeInt | None = None


class PulseGateway(_StrictRecord):
    """Public-safe inference gateway load summary (no account or seat details)."""

    status: Literal["ok", "warn", "degraded", "critical", "unknown"] = "unknown"
    success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    p95_wait_ms: int | float | None = Field(default=None, ge=0)
    budget_errors: NonNegativeInt | None = None
    in_flight: NonNegativeInt | None = None
    queued: NonNegativeInt | None = None

    @field_validator("success_rate", "p95_wait_ms")
    @classmethod
    def _check_finite(cls, value: int | float | None) -> int | float | None:
        if value is None:
            return None
        return _reject_non_finite(value)


class PulseRun(_StrictRecord):
    """Public-safe active run summary for ``swarmlab.pulse.v1``."""

    run_id: Identifier
    problem_id: Identifier | None = None
    status: Literal["running", "verifying", "paused", "completed", "failed", "idle"]
    generation: NonNegativeInt | None = None
    verified_attempts: NonNegativeInt | None = None
    rejected_attempts: NonNegativeInt | None = None
    started_at: str | None = None

    @field_validator("started_at")
    @classmethod
    def _check_started_at(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_iso_utc_timestamp(value)


class PulseDocument(_StrictRecord):
    """``swarmlab.pulse.v1`` live fleet heartbeat snapshot."""

    schema_id: Literal["swarmlab.pulse.v1"] = Field(default=PULSE_SCHEMA_V1, alias="schema")
    publisher_seq: PositiveInt
    sampled_at: str
    nodes: PulseNodes
    sandboxes: PulseSandboxes
    storage: PulseStorage
    witness: PulseWitness
    gateway: PulseGateway | None = None
    run: PulseRun | None = None

    @field_validator("sampled_at")
    @classmethod
    def _check_sampled_at(cls, value: str) -> str:
        return _validate_iso_utc_timestamp(value)

    @model_validator(mode="after")
    def _check_bounds(self) -> Self:
        if self.sandboxes.hibernation_reporting_nodes > self.nodes.expected:
            raise ValueError("hibernation_reporting_nodes cannot exceed expected nodes")
        if self.storage.reporting_nodes > self.nodes.expected:
            raise ValueError("storage.reporting_nodes cannot exceed expected nodes")
        raw = canonical_mission_bytes(self)
        if len(raw) > MAX_PULSE_BYTES:
            raise ValueError(f"pulse document exceeds {MAX_PULSE_BYTES} bytes")
        return self


class SoloVsSwarmSpotlight(_StrictRecord):
    """Honest comparison block highlighting the solo-vs-swarm result."""

    headline: NonEmptyText
    summary: NonEmptyText
    caveat: NonEmptyText
    fact_ids: TupleOf[Identifier] = Field(min_length=1, max_length=16)


class MissionDocument(_StrictRecord):
    """``swarmlab.mission.v1`` public projection document."""

    schema_id: Literal["swarmlab.mission.v1"] = Field(default=MISSION_SCHEMA_V1, alias="schema")
    generated_at: str
    publisher_seq: PositiveInt
    headline: NonEmptyText
    intro: NonEmptyText
    sources: TupleOf[SourceRecord] = Field(min_length=1, max_length=256)
    formal: FormalSummary
    spine_nodes: TupleOf[SpineNode] = Field(min_length=1, max_length=32)
    edges: TupleOf[SpineEdge] = Field(default=(), max_length=64)
    verticals: TupleOf[VerticalCard] = Field(min_length=1, max_length=32)
    facts: TupleOf[Fact] = Field(min_length=1, max_length=512)
    packs: TupleOf[PackCard] = Field(default=(), max_length=64)
    rungs: TupleOf[ScaleRung] = Field(default=(), max_length=16)
    exhibits: TupleOf[ExhibitDocument] = Field(default=(), max_length=32)
    curves: TupleOf[CurveSeries] = Field(default=(), max_length=32)
    spotlight: SoloVsSwarmSpotlight | None = None

    @field_validator("generated_at")
    @classmethod
    def _check_generated_at(cls, value: str) -> str:
        return _validate_iso_utc_timestamp(value)

    @model_validator(mode="after")
    def _check_referential_integrity(self) -> Self:
        sources_by_id = _index_unique("sources", self.sources)
        nodes_by_id = _index_unique("spine_nodes", self.spine_nodes)
        verticals_by_id = _index_unique("verticals", self.verticals)
        facts_by_id = _index_unique("facts", self.facts)
        _index_unique("packs", self.packs)
        _index_unique("rungs", self.rungs)
        _index_unique("exhibits", self.exhibits)
        _index_unique("curves", self.curves)

        seen_open_items: set[str] = set()
        for v_idx, vertical in enumerate(self.verticals):
            for i_idx, item in enumerate(vertical.open_items):
                if item.id in seen_open_items:
                    raise ValueError(
                        f"verticals[{v_idx}].open_items[{i_idx}] has duplicate open item id"
                    )
                seen_open_items.add(item.id)
            _require_known(f"verticals[{v_idx}].fact_ids", vertical.fact_ids, facts_by_id)

        for f_idx, fact in enumerate(self.facts):
            if fact.label == "LIVE":
                raise ValueError(f"facts[{f_idx}]: LIVE fact is not allowed in {MISSION_SCHEMA_V1}")
            if fact.label in ("RECEIPT", "CALIBRATION") and fact.source_id is None:
                raise ValueError(f"facts[{f_idx}]: {fact.label} fact must reference source_id")
            if fact.source_id is not None:
                source = sources_by_id.get(fact.source_id)
                if source is None:
                    raise ValueError(f"facts[{f_idx}]: references unknown source_id")
                if fact.digest is not None and fact.digest != source.sha256:
                    raise ValueError(
                        f"facts[{f_idx}]: digest does not match referenced source sha256"
                    )

        for n_idx, node in enumerate(self.spine_nodes):
            if node.vertical_id is not None and node.vertical_id not in verticals_by_id:
                raise ValueError(f"spine_nodes[{n_idx}]: references unknown vertical_id")
            _require_known(f"spine_nodes[{n_idx}].fact_ids", node.fact_ids, facts_by_id)

        for e_idx, edge in enumerate(self.edges):
            if edge.from_node not in nodes_by_id:
                raise ValueError(f"edges[{e_idx}]: references unknown source node")
            if edge.to_node not in nodes_by_id:
                raise ValueError(f"edges[{e_idx}]: references unknown target node")
            _require_known(f"edges[{e_idx}].fact_ids", edge.fact_ids, facts_by_id)

        for p_idx, pack in enumerate(self.packs):
            _require_known(f"packs[{p_idx}].vertical_ids", pack.vertical_ids, verticals_by_id)
            _require_known(f"packs[{p_idx}].fact_ids", pack.fact_ids, facts_by_id)
            if pack.status == "VERIFIED" and not any(
                facts_by_id[fid].label == "RECEIPT" and facts_by_id[fid].value is not None
                for fid in pack.fact_ids
            ):
                raise ValueError(
                    f"packs[{p_idx}]: pack with status VERIFIED must reference at least one non-null RECEIPT fact"
                )

        seen_orders: set[int] = set()
        for r_idx, rung in enumerate(self.rungs):
            if rung.order in seen_orders:
                raise ValueError(f"rungs[{r_idx}]: duplicate rung order")
            seen_orders.add(rung.order)
            _require_known(f"rungs[{r_idx}].fact_ids", rung.fact_ids, facts_by_id)

        for ex_idx, exhibit in enumerate(self.exhibits):
            for st_idx, stage in enumerate(exhibit.stages):
                if stage.fact_id is not None and stage.fact_id not in facts_by_id:
                    raise ValueError(
                        f"exhibits[{ex_idx}].stages[{st_idx}]: references unknown fact_id"
                    )

        total_curve_points = sum(len(curve.points) for curve in self.curves)
        if total_curve_points > MAX_MISSION_CURVE_POINTS:
            raise ValueError(
                f"mission document exceeds {MAX_MISSION_CURVE_POINTS} aggregate curve points"
            )

        for c_idx, curve in enumerate(self.curves):
            for pt_idx, point in enumerate(curve.points):
                fact = facts_by_id.get(point.fact_id)
                if fact is None:
                    raise ValueError(
                        f"curves[{c_idx}].points[{pt_idx}]: references unknown fact_id"
                    )
                if fact.label == "TARGET":
                    raise ValueError(
                        f"curves[{c_idx}].points[{pt_idx}]: cannot use TARGET fact as an observed point"
                    )
                if (
                    fact.value is None
                    or isinstance(fact.value, bool)
                    or not isinstance(fact.value, (int, float))
                ):
                    raise ValueError(
                        f"curves[{c_idx}].points[{pt_idx}]: observed point requires a fact with a non-null numeric value"
                    )
                if point.y != fact.value:
                    raise ValueError(
                        f"curves[{c_idx}].points[{pt_idx}]: y value does not match referenced fact value"
                    )
                if fact.unit is None or fact.unit != curve.unit:
                    raise ValueError(
                        f"curves[{c_idx}].points[{pt_idx}]: fact unit must be non-null and match curve unit"
                    )
                if fact.direction is None or fact.direction != curve.direction:
                    raise ValueError(
                        f"curves[{c_idx}].points[{pt_idx}]: fact direction must be non-null and match curve direction"
                    )

        if self.spotlight is not None:
            _require_known("spotlight.fact_ids", self.spotlight.fact_ids, facts_by_id)

        raw = canonical_mission_bytes(self)
        if len(raw) > MAX_MISSION_BYTES:
            raise ValueError(f"mission document exceeds {MAX_MISSION_BYTES} bytes")
        return self


class _HasId(Protocol):
    @property
    def id(self) -> str: ...


def _index_unique[T: _HasId](collection_name: str, items: Sequence[T]) -> dict[str, T]:
    indexed: dict[str, T] = {}
    for idx, item in enumerate(items):
        item_id = item.id
        if item_id in indexed:
            raise ValueError(f"duplicate id in {collection_name} at index {idx}")
        indexed[item_id] = item
    return indexed


def _require_known(field_name: str, ids: Sequence[str], registry: Mapping[str, object]) -> None:
    for idx, ref in enumerate(ids):
        if ref not in registry:
            raise ValueError(f"{field_name}[{idx}] references unknown id")


_CONTRACT_MODELS: Final[tuple[type[_StrictRecord], ...]] = (
    SourceRecord,
    Fact,
    FormalSummary,
    CountProgress,
    OpenItem,
    SpineNode,
    SpineEdge,
    VerticalCard,
    PackCard,
    ScaleRung,
    CurvePoint,
    CurveSeries,
    ExhibitStage,
    ExhibitSignatureCheck,
    ExhibitDocument,
    VocabularyEntry,
    PublicVocabulary,
    PulseNodes,
    PulseSandboxes,
    PulseStorage,
    PulseWitness,
    PulseGateway,
    PulseRun,
    PulseDocument,
    SoloVsSwarmSpotlight,
    MissionDocument,
)

_ALLOWED_FIELD_NAMES: Final[frozenset[str]] = frozenset(
    name
    for model in _CONTRACT_MODELS
    for field_name, field_info in model.model_fields.items()
    for name in (field_name, field_info.alias)
    if name is not None
)


# ---------------------------------------------------------------------------
# Deterministic canonical JSON serialization & SHA-256 digest
# ---------------------------------------------------------------------------


def canonical_mission_bytes(
    doc: MissionDocument
    | PulseDocument
    | ExhibitDocument
    | PublicVocabulary
    | Mapping[str, object],
) -> bytes:
    """Serialize a mission contract document to deterministic canonical UTF-8 JSON bytes."""
    if isinstance(doc, BaseModel):
        payload: object = doc.model_dump(mode="json", by_alias=True)
    else:
        payload = doc
    return canonical_json_bytes(payload)


def mission_sha256(
    doc: MissionDocument
    | PulseDocument
    | ExhibitDocument
    | PublicVocabulary
    | Mapping[str, object],
) -> str:
    """Return lowercase hex SHA-256 digest of :func:`canonical_mission_bytes`."""
    return hashlib.sha256(canonical_mission_bytes(doc)).hexdigest()


# ---------------------------------------------------------------------------
# Fail-closed public-web leak gate
# ---------------------------------------------------------------------------


class LeakFinding(NamedTuple):
    """Single public-web leak detection result. Never stores matched text."""

    rule: str
    field_path: str


class PublicLeakError(ValueError):
    """Raised when a public payload fails the fail-closed leak gate.

    The exception message reports only ``(rule, field_path)`` pairs and never
    echoes the matched secret or sensitive value.
    """

    def __init__(self, findings: Sequence[LeakFinding]) -> None:
        self.findings: tuple[LeakFinding, ...] = tuple(findings)
        summary = ", ".join(f"{f.rule} at {f.field_path}" for f in self.findings)
        super().__init__(f"public leak gate blocked payload ({len(self.findings)}): {summary}")


# Pattern definitions assembled via concatenation where needed so static public-hygiene
# checks never mistake regex literals for live secrets or local paths.
_IPV4_CANDIDATE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![0-9])(?<![0-9]\.)(?:\d{1,3}\.){3}\d{1,3}(?![0-9]|\.[0-9])"
)
_IPV6_BRACKET_RE: Final[re.Pattern[str]] = re.compile(
    r"\[([0-9A-Fa-f:.]{2,64}(?:%[A-Za-z0-9._-]{1,32})?)\]"
)
_IPV6_TOKEN_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[^\w:.%_-]+")
_IPV6_ZONE_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]{1,32}$")
_IPV6_PORT_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(r":\d{1,5}$")
_PRIVATE_HOST_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)"
    r"\brobot[-_]swarm(?:-\d+)?\b"
    r"|\bshad0wbot\b"
    r"|\bnyx[-_]node\b"
    r"|\bagent[-_]node(?:-\d+)?\b"
    r"|(?<![a-z0-9-])[a-z0-9-]{1,63}\.ts\.net\b"
    r"|(?<![0-9])(?<![0-9]\.)10\.77\.\d{1,3}(?:\.\d{1,3})?(?![0-9]|\.[0-9])"
)
_LOCAL_PATH_ROOTS: Final[str] = r"(?:home|Users|root|srv/persist|opt|etc|var)/[A-Za-z0-9._-]+"
_HOME_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i:file://[^/\s?#]{0,256})/"
    + _LOCAL_PATH_ROOTS
    + r"|(?<![A-Za-z0-9_./-])-(?:I|L|F|B|R|o|isystem|iquote|idirafter|include|imacros)/"
    + _LOCAL_PATH_ROOTS
    + r"|(?<![A-Za-z0-9_.])/"
    + _LOCAL_PATH_ROOTS
    + r"|(?<![A-Za-z0-9_./~])~/(?:[A-Za-z0-9._-]+)"
    + r"|(?i:(?<![A-Za-z0-9])[A-Z]:[\\/]Users[\\/][A-Za-z0-9._-]+)"
)
_SSH_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:ssh-(?:ed25519|rsa|dss)|ecdsa-sha2-nistp(?:256|384|521)|sk-ssh-ed25519@openssh\.com)\b"
)
_PRIVATE_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)-----" + r"(?:BEGIN|END)[ \t]+[A-Z0-9 -]{0,80}PRIVATE[ \t]+KEY(?:[ \t]+BLOCK)?-----"
)
_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,256}(?:@|%40)(?:[A-Za-z0-9-]{1,63}\.){1,10}[A-Za-z]{2,24}(?![A-Za-z0-9]|\.[A-Za-z0-9])"
)
# Cheap literal prefilter for the alternatives below (Bearer is case insensitive).
_TOKEN_TRIGGERS: Final = ("sk", "rk", "g", "A", "B", "b", "xox", "hf", "npm", "pypi")
_API_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9])"
    + r"sk"
    + r"-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{6,}"
    + r"|(?<![A-Za-z0-9])(?:sk|rk)"
    + r"_live_[A-Za-z0-9]{12,}"
    + r"|(?<![A-Za-z0-9])"
    + r"gh"
    + r"[pousr]_[A-Za-z0-9_]{6,}"
    + r"|(?<![A-Za-z0-9])"
    + r"github"
    + r"_pat_[A-Za-z0-9_]{6,}"
    + r"|(?<![A-Z0-9])(?:"
    + r"AK"
    + r"IA|"
    + r"AS"
    + r"IA)[0-9A-Z]{16}(?![A-Z0-9])"
    + r"|(?i:(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._~+/=-]{6,})"
    + r"|(?<![A-Za-z0-9])"
    + r"xox"
    + r"[abprs]-[A-Za-z0-9_-]{6,}"
    + r"|(?<![A-Za-z0-9])"
    + r"AI"
    + r"za[0-9A-Za-z_-]{16,}"
    + r"|(?<![A-Za-z0-9])(?:hf|npm)_[A-Za-z0-9]{16,}"
    + r"|(?<![A-Za-z0-9])pypi-[A-Za-z0-9_-]{16,}"
)
_JWT_HEADER_RE: Final[re.Pattern[str]] = re.compile(r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]++")
_JWT_BODY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\.[A-Za-z0-9_-]++\.[A-Za-z0-9_-]++|\.\.[A-Za-z0-9_-]++(?:\.[A-Za-z0-9_-]++){2})"
)
_SERVER_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:server[_ -]?id|hetzner[_ -]?(?:server[_ -]?)?id|daemon[_ -]?id|instance[_ -]?id)\b(?:\s*[:=]\s*[A-Za-z0-9_-]+)?"
    r"|(?<![A-Za-z0-9])(?:i-[0-9a-f]{8,17}|sg-[0-9a-f]{8,17})(?![A-Za-z0-9])"
)
_INTERNAL_CHAT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)"
    r"(?:^|[\s(])#(?:cc-[a-z0-9-]+|nyx-[a-z0-9-]+|coven)\b"
    r"|\b(?:cc-swarmlab(?:-2)?|nyx-swarmlab|sol-local)\b"
    r"|\bdiscord(?::channel:\d{15,22}|\.com/channels/\d{15,22})\b"
    r"|<#(?:\d{15,22})>|<@!?(?:\d{15,22})>"
    r"|\b(?:discord[_ -]?)?(?:channel|guild)[_ -]?id\s*[:=]\s*\d{15,22}\b"
    r"|(?:^|[\s(])@(?:0xsolace_?|wakesync|shad0w)\b"
    r"|\bagent:main:discord\b"
)
_DISCORD_SNOWFLAKE_RE: Final[re.Pattern[str]] = re.compile(r"(?<!\d)\d{17,20}(?!\d)")
_PRIVATE_REPO_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:git@|ssh://)\S+|\b(?:swarmlab-orch|open-note-website|strata-reserve)\b"
)
_BANNED_COPY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b300[-_\s]?VMs?\b|\brobot[-_\s]?swarm\b|\b241\+?\s*faults?\b"
)

_FORBIDDEN_KEY_NAMES: Final[frozenset[str]] = frozenset(
    {
        "server_id",
        "hetzner_id",
        "hetzner_server_id",
        "daemon_id",
        "witness_pubkey_hex",
        "signer_pubkey_hex",
        "ssh_key",
        "ssh_host_key",
        "private_key",
        "ip",
        "ipv4",
        "ipv6",
        "ip_address",
        "tailscale_ip",
        "discord_channel_id",
        "channel_id",
        "guild_id",
    }
)


def _has_ipv4(text: str) -> bool:
    for match in _IPV4_CANDIDATE_RE.finditer(text):
        try:
            ipaddress.IPv4Address(match.group(0))
            return True
        except ValueError:
            continue
    return False


def _is_valid_ipv6_candidate(candidate: str) -> bool:
    if not candidate or len(candidate) > 96:
        return False
    if candidate.endswith(":") and not candidate.endswith("::"):
        candidate = candidate[:-1]
    addr, has_zone, zone = candidate.partition("%")
    if has_zone and not _IPV6_ZONE_RE.fullmatch(zone):
        return False
    if addr.count(":") < 2:
        return False
    try:
        ipaddress.IPv6Address(addr)
        return True
    except ValueError:
        pass
    # Catch unbracketed full 8-group IPv6 with trailing :port (e.g. ...:7334:443).
    if addr.count(":") == 8 and _IPV6_PORT_SUFFIX_RE.search(addr):
        stripped = addr.rsplit(":", 1)[0]
        try:
            ipaddress.IPv6Address(stripped)
            return True
        except ValueError:
            return False
    return False


def _has_ipv6(text: str) -> bool:
    if ":" not in text:
        return False
    for bmatch in _IPV6_BRACKET_RE.finditer(text):
        if _is_valid_ipv6_candidate(bmatch.group(1)):
            return True
    for raw_tok in _IPV6_TOKEN_SPLIT_RE.split(text):
        if raw_tok.count(":") < 2:
            continue
        clean = raw_tok.strip("._-")
        if clean.endswith(":") and not clean.endswith("::"):
            clean = clean[:-1].strip("._-")
        if clean.count(":") < 2:
            continue
        if _is_valid_ipv6_candidate(clean):
            return True
        # Catch single-colon prefix forms like `host:2a01:4f8:c2c:1d5a::1`,
        # `host:2001:0db8:...:7334`, and `host:::1` while never splitting
        # identifier `::` paths like `Foo::new` or `std::fs`.
        # Bound to the last 9 single-colon boundaries so scanning stays O(N).
        n = len(clean)
        boundaries: list[int] = []
        idx = clean.rfind(":")
        while idx > 0 and len(boundaries) < 9:
            prev_is_colon = clean[idx - 1] == ":"
            next_is_colon = idx + 1 < n and clean[idx + 1] == ":"
            if not prev_is_colon and (not next_is_colon or clean[idx : idx + 3] == ":::"):
                boundaries.append(idx)
            idx = clean.rfind(":", 0, idx)
        for b_idx in boundaries:
            if _is_valid_ipv6_candidate(clean[b_idx + 1 :].strip("._-")):
                return True
    return False


def _has_jwt(text: str) -> bool:
    # Consume each header run once, even when the body is absent. Every possible
    # nested -eyJ prefix in that run would end at the same delimiter.
    return (
        "eyJ" in text
        and "." in text
        and any(_JWT_BODY_RE.match(text, m.end()) for m in _JWT_HEADER_RE.finditer(text))
    )


def _scan_text(
    text: str,
    field_path: str,
    out: set[LeakFinding],
    *,
    tokens_only: bool = False,
) -> None:
    if not text:
        return
    seen_views, too_deep = _decode_text_views(text)

    if too_deep:
        out.add(LeakFinding("nested_encoding", field_path))

    for view in seen_views:
        if "\u2014" in view:
            out.add(LeakFinding("em_dash", field_path))
        if _BANNED_COPY_RE.search(view):
            out.add(LeakFinding("banned_copy_term", field_path))
        if _PRIVATE_HOST_RE.search(view):
            out.add(LeakFinding("private_hostname", field_path))
        if "." in view and _has_ipv4(view):
            out.add(LeakFinding("ipv4_address", field_path))
        if _has_ipv6(view):
            out.add(LeakFinding("ipv6_address", field_path))
        if ("/" in view or "\\" in view) and _HOME_PATH_RE.search(view):
            out.add(LeakFinding("home_path", field_path))
        if _SSH_KEY_RE.search(view):
            out.add(LeakFinding("ssh_key", field_path))
        if "-----" in view and _PRIVATE_KEY_RE.search(view):
            out.add(LeakFinding("private_key", field_path))
        if ("@" in view or "%40" in view) and _EMAIL_RE.search(view):
            out.add(LeakFinding("email_address", field_path))
        if _has_jwt(view) or (
            any(prefix in view for prefix in _TOKEN_TRIGGERS) and _API_TOKEN_RE.search(view)
        ):
            out.add(LeakFinding("api_token", field_path))
        if _SERVER_ID_RE.search(view):
            out.add(LeakFinding("server_id", field_path))
        if _INTERNAL_CHAT_RE.search(view):
            out.add(LeakFinding("internal_chat_ref", field_path))
        if _PRIVATE_REPO_RE.search(view):
            out.add(LeakFinding("private_repo_url", field_path))

        # The shared guard retries every -eyJ prefix. We already checked JWS/JWE
        # above, so mask repeated triggers without changing token boundaries.
        cred_view, _ = normalize_for_detection(view)
        cred_view = cred_view.replace("eyJ", "exJ") if cred_view.count("eyJ") > 4 else view
        cred_reason = detect_credential(cred_view, tokens_only=tokens_only)
        if cred_reason is not None:
            out.add(LeakFinding(f"credential_{cred_reason}", field_path))


def _common_path(path_a: str, path_b: str) -> str:
    if path_a == path_b:
        return path_a
    parts_a = path_a.split(".")
    parts_b = path_b.split(".")
    shared: list[str] = []
    for a, b in zip(parts_a, parts_b, strict=False):
        if a != b:
            break
        shared.append(a)
    return ".".join(shared) if shared else "$"


def scan_public_payload(payload: object) -> tuple[LeakFinding, ...]:
    """Recursively scan ``payload`` for secrets, private identifiers, and banned copy.

    Returns a deterministically sorted tuple of :class:`LeakFinding` ``(rule, field_path)``
    entries. Never includes matched values or untrusted key names in its output.
    """
    if isinstance(payload, BaseModel):
        root: object = payload.model_dump(mode="json", by_alias=True)
    else:
        root = payload

    findings: set[LeakFinding] = set()
    leaves: list[tuple[str, str]] = []
    visited = 0
    node_cap_exceeded = False
    # Keep repeated labels and references cheap without caching any data across calls.
    clean: set[tuple[str, bool]] = set()

    def scan(text: str, path: str, *, joined: bool = False) -> None:
        if (text, joined) in clean:
            return
        hits: set[LeakFinding] = set()
        _scan_text(text, path, hits, tokens_only=joined)
        findings.update(hits)
        if not hits and len(clean) < 4096 and len(text) <= 6146:
            clean.add((text, joined))

    def walk(value: object, path: str, depth: int) -> None:
        nonlocal visited, node_cap_exceeded
        if node_cap_exceeded:
            return
        visited += 1
        if visited > _MAX_SCAN_NODES:
            node_cap_exceeded = True
            findings.add(LeakFinding("max_nodes_exceeded", path))
            return
        if depth > _MAX_SCAN_DEPTH:
            findings.add(LeakFinding("max_depth_exceeded", path))
            return

        if value is None or isinstance(value, (bool, int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                findings.add(LeakFinding("non_finite_number", path))
            return
        if isinstance(value, str):
            scan(value, path)
            leaves.append((path, value))
            return
        if isinstance(value, (bytes, bytearray)):
            findings.add(LeakFinding("unsupported_payload_type", path))
            return
        if isinstance(value, Mapping):
            mapping = cast(Mapping[object, object], value)
            direct_strings: list[str] = []
            for raw_key, child in mapping.items():
                if node_cap_exceeded:
                    return
                key = str(raw_key)
                key_lower = key.lower()
                key_is_forbidden = key_lower in _FORBIDDEN_KEY_NAMES
                key_is_cred = len(key) > 128 or classify_credential_key(key) != "none"
                scan(key, f"{path}.<key>")
                key_is_safe_path = (
                    key in _ALLOWED_FIELD_NAMES and not key_is_forbidden and not key_is_cred
                )
                child_path = f"{path}.{key}" if key_is_safe_path else f"{path}.<key>"

                if key_is_forbidden:
                    findings.add(LeakFinding("forbidden_field_name", child_path))
                if key_is_cred:
                    findings.add(LeakFinding("credential_field_name", child_path))
                if (
                    ("channel" in key_lower or "discord" in key_lower or "guild" in key_lower)
                    and isinstance(child, (str, int))
                    and not isinstance(child, bool)
                    and _DISCORD_SNOWFLAKE_RE.search(str(child))
                ):
                    findings.add(LeakFinding("internal_chat_ref", child_path))
                if isinstance(child, str):
                    direct_strings.append(child)
                walk(child, child_path, depth + 1)
            if not node_cap_exceeded and len(direct_strings) >= 2:
                for sep in ("", " "):
                    scan(sep.join(direct_strings), f"{path}.*", joined=True)
            return
        if isinstance(value, Sequence):
            seq = cast(Sequence[object], value)
            if (
                len(seq) == 2
                and isinstance(seq[0], str)
                and len(seq[0]) <= 128
                and classify_credential_key(seq[0]) != "none"
                and seq[1] is not None
                and seq[1] != ""
                and not isinstance(seq[1], bool)
            ):
                findings.add(LeakFinding("credential_field_name", path))
            direct_strings = []
            for idx, item in enumerate(seq):
                if node_cap_exceeded:
                    return
                item_path = f"{path}[{idx}]"
                if isinstance(item, str):
                    direct_strings.append(item)
                walk(item, item_path, depth + 1)
            if not node_cap_exceeded and len(direct_strings) >= 2:
                for sep in ("", " "):
                    scan(sep.join(direct_strings), f"{path}[*]", joined=True)
            return
        # Unknown container or object type fails closed.
        findings.add(LeakFinding("unsupported_payload_type", path))

    walk(root, "$", 0)

    # Catch secrets split across adjacent or nested leaf strings (2-way and 3-way splits).
    if not node_cap_exceeded:
        leaf_count = len(leaves)
        for i in range(leaf_count - 1):
            p0, s0 = leaves[i]
            p1, s1 = leaves[i + 1]
            pair_path = _common_path(p0, p1)
            scan(s0 + s1, pair_path, joined=True)
            scan(f"{s0} {s1}", pair_path, joined=True)
            if i + 2 < leaf_count:
                p2, s2 = leaves[i + 2]
                triple_path = _common_path(pair_path, p2)
                scan(s0 + s1 + s2, triple_path, joined=True)
                scan(f"{s0} {s1} {s2}", triple_path, joined=True)

    return tuple(sorted(findings, key=lambda f: (f.field_path, f.rule)))


def assert_public_safe(payload: object) -> None:
    """Fail closed with :class:`PublicLeakError` if any leak rule matches ``payload``."""
    findings = scan_public_payload(payload)
    if findings:
        raise PublicLeakError(findings)


# ---------------------------------------------------------------------------
# Strict JSON parsers
# ---------------------------------------------------------------------------


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON object key")
        out[key] = value
    return out


def _reject_non_finite_constant(_token: str) -> object:
    raise ValueError("non-finite JSON constant not allowed")


def _loads_strict_bounded(raw: str | bytes, max_bytes: int, label: str) -> object:
    raw_bytes = raw.encode("utf-8") if isinstance(raw, str) else raw
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"{label} exceeds {max_bytes} bytes")
    text = raw_bytes.decode("utf-8")
    return cast(
        object,
        json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        ),
    )


def parse_mission_document(
    raw: str | bytes,
    *,
    check_public_safe: bool = True,
) -> MissionDocument:
    """Parse, validate, and optionally leak-check a ``swarmlab.mission.v1`` payload."""
    data = _loads_strict_bounded(raw, MAX_MISSION_BYTES, MISSION_SCHEMA_V1)
    if check_public_safe:
        assert_public_safe(data)
    doc = MissionDocument.model_validate(data)
    if check_public_safe:
        assert_public_safe(doc)
    return doc


def parse_pulse_document(
    raw: str | bytes,
    *,
    check_public_safe: bool = True,
) -> PulseDocument:
    """Parse, validate, and optionally leak-check a ``swarmlab.pulse.v1`` payload."""
    data = _loads_strict_bounded(raw, MAX_PULSE_BYTES, PULSE_SCHEMA_V1)
    if check_public_safe:
        assert_public_safe(data)
    doc = PulseDocument.model_validate(data)
    if check_public_safe:
        assert_public_safe(doc)
    return doc


def parse_public_vocabulary(
    raw: str | bytes,
    *,
    check_public_safe: bool = True,
) -> PublicVocabulary:
    """Parse, validate, and optionally leak-check a ``swarmlab.exhibit-vocabulary.v1`` payload."""
    data = _loads_strict_bounded(raw, MAX_VOCABULARY_BYTES, VOCABULARY_SCHEMA_V1)
    if check_public_safe:
        assert_public_safe(data)
    doc = PublicVocabulary.model_validate(data)
    if check_public_safe:
        assert_public_safe(doc)
    return doc


def parse_exhibit_document(
    raw: str | bytes,
    *,
    check_public_safe: bool = True,
) -> ExhibitDocument:
    """Parse, validate, and optionally leak-check a ``swarmlab.exhibit.v1`` payload."""
    data = _loads_strict_bounded(raw, MAX_EXHIBIT_BYTES, EXHIBIT_SCHEMA_V1)
    if check_public_safe:
        assert_public_safe(data)
    doc = ExhibitDocument.model_validate(data)
    if check_public_safe:
        assert_public_safe(doc)
    return doc
