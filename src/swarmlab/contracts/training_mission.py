"""Public Slice 3 training, elastic inference and promotion evidence.

Counters are nonnegative JSON-safe integers. Steps strictly increase; observed
cumulative tokens, elapsed seconds and USD never decrease. Loss and reward are signed
and bounded by +/- (2**53 - 1). Held-out scores are in [0, 1]; deltas and
interval endpoints in [-1, 1]. Promotion names the candidate step (not necessarily
the last step) and claims a baseline score. The positive interval must contain
the claimed delta, checked against that step's gain to absolute tolerance 1e-9.
The same arithmetic applies whenever step, baseline and delta are supplied.
Point metrics, rung measurements and non-promoting evidence may be absent
when not collected yet; canonical output uses null, never synthetic zero.
Rung rates are tokens/second and USD/million tokens, latency milliseconds,
cold start seconds, cache hit percentage 0..100. Times are UTC to seconds.

Dataset and config digests are recorded, not compared to external artifacts,
evaluations or curves. Link hashes cover canonical typed {previous_sha256,
evidence}, starting at null: a float sent as 0 hashes as 0.0. A verified
prefix has intact hashes, ordered typed evidence and consistent references:
two distinct runs, evaluators and receipts reproduce positive gain on the same
baseline and candidate models, allowing a fresh baseline score on rerun. A
distinct later swarm uses that candidate. Prefixes can record unfinished work.
Document hashes cover every canonical field including
schema, nulls and closure. This checks consistency, not artifact authenticity,
actual execution, evaluator independence in reality or statistical validity.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Final, Literal, Self, cast

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from swarmlab.contracts.mission_control import (
    MAX_MISSION_CURVE_POINTS,
    assert_public_safe,
    canonical_mission_bytes,
    mission_sha256,
)

MAX_TRAINING_BYTES: Final = 1024 * 1024
MAX_SERIES_POINTS: Final = 512
_MAX_INTEGER: Final = 2**53 - 1
DELTA_ABS_TOLERANCE: Final = 1e-9

type Count = Annotated[int, Field(ge=0, le=_MAX_INTEGER)]
type Metric = Annotated[float, Field(ge=0, le=_MAX_INTEGER)]
type SignedMetric = Annotated[float, Field(ge=-_MAX_INTEGER, le=_MAX_INTEGER)]
type Score = Annotated[float, Field(ge=0, le=1)]
type Delta = Annotated[float, Field(ge=-1, le=1)]
type Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
type Label = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")]


def _model_id(value: str) -> str:
    if ".." in value:
        raise ValueError("invalid base model name")
    return value


type ModelId = Annotated[
    str,
    Field(pattern=r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?$", max_length=128),
    AfterValidator(_model_id),
]


def _array(value: object) -> object:
    return tuple(cast(list[object], value)) if isinstance(value, list) else value


def _utc(value: object) -> object:
    if isinstance(value, str):
        try:
            if datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").isoformat() + "Z" == value:
                return value
        except ValueError:
            pass
    raise ValueError("expected UTC timestamp")


type Timestamp = Annotated[str, BeforeValidator(_utc)]


class _Record(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        hide_input_in_errors=True,
        revalidate_instances="always",
        populate_by_name=True,
        serialize_by_alias=True,
    )

    @model_validator(mode="before")
    @classmethod
    def _keys(cls, value: object) -> object:
        if isinstance(value, Mapping):
            keys = cast(Mapping[object, object], value)
            if any(
                k not in cls.model_fields
                and not any(f.alias == k for f in cls.model_fields.values())
                for k in keys
            ):
                raise ValueError("unexpected field <key>")
            return keys
        return value


class _Document(_Record):
    @model_validator(mode="after")
    def _public(self) -> Self:
        assert_public_safe(self)
        if (
            len(canonical_mission_bytes(self.model_dump(mode="json", by_alias=True)))
            > MAX_TRAINING_BYTES
        ):
            raise ValueError("canonical training document too large")
        return self


class TrainingPoint(_Record):
    step: Count
    tokens: Count | None = None
    train_loss: SignedMetric | None = None
    reward_mean: SignedMetric | None = None
    held_out_score: Score | None = None
    wall_s: Metric | None = None
    usd: Metric | None = None


class Promotion(_Record):
    decision: Literal["pending", "reject", "promote"]
    candidate_sha256: Digest | None = None
    candidate_step: Count | None = None
    baseline_score: Score | None = None
    receipt_id: Label | None = None
    held_out_delta: Delta | None = None
    interval: Annotated[tuple[Delta, Delta], BeforeValidator(_array)] | None = None

    @model_validator(mode="after")
    def _gain(self) -> Self:
        if self.interval is not None and not (
            self.held_out_delta is not None
            and self.interval[0] <= self.held_out_delta <= self.interval[1]
        ):
            raise ValueError("interval must contain held-out delta")
        if self.decision == "promote" and (
            not self.candidate_sha256
            or self.candidate_step is None
            or self.baseline_score is None
            or not self.receipt_id
            or self.interval is None
            or self.interval[0] <= 0
        ):
            raise ValueError("promotion requires receipted positive held-out gain")
        return self


class TrainingSeries(_Record):
    run_id: Label
    arm: Label
    seed: Count
    base_model: ModelId
    dataset_sha256: Digest
    config_sha256: Digest
    points: Annotated[
        tuple[TrainingPoint, ...],
        BeforeValidator(_array),
        Field(min_length=1, max_length=MAX_SERIES_POINTS),
    ]
    promotion: Promotion

    @model_validator(mode="after")
    def _order(self) -> Self:
        last_step = -1
        last: dict[str, float] = {}
        for point in self.points:
            if point.step <= last_step:
                raise ValueError("steps must increase")
            last_step = point.step
            for key, value in (
                ("tokens", point.tokens),
                ("wall_s", point.wall_s),
                ("usd", point.usd),
            ):
                if value is not None:
                    if value < last.get(key, 0):
                        raise ValueError("cumulative measurement decreased")
                    last[key] = value
        step = self.promotion.candidate_step
        baseline = self.promotion.baseline_score
        delta = self.promotion.held_out_delta
        if step is not None and baseline is not None and delta is not None:
            score = next((p.held_out_score for p in self.points if p.step == step), None)
            if score is None or abs((score - baseline) - delta) > DELTA_ABS_TOLERANCE:
                raise ValueError("candidate step does not support claimed held-out delta")
            if self.promotion.decision == "promote" and score <= baseline:
                raise ValueError("promotion requires positive measured gain")
        return self


class TrainingCurveDocument(_Document):
    schema_id: Literal["swarmlab.training-curve.v1"] = Field(alias="schema")
    series: Annotated[
        tuple[TrainingSeries, ...],
        BeforeValidator(_array),
        Field(min_length=1, max_length=MAX_MISSION_CURVE_POINTS),
    ]

    @model_validator(mode="after")
    def _bundle(self) -> Self:
        if sum(len(s.points) for s in self.series) > MAX_MISSION_CURVE_POINTS:
            raise ValueError("too many points in bundle")
        if len({(s.run_id, s.arm, s.seed) for s in self.series}) != len(self.series):
            raise ValueError("duplicate series")
        return self


class ElasticInferMetricsDocument(_Document):
    schema_id: Literal["swarmlab.elastic_infer_metrics.v1"] = Field(alias="schema")
    gpu_count: Annotated[int, Field(ge=1, le=_MAX_INTEGER)]
    hardware_class: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
    measured_at: Timestamp
    aggregate_tok_s: Metric | None = None
    prefix_cache_hit_pct: Annotated[float, Field(ge=0, le=100)] | None = None
    ttft_p50_ms: Metric | None = None
    ttft_p95_ms: Metric | None = None
    usd_per_mtok: Metric | None = None
    preemptions: Count | None = None
    cold_start_s: Metric | None = None

    @model_validator(mode="after")
    def _percentiles(self) -> Self:
        if (
            self.ttft_p50_ms is not None
            and self.ttft_p95_ms is not None
            and self.ttft_p50_ms > self.ttft_p95_ms
        ):
            raise ValueError("p50 exceeds p95")
        return self


class Traces(_Record):
    kind: Literal["traces"]
    dataset_sha256: Digest


class FixedConfig(_Record):
    kind: Literal["config"]
    config_sha256: Digest


class Evaluation(_Record):
    kind: Literal["gain", "rerun"]
    run_id: Label
    evaluator_id: Label
    receipt_id: Label
    candidate_sha256: Digest
    baseline_sha256: Digest
    baseline_score: Score
    held_out_score: Score
    measured_at: Timestamp

    @model_validator(mode="after")
    def _positive(self) -> Self:
        if (
            self.candidate_sha256 == self.baseline_sha256
            or self.held_out_score <= self.baseline_score
        ):
            raise ValueError("expected gain over distinct baseline")
        return self


class SwarmUse(_Record):
    kind: Literal["swarm"]
    run_id: Label
    model_sha256: Digest
    started_at: Timestamp


_LINK_ORDER: Final = ("traces", "config", "gain", "rerun", "swarm")


def _known_kind(value: object) -> object:
    # Pydantic's union_tag_invalid echoes the tag even with hide_input_in_errors.
    if isinstance(value, Mapping):
        value = cast(Mapping[object, object], value)
        kind: object = value.get("kind")
    else:
        kind = getattr(value, "kind", None)
    if not isinstance(kind, str) or kind not in _LINK_ORDER:
        raise ValueError("invalid evidence kind")
    return value


type Evidence = Annotated[
    Traces | FixedConfig | Evaluation | SwarmUse,
    Field(discriminator="kind"),
    BeforeValidator(_known_kind),
]


def link_sha256(previous_sha256: str | None, evidence: Evidence) -> str:
    """Commit to this evidence and its entire preceding prefix."""
    return mission_sha256(
        {"previous_sha256": previous_sha256, "evidence": evidence.model_dump(mode="json")}
    )


class PromotionLink(_Record):
    previous_sha256: Digest | None
    evidence: Evidence
    sha256: Digest

    @model_validator(mode="after")
    def _digest(self) -> Self:
        if self.sha256 != link_sha256(self.previous_sha256, self.evidence):
            raise ValueError("link digest mismatch")
        return self


class PromotionChainDocument(_Document):
    schema_id: Literal["swarmlab.promotion_chain.v1"] = Field(alias="schema")
    links: Annotated[tuple[PromotionLink, ...], BeforeValidator(_array), Field(max_length=5)]
    loop_closed: bool

    @model_validator(mode="after")
    def _verify(self) -> Self:
        previous = None
        gain: Evaluation | None = None
        rerun: Evaluation | None = None
        for index, link in enumerate(self.links):
            item = link.evidence
            if item.kind != _LINK_ORDER[index] or link.previous_sha256 != previous:
                raise ValueError("broken promotion prefix")
            previous = link.sha256
            if isinstance(item, Evaluation):
                if gain is None:
                    gain = item
                elif (
                    item.run_id == gain.run_id
                    or item.evaluator_id == gain.evaluator_id
                    or item.receipt_id == gain.receipt_id
                    or item.measured_at <= gain.measured_at
                    or item.candidate_sha256 != gain.candidate_sha256
                    or item.baseline_sha256 != gain.baseline_sha256
                ):
                    raise ValueError("inconsistent or non-independent rerun")
                else:
                    rerun = item
            if isinstance(item, SwarmUse) and (
                gain is None
                or rerun is None
                or item.run_id in (gain.run_id, rerun.run_id)
                or item.started_at <= rerun.measured_at
                or item.model_sha256 != gain.candidate_sha256
            ):
                raise ValueError("expected later swarm using candidate")
        if self.loop_closed != (len(self.links) == len(_LINK_ORDER)):
            raise ValueError("closure disagrees with verified links")
        return self


type TrainingDocument = TrainingCurveDocument | ElasticInferMetricsDocument | PromotionChainDocument


def canonical_training_bytes(doc: TrainingDocument) -> bytes:
    """Canonical UTF-8 bytes, including unmeasured nulls."""
    return canonical_mission_bytes(_validated_payload(doc))


def training_sha256(doc: TrainingDocument) -> str:
    return mission_sha256(_validated_payload(doc))


def _validated_payload(doc: TrainingDocument) -> Mapping[str, object]:
    # Frozen records still have model_copy(update=...), which skips validation.
    return type(doc).model_validate(doc).model_dump(mode="json", by_alias=True)


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def _constant(_: str) -> object:
    raise ValueError("invalid constant")


def parse_training_document(raw: str | bytes) -> TrainingDocument:
    """Bound before decoding, scan both wire and validated representations."""
    if len(raw) > MAX_TRAINING_BYTES:
        raise ValueError("training document too large")
    try:
        data = raw.encode() if isinstance(raw, str) else raw
        if len(data) > MAX_TRAINING_BYTES:
            raise ValueError("training document too large")
        payload: object = json.loads(
            data.decode(), object_pairs_hook=_unique, parse_constant=_constant
        )
        assert_public_safe(payload)
        if isinstance(payload, dict):
            obj = cast(dict[str, object], payload)
            match obj.get("schema"):
                case "swarmlab.training-curve.v1":
                    return TrainingCurveDocument.model_validate(obj)
                case "swarmlab.elastic_infer_metrics.v1":
                    return ElasticInferMetricsDocument.model_validate(obj)
                case "swarmlab.promotion_chain.v1":
                    return PromotionChainDocument.model_validate(obj)
                case _:
                    pass
    except (ValueError, OverflowError, RecursionError):
        pass
    raise ValueError("invalid public training document")
