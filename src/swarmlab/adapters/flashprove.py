"""Layer 2 adapter for the FlashProve CPU verifier hot-path problem.

This module does three things:

1. Parses FlashProve ``research/results.yaml`` (schema version 1) into frozen,
   strictly validated models. Any schema violation raises
   :class:`FlashProveAdapterError`.
2. Imports a published CPU verifier number as a *baseline*. Imported numbers are
   claims made by another project. They are never Witness receipts, never carry
   ``EvidenceLevel.VERIFIED_ORACLE``, and never produce a
   ``VerificationReceipt``. Only the independent Witness replaying the frozen
   verifier can do that.
3. Builds the frozen ``flashprove-cpu-verifier`` :class:`ProblemSpec` and pins it
   with a content-addressed lock (``problems/flashprove/lock.json``).

The module reads only the bundled stdout gate and caller-supplied YAML or lock files.
It never prints, never runs subprocesses, and never touches the network.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import operator
import re
from collections.abc import Callable, Iterator
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from yaml.constructor import ConstructorError

from swarmlab.contracts.hashing import CanonicalizationError, canonical_sha256
from swarmlab.contracts.models import EvidenceLevel, MetricDirection, ProblemSpec, VerifierSpec

__all__ = [
    "DEFAULT_ALLOWED_PATHS",
    "DEFAULT_BASELINE_METRIC",
    "DEFAULT_BASELINE_METRIC_NAME",
    "DEFAULT_BASELINE_RESULT_ID",
    "DEFAULT_FROZEN_PATHS",
    "DEFAULT_REPO_URL",
    "DEFAULT_VERIFIER_COMMAND",
    "LOCK_KIND",
    "LOCK_PINNED_FIELDS",
    "MAX_LOCK_BYTES",
    "MAX_RESULTS_BYTES",
    "MAX_YAML_DEPTH",
    "METRIC_KEY",
    "PROBLEM_ID",
    "FlashProveAdapterError",
    "FlashProveBaseline",
    "FlashProveHardware",
    "FlashProveMetric",
    "FlashProveResultEntry",
    "FlashProveResultsFile",
    "FlashProveSpread",
    "ImportedEvidence",
    "ProblemLock",
    "build_flashprove_cpu_verifier_problem",
    "compute_problem_lock_digest",
    "extract_cpu_verifier_baseline",
    "parse_flashprove_results_yaml",
    "render_problem_lock",
    "verify_problem_lock",
]

PROBLEM_ID = "flashprove-cpu-verifier"
METRIC_KEY = "verify_wall_s"
DEFAULT_REPO_URL = "https://github.com/wakesync/flashprove"
DEFAULT_BASELINE_RESULT_ID = "cpu-verifier-inline-limbs"
DEFAULT_BASELINE_METRIC_NAME = "verify_wall_candidate_j1"
DEFAULT_BASELINE_METRIC = 2.145
# Upstream ``DEFAULT_TOTAL_TIMEOUT_S`` is 900 s. The Witness deadline sits 300 s
# above it so a run near the upstream budget ends with upstream's own diagnostic
# FAIL instead of racing the Witness kill (interpreter and gate startup, guest
# boot). Fleet callers must forward this value: the worker daemon's /v1/verify
# ``timeout_s`` defaults to 120 s.
UPSTREAM_TOTAL_TIMEOUT_SECONDS = 900
DEFAULT_TIMEOUT_SECONDS = 1200

# The generic Witness only requires a finite metric. Lock the pack-specific
# validator into argv so it runs before scoring, without a SwarmLab install
# in the FlashProve guest or an upward import from the Witness.
_STDOUT_GATE = Path(__file__).with_name("_flashprove_verifier.py").read_text(encoding="utf-8")
_GATE_COMMAND = ("python3", "-I", "-B", "-c", _STDOUT_GATE)
DEFAULT_VERIFIER_COMMAND: tuple[str, ...] = (
    *_GATE_COMMAND,
    "python3",
    "-B",
    "scripts/verify_cpu_hotpath.py",
)

# Editable: verifier and prover implementation only.
DEFAULT_ALLOWED_PATHS: tuple[str, ...] = ("verifier/**", "prover/**")

# Frozen: oracle, evidence, wrappers, and stored fixtures. The nested test and
# example trees under verifier/ and prover/ are frozen too, so that the broad
# allowed globs above can never reach known answers or stored proofs.
DEFAULT_FROZEN_PATHS: tuple[str, ...] = (
    "tests/**",
    "research/**",
    "scripts/**",
    "run_suite.py",
    "run_suite_test.py",
    "examples/**",
    "scales/**",
    "problems/**",
    "verifier/build.sh",
    "verifier/tests/**",
    "prover/tests/**",
    "prover/examples/**",
)

LOCK_KIND = "swarmlab.problem_lock.v1"
LOCK_PINNED_FIELDS: tuple[str, ...] = (
    "problem_id",
    "repo_url",
    "direction",
    "allowed_paths",
    "frozen_paths",
    "baseline_metric",
    "verifier",
)

MAX_RESULTS_BYTES = 16 * 1024 * 1024
MAX_LOCK_BYTES = 64 * 1024
MAX_YAML_DEPTH = 64

_SHA_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SLUG_RE = r"^[a-z0-9][a-z0-9._-]{0,127}$"
_LEGACY_OCTAL_RE = re.compile(r"^[+-]?0[0-7_]+$")


class FlashProveAdapterError(ValueError):
    """Raised on any malformed input, schema violation, or lock mismatch."""


class ImportedEvidence(StrEnum):
    """Trust label for a number imported from ``results.yaml``.

    Both values describe claims, not replays performed by SwarmLab.
    ``MEASURED_REPLAY`` means another lane replicated the measurement with a file
    receipt. ``CLAIMED_ONLY`` covers everything weaker.
    """

    CLAIMED_ONLY = "claimed_only"
    MEASURED_REPLAY = "measured_replay"


# Ceiling mapping onto the contract rubric. VERIFIED_ORACLE is unreachable by
# construction: only the Witness may award it.
_CONTRACT_LEVEL: dict[ImportedEvidence, EvidenceLevel] = {
    ImportedEvidence.CLAIMED_ONLY: EvidenceLevel.EXPLORATORY,
    ImportedEvidence.MEASURED_REPLAY: EvidenceLevel.REPLICATED,
}


def _reject_bool(value: object) -> object:
    """Accept only real YAML numbers: no booleans, no numeric strings."""
    if isinstance(value, bool):
        raise ValueError("booleans are not numbers")
    if value is not None and not isinstance(value, int | float):
        raise ValueError("expected a number")
    return value


def _reject_non_str(value: object, *, field_name: str, forbid_outer_ws: bool = False) -> str:
    """Require a non-blank string; reject bytes, non-strings, and blank text."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty or whitespace-only")
    if forbid_outer_ws and value != stripped:
        raise ValueError(f"{field_name} must not have leading or trailing whitespace")
    return value


def _reject_optional_non_str(
    value: object, *, field_name: str, forbid_outer_ws: bool = False, allow_blank: bool = True
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string or null")
    if not allow_blank and not value.strip():
        raise ValueError(f"{field_name} must not be empty or whitespace-only")
    if forbid_outer_ws and value != value.strip():
        raise ValueError(f"{field_name} must not have leading or trailing whitespace")
    return value


def _is_commit_message_source(source: str) -> bool:
    return source.strip().casefold() == "commit-message"


def _read_utf8_bounded(path: Path, max_bytes: int, label: str) -> str:
    """Read at most ``max_bytes`` UTF-8 bytes from ``path`` without trusting st_size."""
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise FlashProveAdapterError(f"{label} is too large")
    return raw.decode("utf-8")


def _format_validation_error(exc: ValidationError) -> str:
    """Format a bounded ValidationError summary without echoing raw hostile inputs."""
    parts: list[str] = []
    for err in exc.errors(include_input=False, include_url=False)[:5]:
        loc = ".".join(str(segment) for segment in err["loc"])
        msg = err["msg"]
        parts.append(f"{loc}: {msg}" if loc else msg)
    extra = len(exc.errors(include_input=False, include_url=False)) - len(parts)
    summary = "; ".join(parts)
    if extra > 0:
        summary = f"{summary} (+{extra} more)"
    return summary


def _finite(value: float | None) -> float | None:
    if value is not None and not math.isfinite(value):
        raise ValueError("non-finite number")
    return value


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FlashProveHardware(_Frozen):
    """One entry of the top-level ``hardware`` mapping."""

    kind: Literal["cpu", "gpu"]
    description: str = Field(min_length=1)

    @field_validator("description", mode="before")
    @classmethod
    def _desc(cls, value: object) -> str:
        return _reject_non_str(value, field_name="description")


class FlashProveSpread(_Frozen):
    """Either ``{sd, min, max}`` (any may be null) or ``{resolution}``."""

    sd: float | None = None
    min: float | None = None
    max: float | None = None
    resolution: float | None = None

    @field_validator("sd", "min", "max", "resolution", mode="before")
    @classmethod
    def _no_bool(cls, value: object) -> object:
        return _reject_bool(value)

    @field_validator("sd", "min", "max", "resolution")
    @classmethod
    def _is_finite(cls, value: float | None) -> float | None:
        return _finite(value)

    @model_validator(mode="after")
    def _one_shape(self) -> FlashProveSpread:
        stats = {"sd", "min", "max"} & self.model_fields_set
        if "resolution" in self.model_fields_set:
            if stats or self.resolution is None:
                raise ValueError("spread is either {sd, min, max} or {resolution}")
            if self.resolution <= 0:
                raise ValueError("spread resolution must be positive")
        else:
            if not stats:
                raise ValueError("empty spread mapping; use null")
            if self.sd is not None and self.sd < 0:
                raise ValueError("spread sd must be non-negative")
            if self.min is not None and self.max is not None and self.min > self.max:
                raise ValueError("spread min cannot exceed max")
        return self


class FlashProveMetric(_Frozen):
    """One machine-readable metric inside a result entry."""

    name: str = Field(min_length=1, max_length=256)
    series: str | None = None
    arm: str | None = None
    stat: Literal["single", "median", "mean", "max", "count"]
    value: float
    unit: Literal[
        "s", "B", "KiB", "MiB", "USD", "count", "exit_code", "abs_diff", "fraction", "ratio", "int"
    ]
    total: int | None = Field(default=None, ge=0)
    n: int = Field(ge=1)
    spread: FlashProveSpread | None
    hardware: str = Field(min_length=1)
    date: str
    commit: str
    source: str = Field(min_length=1)
    note: str | None = None

    @field_validator("name", "hardware", mode="before")
    @classmethod
    def _required_ids(cls, value: object) -> str:
        return _reject_non_str(value, field_name="metric field", forbid_outer_ws=True)

    @field_validator("source", mode="before")
    @classmethod
    def _source_str(cls, value: object) -> str:
        return _reject_non_str(value, field_name="source", forbid_outer_ws=True)

    @field_validator("series", "arm", "note", mode="before")
    @classmethod
    def _optional_text(cls, value: object) -> str | None:
        return _reject_optional_non_str(value, field_name="optional metric text")

    @field_validator("value", "total", "n", mode="before")
    @classmethod
    def _no_bool(cls, value: object) -> object:
        return _reject_bool(value)

    @field_validator("total", "n", mode="before")
    @classmethod
    def _integral(cls, value: object) -> object:
        if value is not None and not isinstance(value, int):
            raise ValueError("expected an integer")
        return value

    @field_validator("value")
    @classmethod
    def _value_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value

    @field_validator("date", mode="before")
    @classmethod
    def _date(cls, value: object) -> object:
        if isinstance(value, dt.datetime):
            raise ValueError("date must be YYYY-MM-DD, not a timestamp")
        if isinstance(value, dt.date):
            return value.isoformat()
        if isinstance(value, str):
            if not _DATE_RE.fullmatch(value):
                raise ValueError("date must be YYYY-MM-DD")
            dt.date.fromisoformat(value)
            return value
        raise ValueError("date must be YYYY-MM-DD")

    @field_validator("commit", mode="before")
    @classmethod
    def _commit(cls, value: object) -> str:
        text = _reject_non_str(value, field_name="commit", forbid_outer_ws=True)
        if not _SHA_RE.fullmatch(text):
            raise ValueError("commit must be a full 40 or 64 character lowercase hex SHA")
        return text

    @model_validator(mode="after")
    def _source_note(self) -> FlashProveMetric:
        if _is_commit_message_source(self.source) and not (self.note and self.note.strip()):
            raise ValueError("source 'commit-message' requires a note")
        return self


class FlashProveResultEntry(_Frozen):
    """One entry of ``results``."""

    id: str = Field(pattern=_SLUG_RE)
    title: str = Field(min_length=1)
    status: Literal["reproduced", "measured", "negative", "in progress", "done"]
    status_note: str | None = None
    replication: Literal["replicated", "unreplicated", "n/a"]
    replicated_by: str | None = None
    replication_note: str | None = None
    pr: int | None = Field(default=None, ge=1)
    pr_note: str | None = None
    summary: str = Field(min_length=1)
    conditions: str = Field(min_length=1)
    evidence: tuple[str, ...] = Field(min_length=1)
    evidence_note: str | None = None
    metrics: tuple[FlashProveMetric, ...]

    @field_validator("title", "summary", "conditions", mode="before")
    @classmethod
    def _required_text(cls, value: object) -> str:
        return _reject_non_str(value, field_name="result text field")

    @field_validator("replicated_by", mode="before")
    @classmethod
    def _replicated_by_str(cls, value: object) -> str | None:
        return _reject_optional_non_str(
            value, field_name="replicated_by", forbid_outer_ws=True, allow_blank=False
        )

    @field_validator("status_note", "replication_note", "pr_note", "evidence_note", mode="before")
    @classmethod
    def _optional_notes(cls, value: object) -> str | None:
        return _reject_optional_non_str(value, field_name="result note")

    @field_validator("evidence", mode="before")
    @classmethod
    def _evidence_items(cls, value: object) -> object:
        if isinstance(value, str | bytes) or not isinstance(value, list | tuple):
            raise ValueError("evidence must be a sequence of non-empty strings")
        cleaned: list[str] = []
        for item in cast(list[object] | tuple[object, ...], value):
            cleaned.append(_reject_non_str(item, field_name="evidence item"))
        return tuple(cleaned)

    @field_validator("pr", mode="before")
    @classmethod
    def _pr(cls, value: object) -> object:
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError("pr must be an integer or null")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> FlashProveResultEntry:
        has_replicated_by = bool(self.replicated_by and self.replicated_by.strip())
        if (self.replication == "replicated") != has_replicated_by:
            raise ValueError("replicated_by is required exactly when replication is replicated")
        if self.replication == "n/a" and self.status not in ("done", "in progress"):
            raise ValueError("replication n/a is only allowed for done or in progress")
        names = [metric.name for metric in self.metrics]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate metric name in result {self.id!r}")
        return self


class FlashProveResultsFile(_Frozen):
    """A whole ``research/results.yaml`` document, schema version 1."""

    schema_version: Literal[1]
    hardware: dict[str, FlashProveHardware] = Field(min_length=1)
    results: tuple[FlashProveResultEntry, ...]

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("schema_version must be the integer 1")
        return value

    @field_validator("hardware", mode="before")
    @classmethod
    def _hardware_keys(cls, value: object) -> object:
        if not isinstance(value, dict):
            raise ValueError("hardware must be a mapping")
        mapping = cast(dict[object, object], value)
        for key in mapping:
            _reject_non_str(key, field_name="hardware key", forbid_outer_ws=True)
        return mapping

    @model_validator(mode="after")
    def _references(self) -> FlashProveResultsFile:
        ids = [entry.id for entry in self.results]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate result id")
        for entry in self.results:
            for metric in entry.metrics:
                if metric.hardware not in self.hardware:
                    raise ValueError(
                        f"metric {entry.id}/{metric.name} names undeclared hardware"
                        f" {metric.hardware!r}"
                    )
        return self

    def get_result(self, result_id: str) -> FlashProveResultEntry:
        """Return the entry with ``result_id`` or raise ``FlashProveAdapterError``."""
        for entry in self.results:
            if entry.id == result_id:
                return entry
        raise FlashProveAdapterError(f"unknown result id {result_id!r}")


class FlashProveBaseline(_Frozen):
    """An imported, unverified baseline number. Never a Witness receipt."""

    result_id: str = Field(min_length=1)
    metric_name: str = Field(min_length=1)
    value: float
    unit: Literal["s"]
    stat: Literal["single", "median", "mean"]
    n: int = Field(ge=1)
    hardware: str = Field(min_length=1)
    hardware_kind: Literal["cpu"]
    commit: str
    source: str = Field(min_length=1)
    status: Literal["reproduced", "measured", "negative", "done"]
    replication: Literal["replicated", "unreplicated", "n/a"]
    evidence_level: ImportedEvidence
    contract_evidence_level: EvidenceLevel
    imported: Literal[True] = True
    witness_verified: Literal[False] = False

    @field_validator("result_id", "metric_name", "hardware", "source", mode="before")
    @classmethod
    def _required_str(cls, value: object) -> str:
        return _reject_non_str(value, field_name="baseline field", forbid_outer_ws=True)

    @field_validator("value", "n", mode="before")
    @classmethod
    def _no_bool(cls, value: object) -> object:
        return _reject_bool(value)

    @field_validator("n", mode="before")
    @classmethod
    def _integral_n(cls, value: object) -> object:
        if not isinstance(value, int):
            raise ValueError("expected an integer")
        return value

    @field_validator("value")
    @classmethod
    def _value_finite(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("baseline value must be finite and positive")
        return value

    @field_validator("commit", mode="before")
    @classmethod
    def _commit(cls, value: object) -> str:
        text = _reject_non_str(value, field_name="commit", forbid_outer_ws=True)
        if not _SHA_RE.fullmatch(text):
            raise ValueError("commit must be a full hex SHA")
        return text

    @model_validator(mode="after")
    def _trust_ceiling(self) -> FlashProveBaseline:
        if self.contract_evidence_level >= EvidenceLevel.VERIFIED_ORACLE:
            raise ValueError("imported baselines can never carry VERIFIED_ORACLE")
        if self.contract_evidence_level != _CONTRACT_LEVEL[self.evidence_level]:
            raise ValueError("contract_evidence_level does not match evidence_level")
        if self.evidence_level is ImportedEvidence.MEASURED_REPLAY and (
            _is_commit_message_source(self.source) or self.replication != "replicated"
        ):
            raise ValueError("MEASURED_REPLAY needs a replicated result with a file source")
        return self


class ProblemLock(_Frozen):
    """Contents of ``problems/<name>/lock.json``."""

    kind: Literal["swarmlab.problem_lock.v1"]
    problem_id: str = Field(pattern=_SLUG_RE)
    spec_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pinned_fields: tuple[str, ...]

    @field_validator("pinned_fields")
    @classmethod
    def _fields(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if value != LOCK_PINNED_FIELDS:
            raise ValueError("pinned_fields does not match this adapter's lock contract")
        return value


class _StrictLoader(yaml.SafeLoader):
    """Safe loader rejecting merges, binary tags, duplicate keys, and YAML 1.1 numeric quirks."""


def _validate_yaml_events(text: str) -> None:
    """Walk the YAML event stream iteratively to reject anchors, aliases, merges, and deep nesting."""
    parse_events = cast(Callable[..., Iterator[object]], operator.attrgetter("parse")(yaml))
    depth = 0
    for event in parse_events(text, Loader=_StrictLoader):
        if isinstance(event, yaml.AliasEvent):
            raise FlashProveAdapterError("YAML aliases are forbidden")
        if isinstance(event, yaml.NodeEvent):
            anchor = cast(object, event.anchor)
            if anchor is not None:
                raise FlashProveAdapterError("YAML anchors are forbidden")
        if isinstance(event, yaml.ScalarEvent):
            tag = cast(object, event.tag)
            if tag == "tag:yaml.org,2002:binary":
                raise FlashProveAdapterError("YAML !!binary tags are forbidden")
            if tag == "tag:yaml.org,2002:merge":
                raise FlashProveAdapterError("YAML merge keys are forbidden")
        if isinstance(event, yaml.CollectionStartEvent):
            tag = cast(object, event.tag)
            if tag == "tag:yaml.org,2002:binary":
                raise FlashProveAdapterError("YAML !!binary tags are forbidden")
            depth += 1
            if depth > MAX_YAML_DEPTH:
                raise FlashProveAdapterError(f"YAML nesting exceeds maximum depth {MAX_YAML_DEPTH}")
        elif isinstance(event, yaml.CollectionEndEvent):
            depth = max(0, depth - 1)


def _reject_merge_tag(loader: yaml.SafeLoader, node: yaml.Node) -> object:
    del loader, node
    raise FlashProveAdapterError("YAML merge keys are forbidden")


def _reject_binary_tag(loader: yaml.SafeLoader, node: yaml.Node) -> object:
    del loader, node
    raise FlashProveAdapterError("YAML !!binary tags are forbidden")


def _construct_strict_int(loader: yaml.SafeLoader, node: yaml.Node) -> int:
    if not isinstance(node, yaml.ScalarNode):
        raise ConstructorError(None, None, "expected scalar integer", node.start_mark)
    raw = str(node.value)
    if ":" in raw:
        raise FlashProveAdapterError("YAML 1.1 sexagesimal numbers are forbidden")
    if _LEGACY_OCTAL_RE.fullmatch(raw):
        raise FlashProveAdapterError("YAML 1.1 legacy octal numbers are forbidden")
    return int(loader.construct_yaml_int(node))


def _construct_strict_float(loader: yaml.SafeLoader, node: yaml.Node) -> float:
    if not isinstance(node, yaml.ScalarNode):
        raise ConstructorError(None, None, "expected scalar float", node.start_mark)
    raw = str(node.value)
    if ":" in raw:
        raise FlashProveAdapterError("YAML 1.1 sexagesimal numbers are forbidden")
    return float(loader.construct_yaml_float(node))


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.Node) -> dict[Any, Any]:
    if not isinstance(node, yaml.MappingNode):
        raise ConstructorError(None, None, "expected YAML mapping", node.start_mark)
    seen: set[object] = set()
    for key_node, _ in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            raise FlashProveAdapterError("YAML merge keys are forbidden")
        construct_obj = cast(Callable[..., object], operator.attrgetter("construct_object")(loader))
        key = construct_obj(key_node, deep=True)
        try:
            duplicate = key in seen
        except TypeError as exc:
            raise ConstructorError(
                None, None, "unhashable mapping key", key_node.start_mark
            ) from exc
        if duplicate:
            raise ConstructorError(None, None, "duplicate mapping key", key_node.start_mark)
        seen.add(key)
    return loader.construct_mapping(node, deep=True)


_StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)
_StrictLoader.add_constructor("tag:yaml.org,2002:merge", _reject_merge_tag)
_StrictLoader.add_constructor("tag:yaml.org,2002:binary", _reject_binary_tag)
_StrictLoader.add_constructor("tag:yaml.org,2002:int", _construct_strict_int)
_StrictLoader.add_constructor("tag:yaml.org,2002:float", _construct_strict_float)


def parse_flashprove_results_yaml(raw: str | Path) -> FlashProveResultsFile:
    """Parse and validate a FlashProve ``results.yaml`` (schema version 1).

    A :class:`~pathlib.Path` is read from disk. A ``str`` is parsed as YAML text.
    """
    try:
        raw_obj = cast(object, raw)
        if isinstance(raw_obj, Path):
            text = _read_utf8_bounded(raw_obj, MAX_RESULTS_BYTES, "results file")
        elif isinstance(raw_obj, str):
            text = raw_obj
            if len(text.encode("utf-8")) > MAX_RESULTS_BYTES:
                raise FlashProveAdapterError("results document is too large")
        else:
            raise FlashProveAdapterError("results YAML input must be a string or Path")
        _validate_yaml_events(text)
        data: object = yaml.load(text, Loader=_StrictLoader)
    except FlashProveAdapterError:
        raise
    except (OSError, UnicodeError, yaml.YAMLError, RecursionError) as exc:
        raise FlashProveAdapterError(f"cannot read results YAML: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise FlashProveAdapterError("results YAML must be a mapping at the top level")
    if "schema_version" not in data:
        raise FlashProveAdapterError("results YAML is missing schema_version")
    try:
        return FlashProveResultsFile.model_validate(data)
    except ValidationError as exc:
        raise FlashProveAdapterError(
            f"invalid results YAML: {_format_validation_error(exc)}"
        ) from exc


def extract_cpu_verifier_baseline(
    results: FlashProveResultsFile,
    result_id: str = DEFAULT_BASELINE_RESULT_ID,
    metric_name: str = DEFAULT_BASELINE_METRIC_NAME,
) -> FlashProveBaseline:
    """Import one CPU verifier wall-time metric as an unverified baseline.

    The result carries ``ImportedEvidence.CLAIMED_ONLY`` when its source is a
    commit message or the result is unreplicated, and
    ``ImportedEvidence.MEASURED_REPLAY`` otherwise. Neither maps to
    ``EvidenceLevel.VERIFIED_ORACLE``, and no receipt is created.
    """
    entry = results.get_result(result_id)
    metric = next((m for m in entry.metrics if m.name == metric_name), None)
    if metric is None:
        raise FlashProveAdapterError(f"result {result_id!r} has no metric {metric_name!r}")
    if entry.status == "in progress":
        raise FlashProveAdapterError("cannot import a baseline from an in-progress result")
    if metric.unit != "s":
        raise FlashProveAdapterError(f"metric {metric_name!r} is not a wall time in seconds")
    if metric.stat not in ("single", "median", "mean"):
        raise FlashProveAdapterError(f"metric {metric_name!r} has unsupported stat {metric.stat}")
    hardware = results.hardware[metric.hardware]
    if hardware.kind != "cpu":
        raise FlashProveAdapterError(f"metric {metric_name!r} was not measured on CPU")
    claimed = _is_commit_message_source(metric.source) or entry.replication != "replicated"
    level = ImportedEvidence.CLAIMED_ONLY if claimed else ImportedEvidence.MEASURED_REPLAY
    try:
        return FlashProveBaseline(
            result_id=entry.id,
            metric_name=metric.name,
            value=metric.value,
            unit="s",
            stat=metric.stat,
            n=metric.n,
            hardware=metric.hardware,
            hardware_kind="cpu",
            commit=metric.commit,
            source=metric.source,
            status=entry.status,
            replication=entry.replication,
            evidence_level=level,
            contract_evidence_level=_CONTRACT_LEVEL[level],
        )
    except ValidationError as exc:
        raise FlashProveAdapterError(f"invalid baseline: {_format_validation_error(exc)}") from exc


def build_flashprove_cpu_verifier_problem(
    base_sha: str,
    baseline_metric: float | None = DEFAULT_BASELINE_METRIC,
    repo_url: str = DEFAULT_REPO_URL,
    verifier_command: tuple[str, ...] | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> ProblemSpec:
    """Build the frozen ``flashprove-cpu-verifier`` problem at ``base_sha``.

    ``baseline_metric`` is an imported claim used only as a reference point; the
    frontier starts at this number when supplied. A custom ``verifier_command``
    replaces the upstream child command, not the locked stdout gate.
    """
    base_sha_obj = cast(object, base_sha)
    if not isinstance(base_sha_obj, str) or not _SHA_RE.fullmatch(base_sha_obj):
        raise FlashProveAdapterError("base_sha must be a full 40 or 64 character hex SHA")
    baseline_obj = cast(object, baseline_metric)
    validated_baseline: float | None
    if baseline_obj is None:
        validated_baseline = None
    elif (
        isinstance(baseline_obj, bool)
        or not isinstance(baseline_obj, int | float)
        or not math.isfinite(baseline_obj)
        or baseline_obj <= 0
    ):
        raise FlashProveAdapterError("baseline_metric must be a finite positive number")
    else:
        validated_baseline = float(baseline_obj)
    repo_url_obj = cast(object, repo_url)
    if not isinstance(repo_url_obj, str) or not repo_url_obj.strip():
        raise FlashProveAdapterError("repo_url must be a non-empty string")
    timeout_obj = cast(object, timeout_seconds)
    if isinstance(timeout_obj, bool) or not isinstance(timeout_obj, int) or timeout_obj < 1:
        raise FlashProveAdapterError("timeout_seconds must be a positive integer")
    command: tuple[str, ...]
    if verifier_command is None:
        command = DEFAULT_VERIFIER_COMMAND
    else:
        cmd_obj = cast(object, verifier_command)
        if isinstance(cmd_obj, str | bytes) or not isinstance(cmd_obj, tuple | list):
            raise FlashProveAdapterError("verifier_command must be a sequence of non-empty strings")
        tokens = tuple(cast(tuple[object, ...] | list[object], cmd_obj))
        if not tokens or any(not isinstance(tok, str) or not tok.strip() for tok in tokens):
            raise FlashProveAdapterError("verifier_command tokens must be non-empty strings")
        child = cast(tuple[str, ...], tokens)
        command = (
            child if child[: len(_GATE_COMMAND)] == _GATE_COMMAND else (*_GATE_COMMAND, *child)
        )
    try:
        return ProblemSpec(
            problem_id=PROBLEM_ID,
            title="FlashProve CPU verifier hot path",
            description=(
                "Reduce median single-thread wall time of stored-proof verification in the"
                " FlashProve CPU verifier. The frozen wrapper requires all 4 stored proofs to"
                " verify, identical timing-free normalized output on 9 differential cases, and"
                " rejection of all 10 altered proofs before it reports verify_wall_s."
            ),
            repo_url=repo_url_obj,
            base_sha=base_sha_obj,
            allowed_paths=DEFAULT_ALLOWED_PATHS,
            frozen_paths=DEFAULT_FROZEN_PATHS,
            verifier=VerifierSpec(
                command=command,
                timeout_seconds=timeout_obj,
                metric_key=METRIC_KEY,
                direction=MetricDirection.MINIMIZE,
                parse_mode="json_stdout",
            ),
            baseline_metric=validated_baseline,
            tags=("flashprove", "cpu", "verifier", "latency"),
        )
    except ValidationError as exc:
        raise FlashProveAdapterError(
            f"invalid problem spec: {_format_validation_error(exc)}"
        ) from exc


def compute_problem_lock_digest(problem: ProblemSpec) -> str:
    """Content digest over the fields that define what a score means.

    ``title``, ``description``, ``tags``, and ``base_sha`` are excluded, so prose
    edits and base bumps keep the lock. Any change to the verifier, path
    boundaries, direction, or baseline breaks it.
    """
    try:
        return canonical_sha256(
            {
                "kind": LOCK_KIND,
                "problem_id": problem.problem_id,
                "repo_url": problem.repo_url,
                "direction": problem.verifier.direction,
                "allowed_paths": problem.allowed_paths,
                "frozen_paths": problem.frozen_paths,
                "baseline_metric": problem.baseline_metric,
                "verifier": problem.verifier,
            }
        )
    except CanonicalizationError as exc:
        raise FlashProveAdapterError(f"cannot hash problem: {exc}") from exc


def render_problem_lock(problem: ProblemSpec) -> str:
    """Render the lock file text for ``problem`` (stable, newline terminated)."""
    lock = ProblemLock(
        kind=LOCK_KIND,
        problem_id=problem.problem_id,
        spec_sha256=compute_problem_lock_digest(problem),
        pinned_fields=LOCK_PINNED_FIELDS,
    )
    return json.dumps(lock.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"


def verify_problem_lock(problem: ProblemSpec, lock_path: Path) -> ProblemLock:
    """Check ``problem`` against a lock file. Fails closed on any mismatch."""

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    try:
        text = _read_utf8_bounded(lock_path, MAX_LOCK_BYTES, "problem lock")
        data: object = json.loads(text, object_pairs_hook=unique)
        lock = ProblemLock.model_validate(data)
    except FlashProveAdapterError:
        raise
    except (OSError, UnicodeError, ValueError) as exc:
        raise FlashProveAdapterError(f"malformed problem lock: {type(exc).__name__}") from exc
    if lock.problem_id != problem.problem_id:
        raise FlashProveAdapterError("problem lock is for a different problem_id")
    if lock.spec_sha256 != compute_problem_lock_digest(problem):
        raise FlashProveAdapterError("problem spec does not match its lock (spec_sha256 differs)")
    return lock
