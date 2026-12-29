"""Declarative Layer-0 task pack specification for multi-domain onboarding.

A :class:`DeclarativePackSpec` captures the repository pin, allowed/frozen
patch boundaries, verifier command and schema contract, and sandbox isolation
shape needed to onboard a domain onto SwarmLab without custom adapter glue.

This module is pure Layer-0 contract code: no subprocesses, no network I/O,
and no filesystem writes.
"""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from swarmlab.contracts._bounded import MAX_FILE_BYTES, require_len
from swarmlab.contracts.harness_policy import loads_strict_json, read_regular_file
from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec

__all__ = [
    "MAX_PACK_SPEC_BYTES",
    "PACK_SPEC_HASH_DOMAIN",
    "PACK_SPEC_KIND",
    "DeclarativePackSpec",
    "NetworkMode",
    "PackIsolationSpec",
    "PackRepoPin",
    "PackSpecError",
    "PackVerifySpec",
    "ParseMode",
    "load_pack_spec",
    "parse_pack_spec",
]

PACK_SPEC_KIND: Final[Literal["swarmlab.pack_spec.v1"]] = "swarmlab.pack_spec.v1"
PACK_SPEC_HASH_DOMAIN: Final[str] = "swarmlab:pack_spec:v1"
MAX_PACK_SPEC_BYTES: Final[int] = 256 * 1024
_MAX_PATHS: Final[int] = 4096
_MAX_ARGS: Final[int] = 4096
# Linux refuses a single argument of 128 KiB or more, including its NUL.
_MAX_ARG_BYTES: Final[int] = 128 * 1024 - 1
_MAX_ARGV_BYTES: Final[int] = 1024 * 1024
_MAX_KEYS: Final[int] = 1024
_MAX_TAGS: Final[int] = 1024
_MAX_LABEL_CHARS: Final[int] = 1024
_MAX_FIELDS: Final[int] = 64

type NetworkMode = Literal["none", "allowlist"]
type ParseMode = Literal["json_stdout", "exit_code"]


class PackSpecError(ValueError):
    """Raised when a declarative pack spec cannot be loaded or fails validation."""


def _validate_text(value: str, label: str, *, allow_newlines: bool = False) -> str:
    if not value or not value.strip():
        raise ValueError(f"{label} must be non-empty")
    for char in value:
        code = ord(char)
        if allow_newlines and char in ("\n", "\t"):
            continue
        if code < 0x20 or code == 0x7F or 0xD800 <= code <= 0xDFFF:
            raise ValueError(f"{label} contains a forbidden control character")
    return value


def _validate_identifier(value: str, label: str) -> str:
    _validate_text(value, label, allow_newlines=False)
    if any(ch.isspace() for ch in value):
        raise ValueError(f"{label} must not contain whitespace")
    return value


def _matches_git_segment(item: str) -> bool:
    stripped = item.rstrip("/")
    segments = stripped.split("/")
    if len(segments) == 1 and fnmatch.fnmatchcase(".git", segments[0].lower()):
        return True
    return any(
        segment not in ("*", "**") and fnmatch.fnmatchcase(".git", segment.lower())
        for segment in segments
    )


def _validate_path_globs(value: object, label: str, *, allow_empty: bool) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise ValueError(f"{label} must be a list or tuple of path globs")
    raw_items = cast("list[object] | tuple[object, ...]", value)
    if not allow_empty and not raw_items:
        raise ValueError(f"{label} must contain at least one path glob")
    require_len(label, raw_items, _MAX_PATHS)
    seen: set[str] = set()
    normalized: list[str] = []
    for item in raw_items:
        if type(item) is not str:
            raise ValueError(f"{label} entries must be strings")
        if len(item) > 4094:
            raise ValueError(f"{label} entry exceeds 4094 characters")
        if (
            not item.rstrip("/")
            or item.startswith("/")
            or ".." in item
            or "." in item.split("/")
            or "//" in item
            or "\\" in item
            or not item.isprintable()
            or item != item.strip()
        ):
            raise ValueError(f"invalid path glob in {label}: {item!r}")
        if _matches_git_segment(item):
            raise ValueError(f".git path glob rejected in {label}: {item!r}")
        key = item.rstrip("/").casefold()
        if key in seen:
            raise ValueError(f"duplicate path glob in {label}: {item!r}")
        seen.add(key)
        normalized.append(item)
    return tuple(normalized)


def _validate_argv(value: object) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise ValueError("verify.command must be a non-empty list or tuple of strings")
    raw_items = cast("list[object] | tuple[object, ...]", value)
    if not raw_items:
        raise ValueError("verify.command must be non-empty")
    require_len("verify.command", raw_items, _MAX_ARGS)
    total = 0
    out: list[str] = []
    for index, item in enumerate(raw_items):
        if type(item) is not str:
            raise ValueError("verify.command entries must be strings")
        if not item:
            raise ValueError("verify.command entries must be non-empty")
        if len(item) > _MAX_ARG_BYTES:
            raise ValueError(f"verify.command entry exceeds {_MAX_ARG_BYTES} bytes")
        for char in item:
            code = ord(char)
            if code < 0x20 or code == 0x7F or 0xD800 <= code <= 0xDFFF:
                raise ValueError("verify.command contains a forbidden control character")
        if index == 0 and not item.strip():
            raise ValueError("verify.command executable must not be whitespace")
        size = len(item.encode("utf-8"))
        total += size
        if size > _MAX_ARG_BYTES or total > _MAX_ARGV_BYTES:
            raise ValueError(
                f"verify.command exceeds {_MAX_ARG_BYTES} bytes per entry "
                f"or {_MAX_ARGV_BYTES} bytes in total"
            )
        out.append(item)
    return tuple(out)


def _validate_unique_keys(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise ValueError(f"{label} must be a list or tuple of strings")
    raw_items = cast("list[object] | tuple[object, ...]", value)
    require_len(label, raw_items, _MAX_KEYS)
    seen: set[str] = set()
    out: list[str] = []
    for item in raw_items:
        if type(item) is not str:
            raise ValueError(f"{label} entries must be strings")
        if len(item) > _MAX_LABEL_CHARS:
            raise ValueError(f"{label} entry exceeds {_MAX_LABEL_CHARS} characters")
        _validate_identifier(item, label)
        if item in seen:
            raise ValueError(f"duplicate entry in {label}: {item!r}")
        seen.add(item)
        out.append(item)
    return tuple(out)


def _validate_tags(value: object) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise ValueError("tags must be a list or tuple of strings")
    raw_items = cast("list[object] | tuple[object, ...]", value)
    require_len("tags", raw_items, _MAX_TAGS)
    seen: set[str] = set()
    out: list[str] = []
    for item in raw_items:
        if type(item) is not str:
            raise ValueError("tags entries must be strings")
        if len(item) > _MAX_LABEL_CHARS:
            raise ValueError(f"tag exceeds {_MAX_LABEL_CHARS} characters")
        _validate_text(item, "tag", allow_newlines=False)
        if item != item.strip():
            raise ValueError(f"tag must not have leading or trailing whitespace: {item!r}")
        if item in seen:
            raise ValueError(f"duplicate tag: {item!r}")
        seen.add(item)
        out.append(item)
    return tuple(out)


class PackRepoPin(BaseModel):
    """Pinned upstream repository commit and PatchGuard path scope.

    Pure wildcard segments such as ``*/config`` or ``**/*`` remain allowed in
    declarative globs because ``PatchGuard`` enforces literal ``.git`` component
    rejection when evaluating candidate patches.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    repo_url: str = Field(min_length=1, max_length=1024, strict=True)
    base_sha: str = Field(min_length=7, max_length=64, pattern=r"^[0-9a-f]{7,64}$", strict=True)
    allowed_paths: tuple[str, ...] = Field(min_length=1)
    frozen_paths: tuple[str, ...] = Field(default_factory=tuple)

    @field_validator("repo_url")
    @classmethod
    def _check_repo_url(cls, value: str) -> str:
        return _validate_identifier(value, "repo_pin.repo_url")

    @field_validator("allowed_paths", mode="before")
    @classmethod
    def _check_allowed_paths(cls, value: object) -> tuple[str, ...]:
        return _validate_path_globs(value, "repo_pin.allowed_paths", allow_empty=False)

    @field_validator("frozen_paths", mode="before")
    @classmethod
    def _check_frozen_paths(cls, value: object) -> tuple[str, ...]:
        return _validate_path_globs(value, "repo_pin.frozen_paths", allow_empty=True)

    @model_validator(mode="after")
    def _check_no_exact_overlap(self) -> Self:
        allowed_keys = {path.rstrip("/").casefold() for path in self.allowed_paths}
        frozen_keys = {path.rstrip("/").casefold() for path in self.frozen_paths}
        overlap = sorted(allowed_keys & frozen_keys)
        if overlap:
            raise ValueError(
                f"repo_pin paths cannot be both allowed and frozen: {', '.join(overlap)}"
            )
        return self


class PackVerifySpec(BaseModel):
    """Frozen mechanical verification command, metric contract, and output schema."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    command: tuple[str, ...] = Field(min_length=1)
    timeout_seconds: int = Field(default=300, ge=1, le=86400, strict=True)
    metric_key: str = Field(min_length=1, max_length=128, strict=True)
    direction: MetricDirection
    parse_mode: ParseMode = "json_stdout"
    required_schema_keys: tuple[str, ...] = Field(default_factory=tuple)

    @field_validator("command", mode="before")
    @classmethod
    def _check_command(cls, value: object) -> tuple[str, ...]:
        return _validate_argv(value)

    @field_validator("metric_key")
    @classmethod
    def _check_metric_key(cls, value: str) -> str:
        return _validate_identifier(value, "verify.metric_key")

    @field_validator("direction", mode="before")
    @classmethod
    def _check_direction(cls, value: object) -> MetricDirection:
        if isinstance(value, MetricDirection):
            return value
        if type(value) is str:
            try:
                return MetricDirection(value)
            except ValueError as exc:
                raise ValueError("verify.direction must be 'minimize' or 'maximize'") from exc
        raise ValueError("verify.direction must be 'minimize' or 'maximize'")

    @field_validator("required_schema_keys", mode="before")
    @classmethod
    def _check_required_schema_keys(cls, value: object) -> tuple[str, ...]:
        return _validate_unique_keys(value, "verify.required_schema_keys")

    @model_validator(mode="after")
    def _check_parse_mode_consistency(self) -> Self:
        if self.parse_mode == "exit_code" and self.required_schema_keys:
            raise ValueError(
                "verify.required_schema_keys is only valid when parse_mode is 'json_stdout'"
            )
        return self

    def to_verifier_spec(self) -> VerifierSpec:
        """Project into the Layer-0 :class:`VerifierSpec` consumed by Witness and runners.

        This is a lossy projection: ``required_schema_keys`` is omitted because
        :class:`VerifierSpec` does not carry output-schema key requirements.
        """
        return VerifierSpec(
            command=self.command,
            timeout_seconds=self.timeout_seconds,
            metric_key=self.metric_key,
            direction=self.direction,
            parse_mode=self.parse_mode,
        )

    def effective_required_keys(self) -> tuple[str, ...]:
        """Return all JSON keys required on stdout, including ``metric_key``."""
        if self.parse_mode != "json_stdout":
            return ()
        if self.metric_key in self.required_schema_keys:
            return self.required_schema_keys
        return (*self.required_schema_keys, self.metric_key)

    def validate_output_payload(self, payload: Mapping[str, object]) -> float:
        """Validate a parsed verifier JSON payload fail-closed and return the primary metric."""
        if self.parse_mode != "json_stdout":
            raise PackSpecError("output payload validation requires parse_mode='json_stdout'")
        missing = [key for key in self.effective_required_keys() if key not in payload]
        if missing:
            raise PackSpecError(f"verifier output missing required keys: {', '.join(missing)}")
        raw_metric = payload[self.metric_key]
        if isinstance(raw_metric, bool) or not isinstance(raw_metric, int | float):
            raise PackSpecError(f"verifier metric {self.metric_key!r} must be a finite number")
        try:
            metric = float(raw_metric)
        except OverflowError as exc:
            raise PackSpecError(
                f"verifier metric {self.metric_key!r} overflows finite float range"
            ) from exc
        if not math.isfinite(metric):
            raise PackSpecError(f"verifier metric {self.metric_key!r} must be finite")
        return metric


class PackIsolationSpec(BaseModel):
    """Sandbox execution isolation and VM resource shape for a declarative pack."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    per_rep_tmp: bool = Field(default=True, strict=True)
    network_mode: NetworkMode = "none"
    vcpus: int = Field(default=2, ge=1, le=8, strict=True)
    mem_mib: int = Field(default=2048, ge=128, le=32768, strict=True)
    work_mib: int = Field(default=512, ge=32, le=4096, strict=True)


class DeclarativePackSpec(BaseModel):
    """Content-addressed declarative task pack specification (``swarmlab.pack_spec.v1``)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["swarmlab.pack_spec.v1"] = PACK_SPEC_KIND
    problem_id: str = Field(
        min_length=1,
        pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$",
        strict=True,
    )
    title: str | None = Field(default=None, min_length=1, max_length=256, strict=True)
    description: str | None = Field(default=None, min_length=1, max_length=4096, strict=True)
    repo_pin: PackRepoPin
    verify: PackVerifySpec
    isolation: PackIsolationSpec = Field(default_factory=PackIsolationSpec)
    baseline_metric: float | None = Field(default=None)
    tags: tuple[str, ...] = Field(default_factory=tuple)

    @field_validator("title")
    @classmethod
    def _check_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_text(value, "title", allow_newlines=False)

    @field_validator("description")
    @classmethod
    def _check_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_text(value, "description", allow_newlines=True)

    @field_validator("baseline_metric", mode="before")
    @classmethod
    def _check_baseline_metric(cls, value: object) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("baseline_metric must be a finite number or null")
        try:
            metric = float(value)
        except OverflowError as exc:
            raise ValueError("baseline_metric overflows finite float range") from exc
        if not math.isfinite(metric):
            raise ValueError("baseline_metric must be finite")
        return metric

    @field_validator("tags", mode="before")
    @classmethod
    def _check_tags(cls, value: object) -> tuple[str, ...]:
        return _validate_tags(value)

    def spec_sha256(self) -> str:
        """Return the deterministic domain-separated SHA-256 digest of this pack spec."""
        return canonical_sha256([PACK_SPEC_HASH_DOMAIN, self.model_dump(mode="json")])

    def to_problem_spec(self) -> ProblemSpec:
        """Project this declarative pack onto a canonical SwarmLab :class:`ProblemSpec`.

        This is a lossy projection:
        - ``isolation`` and ``verify.required_schema_keys`` are omitted because
          :class:`ProblemSpec` and :class:`VerifierSpec` do not carry them.
        - When ``title`` or ``description`` is ``None``, default text is materialized
          from ``problem_id``, ``verify.direction``, and ``verify.metric_key``.

        Re-importing the projected :class:`ProblemSpec` with :meth:`from_problem_spec`
        therefore reverts ``isolation`` and ``required_schema_keys`` to defaults and
        preserves the materialized ``title`` and ``description``.
        """
        title = self.title if self.title is not None else self.problem_id
        description = (
            self.description
            if self.description is not None
            else f"{self.verify.direction.value} {self.verify.metric_key} for {self.problem_id}"
        )
        return ProblemSpec(
            problem_id=self.problem_id,
            title=title,
            description=description,
            repo_url=self.repo_pin.repo_url,
            base_sha=self.repo_pin.base_sha,
            allowed_paths=self.repo_pin.allowed_paths,
            frozen_paths=self.repo_pin.frozen_paths,
            verifier=self.verify.to_verifier_spec(),
            baseline_metric=self.baseline_metric,
            tags=self.tags,
        )

    @classmethod
    def from_problem_spec(
        cls,
        problem: ProblemSpec,
        *,
        required_schema_keys: Sequence[str] = (),
        isolation: PackIsolationSpec | None = None,
    ) -> DeclarativePackSpec:
        """Build a :class:`DeclarativePackSpec` from a supported :class:`ProblemSpec`.

        Supported :class:`ProblemSpec` subset (stricter than :class:`ProblemSpec` alone):
        non-empty ``allowed_paths`` with valid non-overlapping globs (no ``.git`` or
        traversal), lowercase hex ``base_sha`` (7 to 64 hex chars), ``title`` up to 256
        chars without control characters or newlines, ``description`` up to 4096 chars
        without control characters, ``repo_url`` up to 1024 chars without whitespace,
        ``metric_key`` up to 128 chars without whitespace, finite ``baseline_metric``,
        and unique printable ``tags``.

        Raises :class:`PackSpecError` if ``problem`` falls outside the supported subset
        or if ``required_schema_keys`` / ``isolation`` fail validation.
        """
        if isinstance(required_schema_keys, str | bytes):
            raise PackSpecError(
                "required_schema_keys must be a sequence of key names, not a string"
            )
        try:
            return cls(
                kind=PACK_SPEC_KIND,
                problem_id=problem.problem_id,
                title=problem.title,
                description=problem.description,
                repo_pin=PackRepoPin(
                    repo_url=problem.repo_url,
                    base_sha=problem.base_sha,
                    allowed_paths=problem.allowed_paths,
                    frozen_paths=problem.frozen_paths,
                ),
                verify=PackVerifySpec(
                    command=problem.verifier.command,
                    timeout_seconds=problem.verifier.timeout_seconds,
                    metric_key=problem.verifier.metric_key,
                    direction=problem.verifier.direction,
                    parse_mode=problem.verifier.parse_mode,
                    required_schema_keys=tuple(required_schema_keys),
                ),
                isolation=isolation if isolation is not None else PackIsolationSpec(),
                baseline_metric=problem.baseline_metric,
                tags=problem.tags,
            )
        except ValidationError as exc:
            raise PackSpecError(
                f"problem spec cannot be converted to declarative pack spec: {exc}"
            ) from exc


def parse_pack_spec(raw: str | Mapping[str, object]) -> DeclarativePackSpec:
    """Strictly parse and validate a declarative pack spec from JSON text or a mapping.

    JSON text is limited to ``MAX_PACK_SPEC_BYTES``. Use :func:`load_pack_spec` with
    ``max_bytes`` to accept a larger file.
    """
    return _parse(raw, MAX_PACK_SPEC_BYTES)


def _parse(raw: str | Mapping[str, object], max_bytes: int) -> DeclarativePackSpec:
    raw_obj = cast(object, raw)
    parsed: object
    if isinstance(raw_obj, str):
        if (
            len(raw_obj) > max_bytes
            or len(raw_obj.encode("utf-8", errors="surrogatepass")) > max_bytes
        ):
            raise PackSpecError(f"pack spec JSON exceeds {max_bytes} bytes")
        try:
            parsed = loads_strict_json(raw_obj, finite=True)
        except ValueError as exc:
            raise PackSpecError(f"malformed pack spec JSON: {exc}") from exc
    elif isinstance(raw_obj, Mapping):
        fields = cast("Mapping[object, object]", raw_obj)
        if len(fields) > _MAX_FIELDS:
            raise PackSpecError(f"pack spec exceeds {_MAX_FIELDS} fields")
        parsed = dict(fields)
    else:
        raise PackSpecError("pack spec input must be a JSON string or mapping")

    if not isinstance(parsed, dict):
        raise PackSpecError("pack spec must be a JSON object")
    data = cast(dict[str, object], parsed)
    if data.get("kind") != PACK_SPEC_KIND:
        raise PackSpecError(f"pack spec must explicitly declare kind={PACK_SPEC_KIND!r}")
    try:
        return DeclarativePackSpec.model_validate(data)
    except ValidationError as exc:
        raise PackSpecError(f"invalid declarative pack spec: {exc}") from exc


def load_pack_spec(
    path: Path | str,
    *,
    max_bytes: int = MAX_PACK_SPEC_BYTES,
) -> DeclarativePackSpec:
    """Load and fail-closed validate a ``swarmlab.pack_spec.v1`` JSON file."""
    if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_FILE_BYTES:
        raise PackSpecError(f"max_bytes must be a positive integer up to {MAX_FILE_BYTES}")
    file_path = Path(path)
    try:
        raw = read_regular_file(file_path, max_bytes=max_bytes)
    except FileNotFoundError as exc:
        raise PackSpecError(f"pack spec does not exist: {file_path}") from exc
    except ValueError as exc:
        raise PackSpecError(str(exc)) from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PackSpecError(f"pack spec is not valid UTF-8: {file_path}") from exc
    return _parse(text, max_bytes)
