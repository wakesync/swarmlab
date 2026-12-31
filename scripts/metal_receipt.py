#!/usr/bin/env python3
"""Fail-closed bare-metal verification receipt, deterministic shard planner, and merge-train checker.

SwarmLab Phase 2 CI tooling (P2-CI-01). Pure Python stdlib, zero third-party
runtime dependencies, fail-closed validation, and explicit TigerStyle bounds.

Integrity model:
  ``receipt_digest`` is an unkeyed domain-separated SHA-256 integrity digest.
  It provides tamper-evidence against accidental corruption, truncation, or
  field drift; it is NOT a cryptographic signature or MAC against an adversary
  with write access to the receipt file.

Subcommands:
  verify             Validate a swarmlab-metal-receipt/v1 JSON receipt against policy.
  write              Construct and atomically write a swarmlab-metal-receipt/v1 receipt.
  plan-shards        Deterministic greedy LPT shard planner emitting explicit pytest file lists.
  check-merge-train  Read-only git merge-tree --write-tree conflict pre-flight checker.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import json
import math
import os
import re
import signal
import socket
import stat
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal, NoReturn, cast

# ---------------------------------------------------------------------------
# Schema constants and SwarmLab gate alignment (mirrors scripts/gate.py and ci.yml)
# ---------------------------------------------------------------------------

RECEIPT_SCHEMA_VERSION: Final[Literal["swarmlab-metal-receipt/v1"]] = "swarmlab-metal-receipt/v1"
RECEIPT_DIGEST_DOMAIN: Final[str] = "swarmlab-metal-receipt/v1"
SHARD_PLAN_SCHEMA_VERSION: Final[Literal["swarmlab-shard-plan/v1"]] = "swarmlab-shard-plan/v1"
MERGE_TRAIN_SCHEMA_VERSION: Final[Literal["swarmlab-merge-train/v1"]] = "swarmlab-merge-train/v1"

type ReceiptMode = Literal["fast", "full", "seq"]
type ReceiptVerdict = Literal["PASSED", "FAILED"]

VALID_MODES: Final[tuple[ReceiptMode, ...]] = ("fast", "full", "seq")
VALID_VERDICTS: Final[tuple[ReceiptVerdict, ...]] = ("PASSED", "FAILED")

# Canonical stage names aligned with scripts/gate.py and .github/workflows/ci.yml.
SWARMLAB_STATIC_STAGES: Final[tuple[str, ...]] = (
    "lint",
    "types",
    "quint",
    "arch",
    "docs",
    "locks",
)
SWARMLAB_GATE_STAGES: Final[tuple[str, ...]] = (*SWARMLAB_STATIC_STAGES, "test")

# Default required passing stages enforced by `verify` per receipt mode:
# - fast: all static gates from scripts/gate.py
# - full: every gate in scripts/gate.py (static + test)
# - seq:  every gate in scripts/gate.py executed sequentially (static + test)
REQUIRED_STAGES_BY_MODE: Final[dict[ReceiptMode, tuple[str, ...]]] = {
    "fast": SWARMLAB_STATIC_STAGES,
    "full": SWARMLAB_GATE_STAGES,
    "seq": SWARMLAB_GATE_STAGES,
}

DEFAULT_CI_SHARDS: Final[int] = 16
DEFAULT_TEST_DURATION_S: Final[float] = 3.0

# ---------------------------------------------------------------------------
# Explicit TigerStyle bounds
# ---------------------------------------------------------------------------

MIN_SHARDS: Final[int] = 1
MAX_SHARDS: Final[int] = 64
MIN_STAGES: Final[int] = 1
MAX_STAGES: Final[int] = 128

MAX_RECEIPT_BYTES: Final[int] = 512 * 1024
MAX_DURATIONS_BYTES: Final[int] = 2 * 1024 * 1024
MAX_STAGES_JSON_BYTES: Final[int] = 256 * 1024
MAX_TEST_FILES: Final[int] = 10_000
MAX_JSON_DEPTH: Final[int] = 16
MAX_JSON_INT_DIGITS: Final[int] = 100

MAX_DURATION_S: Final[float] = 86_400.0
# Maximum allowed drift between reported duration_s and (finished_at - started_at)
# as well as individual stage duration vs wall-clock run duration.
DURATION_SPAN_TOLERANCE_S: Final[float] = 5.0
MIN_EXIT_CODE: Final[int] = -255
MAX_EXIT_CODE: Final[int] = 255

MAX_HOST_LEN: Final[int] = 255
MAX_STAGE_NAME_LEN: Final[int] = 64
MAX_TIMESTAMP_LEN: Final[int] = 64
MAX_PATH_LEN: Final[int] = 4096
MAX_REF_LEN: Final[int] = 256

MIN_MERGE_BRANCHES: Final[int] = 1
MAX_MERGE_BRANCHES: Final[int] = 32
DEFAULT_GIT_TIMEOUT_S: Final[float] = 30.0
MIN_GIT_TIMEOUT_S: Final[float] = 1.0
MAX_GIT_TIMEOUT_S: Final[float] = 300.0
MAX_GIT_OUTPUT_BYTES: Final[int] = 4 * 1024 * 1024
MAX_GIT_ATTRIBUTES_BYTES: Final[int] = MAX_RECEIPT_BYTES

# Git universal empty tree OID (SHA-1) used as --attr-source so tracked
# .gitattributes entries cannot invoke custom merge drivers.
_EMPTY_TREE_OID: Final[str] = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
_SAFE_GIT_GLOBAL_ARGS: Final[tuple[str, ...]] = (
    "--no-optional-locks",
    "-c",
    "protocol.allow=never",
    "-c",
    "protocol.file.allow=never",
    "-c",
    "core.attributesFile=/dev/null",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "merge.default=text",
    "-c",
    "merge.renormalize=false",
)

EXIT_OK: Final[int] = 0
EXIT_FAIL: Final[int] = 1
EXIT_USAGE: Final[int] = 2

_SHA40_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_STAGE_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9._:/-]{0,63}$")

_EXPECTED_RECEIPT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "head_sha",
        "base_sha",
        "tree_dirty",
        "mode",
        "host",
        "started_at",
        "finished_at",
        "duration_s",
        "shards",
        "stages",
        "failed_stages",
        "verdict",
        "receipt_digest",
    }
)
_EXPECTED_STAGE_KEYS: Final[frozenset[str]] = frozenset({"exit_code", "duration_s", "digest"})

type JsonScalar = bool | int | float | str | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]


# ---------------------------------------------------------------------------
# Typed errors
# ---------------------------------------------------------------------------


class MetalReceiptError(ValueError):
    """Fail-closed error with a stable machine-readable reason code."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


class ShardPlanError(MetalReceiptError):
    """Raised when shard planning inputs or invariants fail closed."""


class MergeTrainError(MetalReceiptError):
    """Raised when merge-train pre-flight validation or git execution fails closed."""


# ---------------------------------------------------------------------------
# Strict primitive validators
# ---------------------------------------------------------------------------


def _reject_control_chars(value: str, field: str) -> None:
    """Reject ASCII control chars, C1 control chars, and UTF-16 surrogates."""
    for ch in value:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F or 0xD800 <= code <= 0xDFFF:
            raise MetalReceiptError(
                "control_character",
                f"{field} contains forbidden control or surrogate character U+{code:04X}",
            )


def _require_str(value: object, field: str, *, min_len: int = 1, max_len: int) -> str:
    if not isinstance(value, str):
        raise MetalReceiptError("invalid_type", f"{field} must be str, got {type(value).__name__}")
    _reject_control_chars(value, field)
    if len(value) < min_len or len(value) > max_len:
        raise MetalReceiptError(
            "out_of_bounds",
            f"{field} length {len(value)} outside [{min_len}, {max_len}]",
        )
    return value


def _require_strict_bool(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise MetalReceiptError(
            "invalid_bool",
            f"{field} must be strict bool, got {type(value).__name__}",
        )
    return value


def _require_strict_int(value: object, field: str, *, min_val: int, max_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MetalReceiptError(
            "invalid_int",
            f"{field} must be strict int (not bool), got {type(value).__name__}",
        )
    if value < min_val or value > max_val:
        val_repr = str(value) if value.bit_length() <= 256 else f"<int:{value.bit_length()}bits>"
        raise MetalReceiptError(
            "out_of_bounds",
            f"{field} value {val_repr} outside [{min_val}, {max_val}]",
        )
    return value


def _require_finite_nonneg_float(
    value: object, field: str, *, max_val: float = MAX_DURATION_S
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetalReceiptError(
            "invalid_number",
            f"{field} must be finite number (not bool), got {type(value).__name__}",
        )
    try:
        num = float(value)
    except OverflowError as exc:
        raise MetalReceiptError(
            "out_of_bounds", f"{field} integer overflows finite float range"
        ) from exc
    if not math.isfinite(num):
        raise MetalReceiptError("non_finite_number", f"{field} must be finite, got {value!r}")
    if num < 0.0 or num > max_val:
        raise MetalReceiptError(
            "out_of_bounds",
            f"{field} value {num} outside [0.0, {max_val}]",
        )
    return 0.0 if num == 0.0 else num


def _require_sha40(value: object, field: str) -> str:
    text = _require_str(value, field, min_len=40, max_len=40)
    if _SHA40_RE.fullmatch(text) is None:
        raise MetalReceiptError(
            "invalid_sha",
            f"{field} must be 40 lowercase hex chars, got {text!r}",
        )
    return text


def _require_sha256(value: object, field: str) -> str:
    text = _require_str(value, field, min_len=64, max_len=64)
    if _SHA256_RE.fullmatch(text) is None:
        raise MetalReceiptError(
            "invalid_digest",
            f"{field} must be 64 lowercase hex chars, got {text!r}",
        )
    return text


def _require_stage_name(value: object, field: str = "stage_name") -> str:
    name = _require_str(value, field, min_len=1, max_len=MAX_STAGE_NAME_LEN)
    if _STAGE_NAME_RE.fullmatch(name) is None or ".." in name:
        raise MetalReceiptError(
            "invalid_stage_name",
            f"{field} must match {_STAGE_NAME_RE.pattern!r} without '..', got {name!r}",
        )
    return name


def _require_host(value: object, field: str = "host") -> str:
    host = _require_str(value, field, min_len=1, max_len=MAX_HOST_LEN)
    if host != host.strip():
        raise MetalReceiptError("invalid_host", f"{field} must not have leading/trailing spaces")
    return host


def _parse_iso8601_tz(value: object, field: str) -> tuple[str, datetime]:
    text = _require_str(value, field, min_len=10, max_len=MAX_TIMESTAMP_LEN)
    if text != text.strip():
        raise MetalReceiptError(
            "invalid_timestamp", f"{field} must not have leading/trailing whitespace"
        )
    if "T" not in text and "t" not in text:
        raise MetalReceiptError(
            "invalid_timestamp", f"{field} must be a full ISO-8601 datetime with 'T' separator"
        )
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise MetalReceiptError(
            "invalid_timestamp", f"{field} is not valid ISO-8601: {text!r}"
        ) from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise MetalReceiptError(
            "naive_timestamp", f"{field} must include an explicit timezone offset or 'Z'"
        )
    try:
        dt.astimezone(UTC)
    except OverflowError as exc:
        raise MetalReceiptError(
            "out_of_bounds",
            f"{field} timestamp {text!r} overflows representable UTC range",
        ) from exc
    return text, dt


def _compute_elapsed_seconds(started_dt: datetime, finished_dt: datetime) -> float:
    """Compute non-negative elapsed seconds, converting datetime overflow to out_of_bounds."""
    try:
        if finished_dt < started_dt:
            raise MetalReceiptError("invalid_timestamp_order", "finished_at must be >= started_at")
        return (finished_dt - started_dt).total_seconds()
    except OverflowError as exc:
        raise MetalReceiptError(
            "out_of_bounds",
            f"timestamp arithmetic overflows representable date range: {exc}",
        ) from exc


def _shift_timestamp(dt: datetime, delta_s: float, field: str) -> datetime:
    """Shift ``dt`` by ``delta_s`` seconds, converting OverflowError to out_of_bounds."""
    try:
        shifted = dt + timedelta(seconds=delta_s)
        shifted.astimezone(UTC)
        return shifted
    except OverflowError as exc:
        raise MetalReceiptError(
            "out_of_bounds",
            f"{field} timestamp arithmetic overflows representable date range: {exc}",
        ) from exc


def _require_mode(value: object, field: str = "mode") -> ReceiptMode:
    text = _require_str(value, field, min_len=1, max_len=16)
    if text == "fast":
        return "fast"
    if text == "full":
        return "full"
    if text == "seq":
        return "seq"
    raise MetalReceiptError(
        "invalid_mode",
        f"{field} must be one of {VALID_MODES}, got {text!r}",
    )


def _require_verdict(value: object, field: str = "verdict") -> ReceiptVerdict:
    text = _require_str(value, field, min_len=1, max_len=16)
    if text == "PASSED":
        return "PASSED"
    if text == "FAILED":
        return "FAILED"
    raise MetalReceiptError(
        "invalid_verdict",
        f"{field} must be one of {VALID_VERDICTS}, got {text!r}",
    )


# ---------------------------------------------------------------------------
# Strict JSON parsing & canonical SHA-256 hashing
# ---------------------------------------------------------------------------


def _reject_json_constant(token: str) -> NoReturn:
    raise MetalReceiptError("non_finite_number", f"non-finite JSON constant rejected: {token!r}")


def _parse_json_int(raw_int: str) -> int:
    digits = raw_int.lstrip("-")
    if len(digits) > MAX_JSON_INT_DIGITS:
        raise MetalReceiptError(
            "number_out_of_range",
            f"JSON integer literal has {len(digits)} digits (max {MAX_JSON_INT_DIGITS})",
        )
    try:
        return int(raw_int)
    except ValueError as exc:
        raise MetalReceiptError("invalid_number", f"invalid JSON integer literal: {exc}") from exc


def _parse_json_float(raw_float: str) -> float:
    if len(raw_float) > MAX_JSON_INT_DIGITS:
        raise MetalReceiptError(
            "number_out_of_range",
            f"JSON float literal length {len(raw_float)} exceeds max {MAX_JSON_INT_DIGITS}",
        )
    try:
        val = float(raw_float)
    except (ValueError, OverflowError) as exc:
        raise MetalReceiptError(
            "number_out_of_range", f"JSON float literal out of range: {exc}"
        ) from exc
    if not math.isfinite(val):
        raise MetalReceiptError(
            "non_finite_number", f"non-finite JSON float rejected: {raw_float!r}"
        )
    return val


def _unique_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        _reject_control_chars(key, "json_key")
        if key in out:
            raise MetalReceiptError("duplicate_json_key", f"duplicate JSON key rejected: {key!r}")
        out[key] = value
    return out


def _check_json_depth(value: object, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise MetalReceiptError(
            "json_depth_exceeded", f"JSON nesting depth exceeds {MAX_JSON_DEPTH}"
        )
    if isinstance(value, dict):
        mapping = cast(dict[str, object], value)
        for item in mapping.values():
            _check_json_depth(item, depth + 1)
    elif isinstance(value, list):
        seq = cast(list[object], value)
        for item in seq:
            _check_json_depth(item, depth + 1)


def loads_strict_json(raw: str, *, max_bytes: int = MAX_RECEIPT_BYTES) -> object:
    """Parse JSON fail-closed: reject oversized input, duplicate keys, NaN/Inf, deep nesting."""
    encoded = raw.encode("utf-8", errors="surrogatepass")
    if len(encoded) > max_bytes:
        raise MetalReceiptError(
            "payload_too_large", f"JSON payload exceeds {max_bytes} bytes ({len(encoded)})"
        )
    if "\x00" in raw:
        raise MetalReceiptError("control_character", "JSON payload contains NUL byte")
    try:
        parsed: object = json.loads(
            raw,
            parse_constant=_reject_json_constant,
            parse_int=_parse_json_int,
            parse_float=_parse_json_float,
            object_pairs_hook=_unique_object_pairs,
        )
    except MetalReceiptError:
        raise
    except RecursionError as exc:
        raise MetalReceiptError("json_depth_exceeded", "JSON nesting depth exceeded") from exc
    except json.JSONDecodeError as exc:
        raise MetalReceiptError("invalid_json", f"malformed JSON: {exc.msg}") from exc
    except (ValueError, OverflowError) as exc:
        raise MetalReceiptError(
            "number_out_of_range", f"JSON numeric value rejected: {exc}"
        ) from exc
    _check_json_depth(parsed)
    return parsed


def _normalize_canonical(obj: object) -> JsonValue:
    if obj is None or type(obj) is bool:
        return cast(JsonScalar, obj)
    if isinstance(obj, int):
        if obj.bit_length() > 256:
            raise MetalReceiptError(
                "number_out_of_range",
                f"integer with {obj.bit_length()} bits exceeds canonical JSON bound",
            )
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise MetalReceiptError("non_finite_number", "non-finite float in canonical JSON")
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, str):
        _reject_control_chars(obj, "canonical_str")
        return obj
    if isinstance(obj, Mapping):
        mapping = cast(Mapping[object, object], obj)
        out: dict[str, JsonValue] = {}
        for key in sorted(mapping.keys(), key=str):
            if not isinstance(key, str):
                raise MetalReceiptError("invalid_type", "canonical JSON keys must be strings")
            out[key] = _normalize_canonical(mapping[key])
        return out
    if isinstance(obj, (list, tuple)):
        seq = cast(Sequence[object], obj)
        return [_normalize_canonical(item) for item in seq]
    raise MetalReceiptError(
        "invalid_type", f"unsupported type for canonical JSON: {type(obj).__name__}"
    )


def canonical_json_bytes(obj: object) -> bytes:
    """Render ``obj`` as deterministic UTF-8 canonical JSON bytes."""
    normalized = _normalize_canonical(obj)
    rendered = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return rendered.encode("utf-8")


def canonical_domain_sha256(domain: str, obj: object) -> str:
    """Compute domain-separated SHA-256 over canonical JSON."""
    payload = domain.encode("utf-8") + b"\x00" + canonical_json_bytes(obj)
    return hashlib.sha256(payload).hexdigest()


def digest_stage_output(stdout: str | bytes, stderr: str | bytes = b"") -> str:
    """Deterministic SHA-256 digest of a stage's stdout and stderr streams."""
    out_bytes = stdout.encode("utf-8") if isinstance(stdout, str) else stdout
    err_bytes = stderr.encode("utf-8") if isinstance(stderr, str) else stderr
    hasher = hashlib.sha256()
    hasher.update(b"swarmlab-stage-output/v1\x00")
    hasher.update(str(len(out_bytes)).encode("ascii"))
    hasher.update(b":")
    hasher.update(out_bytes)
    hasher.update(b"\x00")
    hasher.update(str(len(err_bytes)).encode("ascii"))
    hasher.update(b":")
    hasher.update(err_bytes)
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# Safe bounded file I/O (symlink refusal + atomic tmp + fsync + os.replace)
# ---------------------------------------------------------------------------


def refuse_symlinks(path: Path) -> None:
    """Fail closed if ``path`` or any existing parent component is a symlink."""
    for part in (*reversed(path.parents), path):
        try:
            st = os.lstat(part)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise MetalReceiptError(
                "io_error", f"unable to inspect path component {part}: {exc.strerror or exc}"
            ) from exc
        if stat.S_ISLNK(st.st_mode):
            raise MetalReceiptError("symlink_rejected", f"refusing symlink path component: {part}")


def read_regular_file(path: Path, *, max_bytes: int) -> bytes:
    """Read a bounded regular file with O_NOFOLLOW and O_NONBLOCK."""
    refuse_symlinks(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError as exc:
        raise MetalReceiptError("file_not_found", f"file does not exist: {path}") from exc
    except OSError as exc:
        raise MetalReceiptError(
            "io_error", f"unable to open {path}: {exc.strerror or exc}"
        ) from exc
    try:
        try:
            mode = os.fstat(fd).st_mode
            if not stat.S_ISREG(mode):
                raise MetalReceiptError("not_regular_file", f"path is not a regular file: {path}")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(fd, 65_536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise MetalReceiptError(
                        "file_too_large",
                        f"file {path} exceeds maximum size of {max_bytes} bytes",
                    )
                chunks.append(chunk)
            return b"".join(chunks)
        except OSError as exc:
            raise MetalReceiptError(
                "io_error", f"unable to read {path}: {exc.strerror or exc}"
            ) from exc
    finally:
        os.close(fd)


def _fsync_dir(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(directory, flags)
    except OSError as exc:
        raise MetalReceiptError(
            "io_error", f"unable to open parent directory {directory}: {exc.strerror or exc}"
        ) from exc
    try:
        os.fsync(fd)
    except OSError as exc:
        raise MetalReceiptError(
            "io_error", f"unable to fsync parent directory {directory}: {exc.strerror or exc}"
        ) from exc
    finally:
        os.close(fd)


def write_file_atomic(path: Path, data: bytes, *, max_bytes: int = MAX_RECEIPT_BYTES) -> None:
    """Write ``data`` to ``path`` atomically using tmp + fsync + os.replace + dir fsync."""
    if len(data) > max_bytes:
        raise MetalReceiptError(
            "payload_too_large",
            f"output size {len(data)} exceeds maximum of {max_bytes} bytes",
        )
    refuse_symlinks(path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        st = None
    except OSError as exc:
        raise MetalReceiptError(
            "io_error", f"unable to inspect target {path}: {exc.strerror or exc}"
        ) from exc
    if st is not None and not stat.S_ISREG(st.st_mode):
        raise MetalReceiptError("not_regular_file", f"target is not a regular file: {path}")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise MetalReceiptError(
            "io_error", f"unable to create parent directory {path.parent}: {exc.strerror or exc}"
        ) from exc
    refuse_symlinks(path.parent)

    try:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    except OSError as exc:
        raise MetalReceiptError(
            "io_error", f"unable to create temp file in {path.parent}: {exc.strerror or exc}"
        ) from exc
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        refuse_symlinks(path)
        os.replace(tmp_path, path)
    except MetalReceiptError:
        raise
    except OSError as exc:
        raise MetalReceiptError(
            "io_error", f"atomic write failed for {path}: {exc.strerror or exc}"
        ) from exc
    finally:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
    _fsync_dir(path.parent)


# ---------------------------------------------------------------------------
# Bare-Metal Receipt Schema (swarmlab-metal-receipt/v1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StageResult:
    """Verified per-stage execution record inside a MetalReceipt."""

    exit_code: int
    duration_s: float
    digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "exit_code": self.exit_code,
            "duration_s": self.duration_s,
            "digest": self.digest,
        }


@dataclass(frozen=True, slots=True)
class MetalReceipt:
    """Immutable, digest-protected bare-metal verification receipt."""

    schema_version: Literal["swarmlab-metal-receipt/v1"]
    head_sha: str
    base_sha: str
    tree_dirty: bool
    mode: ReceiptMode
    host: str
    started_at: str
    finished_at: str
    duration_s: float
    shards: int
    stages: dict[str, StageResult]
    failed_stages: tuple[str, ...]
    verdict: ReceiptVerdict
    receipt_digest: str

    def body_dict(self) -> dict[str, object]:
        """Return every receipt field covered by ``receipt_digest``."""
        return {
            "schema_version": self.schema_version,
            "head_sha": self.head_sha,
            "base_sha": self.base_sha,
            "tree_dirty": self.tree_dirty,
            "mode": self.mode,
            "host": self.host,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": self.duration_s,
            "shards": self.shards,
            "stages": {name: self.stages[name].to_dict() for name in sorted(self.stages)},
            "failed_stages": list(self.failed_stages),
            "verdict": self.verdict,
        }

    def to_dict(self) -> dict[str, object]:
        out = self.body_dict()
        out["receipt_digest"] = self.receipt_digest
        return out


def compute_receipt_digest(body: Mapping[str, object]) -> str:
    """Compute canonical SHA-256 digest over all receipt fields except ``receipt_digest``."""
    expected_body_keys = _EXPECTED_RECEIPT_KEYS - {"receipt_digest"}
    actual_keys = frozenset(body.keys())
    if actual_keys != expected_body_keys:
        missing = sorted(expected_body_keys - actual_keys)
        extra = sorted(actual_keys - expected_body_keys)
        raise MetalReceiptError(
            "invalid_body_keys",
            f"receipt digest body keys mismatch (missing={missing}, extra={extra})",
        )
    return canonical_domain_sha256(RECEIPT_DIGEST_DOMAIN, body)


def _validate_stage_entry(name: str, raw: object) -> StageResult:
    if not isinstance(raw, Mapping):
        raise MetalReceiptError(
            "invalid_stage", f"stages[{name!r}] must be an object, got {type(raw).__name__}"
        )
    entry = cast(Mapping[str, object], raw)
    keys = set(entry.keys())
    missing = sorted(_EXPECTED_STAGE_KEYS - keys)
    if missing:
        raise MetalReceiptError(
            "missing_fields", f"stages[{name!r}] missing required fields: {missing}"
        )
    extra = sorted(keys - _EXPECTED_STAGE_KEYS)
    if extra:
        raise MetalReceiptError(
            "unknown_fields", f"stages[{name!r}] has unknown extra fields: {extra}"
        )
    exit_code = _require_strict_int(
        entry["exit_code"],
        f"stages[{name!r}].exit_code",
        min_val=MIN_EXIT_CODE,
        max_val=MAX_EXIT_CODE,
    )
    duration_s = _require_finite_nonneg_float(
        entry["duration_s"], f"stages[{name!r}].duration_s", max_val=MAX_DURATION_S
    )
    digest = _require_sha256(entry["digest"], f"stages[{name!r}].digest")
    return StageResult(exit_code=exit_code, duration_s=duration_s, digest=digest)


def _validate_stages_mapping(raw_stages: object) -> dict[str, StageResult]:
    if not isinstance(raw_stages, Mapping):
        raise MetalReceiptError(
            "invalid_stages", f"stages must be an object, got {type(raw_stages).__name__}"
        )
    mapping = cast(Mapping[object, object], raw_stages)
    if len(mapping) < MIN_STAGES or len(mapping) > MAX_STAGES:
        raise MetalReceiptError(
            "out_of_bounds",
            f"stages count {len(mapping)} outside [{MIN_STAGES}, {MAX_STAGES}]",
        )
    validated: dict[str, StageResult] = {}
    for raw_name, raw_entry in mapping.items():
        name = _require_stage_name(raw_name, "stages key")
        if name in validated:
            raise MetalReceiptError("duplicate_stage", f"duplicate stage name: {name!r}")
        if isinstance(raw_entry, StageResult):
            validated[name] = _validate_stage_entry(name, raw_entry.to_dict())
        else:
            validated[name] = _validate_stage_entry(name, raw_entry)
    return {name: validated[name] for name in sorted(validated)}


def _validate_duration_consistency(
    duration_s: float,
    span_s: float,
    stages: Mapping[str, StageResult],
) -> None:
    """Cross-check wall duration against timestamp span and individual stage durations.

    Parallel stages may sum to more than wall-clock duration, so each individual
    stage duration is bounded by ``max(duration_s, span_s) + DURATION_SPAN_TOLERANCE_S``.
    """
    if abs(duration_s - span_s) > DURATION_SPAN_TOLERANCE_S:
        raise MetalReceiptError(
            "duration_span_mismatch",
            f"duration_s ({duration_s:.3f}s) differs from (finished_at - started_at) "
            f"({span_s:.3f}s) by more than {DURATION_SPAN_TOLERANCE_S}s",
        )
    wall_limit = max(duration_s, span_s) + DURATION_SPAN_TOLERANCE_S
    for stage_name, stage in stages.items():
        if stage.duration_s > wall_limit:
            raise MetalReceiptError(
                "stage_duration_exceeds_wall",
                f"stages[{stage_name!r}].duration_s ({stage.duration_s:.3f}s) exceeds "
                f"wall duration limit ({wall_limit:.3f}s)",
            )


def build_receipt(
    *,
    head_sha: str,
    base_sha: str,
    tree_dirty: bool,
    mode: ReceiptMode,
    host: str,
    started_at: str,
    finished_at: str,
    duration_s: float,
    shards: int,
    stages: Mapping[str, StageResult | Mapping[str, object]],
    verdict: ReceiptVerdict | None = None,
) -> MetalReceipt:
    """Validate all inputs strictly and build a digest-sealed MetalReceipt."""
    clean_head = _require_sha40(head_sha, "head_sha")
    clean_base = _require_sha40(base_sha, "base_sha")
    clean_dirty = _require_strict_bool(tree_dirty, "tree_dirty")
    clean_mode = _require_mode(mode, "mode")
    clean_host = _require_host(host, "host")
    clean_started, started_dt = _parse_iso8601_tz(started_at, "started_at")
    clean_finished, finished_dt = _parse_iso8601_tz(finished_at, "finished_at")
    span_s = _compute_elapsed_seconds(started_dt, finished_dt)
    if span_s > MAX_DURATION_S:
        raise MetalReceiptError(
            "out_of_bounds",
            f"elapsed timestamp span {span_s:.3f}s exceeds {MAX_DURATION_S}s",
        )
    clean_duration = _require_finite_nonneg_float(duration_s, "duration_s")
    clean_shards = _require_strict_int(shards, "shards", min_val=MIN_SHARDS, max_val=MAX_SHARDS)
    clean_stages = _validate_stages_mapping(stages)
    _validate_duration_consistency(clean_duration, span_s, clean_stages)
    failed_stages = tuple(
        sorted(name for name, stage in clean_stages.items() if stage.exit_code != 0)
    )
    derived_verdict: ReceiptVerdict = "FAILED" if (clean_dirty or failed_stages) else "PASSED"
    if verdict is not None:
        explicit_verdict = _require_verdict(verdict, "verdict")
        if explicit_verdict != derived_verdict:
            raise MetalReceiptError(
                "inconsistent_verdict",
                f"verdict {explicit_verdict!r} contradicts receipt state "
                f"(tree_dirty={clean_dirty}, failed_stages={list(failed_stages)})",
            )
        clean_verdict = explicit_verdict
    else:
        clean_verdict = derived_verdict

    body: dict[str, object] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "head_sha": clean_head,
        "base_sha": clean_base,
        "tree_dirty": clean_dirty,
        "mode": clean_mode,
        "host": clean_host,
        "started_at": clean_started,
        "finished_at": clean_finished,
        "duration_s": clean_duration,
        "shards": clean_shards,
        "stages": {name: clean_stages[name].to_dict() for name in sorted(clean_stages)},
        "failed_stages": list(failed_stages),
        "verdict": clean_verdict,
    }
    digest = compute_receipt_digest(body)
    return MetalReceipt(
        schema_version=RECEIPT_SCHEMA_VERSION,
        head_sha=clean_head,
        base_sha=clean_base,
        tree_dirty=clean_dirty,
        mode=clean_mode,
        host=clean_host,
        started_at=clean_started,
        finished_at=clean_finished,
        duration_s=clean_duration,
        shards=clean_shards,
        stages=clean_stages,
        failed_stages=failed_stages,
        verdict=clean_verdict,
        receipt_digest=digest,
    )


def parse_and_validate_receipt(raw: bytes | str) -> MetalReceipt:
    """Strictly parse and cryptographically validate a MetalReceipt payload."""
    if isinstance(raw, bytes):
        if len(raw) > MAX_RECEIPT_BYTES:
            raise MetalReceiptError(
                "file_too_large",
                f"receipt size {len(raw)} exceeds maximum {MAX_RECEIPT_BYTES} bytes",
            )
        if b"\x00" in raw:
            raise MetalReceiptError("control_character", "receipt contains NUL byte")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MetalReceiptError("invalid_utf8", f"receipt is not valid UTF-8: {exc}") from exc
    else:
        text = raw

    parsed = loads_strict_json(text, max_bytes=MAX_RECEIPT_BYTES)
    if not isinstance(parsed, dict):
        raise MetalReceiptError(
            "invalid_root", f"receipt root must be a JSON object, got {type(parsed).__name__}"
        )
    obj = cast(dict[str, object], parsed)
    keys = set(obj.keys())
    missing = sorted(_EXPECTED_RECEIPT_KEYS - keys)
    if missing:
        raise MetalReceiptError("missing_fields", f"receipt missing required fields: {missing}")
    extra = sorted(keys - _EXPECTED_RECEIPT_KEYS)
    if extra:
        raise MetalReceiptError("unknown_fields", f"receipt has unknown extra fields: {extra}")

    schema_version = _require_str(obj["schema_version"], "schema_version", min_len=1, max_len=64)
    if schema_version != RECEIPT_SCHEMA_VERSION:
        raise MetalReceiptError(
            "unsupported_schema",
            f"expected schema_version {RECEIPT_SCHEMA_VERSION!r}, got {schema_version!r}",
        )

    head_sha = _require_sha40(obj["head_sha"], "head_sha")
    base_sha = _require_sha40(obj["base_sha"], "base_sha")
    tree_dirty = _require_strict_bool(obj["tree_dirty"], "tree_dirty")
    mode = _require_mode(obj["mode"], "mode")
    host = _require_host(obj["host"], "host")
    started_at, started_dt = _parse_iso8601_tz(obj["started_at"], "started_at")
    finished_at, finished_dt = _parse_iso8601_tz(obj["finished_at"], "finished_at")
    span_s = _compute_elapsed_seconds(started_dt, finished_dt)
    if span_s > MAX_DURATION_S:
        raise MetalReceiptError(
            "out_of_bounds", f"elapsed timestamp span exceeds {MAX_DURATION_S}s"
        )
    duration_s = _require_finite_nonneg_float(obj["duration_s"], "duration_s")
    shards = _require_strict_int(obj["shards"], "shards", min_val=MIN_SHARDS, max_val=MAX_SHARDS)
    stages = _validate_stages_mapping(obj["stages"])
    _validate_duration_consistency(duration_s, span_s, stages)

    raw_failed = obj["failed_stages"]
    if not isinstance(raw_failed, list):
        raise MetalReceiptError(
            "invalid_failed_stages",
            f"failed_stages must be a list, got {type(raw_failed).__name__}",
        )
    failed_items = cast(list[object], raw_failed)
    if len(failed_items) > MAX_STAGES:
        raise MetalReceiptError(
            "out_of_bounds", f"failed_stages count {len(failed_items)} exceeds {MAX_STAGES}"
        )
    failed_list = [_require_stage_name(item, "failed_stages item") for item in failed_items]
    if len(set(failed_list)) != len(failed_list):
        raise MetalReceiptError("inconsistent_failed_stages", "failed_stages contains duplicates")
    if failed_list != sorted(failed_list):
        raise MetalReceiptError(
            "inconsistent_failed_stages", "failed_stages must be sorted lexicographically"
        )
    expected_failed = sorted(name for name, stage in stages.items() if stage.exit_code != 0)
    if failed_list != expected_failed:
        raise MetalReceiptError(
            "inconsistent_failed_stages",
            f"failed_stages {failed_list} does not match non-zero stages {expected_failed}",
        )

    verdict = _require_verdict(obj["verdict"], "verdict")
    if verdict == "PASSED":
        if tree_dirty:
            raise MetalReceiptError(
                "inconsistent_verdict", "verdict PASSED is forbidden when tree_dirty is true"
            )
        if failed_list:
            raise MetalReceiptError(
                "inconsistent_verdict",
                f"verdict PASSED is forbidden with failed_stages={failed_list}",
            )
    elif not tree_dirty and not failed_list:
        raise MetalReceiptError(
            "inconsistent_verdict",
            "verdict FAILED requires tree_dirty=true or at least one failed stage",
        )

    receipt_digest = _require_sha256(obj["receipt_digest"], "receipt_digest")

    receipt = MetalReceipt(
        schema_version=RECEIPT_SCHEMA_VERSION,
        head_sha=head_sha,
        base_sha=base_sha,
        tree_dirty=tree_dirty,
        mode=mode,
        host=host,
        started_at=started_at,
        finished_at=finished_at,
        duration_s=duration_s,
        shards=shards,
        stages=stages,
        failed_stages=tuple(failed_list),
        verdict=verdict,
        receipt_digest=receipt_digest,
    )
    expected_digest = compute_receipt_digest(receipt.body_dict())
    if not hmac.compare_digest(receipt_digest, expected_digest):
        raise MetalReceiptError(
            "digest_mismatch",
            f"receipt_digest mismatch: expected {expected_digest}, got {receipt_digest}",
        )
    return receipt


def write_receipt_atomic(path: Path, receipt: MetalReceipt) -> Path:
    """Re-validate ``receipt`` and persist it atomically (tmp + fsync + os.replace)."""
    rendered = (
        json.dumps(
            receipt.to_dict(),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    encoded = rendered.encode("utf-8")
    # Self-verify serialized bytes before touching disk (TigerStyle assertion).
    parse_and_validate_receipt(encoded)
    write_file_atomic(path, encoded, max_bytes=MAX_RECEIPT_BYTES)
    return path


def verify_receipt_file(
    receipt_path: Path,
    *,
    expected_sha: str,
    require_mode: ReceiptMode | None = None,
    require_stages: Sequence[str] | None = None,
) -> MetalReceipt:
    """Fail-closed verifier enforcing schema, digest, clean tree, SHA, mode, and stage policy."""
    clean_expected_sha = _require_sha40(expected_sha, "expected_sha")
    clean_require_mode = (
        _require_mode(require_mode, "require_mode") if require_mode is not None else None
    )
    clean_require_stages: tuple[str, ...] = ()
    if require_stages is not None:
        if len(require_stages) == 0 or len(require_stages) > MAX_STAGES:
            raise MetalReceiptError(
                "invalid_require_stages",
                f"require_stages count {len(require_stages)} outside [1, {MAX_STAGES}]",
            )
        seen: set[str] = set()
        validated_req: list[str] = []
        for item in require_stages:
            stage_name = _require_stage_name(item, "require_stages")
            if stage_name in seen:
                raise MetalReceiptError(
                    "invalid_require_stages", f"duplicate required stage: {stage_name!r}"
                )
            seen.add(stage_name)
            validated_req.append(stage_name)
        clean_require_stages = tuple(validated_req)

    raw = read_regular_file(receipt_path, max_bytes=MAX_RECEIPT_BYTES)
    receipt = parse_and_validate_receipt(raw)

    if not hmac.compare_digest(receipt.head_sha, clean_expected_sha):
        raise MetalReceiptError(
            "head_sha_mismatch",
            f"receipt head_sha {receipt.head_sha} does not match expected {clean_expected_sha}",
        )
    if receipt.tree_dirty:
        raise MetalReceiptError("dirty_tree", "receipt reports tree_dirty=true")
    if receipt.verdict != "PASSED":
        raise MetalReceiptError(
            "verdict_failed",
            f"receipt verdict is {receipt.verdict!r} (failed_stages={list(receipt.failed_stages)})",
        )
    if receipt.failed_stages:
        raise MetalReceiptError(
            "failed_stage", f"receipt contains failed stages: {list(receipt.failed_stages)}"
        )
    for stage_name, stage in receipt.stages.items():
        if stage.exit_code != 0:
            raise MetalReceiptError(
                "failed_stage",
                f"stage {stage_name!r} has non-zero exit_code {stage.exit_code}",
            )
    if clean_require_mode is not None and receipt.mode != clean_require_mode:
        raise MetalReceiptError(
            "mode_mismatch",
            f"receipt mode {receipt.mode!r} does not match required {clean_require_mode!r}",
        )
    # Enforce default required stages for the receipt's mode, plus any extra
    # caller-specified stages (strictly additive so defaults cannot be weakened).
    mode_defaults = REQUIRED_STAGES_BY_MODE[receipt.mode]
    effective_required = tuple(dict.fromkeys((*mode_defaults, *clean_require_stages)))
    missing_stages = [name for name in effective_required if name not in receipt.stages]
    if missing_stages:
        raise MetalReceiptError(
            "missing_required_stages",
            f"receipt (mode={receipt.mode!r}) is missing required stages: {missing_stages}",
        )
    return receipt


# ---------------------------------------------------------------------------
# Deterministic Greedy LPT Shard Planner
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ShardAssignment:
    """One deterministic shard bucket with explicit pytest file paths.

    Callers should execute ``pytest <files...>`` using ``self.files`` directly
    rather than ``scripts/gate.py --shard I/N``, because ``plan-shards``
    partitions by caller-supplied timing data via greedy LPT whereas
    ``gate.py --shard`` uses its static ``TEST_SECONDS`` table.
    """

    index: int
    total: int
    files: tuple[str, ...]
    estimated_duration_s: float

    @property
    def spec(self) -> str:
        return f"{self.index}/{self.total}"

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "total": self.total,
            "spec": self.spec,
            "file_count": len(self.files),
            "estimated_duration_s": round(self.estimated_duration_s, 6),
            "files": list(self.files),
        }


@dataclass(frozen=True, slots=True)
class ShardPlan:
    """Complete deterministic shard plan with balance telemetry and canonical digest."""

    tests_dir: str
    total_shards: int
    total_files: int
    total_estimated_s: float
    max_shard_s: float
    min_shard_s: float
    imbalance_ratio: float
    shards: tuple[ShardAssignment, ...]
    plan_digest: str
    unknown_duration_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": SHARD_PLAN_SCHEMA_VERSION,
            "tests_dir": self.tests_dir,
            "total_shards": self.total_shards,
            "total_files": self.total_files,
            "total_estimated_s": round(self.total_estimated_s, 6),
            "max_shard_s": round(self.max_shard_s, 6),
            "min_shard_s": round(self.min_shard_s, 6),
            "imbalance_ratio": round(self.imbalance_ratio, 6),
            "unknown_duration_keys": list(self.unknown_duration_keys),
            "plan_digest": self.plan_digest,
            "shards": [shard.to_dict() for shard in self.shards],
        }


def _validate_test_path(path_str: object, field: str = "test_file") -> str:
    text = _require_str(path_str, field, min_len=1, max_len=MAX_PATH_LEN)
    if text != text.strip():
        raise ShardPlanError("invalid_path", f"{field} has leading/trailing whitespace: {text!r}")
    if "\\" in text or text.startswith("/"):
        raise ShardPlanError("invalid_path", f"{field} must be a relative POSIX path: {text!r}")
    parts = text.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ShardPlanError("invalid_path", f"{field} has invalid path segment: {text!r}")
    return text


def load_durations_file(path: Path) -> dict[str, float]:
    """Load and strictly validate a JSON test-duration mapping."""
    raw = read_regular_file(path, max_bytes=MAX_DURATIONS_BYTES)
    if b"\x00" in raw:
        raise ShardPlanError("control_character", "durations file contains NUL byte")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ShardPlanError("invalid_utf8", f"durations file is not valid UTF-8: {exc}") from exc
    parsed = loads_strict_json(text, max_bytes=MAX_DURATIONS_BYTES)
    if not isinstance(parsed, dict):
        raise ShardPlanError(
            "invalid_durations",
            f"durations JSON must be an object, got {type(parsed).__name__}",
        )
    obj = cast(dict[str, object], parsed)
    if len(obj) > MAX_TEST_FILES:
        raise ShardPlanError(
            "out_of_bounds",
            f"durations entry count {len(obj)} exceeds maximum {MAX_TEST_FILES}",
        )
    out: dict[str, float] = {}
    for raw_key, raw_val in obj.items():
        key = _validate_test_path(raw_key, "durations key")
        val = _require_finite_nonneg_float(raw_val, f"durations[{key!r}]")
        out[key] = val
    return out


def discover_test_files(tests_dir: Path) -> list[tuple[str, str]]:
    """Discover pytest test files under ``tests_dir`` deterministically.

    Returns sorted ``(display_path, rel_to_tests_dir)`` pairs matching
    ``scripts/gate.py`` and pytest's default ``test_*.py`` / ``*_test.py``
    collection patterns. Never skips subdirectories silently and fails closed
    on symlinks or unreadable directories.
    """
    refuse_symlinks(tests_dir)
    try:
        st = os.lstat(tests_dir)
    except FileNotFoundError as exc:
        raise ShardPlanError(
            "invalid_tests_dir", f"tests_dir is not a directory: {tests_dir}"
        ) from exc
    except OSError as exc:
        raise ShardPlanError(
            "io_error", f"unable to inspect tests_dir {tests_dir}: {exc.strerror or exc}"
        ) from exc
    if not stat.S_ISDIR(st.st_mode):
        raise ShardPlanError("invalid_tests_dir", f"tests_dir is not a directory: {tests_dir}")
    try:
        resolved = tests_dir.resolve()
    except OSError as exc:
        raise ShardPlanError(
            "io_error", f"unable to resolve tests_dir {tests_dir}: {exc.strerror or exc}"
        ) from exc
    if resolved == resolved.parent:
        raise ShardPlanError("invalid_tests_dir", "refusing filesystem root as tests_dir")

    if tests_dir == Path("."):
        prefix: Path | None = None
    elif not tests_dir.is_absolute():
        prefix = Path(tests_dir.as_posix().rstrip("/"))
    else:
        prefix = Path(resolved.name)

    def _on_walk_error(exc: OSError) -> NoReturn:
        target = exc.filename if exc.filename else str(tests_dir)
        raise ShardPlanError(
            "unreadable_tests_dir",
            f"unable to traverse tests directory {target}: {exc.strerror or exc}",
        ) from exc

    found: list[tuple[str, str]] = []
    for root_str, dirnames, filenames in os.walk(
        tests_dir, followlinks=False, onerror=_on_walk_error
    ):
        root_path = Path(root_str)
        # Sort dirnames in place for deterministic traversal without skipping any
        # directory that scripts/gate.py's rglob() would include.
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            candidate_dir = root_path / dirname
            try:
                dir_st = os.lstat(candidate_dir)
            except OSError as exc:
                raise ShardPlanError(
                    "io_error",
                    f"unable to inspect directory {candidate_dir}: {exc.strerror or exc}",
                ) from exc
            if stat.S_ISLNK(dir_st.st_mode):
                raise ShardPlanError(
                    "symlink_rejected", f"refusing symlink directory inside tests: {candidate_dir}"
                )
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            if not (filename.startswith("test_") or filename.endswith("_test.py")):
                continue
            file_path = root_path / filename
            try:
                file_st = os.lstat(file_path)
            except OSError as exc:
                raise ShardPlanError(
                    "io_error",
                    f"unable to inspect test file {file_path}: {exc.strerror or exc}",
                ) from exc
            if stat.S_ISLNK(file_st.st_mode):
                raise ShardPlanError("symlink_rejected", f"refusing symlink test file: {file_path}")
            if not stat.S_ISREG(file_st.st_mode):
                continue
            rel = file_path.relative_to(tests_dir).as_posix()
            display = rel if prefix is None else (prefix / rel).as_posix()
            _validate_test_path(display, "discovered test file")
            found.append((display, rel))
            if len(found) > MAX_TEST_FILES:
                raise ShardPlanError(
                    "out_of_bounds",
                    f"discovered test file count exceeds maximum {MAX_TEST_FILES}",
                )

    if not found:
        raise ShardPlanError("no_test_files", f"no test files discovered under {tests_dir}")
    found.sort(key=lambda pair: pair[0])
    return found


def plan_shards(
    files: Sequence[str],
    *,
    shards: int,
    durations: Mapping[str, float] | None = None,
    default_duration_s: float = DEFAULT_TEST_DURATION_S,
    tests_dir_label: str = "tests",
    extra_unknown_duration_keys: Sequence[str] = (),
) -> ShardPlan:
    """Partition ``files`` into ``shards`` balanced non-empty buckets via greedy LPT.

    Algorithm:
    1. Reject ``shards > len(files)`` so every shard receives at least one test file
       (preventing an empty pytest invocation from running the full suite).
    2. Sort files by ``(-duration_s, path)`` (longest processing time first,
       lexicographic tie-break independent of ``PYTHONHASHSEED`` and input order).
    3. Assign each file to the shard minimizing ``(load_s, file_count, shard_index)``.
    4. Sort each shard's file list lexicographically and verify zero dropped,
       duplicated, or empty shards.
    """
    total_shards = _require_strict_int(shards, "shards", min_val=MIN_SHARDS, max_val=MAX_SHARDS)
    default_dur = _require_finite_nonneg_float(default_duration_s, "default_duration_s")
    if len(files) == 0 or len(files) > MAX_TEST_FILES:
        raise ShardPlanError(
            "out_of_bounds",
            f"test file count {len(files)} outside [1, {MAX_TEST_FILES}]",
        )

    validated_files: list[str] = []
    seen_files: set[str] = set()
    for raw_file in files:
        clean_file = _validate_test_path(raw_file, "test_file")
        if clean_file in seen_files:
            raise ShardPlanError("duplicate_test_file", f"duplicate test file: {clean_file!r}")
        seen_files.add(clean_file)
        validated_files.append(clean_file)

    if total_shards > len(validated_files):
        raise ShardPlanError(
            "too_many_shards",
            f"requested {total_shards} shards for only {len(validated_files)} test files "
            "(every shard must contain at least one test file)",
        )

    validated_durations: dict[str, float] = {}
    unknown_keys_set: set[str] = {
        _validate_test_path(k, "unknown_duration_keys") for k in extra_unknown_duration_keys
    }
    if durations is not None:
        if len(durations) > MAX_TEST_FILES:
            raise ShardPlanError(
                "out_of_bounds",
                f"durations map size {len(durations)} exceeds {MAX_TEST_FILES}",
            )
        for key, raw_val in durations.items():
            clean_key = _validate_test_path(key, "durations key")
            val = _require_finite_nonneg_float(raw_val, f"durations[{clean_key!r}]")
            validated_durations[clean_key] = val
            if clean_key not in seen_files:
                unknown_keys_set.add(clean_key)

    weighted = [(path, validated_durations.get(path, default_dur)) for path in validated_files]
    # Strict LPT with lexicographic tie-break.
    weighted.sort(key=lambda item: (-item[1], item[0]))

    buckets: list[list[str]] = [[] for _ in range(total_shards)]
    loads: list[float] = [0.0] * total_shards

    for path, weight in weighted:
        best_idx = 0
        best_key = (loads[0], len(buckets[0]), 0)
        for idx in range(1, total_shards):
            candidate_key = (loads[idx], len(buckets[idx]), idx)
            if candidate_key < best_key:
                best_key = candidate_key
                best_idx = idx
        buckets[best_idx].append(path)
        loads[best_idx] += weight

    assignments = tuple(
        ShardAssignment(
            index=idx + 1,
            total=total_shards,
            files=tuple(sorted(buckets[idx])),
            estimated_duration_s=loads[idx],
        )
        for idx in range(total_shards)
    )

    # TigerStyle post-condition: exact non-empty partition (zero dropped, zero duplicated).
    flattened = [name for shard in assignments for name in shard.files]
    if (
        any(not shard.files for shard in assignments)
        or len(flattened) != len(validated_files)
        or sorted(flattened) != sorted(validated_files)
    ):
        raise ShardPlanError(
            "partition_invariant_violation",
            "internal error: shard plan produced empty, dropped, or duplicated test files",
        )

    total_est = sum(loads)
    max_load = max(loads)
    min_load = min(loads)
    mean_load = total_est / total_shards
    imbalance = (max_load / mean_load) if mean_load > 0.0 else 1.0

    digest_payload: dict[str, object] = {
        "schema_version": SHARD_PLAN_SCHEMA_VERSION,
        "total_shards": total_shards,
        "shards": [
            {
                "index": s.index,
                "files": list(s.files),
                "estimated_duration_s": round(s.estimated_duration_s, 6),
            }
            for s in assignments
        ],
    }
    plan_digest = canonical_domain_sha256(SHARD_PLAN_SCHEMA_VERSION, digest_payload)
    return ShardPlan(
        tests_dir=tests_dir_label,
        total_shards=total_shards,
        total_files=len(validated_files),
        total_estimated_s=total_est,
        max_shard_s=max_load,
        min_shard_s=min_load,
        imbalance_ratio=imbalance,
        shards=assignments,
        plan_digest=plan_digest,
        unknown_duration_keys=tuple(sorted(unknown_keys_set)),
    )


def plan_shards_for_dir(
    tests_dir: Path,
    *,
    shards: int,
    durations_path: Path | None = None,
    default_duration_s: float = DEFAULT_TEST_DURATION_S,
) -> ShardPlan:
    """Discover tests under ``tests_dir`` and build a deterministic LPT shard plan."""
    discovered = discover_test_files(tests_dir)
    resolved_durations: dict[str, float] = {}
    unknown_keys: list[str] = []
    if durations_path is not None:
        raw_durations = load_durations_file(durations_path)
        matched_keys: set[str] = set()
        for display, rel in discovered:
            has_display = display in raw_durations
            has_rel = display != rel and rel in raw_durations
            if has_display and has_rel and raw_durations[display] != raw_durations[rel]:
                raise ShardPlanError(
                    "conflicting_durations",
                    f"conflicting duration values for {display!r} and {rel!r}",
                )
            if has_display:
                resolved_durations[display] = raw_durations[display]
                matched_keys.add(display)
            elif has_rel:
                resolved_durations[display] = raw_durations[rel]
                matched_keys.add(rel)
        unknown_keys = sorted(k for k in raw_durations if k not in matched_keys)

    label = tests_dir.as_posix() if not tests_dir.is_absolute() else tests_dir.resolve().name
    return plan_shards(
        [display for display, _ in discovered],
        shards=shards,
        durations=resolved_durations,
        default_duration_s=default_duration_s,
        tests_dir_label=label,
        extra_unknown_duration_keys=unknown_keys,
    )


# ---------------------------------------------------------------------------
# Pure Read-Only Git Merge-Train Pre-Flight Checker
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BranchCheckResult:
    """Base-merge compatibility status for one candidate branch."""

    branch: str
    commit_sha: str
    clean_against_base: bool
    conflicting_files: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "branch": self.branch,
            "commit_sha": self.commit_sha,
            "clean_against_base": self.clean_against_base,
            "conflicting_files": list(self.conflicting_files),
        }


@dataclass(frozen=True, slots=True)
class TrainStepConflict:
    """Conflict encountered when folding a candidate branch into the merge train."""

    branch: str
    against: Literal["base", "train"]
    train_branches: tuple[str, ...]
    conflicting_files: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "branch": self.branch,
            "against": self.against,
            "train_branches": list(self.train_branches),
            "conflicting_files": list(self.conflicting_files),
        }


@dataclass(frozen=True, slots=True)
class PairwiseConflict:
    """Conflict detected between two candidate PR branches relative to base."""

    branch_a: str
    branch_b: str
    conflicting_files: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "branch_a": self.branch_a,
            "branch_b": self.branch_b,
            "conflicting_files": list(self.conflicting_files),
        }


@dataclass(frozen=True, slots=True)
class MergeTrainReport:
    """Complete read-only merge-train pre-flight report."""

    base_ref: str
    base_sha: str
    all_clean: bool
    clean_batch: tuple[str, ...]
    serial_staging: tuple[str, ...]
    colliding_files: tuple[str, ...]
    final_tree_oid: str
    branch_checks: tuple[BranchCheckResult, ...]
    train_conflicts: tuple[TrainStepConflict, ...]
    pairwise_conflicts: tuple[PairwiseConflict, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": MERGE_TRAIN_SCHEMA_VERSION,
            "base_ref": self.base_ref,
            "base_sha": self.base_sha,
            "all_clean": self.all_clean,
            "clean_batch": list(self.clean_batch),
            "serial_staging": list(self.serial_staging),
            "colliding_files": list(self.colliding_files),
            "final_tree_oid": self.final_tree_oid,
            "branch_checks": [item.to_dict() for item in self.branch_checks],
            "train_conflicts": [item.to_dict() for item in self.train_conflicts],
            "pairwise_conflicts": [item.to_dict() for item in self.pairwise_conflicts],
        }


def _validate_git_ref(ref: object, field: str) -> str:
    text = _require_str(ref, field, min_len=1, max_len=MAX_REF_LEN)
    if text != text.strip() or any(ch.isspace() for ch in text):
        raise MergeTrainError("invalid_ref", f"{field} must not contain whitespace: {text!r}")
    if text.startswith("-"):
        raise MergeTrainError("invalid_ref", f"{field} must not start with '-': {text!r}")
    return text


def _run_git(
    args: Sequence[str],
    *,
    repo_dir: Path,
    env: Mapping[str, str],
    timeout_s: float,
    extra_git_args: Sequence[str] = (),
) -> subprocess.CompletedProcess[bytes]:
    # subprocess needs exclusive reaping and a stable SIGCHLD disposition.
    # Auto-reaping can make a lost conflict exit status look like success.
    if hasattr(signal, "SIGCHLD") and signal.getsignal(signal.SIGCHLD) is not signal.SIG_DFL:
        raise MergeTrainError(
            "ignored_sigchld", "SIGCHLD must be SIG_DFL for reliable git exit status"
        )
    try:
        proc = subprocess.run(
            ["git", *_SAFE_GIT_GLOBAL_ARGS, *extra_git_args, *args],
            cwd=repo_dir,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as exc:
        raise MergeTrainError("git_not_found", "git executable not found in PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise MergeTrainError(
            "git_timeout", f"git {' '.join(args[:3])} timed out after {timeout_s}s"
        ) from exc
    except OSError as exc:
        raise MergeTrainError(
            "io_error", f"unable to execute git {' '.join(args[:3])}: {exc.strerror or exc}"
        ) from exc
    if len(proc.stdout) > MAX_GIT_OUTPUT_BYTES or len(proc.stderr) > MAX_GIT_OUTPUT_BYTES:
        raise MergeTrainError(
            "git_output_too_large",
            f"git output exceeded maximum of {MAX_GIT_OUTPUT_BYTES} bytes",
        )
    return proc


def _validate_git_alternate_path(path_str: str, label: str) -> None:
    """Reject paths containing git alternate-object delimiters (':', os.pathsep, quotes, newlines)."""
    if (
        ":" in path_str
        or os.pathsep in path_str
        or '"' in path_str
        or "\n" in path_str
        or "\r" in path_str
    ):
        raise MergeTrainError(
            "invalid_repo_path",
            f"{label} contains unsupported git alternate path character (':' or quote): {path_str!r}",
        )


def _discover_custom_merge_driver_keys(
    *,
    repo_dir: Path,
    env: Mapping[str, str],
    timeout_s: float,
) -> tuple[str, ...]:
    """Return every repo-local ``merge.*.driver`` config key so it can be neutralized."""
    proc = _run_git(
        ["config", "--null", "--name-only", "--get-regexp", r"^merge\..*\.driver$"],
        repo_dir=repo_dir,
        env=env,
        timeout_s=timeout_s,
    )
    if proc.returncode == 1:
        return ()
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise MergeTrainError("git_error", f"unable to inspect repo merge driver config: {detail}")
    keys: list[str] = []
    seen: set[str] = set()
    for raw_key in proc.stdout.split(b"\x00"):
        if not raw_key:
            continue
        key = raw_key.decode("utf-8", errors="replace").strip()
        if key and key not in seen:
            seen.add(key)
            keys.append(key)
    return tuple(keys)


def _apply_merge_driver_neutralization(env: dict[str, str], driver_keys: Sequence[str]) -> None:
    """Neutralize discovered ``merge.*.driver`` keys via ``GIT_CONFIG_COUNT`` env vars.

    Using ``GIT_CONFIG_COUNT``/``GIT_CONFIG_KEY_i``/``GIT_CONFIG_VALUE_i`` avoids
    ``-c key=value`` delimiter ambiguity when a subsection name itself contains ``=``.
    """
    if not driver_keys:
        return
    env["GIT_CONFIG_COUNT"] = str(len(driver_keys))
    for idx, key in enumerate(driver_keys):
        env[f"GIT_CONFIG_KEY_{idx}"] = key
        env[f"GIT_CONFIG_VALUE_{idx}"] = ""


def _is_unsafe_gitattributes_token(token: str) -> bool:
    """Return True if a gitattributes token defines a macro or touches ``merge``."""
    for candidate in (token, token.strip('"')):
        lower = candidate.lower()
        if (
            lower.startswith("[attr]")
            or lower in ("merge", "-merge", "!merge")
            or lower.startswith("merge=")
        ):
            return True
    return False


def _check_info_attributes(
    *,
    repo_dir: Path,
    env: Mapping[str, str],
    timeout_s: float,
) -> None:
    """Fail closed if ``.git/info/attributes`` sets any ``merge`` attribute or macro.

    ``--attr-source=<empty tree>`` neutralizes tracked ``.gitattributes`` and
    blanking ``merge.*.driver`` stops custom drivers, but Git still reads
    ``.git/info/attributes`` where built-in drivers like ``merge=union`` or
    custom ``[attr]`` macros can silently mask real conflicts and produce false
    ``all_clean: true``.
    """
    proc = _run_git(
        ["rev-parse", "--git-common-dir"],
        repo_dir=repo_dir,
        env=env,
        timeout_s=timeout_s,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise MergeTrainError("git_error", f"unable to resolve git common dir: {detail}")
    raw_common_str = proc.stdout.decode("utf-8", errors="replace").rstrip("\r\n")
    if not raw_common_str:
        raise MergeTrainError("git_error", "git rev-parse --git-common-dir returned empty path")
    raw_common_path = Path(raw_common_str)
    common_dir_candidate = (
        raw_common_path if raw_common_path.is_absolute() else (repo_dir / raw_common_path)
    )
    try:
        git_common_dir = Path(os.path.realpath(common_dir_candidate, strict=True))
        common_dir_ok = git_common_dir.is_dir()
    except OSError as exc:
        raise MergeTrainError(
            "io_error", f"unable to resolve git common dir: {exc.strerror or exc}"
        ) from exc
    if not common_dir_ok:
        raise MergeTrainError(
            "invalid_repo", f"git common directory does not exist: {git_common_dir}"
        )

    # Resolve the git common directory first so symlinked --repo paths work,
    # while read_regular_file still refuses symlinked info/ or info/attributes.
    attr_path = git_common_dir / "info" / "attributes"

    try:
        raw_bytes = read_regular_file(attr_path, max_bytes=MAX_GIT_ATTRIBUTES_BYTES)
    except MetalReceiptError as exc:
        if exc.reason == "file_not_found":
            return
        raise MergeTrainError(exc.reason, exc.message) from exc

    if b"\x00" in raw_bytes:
        raise MergeTrainError(
            "unsafe_git_attributes",
            f"info/attributes contains NUL byte: {attr_path}",
        )
    try:
        text = raw_bytes.removeprefix(b"\xef\xbb\xbf").decode("utf-8")
    except UnicodeDecodeError as exc:
        raise MergeTrainError(
            "unsafe_git_attributes",
            f"info/attributes is not valid UTF-8: {attr_path}",
        ) from exc

    # Split strictly on LF (not str.splitlines(), which splits on CR/FF/VT/NEL/LS
    # that Git does not treat as line endings) and inspect every token fail-closed.
    for lineno, raw_line in enumerate(text.split("\n"), start=1):
        line = raw_line.removesuffix("\r")
        stripped = line.lstrip(" \t")
        if not stripped or stripped.startswith("#"):
            continue
        for token in stripped.replace('"', " ").split():
            if _is_unsafe_gitattributes_token(token):
                raise MergeTrainError(
                    "unsafe_git_attributes",
                    f"{attr_path}:{lineno} contains unsafe gitattributes token {token!r}, "
                    "which can override conflict detection; remove merge attributes and "
                    "custom macros from info/attributes",
                )


def _resolve_commit_sha(
    ref: str,
    *,
    repo_dir: Path,
    env: Mapping[str, str],
    timeout_s: float,
) -> str:
    proc = _run_git(
        ["rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        repo_dir=repo_dir,
        env=env,
        timeout_s=timeout_s,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise MergeTrainError("unknown_ref", f"unable to resolve commit ref {ref!r}: {detail}")
    sha = proc.stdout.decode("utf-8", errors="replace").strip()
    return _require_sha40(sha, f"commit sha for {ref!r}")


def _resolve_tree_oid(
    commit_sha: str,
    *,
    repo_dir: Path,
    env: Mapping[str, str],
    timeout_s: float,
) -> str:
    proc = _run_git(
        ["rev-parse", "--verify", "--end-of-options", f"{commit_sha}^{{tree}}"],
        repo_dir=repo_dir,
        env=env,
        timeout_s=timeout_s,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise MergeTrainError("git_error", f"unable to resolve tree for {commit_sha}: {detail}")
    return _require_sha40(proc.stdout.decode("utf-8", errors="replace").strip(), "tree_oid")


def _parse_merge_tree_output(
    returncode: int,
    stdout: bytes,
    stderr: bytes,
) -> tuple[bool, str, tuple[str, ...]]:
    """Parse ``git merge-tree --write-tree --name-only --no-messages -z`` output.

    Always trusts ``returncode`` (0 = clean, 1 = conflicted, other = error),
    never treating an empty path list as a clean merge.
    """
    if returncode not in (0, 1):
        detail = stderr.decode("utf-8", errors="replace").strip()
        raise MergeTrainError(
            "git_merge_tree_error",
            f"git merge-tree failed with exit {returncode}: {detail}",
        )
    parts = stdout.split(b"\x00")
    if not parts or not parts[0]:
        raise MergeTrainError("git_merge_tree_error", "git merge-tree produced empty tree OID")
    tree_oid = _require_sha40(parts[0].decode("ascii", errors="replace"), "merge_tree_oid")
    if returncode == 0:
        return True, tree_oid, ()

    conflicting: set[str] = set()
    for raw_path in parts[1:]:
        if not raw_path:
            break
        conflicting.add(raw_path.decode("utf-8", errors="replace"))
    return False, tree_oid, tuple(sorted(conflicting))


def _merge_tree_commits(
    commit_a: str,
    commit_b: str,
    *,
    repo_dir: Path,
    env: Mapping[str, str],
    timeout_s: float,
) -> tuple[bool, str, tuple[str, ...]]:
    proc = _run_git(
        [
            "merge-tree",
            "--write-tree",
            "--name-only",
            "--no-messages",
            "-z",
            commit_a,
            commit_b,
        ],
        repo_dir=repo_dir,
        env=env,
        timeout_s=timeout_s,
        extra_git_args=(f"--attr-source={_EMPTY_TREE_OID}",),
    )
    return _parse_merge_tree_output(proc.returncode, proc.stdout, proc.stderr)


def _create_ephemeral_merge_commit(
    tree_oid: str,
    parents: Sequence[str],
    *,
    repo_dir: Path,
    env: Mapping[str, str],
    timeout_s: float,
) -> str:
    args = ["commit-tree", tree_oid]
    for parent in parents:
        args.extend(["-p", parent])
    args.extend(["-m", "swarmlab-ephemeral-merge-train"])
    proc = _run_git(args, repo_dir=repo_dir, env=env, timeout_s=timeout_s)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise MergeTrainError("git_error", f"git commit-tree failed: {detail}")
    return _require_sha40(proc.stdout.decode("utf-8", errors="replace").strip(), "ephemeral_commit")


def check_merge_train(
    *,
    base_ref: str,
    branches: Sequence[str],
    repo_dir: Path = Path("."),
    timeout_s: float = DEFAULT_GIT_TIMEOUT_S,
) -> MergeTrainReport:
    """Check whether ``branches`` merge cleanly onto ``base_ref`` without mutating the repo.

    Configures an ephemeral ``GIT_OBJECT_DIRECTORY`` backed by
    ``GIT_ALTERNATE_OBJECT_DIRECTORIES``, disables lazy fetch and external
    protocols, and neutralizes custom merge drivers BEFORE resolving any commit
    or tree refs, so the working tree, index, refs, and real ``.git/objects``
    remain strictly untouched.
    """
    clean_base_ref = _validate_git_ref(base_ref, "base")
    clean_timeout = _require_finite_nonneg_float(timeout_s, "timeout_s", max_val=MAX_GIT_TIMEOUT_S)
    if clean_timeout < MIN_GIT_TIMEOUT_S:
        raise MergeTrainError(
            "out_of_bounds",
            f"timeout_s {clean_timeout} must be >= {MIN_GIT_TIMEOUT_S}",
        )
    if len(branches) < MIN_MERGE_BRANCHES or len(branches) > MAX_MERGE_BRANCHES:
        raise MergeTrainError(
            "out_of_bounds",
            f"branch count {len(branches)} outside [{MIN_MERGE_BRANCHES}, {MAX_MERGE_BRANCHES}]",
        )
    clean_branches: list[str] = []
    seen_branches: set[str] = set()
    for raw_branch in branches:
        branch = _validate_git_ref(raw_branch, "branch")
        if branch in seen_branches:
            raise MergeTrainError("duplicate_branch", f"duplicate branch in list: {branch!r}")
        seen_branches.add(branch)
        clean_branches.append(branch)

    try:
        is_valid_dir = repo_dir.exists() and repo_dir.is_dir()
    except OSError as exc:
        raise MergeTrainError(
            "io_error", f"unable to inspect repo directory {repo_dir}: {exc.strerror or exc}"
        ) from exc
    if not is_valid_dir:
        raise MergeTrainError("invalid_repo", f"repo directory does not exist: {repo_dir}")

    base_env: dict[str, str] = {
        key: val
        for key, val in os.environ.items()
        if key
        in {"PATH", "HOME", "LANG", "LC_ALL", "TZ", "TMPDIR", "GIT_ALTERNATE_OBJECT_DIRECTORIES"}
    }
    base_env["GIT_TERMINAL_PROMPT"] = "0"
    base_env["GIT_NO_LAZY_FETCH"] = "1"
    base_env["GIT_CONFIG_NOSYSTEM"] = "1"
    base_env["GIT_CONFIG_GLOBAL"] = os.devnull
    base_env["GIT_ATTR_NOSYSTEM"] = "1"

    # Discover the real shared objects directory (path lookup only; no object access).
    obj_proc = _run_git(
        ["rev-parse", "--git-path", "objects"],
        repo_dir=repo_dir,
        env=base_env,
        timeout_s=clean_timeout,
    )
    if obj_proc.returncode != 0:
        detail = obj_proc.stderr.decode("utf-8", errors="replace").strip()
        raise MergeTrainError("invalid_repo", f"not a valid git repository: {detail}")
    raw_obj_path = Path(obj_proc.stdout.decode("utf-8", errors="replace").strip())
    try:
        real_objects_dir = (
            raw_obj_path if raw_obj_path.is_absolute() else (repo_dir / raw_obj_path)
        ).resolve()
        obj_dir_ok = real_objects_dir.is_dir()
    except OSError as exc:
        raise MergeTrainError(
            "io_error", f"unable to resolve repository objects path: {exc.strerror or exc}"
        ) from exc
    if not obj_dir_ok:
        raise MergeTrainError(
            "invalid_repo", f"repository objects directory does not exist: {real_objects_dir}"
        )
    _validate_git_alternate_path(str(real_objects_dir), "repository objects path")

    # Isolate GIT_OBJECT_DIRECTORY BEFORE resolving any commit/tree refs so even
    # partial clones or lazy-fetch hooks can never write into real .git/objects.
    try:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="swarmlab-merge-train-")
    except OSError as exc:
        raise MergeTrainError(
            "io_error", f"unable to create ephemeral object directory: {exc.strerror or exc}"
        ) from exc

    with tmp_ctx as tmp_obj_dir:
        _validate_git_alternate_path(tmp_obj_dir, "ephemeral object directory")
        eph_env = dict(base_env)
        existing_alts = base_env.get("GIT_ALTERNATE_OBJECT_DIRECTORIES", "")
        eph_env["GIT_OBJECT_DIRECTORY"] = tmp_obj_dir
        eph_env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = (
            f"{real_objects_dir}{os.pathsep}{existing_alts}"
            if existing_alts
            else str(real_objects_dir)
        )
        eph_env["GIT_AUTHOR_NAME"] = "swarmlab-merge-train"
        eph_env["GIT_AUTHOR_EMAIL"] = "merge-train@localhost"
        eph_env["GIT_COMMITTER_NAME"] = "swarmlab-merge-train"
        eph_env["GIT_COMMITTER_EMAIL"] = "merge-train@localhost"
        eph_env["GIT_AUTHOR_DATE"] = "1700000000 +0000"
        eph_env["GIT_COMMITTER_DATE"] = "1700000000 +0000"

        driver_keys = _discover_custom_merge_driver_keys(
            repo_dir=repo_dir, env=eph_env, timeout_s=clean_timeout
        )
        _apply_merge_driver_neutralization(eph_env, driver_keys)
        _check_info_attributes(repo_dir=repo_dir, env=eph_env, timeout_s=clean_timeout)

        base_sha = _resolve_commit_sha(
            clean_base_ref, repo_dir=repo_dir, env=eph_env, timeout_s=clean_timeout
        )
        base_tree_oid = _resolve_tree_oid(
            base_sha, repo_dir=repo_dir, env=eph_env, timeout_s=clean_timeout
        )
        branch_shas = {
            branch: _resolve_commit_sha(
                branch, repo_dir=repo_dir, env=eph_env, timeout_s=clean_timeout
            )
            for branch in clean_branches
        }

        branch_checks: list[BranchCheckResult] = []
        merged_on_base: dict[str, str] = {}
        all_colliding: set[str] = set()

        # 1. Check each branch individually against base.
        for branch in clean_branches:
            b_sha = branch_shas[branch]
            clean, tree_oid, conflicts = _merge_tree_commits(
                base_sha,
                b_sha,
                repo_dir=repo_dir,
                env=eph_env,
                timeout_s=clean_timeout,
            )
            branch_checks.append(
                BranchCheckResult(
                    branch=branch,
                    commit_sha=b_sha,
                    clean_against_base=clean,
                    conflicting_files=conflicts,
                )
            )
            all_colliding.update(conflicts)
            if clean:
                merged_on_base[branch] = _create_ephemeral_merge_commit(
                    tree_oid,
                    [base_sha, b_sha],
                    repo_dir=repo_dir,
                    env=eph_env,
                    timeout_s=clean_timeout,
                )

        # 2. Simulate cumulative merge train in candidate order.
        train_head = base_sha
        final_tree_oid = base_tree_oid
        clean_batch: list[str] = []
        serial_staging: list[str] = []
        train_conflicts: list[TrainStepConflict] = []

        for check in branch_checks:
            if not check.clean_against_base:
                serial_staging.append(check.branch)
                train_conflicts.append(
                    TrainStepConflict(
                        branch=check.branch,
                        against="base",
                        train_branches=tuple(clean_batch),
                        conflicting_files=check.conflicting_files,
                    )
                )
                continue

            clean, tree_oid, conflicts = _merge_tree_commits(
                train_head,
                check.commit_sha,
                repo_dir=repo_dir,
                env=eph_env,
                timeout_s=clean_timeout,
            )
            if clean:
                clean_batch.append(check.branch)
                final_tree_oid = tree_oid
                train_head = _create_ephemeral_merge_commit(
                    tree_oid,
                    [train_head, check.commit_sha],
                    repo_dir=repo_dir,
                    env=eph_env,
                    timeout_s=clean_timeout,
                )
            else:
                serial_staging.append(check.branch)
                all_colliding.update(conflicts)
                train_conflicts.append(
                    TrainStepConflict(
                        branch=check.branch,
                        against="train" if clean_batch else "base",
                        train_branches=tuple(clean_batch),
                        conflicting_files=conflicts,
                    )
                )

        # 3. Pairwise conflict matrix between base-clean branches (informational
        #    metadata for reordering/batch planners; does not fail a clean stacked train).
        pairwise_conflicts: list[PairwiseConflict] = []
        for i, branch_a in enumerate(clean_branches):
            merged_a = merged_on_base.get(branch_a)
            if merged_a is None:
                continue
            for branch_b in clean_branches[i + 1 :]:
                if branch_b not in merged_on_base:
                    continue
                clean, _tree_oid, conflicts = _merge_tree_commits(
                    merged_a,
                    branch_shas[branch_b],
                    repo_dir=repo_dir,
                    env=eph_env,
                    timeout_s=clean_timeout,
                )
                if not clean:
                    pairwise_conflicts.append(
                        PairwiseConflict(
                            branch_a=branch_a,
                            branch_b=branch_b,
                            conflicting_files=conflicts,
                        )
                    )

    all_clean = (
        not serial_staging
        and not train_conflicts
        and all(check.clean_against_base for check in branch_checks)
    )
    return MergeTrainReport(
        base_ref=clean_base_ref,
        base_sha=base_sha,
        all_clean=all_clean,
        clean_batch=tuple(clean_batch),
        serial_staging=tuple(serial_staging),
        colliding_files=tuple(sorted(all_colliding)),
        final_tree_oid=final_tree_oid,
        branch_checks=tuple(branch_checks),
        train_conflicts=tuple(train_conflicts),
        pairwise_conflicts=tuple(pairwise_conflicts),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _split_csv_strict(raw: str, field: str) -> list[str]:
    _reject_control_chars(raw, field)
    if not raw:
        raise MetalReceiptError("invalid_argument", f"{field} must not be empty")
    items = raw.split(",")
    for item in items:
        if not item or item != item.strip():
            raise MetalReceiptError(
                "invalid_argument",
                f"{field} contains empty or whitespace-padded item in {raw!r}",
            )
    return items


def _print_json(payload: Mapping[str, object]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))


def _cmd_verify(args: argparse.Namespace) -> int:
    require_stages: list[str] | None = None
    raw_stages = cast(str | None, args.require_stages)
    if raw_stages is not None:
        require_stages = _split_csv_strict(raw_stages, "require-stages")

    receipt = verify_receipt_file(
        Path(cast(str, args.receipt)),
        expected_sha=cast(str, args.expected_sha),
        require_mode=cast(ReceiptMode | None, args.require_mode),
        require_stages=require_stages,
    )
    effective_required = sorted(
        set(REQUIRED_STAGES_BY_MODE[receipt.mode]).union(require_stages or ())
    )
    _print_json(
        {
            "ok": True,
            "status": "verified",
            "schema_version": receipt.schema_version,
            "head_sha": receipt.head_sha,
            "base_sha": receipt.base_sha,
            "mode": receipt.mode,
            "shards": receipt.shards,
            "stages": sorted(receipt.stages),
            "required_stages": effective_required,
            "verdict": receipt.verdict,
            "receipt_digest": receipt.receipt_digest,
        }
    )
    return EXIT_OK


def _cmd_write(args: argparse.Namespace) -> int:
    stages_json_arg = cast(str | None, args.stages_json)
    stages_file_arg = cast(str | None, args.stages_file)
    if stages_json_arg is not None:
        raw_stages = loads_strict_json(stages_json_arg, max_bytes=MAX_STAGES_JSON_BYTES)
    elif stages_file_arg is not None:
        raw_bytes = read_regular_file(Path(stages_file_arg), max_bytes=MAX_STAGES_JSON_BYTES)
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MetalReceiptError(
                "invalid_utf8", f"stages file is not valid UTF-8: {exc}"
            ) from exc
        raw_stages = loads_strict_json(raw_text, max_bytes=MAX_STAGES_JSON_BYTES)
    else:
        raise MetalReceiptError(
            "invalid_argument", "either --stages-json or --stages-file is required"
        )

    stages = _validate_stages_mapping(raw_stages)
    now_dt = datetime.now(UTC)
    raw_started = cast(str | None, args.started_at)
    raw_finished = cast(str | None, args.finished_at)
    raw_host = cast(str | None, args.host)
    duration_arg = cast(float | None, args.duration_s)
    max_stage_dur = max((s.duration_s for s in stages.values()), default=0.0)

    if raw_started is not None and raw_finished is not None:
        started_at, started_dt = _parse_iso8601_tz(raw_started, "started_at")
        finished_at, finished_dt = _parse_iso8601_tz(raw_finished, "finished_at")
        if duration_arg is not None:
            duration_s = _require_finite_nonneg_float(duration_arg, "duration_s")
        else:
            duration_s = round(_compute_elapsed_seconds(started_dt, finished_dt), 6)
    elif raw_started is not None:
        started_at, started_dt = _parse_iso8601_tz(raw_started, "started_at")
        if duration_arg is not None:
            clean_dur = _require_finite_nonneg_float(duration_arg, "duration_s")
            finished_dt = _shift_timestamp(started_dt, clean_dur, "finished_at")
            finished_at = finished_dt.isoformat()
            duration_s = clean_dur
        else:
            min_finished_dt = _shift_timestamp(started_dt, max_stage_dur, "finished_at")
            try:
                finished_dt = max(now_dt, min_finished_dt)
            except OverflowError as exc:
                raise MetalReceiptError(
                    "out_of_bounds",
                    f"finished_at timestamp comparison overflows representable date range: {exc}",
                ) from exc
            finished_at = finished_dt.isoformat()
            duration_s = round(_compute_elapsed_seconds(started_dt, finished_dt), 6)
    elif raw_finished is not None:
        finished_at, finished_dt = _parse_iso8601_tz(raw_finished, "finished_at")
        clean_dur = (
            _require_finite_nonneg_float(duration_arg, "duration_s")
            if duration_arg is not None
            else max_stage_dur
        )
        started_dt = _shift_timestamp(finished_dt, -clean_dur, "started_at")
        started_at = started_dt.isoformat()
        duration_s = clean_dur
    else:
        clean_dur = (
            _require_finite_nonneg_float(duration_arg, "duration_s")
            if duration_arg is not None
            else max_stage_dur
        )
        finished_dt = now_dt
        started_dt = _shift_timestamp(finished_dt, -clean_dur, "started_at")
        started_at = started_dt.isoformat()
        finished_at = finished_dt.isoformat()
        duration_s = clean_dur

    host = raw_host if raw_host is not None else socket.gethostname()

    receipt = build_receipt(
        head_sha=cast(str, args.head_sha),
        base_sha=cast(str, args.base_sha),
        tree_dirty=bool(args.tree_dirty),
        mode=cast(ReceiptMode, args.mode),
        host=host,
        started_at=started_at,
        finished_at=finished_at,
        duration_s=duration_s,
        shards=cast(int, args.shards),
        stages=stages,
    )
    output_path = write_receipt_atomic(Path(cast(str, args.output)), receipt)
    _print_json(
        {
            "ok": True,
            "status": "written",
            "output": str(output_path),
            "schema_version": receipt.schema_version,
            "head_sha": receipt.head_sha,
            "verdict": receipt.verdict,
            "failed_stages": list(receipt.failed_stages),
            "receipt_digest": receipt.receipt_digest,
        }
    )
    return EXIT_OK


def _cmd_plan_shards(args: argparse.Namespace) -> int:
    durations_arg = cast(str | None, args.durations)
    plan = plan_shards_for_dir(
        Path(cast(str, args.tests_dir)),
        shards=cast(int, args.shards),
        durations_path=Path(durations_arg) if durations_arg is not None else None,
        default_duration_s=cast(float, args.default_duration_s),
    )
    _print_json(plan.to_dict())
    return EXIT_OK


def _cmd_check_merge_train(args: argparse.Namespace) -> int:
    branches = _split_csv_strict(cast(str, args.branches), "branches")
    report = check_merge_train(
        base_ref=cast(str, args.base),
        branches=branches,
        repo_dir=Path(cast(str, args.repo)),
        timeout_s=cast(float, args.timeout),
    )
    _print_json(report.to_dict())
    return EXIT_OK if report.all_clean else EXIT_FAIL


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metal_receipt.py",
        description=(
            "SwarmLab bare-metal verification receipt, shard planner, and merge-train checker. "
            "Note: receipt_digest is an unkeyed SHA-256 integrity digest (tamper-evident against "
            "corruption/drift, not a cryptographic signature against an attacker with write access)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser(
        "verify",
        help=(
            "Strictly verify a bare-metal receipt JSON file (checks unkeyed integrity digest, "
            "HEAD SHA, clean tree, duration consistency, and mode-required passing stages; "
            "fast receipts omit test, so merge-gating callers should always pass "
            "--require-mode full or seq)."
        ),
        description=(
            "Strictly verify a swarmlab-metal-receipt/v1 JSON receipt. Note that 'fast' receipts "
            "only require static stages and omit 'test'; merge-gating callers should always pass "
            "--require-mode full (or seq) to enforce full gate coverage including 'test'."
        ),
    )
    p_verify.add_argument("--receipt", required=True, help="Path to receipt JSON file.")
    p_verify.add_argument(
        "--expected-sha", required=True, help="Expected 40-char lowercase hex git HEAD SHA."
    )
    p_verify.add_argument(
        "--require-mode",
        choices=list(VALID_MODES),
        default=None,
        help=(
            "Require exact verification mode (fast, full, or seq). Note: 'fast' receipts omit "
            "'test', so merge-gating callers should always pass --require-mode full (or seq)."
        ),
    )
    p_verify.add_argument(
        "--require-stages",
        default=None,
        help=(
            "Comma-separated additional required passing stage names enforced on top of mode "
            f"defaults (fast: {','.join(SWARMLAB_STATIC_STAGES)}; "
            f"full/seq: {','.join(SWARMLAB_GATE_STAGES)})."
        ),
    )

    p_write = sub.add_parser(
        "write",
        help=(
            "Construct and atomically write a bare-metal receipt sealed with an unkeyed "
            "SHA-256 integrity digest."
        ),
    )
    p_write.add_argument("--output", required=True, help="Destination path for receipt JSON.")
    p_write.add_argument("--head-sha", required=True, help="40-char lowercase hex git HEAD SHA.")
    p_write.add_argument("--base-sha", required=True, help="40-char lowercase hex git base SHA.")
    p_write.add_argument("--mode", required=True, choices=list(VALID_MODES), help="Run mode.")
    p_write.add_argument(
        "--shards",
        required=True,
        type=int,
        help=f"Shard count ({MIN_SHARDS}..{MAX_SHARDS}).",
    )
    stages_group = p_write.add_mutually_exclusive_group(required=True)
    stages_group.add_argument("--stages-json", help="Inline JSON object of stage results.")
    stages_group.add_argument("--stages-file", help="Path to JSON file of stage results.")
    p_write.add_argument(
        "--tree-dirty", action="store_true", help="Mark working tree dirty (forces FAILED)."
    )
    p_write.add_argument("--host", default=None, help="Host identifier (defaults to hostname).")
    p_write.add_argument(
        "--started-at", default=None, help="Timezone-aware ISO-8601 start timestamp."
    )
    p_write.add_argument(
        "--finished-at", default=None, help="Timezone-aware ISO-8601 finish timestamp."
    )
    p_write.add_argument(
        "--duration-s", type=float, default=None, help="Total run duration in seconds."
    )

    p_plan = sub.add_parser(
        "plan-shards",
        help=(
            "Plan balanced non-empty deterministic pytest shards via greedy LPT "
            "(emits explicit file lists aligned with scripts/gate.py discovery)."
        ),
    )
    p_plan.add_argument("--tests-dir", required=True, help="Directory containing pytest files.")
    p_plan.add_argument(
        "--shards",
        required=True,
        type=int,
        help=f"Number of non-empty shards ({MIN_SHARDS}..{MAX_SHARDS}, <= test file count).",
    )
    p_plan.add_argument(
        "--durations",
        default=None,
        help="Optional JSON file mapping test paths to duration seconds.",
    )
    p_plan.add_argument(
        "--default-duration-s",
        type=float,
        default=DEFAULT_TEST_DURATION_S,
        help=f"Fallback duration in seconds for unmeasured files (default {DEFAULT_TEST_DURATION_S}).",
    )

    p_train = sub.add_parser(
        "check-merge-train",
        help="Read-only git merge-tree conflict pre-flight checker for candidate branches.",
    )
    p_train.add_argument("--base", required=True, help="Base git ref (branch, tag, or commit).")
    p_train.add_argument(
        "--branches",
        required=True,
        help=f"Comma-separated candidate branch refs ({MIN_MERGE_BRANCHES}..{MAX_MERGE_BRANCHES}).",
    )
    p_train.add_argument(
        "--repo", default=".", help="Path to git repository (default: current directory)."
    )
    p_train.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_GIT_TIMEOUT_S,
        help=f"Per-git-command timeout in seconds ({MIN_GIT_TIMEOUT_S}..{MAX_GIT_TIMEOUT_S}).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cmd = cast(str, args.command)
        if cmd == "verify":
            return _cmd_verify(args)
        if cmd == "write":
            return _cmd_write(args)
        if cmd == "plan-shards":
            return _cmd_plan_shards(args)
        if cmd == "check-merge-train":
            return _cmd_check_merge_train(args)
        raise MetalReceiptError("unknown_command", f"unsupported command: {cmd!r}")
    except MetalReceiptError as exc:
        _print_json(
            {
                "ok": False,
                "status": "rejected",
                "reason": exc.reason,
                "error": exc.message,
            }
        )
        return EXIT_FAIL
    except OSError as exc:
        _print_json(
            {
                "ok": False,
                "status": "rejected",
                "reason": "io_error",
                "error": exc.strerror or str(exc),
            }
        )
        return EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
