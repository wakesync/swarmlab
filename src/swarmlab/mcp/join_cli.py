"""Read-only Phase 3 Arena Join CLI and offline Witness receipt verifier.

This module is strictly read-only:
- Zero token, wallet, credential, submission, or training paths.
- Local file reads refuse symlinks across the entire path and use ``O_NOFOLLOW``
  with regular-file and bounded-size checks.
- Remote reads allow only HTTPS (public or loopback) or loopback HTTP
  (``127.0.0.1``, ``::1``, ``localhost``), ignore proxy environment variables,
  refuse redirects, enforce an end-to-end monotonic deadline across connect,
  TLS, headers, and body reads, verify ``Content-Length`` against bytes read,
  and cap response size at 4 MiB.
- Arena status and receipt listings enforce a fail-closed allowlist public-Arena
  firewall requiring explicit public markers, allowlisted keys, recursive token
  checks, optional ``--public-manifest`` pinning, and known repo held-out ID
  blocking.
- ``receipts`` requires a pinned Witness Ed25519 public key and verifies every
  receipt with the same full cryptographic, content-ID, and isolation policy
  checks as ``verify-receipt``.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import hmac
import http.client
import io
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import stat
import sys
import time
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NoReturn, Protocol, cast
from urllib.parse import urlsplit

from pydantic import ValidationError

from swarmlab.contracts import (
    CanonicalizationError,
    EvidenceLevel,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    canonical_json_bytes,
    receipt_id_matches_content,
)
from swarmlab.contracts.ed25519 import verify as ed25519_verify
from swarmlab.contracts.models import (
    signed_outcome_for,
    verify_receipt_signature,
    witness_receipt_signing_payload,
)
from swarmlab.contracts.secret_guard import refuse_symlinks_in_path

MAX_PAYLOAD_BYTES = 4 * 1024 * 1024  # 4 MiB hard cap for local and HTTP payloads
DEFAULT_TIMEOUT_SECONDS = 15.0
MAX_TIMEOUT_SECONDS = 60.0
_READ_CHUNK_BYTES = 65_536
_MAX_FIREWALL_DEPTH = 16
_MAX_CONTENT_LENGTH_DIGITS = 20

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_HEX128_RE = re.compile(r"^[0-9a-f]{128}$", re.ASCII)
_ASCII_DIGITS_RE = re.compile(r"^[0-9]+$", re.ASCII)
_NETLOC_RE = re.compile(r"^[A-Za-z0-9.:\-\[\]]+$", re.ASCII)
_HOSTNAME_RE = re.compile(r"^[a-z0-9-]+(?:\.[a-z0-9-]+)*$", re.ASCII)
_CAMEL_BOUNDARY_1_RE = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_BOUNDARY_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_SEP_RE = re.compile(r"[-_]+")
_GYM_TOKEN_RE = re.compile(r"^gym[0-9]*$")

# Signed Arena board snapshot (arena-snapshot-v1) wire constants matching
# swarmlab.telemetry.arena_board_verifier without adding a cross-layer import.
_BOARD_SNAPSHOT_VERSION = "arena-snapshot-v1"
_BOARD_SNAPSHOT_DOMAIN = b"swarmlab:arena-snapshot:v1"
_BOARD_MAX_ENTRIES = 512
_BOARD_MAX_SNAPSHOT_TIME = 253402300799
_BOARD_MAX_STRING_LEN = 4096
_BOARD_PACK_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}$", re.ASCII)
_BOARD_CONTRIBUTOR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,31}$", re.ASCII)
_BOARD_PROBLEM_SEGMENT = r"[a-z0-9](?:[a-z0-9_-]|\.[a-z0-9])*"
_BOARD_PROBLEM_ID_RE = re.compile(
    rf"^{_BOARD_PROBLEM_SEGMENT}(?::{_BOARD_PROBLEM_SEGMENT})*$", re.ASCII
)
_BOARD_RESTRICTED_MARKERS: tuple[str, ...] = (
    "gym",
    "heldout",
    "holdout",
    "nevertrain",
    "quarantin",
    "closedmodelnongym",
    "closedfrontierquarantined",
    "evalonly",
    "donottrain",
)
_BOARD_RESTRICTED_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])|(?<=[a-z0-9])(?=[A-Z]))(?i:"
    + "|".join(r"[^a-z0-9]*".join(word) for word in _BOARD_RESTRICTED_MARKERS)
    + ")"
)
_BOARD_SNAPSHOT_ALLOWED_KEYS = frozenset({"version", "snapshot_time", "entries", "signature_hex"})
_BOARD_ENTRY_ALLOWED_KEYS = frozenset(
    {"track", "pack_id", "pack_sha256", "lock_sha256", "direction", "contributor", "receipt"}
)
_EVIDENCE_LEVEL_BY_NAME: Mapping[str, EvidenceLevel] = {
    level.name.lower(): level for level in EvidenceLevel
}

# Exact FlashProve Witness metric keys exempted ONLY directly under receipt.metrics
# with finite numeric (non-bool) values.
_ALLOWED_RECEIPT_METRICS_KEYS = frozenset({"heldout_used", "heldout_pool_size"})

# Explicit public-Arena marker keys. At least one valid public marker must be
# present on every status document, receipts envelope, or un-enveloped row.
_PUBLIC_MARKER_KEYS = frozenset({"public", "is_public", "visibility", "split"})
_ALLOWED_PUBLIC_SPLITS = frozenset({"public", "arena", "open_arena"})
_ALLOWED_PUBLIC_VISIBILITIES = frozenset({"public", "arena", "open_arena"})

# Strict key allowlists (fail-closed: unknown keys are refused).
_STATUS_ALLOWED_KEYS = frozenset(
    {
        *_PUBLIC_MARKER_KEYS,
        "hill_id",
        "problem_id",
        "pack_lock_sha256",
        "lock_sha256",
        "pack_sha256",
        "active_frontier_score",
        "frontier_score",
        "best_metric",
        "verified_receipt_count",
        "receipt_count",
        "direction",
        "pack_id",
        "tags",
    }
)
_RECEIPT_ENVELOPE_ALLOWED_KEYS = frozenset(
    {
        *_PUBLIC_MARKER_KEYS,
        "receipts",
        "hill_id",
        "pack_id",
        "pack_lock_sha256",
        "tags",
    }
)
_RECEIPT_WRAPPER_ALLOWED_KEYS = frozenset({*_PUBLIC_MARKER_KEYS, "receipt", "tags"})
_VERIFICATION_RECEIPT_ALLOWED_KEYS = frozenset(VerificationReceipt.model_fields.keys())
_DIRECT_RECEIPT_ROW_ALLOWED_KEYS = _VERIFICATION_RECEIPT_ALLOWED_KEYS | _PUBLIC_MARKER_KEYS

_FORBIDDEN_SINGLE_TOKENS = frozenset(
    {
        "gym",
        "heldout",
        "holdout",
        "nevertrain",
        "donottrain",
        "nonpublic",
        "private",
        "quarantine",
        "quarantined",
        "evalonly",
        "internal",
        "restricted",
        "confidential",
        "unverified",
        "secret",
    }
)
_FORBIDDEN_JOINED_MARKERS = (
    "held_out",
    "hold_out",
    "never_train",
    "do_not_train",
    "non_public",
    "eval_only",
    "fork_quarantined",
    "quarantin",
)

# Known held-out task identifiers across SwarmLab's in-repo benchmark packs,
# scoped by pack_id so pack-qualified public/train tasks (such as
# ``cpu-perf-regression-v1:ledger``) are admitted while bare unqualified IDs and
# held-out pack tasks (such as ``oss-ticket-pack-v1:ledger``) fail closed even
# without --public-manifest.
KNOWN_REPO_HELD_OUT_BY_PACK: Mapping[str, frozenset[str]] = {
    "dafny-repair-mini": frozenset(
        {
            "dafny-repair-13-fib-iter",
            "dafny-repair-14-gcd-euclid",
            "dafny-repair-15-pow2",
            "dafny-repair-16-reverse-seq",
            "dafny-repair-17-all-nonneg",
            "dafny-repair-18-index-of-min",
            "dafny-repair-19-bounded-inc",
            "dafny-repair-20-prefix-sum",
        }
    ),
    "lean4-proof-mini": frozenset(
        {
            "lean4-proof-08-list-reverse-involutive",
            "lean4-proof-09-nat-succ-add",
            "lean4-proof-10-tree-mirror-size",
        }
    ),
    "kernel_bench": frozenset(
        {
            "scaled-dot-attn-tile",
            "group-query-attn-score",
            "int8-rowwise-dequant-matmul",
        }
    ),
    "cpu-perf-regression-v1": frozenset(
        {
            "nearest",
            "percentile",
            "dedup",
            "intervals",
        }
    ),
    "rust-perf-pack-v1": frozenset(
        {
            "pack11",
            "varints",
            "morton",
            "select_set",
            "quotients",
            "planar",
            "top_eight",
            "buckets",
            "dense_rank",
            "cyclic",
            "records",
            "recent",
        }
    ),
    "oss-ticket-pack-v1": frozenset(
        {
            "pointer",
            "ledger",
            "calendar_run",
            "window",
        }
    ),
    "algo-opt-pack-v1": frozenset(
        {
            "longest_lis",
            "mst_weight",
            "dag_longest",
            "range_rmq",
            "edit_band",
            "convex_hull_area",
            "max_subarray_k",
            "bipartite_match",
            "fenwick_dynamic",
            "bloom_join",
            "prime_sieve_range",
            "subseq_match",
            "range_distinct",
            "dijkstra_batch",
            "skyline_contour",
            "xor_max_pair",
        }
    ),
}

KNOWN_REPO_HELD_OUT_PROBLEM_IDS: frozenset[str] = frozenset(
    pid for tids in KNOWN_REPO_HELD_OUT_BY_PACK.values() for pid in tids
)


def _normalize_problem_id_key(problem_id: str) -> str:
    return _SEP_RE.sub("_", unicodedata.normalize("NFKC", problem_id).strip().lower())


_NORMALIZED_REPO_HELD_OUT_IDS: frozenset[str] = frozenset(
    _normalize_problem_id_key(pid) for pid in KNOWN_REPO_HELD_OUT_PROBLEM_IDS
)
_NORMALIZED_REPO_HELD_OUT_BY_PACK: dict[str, frozenset[str]] = {
    _normalize_problem_id_key(pack_id): frozenset(_normalize_problem_id_key(pid) for pid in tids)
    for pack_id, tids in KNOWN_REPO_HELD_OUT_BY_PACK.items()
}

# Exact partition of VerificationReceipt fields by Witness Ed25519 signature scope
# (see swarmlab.contracts.models.witness_receipt_signing_payload).
WITNESS_SIGNED_RECEIPT_FIELDS: tuple[str, ...] = (
    "command_sha256",
    "daemon_id",
    "environment_digest",
    "hostile_attestations",
    "hostile_set_sha256",
    "metric_value",
    "metrics",
    "patch_sha256",
    "problem_id",
    "replayed_from_base_sha",
    "request_nonce",
    "run_id",
    "security_acceptance",
    "stderr_sha256",
    "stdout_sha256",
    "timing_samples_s",
    "verdict",
    "warmup_samples_s",
)

WITNESS_UNSIGNED_RECEIPT_FIELDS: tuple[str, ...] = (
    "allow_unsandboxed_reason",
    "attempt_id",
    "duration_seconds",
    "evidence_level",
    "failure_reason",
    "host_telemetry",
    "metadata",
    "receipt_id",
    "sandbox_kind",
    "signature_hex",
    "signer_pubkey_hex",
    "verified_at",
)


class _KeylogControl(Protocol):
    keylog_filename: str | None


class JoinCliError(ValueError):
    """Base error for fail-closed Arena Join CLI refusals."""


class UnsafePathError(JoinCliError):
    """Raised when a local path is a symlink, non-regular file, or oversized."""


class UnsafeUrlError(JoinCliError):
    """Raised when a URL or HTTP response violates read-only transport rules."""


class FirewallViolationError(JoinCliError):
    """Raised when an Arena payload violates the fail-closed public-Arena firewall."""


@dataclass(frozen=True)
class ValidatedEndpoint:
    """Parsed and security-validated read-only HTTP(S) endpoint."""

    scheme: Literal["http", "https"]
    host: str
    port: int
    target: str
    is_loopback: bool


@dataclass(frozen=True)
class PublicArenaManifest:
    """Allowlisted public problem IDs and explicitly excluded held-out IDs."""

    allowed_problem_ids: frozenset[str]
    held_out_problem_ids: frozenset[str] = frozenset()
    pack_lock_sha256: str | None = None


@dataclass(frozen=True)
class ArenaStatus:
    """Read-only Arena hill status summary."""

    hill_id: str
    pack_lock_sha256: str
    active_frontier_score: float | None
    verified_receipt_count: int
    source_kind: Literal["snapshot", "url"]
    direction: str | None = None
    pack_id: str | None = None
    snapshot_version: str | None = None
    snapshot_time: int | None = None
    snapshot_sha256: str | None = None
    pack_sha256: str | None = None
    signature_verified: bool | None = None
    min_evidence_level: str | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "active_frontier_score": self.active_frontier_score,
            "hill_id": self.hill_id,
            "pack_lock_sha256": self.pack_lock_sha256,
            "source_kind": self.source_kind,
            "verified_receipt_count": self.verified_receipt_count,
        }
        if self.direction is not None:
            out["direction"] = self.direction
        if self.min_evidence_level is not None:
            out["min_evidence_level"] = self.min_evidence_level
        if self.pack_id is not None:
            out["pack_id"] = self.pack_id
        if self.pack_sha256 is not None:
            out["pack_sha256"] = self.pack_sha256
        if self.signature_verified is not None:
            out["signature_verified"] = self.signature_verified
        if self.snapshot_sha256 is not None:
            out["snapshot_sha256"] = self.snapshot_sha256
        if self.snapshot_time is not None:
            out["snapshot_time"] = self.snapshot_time
        if self.snapshot_version is not None:
            out["snapshot_version"] = self.snapshot_version
        return out


@dataclass(frozen=True)
class ArenaReceiptSummary:
    """Cryptographically verified public Arena receipt row."""

    receipt_id: str
    problem_id: str
    verdict: str
    metric_value: float | None
    security_acceptance: bool
    attempt_id: str | None = None
    patch_sha256: str | None = None
    signer_pubkey_hex: str | None = None
    verified_at: str | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "metric_value": self.metric_value,
            "problem_id": self.problem_id,
            "receipt_id": self.receipt_id,
            "security_acceptance": self.security_acceptance,
            "verdict": self.verdict,
        }
        if self.attempt_id is not None:
            out["attempt_id"] = self.attempt_id
        if self.patch_sha256 is not None:
            out["patch_sha256"] = self.patch_sha256
        if self.signer_pubkey_hex is not None:
            out["signer_pubkey_hex"] = self.signer_pubkey_hex
        if self.verified_at is not None:
            out["verified_at"] = self.verified_at
        return out


@dataclass(frozen=True)
class ReceiptVerificationResult:
    """Offline cryptographic and policy verification result for one VerificationReceipt."""

    verified: bool
    receipt_id: str | None
    problem_id: str | None
    verdict: str | None
    metric_value: float | None
    patch_sha256: str | None
    signer_pubkey_hex: str | None
    security_acceptance: bool | None
    checks: dict[str, bool]
    errors: tuple[str, ...]
    signed_fields: tuple[str, ...] = WITNESS_SIGNED_RECEIPT_FIELDS
    unsigned_fields: tuple[str, ...] = WITNESS_UNSIGNED_RECEIPT_FIELDS

    def to_dict(self) -> dict[str, object]:
        return {
            "checks": dict(self.checks),
            "errors": list(self.errors),
            "metric_value": self.metric_value,
            "patch_sha256": self.patch_sha256,
            "problem_id": self.problem_id,
            "receipt_id": self.receipt_id,
            "security_acceptance": self.security_acceptance,
            "signed_fields": list(self.signed_fields),
            "signer_pubkey_hex": self.signer_pubkey_hex,
            "unsigned_fields": list(self.unsigned_fields),
            "verdict": self.verdict,
            "verified": self.verified,
        }


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _reject_non_finite(token: str) -> NoReturn:
    raise ValueError(f"non-finite JSON constant: {token}")


def _parse_finite_float(token: str) -> float:
    try:
        value = float(token)
    except OverflowError as exc:
        raise ValueError(f"JSON float overflows finite range: {token}") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON float: {token}")
    if value == 0.0 and re.search(r"[1-9]", token.lower().partition("e")[0]):
        raise ValueError(f"JSON float underflows to zero: {token}")
    return value


def _loads_strict(text: str) -> object:
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_non_finite,
            parse_float=_parse_finite_float,
        )
    except (ValueError, OverflowError, RecursionError) as exc:
        raise JoinCliError(f"malformed JSON payload: {exc}") from exc


def _constant_time_str_eq(left: str, right: str) -> bool:
    try:
        left_bytes = left.encode("utf-8")
        right_bytes = right.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return hmac.compare_digest(left_bytes, right_bytes)


def _normalize_hex64(value: str, label: str) -> str:
    cleaned = value.strip().lower()
    if _has_forbidden_control_char(cleaned):
        raise JoinCliError(f"{label} contains forbidden control characters")
    if not _HEX64_RE.fullmatch(cleaned):
        raise JoinCliError(f"{label} must be 64 hexadecimal characters")
    return cleaned


def _is_forbidden_control_char(ch: str) -> bool:
    code = ord(ch)
    if code < 32 or 0x7F <= code <= 0x9F or 0xD800 <= code <= 0xDFFF:
        return True
    return unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")


def _has_forbidden_control_char(text: str) -> bool:
    return any(_is_forbidden_control_char(ch) for ch in text)


def _sanitize_terminal_text(text: str) -> str:
    """Escape ASCII/Unicode control, formatting, separator, and surrogate characters."""
    if not _has_forbidden_control_char(text):
        return text
    out: list[str] = []
    for ch in text:
        if _is_forbidden_control_char(ch):
            code = ord(ch)
            if code <= 0xFF:
                out.append(f"\\x{code:02x}")
            elif code <= 0xFFFF:
                out.append(f"\\u{code:04x}")
            else:
                out.append(f"\\U{code:08x}")
        else:
            out.append(ch)
    return "".join(out)


def _require_nonempty_printable(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise JoinCliError(f"{label} must be a string")
    if _has_forbidden_control_char(value):
        raise JoinCliError(f"{label} contains forbidden control characters")
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 256:
        raise JoinCliError(f"{label} must be a non-empty string (<= 256 chars)")
    return cleaned


def _require_finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise JoinCliError(f"{label} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise JoinCliError(f"{label} overflows finite float range") from None
    if not math.isfinite(result):
        raise JoinCliError(f"{label} must be a finite number")
    return 0.0 if result == 0.0 else result


def _require_nonneg_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise JoinCliError(f"{label} must be a non-negative integer")
    return value


def _is_public_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return address.is_global and not address.is_multicast and not address.is_reserved


def _unwrap_ip(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


class _DeadlineRawIO(io.RawIOBase):
    """Raw socket reader that enforces an absolute monotonic deadline on every recv."""

    def __init__(self, owner: _DeadlineSocket) -> None:
        self._owner = owner
        self._released = False

    def readable(self) -> bool:
        return True

    def readinto(self, b: object) -> int:
        return self._owner.recv_into(cast("bytearray", b))

    def close(self) -> None:
        if not self._released:
            self._released = True
            self._owner.release_io_ref()
        super().close()


class _DeadlineSocket:
    """Minimal socket adapter enforcing an end-to-end deadline across HTTP I/O."""

    def __init__(self, sock: socket.socket, deadline: float) -> None:
        self._sock = sock
        self._deadline = deadline
        self._io_refs = 0
        self._closed = False

    def _remaining(self, phase: str) -> float:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"request deadline exceeded during {phase}")
        self._sock.settimeout(remaining)
        return remaining

    def sendall(self, data: bytes | bytearray | memoryview, flags: int = 0) -> None:
        view = memoryview(data)
        total_sent = 0
        total_len = len(view)
        while total_sent < total_len:
            self._remaining("HTTP request write")
            sent = self._sock.send(view[total_sent:], flags)
            if sent == 0:
                raise OSError("socket connection broken during request write")
            total_sent += sent

    def send(self, data: bytes | bytearray | memoryview, flags: int = 0) -> int:
        self._remaining("HTTP request write")
        return self._sock.send(data, flags)

    def recv(self, bufsize: int, flags: int = 0) -> bytes:
        self._remaining("HTTP response read")
        return self._sock.recv(bufsize, flags)

    def recv_into(self, buffer: bytearray | memoryview, nbytes: int = 0, flags: int = 0) -> int:
        self._remaining("HTTP response read")
        return self._sock.recv_into(buffer, nbytes, flags)

    def settimeout(self, timeout: float | None) -> None:
        if self._closed and self._io_refs <= 0:
            return
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            self._sock.settimeout(0.0)
            return
        if timeout is None or timeout > remaining:
            self._sock.settimeout(remaining)
        else:
            self._sock.settimeout(timeout)

    def makefile(self, mode: str = "r", buffering: int = -1) -> io.BufferedReader:
        if mode != "rb":
            raise ValueError(f"unsupported makefile mode: {mode!r}")
        self._io_refs += 1
        raw = _DeadlineRawIO(self)
        buf_size = io.DEFAULT_BUFFER_SIZE if buffering < 0 else max(buffering, 1)
        return io.BufferedReader(raw, buffer_size=buf_size)

    def release_io_ref(self) -> None:
        self._io_refs -= 1
        if self._io_refs <= 0 and self._closed:
            self._sock.close()

    def close(self) -> None:
        self._closed = True
        if self._io_refs <= 0:
            self._sock.close()


def read_local_bytes(path: Path, *, max_bytes: int = MAX_PAYLOAD_BYTES) -> bytes:
    """Read a local regular file safely without following symlinks."""
    if max_bytes < 1 or max_bytes > MAX_PAYLOAD_BYTES:
        raise JoinCliError(f"max_bytes must be between 1 and {MAX_PAYLOAD_BYTES}")
    try:
        refuse_symlinks_in_path(path)
    except ValueError as exc:
        raise UnsafePathError(str(exc)) from None

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise UnsafePathError(f"refusing symlink path: {path}") from None
        raise UnsafePathError(f"cannot open file {path}: {exc.strerror or 'os error'}") from None

    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise UnsafePathError(f"path is not a regular file: {path}")
        if info.st_size > max_bytes:
            raise UnsafePathError(f"file exceeds maximum allowed size ({max_bytes} bytes): {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            remaining = max_bytes + 1 - total
            chunk = os.read(fd, min(_READ_CHUNK_BYTES, remaining))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise UnsafePathError(
                    f"file exceeds maximum allowed size ({max_bytes} bytes): {path}"
                )
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def read_local_text(path: Path, *, max_bytes: int = MAX_PAYLOAD_BYTES) -> str:
    """Read a UTF-8 local regular file without following symlinks."""
    raw = read_local_bytes(path, max_bytes=max_bytes)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise JoinCliError(f"file is not valid UTF-8: {path}") from exc


def validate_readonly_url(url: str) -> ValidatedEndpoint:
    """Validate that ``url`` is strictly HTTPS or loopback HTTP with no credentials."""
    if not url or any(ord(ch) <= 32 or ord(ch) >= 127 for ch in url):
        raise UnsafeUrlError("URL must be printable ASCII without whitespace or control characters")
    if "\\" in url or "#" in url:
        raise UnsafeUrlError("URL must not contain backslashes or fragments")

    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise UnsafeUrlError("malformed URL or port") from None

    if parsed.scheme not in ("https", "http"):
        raise UnsafeUrlError("URL scheme must be https or loopback http")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise UnsafeUrlError("URL must not contain embedded credentials")
    if not parsed.netloc or parsed.netloc.endswith(":") or not _NETLOC_RE.fullmatch(parsed.netloc):
        raise UnsafeUrlError("URL authority contains invalid characters")
    if port == 0:
        raise UnsafeUrlError("URL port 0 is not allowed")

    host = (parsed.hostname or "").lower()
    if not host:
        raise UnsafeUrlError("URL must specify a hostname")

    is_loopback = False
    try:
        ip = _unwrap_ip(ipaddress.ip_address(host))
    except ValueError:
        try:
            numeric = socket.inet_aton(host)
        except OSError:
            if (
                not _HOSTNAME_RE.fullmatch(host)
                or len(host) > 253
                or any(len(label) > 63 for label in host.split("."))
            ):
                raise UnsafeUrlError("URL hostname is invalid") from None
        else:
            if str(ipaddress.IPv4Address(numeric)) != host:
                raise UnsafeUrlError("non-canonical numeric IPv4 host is not allowed") from None
        if parsed.scheme == "http":
            if host != "localhost":
                raise UnsafeUrlError("plain HTTP is only allowed for loopback hosts") from None
            is_loopback = True
        else:
            is_loopback = host == "localhost"
    else:
        if parsed.scheme == "http":
            if host not in ("127.0.0.1", "::1") or not ip.is_loopback:
                raise UnsafeUrlError("plain HTTP is only allowed for loopback hosts")
            is_loopback = True
        elif ip.is_loopback:
            is_loopback = True
        elif not _is_public_ip(ip):
            raise UnsafeUrlError("non-public HTTPS IP endpoint is not allowed")

    scheme: Literal["http", "https"] = parsed.scheme
    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    path = parsed.path or "/"
    target = f"{path}?{parsed.query}" if parsed.query else path
    return ValidatedEndpoint(
        scheme=scheme,
        host=host,
        port=effective_port,
        target=target,
        is_loopback=is_loopback,
    )


def _parse_content_length(response: http.client.HTTPResponse, *, max_bytes: int) -> int | None:
    raw_values = response.headers.get_all("Content-Length")
    if not raw_values:
        return None
    if response.headers.get_all("Transfer-Encoding"):
        raise UnsafeUrlError("conflicting Transfer-Encoding and Content-Length headers")
    if len(raw_values) != 1:
        raise UnsafeUrlError("ambiguous multiple Content-Length headers")
    cleaned = raw_values[0].strip()
    if not _ASCII_DIGITS_RE.fullmatch(cleaned):
        raise UnsafeUrlError("invalid Content-Length header")
    if len(cleaned) > _MAX_CONTENT_LENGTH_DIGITS:
        raise UnsafeUrlError(
            f"Content-Length header exceeds maximum allowed size ({max_bytes} bytes)"
        )
    try:
        declared = int(cleaned)
    except ValueError:
        raise UnsafeUrlError("invalid Content-Length header") from None
    if declared > max_bytes:
        raise UnsafeUrlError(f"response exceeds maximum allowed size ({max_bytes} bytes)")
    return declared


def fetch_readonly_bytes(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = MAX_PAYLOAD_BYTES,
) -> bytes:
    """Perform a strictly read-only GET with an end-to-end deadline and bounded reads."""
    if not math.isfinite(timeout) or timeout <= 0.0 or timeout > MAX_TIMEOUT_SECONDS:
        raise UnsafeUrlError(f"timeout must be in (0, {MAX_TIMEOUT_SECONDS}] seconds")
    if max_bytes < 1 or max_bytes > MAX_PAYLOAD_BYTES:
        raise UnsafeUrlError(f"max_bytes must be between 1 and {MAX_PAYLOAD_BYTES}")

    endpoint = validate_readonly_url(url)
    deadline = time.monotonic() + timeout
    try:
        infos = socket.getaddrinfo(endpoint.host, endpoint.port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise UnsafeUrlError(f"DNS lookup failed for {endpoint.host}: {exc}") from None
    if not infos:
        raise UnsafeUrlError(f"no addresses resolved for {endpoint.host}")

    for _, _, _, _, sockaddr in infos:
        resolved_ip = _unwrap_ip(ipaddress.ip_address(str(sockaddr[0])))
        if endpoint.is_loopback:
            if not resolved_ip.is_loopback:
                raise UnsafeUrlError("loopback host resolved to a non-loopback address")
        elif not _is_public_ip(resolved_ip):
            raise UnsafeUrlError("HTTPS host resolved to a non-public IP address")

    last_error: str = "connection failed"
    for family, socktype, proto, _, sockaddr in infos:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise UnsafeUrlError("request timed out before connecting")
        try:
            sock = socket.socket(family, socktype, proto)
        except OSError as exc:
            last_error = str(exc)
            continue
        try:
            sock.settimeout(remaining)
            try:
                sock.connect(sockaddr)
            except OSError as exc:
                last_error = str(exc)
                sock.close()
                continue

            active_sock: socket.socket = sock
            conn: http.client.HTTPConnection
            if endpoint.scheme == "https":
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    sock.close()
                    raise UnsafeUrlError("request timed out before TLS handshake")
                sock.settimeout(remaining)
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                context.load_default_certs()
                context.check_hostname = True
                context.verify_mode = ssl.CERT_REQUIRED
                context.minimum_version = ssl.TLSVersion.TLSv1_2
                cast(_KeylogControl, context).keylog_filename = None
                try:
                    active_sock = context.wrap_socket(sock, server_hostname=endpoint.host)
                except OSError as exc:
                    sock.close()
                    raise UnsafeUrlError(f"TLS handshake failed: {exc}") from None
                conn = http.client.HTTPSConnection(
                    endpoint.host, endpoint.port, timeout=remaining, context=context
                )
            else:
                conn = http.client.HTTPConnection(endpoint.host, endpoint.port, timeout=remaining)

            deadline_sock = _DeadlineSocket(active_sock, deadline)
            conn.sock = cast(socket.socket, deadline_sock)

            response: http.client.HTTPResponse | None = None
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise UnsafeUrlError("request timed out before sending request")
                headers = {
                    "Accept": "application/json",
                    "Connection": "close",
                    "User-Agent": "swarmlab-join-cli/1",
                }
                conn.request("GET", endpoint.target, headers=headers)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise UnsafeUrlError("request timed out waiting for response headers")
                try:
                    response = conn.getresponse()
                except ValueError as exc:
                    if "digits" in str(exc).lower():
                        raise UnsafeUrlError(
                            f"Content-Length header exceeds maximum allowed size ({max_bytes} bytes)"
                        ) from None
                    raise UnsafeUrlError("invalid HTTP response header") from None
                if 300 <= response.status < 400:
                    raise UnsafeUrlError(f"refusing HTTP redirect ({response.status})")
                if response.status != 200:
                    raise UnsafeUrlError(f"unexpected HTTP status: {response.status}")
                declared = _parse_content_length(response, max_bytes=max_bytes)

                chunks: list[bytes] = []
                total = 0
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise UnsafeUrlError("request timed out while reading response")
                    if response.isclosed():
                        break
                    deadline_sock.settimeout(remaining)
                    chunk = response.read1(min(_READ_CHUNK_BYTES, max_bytes + 1 - total))
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise UnsafeUrlError(
                            f"response exceeds maximum allowed size ({max_bytes} bytes)"
                        )
                    chunks.append(chunk)
                if declared is not None and total != declared:
                    raise UnsafeUrlError(
                        f"truncated HTTP response body (expected {declared} bytes, got {total})"
                    )
                return b"".join(chunks)
            except (http.client.HTTPException, TimeoutError, OSError) as exc:
                raise UnsafeUrlError(f"HTTP read failed: {exc}") from None
            finally:
                if response is not None:
                    response.close()
                conn.close()
                deadline_sock.close()
        except UnsafeUrlError:
            raise
    raise UnsafeUrlError(f"could not connect to endpoint: {last_error}")


def _split_tokens(text: str) -> tuple[str, ...]:
    """Normalize NFKC and split camelCase, PascalCase, snake_case, and kebab-case tokens."""
    normalized = unicodedata.normalize("NFKC", text).strip()
    if not normalized:
        return ()
    split = _CAMEL_BOUNDARY_2_RE.sub(r"\1_\2", normalized)
    split = _CAMEL_BOUNDARY_1_RE.sub(r"\1_\2", split)
    return tuple(part for part in _NON_ALNUM_RE.split(split.lower()) if part)


def _normalize_token(text: str) -> str:
    return "_".join(_split_tokens(text))


def _is_forbidden_label(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text)
    if _BOARD_RESTRICTED_RE.search(normalized) is not None:
        return True
    tokens = _split_tokens(text)
    if not tokens:
        return False
    for tok in tokens:
        if tok in _FORBIDDEN_SINGLE_TOKENS or _GYM_TOKEN_RE.fullmatch(tok):
            return True
    joined = "_".join(tokens)
    return any(marker in joined for marker in _FORBIDDEN_JOINED_MARKERS)


def _assert_board_entry_firewall(
    value: object,
    *,
    context: str,
    path: tuple[str, ...] = (),
) -> None:
    """Apply arena_board_verifier's exact NFKC + _RESTRICTED screen over a board entry."""
    if len(path) > _MAX_FIREWALL_DEPTH:
        raise FirewallViolationError(f"{context}: nesting depth exceeds firewall limit")
    if isinstance(value, str):
        if len(value) > _BOARD_MAX_STRING_LEN:
            raise FirewallViolationError(f"{context}: string exceeds board firewall limit")
        if _BOARD_RESTRICTED_RE.search(unicodedata.normalize("NFKC", value)) is not None:
            raise FirewallViolationError(f"{context}: refusing restricted marker in {value!r}")
        return
    if isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        empty_pool = path == ("receipt", "metrics") and all(
            k in mapping and type(mapping[k]) in (int, float) and mapping[k] == 0
            for k in _ALLOWED_RECEIPT_METRICS_KEYS
        )
        for raw_key, child in mapping.items():
            if not isinstance(raw_key, str):
                raise FirewallViolationError(f"{context}: non-string JSON key refused")
            next_path = (*path, raw_key)
            if not (empty_pool and raw_key in _ALLOWED_RECEIPT_METRICS_KEYS):
                _assert_board_entry_firewall(
                    raw_key, context=f"{context}.{raw_key}", path=next_path
                )
            _assert_board_entry_firewall(child, context=f"{context}.{raw_key}", path=next_path)
        return
    if isinstance(value, list | tuple):
        seq = cast("list[object] | tuple[object, ...]", value)
        for idx, child in enumerate(seq):
            _assert_board_entry_firewall(child, context=f"{context}[{idx}]", path=(*path, "[]"))


def _is_known_repo_held_out(problem_id: str, *, pack_id: str | None = None) -> bool:
    cleaned = unicodedata.normalize("NFKC", problem_id).strip().lower()
    if cleaned in KNOWN_REPO_HELD_OUT_PROBLEM_IDS:
        return True
    if _normalize_problem_id_key(cleaned) in _NORMALIZED_REPO_HELD_OUT_IDS:
        return True
    if ":" in cleaned and "/" not in cleaned:
        parts = cleaned.split(":")
        if len(parts) == 2:
            prefix_key = _normalize_problem_id_key(parts[0])
            task_key = _normalize_problem_id_key(parts[1])
            if prefix_key in _NORMALIZED_REPO_HELD_OUT_BY_PACK:
                if pack_id is not None:
                    declared_pack_key = _normalize_problem_id_key(pack_id)
                    if declared_pack_key != prefix_key:
                        if (
                            declared_pack_key in _NORMALIZED_REPO_HELD_OUT_BY_PACK
                            and task_key in _NORMALIZED_REPO_HELD_OUT_BY_PACK[declared_pack_key]
                        ):
                            return True
                        if task_key in _NORMALIZED_REPO_HELD_OUT_IDS:
                            return True
                return task_key in _NORMALIZED_REPO_HELD_OUT_BY_PACK[prefix_key]
    for sep in (":", "/"):
        if sep in cleaned:
            tail = cleaned.rsplit(sep, 1)[-1]
            if (
                tail in KNOWN_REPO_HELD_OUT_PROBLEM_IDS
                or _normalize_problem_id_key(tail) in _NORMALIZED_REPO_HELD_OUT_IDS
            ):
                return True
    return False


def _assert_safe_receipt_metrics(
    value: object,
    *,
    context: str,
    require_zero_heldout_counters: bool = False,
) -> None:
    """Validate receipt.metrics with a narrow exemption for FlashProve Witness counters.

    Only the exact keys ``heldout_used`` and ``heldout_pool_size`` directly under
    ``receipt.metrics`` with finite numeric (non-bool) values are exempted. When
    ``require_zero_heldout_counters`` is True (signed Arena board snapshots), both
    keys must be present and numerically equal to zero. All other ``held_out`` /
    ``heldout`` keys and all nested occurrences fail closed.
    """
    if not isinstance(value, Mapping):
        raise FirewallViolationError(f"{context}: must be a JSON object")
    mapping = cast("Mapping[object, object]", value)
    empty_heldout_pair = require_zero_heldout_counters and all(
        k in mapping
        and not isinstance(mapping[k], bool)
        and isinstance(mapping[k], int | float)
        and mapping[k] == 0
        for k in _ALLOWED_RECEIPT_METRICS_KEYS
    )
    for raw_key, item in mapping.items():
        if not isinstance(raw_key, str):
            raise FirewallViolationError(f"{context}: non-string JSON key refused")
        if raw_key in _ALLOWED_RECEIPT_METRICS_KEYS:
            if require_zero_heldout_counters:
                if empty_heldout_pair:
                    continue
                raise FirewallViolationError(
                    f"{context}: refusing non-zero or incomplete held-out counter {raw_key!r}"
                )
            try:
                _require_finite_number(item, f"{context}.{raw_key}")
            except JoinCliError as exc:
                raise FirewallViolationError(
                    f"{context}: exempted FlashProve metric {raw_key!r} must be a finite number"
                ) from exc
            continue
        if _is_forbidden_label(raw_key):
            raise FirewallViolationError(f"{context}: refusing restricted key {raw_key!r}")
        if raw_key in ("public", "is_public") and item is not True:
            raise FirewallViolationError(
                f"{context}: refusing non-public nested marker {raw_key!r}={item!r}"
            )
        if raw_key == "visibility" and (
            not isinstance(item, str) or _normalize_token(item) not in _ALLOWED_PUBLIC_VISIBILITIES
        ):
            raise FirewallViolationError(
                f"{context}: refusing non-public nested visibility {raw_key!r}={item!r}"
            )
        if raw_key == "split" and (
            not isinstance(item, str) or _normalize_token(item) not in _ALLOWED_PUBLIC_SPLITS
        ):
            raise FirewallViolationError(
                f"{context}: refusing non-public nested split {raw_key!r}={item!r}"
            )
        _assert_safe_nested_value(item, context=f"{context}.{raw_key}", depth=2)


def _assert_safe_nested_value(value: object, *, context: str, depth: int) -> None:
    """Recursively walk all nested dicts, lists/tuples, and strings for forbidden tokens."""
    if depth > _MAX_FIREWALL_DEPTH:
        raise FirewallViolationError(f"{context}: nesting depth exceeds firewall limit")
    if isinstance(value, str):
        if _is_forbidden_label(value):
            raise FirewallViolationError(f"{context}: refusing restricted token in {value!r}")
        return
    if isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        for raw_key, item in mapping.items():
            if not isinstance(raw_key, str):
                raise FirewallViolationError(f"{context}: non-string JSON key refused")
            if _is_forbidden_label(raw_key):
                raise FirewallViolationError(f"{context}: refusing restricted key {raw_key!r}")
            if raw_key in ("public", "is_public") and item is not True:
                raise FirewallViolationError(
                    f"{context}: refusing non-public nested marker {raw_key!r}={item!r}"
                )
            if raw_key == "visibility" and (
                not isinstance(item, str)
                or _normalize_token(item) not in _ALLOWED_PUBLIC_VISIBILITIES
            ):
                raise FirewallViolationError(
                    f"{context}: refusing non-public nested visibility {raw_key!r}={item!r}"
                )
            if raw_key == "split" and (
                not isinstance(item, str) or _normalize_token(item) not in _ALLOWED_PUBLIC_SPLITS
            ):
                raise FirewallViolationError(
                    f"{context}: refusing non-public nested split {raw_key!r}={item!r}"
                )
            _assert_safe_nested_value(item, context=f"{context}.{raw_key}", depth=depth + 1)
        return
    if isinstance(value, list | tuple):
        seq = cast("list[object] | tuple[object, ...]", value)
        for index, item in enumerate(seq):
            _assert_safe_nested_value(item, context=f"{context}[{index}]", depth=depth + 1)
        return


def assert_public_arena_record(
    record: Mapping[str, object],
    *,
    context: str = "record",
    allowed_keys: frozenset[str] | None = None,
    require_public_marker: bool = True,
    allow_flashprove_metrics: bool = False,
    require_zero_heldout_counters: bool = False,
    _depth: int = 0,
) -> bool:
    """Fail-closed allowlist public-Arena firewall over a JSON object.

    Returns True when an explicit public marker (``public: true``,
    ``is_public: true``, ``visibility: "public"``, or ``split: "public"``)
    was observed on ``record``. When ``require_public_marker`` is True, absence
    of an explicit public marker raises :class:`FirewallViolationError`.
    """
    if _depth > _MAX_FIREWALL_DEPTH:
        raise FirewallViolationError(f"{context}: nesting depth exceeds firewall limit")

    saw_public_marker = False
    for raw_key, value in record.items():
        if allowed_keys is not None and raw_key not in allowed_keys:
            raise FirewallViolationError(
                f"{context}: refusing disallowed or unknown key {raw_key!r}"
            )
        if _is_forbidden_label(raw_key):
            raise FirewallViolationError(f"{context}: refusing restricted key {raw_key!r}")

        if raw_key in ("public", "is_public"):
            if value is not True:
                raise FirewallViolationError(
                    f"{context}: refusing non-public marker ({raw_key!r}={value!r})"
                )
            saw_public_marker = True
            continue
        if raw_key == "split":
            if not isinstance(value, str) or _normalize_token(value) not in _ALLOWED_PUBLIC_SPLITS:
                raise FirewallViolationError(
                    f"{context}: refusing non-public split {raw_key!r}={value!r}"
                )
            saw_public_marker = True
            continue
        if raw_key == "visibility":
            if (
                not isinstance(value, str)
                or _normalize_token(value) not in _ALLOWED_PUBLIC_VISIBILITIES
            ):
                raise FirewallViolationError(
                    f"{context}: refusing non-public visibility {raw_key!r}={value!r}"
                )
            saw_public_marker = True
            continue
        if raw_key == "tags":
            if not isinstance(value, list | tuple):
                raise FirewallViolationError(f"{context}: {raw_key!r} must be a list of strings")
            seq = cast("list[object] | tuple[object, ...]", value)
            for idx, item in enumerate(seq):
                if not isinstance(item, str):
                    _assert_safe_nested_value(
                        item, context=f"{context}.{raw_key}[{idx}]", depth=_depth + 1
                    )
                    raise FirewallViolationError(f"{context}: {raw_key!r}[{idx}] must be a string")
                if _is_forbidden_label(item):
                    raise FirewallViolationError(
                        f"{context}: refusing restricted tag {item!r} in {raw_key!r}"
                    )
            continue
        if raw_key == "metrics" and allow_flashprove_metrics:
            _assert_safe_receipt_metrics(
                value,
                context=f"{context}.metrics",
                require_zero_heldout_counters=require_zero_heldout_counters,
            )
            continue

        _assert_safe_nested_value(value, context=f"{context}.{raw_key}", depth=_depth + 1)

    if require_public_marker and not saw_public_marker:
        raise FirewallViolationError(
            f"{context}: missing required explicit public Arena marker "
            "(expected public=true, visibility='public', or split='public')"
        )
    return saw_public_marker


def _extract_manifest_string_ids(raw: object, label: str) -> set[str]:
    if not isinstance(raw, list):
        raise FirewallViolationError(f"public manifest field {label!r} must be a list of strings")
    out: set[str] = set()
    items = cast("list[object]", raw)
    for idx, item in enumerate(items):
        pid = _require_nonempty_printable(item, f"manifest.{label}[{idx}]")
        out.add(pid)
    return out


def _classify_manifest_markers(
    mapping: Mapping[str, object], *, context: str
) -> Literal["public", "held_out", "non_public", "neutral"]:
    """Classify public, held-out, or non-public markers on a manifest object fail-closed."""
    saw_public = False
    saw_held_out = False
    saw_non_public = False

    for key in ("public", "is_public"):
        if key in mapping and mapping[key] is not None:
            val = mapping[key]
            if not isinstance(val, bool):
                raise FirewallViolationError(f"{context}: {key!r} must be a boolean")
            if val is True:
                saw_public = True
            else:
                saw_held_out = True

    for key in ("never_train", "held_out"):
        if key in mapping and mapping[key] is not None:
            val = mapping[key]
            if not isinstance(val, bool):
                raise FirewallViolationError(f"{context}: {key!r} must be a boolean")
            if val is True:
                saw_held_out = True

    if "visibility" in mapping and mapping["visibility"] is not None:
        vis_val = mapping["visibility"]
        if not isinstance(vis_val, str) or not vis_val.strip():
            raise FirewallViolationError(f"{context}: 'visibility' must be a non-empty string")
        if _normalize_token(vis_val) in _ALLOWED_PUBLIC_VISIBILITIES:
            saw_public = True
        else:
            saw_held_out = True

    if "split" in mapping and mapping["split"] is not None:
        split_val = mapping["split"]
        if not isinstance(split_val, str) or not split_val.strip():
            raise FirewallViolationError(f"{context}: 'split' must be a non-empty string")
        if _normalize_token(split_val) in _ALLOWED_PUBLIC_SPLITS:
            saw_public = True
        elif _is_forbidden_label(split_val):
            saw_held_out = True
        else:
            saw_non_public = True

    if saw_public and (saw_held_out or saw_non_public):
        raise FirewallViolationError(
            f"{context}: contradictory public and non-public classification markers"
        )
    if saw_held_out:
        return "held_out"
    if saw_non_public:
        return "non_public"
    if saw_public:
        return "public"
    return "neutral"


def load_public_manifest(path: Path, *, max_bytes: int = MAX_PAYLOAD_BYTES) -> PublicArenaManifest:
    """Load and validate an optional local ``--public-manifest`` JSON file fail-closed."""
    text = read_local_text(path, max_bytes=max_bytes)
    parsed = _loads_strict(text)
    if not isinstance(parsed, Mapping):
        raise FirewallViolationError("public manifest must be a JSON object")
    obj = cast("Mapping[str, object]", parsed)

    root_cls = _classify_manifest_markers(obj, context="public manifest")
    if root_cls in ("held_out", "non_public"):
        raise FirewallViolationError(
            "public manifest root declares non-public or held-out classification"
        )

    allowed: set[str] = set()
    held_out: set[str] = set()
    non_public: set[str] = set()

    # Explicit public problem ID lists.
    for key in ("public_problem_ids", "public_hill_ids"):
        if key in obj:
            allowed.update(_extract_manifest_string_ids(obj[key], key))

    # Plain problem_ids / hill_ids require an explicit public marker on the manifest.
    for key in ("problem_ids", "hill_ids"):
        if key in obj:
            if root_cls != "public":
                raise FirewallViolationError(
                    f"public manifest using {key!r} must include an explicit public marker"
                )
            allowed.update(_extract_manifest_string_ids(obj[key], key))

    # Explicit held-out lists.
    for key in ("held_out_problem_ids", "held_out_task_ids"):
        if key in obj:
            held_out.update(_extract_manifest_string_ids(obj[key], key))

    # Structured pack manifests (e.g. problems/cpu-perf-regression-v1/manifest.json).
    for list_key in ("tasks", "problems"):
        if list_key not in obj:
            continue
        raw_entries = obj[list_key]
        if not isinstance(raw_entries, list):
            raise FirewallViolationError(f"public manifest {list_key!r} must be a list")
        for idx, entry in enumerate(cast("list[object]", raw_entries)):
            if not isinstance(entry, Mapping):
                raise FirewallViolationError(f"public manifest {list_key}[{idx}] must be an object")
            entry_map = cast("Mapping[str, object]", entry)
            raw_id = entry_map.get("problem_id")
            if raw_id is None:
                raw_id = entry_map.get("task_id")
            pid = _require_nonempty_printable(raw_id, f"manifest.{list_key}[{idx}].problem_id")
            entry_cls = _classify_manifest_markers(
                entry_map, context=f"public manifest {list_key}[{idx}]"
            )
            if entry_cls == "held_out":
                held_out.add(pid)
            elif entry_cls == "non_public":
                non_public.add(pid)
            elif entry_cls == "public":
                allowed.add(pid)

    # Track-based Arena pack manifests (e.g. repo Yukon track manifests with explicit
    # pack-level public classification OR per-track/per-problem public markers).
    if "tracks" in obj:
        raw_tracks = obj["tracks"]
        if not isinstance(raw_tracks, list):
            raise FirewallViolationError("public manifest 'tracks' must be a list")
        for idx, track in enumerate(cast("list[object]", raw_tracks)):
            if not isinstance(track, Mapping):
                raise FirewallViolationError(f"public manifest tracks[{idx}] must be an object")
            track_map = cast("Mapping[str, object]", track)
            prob = track_map.get("problem")
            if not isinstance(prob, Mapping):
                raise FirewallViolationError(
                    f"public manifest tracks[{idx}].problem must be an object"
                )
            prob_map = cast("Mapping[str, object]", prob)
            pid = _require_nonempty_printable(
                prob_map.get("problem_id"), f"manifest.tracks[{idx}].problem.problem_id"
            )
            track_cls = _classify_manifest_markers(
                track_map, context=f"public manifest tracks[{idx}]"
            )
            prob_cls = _classify_manifest_markers(
                prob_map, context=f"public manifest tracks[{idx}].problem"
            )
            if (track_cls == "public" and prob_cls in ("held_out", "non_public")) or (
                prob_cls == "public" and track_cls in ("held_out", "non_public")
            ):
                raise FirewallViolationError(
                    f"public manifest tracks[{idx}]: contradictory classification "
                    "between track and problem"
                )
            if "held_out" in (track_cls, prob_cls):
                held_out.add(pid)
            elif "non_public" in (track_cls, prob_cls):
                non_public.add(pid)
            elif "public" in (track_cls, prob_cls) or root_cls == "public":
                allowed.add(pid)

    if not allowed and not held_out:
        raise FirewallViolationError(
            "public manifest must declare at least one public or held-out problem ID"
        )

    normalized_held_out = {_normalize_problem_id_key(pid) for pid in held_out}
    overlap = {
        pid
        for pid in allowed
        if pid in held_out or _normalize_problem_id_key(pid) in normalized_held_out
    }
    if overlap:
        raise FirewallViolationError(
            f"public manifest lists problem ID(s) as both public and held-out: {sorted(overlap)!r}"
        )

    normalized_non_public = {_normalize_problem_id_key(pid) for pid in non_public}
    non_public_overlap = {
        pid
        for pid in allowed
        if pid in non_public or _normalize_problem_id_key(pid) in normalized_non_public
    }
    if non_public_overlap:
        raise FirewallViolationError(
            "public manifest lists problem ID(s) as both public and non-public: "
            f"{sorted(non_public_overlap)!r}"
        )

    for pid in sorted(allowed):
        if _is_forbidden_label(pid) or _is_known_repo_held_out(pid):
            raise FirewallViolationError(
                f"public manifest attempts to allowlist restricted/held-out problem_id {pid!r}"
            )

    pack_lock_sha256: str | None = None
    if obj.get("pack_lock_sha256") is not None:
        raw_lock = obj["pack_lock_sha256"]
        if not isinstance(raw_lock, str) or not _HEX64_RE.fullmatch(raw_lock):
            raise FirewallViolationError(
                "public manifest pack_lock_sha256 must be 64 lowercase hex characters"
            )
        pack_lock_sha256 = raw_lock

    return PublicArenaManifest(
        allowed_problem_ids=frozenset(allowed),
        held_out_problem_ids=frozenset(held_out),
        pack_lock_sha256=pack_lock_sha256,
    )


def _assert_allowed_problem_id(
    problem_id: str,
    *,
    manifest: PublicArenaManifest | None,
    context: str,
    pack_id: str | None = None,
) -> None:
    if _is_forbidden_label(problem_id):
        raise FirewallViolationError(f"{context}: refusing restricted problem_id {problem_id!r}")
    if _is_known_repo_held_out(problem_id, pack_id=pack_id):
        raise FirewallViolationError(
            f"{context}: refusing known repo held-out problem_id {problem_id!r}"
        )
    if manifest is not None:
        normalized_manifest_held_out = {
            _normalize_problem_id_key(pid) for pid in manifest.held_out_problem_ids
        }
        if (
            problem_id in manifest.held_out_problem_ids
            or _normalize_problem_id_key(problem_id) in normalized_manifest_held_out
        ):
            raise FirewallViolationError(
                f"{context}: refusing manifest held-out problem_id {problem_id!r}"
            )
        if problem_id not in manifest.allowed_problem_ids:
            raise FirewallViolationError(
                f"{context}: problem_id {problem_id!r} is not allowlisted in public manifest"
            )


def _read_source_text(
    *,
    snapshot: Path | None,
    url: str | None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = MAX_PAYLOAD_BYTES,
) -> tuple[str, Literal["snapshot", "url"]]:
    if (snapshot is None) == (url is None):
        raise JoinCliError("specify exactly one of snapshot or url")
    if snapshot is not None:
        return read_local_text(snapshot, max_bytes=max_bytes), "snapshot"
    assert url is not None
    raw = fetch_readonly_bytes(url, timeout=timeout, max_bytes=max_bytes)
    try:
        return raw.decode("utf-8"), "url"
    except UnicodeDecodeError as exc:
        raise JoinCliError("remote payload is not valid UTF-8") from exc


def _resolve_aliased_field(
    mapping: Mapping[str, object],
    keys: tuple[str, ...],
    label: str,
    *,
    required: bool,
) -> object | None:
    present: list[tuple[str, object]] = [(k, mapping[k]) for k in keys if k in mapping]
    if not present:
        if required:
            raise JoinCliError(
                f"missing required field {label} (expected one of {', '.join(keys)})"
            )
        return None
    first_val = present[0][1]
    for other_key, other_val in present[1:]:
        if other_val != first_val:
            raise JoinCliError(
                f"conflicting values for {label} across {present[0][0]!r} and {other_key!r}"
            )
    return first_val


@dataclass(frozen=True)
class _VerifiedBoardEntry:
    pack_id: str
    problem_id: str
    pack_sha256: str
    lock_sha256: str
    direction: Literal["minimize", "maximize"]
    metric_value: float
    receipt_id: str


def _parse_evidence_level(value: object) -> EvidenceLevel:
    """Parse an EvidenceLevel name or integer code fail-closed."""
    if type(value) is EvidenceLevel:
        return value
    if isinstance(value, bool):
        raise JoinCliError(
            "invalid --min-evidence-level: expected one of "
            "untested, exploratory, limited, replicated, verified_oracle"
        )
    if isinstance(value, int):
        try:
            return EvidenceLevel(value)
        except ValueError:
            raise JoinCliError(
                f"invalid --min-evidence-level {value!r}: expected 0..4 or one of "
                "untested, exploratory, limited, replicated, verified_oracle"
            ) from None
    if isinstance(value, str):
        if _has_forbidden_control_char(value):
            raise JoinCliError("--min-evidence-level contains forbidden control characters")
        cleaned = value.strip().lower()
        if cleaned in _EVIDENCE_LEVEL_BY_NAME:
            return _EVIDENCE_LEVEL_BY_NAME[cleaned]
        if _ASCII_DIGITS_RE.fullmatch(cleaned) and len(cleaned) <= 2:
            try:
                return EvidenceLevel(int(cleaned))
            except ValueError:
                pass
        raise JoinCliError(
            f"invalid --min-evidence-level {value!r}: expected one of "
            "untested, exploratory, limited, replicated, verified_oracle"
        )
    raise JoinCliError(
        "invalid --min-evidence-level: expected one of "
        "untested, exploratory, limited, replicated, verified_oracle"
    )


def _load_signed_board_status(
    obj: Mapping[str, object],
    *,
    source_kind: Literal["snapshot", "url"],
    manifest: PublicArenaManifest | None,
    board_pubkey_hex: str | None,
    witness_pubkey_hex: str | None,
    pinned_problem: str | None,
    min_evidence_level: EvidenceLevel = EvidenceLevel.VERIFIED_ORACLE,
) -> ArenaStatus:
    """Validate and cryptographically verify an arena-snapshot-v1 board snapshot fail-closed."""
    for raw_key in obj:
        if raw_key not in _BOARD_SNAPSHOT_ALLOWED_KEYS:
            raise FirewallViolationError(f"status: refusing disallowed or unknown key {raw_key!r}")
    for required_key in ("version", "snapshot_time", "entries", "signature_hex"):
        if required_key not in obj:
            raise JoinCliError(f"status: missing required field {required_key!r}")

    if board_pubkey_hex is None:
        raise JoinCliError(
            "signed arena-snapshot-v1 status requires --board-pubkey or --board-pubkey-file"
        )
    board_key = _normalize_hex64(board_pubkey_hex, "board_pubkey")
    witness_key = (
        _normalize_hex64(witness_pubkey_hex, "witness_pubkey")
        if witness_pubkey_hex is not None
        else board_key
    )

    raw_time = obj["snapshot_time"]
    if (
        isinstance(raw_time, bool)
        or not isinstance(raw_time, int)
        or raw_time < 0
        or raw_time > _BOARD_MAX_SNAPSHOT_TIME
    ):
        raise JoinCliError(
            "status.snapshot_time must be an integer Unix timestamp in [0, 253402300799]"
        )
    captured_at = datetime.fromtimestamp(raw_time, UTC)

    raw_sig = obj["signature_hex"]
    if not isinstance(raw_sig, str) or not _HEX128_RE.fullmatch(raw_sig):
        raise JoinCliError("status.signature_hex must be 128 lowercase hexadecimal characters")

    raw_entries = obj["entries"]
    if not isinstance(raw_entries, list):
        raise JoinCliError(f"status.entries must be a list of 1..{_BOARD_MAX_ENTRIES} entries")
    entry_list = cast("list[object]", raw_entries)
    if not 1 <= len(entry_list) <= _BOARD_MAX_ENTRIES:
        raise JoinCliError(f"status.entries must be a list of 1..{_BOARD_MAX_ENTRIES} entries")

    verified_entries: list[_VerifiedBoardEntry] = []
    raw_entry_dicts: list[dict[str, object]] = []
    seen_receipt_ids: set[str] = set()
    seen_attempt_ids: set[str] = set()
    seen_runs: set[tuple[str, str | None]] = set()
    seen_patches: set[tuple[str, str, str | None]] = set()

    for idx, raw_item in enumerate(entry_list, 1):
        ctx = f"status.entries[{idx}]"
        if not isinstance(raw_item, Mapping):
            raise JoinCliError(f"{ctx}: entry must be a JSON object")
        entry_map = cast("Mapping[str, object]", raw_item)
        for raw_key in entry_map:
            if raw_key not in _BOARD_ENTRY_ALLOWED_KEYS:
                raise FirewallViolationError(
                    f"{ctx}: refusing disallowed or unknown key {raw_key!r}"
                )
        for required_key in _BOARD_ENTRY_ALLOWED_KEYS:
            if required_key not in entry_map:
                raise JoinCliError(f"{ctx}: missing required field {required_key!r}")

        _assert_board_entry_firewall(entry_map, context=ctx)

        if entry_map["track"] != "open_arena":
            raise FirewallViolationError(f"{ctx}: refusing non-public track {entry_map['track']!r}")

        raw_pack_id = entry_map["pack_id"]
        if not isinstance(raw_pack_id, str):
            raise JoinCliError(f"{ctx}.pack_id must be a string")
        if _is_forbidden_label(raw_pack_id):
            raise FirewallViolationError(f"{ctx}: refusing restricted pack_id {raw_pack_id!r}")
        if not _BOARD_PACK_ID_RE.fullmatch(raw_pack_id):
            raise JoinCliError(f"{ctx}.pack_id has invalid format")

        raw_pack_sha = entry_map["pack_sha256"]
        if not isinstance(raw_pack_sha, str) or not _HEX64_RE.fullmatch(raw_pack_sha):
            raise JoinCliError(f"{ctx}.pack_sha256 must be 64 lowercase hex characters")

        raw_lock_sha = entry_map["lock_sha256"]
        if not isinstance(raw_lock_sha, str) or not _HEX64_RE.fullmatch(raw_lock_sha):
            raise JoinCliError(f"{ctx}.lock_sha256 must be 64 lowercase hex characters")

        raw_dir = entry_map["direction"]
        if raw_dir == "minimize":
            direction: Literal["minimize", "maximize"] = "minimize"
        elif raw_dir == "maximize":
            direction = "maximize"
        else:
            raise JoinCliError(f"{ctx}.direction must be 'minimize' or 'maximize'")

        raw_contributor = entry_map["contributor"]
        if not isinstance(raw_contributor, str):
            raise JoinCliError(f"{ctx}.contributor must be a string")
        if _is_forbidden_label(raw_contributor):
            raise FirewallViolationError(
                f"{ctx}: refusing restricted contributor {raw_contributor!r}"
            )
        if not _BOARD_CONTRIBUTOR_RE.fullmatch(raw_contributor):
            raise JoinCliError(f"{ctx}.contributor has invalid format")

        raw_receipt = entry_map["receipt"]
        if not isinstance(raw_receipt, Mapping):
            raise JoinCliError(f"{ctx}.receipt must be a JSON object")
        receipt_map = cast("Mapping[str, object]", raw_receipt)
        if "host_telemetry" in receipt_map and receipt_map["host_telemetry"] is not None:
            raise FirewallViolationError(
                f"{ctx}.receipt: refusing non-null host_telemetry in public Arena board snapshot"
            )
        assert_public_arena_record(
            receipt_map,
            context=f"{ctx}.receipt",
            allowed_keys=_VERIFICATION_RECEIPT_ALLOWED_KEYS,
            require_public_marker=False,
            allow_flashprove_metrics=True,
            require_zero_heldout_counters=True,
        )
        try:
            receipt_bytes = canonical_json_bytes(dict(receipt_map))
            receipt = VerificationReceipt.model_validate_json(receipt_bytes, strict=True)
        except (
            CanonicalizationError,
            ValidationError,
            OverflowError,
            ValueError,
            TypeError,
        ) as exc:
            raise JoinCliError(f"{ctx}.receipt: invalid VerificationReceipt: {exc}") from None

        _assert_allowed_problem_id(
            receipt.problem_id, manifest=manifest, context=ctx, pack_id=raw_pack_id
        )
        if len(receipt.problem_id) > 128 or not _BOARD_PROBLEM_ID_RE.fullmatch(receipt.problem_id):
            raise JoinCliError(f"{ctx}.receipt.problem_id has invalid format")

        if (
            receipt.verdict is not Verdict.PASS
            or receipt.metric_value is None
            or not math.isfinite(receipt.metric_value)
            or receipt.metric_value != receipt_map.get("metric_value")
            or receipt.verified_at.utcoffset() is None
            or receipt.verified_at > captured_at
        ):
            raise JoinCliError(f"{ctx}: ineligible VerificationReceipt for public Arena board")

        if receipt.evidence_level < min_evidence_level:
            raise JoinCliError(
                f"{ctx}: receipt evidence_level {receipt.evidence_level.name.lower()!r} "
                f"is below required minimum {min_evidence_level.name.lower()!r}"
            )

        verification = _verify_receipt_model(
            receipt,
            pinned_key=witness_key,
            manifest=manifest,
        )
        if not verification.verified:
            detail = (
                "; ".join(verification.errors) if verification.errors else "verification failed"
            )
            raise JoinCliError(f"{ctx}: Witness receipt verification failed: {detail}")

        if receipt.receipt_id in seen_receipt_ids:
            raise JoinCliError(f"{ctx}: duplicate receipt_id in snapshot")
        if receipt.attempt_id in seen_attempt_ids:
            raise JoinCliError(f"{ctx}: duplicate attempt_id in snapshot")
        seen_receipt_ids.add(receipt.receipt_id)
        seen_attempt_ids.add(receipt.attempt_id)

        for run in (receipt, *(receipt.hostile_attestations or ())):
            for kind, value in (
                ("signature", run.signature_hex),
                ("nonce", run.request_nonce),
                ("run", run.run_id),
            ):
                if (kind, value) in seen_runs:
                    raise JoinCliError(f"{ctx}: duplicate Witness {kind} across snapshot")
                seen_runs.add((kind, value))

        patch_key = (raw_pack_id, receipt.problem_id, receipt.patch_sha256)
        if patch_key in seen_patches:
            raise JoinCliError(f"{ctx}: duplicate patch for ({raw_pack_id}, {receipt.problem_id})")
        seen_patches.add(patch_key)

        raw_entry_dicts.append(dict(entry_map))
        verified_entries.append(
            _VerifiedBoardEntry(
                pack_id=raw_pack_id,
                problem_id=receipt.problem_id,
                pack_sha256=raw_pack_sha,
                lock_sha256=raw_lock_sha,
                direction=direction,
                metric_value=0.0 if receipt.metric_value == 0.0 else receipt.metric_value,
                receipt_id=receipt.receipt_id,
            )
        )

    sorted_raw_entries = sorted(
        raw_entry_dicts,
        key=lambda item: str(cast("Mapping[str, object]", item["receipt"])["receipt_id"]),
    )
    body: dict[str, object] = {
        "version": _BOARD_SNAPSHOT_VERSION,
        "snapshot_time": raw_time,
        "entries": sorted_raw_entries,
    }
    try:
        message = _BOARD_SNAPSHOT_DOMAIN + b"\0" + canonical_json_bytes(body)
    except (CanonicalizationError, OverflowError, ValueError, TypeError) as exc:
        raise JoinCliError(f"snapshot canonicalization failed: {exc}") from None

    if not ed25519_verify(bytes.fromhex(board_key), message, bytes.fromhex(raw_sig)):
        raise JoinCliError("Arena board snapshot Ed25519 signature verification failed")
    snapshot_sha256 = hashlib.sha256(message).hexdigest()

    # Enforce per-(pack_id, problem_id) metadata consistency across the entire
    # board BEFORE applying --problem-pin filtering (matching verify_board).
    hill_metadata: dict[
        tuple[str, str],
        tuple[str, str, Literal["minimize", "maximize"]],
    ] = {}
    for entry in verified_entries:
        hill_key = (entry.pack_id, entry.problem_id)
        entry_meta = (entry.pack_sha256, entry.lock_sha256, entry.direction)
        existing_meta = hill_metadata.get(hill_key)
        if existing_meta is None:
            hill_metadata[hill_key] = entry_meta
        elif existing_meta != entry_meta:
            raise JoinCliError(
                f"conflicting pack metadata across entries for ({entry.pack_id!r}, {entry.problem_id!r})"
            )

    if pinned_problem is not None:
        selected = [entry for entry in verified_entries if entry.problem_id == pinned_problem]
        if not selected:
            raise JoinCliError(f"no snapshot entries match --problem-pin {pinned_problem!r}")
    else:
        if len(hill_metadata) != 1:
            raise JoinCliError(
                "signed arena-snapshot-v1 contains multiple problems; specify --problem-pin"
            )
        selected = verified_entries

    first = selected[0]
    for other in selected[1:]:
        if (
            other.pack_id,
            other.problem_id,
            other.pack_sha256,
            other.lock_sha256,
            other.direction,
        ) != (
            first.pack_id,
            first.problem_id,
            first.pack_sha256,
            first.lock_sha256,
            first.direction,
        ):
            raise JoinCliError("conflicting pack metadata across entries for the same problem_id")

    if (
        manifest is not None
        and manifest.pack_lock_sha256 is not None
        and not _constant_time_str_eq(first.lock_sha256, manifest.pack_lock_sha256)
    ):
        raise FirewallViolationError(
            "status pack_lock_sha256 does not match public manifest pack_lock_sha256"
        )

    best_score = (
        min(entry.metric_value for entry in selected)
        if first.direction == "minimize"
        else max(entry.metric_value for entry in selected)
    )
    return ArenaStatus(
        hill_id=first.problem_id,
        pack_lock_sha256=first.lock_sha256,
        active_frontier_score=best_score,
        verified_receipt_count=len(selected),
        source_kind=source_kind,
        direction=first.direction,
        pack_id=first.pack_id,
        snapshot_version=_BOARD_SNAPSHOT_VERSION,
        snapshot_time=raw_time,
        snapshot_sha256=snapshot_sha256,
        pack_sha256=first.pack_sha256,
        signature_verified=True,
        min_evidence_level=min_evidence_level.name.lower(),
    )


def load_arena_status(
    *,
    snapshot: Path | None = None,
    url: str | None = None,
    public_manifest: Path | None = None,
    board_pubkey_hex: str | None = None,
    witness_pubkey_hex: str | None = None,
    problem_pin: str | None = None,
    min_evidence_level: EvidenceLevel | int | str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = MAX_PAYLOAD_BYTES,
) -> ArenaStatus:
    """Load and validate an Arena status document from a local snapshot or read-only URL."""
    if witness_pubkey_hex is not None and board_pubkey_hex is None:
        raise JoinCliError("--witness-pubkey requires --board-pubkey or --board-pubkey-file")
    parsed_min_evidence = (
        _parse_evidence_level(min_evidence_level) if min_evidence_level is not None else None
    )
    pinned_problem = (
        _require_nonempty_printable(problem_pin, "problem_pin") if problem_pin is not None else None
    )
    manifest = (
        load_public_manifest(public_manifest, max_bytes=max_bytes)
        if public_manifest is not None
        else None
    )
    text, source_kind = _read_source_text(
        snapshot=snapshot, url=url, timeout=timeout, max_bytes=max_bytes
    )
    parsed = _loads_strict(text)
    if not isinstance(parsed, Mapping):
        raise JoinCliError("status payload must be a JSON object")
    obj = cast("Mapping[str, object]", parsed)
    if obj.get("version") == _BOARD_SNAPSHOT_VERSION:
        return _load_signed_board_status(
            obj,
            source_kind=source_kind,
            manifest=manifest,
            board_pubkey_hex=board_pubkey_hex,
            witness_pubkey_hex=witness_pubkey_hex,
            pinned_problem=pinned_problem,
            min_evidence_level=(
                parsed_min_evidence
                if parsed_min_evidence is not None
                else EvidenceLevel.VERIFIED_ORACLE
            ),
        )

    if board_pubkey_hex is not None:
        raise JoinCliError("status payload is unsigned legacy format; cannot verify --board-pubkey")
    if parsed_min_evidence is not None:
        raise JoinCliError(
            "status payload is unsigned legacy format; cannot enforce --min-evidence-level"
        )
    assert_public_arena_record(
        obj,
        context="status",
        allowed_keys=_STATUS_ALLOWED_KEYS,
        require_public_marker=True,
    )

    raw_hill = _resolve_aliased_field(obj, ("hill_id", "problem_id"), "hill_id", required=True)
    hill_id = _require_nonempty_printable(raw_hill, "hill_id")
    _assert_allowed_problem_id(hill_id, manifest=manifest, context="status")
    if pinned_problem is not None and not _constant_time_str_eq(hill_id, pinned_problem):
        raise JoinCliError(
            f"status hill_id {hill_id!r} does not match --problem-pin {pinned_problem!r}"
        )

    raw_lock = _resolve_aliased_field(
        obj,
        ("pack_lock_sha256", "lock_sha256", "pack_sha256"),
        "pack_lock_sha256",
        required=True,
    )
    if not isinstance(raw_lock, str) or not _HEX64_RE.fullmatch(raw_lock):
        raise JoinCliError("pack_lock_sha256 must be a 64-character lowercase hex string")
    if (
        manifest is not None
        and manifest.pack_lock_sha256 is not None
        and not _constant_time_str_eq(raw_lock, manifest.pack_lock_sha256)
    ):
        raise FirewallViolationError(
            "status pack_lock_sha256 does not match public manifest pack_lock_sha256"
        )

    raw_score = _resolve_aliased_field(
        obj,
        ("active_frontier_score", "frontier_score", "best_metric"),
        "active_frontier_score",
        required=True,
    )
    score: float | None
    if raw_score is None:
        score = None
    else:
        score = _require_finite_number(raw_score, "active_frontier_score")

    raw_count = _resolve_aliased_field(
        obj,
        ("verified_receipt_count", "receipt_count"),
        "verified_receipt_count",
        required=True,
    )
    count = _require_nonneg_int(raw_count, "verified_receipt_count")

    direction: str | None = None
    if "direction" in obj and obj["direction"] is not None:
        dir_text = _require_nonempty_printable(obj["direction"], "direction").lower()
        if dir_text not in ("minimize", "maximize"):
            raise JoinCliError("direction must be 'minimize' or 'maximize'")
        direction = dir_text

    pack_id: str | None = None
    if "pack_id" in obj and obj["pack_id"] is not None:
        pack_id = _require_nonempty_printable(obj["pack_id"], "pack_id")

    return ArenaStatus(
        hill_id=hill_id,
        pack_lock_sha256=raw_lock,
        active_frontier_score=score,
        verified_receipt_count=count,
        source_kind=source_kind,
        direction=direction,
        pack_id=pack_id,
    )


def _validate_receipt_display_and_numbers(receipt: VerificationReceipt) -> tuple[str, ...]:
    """Check finite numeric bounds and terminal-safe printable display fields on a receipt."""
    errors: list[str] = []
    for label, value in (
        ("receipt_id", receipt.receipt_id),
        ("attempt_id", receipt.attempt_id),
        ("problem_id", receipt.problem_id),
        ("verdict", receipt.verdict.value),
        ("verified_at", receipt.verified_at.isoformat()),
    ):
        try:
            _require_nonempty_printable(value, f"receipt.{label}")
        except JoinCliError as exc:
            errors.append(str(exc))

    try:
        _require_finite_number(receipt.duration_seconds, "receipt.duration_seconds")
    except JoinCliError as exc:
        errors.append(str(exc))

    if receipt.metric_value is not None:
        try:
            _require_finite_number(receipt.metric_value, "receipt.metric_value")
        except JoinCliError as exc:
            errors.append(str(exc))

    for metric_key, metric_val in receipt.metrics.items():
        try:
            _require_nonempty_printable(metric_key, "receipt.metrics key")
            _require_finite_number(metric_val, f"receipt.metrics[{metric_key!r}]")
        except JoinCliError as exc:
            errors.append(str(exc))

    return tuple(errors)


def _verify_receipt_model(
    receipt: VerificationReceipt,
    *,
    pinned_key: str,
    pinned_problem: str | None = None,
    pinned_patch: str | None = None,
    manifest: PublicArenaManifest | None = None,
) -> ReceiptVerificationResult:
    """Shared cryptographic, content-ID, isolation, and display-safety verifier."""
    checks: dict[str, bool] = {
        "content_id_matches": False,
        "security_acceptance": False,
        "sandboxed": False,
        "signed_fields_present": False,
        "pubkey_pinned": False,
        "ed25519_signature": False,
        "printable_fields": False,
        "problem_id_pin": pinned_problem is None,
        "patch_sha256_pin": pinned_patch is None,
    }
    if manifest is not None:
        checks["public_manifest"] = False
    errors: list[str] = []

    display_errors = _validate_receipt_display_and_numbers(receipt)
    checks["printable_fields"] = not display_errors
    errors.extend(display_errors)

    try:
        checks["content_id_matches"] = receipt_id_matches_content(receipt)
    except (CanonicalizationError, OverflowError, ValueError) as exc:
        checks["content_id_matches"] = False
        errors.append(f"receipt canonicalization failed: {exc}")
    else:
        if not checks["content_id_matches"]:
            errors.append("receipt_id does not match canonical content hash")

    checks["security_acceptance"] = (
        receipt.security_acceptance is True
        and receipt.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
    )
    if not checks["security_acceptance"]:
        errors.append("receipt lacks openswarm_firecracker security_acceptance=True")

    checks["sandboxed"] = receipt.allow_unsandboxed_reason is None
    if not checks["sandboxed"]:
        errors.append("receipt carries non-null allow_unsandboxed_reason")

    checks["signed_fields_present"] = all(
        (
            receipt.signature_hex,
            receipt.signer_pubkey_hex,
            receipt.daemon_id,
            receipt.run_id,
            receipt.request_nonce,
            receipt.patch_sha256,
            receipt.command_sha256,
        )
    )
    if not checks["signed_fields_present"]:
        errors.append("receipt is unsigned or missing required Witness binding fields")

    checks["pubkey_pinned"] = receipt.signer_pubkey_hex is not None and _constant_time_str_eq(
        receipt.signer_pubkey_hex, pinned_key
    )
    if not checks["pubkey_pinned"]:
        errors.append("signer_pubkey_hex does not match pinned Witness public key")

    try:
        contract_sig_ok = verify_receipt_signature(
            receipt,
            trusted_pubkeys=(pinned_key,),
            expected_patch_sha256=pinned_patch,
            require_signed=True,
        )
    except (CanonicalizationError, OverflowError, ValueError):
        contract_sig_ok = False

    direct_ed25519_ok = False
    outcome = signed_outcome_for(receipt.verdict)
    if checks["signed_fields_present"] and checks["pubkey_pinned"] and outcome is not None:
        assert receipt.daemon_id is not None
        assert receipt.run_id is not None
        assert receipt.request_nonce is not None
        assert receipt.patch_sha256 is not None
        assert receipt.command_sha256 is not None
        assert receipt.signature_hex is not None
        try:
            payload = witness_receipt_signing_payload(
                daemon_id=receipt.daemon_id,
                run_id=receipt.run_id,
                request_nonce=receipt.request_nonce,
                base_sha=receipt.replayed_from_base_sha,
                patch_sha256=receipt.patch_sha256,
                command_sha256=receipt.command_sha256,
                environment_digest=receipt.environment_digest,
                stdout_sha256=receipt.stdout_sha256,
                stderr_sha256=receipt.stderr_sha256,
                security_acceptance=receipt.security_acceptance,
                witness_outcome=outcome,
                problem_id=receipt.problem_id,
                metric_value=receipt.metric_value,
                metrics=receipt.metrics,
                timing_samples_s=receipt.timing_samples_s,
                warmup_samples_s=receipt.warmup_samples_s,
                hostile_set_sha256=receipt.hostile_set_sha256,
            )
            direct_ed25519_ok = ed25519_verify(
                bytes.fromhex(pinned_key),
                payload,
                bytes.fromhex(receipt.signature_hex),
            )
        except (CanonicalizationError, OverflowError, ValueError):
            direct_ed25519_ok = False

    checks["ed25519_signature"] = contract_sig_ok and direct_ed25519_ok
    if not checks["ed25519_signature"]:
        errors.append("Ed25519 Witness receipt signature verification failed")

    if pinned_problem is not None:
        checks["problem_id_pin"] = _constant_time_str_eq(receipt.problem_id, pinned_problem)
        if not checks["problem_id_pin"]:
            errors.append("receipt problem_id does not match expected --problem-id pin")

    if pinned_patch is not None:
        checks["patch_sha256_pin"] = receipt.patch_sha256 is not None and _constant_time_str_eq(
            receipt.patch_sha256, pinned_patch
        )
        if not checks["patch_sha256_pin"]:
            errors.append("receipt patch_sha256 does not match expected --patch-sha256 pin")

    if manifest is not None:
        try:
            _assert_allowed_problem_id(receipt.problem_id, manifest=manifest, context="receipt")
        except FirewallViolationError as exc:
            checks["public_manifest"] = False
            errors.append(str(exc))
        else:
            checks["public_manifest"] = True

    verified = all(checks.values()) and not errors
    safe_receipt_id = (
        receipt.receipt_id if not _has_forbidden_control_char(receipt.receipt_id) else None
    )
    safe_problem_id = (
        receipt.problem_id if not _has_forbidden_control_char(receipt.problem_id) else None
    )
    safe_verdict = (
        receipt.verdict.value if not _has_forbidden_control_char(receipt.verdict.value) else None
    )
    safe_metric = (
        receipt.metric_value
        if (receipt.metric_value is None or math.isfinite(receipt.metric_value))
        else None
    )
    return ReceiptVerificationResult(
        verified=verified,
        receipt_id=safe_receipt_id,
        problem_id=safe_problem_id,
        verdict=safe_verdict,
        metric_value=safe_metric,
        patch_sha256=receipt.patch_sha256,
        signer_pubkey_hex=receipt.signer_pubkey_hex,
        security_acceptance=receipt.security_acceptance,
        checks=checks,
        errors=tuple(errors),
    )


def _parse_receipt_collection(
    text: str, *, manifest: PublicArenaManifest | None = None
) -> tuple[list[Mapping[str, object]], bool]:
    """Parse a JSON envelope, JSON array, or JSONL receipt stream.

    Returns ``(rows, envelope_has_public_marker)``. When ``envelope_has_public_marker``
    is False, every individual row must carry an explicit public marker.
    """
    stripped = text.strip()
    if not stripped:
        raise FirewallViolationError(
            "receipts payload is empty and lacks an explicit public Arena marker"
        )
    if stripped.startswith("["):
        parsed = _loads_strict(stripped)
        if not isinstance(parsed, list):
            raise JoinCliError("receipts JSON array is invalid")
        items = cast("list[object]", parsed)
        if not items:
            raise FirewallViolationError(
                "receipts JSON array is empty and lacks an explicit public Arena marker"
            )
        out: list[Mapping[str, object]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise JoinCliError(f"receipts[{idx}] must be a JSON object")
            out.append(cast("Mapping[str, object]", item))
        return out, False

    # Try single JSON object first (e.g. {"visibility": "public", "receipts": [...]} or 1-line JSONL).
    try:
        single = _loads_strict(stripped)
    except JoinCliError:
        single = None
    if isinstance(single, Mapping):
        obj = cast("Mapping[str, object]", single)
        if "receipts" in obj:
            envelope_meta = {k: v for k, v in obj.items() if k != "receipts"}
            assert_public_arena_record(
                envelope_meta,
                context="receipts_envelope",
                allowed_keys=_RECEIPT_ENVELOPE_ALLOWED_KEYS,
                require_public_marker=True,
            )
            if "hill_id" in obj and obj["hill_id"] is not None:
                env_hill = _require_nonempty_printable(obj["hill_id"], "receipts_envelope.hill_id")
                _assert_allowed_problem_id(env_hill, manifest=manifest, context="receipts_envelope")
            if "pack_lock_sha256" in obj and obj["pack_lock_sha256"] is not None:
                env_lock = obj["pack_lock_sha256"]
                if not isinstance(env_lock, str) or not _HEX64_RE.fullmatch(env_lock):
                    raise JoinCliError(
                        "receipts_envelope.pack_lock_sha256 must be 64 lowercase hex characters"
                    )
                if (
                    manifest is not None
                    and manifest.pack_lock_sha256 is not None
                    and not _constant_time_str_eq(env_lock, manifest.pack_lock_sha256)
                ):
                    raise FirewallViolationError(
                        "receipts_envelope pack_lock_sha256 does not match public manifest"
                    )
            raw_list = obj["receipts"]
            if not isinstance(raw_list, list):
                raise JoinCliError("'receipts' field must be a JSON array")
            items = cast("list[object]", raw_list)
            out = []
            for idx, item in enumerate(items):
                if not isinstance(item, Mapping):
                    raise JoinCliError(f"receipts[{idx}] must be a JSON object")
                out.append(cast("Mapping[str, object]", item))
            return out, True
        return [obj], False

    # Fall back to JSONL (one JSON object per non-empty line).
    rows: list[Mapping[str, object]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parsed_line = _loads_strict(line)
        if not isinstance(parsed_line, Mapping):
            raise JoinCliError(f"JSONL line {line_no} must be a JSON object")
        rows.append(cast("Mapping[str, object]", parsed_line))
    if not rows:
        raise FirewallViolationError(
            "receipts payload is empty and lacks an explicit public Arena marker"
        )
    return rows, False


def _parse_verified_receipt_row(
    row: Mapping[str, object],
    index: int,
    *,
    pinned_key: str,
    require_row_public_marker: bool,
    manifest: PublicArenaManifest | None = None,
) -> ArenaReceiptSummary:
    ctx = f"receipt[{index}]"
    receipt_body: dict[str, object]

    if "receipt" in row:
        wrapper_meta = {k: v for k, v in row.items() if k != "receipt"}
        assert_public_arena_record(
            wrapper_meta,
            context=ctx,
            allowed_keys=_RECEIPT_WRAPPER_ALLOWED_KEYS,
            require_public_marker=require_row_public_marker,
        )
        inner = row["receipt"]
        if not isinstance(inner, Mapping):
            raise JoinCliError(f"{ctx}.receipt must be a JSON object")
        inner_map = cast("Mapping[str, object]", inner)
        assert_public_arena_record(
            inner_map,
            context=f"{ctx}.receipt",
            allowed_keys=_VERIFICATION_RECEIPT_ALLOWED_KEYS,
            require_public_marker=False,
            allow_flashprove_metrics=True,
        )
        receipt_body = dict(inner_map)
    else:
        assert_public_arena_record(
            row,
            context=ctx,
            allowed_keys=_DIRECT_RECEIPT_ROW_ALLOWED_KEYS,
            require_public_marker=require_row_public_marker,
            allow_flashprove_metrics=True,
        )
        receipt_body = {k: v for k, v in row.items() if k not in _PUBLIC_MARKER_KEYS}

    # Refuse compact/unverified/stripped rows fail-closed: only full VerificationReceipts are valid.
    try:
        parsed = VerificationReceipt.model_validate(receipt_body)
    except (ValidationError, OverflowError, ValueError) as exc:
        raise JoinCliError(
            f"{ctx}: invalid or incomplete VerificationReceipt (unverified/compact rows refused): "
            f"{exc}"
        ) from None

    _assert_allowed_problem_id(parsed.problem_id, manifest=manifest, context=ctx)

    verification = _verify_receipt_model(
        parsed,
        pinned_key=pinned_key,
        manifest=manifest,
    )
    if not verification.verified:
        detail = "; ".join(verification.errors) if verification.errors else "verification failed"
        raise JoinCliError(f"{ctx}: receipt verification failed: {detail}")

    return ArenaReceiptSummary(
        receipt_id=parsed.receipt_id,
        problem_id=parsed.problem_id,
        verdict=parsed.verdict.value,
        metric_value=parsed.metric_value,
        security_acceptance=parsed.security_acceptance,
        attempt_id=parsed.attempt_id,
        patch_sha256=parsed.patch_sha256,
        signer_pubkey_hex=parsed.signer_pubkey_hex,
        verified_at=parsed.verified_at.isoformat(),
    )


def load_arena_receipts(
    *,
    public_key_hex: str,
    snapshot: Path | None = None,
    url: str | None = None,
    public_manifest: Path | None = None,
    problem_id: str | None = None,
    limit: int | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = MAX_PAYLOAD_BYTES,
) -> tuple[list[ArenaReceiptSummary], int]:
    """Load, firewall-check, and cryptographically verify Arena receipts fail-closed.

    Every row in the payload is validated through the allowlist public-Arena firewall
    and full Witness Ed25519 + content-ID + isolation verification BEFORE filtering
    by ``problem_id`` or applying ``limit``. Returns ``(shown_rows, total_matching)``.
    """
    pinned_key = _normalize_hex64(public_key_hex, "public_key")
    if limit is not None and limit < 1:
        raise JoinCliError("limit must be >= 1")
    filter_problem_id = (
        _require_nonempty_printable(problem_id, "problem_id") if problem_id is not None else None
    )
    manifest = (
        load_public_manifest(public_manifest, max_bytes=max_bytes)
        if public_manifest is not None
        else None
    )
    text, _ = _read_source_text(snapshot=snapshot, url=url, timeout=timeout, max_bytes=max_bytes)
    raw_rows, envelope_has_public_marker = _parse_receipt_collection(text, manifest=manifest)
    verified_rows = [
        _parse_verified_receipt_row(
            row,
            idx,
            pinned_key=pinned_key,
            require_row_public_marker=not envelope_has_public_marker,
            manifest=manifest,
        )
        for idx, row in enumerate(raw_rows)
    ]
    if filter_problem_id is not None:
        verified_rows = [row for row in verified_rows if row.problem_id == filter_problem_id]
    total_matching = len(verified_rows)
    shown = verified_rows[:limit] if limit is not None else verified_rows
    return shown, total_matching


def verify_receipt_file(
    receipt_path: Path,
    *,
    public_key_hex: str,
    expected_problem_id: str | None = None,
    expected_patch_sha256: str | None = None,
    public_manifest: Path | None = None,
    max_bytes: int = MAX_PAYLOAD_BYTES,
) -> ReceiptVerificationResult:
    """Offline cryptographic and content-ID verification of a VerificationReceipt JSON file."""
    checks: dict[str, bool] = {
        "content_id_matches": False,
        "security_acceptance": False,
        "sandboxed": False,
        "signed_fields_present": False,
        "pubkey_pinned": False,
        "ed25519_signature": False,
        "printable_fields": False,
        "problem_id_pin": expected_problem_id is None,
        "patch_sha256_pin": expected_patch_sha256 is None,
    }
    if public_manifest is not None:
        checks["public_manifest"] = False
    errors: list[str] = []

    try:
        pinned_key = _normalize_hex64(public_key_hex, "public_key")
        pinned_patch = (
            _normalize_hex64(expected_patch_sha256, "patch_sha256")
            if expected_patch_sha256 is not None
            else None
        )
        pinned_problem = (
            _require_nonempty_printable(expected_problem_id, "problem_id")
            if expected_problem_id is not None
            else None
        )
        manifest = (
            load_public_manifest(public_manifest, max_bytes=max_bytes)
            if public_manifest is not None
            else None
        )
        raw_text = read_local_text(receipt_path, max_bytes=max_bytes)
        raw_obj = _loads_strict(raw_text)
        if not isinstance(raw_obj, Mapping):
            raise JoinCliError("receipt JSON must be an object")
        receipt = VerificationReceipt.model_validate(raw_obj)
    except (JoinCliError, ValidationError, CanonicalizationError, OverflowError, ValueError) as exc:
        errors.append(str(exc))
        return ReceiptVerificationResult(
            verified=False,
            receipt_id=None,
            problem_id=None,
            verdict=None,
            metric_value=None,
            patch_sha256=None,
            signer_pubkey_hex=None,
            security_acceptance=None,
            checks=checks,
            errors=tuple(errors),
        )

    return _verify_receipt_model(
        receipt,
        pinned_key=pinned_key,
        pinned_problem=pinned_problem,
        pinned_patch=pinned_patch,
        manifest=manifest,
    )


def _write_json(payload: Mapping[str, object]) -> None:
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    sys.stdout.write(serialized.replace("\x7f", "\\u007f") + "\n")


def _write_cli_error(message: str, *, prefix: str = "error") -> None:
    """Write a single-line terminal-safe error/FAIL message to stderr."""
    sys.stderr.write(f"{prefix}: {_sanitize_terminal_text(message)}\n")


def _resolve_public_key_arg(args: argparse.Namespace) -> str:
    if args.public_key is not None:
        return str(args.public_key)
    return read_local_text(args.public_key_file, max_bytes=1024).strip()


def _resolve_optional_key_arg(inline_key: str | None, key_file: Path | None) -> str | None:
    if inline_key is not None:
        return str(inline_key)
    if key_file is not None:
        return read_local_text(key_file, max_bytes=1024).strip()
    return None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swarmlab-join",
        description="Read-only Phase 3 Arena Join CLI and offline Witness receipt verifier.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser(
        "status",
        help="Show hill ID, pinned pack/lock SHA-256, frontier score, and verified receipt count.",
    )
    status_source = status_parser.add_mutually_exclusive_group(required=True)
    status_source.add_argument("--snapshot", type=Path, help="Local Arena status JSON file")
    status_source.add_argument("--url", help="Read-only HTTPS or loopback Arena status URL")
    board_key_group = status_parser.add_mutually_exclusive_group(required=False)
    board_key_group.add_argument(
        "--board-pubkey",
        default=None,
        help="Pinned Arena board signer Ed25519 public key (64 hex chars, required for arena-snapshot-v1)",
    )
    board_key_group.add_argument(
        "--board-pubkey-file",
        type=Path,
        default=None,
        help="Local file containing the pinned Arena board signer Ed25519 public key (64 hex chars)",
    )
    witness_key_group = status_parser.add_mutually_exclusive_group(required=False)
    witness_key_group.add_argument(
        "--witness-pubkey",
        default=None,
        help="Optional pinned Witness Ed25519 public key (64 hex chars; defaults to --board-pubkey)",
    )
    witness_key_group.add_argument(
        "--witness-pubkey-file",
        type=Path,
        default=None,
        help="Optional local file containing the pinned Witness Ed25519 public key (64 hex chars)",
    )
    status_parser.add_argument(
        "--problem-pin",
        default=None,
        help="Optional expected problem_id pin (required for multi-problem arena-snapshot-v1 boards)",
    )
    status_parser.add_argument(
        "--min-evidence-level",
        default=None,
        help=(
            "Minimum EvidenceLevel required on signed arena-snapshot-v1 receipts "
            "(untested, exploratory, limited, replicated, verified_oracle; "
            "default: verified_oracle)"
        ),
    )
    status_parser.add_argument(
        "--public-manifest",
        type=Path,
        default=None,
        help="Optional local public Arena manifest JSON allowlisting public problem IDs",
    )
    status_parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="HTTP timeout in seconds"
    )
    status_parser.add_argument("--json", action="store_true", help="Emit JSON output")

    receipts_parser = subparsers.add_parser(
        "receipts",
        help="List cryptographically verified public Arena receipts (fail-closed firewall).",
    )
    receipts_source = receipts_parser.add_mutually_exclusive_group(required=True)
    receipts_source.add_argument(
        "--snapshot", type=Path, help="Local Arena receipts JSON or JSONL file"
    )
    receipts_source.add_argument("--url", help="Read-only HTTPS or loopback Arena receipts URL")
    receipts_key_group = receipts_parser.add_mutually_exclusive_group(required=True)
    receipts_key_group.add_argument(
        "--public-key", help="Pinned Witness Ed25519 public key (64 hex chars)"
    )
    receipts_key_group.add_argument(
        "--public-key-file",
        type=Path,
        help="Local file containing the pinned Witness Ed25519 public key (64 hex chars)",
    )
    receipts_parser.add_argument(
        "--public-manifest",
        type=Path,
        default=None,
        help="Optional local public Arena manifest JSON allowlisting public problem IDs",
    )
    receipts_parser.add_argument("--problem-id", default=None, help="Filter by problem_id")
    receipts_parser.add_argument("--limit", type=int, default=None, help="Max rows to display")
    receipts_parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="HTTP timeout in seconds"
    )
    receipts_parser.add_argument("--json", action="store_true", help="Emit JSON output")

    verify_parser = subparsers.add_parser(
        "verify-receipt",
        help="Offline cryptographic and content-ID verification of a VerificationReceipt JSON.",
    )
    verify_parser.add_argument(
        "--receipt", required=True, type=Path, help="Local VerificationReceipt JSON file"
    )
    key_group = verify_parser.add_mutually_exclusive_group(required=True)
    key_group.add_argument("--public-key", help="Pinned Witness Ed25519 public key (64 hex chars)")
    key_group.add_argument(
        "--public-key-file",
        type=Path,
        help="Local file containing the pinned Witness Ed25519 public key (64 hex chars)",
    )
    verify_parser.add_argument("--problem-id", default=None, help="Expected problem_id pin")
    verify_parser.add_argument(
        "--patch-sha256", default=None, help="Expected patch_sha256 pin (64 hex chars)"
    )
    verify_parser.add_argument(
        "--public-manifest",
        type=Path,
        default=None,
        help="Optional local public Arena manifest JSON allowlisting public problem IDs",
    )
    verify_parser.add_argument("--json", action="store_true", help="Emit JSON output")

    return parser


def _cmd_status(args: argparse.Namespace) -> int:
    try:
        board_key_hex = _resolve_optional_key_arg(args.board_pubkey, args.board_pubkey_file)
        witness_key_hex = _resolve_optional_key_arg(args.witness_pubkey, args.witness_pubkey_file)
        status = load_arena_status(
            snapshot=args.snapshot,
            url=args.url,
            public_manifest=args.public_manifest,
            board_pubkey_hex=board_key_hex,
            witness_pubkey_hex=witness_key_hex,
            problem_pin=args.problem_pin,
            min_evidence_level=args.min_evidence_level,
            timeout=args.timeout,
        )
    except JoinCliError as exc:
        if args.json:
            _write_json({"error": str(exc), "ok": False})
        else:
            _write_cli_error(str(exc), prefix="error")
        return 1

    if args.json:
        _write_json({"ok": True, **status.to_dict()})
    else:
        score_text = (
            "none" if status.active_frontier_score is None else f"{status.active_frontier_score:g}"
        )
        lines = [
            f"hill_id: {status.hill_id}",
            f"pack_lock_sha256: {status.pack_lock_sha256}",
            f"active_frontier_score: {score_text}",
            f"verified_receipt_count: {status.verified_receipt_count}",
        ]
        if status.snapshot_version is not None:
            lines.append(f"snapshot_version: {status.snapshot_version}")
            if status.snapshot_time is not None:
                lines.append(f"snapshot_time: {status.snapshot_time}")
            if status.snapshot_sha256 is not None:
                lines.append(f"snapshot_sha256: {status.snapshot_sha256}")
            if status.min_evidence_level is not None:
                lines.append(f"min_evidence_level: {status.min_evidence_level}")
            if status.signature_verified is not None:
                lines.append(
                    f"signature_verified: {'true' if status.signature_verified else 'false'}"
                )
        sys.stdout.write("\n".join(lines) + "\n")
    return 0


def _cmd_receipts(args: argparse.Namespace) -> int:
    try:
        key_hex = _resolve_public_key_arg(args)
        shown, total_matching = load_arena_receipts(
            public_key_hex=key_hex,
            snapshot=args.snapshot,
            url=args.url,
            public_manifest=args.public_manifest,
            problem_id=args.problem_id,
            limit=args.limit,
            timeout=args.timeout,
        )
    except JoinCliError as exc:
        if args.json:
            _write_json({"error": str(exc), "ok": False})
        else:
            _write_cli_error(str(exc), prefix="error")
        return 1

    if args.json:
        _write_json(
            {
                "count": len(shown),
                "ok": True,
                "receipts": [row.to_dict() for row in shown],
                "total_verified": total_matching,
            }
        )
    else:
        if not shown:
            sys.stdout.write("no verified Arena receipts found\n")
        else:
            for row in shown:
                metric_text = "none" if row.metric_value is None else f"{row.metric_value:g}"
                sys.stdout.write(
                    f"{row.receipt_id}\t{row.problem_id}\t{row.verdict}\tmetric={metric_text}\n"
                )
    return 0


def _cmd_verify_receipt(args: argparse.Namespace) -> int:
    try:
        key_hex = _resolve_public_key_arg(args)
    except JoinCliError as exc:
        if args.json:
            _write_json(
                {
                    "errors": [str(exc)],
                    "signed_fields": list(WITNESS_SIGNED_RECEIPT_FIELDS),
                    "unsigned_fields": list(WITNESS_UNSIGNED_RECEIPT_FIELDS),
                    "verified": False,
                }
            )
        else:
            _write_cli_error(str(exc), prefix="FAIL")
        return 1

    result = verify_receipt_file(
        args.receipt,
        public_key_hex=key_hex,
        expected_problem_id=args.problem_id,
        expected_patch_sha256=args.patch_sha256,
        public_manifest=args.public_manifest,
    )
    if args.json:
        _write_json(result.to_dict())
    elif result.verified:
        metric_text = "none" if result.metric_value is None else f"{result.metric_value:g}"
        sys.stdout.write(
            f"PASS receipt_id={result.receipt_id} problem_id={result.problem_id} "
            f"verdict={result.verdict} metric={metric_text} signer={result.signer_pubkey_hex}\n"
            f"signed_fields: {','.join(result.signed_fields)}\n"
            f"unsigned_fields (not covered by Witness signature): "
            f"{','.join(result.unsigned_fields)}\n"
        )
    else:
        detail = "; ".join(result.errors) if result.errors else "verification failed"
        _write_cli_error(detail, prefix="FAIL")
    return 0 if result.verified else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the read-only Arena Join CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "receipts":
        return _cmd_receipts(args)
    if args.command == "verify-receipt":
        return _cmd_verify_receipt(args)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
