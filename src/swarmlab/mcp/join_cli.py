"""Read-only Phase 3 Arena Join CLI and offline Witness receipt verifier.

This module is strictly read-only:
- Zero token, wallet, credential, submission, or training paths.
- Local file reads refuse symlinks across the entire path and use ``O_NOFOLLOW``
  with regular-file and bounded-size checks.
- Remote reads allow only HTTPS (public or loopback) or loopback HTTP
  (``127.0.0.1``, ``::1``, ``localhost``), ignore proxy environment variables,
  refuse redirects, and cap response size at 4 MiB.
- Arena status and receipt listings enforce a fail-closed Gym/held-out firewall
  that rejects any ``held_out``, ``never_train``, non-public, or quarantined row.
"""

from __future__ import annotations

import argparse
import errno
import hmac
import http.client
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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn, Protocol, cast
from urllib.parse import urlsplit

from pydantic import ValidationError

from swarmlab.cluster.ed25519 import verify as ed25519_verify
from swarmlab.contracts import (
    SandboxKind,
    Verdict,
    VerificationReceipt,
    receipt_id_matches_content,
)
from swarmlab.contracts.models import (
    signed_outcome_for,
    verify_receipt_signature,
    witness_receipt_signing_payload,
)
from swarmlab.harness._secret_guard import refuse_symlinks_in_path

MAX_PAYLOAD_BYTES = 4 * 1024 * 1024  # 4 MiB hard cap for local and HTTP payloads
DEFAULT_TIMEOUT_SECONDS = 15.0
MAX_TIMEOUT_SECONDS = 60.0
_READ_CHUNK_BYTES = 65_536
_MAX_FIREWALL_DEPTH = 16

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_SAFE_RECEIPT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{15,127}$", re.ASCII)
_NETLOC_RE = re.compile(r"^[A-Za-z0-9.:\-\[\]]+$", re.ASCII)
_HOSTNAME_RE = re.compile(r"^[a-z0-9-]+(?:\.[a-z0-9-]+)*$", re.ASCII)

_FORBIDDEN_TRUE_FLAGS = frozenset(
    {
        "held_out",
        "heldout",
        "never_train",
        "quarantined",
        "fork_quarantined",
        "gym",
        "is_gym",
        "eval_only",
        "private",
        "non_public",
        "restricted",
    }
)
_REQUIRED_TRUE_FLAGS = frozenset({"public", "is_public"})
_SPLIT_KEYS = frozenset({"split", "dataset_split", "corpus_split", "partition"})
_VISIBILITY_KEYS = frozenset({"visibility", "access", "audience", "scope", "classification"})
_STATUS_KEYS = frozenset(
    {"status", "state", "quarantine_status", "trust_tier", "track", "surface", "lane"}
)
_TAG_LIST_KEYS = frozenset({"tags", "labels", "flags", "categories"})
_ID_KEYS = frozenset({"problem_id", "hill_id", "bounty_id", "pack_id"})

_ALLOWED_PUBLIC_SPLITS = frozenset({"public", "arena", "open_arena"})
_ALLOWED_PUBLIC_VISIBILITIES = frozenset({"public", "arena", "open_arena"})
_FORBIDDEN_TOKENS = frozenset(
    {
        "held_out",
        "heldout",
        "never_train",
        "non_public",
        "nonpublic",
        "private",
        "quarantined",
        "quarantine",
        "fork_quarantined",
        "gym",
        "eval_only",
        "internal",
        "restricted",
        "confidential",
        "unverified",
        "secret",
    }
)
_FORBIDDEN_SUBSTRINGS = (
    "held_out",
    "heldout",
    "never_train",
    "non_public",
    "nonpublic",
    "quarantin",
    "eval_only",
    "confidential",
)
_ENVELOPE_METADATA_KEYS = frozenset(
    {
        *_FORBIDDEN_TRUE_FLAGS,
        *_REQUIRED_TRUE_FLAGS,
        *_SPLIT_KEYS,
        *_VISIBILITY_KEYS,
        *_STATUS_KEYS,
        *_TAG_LIST_KEYS,
    }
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
    """Raised when an Arena payload contains held-out, Gym, non-public, or quarantined data."""


@dataclass(frozen=True)
class ValidatedEndpoint:
    """Parsed and security-validated read-only HTTP(S) endpoint."""

    scheme: Literal["http", "https"]
    host: str
    port: int
    target: str
    is_loopback: bool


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
        if self.pack_id is not None:
            out["pack_id"] = self.pack_id
        return out


@dataclass(frozen=True)
class ArenaReceiptSummary:
    """Verified public Arena receipt row."""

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

    def to_dict(self) -> dict[str, object]:
        return {
            "checks": dict(self.checks),
            "errors": list(self.errors),
            "metric_value": self.metric_value,
            "patch_sha256": self.patch_sha256,
            "problem_id": self.problem_id,
            "receipt_id": self.receipt_id,
            "security_acceptance": self.security_acceptance,
            "signer_pubkey_hex": self.signer_pubkey_hex,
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


def _loads_strict(text: str) -> object:
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_non_finite,
        )
    except (ValueError, RecursionError) as exc:
        raise JoinCliError(f"malformed JSON payload: {exc}") from exc


def _normalize_hex64(value: str, label: str) -> str:
    cleaned = value.strip().lower()
    if not _HEX64_RE.fullmatch(cleaned):
        raise JoinCliError(f"{label} must be 64 hexadecimal characters")
    return cleaned


def _require_nonempty_printable(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise JoinCliError(f"{label} must be a string")
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 256:
        raise JoinCliError(f"{label} must be a non-empty string (<= 256 chars)")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise JoinCliError(f"{label} contains forbidden control characters")
    return cleaned


def _require_finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise JoinCliError(f"{label} must be a finite number")
    result = float(value)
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
            if not _HOSTNAME_RE.fullmatch(host):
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


def fetch_readonly_bytes(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = MAX_PAYLOAD_BYTES,
) -> bytes:
    """Perform a strictly read-only GET without proxies, redirects, or unbounded reads."""
    if not math.isfinite(timeout) or timeout <= 0.0 or timeout > MAX_TIMEOUT_SECONDS:
        raise UnsafeUrlError(f"timeout must be in (0, {MAX_TIMEOUT_SECONDS}] seconds")
    if max_bytes < 1 or max_bytes > MAX_PAYLOAD_BYTES:
        raise UnsafeUrlError(f"max_bytes must be between 1 and {MAX_PAYLOAD_BYTES}")

    endpoint = validate_readonly_url(url)
    deadline = time.monotonic() + timeout
    try:
        infos = socket.getaddrinfo(endpoint.host, endpoint.port, type=socket.SOCK_STREAM)
    except OSError as exc:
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

            conn: http.client.HTTPConnection
            if endpoint.scheme == "https":
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                context.load_default_certs()
                context.check_hostname = True
                context.verify_mode = ssl.CERT_REQUIRED
                context.minimum_version = ssl.TLSVersion.TLSv1_2
                cast(_KeylogControl, context).keylog_filename = None
                try:
                    wrapped = context.wrap_socket(sock, server_hostname=endpoint.host)
                except OSError as exc:
                    sock.close()
                    raise UnsafeUrlError(f"TLS handshake failed: {exc}") from None
                conn = http.client.HTTPSConnection(
                    endpoint.host, endpoint.port, timeout=remaining, context=context
                )
                conn.sock = wrapped
            else:
                conn = http.client.HTTPConnection(endpoint.host, endpoint.port, timeout=remaining)
                conn.sock = sock

            try:
                headers = {
                    "Accept": "application/json",
                    "Connection": "close",
                    "User-Agent": "swarmlab-join-cli/1",
                }
                conn.request("GET", endpoint.target, headers=headers)
                response = conn.getresponse()
                if 300 <= response.status < 400:
                    raise UnsafeUrlError(f"refusing HTTP redirect ({response.status})")
                if response.status != 200:
                    raise UnsafeUrlError(f"unexpected HTTP status: {response.status}")
                content_length = response.getheader("Content-Length")
                if content_length is not None:
                    try:
                        declared = int(content_length.strip())
                    except ValueError:
                        raise UnsafeUrlError("invalid Content-Length header") from None
                    if declared < 0 or declared > max_bytes:
                        raise UnsafeUrlError(
                            f"response exceeds maximum allowed size ({max_bytes} bytes)"
                        )
                chunks: list[bytes] = []
                total = 0
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise UnsafeUrlError("request timed out while reading response")
                    if conn.sock is not None:
                        conn.sock.settimeout(remaining)
                    chunk = response.read(min(_READ_CHUNK_BYTES, max_bytes + 1 - total))
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise UnsafeUrlError(
                            f"response exceeds maximum allowed size ({max_bytes} bytes)"
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
            except (http.client.HTTPException, TimeoutError, OSError) as exc:
                raise UnsafeUrlError(f"HTTP read failed: {exc}") from None
            finally:
                conn.close()
        except UnsafeUrlError:
            raise
    raise UnsafeUrlError(f"could not connect to endpoint: {last_error}")


def _normalize_token(text: str) -> str:
    return re.sub(r"[\s\-/:]+", "_", text.strip().lower())


def _is_forbidden_label(text: str) -> bool:
    token = _normalize_token(text)
    if token in _FORBIDDEN_TOKENS:
        return True
    return any(marker in token for marker in _FORBIDDEN_SUBSTRINGS)


def assert_public_arena_record(
    record: Mapping[str, object],
    *,
    context: str = "record",
    _depth: int = 0,
) -> None:
    """Fail-closed Gym/held-out/non-public/quarantined firewall over a JSON object."""
    if _depth > _MAX_FIREWALL_DEPTH:
        raise FirewallViolationError(f"{context}: nesting depth exceeds firewall limit")

    for raw_key, value in record.items():
        key = _normalize_token(raw_key)
        if key in _FORBIDDEN_TRUE_FLAGS:
            if value is not False:
                raise FirewallViolationError(
                    f"{context}: refusing restricted flag {raw_key!r}={value!r}"
                )
            continue
        if key in _REQUIRED_TRUE_FLAGS:
            if value is not True:
                raise FirewallViolationError(
                    f"{context}: refusing non-public row ({raw_key!r}={value!r})"
                )
            continue
        if key in _SPLIT_KEYS:
            if not isinstance(value, str) or _normalize_token(value) not in _ALLOWED_PUBLIC_SPLITS:
                raise FirewallViolationError(
                    f"{context}: refusing non-public split {raw_key!r}={value!r}"
                )
            continue
        if key in _VISIBILITY_KEYS:
            if (
                not isinstance(value, str)
                or _normalize_token(value) not in _ALLOWED_PUBLIC_VISIBILITIES
            ):
                raise FirewallViolationError(
                    f"{context}: refusing non-public visibility {raw_key!r}={value!r}"
                )
            continue
        if key in _STATUS_KEYS:
            if not isinstance(value, str) or _is_forbidden_label(value):
                raise FirewallViolationError(
                    f"{context}: refusing restricted status/track {raw_key!r}={value!r}"
                )
            continue
        if key in _TAG_LIST_KEYS:
            if not isinstance(value, list | tuple):
                raise FirewallViolationError(f"{context}: {raw_key!r} must be a list of strings")
            seq = cast("list[object] | tuple[object, ...]", value)
            for item in seq:
                if not isinstance(item, str) or _is_forbidden_label(item):
                    raise FirewallViolationError(
                        f"{context}: refusing restricted tag {item!r} in {raw_key!r}"
                    )
            continue
        if key in _ID_KEYS and isinstance(value, str):
            norm = _normalize_token(value)
            if norm.startswith("gym_") or norm == "gym" or _is_forbidden_label(value):
                raise FirewallViolationError(
                    f"{context}: refusing restricted identifier {raw_key!r}={value!r}"
                )

        if isinstance(value, Mapping):
            assert_public_arena_record(
                cast("Mapping[str, object]", value),
                context=f"{context}.{raw_key}",
                _depth=_depth + 1,
            )
        elif isinstance(value, list | tuple):
            seq = cast("list[object] | tuple[object, ...]", value)
            for index, item in enumerate(seq):
                if isinstance(item, Mapping):
                    assert_public_arena_record(
                        cast("Mapping[str, object]", item),
                        context=f"{context}.{raw_key}[{index}]",
                        _depth=_depth + 1,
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


def load_arena_status(
    *,
    snapshot: Path | None = None,
    url: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = MAX_PAYLOAD_BYTES,
) -> ArenaStatus:
    """Load and validate an Arena status document from a local snapshot or read-only URL."""
    text, source_kind = _read_source_text(
        snapshot=snapshot, url=url, timeout=timeout, max_bytes=max_bytes
    )
    parsed = _loads_strict(text)
    if not isinstance(parsed, Mapping):
        raise JoinCliError("status payload must be a JSON object")
    obj = cast("Mapping[str, object]", parsed)
    assert_public_arena_record(obj, context="status")

    raw_hill = _resolve_aliased_field(obj, ("hill_id", "problem_id"), "hill_id", required=True)
    hill_id = _require_nonempty_printable(raw_hill, "hill_id")

    raw_lock = _resolve_aliased_field(
        obj,
        ("pack_lock_sha256", "lock_sha256", "pack_sha256"),
        "pack_lock_sha256",
        required=True,
    )
    if not isinstance(raw_lock, str):
        raise JoinCliError("pack_lock_sha256 must be a 64-character lowercase hex string")
    if not _HEX64_RE.fullmatch(raw_lock):
        raise JoinCliError("pack_lock_sha256 must be a 64-character lowercase hex string")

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


def _parse_receipt_collection(text: str) -> list[Mapping[str, object]]:
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        parsed = _loads_strict(stripped)
        if not isinstance(parsed, list):
            raise JoinCliError("receipts JSON array is invalid")
        items = cast("list[object]", parsed)
        out: list[Mapping[str, object]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise JoinCliError(f"receipts[{idx}] must be a JSON object")
            out.append(cast("Mapping[str, object]", item))
        return out

    # Try single JSON object first (e.g. {"receipts": [...]} or a single-line JSONL object).
    try:
        single = _loads_strict(stripped)
    except JoinCliError:
        single = None
    if isinstance(single, Mapping):
        obj = cast("Mapping[str, object]", single)
        assert_public_arena_record(obj, context="receipts_envelope")
        if "receipts" in obj:
            raw_list = obj["receipts"]
            if not isinstance(raw_list, list):
                raise JoinCliError("'receipts' field must be a JSON array")
            items = cast("list[object]", raw_list)
            out = []
            for idx, item in enumerate(items):
                if not isinstance(item, Mapping):
                    raise JoinCliError(f"receipts[{idx}] must be a JSON object")
                out.append(cast("Mapping[str, object]", item))
            return out
        return [obj]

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
    return rows


def _parse_verified_receipt_row(row: Mapping[str, object], index: int) -> ArenaReceiptSummary:
    ctx = f"receipt[{index}]"
    assert_public_arena_record(row, context=ctx)

    payload: Mapping[str, object]
    if "receipt" in row and isinstance(row["receipt"], Mapping):
        payload = cast("Mapping[str, object]", row["receipt"])
    else:
        payload = row

    # Detect full VerificationReceipt payloads and validate strictly including content ID.
    is_full_receipt = all(
        field in payload
        for field in (
            "sandbox_kind",
            "environment_digest",
            "replayed_from_base_sha",
            "stdout_sha256",
            "stderr_sha256",
        )
    )
    if is_full_receipt:
        receipt_body = {k: v for k, v in payload.items() if k not in _ENVELOPE_METADATA_KEYS}
        try:
            parsed = VerificationReceipt.model_validate(receipt_body)
        except ValidationError as exc:
            raise JoinCliError(f"{ctx}: invalid VerificationReceipt: {exc}") from None
        if not receipt_id_matches_content(parsed):
            raise JoinCliError(f"{ctx}: receipt_id does not match content hash")
        if (
            not parsed.security_acceptance
            or parsed.sandbox_kind is not SandboxKind.OPENSWARM_FIRECRACKER
        ):
            raise JoinCliError(f"{ctx}: receipt lacks Firecracker security_acceptance")
        if parsed.allow_unsandboxed_reason is not None:
            raise JoinCliError(f"{ctx}: unsandboxed receipt refused")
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

    # Compact verified Arena receipt summary row.
    raw_receipt_id = _require_nonempty_printable(payload.get("receipt_id"), f"{ctx}.receipt_id")
    if not _SAFE_RECEIPT_ID_RE.fullmatch(raw_receipt_id):
        raise JoinCliError(f"{ctx}.receipt_id has unsafe format")
    problem_id = _require_nonempty_printable(payload.get("problem_id"), f"{ctx}.problem_id")

    raw_verdict = _require_nonempty_printable(payload.get("verdict"), f"{ctx}.verdict")
    try:
        verdict = Verdict(raw_verdict)
    except ValueError:
        raise JoinCliError(f"{ctx}.verdict is not a valid Verdict: {raw_verdict!r}") from None

    if payload.get("security_acceptance") is not True:
        raise JoinCliError(f"{ctx}: receipt requires security_acceptance=true")
    if payload.get("allow_unsandboxed_reason") is not None:
        raise JoinCliError(f"{ctx}: unsandboxed receipt refused")
    if (
        "sandbox_kind" in payload
        and payload["sandbox_kind"] != SandboxKind.OPENSWARM_FIRECRACKER.value
    ):
        raise JoinCliError(f"{ctx}: receipt sandbox_kind must be openswarm_firecracker")

    raw_metric = payload.get("metric_value")
    metric_value: float | None = None
    if raw_metric is not None:
        metric_value = _require_finite_number(raw_metric, f"{ctx}.metric_value")
    elif verdict is Verdict.PASS:
        raise JoinCliError(f"{ctx}: verdict=pass requires numeric metric_value")

    attempt_id: str | None = None
    if payload.get("attempt_id") is not None:
        attempt_id = _require_nonempty_printable(payload["attempt_id"], f"{ctx}.attempt_id")

    patch_sha256: str | None = None
    if payload.get("patch_sha256") is not None:
        raw_patch = payload["patch_sha256"]
        if not isinstance(raw_patch, str) or not _HEX64_RE.fullmatch(raw_patch):
            raise JoinCliError(f"{ctx}.patch_sha256 must be 64 lowercase hex characters")
        patch_sha256 = raw_patch

    signer_pubkey_hex: str | None = None
    if payload.get("signer_pubkey_hex") is not None:
        raw_pk = payload["signer_pubkey_hex"]
        if not isinstance(raw_pk, str) or not _HEX64_RE.fullmatch(raw_pk):
            raise JoinCliError(f"{ctx}.signer_pubkey_hex must be 64 lowercase hex characters")
        signer_pubkey_hex = raw_pk

    verified_at: str | None = None
    if payload.get("verified_at") is not None:
        verified_at = _require_nonempty_printable(payload["verified_at"], f"{ctx}.verified_at")

    return ArenaReceiptSummary(
        receipt_id=raw_receipt_id,
        problem_id=problem_id,
        verdict=verdict.value,
        metric_value=metric_value,
        security_acceptance=True,
        attempt_id=attempt_id,
        patch_sha256=patch_sha256,
        signer_pubkey_hex=signer_pubkey_hex,
        verified_at=verified_at,
    )


def load_arena_receipts(
    *,
    snapshot: Path | None = None,
    url: str | None = None,
    problem_id: str | None = None,
    limit: int | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = MAX_PAYLOAD_BYTES,
) -> tuple[list[ArenaReceiptSummary], int]:
    """Load and firewall-check verified Arena receipts from a snapshot or read-only URL.

    Every row in the payload is validated through the Gym/held-out firewall BEFORE
    filtering by ``problem_id`` or applying ``limit``. Returns ``(shown_rows, total_matching)``.
    """
    if limit is not None and limit < 1:
        raise JoinCliError("limit must be >= 1")
    text, _ = _read_source_text(snapshot=snapshot, url=url, timeout=timeout, max_bytes=max_bytes)
    raw_rows = _parse_receipt_collection(text)
    verified_rows = [_parse_verified_receipt_row(row, idx) for idx, row in enumerate(raw_rows)]
    if problem_id is not None:
        verified_rows = [row for row in verified_rows if row.problem_id == problem_id]
    total_matching = len(verified_rows)
    shown = verified_rows[:limit] if limit is not None else verified_rows
    return shown, total_matching


def verify_receipt_file(
    receipt_path: Path,
    *,
    public_key_hex: str,
    expected_problem_id: str | None = None,
    expected_patch_sha256: str | None = None,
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
        "problem_id_pin": expected_problem_id is None,
        "patch_sha256_pin": expected_patch_sha256 is None,
    }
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
        raw_text = read_local_text(receipt_path, max_bytes=max_bytes)
        raw_obj = _loads_strict(raw_text)
        if not isinstance(raw_obj, Mapping):
            raise JoinCliError("receipt JSON must be an object")
        receipt = VerificationReceipt.model_validate(raw_obj)
    except (JoinCliError, ValidationError) as exc:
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

    checks["content_id_matches"] = receipt_id_matches_content(receipt)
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

    checks["pubkey_pinned"] = receipt.signer_pubkey_hex is not None and hmac.compare_digest(
        receipt.signer_pubkey_hex, pinned_key
    )
    if not checks["pubkey_pinned"]:
        errors.append("signer_pubkey_hex does not match pinned Witness public key")

    contract_sig_ok = verify_receipt_signature(
        receipt,
        trusted_pubkeys=(pinned_key,),
        expected_patch_sha256=pinned_patch,
        require_signed=True,
    )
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
        except ValueError:
            direct_ed25519_ok = False

    checks["ed25519_signature"] = contract_sig_ok and direct_ed25519_ok
    if not checks["ed25519_signature"]:
        errors.append("Ed25519 Witness receipt signature verification failed")

    if pinned_problem is not None:
        checks["problem_id_pin"] = hmac.compare_digest(receipt.problem_id, pinned_problem)
        if not checks["problem_id_pin"]:
            errors.append("receipt problem_id does not match expected --problem-id pin")

    if pinned_patch is not None:
        checks["patch_sha256_pin"] = receipt.patch_sha256 is not None and hmac.compare_digest(
            receipt.patch_sha256, pinned_patch
        )
        if not checks["patch_sha256_pin"]:
            errors.append("receipt patch_sha256 does not match expected --patch-sha256 pin")

    verified = all(checks.values()) and not errors
    return ReceiptVerificationResult(
        verified=verified,
        receipt_id=receipt.receipt_id,
        problem_id=receipt.problem_id,
        verdict=receipt.verdict.value,
        metric_value=receipt.metric_value,
        patch_sha256=receipt.patch_sha256,
        signer_pubkey_hex=receipt.signer_pubkey_hex,
        security_acceptance=receipt.security_acceptance,
        checks=checks,
        errors=tuple(errors),
    )


def _write_json(payload: Mapping[str, object]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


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
    status_parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="HTTP timeout in seconds"
    )
    status_parser.add_argument("--json", action="store_true", help="Emit JSON output")

    receipts_parser = subparsers.add_parser(
        "receipts",
        help="List verified public Arena receipts (refuses held-out/Gym/quarantined rows).",
    )
    receipts_source = receipts_parser.add_mutually_exclusive_group(required=True)
    receipts_source.add_argument(
        "--snapshot", type=Path, help="Local Arena receipts JSON or JSONL file"
    )
    receipts_source.add_argument("--url", help="Read-only HTTPS or loopback Arena receipts URL")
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
    verify_parser.add_argument("--json", action="store_true", help="Emit JSON output")

    return parser


def _cmd_status(args: argparse.Namespace) -> int:
    try:
        status = load_arena_status(
            snapshot=args.snapshot,
            url=args.url,
            timeout=args.timeout,
        )
    except JoinCliError as exc:
        if args.json:
            _write_json({"error": str(exc), "ok": False})
        else:
            sys.stderr.write(f"error: {exc}\n")
        return 1

    if args.json:
        _write_json({"ok": True, **status.to_dict()})
    else:
        score_text = (
            "none" if status.active_frontier_score is None else f"{status.active_frontier_score:g}"
        )
        sys.stdout.write(
            f"hill_id: {status.hill_id}\n"
            f"pack_lock_sha256: {status.pack_lock_sha256}\n"
            f"active_frontier_score: {score_text}\n"
            f"verified_receipt_count: {status.verified_receipt_count}\n"
        )
    return 0


def _cmd_receipts(args: argparse.Namespace) -> int:
    try:
        shown, total_matching = load_arena_receipts(
            snapshot=args.snapshot,
            url=args.url,
            problem_id=args.problem_id,
            limit=args.limit,
            timeout=args.timeout,
        )
    except JoinCliError as exc:
        if args.json:
            _write_json({"error": str(exc), "ok": False})
        else:
            sys.stderr.write(f"error: {exc}\n")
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
        if args.public_key is not None:
            key_hex = str(args.public_key)
        else:
            key_hex = read_local_text(args.public_key_file, max_bytes=1024).strip()
    except JoinCliError as exc:
        if args.json:
            _write_json({"errors": [str(exc)], "verified": False})
        else:
            sys.stderr.write(f"FAIL: {exc}\n")
        return 1

    result = verify_receipt_file(
        args.receipt,
        public_key_hex=key_hex,
        expected_problem_id=args.problem_id,
        expected_patch_sha256=args.patch_sha256,
    )
    if args.json:
        _write_json(result.to_dict())
    elif result.verified:
        metric_text = "none" if result.metric_value is None else f"{result.metric_value:g}"
        sys.stdout.write(
            f"PASS receipt_id={result.receipt_id} problem_id={result.problem_id} "
            f"verdict={result.verdict} metric={metric_text} signer={result.signer_pubkey_hex}\n"
        )
    else:
        detail = "; ".join(result.errors) if result.errors else "verification failed"
        sys.stderr.write(f"FAIL: {detail}\n")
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
