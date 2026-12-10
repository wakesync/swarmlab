"""Bounded viewport thumbnail event contract for Arena #4 OSINT microVMs.

Headless Chromium microVMs emit periodic low-resolution viewport thumbnails as
``arena.signal`` events. This module enforces fail-closed validation on MIME
types, magic header bytes, byte size caps, SHA-256 integrity digests, viewport
dimensions, and URL sanitization (blocking userinfo and redacting/rejecting
credential-bearing query parameters).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "ALLOWED_THUMBNAIL_MIME_TYPES",
    "DEFAULT_MAX_THUMBNAIL_BYTES",
    "DEFAULT_MAX_THUMBNAIL_HEIGHT",
    "DEFAULT_MAX_THUMBNAIL_WIDTH",
    "REDACTED_VALUE",
    "ThumbnailMimeType",
    "ValidatedThumbnail",
    "ViewportThumbnailEvent",
    "ViewportValidationError",
    "has_url_secrets",
    "sanitize_url",
    "scrub_secret_text",
    "validate_thumbnail_payload",
]

type ThumbnailMimeType = Literal["image/webp", "image/jpeg", "image/png"]

ALLOWED_THUMBNAIL_MIME_TYPES: frozenset[str] = frozenset({"image/webp", "image/jpeg", "image/png"})
DEFAULT_MAX_THUMBNAIL_BYTES = 65_536
DEFAULT_MAX_THUMBNAIL_WIDTH = 640
DEFAULT_MAX_THUMBNAIL_HEIGHT = 480
REDACTED_VALUE = "REDACTED"

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"

_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth",
        "auth_token",
        "authorization",
        "aws_secret_access_key",
        "aws_session_token",
        "bearer",
        "client_secret",
        "cookie",
        "credential",
        "credentials",
        "id_token",
        "jwt",
        "key",
        "passwd",
        "password",
        "private_key",
        "pwd",
        "refresh_token",
        "secret",
        "session",
        "session_id",
        "sid",
        "sig",
        "signature",
        "token",
        "x_amz_credential",
        "x_amz_security_token",
        "x_amz_signature",
        "x_api_key",
    }
)

_SECRET_VALUE_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._~+/=-]{8,}"
    r"|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r"|sk"
    + r"-(?:ant-|proj-|[A-Za-z0-9]{16,})"
    + r"|gh"
    + r"[pousr]_[A-Za-z0-9]{12,}"
    + r"|github"
    + r"_pat_[A-Za-z0-9_]{12,}"
    + r"|xox"
    + r"[abprs]-[A-Za-z0-9-]{10,}"
    + r"|AI"
    + r"za[0-9A-Za-z_-]{20,}"
    + r"|AK"
    + r"IA[0-9A-Z]{16}"
    + r"|-----BEGIN "
    + r"(?:[A-Z0-9]+ )*PRIVATE KEY-----)",
    re.IGNORECASE,
)

_KEY_VALUE_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|"
    r"client[_-]?secret|private[_-]?key|password|passwd|secret|token)"
    r"(\s*[:=]\s*)([^\s&;,\"']+)"
)


class ViewportValidationError(ValueError):
    """Raised when a viewport thumbnail payload or URL violates bounds or safety rules."""


@dataclass(frozen=True, slots=True)
class ValidatedThumbnail:
    """Verified metadata returned by :func:`validate_thumbnail_payload`."""

    mime_type: ThumbnailMimeType
    byte_length: int
    payload_sha256: str


def _normalize_query_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _is_sensitive_query_param(key: str, value: str) -> bool:
    if _normalize_query_key(key) in _SENSITIVE_QUERY_KEYS:
        return True
    return bool(_SECRET_VALUE_RE.search(value))


def has_url_secrets(url: str) -> bool:
    """Return True if ``url`` contains userinfo or unredacted sensitive query parameters."""
    parsed = urlsplit(url)
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return True
    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        if _is_sensitive_query_param(key, value) and value and value != REDACTED_VALUE:
            return True
    return False


def sanitize_url(url: str, *, reject_query_secrets: bool = False) -> str:
    """Validate and sanitize an HTTP/HTTPS URL for viewport and evidence graph emission.

    Always fails closed on non-HTTP(S) schemes, missing hostnames, control
    characters, and embedded userinfo. Sensitive query parameter values are
    either redacted to ``REDACTED`` (default) or rejected when
    ``reject_query_secrets=True``.
    """
    if not url or len(url) > 4096:
        raise ViewportValidationError("URL must be non-empty and <= 4096 characters")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise ViewportValidationError("URL contains forbidden whitespace or control characters")

    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ViewportValidationError(f"unsupported URL scheme: {scheme!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ViewportValidationError("embedded URL userinfo is forbidden")
    if not parsed.hostname:
        raise ViewportValidationError("URL is missing hostname")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ViewportValidationError(f"invalid URL port: {exc}") from exc

    host = parsed.hostname.lower()
    is_ipv6 = ":" in host
    formatted_host = f"[{host}]" if is_ipv6 else host
    default_port = 80 if scheme == "http" else 443
    netloc = (
        formatted_host if (port is None or port == default_port) else f"{formatted_host}:{port}"
    )

    clean_pairs: list[tuple[str, str]] = []
    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        if _is_sensitive_query_param(key, value):
            if reject_query_secrets and value and value != REDACTED_VALUE:
                raise ViewportValidationError(
                    f"URL query parameter {key!r} contains unredacted secret material"
                )
            clean_pairs.append((key, REDACTED_VALUE if value else ""))
        else:
            clean_pairs.append((key, value))

    sanitized_query = urlencode(clean_pairs, doseq=True)
    path = parsed.path or "/"
    return urlunsplit((scheme, netloc, path, sanitized_query, ""))


def scrub_secret_text(text: str) -> str:
    """Scrub high-confidence credentials and secret key-value pairs from free text."""
    redacted = _SECRET_VALUE_RE.sub(REDACTED_VALUE, text)
    return _KEY_VALUE_SECRET_RE.sub(rf"\1\2{REDACTED_VALUE}", redacted)


def _matches_magic_bytes(payload: bytes, mime_type: ThumbnailMimeType) -> bool:
    if mime_type == "image/png":
        return len(payload) >= len(_PNG_MAGIC) and payload.startswith(_PNG_MAGIC)
    if mime_type == "image/jpeg":
        return len(payload) >= len(_JPEG_MAGIC) and payload.startswith(_JPEG_MAGIC)
    return len(payload) >= 12 and payload[:4] == b"RIFF" and payload[8:12] == b"WEBP"


def _coerce_mime_type(mime_type: str) -> ThumbnailMimeType:
    normalized = mime_type.strip().lower()
    if normalized == "image/webp":
        return "image/webp"
    if normalized == "image/jpeg":
        return "image/jpeg"
    if normalized == "image/png":
        return "image/png"
    raise ViewportValidationError(
        f"unsupported thumbnail MIME type {mime_type!r}; "
        f"allowed: {sorted(ALLOWED_THUMBNAIL_MIME_TYPES)}"
    )


def validate_thumbnail_payload(
    payload: bytes,
    *,
    mime_type: str,
    expected_sha256: str | None = None,
    max_bytes: int = DEFAULT_MAX_THUMBNAIL_BYTES,
) -> ValidatedThumbnail:
    """Validate thumbnail bytes against MIME type, magic header, size cap, and SHA-256."""
    if max_bytes < 1:
        raise ViewportValidationError("max_bytes must be >= 1")
    typed_mime = _coerce_mime_type(mime_type)
    if not payload:
        raise ViewportValidationError("thumbnail payload must not be empty")
    if len(payload) > max_bytes:
        raise ViewportValidationError(
            f"thumbnail payload size {len(payload)} bytes exceeds cap {max_bytes} bytes"
        )
    if not _matches_magic_bytes(payload, typed_mime):
        raise ViewportValidationError(
            f"thumbnail magic header bytes do not match declared MIME type {typed_mime!r}"
        )

    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None:
        normalized_expected = expected_sha256.strip().lower()
        if normalized_expected != digest:
            raise ViewportValidationError(
                f"thumbnail SHA-256 mismatch: expected {normalized_expected}, got {digest}"
            )

    return ValidatedThumbnail(
        mime_type=typed_mime,
        byte_length=len(payload),
        payload_sha256=digest,
    )


class ViewportThumbnailEvent(BaseModel):
    """Bounded ``arena.signal`` viewport thumbnail emitted by a Chromium microVM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1, max_length=128)
    agent_id: str = Field(min_length=1, max_length=128)
    vm_id: str = Field(min_length=1, max_length=128)
    ts_ms: int = Field(ge=0)
    page_url: str = Field(min_length=1, max_length=4096)
    mime_type: ThumbnailMimeType
    width: int = Field(ge=1, le=DEFAULT_MAX_THUMBNAIL_WIDTH)
    height: int = Field(ge=1, le=DEFAULT_MAX_THUMBNAIL_HEIGHT)
    byte_length: int = Field(ge=1, le=DEFAULT_MAX_THUMBNAIL_BYTES)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_b64: str = Field(min_length=1)
    receipt_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _verify_integrity(self) -> ViewportThumbnailEvent:
        sanitize_url(self.page_url, reject_query_secrets=True)
        try:
            raw = base64.b64decode(self.payload_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ViewportValidationError(f"invalid base64 payload: {exc}") from exc
        validated = validate_thumbnail_payload(
            raw,
            mime_type=self.mime_type,
            expected_sha256=self.payload_sha256,
            max_bytes=DEFAULT_MAX_THUMBNAIL_BYTES,
        )
        if validated.byte_length != self.byte_length:
            raise ViewportValidationError(
                f"byte_length {self.byte_length} does not match decoded payload "
                f"length {validated.byte_length}"
            )
        return self

    @classmethod
    def from_payload(
        cls,
        *,
        run_id: str,
        agent_id: str,
        vm_id: str,
        ts_ms: int,
        page_url: str,
        mime_type: str,
        payload: bytes,
        width: int,
        height: int,
        receipt_id: str | None = None,
        max_bytes: int = DEFAULT_MAX_THUMBNAIL_BYTES,
        max_width: int = DEFAULT_MAX_THUMBNAIL_WIDTH,
        max_height: int = DEFAULT_MAX_THUMBNAIL_HEIGHT,
        redact_query_secrets: bool = True,
    ) -> ViewportThumbnailEvent:
        """Construct a validated :class:`ViewportThumbnailEvent` from raw image bytes."""
        if width < 1 or width > min(max_width, DEFAULT_MAX_THUMBNAIL_WIDTH):
            raise ViewportValidationError(
                f"thumbnail width {width} outside allowed range 1..{min(max_width, DEFAULT_MAX_THUMBNAIL_WIDTH)}"
            )
        if height < 1 or height > min(max_height, DEFAULT_MAX_THUMBNAIL_HEIGHT):
            raise ViewportValidationError(
                f"thumbnail height {height} outside allowed range 1..{min(max_height, DEFAULT_MAX_THUMBNAIL_HEIGHT)}"
            )
        effective_max_bytes = min(max_bytes, DEFAULT_MAX_THUMBNAIL_BYTES)
        validated = validate_thumbnail_payload(
            payload,
            mime_type=mime_type,
            max_bytes=effective_max_bytes,
        )
        clean_url = sanitize_url(page_url, reject_query_secrets=not redact_query_secrets)
        encoded = base64.b64encode(payload).decode("ascii")
        return cls(
            run_id=run_id,
            agent_id=agent_id,
            vm_id=vm_id,
            ts_ms=ts_ms,
            page_url=clean_url,
            mime_type=validated.mime_type,
            width=width,
            height=height,
            byte_length=validated.byte_length,
            payload_sha256=validated.payload_sha256,
            payload_b64=encoded,
            receipt_id=receipt_id,
        )

    def to_arena_signal_payload(self) -> dict[str, object]:
        """Render this thumbnail as a canonical ``arena.signal`` event payload."""
        payload: dict[str, object] = {
            "signal_type": "osint.viewport_thumbnail",
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "vm_id": self.vm_id,
            "ts_ms": self.ts_ms,
            "page_url": self.page_url,
            "mime_type": self.mime_type,
            "width": self.width,
            "height": self.height,
            "byte_length": self.byte_length,
            "payload_sha256": self.payload_sha256,
            "payload_b64": self.payload_b64,
        }
        if self.receipt_id is not None:
            payload["receipt_id"] = self.receipt_id
        return payload
