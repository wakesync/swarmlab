"""Bounded viewport thumbnail event contract for Arena #4 OSINT microVMs.

Headless Chromium microVMs emit periodic low-resolution viewport thumbnails as
``arena.signal`` events. This module enforces fail-closed validation on MIME
types, encoded base64 length, static image container structure and intrinsic
coded dimensions (PNG including APNG animation rejection, JPEG, and WebP
including ``VP8X`` canvas-vs-coded frame agreement and animation rejection),
byte size caps (<= 64 KiB), SHA-256 integrity digests, trusted projection
provenance, safe public identifier projection (``pub:<kind>:<24-hex>``), and
origin-only public URL projection (``scheme://host[:port]``, stripping all
path segments, queries, fragments, and rejecting userinfo).

Note on downstream decoding: validating container headers and intrinsic coded
dimensions here bounds worst-case pixel allocations (640x480), and consumers
decoding thumbnails must still enforce decoded pixel/frame budgets.

Note on free-text redaction: :func:`scrub_secret_text` is a best-effort hygiene
filter for known secret formats in free text and is NOT a confidentiality
guarantee; sensitive material must be kept out of free text upstream.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
import struct
import zlib
from dataclasses import dataclass
from typing import Literal
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from swarmlab.adapters.osint._provenance import (
    ProvenanceError,
    ProvenanceSeal,
    issue_provenance_seal,
    trusted_projection_context,
    validate_sha256_hex,
    verify_provenance_seal,
)
from swarmlab.adapters.osint.egress_proxy import ProxyReceiptLog, ReceiptLogTamperedError

__all__ = [
    "ALLOWED_THUMBNAIL_MIME_TYPES",
    "DEFAULT_MAX_THUMBNAIL_BYTES",
    "DEFAULT_MAX_THUMBNAIL_HEIGHT",
    "DEFAULT_MAX_THUMBNAIL_WIDTH",
    "MAX_THUMBNAIL_B64_LENGTH",
    "PUBLIC_ID_DOMAIN",
    "REDACTED_VALUE",
    "PublicIdKind",
    "ThumbnailMimeType",
    "ValidatedThumbnail",
    "ViewportThumbnailEvent",
    "ViewportValidationError",
    "compute_url_sha256",
    "has_url_secrets",
    "project_public_id",
    "sanitize_url",
    "scrub_secret_text",
    "validate_opaque_identifier",
    "validate_public_id",
    "validate_thumbnail_payload",
]

type ThumbnailMimeType = Literal["image/webp", "image/jpeg", "image/png"]
type PublicIdKind = Literal["run", "agent", "vm", "claim", "topic", "cohort"]

ALLOWED_THUMBNAIL_MIME_TYPES: frozenset[str] = frozenset({"image/webp", "image/jpeg", "image/png"})
DEFAULT_MAX_THUMBNAIL_BYTES = 65_536
DEFAULT_MAX_THUMBNAIL_WIDTH = 640
DEFAULT_MAX_THUMBNAIL_HEIGHT = 480
MAX_THUMBNAIL_B64_LENGTH = ((DEFAULT_MAX_THUMBNAIL_BYTES + 2) // 3) * 4
PUBLIC_ID_DOMAIN = "swarmlab:osint-public-id:v1"
REDACTED_VALUE = "REDACTED"

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_PNG_ANIMATION_CHUNKS: frozenset[bytes] = frozenset({b"acTL", b"fcTL", b"fdAT"})
_JPEG_MAGIC = b"\xff\xd8\xff"
_B64_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")
_SAFE_OPAQUE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_PUBLIC_ID_PATTERNS: dict[PublicIdKind, re.Pattern[str]] = {
    "run": re.compile(r"^pub:run:[0-9a-f]{24}$"),
    "agent": re.compile(r"^pub:agent:[0-9a-f]{24}$"),
    "vm": re.compile(r"^pub:vm:[0-9a-f]{24}$"),
    "claim": re.compile(r"^pub:claim:[0-9a-f]{24}$"),
    "topic": re.compile(r"^pub:topic:[0-9a-f]{24}$"),
    "cohort": re.compile(r"^pub:cohort:[0-9a-f]{24}$"),
}

_PNG_VALID_BIT_DEPTHS: dict[int, frozenset[int]] = {
    0: frozenset({1, 2, 4, 8, 16}),
    2: frozenset({8, 16}),
    3: frozenset({1, 2, 4, 8}),
    4: frozenset({8, 16}),
    6: frozenset({8, 16}),
}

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
    """Raised when a viewport thumbnail payload, identifier, or URL violates safety rules."""


@dataclass(frozen=True, slots=True)
class ValidatedThumbnail:
    """Verified metadata returned by :func:`validate_thumbnail_payload`."""

    mime_type: ThumbnailMimeType
    byte_length: int
    payload_sha256: str
    width: int
    height: int


def _require_strict_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ViewportValidationError(
            f"{field_name} must be a strict integer, not {type(value).__name__}"
        )
    return value


def validate_opaque_identifier(value: object, *, field_name: str = "identifier") -> str:
    """Validate that ``value`` is a safe opaque identifier without whitespace or secret patterns."""
    if not isinstance(value, str):
        raise ViewportValidationError(f"{field_name} must be a string")
    if not _SAFE_OPAQUE_ID_RE.fullmatch(value):
        raise ViewportValidationError(
            f"{field_name} must be a safe opaque identifier matching [A-Za-z0-9][A-Za-z0-9._:-]{{0,127}}"
        )
    if _SECRET_VALUE_RE.search(value) is not None:
        raise ViewportValidationError(f"{field_name} contains forbidden secret-like material")
    return value


def project_public_id(kind: PublicIdKind, raw_id: str) -> str:
    """Deterministically project a validated internal identifier into a safe public ID.

    Always hashes ``raw_id`` under a domain-separated SHA-256 prefix so raw
    agent-supplied identifiers can never appear in public export artifacts.
    """
    checked = validate_opaque_identifier(raw_id, field_name=f"{kind}_id")
    digest = hashlib.sha256(f"{PUBLIC_ID_DOMAIN}\0{kind}\0{checked}".encode()).hexdigest()[:24]
    return f"pub:{kind}:{digest}"


def validate_public_id(value: object, *, kind: PublicIdKind) -> str:
    """Enforce that ``value`` is a projected closed public identifier of ``kind``."""
    if not isinstance(value, str):
        raise ViewportValidationError(f"{kind}_id must be a projected public identifier string")
    if _PUBLIC_ID_PATTERNS[kind].fullmatch(value) is None:
        raise ViewportValidationError(
            f"{kind}_id must be a projected public identifier matching pub:{kind}:<24-hex>"
        )
    return value


def compute_url_sha256(url: str) -> str:
    """Return a canonical SHA-256 digest for a validated HTTP(S) URL without userinfo."""
    # Validate syntax, scheme, host, port, and absence of userinfo before hashing.
    sanitize_url(url, reject_query_secrets=False, reject_query_or_fragment=False)
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def _normalize_query_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _is_sensitive_query_param(key: str, value: str) -> bool:
    if _normalize_query_key(key) in _SENSITIVE_QUERY_KEYS:
        return True
    return bool(_SECRET_VALUE_RE.search(value))


def _is_sensitive_path_segment(segment: str) -> bool:
    if not segment or segment == REDACTED_VALUE:
        return False
    return bool(_SECRET_VALUE_RE.search(segment) or _KEY_VALUE_SECRET_RE.search(segment))


def has_url_secrets(url: str) -> bool:
    """Return True if ``url`` contains userinfo, secret query params, or secret path/fragment text."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return True
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return True
    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        if _is_sensitive_query_param(key, value) and value and value != REDACTED_VALUE:
            return True
    for segment in parsed.path.split("/"):
        if _is_sensitive_path_segment(segment):
            return True
    return bool(
        parsed.fragment
        and (
            _SECRET_VALUE_RE.search(parsed.fragment) or _KEY_VALUE_SECRET_RE.search(parsed.fragment)
        )
    )


def _validate_authority_port(netloc: str) -> None:
    if netloc.startswith("["):
        close_idx = netloc.find("]")
        if close_idx == -1:
            raise ViewportValidationError("malformed IPv6 URL authority")
        rest = netloc[close_idx + 1 :]
        if rest and (
            not rest.startswith(":")
            or len(rest) == 1
            or not rest[1:].isascii()
            or not rest[1:].isdigit()
        ):
            raise ViewportValidationError("malformed URL port")
        return
    if ":" in netloc:
        host_part, sep, port_part = netloc.rpartition(":")
        if (
            not host_part
            or not sep
            or not port_part
            or not port_part.isascii()
            or not port_part.isdigit()
        ):
            raise ViewportValidationError("malformed URL port")


def sanitize_url(
    url: str,
    *,
    reject_query_secrets: bool = False,
    reject_query_or_fragment: bool = False,
    reject_non_origin: bool = False,
) -> str:
    """Enforce the single HTTP(S)-only origin projection for public viewport and evidence export.

    Always fails closed on non-HTTP(S) schemes, missing hostnames, malformed
    authorities/ports, control characters, and embedded userinfo. Projects to
    origin-only (``scheme://host[:port]``), stripping ALL path segments, query
    strings, and fragments so unreviewed URL paths or query/fragment tokens can
    never leak across public serialization boundaries. When
    ``reject_non_origin=True``, any non-empty path segment, query, or fragment
    is rejected fail-closed instead of silently stripped.
    """
    if not url or len(url) > 4096:
        raise ViewportValidationError("URL must be non-empty and <= 4096 characters")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise ViewportValidationError("URL contains forbidden whitespace or control characters")

    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise ViewportValidationError(f"malformed URL: {exc}") from exc

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ViewportValidationError(f"unsupported URL scheme: {scheme!r}")
    if not parsed.netloc:
        raise ViewportValidationError("URL is missing hostname")
    if "\\" in parsed.netloc:
        raise ViewportValidationError("URL authority contains forbidden backslash")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ViewportValidationError("embedded URL userinfo is forbidden")

    _validate_authority_port(parsed.netloc)

    try:
        raw_host = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ViewportValidationError(f"invalid URL authority or port: {exc}") from exc

    if not raw_host:
        raise ViewportValidationError("URL is missing hostname")
    host = raw_host.lower()
    if "%" in host:
        raise ViewportValidationError("scoped IPv6 zone identifiers are forbidden")
    if port is not None and (port < 1 or port > 65535):
        raise ViewportValidationError(f"invalid URL port: {port}")

    if reject_query_or_fragment and (parsed.query or parsed.fragment or "?" in url or "#" in url):
        raise ViewportValidationError("URL query string and fragment are forbidden")
    if reject_non_origin and (
        parsed.path not in ("", "/") or parsed.query or parsed.fragment or "?" in url or "#" in url
    ):
        raise ViewportValidationError(
            "public URL must be origin-only (scheme://host[:port]) without path segments"
        )
    if reject_query_secrets and has_url_secrets(url):
        raise ViewportValidationError("URL contains unredacted secret material")

    is_ipv6 = ":" in host
    formatted_host = f"[{host}]" if is_ipv6 else host
    default_port = 80 if scheme == "http" else 443
    netloc = (
        formatted_host if (port is None or port == default_port) else f"{formatted_host}:{port}"
    )
    return urlunsplit((scheme, netloc, "", "", ""))


def scrub_secret_text(text: str) -> str:
    """Best-effort hygiene filter scrubbing known secret patterns from free text.

    This is explicitly best-effort hygiene, NOT a confidentiality guarantee;
    callers must prevent sensitive secrets from entering free-text fields.
    """
    redacted = _SECRET_VALUE_RE.sub(REDACTED_VALUE, text)
    return _KEY_VALUE_SECRET_RE.sub(rf"\1\2{REDACTED_VALUE}", redacted)


def _matches_magic_bytes(payload: bytes, mime_type: ThumbnailMimeType) -> bool:
    if mime_type == "image/png":
        return len(payload) >= len(_PNG_MAGIC) and payload.startswith(_PNG_MAGIC)
    if mime_type == "image/jpeg":
        return len(payload) >= len(_JPEG_MAGIC) and payload.startswith(_JPEG_MAGIC)
    return len(payload) >= 12 and payload[:4] == b"RIFF" and payload[8:12] == b"WEBP"


def _parse_png_dimensions(payload: bytes) -> tuple[int, int]:
    if len(payload) < 8 + 25 + 12 or not payload.startswith(_PNG_MAGIC):
        raise ViewportValidationError("truncated or invalid PNG structure")
    offset = 8
    chunk_index = 0
    width: int | None = None
    height: int | None = None
    has_idat = False
    seen_iend = False

    while offset < len(payload):
        if offset + 12 > len(payload):
            raise ViewportValidationError("truncated PNG chunk header")
        chunk_len = struct.unpack(">I", payload[offset : offset + 4])[0]
        chunk_type = payload[offset + 4 : offset + 8]
        if not all((65 <= byte <= 90) or (97 <= byte <= 122) for byte in chunk_type):
            raise ViewportValidationError("invalid PNG chunk type")
        data_start = offset + 8
        data_end = data_start + chunk_len
        crc_end = data_end + 4
        if crc_end > len(payload):
            raise ViewportValidationError("truncated PNG chunk data")
        chunk_data = payload[data_start:data_end]
        expected_crc = struct.unpack(">I", payload[data_end:crc_end])[0]
        actual_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ViewportValidationError(f"invalid PNG CRC in {chunk_type.decode('ascii')} chunk")

        if chunk_index == 0:
            if chunk_type != b"IHDR" or chunk_len != 13:
                raise ViewportValidationError("PNG must begin with a 13-byte IHDR chunk")
            (
                parsed_w,
                parsed_h,
                bit_depth,
                color_type,
                compression,
                filter_method,
                interlace,
            ) = struct.unpack(">IIBBBBB", chunk_data)
            if parsed_w < 1 or parsed_h < 1:
                raise ViewportValidationError("PNG IHDR dimensions must be >= 1")
            if compression != 0 or filter_method != 0 or interlace not in (0, 1):
                raise ViewportValidationError(
                    "invalid PNG IHDR compression/filter/interlace fields"
                )
            if bit_depth not in _PNG_VALID_BIT_DEPTHS.get(color_type, frozenset()):
                raise ViewportValidationError("invalid PNG IHDR color_type/bit_depth combination")
            width = parsed_w
            height = parsed_h
        elif chunk_type == b"IHDR":
            raise ViewportValidationError("duplicate PNG IHDR chunk")
        elif chunk_type in _PNG_ANIMATION_CHUNKS:
            raise ViewportValidationError(
                f"animated PNG (APNG) chunk {chunk_type.decode('ascii')!r} is not supported; "
                f"static single-frame thumbnails only"
            )
        elif chunk_type == b"IDAT":
            has_idat = True
        elif chunk_type == b"IEND":
            if chunk_len != 0:
                raise ViewportValidationError("PNG IEND chunk must have zero length")
            if crc_end != len(payload):
                raise ViewportValidationError("trailing bytes after PNG IEND chunk")
            seen_iend = True
            offset = crc_end
            break

        offset = crc_end
        chunk_index += 1

    if width is None or height is None or not has_idat or not seen_iend:
        raise ViewportValidationError("incomplete PNG image: missing IHDR, IDAT, or IEND")
    return width, height


def _parse_jpeg_dimensions(payload: bytes) -> tuple[int, int]:
    if len(payload) < 4 or not payload.startswith(_JPEG_MAGIC):
        raise ViewportValidationError("truncated or invalid JPEG structure")
    offset = 2
    dimensions: tuple[int, int] | None = None
    seen_dqt = False
    seen_sos = False
    seen_eoi = False

    while offset < len(payload):
        if payload[offset] != 0xFF:
            raise ViewportValidationError("malformed JPEG marker stream")
        while offset < len(payload) and payload[offset] == 0xFF:
            offset += 1
        if offset >= len(payload):
            raise ViewportValidationError("truncated JPEG marker")
        marker = payload[offset]
        offset += 1

        if marker == 0xD9:
            seen_eoi = True
            if offset != len(payload):
                raise ViewportValidationError("trailing bytes after JPEG EOI marker")
            break
        if marker == 0xD8:
            raise ViewportValidationError("unexpected nested JPEG SOI marker")
        if marker == 0x00:
            raise ViewportValidationError("invalid JPEG marker 0xFF00")
        if (0xD0 <= marker <= 0xD7) or marker == 0x01:
            continue

        if offset + 2 > len(payload):
            raise ViewportValidationError("truncated JPEG segment length")
        seg_len = struct.unpack(">H", payload[offset : offset + 2])[0]
        if seg_len < 2 or offset + seg_len > len(payload):
            raise ViewportValidationError("truncated JPEG segment payload")
        seg_data = payload[offset + 2 : offset + seg_len]
        offset += seg_len

        if marker == 0xDB:
            if len(seg_data) < 65:
                raise ViewportValidationError("truncated JPEG DQT quantization table")
            seen_dqt = True
        elif marker in (0xC0, 0xC1, 0xC2):
            if len(seg_data) < 6:
                raise ViewportValidationError("truncated JPEG SOF segment")
            precision = seg_data[0]
            parsed_h, parsed_w = struct.unpack(">HH", seg_data[1:5])
            components = seg_data[5]
            if (
                precision not in (8, 12)
                or components not in (1, 3, 4)
                or len(seg_data) != 6 + 3 * components
            ):
                raise ViewportValidationError("invalid JPEG SOF frame parameters")
            if parsed_w < 1 or parsed_h < 1:
                raise ViewportValidationError("JPEG SOF dimensions must be >= 1")
            if dimensions is not None:
                raise ViewportValidationError("duplicate JPEG SOF marker")
            dimensions = (parsed_w, parsed_h)
        elif marker == 0xDA:
            if dimensions is None:
                raise ViewportValidationError("JPEG SOS marker encountered before SOF")
            if len(seg_data) < 6:
                raise ViewportValidationError("truncated JPEG SOS segment")
            scan_components = seg_data[0]
            if scan_components not in (1, 3, 4) or len(seg_data) != 4 + 2 * scan_components:
                raise ViewportValidationError("invalid JPEG SOS component table")
            seen_sos = True
            scan_start = offset
            found_next_marker = False
            while offset < len(payload):
                if payload[offset] != 0xFF:
                    offset += 1
                    continue
                next_pos = offset + 1
                while next_pos < len(payload) and payload[next_pos] == 0xFF:
                    next_pos += 1
                if next_pos >= len(payload):
                    raise ViewportValidationError("truncated JPEG entropy-coded scan")
                next_marker = payload[next_pos]
                if next_marker == 0x00 or (0xD0 <= next_marker <= 0xD7):
                    offset = next_pos + 1
                    continue
                if offset == scan_start:
                    raise ViewportValidationError("empty JPEG entropy-coded scan data")
                offset = next_pos - 1
                found_next_marker = True
                break
            if not found_next_marker:
                raise ViewportValidationError("unterminated JPEG scan missing EOI marker")

    if dimensions is None or not seen_dqt or not seen_sos or not seen_eoi:
        raise ViewportValidationError("incomplete JPEG image: missing DQT, SOF, SOS, or EOI")
    return dimensions


def _parse_vp8_frame_dimensions(chunk_data: bytes) -> tuple[int, int]:
    """Validate a lossy VP8 keyframe bitstream header and return its coded dimensions."""
    if len(chunk_data) < 10:
        raise ViewportValidationError("truncated WebP VP8 bitstream chunk")
    if (chunk_data[0] & 1) != 0 or chunk_data[3:6] != b"\x9d\x01\x2a":
        raise ViewportValidationError("invalid WebP VP8 keyframe header")
    raw_w, raw_h = struct.unpack("<HH", chunk_data[6:10])
    width = raw_w & 0x3FFF
    height = raw_h & 0x3FFF
    if width < 1 or height < 1:
        raise ViewportValidationError("WebP VP8 coded dimensions must be >= 1")
    return width, height


def _parse_vp8l_frame_dimensions(chunk_data: bytes) -> tuple[int, int]:
    """Validate a lossless VP8L bitstream header and return its coded dimensions."""
    if len(chunk_data) < 5 or chunk_data[0] != 0x2F:
        raise ViewportValidationError("invalid WebP VP8L bitstream header")
    bits = struct.unpack("<I", chunk_data[1:5])[0]
    if ((bits >> 29) & 0x7) != 0:
        raise ViewportValidationError("invalid WebP VP8L bitstream version bits")
    width = (bits & 0x3FFF) + 1
    height = ((bits >> 14) & 0x3FFF) + 1
    if width < 1 or height < 1:
        raise ViewportValidationError("WebP VP8L coded dimensions must be >= 1")
    return width, height


def _parse_webp_dimensions(payload: bytes) -> tuple[int, int]:
    if len(payload) < 20 or payload[:4] != b"RIFF" or payload[8:12] != b"WEBP":
        raise ViewportValidationError("truncated or invalid WebP RIFF container")
    riff_size = struct.unpack("<I", payload[4:8])[0]
    if riff_size < 12 or 8 + riff_size != len(payload):
        raise ViewportValidationError(
            f"WebP RIFF size mismatch: header declares {8 + riff_size} bytes, got {len(payload)}"
        )

    offset = 12
    first_fourcc: bytes | None = None
    canvas_dims: tuple[int, int] | None = None
    coded_dims: tuple[int, int] | None = None
    is_vp8x = False

    while offset < len(payload):
        if offset + 8 > len(payload):
            raise ViewportValidationError("truncated WebP chunk header")
        fourcc = payload[offset : offset + 4]
        chunk_size = struct.unpack("<I", payload[offset + 4 : offset + 8])[0]
        data_start = offset + 8
        data_end = data_start + chunk_size
        padded_end = data_end + (chunk_size & 1)
        if data_end > len(payload) or padded_end > len(payload):
            raise ViewportValidationError("truncated WebP chunk payload")
        if (chunk_size & 1) and payload[data_end] != 0:
            raise ViewportValidationError("invalid non-zero WebP RIFF chunk padding byte")
        chunk_data = payload[data_start:data_end]

        if fourcc in (b"ANIM", b"ANMF"):
            raise ViewportValidationError(
                f"animated WebP chunk {fourcc.decode('ascii')!r} is not supported; "
                f"static single-frame thumbnails only"
            )

        if first_fourcc is None:
            first_fourcc = fourcc
            if fourcc == b"VP8 ":
                coded_dims = _parse_vp8_frame_dimensions(chunk_data)
            elif fourcc == b"VP8L":
                coded_dims = _parse_vp8l_frame_dimensions(chunk_data)
            elif fourcc == b"VP8X":
                if chunk_size != 10:
                    raise ViewportValidationError("invalid WebP VP8X header chunk length")
                flags = chunk_data[0]
                if (flags & 0x02) != 0:
                    raise ViewportValidationError(
                        "animated WebP thumbnails (VP8X animation flag) are not supported"
                    )
                if (flags & 0xC1) != 0 or chunk_data[1:4] != b"\x00\x00\x00":
                    raise ViewportValidationError("invalid WebP VP8X reserved flag bytes")
                canvas_w = int.from_bytes(chunk_data[4:7], "little") + 1
                canvas_h = int.from_bytes(chunk_data[7:10], "little") + 1
                if canvas_w < 1 or canvas_h < 1:
                    raise ViewportValidationError("WebP VP8X canvas dimensions must be >= 1")
                canvas_dims = (canvas_w, canvas_h)
                is_vp8x = True
            else:
                raise ViewportValidationError(f"unsupported WebP primary chunk: {fourcc!r}")
        else:
            if not is_vp8x:
                if fourcc in (b"VP8 ", b"VP8L", b"VP8X"):
                    raise ViewportValidationError(
                        f"unexpected extra WebP bitstream chunk {fourcc!r} in simple container"
                    )
            else:
                if fourcc == b"VP8X":
                    raise ViewportValidationError("duplicate WebP VP8X header chunk")
                if fourcc == b"VP8 ":
                    if coded_dims is not None:
                        raise ViewportValidationError(
                            "multiple coded image frames in static WebP are not supported"
                        )
                    coded_dims = _parse_vp8_frame_dimensions(chunk_data)
                elif fourcc == b"VP8L":
                    if coded_dims is not None:
                        raise ViewportValidationError(
                            "multiple coded image frames in static WebP are not supported"
                        )
                    coded_dims = _parse_vp8l_frame_dimensions(chunk_data)

        offset = padded_end

    if coded_dims is None:
        raise ViewportValidationError(
            "incomplete WebP image: missing valid coded VP8 or VP8L image frame"
        )
    if is_vp8x and (canvas_dims is None or coded_dims != canvas_dims):
        raise ViewportValidationError(
            f"WebP VP8X canvas dimensions ({canvas_dims}) do not match "
            f"coded frame dimensions ({coded_dims})"
        )
    return coded_dims


def _parse_image_dimensions(payload: bytes, mime_type: ThumbnailMimeType) -> tuple[int, int]:
    if mime_type == "image/png":
        return _parse_png_dimensions(payload)
    if mime_type == "image/jpeg":
        return _parse_jpeg_dimensions(payload)
    return _parse_webp_dimensions(payload)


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
    max_width: int = DEFAULT_MAX_THUMBNAIL_WIDTH,
    max_height: int = DEFAULT_MAX_THUMBNAIL_HEIGHT,
) -> ValidatedThumbnail:
    """Validate thumbnail bytes against MIME type, structure, intrinsic dimensions, cap, and SHA-256."""
    checked_max_bytes = _require_strict_int(max_bytes, field_name="max_bytes")
    checked_max_width = _require_strict_int(max_width, field_name="max_width")
    checked_max_height = _require_strict_int(max_height, field_name="max_height")
    if checked_max_bytes < 1 or checked_max_bytes > DEFAULT_MAX_THUMBNAIL_BYTES:
        raise ViewportValidationError(f"max_bytes must be in 1..{DEFAULT_MAX_THUMBNAIL_BYTES}")
    if checked_max_width < 1 or checked_max_width > DEFAULT_MAX_THUMBNAIL_WIDTH:
        raise ViewportValidationError(f"max_width must be in 1..{DEFAULT_MAX_THUMBNAIL_WIDTH}")
    if checked_max_height < 1 or checked_max_height > DEFAULT_MAX_THUMBNAIL_HEIGHT:
        raise ViewportValidationError(f"max_height must be in 1..{DEFAULT_MAX_THUMBNAIL_HEIGHT}")

    typed_mime = _coerce_mime_type(mime_type)
    if not payload:
        raise ViewportValidationError("thumbnail payload must not be empty")
    if len(payload) > checked_max_bytes:
        raise ViewportValidationError(
            f"thumbnail payload size {len(payload)} bytes exceeds cap {checked_max_bytes} bytes"
        )
    if not _matches_magic_bytes(payload, typed_mime):
        raise ViewportValidationError(
            f"thumbnail magic header bytes do not match declared MIME type {typed_mime!r}"
        )

    width, height = _parse_image_dimensions(payload, typed_mime)
    if width < 1 or width > checked_max_width:
        raise ViewportValidationError(
            f"thumbnail intrinsic width {width} outside allowed range 1..{checked_max_width}"
        )
    if height < 1 or height > checked_max_height:
        raise ViewportValidationError(
            f"thumbnail intrinsic height {height} outside allowed range 1..{checked_max_height}"
        )

    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and expected_sha256 != digest:
        raise ViewportValidationError(
            f"thumbnail SHA-256 mismatch: expected {expected_sha256}, got {digest}"
        )

    return ValidatedThumbnail(
        mime_type=typed_mime,
        byte_length=len(payload),
        payload_sha256=digest,
        width=width,
        height=height,
    )


class ViewportThumbnailEvent(BaseModel):
    """Bounded ``arena.signal`` viewport thumbnail emitted by a Chromium microVM.

    Public serialization invariants (enforced on BOTH direct construction and
    serialization via ``model_dump`` / ``model_dump_json`` /
    ``to_arena_signal_payload``):
    - Must be constructed via the trusted projection boundary
      (:meth:`from_payload`); direct construction or bypassed serialization
      with untrusted/forged identifiers fails closed.
    - ``run_id``, ``agent_id``, and ``vm_id`` must be projected closed public
      identifiers (``pub:<kind>:<24-hex>``).
    - ``page_url`` must be origin-only (``scheme://host[:port]``) with zero
      path segments, query parameters, fragments, or userinfo.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1, max_length=128)
    agent_id: str = Field(min_length=1, max_length=128)
    vm_id: str = Field(min_length=1, max_length=128)
    ts_ms: int = Field(ge=0)
    page_url: str = Field(min_length=1, max_length=4096)
    page_url_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    mime_type: ThumbnailMimeType
    width: int = Field(ge=1, le=DEFAULT_MAX_THUMBNAIL_WIDTH)
    height: int = Field(ge=1, le=DEFAULT_MAX_THUMBNAIL_HEIGHT)
    byte_length: int = Field(ge=1, le=DEFAULT_MAX_THUMBNAIL_BYTES)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_b64: str = Field(min_length=1, max_length=MAX_THUMBNAIL_B64_LENGTH)
    receipt_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    _provenance_seal: ProvenanceSeal | None = PrivateAttr(default=None)

    def _provenance_fields(self) -> tuple[object, ...]:
        return (
            self.run_id,
            self.agent_id,
            self.vm_id,
            self.ts_ms,
            self.page_url,
            self.page_url_sha256,
            self.mime_type,
            self.width,
            self.height,
            self.byte_length,
            self.payload_sha256,
            self.payload_b64,
            self.receipt_id,
        )

    def verify_provenance(self) -> str:
        """Verify that this event was produced by the trusted projection boundary."""
        return verify_provenance_seal(
            self._provenance_seal,
            "ViewportThumbnailEvent",
            self._provenance_fields(),
        )

    @field_validator("run_id", mode="before")
    @classmethod
    def _validate_public_run_id(cls, value: object) -> str:
        return validate_public_id(value, kind="run")

    @field_validator("agent_id", mode="before")
    @classmethod
    def _validate_public_agent_id(cls, value: object) -> str:
        return validate_public_id(value, kind="agent")

    @field_validator("vm_id", mode="before")
    @classmethod
    def _validate_public_vm_id(cls, value: object) -> str:
        return validate_public_id(value, kind="vm")

    @field_validator("ts_ms", "width", "height", "byte_length", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: object) -> int:
        return _require_strict_int(value, field_name="integer field")

    @field_validator("page_url", mode="before")
    @classmethod
    def _enforce_origin_only_page_url(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ViewportValidationError("page_url must be a string")
        return sanitize_url(
            value,
            reject_query_secrets=True,
            reject_query_or_fragment=True,
            reject_non_origin=True,
        )

    @field_serializer("run_id")
    def _serialize_run_id(self, value: str) -> str:
        return validate_public_id(value, kind="run")

    @field_serializer("agent_id")
    def _serialize_agent_id(self, value: str) -> str:
        return validate_public_id(value, kind="agent")

    @field_serializer("vm_id")
    def _serialize_vm_id(self, value: str) -> str:
        return validate_public_id(value, kind="vm")

    @field_serializer("page_url")
    def _serialize_page_url(self, value: str) -> str:
        return sanitize_url(
            value,
            reject_query_secrets=True,
            reject_query_or_fragment=True,
            reject_non_origin=True,
        )

    @field_serializer("page_url_sha256")
    def _serialize_page_url_sha256(self, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_sha256_hex(value, field_name="page_url_sha256")

    @field_serializer("payload_sha256")
    def _serialize_payload_sha256(self, value: str) -> str:
        return validate_sha256_hex(value, field_name="payload_sha256")

    @field_serializer("receipt_id")
    def _serialize_receipt_id(self, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_sha256_hex(value, field_name="receipt_id")

    @field_validator("payload_b64", mode="before")
    @classmethod
    def _bound_base64_before_decode(cls, value: object) -> str:
        if not isinstance(value, str) or not value:
            raise ViewportValidationError("payload_b64 must be a non-empty base64 string")
        if len(value) > MAX_THUMBNAIL_B64_LENGTH:
            raise ViewportValidationError(
                f"encoded payload_b64 length {len(value)} exceeds cap {MAX_THUMBNAIL_B64_LENGTH}"
            )
        if len(value) % 4 != 0 or _B64_RE.fullmatch(value) is None:
            raise ViewportValidationError("payload_b64 is not canonical base64")
        return value

    @model_validator(mode="after")
    def _verify_integrity(self) -> ViewportThumbnailEvent:
        try:
            raw = base64.b64decode(self.payload_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ViewportValidationError(f"invalid base64 payload: {exc}") from exc
        validated = validate_thumbnail_payload(
            raw,
            mime_type=self.mime_type,
            expected_sha256=self.payload_sha256,
            max_bytes=DEFAULT_MAX_THUMBNAIL_BYTES,
            max_width=DEFAULT_MAX_THUMBNAIL_WIDTH,
            max_height=DEFAULT_MAX_THUMBNAIL_HEIGHT,
        )
        if validated.byte_length != self.byte_length:
            raise ViewportValidationError(
                f"byte_length {self.byte_length} does not match decoded payload "
                f"length {validated.byte_length}"
            )
        if validated.width != self.width or validated.height != self.height:
            raise ViewportValidationError(
                f"declared dimensions ({self.width}x{self.height}) do not match "
                f"intrinsic image dimensions ({validated.width}x{validated.height})"
            )
        self._provenance_seal = issue_provenance_seal(
            "ViewportThumbnailEvent",
            self._provenance_fields(),
        )
        return self

    @model_serializer(mode="wrap")
    def _serialize_with_provenance(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> object:
        serialized = handler(self)
        self.verify_provenance()
        return serialized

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
        receipt_log: ProxyReceiptLog | None = None,
        max_bytes: int = DEFAULT_MAX_THUMBNAIL_BYTES,
        max_width: int = DEFAULT_MAX_THUMBNAIL_WIDTH,
        max_height: int = DEFAULT_MAX_THUMBNAIL_HEIGHT,
        redact_query_secrets: bool = True,
    ) -> ViewportThumbnailEvent:
        """Construct a validated :class:`ViewportThumbnailEvent` from raw image bytes."""
        checked_ts = _require_strict_int(ts_ms, field_name="ts_ms")
        checked_w = _require_strict_int(width, field_name="width")
        checked_h = _require_strict_int(height, field_name="height")
        checked_max_bytes = _require_strict_int(max_bytes, field_name="max_bytes")
        checked_max_w = _require_strict_int(max_width, field_name="max_width")
        checked_max_h = _require_strict_int(max_height, field_name="max_height")

        if checked_max_bytes < 1 or checked_max_bytes > DEFAULT_MAX_THUMBNAIL_BYTES:
            raise ViewportValidationError(f"max_bytes must be in 1..{DEFAULT_MAX_THUMBNAIL_BYTES}")
        if checked_max_w < 1 or checked_max_w > DEFAULT_MAX_THUMBNAIL_WIDTH:
            raise ViewportValidationError(f"max_width must be in 1..{DEFAULT_MAX_THUMBNAIL_WIDTH}")
        if checked_max_h < 1 or checked_max_h > DEFAULT_MAX_THUMBNAIL_HEIGHT:
            raise ViewportValidationError(
                f"max_height must be in 1..{DEFAULT_MAX_THUMBNAIL_HEIGHT}"
            )
        if checked_w < 1 or checked_w > checked_max_w:
            raise ViewportValidationError(
                f"thumbnail width {checked_w} outside allowed range 1..{checked_max_w}"
            )
        if checked_h < 1 or checked_h > checked_max_h:
            raise ViewportValidationError(
                f"thumbnail height {checked_h} outside allowed range 1..{checked_max_h}"
            )

        # A receipt reference is only exported when it resolves, inside a hash-chain-verified
        # ProxyReceiptLog, to a receipt recorded for this same run and agent.
        verified_receipt_id: str | None = None
        if receipt_id is not None:
            try:
                checked_receipt_id = validate_sha256_hex(receipt_id, field_name="receipt_id")
            except ProvenanceError as exc:
                raise ViewportValidationError(str(exc)) from exc
            if not isinstance(receipt_log, ProxyReceiptLog):
                raise ViewportValidationError(
                    "receipt_id requires a verified ProxyReceiptLog; "
                    "arbitrary caller-supplied receipt IDs are forbidden"
                )
            try:
                entry = receipt_log.get_verified_entry(checked_receipt_id)
            except ReceiptLogTamperedError as exc:
                raise ViewportValidationError(
                    "receipt_log hash-chain verification failed while binding viewport receipt"
                ) from exc
            if entry is None:
                raise ViewportValidationError(
                    "receipt_id was not found in verified ProxyReceiptLog"
                )
            if entry.receipt.run_id != run_id or entry.receipt.agent_id != agent_id:
                raise ViewportValidationError(
                    "verified receipt run_id/agent_id does not match viewport event"
                )
            verified_receipt_id = entry.receipt.receipt_id

        validated = validate_thumbnail_payload(
            payload,
            mime_type=mime_type,
            max_bytes=checked_max_bytes,
            max_width=checked_max_w,
            max_height=checked_max_h,
        )
        if validated.width != checked_w or validated.height != checked_h:
            raise ViewportValidationError(
                f"declared dimensions ({checked_w}x{checked_h}) do not match "
                f"intrinsic image dimensions ({validated.width}x{validated.height})"
            )

        clean_url = sanitize_url(
            page_url,
            reject_query_secrets=not redact_query_secrets,
            reject_query_or_fragment=False,
            reject_non_origin=False,
        )
        url_hash = compute_url_sha256(page_url)
        encoded = base64.b64encode(payload).decode("ascii")
        with trusted_projection_context():
            return cls(
                run_id=project_public_id("run", run_id),
                agent_id=project_public_id("agent", agent_id),
                vm_id=project_public_id("vm", vm_id),
                ts_ms=checked_ts,
                page_url=clean_url,
                page_url_sha256=url_hash,
                mime_type=validated.mime_type,
                width=checked_w,
                height=checked_h,
                byte_length=validated.byte_length,
                payload_sha256=validated.payload_sha256,
                payload_b64=encoded,
                receipt_id=verified_receipt_id,
            )

    def to_arena_signal_payload(self) -> dict[str, object]:
        """Render this thumbnail as a canonical ``arena.signal`` event payload."""
        dumped = self.model_dump(mode="python")
        payload: dict[str, object] = {
            "signal_type": "osint.viewport_thumbnail",
            "run_id": dumped["run_id"],
            "agent_id": dumped["agent_id"],
            "vm_id": dumped["vm_id"],
            "ts_ms": dumped["ts_ms"],
            "page_url": dumped["page_url"],
            "mime_type": dumped["mime_type"],
            "width": dumped["width"],
            "height": dumped["height"],
            "byte_length": dumped["byte_length"],
            "payload_sha256": dumped["payload_sha256"],
            "payload_b64": dumped["payload_b64"],
        }
        if dumped["page_url_sha256"] is not None:
            payload["page_url_sha256"] = dumped["page_url_sha256"]
        if dumped["receipt_id"] is not None:
            payload["receipt_id"] = dumped["receipt_id"]
        return payload
