"""SSRF-safe outbound HTTP/HTTPS egress proxy core and tamper-evident receipt log.

This module implements the network egress boundary for Arena #4 (Browser / OSINT
Investigation Swarm). Every outbound fetch is validated fail-closed:

1. URL validation accepts only ``http`` and ``https`` schemes, rejects embedded
   userinfo, rejects malformed authorities/ports and obfuscated numeric hosts,
   and enforces a mandatory domain denylist plus optional domain allowlist
   (applied consistently to both hostnames and equivalent literal IPs including
   IPv4-mapped IPv6 forms).
2. IP validation blocks loopback, RFC 1918 private ranges, link-local and cloud
   metadata endpoints, CGNAT, multicast, reserved, unspecified, NAT64, 6to4,
   Teredo, and IPv4-mapped IPv6 addresses (unwrapping ``.ipv4_mapped``).
3. A single shared run-wide :class:`EgressBudgetTracker` and its run-wide
   request/byte limits are bound to each ``run_id`` and enforced BEFORE DNS
   resolution so over-budget calls never perform unbounded resolver work and
   creating multiple clients for the same ``run_id`` cannot bypass run limits.
   Response bytes are reserved against the shared tracker before every body
   read and debited as they stream (:class:`StreamByteBudget`), so concurrent
   reads cannot exceed the run byte cap and bytes received before a failure
   stay debited. Resetting a run's tracker is refused while live clients are
   attached, and a removed tracker is invalidated, so a run never has two
   active trackers.
4. DNS resolution runs under the request's single absolute monotonic wall-clock
   deadline; if DNS returns empty or ANY resolved IP is disallowed, the request
   fails closed.
5. Connections pin validated IPs directly while preserving the ``Host`` header
   and TLS SNI ``server_hostname`` (zero environment proxy usage, privately
   owned verifying TLS client context with strict X.509 flags and invariants
   enforced at every TLS wrap without inheriting ambient ``SSLKEYLOGFILE``).
   Eligible pre-send TCP connect failures fall back across remaining validated
   IPs within the same deadline, while TLS and post-send failures never retry.
6. Redirect hops are capped, redirect loops are rejected immediately before
   redispatch, malformed redirect ``Location`` values raise typed
   :class:`EgressPolicyViolation`, every redirect target is re-validated,
   HTTPS-to-HTTP downgrades are rejected unconditionally by default unless
   explicitly opted in on policy, and cross-origin redirects rebuild outgoing
   headers strictly from safe policy defaults.
7. Every completed response is streamed under the single wall-clock deadline
   and byte cap, then (unless rule 8 refuses it) recorded into an append-only,
   hash-chained :class:`ProxyReceiptLog` binding both exact bounded decoded
   text and whitespace-normalized text digests. Detecting a wholesale log
   rewrite requires anchoring ``head_chain_sha256`` externally.
8. Text is decoded only with a fixed list of web charsets. Before decoding,
   the live client checks all ``Content-Type`` lines of the final response,
   including errors and redirects not followed. They must match exactly after
   trimming only outer spaces and tabs. Different spellings (``utf-8``,
   ``UTF-8``, ``utf8``) or a charset on only some lines are conflicts.
   Identical lines count as one. A missing or empty header or a value with no
   parameter named exactly ``charset`` defaults to UTF-8. Conflicting lines
   raise :class:`EgressCharsetError`. An explicit charset that is unknown,
   unsupported, empty, repeated or otherwise malformed raises
   :class:`EgressCharsetError`, whatever the final status or body, and so does
   a value that leaves unclear whether it declares one. No receipt is recorded
   and the chain head does not move, but the request and its bytes stay
   debited. Offline replay sees only the one recorded value and applies the
   charset rule to it. A cached page whose charset is no longer supported
   must be fetched again or stay refused. Older versions took the first
   ``charset=`` anywhere in the value, also in ``x-charset=`` or inside the
   quotes of another parameter.
   Such a page may now be read differently. Its old receipt then fails the
   text digest check if the kept text changes. A change only beyond the length
   limit leaves the receipt valid, because the digests cover the kept text.
   Remaining risk: a wrong label that names a supported charset can still hide
   text from checks on the decoded text. The raw bytes are not screened here.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import http.client
import ipaddress
import re
import socket
import ssl
import threading
import time
import weakref
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable
from urllib.parse import urljoin, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from swarmlab.contracts.hashing import canonical_json_bytes, sha256_text

__all__ = [
    "DEFAULT_DENIED_DOMAINS",
    "GENESIS_CHAIN_SHA256",
    "MANDATORY_DENIED_DOMAINS",
    "OSINT_CHAIN_DOMAIN",
    "OSINT_RECEIPT_DOMAIN",
    "REDIRECT_STATUS_CODES",
    "SAFE_REDIRECT_HEADERS",
    "DnsResolver",
    "EgressBudgetExceeded",
    "EgressBudgetTracker",
    "EgressCharsetError",
    "EgressConnectError",
    "EgressError",
    "EgressIncompleteBodyError",
    "EgressPolicy",
    "EgressPolicyViolation",
    "EgressResponseTooLarge",
    "EgressTransport",
    "EgressTransportError",
    "FetchResult",
    "PinnedHttpTransport",
    "ProxyReceipt",
    "ProxyReceiptLog",
    "ReadableBodyStream",
    "ReceiptLogTamperedError",
    "RunBudgetTrackerActiveError",
    "SafeEgressClient",
    "StreamByteBudget",
    "TlsTrustConfig",
    "TransportRequest",
    "TransportResponse",
    "TransportStreamResponse",
    "ValidatedTarget",
    "VerifiedReceiptEntry",
    "compute_chain_sha256",
    "compute_proxy_receipt_id",
    "default_dns_resolver",
    "get_run_budget_tracker",
    "is_ip_allowed",
    "normalize_response_text",
    "reset_run_budget_tracker",
    "validate_url",
]

OSINT_RECEIPT_DOMAIN = "swarmlab:osint-receipt:v1"
OSINT_CHAIN_DOMAIN = "swarmlab:osint-chain:v1"
GENESIS_CHAIN_SHA256 = "0" * 64
REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
SAFE_REDIRECT_HEADERS: frozenset[str] = frozenset({"accept", "accept-language", "user-agent"})

MANDATORY_DENIED_DOMAINS: tuple[str, ...] = (
    "localhost",
    "*.localhost",
    "*.local",
    "*.internal",
    "*.localdomain",
    "*.home.arpa",
    "metadata.google.internal",
    "metadata",
    "instance-data",
    "ip6-localhost",
    "ip6-loopback",
)
DEFAULT_DENIED_DOMAINS: tuple[str, ...] = MANDATORY_DENIED_DOMAINS

_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|[0-9]+)$")
_CONTENT_LENGTH_RE = re.compile(r"^[0-9]+$", re.ASCII)
# One parameter: name, quoted value, other text. A double quote is only allowed around a value,
# directly after the first "=" of a named parameter. If spaces come before the quote, some parsers
# do not treat it as one, so that value may not contain a semicolon or an escape. Possessive
# repeats keep the time linear.
_PARAMETER = (
    r';[ \t]*+(?:([^;="]++)=("(?:[^"\\]|\\.)*+"|[ \t]++"[^";\\]*+")?+)?+'
    r'([^;"]*+)'
)
_PARAMETER_RE = re.compile(_PARAMETER)
_CONTENT_TYPE_RE = re.compile(rf'[^;"]*+(?:{_PARAMETER})*+')
# The whole word "charset" where it may be meant as a declaration but is not a plain parameter
# name: it starts a parameter without "=", or "=" follows it after a wrong or missing separator.
_UNCLEAR_CHARSET_RE = re.compile(
    r"^;charset(?![!#$%&'+.^_`|~0-9a-z-])"
    r"|(?<![!#$%&'*+.^_`|~0-9a-z-])charset(?:\*[0-9*]*+)?[ \t]*+=",
    re.ASCII | re.IGNORECASE,
)
_CHARSET_LABEL_RE = re.compile(r"""(["']?)([a-z0-9_.:-]+)\1""", re.ASCII | re.IGNORECASE)
# Labels of the WHATWG Encoding Standard that Python also knows, each with the codec Python uses
# for it. Page input is only ever a key here and never reaches a Python codec lookup.
_PAGE_CODECS: dict[str, str] = {
    label: codec
    for codec, labels in {
        "utf-8": "utf-8 utf8",
        "utf-16": "utf-16",
        "utf-16-le": "utf-16le",
        "utf-16-be": "utf-16be",
        "ascii": "ansi_x3.4-1968 ascii us-ascii",
        "iso8859-1": "cp819 csisolatin1 ibm819 iso-8859-1 iso-ir-100 iso8859-1 iso_8859-1 "
        "iso_8859-1:1987 l1 latin1",
        "iso8859-2": "csisolatin2 iso-8859-2 iso-ir-101 iso8859-2 iso_8859-2 iso_8859-2:1987 "
        "l2 latin2",
        "iso8859-3": "csisolatin3 iso-8859-3 iso-ir-109 iso8859-3 iso_8859-3 iso_8859-3:1988 "
        "l3 latin3",
        "iso8859-4": "csisolatin4 iso-8859-4 iso-ir-110 iso8859-4 iso_8859-4 iso_8859-4:1988 "
        "l4 latin4",
        "iso8859-5": "csisolatincyrillic cyrillic iso-8859-5 iso-ir-144 iso8859-5 iso_8859-5 "
        "iso_8859-5:1988",
        "iso8859-6": "arabic asmo-708 csisolatinarabic ecma-114 iso-8859-6 iso-ir-127 iso8859-6 "
        "iso_8859-6 iso_8859-6:1987",
        "iso8859-7": "csisolatingreek ecma-118 elot_928 greek greek8 iso-8859-7 iso-ir-126 "
        "iso8859-7 iso_8859-7 iso_8859-7:1987",
        "iso8859-8": "csisolatinhebrew hebrew iso-8859-8 iso-ir-138 iso8859-8 iso_8859-8 "
        "iso_8859-8:1988",
        "iso8859-9": "csisolatin5 iso-8859-9 iso-ir-148 iso8859-9 iso_8859-9 iso_8859-9:1989 "
        "l5 latin5",
        "iso8859-10": "csisolatin6 iso-8859-10 iso-ir-157 iso8859-10 l6 latin6",
        "iso8859-11": "iso-8859-11 iso8859-11",
        "iso8859-13": "iso-8859-13 iso8859-13",
        "iso8859-14": "iso-8859-14 iso8859-14",
        "iso8859-15": "iso-8859-15 iso8859-15 iso_8859-15 l9",
        "iso8859-16": "iso-8859-16",
        "tis-620": "tis-620",
        "cp866": "866 cp866 csibm866 ibm866",
        "cp1250": "cp1250 windows-1250",
        "cp1251": "cp1251 windows-1251",
        "cp1252": "cp1252 windows-1252",
        "cp1253": "cp1253 windows-1253",
        "cp1254": "cp1254 windows-1254",
        "cp1255": "cp1255 windows-1255",
        "cp1256": "cp1256 windows-1256",
        "cp1257": "cp1257 windows-1257",
        "cp1258": "cp1258 windows-1258",
        "koi8-r": "cskoi8r koi8-r koi8_r",
        "koi8-u": "koi8-u",
        "mac-roman": "macintosh",
        "gb2312": "chinese csiso58gb231280 gb2312 iso-ir-58",
        "gbk": "gbk",
        "gb18030": "gb18030",
        "big5": "big5 csbig5",
        "big5hkscs": "big5-hkscs",
        "euc_jp": "euc-jp",
        "iso2022_jp": "csiso2022jp iso-2022-jp",
        "shift_jis": "csshiftjis shift-jis shift_jis sjis",
        "cp932": "ms932 ms_kanji",
        "euc_kr": "euc-kr korean ks_c_5601-1987 ksc5601",
    }.items()
    for label in labels.split()
}
_WHITESPACE_RE = re.compile(r"\s+")
_REQUIRED_TLS_VERIFY_FLAGS: int = ssl.VERIFY_X509_PARTIAL_CHAIN | ssl.VERIFY_X509_STRICT

_MAX_STATUS_LINE_BYTES = 8192
_MAX_HEADER_LINE_BYTES = 8192
_MAX_HEADER_COUNT = 128
_MAX_HEADER_SECTION_BYTES = 65536
_MAX_INTERIM_RESPONSES = 4
_MAX_CHUNK_LINE_BYTES = 8192
_MAX_TRAILER_COUNT = 64
_MAX_TRAILER_SECTION_BYTES = 16384
# Independent of the decoded payload budget; shared by every chunk and trailer.
# Intentionally cap framing overhead even for legitimate streams (~10k tiny chunks).
_MAX_CHUNK_FRAMING_BYTES = 65536

_STATUS_LINE_RE = re.compile(rb"^HTTP/1\.[01] ([1-5][0-9]{2})(?: ([\t\x20-\x7e\x80-\xff]*))?$")
_TCHAR_PATTERN = rb"[!#$%&'*+\-.^_`|~0-9A-Za-z]"
_HTTP_TOKEN_RE = re.compile(rb"^" + _TCHAR_PATTERN + rb"+$")
_FIELD_VALUE_RE = re.compile(rb"^[\t\x20-\x7e\x80-\xff]*$")
_REQUEST_TARGET_RE = re.compile(rb"^/[\x21-\x7e]*$")
_CHUNK_SIZE_HEX_RE = re.compile(rb"^[0-9A-Fa-f]+$")
_CHUNK_EXT_QUOTED_STRING = rb'"(?:[\t \x21\x23-\x5b\x5d-\x7e\x80-\xff]|\\[\t \x21-\x7e\x80-\xff])*"'
_CHUNK_EXT_RE = re.compile(
    rb"^(?:[ \t]*;[ \t]*"
    + _TCHAR_PATTERN
    + rb"+(?:[ \t]*=[ \t]*(?:"
    + _TCHAR_PATTERN
    + rb"+|"
    + _CHUNK_EXT_QUOTED_STRING
    + rb"))?)+$"
)
_FORBIDDEN_REQUEST_HEADERS: frozenset[str] = frozenset(
    {
        "accept-encoding",
        "connection",
        "content-length",
        "host",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)

_BLOCKED_IPV4_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("0.0.0.0/8"),
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("100.64.0.0/10"),
    ipaddress.IPv4Network("127.0.0.0/8"),
    ipaddress.IPv4Network("169.254.0.0/16"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.0.0.0/24"),
    ipaddress.IPv4Network("192.0.2.0/24"),
    ipaddress.IPv4Network("192.88.99.0/24"),
    ipaddress.IPv4Network("192.168.0.0/16"),
    ipaddress.IPv4Network("198.18.0.0/15"),
    ipaddress.IPv4Network("198.51.100.0/24"),
    ipaddress.IPv4Network("203.0.113.0/24"),
    ipaddress.IPv4Network("224.0.0.0/4"),
    ipaddress.IPv4Network("240.0.0.0/4"),
    ipaddress.IPv4Network("255.255.255.255/32"),
)

_BLOCKED_IPV6_NETWORKS: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.IPv6Network("::/128"),
    ipaddress.IPv6Network("::1/128"),
    ipaddress.IPv6Network("::ffff:0:0/96"),
    ipaddress.IPv6Network("::ffff:0:0:0/96"),
    ipaddress.IPv6Network("64:ff9b::/96"),
    ipaddress.IPv6Network("64:ff9b:1::/48"),
    ipaddress.IPv6Network("100::/64"),
    ipaddress.IPv6Network("2001::/23"),
    ipaddress.IPv6Network("2001:db8::/32"),
    ipaddress.IPv6Network("2002::/16"),
    ipaddress.IPv6Network("fc00::/7"),
    ipaddress.IPv6Network("fd00:ec2::254/128"),
    ipaddress.IPv6Network("fe80::/10"),
    ipaddress.IPv6Network("fec0::/10"),
    ipaddress.IPv6Network("ff00::/8"),
)


class EgressError(Exception):
    """Base error for SSRF-safe OSINT egress operations."""


class EgressPolicyViolation(EgressError):
    """Raised when a URL, domain, port, DNS result, IP, TLS context, or redirect violates policy."""


class RunBudgetTrackerActiveError(EgressPolicyViolation):
    """Raised when resetting or invalidating a run budget tracker with active leases or clients."""


class EgressBudgetExceeded(EgressError):
    """Raised when a run-level or hostname-level request budget is exhausted."""


class EgressTransportError(EgressError):
    """Raised on outbound socket, TLS, HTTP protocol, or deadline failure."""


class EgressConnectError(EgressTransportError):
    """Raised strictly on eligible pre-send TCP connect failures (safe for IP fallback)."""


class EgressIncompleteBodyError(EgressTransportError):
    """Raised when an HTTP response body terminates before its framed completion."""


class EgressResponseTooLarge(EgressError):
    """Raised when a streamed HTTP response exceeds the byte size cap."""


class EgressCharsetError(EgressError, ValueError):
    """Raised for conflicting Content-Type lines or a malformed or unsupported charset.

    Also a :class:`ValueError`, so an offline replay can treat it as invalid input.
    """


class ReceiptLogTamperedError(EgressError):
    """Raised when hash-chain verification detects a tampered receipt log."""


def is_ip_allowed(ip: str | ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only if ``ip`` is a globally routable public IP address.

    Fails closed on parse errors, IPv6 zone scopes, loopback, RFC 1918 private,
    link-local and cloud metadata ranges, CGNAT, multicast, reserved,
    unspecified, NAT64, 6to4, Teredo, and IPv4-mapped IPv6 addresses whose
    embedded IPv4 address is disallowed.
    """
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address
    if isinstance(ip, str):
        raw = ip.strip()
        if not raw or "%" in raw:
            return False
        try:
            addr = ipaddress.ip_address(raw)
        except ValueError:
            return False
    else:
        addr = ip

    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return is_ip_allowed(addr.ipv4_mapped)
        if addr.sixtofour is not None or addr.teredo is not None:
            return False
        if any(addr in net for net in _BLOCKED_IPV6_NETWORKS):
            return False
        if (
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_multicast
            or addr.is_reserved
            or addr.is_unspecified
            or addr.is_site_local
        ):
            return False
        return bool(addr.is_global)

    if any(addr in net for net in _BLOCKED_IPV4_NETWORKS):
        return False
    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        return False
    return bool(addr.is_global)


def _try_parse_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if "%" in host:
        return None
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _canonicalize_ip(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Normalize IPv4-mapped IPv6 addresses to their equivalent IPv4 address."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return ip_obj.ipv4_mapped
    return ip_obj


def _ip_matches_pattern(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    pattern: str,
) -> bool:
    """Compare ``ip_obj`` against an IP pattern using canonical ipaddress equality."""
    cleaned = pattern.strip().lower()
    unbracketed = cleaned[1:-1] if cleaned.startswith("[") and cleaned.endswith("]") else cleaned
    pattern_ip = _try_parse_ip(unbracketed)
    if pattern_ip is None:
        return False
    return _canonicalize_ip(ip_obj) == _canonicalize_ip(pattern_ip)


def _normalize_domain_pattern(pattern: str) -> str:
    cleaned = pattern.strip().lower().rstrip(".")
    if not cleaned:
        raise ValueError("domain pattern must not be empty")
    unbracketed = cleaned[1:-1] if cleaned.startswith("[") and cleaned.endswith("]") else cleaned
    ip_obj = _try_parse_ip(unbracketed)
    if ip_obj is not None:
        return str(_canonicalize_ip(ip_obj))
    if cleaned.startswith("*."):
        suffix = cleaned[2:]
        if not suffix or "*" in suffix or ".." in suffix:
            raise ValueError(f"invalid wildcard domain pattern: {pattern!r}")
        return f"*.{suffix}"
    if "*" in cleaned or ".." in cleaned:
        raise ValueError(f"invalid domain pattern: {pattern!r}")
    return cleaned


def _domain_matches(host: str, pattern: str) -> bool:
    if pattern.startswith("*."):
        suffix = pattern[2:]
        return host == suffix or host.endswith(f".{suffix}")
    return host == pattern


class EgressPolicy(BaseModel):
    """Fail-closed outbound HTTP/HTTPS egress policy for OSINT microVMs.

    ``max_requests_per_domain`` is enforced per exact canonical lowercase
    hostname (including literal IP strings when IP-addressed), NOT per
    registrable eTLD+1 domain. For example, ``a.example.com`` and
    ``b.example.com`` each receive their own hostname bucket while both count
    against ``max_requests_per_run``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_schemes: frozenset[str] = Field(default=frozenset({"http", "https"}))
    allowed_ports: frozenset[int] = Field(default=frozenset({80, 443}))
    allowed_domains: tuple[str, ...] = Field(default_factory=tuple)
    denied_domains: tuple[str, ...] = Field(default=DEFAULT_DENIED_DOMAINS)
    follow_redirects: bool = True
    allow_https_to_http_redirects: bool = False
    max_redirects: int = Field(default=3, ge=0, le=10)
    max_requests_per_run: int = Field(default=100, ge=1, le=100_000)
    max_requests_per_domain: int = Field(default=20, ge=1, le=10_000)
    max_bytes_per_run: int = Field(default=50_000_000, ge=1, le=500_000_000)
    connect_timeout_seconds: float = Field(default=5.0, gt=0.0, le=120.0)
    read_timeout_seconds: float = Field(default=10.0, gt=0.0, le=300.0)
    total_timeout_seconds: float = Field(default=20.0, gt=0.0, le=600.0)
    max_response_bytes: int = Field(default=1_048_576, ge=1, le=50_000_000)
    max_stored_text_chars: int = Field(default=262_144, ge=64, le=10_000_000)
    chunk_size_bytes: int = Field(default=16_384, ge=64, le=1_048_576)
    user_agent: str = Field(default="SwarmLab-OSINT-EgressProxy/1.0", min_length=1, max_length=256)
    default_accept: str = Field(default="*/*", min_length=1, max_length=256)
    default_accept_language: str = Field(default="en-US,en;q=0.5", min_length=1, max_length=256)

    @field_validator("user_agent", "default_accept", "default_accept_language")
    @classmethod
    def _validate_header_defaults(cls, value: str) -> str:
        if "\r" in value or "\n" in value:
            raise ValueError("policy default header values must not contain CR/LF characters")
        return value

    @field_validator("allowed_schemes")
    @classmethod
    def _validate_schemes(cls, value: frozenset[str]) -> frozenset[str]:
        normalized = frozenset(item.strip().lower() for item in value)
        if not normalized or not normalized.issubset({"http", "https"}):
            raise ValueError("allowed_schemes must be a non-empty subset of {'http', 'https'}")
        return normalized

    @field_validator("allowed_ports")
    @classmethod
    def _validate_ports(cls, value: frozenset[int]) -> frozenset[int]:
        if not value or any(isinstance(port, bool) or port < 1 or port > 65535 for port in value):
            raise ValueError("allowed_ports must contain valid TCP port numbers in 1..65535")
        return value

    @field_validator("allowed_domains", "denied_domains")
    @classmethod
    def _validate_domain_patterns(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_normalize_domain_pattern(item) for item in value)

    @model_validator(mode="after")
    def _validate_timeouts(self) -> EgressPolicy:
        if self.total_timeout_seconds < self.connect_timeout_seconds:
            raise ValueError("total_timeout_seconds must be >= connect_timeout_seconds")
        return self

    @property
    def effective_denied_domains(self) -> tuple[str, ...]:
        """Return mandatory denylist combined with policy-configured denied domains."""
        combined: list[str] = list(MANDATORY_DENIED_DOMAINS)
        for pattern in self.denied_domains:
            if pattern not in combined:
                combined.append(pattern)
        return tuple(combined)


@dataclass(frozen=True, slots=True)
class ValidatedTarget:
    """Normalized, policy-checked HTTP/HTTPS request target prior to DNS resolution."""

    url: str
    scheme: Literal["http", "https"]
    hostname: str
    port: int
    request_target: str
    host_header: str
    ip_literal: str | None


def _build_host_header(hostname: str, scheme: str, port: int, is_ipv6: bool) -> str:
    formatted_host = f"[{hostname}]" if is_ipv6 else hostname
    default_port = 80 if scheme == "http" else 443
    if port == default_port:
        return formatted_host
    return f"{formatted_host}:{port}"


def _validate_authority_syntax(netloc: str) -> None:
    if netloc.startswith("["):
        close_idx = netloc.find("]")
        if close_idx == -1:
            raise EgressPolicyViolation("malformed IPv6 URL authority")
        rest = netloc[close_idx + 1 :]
        if rest and (
            not rest.startswith(":")
            or len(rest) == 1
            or not rest[1:].isascii()
            or not rest[1:].isdigit()
        ):
            raise EgressPolicyViolation("malformed URL port")
        return
    if "[" in netloc or "]" in netloc:
        raise EgressPolicyViolation("malformed bracket in URL authority")
    if ":" in netloc:
        host_part, sep, port_part = netloc.rpartition(":")
        if (
            not host_part
            or ":" in host_part
            or not sep
            or not port_part
            or not port_part.isascii()
            or not port_part.isdigit()
        ):
            raise EgressPolicyViolation("malformed URL authority or port")


def validate_url(url: str, policy: EgressPolicy) -> ValidatedTarget:
    """Validate and normalize an outbound URL against ``policy`` (fail-closed)."""
    if not url or len(url) > 4096:
        raise EgressPolicyViolation("URL must be non-empty and <= 4096 characters")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise EgressPolicyViolation("URL contains forbidden whitespace or control characters")

    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise EgressPolicyViolation(f"malformed URL authority or port: {exc}") from exc

    scheme = parsed.scheme.lower()
    if scheme not in policy.allowed_schemes:
        raise EgressPolicyViolation(f"scheme {scheme!r} is not allowed")

    if not parsed.netloc:
        raise EgressPolicyViolation("URL is missing network location")
    if "\\" in parsed.netloc:
        raise EgressPolicyViolation("URL authority contains forbidden backslash")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise EgressPolicyViolation("embedded URL userinfo is forbidden")

    _validate_authority_syntax(parsed.netloc)

    try:
        raw_hostname = parsed.hostname
        explicit_port = parsed.port
    except ValueError as exc:
        raise EgressPolicyViolation(f"malformed URL authority or port: {exc}") from exc

    if raw_hostname is None or not raw_hostname:
        raise EgressPolicyViolation("URL is missing hostname")
    hostname = raw_hostname.lower()
    if "%" in hostname:
        raise EgressPolicyViolation("scoped IPv6 zone identifiers are forbidden")

    port = explicit_port if explicit_port is not None else (80 if scheme == "http" else 443)
    if port not in policy.allowed_ports:
        raise EgressPolicyViolation(f"port {port} is not in allowed_ports")

    ip_obj = _try_parse_ip(hostname)
    ip_literal: str | None = None
    is_ipv6 = False
    if ip_obj is not None:
        if not is_ip_allowed(ip_obj):
            raise EgressPolicyViolation(f"target IP {ip_obj} is blocked by SSRF policy")
        canonical_ip = _canonicalize_ip(ip_obj)
        ip_literal = str(canonical_ip)
        hostname = ip_literal
        is_ipv6 = isinstance(canonical_ip, ipaddress.IPv6Address)
        if any(
            _ip_matches_pattern(canonical_ip, pattern)
            for pattern in policy.effective_denied_domains
        ):
            raise EgressPolicyViolation(f"IP literal {hostname!r} matches domain denylist")
        if policy.allowed_domains and not any(
            _ip_matches_pattern(canonical_ip, pattern) for pattern in policy.allowed_domains
        ):
            raise EgressPolicyViolation(f"IP literal {hostname} is not in allowed_domains")
    else:
        if hostname.startswith(".") or hostname.endswith(".") or ".." in hostname:
            raise EgressPolicyViolation(f"malformed hostname: {hostname!r}")
        if len(hostname) > 253:
            raise EgressPolicyViolation("hostname exceeds 253 characters")
        labels = hostname.split(".")
        if any(not _DNS_LABEL_RE.match(label) for label in labels):
            raise EgressPolicyViolation(f"hostname contains invalid DNS label: {hostname!r}")
        if all(_NUMERIC_LABEL_RE.match(label) for label in labels):
            raise EgressPolicyViolation(f"obfuscated numeric hostname is forbidden: {hostname!r}")
        if any(_domain_matches(hostname, pattern) for pattern in policy.effective_denied_domains):
            raise EgressPolicyViolation(f"hostname {hostname!r} matches domain denylist")
        if len(labels) < 2:
            raise EgressPolicyViolation(f"single-label hostname {hostname!r} is forbidden")
        if policy.allowed_domains and not any(
            _domain_matches(hostname, pattern) for pattern in policy.allowed_domains
        ):
            raise EgressPolicyViolation(f"hostname {hostname!r} is not in allowed_domains")

    path = parsed.path or "/"
    if not path.startswith("/"):
        path = f"/{path}"
    request_target = f"{path}?{parsed.query}" if parsed.query else path
    host_header = _build_host_header(hostname, scheme, port, is_ipv6)
    canonical_url = urlunsplit((scheme, host_header, path, parsed.query, ""))
    typed_scheme: Literal["http", "https"] = "https" if scheme == "https" else "http"
    return ValidatedTarget(
        url=canonical_url,
        scheme=typed_scheme,
        hostname=hostname,
        port=port,
        request_target=request_target,
        host_header=host_header,
        ip_literal=ip_literal,
    )


type DnsResolver = Callable[[str, int], Sequence[str]]


def default_dns_resolver(hostname: str, port: int) -> tuple[str, ...]:
    """Resolve ``hostname`` via system DNS and return unique IP strings in order."""
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    seen: list[str] = []
    for info in infos:
        sockaddr = info[4]
        raw_ip = str(sockaddr[0])
        if raw_ip not in seen:
            seen.append(raw_ip)
    return tuple(seen)


class ReadableBodyStream(Protocol):
    """Minimal readable binary stream interface for bounded streaming body reads."""

    def read(self, size: int = ..., /) -> bytes: ...


class StreamByteBudget:
    """Per-request streaming byte guard debiting a shared :class:`EgressBudgetTracker` live.

    Atomically reserves chunk capacity under the tracker lock BEFORE each
    stream ``read()`` and reconciles it immediately afterwards, so concurrent
    reads on the same ``run_id`` can never exceed the run-wide response byte
    cap. No body byte is ever requested from the stream without a reservation
    covering it:

    - Bytes returned by a successful read stay permanently debited, including
      when a later read fails or the response is aborted as oversized.
    - A read that raises is debited its ENTIRE reservation, because the number
      of body bytes consumed before the failure is unknowable; this is a
      fail-closed upper bound on what was actually received.
    - Once the run budget is exhausted the stream fails closed with
      :class:`EgressBudgetExceeded` instead of probing for EOF, unless a
      declared ``Content-Length`` proves the body is already complete. A body
      of undeclared length that ends exactly on the run cap is therefore
      rejected rather than read one byte past the cap to confirm EOF.

    Scope: the budget counts response BODY bytes handed to the caller. It does
    not count status lines, headers, chunked-transfer framing, TLS overhead, or
    bytes a buffered socket reader has prefetched but not yet delivered.
    """

    def __init__(
        self,
        *,
        tracker: EgressBudgetTracker,
        max_bytes_per_run: int,
        max_response_bytes: int,
        deadline_monotonic: float,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_bytes_per_run < 1:
            raise ValueError("max_bytes_per_run must be >= 1")
        if max_response_bytes < 1:
            raise ValueError("max_response_bytes must be >= 1")
        self._tracker = tracker
        self._max_bytes_per_run = max_bytes_per_run
        self._max_response_bytes = max_response_bytes
        self._deadline_monotonic = deadline_monotonic
        self._monotonic = monotonic
        self._charged_bytes = 0

    @property
    def charged_bytes(self) -> int:
        """Return total body bytes already debited to the shared tracker by this stream."""
        return self._charged_bytes

    @property
    def max_response_bytes(self) -> int:
        """Return the per-response byte ceiling enforced by this stream guard."""
        return self._max_response_bytes

    def check_declared_length(self, declared_length: int) -> None:
        """Fail fast before reading body bytes if Content-Length violates response or run caps."""
        if declared_length < 0:
            return
        if declared_length > self._max_response_bytes:
            raise EgressResponseTooLarge(
                f"declared Content-Length {declared_length} exceeds "
                f"limit {self._max_response_bytes}"
            )
        committed_remaining = self._tracker.committed_remaining_bytes(
            max_bytes_per_run=self._max_bytes_per_run
        )
        if declared_length > committed_remaining:
            raise EgressBudgetExceeded(
                f"declared Content-Length {declared_length} exceeds remaining "
                f"run byte budget ({committed_remaining})"
            )

    def read_stream(
        self,
        stream: ReadableBodyStream,
        *,
        chunk_size_bytes: int,
        declared_content_length: int | None = None,
    ) -> bytes:
        """Read ``stream`` chunk-by-chunk while atomically debiting the shared run tracker."""
        if chunk_size_bytes < 1:
            raise ValueError("chunk_size_bytes must be >= 1")
        if declared_content_length is not None:
            if declared_content_length < 0:
                raise ValueError("declared_content_length must be >= 0")
            self.check_declared_length(declared_content_length)

        effective_run_cap = min(self._tracker.max_bytes_per_run, self._max_bytes_per_run)
        chunks = bytearray()

        while True:
            if declared_content_length is not None and len(chunks) >= declared_content_length:
                break
            if self._monotonic() >= self._deadline_monotonic:
                raise EgressTransportError("total request deadline exceeded during body")

            if declared_content_length is not None:
                remaining_declared = declared_content_length - len(chunks)
                want = min(chunk_size_bytes, remaining_declared)
            else:
                # At the per-response ceiling, one reserved probe byte tells EOF from overflow.
                per_resp_room = self._max_response_bytes - len(chunks)
                want = min(chunk_size_bytes, per_resp_room) if per_resp_room > 0 else 1

            granted = self._tracker.reserve_bytes(
                want,
                max_bytes_per_run=self._max_bytes_per_run,
                deadline_monotonic=self._deadline_monotonic,
                monotonic=self._monotonic,
            )
            if granted == 0:
                # Never read a body byte that the run budget cannot cover.
                raise EgressBudgetExceeded(f"run byte budget exhausted ({effective_run_cap})")

            try:
                chunk = stream.read(granted)
                if type(chunk) is not bytes:
                    raise TypeError(
                        "ReadableBodyStream.read() must return exact bytes, "
                        f"got {type(chunk).__name__}"
                    )
            except http.client.IncompleteRead as exc:
                # Bytes received before the failure are unknowable: keep the full reservation.
                self._tracker.reconcile_bytes(reserved=granted, actual=granted)
                self._charged_bytes += granted
                raise EgressIncompleteBodyError(f"incomplete HTTP body: {exc}") from exc
            except BaseException:
                # Bytes received before the failure are unknowable: keep the full reservation.
                self._tracker.reconcile_bytes(reserved=granted, actual=granted)
                self._charged_bytes += granted
                raise

            actual = min(len(chunk), granted)
            self._tracker.reconcile_bytes(reserved=granted, actual=actual)
            self._charged_bytes += actual
            if not chunk:
                if declared_content_length is not None and len(chunks) < declared_content_length:
                    raise EgressIncompleteBodyError(
                        f"incomplete HTTP body: premature EOF after {len(chunks)} of "
                        f"{declared_content_length} declared Content-Length bytes"
                    )
                break
            if len(chunk) > granted:
                raise EgressBudgetExceeded(
                    f"stream chunk {len(chunk)} bytes exceeded reserved budget {granted} bytes"
                )
            if declared_content_length is None and (self._max_response_bytes - len(chunks)) <= 0:
                raise EgressResponseTooLarge(
                    f"streamed response exceeded limit {self._max_response_bytes} bytes"
                )
            chunks.extend(chunk)

        return bytes(chunks)


@dataclass(frozen=True, slots=True)
class _ResponseBodyFraming:
    """Validated HTTP/1.1 response body framing derived strictly from status, method, headers."""

    mode: Literal["bodyless", "chunked", "content_length", "close_delimited"]
    content_length: int | None = None


def _parse_response_framing(
    *,
    method: Literal["GET", "HEAD"],
    status_code: int,
    headers: tuple[tuple[str, str], ...],
) -> _ResponseBodyFraming:
    """Validate HTTP response framing headers and return the canonical body framing mode.

    Rejects non-final, ambiguous, or malformed framing fail-closed:
    - Any 1xx informational status code exposed as a final response (or invalid status code)
    - Conflicting ``Transfer-Encoding`` and ``Content-Length`` in the same response
    - Multiple ``Transfer-Encoding`` headers or any transfer-coding other than ``chunked``
    - Multiple disagreeing ``Content-Length`` headers
    - Non-digit, negative, signed, comma-separated, or empty ``Content-Length`` values
    """
    if 100 <= status_code < 200:
        raise EgressTransportError(
            f"unexpected non-final HTTP {status_code} informational response"
        )
    if status_code < 200 or status_code > 599:
        raise EgressTransportError(f"invalid HTTP response status code: {status_code}")

    te_values = [value for key, value in headers if key.lower() == "transfer-encoding"]
    cl_values = [value for key, value in headers if key.lower() == "content-length"]

    if te_values and cl_values:
        raise EgressTransportError(
            "ambiguous HTTP framing: response contains both Transfer-Encoding and Content-Length"
        )

    is_chunked = False
    if te_values:
        if len(te_values) > 1:
            raise EgressTransportError(
                "ambiguous HTTP framing: multiple Transfer-Encoding headers are not permitted"
            )
        normalized_te = te_values[0].strip(" \t").lower()
        if normalized_te != "chunked":
            raise EgressTransportError(
                f"unsupported or ambiguous HTTP Transfer-Encoding: {te_values[0]!r}"
            )
        is_chunked = True

    parsed_length: int | None = None
    if cl_values:
        parsed_values: set[int] = set()
        for raw_cl in cl_values:
            token = raw_cl.strip(" \t")
            if not _CONTENT_LENGTH_RE.fullmatch(token):
                raise EgressTransportError(f"invalid HTTP Content-Length header: {raw_cl!r}")
            if len(token) > 4300:
                raise EgressTransportError("HTTP Content-Length exceeds digit limit")
            try:
                parsed_values.add(int(token))
            except ValueError:
                raise EgressTransportError("HTTP Content-Length exceeds digit limit") from None
        if len(parsed_values) > 1:
            raise EgressTransportError("ambiguous HTTP framing: conflicting Content-Length headers")
        parsed_length = next(iter(parsed_values))

    if method == "HEAD" or status_code in (204, 304):
        return _ResponseBodyFraming(mode="bodyless", content_length=None)
    if is_chunked:
        return _ResponseBodyFraming(mode="chunked", content_length=None)
    if parsed_length is not None:
        return _ResponseBodyFraming(mode="content_length", content_length=parsed_length)
    return _ResponseBodyFraming(mode="close_delimited", content_length=None)


def _require_readable_stream(stream_resp: TransportStreamResponse) -> ReadableBodyStream:
    stream = stream_resp.stream
    if stream is None or not callable(getattr(stream, "read", None)):
        raise TypeError("non-bodyless TransportStreamResponse must provide a readable stream")
    return stream


def _read_budgeted_framed_body(
    *,
    stream_resp: TransportStreamResponse,
    framing: _ResponseBodyFraming,
    byte_budget: StreamByteBudget,
    chunk_size_bytes: int,
) -> bytes:
    if framing.mode == "bodyless":
        return b""
    if framing.mode == "content_length":
        assert framing.content_length is not None
        if framing.content_length == 0:
            byte_budget.check_declared_length(0)
            return b""
        stream = _require_readable_stream(stream_resp)
        return byte_budget.read_stream(
            stream,
            chunk_size_bytes=chunk_size_bytes,
            declared_content_length=framing.content_length,
        )
    stream = _require_readable_stream(stream_resp)
    return byte_budget.read_stream(
        stream,
        chunk_size_bytes=chunk_size_bytes,
        declared_content_length=None,
    )


def _read_unbudgeted_framed_body(
    *,
    stream_resp: TransportStreamResponse,
    framing: _ResponseBodyFraming,
    max_response_bytes: int,
    chunk_size_bytes: int,
    deadline_monotonic: float,
    monotonic: Callable[[], float],
) -> bytes:
    if framing.mode == "bodyless":
        return b""
    if framing.mode == "content_length":
        assert framing.content_length is not None
        declared = framing.content_length
        if declared > max_response_bytes:
            raise EgressResponseTooLarge(
                f"declared Content-Length {declared} exceeds limit {max_response_bytes}"
            )
        if declared == 0:
            return b""
        stream = _require_readable_stream(stream_resp)
        chunks = bytearray()
        while len(chunks) < declared:
            if monotonic() >= deadline_monotonic:
                raise EgressTransportError("total request deadline exceeded during body")
            want = min(chunk_size_bytes, declared - len(chunks))
            try:
                chunk = stream.read(want)
            except http.client.IncompleteRead as exc:
                raise EgressIncompleteBodyError(f"incomplete HTTP body: {exc}") from exc
            if type(chunk) is not bytes:
                raise TypeError(
                    f"ReadableBodyStream.read() must return exact bytes, got {type(chunk).__name__}"
                )
            if not chunk:
                raise EgressIncompleteBodyError(
                    f"incomplete HTTP body: premature EOF after {len(chunks)} of "
                    f"{declared} declared Content-Length bytes"
                )
            chunks.extend(chunk)
            if len(chunks) > declared:
                raise EgressTransportError(
                    f"streamed response exceeded declared Content-Length {declared} bytes"
                )
        return bytes(chunks)

    stream = _require_readable_stream(stream_resp)
    chunks = bytearray()
    while True:
        if monotonic() >= deadline_monotonic:
            raise EgressTransportError("total request deadline exceeded during body")
        room = max_response_bytes - len(chunks)
        read_size = min(chunk_size_bytes, room) if room > 0 else 1
        try:
            chunk = stream.read(read_size)
        except http.client.IncompleteRead as exc:
            raise EgressIncompleteBodyError(f"incomplete HTTP body: {exc}") from exc
        if type(chunk) is not bytes:
            raise TypeError(
                f"ReadableBodyStream.read() must return exact bytes, got {type(chunk).__name__}"
            )
        if not chunk:
            break
        chunks.extend(chunk)
        if len(chunks) > max_response_bytes:
            raise EgressResponseTooLarge(
                f"streamed response exceeded limit {max_response_bytes} bytes"
            )
    return bytes(chunks)


@dataclass(frozen=True, slots=True)
class TransportRequest:
    """Validated, IP-pinned outbound HTTP/HTTPS request passed to the transport."""

    method: Literal["GET", "HEAD"]
    scheme: Literal["http", "https"]
    url: str
    hostname: str
    resolved_ip: str
    port: int
    request_target: str
    host_header: str
    headers: Mapping[str, str]
    connect_timeout_seconds: float
    read_timeout_seconds: float
    deadline_monotonic: float
    max_response_bytes: int
    chunk_size_bytes: int
    byte_budget: StreamByteBudget | None = None


@dataclass(frozen=True, slots=True)
class TransportStreamResponse:
    """Opened HTTP response head and readable stream for pre-read budgeted consumption."""

    status_code: int
    headers: tuple[tuple[str, str], ...]
    stream: ReadableBodyStream | None

    def get_header(self, name: str) -> str | None:
        """Return the first header value matching ``name`` case-insensitively."""
        target = name.lower()
        for key, value in self.headers:
            if key.lower() == target:
                return value
        return None


@dataclass(frozen=True, slots=True)
class TransportResponse:
    """Raw bounded HTTP response returned by a transport."""

    status_code: int
    headers: tuple[tuple[str, str], ...]
    body: bytes

    def get_header(self, name: str) -> str | None:
        """Return the first header value matching ``name`` case-insensitively."""
        target = name.lower()
        for key, value in self.headers:
            if key.lower() == target:
                return value
        return None


@runtime_checkable
class EgressTransport(Protocol):
    """Guarded streaming transport protocol required by :class:`SafeEgressClient`.

    Transports yield an open response head plus readable binary stream from
    :meth:`open_stream` so :class:`SafeEgressClient` drives every body read
    through :class:`StreamByteBudget`, atomically reserving run byte budget
    before each chunk read. Unguarded whole-body callables are rejected.

    Trust boundary: injected custom ``EgressTransport`` implementations are
    treated as trusted test or adapter boundaries. Runtime protocol checking
    validates interface shape, not whether a custom adapter eagerly reads body
    bytes inside ``open_stream()`` or honors the requested ``read(size)`` cap.
    Adapters must preserve separate header lines in ``TransportStreamResponse.headers``.
    Production callers should use the default :class:`PinnedHttpTransport`.
    """

    def open_stream(
        self,
        request: TransportRequest,
        /,
    ) -> AbstractContextManager[TransportStreamResponse]: ...


def _validate_egress_transport(transport: object) -> EgressTransport:
    if not isinstance(transport, EgressTransport) or not callable(
        getattr(transport, "open_stream", None)
    ):
        raise TypeError(
            "transport must implement the guarded streaming EgressTransport protocol "
            "(open_stream(request) -> ContextManager[TransportStreamResponse]); "
            "unguarded whole-body transports are not accepted by SafeEgressClient"
        )
    return transport


def _validate_stream_response(response: object) -> TransportStreamResponse:
    if not isinstance(response, TransportStreamResponse):
        raise TypeError("EgressTransport.open_stream() must yield a TransportStreamResponse")
    return response


@dataclass(frozen=True, slots=True)
class TlsTrustConfig:
    """Immutable TLS trust store configuration for :class:`PinnedHttpTransport`."""

    cafile: str | None = None
    capath: str | None = None
    cadata: str | bytes | None = None
    minimum_version: ssl.TLSVersion = ssl.TLSVersion.TLSv1_2

    def __post_init__(self) -> None:
        if self.minimum_version < ssl.TLSVersion.TLSv1_2:
            raise EgressPolicyViolation("TlsTrustConfig.minimum_version must be TLSv1_2 or higher")


def _assert_ssl_context_invariants(context: ssl.SSLContext) -> ssl.SSLContext:
    """Enforce verifying TLS client invariants at construction and immediately before every wrap."""
    if context.protocol != ssl.PROTOCOL_TLS_CLIENT:
        raise EgressPolicyViolation("TLS context must use PROTOCOL_TLS_CLIENT")
    if context.verify_mode != ssl.CERT_REQUIRED:
        raise EgressPolicyViolation("TLS context must enforce ssl.CERT_REQUIRED")
    if context.check_hostname is not True:
        raise EgressPolicyViolation("TLS context must enable check_hostname=True")
    if context.minimum_version < ssl.TLSVersion.TLSv1_2:
        raise EgressPolicyViolation("TLS context must enforce minimum_version >= TLSv1_2")
    if (context.verify_flags & _REQUIRED_TLS_VERIFY_FLAGS) != _REQUIRED_TLS_VERIFY_FLAGS:
        raise EgressPolicyViolation(
            "TLS context must enforce VERIFY_X509_PARTIAL_CHAIN and VERIFY_X509_STRICT"
        )
    if getattr(context, "keylog_filename", None) is not None:
        raise EgressPolicyViolation("TLS context must have keylog_filename=None")
    return context


def _build_owned_ssl_context(tls_config: TlsTrustConfig | None = None) -> ssl.SSLContext:
    """Build a privately owned verifying TLS context WITHOUT inheriting ``SSLKEYLOGFILE``."""
    cfg = tls_config or TlsTrustConfig()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = cfg.minimum_version
    context.verify_mode = ssl.CERT_REQUIRED
    context.check_hostname = True
    context.verify_flags |= _REQUIRED_TLS_VERIFY_FLAGS
    if cfg.cafile is not None or cfg.capath is not None or cfg.cadata is not None:
        context.load_verify_locations(cafile=cfg.cafile, capath=cfg.capath, cadata=cfg.cadata)
    else:
        context.load_default_certs(ssl.Purpose.SERVER_AUTH)
    return _assert_ssl_context_invariants(context)


class _DeadlineSocket:
    """Socket wrapper enforcing an absolute monotonic wall-clock deadline on every I/O op."""

    def __init__(
        self,
        sock: socket.socket,
        *,
        deadline: float,
        io_timeout: float,
        monotonic: Callable[[], float],
    ) -> None:
        self._sock = sock
        self._deadline = deadline
        self._io_timeout = io_timeout
        self._monotonic = monotonic
        self._closed = False

    def _apply_remaining_timeout(self, phase: str) -> float:
        remaining = self._deadline - self._monotonic()
        if remaining <= 0.0:
            raise TimeoutError(f"total request deadline exceeded {phase}")
        effective = min(self._io_timeout, remaining)
        self._sock.settimeout(effective)
        return effective

    def sendall(self, data: bytes | bytearray | memoryview, flags: int = 0) -> None:
        view = memoryview(data)
        total = len(view)
        sent = 0
        while sent < total:
            self._apply_remaining_timeout("during request write")
            chunk_sent = self._sock.send(view[sent:], flags)
            if chunk_sent <= 0:
                raise OSError("socket connection broken during request write")
            sent += chunk_sent

    def recv(self, bufsize: int, flags: int = 0) -> bytes:
        self._apply_remaining_timeout("during response read")
        return self._sock.recv(bufsize, flags)

    def force_close(self) -> None:
        """Unconditionally close the underlying OS socket."""
        if not self._closed:
            self._closed = True
            self._sock.close()


class _HttpLineError(Exception):
    """Internal error raised on malformed, oversized, or truncated HTTP/1.1 CRLF framing."""


class _BoundedSocketReader:
    """Bounded buffered reader over a :class:`_DeadlineSocket` with strict CRLF line parsing."""

    def __init__(self, sock: _DeadlineSocket) -> None:
        self._sock = sock
        self._buf = bytearray()

    def read_line_crlf(
        self,
        *,
        max_line_bytes: int,
        read_chunk_bytes: int = 4096,
    ) -> bytes | None:
        """Read one strict CRLF-terminated line without CRLF, or None on clean EOF at boundary."""
        if max_line_bytes < 0:
            raise _HttpLineError("HTTP line exceeded remaining section byte limit")
        if read_chunk_bytes < 1:
            raise ValueError("read_chunk_bytes must be >= 1")

        while True:
            lf_idx = self._buf.find(b"\n")
            if lf_idx != -1:
                if lf_idx > max_line_bytes + 1:
                    raise _HttpLineError(
                        f"HTTP line exceeded maximum length ({max_line_bytes} bytes)"
                    )
                if lf_idx == 0 or self._buf[lf_idx - 1] != 0x0D:
                    raise _HttpLineError("HTTP line terminated by bare LF instead of CRLF")
                line = bytes(self._buf[: lf_idx - 1])
                del self._buf[: lf_idx + 1]
                if b"\r" in line:
                    raise _HttpLineError("HTTP line contains bare CR byte")
                return line

            if len(self._buf) > max_line_bytes + 1:
                raise _HttpLineError(f"HTTP line exceeded maximum length ({max_line_bytes} bytes)")

            recv_size = min(read_chunk_bytes, max_line_bytes + 2 - len(self._buf))
            chunk = self._sock.recv(recv_size)
            if not chunk:
                if self._buf:
                    raise _HttpLineError("premature EOF before CRLF line terminator")
                return None
            self._buf.extend(chunk)

    def read_up_to(self, n: int) -> bytes:
        """Read at most ``n`` bytes from the buffer or socket without overshooting ``n``."""
        if n < 0:
            raise ValueError("n must be >= 0")
        if n == 0:
            return b""
        if self._buf:
            take = min(n, len(self._buf))
            data = bytes(self._buf[:take])
            del self._buf[:take]
            return data
        return self._sock.recv(n)

    def read_exact(self, n: int) -> bytes:
        """Read exactly ``n`` bytes or raise :class:`_HttpLineError` on premature EOF."""
        if n < 0:
            raise ValueError("n must be >= 0")
        if n == 0:
            return b""
        out = bytearray()
        while len(out) < n:
            chunk = self.read_up_to(n - len(out))
            if not chunk:
                raise _HttpLineError(
                    f"premature EOF after {len(out)} of {n} required framing bytes"
                )
            out.extend(chunk)
        return bytes(out)


def _serialize_http1_request(
    *,
    method: Literal["GET", "HEAD"],
    request_target: str,
    host_header: str,
    headers: Mapping[str, str],
) -> bytes:
    """Serialize a strict HTTP/1.1 request head, rejecting control bytes or invalid tokens."""
    if method not in ("GET", "HEAD"):
        raise EgressPolicyViolation(f"HTTP method {method!r} is not allowed")
    try:
        target_bytes = request_target.encode("ascii")
    except UnicodeEncodeError as exc:
        raise EgressTransportError("HTTP request target must be ASCII") from exc
    if not _REQUEST_TARGET_RE.fullmatch(target_bytes):
        raise EgressTransportError(f"invalid HTTP request target: {request_target!r}")

    ordered_headers: list[tuple[str, str]] = [("Host", host_header)]
    for key, value in headers.items():
        if key.lower() in ("host", "accept-encoding", "connection"):
            continue
        ordered_headers.append((key, value))
    ordered_headers.append(("Accept-Encoding", "identity"))
    ordered_headers.append(("Connection", "close"))

    lines = [method.encode("ascii") + b" " + target_bytes + b" HTTP/1.1\r\n"]
    for key, value in ordered_headers:
        try:
            key_bytes = key.encode("ascii")
            val_bytes = value.encode("latin-1")
        except UnicodeEncodeError as exc:
            raise EgressTransportError(f"invalid encoding in outbound header {key!r}") from exc
        if not _HTTP_TOKEN_RE.fullmatch(key_bytes):
            raise EgressTransportError(f"invalid outbound HTTP header name: {key!r}")
        if not _FIELD_VALUE_RE.fullmatch(val_bytes):
            raise EgressTransportError(f"invalid outbound HTTP header value for {key!r}")
        lines.append(key_bytes + b": " + val_bytes + b"\r\n")
    lines.append(b"\r\n")
    return b"".join(lines)


def _parse_strict_header_line(line: bytes) -> tuple[str, str]:
    """Parse one RFC 9112 field-line fail-closed, rejecting obs-fold and defective syntax."""
    if not line:
        raise EgressTransportError("empty HTTP header line")
    if line[0] in (0x20, 0x09):
        raise EgressTransportError(
            "malformed HTTP header: obsolete line folding (obs-fold) is not permitted"
        )
    colon = line.find(b":")
    if colon <= 0:
        raise EgressTransportError("malformed HTTP header line: missing field-name or colon")
    raw_name = line[:colon]
    raw_value = line[colon + 1 :]
    if not _HTTP_TOKEN_RE.fullmatch(raw_name):
        raise EgressTransportError(f"malformed HTTP header field-name: {raw_name!r}")
    if not _FIELD_VALUE_RE.fullmatch(raw_value):
        raise EgressTransportError(
            f"malformed HTTP header field-value for {raw_name.decode('ascii')!r}"
        )
    return raw_name.decode("ascii"), raw_value.strip(b" \t").decode("latin-1")


def _read_strict_response_head(
    reader: _BoundedSocketReader,
    *,
    deadline: float,
    monotonic: Callable[[], float],
) -> tuple[int, tuple[tuple[str, str], ...]]:
    """Parse a strict bounded HTTP/1.x final response head, handling interim 1xx fail-closed."""
    total_head_bytes = 0
    interim_count = 0

    while True:
        if monotonic() >= deadline:
            raise EgressTransportError("total request deadline exceeded before response headers")

        remaining = _MAX_HEADER_SECTION_BYTES - total_head_bytes
        if remaining < 2:
            raise EgressTransportError(
                f"HTTP response header section exceeded limit ({_MAX_HEADER_SECTION_BYTES} bytes)"
            )
        try:
            status_line = reader.read_line_crlf(
                max_line_bytes=min(_MAX_STATUS_LINE_BYTES, remaining - 2),
                read_chunk_bytes=min(4096, remaining),
            )
        except _HttpLineError as exc:
            raise EgressTransportError(f"malformed HTTP response status line: {exc}") from exc

        if status_line is None:
            if interim_count > 0:
                raise EgressTransportError(
                    "incomplete HTTP response: connection closed after interim 1xx response"
                )
            raise EgressTransportError(
                "incomplete HTTP response: connection closed before status line"
            )

        total_head_bytes += len(status_line) + 2
        status_match = _STATUS_LINE_RE.fullmatch(status_line)
        if status_match is None:
            raise EgressTransportError(f"malformed HTTP response status line: {status_line!r}")
        status_code = int(status_match.group(1))

        headers: list[tuple[str, str]] = []
        while True:
            if monotonic() >= deadline:
                raise EgressTransportError(
                    "total request deadline exceeded during response headers"
                )
            remaining = _MAX_HEADER_SECTION_BYTES - total_head_bytes
            if remaining < 2:
                raise EgressTransportError(
                    "HTTP response header section exceeded limit "
                    f"({_MAX_HEADER_SECTION_BYTES} bytes)"
                )
            try:
                line = reader.read_line_crlf(
                    max_line_bytes=min(_MAX_HEADER_LINE_BYTES, remaining - 2),
                    read_chunk_bytes=min(4096, remaining),
                )
            except _HttpLineError as exc:
                raise EgressTransportError(f"malformed HTTP response headers: {exc}") from exc

            if line is None:
                raise EgressTransportError(
                    "incomplete HTTP response headers: premature EOF before header terminator"
                )
            total_head_bytes += len(line) + 2
            if line == b"":
                break
            if len(headers) >= _MAX_HEADER_COUNT:
                raise EgressTransportError(
                    f"HTTP response exceeded maximum header count ({_MAX_HEADER_COUNT})"
                )
            headers.append(_parse_strict_header_line(line))

        if status_line.startswith(b"HTTP/1.0 ") and any(
            key.lower() == "transfer-encoding" for key, _ in headers
        ):
            raise EgressTransportError("Transfer-Encoding not permitted on HTTP/1.0 response")
        if status_code == 101:
            raise EgressTransportError("unsupported HTTP 101 Switching Protocols response")
        if 100 <= status_code < 200:
            if any(key.lower() in ("content-length", "transfer-encoding") for key, _ in headers):
                raise EgressTransportError(
                    f"invalid framing header on interim HTTP {status_code} response"
                )
            interim_count += 1
            if interim_count > _MAX_INTERIM_RESPONSES:
                raise EgressTransportError(
                    f"exceeded maximum interim 1xx HTTP responses ({_MAX_INTERIM_RESPONSES})"
                )
            continue

        return status_code, tuple(headers)


def _parse_strict_chunk_size_line(line: bytes) -> int:
    """Validate an RFC 9112 chunk-size line (hex digits + optional chunk-ext) fail-closed."""
    semi = line.find(b";")
    if semi == -1:
        raw_size = line
    else:
        raw_size = line[:semi].rstrip(b" \t")
        ext_part = line[semi:]
        if not _CHUNK_EXT_RE.fullmatch(ext_part):
            raise EgressIncompleteBodyError(
                f"malformed HTTP chunk extension in chunk-size line: {line!r}"
            )
    if not _CHUNK_SIZE_HEX_RE.fullmatch(raw_size):
        raise EgressIncompleteBodyError(f"malformed HTTP chunk size in chunk-size line: {line!r}")
    significant = raw_size.lstrip(b"0")
    if len(significant) > 16:
        raise EgressIncompleteBodyError(f"HTTP chunk size exceeds 64-bit bound: {raw_size!r}")
    return int(raw_size, 16)


class _StrictChunkedBodyStream:
    """Strict RFC 9112 bounded HTTP/1.1 chunked transfer-coding reader."""

    def __init__(self, reader: _BoundedSocketReader) -> None:
        self._reader = reader
        self._state: Literal["chunk_size", "chunk_data", "done"] = "chunk_size"
        self._chunk_remaining = 0
        self._framing_remaining = _MAX_CHUNK_FRAMING_BYTES

    def _line_limit(self, line_cap: int) -> int:
        if self._framing_remaining < 2:
            raise EgressIncompleteBodyError("HTTP chunk framing budget exceeded")
        return min(line_cap, self._framing_remaining - 2)

    def _consume_trailers(self) -> None:
        trailer_count = 0
        trailer_bytes = 0
        while True:
            remaining = _MAX_TRAILER_SECTION_BYTES - trailer_bytes
            if remaining < 2:
                raise EgressIncompleteBodyError(
                    "HTTP chunked trailer section exceeded maximum size "
                    f"({_MAX_TRAILER_SECTION_BYTES} bytes)"
                )
            max_line = self._line_limit(min(_MAX_HEADER_LINE_BYTES, remaining - 2))
            try:
                line = self._reader.read_line_crlf(
                    max_line_bytes=max_line,
                    read_chunk_bytes=min(256, remaining),
                )
            except _HttpLineError as exc:
                raise EgressIncompleteBodyError(
                    f"malformed or truncated HTTP chunked trailer: {exc}"
                ) from exc
            if line is None:
                raise EgressIncompleteBodyError(
                    "incomplete chunked HTTP body: premature EOF before trailer terminator"
                )
            self._framing_remaining -= len(line) + 2
            trailer_bytes += len(line) + 2
            if line == b"":
                return
            trailer_count += 1
            if trailer_count > _MAX_TRAILER_COUNT:
                raise EgressIncompleteBodyError(
                    f"HTTP chunked trailer exceeded maximum header count ({_MAX_TRAILER_COUNT})"
                )
            try:
                _parse_strict_header_line(line)
            except EgressTransportError as exc:
                raise EgressIncompleteBodyError(
                    f"malformed HTTP chunked trailer line: {exc}"
                ) from exc

    def read(self, size: int = 8192, /) -> bytes:
        if size < 0:
            raise ValueError("size must be >= 0")
        if size == 0 or self._state == "done":
            return b""

        try:
            while True:
                if self._state == "chunk_size":
                    try:
                        line = self._reader.read_line_crlf(
                            max_line_bytes=self._line_limit(_MAX_CHUNK_LINE_BYTES),
                            read_chunk_bytes=256,
                        )
                    except _HttpLineError as exc:
                        raise EgressIncompleteBodyError(
                            f"malformed or truncated HTTP chunk-size line: {exc}"
                        ) from exc
                    if line is None:
                        raise EgressIncompleteBodyError(
                            "incomplete chunked HTTP body: premature EOF before last-chunk"
                        )
                    self._framing_remaining -= len(line) + 2
                    chunk_size = _parse_strict_chunk_size_line(line)
                    if chunk_size == 0:
                        self._consume_trailers()
                        self._state = "done"
                        return b""
                    self._chunk_remaining = chunk_size
                    self._state = "chunk_data"

                to_read = min(size, self._chunk_remaining)
                data = self._reader.read_up_to(to_read)
                if not data:
                    raise EgressIncompleteBodyError(
                        "incomplete chunked HTTP body: premature EOF with "
                        f"{self._chunk_remaining} chunk bytes remaining"
                    )
                self._chunk_remaining -= len(data)
                if self._chunk_remaining == 0:
                    if self._framing_remaining < 2:
                        raise EgressIncompleteBodyError("HTTP chunk framing budget exceeded")
                    self._framing_remaining -= 2
                    try:
                        crlf = self._reader.read_exact(2)
                    except _HttpLineError as exc:
                        raise EgressIncompleteBodyError(
                            f"incomplete chunked HTTP body: missing CRLF after chunk data: {exc}"
                        ) from exc
                    if crlf != b"\r\n":
                        raise EgressIncompleteBodyError(
                            "malformed chunked HTTP body: expected CRLF after chunk data, "
                            f"got {crlf!r}"
                        )
                    self._state = "chunk_size"
                return data
        except ssl.SSLEOFError as exc:
            raise EgressIncompleteBodyError(
                f"incomplete HTTP body: unexpected TLS EOF without close_notify: {exc}"
            ) from exc


class _BoundedFixedLengthStream:
    """Strict bounded Content-Length body stream that never reads past declared length."""

    def __init__(self, reader: _BoundedSocketReader, *, declared_length: int) -> None:
        self._reader = reader
        self._remaining = declared_length

    def read(self, size: int = 8192, /) -> bytes:
        if size < 0:
            raise ValueError("size must be >= 0")
        if size == 0 or self._remaining == 0:
            return b""
        to_read = min(size, self._remaining)
        try:
            data = self._reader.read_up_to(to_read)
        except ssl.SSLEOFError as exc:
            raise EgressIncompleteBodyError(
                f"incomplete HTTP body: unexpected TLS EOF without close_notify: {exc}"
            ) from exc
        if not data:
            return b""
        self._remaining -= len(data)
        return data


class _BoundedCloseDelimitedStream:
    """Bounded close-delimited body stream that fails closed on unexpected TLS EOF."""

    def __init__(self, reader: _BoundedSocketReader) -> None:
        self._reader = reader

    def read(self, size: int = 8192, /) -> bytes:
        if size < 0:
            raise ValueError("size must be >= 0")
        if size == 0:
            return b""
        try:
            return self._reader.read_up_to(size)
        except ssl.SSLEOFError as exc:
            raise EgressIncompleteBodyError(
                f"incomplete HTTP body: unexpected TLS EOF without close_notify: {exc}"
            ) from exc


class PinnedHttpTransport:
    """Strict HTTP/1.1 transport pinned to validated IPs with zero env-proxy usage.

    Owns its internal verifying :class:`ssl.SSLContext` privately and never
    exposes it via a public property or retains a caller-owned mutable context.
    Every TLS invariant is re-verified immediately prior to every TLS wrap,
    with ``suppress_ragged_eofs=False`` so unclean TLS closes fail closed.
    """

    def __init__(
        self,
        *,
        tls_config: TlsTrustConfig | None = None,
        cafile: str | None = None,
        capath: str | None = None,
        cadata: str | bytes | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        if tls_config is not None and (
            cafile is not None or capath is not None or cadata is not None
        ):
            raise ValueError("pass either tls_config or cafile/capath/cadata, not both")
        effective_config = (
            tls_config
            if tls_config is not None
            else (
                TlsTrustConfig(cafile=cafile, capath=capath, cadata=cadata)
                if (cafile is not None or capath is not None or cadata is not None)
                else None
            )
        )
        self._ssl_context = _build_owned_ssl_context(effective_config)
        self._monotonic = monotonic or time.monotonic

    @contextlib.contextmanager
    def open_stream(
        self, request: TransportRequest
    ) -> Generator[TransportStreamResponse, None, None]:
        """Connect to the pinned IP, validate HTTP/1.1 framing, and yield a guarded body stream."""
        remaining = request.deadline_monotonic - self._monotonic()
        if remaining <= 0.0:
            raise EgressTransportError("total request deadline exceeded before connect")

        if request.scheme == "https":
            _assert_ssl_context_invariants(self._ssl_context)

        raw_request = _serialize_http1_request(
            method=request.method,
            request_target=request.request_target,
            host_header=request.host_header,
            headers=request.headers,
        )

        raw_sock: socket.socket | None = None
        deadline_sock: _DeadlineSocket | None = None
        in_body = False
        try:
            connect_timeout = min(request.connect_timeout_seconds, remaining)
            try:
                raw_sock = socket.create_connection(
                    (request.resolved_ip, request.port), connect_timeout
                )
            except OSError as exc:
                if self._monotonic() >= request.deadline_monotonic:
                    raise EgressTransportError(
                        "total request deadline exceeded during connect"
                    ) from exc
                raise EgressConnectError(
                    f"TCP connect failed to {request.resolved_ip}:{request.port}: {exc}"
                ) from exc

            active_sock: socket.socket = raw_sock
            if request.scheme == "https":
                tls_remaining = request.deadline_monotonic - self._monotonic()
                if tls_remaining <= 0.0:
                    raise EgressTransportError(
                        "total request deadline exceeded before TLS handshake"
                    )
                _assert_ssl_context_invariants(self._ssl_context)
                raw_sock.settimeout(min(request.connect_timeout_seconds, tls_remaining))
                active_sock = self._ssl_context.wrap_socket(
                    raw_sock,
                    server_hostname=request.hostname,
                    suppress_ragged_eofs=False,
                )
                raw_sock = active_sock
                if self._monotonic() >= request.deadline_monotonic:
                    raise EgressTransportError(
                        "total request deadline exceeded after TLS handshake"
                    )
            else:
                if self._monotonic() >= request.deadline_monotonic:
                    raise EgressTransportError("total request deadline exceeded after connect")

            deadline_sock = _DeadlineSocket(
                active_sock,
                deadline=request.deadline_monotonic,
                io_timeout=request.read_timeout_seconds,
                monotonic=self._monotonic,
            )

            if self._monotonic() >= request.deadline_monotonic:
                raise EgressTransportError("total request deadline exceeded before request write")

            deadline_sock.sendall(raw_request)

            reader = _BoundedSocketReader(deadline_sock)
            status_code, response_headers = _read_strict_response_head(
                reader,
                deadline=request.deadline_monotonic,
                monotonic=self._monotonic,
            )
            framing = _parse_response_framing(
                method=request.method,
                status_code=status_code,
                headers=response_headers,
            )

            stream: ReadableBodyStream | None
            if framing.mode == "bodyless":
                stream = None
            elif framing.mode == "chunked":
                stream = _StrictChunkedBodyStream(reader)
            elif framing.mode == "content_length":
                assert framing.content_length is not None
                stream = _BoundedFixedLengthStream(reader, declared_length=framing.content_length)
            else:
                stream = _BoundedCloseDelimitedStream(reader)

            in_body = True
            yield TransportStreamResponse(
                status_code=status_code,
                headers=response_headers,
                stream=stream,
            )
        except EgressError:
            raise
        except http.client.IncompleteRead as exc:
            raise EgressIncompleteBodyError(f"incomplete HTTP body: {exc}") from exc
        except ssl.SSLEOFError as exc:
            if in_body:
                raise EgressIncompleteBodyError(
                    f"incomplete HTTP body: unexpected TLS EOF without close_notify: {exc}"
                ) from exc
            raise EgressTransportError(
                f"outbound TLS connection closed without close_notify: {exc}"
            ) from exc
        except TimeoutError as exc:
            if self._monotonic() >= request.deadline_monotonic or "deadline" in str(exc):
                raise EgressTransportError(f"total request deadline exceeded: {exc}") from exc
            raise EgressTransportError(f"outbound fetch timed out: {exc}") from exc
        except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
            raise EgressTransportError(f"outbound fetch failed: {exc}") from exc
        finally:
            if deadline_sock is not None:
                deadline_sock.force_close()
            elif raw_sock is not None:
                raw_sock.close()

    def __call__(self, request: TransportRequest) -> TransportResponse:
        """Execute a single standalone pinned HTTP/HTTPS request with strict framing checks."""
        with self.open_stream(request) as stream_resp:
            framing = _parse_response_framing(
                method=request.method,
                status_code=stream_resp.status_code,
                headers=stream_resp.headers,
            )
            if request.byte_budget is not None:
                body_bytes = _read_budgeted_framed_body(
                    stream_resp=stream_resp,
                    framing=framing,
                    byte_budget=request.byte_budget,
                    chunk_size_bytes=request.chunk_size_bytes,
                )
            else:
                body_bytes = _read_unbudgeted_framed_body(
                    stream_resp=stream_resp,
                    framing=framing,
                    max_response_bytes=request.max_response_bytes,
                    chunk_size_bytes=request.chunk_size_bytes,
                    deadline_monotonic=request.deadline_monotonic,
                    monotonic=self._monotonic,
                )
            return TransportResponse(
                status_code=stream_resp.status_code,
                headers=stream_resp.headers,
                body=body_bytes,
            )


def normalize_response_text(text: str) -> str:
    """Normalize text for deterministic hashing and whitespace-tolerant matching."""
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    return _WHITESPACE_RE.sub(" ", unified).strip()


def _page_codec(content_type: str) -> str:
    """Return the fixed codec for a page, or UTF-8 if ``content_type`` declares no charset.

    Only a parameter whose whole name is ``charset`` declares one.
    """
    if "charset" not in content_type.lower():
        return "utf-8"
    values: list[str] = []
    others = [content_type.partition(";")[0]]
    for name, quoted, rest in _PARAMETER_RE.findall(content_type):
        if name.rstrip(" \t").lower() == "charset":
            values.append((quoted + rest).strip(" \t"))
        else:
            others.append(f";{name}={rest}" if name else f";{rest}")
    clear = _CONTENT_TYPE_RE.fullmatch(content_type) is not None and not any(
        map(_UNCLEAR_CHARSET_RE.search, others)
    )
    if clear and not values:
        return "utf-8"
    label = _CHARSET_LABEL_RE.fullmatch(values[0]) if clear and len(values) == 1 else None
    codec = _PAGE_CODECS.get(label[2].lower()) if label is not None else None
    if codec is None:
        # Never put the page's own charset name in the message.
        raise EgressCharsetError("response charset is malformed or not supported")
    return codec


def _decode_bounded_text(body: bytes, content_type: str, max_chars: int) -> str:
    decoded = body.decode(_page_codec(content_type), errors="replace")
    if len(decoded) > max_chars:
        return decoded[:max_chars]
    return decoded


class ProxyReceipt(BaseModel):
    """Immutable, hash-chained receipt recorded for an outbound egress fetch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    receipt_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str = Field(min_length=1, max_length=128)
    agent_id: str = Field(min_length=1, max_length=128)
    url: str = Field(min_length=1, max_length=4096)
    final_url: str = Field(min_length=1, max_length=4096)
    resolved_ip: str = Field(min_length=1, max_length=64)
    status_code: int = Field(ge=100, le=599)
    ts_ms: int = Field(ge=0)
    content_type: str = Field(default="")
    byte_length: int = Field(ge=0)
    body_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    normalized_text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prev_chain_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    chain_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class VerifiedReceiptEntry:
    """Receipt and exact stored text verified against the hash chain under a single lock."""

    receipt: ProxyReceipt
    raw_text: str
    normalized_text: str
    chain_head_sha256: str


def compute_proxy_receipt_id(
    *,
    run_id: str,
    agent_id: str,
    url: str,
    final_url: str,
    resolved_ip: str,
    status_code: int,
    ts_ms: int,
    content_type: str,
    byte_length: int,
    body_sha256: str,
    raw_text_sha256: str,
    normalized_text_sha256: str,
    prev_chain_sha256: str,
) -> str:
    """Compute the deterministic content-addressed identifier for a ProxyReceipt."""
    payload: dict[str, object] = {
        "run_id": run_id,
        "agent_id": agent_id,
        "url": url,
        "final_url": final_url,
        "resolved_ip": resolved_ip,
        "status_code": status_code,
        "ts_ms": ts_ms,
        "content_type": content_type,
        "byte_length": byte_length,
        "body_sha256": body_sha256,
        "raw_text_sha256": raw_text_sha256,
        "normalized_text_sha256": normalized_text_sha256,
        "prev_chain_sha256": prev_chain_sha256,
    }
    return hashlib.sha256(
        OSINT_RECEIPT_DOMAIN.encode("utf-8") + b"\0" + canonical_json_bytes(payload)
    ).hexdigest()


def compute_chain_sha256(
    prev_chain_sha256: str, receipt_without_chain: Mapping[str, object]
) -> str:
    """Compute the tamper-evident hash-chain link for a receipt."""
    return hashlib.sha256(
        OSINT_CHAIN_DOMAIN.encode("utf-8")
        + b"\0"
        + prev_chain_sha256.encode("utf-8")
        + b"\0"
        + canonical_json_bytes(receipt_without_chain)
    ).hexdigest()


class ProxyReceiptLog:
    """Append-only, hash-chained log of outbound fetch receipts and bounded text.

    Every receipt commits to BOTH the exact bounded decoded text digest
    (``raw_text_sha256``) and the whitespace-normalized text digest
    (``normalized_text_sha256``) inside the receipt ID and hash chain.

    Tamper model note: in-memory hash-chain verification detects partial entry
    mutation, metadata tampering, whitespace-only text mutation, and orphan
    index insertion. Detecting a wholesale rewrite of the entire log requires
    anchoring ``head_chain_sha256`` outside the log (e.g., in an external
    checkpoint or orchestrator ledger) and passing ``expected_head_sha256`` to
    :meth:`verify_chain_or_raise` or :meth:`get_verified_entry`.
    """

    def __init__(self, run_id: str, *, max_stored_text_chars: int = 262_144) -> None:
        if not run_id.strip():
            raise ValueError("run_id must be non-empty")
        if max_stored_text_chars < 64:
            raise ValueError("max_stored_text_chars must be >= 64")
        self._run_id = run_id
        self._max_stored_text_chars = max_stored_text_chars
        self._lock = threading.Lock()
        self._receipts: list[ProxyReceipt] = []
        self._by_id: dict[str, ProxyReceipt] = {}
        self._text_by_id: dict[str, str] = {}
        self._normalized_text_by_id: dict[str, str] = {}
        self._head_chain_sha256: str = GENESIS_CHAIN_SHA256

    @property
    def run_id(self) -> str:
        """Return the run identifier bound to this receipt log."""
        return self._run_id

    @property
    def head_chain_sha256(self) -> str:
        """Return the latest hash-chain digest (or genesis if empty)."""
        with self._lock:
            return self._head_chain_sha256

    @property
    def receipts(self) -> tuple[ProxyReceipt, ...]:
        """Return an immutable snapshot of recorded receipts in append order."""
        with self._lock:
            return tuple(self._receipts)

    def __len__(self) -> int:
        with self._lock:
            return len(self._receipts)

    def record(
        self,
        *,
        agent_id: str,
        url: str,
        final_url: str,
        resolved_ip: str,
        status_code: int,
        ts_ms: int,
        content_type: str,
        body: bytes,
    ) -> ProxyReceipt:
        """Record an immutable receipt and bounded decoded text into the hash chain.

        Raises :class:`EgressCharsetError` before anything is recorded if ``content_type``
        names a charset that is malformed or not supported.
        """
        body_sha256 = hashlib.sha256(body).hexdigest()
        decoded_text = _decode_bounded_text(body, content_type, self._max_stored_text_chars)
        raw_text_sha256 = sha256_text(decoded_text)
        normalized_text = normalize_response_text(decoded_text)
        normalized_text_sha256 = sha256_text(normalized_text)

        with self._lock:
            prev_chain = self._head_chain_sha256
            receipt_id = compute_proxy_receipt_id(
                run_id=self._run_id,
                agent_id=agent_id,
                url=url,
                final_url=final_url,
                resolved_ip=resolved_ip,
                status_code=status_code,
                ts_ms=ts_ms,
                content_type=content_type,
                byte_length=len(body),
                body_sha256=body_sha256,
                raw_text_sha256=raw_text_sha256,
                normalized_text_sha256=normalized_text_sha256,
                prev_chain_sha256=prev_chain,
            )
            body_fields: dict[str, object] = {
                "receipt_id": receipt_id,
                "run_id": self._run_id,
                "agent_id": agent_id,
                "url": url,
                "final_url": final_url,
                "resolved_ip": resolved_ip,
                "status_code": status_code,
                "ts_ms": ts_ms,
                "content_type": content_type,
                "byte_length": len(body),
                "body_sha256": body_sha256,
                "raw_text_sha256": raw_text_sha256,
                "normalized_text_sha256": normalized_text_sha256,
                "prev_chain_sha256": prev_chain,
            }
            chain_sha256 = compute_chain_sha256(prev_chain, body_fields)
            receipt = ProxyReceipt(
                receipt_id=receipt_id,
                run_id=self._run_id,
                agent_id=agent_id,
                url=url,
                final_url=final_url,
                resolved_ip=resolved_ip,
                status_code=status_code,
                ts_ms=ts_ms,
                content_type=content_type,
                byte_length=len(body),
                body_sha256=body_sha256,
                raw_text_sha256=raw_text_sha256,
                normalized_text_sha256=normalized_text_sha256,
                prev_chain_sha256=prev_chain,
                chain_sha256=chain_sha256,
            )
            self._receipts.append(receipt)
            self._by_id[receipt_id] = receipt
            self._text_by_id[receipt_id] = decoded_text
            self._normalized_text_by_id[receipt_id] = normalized_text
            self._head_chain_sha256 = chain_sha256
            return receipt

    def get_receipt(self, receipt_id: str) -> ProxyReceipt | None:
        """Look up a recorded receipt by its identifier."""
        with self._lock:
            return self._by_id.get(receipt_id)

    def get_text(self, receipt_id: str) -> str | None:
        """Return the bounded decoded response text stored for ``receipt_id``."""
        with self._lock:
            return self._text_by_id.get(receipt_id)

    def get_normalized_text(self, receipt_id: str) -> str | None:
        """Return the whitespace-normalized text stored for ``receipt_id``."""
        with self._lock:
            return self._normalized_text_by_id.get(receipt_id)

    def _verify_chain_locked(self, *, expected_head_sha256: str | None = None) -> None:
        expected_prev = GENESIS_CHAIN_SHA256
        seen_ids: set[str] = set()
        for index, receipt in enumerate(self._receipts):
            if receipt.run_id != self._run_id:
                raise ReceiptLogTamperedError(
                    f"receipt run_id mismatch at index {index}: expected {self._run_id!r}"
                )
            if receipt.prev_chain_sha256 != expected_prev:
                raise ReceiptLogTamperedError(
                    f"chain link mismatch at index {index}: expected {expected_prev}"
                )
            expected_id = compute_proxy_receipt_id(
                run_id=receipt.run_id,
                agent_id=receipt.agent_id,
                url=receipt.url,
                final_url=receipt.final_url,
                resolved_ip=receipt.resolved_ip,
                status_code=receipt.status_code,
                ts_ms=receipt.ts_ms,
                content_type=receipt.content_type,
                byte_length=receipt.byte_length,
                body_sha256=receipt.body_sha256,
                raw_text_sha256=receipt.raw_text_sha256,
                normalized_text_sha256=receipt.normalized_text_sha256,
                prev_chain_sha256=receipt.prev_chain_sha256,
            )
            if receipt.receipt_id != expected_id:
                raise ReceiptLogTamperedError(f"receipt_id mismatch at index {index}")

            without_chain = receipt.model_dump(mode="python", exclude={"chain_sha256"})
            expected_chain = compute_chain_sha256(expected_prev, without_chain)
            if receipt.chain_sha256 != expected_chain:
                raise ReceiptLogTamperedError(f"chain_sha256 mismatch at index {index}")

            if receipt.receipt_id in seen_ids:
                raise ReceiptLogTamperedError(f"duplicate receipt_id at index {index}")
            seen_ids.add(receipt.receipt_id)

            indexed = self._by_id.get(receipt.receipt_id)
            if indexed != receipt:
                raise ReceiptLogTamperedError(f"receipt index mismatch at index {index}")

            stored_text = self._text_by_id.get(receipt.receipt_id)
            if stored_text is None:
                raise ReceiptLogTamperedError(f"missing stored text at index {index}")
            if sha256_text(stored_text) != receipt.raw_text_sha256:
                raise ReceiptLogTamperedError(f"exact stored text digest mismatch at index {index}")
            actual_normalized = normalize_response_text(stored_text)
            if sha256_text(actual_normalized) != receipt.normalized_text_sha256:
                raise ReceiptLogTamperedError(
                    f"normalized stored text digest mismatch at index {index}"
                )
            cached_normalized = self._normalized_text_by_id.get(receipt.receipt_id)
            if cached_normalized != actual_normalized:
                raise ReceiptLogTamperedError(f"normalized text cache mismatch at index {index}")

            expected_prev = receipt.chain_sha256

        if set(self._by_id.keys()) != seen_ids:
            raise ReceiptLogTamperedError("orphan or extra entry detected in receipt index")
        if set(self._text_by_id.keys()) != seen_ids:
            raise ReceiptLogTamperedError("orphan or extra entry detected in stored text map")
        if set(self._normalized_text_by_id.keys()) != seen_ids:
            raise ReceiptLogTamperedError("orphan or extra entry detected in normalized text cache")
        if expected_prev != self._head_chain_sha256:
            raise ReceiptLogTamperedError("head_chain_sha256 does not match receipt chain tail")
        if expected_head_sha256 is not None and self._head_chain_sha256 != expected_head_sha256:
            raise ReceiptLogTamperedError("head_chain_sha256 does not match external head anchor")

    def verify_chain_or_raise(self, *, expected_head_sha256: str | None = None) -> None:
        """Verify receipt IDs, hash chain continuity, index membership, and stored-text digests."""
        with self._lock:
            self._verify_chain_locked(expected_head_sha256=expected_head_sha256)

    def get_verified_entry(
        self,
        receipt_id: str,
        *,
        expected_head_sha256: str | None = None,
    ) -> VerifiedReceiptEntry | None:
        """Atomically verify the full hash chain and return the verified receipt + exact text."""
        with self._lock:
            self._verify_chain_locked(expected_head_sha256=expected_head_sha256)
            receipt = self._by_id.get(receipt_id)
            if receipt is None:
                return None
            return VerifiedReceiptEntry(
                receipt=receipt,
                raw_text=self._text_by_id[receipt_id],
                normalized_text=self._normalized_text_by_id[receipt_id],
                chain_head_sha256=self._head_chain_sha256,
            )

    def verify_integrity(self, *, expected_head_sha256: str | None = None) -> bool:
        """Return True if the entire receipt log and stored text pass verification."""
        try:
            self.verify_chain_or_raise(expected_head_sha256=expected_head_sha256)
        except ReceiptLogTamperedError:
            return False
        return True


class EgressBudgetTracker:
    """Thread-safe run-level request, byte, and connection-attempt budget tracker.

    Each ``run_id`` binds a single shared :class:`EgressBudgetTracker` along
    with its immutable run-wide limits via the run-scoped tracker registry, so
    creating multiple :class:`SafeEgressClient` instances for the same
    ``run_id`` cannot silently bypass run-wide request or byte budgets.
    Domain counts key strictly on exact canonical lowercase hostname.
    """

    def __init__(
        self,
        run_id: str,
        *,
        max_requests_per_run: int = 100,
        max_requests_per_domain: int = 20,
        max_bytes_per_run: int = 50_000_000,
    ) -> None:
        if not run_id.strip():
            raise ValueError("run_id must be non-empty")
        if max_requests_per_run < 1:
            raise ValueError("max_requests_per_run must be >= 1")
        if max_requests_per_domain < 1:
            raise ValueError("max_requests_per_domain must be >= 1")
        if max_bytes_per_run < 1:
            raise ValueError("max_bytes_per_run must be >= 1")
        self._run_id = run_id
        self._max_requests_per_run = max_requests_per_run
        self._max_requests_per_domain = max_requests_per_domain
        self._max_bytes_per_run = max_bytes_per_run
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._total_requests = 0
        self._total_bytes = 0
        self._reserved_bytes = 0
        self._total_connect_attempts = 0
        self._domain_requests: dict[str, int] = {}
        self._invalidated = False

    def _assert_active_locked(self) -> None:
        if self._invalidated:
            raise EgressPolicyViolation(
                f"EgressBudgetTracker for run_id {self._run_id!r} has been invalidated"
            )

    def invalidate(self) -> None:
        """Permanently invalidate this tracker so every later budget operation fails closed.

        Invalidation is one-way and is refused with
        :class:`RunBudgetTrackerActiveError` while any in-flight fetch lease is
        active on this tracker.
        """
        with _RUN_BUDGET_REGISTRY_LOCK:
            active_leases = _tracker_active_lease_count_locked(self)
            if active_leases > 0:
                raise RunBudgetTrackerActiveError(
                    f"cannot invalidate EgressBudgetTracker for run_id {self._run_id!r} "
                    f"while {active_leases} in-flight fetch lease(s) remain active"
                )
            with self._cond:
                self._invalidated = True
                self._cond.notify_all()

    @property
    def is_active(self) -> bool:
        """Return True while this tracker has not been invalidated by a run reset."""
        with self._lock:
            return not self._invalidated

    @property
    def live_client_count(self) -> int:
        """Return the count of live, unclosed SafeEgressClient instances bound to this tracker."""
        with _RUN_BUDGET_REGISTRY_LOCK:
            clients = _TRACKER_LIVE_CLIENTS.get(self)
            return len(clients) if clients is not None else 0

    @property
    def active_fetch_count(self) -> int:
        """Return the count of in-flight fetch leases currently active on this tracker."""
        with _RUN_BUDGET_REGISTRY_LOCK:
            return _tracker_active_lease_count_locked(self)

    @property
    def run_id(self) -> str:
        """Return the run identifier bound to this budget tracker."""
        return self._run_id

    @property
    def max_requests_per_run(self) -> int:
        """Return the immutable run-wide request limit bound to this tracker."""
        return self._max_requests_per_run

    @property
    def max_requests_per_domain(self) -> int:
        """Return the immutable per-hostname request limit bound to this tracker."""
        return self._max_requests_per_domain

    @property
    def max_bytes_per_run(self) -> int:
        """Return the immutable run-wide response byte limit bound to this tracker."""
        return self._max_bytes_per_run

    @property
    def total_requests(self) -> int:
        """Return total outbound requests consumed across all clients sharing this tracker."""
        with self._lock:
            return self._total_requests

    @property
    def total_bytes(self) -> int:
        """Return total outbound response bytes consumed across all clients sharing this tracker."""
        with self._lock:
            return self._total_bytes

    @property
    def reserved_bytes(self) -> int:
        """Return total bytes currently reserved by in-flight streaming chunk reads."""
        with self._lock:
            return self._reserved_bytes

    @property
    def total_connect_attempts(self) -> int:
        """Return total TCP/transport connect attempts recorded across all clients."""
        with self._lock:
            return self._total_connect_attempts

    def domain_request_count(self, hostname: str) -> int:
        """Return outbound requests consumed so far for exact lowercase ``hostname``."""
        with self._lock:
            return self._domain_requests.get(hostname.lower(), 0)

    def committed_remaining_bytes(self, *, max_bytes_per_run: int | None = None) -> int:
        """Return remaining run-wide response byte budget based on committed bytes."""
        effective_max_bytes = (
            min(self._max_bytes_per_run, max_bytes_per_run)
            if max_bytes_per_run is not None
            else self._max_bytes_per_run
        )
        with self._lock:
            self._assert_active_locked()
            return max(0, effective_max_bytes - self._total_bytes)

    def remaining_bytes(self, *, max_bytes_per_run: int | None = None) -> int:
        """Return remaining unreserved run-wide response byte budget under effective limits."""
        effective_max_bytes = (
            min(self._max_bytes_per_run, max_bytes_per_run)
            if max_bytes_per_run is not None
            else self._max_bytes_per_run
        )
        with self._lock:
            self._assert_active_locked()
            return max(0, effective_max_bytes - (self._total_bytes + self._reserved_bytes))

    def consume_request(
        self,
        hostname: str,
        *,
        max_requests_per_run: int | None = None,
        max_requests_per_domain: int | None = None,
        max_bytes_per_run: int | None = None,
    ) -> None:
        """Atomically check and charge one request against run-bound and exact-hostname budgets."""
        key = hostname.lower()
        effective_max_run = (
            min(self._max_requests_per_run, max_requests_per_run)
            if max_requests_per_run is not None
            else self._max_requests_per_run
        )
        effective_max_domain = (
            min(self._max_requests_per_domain, max_requests_per_domain)
            if max_requests_per_domain is not None
            else self._max_requests_per_domain
        )
        effective_max_bytes = (
            min(self._max_bytes_per_run, max_bytes_per_run)
            if max_bytes_per_run is not None
            else self._max_bytes_per_run
        )
        with self._lock:
            self._assert_active_locked()
            if self._total_bytes >= effective_max_bytes:
                raise EgressBudgetExceeded(f"run byte budget exhausted ({effective_max_bytes})")
            if self._total_requests >= effective_max_run:
                raise EgressBudgetExceeded(f"run request budget exhausted ({effective_max_run})")
            current_domain = self._domain_requests.get(key, 0)
            if current_domain >= effective_max_domain:
                raise EgressBudgetExceeded(
                    f"domain request budget exhausted for {key} ({effective_max_domain})"
                )
            self._total_requests += 1
            self._domain_requests[key] = current_domain + 1

    def reserve_bytes(
        self,
        requested_bytes: int,
        *,
        max_bytes_per_run: int | None = None,
        deadline_monotonic: float | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> int:
        """Atomically reserve up to ``requested_bytes`` for an in-flight streaming read.

        Waits on the condition variable when all remaining capacity is only
        temporarily reserved by concurrent readers, and returns ``0`` once
        committed bytes have reached the effective run cap.
        """
        if requested_bytes < 1:
            raise ValueError("requested_bytes must be >= 1")
        effective_max_bytes = (
            min(self._max_bytes_per_run, max_bytes_per_run)
            if max_bytes_per_run is not None
            else self._max_bytes_per_run
        )
        with self._cond:
            while True:
                self._assert_active_locked()
                if self._total_bytes >= effective_max_bytes:
                    return 0
                available = effective_max_bytes - (self._total_bytes + self._reserved_bytes)
                if available > 0:
                    granted = min(requested_bytes, available)
                    self._reserved_bytes += granted
                    return granted
                wait_timeout = 0.05
                if deadline_monotonic is not None:
                    remaining = deadline_monotonic - monotonic()
                    if remaining <= 0.0:
                        raise EgressTransportError(
                            "total request deadline exceeded waiting for run byte budget"
                        )
                    wait_timeout = min(wait_timeout, remaining)
                self._cond.wait(timeout=wait_timeout)

    def reconcile_bytes(self, *, reserved: int, actual: int) -> None:
        """Reconcile a prior streaming reservation, keeping ``actual`` bytes debited."""
        if reserved < 0 or actual < 0 or actual > reserved:
            raise ValueError(
                f"invalid reservation reconciliation: reserved={reserved}, actual={actual}"
            )
        with self._cond:
            self._reserved_bytes = max(0, self._reserved_bytes - reserved)
            self._total_bytes += actual
            self._cond.notify_all()

    def consume_bytes(
        self,
        byte_count: int,
        *,
        max_bytes_per_run: int | None = None,
    ) -> None:
        """Atomically check and charge ``byte_count`` directly against the run byte budget.

        Note: :class:`SafeEgressClient` never uses post-read charging; it
        enforces pre-read chunk reservations exclusively via
        :class:`StreamByteBudget`.
        """
        if byte_count < 0:
            raise ValueError("byte_count must be >= 0")
        effective_max_bytes = (
            min(self._max_bytes_per_run, max_bytes_per_run)
            if max_bytes_per_run is not None
            else self._max_bytes_per_run
        )
        with self._cond:
            self._assert_active_locked()
            in_flight = self._total_bytes + self._reserved_bytes
            if in_flight + byte_count > effective_max_bytes:
                self._total_bytes += max(0, effective_max_bytes - in_flight)
                self._cond.notify_all()
                raise EgressBudgetExceeded(
                    f"run byte budget exhausted ({in_flight + byte_count} > {effective_max_bytes})"
                )
            self._total_bytes += byte_count
            self._cond.notify_all()

    def record_connect_attempt(self) -> None:
        """Increment explicit connection attempt accounting."""
        with self._lock:
            self._assert_active_locked()
            self._total_connect_attempts += 1


_RUN_BUDGET_REGISTRY_LOCK = threading.RLock()
_RUN_BUDGET_REGISTRY: dict[str, EgressBudgetTracker] = {}
_TRACKER_LIVE_CLIENTS: weakref.WeakKeyDictionary[
    EgressBudgetTracker, weakref.WeakSet[SafeEgressClient]
] = weakref.WeakKeyDictionary()
_TRACKER_ACTIVE_LEASES: weakref.WeakKeyDictionary[EgressBudgetTracker, int] = (
    weakref.WeakKeyDictionary()
)


def _attach_client_locked(tracker: EgressBudgetTracker, client: SafeEgressClient) -> None:
    if not tracker.is_active:
        raise EgressPolicyViolation(
            f"cannot bind invalidated EgressBudgetTracker for run_id {tracker.run_id!r}"
        )
    clients = _TRACKER_LIVE_CLIENTS.get(tracker)
    if clients is None:
        new_clients: weakref.WeakSet[SafeEgressClient] = weakref.WeakSet()
        _TRACKER_LIVE_CLIENTS[tracker] = new_clients
        clients = new_clients
    clients.add(client)


def _detach_client_locked(tracker: EgressBudgetTracker, client: SafeEgressClient) -> None:
    clients = _TRACKER_LIVE_CLIENTS.get(tracker)
    if clients is not None:
        clients.discard(client)


def _tracker_live_client_count_locked(tracker: EgressBudgetTracker) -> int:
    clients = _TRACKER_LIVE_CLIENTS.get(tracker)
    return len(clients) if clients is not None else 0


def _tracker_active_lease_count_locked(tracker: EgressBudgetTracker) -> int:
    return _TRACKER_ACTIVE_LEASES.get(tracker, 0)


def _acquire_tracker_lease_locked(tracker: EgressBudgetTracker) -> None:
    _TRACKER_ACTIVE_LEASES[tracker] = _TRACKER_ACTIVE_LEASES.get(tracker, 0) + 1


def _release_tracker_lease_locked(tracker: EgressBudgetTracker) -> None:
    current = _TRACKER_ACTIVE_LEASES.get(tracker, 0)
    if current <= 1:
        _TRACKER_ACTIVE_LEASES.pop(tracker, None)
    else:
        _TRACKER_ACTIVE_LEASES[tracker] = current - 1


def get_run_budget_tracker(
    run_id: str,
    *,
    policy: EgressPolicy | None = None,
) -> EgressBudgetTracker:
    """Return the single run-bound :class:`EgressBudgetTracker` for ``run_id``."""
    if not run_id.strip():
        raise ValueError("run_id must be non-empty")
    active_policy = policy or EgressPolicy()
    with _RUN_BUDGET_REGISTRY_LOCK:
        existing = _RUN_BUDGET_REGISTRY.get(run_id)
        if existing is not None:
            return existing
        tracker = EgressBudgetTracker(
            run_id=run_id,
            max_requests_per_run=active_policy.max_requests_per_run,
            max_requests_per_domain=active_policy.max_requests_per_domain,
            max_bytes_per_run=active_policy.max_bytes_per_run,
        )
        _RUN_BUDGET_REGISTRY[run_id] = tracker
        return tracker


def _reset_targets_locked(run_id: str | None) -> list[tuple[str, EgressBudgetTracker]]:
    if run_id is None:
        return list(_RUN_BUDGET_REGISTRY.items())
    tracker = _RUN_BUDGET_REGISTRY.get(run_id)
    return [] if tracker is None else [(run_id, tracker)]


def reset_run_budget_tracker(run_id: str | None = None, *, force: bool = False) -> None:
    """Clear a single run's bound budget tracker (or all trackers when ``run_id`` is None).

    A ``run_id`` can never have two active trackers at once:

    - Fails closed with :class:`RunBudgetTrackerActiveError` whenever any
      in-flight fetch lease is active on a targeted tracker, even when
      ``force=True``.
    - By default (``force=False``), also fails closed with
      :class:`RunBudgetTrackerActiveError` while any live, unclosed
      :class:`SafeEgressClient` remains attached to a targeted tracker, leaving
      the registry untouched.
    - ``force=True`` is restricted strictly to idle clients with zero active
      fetch leases: every removed tracker is permanently invalidated so any
      still-attached idle client fails closed on its next fetch or budget op.
    """
    if not force:
        with _RUN_BUDGET_REGISTRY_LOCK:
            targets_preview = _reset_targets_locked(run_id)
            has_active_leases = any(
                _tracker_active_lease_count_locked(tracker) > 0 for _, tracker in targets_preview
            )
            needs_gc = (not has_active_leases) and any(
                _tracker_live_client_count_locked(tracker) > 0 for _, tracker in targets_preview
            )
        if needs_gc:
            # Released-but-uncollected clients (reference cycles) must not block a reset.
            gc.collect()

    with _RUN_BUDGET_REGISTRY_LOCK:
        targets = _reset_targets_locked(run_id)
        for target_run_id, tracker in targets:
            active_leases = _tracker_active_lease_count_locked(tracker)
            if active_leases > 0:
                raise RunBudgetTrackerActiveError(
                    f"cannot reset EgressBudgetTracker for run_id {target_run_id!r} while "
                    f"{active_leases} in-flight fetch lease(s) remain active; "
                    f"wait for all active fetches to complete first"
                )
        if not force:
            for target_run_id, tracker in targets:
                live_count = _tracker_live_client_count_locked(tracker)
                if live_count > 0:
                    raise RunBudgetTrackerActiveError(
                        f"cannot reset EgressBudgetTracker for run_id {target_run_id!r} while "
                        f"{live_count} live SafeEgressClient instance(s) remain attached; "
                        f"close or release all clients first"
                    )
        for target_run_id, tracker in targets:
            # Invalidate before unbinding, under the registry lock, so no client can bind a
            # fresh tracker for this run while the old one is still able to spend budget.
            tracker.invalidate()
            _RUN_BUDGET_REGISTRY.pop(target_run_id, None)


def _bind_run_budget_tracker(
    *,
    run_id: str,
    policy: EgressPolicy,
    explicit_tracker: EgressBudgetTracker | None,
    client: SafeEgressClient,
) -> EgressBudgetTracker:
    with _RUN_BUDGET_REGISTRY_LOCK:
        existing = _RUN_BUDGET_REGISTRY.get(run_id)
        if explicit_tracker is not None:
            if not explicit_tracker.is_active:
                raise EgressPolicyViolation(
                    f"cannot bind invalidated EgressBudgetTracker for run_id {run_id!r}"
                )
            if explicit_tracker.run_id != run_id:
                raise ValueError(
                    f"budget_tracker run_id {explicit_tracker.run_id!r} does not match "
                    f"receipt_log run_id {run_id!r}"
                )
            if existing is not None and existing is not explicit_tracker:
                raise EgressPolicyViolation(
                    f"run_id {run_id!r} already has a bound EgressBudgetTracker; "
                    f"cannot bypass run-wide budgets with a separate tracker"
                )
            _attach_client_locked(explicit_tracker, client)
            _RUN_BUDGET_REGISTRY[run_id] = explicit_tracker
            return explicit_tracker
        if existing is not None:
            _attach_client_locked(existing, client)
            return existing
        tracker = EgressBudgetTracker(
            run_id=run_id,
            max_requests_per_run=policy.max_requests_per_run,
            max_requests_per_domain=policy.max_requests_per_domain,
            max_bytes_per_run=policy.max_bytes_per_run,
        )
        _attach_client_locked(tracker, client)
        _RUN_BUDGET_REGISTRY[run_id] = tracker
        return tracker


@dataclass(frozen=True, slots=True)
class FetchResult:
    """Result returned by :meth:`SafeEgressClient.fetch`."""

    receipt: ProxyReceipt
    body: bytes
    text: str
    headers: tuple[tuple[str, str], ...]
    redirect_chain: tuple[str, ...]
    attempted_ips: tuple[str, ...] = ()


def _is_same_origin(left: ValidatedTarget, right: ValidatedTarget) -> bool:
    return (
        left.scheme == right.scheme and left.hostname == right.hostname and left.port == right.port
    )


def _sanitize_caller_headers(
    headers: Mapping[str, str] | None,
    user_agent: str,
) -> dict[str, str]:
    sanitized: dict[str, str] = {"User-Agent": user_agent}
    if headers is None:
        return sanitized
    for key, value in headers.items():
        clean_key = key.strip()
        if not clean_key or clean_key.lower() in _FORBIDDEN_REQUEST_HEADERS:
            continue
        if "\r" in clean_key or "\n" in clean_key or "\r" in value or "\n" in value:
            raise EgressPolicyViolation("HTTP header contains forbidden CR/LF characters")
        if clean_key.lower() == "user-agent":
            sanitized["User-Agent"] = value
        else:
            sanitized[clean_key] = value
    return sanitized


def _rebuild_redirect_headers(
    current_headers: Mapping[str, str],
    *,
    from_target: ValidatedTarget,
    to_target: ValidatedTarget,
    policy: EgressPolicy,
) -> dict[str, str]:
    """Rebuild request headers for a redirect hop, enforcing downgrade and origin safety.

    HTTPS-to-HTTP redirects are rejected unconditionally by default regardless
    of header names/values unless ``policy.allow_https_to_http_redirects`` is
    explicitly enabled. Cross-origin redirects always rebuild outgoing headers
    from safe policy defaults without forwarding caller-supplied header values.
    """
    if (
        from_target.scheme == "https"
        and to_target.scheme == "http"
        and not policy.allow_https_to_http_redirects
    ):
        raise EgressPolicyViolation(
            "HTTPS to HTTP redirect downgrade is forbidden by egress policy"
        )

    if _is_same_origin(from_target, to_target):
        return dict(current_headers)

    return {
        "User-Agent": policy.user_agent,
        "Accept": policy.default_accept,
        "Accept-Language": policy.default_accept_language,
    }


class SafeEgressClient:
    """SSRF-safe outbound HTTP/HTTPS client with IP pinning, budgets, and receipt logging.

    By default, network egress runs over :class:`PinnedHttpTransport`. Any
    caller-injected ``transport`` implementing :class:`EgressTransport` is
    treated as a trusted test or adapter boundary; structural protocol checks
    verify shape, not whether a custom adapter eagerly reads body bytes in
    ``open_stream()`` or obeys requested ``read(size)`` bounds.
    """

    def __init__(
        self,
        *,
        policy: EgressPolicy | None = None,
        receipt_log: ProxyReceiptLog,
        budget_tracker: EgressBudgetTracker | None = None,
        resolver: DnsResolver | None = None,
        transport: EgressTransport | None = None,
        clock_ms: Callable[[], int] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self._policy = policy or EgressPolicy()
        self._receipt_log = receipt_log
        self._resolver = resolver or default_dns_resolver
        self._monotonic = monotonic or time.monotonic
        if transport is not None:
            self._transport: EgressTransport = _validate_egress_transport(transport)
        else:
            self._transport = PinnedHttpTransport(monotonic=self._monotonic)
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._closed = False
        self._active_fetch_leases = 0
        self._budget = _bind_run_budget_tracker(
            run_id=receipt_log.run_id,
            policy=self._policy,
            explicit_tracker=budget_tracker,
            client=self,
        )

    def close(self) -> None:
        """Mark this client closed and detach once no in-flight fetch leases remain."""
        with _RUN_BUDGET_REGISTRY_LOCK:
            if self._closed:
                return
            self._closed = True
            if self._active_fetch_leases == 0:
                _detach_client_locked(self._budget, self)

    def __enter__(self) -> SafeEgressClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def is_closed(self) -> bool:
        """Return True once :meth:`close` has been called on this client."""
        with _RUN_BUDGET_REGISTRY_LOCK:
            return self._closed

    @property
    def active_fetch_count(self) -> int:
        """Return the count of in-flight fetches currently executing on this client."""
        with _RUN_BUDGET_REGISTRY_LOCK:
            return self._active_fetch_leases

    def _acquire_fetch_lease(self) -> None:
        with _RUN_BUDGET_REGISTRY_LOCK:
            if self._closed:
                raise EgressPolicyViolation("SafeEgressClient is closed")
            if not self._budget.is_active:
                raise EgressPolicyViolation(
                    f"EgressBudgetTracker for run_id {self._budget.run_id!r} has been invalidated"
                )
            if _RUN_BUDGET_REGISTRY.get(self._budget.run_id) is not self._budget:
                raise EgressPolicyViolation(
                    f"EgressBudgetTracker for run_id {self._budget.run_id!r} is no longer bound"
                )
            self._active_fetch_leases += 1
            _acquire_tracker_lease_locked(self._budget)

    def _release_fetch_lease(self) -> None:
        with _RUN_BUDGET_REGISTRY_LOCK:
            self._active_fetch_leases -= 1
            _release_tracker_lease_locked(self._budget)
            if self._closed and self._active_fetch_leases == 0:
                _detach_client_locked(self._budget, self)

    def _assert_tracker_valid_for_receipt(self) -> None:
        with _RUN_BUDGET_REGISTRY_LOCK:
            if not self._budget.is_active:
                raise EgressPolicyViolation(
                    f"EgressBudgetTracker for run_id {self._budget.run_id!r} has been invalidated"
                )
            if _RUN_BUDGET_REGISTRY.get(self._budget.run_id) is not self._budget:
                raise EgressPolicyViolation(
                    f"EgressBudgetTracker for run_id {self._budget.run_id!r} is no longer bound"
                )

    @property
    def policy(self) -> EgressPolicy:
        """Return the active egress policy."""
        return self._policy

    @property
    def receipt_log(self) -> ProxyReceiptLog:
        """Return the tamper-evident receipt log attached to this client."""
        return self._receipt_log

    @property
    def budget_tracker(self) -> EgressBudgetTracker:
        """Return the run-level budget tracker attached to this client."""
        return self._budget

    @property
    def total_requests(self) -> int:
        """Return total outbound requests consumed so far in this run."""
        return self._budget.total_requests

    @property
    def total_bytes(self) -> int:
        """Return total outbound response bytes consumed so far in this run."""
        return self._budget.total_bytes

    @property
    def total_connect_attempts(self) -> int:
        """Return total outbound connection attempts recorded so far in this run."""
        return self._budget.total_connect_attempts

    def domain_request_count(self, domain: str) -> int:
        """Return outbound requests consumed so far for exact lowercase hostname ``domain``."""
        return self._budget.domain_request_count(domain)

    def _resolve_with_deadline(
        self,
        hostname: str,
        port: int,
        *,
        deadline: float,
    ) -> Sequence[str]:
        remaining = deadline - self._monotonic()
        if remaining <= 0.0:
            raise EgressTransportError("total request deadline exceeded before DNS resolution")

        done = threading.Event()
        result_box: list[Sequence[str]] = []
        error_box: list[BaseException] = []
        resolver = self._resolver

        def _worker() -> None:
            try:
                result_box.append(resolver(hostname, port))
            except BaseException as exc:
                error_box.append(exc)
            finally:
                done.set()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        wait_seconds = min(remaining, self._policy.total_timeout_seconds)
        finished = done.wait(timeout=wait_seconds)
        if not finished or self._monotonic() >= deadline:
            raise EgressTransportError(
                f"total request deadline exceeded during DNS resolution for {hostname}"
            )
        if error_box:
            err = error_box[0]
            if isinstance(err, OSError):
                raise EgressPolicyViolation(f"DNS resolution failed for {hostname}: {err}") from err
            raise err
        return result_box[0] if result_box else ()

    def _resolve_and_validate_ips(
        self,
        target: ValidatedTarget,
        *,
        deadline: float,
    ) -> tuple[str, ...]:
        if target.ip_literal is not None:
            if not is_ip_allowed(target.ip_literal):
                raise EgressPolicyViolation(f"target IP {target.ip_literal} is blocked")
            return (target.ip_literal,)

        raw_ips = self._resolve_with_deadline(target.hostname, target.port, deadline=deadline)

        resolved = [str(ip).strip() for ip in raw_ips if str(ip).strip()]
        if not resolved:
            raise EgressPolicyViolation(f"DNS returned no IP addresses for {target.hostname}")

        validated: list[str] = []
        for ip_text in resolved:
            if not is_ip_allowed(ip_text):
                raise EgressPolicyViolation(
                    f"DNS for {target.hostname} resolved to disallowed IP {ip_text}"
                )
            normalized_ip = str(ipaddress.ip_address(ip_text))
            if normalized_ip not in validated:
                validated.append(normalized_ip)
        return tuple(validated)

    def _consume_budget(self, hostname: str) -> None:
        self._budget.consume_request(
            hostname,
            max_requests_per_run=self._policy.max_requests_per_run,
            max_requests_per_domain=self._policy.max_requests_per_domain,
            max_bytes_per_run=self._policy.max_bytes_per_run,
        )

    def _dispatch_with_ip_fallback(
        self,
        *,
        method: Literal["GET", "HEAD"],
        target: ValidatedTarget,
        resolved_ips: tuple[str, ...],
        headers: Mapping[str, str],
        deadline: float,
        max_response_bytes: int,
    ) -> tuple[TransportResponse, str, tuple[str, ...]]:
        attempted: list[str] = []
        last_connect_error: EgressConnectError | None = None

        for candidate_ip in resolved_ips:
            if self._monotonic() >= deadline:
                raise EgressTransportError("total request deadline exceeded before connect attempt")
            self._budget.record_connect_attempt()
            attempted.append(candidate_ip)
            byte_budget = StreamByteBudget(
                tracker=self._budget,
                max_bytes_per_run=self._policy.max_bytes_per_run,
                max_response_bytes=max_response_bytes,
                deadline_monotonic=deadline,
                monotonic=self._monotonic,
            )
            req = TransportRequest(
                method=method,
                scheme=target.scheme,
                url=target.url,
                hostname=target.hostname,
                resolved_ip=candidate_ip,
                port=target.port,
                request_target=target.request_target,
                host_header=target.host_header,
                headers=headers,
                connect_timeout_seconds=self._policy.connect_timeout_seconds,
                read_timeout_seconds=self._policy.read_timeout_seconds,
                deadline_monotonic=deadline,
                max_response_bytes=max_response_bytes,
                chunk_size_bytes=self._policy.chunk_size_bytes,
                byte_budget=byte_budget,
            )
            stream_opened = False
            try:
                with self._transport.open_stream(req) as raw_stream_resp:
                    stream_opened = True
                    stream_resp = _validate_stream_response(raw_stream_resp)
                    framing = _parse_response_framing(
                        method=req.method,
                        status_code=stream_resp.status_code,
                        headers=stream_resp.headers,
                    )
                    body_bytes = _read_budgeted_framed_body(
                        stream_resp=stream_resp,
                        framing=framing,
                        byte_budget=byte_budget,
                        chunk_size_bytes=req.chunk_size_bytes,
                    )
                    response = TransportResponse(
                        status_code=stream_resp.status_code,
                        headers=stream_resp.headers,
                        body=body_bytes,
                    )
                    return response, candidate_ip, tuple(attempted)
            except EgressConnectError as exc:
                if stream_opened:
                    raise
                last_connect_error = exc
                continue

        if last_connect_error is not None:
            raise EgressConnectError(
                f"all {len(attempted)} validated IP connect attempts failed for "
                f"{target.hostname}: {last_connect_error}"
            ) from last_connect_error
        raise EgressTransportError(f"no validated IPs available for {target.hostname}")

    def fetch(
        self,
        url: str,
        *,
        agent_id: str,
        headers: Mapping[str, str] | None = None,
        method: Literal["GET", "HEAD"] = "GET",
    ) -> FetchResult:
        """Perform an SSRF-safe outbound HTTP/HTTPS fetch and record a ProxyReceipt."""
        self._acquire_fetch_lease()
        try:
            if not agent_id.strip():
                raise ValueError("agent_id must be non-empty")
            if method not in ("GET", "HEAD"):
                raise EgressPolicyViolation(f"HTTP method {method!r} is not allowed")

            current_headers = _sanitize_caller_headers(headers, self._policy.user_agent)
            deadline = self._monotonic() + self._policy.total_timeout_seconds

            initial_target = validate_url(url, self._policy)
            current_target = initial_target
            visited_urls: list[str] = [initial_target.url]
            visited_set: set[str] = {initial_target.url}
            all_attempted_ips: list[str] = []
            hops = 0

            while True:
                if self._monotonic() >= deadline:
                    raise EgressTransportError("total request deadline exceeded")

                # Enforce run request/byte and exact-hostname budget BEFORE DNS resolution.
                self._consume_budget(current_target.hostname)
                resolved_ips = self._resolve_and_validate_ips(current_target, deadline=deadline)

                response, pinned_ip, hop_attempted = self._dispatch_with_ip_fallback(
                    method=method,
                    target=current_target,
                    resolved_ips=resolved_ips,
                    headers=current_headers,
                    deadline=deadline,
                    max_response_bytes=self._policy.max_response_bytes,
                )
                all_attempted_ips.extend(hop_attempted)

                if len(response.body) > self._policy.max_response_bytes:
                    raise EgressResponseTooLarge(
                        f"response body {len(response.body)} bytes exceeds limit "
                        f"{self._policy.max_response_bytes}"
                    )

                if response.status_code in REDIRECT_STATUS_CODES and self._policy.follow_redirects:
                    if hops >= self._policy.max_redirects:
                        raise EgressPolicyViolation(
                            f"redirect limit exceeded (max_redirects={self._policy.max_redirects})"
                        )
                    location = response.get_header("Location")
                    if location is None or not location.strip():
                        raise EgressPolicyViolation("redirect response missing Location header")
                    try:
                        next_url = urljoin(current_target.url, location.strip())
                    except ValueError as exc:
                        raise EgressPolicyViolation(
                            f"malformed redirect Location URL: {exc}"
                        ) from exc
                    next_target = validate_url(next_url, self._policy)
                    if next_target.url in visited_set:
                        raise EgressPolicyViolation(f"redirect loop detected for {next_target.url}")
                    current_headers = _rebuild_redirect_headers(
                        current_headers,
                        from_target=current_target,
                        to_target=next_target,
                        policy=self._policy,
                    )
                    current_target = next_target
                    visited_urls.append(current_target.url)
                    visited_set.add(current_target.url)
                    hops += 1
                    continue

                # Re-verify tracker validity under the active lease before publishing a receipt.
                self._assert_tracker_valid_for_receipt()
                ts_ms = self._clock_ms()
                # Once all lines agree, record() validates their shared charset before decoding.
                content_types = {
                    value.strip(" \t")
                    for name, value in response.headers
                    if name.lower() == "content-type"
                }
                if len(content_types) > 1:
                    raise EgressCharsetError("conflicting Content-Type headers")
                content_type = response.get_header("Content-Type") or ""
                receipt = self._receipt_log.record(
                    agent_id=agent_id,
                    url=initial_target.url,
                    final_url=current_target.url,
                    resolved_ip=pinned_ip,
                    status_code=response.status_code,
                    ts_ms=ts_ms,
                    content_type=content_type,
                    body=response.body,
                )
                stored_text = self._receipt_log.get_text(receipt.receipt_id) or ""
                return FetchResult(
                    receipt=receipt,
                    body=response.body,
                    text=stored_text,
                    headers=response.headers,
                    redirect_chain=tuple(visited_urls),
                    attempted_ips=tuple(all_attempted_ips),
                )
        finally:
            self._release_fetch_lease()
