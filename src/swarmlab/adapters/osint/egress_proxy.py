"""SSRF-safe outbound HTTP/HTTPS egress proxy core and tamper-evident receipt log.

This module implements the network egress boundary for Arena #4 (Browser / OSINT
Investigation Swarm). Every outbound fetch is validated fail-closed:

1. URL validation accepts only ``http`` and ``https`` schemes, rejects embedded
   userinfo, rejects malformed authorities/ports and obfuscated numeric hosts,
   and enforces a mandatory domain denylist plus optional domain allowlist
   (applied consistently to both hostnames and literal IPs).
2. IP validation blocks loopback, RFC 1918 private ranges, link-local and cloud
   metadata endpoints, CGNAT, multicast, reserved, unspecified, NAT64, 6to4,
   Teredo, and IPv4-mapped IPv6 addresses (unwrapping ``.ipv4_mapped``).
3. Per-run and per-hostname budgets (optionally shared across clients via
   :class:`EgressBudgetTracker`) are enforced BEFORE DNS resolution so
   over-budget calls never perform unbounded resolver work.
4. DNS resolution runs under the request's single absolute monotonic wall-clock
   deadline; if DNS returns empty or ANY resolved IP is disallowed, the request
   fails closed.
5. Connections pin validated IPs directly while preserving the ``Host`` header
   and TLS SNI ``server_hostname`` (zero environment proxy usage, verifying TLS
   client context without inheriting ambient ``SSLKEYLOGFILE``). Eligible
   pre-send TCP connect failures fall back across remaining validated IPs within
   the same deadline, while TLS and post-send failures never retry.
6. Redirect hops are capped, redirect loops are rejected immediately before
   redispatch, every redirect target is re-validated, cross-origin redirects
   rebuild headers from a strict safe allowlist, and HTTPS-to-HTTP credential
   downgrades are rejected fail-closed.
7. Every completed response is streamed under the single wall-clock deadline
   and byte cap, then recorded into an append-only, hash-chained
   :class:`ProxyReceiptLog` binding both exact bounded decoded text and
   whitespace-normalized text digests. Detecting a wholesale log rewrite
   requires anchoring ``head_chain_sha256`` externally.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import ipaddress
import re
import socket
import ssl
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast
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
    "EgressConnectError",
    "EgressError",
    "EgressPolicy",
    "EgressPolicyViolation",
    "EgressResponseTooLarge",
    "EgressTransport",
    "EgressTransportError",
    "FetchResult",
    "PinnedHttpTransport",
    "ProxyReceipt",
    "ProxyReceiptLog",
    "ReceiptLogTamperedError",
    "SafeEgressClient",
    "TransportRequest",
    "TransportResponse",
    "ValidatedTarget",
    "VerifiedReceiptEntry",
    "compute_chain_sha256",
    "compute_proxy_receipt_id",
    "default_dns_resolver",
    "is_ip_allowed",
    "normalize_response_text",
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
_CHARSET_RE = re.compile(r"charset\s*=\s*['\"]?([A-Za-z0-9._-]+)", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_CREDENTIAL_HEADER_TOKEN_RE = re.compile(
    r"(?:^|[-_])(auth|authorization|cookie|cookies|token|secret|apikey|api[-_]?key|"
    r"key|cred|credential|credentials|session|sid|passwd|password|pwd|sig|signature|"
    r"bearer|jwt|csrf|xsrf)(?:$|[-_])",
    re.IGNORECASE,
)
_CREDENTIAL_VALUE_RE = re.compile(
    r"(?:Bearer\s+\S+|Basic\s+\S+|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})",
    re.IGNORECASE,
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


class EgressBudgetExceeded(EgressError):
    """Raised when a run-level or hostname-level request budget is exhausted."""


class EgressTransportError(EgressError):
    """Raised on outbound socket, TLS, HTTP protocol, or deadline failure."""


class EgressConnectError(EgressTransportError):
    """Raised strictly on eligible pre-send TCP connect failures (safe for IP fallback)."""


class EgressResponseTooLarge(EgressError):
    """Raised when a streamed HTTP response exceeds the byte size cap."""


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


def _normalize_domain_pattern(pattern: str) -> str:
    cleaned = pattern.strip().lower().rstrip(".")
    if not cleaned:
        raise ValueError("domain pattern must not be empty")
    unbracketed = cleaned[1:-1] if cleaned.startswith("[") and cleaned.endswith("]") else cleaned
    ip_obj = _try_parse_ip(unbracketed)
    if ip_obj is not None:
        return str(ip_obj)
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
    max_redirects: int = Field(default=3, ge=0, le=10)
    max_requests_per_run: int = Field(default=100, ge=1, le=100_000)
    max_requests_per_domain: int = Field(default=20, ge=1, le=10_000)
    connect_timeout_seconds: float = Field(default=5.0, gt=0.0, le=120.0)
    read_timeout_seconds: float = Field(default=10.0, gt=0.0, le=300.0)
    total_timeout_seconds: float = Field(default=20.0, gt=0.0, le=600.0)
    max_response_bytes: int = Field(default=1_048_576, ge=1, le=50_000_000)
    max_stored_text_chars: int = Field(default=262_144, ge=64, le=10_000_000)
    chunk_size_bytes: int = Field(default=16_384, ge=64, le=1_048_576)
    user_agent: str = Field(default="SwarmLab-OSINT-EgressProxy/1.0", min_length=1, max_length=256)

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
        ip_literal = str(ip_obj)
        hostname = ip_literal
        is_ipv6 = isinstance(ip_obj, ipaddress.IPv6Address)
        if any(_domain_matches(hostname, pattern) for pattern in policy.effective_denied_domains):
            raise EgressPolicyViolation(f"IP literal {hostname!r} matches domain denylist")
        if policy.allowed_domains and not any(
            _domain_matches(hostname, pattern) for pattern in policy.allowed_domains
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


type EgressTransport = Callable[[TransportRequest], TransportResponse]


def _build_default_ssl_context() -> ssl.SSLContext:
    """Build a verifying TLS client context WITHOUT inheriting ambient ``SSLKEYLOGFILE``."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.verify_mode = ssl.CERT_REQUIRED
    context.check_hostname = True
    context.load_default_certs(ssl.Purpose.SERVER_AUTH)
    return _validate_ssl_context(context)


def _validate_ssl_context(context: ssl.SSLContext) -> ssl.SSLContext:
    if context.verify_mode != ssl.CERT_REQUIRED:
        raise EgressPolicyViolation("ssl_context must enforce ssl.CERT_REQUIRED")
    if context.check_hostname is not True:
        raise EgressPolicyViolation("ssl_context must enable check_hostname=True")
    if getattr(context, "keylog_filename", None) is not None:
        raise EgressPolicyViolation("ssl_context must have keylog_filename=None")
    return context


class _DeadlineRawIO(io.RawIOBase):
    """RawIOBase adapter enforcing a wall-clock deadline on every underlying recv."""

    def __init__(self, deadline_sock: _DeadlineSocket) -> None:
        self._deadline_sock = deadline_sock
        self._released = False

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: object) -> int:
        buf = cast("bytearray | memoryview", buffer)
        return self._deadline_sock.recv_into(buf)

    def close(self) -> None:
        if not self._released:
            self._released = True
            self._deadline_sock.release_io_ref()
        super().close()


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
        self._io_refs = 0
        self._close_requested = False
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

    def recv_into(self, buffer: bytearray | memoryview, nbytes: int = 0, flags: int = 0) -> int:
        self._apply_remaining_timeout("during response read")
        return self._sock.recv_into(buffer, nbytes, flags)

    def makefile(self, mode: str = "rb", buffering: int | None = None) -> io.BufferedReader:
        if mode != "rb":
            raise ValueError(f"unsupported makefile mode: {mode!r}")
        self._io_refs += 1
        raw = _DeadlineRawIO(self)
        if buffering is None or buffering <= 0:
            return io.BufferedReader(raw)
        return io.BufferedReader(raw, buffer_size=buffering)

    def release_io_ref(self) -> None:
        """Release a makefile() I/O reference and close underlying socket if deferred."""
        if self._io_refs > 0:
            self._io_refs -= 1
        if self._close_requested and self._io_refs == 0:
            self.force_close()

    def settimeout(self, timeout: float | None) -> None:
        if timeout is not None:
            self._io_timeout = min(self._io_timeout, timeout) if timeout > 0.0 else timeout
        self._sock.settimeout(timeout)

    def gettimeout(self) -> float | None:
        return self._sock.gettimeout()

    def fileno(self) -> int:
        return self._sock.fileno()

    def close(self) -> None:
        self._close_requested = True
        if self._io_refs <= 0:
            self.force_close()

    def force_close(self) -> None:
        """Unconditionally close the underlying OS socket."""
        if not self._closed:
            self._closed = True
            self._sock.close()


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection pinned to a validated IP with wall-clock deadline enforcement."""

    def __init__(
        self,
        *,
        pinned_ip: str,
        port: int,
        connect_timeout: float,
        read_timeout: float,
        deadline: float,
        monotonic: Callable[[], float],
    ) -> None:
        super().__init__(host=pinned_ip, port=port, timeout=connect_timeout)
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._deadline = deadline
        self._monotonic = monotonic
        self.tracked_sock: _DeadlineSocket | None = None

    def connect(self) -> None:
        remaining = self._deadline - self._monotonic()
        if remaining <= 0.0:
            raise EgressTransportError("total request deadline exceeded before connect")
        timeout = min(self._connect_timeout, remaining)
        try:
            raw_sock = socket.create_connection((self.host, self.port), timeout)
        except OSError as exc:
            if self._monotonic() >= self._deadline:
                raise EgressTransportError(
                    "total request deadline exceeded during connect"
                ) from exc
            raise EgressConnectError(
                f"TCP connect failed to {self.host}:{self.port}: {exc}"
            ) from exc

        if self._monotonic() >= self._deadline:
            raw_sock.close()
            raise EgressTransportError("total request deadline exceeded after connect")

        wrapped = _DeadlineSocket(
            raw_sock,
            deadline=self._deadline,
            io_timeout=self._read_timeout,
            monotonic=self._monotonic,
        )
        self.tracked_sock = wrapped
        self.sock = cast("socket.socket", wrapped)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection pinned to a validated IP while verifying TLS SNI hostname."""

    def __init__(
        self,
        *,
        pinned_ip: str,
        sni_hostname: str,
        port: int,
        connect_timeout: float,
        read_timeout: float,
        deadline: float,
        context: ssl.SSLContext,
        monotonic: Callable[[], float],
    ) -> None:
        super().__init__(host=pinned_ip, port=port, timeout=connect_timeout, context=context)
        self._sni_hostname = sni_hostname
        self._ssl_context = context
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._deadline = deadline
        self._monotonic = monotonic
        self.tracked_sock: _DeadlineSocket | None = None

    def connect(self) -> None:
        remaining = self._deadline - self._monotonic()
        if remaining <= 0.0:
            raise EgressTransportError("total request deadline exceeded before connect")
        timeout = min(self._connect_timeout, remaining)
        try:
            raw_sock = socket.create_connection((self.host, self.port), timeout)
        except OSError as exc:
            if self._monotonic() >= self._deadline:
                raise EgressTransportError(
                    "total request deadline exceeded during connect"
                ) from exc
            raise EgressConnectError(
                f"TCP connect failed to {self.host}:{self.port}: {exc}"
            ) from exc

        tls_remaining = self._deadline - self._monotonic()
        if tls_remaining <= 0.0:
            raw_sock.close()
            raise EgressTransportError("total request deadline exceeded before TLS handshake")

        try:
            raw_sock.settimeout(min(self._connect_timeout, tls_remaining))
            tls_sock = self._ssl_context.wrap_socket(raw_sock, server_hostname=self._sni_hostname)
        except Exception:
            raw_sock.close()
            raise

        if self._monotonic() >= self._deadline:
            tls_sock.close()
            raise EgressTransportError("total request deadline exceeded after TLS handshake")

        wrapped = _DeadlineSocket(
            tls_sock,
            deadline=self._deadline,
            io_timeout=self._read_timeout,
            monotonic=self._monotonic,
        )
        self.tracked_sock = wrapped
        self.sock = cast("socket.socket", wrapped)


class PinnedHttpTransport:
    """Stdlib HTTP/HTTPS transport pinned to validated IPs with zero env-proxy usage."""

    def __init__(
        self,
        *,
        ssl_context: ssl.SSLContext | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        if ssl_context is not None:
            self._ssl_context = _validate_ssl_context(ssl_context)
        else:
            self._ssl_context = _build_default_ssl_context()
        self._monotonic = monotonic or time.monotonic

    @property
    def ssl_context(self) -> ssl.SSLContext:
        """Return the active verifying TLS context (key logging disabled)."""
        return self._ssl_context

    def __call__(self, request: TransportRequest) -> TransportResponse:
        remaining = request.deadline_monotonic - self._monotonic()
        if remaining <= 0.0:
            raise EgressTransportError("total request deadline exceeded before connect")

        conn: _PinnedHTTPConnection | _PinnedHTTPSConnection
        if request.scheme == "https":
            conn = _PinnedHTTPSConnection(
                pinned_ip=request.resolved_ip,
                sni_hostname=request.hostname,
                port=request.port,
                connect_timeout=request.connect_timeout_seconds,
                read_timeout=request.read_timeout_seconds,
                deadline=request.deadline_monotonic,
                context=self._ssl_context,
                monotonic=self._monotonic,
            )
        else:
            conn = _PinnedHTTPConnection(
                pinned_ip=request.resolved_ip,
                port=request.port,
                connect_timeout=request.connect_timeout_seconds,
                read_timeout=request.read_timeout_seconds,
                deadline=request.deadline_monotonic,
                monotonic=self._monotonic,
            )

        outbound_headers: dict[str, str] = dict(request.headers)
        outbound_headers["Host"] = request.host_header
        outbound_headers["Accept-Encoding"] = "identity"
        outbound_headers["Connection"] = "close"

        response: http.client.HTTPResponse | None = None
        try:
            conn.connect()

            if self._monotonic() >= request.deadline_monotonic:
                raise EgressTransportError("total request deadline exceeded before request write")

            conn.request(
                method=request.method,
                url=request.request_target,
                headers=outbound_headers,
            )

            if self._monotonic() >= request.deadline_monotonic:
                raise EgressTransportError(
                    "total request deadline exceeded before response headers"
                )

            response = conn.getresponse()
            response_headers = tuple(response.getheaders())

            content_length_raw = response.getheader("Content-Length")
            if content_length_raw is not None:
                try:
                    declared_length = int(content_length_raw.strip())
                except ValueError:
                    declared_length = -1
                if declared_length > request.max_response_bytes:
                    raise EgressResponseTooLarge(
                        f"declared Content-Length {declared_length} exceeds "
                        f"limit {request.max_response_bytes}"
                    )

            chunks = bytearray()
            if request.method != "HEAD":
                while True:
                    if self._monotonic() >= request.deadline_monotonic:
                        raise EgressTransportError("total request deadline exceeded during body")
                    room = request.max_response_bytes - len(chunks)
                    read_size = min(request.chunk_size_bytes, room + 1)
                    chunk = response.read(read_size)
                    if not chunk:
                        break
                    chunks.extend(chunk)
                    if len(chunks) > request.max_response_bytes:
                        raise EgressResponseTooLarge(
                            f"streamed response exceeded limit {request.max_response_bytes} bytes"
                        )

            return TransportResponse(
                status_code=response.status,
                headers=response_headers,
                body=bytes(chunks),
            )
        except EgressError:
            raise
        except TimeoutError as exc:
            if self._monotonic() >= request.deadline_monotonic or "deadline" in str(exc):
                raise EgressTransportError(f"total request deadline exceeded: {exc}") from exc
            raise EgressTransportError(f"outbound fetch timed out: {exc}") from exc
        except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
            raise EgressTransportError(f"outbound fetch failed: {exc}") from exc
        finally:
            if response is not None:
                response.close()
            conn.close()
            if conn.tracked_sock is not None:
                conn.tracked_sock.force_close()


def normalize_response_text(text: str) -> str:
    """Normalize text for deterministic hashing and whitespace-tolerant matching."""
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    return _WHITESPACE_RE.sub(" ", unified).strip()


def _decode_bounded_text(body: bytes, content_type: str, max_chars: int) -> str:
    encoding = "utf-8"
    match = _CHARSET_RE.search(content_type)
    if match is not None:
        candidate = match.group(1).strip()
        try:
            b"".decode(candidate)
            encoding = candidate
        except LookupError:
            encoding = "utf-8"
    decoded = body.decode(encoding, errors="replace")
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
        """Record an immutable receipt and bounded decoded text into the hash chain."""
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
    """Thread-safe run-level request and connection-attempt budget tracker.

    Pass one shared instance to multiple :class:`SafeEgressClient` instances in
    the same run to enforce global per-run and per-hostname budgets across
    agents. Domain counts key strictly on exact canonical lowercase hostname.
    """

    def __init__(self, run_id: str) -> None:
        if not run_id.strip():
            raise ValueError("run_id must be non-empty")
        self._run_id = run_id
        self._lock = threading.Lock()
        self._total_requests = 0
        self._total_connect_attempts = 0
        self._domain_requests: dict[str, int] = {}

    @property
    def run_id(self) -> str:
        """Return the run identifier bound to this budget tracker."""
        return self._run_id

    @property
    def total_requests(self) -> int:
        """Return total outbound requests consumed across all clients sharing this tracker."""
        with self._lock:
            return self._total_requests

    @property
    def total_connect_attempts(self) -> int:
        """Return total TCP/transport connect attempts recorded across all clients."""
        with self._lock:
            return self._total_connect_attempts

    def domain_request_count(self, hostname: str) -> int:
        """Return outbound requests consumed so far for exact lowercase ``hostname``."""
        with self._lock:
            return self._domain_requests.get(hostname.lower(), 0)

    def consume_request(
        self,
        hostname: str,
        *,
        max_requests_per_run: int,
        max_requests_per_domain: int,
    ) -> None:
        """Atomically check and charge one request against run and exact-hostname budgets."""
        key = hostname.lower()
        with self._lock:
            if self._total_requests >= max_requests_per_run:
                raise EgressBudgetExceeded(f"run request budget exhausted ({max_requests_per_run})")
            current_domain = self._domain_requests.get(key, 0)
            if current_domain >= max_requests_per_domain:
                raise EgressBudgetExceeded(
                    f"domain request budget exhausted for {key} ({max_requests_per_domain})"
                )
            self._total_requests += 1
            self._domain_requests[key] = current_domain + 1

    def record_connect_attempt(self) -> None:
        """Increment explicit connection attempt accounting."""
        with self._lock:
            self._total_connect_attempts += 1


@dataclass(frozen=True, slots=True)
class FetchResult:
    """Result returned by :meth:`SafeEgressClient.fetch`."""

    receipt: ProxyReceipt
    body: bytes
    text: str
    headers: tuple[tuple[str, str], ...]
    redirect_chain: tuple[str, ...]
    attempted_ips: tuple[str, ...] = ()


def _is_credential_header(key: str, value: str) -> bool:
    lower = key.strip().lower()
    if lower in SAFE_REDIRECT_HEADERS:
        return False
    if _CREDENTIAL_HEADER_TOKEN_RE.search(lower) is not None:
        return True
    return _CREDENTIAL_VALUE_RE.search(value) is not None


def _has_credential_headers(headers: Mapping[str, str]) -> bool:
    return any(_is_credential_header(key, value) for key, value in headers.items())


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
    user_agent: str,
) -> dict[str, str]:
    """Rebuild request headers for a redirect hop, enforcing origin & downgrade safety."""
    if (
        from_target.scheme == "https"
        and to_target.scheme == "http"
        and _has_credential_headers(current_headers)
    ):
        raise EgressPolicyViolation(
            "HTTPS to HTTP redirect downgrade is forbidden for credentialed requests"
        )

    if _is_same_origin(from_target, to_target):
        return dict(current_headers)

    rebuilt: dict[str, str] = {"User-Agent": user_agent}
    for key, value in current_headers.items():
        lower = key.lower()
        if lower == "user-agent":
            rebuilt["User-Agent"] = value
        elif lower in SAFE_REDIRECT_HEADERS:
            rebuilt[key] = value
    return rebuilt


class SafeEgressClient:
    """SSRF-safe outbound HTTP/HTTPS client with IP pinning, budgets, and receipt logging."""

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
        if budget_tracker is not None:
            if budget_tracker.run_id != receipt_log.run_id:
                raise ValueError(
                    f"budget_tracker run_id {budget_tracker.run_id!r} does not match "
                    f"receipt_log run_id {receipt_log.run_id!r}"
                )
            self._budget = budget_tracker
        else:
            self._budget = EgressBudgetTracker(run_id=receipt_log.run_id)
        self._resolver = resolver or default_dns_resolver
        self._monotonic = monotonic or time.monotonic
        self._transport = transport or PinnedHttpTransport(monotonic=self._monotonic)
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))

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

        def _worker() -> None:
            try:
                result_box.append(self._resolver(hostname, port))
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
        )

    def _dispatch_with_ip_fallback(
        self,
        *,
        method: Literal["GET", "HEAD"],
        target: ValidatedTarget,
        resolved_ips: tuple[str, ...],
        headers: Mapping[str, str],
        deadline: float,
    ) -> tuple[TransportResponse, str, tuple[str, ...]]:
        attempted: list[str] = []
        last_connect_error: EgressConnectError | None = None

        for candidate_ip in resolved_ips:
            if self._monotonic() >= deadline:
                raise EgressTransportError("total request deadline exceeded before connect attempt")
            self._budget.record_connect_attempt()
            attempted.append(candidate_ip)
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
                max_response_bytes=self._policy.max_response_bytes,
                chunk_size_bytes=self._policy.chunk_size_bytes,
            )
            try:
                response = self._transport(req)
                return response, candidate_ip, tuple(attempted)
            except EgressConnectError as exc:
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

            # Enforce run and exact-hostname budget BEFORE DNS resolution.
            self._consume_budget(current_target.hostname)
            resolved_ips = self._resolve_and_validate_ips(current_target, deadline=deadline)

            response, pinned_ip, hop_attempted = self._dispatch_with_ip_fallback(
                method=method,
                target=current_target,
                resolved_ips=resolved_ips,
                headers=current_headers,
                deadline=deadline,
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
                next_url = urljoin(current_target.url, location.strip())
                next_target = validate_url(next_url, self._policy)
                if next_target.url in visited_set:
                    raise EgressPolicyViolation(f"redirect loop detected for {next_target.url}")
                current_headers = _rebuild_redirect_headers(
                    current_headers,
                    from_target=current_target,
                    to_target=next_target,
                    user_agent=self._policy.user_agent,
                )
                current_target = next_target
                visited_urls.append(current_target.url)
                visited_set.add(current_target.url)
                hops += 1
                continue

            ts_ms = self._clock_ms()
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
