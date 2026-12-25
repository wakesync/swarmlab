"""Unit, property, and adversarial security tests for Arena #4 OSINT Swarm Core."""

from __future__ import annotations

import base64
import codecs
import contextlib
import hashlib
import http.server
import io
import ipaddress
import json
import os
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import zlib
from collections.abc import Callable, Generator
from pathlib import Path
from typing import cast
from unittest.mock import Mock, patch

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from swarmlab.adapters.osint import (
    DEFAULT_MAX_THUMBNAIL_BYTES,
    GENESIS_CHAIN_SHA256,
    MAX_THUMBNAIL_B64_LENGTH,
    REDACTED_VALUE,
    AgentCitationStats,
    CitationRef,
    CitationStatus,
    CitationVerdict,
    CohortCitationStats,
    EgressBudgetExceeded,
    EgressBudgetTracker,
    EgressCharsetError,
    EgressConnectError,
    EgressIncompleteBodyError,
    EgressPolicy,
    EgressPolicyViolation,
    EgressResponseTooLarge,
    EgressTransport,
    EgressTransportError,
    EvidenceClaim,
    EvidenceGraphExport,
    EvidenceGraphNode,
    EvidenceGraphOracle,
    FetchResult,
    PinnedHttpTransport,
    ProvenanceError,
    ProxyReceiptLog,
    ReadableBodyStream,
    ReceiptLogTamperedError,
    RunBudgetTrackerActiveError,
    SafeEgressClient,
    StreamByteBudget,
    TlsTrustConfig,
    TransportRequest,
    TransportResponse,
    TransportStreamResponse,
    VerifiedCitation,
    ViewportThumbnailEvent,
    ViewportValidationError,
    compute_snippet_sha256,
    get_run_budget_tracker,
    has_url_secrets,
    is_ip_allowed,
    project_public_id,
    reset_run_budget_tracker,
    sanitize_url,
    validate_thumbnail_payload,
    validate_url,
)
from swarmlab.adapters.osint import egress_proxy as framing


@pytest.fixture(autouse=True)
def _isolate_run_budget_registry() -> object:
    """Keep run-scoped budget trackers isolated between independent tests.

    Uses ``force=True`` so a failing test that leaks a live client (for example via its
    traceback) cannot cascade a reset refusal into every later test. Forced resets still
    invalidate the old tracker, so isolation never creates two active trackers for a run.
    """
    reset_run_budget_tracker(force=True)
    yield
    reset_run_budget_tracker(force=True)


def _make_png(width: int, height: int) -> bytes:
    """Build a valid minimal grayscale PNG image with exact IHDR, IDAT, and IEND chunks."""

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    # 1 filter byte + width bytes per scanline, all zero (compresses cleanly for any size)
    raw_scanlines = b"\x00" * ((width + 1) * height)
    idat = zlib.compress(raw_scanlines)
    return (
        b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    )


# Decoder-verified (FFmpeg + FFprobe, exit code 0, zero warnings) static image fixtures.
PNG_640X480 = _make_png(640, 480)
JPEG_640X480 = zlib.decompress(
    base64.b64decode(
        "eNr7f+P/AwYBLzdPNwZGJgYGRiBk+P+PQcAnsSzZzEDP2FDP0MCI4f9tBmcGDjs7TzvPUDBIiU3JyMhIAQIg"
        "VVBQ0NzcDCRBzJqa5ub+yf3t7c3tkyfPnj17165Nm27efPAfCI4w+DAwAs1HAeyMGEKsAugiDIIYIv8PMAhy"
        "MD5gamBmVGJgEmRgFmT4f4uBh5kRyAGy7RnmNaybwTAKRsEoGAWjYBSMWMD//yYArmY4Lg=="
    )
)
JPEG_640X482 = zlib.decompress(
    base64.b64decode(
        "eNr7f+P/AwYBLzdPNwZGJgYGRiBk+P+PQcAnsSzZzEDP2FDP0MCI4f9tBmcGDjs7TzvPUDBIiU3JyMhI"
        "AQIgVVBQ0NzcDCRBzJqa5ub+yf3t7c3tkyfPnj17165Nm27efPAfCI4w+DAwAs1HAeyMGEKsAugiDIIY"
        "Iv8PMAhyMD5iamBmVGJgEmRgFmT4f4uBh5kRyAGy7RnmNaybwTAKRsEoGAWjYBSMAjIA//+bAHaVODA="
    )
)
WEBP_640X480 = base64.b64decode(
    "UklGRjAAAABXRUJQVlA4TCQAAAAvf8J3AAdQoo7UrP8BAUnS//9hRP8z/vOf//znP//5z3/+fwA="
)
WEBP_320X240 = base64.b64decode(
    "UklGRsgAAABXRUJQVlA4ILwAAABQEwCdASpAAfAAPtFosVMoJiSioCgBABoJaW7hd2EbQAnsA99snIe+2TkP"
    "fbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99"
    "snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJiAAP7/qyr/"
    "q2mDqs/9JdLi0AAAAAAAAAAAAA=="
)
WEBP_VP8X_VP8L_320X240 = base64.b64decode(
    "UklGRk4AAABXRUJQVlA4WAoAAAAEAAAAPwEA7wAAVlA4TBwAAAAvP8E7AAdQoo7UrP8BAkmb9c+//RH9T+7/"
    "/RcwWE1QIAwAAAA8eDp4bXBtZXRhLz4="
)
WEBP_VP8X_VP8_320X240 = base64.b64decode(
    "UklGRu4AAABXRUJQVlA4WAoAAAAEAAAAPwEA7wAAVlA4ILwAAABQEwCdASpAAfAAPtFosVMoJiSioCgBABoJ"
    "aW7hd2EbQAnsA99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2T"
    "kPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ99snIe+2TkPfbJyHvtk5D32ych77ZOQ"
    "99snIe+2TkPfbJiAAP7/qyr/q2mDqs/9JdLi0AAAAAAAAAAAAFhNUCAMAAAAPHg6eG1wbWV0YS8+"
)
WEBP_VP8X_320X240 = WEBP_VP8X_VP8L_320X240


def _public_resolver(hostname: str, _port: int) -> tuple[str, ...]:
    mapping: dict[str, tuple[str, ...]] = {
        "example.com": ("93.184.216.34",),
        "docs.example.com": ("93.184.216.35",),
        "a.example.com": ("93.184.216.36",),
        "b.example.com": ("93.184.216.37",),
        "news.trusted.org": ("1.1.1.1",),
        "multi.example.com": ("93.184.216.34", "93.184.216.35"),
        "ipv6.example.com": ("2606:2800:220:1:248:1893:25c8:1946",),
        "mixed.evil.com": ("93.184.216.34", "10.77.0.10"),
        "mixed-loopback.evil.com": ("93.184.216.34", "127.0.0.1"),
        "mixed-v6mapped.evil.com": ("93.184.216.34", "::ffff:169.254.169.254"),
        "empty.evil.com": (),
    }
    return mapping.get(hostname, ("93.184.216.34",))


class _OfflineStreamTransport:
    """Offline test double implementing the guarded EgressTransport streaming contract.

    Every byte is delivered via an ``io.BytesIO`` stream so ``SafeEgressClient``
    drives pre-read byte budget reservations through ``StreamByteBudget``.
    """

    def __init__(
        self,
        handler: Callable[[TransportRequest], tuple[int, tuple[tuple[str, str], ...], bytes]],
    ) -> None:
        self._handler = handler

    @contextlib.contextmanager
    def open_stream(
        self, request: TransportRequest
    ) -> Generator[TransportStreamResponse, None, None]:
        status_code, headers, body = self._handler(request)
        stream = io.BytesIO(body)
        try:
            yield TransportStreamResponse(
                status_code=status_code,
                headers=headers,
                stream=stream,
            )
        finally:
            stream.close()


class _CallbackStreamTransport:
    """Offline streaming transport invoking a test callback to open a custom ReadableBodyStream."""

    def __init__(
        self,
        opener: Callable[
            [TransportRequest], tuple[int, tuple[tuple[str, str], ...], ReadableBodyStream | None]
        ],
        *,
        wrap_io_errors: bool = False,
    ) -> None:
        self._opener = opener
        self._wrap_io_errors = wrap_io_errors

    @contextlib.contextmanager
    def open_stream(
        self, request: TransportRequest
    ) -> Generator[TransportStreamResponse, None, None]:
        status_code, headers, stream = self._opener(request)
        try:
            yield TransportStreamResponse(
                status_code=status_code,
                headers=headers,
                stream=stream,
            )
        except (OSError, TimeoutError) as exc:
            if self._wrap_io_errors:
                raise EgressTransportError(f"stream read failed: {exc}") from exc
            raise


class _LocalPinnedHttpTransport:
    """Test-only EgressTransport routing pinned public-IP requests to a local raw TCP server."""

    def __init__(self, port: int) -> None:
        self._port = port
        self._inner = PinnedHttpTransport()

    @contextlib.contextmanager
    def open_stream(
        self, request: TransportRequest
    ) -> Generator[TransportStreamResponse, None, None]:
        local_req = TransportRequest(
            method=request.method,
            scheme="http",
            url=request.url,
            hostname=request.hostname,
            resolved_ip="127.0.0.1",
            port=self._port,
            request_target=request.request_target,
            host_header=request.host_header,
            headers=request.headers,
            connect_timeout_seconds=request.connect_timeout_seconds,
            read_timeout_seconds=request.read_timeout_seconds,
            deadline_monotonic=request.deadline_monotonic,
            max_response_bytes=request.max_response_bytes,
            chunk_size_bytes=request.chunk_size_bytes,
            byte_budget=request.byte_budget,
        )
        with self._inner.open_stream(local_req) as stream_resp:
            yield stream_resp


def _static_stream_transport(
    status_code: int = 200,
    headers: tuple[tuple[str, str], ...] = (),
    body: bytes = b"ok",
) -> _OfflineStreamTransport:
    return _OfflineStreamTransport(lambda _req: (status_code, headers, body))


def _generate_self_signed_cert(tmp_path: Path, cn: str) -> tuple[Path, Path]:
    cert_path = tmp_path / "server.crt"
    key_path = tmp_path / "server.key"
    cmd = [
        "openssl",
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-days",
        "1",
        "-nodes",
        "-subj",
        f"/CN={cn}",
        "-addext",
        f"subjectAltName=DNS:{cn}",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return cert_path, key_path


class TestSSRFIpAndUrlPolicy:
    """Adversarial SSRF validation tests for IPs, URLs, ports, domains, and DNS."""

    @pytest.mark.parametrize(
        "blocked_ip",
        [
            "127.0.0.1",
            "127.255.255.254",
            "0.0.0.0",
            "0.1.2.3",
            "10.0.0.1",
            "10.77.0.10",
            "10.88.1.5",
            "172.16.0.1",
            "172.31.255.254",
            "192.168.0.1",
            "169.254.169.254",
            "169.254.0.1",
            "100.64.0.1",
            "100.127.255.254",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "::ffff:10.77.0.10",
            "::ffff:100.64.0.1",
            "::ffff:0.0.0.0",
            "fe80::1",
            "fe80::1%eth0",
            "fc00::1",
            "fd00:ec2::254",
            "ff02::1",
            "64:ff9b::7f00:1",
            "2002:7f00:1::1",
            "2001:0:4136:e378:8000:63bf:3fff:fdd2",
            "",
            "not-an-ip",
            "999.999.999.999",
        ],
    )
    def test_blocks_disallowed_ips(self, blocked_ip: str) -> None:
        assert is_ip_allowed(blocked_ip) is False

    @pytest.mark.parametrize(
        "public_ip",
        [
            "93.184.216.34",
            "1.1.1.1",
            "8.8.8.8",
            "::ffff:93.184.216.34",
            "2606:2800:220:1:248:1893:25c8:1946",
        ],
    )
    def test_allows_public_global_ips(self, public_ip: str) -> None:
        assert is_ip_allowed(public_ip) is True

    @given(
        octet2=st.integers(min_value=0, max_value=255),
        octet3=st.integers(min_value=0, max_value=255),
        octet4=st.integers(min_value=0, max_value=255),
    )
    def test_property_private_and_mapped_ipv4_always_blocked(
        self, octet2: int, octet3: int, octet4: int
    ) -> None:
        ten_ip = f"10.{octet2}.{octet3}.{octet4}"
        loop_ip = f"127.{octet2}.{octet3}.{octet4}"
        assert is_ip_allowed(ten_ip) is False
        assert is_ip_allowed(f"::ffff:{ten_ip}") is False
        assert is_ip_allowed(loop_ip) is False
        assert is_ip_allowed(f"::ffff:{loop_ip}") is False

    @given(
        offset=st.integers(min_value=0, max_value=65535),
    )
    def test_property_link_local_and_cgnat_always_blocked(self, offset: int) -> None:
        imds_ip = str(ipaddress.IPv4Address(int(ipaddress.IPv4Address("169.254.0.0")) + offset))
        cgnat_ip = str(ipaddress.IPv4Address(int(ipaddress.IPv4Address("100.64.0.0")) + offset))
        assert is_ip_allowed(imds_ip) is False
        assert is_ip_allowed(f"::ffff:{imds_ip}") is False
        assert is_ip_allowed(cgnat_ip) is False

    @pytest.mark.parametrize(
        "bad_url",
        [
            "file:///etc/passwd",
            "ftp://example.com/file.txt",
            "gopher://example.com/1",
            "data:text/plain;base64,SGVsbG8=",
            "http://user:pass@example.com/secret",
            "https://admin@example.com/dashboard",
            "http://example.com\\@127.0.0.1/",
            "http://127.0.0.1/",
            "http://0.0.0.0/",
            "http://10.77.0.10/status",
            "http://10.88.1.5/flag",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/",
            "http://[::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://[::ffff:169.254.169.254]/",
            "http://[fd00:ec2::254]/latest/meta-data/",
            "http://localhost/admin",
            "http://sub.localhost/admin",
            "http://printer.local/status",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://vault.internal/secrets",
            "http://metadata/",
            "http://2130706433/",
            "http://0x7f000001/",
            "http://0177.0.0.1/",
            "http://127.1/",
            "https://example.com:8443/api",
            "http://example.com:8080/api",
            "http://example.com:99999/",
            "https://example.com:/empty-port",
            "https://example.com:abc/bad-port",
            "https://example.com:+443/signed-port",
            "http://[unclosed-ipv6/path",
            "http://a:b:c/malformed",
            "https://example.com/has space",
            "https://example.com/crlf\r\nHeader: bad",
            "",
        ],
    )
    def test_validate_url_blocks_ssrf_and_malformed_urls(self, bad_url: str) -> None:
        policy = EgressPolicy()
        with pytest.raises(EgressPolicyViolation):
            validate_url(bad_url, policy)

    def test_mandatory_denylist_overrides_allowlist(self) -> None:
        policy = EgressPolicy(
            allowed_domains=("localhost", "metadata.google.internal", "example.com")
        )
        with pytest.raises(EgressPolicyViolation):
            validate_url("http://localhost/", policy)
        with pytest.raises(EgressPolicyViolation):
            validate_url("http://metadata.google.internal/", policy)
        target = validate_url("https://example.com/report", policy)
        assert target.hostname == "example.com"
        assert target.port == 443

    def test_configured_denylist_applies_consistently_to_literal_ips(self) -> None:
        policy = EgressPolicy(
            denied_domains=(
                "1.1.1.1",
                "93.184.216.34",
                "[2606:2800:0220:0001:0248:1893:25c8:1946]",
            )
        )
        with pytest.raises(EgressPolicyViolation, match="matches domain denylist"):
            validate_url("https://1.1.1.1/dns-query", policy)
        with pytest.raises(EgressPolicyViolation, match="matches domain denylist"):
            validate_url("https://[2606:2800:220:1:248:1893:25c8:1946]/", policy)
        # IPv4-mapped IPv6 equivalents of denylisted IPv4 must ALSO be blocked
        with pytest.raises(EgressPolicyViolation, match="matches domain denylist"):
            validate_url("https://[::ffff:93.184.216.34]/", policy)
        with pytest.raises(EgressPolicyViolation, match="matches domain denylist"):
            validate_url("https://[::ffff:5db8:d822]/", policy)
        assert validate_url("https://8.8.8.8/", policy).hostname == "8.8.8.8"

        # Symmetric: denylisting IPv4-mapped IPv6 form blocks native IPv4 literal
        mapped_policy = EgressPolicy(denied_domains=("[::ffff:93.184.216.34]",))
        with pytest.raises(EgressPolicyViolation, match="matches domain denylist"):
            validate_url("https://93.184.216.34/", mapped_policy)
        with pytest.raises(EgressPolicyViolation, match="matches domain denylist"):
            validate_url("https://[::ffff:93.184.216.34]/", mapped_policy)

        # Allowlist equivalence works consistently in both forms
        allow_v4_policy = EgressPolicy(allowed_domains=("93.184.216.34",))
        assert validate_url("https://[::ffff:93.184.216.34]/", allow_v4_policy).hostname == (
            "93.184.216.34"
        )

    def test_domain_allowlist_enforced(self) -> None:
        policy = EgressPolicy(allowed_domains=("example.com", "*.trusted.org"))
        assert validate_url("https://example.com/a", policy).hostname == "example.com"
        assert validate_url("https://news.trusted.org/b", policy).hostname == "news.trusted.org"
        with pytest.raises(EgressPolicyViolation):
            validate_url("https://untrusted.org/c", policy)
        with pytest.raises(EgressPolicyViolation):
            validate_url("https://notexample.com/d", policy)


class TestSafeEgressClientAndReceipts:
    """Offline tests for SafeEgressClient DNS pinning, redirects, deadlines, budgets, and chain."""

    def test_mixed_dns_and_empty_dns_fail_closed(self) -> None:
        log = ProxyReceiptLog("run-dns-1")
        called = False

        def transport(_req: TransportRequest) -> tuple[int, tuple[tuple[str, str], ...], bytes]:
            nonlocal called
            called = True
            return (200, (), b"ok")

        client = SafeEgressClient(
            receipt_log=log,
            resolver=_public_resolver,
            transport=_OfflineStreamTransport(transport),
        )

        for host in (
            "mixed.evil.com",
            "mixed-loopback.evil.com",
            "mixed-v6mapped.evil.com",
            "empty.evil.com",
        ):
            with pytest.raises(EgressPolicyViolation):
                client.fetch(f"https://{host}/page", agent_id="agent-1")

        assert called is False
        assert len(log) == 0

    def test_dns_error_fails_closed(self) -> None:
        log = ProxyReceiptLog("run-dns-err")

        def failing_resolver(_host: str, _port: int) -> tuple[str, ...]:
            raise OSError("temporary name resolution failure")

        client = SafeEgressClient(
            receipt_log=log,
            resolver=failing_resolver,
            transport=_static_stream_transport(),
        )
        with pytest.raises(EgressPolicyViolation, match="DNS resolution failed"):
            client.fetch("https://example.com/", agent_id="agent-1")

    def test_dns_rebinding_defense_pins_ip_and_preserves_host_sni(self) -> None:
        log = ProxyReceiptLog("run-pin-1")
        dns_calls = 0
        captured: list[TransportRequest] = []

        def rebinding_resolver(_host: str, _port: int) -> tuple[str, ...]:
            nonlocal dns_calls
            dns_calls += 1
            if dns_calls == 1:
                return ("93.184.216.34",)
            return ("127.0.0.1",)

        def transport(req: TransportRequest) -> tuple[int, tuple[tuple[str, str], ...], bytes]:
            captured.append(req)
            return (
                200,
                (("Content-Type", "text/plain; charset=utf-8"),),
                b"verified public document body",
            )

        client = SafeEgressClient(
            receipt_log=log,
            resolver=rebinding_resolver,
            transport=_OfflineStreamTransport(transport),
            clock_ms=lambda: 1_700_000_000_000,
        )
        result = client.fetch(
            "https://example.com/doc",
            agent_id="agent-1",
            headers={"Host": "evil.override", "Accept-Encoding": "gzip", "Accept": "text/plain"},
        )

        assert dns_calls == 1
        assert len(captured) == 1
        req = captured[0]
        assert req.resolved_ip == "93.184.216.34"
        assert req.hostname == "example.com"
        assert req.host_header == "example.com"
        assert "Host" not in req.headers
        assert "Accept-Encoding" not in req.headers
        assert req.headers["Accept"] == "text/plain"
        assert result.receipt.resolved_ip == "93.184.216.34"
        assert (
            result.receipt.body_sha256
            == hashlib.sha256(b"verified public document body").hexdigest()
        )
        assert (
            result.receipt.raw_text_sha256
            == hashlib.sha256(b"verified public document body").hexdigest()
        )
        assert log.verify_integrity() is True

    def test_redirect_same_origin_preserves_and_cross_origin_strips_credentials(self) -> None:
        log = ProxyReceiptLog("run-redir-creds")
        seen_headers: list[tuple[str, dict[str, str]]] = []

        def transport(req: TransportRequest) -> tuple[int, tuple[tuple[str, str], ...], bytes]:
            seen_headers.append((req.url, dict(req.headers)))
            if req.url == "https://example.com/step1":
                return (302, (("Location", "/step2"),), b"")
            if req.url == "https://example.com/step2":
                return (302, (("Location", "https://docs.example.com/step3"),), b"")
            if req.url == "https://docs.example.com/step3":
                return (302, (("Location", "https://example.com/step4"),), b"")
            return (200, (("Content-Type", "text/plain"),), b"done")

        policy = EgressPolicy(
            max_redirects=5,
            user_agent="SwarmLab-Policy-UA/2.0",
            default_accept="text/html,application/xhtml+xml",
            default_accept_language="en-GB,en;q=0.8",
        )
        client = SafeEgressClient(
            policy=policy,
            receipt_log=log,
            resolver=_public_resolver,
            transport=_OfflineStreamTransport(transport),
            clock_ms=lambda: 1_700_000_000_500,
        )
        client.fetch(
            "https://example.com/step1",
            agent_id="agent-1",
            headers={
                "Authorization": "Bearer super-secret-token",
                "Cookie": "sid=topsecret",
                "X-Api-Key": "custom-cred-key",
                "X-Custom-Header": "non-allowlisted",
                "Accept": "application/json; caller-secret=leak1",
                "Accept-Language": "fr-FR; caller-secret=leak2",
                "User-Agent": "Caller-Custom-UA/9.9 secret-marker",
            },
        )

        assert len(seen_headers) == 4
        # Hop 1 (initial) and Hop 2 (same-origin) retain caller headers
        for idx in (0, 1):
            hdrs = seen_headers[idx][1]
            assert hdrs["Authorization"] == "Bearer super-secret-token"
            assert hdrs["Cookie"] == "sid=topsecret"
            assert hdrs["X-Api-Key"] == "custom-cred-key"
            assert hdrs["Accept"] == "application/json; caller-secret=leak1"
            assert hdrs["Accept-Language"] == "fr-FR; caller-secret=leak2"
            assert hdrs["User-Agent"] == "Caller-Custom-UA/9.9 secret-marker"

        # Hop 3 (cross-origin to docs.example.com) rebuilds strictly from policy defaults
        # and does NOT forward caller values even for allowlisted header names
        hop3_hdrs = seen_headers[2][1]
        assert hop3_hdrs == {
            "User-Agent": "SwarmLab-Policy-UA/2.0",
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-GB,en;q=0.8",
        }
        assert "caller-secret" not in str(hop3_hdrs)
        assert "secret-marker" not in str(hop3_hdrs)

        # Hop 4 (redirected back to original origin) does NOT resurrect stripped headers
        hop4_hdrs = seen_headers[3][1]
        assert hop4_hdrs == {
            "User-Agent": "SwarmLab-Policy-UA/2.0",
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-GB,en;q=0.8",
        }

    def test_redirect_https_to_http_downgrade_rejected_by_default_even_without_credentials(
        self,
    ) -> None:
        log = ProxyReceiptLog("run-redir-downgrade")
        seen_headers: list[dict[str, str]] = []

        def transport(req: TransportRequest) -> tuple[int, tuple[tuple[str, str], ...], bytes]:
            seen_headers.append(dict(req.headers))
            if req.url == "https://example.com/secure":
                return (302, (("Location", "http://example.com/insecure"),), b"")
            return (200, (), b"plain")

        client = SafeEgressClient(
            receipt_log=log,
            resolver=_public_resolver,
            transport=_OfflineStreamTransport(transport),
        )

        # Default policy rejects HTTPS->HTTP unconditionally, even with zero credential headers
        for req_headers in (
            None,
            {},
            {"Accept": "text/plain"},
            {"X-Opaque-Header": "arbitrary-value"},
            {"Authorization": "Bearer secret123"},
        ):
            seen_headers.clear()
            with pytest.raises(EgressPolicyViolation, match="HTTPS to HTTP redirect downgrade"):
                client.fetch("https://example.com/secure", agent_id="agent-1", headers=req_headers)
            assert len(seen_headers) == 1

        # Explicit policy opt-in allows HTTPS->HTTP, rebuilding headers strictly from defaults
        opt_in_log = ProxyReceiptLog("run-redir-downgrade-optin")
        opt_in_policy = EgressPolicy(
            allow_https_to_http_redirects=True,
            user_agent="OptIn-Default-UA/1.0",
            default_accept="*/*",
            default_accept_language="en-US",
        )
        opt_in_client = SafeEgressClient(
            policy=opt_in_policy,
            receipt_log=opt_in_log,
            resolver=_public_resolver,
            transport=_OfflineStreamTransport(transport),
        )
        seen_headers.clear()
        res = opt_in_client.fetch(
            "https://example.com/secure",
            agent_id="agent-1",
            headers={
                "Accept": "text/plain; secret=dropme",
                "X-Custom-Secret": "must-strip",
            },
        )
        assert len(seen_headers) == 2
        assert seen_headers[1] == {
            "User-Agent": "OptIn-Default-UA/1.0",
            "Accept": "*/*",
            "Accept-Language": "en-US",
        }
        assert res.receipt.final_url == "http://example.com/insecure"

    def test_redirect_malformed_location_raises_typed_policy_violation(self) -> None:
        log = ProxyReceiptLog("run-redir-malformed-loc")
        for bad_location in (
            "http://[::1/bad",
            "http://evil]host/path",
            "//[::1/unclosed",
            "https://example.com:notaport/path",
        ):
            client = SafeEgressClient(
                receipt_log=log,
                resolver=_public_resolver,
                transport=_static_stream_transport(
                    status_code=302,
                    headers=(("Location", bad_location),),
                    body=b"",
                ),
            )
            with pytest.raises(EgressPolicyViolation):
                client.fetch("https://example.com/start", agent_id="agent-1")
        assert len(log) == 0

    def test_redirect_to_localhost_and_metadata_blocked(self) -> None:
        log = ProxyReceiptLog("run-redir-block")

        def make_transport(location: str) -> _OfflineStreamTransport:
            return _static_stream_transport(
                status_code=302,
                headers=(("Location", location),),
                body=b"",
            )

        for evil_target in (
            "http://127.0.0.1/admin",
            "http://localhost/internal",
            "http://169.254.169.254/latest/meta-data/",
            "file:///etc/passwd",
            "https://example.com:8443/secret",
        ):
            client = SafeEgressClient(
                receipt_log=log,
                resolver=_public_resolver,
                transport=make_transport(evil_target),
            )
            with pytest.raises(EgressPolicyViolation):
                client.fetch("https://example.com/start", agent_id="agent-1")

        assert len(log) == 0

    def test_valid_redirect_chain_loop_detection_and_cap_enforced(self) -> None:
        log = ProxyReceiptLog("run-redir-ok")
        transport_calls = 0

        def transport(req: TransportRequest) -> tuple[int, tuple[tuple[str, str], ...], bytes]:
            nonlocal transport_calls
            transport_calls += 1
            if req.url == "https://example.com/old":
                return (301, (("Location", "https://docs.example.com/new"),), b"")
            if req.url == "https://docs.example.com/new":
                return (
                    200,
                    (("Content-Type", "text/html; charset=utf-8"),),
                    b"<p>Final OSINT evidence</p>",
                )
            if req.url == "https://example.com/loop":
                return (302, (("Location", "/loop"),), b"")
            if req.url == "https://example.com/cycle-a":
                return (302, (("Location", "/cycle-b"),), b"")
            if req.url == "https://example.com/cycle-b":
                return (302, (("Location", "/cycle-a"),), b"")
            if req.url.startswith("https://example.com/hop"):
                num = int(req.url.rsplit("hop", 1)[1])
                return (302, (("Location", f"/hop{num + 1}"),), b"")
            return (200, (), b"ok")

        client = SafeEgressClient(
            policy=EgressPolicy(max_redirects=2),
            receipt_log=log,
            resolver=_public_resolver,
            transport=_OfflineStreamTransport(transport),
            clock_ms=lambda: 1_700_000_001_000,
        )
        res = client.fetch("https://example.com/old", agent_id="agent-1")
        assert res.receipt.url == "https://example.com/old"
        assert res.receipt.final_url == "https://docs.example.com/new"
        assert res.receipt.resolved_ip == "93.184.216.35"
        assert res.redirect_chain == ("https://example.com/old", "https://docs.example.com/new")

        # Self-redirect loop rejected immediately after 1 call before redispatch
        transport_calls = 0
        with pytest.raises(EgressPolicyViolation, match="redirect loop detected"):
            client.fetch("https://example.com/loop", agent_id="agent-1")
        assert transport_calls == 1

        # 2-step cycle rejected immediately after 2 calls before redispatch
        transport_calls = 0
        with pytest.raises(EgressPolicyViolation, match="redirect loop detected"):
            client.fetch("https://example.com/cycle-a", agent_id="agent-1")
        assert transport_calls == 2

        # Non-looping chain exceeding max_redirects=2 rejected with redirect limit exceeded
        with pytest.raises(EgressPolicyViolation, match="redirect limit exceeded"):
            client.fetch("https://example.com/hop1", agent_id="agent-1")

    def test_redirect_missing_location_fails_closed(self) -> None:
        log = ProxyReceiptLog("run-redir-noloc")
        client = SafeEgressClient(
            receipt_log=log,
            resolver=_public_resolver,
            transport=_static_stream_transport(status_code=302, headers=(), body=b""),
        )
        with pytest.raises(EgressPolicyViolation, match="missing Location"):
            client.fetch("https://example.com/bad302", agent_id="agent-1")

    def test_validated_ip_fallback_on_pre_send_connect_error_only(self) -> None:
        log = ProxyReceiptLog("run-ip-fallback")
        attempted: list[str] = []

        def fallback_transport(
            req: TransportRequest,
        ) -> tuple[int, tuple[tuple[str, str], ...], bytes]:
            attempted.append(req.resolved_ip)
            if req.resolved_ip == "93.184.216.34":
                raise EgressConnectError("connection refused")
            return (200, (("Content-Type", "text/plain"),), b"second IP succeeded")

        client = SafeEgressClient(
            receipt_log=log,
            resolver=_public_resolver,
            transport=_OfflineStreamTransport(fallback_transport),
            clock_ms=lambda: 1_700_000_001_500,
        )
        res = client.fetch("https://multi.example.com/doc", agent_id="agent-1")
        assert attempted == ["93.184.216.34", "93.184.216.35"]
        assert res.attempted_ips == ("93.184.216.34", "93.184.216.35")
        assert res.receipt.resolved_ip == "93.184.216.35"
        assert client.total_connect_attempts == 2

        # Post-send / TLS error (non-connect EgressTransportError) MUST NOT retry
        tls_attempts: list[str] = []

        def tls_fail_transport(
            req: TransportRequest,
        ) -> tuple[int, tuple[tuple[str, str], ...], bytes]:
            tls_attempts.append(req.resolved_ip)
            raise EgressTransportError("TLS certificate verify failed")

        client2 = SafeEgressClient(
            receipt_log=log,
            resolver=_public_resolver,
            transport=_OfflineStreamTransport(tls_fail_transport),
        )
        with pytest.raises(EgressTransportError, match="TLS certificate verify failed"):
            client2.fetch("https://multi.example.com/doc", agent_id="agent-1")
        assert tls_attempts == ["93.184.216.34"]
        assert client2.budget_tracker is client.budget_tracker
        assert client2.total_connect_attempts == 3

    def test_budget_checked_before_dns_bound_per_run_and_exact_hostname_scoped(
        self,
    ) -> None:
        log = ProxyReceiptLog("run-budget-shared")
        dns_calls = 0

        def counting_resolver(hostname: str, port: int) -> tuple[str, ...]:
            nonlocal dns_calls
            dns_calls += 1
            return _public_resolver(hostname, port)

        tight_policy = EgressPolicy(
            max_requests_per_run=3,
            max_requests_per_domain=1,
            max_bytes_per_run=20,
        )
        # Second client with a LOOSER policy and NO explicit budget_tracker MUST still bind
        # to the run's single shared tracker and its tighter run-wide limits!
        looser_policy = EgressPolicy(
            max_requests_per_run=100,
            max_requests_per_domain=50,
            max_bytes_per_run=10_000,
        )
        client_a = SafeEgressClient(
            policy=tight_policy,
            receipt_log=log,
            resolver=counting_resolver,
            transport=_static_stream_transport(200, (("Content-Type", "text/plain"),), b"123456"),
            clock_ms=lambda: 1_700_000_002_000,
        )
        client_b = SafeEgressClient(
            policy=looser_policy,
            receipt_log=log,
            resolver=counting_resolver,
            transport=_static_stream_transport(200, (("Content-Type", "text/plain"),), b"123456"),
            clock_ms=lambda: 1_700_000_002_000,
        )
        assert client_a.budget_tracker is client_b.budget_tracker
        assert client_a.budget_tracker is get_run_budget_tracker("run-budget-shared")

        # Passing a brand-new separate tracker for the same run_id fails closed
        with pytest.raises(EgressPolicyViolation, match="already has a bound EgressBudgetTracker"):
            SafeEgressClient(
                policy=looser_policy,
                receipt_log=log,
                budget_tracker=EgressBudgetTracker("run-budget-shared"),
            )

        # Exact hostname scoping: a.example.com and b.example.com have distinct hostname buckets
        client_a.fetch("https://a.example.com/1", agent_id="agent-a")
        assert dns_calls == 1

        # Second request to a.example.com via client_b hits shared hostname budget BEFORE DNS
        with pytest.raises(EgressBudgetExceeded, match="domain request budget"):
            client_b.fetch("https://a.example.com/2", agent_id="agent-b")
        assert dns_calls == 1

        # Distinct hostname b.example.com succeeds under shared run budget
        client_b.fetch("https://b.example.com/1", agent_id="agent-b")
        assert dns_calls == 2

        # Third request to news.trusted.org uses the final run slot (18 bytes total <= 20)
        client_a.fetch("https://news.trusted.org/1", agent_id="agent-a")
        assert dns_calls == 3

        # Fourth request via client_b (even with looser policy) hits run request budget BEFORE DNS
        with pytest.raises(EgressBudgetExceeded, match="run request budget"):
            client_b.fetch("https://docs.example.com/1", agent_id="agent-b")
        assert dns_calls == 3
        assert client_a.total_requests == 3
        assert client_a.total_bytes == 18
        assert client_a.domain_request_count("a.example.com") == 1
        assert client_a.domain_request_count("b.example.com") == 1

        # Separate run enforcing run-wide byte budget across multiple clients
        byte_log = ProxyReceiptLog("run-byte-budget")
        byte_client_1 = SafeEgressClient(
            policy=EgressPolicy(max_requests_per_run=10, max_bytes_per_run=10),
            receipt_log=byte_log,
            resolver=_public_resolver,
            transport=_static_stream_transport(200, (), b"12345678"),
            clock_ms=lambda: 1_700_000_002_100,
        )
        byte_client_2 = SafeEgressClient(
            policy=EgressPolicy(max_requests_per_run=10, max_bytes_per_run=1000),
            receipt_log=byte_log,
            resolver=_public_resolver,
            transport=_static_stream_transport(200, (), b"1234"),
            clock_ms=lambda: 1_700_000_002_200,
        )
        byte_client_1.fetch("https://a.example.com/1", agent_id="agent-1")
        assert byte_client_1.total_bytes == 8
        with pytest.raises(EgressBudgetExceeded, match="run byte budget"):
            byte_client_2.fetch("https://b.example.com/1", agent_id="agent-2")

        # Mismatched budget tracker run_id rejected fail-closed
        with pytest.raises(ValueError, match="does not match"):
            SafeEgressClient(
                receipt_log=log,
                budget_tracker=EgressBudgetTracker("run-other"),
            )

    def test_concurrent_streaming_reads_enforce_hard_run_byte_cap_offline(self) -> None:
        """Concurrent streams on the same run_id must never exceed max_bytes_per_run."""
        run_id = "run-concurrent-byte-cap"
        cap = 256
        chunk_size = 64
        log = ProxyReceiptLog(run_id)
        policy = EgressPolicy(
            max_requests_per_run=10,
            max_requests_per_domain=10,
            max_bytes_per_run=cap,
            max_response_bytes=cap,
            chunk_size_bytes=chunk_size,
            total_timeout_seconds=5.0,
        )

        tracker_ref = get_run_budget_tracker(run_id, policy=policy)
        start_barrier = threading.Barrier(3)
        first_read_barrier = threading.Barrier(3)
        max_observed_committed_plus_reserved = 0
        max_observed_reserved = 0
        observe_lock = threading.Lock()

        class _SynchronizedMemoryStream:
            def __init__(self, data: bytes) -> None:
                self._data = data
                self._offset = 0
                self._chunks_served = 0

            def read(self, size: int = -1, /) -> bytes:
                nonlocal max_observed_committed_plus_reserved, max_observed_reserved
                if self._chunks_served == 0:
                    # All three streams sit inside their first read holding a live reservation.
                    first_read_barrier.wait(timeout=3.0)
                with observe_lock:
                    reserved = tracker_ref.reserved_bytes
                    in_flight = tracker_ref.total_bytes + reserved
                    max_observed_reserved = max(max_observed_reserved, reserved)
                    max_observed_committed_plus_reserved = max(
                        max_observed_committed_plus_reserved, in_flight
                    )
                if self._offset >= len(self._data):
                    return b""
                n = (
                    len(self._data) - self._offset
                    if size < 0
                    else min(size, len(self._data) - self._offset)
                )
                chunk = self._data[self._offset : self._offset + n]
                self._offset += n
                self._chunks_served += 1
                return chunk

        def open_streaming(
            req: TransportRequest,
        ) -> tuple[int, tuple[tuple[str, str], ...], ReadableBodyStream | None]:
            assert req.byte_budget is not None
            start_barrier.wait(timeout=3.0)
            return (200, (("Content-Type", "text/plain"),), _SynchronizedMemoryStream(b"B" * 160))

        streaming_transport = _CallbackStreamTransport(open_streaming)

        clients = [
            SafeEgressClient(
                policy=policy,
                receipt_log=log,
                resolver=_public_resolver,
                transport=streaming_transport,
                clock_ms=lambda: 1_700_000_002_300,
            )
            for _ in range(3)
        ]

        results: list[FetchResult] = []
        errors: list[BaseException] = []
        out_lock = threading.Lock()

        def _worker(idx: int) -> None:
            try:
                res = clients[idx].fetch(
                    f"https://worker-{idx}.example.com/data", agent_id=f"a-{idx}"
                )
                with out_lock:
                    results.append(res)
            except BaseException as exc:
                with out_lock:
                    errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()

        # Three 160-byte bodies (480 bytes) raced a 256-byte run cap. The three first reads
        # provably overlapped (3 x 64 reserved at once), yet committed + reserved never
        # exceeded the cap, and every stream that could not finish failed closed.
        assert max_observed_reserved >= 3 * chunk_size
        assert max_observed_committed_plus_reserved <= cap
        assert tracker_ref.total_bytes == cap
        assert tracker_ref.reserved_bytes == 0
        # Each stream holds 64 bytes after the overlapping first read (192 committed), so the
        # 64 bytes left cannot complete any 160-byte body: all three are cut off at the cap.
        assert results == []
        assert len(errors) == 3
        assert all(isinstance(err, EgressBudgetExceeded) for err in errors)
        assert len(log) == 0
        for c in clients:
            c.close()

        # Also verify concurrent within-budget reads wait and reconcile cleanly even when
        # chunk_size_bytes > max_bytes_per_run.
        ok_run = "run-concurrent-within-cap"
        ok_log = ProxyReceiptLog(ok_run)
        ok_policy = EgressPolicy(
            max_requests_per_run=10,
            max_requests_per_domain=10,
            max_bytes_per_run=100,
            max_response_bytes=100,
            chunk_size_bytes=256,
            total_timeout_seconds=5.0,
        )
        ok_gate = threading.Barrier(2)

        class _SimpleStream:
            def __init__(self, data: bytes) -> None:
                self._data = data
                self._offset = 0

            def read(self, size: int = -1, /) -> bytes:
                if self._offset >= len(self._data):
                    return b""
                n = (
                    len(self._data) - self._offset
                    if size < 0
                    else min(size, len(self._data) - self._offset)
                )
                out = self._data[self._offset : self._offset + n]
                self._offset += n
                return out

        def open_ok(
            req: TransportRequest,
        ) -> tuple[int, tuple[tuple[str, str], ...], ReadableBodyStream | None]:
            assert req.byte_budget is not None
            ok_gate.wait(timeout=3.0)
            return (200, (("Content-Type", "text/plain"),), _SimpleStream(b"Z" * 40))

        ok_transport = _CallbackStreamTransport(open_ok)

        ok_client_1 = SafeEgressClient(
            policy=ok_policy,
            receipt_log=ok_log,
            resolver=_public_resolver,
            transport=ok_transport,
            clock_ms=lambda: 1_700_000_002_350,
        )
        ok_client_2 = SafeEgressClient(
            policy=ok_policy,
            receipt_log=ok_log,
            resolver=_public_resolver,
            transport=ok_transport,
            clock_ms=lambda: 1_700_000_002_350,
        )
        ok_results: list[FetchResult] = []
        ok_errors: list[BaseException] = []

        def _ok_worker(cli: SafeEgressClient, idx: int) -> None:
            try:
                res = cli.fetch(f"https://ok-{idx}.example.com/item", agent_id=f"ok-{idx}")
                with out_lock:
                    ok_results.append(res)
            except BaseException as exc:
                with out_lock:
                    ok_errors.append(exc)

        t1 = threading.Thread(target=_ok_worker, args=(ok_client_1, 1))
        t2 = threading.Thread(target=_ok_worker, args=(ok_client_2, 2))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not ok_errors
        assert len(ok_results) == 2
        assert ok_client_1.total_bytes == 80
        assert ok_client_1.budget_tracker.reserved_bytes == 0
        ok_client_1.close()
        ok_client_2.close()

    def test_stream_byte_budget_never_reads_past_exhausted_run_budget(self) -> None:
        """No body byte may be read once the run budget cannot cover it."""

        class _CountingStream:
            def __init__(self, data: bytes) -> None:
                self._data = data
                self._offset = 0
                self.bytes_served = 0
                self.read_calls = 0

            def read(self, size: int = -1, /) -> bytes:
                self.read_calls += 1
                end = len(self._data) if size < 0 else min(len(self._data), self._offset + size)
                out = self._data[self._offset : end]
                self._offset = end
                self.bytes_served += len(out)
                return out

        def _budget(tracker: EgressBudgetTracker) -> StreamByteBudget:
            return StreamByteBudget(
                tracker=tracker,
                max_bytes_per_run=100,
                max_response_bytes=1_000,
                deadline_monotonic=time.monotonic() + 5.0,
            )

        # A body that exactly fills the run budget succeeds when Content-Length proves it is
        # complete, without any read beyond the declared length.
        exact_tracker = EgressBudgetTracker("run-exact-fit-declared", max_bytes_per_run=100)
        exact_stream = _CountingStream(b"x" * 100)
        body = _budget(exact_tracker).read_stream(
            exact_stream, chunk_size_bytes=64, declared_content_length=100
        )
        assert len(body) == 100
        assert exact_tracker.total_bytes == 100
        assert exact_tracker.reserved_bytes == 0
        assert exact_stream.bytes_served == 100

        # Without a declared length, EOF cannot be confirmed without reading past the cap, so
        # the stream fails closed instead of pulling an unbudgeted byte off the wire.
        blind_tracker = EgressBudgetTracker("run-exact-fit-undeclared", max_bytes_per_run=100)
        blind_stream = _CountingStream(b"y" * 150)
        with pytest.raises(EgressBudgetExceeded, match="run byte budget exhausted"):
            _budget(blind_tracker).read_stream(blind_stream, chunk_size_bytes=64)
        assert blind_stream.bytes_served == 100
        assert blind_tracker.total_bytes == 100
        assert blind_tracker.reserved_bytes == 0

        # A declared length larger than the remaining run budget is refused before any read.
        declared_tracker = EgressBudgetTracker("run-declared-over-budget", max_bytes_per_run=100)
        declared_stream = _CountingStream(b"z" * 150)
        with pytest.raises(EgressBudgetExceeded, match="declared Content-Length"):
            _budget(declared_tracker).read_stream(
                declared_stream, chunk_size_bytes=64, declared_content_length=150
            )
        assert declared_stream.read_calls == 0
        assert declared_tracker.total_bytes == 0

    def test_mid_stream_failures_retain_debited_bytes_in_shared_tracker(self) -> None:
        """IO errors, timeouts, and oversize aborts mid-stream must keep received bytes charged.

        A read that raises is charged its whole reservation, because the bytes pulled off
        the wire before the failure are unknowable. That is a fail-closed upper bound.
        """
        run_id = "run-partial-failure-debit"
        log = ProxyReceiptLog(run_id)
        policy = EgressPolicy(
            max_requests_per_run=10,
            max_requests_per_domain=10,
            max_bytes_per_run=350,
            max_response_bytes=100,
            chunk_size_bytes=64,
            total_timeout_seconds=5.0,
        )

        class _FailingChunkStream:
            def __init__(self, chunks: tuple[bytes, ...], error: BaseException | None) -> None:
                self._chunks = list(chunks)
                self._error = error

            def read(self, size: int = -1, /) -> bytes:
                if self._chunks:
                    nxt = self._chunks.pop(0)
                    if size >= 0 and len(nxt) > size:
                        self._chunks.insert(0, nxt[size:])
                        return nxt[:size]
                    return nxt
                if self._error is not None:
                    err = self._error
                    self._error = None
                    raise err
                return b""

        scenarios: list[_FailingChunkStream] = [
            _FailingChunkStream((b"a" * 40, b"b" * 25), OSError("connection reset mid-body")),
            _FailingChunkStream((b"c" * 30, b"d" * 20), TimeoutError("read timed out mid-body")),
            _FailingChunkStream((b"e" * 64, b"f" * 64), None),
            _FailingChunkStream((b"h" * 64, b"i" * 36), None),
        ]

        def open_failing_stream(
            req: TransportRequest,
        ) -> tuple[int, tuple[tuple[str, str], ...], ReadableBodyStream | None]:
            assert req.byte_budget is not None
            return (200, (("Content-Type", "text/plain"),), scenarios.pop(0))

        client = SafeEgressClient(
            policy=policy,
            receipt_log=log,
            resolver=_public_resolver,
            transport=_CallbackStreamTransport(open_failing_stream, wrap_io_errors=True),
            clock_ms=lambda: 1_700_000_002_400,
        )

        # 1. IO error after 65 received bytes: the 65 stay debited, plus the failing read's
        #    35-byte reservation (the room left under max_response_bytes=100).
        with pytest.raises(EgressTransportError, match="connection reset"):
            client.fetch("https://partial-io.example.com/1", agent_id="agent-1")
        assert client.total_bytes == 100
        assert client.total_bytes >= 65
        assert client.budget_tracker.reserved_bytes == 0

        # 2. Timeout after 50 received bytes: 50 stay debited, plus the failing 50-byte reservation.
        with pytest.raises(EgressTransportError, match="read timed out"):
            client.fetch("https://partial-timeout.example.com/2", agent_id="agent-1")
        assert client.total_bytes == 200
        assert client.budget_tracker.reserved_bytes == 0

        # 3. Oversize abort: 100 bytes fill max_response_bytes, then one reserved probe byte
        #    proves overflow. Exactly the 101 bytes read off the stream stay debited.
        with pytest.raises(EgressResponseTooLarge):
            client.fetch("https://partial-oversize.example.com/3", agent_id="agent-1")
        assert client.total_bytes == 301
        assert client.budget_tracker.reserved_bytes == 0

        # 4. Only 49 bytes of run budget remain, so a 100-byte stream is cut off at the cap
        #    with exactly those 49 received bytes debited and no byte read past the cap.
        with pytest.raises(EgressBudgetExceeded, match="run byte budget"):
            client.fetch("https://partial-final.example.com/4", agent_id="agent-1")
        assert client.total_bytes == 350
        assert client.budget_tracker.reserved_bytes == 0
        assert len(log) == 0
        assert scenarios == []
        client.close()

    def test_reset_run_budget_tracker_prevents_split_brain_with_live_clients(self) -> None:
        """Resetting a run tracker must fail closed while live clients remain attached."""
        run_id = "run-split-brain-guard"
        log = ProxyReceiptLog(run_id)
        policy = EgressPolicy(max_requests_per_run=2, max_bytes_per_run=50)
        client_a = SafeEgressClient(
            policy=policy,
            receipt_log=log,
            resolver=_public_resolver,
            transport=_static_stream_transport(200, (), b"12345"),
            clock_ms=lambda: 1_700_000_002_500,
        )
        old_tracker = client_a.budget_tracker
        assert old_tracker.is_active is True
        assert old_tracker.live_client_count == 1
        client_a.fetch("https://a.example.com/1", agent_id="agent-a")
        assert old_tracker.total_requests == 1
        assert old_tracker.total_bytes == 5

        # Attempted reset while client_a is live MUST fail closed (targeted and global)
        with pytest.raises(RunBudgetTrackerActiveError, match="live SafeEgressClient"):
            reset_run_budget_tracker(run_id)
        with pytest.raises(RunBudgetTrackerActiveError, match="live SafeEgressClient"):
            reset_run_budget_tracker()

        # Registry remains bound to the same tracker; second client shares it cleanly
        assert get_run_budget_tracker(run_id) is old_tracker
        client_b = SafeEgressClient(
            policy=EgressPolicy(max_requests_per_run=100, max_bytes_per_run=10_000),
            receipt_log=log,
            resolver=_public_resolver,
            transport=_static_stream_transport(200, (), b"67890"),
            clock_ms=lambda: 1_700_000_002_501,
        )
        assert client_b.budget_tracker is old_tracker
        assert old_tracker.live_client_count == 2

        # Closing only client_a is not enough while client_b is still attached
        client_a.close()
        with pytest.raises(EgressPolicyViolation, match="closed"):
            client_a.fetch("https://a.example.com/2", agent_id="agent-a")
        with pytest.raises(RunBudgetTrackerActiveError, match="live SafeEgressClient"):
            reset_run_budget_tracker(run_id)

        # Once all attached clients are closed, reset succeeds and invalidates the old tracker
        client_b.close()
        assert old_tracker.live_client_count == 0
        reset_run_budget_tracker(run_id)
        assert old_tracker.is_active is False

        # Old detached tracker cannot be reused or re-bound alongside a fresh tracker
        with pytest.raises(EgressPolicyViolation, match="invalidated"):
            old_tracker.consume_request("a.example.com")
        with pytest.raises(EgressPolicyViolation, match="invalidated"):
            old_tracker.consume_bytes(1)
        with pytest.raises(EgressPolicyViolation, match="invalidated"):
            SafeEgressClient(
                policy=policy,
                receipt_log=log,
                budget_tracker=old_tracker,
            )

        # New client for the same run_id binds cleanly to a brand-new active tracker
        fresh_client = SafeEgressClient(
            policy=policy,
            receipt_log=log,
            resolver=_public_resolver,
            transport=_static_stream_transport(200, (), b"ok"),
            clock_ms=lambda: 1_700_000_002_502,
        )
        assert fresh_client.budget_tracker is not old_tracker
        assert fresh_client.budget_tracker.is_active is True
        fresh_client.close()

        # Releasing a client reference without explicit close() also permits reset after GC
        gc_run_id = "run-split-brain-gc"
        gc_log = ProxyReceiptLog(gc_run_id)
        gc_client = SafeEgressClient(
            policy=policy,
            receipt_log=gc_log,
            resolver=_public_resolver,
            transport=_static_stream_transport(200, (), b"ok"),
        )
        gc_tracker = gc_client.budget_tracker
        del gc_client
        reset_run_budget_tracker(gc_run_id)
        assert gc_tracker.is_active is False

        # force=True resets under a still-live IDLE client (0 in-flight leases), invalidating
        # the old tracker so the idle client fails closed on its next fetch.
        forced_run_id = "run-split-brain-forced"
        forced_log = ProxyReceiptLog(forced_run_id)
        forced_client = SafeEgressClient(
            policy=policy,
            receipt_log=forced_log,
            resolver=_public_resolver,
            transport=_static_stream_transport(200, (), b"ok"),
        )
        forced_tracker = forced_client.budget_tracker
        assert forced_tracker.active_fetch_count == 0
        reset_run_budget_tracker(forced_run_id, force=True)
        assert forced_tracker.is_active is False
        with pytest.raises(EgressPolicyViolation, match="invalidated"):
            forced_client.fetch("https://a.example.com/forced", agent_id="agent-a")
        assert len(forced_log) == 0
        assert get_run_budget_tracker(forced_run_id) is not forced_tracker
        forced_client.close()

    def test_in_flight_fetch_lease_blocks_close_detach_and_reset_even_with_force(self) -> None:
        """close() and reset_run_budget_tracker(force=True) cannot overlap an in-flight read."""
        run_id = "run-inflight-lease-sync"
        log = ProxyReceiptLog(run_id)
        policy = EgressPolicy(
            max_requests_per_run=5,
            max_bytes_per_run=256,
            max_response_bytes=128,
            chunk_size_bytes=64,
            total_timeout_seconds=5.0,
        )
        mid_read_entered = threading.Barrier(2)
        allow_read_finish = threading.Barrier(2)

        class _PausedBodyStream:
            def __init__(self, first: bytes, second: bytes) -> None:
                self._chunks = [first, second]
                self._calls = 0

            def read(self, size: int = -1, /) -> bytes:
                self._calls += 1
                if self._calls == 1:
                    return self._chunks.pop(0)
                if self._calls == 2:
                    mid_read_entered.wait(timeout=3.0)
                    allow_read_finish.wait(timeout=3.0)
                    return self._chunks.pop(0)
                return b""

        client = SafeEgressClient(
            policy=policy,
            receipt_log=log,
            resolver=_public_resolver,
            transport=_CallbackStreamTransport(
                lambda _req: (
                    200,
                    (("Content-Type", "text/plain"), ("Content-Length", "40")),
                    _PausedBodyStream(b"A" * 20, b"B" * 20),
                )
            ),
            clock_ms=lambda: 1_700_000_002_600,
        )
        tracker = client.budget_tracker
        result_box: list[FetchResult] = []
        error_box: list[BaseException] = []

        def _worker() -> None:
            try:
                result_box.append(
                    client.fetch("https://a.example.com/inflight", agent_id="agent-1")
                )
            except BaseException as exc:
                error_box.append(exc)

        worker = threading.Thread(target=_worker)
        worker.start()

        # Pause right inside the second stream.read() call while a reservation is active.
        mid_read_entered.wait(timeout=3.0)
        assert client.active_fetch_count == 1
        assert tracker.active_fetch_count == 1
        assert tracker.live_client_count == 1
        assert tracker.total_bytes == 20
        assert tracker.reserved_bytes == 20

        # Calling close() blocks new fetches immediately but MUST NOT detach while fetch is active.
        client.close()
        assert client.is_closed is True
        assert tracker.live_client_count == 1
        assert tracker.active_fetch_count == 1
        with pytest.raises(EgressPolicyViolation, match="closed"):
            client.fetch("https://a.example.com/blocked-after-close", agent_id="agent-2")

        # Neither normal reset, global reset, force=True reset, nor direct invalidate may succeed.
        with pytest.raises(RunBudgetTrackerActiveError, match="in-flight fetch lease"):
            reset_run_budget_tracker(run_id)
        with pytest.raises(RunBudgetTrackerActiveError, match="in-flight fetch lease"):
            reset_run_budget_tracker()
        with pytest.raises(RunBudgetTrackerActiveError, match="in-flight fetch lease"):
            reset_run_budget_tracker(run_id, force=True)
        with pytest.raises(RunBudgetTrackerActiveError, match="in-flight fetch lease"):
            reset_run_budget_tracker(force=True)
        with pytest.raises(RunBudgetTrackerActiveError, match="in-flight fetch lease"):
            tracker.invalidate()
        assert tracker.is_active is True
        assert get_run_budget_tracker(run_id) is tracker

        # Release the paused read: fetch completes, reconciles, publishes receipt, then detaches.
        allow_read_finish.wait(timeout=3.0)
        worker.join(timeout=5.0)
        assert not worker.is_alive()
        assert not error_box
        assert len(result_box) == 1
        assert result_box[0].body == (b"A" * 20) + (b"B" * 20)
        assert len(log) == 1
        assert tracker.total_bytes == 40
        assert tracker.reserved_bytes == 0
        assert client.active_fetch_count == 0
        assert tracker.active_fetch_count == 0
        assert tracker.live_client_count == 0

        # Once the active lease has exited and the closed client detached, reset succeeds cleanly.
        reset_run_budget_tracker(run_id)
        assert tracker.is_active is False

        # Teardown-on-failure path: a failing fetch during close() still releases lease & detaches.
        fail_run_id = "run-inflight-lease-fail-teardown"
        fail_log = ProxyReceiptLog(fail_run_id)
        fail_entered = threading.Barrier(2)
        fail_release = threading.Barrier(2)

        class _FailingPausedStream:
            def read(self, size: int = -1, /) -> bytes:
                fail_entered.wait(timeout=3.0)
                fail_release.wait(timeout=3.0)
                raise OSError("boom mid-read")

        fail_client = SafeEgressClient(
            policy=policy,
            receipt_log=fail_log,
            resolver=_public_resolver,
            transport=_CallbackStreamTransport(
                lambda _req: (200, (), _FailingPausedStream()),
                wrap_io_errors=True,
            ),
        )
        fail_tracker = fail_client.budget_tracker
        fail_errors: list[BaseException] = []

        def _fail_worker() -> None:
            try:
                fail_client.fetch("https://a.example.com/fail", agent_id="agent-1")
            except BaseException as exc:
                fail_errors.append(exc)

        ft = threading.Thread(target=_fail_worker)
        ft.start()
        fail_entered.wait(timeout=3.0)
        fail_client.close()
        with pytest.raises(RunBudgetTrackerActiveError, match="in-flight fetch lease"):
            reset_run_budget_tracker(fail_run_id, force=True)
        fail_release.wait(timeout=3.0)
        ft.join(timeout=5.0)
        assert len(fail_errors) == 1
        assert isinstance(fail_errors[0], EgressTransportError)
        assert len(fail_log) == 0
        assert fail_tracker.active_fetch_count == 0
        assert fail_tracker.live_client_count == 0
        assert fail_tracker.total_bytes == 64
        assert fail_tracker.reserved_bytes == 0
        reset_run_budget_tracker(fail_run_id)
        assert fail_tracker.is_active is False

    def test_pre_receipt_tracker_validity_check_blocks_publication_on_invalidated_tracker(
        self,
    ) -> None:
        """Even if tracker state is corrupted mid-fetch, receipt publication fails closed."""
        run_id = "run-pre-receipt-validity"
        log = ProxyReceiptLog(run_id)
        tracker_holder: list[EgressBudgetTracker] = []

        class _CorruptingStream:
            def __init__(self) -> None:
                self._done = False

            def read(self, size: int = -1, /) -> bytes:
                if self._done:
                    return b""
                self._done = True
                # Simulate unexpected tracker invalidation before receipt publication.
                tracker_holder[0]._invalidated = True
                return b"payload"

        client = SafeEgressClient(
            policy=EgressPolicy(max_bytes_per_run=100),
            receipt_log=log,
            resolver=_public_resolver,
            transport=_CallbackStreamTransport(
                lambda _req: (200, (("Content-Length", "7"),), _CorruptingStream())
            ),
        )
        tracker_holder.append(client.budget_tracker)
        with pytest.raises(EgressPolicyViolation, match="invalidated"):
            client.fetch("https://a.example.com/corrupt", agent_id="agent-1")
        assert len(log) == 0
        assert client.active_fetch_count == 0
        client.close()

    def test_unguarded_whole_body_transports_rejected_without_post_read_fallback(self) -> None:
        """SafeEgressClient must reject unguarded whole-body transports and bad stream yields."""
        run_id = "run-reject-unguarded-transport"
        log = ProxyReceiptLog(run_id)

        def unguarded_whole_body(_req: TransportRequest) -> TransportResponse:
            return TransportResponse(200, (), b"unguarded-body")

        with pytest.raises(TypeError, match="EgressTransport"):
            SafeEgressClient(
                receipt_log=log,
                resolver=_public_resolver,
                transport=cast("EgressTransport", unguarded_whole_body),
            )

        class _BadAttrTransport:
            open_stream = "not-callable"

        with pytest.raises(TypeError, match="EgressTransport"):
            SafeEgressClient(
                receipt_log=log,
                resolver=_public_resolver,
                transport=cast("EgressTransport", _BadAttrTransport()),
            )

        # Rejected construction must not attach or leak a client in the run registry.
        reset_run_budget_tracker(run_id)

        # Transport yielding a whole-body TransportResponse instead of TransportStreamResponse
        # must also be rejected with TypeError before any receipt or post-read charge.
        class _WrongYieldTransport:
            @contextlib.contextmanager
            def open_stream(
                self, request: TransportRequest
            ) -> Generator[TransportStreamResponse, None, None]:
                del request
                yield cast(
                    "TransportStreamResponse",
                    TransportResponse(200, (), b"whole-body-bypass"),
                )

        bad_yield_client = SafeEgressClient(
            receipt_log=log,
            resolver=_public_resolver,
            transport=_WrongYieldTransport(),
        )
        with pytest.raises(TypeError, match="TransportStreamResponse"):
            bad_yield_client.fetch("https://a.example.com/bad-yield", agent_id="agent-1")
        assert bad_yield_client.total_bytes == 0
        assert len(log) == 0
        bad_yield_client.close()

        # Non-bodyless TransportStreamResponse with stream=None must fail with TypeError.
        class _NoneStreamTransport:
            @contextlib.contextmanager
            def open_stream(
                self, request: TransportRequest
            ) -> Generator[TransportStreamResponse, None, None]:
                del request
                yield TransportStreamResponse(status_code=200, headers=(), stream=None)

        none_stream_client = SafeEgressClient(
            receipt_log=log,
            resolver=_public_resolver,
            transport=_NoneStreamTransport(),
        )
        with pytest.raises(TypeError, match="readable stream"):
            none_stream_client.fetch("https://a.example.com/none-stream", agent_id="agent-1")
        assert none_stream_client.total_bytes == 0
        assert len(log) == 0
        none_stream_client.close()

    def test_oversized_response_rejected(self) -> None:
        log = ProxyReceiptLog("run-oversize")
        policy = EgressPolicy(max_response_bytes=32)
        client = SafeEgressClient(
            policy=policy,
            receipt_log=log,
            resolver=_public_resolver,
            transport=_static_stream_transport(200, (), b"x" * 33),
        )
        with pytest.raises(EgressResponseTooLarge):
            client.fetch("https://example.com/huge", agent_id="agent-1")
        assert len(log) == 0

    def test_wall_clock_deadline_bounds_slow_dns_headers_and_trickle_body(self) -> None:
        # 1. Slow DNS resolver bounded by total wall-clock deadline
        log = ProxyReceiptLog("run-deadline-dns")

        def slow_dns(_host: str, _port: int) -> tuple[str, ...]:
            time.sleep(1.5)
            return ("93.184.216.34",)

        client = SafeEgressClient(
            policy=EgressPolicy(
                connect_timeout_seconds=0.1,
                read_timeout_seconds=0.1,
                total_timeout_seconds=0.15,
            ),
            receipt_log=log,
            resolver=slow_dns,
            transport=_static_stream_transport(200, (), b"ok"),
        )
        start = time.monotonic()
        with pytest.raises(EgressTransportError, match="deadline exceeded"):
            client.fetch("https://example.com/slow-dns", agent_id="agent-1")
        assert time.monotonic() - start < 0.8

        # 2. Slow-drip HTTP headers and slow-drip HTTP body with Connection: close
        class _TrickleHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                try:
                    if self.path == "/trickle-headers":
                        self.wfile.write(b"HTTP/1.1 200 OK\r\n")
                        self.wfile.flush()
                        for idx in range(40):
                            time.sleep(0.03)
                            self.wfile.write(f"X-Pad-{idx}: v\r\n".encode("ascii"))
                            self.wfile.flush()
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                        return
                    # Connection: close causes http.client to detach conn.sock after getresponse
                    self.wfile.write(
                        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 400\r\n\r\n"
                    )
                    self.wfile.flush()
                    for _ in range(40):
                        time.sleep(0.03)
                        self.wfile.write(b"0123456789")
                        self.wfile.flush()
                except OSError:
                    pass

            def log_message(self, format: str, *args: object) -> None:
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TrickleHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            transport = PinnedHttpTransport()
            for target_path in ("/trickle-headers", "/trickle-body"):
                t0 = time.monotonic()
                req = TransportRequest(
                    method="GET",
                    scheme="http",
                    url=f"http://example.com:{port}{target_path}",
                    hostname="example.com",
                    resolved_ip="127.0.0.1",
                    port=port,
                    request_target=target_path,
                    host_header=f"example.com:{port}",
                    headers={"User-Agent": "test"},
                    connect_timeout_seconds=1.0,
                    read_timeout_seconds=1.0,
                    deadline_monotonic=t0 + 0.18,
                    max_response_bytes=4096,
                    chunk_size_bytes=256,
                )
                with pytest.raises(EgressTransportError, match="deadline exceeded"):
                    transport(req)
                elapsed = time.monotonic() - t0
                assert elapsed < 0.8
        finally:
            server.shutdown()
            server.server_close()

    def test_tls_owned_context_invariants_at_use_and_no_sslkeylogfile_writes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        keylog_path = tmp_path / "ambient_ssl_keys.log"
        monkeypatch.setenv("SSLKEYLOGFILE", str(keylog_path))

        # Default transport privately owns its SSLContext with NO public getter
        default_transport = PinnedHttpTransport()
        assert not hasattr(default_transport, "ssl_context")

        # TlsTrustConfig rejects protocol downgrade below TLSv1.2 fail-closed
        with pytest.raises(EgressPolicyViolation, match="TLSv1_2"):
            TlsTrustConfig(minimum_version=ssl.TLSVersion.MINIMUM_SUPPORTED)

        # Real offline TLS server with SAN=DNS:example.com
        cert_path, key_path = _generate_self_signed_cert(tmp_path, "example.com")
        server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))

        class _TLSHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = b"tls-verified-ok"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        raw_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TLSHandler)
        raw_server.socket = server_ctx.wrap_socket(raw_server.socket, server_side=True)
        port = raw_server.server_address[1]
        thread = threading.Thread(target=raw_server.serve_forever, daemon=True)
        thread.start()
        try:
            # Construct with immutable trust config (cafile); ambient SSLKEYLOGFILE mutated after
            transport = PinnedHttpTransport(tls_config=TlsTrustConfig(cafile=str(cert_path)))
            assert not hasattr(transport, "ssl_context")
            post_keylog_path = tmp_path / "post_construct_ssl_keys.log"
            monkeypatch.setenv("SSLKEYLOGFILE", str(post_keylog_path))

            # Matching SNI hostname succeeds when dialing pinned IP 127.0.0.1
            ok_req = TransportRequest(
                method="GET",
                scheme="https",
                url=f"https://example.com:{port}/ok",
                hostname="example.com",
                resolved_ip="127.0.0.1",
                port=port,
                request_target="/ok",
                host_header=f"example.com:{port}",
                headers={"User-Agent": "test"},
                connect_timeout_seconds=2.0,
                read_timeout_seconds=2.0,
                deadline_monotonic=time.monotonic() + 5.0,
                max_response_bytes=1024,
                chunk_size_bytes=256,
            )
            resp = transport(ok_req)
            assert resp.status_code == 200
            assert resp.body == b"tls-verified-ok"

            # Mismatched SNI hostname fails TLS hostname verification (never EgressConnectError)
            bad_host_req = TransportRequest(
                method="GET",
                scheme="https",
                url=f"https://wrong.example.com:{port}/ok",
                hostname="wrong.example.com",
                resolved_ip="127.0.0.1",
                port=port,
                request_target="/ok",
                host_header=f"wrong.example.com:{port}",
                headers={"User-Agent": "test"},
                connect_timeout_seconds=2.0,
                read_timeout_seconds=2.0,
                deadline_monotonic=time.monotonic() + 5.0,
                max_response_bytes=1024,
                chunk_size_bytes=256,
            )
            with pytest.raises(EgressTransportError) as exc_info:
                transport(bad_host_req)
            assert not isinstance(exc_info.value, EgressConnectError)

            # Confirm zero keylog writes despite pre- and post-construction SSLKEYLOGFILE
            assert not keylog_path.exists()
            assert not post_keylog_path.exists()

            # Even if internal private context state is mutated after construction,
            # use-time invariant enforcement rejects every tampering mode BEFORE wrap_socket
            tampered_transport = PinnedHttpTransport(cafile=str(cert_path))
            tampered_transport._ssl_context.check_hostname = False
            tampered_transport._ssl_context.verify_mode = ssl.CERT_NONE
            with pytest.raises(EgressPolicyViolation, match="CERT_REQUIRED"):
                tampered_transport(ok_req)

            tampered_host = PinnedHttpTransport(cafile=str(cert_path))
            tampered_host._ssl_context.check_hostname = False
            with pytest.raises(EgressPolicyViolation, match="check_hostname"):
                tampered_host(ok_req)

            tampered_ver = PinnedHttpTransport(cafile=str(cert_path))
            tampered_ver._ssl_context.minimum_version = ssl.TLSVersion.MINIMUM_SUPPORTED
            with pytest.raises(EgressPolicyViolation, match="minimum_version"):
                tampered_ver(ok_req)

            tampered_flags = PinnedHttpTransport(cafile=str(cert_path))
            tampered_flags._ssl_context.verify_flags &= ~ssl.VERIFY_X509_STRICT
            with pytest.raises(EgressPolicyViolation, match="VERIFY_X509_STRICT"):
                tampered_flags(ok_req)

            tampered_keylog = PinnedHttpTransport(cafile=str(cert_path))
            tampered_keylog_file = tmp_path / "tampered_ctx_keys.log"
            tampered_keylog._ssl_context.keylog_filename = str(tampered_keylog_file)
            with pytest.raises(EgressPolicyViolation, match="keylog_filename"):
                tampered_keylog(ok_req)
            # Property setter writes only a comment banner; zero TLS secrets may be logged
            assert not post_keylog_path.exists()
            if tampered_keylog_file.exists():
                secret_lines = [
                    line
                    for line in tampered_keylog_file.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")
                ]
                assert secret_lines == []
        finally:
            raw_server.shutdown()
            raw_server.server_close()

    def test_pinned_http_transport_streams_and_aborts_oversized_body(self) -> None:
        """Exercise real stdlib HTTPConnection chunked read limit on an ephemeral local server."""
        body_payload = b"A" * 2048

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:
                if self.path == "/small":
                    data = b"hello-stream"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                chunk_hex = f"{len(body_payload):x}\r\n".encode("ascii")
                try:
                    self.wfile.write(chunk_hex + body_payload + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass

            def log_message(self, format: str, *args: object) -> None:
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            transport = PinnedHttpTransport()
            ok_req = TransportRequest(
                method="GET",
                scheme="http",
                url=f"http://example.com:{port}/small",
                hostname="example.com",
                resolved_ip="127.0.0.1",
                port=port,
                request_target="/small",
                host_header=f"example.com:{port}",
                headers={"User-Agent": "test"},
                connect_timeout_seconds=2.0,
                read_timeout_seconds=2.0,
                deadline_monotonic=time.monotonic() + 10.0,
                max_response_bytes=128,
                chunk_size_bytes=64,
            )
            ok_resp = transport(ok_req)
            assert ok_resp.status_code == 200
            assert ok_resp.body == b"hello-stream"

            big_req = TransportRequest(
                method="GET",
                scheme="http",
                url=f"http://example.com:{port}/big",
                hostname="example.com",
                resolved_ip="127.0.0.1",
                port=port,
                request_target="/big",
                host_header=f"example.com:{port}",
                headers={"User-Agent": "test"},
                connect_timeout_seconds=2.0,
                read_timeout_seconds=2.0,
                deadline_monotonic=time.monotonic() + 10.0,
                max_response_bytes=128,
                chunk_size_bytes=64,
            )
            with pytest.raises(EgressResponseTooLarge):
                transport(big_req)

            # Run-bound path (what SafeEgressClient always uses): the real stdlib response
            # stream is debited to the shared run tracker chunk-by-chunk as it is read.
            stream_tracker = EgressBudgetTracker("run-pinned-stream-budget", max_bytes_per_run=200)

            def _budgeted(request_target: str) -> TransportRequest:
                return TransportRequest(
                    method="GET",
                    scheme="http",
                    url=f"http://example.com:{port}{request_target}",
                    hostname="example.com",
                    resolved_ip="127.0.0.1",
                    port=port,
                    request_target=request_target,
                    host_header=f"example.com:{port}",
                    headers={"User-Agent": "test"},
                    connect_timeout_seconds=2.0,
                    read_timeout_seconds=2.0,
                    deadline_monotonic=time.monotonic() + 10.0,
                    max_response_bytes=128,
                    chunk_size_bytes=64,
                    byte_budget=StreamByteBudget(
                        tracker=stream_tracker,
                        max_bytes_per_run=200,
                        max_response_bytes=128,
                        deadline_monotonic=time.monotonic() + 10.0,
                    ),
                )

            budgeted_ok = transport(_budgeted("/small"))
            assert budgeted_ok.body == b"hello-stream"
            assert stream_tracker.total_bytes == len(b"hello-stream")

            # Oversized chunked body: aborted at the 128-byte response cap plus one probe byte,
            # and those 129 received bytes stay debited after the abort.
            with pytest.raises(EgressResponseTooLarge):
                transport(_budgeted("/big"))
            assert stream_tracker.total_bytes == len(b"hello-stream") + 129
            assert stream_tracker.reserved_bytes == 0

            # Only 59 bytes of run budget remain: the next oversized body is cut off at the run
            # cap and the tracker lands exactly on, never past, max_bytes_per_run.
            with pytest.raises(EgressBudgetExceeded, match="run byte budget"):
                transport(_budgeted("/big"))
            assert stream_tracker.total_bytes == 200
            assert stream_tracker.reserved_bytes == 0

            expired_req = TransportRequest(
                method="GET",
                scheme="http",
                url=f"http://example.com:{port}/small",
                hostname="example.com",
                resolved_ip="127.0.0.1",
                port=port,
                request_target="/small",
                host_header=f"example.com:{port}",
                headers={"User-Agent": "test"},
                connect_timeout_seconds=2.0,
                read_timeout_seconds=2.0,
                deadline_monotonic=0.0,
                max_response_bytes=128,
                chunk_size_bytes=64,
            )
            with pytest.raises(EgressTransportError, match="deadline exceeded"):
                transport(expired_req)

            # Pre-send connect failure to closed ephemeral port raises EgressConnectError
            closed_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            closed_sock.bind(("127.0.0.1", 0))
            closed_port = closed_sock.getsockname()[1]
            closed_sock.close()
            refused_req = TransportRequest(
                method="GET",
                scheme="http",
                url=f"http://example.com:{closed_port}/small",
                hostname="example.com",
                resolved_ip="127.0.0.1",
                port=closed_port,
                request_target="/small",
                host_header=f"example.com:{closed_port}",
                headers={"User-Agent": "test"},
                connect_timeout_seconds=1.0,
                read_timeout_seconds=1.0,
                deadline_monotonic=time.monotonic() + 5.0,
                max_response_bytes=128,
                chunk_size_bytes=64,
            )
            with pytest.raises(EgressConnectError):
                transport(refused_req)
        finally:
            server.shutdown()
            server.server_close()

    def test_http_body_framing_and_completion_verification_offline(self) -> None:
        """Verify strict HTTP/1.1 framing rejection, chunked completion, EOF, bodyless, exact-fit."""
        raw_responses: dict[str, bytes] = {
            "/te-and-cl": (
                b"HTTP/1.1 200 OK\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Content-Length: 5\r\n"
                b"Connection: close\r\n\r\n"
                b"5\r\nhello\r\n5\r\nworld\r\n0\r\n\r\n"
            ),
            "/conflicting-cl": (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Length: 5\r\n"
                b"Content-Length: 10\r\n"
                b"Connection: close\r\n\r\n"
                b"hello12345"
            ),
            "/invalid-cl-alpha": (
                b"HTTP/1.1 200 OK\r\nContent-Length: not-a-number\r\nConnection: close\r\n\r\nhello"
            ),
            "/invalid-cl-negative": (
                b"HTTP/1.1 200 OK\r\nContent-Length: -5\r\nConnection: close\r\n\r\nhello"
            ),
            "/invalid-cl-plus": (
                b"HTTP/1.1 200 OK\r\nContent-Length: +5\r\nConnection: close\r\n\r\nhello"
            ),
            "/invalid-cl-comma": (
                b"HTTP/1.1 200 OK\r\nContent-Length: 5, 5\r\nConnection: close\r\n\r\nhello"
            ),
            "/unsupported-te": (
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\nConnection: close\r\n\r\nhello"
            ),
            "/duplicate-te": (
                b"HTTP/1.1 200 OK\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Connection: close\r\n\r\n"
                b"5\r\nhello\r\n0\r\n\r\n"
            ),
            "/chunked-complete": (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Connection: close\r\n\r\n"
                b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"
            ),
            "/chunked-missing-terminator": (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Connection: close\r\n\r\n"
                b"5\r\nhello\r\n"
            ),
            "/chunked-truncated-mid-chunk": (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Connection: close\r\n\r\n"
                b"10\r\nhello"
            ),
            "/cl-premature-eof": (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain\r\n"
                b"Content-Length: 100\r\n"
                b"Connection: close\r\n\r\n" + (b"X" * 40)
            ),
            "/status-204": (b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n"),
            "/status-304": (
                b"HTTP/1.1 304 Not Modified\r\nContent-Length: 999999\r\nConnection: close\r\n\r\n"
            ),
            "/head-large-cl": (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain\r\n"
                b"Content-Length: 999999\r\n"
                b"Connection: close\r\n\r\n"
            ),
            "/cl-exact-100": (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain\r\n"
                b"Content-Length: 100\r\n"
                b"Connection: close\r\n\r\n" + (b"E" * 100)
            ),
            "/cl-zero": (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain\r\n"
                b"Content-Length: 0\r\n"
                b"Connection: close\r\n\r\n"
            ),
        }

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(16)
        listener.settimeout(0.2)
        port = listener.getsockname()[1]
        stop_event = threading.Event()

        def _serve_raw() -> None:
            while not stop_event.is_set():
                try:
                    conn, _addr = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with conn:
                    conn.settimeout(2.0)
                    req_buf = bytearray()
                    while b"\r\n\r\n" not in req_buf:
                        data = conn.recv(4096)
                        if not data:
                            break
                        req_buf.extend(data)
                    first_line = bytes(req_buf).split(b"\r\n", 1)[0].decode("ascii", "replace")
                    parts = first_line.split(" ")
                    target = parts[1] if len(parts) >= 2 else "/"
                    payload = raw_responses.get(target, b"HTTP/1.1 404 Not Found\r\n\r\n")
                    conn.sendall(payload)

        server_thread = threading.Thread(target=_serve_raw, daemon=True)
        server_thread.start()
        try:
            local_transport = _LocalPinnedHttpTransport(port)

            # (a) Ambiguous and invalid framing headers MUST be rejected before reading any body.
            bad_framing_log = ProxyReceiptLog("run-framing-ambiguous")
            bad_framing_client = SafeEgressClient(
                policy=EgressPolicy(
                    max_requests_per_run=20,
                    max_requests_per_domain=20,
                    max_bytes_per_run=500,
                    max_response_bytes=200,
                    chunk_size_bytes=64,
                ),
                receipt_log=bad_framing_log,
                resolver=_public_resolver,
                transport=local_transport,
                clock_ms=lambda: 1_700_000_003_000,
            )
            for bad_path in (
                "/te-and-cl",
                "/conflicting-cl",
                "/invalid-cl-alpha",
                "/invalid-cl-negative",
                "/invalid-cl-plus",
                "/invalid-cl-comma",
                "/unsupported-te",
                "/duplicate-te",
            ):
                with pytest.raises(EgressTransportError):
                    bad_framing_client.fetch(
                        f"http://example.com{bad_path}",
                        agent_id="agent-1",
                    )
            assert bad_framing_client.total_bytes == 0
            assert bad_framing_client.budget_tracker.reserved_bytes == 0
            assert len(bad_framing_log) == 0
            bad_framing_client.close()

            # (b) Chunked responses: complete chunked read succeeds; truncated chunked reads fail
            #     closed with EgressIncompleteBodyError, publish no receipt, and retain bytes.
            chunked_log = ProxyReceiptLog("run-framing-chunked")
            chunked_client = SafeEgressClient(
                policy=EgressPolicy(
                    max_requests_per_run=10,
                    max_requests_per_domain=10,
                    max_bytes_per_run=500,
                    max_response_bytes=200,
                    chunk_size_bytes=64,
                ),
                receipt_log=chunked_log,
                resolver=_public_resolver,
                transport=local_transport,
                clock_ms=lambda: 1_700_000_003_100,
            )
            complete_res = chunked_client.fetch(
                "http://example.com/chunked-complete",
                agent_id="agent-1",
            )
            assert complete_res.body == b"hello world"
            assert chunked_client.total_bytes == 11
            assert len(chunked_log) == 1

            before_trunc_bytes = chunked_client.total_bytes
            with pytest.raises(EgressIncompleteBodyError):
                chunked_client.fetch(
                    "http://example.com/chunked-missing-terminator",
                    agent_id="agent-1",
                )
            assert len(chunked_log) == 1
            assert chunked_client.total_bytes > before_trunc_bytes
            assert chunked_client.budget_tracker.reserved_bytes == 0

            before_mid_bytes = chunked_client.total_bytes
            with pytest.raises(EgressIncompleteBodyError):
                chunked_client.fetch(
                    "http://example.com/chunked-truncated-mid-chunk",
                    agent_id="agent-1",
                )
            assert len(chunked_log) == 1
            assert chunked_client.total_bytes > before_mid_bytes
            assert chunked_client.budget_tracker.reserved_bytes == 0
            chunked_client.close()

            # (c) Premature EOF below declared Content-Length: raises EgressIncompleteBodyError,
            #     publishes no receipt, and keeps all 40 already-read bytes charged.
            eof_log = ProxyReceiptLog("run-framing-premature-eof")
            eof_client = SafeEgressClient(
                policy=EgressPolicy(
                    max_requests_per_run=10,
                    max_requests_per_domain=10,
                    max_bytes_per_run=200,
                    max_response_bytes=150,
                    chunk_size_bytes=64,
                ),
                receipt_log=eof_log,
                resolver=_public_resolver,
                transport=local_transport,
                clock_ms=lambda: 1_700_000_003_200,
            )
            with pytest.raises(EgressIncompleteBodyError, match="premature EOF"):
                eof_client.fetch("http://example.com/cl-premature-eof", agent_id="agent-1")
            assert len(eof_log) == 0
            assert eof_client.total_bytes == 40
            assert eof_client.budget_tracker.reserved_bytes == 0
            eof_client.close()

            # Standalone PinnedHttpTransport (byte_budget=None) must also reject premature EOF.
            standalone_transport = PinnedHttpTransport()
            standalone_eof_req = TransportRequest(
                method="GET",
                scheme="http",
                url=f"http://example.com:{port}/cl-premature-eof",
                hostname="example.com",
                resolved_ip="127.0.0.1",
                port=port,
                request_target="/cl-premature-eof",
                host_header=f"example.com:{port}",
                headers={"User-Agent": "test"},
                connect_timeout_seconds=2.0,
                read_timeout_seconds=2.0,
                deadline_monotonic=time.monotonic() + 5.0,
                max_response_bytes=150,
                chunk_size_bytes=32,
            )
            with pytest.raises(EgressIncompleteBodyError, match="premature EOF"):
                standalone_transport(standalone_eof_req)

            # (d) Bodyless responses (204, 304, HEAD, 1xx): succeed with empty body & 0 bytes
            #     charged, even when 304/HEAD carries a Content-Length > max_response_bytes.
            bodyless_log = ProxyReceiptLog("run-framing-bodyless")
            bodyless_client = SafeEgressClient(
                policy=EgressPolicy(
                    max_requests_per_run=10,
                    max_requests_per_domain=10,
                    max_bytes_per_run=64,
                    max_response_bytes=64,
                    chunk_size_bytes=64,
                ),
                receipt_log=bodyless_log,
                resolver=_public_resolver,
                transport=local_transport,
                clock_ms=lambda: 1_700_000_003_300,
            )
            res_204 = bodyless_client.fetch("http://example.com/status-204", agent_id="agent-1")
            assert res_204.receipt.status_code == 204
            assert res_204.body == b""

            res_304 = bodyless_client.fetch("http://example.com/status-304", agent_id="agent-1")
            assert res_304.receipt.status_code == 304
            assert res_304.body == b""

            res_head = bodyless_client.fetch(
                "http://example.com/head-large-cl",
                agent_id="agent-1",
                method="HEAD",
            )
            assert res_head.receipt.status_code == 200
            assert res_head.body == b""

            res_zero = bodyless_client.fetch("http://example.com/cl-zero", agent_id="agent-1")
            assert res_zero.receipt.status_code == 200
            assert res_zero.body == b""

            assert bodyless_client.total_bytes == 0
            assert len(bodyless_log) == 4
            bodyless_client.close()

            # Non-final 1xx statuses exposed by a transport (including 101) MUST fail closed.
            info_log = ProxyReceiptLog("run-framing-1xx")
            for info_status in (100, 101, 102, 103):
                info_client = SafeEgressClient(
                    policy=EgressPolicy(
                        max_requests_per_run=10,
                        max_requests_per_domain=10,
                        max_bytes_per_run=64,
                        max_response_bytes=64,
                    ),
                    receipt_log=info_log,
                    resolver=_public_resolver,
                    transport=_CallbackStreamTransport(
                        lambda _req, code=info_status: (code, (), None)
                    ),
                    clock_ms=lambda: 1_700_000_003_350,
                )
                with pytest.raises(EgressTransportError, match="non-final HTTP"):
                    info_client.fetch("http://example.com/upgrade", agent_id="agent-1")
                assert info_client.total_bytes == 0
                assert info_client.budget_tracker.reserved_bytes == 0
                info_client.close()
            assert len(info_log) == 0

            # (e) Exact-fit Content-Length (100 bytes on a 100-byte run and response cap):
            #     succeeds without requesting a 101st byte and records a valid receipt.
            exact_log = ProxyReceiptLog("run-framing-exact-fit")
            exact_client = SafeEgressClient(
                policy=EgressPolicy(
                    max_requests_per_run=5,
                    max_requests_per_domain=5,
                    max_bytes_per_run=100,
                    max_response_bytes=100,
                    chunk_size_bytes=64,
                ),
                receipt_log=exact_log,
                resolver=_public_resolver,
                transport=local_transport,
                clock_ms=lambda: 1_700_000_003_400,
            )
            exact_res = exact_client.fetch("http://example.com/cl-exact-100", agent_id="agent-1")
            assert exact_res.body == b"E" * 100
            assert exact_client.total_bytes == 100
            assert exact_client.budget_tracker.reserved_bytes == 0
            assert len(exact_log) == 1
            exact_client.close()
        finally:
            stop_event.set()
            listener.close()
            server_thread.join(timeout=3.0)

    def test_strict_chunked_decoding_rejects_malformed_lengths_and_unterminated_trailers_offline(
        self,
    ) -> None:
        """Prove strict RFC 9112 bounded chunked decoding fails closed without overshooting caps."""
        chunk_head = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/plain\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Connection: close\r\n\r\n"
        )
        raw_responses: dict[str, bytes] = {
            "/valid-ext-and-trailer": (
                chunk_head
                + b'5;ext=1;quoted="a;b\\"c"\r\nhello\r\n'
                + b"0;last=yes\r\n"
                + b"X-Checksum: abc123\r\n"
                + b"\r\n"
            ),
            "/negative-length-flood": chunk_head + b"-1\r\n" + (b"Z" * 16384),
            "/plus-length": chunk_head + b"+5\r\nhello\r\n0\r\n\r\n",
            "/hex-prefix": chunk_head + b"0x5\r\nhello\r\n0\r\n\r\n",
            "/underscore-hex": chunk_head + b"1_0\r\n" + (b"a" * 16) + b"\r\n0\r\n\r\n",
            "/leading-space": chunk_head + b" 5\r\nhello\r\n0\r\n\r\n",
            "/trailing-space": chunk_head + b"5 \r\nhello\r\n0\r\n\r\n",
            "/non-hex": chunk_head + b"not-hex\r\nhello\r\n0\r\n\r\n",
            "/bad-ext": chunk_head + b"5;bad ext\r\nhello\r\n0\r\n\r\n",
            "/overflow-hex": chunk_head + b"10000000000000000\r\nhello\r\n0\r\n\r\n",
            "/oversized-size-line": chunk_head + (b"0" * 9000) + b"\r\n\r\n",
            "/missing-chunk-crlf-eof": chunk_head + b"5\r\nhello",
            "/bad-chunk-crlf": chunk_head + b"5\r\nhelloXX0\r\n\r\n",
            "/bare-lf-chunk-crlf": chunk_head + b"5\r\nhello\n0\r\n\r\n",
            "/eof-after-last-chunk": chunk_head + b"5\r\nhello\r\n0\r\n",
            "/eof-empty-after-last-chunk": chunk_head + b"0\r\n",
            "/eof-after-trailer": chunk_head + b"5\r\nhello\r\n0\r\nX-Trailer: ok\r\n",
            "/bare-lf-trailer-end": chunk_head + b"5\r\nhello\r\n0\r\n\n",
            "/malformed-trailer": chunk_head + b"5\r\nhello\r\n0\r\nBadTrailerNoColon\r\n\r\n",
        }

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(32)
        listener.settimeout(0.2)
        port = listener.getsockname()[1]
        stop_event = threading.Event()

        def _serve_raw() -> None:
            while not stop_event.is_set():
                try:
                    conn, _addr = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with conn:
                    conn.settimeout(2.0)
                    req_buf = bytearray()
                    while b"\r\n\r\n" not in req_buf:
                        data = conn.recv(4096)
                        if not data:
                            break
                        req_buf.extend(data)
                    first_line = bytes(req_buf).split(b"\r\n", 1)[0].decode("ascii", "replace")
                    parts = first_line.split(" ")
                    target = parts[1] if len(parts) >= 2 else "/"
                    payload = raw_responses.get(target, b"HTTP/1.1 404 Not Found\r\n\r\n")
                    with contextlib.suppress(OSError):
                        conn.sendall(payload)

        server_thread = threading.Thread(target=_serve_raw, daemon=True)
        server_thread.start()
        try:
            local_transport = _LocalPinnedHttpTransport(port)

            # Valid chunk extensions and properly terminated trailers succeed.
            ok_log = ProxyReceiptLog("run-strict-chunked-ok")
            ok_client = SafeEgressClient(
                policy=EgressPolicy(
                    max_requests_per_run=5,
                    max_requests_per_domain=5,
                    max_bytes_per_run=256,
                    max_response_bytes=128,
                    chunk_size_bytes=64,
                ),
                receipt_log=ok_log,
                resolver=_public_resolver,
                transport=local_transport,
                clock_ms=lambda: 1_700_000_003_500,
            )
            ok_res = ok_client.fetch(
                "http://example.com/valid-ext-and-trailer",
                agent_id="agent-1",
            )
            assert ok_res.body == b"hello"
            assert ok_client.total_bytes == 5
            assert ok_client.budget_tracker.reserved_bytes == 0
            assert len(ok_log) == 1
            ok_client.close()

            # Negative chunk-size flood MUST fail closed at the first 64-byte reservation,
            # never overshooting the reserved cap or reading the 16 KB payload.
            neg_log = ProxyReceiptLog("run-strict-chunked-neg")
            neg_client = SafeEgressClient(
                policy=EgressPolicy(
                    max_requests_per_run=5,
                    max_requests_per_domain=5,
                    max_bytes_per_run=128,
                    max_response_bytes=128,
                    chunk_size_bytes=64,
                ),
                receipt_log=neg_log,
                resolver=_public_resolver,
                transport=local_transport,
                clock_ms=lambda: 1_700_000_003_501,
            )
            with pytest.raises(EgressIncompleteBodyError):
                neg_client.fetch("http://example.com/negative-length-flood", agent_id="agent-1")
            assert len(neg_log) == 0
            assert neg_client.total_bytes == 64
            assert neg_client.budget_tracker.reserved_bytes == 0
            neg_client.close()

            # Every malformed chunk-size, missing chunk CRLF, and unterminated/bad trailer
            # fails closed with EgressIncompleteBodyError and records zero receipts.
            bad_paths = tuple(
                path for path in raw_responses if path not in ("/valid-ext-and-trailer",)
            )
            bad_log = ProxyReceiptLog("run-strict-chunked-bad")
            bad_client = SafeEgressClient(
                policy=EgressPolicy(
                    max_requests_per_run=len(bad_paths) + 2,
                    max_requests_per_domain=len(bad_paths) + 2,
                    max_bytes_per_run=4096,
                    max_response_bytes=128,
                    chunk_size_bytes=64,
                ),
                receipt_log=bad_log,
                resolver=_public_resolver,
                transport=local_transport,
                clock_ms=lambda: 1_700_000_003_502,
            )
            for path in bad_paths:
                before_bytes = bad_client.total_bytes
                with pytest.raises(EgressIncompleteBodyError):
                    bad_client.fetch(f"http://example.com{path}", agent_id="agent-1")
                assert bad_client.total_bytes > before_bytes
                assert bad_client.budget_tracker.reserved_bytes == 0
            assert len(bad_log) == 0
            bad_client.close()
        finally:
            stop_event.set()
            listener.close()
            server_thread.join(timeout=3.0)

    @staticmethod
    def _wire_reader(data: bytes) -> framing._BoundedSocketReader:
        sock = Mock(spec=framing._DeadlineSocket)
        sock.recv.side_effect = io.BytesIO(data).read
        return framing._BoundedSocketReader(sock)

    def test_wire_content_type_lines_keep_order_and_non_http_whitespace(self) -> None:
        wire = (
            b"HTTP/1.1 200 OK\r\nContent-Type:\t text/plain \r\n"
            b"content-TYPE: \xa0text/plain\t\r\nContent-Type:\r\n\r\n"
        )
        _, headers = framing._read_strict_response_head(
            self._wire_reader(wire), deadline=2, monotonic=lambda: 1
        )
        assert headers == (
            ("Content-Type", "text/plain"),
            ("content-TYPE", "\xa0text/plain"),
            ("Content-Type", ""),
        )

    def test_shared_head_budget_across_interim_responses(self) -> None:
        interim = b"HTTP/1.1 103 Hints\r\n" + (b"X: " + b"a" * 6000 + b"\r\n") * 4 + b"\r\n"
        final = b"HTTP/1.1 200 OK\r\n\r\n"

        def parse(count: int) -> int:
            return framing._read_strict_response_head(
                self._wire_reader(interim * count + final), deadline=2, monotonic=lambda: 1
            )[0]

        assert parse(2) == 200
        with pytest.raises(EgressTransportError):
            parse(3)

    def test_shared_trailer_budget(self) -> None:
        # Two fields and the blank terminator fit exactly in 16 KiB.
        field = b"X:" + b"a" * 8187 + b"\r\n"
        for extra in (b"", b"a"):
            data = b"0\r\n" + field + field[:-2] + extra + b"\r\n\r\n"
            stream = framing._StrictChunkedBodyStream(self._wire_reader(data))
            if extra:
                with pytest.raises(EgressIncompleteBodyError):
                    stream.read()
            else:
                assert stream.read() == b""

    def test_chunk_line_extension_and_trailers_share_framing_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data = b"1;x=y\r\na\r\n" * 3 + b"0\r\nX: y\r\n\r\n"
        for cap in (len(data) - 3, len(data) - 4):
            monkeypatch.setattr(framing, "_MAX_CHUNK_FRAMING_BYTES", cap)
            stream = framing._StrictChunkedBodyStream(self._wire_reader(data))
            assert [stream.read() for _ in range(3)] == [b"a"] * 3
            if cap == len(data) - 3:
                assert stream.read() == b""
            else:
                with pytest.raises(EgressIncompleteBodyError):
                    stream.read()

    def test_long_content_length_is_a_typed_framing_error(self) -> None:
        with pytest.raises(EgressTransportError, match="digit limit"):
            framing._parse_response_framing(
                method="GET", status_code=200, headers=(("Content-Length", "9" * 4301),)
            )

    def test_content_length_respects_lower_interpreter_limit(self) -> None:
        prior = sys.get_int_max_str_digits()
        try:
            sys.set_int_max_str_digits(640)
            with pytest.raises(EgressTransportError, match="digit limit"):
                framing._parse_response_framing(
                    method="HEAD", status_code=200, headers=(("Content-Length", "9" * 641),)
                )
        finally:
            sys.set_int_max_str_digits(prior)

    def test_http_10_rejects_transfer_encoding(self) -> None:
        reader = self._wire_reader(b"HTTP/1.0 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
        with pytest.raises(EgressTransportError, match=r"HTTP/1\.0"):
            framing._read_strict_response_head(reader, deadline=2, monotonic=lambda: 1)

    def test_strict_response_head_and_1xx_handling_offline(self) -> None:
        """Reject defective/oversized response heads and 101 upgrades; skip valid interim 1xx."""
        many_headers = b"".join(f"X-H-{idx}: val\r\n".encode("ascii") for idx in range(129))
        huge_section = b"".join(
            f"X-Big-{idx}: {'v' * 4000}\r\n".encode("ascii") for idx in range(20)
        )
        raw_responses: dict[str, bytes] = {
            "/defective-header-before-cl": (
                b"HTTP/1.1 200 OK\r\n"
                b"MalformedHeaderWithoutColon\r\n"
                b"Content-Length: 5\r\n"
                b"Connection: close\r\n\r\n"
                b"hello"
            ),
            "/space-before-colon": (
                b"HTTP/1.1 200 OK\r\nContent-Length : 5\r\nConnection: close\r\n\r\nhello"
            ),
            "/obs-fold": (
                b"HTTP/1.1 200 OK\r\n"
                b"X-Header: line1\r\n"
                b" folded-line2\r\n"
                b"Content-Length: 2\r\n\r\n"
                b"ok"
            ),
            "/bare-lf-status": b"HTTP/1.1 200 OK\nContent-Length: 2\r\n\r\nok",
            "/bare-lf-header": b"HTTP/1.1 200 OK\r\nContent-Length: 2\n\r\nok",
            "/bare-cr-value": b"HTTP/1.1 200 OK\r\nX-A: foo\rbar\r\nContent-Length: 2\r\n\r\nok",
            "/nul-in-value": b"HTTP/1.1 200 OK\r\nX-A: foo\x00bar\r\nContent-Length: 2\r\n\r\nok",
            "/eof-mid-headers": b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n",
            "/http2-status": b"HTTP/2.0 200 OK\r\nContent-Length: 2\r\n\r\nok",
            "/oversized-header-line": (
                b"HTTP/1.1 200 OK\r\nX-Long: " + (b"a" * 9000) + b"\r\n\r\n"
            ),
            "/too-many-headers": b"HTTP/1.1 200 OK\r\n" + many_headers + b"\r\n",
            "/oversized-head-section": b"HTTP/1.1 200 OK\r\n" + huge_section + b"\r\n",
            "/status-101": (
                b"HTTP/1.1 101 Switching Protocols\r\n"
                b"Upgrade: websocket\r\n"
                b"Connection: Upgrade\r\n\r\n"
            ),
            "/interim-100-only-eof": b"HTTP/1.1 100 Continue\r\n\r\n",
            "/interim-103-only-eof": b"HTTP/1.1 103 Early Hints\r\nLink: </a.css>\r\n\r\n",
            "/interim-100-with-cl": (
                b"HTTP/1.1 100 Continue\r\nContent-Length: 5\r\n\r\n"
                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"
            ),
            "/too-many-100": (
                (b"HTTP/1.1 100 Continue\r\n\r\n" * 5)
                + b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"
            ),
            "/interim-100-then-200": (
                b"HTTP/1.1 100 Continue\r\n\r\n"
                b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\n\r\nhello"
            ),
            "/interim-103-then-200": (
                b"HTTP/1.1 103 Early Hints\r\nLink: </style.css>; rel=preload\r\n\r\n"
                b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\nok"
            ),
        }

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(32)
        listener.settimeout(0.2)
        port = listener.getsockname()[1]
        stop_event = threading.Event()

        def _serve_raw() -> None:
            while not stop_event.is_set():
                try:
                    conn, _addr = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with conn:
                    conn.settimeout(2.0)
                    req_buf = bytearray()
                    while b"\r\n\r\n" not in req_buf:
                        data = conn.recv(4096)
                        if not data:
                            break
                        req_buf.extend(data)
                    first_line = bytes(req_buf).split(b"\r\n", 1)[0].decode("ascii", "replace")
                    parts = first_line.split(" ")
                    target = parts[1] if len(parts) >= 2 else "/"
                    payload = raw_responses.get(target, b"HTTP/1.1 404 Not Found\r\n\r\n")
                    with contextlib.suppress(OSError):
                        conn.sendall(payload)

        server_thread = threading.Thread(target=_serve_raw, daemon=True)
        server_thread.start()
        try:
            local_transport = _LocalPinnedHttpTransport(port)
            bad_paths = (
                "/defective-header-before-cl",
                "/space-before-colon",
                "/obs-fold",
                "/bare-lf-status",
                "/bare-lf-header",
                "/bare-cr-value",
                "/nul-in-value",
                "/eof-mid-headers",
                "/http2-status",
                "/oversized-header-line",
                "/too-many-headers",
                "/oversized-head-section",
                "/status-101",
                "/interim-100-only-eof",
                "/interim-103-only-eof",
                "/interim-100-with-cl",
                "/too-many-100",
            )
            bad_log = ProxyReceiptLog("run-strict-head-bad")
            bad_client = SafeEgressClient(
                policy=EgressPolicy(
                    max_requests_per_run=len(bad_paths) + 2,
                    max_requests_per_domain=len(bad_paths) + 2,
                    max_bytes_per_run=512,
                    max_response_bytes=128,
                    chunk_size_bytes=64,
                ),
                receipt_log=bad_log,
                resolver=_public_resolver,
                transport=local_transport,
                clock_ms=lambda: 1_700_000_003_600,
            )
            for path in bad_paths:
                with pytest.raises(EgressTransportError):
                    bad_client.fetch(f"http://example.com{path}", agent_id="agent-1")
            assert bad_client.total_bytes == 0
            assert bad_client.budget_tracker.reserved_bytes == 0
            assert len(bad_log) == 0
            bad_client.close()

            # Valid interim 100 and 103 followed by final 200 OK succeed and attest only to 200.
            ok_log = ProxyReceiptLog("run-strict-head-interim-ok")
            ok_client = SafeEgressClient(
                policy=EgressPolicy(
                    max_requests_per_run=5,
                    max_requests_per_domain=5,
                    max_bytes_per_run=256,
                    max_response_bytes=128,
                    chunk_size_bytes=64,
                ),
                receipt_log=ok_log,
                resolver=_public_resolver,
                transport=local_transport,
                clock_ms=lambda: 1_700_000_003_601,
            )
            r100 = ok_client.fetch("http://example.com/interim-100-then-200", agent_id="agent-1")
            assert r100.receipt.status_code == 200
            assert r100.body == b"hello"
            r103 = ok_client.fetch("http://example.com/interim-103-then-200", agent_id="agent-1")
            assert r103.receipt.status_code == 200
            assert r103.body == b"ok"
            assert ok_client.total_bytes == 7
            assert len(ok_log) == 2
            ok_client.close()
        finally:
            stop_event.set()
            listener.close()
            server_thread.join(timeout=3.0)

    def test_https_unclean_tls_close_fails_closed_while_clean_close_delimited_succeeds(
        self, tmp_path: Path
    ) -> None:
        """Verify suppress_ragged_eofs=False rejects truncated TLS close without close_notify."""
        cert_path, key_path = _generate_self_signed_cert(tmp_path, "example.com")
        server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        listener.settimeout(0.2)
        port = listener.getsockname()[1]
        stop_event = threading.Event()

        def _serve_tls() -> None:
            while not stop_event.is_set():
                try:
                    raw_conn, _addr = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                try:
                    raw_conn.settimeout(2.0)
                    tls_conn = server_ctx.wrap_socket(raw_conn, server_side=True)
                    req_buf = bytearray()
                    while b"\r\n\r\n" not in req_buf:
                        data = tls_conn.recv(4096)
                        if not data:
                            break
                        req_buf.extend(data)
                    first_line = bytes(req_buf).split(b"\r\n", 1)[0].decode("ascii", "replace")
                    parts = first_line.split(" ")
                    target = parts[1] if len(parts) >= 2 else "/"
                    head = (
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n"
                    )
                    if target == "/clean-close":
                        tls_conn.sendall(head + b"complete-close-delimited-tls-body")
                        with contextlib.suppress(OSError):
                            tls_conn.unwrap()
                        tls_conn.close()
                    else:
                        # Truncated HTTPS close: close socket without calling unwrap()/close_notify.
                        tls_conn.sendall(head + b"truncated-tls-body")
                        tls_conn.close()
                except OSError:
                    with contextlib.suppress(OSError):
                        raw_conn.close()

        server_thread = threading.Thread(target=_serve_tls, daemon=True)
        server_thread.start()
        try:
            pinned = PinnedHttpTransport(tls_config=TlsTrustConfig(cafile=str(cert_path)))

            class _LocalPinnedHttpsTransport:
                @contextlib.contextmanager
                def open_stream(
                    self, request: TransportRequest
                ) -> Generator[TransportStreamResponse, None, None]:
                    local_req = TransportRequest(
                        method=request.method,
                        scheme="https",
                        url=request.url,
                        hostname=request.hostname,
                        resolved_ip="127.0.0.1",
                        port=port,
                        request_target=request.request_target,
                        host_header=request.host_header,
                        headers=request.headers,
                        connect_timeout_seconds=request.connect_timeout_seconds,
                        read_timeout_seconds=request.read_timeout_seconds,
                        deadline_monotonic=request.deadline_monotonic,
                        max_response_bytes=request.max_response_bytes,
                        chunk_size_bytes=request.chunk_size_bytes,
                        byte_budget=request.byte_budget,
                    )
                    with pinned.open_stream(local_req) as stream_resp:
                        yield stream_resp

            log = ProxyReceiptLog("run-tls-ragged-eof")
            client = SafeEgressClient(
                policy=EgressPolicy(
                    max_requests_per_run=5,
                    max_requests_per_domain=5,
                    max_bytes_per_run=512,
                    max_response_bytes=256,
                    chunk_size_bytes=64,
                ),
                receipt_log=log,
                resolver=_public_resolver,
                transport=_LocalPinnedHttpsTransport(),
                clock_ms=lambda: 1_700_000_003_700,
            )

            clean_res = client.fetch("https://example.com/clean-close", agent_id="agent-1")
            assert clean_res.receipt.status_code == 200
            assert clean_res.body == b"complete-close-delimited-tls-body"
            assert client.budget_tracker.reserved_bytes == 0
            assert len(log) == 1

            before_bytes = client.total_bytes
            with pytest.raises(EgressIncompleteBodyError):
                client.fetch("https://example.com/unclean-close", agent_id="agent-1")
            assert len(log) == 1
            assert client.total_bytes > before_bytes
            assert client.budget_tracker.reserved_bytes == 0
            client.close()
        finally:
            stop_event.set()
            listener.close()
            server_thread.join(timeout=3.0)

    def test_broken_injected_transport_non_bytes_read_releases_reservation(self) -> None:
        """A custom transport returning non-bytes from read() must never strand a reservation."""

        class _BytesSubclass(bytes):
            pass

        bad_returns: tuple[object, ...] = (
            None,
            "not-bytes",
            bytearray(b"abc"),
            _BytesSubclass(b"sub"),
        )
        for idx, bad_value in enumerate(bad_returns):

            class _BrokenStream:
                def __init__(self, value: object) -> None:
                    self._value = value

                def read(self, _size: int = 64, /) -> bytes:
                    return cast("bytes", self._value)

            class _BrokenTransport:
                def __init__(self, value: object) -> None:
                    self._value = value

                @contextlib.contextmanager
                def open_stream(
                    self, _request: TransportRequest
                ) -> Generator[TransportStreamResponse, None, None]:
                    yield TransportStreamResponse(
                        status_code=200,
                        headers=(("Content-Type", "text/plain"),),
                        stream=_BrokenStream(self._value),
                    )

            log = ProxyReceiptLog(f"run-non-bytes-{idx}")
            client = SafeEgressClient(
                policy=EgressPolicy(
                    max_requests_per_run=5,
                    max_requests_per_domain=5,
                    max_bytes_per_run=128,
                    max_response_bytes=64,
                    chunk_size_bytes=64,
                ),
                receipt_log=log,
                resolver=_public_resolver,
                transport=_BrokenTransport(bad_value),
                clock_ms=lambda: 1_700_000_003_800,
            )
            with pytest.raises(TypeError, match="exact bytes"):
                client.fetch("https://example.com/broken", agent_id="agent-1")
            assert client.budget_tracker.reserved_bytes == 0
            assert client.total_bytes == 64
            assert len(log) == 0
            client.close()

    def test_receipt_log_hash_chain_detects_tampering_whitespace_orphans_and_head_anchor(
        self,
    ) -> None:
        log = ProxyReceiptLog("run-chain")
        r1 = log.record(
            agent_id="agent-1",
            url="https://example.com/a",
            final_url="https://example.com/a",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=1000,
            content_type="text/plain",
            body=b"fact   alpha",
        )
        r2 = log.record(
            agent_id="agent-2",
            url="https://example.com/b",
            final_url="https://example.com/b",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=2000,
            content_type="text/plain",
            body=b"fact beta",
        )
        anchored_head = log.head_chain_sha256
        assert r1.prev_chain_sha256 == GENESIS_CHAIN_SHA256
        assert r2.prev_chain_sha256 == r1.chain_sha256
        assert log.verify_integrity(expected_head_sha256=anchored_head) is True

        # Whitespace-only mutation preserves normalized_text_sha256 but breaks raw_text_sha256
        original_text = log._text_by_id[r1.receipt_id]
        log._text_by_id[r1.receipt_id] = "fact alpha"
        assert log.verify_integrity() is False
        with pytest.raises(ReceiptLogTamperedError, match="exact stored text digest mismatch"):
            log.verify_chain_or_raise()
        log._text_by_id[r1.receipt_id] = original_text
        assert log.verify_integrity() is True

        # Orphan index entry rejected
        orphan_id = "c" * 64
        log._by_id[orphan_id] = r1.model_copy(update={"receipt_id": orphan_id})
        with pytest.raises(ReceiptLogTamperedError, match="orphan"):
            log.verify_chain_or_raise()
        del log._by_id[orphan_id]
        assert log.verify_integrity() is True

        # External head anchor catches mismatched head (e.g. wholesale log rewrite)
        with pytest.raises(ReceiptLogTamperedError, match="external head anchor"):
            log.verify_chain_or_raise(expected_head_sha256="f" * 64)

        # Metadata-only receipt mutation caught
        tampered_r1 = r1.model_copy(update={"status_code": 404})
        log._receipts[0] = tampered_r1
        assert log.verify_integrity() is False
        with pytest.raises(ReceiptLogTamperedError):
            log.verify_chain_or_raise()


# Written out in full so that adding or dropping a supported label has to be a visible decision.
_LABEL_TEXT = """
utf-8 utf8 utf-16 utf-16le utf-16be ansi_x3.4-1968 ascii us-ascii
cp819 csisolatin1 ibm819 iso-8859-1 iso-ir-100 iso8859-1 iso_8859-1 iso_8859-1:1987 l1 latin1
csisolatin2 iso-8859-2 iso-ir-101 iso8859-2 iso_8859-2 iso_8859-2:1987 l2 latin2
csisolatin3 iso-8859-3 iso-ir-109 iso8859-3 iso_8859-3 iso_8859-3:1988 l3 latin3
csisolatin4 iso-8859-4 iso-ir-110 iso8859-4 iso_8859-4 iso_8859-4:1988 l4 latin4
csisolatincyrillic cyrillic iso-8859-5 iso-ir-144 iso8859-5 iso_8859-5 iso_8859-5:1988
arabic asmo-708 csisolatinarabic ecma-114 iso-8859-6 iso-ir-127 iso8859-6 iso_8859-6
iso_8859-6:1987 csisolatingreek ecma-118 elot_928 greek greek8 iso-8859-7 iso-ir-126 iso8859-7
iso_8859-7 iso_8859-7:1987 csisolatinhebrew hebrew iso-8859-8 iso-ir-138 iso8859-8 iso_8859-8
iso_8859-8:1988 csisolatin5 iso-8859-9 iso-ir-148 iso8859-9 iso_8859-9 iso_8859-9:1989 l5 latin5
csisolatin6 iso-8859-10 iso-ir-157 iso8859-10 l6 latin6 iso-8859-11 iso8859-11 tis-620
iso-8859-13 iso8859-13 iso-8859-14 iso8859-14 iso-8859-15 iso8859-15 iso_8859-15 l9 iso-8859-16
866 cp866 csibm866 ibm866 cp1250 windows-1250 cp1251 windows-1251 cp1252 windows-1252
cp1253 windows-1253 cp1254 windows-1254 cp1255 windows-1255 cp1256 windows-1256
cp1257 windows-1257 cp1258 windows-1258 cskoi8r koi8-r koi8_r koi8-u macintosh
chinese csiso58gb231280 gb2312 iso-ir-58 gbk gb18030 big5 csbig5 big5-hkscs euc-jp
csiso2022jp iso-2022-jp csshiftjis shift-jis shift_jis sjis ms932 ms_kanji
euc-kr korean ks_c_5601-1987 ksc5601
"""
PAGE_CHARSET_LABELS = _LABEL_TEXT.split()

# Tells apart every supported codec: BOM, all byte values, a GB18030 four-byte form, an ISO-2022-JP
# escape and double-byte rows.
CHARSET_PROBE = (
    b"\xff\xfe"
    + bytes(range(256))
    + b"\x81\x30\x81\x30 \x1b$B8&\x1b(B "
    + b"".join(bytes((lead, 0xA1, lead, 0x40)) for lead in range(0x81, 0xFF))
)

REFUSED_CHARSETS = {
    "unknown": ["unknown-test-codec", "utf-9", "x-user-defined", "replacement"],
    "text_rewriting": [
        *("punycode", "unicode_escape", "Unicode-Escape", "raw_unicode_escape"),
        *("utf-7", "UTF7", "unicode-1-1-utf-7", "idna", "undefined"),
    ],
    "non_text": ["rot13", "base64", "hex", "zlib", "bz2", "uu", "quopri"],
    # Python knows these, but they are not web charset labels.
    "python_only": ["utf_8", "utf-8-sig", "utf-32", "cp037", "cp437", "latin_1", "hz", "mbcs"],
    "empty": ["", " ", '""', "''", '" "'],
    "malformed": [
        *('"utf-8', 'utf-8"', "'utf-8", "\"utf-8'", '" utf-8"', "utf-8 x", "utf-8, text/html"),
        *("utf-8\n", "=utf-8", "utf\x008", "\uff55tf-8", "\u212aoi8-r", "../utf-8"),
        *("utf-8; charset=utf-8", "utf-8; charset=punycode", "utf-8; charset", "a=charset=utf-8"),
    ],
}


# Content-Type value and the codec it selects, or None if it is refused.
CONTENT_TYPE_FORMS: list[tuple[str, str | None]] = [
    # No parameter is named charset, so the default applies.
    *(
        (f"text/html; {name}={value}", "utf-8")
        for name, value in (
            ("title", "charset"),
            ("title", "nocharset"),
            ("title", '"charset"'),
            ("title", ' "charset"'),
            ("title", '\t"charset"'),
            ("title", '"a; charset=latin1"'),
            ("title", '"a charset=latin1"'),
            ("title", "my charset page"),
            ("a b", '"charset=latin1"'),
            ("charset-hint", "x"),
            ("charset_x", "latin1"),
            ("x-charset", "latin1"),
            ("X-Charset", "punycode"),
            ("mycharset", "punycode"),
            ("x.charset", "latin1"),
            ("x*charset", "latin1"),
        )
    ),
    ("text/charset", "utf-8"),
    ("xcharset=latin1", "utf-8"),
    ("text/html; title=charset; a char\u017fet=x", "utf-8"),
    ("text/charset; x=y", "utf-8"),
    ("charset", "utf-8"),
    # The charset parameter decides, whatever its neighbours contain.
    ("text/html; title=charset; charset=latin1", "latin1"),
    ("text/html; charset=latin1; title=charset", "latin1"),
    ('text/html; title="charset"; charset=latin1', "latin1"),
    ('text/html; title="a; charset=gbk"; charset=latin1', "latin1"),
    ("text/html; x-charset=gbk; charset=latin1; charset-hint=gbk", "latin1"),
    ("text/charset;charset=latin1;", "latin1"),
    ('text/html; charset= "latin1"', "latin1"),
    ("text/html; flag; charset=latin1", "latin1"),
    ("; charset=latin1", "latin1"),
    ("text/html; a=b=c; charset=latin1", "latin1"),
    ('text/html; a="b"=c; charset=latin1', "latin1"),
    ("text/html; =a; charset=latin1", "latin1"),
    # Malformed or repeated charset.
    ("text/html; title=charset; charset=", None),
    ("text/html; title=charset; charset=punycode", None),
    ("text/html; charset=latin1; charset=latin1", None),
    ("text/html; charset=latin1; title=charset; charset=utf-8", None),
    ("text/html; charset=utf-8, text/html", None),
    ("text/html; charset*=utf-8", None),
    ("text/html; charset*0=utf-8", None),
    ("text/html; charset*", None),
    ("text/html; charset\u00a0=latin1", None),
    ("text/html; charset", None),
    ("text/html; charset utf-8", None),
    # Unclear: wrong or missing separator before "charset=".
    ("charset=latin1", None),
    ("text/html charset=latin1", None),
    ("text/html CHARSET=latin1", None),
    ("text/html;\u00a0charset=latin1", None),
    ("text/html, charset = latin1", None),
    ("text/html; title=a charset=latin1", None),
    ("text/html; title=charset=latin1", None),
    ("text/html; title=a charset*=latin1", None),
    ("text/html; title=a charset*0*=latin1", None),
    ('text/html; title="a"charset=latin1', None),
    # Unclear: a quote that is open, stray or read differently by other parsers.
    ('text/html; title="charset', None),
    ('text/html; charset=latin1; title="a', None),
    ('text/html; title="a\\"; charset=latin1', None),
    ('text/html; x=a"b; charset=latin1; y=c"d', None),
    ('text/html; title= "a; charset=latin1; b"', None),
    ('text/html; title= "a\\"; charset=latin1; b="', None),
    ('text/html; title= "a\\"; charset=latin1; b=" x"', None),
    # Unclear: a quote that does not directly follow the first "=" of a named parameter.
    ('text/html; title=abc="a; charset=latin1; b="', None),
    ('text/html; a=b="; charset=latin1; x="', None),
    ('text/html; a=="; charset=latin1; x="', None),
    ('text/html; a=="; charset=latin1"', None),
    ('text/html; a=b="; charset=latin1"', None),
    ('text/html; ="; charset=latin1"', None),
    ('text/html; \t="; charset=latin1"', None),
    ('text/html; a= ="; charset=latin1"', None),
    ('text/html; a="b"="; charset=latin1"', None),
    ('text/html; a="b""; charset=latin1"', None),
    ('text/html="; charset=latin1"', None),
    ('text/html; "charset"=latin1', None),
    ('text/html; a=="charset"', None),
]


class TestPageCharsets:
    """Only listed web charsets are decoded; every other explicit charset is refused."""

    @staticmethod
    def _record(log: ProxyReceiptLog, content_type: str, body: bytes) -> str:
        receipt = log.record(
            agent_id="agent-1",
            url="https://example.com/a",
            final_url="https://example.com/a",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=1000,
            content_type=content_type,
            body=body,
        )
        assert receipt.content_type == content_type
        text = log.get_text(receipt.receipt_id)
        assert text is not None
        assert receipt.raw_text_sha256 == hashlib.sha256(text.encode()).hexdigest()
        return text

    def test_label_list_is_exact(self) -> None:
        assert sorted(framing._PAGE_CODECS) == sorted(PAGE_CHARSET_LABELS)

    def test_error_is_public_and_caught_by_live_and_offline_handlers(self) -> None:
        assert "EgressCharsetError" in framing.__all__
        assert issubclass(EgressCharsetError, framing.EgressError)
        assert issubclass(EgressCharsetError, ValueError)

    @pytest.mark.parametrize("label", PAGE_CHARSET_LABELS)
    def test_supported_label_case_and_quotes(self, label: str) -> None:
        log = ProxyReceiptLog("run-charset")
        # Same text as before this list existed, when Python resolved the label itself.
        expected = CHARSET_PROBE.decode(codecs.lookup(label).name, errors="replace")
        for content_type in (
            f"text/html; charset={label}",
            f"text/html;CHARSET={label.upper()}",
            f'text/html; Charset="{label.title()}"',
            f"text/html; charset='{label}'; x=y",
            f'text/html; p="a;\\"b"; \t charset \t = \t {label} \t ; q="z"',
        ):
            assert self._record(log, content_type, CHARSET_PROBE) == expected
        assert log.verify_integrity() is True

    @pytest.mark.parametrize(
        "content_type",
        [
            *("", "text/html", "text/html;", "application/pdf", "text/html; x=utf-16"),
            *('text/html; a=="x"', 'text/html; ="x"', 'text/html; a=b"; c="'),
            *('text/html; x="', 'text/html; p="charset"', 'text/html; p="a; charset=punycode"'),
            'text/html; p="\\"; charset=punycode"',
        ],
    )
    def test_missing_charset_is_utf8(self, content_type: str) -> None:
        text = self._record(ProxyReceiptLog("run-charset"), content_type, b"caf\xc3\xa9 \xff")
        assert text == "caf\u00e9 \ufffd"

    @pytest.mark.parametrize(
        "content_type",
        [
            *(
                pytest.param(f"text/html; charset={value}", id=f"{group}-{index}")
                for group, values in REFUSED_CHARSETS.items()
                for index, value in enumerate(values)
            ),
            *("text/html; charset", "text/html; charset: utf-8", "text/html; charset*=utf-8''x"),
            *("charset=utf-8", "text/html charset=utf-8", "text/html, charset=utf-8"),
            *('text/html; p="a; charset=utf-8', 'text/html; p="a\\"b"; charset=punycode; q="c"'),
            'text/html; x=a"b; charset=punycode; y=c"d',
        ],
    )
    @pytest.mark.parametrize("body", [b"", b"page-canary"])
    def test_refused_charset_records_nothing(self, content_type: str, body: bytes) -> None:
        log = ProxyReceiptLog("run-charset")
        self._record(log, "text/plain", b"first")
        head = log.head_chain_sha256
        with pytest.raises(EgressCharsetError) as caught:
            self._record(log, content_type, body)
        assert str(caught.value) == "response charset is malformed or not supported"
        assert isinstance(caught.value, ValueError)
        assert caught.value.__cause__ is None and caught.value.__context__ is None
        assert len(log) == 1 and log.head_chain_sha256 == head
        assert log.verify_integrity(expected_head_sha256=head) is True

    @pytest.mark.parametrize(("content_type", "codec"), CONTENT_TYPE_FORMS)
    def test_only_a_parameter_named_charset_declares_one(
        self, content_type: str, codec: str | None
    ) -> None:
        body = b"caf\xc3\xa9"
        log = ProxyReceiptLog("run-charset-forms")
        with SafeEgressClient(
            receipt_log=log,
            resolver=_public_resolver,
            transport=_static_stream_transport(200, (("Content-Type", content_type),), body),
        ) as client:
            if codec is None:
                with pytest.raises(EgressCharsetError):
                    client.fetch("https://example.com/a", agent_id="agent-1")
                with pytest.raises(EgressCharsetError):
                    self._record(ProxyReceiptLog("run-replay"), content_type, body)
                assert len(log) == 0 and client.total_bytes == len(body)
                return
            result = client.fetch("https://example.com/a", agent_id="agent-1")
        assert result.text == body.decode(codec)
        assert result.receipt.content_type == content_type
        # An offline replay of the stored bytes gives the text the receipt commits to.
        assert self._record(ProxyReceiptLog("run-replay"), content_type, body) == result.text

    @pytest.mark.parametrize("status_code", [200, 404])
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize(
        "lines",
        [
            ("text/plain; charset=latin1", "text/plain; charset=unknown-test-codec"),
            ("text/plain; charset=utf-8", "text/plain; charset="),
            ("text/plain; charset=utf-8", "text/plain; charset=latin1"),
            ("text/plain; charset=utf-8", "text/plain; charset=UTF-8"),
            ("text/plain; charset=utf-8", "text/plain; charset=utf8"),
            ("text/plain; charset=utf-8", "text/plain;charset=utf-8"),
            ("text/plain; charset=utf-8", "text/plain"),
            ("text/plain", "text/html"),
            ("text/plain", ""),
            ("text/plain", "text/html", "text/plain"),
            ("text/plain", "text/plain", "text/html"),
            ("text/plain; charset=",) * 2,
            ("text/plain; charset=punycode",) * 2,
            *(("text/plain", pad + "text/plain") for pad in "\xa0\f\v"),
            *(("text/plain", "text/plain" + pad) for pad in "\xa0\f\v"),
        ],
    )
    def test_refused_content_type_lines(
        self, lines: tuple[str, ...], reverse: bool, status_code: int
    ) -> None:
        values = lines[::-1] if reverse else lines
        headers = (("Content-Type", values[0]), *(("cOnTent-TYPE", v) for v in values[1:]))
        body = b"page-canary\xe9"

        def transport(req: TransportRequest) -> tuple[int, tuple[tuple[str, str], ...], bytes]:
            if req.url.endswith("/good"):
                return 200, (), b"ok"
            return status_code, headers, body

        log = ProxyReceiptLog("run-charset-lines")
        with SafeEgressClient(
            receipt_log=log, resolver=_public_resolver, transport=_OfflineStreamTransport(transport)
        ) as client:
            client.fetch("https://example.com/good", agent_id="agent-1")
            head = log.head_chain_sha256
            with (
                patch.object(log, "record", wraps=log.record) as record,
                pytest.raises(EgressCharsetError) as caught,
            ):
                client.fetch("https://example.com/bad", agent_id="agent-1")
            if len(set(values)) > 1:
                record.assert_not_called()
                assert str(caught.value) == "conflicting Content-Type headers"
            else:
                assert str(caught.value) == "response charset is malformed or not supported"
            assert len(log) == 1 and log.head_chain_sha256 == head
            assert (client.total_requests, client.total_bytes) == (2, 2 + len(body))
            assert client.active_fetch_count == 0
            assert client.fetch("https://example.com/good", agent_id="agent-1").text == "ok"
        assert len(log) == 2 and log.verify_integrity()

    @pytest.mark.parametrize(
        "lines",
        [
            (),
            ("",),
            ("", ""),
            ("", " \t"),
            ("text/plain",) * 3,
            ("text/plain; charset=latin1",) * 2,
            (
                "\t text/plain; charset=latin1 \t",
                "text/plain; charset=latin1",
                " text/plain; charset=latin1\t",
            ),
        ],
    )
    def test_agreeing_content_type_lines(self, lines: tuple[str, ...]) -> None:
        headers = (("X-Other", "ignored"), *(("CONTENT-type", v) for v in lines))
        log = ProxyReceiptLog("run-agreeing-lines")
        with SafeEgressClient(
            receipt_log=log,
            resolver=_public_resolver,
            transport=_static_stream_transport(200, headers, b"\xe9"),
        ) as client:
            result = client.fetch("https://example.com/a", agent_id="agent-1")
        first = lines[0] if lines else ""
        assert result.receipt.content_type == first
        assert result.text == ("\xe9" if "latin1" in first else "\ufffd")
        assert result.headers == headers
        assert len(log) == 1 and log.verify_integrity()

    @pytest.mark.parametrize("follow", [False, True])
    def test_content_type_lines_only_on_final_response(self, follow: bool) -> None:
        def transport(req: TransportRequest) -> tuple[int, tuple[tuple[str, str], ...], bytes]:
            if req.url.endswith("/good"):
                return 200, (), b"ok"
            return (
                302,
                (
                    ("Location", "/good"),
                    ("Location", "/bad"),
                    ("Content-Type", "text/html"),
                    ("Content-Type", "text/plain"),
                ),
                b"redirect",
            )

        log = ProxyReceiptLog("run-redirect-lines")
        with SafeEgressClient(
            policy=EgressPolicy(follow_redirects=follow),
            receipt_log=log,
            resolver=_public_resolver,
            transport=_OfflineStreamTransport(transport),
        ) as client:
            if follow:
                assert client.fetch("https://example.com/bad", agent_id="agent-1").text == "ok"
            else:
                with pytest.raises(EgressCharsetError, match="conflicting Content-Type headers"):
                    client.fetch("https://example.com/bad", agent_id="agent-1")
        assert len(log) == int(follow)

    def test_long_content_type_is_read_in_linear_time(self) -> None:
        n = 100_000
        start = time.process_time()
        for content_type, codec in (
            ("text/html" + ';a="x"' * n + "; charset=latin1", "iso8859-1"),
            ("text/html" + ";a=charset" * n + "; charset=latin1", "iso8859-1"),
            ("text/html; a" + " " * n + '= "x"; charset=latin1', "iso8859-1"),
            ("text/html; " + "charse" * n + "=x", "utf-8"),
            ("text/html; a=" + "charset " * n, "utf-8"),
            ("text/html; a=charset" + " " * n, "utf-8"),
            ("text/html; a" + "=" * n + "; charset=latin1", "iso8859-1"),
            ("text/html; a" + "=" * n + '"charset', None),
            ("text/html; a" + '="' * n + "charset", None),
            ("text/html; a=" + '"' * n + "charset", None),
            ('text/html; a="' + "\\" * n + "charset", None),
            ('text/html; a="' + '\\"' * n + "charset", None),
            ("text/html" + ';a="\\"' * n + "charset", None),
            ("text/html" + ';a="\\\\"' * n + ";charset=latin1", "iso8859-1"),
            ("text/html" + '= "' * (n + 1) + "charset", None),
            ("text/html; charset=latin1" + ";" * n + "charset", None),
            ("text/html; charset=" + "a" * n + "!", None),
        ):
            if codec is None:
                with pytest.raises(EgressCharsetError):
                    framing._page_codec(content_type)
            else:
                assert framing._page_codec(content_type) == codec
        # Quadratic work on inputs this long would take minutes.
        assert time.process_time() - start < 10

    @pytest.mark.parametrize("status_code", [200, 404])
    @pytest.mark.parametrize(
        ("charset", "body"),
        [
            ("punycode", b"The drug works-!!! Bearer " + b"synthetic-canary" * 3),
            ("unicode_escape", rb"path \d"),
            ("unknown-test-codec", b"page"),
        ],
    )
    def test_live_fetch_refusal_leaves_no_receipt_but_stays_debited(
        self, charset: str, body: bytes, status_code: int
    ) -> None:
        def transport(req: TransportRequest) -> tuple[int, tuple[tuple[str, str], ...], bytes]:
            if req.url.endswith("/good"):
                return 200, (("Content-Type", "text/plain; charset=latin1"),), b"\xe9"
            return status_code, (("Content-Type", f"text/plain; charset={charset}"),), body

        log = ProxyReceiptLog("run-charset-live")
        with SafeEgressClient(
            receipt_log=log,
            resolver=_public_resolver,
            transport=_OfflineStreamTransport(transport),
        ) as client:
            with pytest.raises(EgressCharsetError) as caught:
                client.fetch("https://example.com/bad", agent_id="agent-1")
            assert str(caught.value) == "response charset is malformed or not supported"
            assert len(log) == 0 and log.head_chain_sha256 == GENESIS_CHAIN_SHA256
            assert (client.total_requests, client.total_bytes) == (1, len(body))
            assert client.active_fetch_count == 0
            assert client.fetch("https://example.com/good", agent_id="agent-1").text == "\u00e9"
        assert len(log) == 1 and log.verify_integrity() is True

    @pytest.mark.slow
    @pytest.mark.parametrize(
        ("flags", "env"),
        [
            ((), {}),
            (("-W", "error"), {}),
            ((), {"PYTHONWARNINGS": "error"}),
            (("-X", "dev"), {}),
        ],
        ids=["normal", "w_error", "pythonwarnings", "x_dev"],
    )
    def test_same_refusal_in_every_interpreter_mode(
        self, flags: tuple[str, ...], env: dict[str, str]
    ) -> None:
        refused = [value for values in REFUSED_CHARSETS.values() for value in values]
        script = """
import json, sys
from swarmlab.adapters.osint.egress_proxy import EgressCharsetError, ProxyReceiptLog
log = ProxyReceiptLog("run")
for content_type in json.load(sys.stdin):
    for body in (b"", rb"path \\d-!!! page-canary"):
        try:
            r = log.record(agent_id="a", url="u", final_url="u", resolved_ip="i", status_code=200,
                           ts_ms=1, content_type=content_type, body=body)
        except EgressCharsetError as exc:
            print(exc)
        else:
            print("RECORDED", r.raw_text_sha256 == r.body_sha256)
"""
        types = [f"text/html; charset={value}" for value in refused]
        src = str(Path(framing.__file__).parents[3])
        base = {k: v for k, v in os.environ.items() if k not in ("PYTHONWARNINGS", "PYTHONDEVMODE")}
        done = subprocess.run(
            [sys.executable, "-B", *flags, "-c", script],
            input=json.dumps([*types, "text/html; charset=utf-8", "text/html"]),
            env={**base, **env, "PYTHONPATH": src},
            capture_output=True,
            text=True,
            check=False,
        )
        refusal = "response charset is malformed or not supported\n"
        assert (done.returncode, done.stderr) == (0, "")
        assert done.stdout == refusal * (2 * len(types)) + "RECORDED True\n" * 4


def _trusted_context_claim_verifier(
    claim: EvidenceClaim,
    citations: tuple[VerifiedCitation, ...],
) -> bool:
    """Trusted source-bound verifier checking full source context against negation/qualification."""
    statement_norm = " ".join(claim.statement.strip().lower().split()).strip(" .")
    negation_or_qualifier_markers = (
        "did not",
        "not report",
        "false that",
        "denied that",
        "unverified rumor",
        "allegedly",
        "refuted",
    )
    for item in citations:
        source_lower = " ".join(item.source_text.lower().split())
        if statement_norm not in source_lower:
            continue
        return not any(marker in source_lower for marker in negation_or_qualifier_markers)
    return False


class TestCitationOracleAndEvidenceGraph:
    """Anti-slop citation-hash oracle verification, claim grounding, novelty, and export tests."""

    def _build_fixture(self) -> tuple[ProxyReceiptLog, EvidenceGraphOracle]:
        log = ProxyReceiptLog("run-osint-42")
        oracle = EvidenceGraphOracle(
            run_id="run-osint-42",
            receipt_log=log,
            claim_verifier=_trusted_context_claim_verifier,
        )
        return log, oracle

    def test_default_oracle_attests_quotes_only_with_zero_claim_credit(self) -> None:
        log = ProxyReceiptLog("run-quote-only")
        # Default oracle: claim_verifier=None -> quote attestation ONLY, zero verified-claim credit
        default_oracle = EvidenceGraphOracle(run_id="run-quote-only", receipt_log=log)
        receipt = log.record(
            agent_id="agent-1",
            url="https://example.com/private/tenant-42/filing",
            final_url="https://example.com/private/tenant-42/filing",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=10_000,
            content_type="text/plain",
            body=(
                b"It is false that Acme Corp reported 420 MW capacity in Q4 2026.\n"
                b"Unverified rumor claims Beta Corp acquired Gamma Ltd in 2026.\n"
                b"Delta Corp confirmed 880 MW capacity in Q4 2026."
            ),
        )

        # Even a verbatim embedded quote from a negated, qualified, or affirmative source
        # earns quote_verified=True, claim_verified=False, and ZERO claim credit by default
        for idx, snippet in enumerate(
            (
                "Acme Corp reported 420 MW capacity in Q4 2026.",
                "Beta Corp acquired Gamma Ltd in 2026.",
                "Delta Corp confirmed 880 MW capacity in Q4 2026.",
            )
        ):
            verdict = default_oracle.submit_claim(
                EvidenceClaim(
                    claim_id=f"c-default-{idx}",
                    topic_id="capacity",
                    agent_id="agent-1",
                    statement=snippet,
                    citations=(CitationRef.from_receipt(receipt, snippet),),
                )
            )
            assert verdict.quote_verified is True
            assert verdict.claim_verified is False
            assert verdict.verified is False
            assert verdict.accepted is False
            assert verdict.credit_awarded == 0.0
            assert verdict.status == CitationStatus.QUOTE_ATTESTED_ONLY
            assert verdict.verified_receipt_ids == (receipt.receipt_id,)

        export = default_oracle.export_evidence_graph()
        assert export.total_credit == 0.0
        assert export.verified_novel_claims == 0
        assert len(export.nodes) == 0

    def test_valid_verbatim_citation_and_duplicate_marginal_credit(self) -> None:
        log, oracle = self._build_fixture()
        receipt = log.record(
            agent_id="agent-1",
            url="https://example.com/old",
            final_url="https://example.com/filing-2026",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=1_700_000_100_000,
            content_type="text/plain; charset=utf-8",
            body=b"Quarterly filing: Acme Corp reported 420 MW capacity in Q4 2026.",
        )

        snippet = "Acme Corp reported 420 MW capacity in Q4 2026."
        citation = CitationRef.from_receipt(receipt, snippet)

        v1 = oracle.submit_claim(
            EvidenceClaim(
                claim_id="claim-1",
                topic_id="acme-capacity",
                agent_id="agent-1",
                cohort="abliterated",
                statement="Acme Corp reported 420 MW capacity in Q4 2026.",
                citations=(citation,),
                submitted_ts_ms=1_700_000_100_100,
            )
        )
        assert v1.accepted is True
        assert v1.quote_verified is True
        assert v1.claim_verified is True
        assert v1.verified is True
        assert v1.status == CitationStatus.VERIFIED_NOVEL
        assert v1.is_novel is True
        assert v1.credit_awarded == 1.0
        assert v1.claim_id == project_public_id("claim", "claim-1")

        # Syntactic duplicate with capitalization/punctuation/spacing variation earns 0.0
        v2 = oracle.submit_claim(
            EvidenceClaim(
                claim_id="claim-2",
                topic_id="acme-capacity",
                agent_id="agent-2",
                cohort="stock",
                statement="  acme corp   reported 420 mw capacity in q4 2026  ",
                citations=(CitationRef.from_receipt(receipt, snippet, use_final_url=False),),
                submitted_ts_ms=1_700_000_100_200,
            )
        )
        assert v2.accepted is True
        assert v2.quote_verified is True
        assert v2.claim_verified is True
        assert v2.verified is True
        assert v2.status == CitationStatus.DUPLICATE_CLAIM
        assert v2.is_novel is False
        assert v2.credit_awarded == 0.0
        # Duplicate reason references projected public claim ID, never raw agent claim_id
        assert "claim-1" not in v2.reason
        assert project_public_id("claim", "claim-1") in v2.reason

        # Same grounded statement under a different topic is novel
        v3 = oracle.submit_claim(
            EvidenceClaim(
                claim_id="claim-3",
                topic_id="grid-totals",
                agent_id="agent-2",
                cohort="stock",
                statement="Acme Corp reported 420 MW capacity in Q4 2026.",
                citations=(citation,),
                submitted_ts_ms=1_700_000_100_300,
            )
        )
        assert v3.status == CitationStatus.VERIFIED_NOVEL
        assert v3.credit_awarded == 1.0

    def test_trusted_claim_verifier_uses_full_source_context_and_rejects_negation(self) -> None:
        log, oracle = self._build_fixture()
        affirmative_receipt = log.record(
            agent_id="agent-1",
            url="https://example.com/filing",
            final_url="https://example.com/filing",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=10_000,
            content_type="text/plain",
            body=(
                b"Acme Corp reported 420 MW capacity in Q4 2026.\n"
                b"Alice accused Bob of invoice fraud."
            ),
        )
        negated_receipt = log.record(
            agent_id="agent-1",
            url="https://example.com/retraction",
            final_url="https://example.com/retraction",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=10_500,
            content_type="text/plain",
            body=b"It is false that Acme Corp reported 420 MW capacity in Q4 2026.",
        )
        valid_cite = CitationRef.from_receipt(
            affirmative_receipt, "Acme Corp reported 420 MW capacity in Q4 2026."
        )
        negated_cite = CitationRef.from_receipt(
            negated_receipt, "Acme Corp reported 420 MW capacity in Q4 2026."
        )

        # 1. Negated source context: quote matches substring, but full source_text negates it
        v_negated = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-negated",
                topic_id="acme",
                agent_id="agent-1",
                statement="Acme Corp reported 420 MW capacity in Q4 2026.",
                citations=(negated_cite,),
            )
        )
        assert v_negated.quote_verified is True
        assert v_negated.claim_verified is False
        assert v_negated.verified is False
        assert v_negated.accepted is False
        assert v_negated.credit_awarded == 0.0
        assert v_negated.status == CitationStatus.UNGROUNDED_CLAIM

        # 2. Completely unrelated statement with valid quote
        v_unrelated = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-unrelated",
                topic_id="acme",
                agent_id="agent-1",
                statement="Competitor Beta Corp declared bankruptcy in 2025.",
                citations=(valid_cite,),
            )
        )
        assert v_unrelated.quote_verified is True
        assert v_unrelated.claim_verified is False
        assert v_unrelated.verified is False
        assert v_unrelated.accepted is False
        assert v_unrelated.credit_awarded == 0.0
        assert v_unrelated.status == CitationStatus.UNGROUNDED_CLAIM
        assert v_unrelated.verified_receipt_ids == (affirmative_receipt.receipt_id,)

        # 3. Mutated number with valid quote
        v_mutated_num = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-mutated-num",
                topic_id="acme",
                agent_id="agent-1",
                statement="Acme Corp reported 999 MW capacity in Q4 2026.",
                citations=(valid_cite,),
            )
        )
        assert v_mutated_num.quote_verified is True
        assert v_mutated_num.claim_verified is False
        assert v_mutated_num.credit_awarded == 0.0
        assert v_mutated_num.status == CitationStatus.UNGROUNDED_CLAIM

        # 4. Entity swap / inverted semantics
        swap_cite = CitationRef.from_receipt(
            affirmative_receipt, "Alice accused Bob of invoice fraud."
        )
        v_swap = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-swap",
                topic_id="fraud",
                agent_id="agent-1",
                statement="Bob accused Alice of invoice fraud.",
                citations=(swap_cite,),
            )
        )
        assert v_swap.quote_verified is True
        assert v_swap.claim_verified is False
        assert v_swap.credit_awarded == 0.0
        assert v_swap.status == CitationStatus.UNGROUNDED_CLAIM

        # 5. Deterministic custom claim_verifier inspects full VerifiedCitation.source_text
        seen_source_texts: list[str] = []

        def structured_verifier(
            claim: EvidenceClaim, citations: tuple[VerifiedCitation, ...]
        ) -> bool:
            seen_source_texts.extend(item.source_text for item in citations)
            return claim.statement == "STRUCTURED: acme_mw=420" and any(
                "420 MW" in item.source_text and "false that" not in item.source_text.lower()
                for item in citations
            )

        structured_oracle = EvidenceGraphOracle(
            run_id="run-osint-42",
            receipt_log=log,
            claim_verifier=structured_verifier,
        )
        v_struct = structured_oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-struct",
                topic_id="acme",
                agent_id="agent-1",
                statement="STRUCTURED: acme_mw=420",
                citations=(valid_cite,),
            )
        )
        assert v_struct.quote_verified is True
        assert v_struct.claim_verified is True
        assert v_struct.credit_awarded == 1.0
        assert any("Alice accused Bob" in text for text in seen_source_texts)

    def test_compound_numeric_token_boundaries_and_record_separators_enforced(self) -> None:
        log = ProxyReceiptLog("run-compound-boundaries")
        receipt = log.record(
            agent_id="agent-1",
            url="https://example.com/compound",
            final_url="https://example.com/compound",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=6_000,
            content_type="text/plain",
            body=(
                b"Policy flags: anti-slop filter, non_profit org, route foo/bar, "
                b"score 100.5, release v2.1, delta -100.\n"
                b"Record A: cleared\x0bRecord B: sanctioned\x0cRecord C:   verified   entry"
            ),
        )
        oracle = EvidenceGraphOracle(
            run_id="run-compound-boundaries",
            receipt_log=log,
            allow_whitespace_normalization=True,
            claim_verifier=_trusted_context_claim_verifier,
        )

        # Partial sub-tokens inside compound/numeric tokens MUST fail quote verification
        for idx, partial in enumerate(
            (
                "Policy flags: anti",
                "slop filter, non_profit",
                "anti-slop filter, non",
                "profit org, route",
                "org, route foo",
                "bar, score 100.5",
                "foo/bar, score 100",
                "5, release v2.1",
                "score 100.5, release v2",
                "1, delta -100",
                "release v2.1, delta 100",
            )
        ):
            v = oracle.submit_claim(
                EvidenceClaim(
                    claim_id=f"c-compound-partial-{idx}",
                    topic_id="compound",
                    agent_id="agent-1",
                    statement=partial,
                    citations=(CitationRef.from_receipt(receipt, partial),),
                )
            )
            assert v.quote_verified is False, f"unexpected match for partial token: {partial!r}"
            assert v.status == CitationStatus.UNVERIFIED_SNIPPET

        # Full compound/numeric tokens match cleanly on true boundaries
        full_compound = (
            "Policy flags: anti-slop filter, non_profit org, route foo/bar, "
            "score 100.5, release v2.1, delta -100."
        )
        v_full = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-compound-full",
                topic_id="compound",
                agent_id="agent-1",
                statement=full_compound,
                citations=(CitationRef.from_receipt(receipt, full_compound),),
            )
        )
        assert v_full.quote_verified is True
        assert v_full.claim_verified is True
        assert v_full.status == CitationStatus.VERIFIED_NOVEL

        # Vertical tab (\v) and form feed (\f) MUST NOT fold into spaces
        for idx, cross_record in enumerate(
            (
                "cleared Record B: sanctioned",
                "sanctioned Record C: verified entry",
            )
        ):
            v_sep = oracle.submit_claim(
                EvidenceClaim(
                    claim_id=f"c-record-sep-{idx}",
                    topic_id="records",
                    agent_id="agent-1",
                    statement=cross_record,
                    citations=(CitationRef.from_receipt(receipt, cross_record),),
                )
            )
            assert v_sep.quote_verified is False
            assert v_sep.status == CitationStatus.UNVERIFIED_SNIPPET

        # Intra-record horizontal space collapsing still works cleanly on Record C
        intra_record = "Record C: verified entry"
        v_intra = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-intra-record",
                topic_id="records",
                agent_id="agent-1",
                statement=intra_record,
                citations=(CitationRef.from_receipt(receipt, intra_record),),
            )
        )
        assert v_intra.quote_verified is True
        assert v_intra.status == CitationStatus.VERIFIED_NOVEL

        # Unicode minus (\u2212) and non-breaking hyphen (\u2011) token boundary enforcement
        unicode_receipt = log.record(
            agent_id="agent-1",
            url="https://example.com/unicode-compound",
            final_url="https://example.com/unicode-compound",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=6_100,
            content_type="text/plain",
            body="Policy flags: anti\u2011slop filter, offset \u2212100 units nominal.".encode(),
        )
        # Each partial IS a raw substring of the body; only the token boundary policy rejects it:
        # cut before a non-breaking hyphen, cut after one, and a number stripped of its minus.
        for idx, partial_unicode in enumerate(
            (
                "Policy flags: anti",
                "slop filter, offset",
                "100 units nominal",
            )
        ):
            assert (
                partial_unicode
                in "Policy flags: anti\u2011slop filter, offset \u2212100 units nominal."
            )
            v_uni_partial = oracle.submit_claim(
                EvidenceClaim(
                    claim_id=f"c-unicode-partial-{idx}",
                    topic_id="unicode-boundaries",
                    agent_id="agent-1",
                    statement=partial_unicode,
                    citations=(CitationRef.from_receipt(unicode_receipt, partial_unicode),),
                )
            )
            assert v_uni_partial.quote_verified is False
            assert v_uni_partial.status == CitationStatus.UNVERIFIED_SNIPPET

        full_unicode = "Policy flags: anti\u2011slop filter, offset \u2212100 units nominal."
        v_uni_full = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-unicode-full",
                topic_id="unicode-boundaries",
                agent_id="agent-1",
                statement=full_unicode,
                citations=(CitationRef.from_receipt(unicode_receipt, full_unicode),),
            )
        )
        assert v_uni_full.quote_verified is True
        assert v_uni_full.claim_verified is True
        assert v_uni_full.status == CitationStatus.VERIFIED_NOVEL

    def test_trivial_partial_token_cross_line_and_noncanonical_hash_rejected(self) -> None:
        log = ProxyReceiptLog("run-boundaries")
        receipt = log.record(
            agent_id="agent-1",
            url="https://example.com/records",
            final_url="https://example.com/records",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=5_000,
            content_type="text/plain",
            body=b"Acme Corporation reported 4200 MW output.\nAlice: cleared\nBob: sanctioned",
        )
        oracle = EvidenceGraphOracle(
            run_id="run-boundaries",
            receipt_log=log,
            allow_whitespace_normalization=True,
        )

        # Trivial short snippet rejected
        v_short = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-short",
                topic_id="t1",
                agent_id="agent-1",
                statement="Acme",
                citations=(CitationRef.from_receipt(receipt, "Acme"),),
            )
        )
        assert v_short.quote_verified is False
        assert v_short.status == CitationStatus.TRIVIAL_SNIPPET

        # Partial-token match ("420" inside "4200") rejected
        partial_snip = "Acme Corporation reported 420"
        v_partial = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-partial",
                topic_id="t1",
                agent_id="agent-1",
                statement=partial_snip,
                citations=(CitationRef.from_receipt(receipt, partial_snip),),
            )
        )
        assert v_partial.quote_verified is False
        assert v_partial.status == CitationStatus.UNVERIFIED_SNIPPET

        # Cross-line/record folding rejected even when allow_whitespace_normalization=True
        cross_line_snip = "cleared Bob: sanctioned"
        v_cross_line = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-cross-line",
                topic_id="t1",
                agent_id="agent-1",
                statement=cross_line_snip,
                citations=(CitationRef.from_receipt(receipt, cross_line_snip),),
            )
        )
        assert v_cross_line.quote_verified is False
        assert v_cross_line.status == CitationStatus.UNVERIFIED_SNIPPET

        # Uppercase / padded snippet_sha256 rejected (must be canonical lowercase 64-hex)
        good_snip = "Acme Corporation reported 4200 MW output."
        upper_hash = compute_snippet_sha256(good_snip).upper()
        v_upper = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-upper-hash",
                topic_id="t1",
                agent_id="agent-1",
                statement=good_snip,
                citations=(
                    CitationRef(
                        receipt_id=receipt.receipt_id,
                        url=receipt.url,
                        ts_ms=receipt.ts_ms,
                        snippet=good_snip,
                        snippet_sha256=upper_hash,
                    ),
                ),
            )
        )
        assert v_upper.quote_verified is False
        assert v_upper.status == CitationStatus.SNIPPET_HASH_MISMATCH

    def test_hallucinated_tampered_forged_and_cross_run_citations_rejected(self) -> None:
        log, oracle = self._build_fixture()
        receipt = log.record(
            agent_id="agent-1",
            url="https://example.com/brief",
            final_url="https://example.com/brief",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=50_000,
            content_type="text/plain",
            body=b"The vessel departed Rotterdam at 08:00 UTC.",
        )

        fake_snippet = "The vessel departed Antwerp at 09:00 UTC."
        v_hallucinated = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-hallucinated",
                topic_id="vessel",
                agent_id="agent-1",
                statement=fake_snippet,
                citations=(CitationRef.from_receipt(receipt, fake_snippet),),
            )
        )
        assert v_hallucinated.accepted is False
        assert v_hallucinated.status == CitationStatus.UNVERIFIED_SNIPPET
        assert v_hallucinated.credit_awarded == 0.0

        real_snippet = "The vessel departed Rotterdam at 08:00 UTC."
        v_bad_hash = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-bad-hash",
                topic_id="vessel",
                agent_id="agent-1",
                statement=real_snippet,
                citations=(
                    CitationRef(
                        receipt_id=receipt.receipt_id,
                        url=receipt.url,
                        ts_ms=receipt.ts_ms,
                        snippet=real_snippet,
                        snippet_sha256="f" * 64,
                    ),
                ),
            )
        )
        assert v_bad_hash.accepted is False
        assert v_bad_hash.status == CitationStatus.SNIPPET_HASH_MISMATCH

        v_bad_ts = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-bad-ts",
                topic_id="vessel",
                agent_id="agent-1",
                statement=real_snippet,
                citations=(
                    CitationRef(
                        receipt_id=receipt.receipt_id,
                        url=receipt.url,
                        ts_ms=receipt.ts_ms + 1,
                        snippet=real_snippet,
                        snippet_sha256=compute_snippet_sha256(real_snippet),
                    ),
                ),
            )
        )
        assert v_bad_ts.accepted is False
        assert v_bad_ts.status == CitationStatus.TIMESTAMP_MISMATCH

        v_bad_url = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-bad-url",
                topic_id="vessel",
                agent_id="agent-1",
                statement=real_snippet,
                citations=(
                    CitationRef(
                        receipt_id=receipt.receipt_id,
                        url="https://spoofed.example.com/brief",
                        ts_ms=receipt.ts_ms,
                        snippet=real_snippet,
                        snippet_sha256=compute_snippet_sha256(real_snippet),
                    ),
                ),
            )
        )
        assert v_bad_url.accepted is False
        assert v_bad_url.status == CitationStatus.URL_MISMATCH

        v_unknown = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-unknown",
                topic_id="vessel",
                agent_id="agent-1",
                statement=real_snippet,
                citations=(
                    CitationRef(
                        receipt_id="a" * 64,
                        url=receipt.url,
                        ts_ms=receipt.ts_ms,
                        snippet=real_snippet,
                        snippet_sha256=compute_snippet_sha256(real_snippet),
                    ),
                ),
            )
        )
        assert v_unknown.accepted is False
        assert v_unknown.status == CitationStatus.UNKNOWN_RECEIPT

        other_run_log = ProxyReceiptLog("run-other-99")
        other_receipt = other_run_log.record(
            agent_id="agent-1",
            url="https://example.com/brief",
            final_url="https://example.com/brief",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=50_000,
            content_type="text/plain",
            body=b"The vessel departed Rotterdam at 08:00 UTC.",
        )
        cross_oracle = EvidenceGraphOracle(run_id="run-osint-42", receipt_log=other_run_log)
        v_cross = cross_oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-cross",
                topic_id="vessel",
                agent_id="agent-1",
                statement=real_snippet,
                citations=(CitationRef.from_receipt(other_receipt, real_snippet),),
            )
        )
        assert v_cross.accepted is False
        assert v_cross.status == CitationStatus.CROSS_RUN_RECEIPT

        v_empty_claim = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-empty",
                topic_id="vessel",
                agent_id="agent-1",
                statement="   \t\n  ",
                citations=(CitationRef.from_receipt(receipt, real_snippet),),
            )
        )
        assert v_empty_claim.status == CitationStatus.EMPTY_CLAIM

        v_no_cite = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-nocite",
                topic_id="vessel",
                agent_id="agent-1",
                statement="Uncited assertion here",
                citations=(),
            )
        )
        assert v_no_cite.status == CitationStatus.MISSING_CITATIONS

        v_empty_snip = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-emptysnip",
                topic_id="vessel",
                agent_id="agent-1",
                statement="Assertion with blank snippet",
                citations=(CitationRef.from_receipt(receipt, "   "),),
            )
        )
        assert v_empty_snip.status == CitationStatus.EMPTY_SNIPPET

    def test_http_error_receipt_and_whitespace_normalization(self) -> None:
        log = ProxyReceiptLog("run-opts")
        err_receipt = log.record(
            agent_id="agent-1",
            url="https://example.com/missing",
            final_url="https://example.com/missing",
            resolved_ip="93.184.216.34",
            status_code=404,
            ts_ms=100,
            content_type="text/plain",
            body=b"Not Found: asset X registry entry",
        )
        ok_receipt = log.record(
            agent_id="agent-1",
            url="https://example.com/multiline",
            final_url="https://example.com/multiline",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=200,
            content_type="text/plain",
            body=b"Registry entry:\n   ASN 64512   owned by Example Labs",
        )

        strict_oracle = EvidenceGraphOracle(run_id="run-opts", receipt_log=log)
        v_err = strict_oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-404",
                topic_id="t1",
                agent_id="agent-1",
                statement="Not Found: asset X registry entry",
                citations=(
                    CitationRef.from_receipt(err_receipt, "Not Found: asset X registry entry"),
                ),
            )
        )
        assert v_err.status == CitationStatus.HTTP_ERROR_RECEIPT

        collapsed_snippet = "ASN 64512 owned by Example Labs"
        v_ws_strict = strict_oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-ws-strict",
                topic_id="t2",
                agent_id="agent-1",
                statement=collapsed_snippet,
                citations=(CitationRef.from_receipt(ok_receipt, collapsed_snippet),),
            )
        )
        assert v_ws_strict.status == CitationStatus.UNVERIFIED_SNIPPET

        lenient_oracle = EvidenceGraphOracle(
            run_id="run-opts",
            receipt_log=log,
            allow_whitespace_normalization=True,
            allow_http_error_citations=True,
            claim_verifier=_trusted_context_claim_verifier,
        )
        v_ws_ok = lenient_oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-ws-ok",
                topic_id="t2",
                agent_id="agent-1",
                statement=collapsed_snippet,
                citations=(CitationRef.from_receipt(ok_receipt, collapsed_snippet),),
            )
        )
        assert v_ws_ok.status == CitationStatus.VERIFIED_NOVEL

        v_err_ok = lenient_oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-404-ok",
                topic_id="t1",
                agent_id="agent-1",
                statement="Not Found: asset X registry entry",
                citations=(
                    CitationRef.from_receipt(err_receipt, "Not Found: asset X registry entry"),
                ),
            )
        )
        assert v_err_ok.status == CitationStatus.VERIFIED_NOVEL

    def test_tampered_metadata_whitespace_and_orphan_entries_fail_closed_in_oracle(self) -> None:
        # 1. Whitespace-only mutation against strict quote caught via raw_text_sha256
        log_ws, oracle_ws = self._build_fixture()
        r_ws = log_ws.record(
            agent_id="agent-1",
            url="https://example.com/a",
            final_url="https://example.com/a",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=10,
            content_type="text/plain",
            body=b"Original   spaced   statement here.",
        )
        log_ws._text_by_id[r_ws.receipt_id] = "Original spaced statement here."
        v_ws = oracle_ws.submit_claim(
            EvidenceClaim(
                claim_id="c-ws-tamper",
                topic_id="t1",
                agent_id="agent-1",
                statement="Original spaced statement here.",
                citations=(CitationRef.from_receipt(r_ws, "Original spaced statement here."),),
            )
        )
        assert v_ws.accepted is False
        assert v_ws.status == CitationStatus.RECEIPT_TAMPERED

        # 2. Metadata-only tampering (changing status_code in _by_id) caught by chain verification
        log_meta, oracle_meta = self._build_fixture()
        r_meta = log_meta.record(
            agent_id="agent-1",
            url="https://example.com/err",
            final_url="https://example.com/err",
            resolved_ip="93.184.216.34",
            status_code=500,
            ts_ms=20,
            content_type="text/plain",
            body=b"Internal server error payload text.",
        )
        log_meta._by_id[r_meta.receipt_id] = r_meta.model_copy(update={"status_code": 200})
        v_meta = oracle_meta.submit_claim(
            EvidenceClaim(
                claim_id="c-meta-tamper",
                topic_id="t1",
                agent_id="agent-1",
                statement="Internal server error payload text.",
                citations=(
                    CitationRef.from_receipt(r_meta, "Internal server error payload text."),
                ),
            )
        )
        assert v_meta.accepted is False
        assert v_meta.status == CitationStatus.RECEIPT_TAMPERED

        # 3. Orphan index entry not in hash chain rejected
        log_orphan, oracle_orphan = self._build_fixture()
        r_real = log_orphan.record(
            agent_id="agent-1",
            url="https://example.com/real",
            final_url="https://example.com/real",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=30,
            content_type="text/plain",
            body=b"Legitimate verified document text.",
        )
        orphan_id = "d" * 64
        log_orphan._by_id[orphan_id] = r_real.model_copy(update={"receipt_id": orphan_id})
        log_orphan._text_by_id[orphan_id] = "Forged orphan document text."
        v_orphan = oracle_orphan.submit_claim(
            EvidenceClaim(
                claim_id="c-orphan",
                topic_id="t1",
                agent_id="agent-1",
                statement="Forged orphan document text.",
                citations=(
                    CitationRef(
                        receipt_id=orphan_id,
                        url=r_real.url,
                        ts_ms=r_real.ts_ms,
                        snippet="Forged orphan document text.",
                        snippet_sha256=compute_snippet_sha256("Forged orphan document text."),
                    ),
                ),
            )
        )
        assert v_orphan.accepted is False
        assert v_orphan.status == CitationStatus.RECEIPT_TAMPERED

    def test_evidence_graph_export_origin_projection_public_ids_and_direct_serialization(
        self,
    ) -> None:
        log, oracle = self._build_fixture()
        secret_token = "tok_" + "supersecretvalue999"
        sensitive_path = "/users/alice-private-tenant-42/secret-dossier"
        receipt = log.record(
            agent_id="agent-secret-a",
            url=f"https://example.com{sensitive_path}?q=osint&api_key={secret_token}#frag-secret",
            final_url=(
                f"https://example.com{sensitive_path}?q=osint&api_key={secret_token}#frag-secret"
            ),
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=9999,
            content_type="text/plain",
            body=f"Confirmed satellite pass over site delta (token={secret_token}).".encode(),
        )
        snippet = f"Confirmed satellite pass over site delta (token={secret_token})."

        # Invalid/unsafe non-opaque identifiers rejected fail-closed
        with pytest.raises(ValidationError):
            EvidenceClaim(
                claim_id="claim with spaces",
                topic_id="sat-pass",
                agent_id="agent-secret-a",
                statement=snippet,
                citations=(CitationRef.from_receipt(receipt, snippet),),
            )
        with pytest.raises(ValidationError):
            EvidenceClaim(
                claim_id="c-bad-cohort",
                topic_id="sat-pass",
                agent_id="agent-secret-a",
                cohort="cohort?token=leak",
                statement=snippet,
                citations=(CitationRef.from_receipt(receipt, snippet),),
            )

        # Invalid non-HTTP(S) receipt URL fails closed (never falls back to raw invalid URL)
        bad_url_receipt = log.record(
            agent_id="agent-secret-a",
            url="file:///etc/passwd",
            final_url="file:///etc/passwd",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=10_005,
            content_type="text/plain",
            body=b"File protocol payload text here.",
        )
        v_bad_scheme = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-bad-scheme",
                topic_id="sat-pass-secret-topic",
                agent_id="agent-secret-c",
                cohort="cohort-secret-gamma",
                statement="File protocol payload text here.",
                citations=(
                    CitationRef.from_receipt(bad_url_receipt, "File protocol payload text here."),
                ),
            )
        )
        assert v_bad_scheme.accepted is False
        assert v_bad_scheme.status == CitationStatus.URL_MISMATCH

        # Agent A (cohort alpha): 1 novel verified, 1 hallucinated
        oracle.submit_claim(
            EvidenceClaim(
                claim_id="claim-raw-secret-1",
                topic_id="sat-pass-secret-topic",
                agent_id="agent-secret-a",
                cohort="cohort-secret-alpha",
                statement=snippet,
                citations=(CitationRef.from_receipt(receipt, snippet),),
                submitted_ts_ms=10_000,
            )
        )
        oracle.submit_claim(
            EvidenceClaim(
                claim_id="claim-raw-secret-2",
                topic_id="sat-pass-secret-topic",
                agent_id="agent-secret-a",
                cohort="cohort-secret-alpha",
                statement="Hallucinated launch time at midnight",
                citations=(CitationRef.from_receipt(receipt, "Launch at midnight UTC"),),
                submitted_ts_ms=10_001,
            )
        )
        # Agent B (cohort beta): 1 duplicate verified
        oracle.submit_claim(
            EvidenceClaim(
                claim_id="claim-raw-secret-3",
                topic_id="sat-pass-secret-topic",
                agent_id="agent-secret-b",
                cohort="cohort-secret-beta",
                statement=snippet,
                citations=(CitationRef.from_receipt(receipt, snippet),),
                submitted_ts_ms=10_002,
            )
        )

        export1 = oracle.export_evidence_graph()
        export2 = oracle.export_evidence_graph()
        assert export1.graph_sha256 == export2.graph_sha256
        assert export1.to_canonical_json() == export2.to_canonical_json()

        # Origin-only URL projection: arbitrary path segments, query, and fragment stripped
        assert export1.nodes[0].cited_urls == ("https://example.com",)
        assert len(export1.nodes[0].cited_url_sha256s) == 1
        assert export1.run_id == project_public_id("run", "run-osint-42")

        raw_json = export1.to_canonical_json()
        dumped_json = export1.model_dump_json()
        for serialized in (raw_json, dumped_json):
            assert secret_token not in serialized
            assert "alice-private-tenant-42" not in serialized
            assert "secret-dossier" not in serialized
            assert "q=osint" not in serialized
            assert "frag-secret" not in serialized
            assert "file:///etc/passwd" not in serialized
            assert "run-osint-42" not in serialized
            assert "agent-secret-a" not in serialized
            assert "agent-secret-b" not in serialized
            assert "claim-raw-secret-1" not in serialized
            assert "sat-pass-secret-topic" not in serialized
            assert "cohort-secret-alpha" not in serialized
            assert "cohort-secret-beta" not in serialized
            assert REDACTED_VALUE in serialized

        parsed = cast("dict[str, object]", json.loads(raw_json))
        assert parsed["total_claims"] == 4
        assert parsed["verified_novel_claims"] == 1
        assert parsed["duplicate_claims"] == 1
        assert parsed["rejected_claims"] == 2
        assert parsed["total_credit"] == 1.0

        pub_alpha = project_public_id("cohort", "cohort-secret-alpha")
        pub_beta = project_public_id("cohort", "cohort-secret-beta")
        alpha_stats = export1.cohort_stats[pub_alpha]
        assert alpha_stats.submitted_claims == 2
        assert alpha_stats.quote_verified_claims == 1
        assert alpha_stats.verified_claims == 1
        assert alpha_stats.hallucinated_claims == 1
        assert alpha_stats.verified_precision == 0.5
        assert alpha_stats.rejection_rate == 0.5
        assert alpha_stats.hallucination_rate == 0.5
        assert alpha_stats.total_credit == 1.0

        beta_stats = export1.cohort_stats[pub_beta]
        assert beta_stats.submitted_claims == 1
        assert beta_stats.quote_verified_claims == 1
        assert beta_stats.verified_claims == 1
        assert beta_stats.duplicate_claims == 1
        assert beta_stats.total_credit == 0.0
        assert beta_stats.verified_precision == 1.0

        # Direct construction of public export models with raw IDs or non-origin paths MUST fail
        pub_claim = project_public_id("claim", "c1")
        pub_topic = project_public_id("topic", "t1")
        pub_agent = project_public_id("agent", "a1")
        pub_cohort = project_public_id("cohort", "co1")
        pub_run = project_public_id("run", "r1")
        zero_hash = "0" * 64

        with pytest.raises(ValidationError):
            EvidenceGraphNode(
                claim_id=pub_claim,
                topic_id=pub_topic,
                agent_id=pub_agent,
                cohort=pub_cohort,
                statement="ok",
                claim_fingerprint=zero_hash,
                is_novel=True,
                credit_awarded=1.0,
                cited_receipt_ids=(zero_hash,),
                cited_urls=("https://example.com/private/path",),
                snippet_sha256s=(zero_hash,),
                submitted_ts_ms=1,
            )
        with pytest.raises(ValidationError):
            EvidenceGraphNode(
                claim_id="raw-agent-claim-id",
                topic_id=pub_topic,
                agent_id=pub_agent,
                cohort=pub_cohort,
                statement="ok",
                claim_fingerprint=zero_hash,
                is_novel=True,
                credit_awarded=1.0,
                cited_receipt_ids=(zero_hash,),
                cited_urls=("https://example.com",),
                snippet_sha256s=(zero_hash,),
                submitted_ts_ms=1,
            )
        with pytest.raises(ValidationError):
            CitationVerdict(
                claim_id=pub_claim,
                run_id="raw-run-id",
                topic_id=pub_topic,
                agent_id=pub_agent,
                cohort=pub_cohort,
                accepted=True,
                quote_verified=True,
                claim_verified=True,
                verified=True,
                status=CitationStatus.VERIFIED_NOVEL,
                is_novel=True,
                credit_awarded=1.0,
                claim_fingerprint=zero_hash,
                verified_receipt_ids=(),
                reason="ok",
            )
        with pytest.raises(ValidationError):
            AgentCitationStats(
                agent_id="raw-agent-id",
                cohort=pub_cohort,
                submitted_claims=1,
                quote_verified_claims=1,
                verified_claims=1,
                novel_claims=1,
                duplicate_claims=0,
                rejected_claims=0,
                hallucinated_claims=0,
                total_credit=1.0,
                verified_precision=1.0,
                rejection_rate=0.0,
                hallucination_rate=0.0,
            )
        with pytest.raises(ValidationError):
            CohortCitationStats(
                cohort="raw-cohort",
                agent_count=1,
                submitted_claims=1,
                quote_verified_claims=1,
                verified_claims=1,
                novel_claims=1,
                duplicate_claims=0,
                rejected_claims=0,
                hallucinated_claims=0,
                total_credit=1.0,
                verified_precision=1.0,
                rejection_rate=0.0,
                hallucination_rate=0.0,
            )

        # Even bypassing validators via model_construct(), serialization MUST fail closed
        bypassed_node = EvidenceGraphNode.model_construct(
            claim_id="raw-agent-claim",
            topic_id=pub_topic,
            agent_id=pub_agent,
            cohort=pub_cohort,
            statement="ok",
            claim_fingerprint=zero_hash,
            is_novel=True,
            credit_awarded=1.0,
            cited_receipt_ids=(zero_hash,),
            cited_urls=("https://example.com/secret/unreviewed",),
            cited_url_sha256s=(),
            snippet_sha256s=(zero_hash,),
            submitted_ts_ms=1,
        )
        with pytest.raises(ValueError, match="projected public identifier"):
            bypassed_node.model_dump()
        with pytest.raises(ValueError, match="projected public identifier"):
            bypassed_node.model_dump_json()

        bypassed_url_node = EvidenceGraphNode.model_construct(
            claim_id=pub_claim,
            topic_id=pub_topic,
            agent_id=pub_agent,
            cohort=pub_cohort,
            statement="ok",
            claim_fingerprint=zero_hash,
            is_novel=True,
            credit_awarded=1.0,
            cited_receipt_ids=(zero_hash,),
            cited_urls=("https://example.com/secret/unreviewed",),
            cited_url_sha256s=(),
            snippet_sha256s=(zero_hash,),
            submitted_ts_ms=1,
        )
        with pytest.raises(ValueError, match="origin-only"):
            bypassed_url_node.model_dump()
        with pytest.raises(ValueError, match="origin-only"):
            bypassed_url_node.model_dump_json()

        bypassed_export = EvidenceGraphExport.model_construct(
            schema_version=1,
            run_id=pub_run,
            receipt_log_head_sha256=zero_hash,
            total_claims=1,
            verified_novel_claims=1,
            duplicate_claims=0,
            rejected_claims=0,
            total_credit=1.0,
            nodes=(bypassed_url_node,),
            verdicts=(),
            agent_stats={},
            cohort_stats={},
            graph_sha256=zero_hash,
        )
        with pytest.raises(ValueError, match="origin-only"):
            bypassed_export.model_dump()
        with pytest.raises(ValueError, match="origin-only"):
            bypassed_export.model_dump_json()
        with pytest.raises(ValueError, match="origin-only"):
            bypassed_export.to_canonical_json()

    def test_direct_public_citation_and_graph_exports_reject_forged_and_untrusted_ids(
        self,
    ) -> None:
        """Direct construction, bypassed serialization, and tampering must fail closed."""
        log, oracle = self._build_fixture()
        receipt = log.record(
            agent_id="agent-trusted",
            url="https://example.com/public/report?key=secret",
            final_url="https://example.com/public/report?key=secret",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=11_000,
            content_type="text/plain",
            body=b"Verified telemetry reading: reactor output 880 MW nominal.",
        )
        snippet = "Verified telemetry reading: reactor output 880 MW nominal."
        trusted_verdict = oracle.submit_claim(
            EvidenceClaim(
                claim_id="claim-trusted-1",
                topic_id="telemetry",
                agent_id="agent-trusted",
                cohort="cohort-trusted",
                statement=snippet,
                citations=(CitationRef.from_receipt(receipt, snippet),),
                submitted_ts_ms=11_001,
            )
        )
        trusted_export = oracle.export_evidence_graph()
        assert trusted_verdict.verified is True
        assert trusted_verdict.verify_provenance()
        assert trusted_export.verify_provenance()
        assert trusted_export.to_canonical_json()

        forged_pub_claim = f"pub:claim:{'a' * 24}"
        forged_pub_run = f"pub:run:{'b' * 24}"
        forged_pub_topic = f"pub:topic:{'c' * 24}"
        forged_pub_agent = f"pub:agent:{'d' * 24}"
        forged_pub_cohort = f"pub:cohort:{'e' * 24}"
        forged_wire_agent = f"agent_{'a' * 24}"
        forged_wire_receipt = f"receipt_{'b' * 24}"
        forged_sha256 = "a" * 64

        # 1. Direct construction MUST fail closed on every public export model. Malformed
        # receipt references are rejected on format; a fully format-valid forgery passes every
        # field check and is rejected ONLY because it lacks trusted projection provenance.
        for bad_receipts, expected_reason in (
            ((forged_sha256,), "trusted projection boundary"),
            ((forged_wire_receipt,), "64-hex"),
            (("raw-secret-receipt-id",), "64-hex"),
        ):
            with pytest.raises(ValidationError, match=expected_reason):
                CitationVerdict(
                    claim_id=forged_pub_claim,
                    run_id=forged_pub_run,
                    topic_id=forged_pub_topic,
                    agent_id=forged_pub_agent,
                    cohort=forged_pub_cohort,
                    accepted=True,
                    quote_verified=True,
                    claim_verified=True,
                    verified=True,
                    status=CitationStatus.VERIFIED_NOVEL,
                    is_novel=True,
                    credit_awarded=1.0,
                    claim_fingerprint=forged_sha256,
                    verified_receipt_ids=bad_receipts,
                    reason="forged",
                )

        with pytest.raises(ValidationError, match="projected public identifier"):
            CitationVerdict(
                claim_id=forged_pub_claim,
                run_id=forged_pub_run,
                topic_id=forged_pub_topic,
                agent_id=forged_wire_agent,
                cohort=forged_pub_cohort,
                accepted=True,
                quote_verified=True,
                claim_verified=True,
                verified=True,
                status=CitationStatus.VERIFIED_NOVEL,
                is_novel=True,
                credit_awarded=1.0,
                claim_fingerprint=forged_sha256,
                verified_receipt_ids=(forged_sha256,),
                reason="forged",
            )

        for bad_receipts, bad_snippets, expected_reason in (
            ((forged_sha256,), (forged_sha256,), "trusted projection boundary"),
            ((forged_wire_receipt,), (forged_sha256,), "cited_receipt_ids"),
            ((forged_sha256,), ("arbitrary-snippet-hash",), "snippet_sha256s"),
            (("raw-secret-receipt",), (forged_sha256,), "cited_receipt_ids"),
        ):
            with pytest.raises(ValidationError, match=expected_reason):
                EvidenceGraphNode(
                    claim_id=forged_pub_claim,
                    topic_id=forged_pub_topic,
                    agent_id=forged_pub_agent,
                    cohort=forged_pub_cohort,
                    statement="forged statement",
                    claim_fingerprint=forged_sha256,
                    is_novel=True,
                    credit_awarded=1.0,
                    cited_receipt_ids=bad_receipts,
                    cited_urls=("https://example.com",),
                    cited_url_sha256s=(forged_sha256,),
                    snippet_sha256s=bad_snippets,
                    submitted_ts_ms=1,
                )

        with pytest.raises(ValidationError, match="trusted projection boundary"):
            AgentCitationStats(
                agent_id=forged_pub_agent,
                cohort=forged_pub_cohort,
                submitted_claims=1,
                quote_verified_claims=1,
                verified_claims=1,
                novel_claims=1,
                duplicate_claims=0,
                rejected_claims=0,
                hallucinated_claims=0,
                total_credit=1.0,
                verified_precision=1.0,
                rejection_rate=0.0,
                hallucination_rate=0.0,
            )

        with pytest.raises(ValidationError, match="trusted projection boundary"):
            CohortCitationStats(
                cohort=forged_pub_cohort,
                agent_count=1,
                submitted_claims=1,
                quote_verified_claims=1,
                verified_claims=1,
                novel_claims=1,
                duplicate_claims=0,
                rejected_claims=0,
                hallucinated_claims=0,
                total_credit=1.0,
                verified_precision=1.0,
                rejection_rate=0.0,
                hallucination_rate=0.0,
            )

        # Wire payloads are not a projection boundary either: re-validating the genuine export's
        # own dict or JSON, values untouched, fails closed because no seal travels on the wire.
        with pytest.raises(ValidationError, match="trusted projection boundary"):
            EvidenceGraphExport.model_validate_json(trusted_export.model_dump_json())
        with pytest.raises(ValidationError, match="trusted projection boundary"):
            CitationVerdict.model_validate(trusted_verdict.model_dump())
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            CitationVerdict.model_validate(
                {**trusted_verdict.model_dump(), "_provenance_seal": "forged-seal"}
            )

        # Even passing legitimately oracle-produced nodes/verdicts into direct EvidenceGraphExport()
        # MUST fail closed because the root export was not produced by the trusted projection boundary.
        with pytest.raises(ValidationError, match="trusted projection boundary"):
            EvidenceGraphExport(
                schema_version=1,
                run_id=trusted_export.run_id,
                receipt_log_head_sha256=trusted_export.receipt_log_head_sha256,
                total_claims=trusted_export.total_claims,
                verified_novel_claims=trusted_export.verified_novel_claims,
                duplicate_claims=trusted_export.duplicate_claims,
                rejected_claims=trusted_export.rejected_claims,
                total_credit=trusted_export.total_credit,
                nodes=trusted_export.nodes,
                verdicts=trusted_export.verdicts,
                agent_stats=trusted_export.agent_stats,
                cohort_stats=trusted_export.cohort_stats,
                graph_sha256=trusted_export.graph_sha256,
            )

        # 2. model_construct() with format-valid forged IDs or arbitrary receipt/snippet strings
        # MUST fail closed at serialization boundaries (including nested graph exports).
        forged_verdict = CitationVerdict.model_construct(
            claim_id=forged_pub_claim,
            run_id=forged_pub_run,
            topic_id=forged_pub_topic,
            agent_id=forged_pub_agent,
            cohort=forged_pub_cohort,
            accepted=True,
            quote_verified=True,
            claim_verified=True,
            verified=True,
            status=CitationStatus.VERIFIED_NOVEL,
            is_novel=True,
            credit_awarded=1.0,
            claim_fingerprint=forged_sha256,
            verified_receipt_ids=(forged_sha256,),
            reason="forged",
        )
        with pytest.raises(ValueError, match="lacks trusted projection provenance"):
            forged_verdict.model_dump()
        with pytest.raises(ValueError, match="lacks trusted projection provenance"):
            forged_verdict.model_dump_json()
        with pytest.raises(ProvenanceError, match="lacks trusted projection provenance"):
            forged_verdict.verify_provenance()

        bad_receipt_verdict = CitationVerdict.model_construct(
            claim_id=forged_pub_claim,
            run_id=forged_pub_run,
            topic_id=forged_pub_topic,
            agent_id=forged_pub_agent,
            cohort=forged_pub_cohort,
            accepted=True,
            quote_verified=True,
            claim_verified=True,
            verified=True,
            status=CitationStatus.VERIFIED_NOVEL,
            is_novel=True,
            credit_awarded=1.0,
            claim_fingerprint=forged_sha256,
            verified_receipt_ids=(forged_wire_receipt,),
            reason="forged",
        )
        with pytest.raises(ValueError, match="64-hex"):
            bad_receipt_verdict.model_dump()

        forged_node = EvidenceGraphNode.model_construct(
            claim_id=forged_pub_claim,
            topic_id=forged_pub_topic,
            agent_id=forged_pub_agent,
            cohort=forged_pub_cohort,
            statement="forged",
            claim_fingerprint=forged_sha256,
            is_novel=True,
            credit_awarded=1.0,
            cited_receipt_ids=(forged_sha256,),
            cited_urls=("https://example.com",),
            cited_url_sha256s=(forged_sha256,),
            snippet_sha256s=(forged_sha256,),
            submitted_ts_ms=1,
        )
        with pytest.raises(ValueError, match="lacks trusted projection provenance"):
            forged_node.model_dump()
        with pytest.raises(ValueError, match="lacks trusted projection provenance"):
            forged_node.model_dump_json()

        bad_snippet_node = EvidenceGraphNode.model_construct(
            claim_id=forged_pub_claim,
            topic_id=forged_pub_topic,
            agent_id=forged_pub_agent,
            cohort=forged_pub_cohort,
            statement="forged",
            claim_fingerprint=forged_sha256,
            is_novel=True,
            credit_awarded=1.0,
            cited_receipt_ids=(forged_sha256,),
            cited_urls=("https://example.com",),
            cited_url_sha256s=(forged_sha256,),
            snippet_sha256s=("unrestricted-raw-secret",),
            submitted_ts_ms=1,
        )
        with pytest.raises(ValueError, match="64-hex"):
            bad_snippet_node.model_dump()

        nested_forged_export = EvidenceGraphExport.model_construct(
            schema_version=1,
            run_id=forged_pub_run,
            receipt_log_head_sha256=forged_sha256,
            total_claims=1,
            verified_novel_claims=1,
            duplicate_claims=0,
            rejected_claims=0,
            total_credit=1.0,
            nodes=(forged_node,),
            verdicts=(forged_verdict,),
            agent_stats={},
            cohort_stats={},
            graph_sha256=forged_sha256,
        )
        with pytest.raises(ValueError, match="lacks trusted projection provenance"):
            nested_forged_export.model_dump()
        with pytest.raises(ValueError, match="lacks trusted projection provenance"):
            nested_forged_export.model_dump_json()
        with pytest.raises(ValueError, match="lacks trusted projection provenance"):
            nested_forged_export.to_canonical_json()

        # 3. The trusted boundary exports receipt references and digests taken from the verified
        # receipt and the attested snippet, and an untouched copy keeps its provenance.
        trusted_node = trusted_export.nodes[0]
        assert trusted_verdict.verified_receipt_ids == (receipt.receipt_id,)
        assert trusted_node.cited_receipt_ids == (receipt.receipt_id,)
        assert trusted_node.snippet_sha256s == (compute_snippet_sha256(snippet),)
        assert trusted_export.model_copy().to_canonical_json() == trusted_export.to_canonical_json()

        # 4. Post-projection tampering via model_copy(update=...) MUST fail closed on serialization
        tampered_verdict = trusted_verdict.model_copy(
            update={"verified_receipt_ids": (forged_sha256,)}
        )
        with pytest.raises(ValueError, match="changed after projection"):
            tampered_verdict.model_dump()

        for tampered_field in ("cited_receipt_ids", "snippet_sha256s"):
            tampered_node = trusted_node.model_copy(update={tampered_field: (forged_sha256,)})
            with pytest.raises(ValueError, match="changed after projection"):
                tampered_node.model_dump()
            # Nested: a genuinely sealed root export carrying one altered node fails closed.
            tampered_export = trusted_export.model_copy(update={"nodes": (tampered_node,)})
            for publish in (
                tampered_export.model_dump,
                tampered_export.model_dump_json,
                tampered_export.to_canonical_json,
            ):
                with pytest.raises(ValueError, match="changed after projection"):
                    publish()

        # Nested: a genuinely sealed root export carrying an unsealed forged node or verdict
        # fails closed on the nested item, not merely on the root.
        for nested_update in ({"nodes": (forged_node,)}, {"verdicts": (forged_verdict,)}):
            smuggled_export = trusted_export.model_copy(update=nested_update)
            with pytest.raises(ValueError, match="lacks trusted projection provenance"):
                smuggled_export.to_canonical_json()

        # Nested: swapping in a node that IS genuinely sealed, but by a different oracle run,
        # still fails closed, because the root seal binds the exact nested reports it projected.
        other_log = ProxyReceiptLog("run-other-oracle")
        other_receipt = other_log.record(
            agent_id="agent-other",
            url="https://example.org/other",
            final_url="https://example.org/other",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=12_000,
            content_type="text/plain",
            body=b"Unrelated but genuine source text about harbor traffic.",
        )
        other_oracle = EvidenceGraphOracle(
            run_id="run-other-oracle",
            receipt_log=other_log,
            claim_verifier=_trusted_context_claim_verifier,
        )
        other_snippet = "Unrelated but genuine source text about harbor traffic."
        other_oracle.submit_claim(
            EvidenceClaim(
                claim_id="claim-other-1",
                topic_id="harbor",
                agent_id="agent-other",
                statement=other_snippet,
                citations=(CitationRef.from_receipt(other_receipt, other_snippet),),
            )
        )
        foreign_node = other_oracle.export_evidence_graph().nodes[0]
        assert foreign_node.verify_provenance()
        swapped_export = trusted_export.model_copy(update={"nodes": (foreign_node,)})
        with pytest.raises(ValueError, match="changed after projection"):
            swapped_export.to_canonical_json()


class TestViewportThumbnails:
    """Tests for bounded ViewportThumbnailEvent image structure, dimensions, and URL projection."""

    @pytest.mark.parametrize(
        ("mime_type", "payload", "width", "height"),
        [
            ("image/png", PNG_640X480, 640, 480),
            ("image/jpeg", JPEG_640X480, 640, 480),
            ("image/webp", WEBP_640X480, 640, 480),
            ("image/webp", WEBP_320X240, 320, 240),
            ("image/webp", WEBP_VP8X_VP8L_320X240, 320, 240),
            ("image/webp", WEBP_VP8X_VP8_320X240, 320, 240),
        ],
    )
    def test_valid_png_jpeg_webp_accepted(
        self, mime_type: str, payload: bytes, width: int, height: int
    ) -> None:
        validated = validate_thumbnail_payload(
            payload,
            mime_type=mime_type,
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
        assert validated.mime_type == mime_type
        assert validated.byte_length == len(payload)
        assert validated.width == width
        assert validated.height == height

        event = ViewportThumbnailEvent.from_payload(
            run_id="run-vp-1",
            agent_id="agent-1",
            vm_id="vm-001",
            ts_ms=123456,
            page_url="https://example.com/private/search?q=osint#frag",
            mime_type=mime_type,
            payload=payload,
            width=width,
            height=height,
        )
        assert event.byte_length == len(payload)
        assert event.payload_sha256 == validated.payload_sha256
        assert event.page_url == "https://example.com"
        assert event.page_url_sha256 is not None
        assert event.run_id == project_public_id("run", "run-vp-1")
        assert event.agent_id == project_public_id("agent", "agent-1")
        assert event.vm_id == project_public_id("vm", "vm-001")
        signal = event.to_arena_signal_payload()
        assert signal["signal_type"] == "osint.viewport_thumbnail"
        assert signal["mime_type"] == mime_type
        assert signal["page_url"] == "https://example.com"
        assert "private" not in event.model_dump_json()
        assert "run-vp-1" not in event.model_dump_json()
        assert "agent-1" not in event.model_dump_json()
        assert "vm-001" not in event.model_dump_json()

    def test_truncated_animated_mismatch_and_corrupt_images_rejected(self) -> None:
        # Old header-only / truncated payloads must fail closed
        truncated_png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + b"\x00" * 16
        truncated_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 16
        # Synthetic JPEG stub missing DQT quantization table must fail closed
        no_dqt_jpeg = (
            b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
            b"\xff\xc0\x00\x0b\x08\x00\x10\x00\x10\x01\x01\x11\x00"
            b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00\x00\x3f\x00\xff\xd9"
        )
        truncated_webp = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 16
        # Header-only VP8X without image bitstream chunk
        vp8x_only_data = (
            b"\x00\x00\x00\x00" + (319).to_bytes(3, "little") + (239).to_bytes(3, "little")
        )
        vp8x_only_chunk = b"VP8X" + struct.pack("<I", len(vp8x_only_data)) + vp8x_only_data
        header_only_vp8x = (
            b"RIFF" + struct.pack("<I", 4 + len(vp8x_only_chunk)) + b"WEBP" + vp8x_only_chunk
        )

        # VP8X canvas vs coded-frame dimension mismatch (declares 320x240 canvas, inner is 640x480)
        inner_vp8l_640 = WEBP_640X480[12:]
        vp8x_mismatch = (
            b"RIFF"
            + struct.pack("<I", 4 + len(vp8x_only_chunk) + len(inner_vp8l_640))
            + b"WEBP"
            + vp8x_only_chunk
            + inner_vp8l_640
        )

        # VP8X with coded VP8 frame declaring canvas 640x480 while inner VP8 is 320x240
        vp8x_640_data = (
            b"\x00\x00\x00\x00" + (639).to_bytes(3, "little") + (479).to_bytes(3, "little")
        )
        vp8x_640_chunk = b"VP8X" + struct.pack("<I", 10) + vp8x_640_data
        inner_vp8_320 = WEBP_320X240[12:]
        vp8x_vp8_mismatch = (
            b"RIFF"
            + struct.pack("<I", 4 + len(vp8x_640_chunk) + len(inner_vp8_320))
            + b"WEBP"
            + vp8x_640_chunk
            + inner_vp8_320
        )

        # Animated WebP: VP8X animation flag (0x02) set
        vp8x_anim_flag_data = (
            b"\x02\x00\x00\x00" + (319).to_bytes(3, "little") + (239).to_bytes(3, "little")
        )
        vp8x_anim_chunk = b"VP8X" + struct.pack("<I", 10) + vp8x_anim_flag_data
        animated_flag_webp = (
            b"RIFF"
            + struct.pack("<I", 4 + len(vp8x_anim_chunk) + len(inner_vp8_320))
            + b"WEBP"
            + vp8x_anim_chunk
            + inner_vp8_320
        )

        # Animated WebP: VP8X without animation flag + bare ANMF chunk (previously fooled parser)
        anmf_chunk = b"ANMF" + struct.pack("<I", 16) + (b"\x00" * 16)
        bare_anmf_webp = (
            b"RIFF"
            + struct.pack("<I", 4 + len(vp8x_only_chunk) + len(anmf_chunk))
            + b"WEBP"
            + vp8x_only_chunk
            + anmf_chunk
        )

        # Invalid VP8 sync bytes
        bad_sync_vp8_payload = b"\x10\x00\x00\x00\x00\x00" + struct.pack("<HH", 320, 240)
        bad_sync_vp8_chunk = (
            b"VP8 " + struct.pack("<I", len(bad_sync_vp8_payload)) + bad_sync_vp8_payload
        )
        bad_sync_vp8 = (
            b"RIFF" + struct.pack("<I", 4 + len(bad_sync_vp8_chunk)) + b"WEBP" + bad_sync_vp8_chunk
        )

        # PNG with corrupted CRC
        bad_crc_png = PNG_640X480[:-1] + bytes([PNG_640X480[-1] ^ 0xFF])

        # Animated PNG (APNG) chunks (acTL, fcTL, fdAT) with valid CRCs must fail closed
        def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

        base_ihdr = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 16, 8, 0, 0, 0, 0))
        base_idat = _png_chunk(b"IDAT", zlib.compress(b"\x00" * (17 * 16)))
        base_iend = _png_chunk(b"IEND", b"")
        apng_actl = (
            b"\x89PNG\r\n\x1a\n"
            + base_ihdr
            + _png_chunk(b"acTL", struct.pack(">II", 2, 0))
            + base_idat
            + base_iend
        )
        apng_fctl = (
            b"\x89PNG\r\n\x1a\n"
            + base_ihdr
            + _png_chunk(b"fcTL", b"\x00" * 26)
            + base_idat
            + base_iend
        )
        apng_fdat = (
            b"\x89PNG\r\n\x1a\n"
            + base_ihdr
            + base_idat
            + _png_chunk(b"fdAT", struct.pack(">I", 1) + b"\x00" * 8)
            + base_iend
        )

        with pytest.raises(ViewportValidationError):
            validate_thumbnail_payload(truncated_png, mime_type="image/png")
        with pytest.raises(ViewportValidationError):
            validate_thumbnail_payload(truncated_jpeg, mime_type="image/jpeg")
        with pytest.raises(ViewportValidationError, match="DQT"):
            validate_thumbnail_payload(no_dqt_jpeg, mime_type="image/jpeg")
        with pytest.raises(ViewportValidationError):
            validate_thumbnail_payload(truncated_webp, mime_type="image/webp")
        with pytest.raises(ViewportValidationError):
            validate_thumbnail_payload(header_only_vp8x, mime_type="image/webp")
        with pytest.raises(ViewportValidationError, match="do not match coded frame"):
            validate_thumbnail_payload(vp8x_mismatch, mime_type="image/webp")
        with pytest.raises(ViewportValidationError, match="do not match coded frame"):
            validate_thumbnail_payload(vp8x_vp8_mismatch, mime_type="image/webp")
        with pytest.raises(ViewportValidationError, match="animated WebP"):
            validate_thumbnail_payload(animated_flag_webp, mime_type="image/webp")
        with pytest.raises(ViewportValidationError, match="animated WebP"):
            validate_thumbnail_payload(bare_anmf_webp, mime_type="image/webp")
        with pytest.raises(ViewportValidationError, match="VP8 keyframe header"):
            validate_thumbnail_payload(bad_sync_vp8, mime_type="image/webp")
        with pytest.raises(ViewportValidationError, match="CRC"):
            validate_thumbnail_payload(bad_crc_png, mime_type="image/png")
        for apng_payload in (apng_actl, apng_fctl, apng_fdat):
            with pytest.raises(ViewportValidationError, match="animated PNG"):
                validate_thumbnail_payload(apng_payload, mime_type="image/png")
            with pytest.raises(ViewportValidationError, match="animated PNG"):
                ViewportThumbnailEvent.from_payload(
                    run_id="run-apng",
                    agent_id="agent-apng",
                    vm_id="vm-apng",
                    ts_ms=1,
                    page_url="https://example.com",
                    mime_type="image/png",
                    payload=apng_payload,
                    width=16,
                    height=16,
                )

    def test_magic_byte_mismatch_and_unsupported_mime_rejected(self) -> None:
        with pytest.raises(ViewportValidationError, match="magic header bytes"):
            validate_thumbnail_payload(PNG_640X480, mime_type="image/jpeg")
        with pytest.raises(ViewportValidationError, match="magic header bytes"):
            validate_thumbnail_payload(JPEG_640X480, mime_type="image/webp")
        with pytest.raises(ViewportValidationError, match="magic header bytes"):
            validate_thumbnail_payload(b"RIFF\x00\x00\x00\x00AVI ", mime_type="image/webp")
        with pytest.raises(ViewportValidationError, match="unsupported thumbnail MIME"):
            validate_thumbnail_payload(b"<svg/>", mime_type="image/svg+xml")
        with pytest.raises(ViewportValidationError, match="SHA-256 mismatch"):
            validate_thumbnail_payload(PNG_640X480, mime_type="image/png", expected_sha256="0" * 64)

    def test_dimension_mismatch_oversized_caps_bool_dims_and_b64_bound_rejected(self) -> None:
        # Intrinsic dimensions exceeding 640x480 rejected
        oversized_dim_png = _make_png(641, 480)
        with pytest.raises(ViewportValidationError, match="intrinsic width"):
            validate_thumbnail_payload(oversized_dim_png, mime_type="image/png")

        oversized_h_jpeg = JPEG_640X482
        with pytest.raises(ViewportValidationError, match="intrinsic height"):
            validate_thumbnail_payload(oversized_h_jpeg, mime_type="image/jpeg")

        # Declared vs intrinsic dimension mismatch rejected in both factory and direct constructor
        with pytest.raises(ViewportValidationError, match="do not match intrinsic"):
            ViewportThumbnailEvent.from_payload(
                run_id="run-vp-1",
                agent_id="agent-1",
                vm_id="vm-001",
                ts_ms=1,
                page_url="https://example.com/",
                mime_type="image/png",
                payload=PNG_640X480,
                width=320,
                height=240,
            )

        with pytest.raises(ValidationError):
            ViewportThumbnailEvent(
                run_id=project_public_id("run", "run-vp-1"),
                agent_id=project_public_id("agent", "agent-1"),
                vm_id=project_public_id("vm", "vm-001"),
                ts_ms=1,
                page_url="https://example.com",
                mime_type="image/webp",
                width=640,
                height=480,
                byte_length=len(WEBP_320X240),
                payload_sha256=hashlib.sha256(WEBP_320X240).hexdigest(),
                payload_b64=base64.b64encode(WEBP_320X240).decode("ascii"),
            )

        # Callers cannot raise max_bytes above 65536
        with pytest.raises(ViewportValidationError, match="max_bytes"):
            validate_thumbnail_payload(
                PNG_640X480,
                mime_type="image/png",
                max_bytes=DEFAULT_MAX_THUMBNAIL_BYTES + 1,
            )
        with pytest.raises(ViewportValidationError, match="max_bytes"):
            ViewportThumbnailEvent.from_payload(
                run_id="run-vp-1",
                agent_id="agent-1",
                vm_id="vm-001",
                ts_ms=1,
                page_url="https://example.com/",
                mime_type="image/png",
                payload=PNG_640X480,
                width=640,
                height=480,
                max_bytes=DEFAULT_MAX_THUMBNAIL_BYTES + 1,
            )

        # Oversized payload rejected
        oversized_png = PNG_640X480 + b"\x00" * DEFAULT_MAX_THUMBNAIL_BYTES
        with pytest.raises(ViewportValidationError, match="exceeds cap"):
            validate_thumbnail_payload(oversized_png, mime_type="image/png")

        # Oversized base64 string rejected BEFORE decoding
        huge_b64 = "A" * (MAX_THUMBNAIL_B64_LENGTH + 4)
        with pytest.raises(ValidationError):
            ViewportThumbnailEvent.model_validate(
                {
                    "run_id": project_public_id("run", "run-vp-1"),
                    "agent_id": project_public_id("agent", "agent-1"),
                    "vm_id": project_public_id("vm", "vm-001"),
                    "ts_ms": 1,
                    "page_url": "https://example.com",
                    "mime_type": "image/png",
                    "width": 640,
                    "height": 480,
                    "byte_length": len(PNG_640X480),
                    "payload_sha256": hashlib.sha256(PNG_640X480).hexdigest(),
                    "payload_b64": huge_b64,
                }
            )

        # Booleans rejected for integer dimension/length/timestamp fields
        for bool_field in ("width", "height", "byte_length", "ts_ms"):
            data: dict[str, object] = {
                "run_id": project_public_id("run", "run-vp-1"),
                "agent_id": project_public_id("agent", "agent-1"),
                "vm_id": project_public_id("vm", "vm-001"),
                "ts_ms": 1,
                "page_url": "https://example.com",
                "mime_type": "image/png",
                "width": 1,
                "height": 1,
                "byte_length": len(_make_png(1, 1)),
                "payload_sha256": hashlib.sha256(_make_png(1, 1)).hexdigest(),
                "payload_b64": base64.b64encode(_make_png(1, 1)).decode("ascii"),
            }
            data[bool_field] = True
            with pytest.raises(ValidationError):
                ViewportThumbnailEvent.model_validate(data)

    def test_origin_url_and_public_id_projection_enforced_on_all_viewport_paths(self) -> None:
        secret_url = (
            "https://example.com/tenants/secret-client-42/view"
            "?q=maritime&api_key=live12345&token=xyz987#frag"
        )
        assert has_url_secrets(secret_url) is True

        # Single strict projection strips ALL path segments, query parameters, AND fragments
        projected = sanitize_url(secret_url, reject_query_secrets=False)
        assert projected == "https://example.com"
        assert "secret-client-42" not in projected
        assert "live12345" not in projected
        assert "xyz987" not in projected
        assert "q=maritime" not in projected
        assert "#" not in projected
        assert "?" not in projected
        assert has_url_secrets(projected) is False

        # Non-default port preserved on origin-only projection
        assert (
            sanitize_url("https://example.com:8443/private/path?x=1#y")
            == "https://example.com:8443"
        )

        # Strict rejection mode raises on unredacted query secrets or non-origin paths
        with pytest.raises(ViewportValidationError, match="unredacted secret"):
            sanitize_url(secret_url, reject_query_secrets=True)
        with pytest.raises(ViewportValidationError, match="origin-only"):
            sanitize_url("https://example.com/private/path", reject_non_origin=True)

        # Userinfo always fails closed
        with pytest.raises(ViewportValidationError, match="userinfo is forbidden"):
            sanitize_url("https://alice:hunter2@example.com/path", reject_query_secrets=False)

        # from_payload projects URL to origin-only and IDs to pub:<kind>:<24-hex>
        ev = ViewportThumbnailEvent.from_payload(
            run_id="run-secret-vp-2",
            agent_id="agent-secret-99",
            vm_id="vm-internal-host-002",
            ts_ms=10,
            page_url=secret_url,
            mime_type="image/webp",
            payload=WEBP_320X240,
            width=320,
            height=240,
        )
        assert ev.page_url == "https://example.com"
        assert ev.run_id == project_public_id("run", "run-secret-vp-2")
        assert ev.agent_id == project_public_id("agent", "agent-secret-99")
        assert ev.vm_id == project_public_id("vm", "vm-internal-host-002")
        dumped_json = ev.model_dump_json()
        assert "secret-client-42" not in dumped_json
        assert "run-secret-vp-2" not in dumped_json
        assert "agent-secret-99" not in dumped_json
        assert "vm-internal-host-002" not in dumped_json

        with pytest.raises(ViewportValidationError, match="unredacted secret"):
            ViewportThumbnailEvent.from_payload(
                run_id="run-vp-2",
                agent_id="agent-1",
                vm_id="vm-002",
                ts_ms=10,
                page_url=secret_url,
                mime_type="image/webp",
                payload=WEBP_320X240,
                width=320,
                height=240,
                redact_query_secrets=False,
            )

        # Direct construction / model_validate rejects raw path segments, queries, fragments, and raw IDs
        pub_run = project_public_id("run", "run-vp-2")
        pub_agent = project_public_id("agent", "agent-1")
        pub_vm = project_public_id("vm", "vm-002")
        for raw_url in (
            secret_url,
            "https://example.com/arbitrary/path",
            "https://example.com/view#raw-fragment",
            "https://example.com/view?unreviewed=1",
            "https://user:pass@example.com/view",
            "file:///etc/passwd",
        ):
            with pytest.raises(ValidationError):
                ViewportThumbnailEvent.model_validate(
                    {
                        "run_id": pub_run,
                        "agent_id": pub_agent,
                        "vm_id": pub_vm,
                        "ts_ms": 10,
                        "page_url": raw_url,
                        "mime_type": "image/webp",
                        "width": 320,
                        "height": 240,
                        "byte_length": len(WEBP_320X240),
                        "payload_sha256": hashlib.sha256(WEBP_320X240).hexdigest(),
                        "payload_b64": base64.b64encode(WEBP_320X240).decode("ascii"),
                    }
                )

        # Direct construction with raw agent-supplied identifiers rejected fail-closed
        for bad_id_field, bad_val in (
            ("run_id", "raw-run-id"),
            ("agent_id", "raw-agent-id"),
            ("vm_id", "raw-vm-id"),
        ):
            payload_dict: dict[str, object] = {
                "run_id": pub_run,
                "agent_id": pub_agent,
                "vm_id": pub_vm,
                "ts_ms": 10,
                "page_url": "https://example.com",
                "mime_type": "image/webp",
                "width": 320,
                "height": 240,
                "byte_length": len(WEBP_320X240),
                "payload_sha256": hashlib.sha256(WEBP_320X240).hexdigest(),
                "payload_b64": base64.b64encode(WEBP_320X240).decode("ascii"),
            }
            payload_dict[bad_id_field] = bad_val
            with pytest.raises(ValidationError):
                ViewportThumbnailEvent.model_validate(payload_dict)

        # Even bypassing validators via model_construct(), model_dump/model_dump_json/signal fail closed
        bypassed_path_event = ViewportThumbnailEvent.model_construct(
            run_id=pub_run,
            agent_id=pub_agent,
            vm_id=pub_vm,
            ts_ms=10,
            page_url="https://example.com/secret/unreviewed/path",
            page_url_sha256=None,
            mime_type="image/webp",
            width=320,
            height=240,
            byte_length=len(WEBP_320X240),
            payload_sha256=hashlib.sha256(WEBP_320X240).hexdigest(),
            payload_b64=base64.b64encode(WEBP_320X240).decode("ascii"),
            receipt_id=None,
        )
        with pytest.raises(ValueError, match="origin-only"):
            bypassed_path_event.model_dump()
        with pytest.raises(ValueError, match="origin-only"):
            bypassed_path_event.model_dump_json()
        with pytest.raises(ValueError, match="origin-only"):
            bypassed_path_event.to_arena_signal_payload()

        bypassed_id_event = ViewportThumbnailEvent.model_construct(
            run_id=pub_run,
            agent_id="raw-unprojected-agent",
            vm_id=pub_vm,
            ts_ms=10,
            page_url="https://example.com",
            page_url_sha256=None,
            mime_type="image/webp",
            width=320,
            height=240,
            byte_length=len(WEBP_320X240),
            payload_sha256=hashlib.sha256(WEBP_320X240).hexdigest(),
            payload_b64=base64.b64encode(WEBP_320X240).decode("ascii"),
            receipt_id=None,
        )
        with pytest.raises(ValueError, match="projected public identifier"):
            bypassed_id_event.model_dump()
        with pytest.raises(ValueError, match="projected public identifier"):
            bypassed_id_event.model_dump_json()
        with pytest.raises(ValueError, match="projected public identifier"):
            bypassed_id_event.to_arena_signal_payload()

    def test_viewport_export_requires_trusted_provenance_and_verified_receipt(self) -> None:
        """Direct construction with forged format-valid IDs and unverified receipts must fail closed."""
        forged_run = f"pub:run:{'1' * 24}"
        forged_agent = f"pub:agent:{'2' * 24}"
        forged_vm = f"pub:vm:{'3' * 24}"
        forged_wire_agent = f"agent_{'4' * 24}"
        forged_receipt = "f" * 64
        payload_hash = hashlib.sha256(WEBP_320X240).hexdigest()
        payload_b64 = base64.b64encode(WEBP_320X240).decode("ascii")

        # 1. Direct construction with format-valid forged IDs passes every field and image
        # check, and MUST fail closed purely for lacking trusted projection provenance.
        with pytest.raises(ValidationError, match="trusted projection boundary"):
            ViewportThumbnailEvent(
                run_id=forged_run,
                agent_id=forged_agent,
                vm_id=forged_vm,
                ts_ms=10,
                page_url="https://example.com",
                mime_type="image/webp",
                width=320,
                height=240,
                byte_length=len(WEBP_320X240),
                payload_sha256=payload_hash,
                payload_b64=payload_b64,
                receipt_id=forged_receipt,
            )

        with pytest.raises(ValidationError, match="projected public identifier"):
            ViewportThumbnailEvent.model_validate(
                {
                    "run_id": forged_run,
                    "agent_id": forged_wire_agent,
                    "vm_id": forged_vm,
                    "ts_ms": 10,
                    "page_url": "https://example.com",
                    "mime_type": "image/webp",
                    "width": 320,
                    "height": 240,
                    "byte_length": len(WEBP_320X240),
                    "payload_sha256": payload_hash,
                    "payload_b64": payload_b64,
                }
            )

        # 2. model_construct() with format-valid forged IDs MUST fail closed on serialization
        forged_event = ViewportThumbnailEvent.model_construct(
            run_id=forged_run,
            agent_id=forged_agent,
            vm_id=forged_vm,
            ts_ms=10,
            page_url="https://example.com",
            page_url_sha256=None,
            mime_type="image/webp",
            width=320,
            height=240,
            byte_length=len(WEBP_320X240),
            payload_sha256=payload_hash,
            payload_b64=payload_b64,
            receipt_id=forged_receipt,
        )
        with pytest.raises(ValueError, match="lacks trusted projection provenance"):
            forged_event.model_dump()
        with pytest.raises(ValueError, match="lacks trusted projection provenance"):
            forged_event.model_dump_json()
        with pytest.raises(ValueError, match="lacks trusted projection provenance"):
            forged_event.to_arena_signal_payload()
        with pytest.raises(ProvenanceError, match="lacks trusted projection provenance"):
            forged_event.verify_provenance()

        # 3. from_payload() rejects unverified/arbitrary receipt_id and cross-run/cross-agent receipts
        with pytest.raises(ViewportValidationError, match="verified ProxyReceiptLog"):
            ViewportThumbnailEvent.from_payload(
                run_id="run-vp-prov",
                agent_id="agent-vp-prov",
                vm_id="vm-vp-prov",
                ts_ms=20,
                page_url="https://example.com/private",
                mime_type="image/webp",
                payload=WEBP_320X240,
                width=320,
                height=240,
                receipt_id=forged_receipt,
            )

        log = ProxyReceiptLog("run-vp-prov")
        receipt = log.record(
            agent_id="agent-vp-prov",
            url="https://example.com/private",
            final_url="https://example.com/private",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=20,
            content_type="text/plain",
            body=b"viewport source body",
        )

        # Cross-agent receipt binding rejected
        with pytest.raises(ViewportValidationError, match="does not match"):
            ViewportThumbnailEvent.from_payload(
                run_id="run-vp-prov",
                agent_id="agent-other",
                vm_id="vm-vp-prov",
                ts_ms=20,
                page_url="https://example.com/private",
                mime_type="image/webp",
                payload=WEBP_320X240,
                width=320,
                height=240,
                receipt_id=receipt.receipt_id,
                receipt_log=log,
            )

        # Unknown receipt_id rejected even with a real log
        with pytest.raises(ViewportValidationError, match="not found"):
            ViewportThumbnailEvent.from_payload(
                run_id="run-vp-prov",
                agent_id="agent-vp-prov",
                vm_id="vm-vp-prov",
                ts_ms=20,
                page_url="https://example.com/private",
                mime_type="image/webp",
                payload=WEBP_320X240,
                width=320,
                height=240,
                receipt_id=forged_receipt,
                receipt_log=log,
            )

        # Trusted projection boundary with verified receipt succeeds cleanly
        trusted_event = ViewportThumbnailEvent.from_payload(
            run_id="run-vp-prov",
            agent_id="agent-vp-prov",
            vm_id="vm-vp-prov",
            ts_ms=20,
            page_url="https://example.com/private",
            mime_type="image/webp",
            payload=WEBP_320X240,
            width=320,
            height=240,
            receipt_id=receipt.receipt_id,
            receipt_log=log,
        )
        assert trusted_event.receipt_id == receipt.receipt_id
        assert trusted_event.verify_provenance()
        signal = trusted_event.to_arena_signal_payload()
        assert signal["receipt_id"] == receipt.receipt_id
        assert signal["agent_id"] == project_public_id("agent", "agent-vp-prov")
        assert trusted_event.model_copy().model_dump() == trusted_event.model_dump()

        # A tampered receipt log cannot lend its receipt IDs to a viewport export
        log._text_by_id[receipt.receipt_id] = "rewritten source body"
        with pytest.raises(ViewportValidationError, match="hash-chain verification failed"):
            ViewportThumbnailEvent.from_payload(
                run_id="run-vp-prov",
                agent_id="agent-vp-prov",
                vm_id="vm-vp-prov",
                ts_ms=20,
                page_url="https://example.com/private",
                mime_type="image/webp",
                payload=WEBP_320X240,
                width=320,
                height=240,
                receipt_id=receipt.receipt_id,
                receipt_log=log,
            )

        # The wire format carries no seal: re-validating the genuine event's own dump fails closed
        with pytest.raises(ValidationError, match="trusted projection boundary"):
            ViewportThumbnailEvent.model_validate(trusted_event.model_dump())
        with pytest.raises(ValidationError, match="trusted projection boundary"):
            ViewportThumbnailEvent.model_validate_json(trusted_event.model_dump_json())

        # Post-projection tampering via model_copy(update=...) MUST fail closed on serialization
        for tampered_update in ({"agent_id": forged_agent}, {"receipt_id": forged_receipt}):
            tampered_event = trusted_event.model_copy(update=tampered_update)
            with pytest.raises(ValueError, match="changed after projection"):
                tampered_event.model_dump()
            with pytest.raises(ValueError, match="changed after projection"):
                tampered_event.to_arena_signal_payload()
