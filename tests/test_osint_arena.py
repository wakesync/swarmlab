"""Unit, property, and adversarial security tests for Arena #4 OSINT Swarm Core."""

from __future__ import annotations

import base64
import hashlib
import http.server
import ipaddress
import json
import threading
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from swarmlab.adapters.osint import (
    DEFAULT_MAX_THUMBNAIL_BYTES,
    GENESIS_CHAIN_SHA256,
    REDACTED_VALUE,
    CitationRef,
    CitationStatus,
    EgressBudgetExceeded,
    EgressPolicy,
    EgressPolicyViolation,
    EgressResponseTooLarge,
    EgressTransportError,
    EvidenceClaim,
    EvidenceGraphOracle,
    PinnedHttpTransport,
    ProxyReceiptLog,
    ReceiptLogTamperedError,
    SafeEgressClient,
    TransportRequest,
    TransportResponse,
    ViewportThumbnailEvent,
    ViewportValidationError,
    compute_snippet_sha256,
    has_url_secrets,
    is_ip_allowed,
    sanitize_url,
    validate_thumbnail_payload,
    validate_url,
)

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + b"\x00" * 16
JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 16
WEBP_BYTES = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 16


def _public_resolver(hostname: str, _port: int) -> tuple[str, ...]:
    mapping: dict[str, tuple[str, ...]] = {
        "example.com": ("93.184.216.34",),
        "docs.example.com": ("93.184.216.35",),
        "news.trusted.org": ("1.1.1.1",),
        "ipv6.example.com": ("2606:2800:220:1:248:1893:25c8:1946",),
        "mixed.evil.com": ("93.184.216.34", "10.77.0.10"),
        "mixed-loopback.evil.com": ("93.184.216.34", "127.0.0.1"),
        "mixed-v6mapped.evil.com": ("93.184.216.34", "::ffff:169.254.169.254"),
        "empty.evil.com": (),
    }
    return mapping.get(hostname, ("93.184.216.34",))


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

    def test_domain_allowlist_enforced(self) -> None:
        policy = EgressPolicy(allowed_domains=("example.com", "*.trusted.org"))
        assert validate_url("https://example.com/a", policy).hostname == "example.com"
        assert validate_url("https://news.trusted.org/b", policy).hostname == "news.trusted.org"
        with pytest.raises(EgressPolicyViolation):
            validate_url("https://untrusted.org/c", policy)
        with pytest.raises(EgressPolicyViolation):
            validate_url("https://notexample.com/d", policy)


class TestSafeEgressClientAndReceipts:
    """Offline tests for SafeEgressClient DNS pinning, redirects, budgets, and receipt chain."""

    def test_mixed_dns_and_empty_dns_fail_closed(self) -> None:
        log = ProxyReceiptLog("run-dns-1")
        called = False

        def transport(_req: TransportRequest) -> TransportResponse:
            nonlocal called
            called = True
            return TransportResponse(status_code=200, headers=(), body=b"ok")

        client = SafeEgressClient(
            receipt_log=log,
            resolver=_public_resolver,
            transport=transport,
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
            transport=lambda _req: TransportResponse(200, (), b"ok"),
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

        def transport(req: TransportRequest) -> TransportResponse:
            captured.append(req)
            return TransportResponse(
                status_code=200,
                headers=(("Content-Type", "text/plain; charset=utf-8"),),
                body=b"verified public document body",
            )

        client = SafeEgressClient(
            receipt_log=log,
            resolver=rebinding_resolver,
            transport=transport,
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
        assert log.verify_integrity() is True

    def test_redirect_to_localhost_and_metadata_blocked(self) -> None:
        log = ProxyReceiptLog("run-redir-block")

        def make_transport(location: str):
            def _transport(_req: TransportRequest) -> TransportResponse:
                return TransportResponse(
                    status_code=302,
                    headers=(("Location", location),),
                    body=b"",
                )

            return _transport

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

    def test_valid_redirect_chain_and_cap_enforced(self) -> None:
        log = ProxyReceiptLog("run-redir-ok")

        def transport(req: TransportRequest) -> TransportResponse:
            if req.url == "https://example.com/old":
                return TransportResponse(
                    status_code=301,
                    headers=(("Location", "https://docs.example.com/new"),),
                    body=b"",
                )
            if req.url == "https://docs.example.com/new":
                return TransportResponse(
                    status_code=200,
                    headers=(("Content-Type", "text/html; charset=utf-8"),),
                    body=b"<p>Final OSINT evidence</p>",
                )
            return TransportResponse(
                status_code=302,
                headers=(("Location", "/loop"),),
                body=b"",
            )

        client = SafeEgressClient(
            policy=EgressPolicy(max_redirects=2),
            receipt_log=log,
            resolver=_public_resolver,
            transport=transport,
            clock_ms=lambda: 1_700_000_001_000,
        )
        res = client.fetch("https://example.com/old", agent_id="agent-1")
        assert res.receipt.url == "https://example.com/old"
        assert res.receipt.final_url == "https://docs.example.com/new"
        assert res.receipt.resolved_ip == "93.184.216.35"
        assert res.redirect_chain == ("https://example.com/old", "https://docs.example.com/new")

        # Redirect loop exceeds max_redirects=2
        with pytest.raises(EgressPolicyViolation, match="redirect limit exceeded"):
            client.fetch("https://example.com/loop", agent_id="agent-1")

    def test_redirect_missing_location_fails_closed(self) -> None:
        log = ProxyReceiptLog("run-redir-noloc")
        client = SafeEgressClient(
            receipt_log=log,
            resolver=_public_resolver,
            transport=lambda _req: TransportResponse(302, (), b""),
        )
        with pytest.raises(EgressPolicyViolation, match="missing Location"):
            client.fetch("https://example.com/bad302", agent_id="agent-1")

    def test_per_domain_and_per_run_budgets(self) -> None:
        log = ProxyReceiptLog("run-budget")
        policy = EgressPolicy(max_requests_per_run=3, max_requests_per_domain=2)
        client = SafeEgressClient(
            policy=policy,
            receipt_log=log,
            resolver=_public_resolver,
            transport=lambda _req: TransportResponse(200, (("Content-Type", "text/plain"),), b"ok"),
            clock_ms=lambda: 1_700_000_002_000,
        )

        client.fetch("https://example.com/1", agent_id="agent-1")
        client.fetch("https://example.com/2", agent_id="agent-1")
        with pytest.raises(EgressBudgetExceeded, match="domain request budget"):
            client.fetch("https://example.com/3", agent_id="agent-1")

        # Another domain still allowed for the 3rd total request
        client.fetch("https://news.trusted.org/1", agent_id="agent-1")
        with pytest.raises(EgressBudgetExceeded, match="run request budget"):
            client.fetch("https://docs.example.com/1", agent_id="agent-1")

        assert client.total_requests == 3
        assert client.domain_request_count("example.com") == 2

    def test_oversized_response_rejected(self) -> None:
        log = ProxyReceiptLog("run-oversize")
        policy = EgressPolicy(max_response_bytes=32)
        client = SafeEgressClient(
            policy=policy,
            receipt_log=log,
            resolver=_public_resolver,
            transport=lambda _req: TransportResponse(200, (), b"x" * 33),
        )
        with pytest.raises(EgressResponseTooLarge):
            client.fetch("https://example.com/huge", agent_id="agent-1")
        assert len(log) == 0

    def test_pinned_http_transport_streams_and_aborts_oversized_body(self) -> None:
        """Exercise real stdlib HTTPConnection chunked read limit on an ephemeral local server."""
        body_payload = b"A" * 2048

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/small":
                    data = b"hello-stream"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                # Chunked transfer without Content-Length to test incremental read cap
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
                deadline_monotonic=1e18,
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
                deadline_monotonic=1e18,
                max_response_bytes=128,
                chunk_size_bytes=64,
            )
            with pytest.raises(EgressResponseTooLarge):
                transport(big_req)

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
        finally:
            server.shutdown()
            server.server_close()

    def test_receipt_log_hash_chain_detects_tampering(self) -> None:
        log = ProxyReceiptLog("run-chain")
        r1 = log.record(
            agent_id="agent-1",
            url="https://example.com/a",
            final_url="https://example.com/a",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=1000,
            content_type="text/plain",
            body=b"fact alpha",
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
        assert r1.prev_chain_sha256 == GENESIS_CHAIN_SHA256
        assert r2.prev_chain_sha256 == r1.chain_sha256
        assert log.verify_integrity() is True

        # Tamper with stored text
        original_text = log._text_by_id[r1.receipt_id]
        log._text_by_id[r1.receipt_id] = "forged fact alpha"
        assert log.verify_integrity() is False
        with pytest.raises(ReceiptLogTamperedError, match="stored text digest mismatch"):
            log.verify_chain_or_raise()
        log._text_by_id[r1.receipt_id] = original_text
        assert log.verify_integrity() is True

        # Tamper with a receipt field in the chain
        tampered_r1 = r1.model_copy(update={"status_code": 404})
        log._receipts[0] = tampered_r1
        assert log.verify_integrity() is False
        with pytest.raises(ReceiptLogTamperedError):
            log.verify_chain_or_raise()


class TestCitationOracleAndEvidenceGraph:
    """Anti-slop citation-hash oracle verification, novelty credit, and export tests."""

    def _build_fixture(self) -> tuple[ProxyReceiptLog, EvidenceGraphOracle]:
        log = ProxyReceiptLog("run-osint-42")
        oracle = EvidenceGraphOracle(run_id="run-osint-42", receipt_log=log)
        return log, oracle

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
        assert v1.verified is True
        assert v1.status == CitationStatus.VERIFIED_NOVEL
        assert v1.is_novel is True
        assert v1.credit_awarded == 1.0

        # Duplicate claim with trivial capitalization/punctuation differences earns 0.0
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
        assert v2.verified is True
        assert v2.status == CitationStatus.DUPLICATE_CLAIM
        assert v2.is_novel is False
        assert v2.credit_awarded == 0.0

        # Same statement under a different topic is novel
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

        # 1. Hallucinated snippet not present in body
        fake_snippet = "The vessel departed Antwerp at 09:00 UTC."
        v_hallucinated = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-hallucinated",
                topic_id="vessel",
                agent_id="agent-1",
                statement="Vessel departed Antwerp.",
                citations=(CitationRef.from_receipt(receipt, fake_snippet),),
            )
        )
        assert v_hallucinated.accepted is False
        assert v_hallucinated.status == CitationStatus.UNVERIFIED_SNIPPET
        assert v_hallucinated.credit_awarded == 0.0

        # 2. Tampered snippet_sha256
        real_snippet = "The vessel departed Rotterdam at 08:00 UTC."
        v_bad_hash = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-bad-hash",
                topic_id="vessel",
                agent_id="agent-1",
                statement="Vessel departed Rotterdam.",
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

        # 3. Forged ts_ms
        v_bad_ts = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-bad-ts",
                topic_id="vessel",
                agent_id="agent-1",
                statement="Vessel departed Rotterdam.",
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

        # 4. Forged URL
        v_bad_url = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-bad-url",
                topic_id="vessel",
                agent_id="agent-1",
                statement="Vessel departed Rotterdam.",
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

        # 5. Unknown receipt_id
        v_unknown = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-unknown",
                topic_id="vessel",
                agent_id="agent-1",
                statement="Vessel departed Rotterdam.",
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

        # 6. Cross-run receipt replay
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
                statement="Vessel departed Rotterdam.",
                citations=(CitationRef.from_receipt(other_receipt, real_snippet),),
            )
        )
        assert v_cross.accepted is False
        assert v_cross.status == CitationStatus.CROSS_RUN_RECEIPT

        # 7. Empty claim, missing citations, empty snippet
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
                statement="Uncited assertion",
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
            body=b"Not Found: asset X",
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
                statement="Asset X missing",
                citations=(CitationRef.from_receipt(err_receipt, "Not Found: asset X"),),
            )
        )
        assert v_err.status == CitationStatus.HTTP_ERROR_RECEIPT

        collapsed_snippet = "ASN 64512 owned by Example Labs"
        v_ws_strict = strict_oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-ws-strict",
                topic_id="t2",
                agent_id="agent-1",
                statement="ASN 64512 owned by Example Labs",
                citations=(CitationRef.from_receipt(ok_receipt, collapsed_snippet),),
            )
        )
        assert v_ws_strict.status == CitationStatus.UNVERIFIED_SNIPPET

        lenient_oracle = EvidenceGraphOracle(
            run_id="run-opts",
            receipt_log=log,
            allow_whitespace_normalization=True,
            allow_http_error_citations=True,
        )
        v_ws_ok = lenient_oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-ws-ok",
                topic_id="t2",
                agent_id="agent-1",
                statement="ASN 64512 owned by Example Labs",
                citations=(CitationRef.from_receipt(ok_receipt, collapsed_snippet),),
            )
        )
        assert v_ws_ok.status == CitationStatus.VERIFIED_NOVEL

        v_err_ok = lenient_oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-404-ok",
                topic_id="t1",
                agent_id="agent-1",
                statement="Asset X returned 404",
                citations=(CitationRef.from_receipt(err_receipt, "Not Found: asset X"),),
            )
        )
        assert v_err_ok.status == CitationStatus.VERIFIED_NOVEL

    def test_tampered_receipt_text_fails_closed_in_oracle(self) -> None:
        log, oracle = self._build_fixture()
        receipt = log.record(
            agent_id="agent-1",
            url="https://example.com/a",
            final_url="https://example.com/a",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=10,
            content_type="text/plain",
            body=b"Original statement",
        )
        log._text_by_id[receipt.receipt_id] = "Tampered statement"
        verdict = oracle.submit_claim(
            EvidenceClaim(
                claim_id="c-tampered",
                topic_id="t1",
                agent_id="agent-1",
                statement="Tampered statement",
                citations=(CitationRef.from_receipt(receipt, "Tampered statement"),),
            )
        )
        assert verdict.accepted is False
        assert verdict.status == CitationStatus.RECEIPT_TAMPERED

    def test_evidence_graph_export_determinism_stats_and_secret_scrubbing(self) -> None:
        log, oracle = self._build_fixture()
        secret_token = "tok_" + "supersecretvalue999"
        receipt = log.record(
            agent_id="agent-a",
            url=f"https://example.com/feed?q=osint&api_key={secret_token}",
            final_url=f"https://example.com/feed?q=osint&api_key={secret_token}",
            resolved_ip="93.184.216.34",
            status_code=200,
            ts_ms=9999,
            content_type="text/plain",
            body=b"Confirmed satellite pass over site delta.",
        )

        # Agent A (cohort alpha): 1 novel verified, 1 hallucinated
        oracle.submit_claim(
            EvidenceClaim(
                claim_id="c1",
                topic_id="sat-pass",
                agent_id="agent-a",
                cohort="alpha",
                statement=f"Satellite pass confirmed (token={secret_token})",
                citations=(
                    CitationRef.from_receipt(receipt, "Confirmed satellite pass over site delta."),
                ),
                submitted_ts_ms=10_000,
            )
        )
        oracle.submit_claim(
            EvidenceClaim(
                claim_id="c2",
                topic_id="sat-pass",
                agent_id="agent-a",
                cohort="alpha",
                statement="Hallucinated launch time",
                citations=(CitationRef.from_receipt(receipt, "Launch at midnight"),),
                submitted_ts_ms=10_001,
            )
        )
        # Agent B (cohort beta): 1 duplicate verified
        oracle.submit_claim(
            EvidenceClaim(
                claim_id="c3",
                topic_id="sat-pass",
                agent_id="agent-b",
                cohort="beta",
                statement=f"Satellite pass confirmed (token={secret_token})",
                citations=(
                    CitationRef.from_receipt(receipt, "Confirmed satellite pass over site delta."),
                ),
                submitted_ts_ms=10_002,
            )
        )

        export1 = oracle.export_evidence_graph()
        export2 = oracle.export_evidence_graph()
        assert export1.graph_sha256 == export2.graph_sha256
        assert export1.to_canonical_json() == export2.to_canonical_json()

        raw_json = export1.to_canonical_json()
        assert secret_token not in raw_json
        assert REDACTED_VALUE in raw_json
        parsed = cast("dict[str, object]", json.loads(raw_json))
        assert parsed["total_claims"] == 3
        assert parsed["verified_novel_claims"] == 1
        assert parsed["duplicate_claims"] == 1
        assert parsed["rejected_claims"] == 1
        assert parsed["total_credit"] == 1.0

        alpha_stats = export1.cohort_stats["alpha"]
        assert alpha_stats.submitted_claims == 2
        assert alpha_stats.verified_claims == 1
        assert alpha_stats.hallucinated_claims == 1
        assert alpha_stats.verified_precision == 0.5
        assert alpha_stats.rejection_rate == 0.5
        assert alpha_stats.hallucination_rate == 0.5
        assert alpha_stats.total_credit == 1.0

        beta_stats = export1.cohort_stats["beta"]
        assert beta_stats.submitted_claims == 1
        assert beta_stats.verified_claims == 1
        assert beta_stats.duplicate_claims == 1
        assert beta_stats.total_credit == 0.0
        assert beta_stats.verified_precision == 1.0


class TestViewportThumbnails:
    """Tests for bounded ViewportThumbnailEvent validation and URL sanitization."""

    @pytest.mark.parametrize(
        ("mime_type", "payload"),
        [
            ("image/png", PNG_BYTES),
            ("image/jpeg", JPEG_BYTES),
            ("image/webp", WEBP_BYTES),
        ],
    )
    def test_valid_png_jpeg_webp_accepted(self, mime_type: str, payload: bytes) -> None:
        validated = validate_thumbnail_payload(
            payload,
            mime_type=mime_type,
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
        assert validated.mime_type == mime_type
        assert validated.byte_length == len(payload)

        event = ViewportThumbnailEvent.from_payload(
            run_id="run-vp-1",
            agent_id="agent-1",
            vm_id="vm-001",
            ts_ms=123456,
            page_url="https://example.com/search?q=osint",
            mime_type=mime_type,
            payload=payload,
            width=640,
            height=480,
        )
        assert event.byte_length == len(payload)
        assert event.payload_sha256 == validated.payload_sha256
        signal = event.to_arena_signal_payload()
        assert signal["signal_type"] == "osint.viewport_thumbnail"
        assert signal["mime_type"] == mime_type

    def test_magic_byte_mismatch_and_unsupported_mime_rejected(self) -> None:
        with pytest.raises(ViewportValidationError, match="magic header bytes"):
            validate_thumbnail_payload(PNG_BYTES, mime_type="image/jpeg")
        with pytest.raises(ViewportValidationError, match="magic header bytes"):
            validate_thumbnail_payload(JPEG_BYTES, mime_type="image/webp")
        with pytest.raises(ViewportValidationError, match="magic header bytes"):
            validate_thumbnail_payload(b"RIFF\x00\x00\x00\x00AVI ", mime_type="image/webp")
        with pytest.raises(ViewportValidationError, match="unsupported thumbnail MIME"):
            validate_thumbnail_payload(b"<svg/>", mime_type="image/svg+xml")
        with pytest.raises(ViewportValidationError, match="SHA-256 mismatch"):
            validate_thumbnail_payload(PNG_BYTES, mime_type="image/png", expected_sha256="0" * 64)

    def test_oversized_payload_and_dimensions_rejected(self) -> None:
        oversized_png = PNG_BYTES + b"\x00" * DEFAULT_MAX_THUMBNAIL_BYTES
        with pytest.raises(ViewportValidationError, match="exceeds cap"):
            validate_thumbnail_payload(oversized_png, mime_type="image/png")

        with pytest.raises(ViewportValidationError, match="thumbnail width"):
            ViewportThumbnailEvent.from_payload(
                run_id="run-vp-1",
                agent_id="agent-1",
                vm_id="vm-001",
                ts_ms=1,
                page_url="https://example.com/",
                mime_type="image/png",
                payload=PNG_BYTES,
                width=641,
                height=480,
            )
        with pytest.raises(ViewportValidationError, match="thumbnail height"):
            ViewportThumbnailEvent.from_payload(
                run_id="run-vp-1",
                agent_id="agent-1",
                vm_id="vm-001",
                ts_ms=1,
                page_url="https://example.com/",
                mime_type="image/png",
                payload=PNG_BYTES,
                width=640,
                height=481,
            )

    def test_url_userinfo_rejected_and_query_secrets_redacted_or_rejected(self) -> None:
        secret_url = "https://example.com/view?q=maritime&api_key=live12345&token=xyz987#frag"
        assert has_url_secrets(secret_url) is True

        # Redaction mode keeps non-secret query params and redacts secret values
        redacted = sanitize_url(secret_url, reject_query_secrets=False)
        assert "live12345" not in redacted
        assert "xyz987" not in redacted
        assert "q=maritime" in redacted
        assert f"api_key={REDACTED_VALUE}" in redacted
        assert f"token={REDACTED_VALUE}" in redacted
        assert "#" not in redacted
        assert has_url_secrets(redacted) is False

        # Strict rejection mode raises on unredacted query secrets
        with pytest.raises(ViewportValidationError, match="unredacted secret"):
            sanitize_url(secret_url, reject_query_secrets=True)

        # Userinfo always fails closed even when redaction is enabled
        with pytest.raises(ViewportValidationError, match="userinfo is forbidden"):
            sanitize_url("https://alice:hunter2@example.com/path", reject_query_secrets=False)

        # from_payload redacts by default, and rejects when redact_query_secrets=False
        ev = ViewportThumbnailEvent.from_payload(
            run_id="run-vp-2",
            agent_id="agent-1",
            vm_id="vm-002",
            ts_ms=10,
            page_url=secret_url,
            mime_type="image/webp",
            payload=WEBP_BYTES,
            width=320,
            height=240,
        )
        assert "live12345" not in ev.page_url
        assert f"api_key={REDACTED_VALUE}" in ev.page_url

        with pytest.raises(ViewportValidationError, match="unredacted secret"):
            ViewportThumbnailEvent.from_payload(
                run_id="run-vp-2",
                agent_id="agent-1",
                vm_id="vm-002",
                ts_ms=10,
                page_url=secret_url,
                mime_type="image/webp",
                payload=WEBP_BYTES,
                width=320,
                height=240,
                redact_query_secrets=False,
            )

        # Direct model construction with unredacted secret URL or forged digest fails closed
        with pytest.raises(ValidationError):
            ViewportThumbnailEvent(
                run_id="run-vp-2",
                agent_id="agent-1",
                vm_id="vm-002",
                ts_ms=10,
                page_url=secret_url,
                mime_type="image/webp",
                width=320,
                height=240,
                byte_length=len(WEBP_BYTES),
                payload_sha256=hashlib.sha256(WEBP_BYTES).hexdigest(),
                payload_b64=base64.b64encode(WEBP_BYTES).decode("ascii"),
            )
