"""Zero-dependency S3 SigV4 publisher for Cloudflare R2 DVR bundles.

Uploads a verified bundle with path-style ``PUT`` requests signed with AWS
Signature Version 4 (stdlib ``hmac`` + ``hashlib``). Ordering is the
consistency contract for readers:

1. every chunk and keyframe, with ``Cache-Control: public, max-age=31536000, immutable``
   (their names are content-bound by the manifest digests), then
2. ``manifest.json`` LAST with ``Cache-Control: public, max-age=5``.

A reader that fetches a manifest therefore never references an object that is
not yet uploaded. The bundle is re-verified with
:func:`load_and_verify_bundle` before the first byte leaves the machine.

The HTTP transport is injectable (:class:`Transport`) so tests run fully
offline; the default transport opens a direct, address-pinned TLS stream.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import inspect
import ipaddress
import re
import socket
import ssl
import time
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, cast, runtime_checkable

from swarmlab.telemetry._support_bounded import is_finite, is_utf8
from swarmlab.telemetry.flusher import MANIFEST_NAME, load_and_verify_bundle
from swarmlab.telemetry.trace_bundle import INDEX, Scrub, verify_trace

__all__ = [
    "IMMUTABLE_CACHE_CONTROL",
    "MANIFEST_CACHE_CONTROL",
    "PublishError",
    "PublishResult",
    "R2Publisher",
    "S3Config",
    "TimedTransport",
    "Transport",
    "UrllibTransport",
    "sign_v4",
]

IMMUTABLE_CACHE_CONTROL = "public, max-age=31536000, immutable"
MANIFEST_CACHE_CONTROL = "public, max-age=5"
_ALGORITHM = "AWS4-HMAC-SHA256"
_UNRESERVED = "-_.~"

MAX_TIMEOUT_SECONDS = 300
MAX_PUBLISH_SECONDS = 6 * 3600  # Also caps each request. No manifest follows a miss.
MAX_OBJECTS = 100_000
MAX_OBJECT_BYTES = 64 << 20
MAX_PUBLISH_BYTES = 128 << 20
MAX_KEY_BYTES = 1024  # The S3 limit.
MAX_URL_CHARS = 8192
MAX_HEADERS = 32
MAX_HEADER_CHARS = 8192
MAX_QUERY_FIELDS = 64
MAX_ADDRESSES = 64
MAX_RESPONSE_LINE_BYTES = 8192
MAX_RESPONSE_HEADERS = 100
MAX_TRUSTED_HOSTS = 64
MAX_CONFIG_CHARS = 1024


def _is_text(value: object, limit: int) -> bool:
    """Encodable text without control characters."""
    return (
        isinstance(value, str)
        and len(value) <= limit
        and is_utf8(value)
        and not any(ord(c) < 32 or ord(c) == 127 for c in value)
    )


def _check_request(url: str, headers: Mapping[str, str]) -> None:
    if not _is_text(url, MAX_URL_CHARS):
        raise ValueError("invalid request URL")
    if len(headers) > MAX_HEADERS or any(
        len(name) + len(value) > MAX_HEADER_CHARS for name, value in headers.items()
    ):
        raise ValueError("request header limit exceeded")


class PublishError(RuntimeError):
    """Raised when an upload fails or the bundle is not publishable."""


@dataclass(frozen=True)
class S3Config:
    """Endpoint and credentials for an S3-compatible bucket (Cloudflare R2 by default).

    ``endpoint`` is the account endpoint, for example
    ``https://<account_id>.r2.cloudflarestorage.com``. ``prefix`` is prepended to
    every object key (``<prefix>/runs/<run_id>/...``).
    """

    endpoint: str
    bucket: str
    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    region: str = "auto"
    prefix: str = ""

    allow_custom_endpoint: bool = False
    trusted_endpoint_hosts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        texts = (self.endpoint, self.bucket, self.access_key_id, self.secret_access_key)
        if not all(_is_text(text, MAX_CONFIG_CHARS) for text in (*texts, self.region, self.prefix)):
            raise ValueError("invalid S3 configuration text")
        if len(self.trusted_endpoint_hosts) > MAX_TRUSTED_HOSTS:
            raise ValueError("too many trusted S3 hosts")
        # Accept DNS names only, no alternate authority spellings or nonstandard ports.
        match = re.fullmatch(r"https://([a-z0-9.-]+)/?", self.endpoint)
        host = match[1] if match else ""
        if not re.fullmatch(r"[0-9a-f]{32}\.r2\.cloudflarestorage\.com", host) and not (
            self.allow_custom_endpoint is True
            and type(self.trusted_endpoint_hosts) is tuple
            and host in self.trusted_endpoint_hosts
            and len(host) <= 253
            and re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}", host)
            and not host.endswith(".localhost")
        ):
            raise ValueError("untrusted S3 endpoint")
        if not self.bucket or "/" in self.bucket:
            raise ValueError("bucket must be a non-empty name without '/'")
        if not self.access_key_id or not self.secret_access_key:
            raise ValueError("S3 credentials are required")

    @property
    def host(self) -> str:
        """Host header value for the endpoint."""
        return urllib.parse.urlsplit(self.endpoint).netloc

    def object_key(self, relative: str) -> str:
        """Full object key for a bundle-relative path."""
        prefix = self.prefix.strip("/")
        return f"{prefix}/{relative}" if prefix else relative


class Transport(Protocol):
    """Minimal HTTP transport: send one request, return ``(status, body)``."""

    def __call__(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes
    ) -> tuple[int, bytes]: ...


@runtime_checkable
class TimedTransport(Protocol):
    """A transport that accepts a time budget for one request.

    A transport that is also callable must name ``timeout_seconds`` in its ``send``
    signature, otherwise ``send`` is taken to be unrelated and the publisher calls the
    transport itself. A plain :class:`Transport` cannot be interrupted, so for it the
    publish deadline is only checked before each request.
    """

    def send(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes,
        *,
        timeout_seconds: float,
    ) -> tuple[int, bytes]: ...


def _takes_budget(send: Callable[..., object]) -> bool:
    """Whether ``send`` has the :class:`TimedTransport` signature. Never calls it."""
    try:
        signature = inspect.signature(send)
        signature.bind("PUT", "", {}, b"", timeout_seconds=1.0)
    except (TypeError, ValueError):
        return False
    return "timeout_seconds" in signature.parameters


class UrllibTransport:
    """Direct HTTPS PUT. No proxy discovery, redirects, retries or response bodies."""

    def __init__(self, timeout_seconds: float = 60.0) -> None:
        if not is_finite(timeout_seconds) or not 0 < timeout_seconds <= MAX_TIMEOUT_SECONDS:
            raise ValueError("invalid transport deadline")
        self._timeout = timeout_seconds

    def __call__(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes
    ) -> tuple[int, bytes]:
        return self.send(method, url, headers, body, timeout_seconds=self._timeout)

    def send(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes,
        *,
        timeout_seconds: float,
    ) -> tuple[int, bytes]:
        """Send within ``timeout_seconds`` or the configured timeout, whichever is shorter."""
        if not is_finite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("invalid request timeout")
        timeout = min(self._timeout, timeout_seconds)
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(self._send(method, url, headers, body, timeout)), b""
        except Exception:
            raise PublishError("upload failed") from None
        finally:
            # A timed-out resolver may still be finishing in its thread. Closing
            # this loop does not wait for DNS, and it cannot resume the upload.
            loop.close()

    async def _send(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes, timeout: float
    ) -> int:
        async with asyncio.timeout(timeout):
            _check_request(url, headers)
            if len(body) > MAX_OBJECT_BYTES:
                raise ValueError("upload byte limit exceeded")
            parsed = urllib.parse.urlsplit(url)
            host = parsed.hostname
            path = parsed.path or "/"  # As signed. An empty target is not valid HTTP.
            if (
                parsed.scheme != "https"
                or not host
                or method != "PUT"
                or not re.fullmatch(r"/[!-~]*", path)
            ):
                raise ValueError("invalid upload request")
            records = await asyncio.get_running_loop().getaddrinfo(
                host, 443, type=socket.SOCK_STREAM
            )
            if len(records) > MAX_ADDRESSES:
                raise ValueError("too many addresses")
            addresses = [ipaddress.ip_address(str(record[4][0])) for record in records]
            if not addresses or any(
                not ip.is_global or ip.is_multicast or ip.is_reserved for ip in addresses
            ):
                raise ValueError("unsafe destination")
            # Unlike create_default_context, this never opens SSLKEYLOGFILE.
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN | ssl.VERIFY_X509_STRICT
            context.load_default_certs(ssl.Purpose.SERVER_AUTH)
            reader, writer = await asyncio.open_connection(
                str(addresses[0]),
                443,
                ssl=context,
                server_hostname=host,
                ssl_handshake_timeout=timeout,
                limit=MAX_RESPONSE_LINE_BYTES,
            )
            try:
                lines = [
                    f"PUT {path} HTTP/1.1",
                    f"Content-Length: {len(body)}",
                    "Connection: close",
                ]
                for name, value in headers.items():
                    if not re.fullmatch(r"[a-z0-9-]+", name) or not re.fullmatch(r"[ -~]+", value):
                        raise ValueError("invalid upload headers")
                    lines.append(f"{name}: {value}")
                writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
                writer.write(body)
                await writer.drain()
                match = re.fullmatch(
                    rb"HTTP/1\.[01] (2[0-9]{2}) [^\r\n]*\r\n", await reader.readline()
                )
                if not match:
                    raise ValueError("upload rejected")
                for _ in range(MAX_RESPONSE_HEADERS):
                    line = await reader.readline()
                    if line == b"\r\n":
                        return int(match[1])
                    if not line.endswith(b"\r\n") or b":" not in line:
                        break
                raise ValueError("invalid upload response")
            finally:
                writer.transport.abort()


def _uri_encode(value: str, *, keep_slash: bool) -> str:
    return urllib.parse.quote(value, safe=_UNRESERVED + ("/" if keep_slash else ""))


def _hmac(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def _canonical_query(query: str) -> str:
    pairs = urllib.parse.parse_qsl(query, keep_blank_values=True, max_num_fields=MAX_QUERY_FIELDS)
    encoded = sorted(
        (_uri_encode(key, keep_slash=False), _uri_encode(value, keep_slash=False))
        for key, value in pairs
    )
    return "&".join(f"{key}={value}" for key, value in encoded)


def sign_v4(
    *,
    method: str,
    url: str,
    headers: Mapping[str, str],
    payload_sha256: str,
    access_key_id: str,
    secret_access_key: str,
    region: str,
    amz_date: str,
    service: str = "s3",
) -> str:
    """Return the SigV4 ``Authorization`` header value for a request.

    ``headers`` must already contain ``host``, ``x-amz-date`` and
    ``x-amz-content-sha256``; every supplied header is signed. ``url`` path
    segments must already be URI-encoded (S3 does not double-encode).
    """
    _check_request(url, headers)
    parsed = urllib.parse.urlsplit(url)
    lowered = {name.lower().strip(): " ".join(value.split()) for name, value in headers.items()}
    signed_headers = ";".join(sorted(lowered))
    canonical_headers = "".join(f"{name}:{lowered[name]}\n" for name in sorted(lowered))
    canonical_request = "\n".join(
        (
            method.upper(),
            parsed.path or "/",
            _canonical_query(parsed.query),
            canonical_headers,
            signed_headers,
            payload_sha256,
        )
    )
    date = amz_date[:8]
    scope = f"{date}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join(
        (
            _ALGORITHM,
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        )
    )
    key = _hmac(("AWS4" + secret_access_key).encode("utf-8"), date)
    key = _hmac(key, region)
    key = _hmac(key, service)
    key = _hmac(key, "aws4_request")
    signature = hmac.new(key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    return (
        f"{_ALGORITHM} Credential={access_key_id}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )


@dataclass(frozen=True)
class PublishResult:
    """Canonical manifest digest, raw index byte digest and ordered keys (index last)."""

    run_id: str
    uploaded_keys: tuple[str, ...]
    manifest_sha256: str
    index_bytes_sha256: str


def _content_type(relative: str) -> str:
    # Objects are served as opaque gzip (no Content-Encoding) so clients verify the
    # manifest SHA-256 over the exact stored bytes before decompressing.
    if relative.endswith(".gz"):
        return "application/gzip"
    if relative.endswith(".jsonl"):
        return "application/x-ndjson"
    if relative.endswith(".md"):
        return "text/markdown; charset=utf-8"
    if relative.endswith(".diff"):
        return "text/plain; charset=utf-8"
    return "application/json"


class R2Publisher:
    """Publish verified telemetry bundles to an S3-compatible bucket."""

    def __init__(
        self,
        config: S3Config,
        transport: Transport | TimedTransport | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._config = config
        self._transport: Transport | TimedTransport = (
            transport if transport is not None else UrllibTransport()
        )
        self._clock = clock if clock is not None else (lambda: datetime.now(UTC))

    def _put(
        self, relative: str, body: bytes, extra_headers: Mapping[str, str], deadline: float
    ) -> str:
        config = self._config
        key = config.object_key(relative)
        path = "/" + _uri_encode(config.bucket, keep_slash=False) + "/"
        path += _uri_encode(key, keep_slash=True)
        url = config.endpoint.rstrip("/") + path
        now = self._clock().astimezone(UTC)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        payload_sha256 = hashlib.sha256(body).hexdigest()
        headers = {
            "host": config.host,
            "x-amz-date": amz_date,
            "x-amz-content-sha256": payload_sha256,
            **{name.lower(): value for name, value in extra_headers.items()},
        }
        try:
            headers["authorization"] = sign_v4(
                method="PUT",
                url=url,
                headers=headers,
                payload_sha256=payload_sha256,
                access_key_id=config.access_key_id,
                secret_access_key=config.secret_access_key,
                region=config.region,
                amz_date=amz_date,
            )
        except Exception:
            raise PublishError("upload failed") from None
        # Measured after hashing and signing, so the request gets only what is left.
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PublishError("publish deadline exceeded")
        transport = self._transport
        try:
            # Chosen before sending. A failed send is never repeated through __call__.
            if isinstance(transport, TimedTransport) and (
                not callable(transport) or _takes_budget(transport.send)
            ):
                status, _ = transport.send("PUT", url, headers, body, timeout_seconds=remaining)
            else:
                status, _ = cast("Transport", transport)("PUT", url, headers, body)
            if type(status) is not int or not 200 <= status < 300:
                raise PublishError("upload rejected")
        except Exception:
            raise PublishError("upload failed") from None
        return key

    def publish_bundle(
        self, bundle_dir: Path | str, run_id: str, *, dry_run: bool = False
    ) -> PublishResult:
        """Verify then upload ``run_id``'s bundle: immutable objects first, manifest last."""
        verified = load_and_verify_bundle(bundle_dir, run_id)
        return self._publish(
            f"runs/{run_id}",
            run_id,
            verified.artifacts,
            MANIFEST_NAME,
            dry_run,
            verified.manifest.manifest_sha256,
        )

    def publish_trace(
        self,
        bundle_dir: Path,
        scrub: Scrub,
        *,
        dry_run: bool = False,
        allow_empty: bool = False,
        secrets: tuple[str, ...] = (),
    ) -> PublishResult:
        manifest, data = verify_trace(bundle_dir, scrub, secrets, allow_empty=allow_empty)
        return self._publish(
            f"traces/{manifest.manifest_sha256}",
            manifest.run_id,
            data,
            INDEX,
            dry_run,
            manifest.manifest_sha256,
        )

    def _publish(
        self,
        prefix: str,
        run_id: str,
        data: Mapping[str, bytes],
        index: str,
        dry_run: bool,
        digest: str,
    ) -> PublishResult:
        keys: list[str] = []

        def priority(name: str) -> int:
            if name == index:
                return 3
            if name == "README.md":
                return 1
            return 2 * int(name == f"dvr/runs/{run_id}/{MANIFEST_NAME}")

        # Check everything first, so a refused bundle uploads nothing.
        if (
            len(data) > MAX_OBJECTS
            or any(len(body) > MAX_OBJECT_BYTES for body in data.values())
            or sum(map(len, data.values())) > MAX_PUBLISH_BYTES
        ):
            raise PublishError("bundle exceeds the upload limits")
        for name in data:
            key = self._config.object_key(f"{prefix}/{name}")
            if not is_utf8(key) or len(key.encode()) > MAX_KEY_BYTES:
                raise PublishError("invalid object key")
        deadline = time.monotonic() + MAX_PUBLISH_SECONDS
        for name in sorted(data, key=priority):
            relative = f"{prefix}/{name}"
            if dry_run:
                keys.append(self._config.object_key(relative))
                continue
            cache = MANIFEST_CACHE_CONTROL if priority(name) else IMMUTABLE_CACHE_CONTROL
            keys.append(
                self._put(
                    relative,
                    data[name],
                    {"cache-control": cache, "content-type": _content_type(name)},
                    deadline,
                )
            )
        return PublishResult(run_id, tuple(keys), digest, hashlib.sha256(data[index]).hexdigest())
