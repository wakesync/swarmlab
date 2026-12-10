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
offline; the default transport uses ``urllib.request``.
"""

from __future__ import annotations

import hashlib
import hmac
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from swarmlab.telemetry.flusher import MANIFEST_NAME, load_and_verify_bundle

__all__ = [
    "IMMUTABLE_CACHE_CONTROL",
    "MANIFEST_CACHE_CONTROL",
    "PublishError",
    "PublishResult",
    "R2Publisher",
    "S3Config",
    "Transport",
    "UrllibTransport",
    "sign_v4",
]

IMMUTABLE_CACHE_CONTROL = "public, max-age=31536000, immutable"
MANIFEST_CACHE_CONTROL = "public, max-age=5"
_ALGORITHM = "AWS4-HMAC-SHA256"
_UNRESERVED = "-_.~"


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
    access_key_id: str
    secret_access_key: str = field(repr=False)
    region: str = "auto"
    prefix: str = ""

    def __post_init__(self) -> None:
        parsed = urllib.parse.urlsplit(self.endpoint)
        if (
            parsed.username is not None
            or "?" in self.endpoint
            or "#" in self.endpoint
            or parsed.scheme != "https"
            or not parsed.netloc
            or parsed.path not in {"", "/"}
        ):
            raise ValueError("S3 endpoint must be an https:// origin without a path")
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


class UrllibTransport:
    """Default transport backed by ``urllib.request``."""

    def __init__(self, timeout_seconds: float = 60.0) -> None:
        self._timeout = timeout_seconds

    def __call__(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes
    ) -> tuple[int, bytes]:
        request = urllib.request.Request(url, data=body, method=method, headers=dict(headers))
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                return int(response.status), response.read()
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read()


def _uri_encode(value: str, *, keep_slash: bool) -> str:
    return urllib.parse.quote(value, safe=_UNRESERVED + ("/" if keep_slash else ""))


def _hmac(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def _canonical_query(query: str) -> str:
    pairs = urllib.parse.parse_qsl(query, keep_blank_values=True)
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
    """Ordered object keys uploaded for one bundle (manifest is always last)."""

    run_id: str
    uploaded_keys: tuple[str, ...]
    manifest_sha256: str


def _content_type(relative: str) -> str:
    # Objects are served as opaque gzip (no Content-Encoding) so clients verify the
    # manifest SHA-256 over the exact stored bytes before decompressing.
    if relative.endswith(".gz"):
        return "application/gzip"
    return "application/json"


class R2Publisher:
    """Publish verified telemetry bundles to an S3-compatible bucket."""

    def __init__(
        self,
        config: S3Config,
        transport: Transport | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._config = config
        self._transport: Transport = transport if transport is not None else UrllibTransport()
        self._clock = clock if clock is not None else (lambda: datetime.now(UTC))

    def _put(self, relative: str, body: bytes, extra_headers: Mapping[str, str]) -> str:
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
        status, _ = self._transport("PUT", url, headers, body)
        if not 200 <= status < 300:
            raise PublishError(f"PUT {key} failed with HTTP {status}")
        return key

    def publish_bundle(self, bundle_dir: Path | str, run_id: str) -> PublishResult:
        """Verify then upload ``run_id``'s bundle: immutable objects first, manifest last."""
        verified = load_and_verify_bundle(bundle_dir, run_id)
        uploaded: list[str] = []
        immutable = [ref.path for ref in verified.manifest.chunks] + [
            ref.path for ref in verified.manifest.keyframes
        ]
        for relative in immutable:
            body = verified.artifacts[relative]
            uploaded.append(
                self._put(
                    f"runs/{run_id}/{relative}",
                    body,
                    {
                        "cache-control": IMMUTABLE_CACHE_CONTROL,
                        "content-type": _content_type(relative),
                    },
                )
            )
        manifest_body = verified.artifacts[MANIFEST_NAME]
        uploaded.append(
            self._put(
                f"runs/{run_id}/{MANIFEST_NAME}",
                manifest_body,
                {"cache-control": MANIFEST_CACHE_CONTROL, "content-type": "application/json"},
            )
        )
        return PublishResult(
            run_id=run_id,
            uploaded_keys=tuple(uploaded),
            manifest_sha256=hashlib.sha256(manifest_body).hexdigest(),
        )
