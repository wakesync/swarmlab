"""Fail-closed exposure and bounded connections for SwarmLab's small HTTP services.

Used by the fleet status/SSE endpoint and the RLVR environment server:

- :func:`require_safe_bind` refuses any non-loopback bind unless a bearer
  token of at least :data:`MIN_SERVICE_TOKEN_BYTES` bytes is configured.
- :class:`BoundedThreadingHTTPServer` caps concurrent connections. Excess
  connections receive ``503`` immediately instead of consuming a thread, so
  long-lived SSE clients cannot exhaust the process.
- :func:`bearer_ok` is a constant-time ``Authorization: Bearer`` check.
"""

from __future__ import annotations

import contextlib
import hmac
import ipaddress
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

__all__ = [
    "MIN_SERVICE_TOKEN_BYTES",
    "BoundedThreadingHTTPServer",
    "bearer_ok",
    "is_loopback_host",
    "require_safe_bind",
]

MIN_SERVICE_TOKEN_BYTES = 16
_BUSY_BODY = b'{"error":"too many connections"}'
_BUSY_RESPONSE = (
    b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
    + f"Content-Length: {len(_BUSY_BODY)}\r\nConnection: close\r\n\r\n".encode()
    + _BUSY_BODY
)


def is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_safe_bind(host: str, token: str | None, *, service: str) -> bytes | None:
    """Return the encoded token, or raise ``ValueError`` for an unsafe exposure."""
    if token is not None:
        encoded = token.encode("utf-8")
        if len(encoded) < MIN_SERVICE_TOKEN_BYTES or not token.strip():
            raise ValueError(
                f"{service} auth token must be at least {MIN_SERVICE_TOKEN_BYTES} bytes"
            )
        return encoded
    if not is_loopback_host(host):
        raise ValueError(f"{service} refuses a non-loopback bind ({host}) without an auth token")
    return None


def bearer_ok(header: str | None, token: bytes | None) -> bool:
    if token is None:
        return True
    value = header or ""
    supplied = value[7:] if value.startswith("Bearer ") else ""
    return hmac.compare_digest(supplied.encode("utf-8"), token)


class BoundedThreadingHTTPServer(ThreadingHTTPServer):
    """``ThreadingHTTPServer`` that rejects connections beyond ``max_connections``."""

    # server_close does not join handlers. Resource owners must fence publication during stop.
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        *,
        max_connections: int,
    ) -> None:
        if max_connections < 1:
            raise ValueError("max_connections must be >= 1")
        self.max_connections = max_connections
        self._slots = threading.BoundedSemaphore(max_connections)
        self._active = 0
        self._active_lock = threading.Lock()
        self.rejected = 0
        super().__init__(address, handler)

    @property
    def active_connections(self) -> int:
        with self._active_lock:
            return self._active

    def process_request(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: object
    ) -> None:
        if not self._slots.acquire(blocking=False):
            with self._active_lock:
                self.rejected += 1
            if isinstance(request, socket.socket):
                with contextlib.suppress(OSError):
                    request.settimeout(0.5)
                    # Drain the request head so closing does not reset the reply.
                    request.recv(65536)
                    request.sendall(_BUSY_RESPONSE)
            self.shutdown_request(request)
            return
        with self._active_lock:
            self._active += 1
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._done()
            raise

    def _done(self) -> None:
        with self._active_lock:
            self._active = max(0, self._active - 1)
        self._slots.release()

    def process_request_thread(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: object
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._done()
