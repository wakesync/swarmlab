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
    "MAX_CONNECTIONS",
    "MAX_SERVICE_TOKEN_BYTES",
    "MIN_SERVICE_TOKEN_BYTES",
    "BoundedThreadingHTTPServer",
    "bearer_ok",
    "is_loopback_host",
    "require_safe_bind",
]

MIN_SERVICE_TOKEN_BYTES = 16
MAX_SERVICE_TOKEN_BYTES = 4096
MAX_CONNECTIONS = 4096
# For handlers that set no timeout: a silent client must not hold a connection forever.
DEFAULT_SOCKET_TIMEOUT_S = 60.0
BUSY_REPLY_TIMEOUT_S = 0.5
MAX_BUSY_DRAIN_BYTES = 65536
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
        if len(encoded) > MAX_SERVICE_TOKEN_BYTES:
            raise ValueError(
                f"{service} auth token must be at most {MAX_SERVICE_TOKEN_BYTES} bytes"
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
    if len(supplied) > MAX_SERVICE_TOKEN_BYTES:
        return False
    # A strict encode would raise on a lone surrogate. The token is valid UTF-8, so the
    # bytes that surrogatepass writes instead can never match it.
    return hmac.compare_digest(supplied.encode("utf-8", "surrogatepass"), token)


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
        if type(max_connections) is not int or not 1 <= max_connections <= MAX_CONNECTIONS:
            raise ValueError(f"max_connections must be >= 1 and <= {MAX_CONNECTIONS}")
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
                    request.settimeout(BUSY_REPLY_TIMEOUT_S)
                    # Drain the request head so closing does not reset the reply.
                    request.recv(MAX_BUSY_DRAIN_BYTES)
                    request.sendall(_BUSY_RESPONSE)
            self.shutdown_request(request)
            return
        with self._active_lock:
            self._active += 1
        try:
            if isinstance(request, socket.socket):
                # A handler class with its own timeout replaces this one in setup().
                request.settimeout(DEFAULT_SOCKET_TIMEOUT_S)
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
