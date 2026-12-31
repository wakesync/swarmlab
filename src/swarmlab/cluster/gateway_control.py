"""Host-only HTTP control plane for the backend pool of a running inference gateway.

It has its own listener, on loopback TCP or on a private Unix socket, and never shares
the guest-facing one. Every request needs the control token. Pool changes go through
``TurnRouter``, so cached turn replies survive them.
"""

from __future__ import annotations

import contextlib
import errno
import hmac
import json
import os
import re
import socket
import stat
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

from .turn_router import BackendError, TurnRouter

MAX_CONTROL_BODY_BYTES = 16 * 1024
# Long enough that scrubbing the token cannot damage unrelated text.
MIN_CONTROL_TOKEN_LEN = 24
_MAX_SOCKET_PATH_BYTES = 107
_MAX_DISCARD_BYTES = 64 * 1024
_LOOPBACK = {"127.0.0.1": socket.AF_INET, "::1": socket.AF_INET6}
_BACKENDS = "/control/v1/backends"
_ACTION_RE = re.compile(re.escape(_BACKENDS) + r"/([^/]*)/(ready|drain|retire)")
_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


@dataclass(frozen=True)
class GatewayControlConfig:
    """Set exactly one of ``host`` (with ``port``, 0 for any) and ``unix_socket``.

    ``request_timeout_seconds`` bounds a whole connection, not only each read.
    """

    control_token: str = field(repr=False)
    host: str | None = None
    port: int = 0
    unix_socket: Path | None = None
    request_timeout_seconds: float = 5.0
    max_connections: int = 8

    def __post_init__(self) -> None:
        # Messages never include the rejected value: it could be a misplaced token.
        if not re.fullmatch(rf"[!-~]{{{MIN_CONTROL_TOKEN_LEN},512}}", self.control_token):
            raise ValueError(
                f"control_token needs {MIN_CONTROL_TOKEN_LEN} to 512 printable ASCII characters"
            )
        if (self.host is None) == (self.unix_socket is None):
            raise ValueError("set exactly one of host and unix_socket")
        if self.host is not None and self.host not in _LOOPBACK:
            raise ValueError("control host must be 127.0.0.1 or ::1")
        if type(self.port) is not int or not 0 <= self.port <= 65535:
            raise ValueError("control port must be between 0 and 65535")
        if self.unix_socket is not None:
            if self.port:
                raise ValueError("port does not apply to a Unix control socket")
            path = self.unix_socket
            if not path.is_absolute() or ".." in path.parts or not path.name:
                raise ValueError("control socket path must be absolute without '..'")
            if len(os.fsencode(path)) > _MAX_SOCKET_PATH_BYTES:
                raise ValueError("control socket path is too long")
            if re.search(r"_[0-9]+$", path.name):
                # Firecracker connects guest vsock port N to the host socket <uds_path>_N.
                raise ValueError("control socket name must not look like a vsock port socket")
        if not 0.0 < self.request_timeout_seconds <= 60.0:
            raise ValueError("request_timeout_seconds must be above 0 and at most 60")
        if type(self.max_connections) is not int or not 1 <= self.max_connections <= 64:
            raise ValueError("max_connections must be between 1 and 64")


def _open_private_dir(path: Path) -> int:
    """Open a directory without following symlinks. Only trusted users may write to it.

    Every ancestor must belong to root or to us, and one that others can write to must be
    sticky, like /tmp. Otherwise they could rename the next component away.
    """
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open("/", flags)
    try:
        for part in path.parts[1:]:
            ancestor = os.fstat(fd)
            if ancestor.st_uid not in (0, os.geteuid()):
                raise ValueError("control socket path has an ancestor owned by another user")
            mode = ancestor.st_mode
            if mode & 0o022 and not mode & stat.S_ISVTX:
                raise ValueError("control socket path has an ancestor writable by other users")
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        if info.st_uid not in (0, os.geteuid()) or info.st_mode & 0o022:
            raise ValueError("control socket directory must be private to the gateway user")
    except BaseException as exc:
        os.close(fd)
        if isinstance(exc, OSError) and exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise ValueError("control socket directory must not contain symlinks") from None
        raise
    return fd


class _UnixListener:
    """A bound 0600 socket plus the pinned directory needed to remove exactly that file."""

    def __init__(self, path: Path) -> None:
        self._name = path.name
        self._identity: tuple[int, int] | None = None
        self._dir_fd = _open_private_dir(path.parent)
        try:
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        except BaseException:
            os.close(self._dir_fd)
            self._dir_fd = -1
            raise
        try:
            self._remove_stale(path)
            self.sock.bind(str(path))
            info = self._lstat()
            if info is None or not stat.S_ISSOCK(info.st_mode):
                raise ValueError("control socket path changed during startup")
            self._identity = info.st_dev, info.st_ino
            # Nobody can connect before listen().
            os.chmod(self._name, 0o600, dir_fd=self._dir_fd)
            self.sock.listen(8)
        except BaseException:
            self.close()
            raise

    def _lstat(self) -> os.stat_result | None:
        try:
            return os.stat(self._name, dir_fd=self._dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            return None

    def _remove_stale(self, path: Path) -> None:
        """Replace our own dead socket from a crashed gateway and refuse anything else."""
        info = self._lstat()
        if info is None:
            return
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
            raise ValueError("control socket path is occupied")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(1.0)
            try:
                probe.connect(str(path))
            except ConnectionRefusedError:
                os.unlink(self._name, dir_fd=self._dir_fd)
                return
        raise ValueError("control socket is in use")

    def close(self) -> None:
        if self._dir_fd < 0:
            return
        try:
            with contextlib.suppress(OSError):
                info = self._lstat()
                if info is not None and self._identity == (info.st_dev, info.st_ino):
                    os.unlink(self._name, dir_fd=self._dir_fd)
            self.sock.close()
        finally:
            os.close(self._dir_fd)
            self._dir_fd = -1


def _tcp_listener(host: str, port: int) -> socket.socket:
    sock = socket.socket(_LOOPBACK[host], socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.listen(8)
    except BaseException:
        sock.close()
        raise
    return sock


class _Refused(Exception):
    def __init__(self, status: int, label: str, allow: str | None = None) -> None:
        super().__init__(label)
        self.status = status
        self.label = label
        self.allow = allow


def _reject_constant(_: str) -> object:
    raise ValueError("non-finite number")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field")
    return fields


def _parse_object(raw: bytes) -> dict[str, object]:
    try:
        parsed: Any = json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_fields,
        )
    except (ValueError, RecursionError):
        raise _Refused(400, "invalid_json") from None
    if not isinstance(parsed, dict):
        raise _Refused(400, "expected_json_object")
    return cast("dict[str, object]", parsed)


class _ControlHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self, listener: socket.socket, control: GatewayControlServer, listener_generation: int
    ) -> None:
        super().__init__(("127.0.0.1", 0), _ControlHandler, bind_and_activate=False)
        self.socket.close()
        self.socket = listener
        self.control = control
        self.listener_generation = listener_generation
        self._permits = threading.BoundedSemaphore(control.config.max_connections)

    def process_request(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        if not self._permits.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._permits.release()
            raise

    def process_request_thread(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._permits.release()

    def handle_error(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        # The default prints a traceback, which could carry request data.
        return


class _ControlHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        server = cast(_ControlHTTPServer, self.server)
        self._control = server.control
        self._listener_generation = server.listener_generation
        self._body_pending = True
        self._continue_expected = False
        timeout = self._control.config.request_timeout_seconds
        self.connection.settimeout(timeout)
        # A client that trickles bytes would otherwise renew the socket timeout forever.
        self._timer = threading.Timer(timeout, self._expire)
        self._timer.daemon = True
        self._timer.start()

    def finish(self) -> None:
        self._timer.cancel()
        super().finish()

    def _expire(self) -> None:
        with contextlib.suppress(OSError):
            self.connection.shutdown(socket.SHUT_RDWR)

    def log_message(self, format: str, *args: object) -> None:
        return

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        # The default page repeats parts of the malformed request.
        self._reply(code, {"error": "malformed_request"})

    def handle_expect_100(self) -> bool:
        # The default invites the body before authentication. _read_body does it later.
        self._continue_expected = True
        return True

    def parse_request(self) -> bool:
        """Answer here, for every verb, so that no request skips authentication."""
        if super().parse_request():
            try:
                self._authenticate()
                status, payload = self._dispatch()
                self._reply(status, payload)
            except _Refused as exc:
                self._reply(exc.status, {"error": exc.label}, exc.allow)
            except BackendError as exc:
                self._reply(exc.status, {"error": exc.label})
            except Exception:
                self._reply(500, {"error": "internal_error"})
        self.close_connection = True
        return False

    def _authenticate(self) -> None:
        headers = self.headers.get_all("Authorization") or []
        scheme, _, token = headers[0].partition(" ") if len(headers) == 1 else ("", "", "")
        expected = self._control.config.control_token.encode()
        matches = hmac.compare_digest(token.strip().encode(), expected)
        if scheme.lower() != "bearer" or not matches:
            raise _Refused(401, "unauthorized")

    def _apply(
        self, action: str, name: str = "", origin: str = ""
    ) -> tuple[int, dict[str, object]]:
        return self._control.apply(
            action, name, origin, listener_generation=self._listener_generation
        )

    def _dispatch(self) -> tuple[int, dict[str, object]]:
        if self.path == _BACKENDS:
            if self.command == "GET":
                if self._read_body():
                    raise _Refused(400, "unexpected_body")
                return self._apply("list")
            if self.command != "POST":
                raise _Refused(405, "method_not_allowed", "GET, POST")
            fields = _parse_object(self._read_body())
            if set(fields) != {"name", "origin"}:
                raise _Refused(400, "expected_name_and_origin")
            name, origin = fields["name"], fields["origin"]
            if not isinstance(name, str) or not isinstance(origin, str):
                raise _Refused(400, "fields_must_be_strings")
            return self._apply("register", name, origin)
        match = _ACTION_RE.fullmatch(self.path)
        if match is None:
            raise _Refused(404, "not_found")
        if self.command != "POST":
            raise _Refused(405, "method_not_allowed", "POST")
        if not _NAME_RE.fullmatch(match[1]):
            raise _Refused(400, "invalid_backend_identifier")
        raw = self._read_body()
        if raw and _parse_object(raw):
            raise _Refused(400, "unexpected_fields")
        return self._apply(match[2], match[1])

    def _read_body(self) -> bytes:
        lengths = self.headers.get_all("Content-Length") or ["0"]
        if (
            self.headers.get("Transfer-Encoding") is not None
            or len(lengths) != 1
            or not re.fullmatch(r"[0-9]{1,18}", lengths[0])
        ):
            raise _Refused(400, "invalid_content_length")
        length = int(lengths[0])
        if length > MAX_CONTROL_BODY_BYTES:
            raise _Refused(413, "request_body_too_large")
        try:
            if length and self._continue_expected:
                self.send_response_only(100)
                self.end_headers()
            raw = self.rfile.read(length)
        except OSError:
            raise _Refused(408, "request_body_timeout") from None
        if len(raw) != length:
            raise _Refused(400, "incomplete_request_body")
        self._body_pending = False
        return raw

    def _reply(self, status: int, payload: dict[str, object], allow: str | None = None) -> None:
        encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        with contextlib.suppress(OSError):
            self.send_response_only(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Connection", "close")
            if allow is not None:
                self.send_header("Allow", allow)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(encoded)
            if self._body_pending:
                # Closing with unread input resets the connection and can lose the reply.
                self.connection.shutdown(socket.SHUT_WR)
                left = _MAX_DISCARD_BYTES
                while left > 0 and (chunk := self.connection.recv(min(left, 16384))):
                    left -= len(chunk)


class GatewayControlServer:
    """Serve pool changes for one ``TurnRouter``, attached to a gateway or standalone."""

    def __init__(self, router: TurnRouter, config: GatewayControlConfig) -> None:
        self.config = config
        self._router = router
        # Held for all of start() and stop(), and always taken before the router lock.
        # apply() must never take it: with the router lock held, that could deadlock stop().
        self._lifecycle_lock = threading.Lock()
        self._serving = False
        # Handler threads can outlive their listener. Every start and stop moves this on.
        self._listener_generation = 0
        self._httpd: _ControlHTTPServer | None = None
        self._unix: _UnixListener | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int | None:
        """The bound TCP port, or None for a Unix socket or a stopped server."""
        if self._httpd is None or self._unix is not None:
            return None
        return int(self._httpd.socket.getsockname()[1])

    def _set_serving(self, serving: bool) -> int:
        with self._router.lock:
            self._serving = serving
            self._listener_generation += 1
            return self._listener_generation

    def apply(
        self, action: str, name: str = "", origin: str = "", *, listener_generation: int
    ) -> tuple[int, dict[str, object]]:
        """Make one change and report its result as a single step.

        Requests accepted by an earlier listener are refused, even after a restart.
        """
        with self._router.lock:
            if not self._serving or listener_generation != self._listener_generation:
                raise _Refused(503, "control_stopped")
            if action == "list":
                return 200, {"backends": self._router.backend_snapshot()}
            if action == "retire":
                self._router.retire_backend(name)
                return 200, {"backend": {"name": name, "retired": True}}
            if action == "register":
                self._router.add_backend(name, origin)
            else:
                self._router.transition(name, action == "ready")
            state = next(b for b in self._router.backend_snapshot() if b["name"] == name)
            return 201 if action == "register" else 200, {"backend": state}

    def start(self) -> None:
        with self._lifecycle_lock:
            self._start()

    def _start(self) -> None:
        if self._httpd is not None:
            return
        unix: _UnixListener | None = None
        if self.config.unix_socket is not None:
            unix = _UnixListener(self.config.unix_socket)
            listener = unix.sock
        else:
            assert self.config.host is not None
            listener = _tcp_listener(self.config.host, self.config.port)
        try:
            httpd = _ControlHTTPServer(listener, self, self._set_serving(True))
            thread = threading.Thread(
                target=httpd.serve_forever,
                args=(0.1,),
                name="swarmlab-gateway-control",
                daemon=True,
            )
            thread.start()
        except BaseException:
            self._set_serving(False)
            if unix is not None:
                unix.close()
            listener.close()
            raise
        self._httpd, self._unix, self._thread = httpd, unix, thread

    def stop(self) -> None:
        """Close the listener. Its requests change nothing after this returns."""
        with self._lifecycle_lock:
            self._stop()

    def _stop(self) -> None:
        self._set_serving(False)
        httpd, unix, thread = self._httpd, self._unix, self._thread
        self._httpd = self._unix = self._thread = None
        if httpd is not None:
            httpd.shutdown()
        if unix is not None:
            unix.close()
        if httpd is not None:
            httpd.server_close()
        if thread is not None:
            thread.join(timeout=5.0)

    def __enter__(self) -> GatewayControlServer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()
