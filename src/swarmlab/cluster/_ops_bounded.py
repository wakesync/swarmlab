"""Shared file, JSON and HTTP boundaries for the cluster ops modules.

Only the last path component is checked for symlinks. The directory above it is chosen by the
operator and may itself be reached through one, such as ``/var/run``.
"""

from __future__ import annotations

import errno
import os
import secrets
import socket
import stat
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from http.client import HTTPConnection, HTTPResponse, HTTPSConnection
from pathlib import Path
from threading import Event, Thread
from typing import Any, cast
from urllib.request import (
    HTTPHandler,
    HTTPRedirectHandler,
    HTTPSHandler,
    OpenerDirector,
    ProxyHandler,
    Request,
    build_opener,
)

from swarmlab.common import bounded_io as io

MAX_JSON_DEPTH = 32
MAX_JSON_NODES = 4_000_000
_CUT_RETRY_S = 0.05

_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC


def read_file(path: Path, *, max_bytes: int, what: str) -> bytes:
    """Read one bounded regular file. ``OSError`` passes through, as for a missing file."""
    try:
        fd = io.open_regular_file(path, walk_ancestors=False)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"refusing symlink {what} path: {path}") from exc
        raise
    try:
        stream = io.fdopen_regular_fd(fd, max_bytes=max_bytes, max_bytes_ceiling=None)
    except io.FileSizeLimitError as exc:
        raise ValueError(f"{what} file exceeds maximum size ({max_bytes} bytes)") from exc
    except io.UnsafeFileError as exc:
        raise ValueError(f"{what} path must be a regular file: {path}") from exc
    with stream:
        data: bytes = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"{what} file exceeds maximum size ({max_bytes} bytes)")
    return data


def check_target(target: Path, what: str, *, dir_fd: int | None = None) -> None:
    """Refuse to replace anything except a regular file."""
    try:
        mode = os.stat(
            target if dir_fd is None else target.name, dir_fd=dir_fd, follow_symlinks=False
        ).st_mode
    except FileNotFoundError:
        return
    if stat.S_ISLNK(mode):
        raise ValueError(f"refusing to overwrite symlink {what} path: {target}")
    if stat.S_ISDIR(mode):
        raise ValueError(f"{what} path is a directory: {target}")
    if not stat.S_ISREG(mode):
        raise ValueError(f"{what} path must be a regular file: {target}")


def write_file(target: Path, data: bytes, *, max_bytes: int, what: str, mode: int = 0o600) -> Path:
    """Atomically replace ``target`` with fsynced bytes. An error leaves the old file."""
    check_target(target, what)
    if len(data) > max_bytes:
        raise ValueError(f"{what} payload exceeds maximum size ({len(data)} > {max_bytes} bytes)")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Not the shared directory helpers: they refuse a symlinked parent.
    parent = os.open(target.parent, _DIRECTORY_FLAGS)
    try:
        temp = f".swarmlab-{secrets.token_hex(16)}.tmp"
        # The new mode never depends on the old file, and the umask may only narrow it.
        io.write_new_at_fd(parent, temp, data, mode=mode, mode_policy="umask", durable=True)
        try:
            check_target(target, what, dir_fd=parent)
            os.replace(temp, target.name, src_dir_fd=parent, dst_dir_fd=parent)
        except BaseException:
            with suppress(OSError):
                os.unlink(temp, dir_fd=parent)
            raise
        # The new file is already visible, so a failure here must not report a failed write.
        with suppress(OSError):
            os.fsync(parent)
    finally:
        os.close(parent)
    return target


def check_tree(
    value: object, *, max_depth: int = MAX_JSON_DEPTH, max_nodes: int = MAX_JSON_NODES
) -> None:
    """Bound a parsed document. Shared YAML nodes count once per reference."""
    try:
        # This limit does not count the root, the shared one does.
        io.check_json_tree(value, max_depth=max_depth, max_nodes=max_nodes + 1)
    except io.JSONNestingError as exc:
        raise ValueError("nesting depth exceeded") from exc
    except io.JSONNodeLimitError as exc:
        raise ValueError("too many values") from exc
    except io.BoundedIOError as exc:
        raise ValueError("non-finite number") from exc


def loads_json(raw: bytes, *, max_depth: int = MAX_JSON_DEPTH) -> object:
    """Parse UTF-8 JSON without duplicate keys, non-finite numbers or deep nesting."""
    try:
        # Decoded here, so that a bytearray is held to UTF-8 as well.
        value: object = io.loads_strict_json(raw.decode("utf-8"))
    except io.JSONNestingError as exc:
        raise ValueError("nesting depth exceeded") from exc
    check_tree(value, max_depth=max_depth)
    return value


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


class Connections(HTTPHandler, HTTPSHandler):
    """Keeps the current connection, so that a watchdog can cut it. One request at a time."""

    def __init__(self) -> None:
        super().__init__()
        self.current: HTTPConnection | None = None
        # The connection gives its socket up once the response headers are in.
        self.body: socket.socket | None = None

    def opener(self) -> OpenerDirector:
        """Ignores proxy variables, which could intercept a private probe or leak its token."""
        return build_opener(ProxyHandler({}), _NoRedirect(), self)

    # Not ``_open``: urllib registers every ``<scheme>_open`` method, even for an empty scheme.
    def _open_connection(self, kind: type[HTTPConnection], req: Request) -> HTTPResponse:
        def connect(host: str, **kwargs: Any) -> HTTPConnection:
            self.body = None
            self.current = kind(host, **kwargs)
            return self.current

        response = self.do_open(cast(Callable[..., HTTPConnection], connect), req)
        raw = getattr(getattr(response, "fp", None), "raw", None)
        sock = getattr(raw, "_sock", None)
        if isinstance(sock, socket.socket):
            self.body = sock
        return response

    def http_open(self, req: Request) -> HTTPResponse:
        return self._open_connection(HTTPConnection, req)

    def https_open(self, req: Request) -> HTTPResponse:
        return self._open_connection(HTTPSConnection, req)

    @contextmanager
    def cut_after(self, seconds: float) -> Generator[None]:
        """The socket timeout restarts on every byte, so a slow trickle needs its own limit."""
        finished, expired = Event(), Event()

        def watch() -> None:
            if finished.wait(seconds):
                return
            expired.set()
            # Repeat: at the deadline the connection may not have a socket yet.
            while True:
                sock = self.body or (None if self.current is None else self.current.sock)
                if sock is not None:
                    with suppress(OSError):
                        sock.shutdown(socket.SHUT_RDWR)
                if finished.wait(_CUT_RETRY_S):
                    return

        watchdog = Thread(target=watch, name="swarmlab-fetch-deadline", daemon=True)
        watchdog.start()
        try:
            yield
        except Exception as exc:
            if expired.is_set():
                raise TimeoutError("response deadline exceeded") from exc
            raise
        finally:
            finished.set()
            watchdog.join()
        # A cut connection reads like a normal end of body.
        if expired.is_set():
            raise TimeoutError("response deadline exceeded")
