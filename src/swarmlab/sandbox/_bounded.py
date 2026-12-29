"""Bounded POSIX I/O for sandbox support modules."""

import contextlib
import json
import math
import os
import secrets
import selectors
import signal
import stat
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from typing import Any


def _number(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite number")
    return value


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


MAX_JSON_BYTES = 16 << 20
MAX_JSON_DEPTH = 64
MAX_ENTRIES = 65536
MAX_DEPTH = 128
MAX_PIPE_BYTES = 256 << 20
MAX_TIMEOUT_S = 3600
MAX_FILE_BYTES = 16 << 30
DIR = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
SAFE_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
READ = os.O_RDONLY | SAFE_FLAGS


def loads(text: str | bytes) -> Any:
    if len(text) > MAX_JSON_BYTES:
        raise ValueError("oversized JSON")
    if isinstance(text, bytes):
        text = text.decode()
    if len(text.encode()) > MAX_JSON_BYTES:
        raise ValueError("oversized JSON")
    depth = 0
    quoted = escape = False
    for char in text:
        if escape:
            escape = False
        elif quoted and char == "\\":
            escape = True
        elif char == '"':
            quoted = not quoted
        elif not quoted:
            depth += int(char in "[{") - int(char in "]}")
            if depth > MAX_JSON_DEPTH:
                raise ValueError("JSON depth exceeded")
    return json.loads(text, parse_float=_number, parse_constant=_number, object_pairs_hook=_unique)


def directory(path: Path, *, root: Path | None = None, search_only: bool = False) -> int:
    if len(path.parts) > MAX_DEPTH or ".." in path.parts:
        raise ValueError("unsafe directory")
    base = root if root is not None else Path(path.anchor or ".")
    parts = path.relative_to(base).parts
    # Resolve trusted ancestors only. Even the base leaf must not be a link.
    anchor = Path(os.path.realpath(base.parent)) / base.name
    search = DIR | getattr(os, "O_PATH", os.O_RDONLY)
    leaf = search if search_only else DIR
    fd = os.open(anchor, search if parts else leaf)
    try:
        for i, part in enumerate(parts):
            child = os.open(part, leaf if i + 1 == len(parts) else search, dir_fd=fd)
            prev, fd = fd, child
            os.close(prev)
        return fd
    except BaseException:
        os.close(fd)
        raise


def entries(path: Path, *, root: Path | None = None) -> list[Path]:
    fd = directory(path, root=root)
    try:
        result: list[Path] = []
        with os.scandir(fd) as scan:
            for entry in scan:
                if len(result) >= MAX_ENTRIES:
                    raise ValueError("entry limit exceeded")
                result.append(path / entry.name)
        return result
    finally:
        os.close(fd)


def open_file(path: Path, flags: int = os.O_RDONLY, *, root: Path | None = None) -> int:
    if not path.name or path.name in (".", ".."):
        raise ValueError("unsafe path")
    parent = directory(path.parent, root=root, search_only=True)
    try:
        return os.open(path.name, flags | SAFE_FLAGS, 0o600, dir_fd=parent)
    finally:
        os.close(parent)


def read_fd(fd: int, limit: int) -> bytes:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise ValueError("unsafe or oversized input")
    with os.fdopen(fd, "rb", closefd=False) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("oversized input")
    return data


def read(path: Path, limit: int = MAX_JSON_BYTES, *, root: Path | None = None) -> bytes:
    fd = open_file(path, root=root)
    try:
        return read_fd(fd, limit)
    finally:
        os.close(fd)


def publish(
    path: Path, data: bytes, mode: int = 0o644, *, durable: bool = False, root: Path | None = None
) -> None:
    if not path.name or path.name in (".", ".."):
        raise ValueError("unsafe path")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("oversized file")
    tmp = ".pending-" + secrets.token_hex(16)
    parent = directory(path.parent, root=root, search_only=not durable)
    try:
        fd = os.open(
            tmp,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent,
        )
        try:
            try:
                with os.fdopen(fd, "wb", closefd=False) as stream:
                    stream.write(data)
                    stream.flush()
                    os.fchmod(fd, mode)
                    if durable:
                        os.fsync(fd)
            finally:
                os.close(fd)
            # Preserve exclusive creation, including against racing symlinks.
            os.link(tmp, path.name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
        finally:
            os.unlink(tmp, dir_fd=parent)
        if durable:
            with suppress(OSError):
                os.fsync(parent)
    finally:
        os.close(parent)


def run(
    args: Any,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    input: bytes | None = None,
    check: bool = False,
    timeout: float = 60,
    capture_output: bool = True,
    text: bool = False,
    max_pipe_bytes: int = MAX_PIPE_BYTES,
    graceful_stop: bool = False,
) -> subprocess.CompletedProcess[Any]:
    if not capture_output:
        raise ValueError("capture_output must be True")
    if (
        type(max_pipe_bytes) is not int
        or max_pipe_bytes < 0
        or type(timeout) not in (float, int)
        or not 0 < timeout <= MAX_TIMEOUT_S
        or (input and len(input) > MAX_PIPE_BYTES)
    ):
        raise ValueError("invalid command budget")
    pending = memoryview(input or b"")
    end = time.monotonic() + timeout
    out, err = bytearray(), bytearray()
    with selectors.DefaultSelector() as sel, contextlib.ExitStack() as stack:
        p = subprocess.Popen(
            args,
            cwd=cwd,
            env=env,
            start_new_session=True,
            stdin=subprocess.PIPE if input else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            for stream in (p.stdin, p.stdout, p.stderr):
                if stream is not None:
                    stack.callback(stream.close)
            assert p.stdout is not None and p.stderr is not None
            sel.register(p.stdout, selectors.EVENT_READ, out)
            sel.register(p.stderr, selectors.EVENT_READ, err)
            if input and p.stdin:
                sel.register(p.stdin, selectors.EVENT_WRITE)
            while sel.get_map():
                left = end - time.monotonic()
                if left <= 0 or not (ready := sel.select(left)):
                    raise subprocess.TimeoutExpired(args, timeout)
                for key, events in ready:
                    if events & selectors.EVENT_WRITE:
                        try:
                            pending = pending[os.write(key.fd, pending[:4096]) :]
                        except BrokenPipeError:
                            pending = pending[:0]
                        if not pending:
                            sel.unregister(key.fd)
                            assert p.stdin is not None
                            p.stdin.close()
                    else:
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            sel.unregister(key.fd)
                        elif len(key.data) + len(chunk) > max_pipe_bytes:
                            raise ValueError("command output exceeds limit")
                        else:
                            key.data.extend(chunk)
            # EOF need not mean exit. WNOWAIT keeps the PID reserved for killpg.
            while not os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                if time.monotonic() >= end:
                    raise subprocess.TimeoutExpired(args, timeout)
                time.sleep(0.005)
        except BaseException:
            if graceful_stop:
                # The scan supervisor owns a separate worker group. Let it reap first.
                with suppress(ProcessLookupError):
                    os.kill(p.pid, signal.SIGTERM)
                grace = time.monotonic() + 1
                while time.monotonic() < grace:
                    if os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                        break
                    time.sleep(0.005)
            raise
        finally:
            try:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)
            finally:
                p.wait()
    result = subprocess.CompletedProcess(
        args,
        p.returncode,
        out.decode() if text else bytes(out),
        err.decode(errors="replace") if text else bytes(err),
    )
    if check:
        result.check_returncode()
    return result
