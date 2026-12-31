"""Bounded POSIX I/O for sandbox support modules."""

import contextlib
import os
import selectors
import signal
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from swarmlab.common import bounded_io as io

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
    # Encoding here keeps UnicodeEncodeError for lone surrogates.
    raw = text.encode() if isinstance(text, str) else text
    return io.loads_strict_json(
        raw, max_bytes=MAX_JSON_BYTES, max_depth=MAX_JSON_DEPTH, pre_scan_depth=True
    )


def directory(path: Path, *, root: Path | None = None, search_only: bool = False) -> int:
    """Open a directory without following symlinks below ``root``. The caller owns the result."""
    if len(path.parts) > MAX_DEPTH or ".." in path.parts:
        raise ValueError("unsafe directory")
    base = root if root is not None else Path(path.anchor or ".")
    relative = path.relative_to(base)
    # Resolve trusted ancestors only. Even the base leaf must not be a link.
    anchor = Path(os.path.realpath(base.parent)) / base.name
    with io.open_directory_walk(
        anchor, relative, readable=not search_only, max_depth=MAX_DEPTH
    ) as fd:
        return os.dup(fd)


def entries(path: Path, *, root: Path | None = None) -> list[Path]:
    fd = directory(path, root=root)
    try:
        return [path / entry.name for entry in io.scan_dir_fd(fd, max_entries=MAX_ENTRIES)]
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
    return io.read_regular_fd(fd, max_bytes=limit, max_bytes_ceiling=None)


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
    # A durable write needs a readable parent, so an unsyncable one fails before staging.
    parent = directory(path.parent, root=root, search_only=not durable)
    try:
        # SnapshotStore removes stale files with this prefix.
        io.atomic_write_at_fd(
            parent,
            path.name,
            data,
            mode=mode,
            mode_policy="force",
            exclusive=True,
            durable=durable,
            temp_prefix=".pending-",
        )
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
