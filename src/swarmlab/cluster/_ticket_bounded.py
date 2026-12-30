"""Shared TigerStyle explicit bounds and fail-closed I/O helpers for cluster ticket modules."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import secrets
import selectors
import signal
import stat
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeGuard

from swarmlab.common import bounded_io as io

MAX_FILE_BYTES = 4 * 1024 * 1024
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_JSON_DEPTH = 64
MAX_JSONL_LINES = 100_000
MAX_JSONL_LINE_BYTES = 1 * 1024 * 1024
MAX_DIR_ENTRIES = 16_384
MAX_READ_CHUNK_BYTES = io.DEFAULT_READ_CHUNK_BYTES

MAX_SUBPROCESS_ARGS = 512
MAX_SUBPROCESS_STDIN_BYTES = 16 * 1024 * 1024
MAX_SUBPROCESS_STDOUT_BYTES = 8 * 1024 * 1024
MAX_SUBPROCESS_STDERR_BYTES = 1 * 1024 * 1024
MAX_SUBPROCESS_TIMEOUT_S = 300.0
_PIPE_WRITE_CHUNK = 4096
_PIPE_READ_CHUNK = 65_536

MAX_SQLITE_DB_BYTES = 256 * 1024 * 1024
MAX_SQLITE_WAL_BYTES = 128 * 1024 * 1024
MAX_SQLITE_LENGTH = 16 * 1024 * 1024


class SubprocessOutputLimitError(ValueError):
    """Raised when a subprocess exceeds its bounded stdout or stderr byte cap."""


def is_str(value: object) -> TypeGuard[str]:
    """Runtime string check safe under strict pyright narrowing."""
    return isinstance(value, str)


def is_bytes(value: object) -> TypeGuard[bytes]:
    """Runtime bytes check safe under strict pyright narrowing."""
    return isinstance(value, bytes)


def require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate that ``value`` is a strict non-bool int within optional inclusive bounds."""
    return io.require_int(value, name, low=min_value, high=max_value)


def require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    """Validate that ``value`` is a strict non-bool finite number within bounds."""
    return io.require_finite_float(
        value, name, low=min_value, high=max_value, low_inclusive=not strict_min
    )


def require_bounded_str(
    value: object,
    name: str,
    *,
    max_bytes: int,
    allow_empty: bool = False,
    allow_newlines: bool = True,
) -> str:
    """Validate a string without NUL bytes and bounded by UTF-8 byte length.

    Unlike ``bounded_io.require_clean_text``, this accepts ``str`` subclasses such as ``StrEnum``
    and names the violated rule, which the publisher reports.
    """
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    if not allow_empty and not value:
        raise ValueError(f"{name} must not be empty")
    if "\x00" in value:
        raise ValueError(f"{name} must not contain NUL bytes")
    if not allow_newlines and ("\n" in value or "\r" in value):
        raise ValueError(f"{name} must not contain newlines")
    if len(value.encode("utf-8")) > max_bytes:
        raise ValueError(f"{name} exceeds {max_bytes} bytes")
    return value


def sanitize_bounded_text(
    value: object,
    name: str,
    *,
    max_bytes: int,
    allow_empty: bool = False,
) -> str:
    """Sanitize untrusted text by escaping NUL bytes and lone surrogates, failing closed if UTF-8 length exceeds ``max_bytes``."""
    # The shared helper takes only exact strings. Subclasses are accepted here.
    plain = str.__str__(value) if isinstance(value, str) else value
    return io.sanitize_bounded_text(plain, name, max_bytes=max_bytes, allow_empty=allow_empty)


def check_json_depth(value: object, max_depth: int = MAX_JSON_DEPTH) -> None:
    """Iteratively verify container nesting depth does not exceed ``max_depth``."""
    require_int(max_depth, "max_depth", min_value=1, max_value=1024)
    try:
        io.check_json_tree(value, max_depth=max_depth, check_finite_floats=False)
    except io.JSONNestingError as exc:
        raise ValueError(f"JSON nesting depth exceeds {max_depth}") from exc


def strict_json_loads(
    raw: str | bytes,
    *,
    max_bytes: int = MAX_JSON_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
) -> Any:
    """Parse strict finite JSON with byte-size, duplicate-key, and nesting-depth bounds."""
    require_int(max_bytes, "max_bytes", min_value=1, max_value=256 * 1024 * 1024)
    require_int(max_depth, "max_depth", min_value=1, max_value=1024)
    if not is_bytes(raw) and not is_str(raw):
        raise ValueError("JSON input must be str or bytes")
    if len(raw) > max_bytes:
        raise ValueError(f"JSON payload exceeds {max_bytes} bytes")
    # Encoding here keeps UnicodeEncodeError for lone surrogates.
    payload = raw.encode("utf-8") if is_str(raw) else raw
    try:
        parsed = io.loads_strict_json(payload, max_bytes=max_bytes)
    except io.FileSizeLimitError as exc:
        raise ValueError(f"JSON payload exceeds {max_bytes} bytes") from exc
    except UnicodeDecodeError as exc:
        raise ValueError("invalid UTF-8 in JSON payload") from exc
    except io.JSONNestingError as exc:
        raise ValueError(f"JSON nesting depth exceeds {max_depth}") from exc
    check_json_depth(parsed, max_depth)
    return parsed


def strict_json_dumps(
    obj: object,
    *,
    max_bytes: int | None = None,
    max_depth: int = MAX_JSON_DEPTH,
    sort_keys: bool = False,
    indent: int | None = None,
) -> str:
    """Serialize strict finite JSON (``allow_nan=False``) with depth and optional byte-size bounds.

    Unlike ``bounded_io.dumps_strict_json``, lone surrogates are escaped and not refused.
    """
    check_json_depth(obj, max_depth)
    text = json.dumps(obj, allow_nan=False, sort_keys=sort_keys, indent=indent)
    if max_bytes is not None:
        require_int(max_bytes, "max_bytes", min_value=1, max_value=256 * 1024 * 1024)
        if len(text.encode("utf-8")) > max_bytes:
            raise ValueError(f"serialized JSON exceeds {max_bytes} bytes")
    return text


def open_regular_readonly(path: Path, *, max_bytes: int = MAX_FILE_BYTES) -> tuple[int, int]:
    """Open an existing regular file without following symlinks and verify its byte size."""
    require_int(max_bytes, "max_bytes", min_value=0, max_value=256 * 1024 * 1024)
    fd = io.open_regular_file(path, walk_ancestors=False)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("path is not a regular file")
        if info.st_size > max_bytes:
            raise ValueError(f"file exceeds {max_bytes} bytes")
        return fd, info.st_size
    except BaseException:
        os.close(fd)
        raise


def read_regular_bytes(path: Path, *, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    """Read a regular file safely with no-follow open, fstat verification, and byte cap."""
    try:
        return io.read_regular_bytes(path, max_bytes=max_bytes, walk_ancestors=False)
    except io.FileSizeLimitError as exc:
        raise ValueError(f"file exceeds {max_bytes} bytes") from exc


def read_jsonl_bounded(
    path: Path,
    *,
    max_lines: int = MAX_JSONL_LINES,
    max_line_bytes: int = MAX_JSONL_LINE_BYTES,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
) -> list[Any]:
    """Stream-read JSONL enforcing physical line-byte and line-count caps before stripping."""
    require_int(max_lines, "max_lines", min_value=1, max_value=10_000_000)
    require_int(max_line_bytes, "max_line_bytes", min_value=1, max_value=64 * 1024 * 1024)
    fd, _ = open_regular_readonly(path, max_bytes=max_file_bytes)
    rows: list[Any] = []
    with io.open_regular_stream_fd(fd, max_bytes=max_file_bytes) as (stream, _):
        # The line limit includes the newline, so it must not be stripped first.
        lines = io.iter_bounded_stream_lines(
            stream,
            name="JSONL",
            max_file_bytes=max_file_bytes,
            max_line_bytes=max_line_bytes,
            max_lines=max_lines,
            strip_lf=False,
        )
        try:
            for _, raw_line in lines:
                stripped = raw_line.strip()
                if stripped:
                    rows.append(
                        strict_json_loads(stripped, max_bytes=max_line_bytes, max_depth=max_depth)
                    )
        except io.FileSizeLimitError:
            raise
        except io.BoundedIOError as exc:
            raise ValueError(f"JSONL exceeds {max_lines} lines") from exc
    return rows


def scan_directory_bounded(path: Path, *, max_entries: int = MAX_DIR_ENTRIES) -> list[str]:
    """Scan a directory with O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC and an explicit entry cap."""
    require_int(max_entries, "max_entries", min_value=0, max_value=1_000_000)
    with io.open_directory_nofollow(path) as dir_fd:
        try:
            return [entry.name for entry in io.scan_dir_fd(dir_fd, max_entries=max_entries)]
        except io.BoundedIOError as exc:
            raise ValueError(f"directory exceeds {max_entries} entries") from exc


def best_effort_fsync_dir(dir_fd: int) -> None:
    """Sync parent directory metadata, tolerating filesystems that reject directory fsync.

    Syncs ``dir_fd`` itself. ``bounded_io.sync_directory_fd`` reopens it, which would turn an
    ignored ``EBADF`` into a ``PermissionError`` for a search-only directory after the commit.
    """
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.EROFS, errno.EBADF, errno.EPERM):
            raise


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    max_bytes: int = MAX_FILE_BYTES,
    mode: int = 0o600,
    exclusive: bool = False,
) -> None:
    """Atomically write bytes via O_CREAT | O_EXCL temp file, fsync, and no-symlink target check."""
    require_int(max_bytes, "max_bytes", min_value=0, max_value=256 * 1024 * 1024)
    if not is_bytes(data):
        raise ValueError("data must be bytes")
    if len(data) > max_bytes:
        raise ValueError(f"write payload exceeds {max_bytes} bytes")
    raw_path = os.fspath(path)
    if "\x00" in raw_path:
        raise ValueError("path must not contain NUL bytes")
    name = path.name
    if not name or name in (".", ".."):
        raise ValueError("invalid target file name")
    tmp_name = f".tmp-{secrets.token_hex(16)}"
    with io.open_directory_nofollow(path.parent) as dir_fd:
        try:
            existing = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            if exclusive:
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), raw_path)
            if not stat.S_ISREG(existing.st_mode):
                raise ValueError("refusing to overwrite non-regular file or symlink")

        # Not bounded_io.atomic_write_at_fd: a real directory sync error such as EIO must be
        # raised here, while a filesystem without directory fsync must still work.
        io.write_new_at_fd(dir_fd, tmp_name, data, mode=mode, durable=True)
        renamed = False
        try:
            if exclusive:
                os.link(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd, follow_symlinks=False)
            else:
                os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                renamed = True
        finally:
            # Replacement consumes the staging name. A later file there is not ours.
            if not renamed:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name, dir_fd=dir_fd)
        best_effort_fsync_dir(dir_fd)


def run_bounded(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    data: bytes | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = 120.0,
    check: bool = False,
    max_stdout_bytes: int = MAX_SUBPROCESS_STDOUT_BYTES,
    max_stderr_bytes: int = MAX_SUBPROCESS_STDERR_BYTES,
    max_stdin_bytes: int = MAX_SUBPROCESS_STDIN_BYTES,
) -> subprocess.CompletedProcess[bytes]:
    """Run a subprocess in its own process group with bounded I/O and hard timeout cleanup."""
    argv = tuple(args)
    if not argv or len(argv) > MAX_SUBPROCESS_ARGS:
        raise ValueError(f"subprocess argv must have 1..{MAX_SUBPROCESS_ARGS} arguments")
    for item in argv:
        if not is_str(item) or "\x00" in item:
            raise ValueError("subprocess arguments must be strings without NUL bytes")
    timeout_s = require_finite_float(
        timeout,
        "timeout",
        min_value=0.0,
        max_value=MAX_SUBPROCESS_TIMEOUT_S,
        strict_min=True,
    )
    require_int(max_stdout_bytes, "max_stdout_bytes", min_value=0, max_value=256 * 1024 * 1024)
    require_int(max_stderr_bytes, "max_stderr_bytes", min_value=0, max_value=256 * 1024 * 1024)
    require_int(max_stdin_bytes, "max_stdin_bytes", min_value=0, max_value=256 * 1024 * 1024)
    if data is not None:
        if not is_bytes(data):
            raise ValueError("subprocess stdin data must be bytes")
        if len(data) > max_stdin_bytes:
            raise ValueError(f"subprocess stdin exceeds {max_stdin_bytes} bytes")

    deadline = time.monotonic() + timeout_s
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    # Create the selector before spawning so selector failure cannot leak a child.
    with selectors.DefaultSelector() as sel, contextlib.ExitStack() as stack:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=dict(env) if env is not None else None,
            stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            close_fds=True,
        )
        try:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stack.callback(stream.close)
                    os.set_blocking(stream.fileno(), False)
            assert proc.stdout is not None and proc.stderr is not None
            sel.register(
                proc.stdout, selectors.EVENT_READ, (stdout_buf, max_stdout_bytes, "stdout")
            )
            sel.register(
                proc.stderr, selectors.EVENT_READ, (stderr_buf, max_stderr_bytes, "stderr")
            )
            pending = memoryview(data) if data is not None else memoryview(b"")
            if proc.stdin is not None:
                if pending:
                    sel.register(proc.stdin, selectors.EVENT_WRITE, None)
                else:
                    proc.stdin.close()

            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(
                        argv, timeout_s, output=bytes(stdout_buf), stderr=bytes(stderr_buf)
                    )
                ready = sel.select(remaining)
                if not ready:
                    raise subprocess.TimeoutExpired(
                        argv, timeout_s, output=bytes(stdout_buf), stderr=bytes(stderr_buf)
                    )
                for key, events in ready:
                    if events & selectors.EVENT_WRITE:
                        try:
                            written = os.write(key.fd, pending[:_PIPE_WRITE_CHUNK])
                            pending = pending[written:]
                        except (BlockingIOError, InterruptedError):
                            continue
                        except BrokenPipeError:
                            pending = pending[:0]
                        if not pending:
                            sel.unregister(key.fd)
                            if proc.stdin is not None:
                                proc.stdin.close()
                    else:
                        buf, limit, label = key.data
                        try:
                            chunk = os.read(key.fd, _PIPE_READ_CHUNK)
                        except (BlockingIOError, InterruptedError):
                            continue
                        if not chunk:
                            sel.unregister(key.fd)
                            continue
                        if len(buf) + len(chunk) > limit:
                            raise SubprocessOutputLimitError(
                                f"subprocess {label} exceeds {limit} bytes"
                            )
                        buf.extend(chunk)

            # EOF on pipes does not guarantee child exit; wait with WNOWAIT so PID stays reserved.
            while not os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(
                        argv, timeout_s, output=bytes(stdout_buf), stderr=bytes(stderr_buf)
                    )
                time.sleep(0.005)
        finally:
            try:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
            finally:
                proc.wait()

    result = subprocess.CompletedProcess(
        argv, proc.returncode, bytes(stdout_buf), bytes(stderr_buf)
    )
    if check and result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode, argv, output=result.stdout, stderr=result.stderr
        )
    return result
