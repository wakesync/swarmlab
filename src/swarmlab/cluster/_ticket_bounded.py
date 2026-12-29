"""Shared TigerStyle explicit bounds and fail-closed I/O helpers for cluster ticket modules."""

from __future__ import annotations

import contextlib
import errno
import json
import math
import os
import secrets
import selectors
import signal
import stat
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Never, TypeGuard, cast

MAX_FILE_BYTES = 4 * 1024 * 1024
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_JSON_DEPTH = 64
MAX_JSONL_LINES = 100_000
MAX_JSONL_LINE_BYTES = 1 * 1024 * 1024
MAX_DIR_ENTRIES = 16_384
MAX_READ_CHUNK_BYTES = 65_536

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

_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)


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
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}")
    return value


def require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    """Validate that ``value`` is a strict non-bool finite number within bounds."""
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)  # type: ignore[arg-type]
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if min_value is not None:
        if strict_min and result <= min_value:
            raise ValueError(f"{name} must be > {min_value}")
        if not strict_min and result < min_value:
            raise ValueError(f"{name} must be >= {min_value}")
    if max_value is not None and result > max_value:
        raise ValueError(f"{name} must be <= {max_value}")
    return result


def require_bounded_str(
    value: object,
    name: str,
    *,
    max_bytes: int,
    allow_empty: bool = False,
    allow_newlines: bool = True,
) -> str:
    """Validate a string without NUL bytes and bounded by UTF-8 byte length."""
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
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    if not allow_empty and not value:
        raise ValueError(f"{name} must not be empty")
    sanitized = value.encode("utf-8", "backslashreplace").decode("utf-8").replace("\x00", "\\x00")
    if len(sanitized.encode("utf-8")) > max_bytes:
        raise ValueError(f"{name} exceeds {max_bytes} bytes")
    return sanitized


def _reject_nonfinite(_token: str) -> Never:
    raise ValueError("non-finite JSON constant")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON float")
    return value


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def check_json_depth(value: object, max_depth: int = MAX_JSON_DEPTH) -> None:
    """Iteratively verify container nesting depth does not exceed ``max_depth``."""
    require_int(max_depth, "max_depth", min_value=1, max_value=1024)
    stack: list[tuple[object, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, Mapping):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds {max_depth}")
            for child in cast(Mapping[object, object], current).values():
                if isinstance(child, (Mapping, list, tuple)):
                    stack.append((cast(object, child), next_depth))
        elif isinstance(current, (list, tuple)):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds {max_depth}")
            for child in cast(Sequence[object], current):
                if isinstance(child, (Mapping, list, tuple)):
                    stack.append((cast(object, child), next_depth))


def strict_json_loads(
    raw: str | bytes,
    *,
    max_bytes: int = MAX_JSON_BYTES,
    max_depth: int = MAX_JSON_DEPTH,
) -> Any:
    """Parse strict finite JSON with byte-size, duplicate-key, and nesting-depth bounds."""
    require_int(max_bytes, "max_bytes", min_value=1, max_value=256 * 1024 * 1024)
    require_int(max_depth, "max_depth", min_value=1, max_value=1024)
    if is_bytes(raw):
        if len(raw) > max_bytes:
            raise ValueError(f"JSON payload exceeds {max_bytes} bytes")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("invalid UTF-8 in JSON payload") from exc
    elif is_str(raw):
        if len(raw) > max_bytes or len(raw.encode("utf-8")) > max_bytes:
            raise ValueError(f"JSON payload exceeds {max_bytes} bytes")
        text = raw
    else:
        raise ValueError("JSON input must be str or bytes")
    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_nonfinite,
            parse_float=_parse_finite_float,
            object_pairs_hook=_unique_pairs,
        )
    except RecursionError as exc:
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
    """Serialize strict finite JSON (``allow_nan=False``) with depth and optional byte-size bounds."""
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
    raw_path = os.fspath(path)
    if "\x00" in raw_path:
        raise ValueError("path must not contain NUL bytes")
    fd = os.open(raw_path, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC)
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
    fd, _ = open_regular_readonly(path, max_bytes=max_bytes)
    try:
        chunks = bytearray()
        with os.fdopen(fd, "rb", closefd=False) as stream:
            while True:
                remaining = max_bytes + 1 - len(chunks)
                block = stream.read(min(MAX_READ_CHUNK_BYTES, remaining))
                if not block:
                    break
                chunks.extend(block)
                if len(chunks) > max_bytes:
                    raise ValueError(f"file exceeds {max_bytes} bytes")
        return bytes(chunks)
    finally:
        os.close(fd)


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
    physical_lines = 0
    total_bytes = 0
    try:
        with os.fdopen(fd, "rb", closefd=False) as stream:
            while True:
                raw_line = stream.readline(max_line_bytes + 1)
                if not raw_line:
                    break
                if len(raw_line) > max_line_bytes:
                    raise ValueError(f"JSONL line exceeds {max_line_bytes} bytes")
                physical_lines += 1
                if physical_lines > max_lines:
                    raise ValueError(f"JSONL exceeds {max_lines} lines")
                total_bytes += len(raw_line)
                if total_bytes > max_file_bytes:
                    raise ValueError(f"JSONL exceeds {max_file_bytes} bytes")
                stripped = raw_line.strip()
                if not stripped:
                    continue
                rows.append(
                    strict_json_loads(stripped, max_bytes=max_line_bytes, max_depth=max_depth)
                )
        return rows
    finally:
        os.close(fd)


def scan_directory_bounded(path: Path, *, max_entries: int = MAX_DIR_ENTRIES) -> list[str]:
    """Scan a directory with O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC and an explicit entry cap."""
    require_int(max_entries, "max_entries", min_value=0, max_value=1_000_000)
    raw_path = os.fspath(path)
    if "\x00" in raw_path:
        raise ValueError("path must not contain NUL bytes")
    dir_fd = os.open(raw_path, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC)
    names: list[str] = []
    try:
        with os.scandir(dir_fd) as entries:
            for entry in entries:
                if len(names) >= max_entries:
                    raise ValueError(f"directory exceeds {max_entries} entries")
                names.append(entry.name)
        return names
    finally:
        os.close(dir_fd)


def best_effort_fsync_dir(dir_fd: int) -> None:
    """Sync parent directory metadata, tolerating filesystems that reject directory fsync."""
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
    parent = path.parent
    dir_fd = os.open(os.fspath(parent), os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC)
    tmp_name = f".tmp-{secrets.token_hex(16)}"
    created_tmp = False
    try:
        try:
            existing = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            if exclusive:
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), raw_path)
            if not stat.S_ISREG(existing.st_mode):
                raise ValueError("refusing to overwrite non-regular file or symlink")

        fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC,
            0o600,
            dir_fd=dir_fd,
        )
        created_tmp = True
        try:
            with os.fdopen(fd, "wb", closefd=False) as stream:
                stream.write(data)
                stream.flush()
                os.fchmod(fd, mode)
                os.fsync(fd)
        finally:
            os.close(fd)

        if exclusive:
            os.link(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd, follow_symlinks=False)
            os.unlink(tmp_name, dir_fd=dir_fd)
            created_tmp = False
        else:
            os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            created_tmp = False
        best_effort_fsync_dir(dir_fd)
    except BaseException:
        if created_tmp:
            with contextlib.suppress(FileNotFoundError, OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)
        raise
    finally:
        os.close(dir_fd)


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
