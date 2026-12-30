"""Shared TigerStyle bounds, strict JSON, FD-safe I/O, and atomic publish helpers for RLVR."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import math
import os
import secrets
import stat
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, BinaryIO, TypeGuard

from swarmlab.contracts.secret_guard import refuse_symlinks_in_path


def _temp_path(path: Path, *, directory: bool = False) -> Path:
    # Resolve only the operator-selected prefix, never an artifact component.
    configured = os.environ.get("TMPDIR")
    if configured and os.path.isabs(configured):
        root = Path(configured)
        if path.is_relative_to(root) and (directory or path != root):
            rel = path.relative_to(root)
            if ".." in rel.parts:
                raise OSError("parent traversal below TMPDIR")
            try:
                return root.resolve(strict=True) / rel
            except FileNotFoundError:
                return path
            except RuntimeError as exc:
                raise OSError("symlink loop in TMPDIR") from exc
    return path


DEFAULT_MAX_FILE_BYTES = 64 << 20  # 64 MiB
DEFAULT_MAX_JSON_BYTES = 16 << 20  # 16 MiB
DEFAULT_MAX_LINE_BYTES = 16 << 20  # 16 MiB
DEFAULT_MAX_JSONL_ROWS = 500_000
DEFAULT_MAX_DIR_ENTRIES = 100_000
DEFAULT_MAX_SQLITE_BYTES = 512 << 20  # 512 MiB
DEFAULT_MAX_SQLITE_RUNS = 4_096
DEFAULT_MAX_SQLITE_EVENTS = 500_000
_READ_CHUNK_BYTES = 65_536
_ATOMIC_CREATE_ATTEMPTS = 64

_READ_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_DIR_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_CREATE_FLAGS = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)


def is_strict_int(value: object) -> TypeGuard[int]:
    """Return True only for exact ``int`` values (never ``bool``)."""
    return type(value) is int


def is_finite_number(value: object) -> TypeGuard[int | float]:
    """Return True for finite ``int`` or ``float`` values (rejecting ``bool`` and overflow)."""
    if type(value) is not int and type(value) is not float:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def require_int(
    value: object,
    *,
    name: str = "value",
    low: int | None = None,
    high: int | None = None,
) -> int:
    """Validate an exact ``int`` (never ``bool``) within optional inclusive bounds."""
    if not is_strict_int(value):
        raise ValueError(f"{name} must be an integer")
    if low is not None and value < low:
        raise ValueError(f"{name} must be >= {low}")
    if high is not None and value > high:
        raise ValueError(f"{name} must be <= {high}")
    return value


def require_finite_float(
    value: object,
    *,
    name: str = "value",
    low: float | None = None,
    high: float | None = None,
    low_inclusive: bool = True,
    high_inclusive: bool = True,
) -> float:
    """Validate a finite numeric value (never ``bool``) within optional bounds."""
    if not is_finite_number(value):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if low is not None and (number < low if low_inclusive else number <= low):
        op = ">=" if low_inclusive else ">"
        raise ValueError(f"{name} must be {op} {low}")
    if high is not None and (number > high if high_inclusive else number >= high):
        op = "<=" if high_inclusive else "<"
        raise ValueError(f"{name} must be {op} {high}")
    return number


def reject_json_constant(token: str) -> object:
    """Reject JSON ``NaN``, ``Infinity``, and ``-Infinity`` constants."""
    raise ValueError(f"non-finite JSON constant rejected: {token!r}")


def parse_finite_json_float(token: str) -> float:
    """Parse JSON floats (including valid scientific notation) while rejecting overflow to inf."""
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON float rejected: {token!r}")
    return value


def unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Decode a JSON object, failing closed on duplicate keys."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key rejected: {key!r}")
        out[key] = value
    return out


class JSONNestingError(ValueError):
    """Raised when JSON input exceeds Python's parser recursion depth."""


def loads_strict_json(
    raw: str,
    *,
    object_pairs_hook: Callable[[list[tuple[str, Any]]], Any] | None = None,
) -> object:
    """Parse JSON strictly: refuse NaN/Infinity/overflow floats, duplicate keys, and deep nesting."""
    try:
        return json.loads(
            raw,
            parse_constant=reject_json_constant,
            parse_float=parse_finite_json_float,
            object_pairs_hook=object_pairs_hook or unique_json_pairs,
        )
    except RecursionError as exc:
        raise JSONNestingError("JSON nesting depth exceeded") from exc


def _check_non_negative_limit(limit: int, name: str) -> int:
    return require_int(limit, name=name, low=0)


def open_bounded_regular_stream(
    path: Path,
    *,
    max_bytes: int,
    refuse_ancestor_symlinks: bool = True,
) -> BinaryIO:
    """Open a regular file with ``O_NOFOLLOW | O_NONBLOCK`` and check ``fstat`` before ``fdopen``.

    Guarantees zero FD leaks on directories, FIFOs, symlinks, sockets, devices, or oversize files.
    When ``refuse_ancestor_symlinks`` is False, symlinked parent directories resolve cleanly while
    leaf symlinks and dangling symlinks are still refused via ``is_symlink()`` and ``O_NOFOLLOW``.
    """
    _check_non_negative_limit(max_bytes, "max_bytes")
    if "\x00" in str(path):
        raise ValueError("invalid file path")
    if refuse_ancestor_symlinks:
        path = _temp_path(path)
        refuse_symlinks_in_path(path)
    elif path.is_symlink():
        raise ValueError(f"refusing symlink path: {path.name}")
    fd = os.open(path, _READ_FLAGS)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"path is not a regular file: {path.name}")
        if info.st_size > max_bytes:
            raise ValueError(f"file exceeds maximum size ({info.st_size} > {max_bytes} bytes)")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def read_bounded_bytes(
    path: Path,
    *,
    max_bytes: int,
    refuse_ancestor_symlinks: bool = True,
) -> bytes:
    """Read a bounded regular file without following leaf symlinks or leaking FDs."""
    with open_bounded_regular_stream(
        path,
        max_bytes=max_bytes,
        refuse_ancestor_symlinks=refuse_ancestor_symlinks,
    ) as stream:
        chunks: list[bytes] = []
        total = 0
        while True:
            remaining = max_bytes + 1 - total
            chunk = stream.read(min(_READ_CHUNK_BYTES, remaining))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"file exceeds maximum read size ({max_bytes} bytes)")
            chunks.append(chunk)
        return b"".join(chunks)


def iter_bounded_stream_lines(
    stream: BinaryIO,
    *,
    name: str,
    max_file_bytes: int,
    max_line_bytes: int,
    max_lines: int,
    hasher: Any | None = None,
) -> Iterator[tuple[int, bytes]]:
    """Stream physical lines from a binary stream, enforcing byte and line limits before skipping.

    Checks cumulative file bytes, physical line count, and physical line byte length (excluding a
    single trailing ``\\n``) incrementally before yielding ``(line_no, raw_line)`` so oversized
    whitespace-only lines or blank-line floods fail closed without materializing the full file.
    """
    _check_non_negative_limit(max_file_bytes, "max_file_bytes")
    _check_non_negative_limit(max_line_bytes, "max_line_bytes")
    _check_non_negative_limit(max_lines, "max_lines")
    total_bytes = 0
    line_no = 0
    read_cap = max_line_bytes + 2
    while chunk := stream.readline(read_cap):
        total_bytes += len(chunk)
        if total_bytes > max_file_bytes:
            raise ValueError(f"{name}: file exceeds maximum read size ({max_file_bytes} bytes)")
        if hasher is not None:
            hasher.update(chunk)
        line_no += 1
        if line_no > max_lines:
            raise ValueError(f"{name}: exceeds maximum line limit ({max_lines})")
        raw_line = chunk[:-1] if chunk.endswith(b"\n") else chunk
        if len(raw_line) > max_line_bytes:
            raise ValueError(
                f"{name}:{line_no}: line exceeds maximum byte limit ({max_line_bytes})"
            )
        yield line_no, raw_line


def iter_bounded_jsonl_lines(
    path: Path,
    *,
    max_file_bytes: int,
    max_line_bytes: int,
    max_lines: int,
    refuse_ancestor_symlinks: bool = True,
) -> Iterator[tuple[int, bytes]]:
    """Open ``path`` safely and stream bounded physical JSONL lines without loading the whole file."""
    with open_bounded_regular_stream(
        path,
        max_bytes=max_file_bytes,
        refuse_ancestor_symlinks=refuse_ancestor_symlinks,
    ) as stream:
        yield from iter_bounded_stream_lines(
            stream,
            name=path.name,
            max_file_bytes=max_file_bytes,
            max_line_bytes=max_line_bytes,
            max_lines=max_lines,
        )


def scandir_bounded_names(
    folder: int,
    *,
    max_entries: int = DEFAULT_MAX_DIR_ENTRIES,
) -> list[str]:
    """Stream directory entries from an open dir_fd with an explicit entry cap."""
    _check_non_negative_limit(max_entries, "max_entries")
    names: list[str] = []
    with os.scandir(folder) as entries:
        for entry in entries:
            if len(names) >= max_entries:
                raise ValueError(f"directory exceeds maximum entry limit ({max_entries})")
            names.append(entry.name)
    names.sort()
    return names


def scandir_bounded_paths(
    directory: Path,
    *,
    max_entries: int = DEFAULT_MAX_DIR_ENTRIES,
    suffix: str | None = None,
    refuse_dir_symlinks: bool = True,
    refuse_entry_symlinks: bool = True,
) -> list[Path]:
    """Stream directory entries via ``os.scandir`` with an explicit entry cap and symlink checks.

    Counts every directory entry against ``max_entries`` so non-matching floods cannot bypass caps.
    """
    _check_non_negative_limit(max_entries, "max_entries")
    if "\x00" in str(directory):
        raise ValueError("invalid directory path")
    if refuse_dir_symlinks:
        directory = _temp_path(directory, directory=True)
        refuse_symlinks_in_path(directory)
    elif directory.is_symlink():
        raise ValueError(f"refusing symlink directory: {directory.name}")

    dir_fd = os.open(directory, _DIR_FLAGS)
    matched: list[Path] = []
    seen = 0
    try:
        with os.scandir(dir_fd) as entries:
            for entry in entries:
                seen += 1
                if seen > max_entries:
                    raise ValueError(f"directory exceeds maximum entry limit ({max_entries})")
                if suffix is not None and not entry.name.endswith(suffix):
                    continue
                if entry.is_symlink() and refuse_entry_symlinks:
                    raise ValueError(f"refusing symlink entry: {entry.name}")
                matched.append(directory / entry.name)
    finally:
        os.close(dir_fd)
    matched.sort()
    return matched


def fsync_dir_nofollow(directory: Path) -> None:
    """Fsync a directory opened with ``O_DIRECTORY | O_NOFOLLOW``."""
    fd = os.open(directory, _DIR_FLAGS)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_new_file_nofollow(
    directory: Path,
    name: str,
    data: bytes,
    *,
    mode: int = 0o644,
) -> None:
    """Create a new regular file in ``directory`` with ``O_NOFOLLOW``, explicit mode, and fsync."""
    if not name or name in (".", "..") or "/" in name or "\x00" in name:
        raise ValueError("invalid output filename")
    dir_fd = os.open(directory, _DIR_FLAGS)
    try:
        fd = os.open(name, _CREATE_FLAGS, mode, dir_fd=dir_fd)
        try:
            os.fchmod(fd, mode)
            stream = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(dir_fd)


def write_file_atomic(
    target: Path,
    data: bytes,
    *,
    mode: int = 0o644,
    exact_mode: bool = False,
    refuse_ancestor_symlinks: bool = True,
) -> str:
    """Atomically write ``target`` with ``O_NOFOLLOW``, explicit permissions, fsync, and cleanup.

    Mode is a creation ceiling unless exact_mode requests fixed publication permissions.
    On failure prior to ``os.replace``, only the temporary file is unlinked; any previously
    committed file at ``target`` is never deleted or modified.
    """
    if "\x00" in str(target) or not target.name or target.name in (".", ".."):
        raise ValueError("invalid output path")
    if refuse_ancestor_symlinks:
        target = _temp_path(target)
        refuse_symlinks_in_path(target)
    elif target.is_symlink():
        raise ValueError(f"refusing symlink output path: {target.name}")
    if target.exists() and target.is_dir():
        raise ValueError(f"output path is a directory: {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    if refuse_ancestor_symlinks:
        refuse_symlinks_in_path(target.parent)
    elif target.parent.is_symlink():
        raise ValueError(f"refusing symlink parent directory: {target.parent.name}")

    dir_fd = os.open(target.parent, _DIR_FLAGS)
    tmp_name: str | None = None
    replaced = False
    try:
        permissions = mode if exact_mode else None
        if not exact_mode:
            with contextlib.suppress(FileNotFoundError):
                info = os.stat(target.name, dir_fd=dir_fd, follow_symlinks=False)
                if stat.S_ISREG(info.st_mode):
                    permissions = info.st_mode & 0o777
        fd = -1
        for _ in range(_ATOMIC_CREATE_ATTEMPTS):
            candidate = f".{target.name}.{secrets.token_hex(8)}.tmp"
            try:
                fd = os.open(
                    candidate, _CREATE_FLAGS, mode if permissions is None else 0o600, dir_fd=dir_fd
                )
                tmp_name = candidate
                break
            except FileExistsError:
                continue
        if fd < 0 or tmp_name is None:
            raise OSError(errno.EEXIST, "unable to allocate unique temporary file")
        try:
            if permissions is not None:
                os.fchmod(fd, permissions)
            stream = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            existing = os.stat(target.name, dir_fd=dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            existing = None
        if existing is not None:
            if stat.S_ISLNK(existing.st_mode):
                raise ValueError(f"refusing to replace symlink output path: {target}")
            if stat.S_ISDIR(existing.st_mode):
                raise ValueError(f"output path is a directory: {target}")
        os.replace(tmp_name, target.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        replaced = True
        with contextlib.suppress(OSError):
            os.fsync(dir_fd)
    finally:
        if tmp_name is not None and not replaced:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)
        os.close(dir_fd)
    return hashlib.sha256(data).hexdigest()
