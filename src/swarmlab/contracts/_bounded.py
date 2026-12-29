"""Bounded reads, scans and exclusive writes for the unfrozen contract modules.

Only the last path component is refused when it is a symlink. Callers that also
refuse symlinked parents check them separately.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Generator, Sized
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO, Final

# No caller may ask for a larger limit than this for one file.
MAX_FILE_BYTES: Final[int] = 256 * 1024 * 1024


def require_int(name: str, value: object, low: int, high: int) -> int:
    """Return ``value`` if it is an int, not a bool, in ``[low, high]``."""
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{name} must be >= {low} and <= {high}")
    return value


def require_len(name: str, value: Sized, limit: int) -> None:
    if len(value) > limit:
        raise ValueError(f"{name} exceeds {limit} entries")


@contextmanager
def regular_stream(fd: int, path: Path, max_bytes: int) -> Generator[tuple[BinaryIO, int]]:
    """Own ``fd`` and yield ``(stream, size)``. The descriptor is always closed."""
    try:
        require_int("max_bytes", max_bytes, 1, MAX_FILE_BYTES)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"path is not a regular file: {path}")
        if info.st_size > max_bytes:
            raise ValueError(f"file exceeds {max_bytes} bytes: {path}")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            yield stream, info.st_size
    finally:
        os.close(fd)


def open_nofollow(path: Path) -> int:
    """Open for reading. Never follows a symlinked leaf and never blocks on a FIFO."""
    return os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)


def read_exact(path: Path, max_bytes: int) -> bytes:
    """Read a whole regular file, refusing one whose size changes meanwhile."""
    with regular_stream(open_nofollow(path), path, max_bytes) as (stream, size):
        data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError(f"file changed while it was read: {path}")
    return data


def scan(directory: Path, max_entries: int) -> list[os.DirEntry[str]]:
    """Entries sorted by name. Every entry counts, also those the caller ignores.

    A symlinked ``directory`` is refused. The descriptor is closed on return, so
    callers may only use an entry's name and its type without following symlinks.
    """
    found: list[os.DirEntry[str]] = []
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        with os.scandir(fd) as entries:
            for entry in entries:
                if len(found) >= max_entries:
                    raise ValueError(f"directory exceeds {max_entries} entries: {directory}")
                # Some filesystems report no type. This caches it while ``fd`` is open.
                entry.is_dir(follow_symlinks=False)
                found.append(entry)
    finally:
        os.close(fd)
    return sorted(found, key=lambda entry: entry.name)


def write_new(path: Path, data: bytes, *, durable: bool) -> None:
    """Create ``path`` with mode 0644. An existing file or symlink is an error.

    A failed write removes the file it created.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(path, flags, 0o644)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(data)
        os.fchmod(fd, 0o644)
        if durable:
            os.fsync(fd)
    except BaseException:
        with suppress(OSError):
            path.unlink()
        raise
    finally:
        os.close(fd)


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
