"""Bounded reads, scans and exclusive writes for the unfrozen contract modules.

Only the last path component is refused when it is a symlink. Callers that also
refuse symlinked parents check them separately.
"""

from __future__ import annotations

import errno
import os
from collections.abc import Generator, Sized
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from swarmlab.common import bounded_io as io
from swarmlab.common.bounded_io import MAX_FILE_BYTES as MAX_FILE_BYTES
from swarmlab.common.bounded_io import sync_directory as sync_directory


@contextmanager
def regular_stream(fd: int, path: Path, max_bytes: int) -> Generator[tuple[BinaryIO, int]]:
    with io.open_regular_stream_fd(fd, max_bytes=max_bytes, min_bytes_limit=1) as (stream, info):
        yield stream, info.st_size


def open_nofollow(path: Path) -> int:
    return io.open_regular_file(path, walk_ancestors=False)


def read_exact(path: Path, max_bytes: int) -> bytes:
    try:
        return io.read_regular_bytes(
            path, max_bytes=max_bytes, min_bytes_limit=1, stable="size", walk_ancestors=False
        )

    except io.FileSizeLimitError as exc:
        raise ValueError(f"file exceeds {max_bytes} bytes: {path}") from exc


def scan(directory: Path, max_entries: int) -> list[os.DirEntry[str]]:
    with io.open_directory_nofollow(directory, readable=True) as fd:
        try:
            return io.scan_dir_fd(fd, max_entries=max_entries, sorted_names=True, cache_is_dir=True)
        except io.BoundedIOError as exc:
            raise ValueError(f"directory exceeds {max_entries} entries: {directory}") from exc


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


def write_new(path: Path, data: bytes, *, durable: bool) -> None:
    """Create ``path`` with mode 0644. An existing file or symlink is an error.

    A failed write removes the file it created.
    """
    try:
        parent = path.parent.resolve(strict=True)
    except RuntimeError as exc:  # Python 3.12 reports a symlink loop this way.
        raise OSError(errno.ELOOP, "symlink loop in parent directory", str(path.parent)) from exc
    with io.open_directory_nofollow(parent, readable=False) as fd:
        io.write_new_at_fd(fd, path.name, data, durable=durable)
