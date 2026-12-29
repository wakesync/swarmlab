"""Bounded, no-follow file reads for the dashboard.

Every component below the opened directory is walked with ``O_NOFOLLOW`` handles, so a symlink
swapped in after a path check cannot redirect a read. Every failure is an ``OSError``.
"""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Final

READ_CHUNK_BYTES: Final = 64 * 1024
_FILE_FLAGS: Final = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_DIR_FLAGS: Final = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY | os.O_CLOEXEC


def read_regular_fd(fd: int, limit: int) -> bytes:
    """Read the regular file behind ``fd``, or fail if it holds more than ``limit`` bytes."""
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        raise OSError(errno.EINVAL, "not a regular file")
    data = bytearray()
    while chunk := os.read(fd, min(READ_CHUNK_BYTES, limit + 1 - len(data))):
        data += chunk
        if len(data) > limit:
            raise OSError(errno.EFBIG, "file exceeds its size limit")
    return bytes(data)


@contextmanager
def open_directory(root: Path) -> Generator[int]:
    """Open ``root`` itself, refusing it if its last component is a symlink."""
    fd = os.open(root, _DIR_FLAGS)
    try:
        yield fd
    finally:
        os.close(fd)


def read_at(directory: int, parts: Sequence[str], limit: int) -> bytes:
    """Read ``parts`` below the open ``directory`` without following any symlink."""
    if not parts or any(p in ("", ".", "..") or "/" in p or "\0" in p for p in parts):
        raise OSError(errno.EINVAL, "invalid relative path")
    parent = os.dup(directory)
    try:
        for part in parts[:-1]:
            child = os.open(part, _DIR_FLAGS, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(parts[-1], _FILE_FLAGS, dir_fd=parent)
        try:
            return read_regular_fd(fd, limit)
        finally:
            os.close(fd)
    finally:
        os.close(parent)
