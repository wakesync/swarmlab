"""Bounded, no-follow file reads for the dashboard.

Every component below the opened directory is walked with ``O_NOFOLLOW`` handles, so a symlink
swapped in after a path check cannot redirect a read. Every failure is an ``OSError``.
"""

from __future__ import annotations

import errno
import os
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Final

from swarmlab.common import bounded_io as io

READ_CHUNK_BYTES: Final = 64 * 1024
_FILE_FLAGS: Final = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_DIR_FLAGS: Final = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY | os.O_CLOEXEC


def read_regular_fd(fd: int, limit: int) -> bytes:
    """Read the regular file behind ``fd``, or fail if it holds more than ``limit`` bytes."""
    try:
        return io.read_regular_fd(fd, max_bytes=limit, max_bytes_ceiling=limit)
    except io.FileSizeLimitError as exc:
        raise OSError(errno.EFBIG, "file exceeds its size limit") from exc
    except ValueError as exc:
        raise OSError(errno.EINVAL, "not a regular file") from exc


@contextmanager
def open_directory(root: Path) -> Generator[int]:
    """Open ``root`` itself, refusing it if its last component is a symlink."""
    with io.open_directory_nofollow(root, readable=True) as fd:
        yield fd


@contextmanager
def _open_parent(directory: int, parts: Sequence[str]) -> Generator[int]:
    """Open the directory that holds ``parts[-1]`` without following any symlink."""
    if not parts or any(p in ("", ".", "..") or "/" in p or "\0" in p for p in parts):
        raise OSError(errno.EINVAL, "invalid relative path")
    parent = os.dup(directory)
    try:
        for part in parts[:-1]:
            child = os.open(part, _DIR_FLAGS, dir_fd=parent)
            os.close(parent)
            parent = child
        yield parent
    finally:
        os.close(parent)


def read_at(directory: int, parts: Sequence[str], limit: int) -> bytes:
    """Read ``parts`` below the open ``directory`` without following any symlink."""
    with _open_parent(directory, parts) as parent:
        fd = os.open(parts[-1], _FILE_FLAGS, dir_fd=parent)
        try:
            return read_regular_fd(fd, limit)
        finally:
            os.close(fd)


def exists_at(directory: int, parts: Sequence[str]) -> bool:
    """Whether ``parts`` names an entry of any type below the open ``directory``.

    A symlink is an entry itself. Nothing exists below a symlink or below a file.
    """
    try:
        with _open_parent(directory, parts) as parent:
            os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return False
        raise
    return True
