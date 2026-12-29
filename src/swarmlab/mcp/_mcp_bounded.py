"""Shared input budgets for MCP transports and local checks."""

import math
import os
import stat
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

MAX_BYTES = 8 << 20
FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


def validate_tree(value: object) -> None:
    remaining = 100_000
    bytes_left = MAX_BYTES

    def visit(item: object, depth: int) -> None:
        nonlocal remaining, bytes_left
        remaining -= 1
        if remaining < 0 or depth > 48:
            raise ValueError("JSON complexity limit exceeded")
        if isinstance(item, str):
            if len(item) > bytes_left:
                raise ValueError("JSON strings too large")
            bytes_left -= len(item.encode())
            if bytes_left < 0:
                raise ValueError("JSON strings too large")
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError("non-finite number")
        elif isinstance(item, dict):
            for key, child in cast(dict[str, object], item).items():
                visit(key, depth + 1)
                visit(child, depth + 1)
        elif isinstance(item, (list, tuple)):
            for child in cast(list[object], item):
                visit(child, depth + 1)

    visit(value, 0)


@contextmanager
def parent_fd(path: Path) -> Generator[int]:
    if path.name in ("", ".", "..") or ".." in path.parts or len(path.parts) > 256:
        raise OSError("invalid path")
    tmp = Path(tempfile.gettempdir())
    root = tmp if path.parent.is_relative_to(tmp) else Path(path.anchor or ".")
    flags = FLAGS | os.O_DIRECTORY | os.O_PATH
    fd = os.open(root.resolve(strict=True), flags)
    try:
        for part in path.parent.relative_to(root).parts:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def read_file(path: Path, limit: int = MAX_BYTES) -> bytes:
    with (
        parent_fd(path) as parent,
        os.fdopen(os.open(path.name, FLAGS | os.O_RDONLY, dir_fd=parent), "rb") as stream,
    ):
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise OSError("regular file required")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("input too large")
        return data
