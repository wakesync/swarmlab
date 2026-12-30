"""Shared input budgets for MCP transports and local checks."""

import os
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from swarmlab.common import bounded_io as io

MAX_BYTES = 8 << 20
FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


def validate_tree(value: object) -> None:
    io.check_json_tree(
        value,
        max_depth=48,
        depth_mode="all_nodes_zero_based",
        max_nodes=100000,
        count_mapping_keys=True,
        max_string_utf8_bytes=MAX_BYTES,
    )


@contextmanager
def parent_fd(path: Path) -> Generator[int]:
    if path.name in ("", ".", "..") or ".." in path.parts or len(path.parts) > 256:
        raise OSError("invalid path")
    root = Path(path.anchor or ".")
    if tempfile.tempdir and path.parent.is_relative_to(Path(os.fsdecode(tempfile.tempdir))):
        root = Path(os.fsdecode(tempfile.tempdir))
    with io.open_directory_walk(
        root.resolve(strict=True), path.parent.relative_to(root), max_depth=256
    ) as fd:
        yield fd


def read_file(path: Path, limit: int = MAX_BYTES) -> bytes:
    if type(limit) is not int or not 0 <= limit <= MAX_BYTES:
        raise ValueError("invalid read limit")
    with parent_fd(path) as parent:
        try:
            fd = os.open(path.name, io.READ_FILE_FLAGS, dir_fd=parent)
            with io.open_regular_stream_fd(fd, max_bytes=limit) as (stream, _):
                data: bytes = stream.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("input too large")
                return data
        except io.FileSizeLimitError as exc:
            raise ValueError("input too large") from exc
        except io.UnsafeFileError as exc:
            raise OSError("regular file required") from exc
