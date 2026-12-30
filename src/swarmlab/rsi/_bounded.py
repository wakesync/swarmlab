"""Shared ownership and input limits for RSI artifacts."""

import math
import stat
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Never

from swarmlab.common import bounded_io as io


@contextmanager
def sized_stream(
    fd: int, mode: str, max_bytes: int | None, **options: Any
) -> Generator[tuple[Any, int]]:
    """Take ownership even when validation or stream construction fails."""
    try:
        with io.open_regular_stream_fd(
            fd, mode=mode, max_bytes=max_bytes, max_bytes_ceiling=None, **options
        ) as (stream, info):
            yield stream, info.st_size
    except io.FileSizeLimitError as exc:
        raise ValueError("artifact exceeds byte limit") from exc


@contextmanager
def regular(fd: int, mode: str, *, max_bytes: int | None = None, **options: Any) -> Generator[Any]:
    with sized_stream(fd, mode, max_bytes, **options) as (stream, _):
        yield stream


def _reject(token: str) -> Never:
    raise ValueError("non-finite JSON number")


def finite(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        _reject(token)
    return number


def loads(raw: bytes | str) -> Any:
    return io.loads_strict_json(raw, on_recursion_error="value_error")


def read(path: Path, limit: int) -> bytes:
    if type(limit) is not int or not 0 < limit <= 256 * 1024 * 1024:
        raise ValueError("invalid byte limit")
    try:
        return io.read_regular_bytes(path, max_bytes=limit, walk_ancestors=False, stable="size")
    except io.FileSizeLimitError as exc:
        raise ValueError("artifact exceeds byte limit") from exc


def sync_directory(path: Path) -> None:
    io.sync_directory(path.resolve(strict=True))


def publish(path: Path, text: str | bytes, *, exclusive: bool = False) -> None:
    data = text.encode("utf8") if isinstance(text, str) else text
    if len(data) > 64 * 1024 * 1024:
        raise ValueError("output exceeds byte limit")
    if not exclusive:
        try:
            info = path.lstat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("unsafe output")
    io.atomic_write_bytes(
        path.parent.resolve(strict=True) / path.name,
        data,
        mode=0o644,
        mode_policy="force",
        exclusive=exclusive,
        durable=True,
        best_effort_dir_sync=False,
        walk_ancestors=False,
    )
