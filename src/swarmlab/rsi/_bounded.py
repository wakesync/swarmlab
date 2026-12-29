"""Shared ownership and input limits for RSI artifacts."""

import json
import math
import os
import stat
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Never


@contextmanager
def sized_stream(
    fd: int, mode: str, max_bytes: int | None, **options: Any
) -> Generator[tuple[Any, int]]:
    """Take ownership even when validation or stream construction fails."""
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("not a regular file")
        if max_bytes is not None and info.st_size > max_bytes:
            raise ValueError("artifact exceeds byte limit")
        with os.fdopen(fd, mode, closefd=False, **options) as stream:
            yield stream, info.st_size
    finally:
        os.close(fd)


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


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON key")
    return result


def loads(raw: bytes | str) -> Any:
    try:
        return json.loads(
            raw.decode("utf8") if isinstance(raw, bytes) else raw,
            parse_constant=_reject,
            parse_float=finite,
            object_pairs_hook=_unique,
        )
    except RecursionError as exc:
        raise ValueError("excessive JSON depth") from exc


def read(path: Path, limit: int) -> bytes:
    if type(limit) is not int or not 0 < limit <= 256 * 1024 * 1024:
        raise ValueError("invalid byte limit")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with sized_stream(fd, "rb", limit) as (stream, size):
        data: bytes = stream.read(size + 1)
        if len(data) != size:
            raise ValueError("unstable artifact")
        return data


def sync_directory(path: Path) -> None:
    fd = os.open(path.resolve(strict=True), os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path: Path, text: str | bytes, *, exclusive: bool = False) -> None:
    data = text.encode("utf8") if isinstance(text, str) else text
    if len(data) > 64 * 1024 * 1024:
        raise ValueError("output exceeds byte limit")
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with regular(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fchmod(fd, 0o644)
            os.fsync(fd)
        if exclusive:
            os.link(temp, path, follow_symlinks=False)
        else:
            try:
                info = path.lstat()
            except FileNotFoundError:
                pass
            else:
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("unsafe output")
            os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
    sync_directory(path.parent)
