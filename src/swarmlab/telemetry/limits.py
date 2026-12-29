"""Shared input boundaries for untrusted telemetry artifacts."""

import os
import stat
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

MAX_PATH_DEPTH = 64
MAX_READ_CHUNK_BYTES = 65536
MAX_READ_LIMIT_BYTES = 256 << 20


def _check_limit(limit: int) -> int:
    if type(limit) is not int or not 0 <= limit <= MAX_READ_LIMIT_BYTES:
        raise ValueError("invalid byte limit")
    return limit


def confined(root: Path, relative: Path) -> Path:
    if "\x00" in str(root) or "\x00" in str(relative):
        raise ValueError("invalid or symlinked artifact path")
    if root.is_symlink() or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("invalid or symlinked artifact path")
    if len(relative.parts) > MAX_PATH_DEPTH:
        raise ValueError("artifact path depth exceeded")
    path = root
    for component in relative.parts:
        path /= component
        if path.is_symlink():
            raise ValueError("symlinked artifact path")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("artifact outside root")
    return path


class Reader(Protocol):
    def read(self, size: int, /) -> bytes: ...


def bounded(handle: Reader, limit: int, update: Callable[[bytes], object] | None = None) -> bytes:
    _check_limit(limit)
    data = bytearray()
    for _ in range(limit + 2):
        block = handle.read(min(MAX_READ_CHUNK_BYTES, limit + 1 - len(data)))
        if not block:
            break
        if len(block) + len(data) > limit:
            raise ValueError("artifact byte budget exceeded")
        if update:
            update(block)
        data.extend(block)
    else:
        raise ValueError("artifact byte budget exceeded")
    return bytes(data)


def validation_message(artifact: str, exc: ValidationError, index: int = 0) -> str:
    # Locations can contain attacker-controlled extra keys. Report only error types.
    kinds = sorted(
        {
            e["type"]
            for e in exc.errors(include_url=False, include_input=False, include_context=False)
        }
    )
    return f"invalid {artifact} at record {index}: {', '.join(kinds)}"


@contextmanager
def directory_fd(root: Path, relative: Path, *, create: bool = False) -> Generator[int, None, None]:
    """Walk with no-follow directory handles, including at the trusted root."""
    confined(root, relative)
    if create:
        root.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY | os.O_NONBLOCK
    fd = os.open(root, flags)
    try:
        for component in relative.parts:
            if create:
                with suppress(FileExistsError):
                    os.mkdir(component, dir_fd=fd)
            child = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def read_artifact(
    root: Path, relative: Path, limit: int, update: Callable[[bytes], object] | None = None
) -> bytes:
    _check_limit(limit)
    confined(root, relative)
    if not relative.name or relative.name in (".", ".."):
        raise ValueError("invalid artifact path")
    try:
        with directory_fd(root, relative.parent) as parent:
            fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("non-regular artifact")
                if info.st_size > limit:
                    raise ValueError("artifact byte budget exceeded")
                handle = os.fdopen(fd, "rb")
            except BaseException:
                os.close(fd)
                raise
            with handle:
                return bounded(handle, limit, update)
    except OSError:
        raise ValueError("missing or inaccessible artifact") from None
