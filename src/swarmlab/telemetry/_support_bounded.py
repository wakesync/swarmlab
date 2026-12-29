"""Internal bounds and no-follow file access shared by telemetry support modules.

A path is split once into a trusted root and the components below it. The root is
the configured temporary directory (resolved, so a symlinked ``TMPDIR`` works) or
the filesystem anchor. Below the root no symlink is ever followed. Directories
are walked with ``O_PATH`` where available, so search-only ancestors work.
"""

from __future__ import annotations

import math
import os
import re
import secrets
import stat
import tempfile
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import cast

MAX_PATH_DEPTH = 64
MAX_FILE_BYTES = 256 << 20
MAX_INT64 = 2**63 - 1
_READ_CHUNK_BYTES = 1 << 16

_COMMON = os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOCTTY", 0)
WALK_FLAGS = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | _COMMON
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NONBLOCK | _COMMON
READ_FLAGS = os.O_RDONLY | os.O_NONBLOCK | _COMMON
CREATE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NONBLOCK | _COMMON

# The string branch always matches, even unterminated, so a scan stays linear.
_JSON_TOKEN = re.compile(r'"[^"\\]*+(?:\\.[^"\\]*+)*+(?:"|\\?\Z)|[\[\]{},]', re.DOTALL)


class UnsafeFileError(ValueError):
    """Not a regular file, or larger than its byte budget."""


class UnstableFileError(ValueError):
    """The file changed while it was read."""


# Values


def is_int(value: object, low: int, high: int) -> bool:
    """An exact integer (never a boolean) within inclusive bounds."""
    return type(value) is int and low <= value <= high


def is_finite(value: object) -> bool:
    """A finite int or float, never a boolean."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def is_utf8(text: str) -> bool:
    """False if ``text`` holds a lone surrogate."""
    if text.isascii():
        return True
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def check_json_shape(text: str, *, depth: int, nodes: int) -> None:
    """Bound nesting and element count before any recursive decoder runs."""
    level = 0
    count = 1
    for match in _JSON_TOKEN.finditer(text):
        token = match[0]
        if token in ("[", "{"):
            level += 1
            count += 1
        elif token in ("]", "}"):
            level -= 1
        elif token == ",":
            count += 1
        if not 0 <= level <= depth:
            raise ValueError("JSON nesting limit exceeded")
        if count > nodes:
            raise ValueError("JSON element limit exceeded")


def check_tree(value: object, *, depth: int, nodes: int, chars: int) -> None:
    """Bound a decoded value iteratively. A cyclic value exceeds the depth limit."""
    stack: list[tuple[object, int]] = [(value, 0)]
    count = 0
    while stack:
        node, level = stack.pop()
        count += 1
        if level > depth:
            raise ValueError("nesting depth limit exceeded")
        if isinstance(node, str):
            chars -= len(node)
        elif isinstance(node, Mapping):
            items = cast("Mapping[object, object]", node)
            if count + len(stack) + len(items) > nodes:
                raise ValueError("element limit exceeded")
            for key, item in items.items():
                if isinstance(key, str):
                    chars -= len(key)
                stack.append((item, level + 1))
        elif isinstance(node, list | tuple):
            sequence = cast("list[object] | tuple[object, ...]", node)
            if count + len(stack) + len(sequence) > nodes:
                raise ValueError("element limit exceeded")
            stack.extend((item, level + 1) for item in sequence)
        if chars < 0:
            raise ValueError("text limit exceeded")


# Paths


def _temporary_roots() -> list[Path]:
    """Configured temporary directories. ``gettempdir`` would write probe files to find one."""
    if tempfile.tempdir is not None:
        return [Path(os.fsdecode(tempfile.tempdir))]
    configured = [os.environ.get(name) for name in ("TMPDIR", "TEMP", "TMP")]
    return [Path(name) for name in (*configured, "/tmp") if name]


def split_trusted(path: Path) -> tuple[Path, Path]:
    """Return the trusted root and the remainder, which must be walked without symlinks."""
    absolute = path.absolute()
    for lexical in _temporary_roots():
        if lexical.is_absolute() and absolute.is_relative_to(lexical):
            with suppress(OSError, RuntimeError):
                return lexical.resolve(strict=True), absolute.relative_to(lexical)
    root = Path(absolute.anchor)
    return root, absolute.relative_to(root)


def check_relative(relative: Path, *, leaf: bool = True) -> None:
    if relative.is_absolute() or ".." in relative.parts or "\0" in str(relative):
        raise ValueError("invalid artifact path")
    if leaf and relative.name in ("", ".", ".."):
        raise ValueError("invalid artifact path")
    if len(relative.parts) > MAX_PATH_DEPTH:
        raise ValueError("artifact path depth exceeded")


@contextmanager
def open_directory(root: Path, relative: Path, *, create: bool = False) -> Generator[int]:
    """Yield a directory handle for ``dir_fd`` use. It may not be readable itself."""
    check_relative(relative, leaf=False)
    # Open first: mkdir on an existing directory can fail on a read-only filesystem.
    try:
        fd = os.open(root, WALK_FLAGS)
    except FileNotFoundError:
        if not create:
            raise
        root.mkdir(parents=True, exist_ok=True)
        fd = os.open(root, WALK_FLAGS)
    try:
        for part in relative.parts:
            try:
                child = os.open(part, WALK_FLAGS, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                with suppress(FileExistsError):
                    os.mkdir(part, dir_fd=fd)
                child = os.open(part, WALK_FLAGS, dir_fd=fd)
            # Swap before closing, so a failed close cannot close one number twice.
            previous, fd = fd, child
            os.close(previous)
        yield fd
    finally:
        os.close(fd)


def check_syncable(fd: int) -> None:
    """Refuse a directory that cannot be synced before anything is written to it."""
    os.close(os.open(".", _DIR_FLAGS, dir_fd=fd))


def sync_directory(fd: int) -> None:
    """Persist directory entries. An ``O_PATH`` handle cannot be synced, so reopen it.

    An unreadable directory raises ``PermissionError``.
    """
    readable = os.open(".", _DIR_FLAGS, dir_fd=fd)
    try:
        os.fsync(readable)
    finally:
        os.close(readable)


# Files


def read_at(parent: int, name: str, limit: int, *, stable: bool = False) -> bytes:
    """Read a bounded regular file. With ``stable``, refuse one that changed meanwhile."""
    if not is_int(limit, 0, MAX_FILE_BYTES):
        raise ValueError("invalid byte limit")
    if name in ("", ".", "..") or "/" in name:
        raise ValueError("invalid artifact path")
    fd = os.open(name, READ_FLAGS, dir_fd=parent)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise UnsafeFileError("non-regular artifact")
        if before.st_size > limit:
            raise UnsafeFileError("artifact byte budget exceeded")
        data = bytearray()
        while block := os.read(fd, min(_READ_CHUNK_BYTES, limit + 1 - len(data))):
            data += block
            if len(data) > limit:
                raise UnsafeFileError("artifact byte budget exceeded")
        if stable and (
            len(data) != before.st_size or os.fstat(fd).st_mtime_ns != before.st_mtime_ns
        ):
            raise UnstableFileError("artifact changed while reading")
        return bytes(data)
    finally:
        os.close(fd)


def read_file(root: Path, relative: Path, limit: int) -> bytes:
    """Like ``limits.read_artifact``, including its ``ValueError`` contract."""
    check_relative(relative)
    try:
        with open_directory(root, relative.parent) as parent:
            return read_at(parent, relative.name, limit)
    except OSError:
        raise ValueError("missing or inaccessible artifact") from None


def write_new_at(parent: int, name: str, data: bytes, mode: int) -> None:
    """Create and sync one new file. Remove it again if any step fails."""
    fd = os.open(name, CREATE_FLAGS, mode, dir_fd=parent)
    try:
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("write made no progress")
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:
        with suppress(OSError):
            os.unlink(name, dir_fd=parent)
        raise


def _discard_stage(parent: int, stage: str, folder: int, names: list[str]) -> None:
    """Remove our own staging directory, but never one that was published or swapped."""
    with suppress(OSError):
        current = os.stat(stage, dir_fd=parent, follow_symlinks=False)
        if not os.path.samestat(current, os.fstat(folder)):
            return
        for name in names:
            with suppress(FileNotFoundError):
                os.unlink(name, dir_fd=folder)
        os.rmdir(stage, dir_fd=parent)


def publish_directory(
    output: Path,
    files: Mapping[str, bytes],
    *,
    prefix: str,
    mode: int,
    place: Callable[[Path, Path], None],
) -> None:
    """Publish a new directory in one rename. ``place`` must refuse an existing target."""
    # Before the path is made absolute, which would give "." a name.
    if output.name in ("", ".", ".."):
        raise ValueError("invalid output path")
    if any(name in ("", ".", "..") or "/" in name or "\0" in name for name in files):
        raise ValueError("invalid output file name")
    root, relative = split_trusted(output)
    check_relative(relative)
    with open_directory(root, relative.parent) as parent:
        check_syncable(parent)
        # Only avoids needless staging. The exclusive rename is what prevents replacement.
        try:
            os.stat(relative.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError("existing output")
        stage = prefix + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        try:
            folder = os.open(stage, _DIR_FLAGS, dir_fd=parent)
        except BaseException:
            with suppress(OSError):
                os.rmdir(stage, dir_fd=parent)
            raise
        try:
            for name, data in files.items():
                write_new_at(folder, name, data, mode)
            os.fsync(folder)
            if not os.path.samestat(
                os.fstat(folder), os.stat(stage, dir_fd=parent, follow_symlinks=False)
            ):
                raise OSError("staging replaced")
            base = Path(f"/proc/self/fd/{parent}")
            place(base / stage, base / relative.name)
            sync_directory(parent)
        except BaseException:
            _discard_stage(parent, stage, folder, list(files))
            raise
        finally:
            os.close(folder)
