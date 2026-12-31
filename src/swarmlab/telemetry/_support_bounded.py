"""Internal bounds and no-follow file access shared by telemetry support modules.

A path is split once into a trusted root and the components below it. The root is
the configured temporary directory (resolved, so a symlinked ``TMPDIR`` works) or
the filesystem anchor. Below the root no symlink is ever followed. Directories
are walked with ``O_PATH`` where available, so search-only ancestors work.
"""

from __future__ import annotations

import math
import os
import secrets
import tempfile
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path

from swarmlab.common import bounded_io as io
from swarmlab.common.bounded_io import CREATE_FILE_FLAGS as CREATE_FLAGS
from swarmlab.common.bounded_io import MAX_FILE_BYTES as MAX_FILE_BYTES
from swarmlab.common.bounded_io import READ_FILE_FLAGS as READ_FLAGS
from swarmlab.common.bounded_io import WALK_DIR_FLAGS as WALK_FLAGS
from swarmlab.common.bounded_io import UnsafeFileError as UnsafeFileError
from swarmlab.common.bounded_io import UnstableFileError as UnstableFileError
from swarmlab.common.bounded_io import is_valid_utf8 as is_utf8

__all__ = [
    "CREATE_FLAGS",
    "MAX_FILE_BYTES",
    "MAX_INT64",
    "MAX_PATH_DEPTH",
    "READ_FLAGS",
    "WALK_FLAGS",
    "UnsafeFileError",
    "UnstableFileError",
    "check_json_shape",
    "check_relative",
    "check_syncable",
    "check_tree",
    "is_finite",
    "is_int",
    "is_utf8",
    "open_directory",
    "publish_directory",
    "read_at",
    "read_file",
    "split_trusted",
    "sync_directory",
    "write_new_at",
]

MAX_PATH_DEPTH = 64
MAX_INT64 = 2**63 - 1


# Values


def is_int(value: object, low: int, high: int) -> bool:
    """An exact integer (never a boolean) within inclusive bounds."""
    return type(value) is int and low <= value <= high


def is_finite(value: object) -> bool:
    """A finite int or float, never a boolean. Unlike the shared check, subclasses count."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def check_json_shape(text: str, *, depth: int, nodes: int) -> None:
    """Bound nesting and element count before any recursive decoder runs."""
    try:
        io.scan_json_shape(text, max_depth=depth, max_nodes=nodes)
    except io.JSONNestingError as exc:
        raise ValueError("JSON nesting limit exceeded") from exc


def check_tree(value: object, *, depth: int, nodes: int, chars: int) -> None:
    """Bound a decoded value iteratively. A cyclic value exceeds the depth limit."""
    try:
        io.check_json_tree(
            value,
            max_depth=depth,
            depth_mode="all_nodes_zero_based",
            max_nodes=nodes,
            max_string_chars=chars,
            check_finite_floats=False,
        )
    except io.JSONNestingError as exc:
        raise ValueError("nesting depth limit exceeded") from exc
    except io.JSONNodeLimitError as exc:
        raise ValueError("element limit exceeded") from exc
    except io.BoundedIOError as exc:
        raise ValueError("text limit exceeded") from exc


# Paths


def _temporary_roots() -> list[Path]:
    """Configured temporary directories. ``gettempdir`` would write probe files to find one.

    Unlike ``bounded_io.temporary_roots``, an explicit ``tempfile.tempdir`` is the only root.
    """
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
    if create:
        # Open first: mkdir on an existing directory can fail on a read-only filesystem.
        try:
            with io.open_directory_nofollow(root, readable=False):
                pass
        except FileNotFoundError:
            root.mkdir(parents=True, exist_ok=True)
    with io.open_directory_walk(root, relative, create=create, max_depth=MAX_PATH_DEPTH) as fd:
        yield fd


def check_syncable(fd: int) -> None:
    """Refuse a directory that cannot be synced before anything is written to it."""
    io.check_syncable_dir(fd)


def sync_directory(fd: int) -> None:
    """Persist directory entries. An ``O_PATH`` handle cannot be synced, so reopen it.

    An unreadable directory raises ``PermissionError``.
    """
    io.sync_directory_fd(fd)


# Files


def read_at(parent: int, name: str, limit: int, *, stable: bool = False) -> bytes:
    """Read a bounded regular file. With ``stable``, refuse one that changed meanwhile."""
    if not is_int(limit, 0, MAX_FILE_BYTES):
        raise ValueError("invalid byte limit")
    if name in ("", ".", "..") or "/" in name:
        raise ValueError("invalid artifact path")
    try:
        return io.read_at_fd(
            parent, name, max_bytes=limit, stable="size_and_mtime" if stable else "none"
        )
    except io.FileSizeLimitError as exc:
        raise io.FileSizeLimitError("artifact byte budget exceeded") from exc
    except io.UnsafeFileError as exc:
        raise UnsafeFileError("non-regular artifact") from exc
    except io.UnstableFileError as exc:
        raise UnstableFileError("artifact changed while reading") from exc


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
    io.write_new_at_fd(parent, name, data, mode=mode, mode_policy="umask", durable=True)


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
            folder = os.open(stage, io.READ_DIR_FLAGS, dir_fd=parent)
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
