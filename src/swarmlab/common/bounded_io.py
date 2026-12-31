"""Pure-stdlib fail-closed bounded I/O, no-follow path walking, atomic writes, and strict JSON.

All operations avoid ``os.sync()``, ``os.umask()``, and ``tempfile.gettempdir()`` probe writes,
own file descriptors and staging temporaries under ``BaseException`` cleanup, and expose explicit
policies for mode preservation, durability, symlink error translation, and JSON depth semantics.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import secrets
import stat
import tempfile
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, BinaryIO, Final, Literal, Never, TypeGuard, cast

MAX_FILE_BYTES: Final[int] = 256 * 1024 * 1024
MAX_PATH_DEPTH: Final[int] = 128
DEFAULT_READ_CHUNK_BYTES: Final[int] = 64 * 1024
DEFAULT_JSON_DEPTH: Final[int] = 64
DEFAULT_JSON_NODES: Final[int] = 1_000_000
_ATOMIC_CREATE_ATTEMPTS: Final[int] = 64

COMMON_FLAGS: Final[int] = os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOCTTY", 0)
WALK_DIR_FLAGS: Final[int] = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | COMMON_FLAGS
READ_DIR_FLAGS: Final[int] = os.O_RDONLY | os.O_DIRECTORY | os.O_NONBLOCK | COMMON_FLAGS
READ_FILE_FLAGS: Final[int] = os.O_RDONLY | os.O_NONBLOCK | COMMON_FLAGS
CREATE_FILE_FLAGS: Final[int] = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NONBLOCK | COMMON_FLAGS

_BEST_EFFORT_SYNC_ERRNOS: Final[frozenset[int]] = frozenset(
    code
    for code in (
        errno.EINVAL,
        errno.EROFS,
        errno.EBADF,
        errno.EPERM,
        getattr(errno, "EOPNOTSUPP", errno.EINVAL),
    )
)

# Possessive-quantifier regex: stays linear even on unterminated strings.
_JSON_TOKEN: Final[re.Pattern[str]] = re.compile(
    r'"[^"\\]*+(?:\\.[^"\\]*+)*+(?:"|\\?\Z)|[\[\]{},]', re.DOTALL
)


class BoundedIOError(ValueError):
    """Base error for fail-closed bounded I/O and structural validation."""


class UnsafeFileError(BoundedIOError):
    """Non-regular file, refused symlink, invalid path, or exceeded byte budget."""


class FileSizeLimitError(UnsafeFileError):
    """File or stream exceeded its explicit byte budget."""


class UnstableFileError(BoundedIOError):
    """File size or mtime_ns changed while being read."""


class JSONNestingError(BoundedIOError):
    """JSON input exceeded recursion or container nesting depth."""


class JSONNodeLimitError(BoundedIOError):
    """JSON input exceeded its explicit element budget."""


# ---------------------------------------------------------------------------
# Scalar & text validators
# ---------------------------------------------------------------------------


def is_strict_int(value: object) -> TypeGuard[int]:
    """Return True only for exact ``int`` values (never ``bool`` or subclasses)."""
    return type(value) is int


def is_finite_number(value: object) -> TypeGuard[int | float]:
    """Return True for finite ``int`` or ``float`` values (rejecting ``bool`` and overflow)."""
    if type(value) is not int and type(value) is not float:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def is_valid_utf8(text: str) -> bool:
    """Return False if ``text`` holds a lone surrogate."""
    if text.isascii():
        return True
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def require_int(
    value: object,
    name: str = "value",
    *,
    low: int | None = None,
    high: int | None = None,
) -> int:
    """Validate an exact ``int`` (never ``bool``) within optional inclusive bounds."""
    if not is_strict_int(value):
        raise ValueError(f"{name} must be an integer")
    if low is not None and value < low:
        raise ValueError(f"{name} must be >= {low}")
    if high is not None and value > high:
        raise ValueError(f"{name} must be <= {high}")
    return value


def require_finite_float(
    value: object,
    name: str = "value",
    *,
    low: float | None = None,
    high: float | None = None,
    low_inclusive: bool = True,
    high_inclusive: bool = True,
) -> float:
    """Validate a finite numeric value (never ``bool``) within optional bounds."""
    if not is_finite_number(value):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if low is not None and (number < low if low_inclusive else number <= low):
        op = ">=" if low_inclusive else ">"
        raise ValueError(f"{name} must be {op} {low}")
    if high is not None and (number > high if high_inclusive else number >= high):
        op = "<=" if high_inclusive else "<"
        raise ValueError(f"{name} must be {op} {high}")
    return number


def require_clean_text(
    value: object,
    name: str = "value",
    *,
    min_chars: int = 0,
    max_chars: int | None = None,
    max_bytes: int | None = None,
    allow_nul: bool = False,
    allow_newlines: bool = True,
) -> str:
    """Require a valid UTF-8 string free of surrogates and (by default) NUL bytes."""
    if type(value) is not str:
        raise ValueError(f"invalid {name}")
    if len(value) < min_chars or (max_chars is not None and len(value) > max_chars):
        raise ValueError(f"invalid {name}")
    if not allow_nul and "\x00" in value:
        raise ValueError(f"invalid {name}")
    if not allow_newlines and ("\n" in value or "\r" in value):
        raise ValueError(f"{name} must not contain newlines")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"invalid Unicode in {name}") from None
    if max_bytes is not None and len(encoded) > max_bytes:
        raise ValueError(f"oversize {name}")
    return value


def sanitize_bounded_text(
    value: object,
    name: str = "value",
    *,
    max_bytes: int,
    allow_empty: bool = False,
) -> str:
    """Escape NUL bytes and lone surrogates, failing closed if UTF-8 length exceeds ``max_bytes``."""
    require_int(max_bytes, "max_bytes", low=0)
    if type(value) is not str:
        raise ValueError(f"{name} must be a string")
    if not allow_empty and not value:
        raise ValueError(f"{name} must not be empty")
    sanitized = value.encode("utf-8", "backslashreplace").decode("utf-8").replace("\x00", "\\x00")
    if len(sanitized.encode("utf-8")) > max_bytes:
        raise ValueError(f"{name} exceeds {max_bytes} bytes")
    return sanitized


# ---------------------------------------------------------------------------
# Path validation, trusted roots, and no-follow directory walking
# ---------------------------------------------------------------------------


def _walk_dir_flags() -> int:
    """Compute walk flags dynamically so environments without ``os.O_PATH`` fall back cleanly."""
    return getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | COMMON_FLAGS


def temporary_roots() -> tuple[Path, ...]:
    """Read configured temporary directories without calling ``tempfile.gettempdir()``."""
    candidates: list[Path] = []
    seen: set[Path] = set()
    for raw in (
        *(os.environ.get(var) for var in ("TMPDIR", "TEMP", "TMP")),
        os.fsdecode(tempfile.tempdir) if tempfile.tempdir is not None else None,
        "/tmp",
    ):
        if not raw:
            continue
        candidate = Path(raw)
        if candidate.is_absolute() and candidate not in seen:
            seen.add(candidate)
            candidates.append(candidate)
    return tuple(candidates)


def validate_leaf_name(name: str) -> str:
    """Reject empty, ``.``, ``..``, ``/``, and NUL in a single path component."""
    if type(name) is not str or not name or name in (".", "..") or "/" in name or "\x00" in name:
        raise UnsafeFileError("invalid filename")
    return name


def validate_relative_path(
    relative: Path,
    *,
    require_leaf: bool = True,
    allow_parent: bool = False,
    max_depth: int = MAX_PATH_DEPTH,
) -> None:
    """Reject absolute paths, NUL, invalid leaves, excess depth and (by default) ``..``."""
    require_int(max_depth, "max_depth", low=1)
    if "\x00" in str(relative):
        raise UnsafeFileError("invalid path")
    if relative.is_absolute():
        raise UnsafeFileError("path must be relative")
    parts = relative.parts
    if not allow_parent and ".." in parts:
        raise UnsafeFileError("parent traversal rejected")
    if len(parts) > max_depth:
        raise UnsafeFileError(f"path exceeds maximum depth ({max_depth})")
    if require_leaf and (not parts or relative.name in ("", ".", "..")):
        raise UnsafeFileError("invalid path")


def split_trusted_root(
    path: Path,
    *,
    root: Path | None = None,
    resolve_tmp_prefix: bool = True,
    allow_parent: bool = False,
) -> tuple[Path, Path]:
    """Split ``path`` into ``(trusted_root, relative_remainder)`` for no-follow walking.

    - Only unconfined operator paths may opt into walking literal ``..`` components.
    - If ``root`` is given, resolves ``root`` when ``resolve_tmp_prefix`` is True and ensures
      ``path`` stays beneath ``root``.
    - If ``root`` is None and ``path`` is relative, uses the resolved working directory as root.
    - If ``root`` is None and ``path`` is absolute and ``resolve_tmp_prefix`` is True, selects
      the most specific existing prefix from :func:`temporary_roots` before falling back to
      ``path.anchor``.
    """
    if "\x00" in str(path):
        raise UnsafeFileError("invalid path")
    if ".." in path.parts and (not allow_parent or root is not None or resolve_tmp_prefix):
        raise UnsafeFileError("parent traversal rejected")

    if root is not None:
        if "\x00" in str(root):
            raise UnsafeFileError("invalid root path")
        if path.is_relative_to(root):
            rel = path.relative_to(root)
        elif not path.is_absolute():
            rel = path
        else:
            raise UnsafeFileError("path escapes root")
        if resolve_tmp_prefix:
            try:
                trusted = root.resolve(strict=True)
            except RuntimeError as exc:
                raise OSError(errno.ELOOP, "symlink loop in root") from exc
        else:
            trusted = root
        return trusted, rel

    if not path.is_absolute():
        try:
            return Path(".").resolve(strict=True), path
        except RuntimeError as exc:
            raise OSError(errno.ELOOP, "symlink loop in working directory") from exc

    if resolve_tmp_prefix:
        matches = [lexical for lexical in temporary_roots() if path.is_relative_to(lexical)]
        # Prefer the most specific temporary root so TMPDIR overrides cached /tmp.
        matches.sort(key=lambda item: len(item.parts), reverse=True)
        for lexical in matches:
            try:
                resolved = lexical.resolve(strict=True)
            except FileNotFoundError:
                continue
            except RuntimeError as exc:
                raise OSError(errno.ELOOP, "symlink loop in temporary root") from exc
            return resolved, path.relative_to(lexical)

    anchor = Path(path.anchor)
    return anchor, path.relative_to(anchor)


def _symlink_failure(exc: OSError, path: Path | str, parent: int | None = None) -> bool:
    # Linux reports ENOTDIR for O_DIRECTORY | O_NOFOLLOW on symlinks.
    if exc.errno == errno.ENOTDIR:
        with suppress(OSError):
            return stat.S_ISLNK(os.stat(path, dir_fd=parent, follow_symlinks=False).st_mode)
    return exc.errno == errno.ELOOP


def _open_dir_component(
    parent_fd: int,
    part: str,
    flags: int,
    *,
    create: bool,
    symlink_error: Literal["os_error", "value_error"],
) -> int:
    """Open one directory component under ``parent_fd`` using open-before-mkdir."""
    try:
        return os.open(part, flags, dir_fd=parent_fd)
    except FileNotFoundError:
        if not create:
            raise
    except OSError as exc:
        if symlink_error == "value_error" and _symlink_failure(exc, part, parent_fd):
            raise UnsafeFileError(f"refusing symlink path component: {part}") from exc
        raise

    with suppress(FileExistsError):
        os.mkdir(part, 0o777, dir_fd=parent_fd)
    try:
        return os.open(part, flags, dir_fd=parent_fd)
    except OSError as exc:
        if symlink_error == "value_error" and _symlink_failure(exc, part, parent_fd):
            raise UnsafeFileError(f"refusing symlink path component: {part}") from exc
        raise


@contextmanager
def open_directory_nofollow(
    path: Path,
    *,
    readable: bool = True,
    symlink_error: Literal["os_error", "value_error"] = "os_error",
) -> Generator[int]:
    """Open ``path`` directly as a directory without following its leaf component."""
    if "\x00" in str(path):
        raise UnsafeFileError("invalid directory path")
    flags = READ_DIR_FLAGS if readable else _walk_dir_flags()
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if symlink_error == "value_error" and _symlink_failure(exc, path):
            raise UnsafeFileError(f"refusing symlink directory: {path.name}") from exc
        raise
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def open_directory_walk(
    root: Path,
    relative: Path = Path("."),
    *,
    create: bool = False,
    readable: bool = False,
    allow_parent: bool = False,
    max_depth: int = MAX_PATH_DEPTH,
    symlink_error: Literal["os_error", "value_error"] = "os_error",
) -> Generator[int]:
    """Open ``root`` and walk ``relative`` components without following symlinks.

    Uses ``O_PATH`` (when available) on intermediate directories and on the leaf when
    ``readable=False``, and open-before-mkdir so existing directories on read-only mounts
    succeed even when ``create=True``.
    """
    if "\x00" in str(root):
        raise UnsafeFileError("invalid root path")
    validate_relative_path(
        relative, require_leaf=False, max_depth=max_depth, allow_parent=allow_parent
    )
    parts = relative.parts
    walk_flags = _walk_dir_flags()
    leaf_flags = READ_DIR_FLAGS if readable else walk_flags
    root_flags = leaf_flags if not parts else walk_flags
    try:
        fd = os.open(root, root_flags)
    except OSError as exc:
        if symlink_error == "value_error" and _symlink_failure(exc, root):
            raise UnsafeFileError(f"refusing symlink directory: {root}") from exc
        raise
    try:
        for index, part in enumerate(parts):
            flags = leaf_flags if index == len(parts) - 1 else walk_flags
            child = _open_dir_component(fd, part, flags, create=create, symlink_error=symlink_error)
            old, fd = fd, child
            os.close(old)
        yield fd
    finally:
        os.close(fd)


def reopen_readable_dir(dir_fd: int) -> int:
    """Reopen ``dir_fd`` (including ``O_PATH``) as a readable directory descriptor.

    Raises ``PermissionError`` explicitly on search-only (e.g. ``0311``) directories.
    """
    return os.open(".", READ_DIR_FLAGS, dir_fd=dir_fd)


def check_syncable_dir(dir_fd: int) -> None:
    """Verify ``dir_fd`` can be reopened for ``fsync`` before staging work."""
    readable_fd = reopen_readable_dir(dir_fd)
    os.close(readable_fd)


def sync_directory_fd(dir_fd: int, *, best_effort: bool = False) -> None:
    """Fsync ``dir_fd``, reopening ``.`` so ``O_PATH`` descriptors work cleanly.

    When ``best_effort=True``, suppresses only ``EINVAL``, ``EROFS``, ``EBADF``, ``EPERM``,
    and ``EOPNOTSUPP`` (never real ``EIO``).
    """
    try:
        readable_fd = reopen_readable_dir(dir_fd)
    except OSError as exc:
        if best_effort and exc.errno in _BEST_EFFORT_SYNC_ERRNOS:
            return
        raise
    try:
        os.fsync(readable_fd)
    except OSError as exc:
        if best_effort and exc.errno in _BEST_EFFORT_SYNC_ERRNOS:
            return
        raise
    finally:
        os.close(readable_fd)


def sync_directory(path: Path, *, resolve_root: bool = False, best_effort: bool = False) -> None:
    """Open ``path`` as a directory with ``O_NOFOLLOW`` and ``fsync`` it."""
    target = path.resolve(strict=True) if resolve_root else path
    with open_directory_nofollow(target, readable=True) as fd:
        try:
            os.fsync(fd)
        except OSError as exc:
            if best_effort and exc.errno in _BEST_EFFORT_SYNC_ERRNOS:
                return
            raise


# ---------------------------------------------------------------------------
# Bounded file and directory reading
# ---------------------------------------------------------------------------


def _validate_byte_limit(
    max_bytes: int | None,
    *,
    min_bytes_limit: int,
    max_bytes_ceiling: int | None,
) -> int | None:
    if max_bytes is None:
        return None
    return require_int(max_bytes, "max_bytes", low=min_bytes_limit, high=max_bytes_ceiling)


def fdopen_regular_fd(
    fd: int,
    *,
    max_bytes: int | None,
    min_bytes_limit: int = 0,
    max_bytes_ceiling: int | None = MAX_FILE_BYTES,
    mode: str = "rb",
    **fdopen_kwargs: Any,
) -> Any:
    """Validate ``fd`` is a bounded regular file and return an owning file object.

    Always closes ``fd`` if validation or ``os.fdopen`` fails.
    """
    try:
        checked_limit = _validate_byte_limit(
            max_bytes, min_bytes_limit=min_bytes_limit, max_bytes_ceiling=max_bytes_ceiling
        )
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise UnsafeFileError("path is not a regular file")
        if checked_limit is not None and info.st_size > checked_limit:
            raise FileSizeLimitError(
                f"file exceeds maximum size ({info.st_size} > {checked_limit} bytes)"
            )
        return os.fdopen(fd, mode, **fdopen_kwargs)
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def open_regular_stream_fd(
    fd: int,
    *,
    max_bytes: int | None,
    min_bytes_limit: int = 0,
    max_bytes_ceiling: int | None = MAX_FILE_BYTES,
    mode: str = "rb",
    **fdopen_kwargs: Any,
) -> Generator[tuple[Any, os.stat_result]]:
    """Take unconditional ownership of ``fd``, validate regular/size, and yield ``(stream, stat)``."""
    try:
        checked_limit = _validate_byte_limit(
            max_bytes, min_bytes_limit=min_bytes_limit, max_bytes_ceiling=max_bytes_ceiling
        )
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise UnsafeFileError("path is not a regular file")
        if checked_limit is not None and info.st_size > checked_limit:
            raise FileSizeLimitError(
                f"file exceeds maximum size ({info.st_size} > {checked_limit} bytes)"
            )
        with os.fdopen(fd, mode, closefd=False, **fdopen_kwargs) as stream:
            yield stream, info
    finally:
        os.close(fd)


def read_regular_fd(
    fd: int,
    *,
    max_bytes: int,
    min_bytes_limit: int = 0,
    max_bytes_ceiling: int | None = MAX_FILE_BYTES,
    stable: Literal["none", "size", "size_and_mtime"] = "none",
    on_chunk: Callable[[bytes], object] | None = None,
) -> bytes:
    """Read an already-open regular FD without closing it (caller owns ``fd``)."""
    require_int(max_bytes, "max_bytes", low=min_bytes_limit, high=max_bytes_ceiling)
    before = os.fstat(fd)
    if not stat.S_ISREG(before.st_mode):
        raise UnsafeFileError("path is not a regular file")
    if before.st_size > max_bytes:
        raise FileSizeLimitError(
            f"file exceeds maximum size ({before.st_size} > {max_bytes} bytes)"
        )
    data = bytearray()
    while True:
        remaining = max_bytes + 1 - len(data)
        chunk = os.read(fd, min(DEFAULT_READ_CHUNK_BYTES, remaining))
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > max_bytes:
            raise FileSizeLimitError(f"file exceeds maximum read size ({max_bytes} bytes)")
        if on_chunk is not None:
            on_chunk(chunk)
    if stable != "none":
        after = os.fstat(fd)
        if len(data) != before.st_size or after.st_size != before.st_size:
            raise UnstableFileError("file changed while it was read")
        if stable == "size_and_mtime" and after.st_mtime_ns != before.st_mtime_ns:
            raise UnstableFileError("file changed while it was read")
    return bytes(data)


def open_regular_file(
    path: Path,
    *,
    root: Path | None = None,
    walk_ancestors: bool = True,
    resolve_tmp_prefix: bool = True,
    allow_parent: bool = False,
    symlink_error: Literal["os_error", "value_error"] = "os_error",
) -> int:
    """Open ``path`` with ``O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC``."""
    if "\x00" in str(path):
        raise UnsafeFileError("invalid file path")
    if not walk_ancestors:
        try:
            return os.open(path, READ_FILE_FLAGS)
        except OSError as exc:
            if symlink_error == "value_error" and exc.errno == errno.ELOOP:
                raise UnsafeFileError(f"refusing symlink path: {path.name}") from exc
            raise

    trusted_root, relative = split_trusted_root(
        path, root=root, resolve_tmp_prefix=resolve_tmp_prefix, allow_parent=allow_parent
    )
    validate_relative_path(relative, require_leaf=True, allow_parent=allow_parent)
    with open_directory_walk(
        trusted_root,
        relative.parent,
        allow_parent=allow_parent,
        create=False,
        readable=False,
        symlink_error=symlink_error,
    ) as dir_fd:
        try:
            return os.open(relative.name, READ_FILE_FLAGS, dir_fd=dir_fd)
        except OSError as exc:
            if symlink_error == "value_error" and exc.errno == errno.ELOOP:
                raise UnsafeFileError(f"refusing symlink path: {relative.name}") from exc
            raise


def _read_stream_bounded(
    stream: BinaryIO,
    fd: int,
    before: os.stat_result,
    *,
    max_bytes: int,
    stable: Literal["none", "size", "size_and_mtime"],
) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        remaining = max_bytes + 1 - total
        chunk = stream.read(min(DEFAULT_READ_CHUNK_BYTES, remaining))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise FileSizeLimitError(f"file exceeds maximum read size ({max_bytes} bytes)")
        chunks.append(chunk)
    if stable != "none":
        after = os.fstat(fd)
        if total != before.st_size or after.st_size != before.st_size:
            raise UnstableFileError("file changed while it was read")
        if stable == "size_and_mtime" and after.st_mtime_ns != before.st_mtime_ns:
            raise UnstableFileError("file changed while it was read")
    return b"".join(chunks)


def read_regular_bytes(
    path: Path,
    *,
    max_bytes: int,
    min_bytes_limit: int = 0,
    max_bytes_ceiling: int | None = MAX_FILE_BYTES,
    root: Path | None = None,
    walk_ancestors: bool = True,
    resolve_tmp_prefix: bool = True,
    allow_parent: bool = False,
    stable: Literal["none", "size", "size_and_mtime"] = "none",
    symlink_error: Literal["os_error", "value_error"] = "os_error",
) -> bytes:
    """Open and read a bounded regular file without following symlinks or leaking descriptors."""
    require_int(max_bytes, "max_bytes", low=min_bytes_limit, high=max_bytes_ceiling)
    fd = open_regular_file(
        path,
        allow_parent=allow_parent,
        root=root,
        walk_ancestors=walk_ancestors,
        resolve_tmp_prefix=resolve_tmp_prefix,
        symlink_error=symlink_error,
    )
    with open_regular_stream_fd(
        fd,
        max_bytes=max_bytes,
        min_bytes_limit=min_bytes_limit,
        max_bytes_ceiling=max_bytes_ceiling,
        mode="rb",
    ) as (stream, before):
        return _read_stream_bounded(stream, fd, before, max_bytes=max_bytes, stable=stable)


def read_regular_text(
    path: Path,
    *,
    max_bytes: int,
    encoding: str = "utf-8",
    errors: str = "strict",
    normalize_newlines: bool = True,
    min_bytes_limit: int = 0,
    max_bytes_ceiling: int | None = MAX_FILE_BYTES,
    root: Path | None = None,
    walk_ancestors: bool = True,
    resolve_tmp_prefix: bool = True,
    stable: Literal["none", "size", "size_and_mtime"] = "none",
    symlink_error: Literal["os_error", "value_error"] = "os_error",
) -> str:
    """Read a regular file as text with optional universal-newline (CRLF / bare-CR -> LF) folding."""
    raw = read_regular_bytes(
        path,
        max_bytes=max_bytes,
        min_bytes_limit=min_bytes_limit,
        max_bytes_ceiling=max_bytes_ceiling,
        root=root,
        walk_ancestors=walk_ancestors,
        resolve_tmp_prefix=resolve_tmp_prefix,
        stable=stable,
        symlink_error=symlink_error,
    )
    text = raw.decode(encoding, errors=errors)
    if normalize_newlines:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def read_at_fd(
    parent_fd: int,
    name: str,
    *,
    max_bytes: int,
    min_bytes_limit: int = 0,
    max_bytes_ceiling: int | None = MAX_FILE_BYTES,
    stable: Literal["none", "size", "size_and_mtime"] = "none",
    symlink_error: Literal["os_error", "value_error"] = "os_error",
) -> bytes:
    """Open and read regular file ``name`` below open directory ``parent_fd``."""
    validate_leaf_name(name)
    require_int(max_bytes, "max_bytes", low=min_bytes_limit, high=max_bytes_ceiling)
    try:
        fd = os.open(name, READ_FILE_FLAGS, dir_fd=parent_fd)
    except OSError as exc:
        if symlink_error == "value_error" and exc.errno == errno.ELOOP:
            raise UnsafeFileError(f"refusing symlink path: {name}") from exc
        raise
    try:
        return read_regular_fd(
            fd,
            max_bytes=max_bytes,
            min_bytes_limit=min_bytes_limit,
            max_bytes_ceiling=max_bytes_ceiling,
            stable=stable,
        )
    finally:
        os.close(fd)


def iter_bounded_stream_lines(
    stream: BinaryIO,
    *,
    name: str,
    max_file_bytes: int,
    max_line_bytes: int,
    max_lines: int,
    strip_lf: bool = True,
    hasher: Any | None = None,
) -> Iterator[tuple[int, bytes]]:
    """Stream physical lines incrementally, bounding file bytes, line count, and per-line bytes."""
    require_int(max_file_bytes, "max_file_bytes", low=0)
    require_int(max_line_bytes, "max_line_bytes", low=0)
    require_int(max_lines, "max_lines", low=0)
    total_bytes = 0
    line_no = 0
    read_cap = max_line_bytes + 2
    while chunk := stream.readline(read_cap):
        total_bytes += len(chunk)
        if total_bytes > max_file_bytes:
            raise FileSizeLimitError(
                f"{name}: file exceeds maximum read size ({max_file_bytes} bytes)"
            )
        if hasher is not None:
            hasher.update(chunk)
        line_no += 1
        if line_no > max_lines:
            raise BoundedIOError(f"{name}: exceeds maximum line limit ({max_lines})")
        raw_line = chunk[:-1] if strip_lf and chunk.endswith(b"\n") else chunk
        if len(raw_line) > max_line_bytes:
            raise FileSizeLimitError(
                f"{name}:{line_no}: line exceeds maximum byte limit ({max_line_bytes})"
            )
        yield line_no, raw_line


def scan_dir_fd(
    dir_fd: int,
    *,
    max_entries: int,
    sorted_names: bool = False,
    suffix: str | None = None,
    refuse_entry_symlinks: bool = False,
    cache_is_dir: bool = False,
) -> list[os.DirEntry[str]]:
    """Scan ``dir_fd`` counting every entry (including non-matching ones) against ``max_entries``."""
    require_int(max_entries, "max_entries", low=0)
    matched: list[os.DirEntry[str]] = []
    seen = 0
    with os.scandir(dir_fd) as entries:
        for entry in entries:
            seen += 1
            if seen > max_entries:
                raise BoundedIOError(f"directory exceeds maximum entry limit ({max_entries})")
            if suffix is not None and not entry.name.endswith(suffix):
                continue
            if refuse_entry_symlinks and entry.is_symlink():
                raise UnsafeFileError(f"refusing symlink entry: {entry.name}")
            if cache_is_dir:
                entry.is_dir(follow_symlinks=False)
            matched.append(entry)
    if sorted_names:
        matched.sort(key=lambda entry: entry.name)
    return matched


# ---------------------------------------------------------------------------
# Atomic & exclusive file writes
# ---------------------------------------------------------------------------


def atomic_write_at_fd(
    dir_fd: int,
    name: str,
    data: bytes,
    *,
    max_bytes: int | None = None,
    mode: int | None = None,
    mode_policy: Literal["preserve", "force"] = "preserve",
    exclusive: bool = False,
    durable: bool = False,
    temp_prefix: str = ".pending-",
    best_effort_dir_sync: bool = True,
) -> str:
    """Atomically publish ``data`` at ``(dir_fd, name)`` and return its SHA-256 hex digest.

    - ``mode_policy="preserve"`` (default): preserves existing regular file's ``st_mode & 0o777``
      on replacement (staging at ``0o600`` then ``fchmod``); for brand-new files, opens with
      ``mode or 0o666`` so the kernel applies the process umask without touching ``os.umask()``.
    - ``mode_policy="force"``: requires ``mode``; stages at ``0o600`` then calls ``os.fchmod``.
    - ``exclusive=True``: stages to a unique temp file, then publishes via
      ``os.link(..., follow_symlinks=False)`` and unlinks the staging name so readers never see
      partial bytes and late winners lose cleanly with ``FileExistsError``.
    - ``best_effort_dir_sync=True`` suppresses every ``OSError`` (even ``EIO``) from the directory
      sync, because the file is already committed and an error would read as a failed write. This
      is broader than ``sync_directory_fd(best_effort=True)``, which ignores only the errnos of
      filesystems without directory fsync and never ``EIO``. With ``False``, an unsyncable
      directory is refused before staging and a later sync error is raised after the commit.
    """
    validate_leaf_name(name)
    if max_bytes is not None:
        require_int(max_bytes, "max_bytes", low=0)
        if len(data) > max_bytes:
            raise FileSizeLimitError(f"output exceeds byte limit ({max_bytes} bytes)")
    if mode_policy == "force" and mode is None:
        raise ValueError("mode is required when mode_policy='force'")

    if durable and not best_effort_dir_sync:
        check_syncable_dir(dir_fd)

    existing_mode: int | None = None
    try:
        info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        info = None
    if info is not None:
        if exclusive:
            raise FileExistsError(errno.EEXIST, "file already exists", name)
        if not stat.S_ISREG(info.st_mode):
            raise UnsafeFileError(f"refusing to replace non-regular path: {name}")
        existing_mode = info.st_mode & 0o777

    if mode_policy == "force":
        assert mode is not None
        open_mode = 0o600
        fchmod_mode: int | None = mode
    elif existing_mode is not None:
        open_mode = 0o600
        fchmod_mode = existing_mode
    else:
        open_mode = mode if mode is not None else 0o666
        fchmod_mode = None

    fd = -1
    tmp_name: str | None = None
    for _ in range(_ATOMIC_CREATE_ATTEMPTS):
        candidate = f"{temp_prefix}{secrets.token_hex(16)}"
        try:
            fd = os.open(candidate, CREATE_FILE_FLAGS, open_mode, dir_fd=dir_fd)
            tmp_name = candidate
            break
        except FileExistsError:
            continue
    if fd < 0 or tmp_name is None:
        raise OSError(errno.EEXIST, "unable to allocate unique temporary file")

    renamed = False
    try:
        try:
            staged_info = os.fstat(fd)
            if not stat.S_ISREG(staged_info.st_mode):
                raise UnsafeFileError("staging file is not a regular file")
            with os.fdopen(fd, "wb", closefd=False) as stream:
                stream.write(data)
                stream.flush()
            if fchmod_mode is not None:
                os.fchmod(fd, fchmod_mode)
            if durable:
                os.fsync(fd)
        finally:
            os.close(fd)

        if exclusive:
            try:
                os.link(
                    tmp_name,
                    name,
                    src_dir_fd=dir_fd,
                    dst_dir_fd=dir_fd,
                    follow_symlinks=False,
                )
            except OSError as exc:
                if exc.errno == errno.EXDEV:
                    raise OSError(
                        errno.EXDEV, "cross-device link during exclusive publish", name
                    ) from exc
                raise
        else:
            try:
                current = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            except FileNotFoundError:
                current = None
            if current is not None and not stat.S_ISREG(current.st_mode):
                raise UnsafeFileError(f"refusing to replace non-regular path: {name}")
            os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            renamed = True
    finally:
        # Linking publishes a second name; only replacement consumes the staging name.
        # So this runs after a commit or while unwinding, and must not mask either outcome.
        if not renamed:
            with suppress(OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)

    if durable:
        try:
            sync_directory_fd(dir_fd)
        except OSError:
            if not best_effort_dir_sync:
                raise
    return hashlib.sha256(data).hexdigest()


def atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    max_bytes: int | None = None,
    mode: int | None = None,
    mode_policy: Literal["preserve", "force"] = "preserve",
    exclusive: bool = False,
    durable: bool = False,
    create_parents: bool = False,
    root: Path | None = None,
    walk_ancestors: bool = True,
    resolve_tmp_prefix: bool = True,
    allow_parent: bool = False,
    symlink_error: Literal["os_error", "value_error"] = "value_error",
    temp_prefix: str = ".pending-",
    best_effort_dir_sync: bool = True,
) -> str:
    """Atomically write ``target`` and return its SHA-256 hex digest."""
    if "\x00" in str(target) or not target.name or target.name in (".", ".."):
        raise UnsafeFileError("invalid output path")
    if walk_ancestors:
        trusted_root, relative = split_trusted_root(
            target, root=root, resolve_tmp_prefix=resolve_tmp_prefix, allow_parent=allow_parent
        )
        validate_relative_path(relative, require_leaf=True, allow_parent=allow_parent)
        with open_directory_walk(
            trusted_root,
            relative.parent,
            create=create_parents,
            allow_parent=allow_parent,
            readable=False,
            symlink_error=symlink_error,
        ) as dir_fd:
            return atomic_write_at_fd(
                dir_fd,
                relative.name,
                data,
                max_bytes=max_bytes,
                mode=mode,
                mode_policy=mode_policy,
                exclusive=exclusive,
                durable=durable,
                temp_prefix=temp_prefix,
                best_effort_dir_sync=best_effort_dir_sync,
            )

    parent = target.parent
    if create_parents:
        try:
            with open_directory_nofollow(parent, readable=False, symlink_error=symlink_error):
                pass
        except FileNotFoundError:
            parent.mkdir(parents=True, exist_ok=True)
    with open_directory_nofollow(parent, readable=False, symlink_error=symlink_error) as dir_fd:
        return atomic_write_at_fd(
            dir_fd,
            target.name,
            data,
            max_bytes=max_bytes,
            mode=mode,
            mode_policy=mode_policy,
            exclusive=exclusive,
            durable=durable,
            temp_prefix=temp_prefix,
            best_effort_dir_sync=best_effort_dir_sync,
        )


def write_new_at_fd(
    dir_fd: int,
    name: str,
    data: bytes,
    *,
    mode: int = 0o644,
    mode_policy: Literal["force", "umask"] = "force",
    durable: bool = False,
) -> None:
    """Direct exclusive creation without hardlinks. Readers may see in-progress writes."""
    validate_leaf_name(name)
    open_mode = 0o600 if mode_policy == "force" else mode
    fd = os.open(name, CREATE_FILE_FLAGS, open_mode, dir_fd=dir_fd)
    try:
        try:
            # Unbuffered os.write calls, so that a write without progress is an error.
            with os.fdopen(fd, "wb", buffering=0, closefd=False) as stream:
                view = memoryview(data)
                while view:
                    written = os.write(stream.fileno(), view)
                    if written <= 0:
                        raise OSError(errno.EIO, "write made no progress")
                    view = view[written:]
            if mode_policy == "force":
                os.fchmod(fd, mode)
            if durable:
                os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:
        with suppress(OSError):
            os.unlink(name, dir_fd=dir_fd)
        raise


# ---------------------------------------------------------------------------
# Strict JSON parsing, pre-parse depth scanning, and iterative tree auditing
# ---------------------------------------------------------------------------


def reject_json_constant(token: str) -> Never:
    """Reject JSON ``NaN``, ``Infinity``, and ``-Infinity`` constants."""
    raise ValueError(f"non-finite JSON constant rejected: {token!r}")


def parse_finite_json_float(token: str) -> float:
    """Parse JSON floats while rejecting overflow to non-finite values."""
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON float rejected: {token!r}")
    return value


def unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Decode a JSON object, failing closed on duplicate keys."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key rejected: {key!r}")
        out[key] = value
    return out


def scan_json_shape(
    text: str,
    *,
    max_depth: int,
    max_nodes: int | None = None,
    reject_unmatched_closer: bool = True,
) -> None:
    """Linear-time pre-parse scanner for JSON nesting depth and optional element count."""
    require_int(max_depth, "max_depth", low=1)
    if max_nodes is not None:
        require_int(max_nodes, "max_nodes", low=1)
    level = 0
    count = 1
    for match in _JSON_TOKEN.finditer(text):
        token = match[0]
        if token in ("[", "{"):
            level += 1
            count += 1
        elif token in ("]", "}"):
            if level == 0:
                if reject_unmatched_closer:
                    raise JSONNestingError("unmatched JSON closing delimiter")
            else:
                level -= 1
        elif token == ",":
            count += 1
        if level > max_depth:
            raise JSONNestingError("JSON nesting too deep")
        if max_nodes is not None and count > max_nodes:
            raise JSONNodeLimitError("JSON element limit exceeded")


def check_json_tree(
    value: object,
    *,
    max_depth: int = DEFAULT_JSON_DEPTH,
    depth_mode: Literal["containers", "all_nodes_zero_based"] = "containers",
    max_nodes: int | None = None,
    count_mapping_keys: bool = False,
    max_object_keys: int | None = None,
    max_string_chars: int | None = None,
    max_string_utf8_bytes: int | None = None,
    check_finite_floats: bool = True,
    check_utf8_strings: bool = False,
    reject_nul_strings: bool = False,
    max_int_bits: int | None = None,
    unwrap_node: Callable[[object], tuple[bool, object]] | None = None,
) -> None:
    """Iteratively validate a decoded JSON/YAML tree without using Python recursion.

    - ``depth_mode="containers"`` (default): root container has depth 1; empty ``[[]]`` and
      ``[[0]]`` both have depth 2.
    - ``depth_mode="all_nodes_zero_based"``: root has depth 0 and scalars are checked at
      ``parent_depth + 1`` (legacy compatibility for MCP/science/support).
    """
    require_int(max_depth, "max_depth", low=0)
    if max_nodes is not None:
        require_int(max_nodes, "max_nodes", low=1)
    if max_object_keys is not None:
        require_int(max_object_keys, "max_object_keys", low=0)
    if max_string_chars is not None:
        require_int(max_string_chars, "max_string_chars", low=0)
    if max_string_utf8_bytes is not None:
        require_int(max_string_utf8_bytes, "max_string_utf8_bytes", low=0)
    if max_int_bits is not None:
        require_int(max_int_bits, "max_int_bits", low=1)

    chars_left = max_string_chars
    utf8_left = max_string_utf8_bytes

    def _check_str(text: str) -> None:
        nonlocal chars_left, utf8_left
        if reject_nul_strings and "\x00" in text:
            raise BoundedIOError("invalid JSON string")
        if chars_left is not None:
            chars_left -= len(text)
            if chars_left < 0:
                raise BoundedIOError("JSON text too large")
        if utf8_left is not None:
            if len(text) > utf8_left:
                raise BoundedIOError("JSON text too large")
            try:
                encoded_len = len(text.encode("utf-8"))
            except UnicodeEncodeError:
                raise BoundedIOError("invalid Unicode surrogate in JSON") from None
            utf8_left -= encoded_len
            if utf8_left < 0:
                raise BoundedIOError("JSON text too large")
        elif check_utf8_strings and not is_valid_utf8(text):
            raise BoundedIOError("invalid Unicode surrogate in JSON")

    stack: list[tuple[object, int]] = [(value, 0)]
    nodes = 0
    zero_based = depth_mode == "all_nodes_zero_based"
    while stack:
        current, depth = stack.pop()
        nodes += 1
        if depth > max_depth:
            raise JSONNestingError("JSON tree depth limit exceeded")
        if max_nodes is not None and nodes > max_nodes:
            raise JSONNodeLimitError("JSON tree node limit exceeded")

        if unwrap_node is not None:
            unwrapped, next_value = unwrap_node(current)
            if unwrapped:
                stack.append((next_value, depth + 1))
                continue

        if isinstance(current, str):
            _check_str(current)
        elif isinstance(current, float):
            if check_finite_floats and not math.isfinite(current):
                raise BoundedIOError("non-finite JSON number")
        elif isinstance(current, int) and not isinstance(current, bool):
            if max_int_bits is not None and current.bit_length() > max_int_bits:
                raise BoundedIOError("oversized integer")
        elif isinstance(current, Mapping):
            mapping = cast(Mapping[object, object], current)
            next_depth = depth + 1
            if not zero_based and next_depth > max_depth:
                raise JSONNestingError("JSON nesting too deep")
            if max_object_keys is not None and len(mapping) > max_object_keys:
                raise BoundedIOError("JSON object exceeds key limit")
            children = len(mapping) * (2 if count_mapping_keys else 1)
            if max_nodes is not None and nodes + len(stack) + children > max_nodes:
                raise JSONNodeLimitError("JSON tree node limit exceeded")
            for key, item in mapping.items():
                if count_mapping_keys:
                    stack.append((item, next_depth))
                    stack.append((key, next_depth))
                else:
                    if isinstance(key, str):
                        _check_str(key)
                    stack.append((item, next_depth))
        elif isinstance(current, (list, tuple)):
            items = cast(list[object] | tuple[object, ...], current)
            next_depth = depth + 1
            if not zero_based and next_depth > max_depth:
                raise JSONNestingError("JSON nesting too deep")
            if max_nodes is not None and nodes + len(stack) + len(items) > max_nodes:
                raise JSONNodeLimitError("JSON tree node limit exceeded")
            stack.extend((item, next_depth) for item in items)


def loads_strict_json(
    raw: str | bytes,
    *,
    max_bytes: int | None = None,
    max_depth: int | None = None,
    max_nodes: int | None = None,
    object_pairs_hook: Callable[[list[tuple[str, Any]]], Any] | None = None,
    on_recursion_error: Literal["nesting_error", "value_error", "raise"] = "nesting_error",
    pre_scan_depth: bool = True,
) -> Any:
    """Parse UTF-8 JSON strictly: reject NaN/Infinity/overflow, duplicate keys, and excess nesting."""
    if max_bytes is not None:
        require_int(max_bytes, "max_bytes", low=1)
        if isinstance(raw, bytes):
            if len(raw) > max_bytes:
                raise FileSizeLimitError("oversized JSON")
            text = raw.decode("utf-8")
        else:
            if len(raw) > max_bytes:
                raise FileSizeLimitError("oversized JSON")
            try:
                encoded = raw.encode("utf-8")
            except UnicodeEncodeError:
                raise BoundedIOError("invalid Unicode surrogate in JSON") from None
            if len(encoded) > max_bytes:
                raise FileSizeLimitError("oversized JSON")
            text = raw
    else:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw

    if max_depth is not None and pre_scan_depth:
        scan_json_shape(text, max_depth=max_depth, max_nodes=max_nodes)

    try:
        parsed = json.loads(
            text,
            parse_constant=reject_json_constant,
            parse_float=parse_finite_json_float,
            object_pairs_hook=object_pairs_hook or unique_json_pairs,
        )
    except RecursionError as exc:
        if on_recursion_error == "raise":
            raise
        if on_recursion_error == "value_error":
            raise ValueError("excessive JSON depth") from exc
        raise JSONNestingError("JSON nesting depth exceeded") from exc

    if max_depth is not None and not pre_scan_depth:
        check_json_tree(parsed, max_depth=max_depth, max_nodes=max_nodes)
    elif max_nodes is not None and max_depth is None:
        check_json_tree(parsed, max_depth=DEFAULT_JSON_DEPTH, max_nodes=max_nodes)
    return parsed


def dumps_strict_json(
    obj: object,
    *,
    max_bytes: int | None = None,
    max_depth: int = DEFAULT_JSON_DEPTH,
    sort_keys: bool = False,
    indent: int | None = None,
) -> str:
    """Serialize ``obj`` to strict JSON after iteratively validating depth, finiteness, and UTF-8."""
    if max_bytes is not None:
        require_int(max_bytes, "max_bytes", low=1)
    check_json_tree(obj, max_depth=max_depth, check_finite_floats=True, check_utf8_strings=True)
    rendered = json.dumps(obj, allow_nan=False, sort_keys=sort_keys, indent=indent)
    if max_bytes is not None and len(rendered.encode("utf-8")) > max_bytes:
        raise FileSizeLimitError(f"serialized JSON exceeds {max_bytes} bytes")
    return rendered
