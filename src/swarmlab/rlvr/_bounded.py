"""Shared TigerStyle bounds, strict JSON, FD-safe I/O, and atomic publish helpers for RLVR."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, BinaryIO

from swarmlab.common import bounded_io as io
from swarmlab.common.bounded_io import JSONNestingError as JSONNestingError
from swarmlab.common.bounded_io import is_finite_number as is_finite_number
from swarmlab.common.bounded_io import is_strict_int as is_strict_int
from swarmlab.common.bounded_io import iter_bounded_stream_lines as iter_bounded_stream_lines
from swarmlab.common.bounded_io import parse_finite_json_float as parse_finite_json_float
from swarmlab.common.bounded_io import reject_json_constant as reject_json_constant
from swarmlab.common.bounded_io import require_finite_float as require_finite_float
from swarmlab.common.bounded_io import require_int as require_int
from swarmlab.common.bounded_io import unique_json_pairs as unique_json_pairs
from swarmlab.contracts.secret_guard import refuse_symlinks_in_path


def _temp_path(path: Path, *, directory: bool = False) -> Path:
    # Resolve only the operator-selected prefix, never an artifact component.
    configured = os.environ.get("TMPDIR")
    if configured and os.path.isabs(configured):
        root = Path(configured)
        if path.is_relative_to(root) and (directory or path != root):
            rel = path.relative_to(root)
            if ".." in rel.parts:
                raise OSError("parent traversal below TMPDIR")
            try:
                return root.resolve(strict=True) / rel
            except FileNotFoundError:
                return path
            except RuntimeError as exc:
                raise OSError("symlink loop in TMPDIR") from exc
    return path


DEFAULT_MAX_FILE_BYTES = 64 << 20  # 64 MiB
DEFAULT_MAX_JSON_BYTES = 16 << 20  # 16 MiB
DEFAULT_MAX_LINE_BYTES = 16 << 20  # 16 MiB
DEFAULT_MAX_JSONL_ROWS = 500_000
DEFAULT_MAX_DIR_ENTRIES = 100_000
DEFAULT_MAX_SQLITE_BYTES = 512 << 20  # 512 MiB
DEFAULT_MAX_SQLITE_RUNS = 4_096
DEFAULT_MAX_SQLITE_EVENTS = 500_000


def loads_strict_json(
    raw: str,
    *,
    object_pairs_hook: Callable[[list[tuple[str, Any]]], Any] | None = None,
) -> object:
    """Parse JSON strictly: refuse NaN/Infinity/overflow floats, duplicate keys, and deep nesting."""
    return io.loads_strict_json(raw, object_pairs_hook=object_pairs_hook)


def _check_non_negative_limit(limit: int, name: str) -> int:
    return require_int(limit, name=name, low=0)


def open_bounded_regular_stream(
    path: Path,
    *,
    max_bytes: int,
    refuse_ancestor_symlinks: bool = True,
) -> BinaryIO:
    """Open a regular file with ``O_NOFOLLOW | O_NONBLOCK`` and check ``fstat`` before ``fdopen``.

    Guarantees zero FD leaks on directories, FIFOs, symlinks, sockets, devices, or oversize files.
    When ``refuse_ancestor_symlinks`` is False, symlinked parent directories resolve cleanly while
    leaf symlinks and dangling symlinks are still refused via ``is_symlink()`` and ``O_NOFOLLOW``.
    """
    _check_non_negative_limit(max_bytes, "max_bytes")
    if "\x00" in str(path):
        raise ValueError("invalid file path")
    if refuse_ancestor_symlinks:
        path = _temp_path(path)
        refuse_symlinks_in_path(path)
    elif path.is_symlink():
        raise ValueError(f"refusing symlink path: {path.name}")
    fd = io.open_regular_file(
        path, walk_ancestors=refuse_ancestor_symlinks, resolve_tmp_prefix=False, allow_parent=True
    )
    return io.fdopen_regular_fd(fd, max_bytes=max_bytes, max_bytes_ceiling=None)


def read_bounded_bytes(
    path: Path,
    *,
    max_bytes: int,
    refuse_ancestor_symlinks: bool = True,
) -> bytes:
    """Read a bounded regular file without following leaf symlinks or leaking FDs."""
    if refuse_ancestor_symlinks:
        path = _temp_path(path)
        refuse_symlinks_in_path(path)
    elif path.is_symlink():
        raise ValueError(f"refusing symlink path: {path.name}")
    return io.read_regular_bytes(
        path,
        max_bytes=max_bytes,
        max_bytes_ceiling=None,
        walk_ancestors=refuse_ancestor_symlinks,
        resolve_tmp_prefix=False,
        allow_parent=True,
    )


def iter_bounded_jsonl_lines(
    path: Path,
    *,
    max_file_bytes: int,
    max_line_bytes: int,
    max_lines: int,
    refuse_ancestor_symlinks: bool = True,
) -> Iterator[tuple[int, bytes]]:
    """Open ``path`` safely and stream bounded physical JSONL lines without loading the whole file."""
    with open_bounded_regular_stream(
        path,
        max_bytes=max_file_bytes,
        refuse_ancestor_symlinks=refuse_ancestor_symlinks,
    ) as stream:
        yield from iter_bounded_stream_lines(
            stream,
            name=path.name,
            max_file_bytes=max_file_bytes,
            max_line_bytes=max_line_bytes,
            max_lines=max_lines,
        )


def scandir_bounded_names(
    folder: int,
    *,
    max_entries: int = DEFAULT_MAX_DIR_ENTRIES,
) -> list[str]:
    """Stream directory entries from an open dir_fd with an explicit entry cap."""
    _check_non_negative_limit(max_entries, "max_entries")
    return [
        entry.name for entry in io.scan_dir_fd(folder, max_entries=max_entries, sorted_names=True)
    ]


def scandir_bounded_paths(
    directory: Path,
    *,
    max_entries: int = DEFAULT_MAX_DIR_ENTRIES,
    suffix: str | None = None,
    refuse_dir_symlinks: bool = True,
    refuse_entry_symlinks: bool = True,
) -> list[Path]:
    """Stream directory entries via ``os.scandir`` with an explicit entry cap and symlink checks.

    Counts every directory entry against ``max_entries`` so non-matching floods cannot bypass caps.
    """
    _check_non_negative_limit(max_entries, "max_entries")
    if "\x00" in str(directory):
        raise ValueError("invalid directory path")
    if refuse_dir_symlinks:
        directory = _temp_path(directory, directory=True)
        refuse_symlinks_in_path(directory)
    elif directory.is_symlink():
        raise ValueError(f"refusing symlink directory: {directory.name}")

    with io.open_directory_nofollow(directory, readable=True) as fd:
        entries = io.scan_dir_fd(
            fd,
            max_entries=max_entries,
            sorted_names=True,
            suffix=suffix,
            refuse_entry_symlinks=refuse_entry_symlinks,
        )
        return [directory / entry.name for entry in entries]


def fsync_dir_nofollow(directory: Path) -> None:
    """Fsync a directory opened with ``O_DIRECTORY | O_NOFOLLOW``."""
    io.sync_directory(directory)


def write_new_file_nofollow(
    directory: Path,
    name: str,
    data: bytes,
    *,
    mode: int = 0o644,
) -> None:
    """Create a new regular file in ``directory`` with ``O_NOFOLLOW``, explicit mode, and fsync."""
    if not name or name in (".", "..") or "/" in name or "\x00" in name:
        raise ValueError("invalid output filename")
    with io.open_directory_nofollow(directory, readable=False, symlink_error="os_error") as fd:
        io.write_new_at_fd(fd, name, data, mode=mode, durable=True)


def write_file_atomic(
    target: Path,
    data: bytes,
    *,
    mode: int = 0o644,
    exact_mode: bool = False,
    refuse_ancestor_symlinks: bool = True,
) -> str:
    """Atomically write ``target`` with ``O_NOFOLLOW``, explicit permissions, fsync, and cleanup.

    Mode is a creation ceiling unless exact_mode requests fixed publication permissions.
    On failure prior to ``os.replace``, only the temporary file is unlinked; any previously
    committed file at ``target`` is never deleted or modified.
    """
    if "\x00" in str(target) or not target.name or target.name in (".", ".."):
        raise ValueError("invalid output path")
    if refuse_ancestor_symlinks:
        target = _temp_path(target)
        refuse_symlinks_in_path(target)
    elif target.is_symlink():
        raise ValueError(f"refusing symlink output path: {target.name}")
    if target.exists() and target.is_dir():
        raise ValueError(f"output path is a directory: {target}")

    return io.atomic_write_bytes(
        target,
        data,
        mode=mode,
        mode_policy="force" if exact_mode else "preserve",
        durable=True,
        create_parents=True,
        resolve_tmp_prefix=False,
        allow_parent=True,
        walk_ancestors=refuse_ancestor_symlinks,
    )
