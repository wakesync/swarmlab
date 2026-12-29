"""Reusable per-repetition temp isolation and sidecar-preserving artifact staging.

Provides two sandbox hygiene primitives shared across benchmark and verification packs:

1. :func:`isolated_rep_env`: creates a clean per-repetition workspace under a base
   directory, binds ``TMPDIR``, ``TEMP``, ``TMP``, ``XDG_CACHE_HOME``,
   ``XDG_CONFIG_HOME``, and ``XDG_STATE_HOME`` to isolated subdirectories, verifies
   workspace identity and no leaked files across repetitions, and removes the
   workspace fail-closed via an iterative ``dir_fd`` walk with ``O_NOFOLLOW``.
2. :func:`stage_mutated_artifact`: writes mutated candidate content into a scratch
   directory while preserving the original filename and suffix (for example ``.thin``)
   and copying matching sibling sidecars (for example ``.seal``, ``.thin.late``)
   using pinned ``dir_fd`` descriptors and ``O_NOFOLLOW`` checks.

Symlink policy across both primitives:
- Caller-supplied anchor directories (``base_dir``, ``scratch_dir``, ``source_root``,
  and ``target_path.parent`` when ``source_root`` is omitted) refuse ``..`` traversal
  and reject symlink final components via ``O_DIRECTORY | O_NOFOLLOW``, pinning an
  open directory file descriptor for all subsequent operations. Pre-existing OS
  ancestors above a caller-supplied anchor (for example ``/tmp`` on platforms where
  it is a symlink) are resolved with ``Path.resolve()``.
- Every managed subtree traversed below an anchor (missing suffix created for
  ``base_dir``, the ``rep.root`` tree during setup and cleanup, and every path
  component from ``source_root`` down to ``target_path``) strictly refuses symlink
  components at every step via ``dir_fd`` and ``O_NOFOLLOW``.
"""

from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat
import tempfile
import threading
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import IO, Final, cast

__all__ = [
    "DEFAULT_MAX_SIDECAR_BYTES",
    "ISOLATED_ENV_KEYS",
    "IsolatedRepEnv",
    "RepIsolationError",
    "StagedArtifact",
    "isolated_rep_env",
    "stage_mutated_artifact",
]

ISOLATED_ENV_KEYS: Final[tuple[str, ...]] = (
    "TMPDIR",
    "TEMP",
    "TMP",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
)
DEFAULT_MAX_SIDECAR_BYTES: Final[int] = 64 * 1024 * 1024
MAX_CLEANUP_ENTRIES = 1000000
MAX_CLEANUP_DEPTH = 4096
MAX_SIDECAR_ENTRIES = 256
MAX_SIDECAR_BYTES = 256 << 20
_MAX_CLEANUP_OPEN_FDS: Final[int] = 64
_PROCESS_ENV_LOCK: Final[threading.Lock] = threading.Lock()
_DIR_OPEN_FLAGS: Final[int] = (
    os.O_RDONLY
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_DIR_PATH_FLAGS: Final[int] = (
    getattr(os, "O_PATH", 0)
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_FILE_READ_FLAGS: Final[int] = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_FILE_CREATE_FLAGS: Final[int] = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)


class RepIsolationError(ValueError):
    """Raised fail-closed on isolation violation, confinement escape, or cleanup failure."""


@dataclass(frozen=True)
class IsolatedRepEnv:
    """Isolated per-repetition directory layout and environment mapping.

    ``env`` is excluded from ``repr()`` so inherited secrets and API keys are never
    leaked into logs or tracebacks.
    """

    root: Path
    tmp_dir: Path
    xdg_cache_home: Path
    xdg_config_home: Path
    xdg_state_home: Path
    env_overrides: Mapping[str, str]
    env: Mapping[str, str] = field(repr=False)

    def build_env(self, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
        """Return a fresh environment dict combining ``base_env`` with the isolated paths."""
        merged = dict(os.environ if base_env is None else base_env)
        merged.update(self.env_overrides)
        return merged


@dataclass(frozen=True)
class StagedArtifact:
    """Result of staging a mutated artifact and its sibling sidecars in a scratch directory."""

    path: Path
    sidecars: tuple[Path, ...]
    source_path: Path

    def __fspath__(self) -> str:
        return os.fspath(self.path)


def _empty_str_list() -> list[str]:
    return []


@dataclass
class _CleanupFrame:
    name: str
    dev_ino: tuple[int, int]
    fd: int | None
    scanned: bool = False
    pending_subdirs: list[str] = field(default_factory=_empty_str_list)


def _validate_path_input(path: Path | str, label: str) -> Path:
    """Validate a caller-supplied path against NUL bytes and lone surrogates."""
    try:
        raw_obj = cast(object, os.fspath(path))
    except TypeError as exc:
        raise RepIsolationError(f"invalid {label}: {exc}") from exc
    if not isinstance(raw_obj, str):
        raise RepIsolationError(f"{label} must be a str or Path")
    raw_str = raw_obj
    if "\0" in raw_str:
        raise RepIsolationError(f"{label} contains a NUL byte")
    try:
        raw_str.encode("utf-8")
        os.fsencode(raw_str)
    except (ValueError, UnicodeEncodeError) as exc:
        raise RepIsolationError(
            f"{label} contains invalid encoding or lone surrogate: {exc}"
        ) from exc
    return Path(raw_str)


def _open_real_dir_fd(path: Path, label: str) -> tuple[Path, int]:
    """Open an existing anchor directory with ``O_DIRECTORY | O_NOFOLLOW``.

    Rejects ``..`` segments and symlink final components while allowing pre-existing
    OS ancestors above the anchor to resolve via ``Path.resolve()``.
    """
    path = _validate_path_input(path, label)
    if ".." in path.parts:
        raise RepIsolationError(f"refusing parent traversal in {label}: {path}")
    if path.is_symlink():
        raise RepIsolationError(f"refusing symlink {label}: {path}")
    try:
        fd = os.open(path, _DIR_OPEN_FLAGS)
    except (OSError, ValueError, UnicodeEncodeError) as exc:
        if isinstance(exc, OSError) and (
            exc.errno == errno.ELOOP or (exc.errno == errno.ENOTDIR and path.is_symlink())
        ):
            raise RepIsolationError(f"refusing symlink {label}: {path}") from exc
        raise RepIsolationError(f"{label} is not an accessible directory: {path} ({exc})") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise RepIsolationError(f"{label} is not a directory: {path}")
        resolved = path.resolve()
    except BaseException:
        os.close(fd)
        raise
    return resolved, fd


def _is_symlink_entry(name: str, *, dir_fd: int) -> bool:
    try:
        return stat.S_ISLNK(os.lstat(name, dir_fd=dir_fd).st_mode)
    except OSError:
        return False


def _open_child_dir_fd(parent_fd: int, name: str, label: str) -> int:
    try:
        fd = os.open(name, _DIR_OPEN_FLAGS, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP or (
            exc.errno == errno.ENOTDIR and _is_symlink_entry(name, dir_fd=parent_fd)
        ):
            raise RepIsolationError(f"refusing symlink {label}") from exc
        raise RepIsolationError(f"{label} is not an accessible directory ({exc})") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise RepIsolationError(f"{label} is not a directory")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _ensure_base_dir(base_dir: Path | str) -> tuple[Path, int]:
    """Open or create ``base_dir`` without following symlinks on the target or created suffix."""
    raw = _validate_path_input(base_dir, "base_dir")
    if ".." in raw.parts:
        raise RepIsolationError(f"refusing parent traversal in base_dir: {raw}")
    if raw.is_symlink():
        raise RepIsolationError(f"refusing symlink base_dir: {raw}")
    if raw.exists():
        return _open_real_dir_fd(raw, "base_dir")

    missing_parts: list[str] = []
    cursor = raw
    while not cursor.exists():
        if cursor.is_symlink():
            raise RepIsolationError(f"refusing broken symlink in base_dir: {cursor}")
        parent = cursor.parent
        if parent == cursor:
            raise RepIsolationError(f"base_dir ancestor does not exist: {raw}")
        missing_parts.append(cursor.name)
        cursor = parent
    if cursor.is_symlink():
        raise RepIsolationError(f"refusing symlink parent for base_dir: {cursor}")

    cur_path, cur_fd = _open_real_dir_fd(cursor, "base_dir parent")
    try:
        for part in reversed(missing_parts):
            next_path = cur_path / part
            try:
                os.mkdir(part, 0o700, dir_fd=cur_fd)
            except FileExistsError:
                pass
            except OSError as exc:
                raise RepIsolationError(f"unable to create base_dir {next_path}: {exc}") from exc
            try:
                next_fd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP or (
                    exc.errno == errno.ENOTDIR and _is_symlink_entry(part, dir_fd=cur_fd)
                ):
                    raise RepIsolationError(
                        f"refusing symlink while creating base_dir: {next_path}"
                    ) from exc
                raise RepIsolationError(
                    f"non-directory appeared while creating base_dir: {next_path} ({exc})"
                ) from exc
            try:
                st = os.fstat(next_fd)
                if not stat.S_ISDIR(st.st_mode):
                    raise RepIsolationError(
                        f"non-directory appeared while creating base_dir: {next_path}"
                    )
            except BaseException:
                os.close(next_fd)
                raise
            os.close(cur_fd)
            cur_fd = next_fd
            cur_path = next_path
        return cur_path, cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _validate_prefix(prefix: str) -> str:
    if (
        type(prefix) is not str
        or not prefix
        or "/" in prefix
        or "\\" in prefix
        or ".." in prefix
        or not prefix.isprintable()
    ):
        raise RepIsolationError(f"invalid rep workspace prefix: {prefix!r}")
    return prefix


def _list_entries_fd(dir_fd: int, display: Path) -> list[str]:
    try:
        names: list[str] = []
        with os.scandir(dir_fd) as scan:
            for entry in scan:
                if len(names) >= MAX_CLEANUP_ENTRIES:
                    raise RepIsolationError("directory entry limit exceeded")
                names.append(entry.name)
        return sorted(names)
    except OSError as exc:
        raise RepIsolationError(f"unable to inspect directory {display}: {exc}") from exc


def _open_dir_for_cleanup(
    parent_fd: int,
    name: str,
    *,
    root: Path,
    expected_dev_ino: tuple[int, int] | None = None,
    is_root: bool = False,
) -> tuple[int, os.stat_result]:
    """Open a directory for cleanup without following symlinks, restoring owner rwx if needed.

    When owner read or exec bits were cleared (for example modes ``0000``, ``0100``, or ``0300``),
    ``O_RDONLY`` fails with ``EACCES``. On Linux, opens via ``O_PATH | O_DIRECTORY | O_NOFOLLOW``,
    verifies directory type and identity, restores owner ``0o700`` through
    ``/proc/self/fd/<path_fd>``, reopens with ``O_RDONLY | O_DIRECTORY | O_NOFOLLOW``, and
    verifies the reopened descriptor matches ``path_fd``'s ``(st_dev, st_ino)``.
    """

    def _open_error(exc: OSError) -> RepIsolationError:
        if is_root:
            if isinstance(exc, FileNotFoundError):
                return RepIsolationError(f"rep workspace missing or moved before cleanup: {root}")
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                return RepIsolationError(
                    f"rep workspace replaced with symlink or non-directory before cleanup: {root}"
                )
            return RepIsolationError(f"unable to open rep workspace for cleanup: {root} ({exc})")
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            return RepIsolationError(
                f"unexpected symlink or non-directory during cleanup: {name!r}"
            )
        return RepIsolationError(f"cleanup open failed for {name!r} inside {root}: {exc}")

    try:
        fd = os.open(name, _DIR_OPEN_FLAGS, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno != errno.EACCES or getattr(os, "O_PATH", 0) == 0:
            raise _open_error(exc) from exc

        try:
            path_fd = os.open(name, _DIR_PATH_FLAGS, dir_fd=parent_fd)
        except OSError as path_exc:
            raise _open_error(path_exc) from path_exc

        try:
            try:
                path_st = os.fstat(path_fd)
            except OSError as stat_exc:
                raise RepIsolationError(
                    f"cleanup fstat failed for {name!r} inside {root}: {stat_exc}"
                ) from stat_exc
            if not stat.S_ISDIR(path_st.st_mode):
                if is_root:
                    raise RepIsolationError(
                        f"rep workspace is not a directory before cleanup: {root}"
                    )
                raise RepIsolationError(f"expected directory during cleanup: {name!r}")
            path_dev_ino = (path_st.st_dev, path_st.st_ino)
            if expected_dev_ino is not None and path_dev_ino != expected_dev_ino:
                if is_root:
                    raise RepIsolationError(
                        f"rep workspace identity changed (moved or replaced) before cleanup: {root}"
                    )
                raise RepIsolationError(f"directory identity changed during cleanup: {name!r}")
            try:
                os.chmod(f"/proc/self/fd/{path_fd}", (path_st.st_mode & 0o7777) | 0o700)
            except OSError as chmod_exc:
                raise RepIsolationError(
                    f"cleanup chmod failed for {name!r} inside {root}: {chmod_exc}"
                ) from chmod_exc
            try:
                fd = os.open(name, _DIR_OPEN_FLAGS, dir_fd=parent_fd)
            except OSError as reopen_exc:
                raise _open_error(reopen_exc) from reopen_exc
            try:
                reopen_st = os.fstat(fd)
                if not stat.S_ISDIR(reopen_st.st_mode):
                    raise RepIsolationError(f"expected directory during cleanup: {name!r}")
                if (reopen_st.st_dev, reopen_st.st_ino) != path_dev_ino:
                    if is_root:
                        raise RepIsolationError(
                            f"rep workspace identity changed (moved or replaced) before cleanup: "
                            f"{root}"
                        )
                    raise RepIsolationError(f"directory identity changed during cleanup: {name!r}")
                if (reopen_st.st_mode & 0o700) != 0o700:
                    os.fchmod(fd, (reopen_st.st_mode & 0o7777) | 0o700)
            except OSError as stat_exc:
                os.close(fd)
                raise RepIsolationError(
                    f"cleanup fstat/fchmod failed for {name!r} inside {root}: {stat_exc}"
                ) from stat_exc
            except BaseException:
                os.close(fd)
                raise
            return fd, reopen_st
        finally:
            os.close(path_fd)

    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            if is_root:
                raise RepIsolationError(f"rep workspace is not a directory before cleanup: {root}")
            raise RepIsolationError(f"expected directory during cleanup: {name!r}")
        if expected_dev_ino is not None and (st.st_dev, st.st_ino) != expected_dev_ino:
            if is_root:
                raise RepIsolationError(
                    f"rep workspace identity changed (moved or replaced) before cleanup: {root}"
                )
            raise RepIsolationError(f"directory identity changed during cleanup: {name!r}")
        if (st.st_mode & 0o700) != 0o700:
            os.fchmod(fd, (st.st_mode & 0o7777) | 0o700)
    except OSError as exc:
        os.close(fd)
        if is_root:
            raise RepIsolationError(
                f"unable to prepare rep workspace for cleanup: {root} ({exc})"
            ) from exc
        raise RepIsolationError(f"cleanup fchmod failed for {name!r} inside {root}: {exc}") from exc
    except BaseException:
        os.close(fd)
        raise
    return fd, st


def _remove_tree_nofollow(
    root: Path,
    *,
    parent_fd: int,
    root_name: str,
    expected_dev_ino: tuple[int, int],
    pinned_root_fd: int | None = None,
) -> None:
    """Iteratively remove ``root`` via pinned ``dir_fd`` without following symlinks.

    Verifies that ``pinned_root_fd`` (when provided) still has ``st_nlink > 0`` and that
    ``root_name`` inside ``parent_fd`` matches the exact ``(st_dev, st_ino)`` recorded at
    creation before removing any entries. Keeps open directory file descriptors bounded
    to ``_MAX_CLEANUP_OPEN_FDS`` so arbitrarily deep trees never hit ``RecursionError``
    or ``EMFILE``.
    """
    if (
        not root_name
        or root_name in (".", "..")
        or "/" in root_name
        or "\\" in root_name
        or "\0" in root_name
    ):
        raise RepIsolationError(f"unsafe rep workspace name during cleanup: {root_name!r}")

    pinned_dev_ino = expected_dev_ino
    if pinned_root_fd is not None:
        try:
            pinned_st = os.fstat(pinned_root_fd)
        except OSError as exc:
            raise RepIsolationError(
                f"unable to stat pinned rep workspace descriptor for {root}: {exc}"
            ) from exc
        if not stat.S_ISDIR(pinned_st.st_mode):
            raise RepIsolationError(f"rep workspace is not a directory before cleanup: {root}")
        pinned_dev_ino = (pinned_st.st_dev, pinned_st.st_ino)
        if pinned_dev_ino != expected_dev_ino:
            raise RepIsolationError(
                f"rep workspace identity changed (moved or replaced) before cleanup: {root}"
            )
        if pinned_st.st_nlink == 0:
            raise RepIsolationError(
                f"rep workspace was deleted before cleanup (identity invalidated): {root}"
            )

    root_fd, root_st = _open_dir_for_cleanup(
        parent_fd,
        root_name,
        root=root,
        expected_dev_ino=pinned_dev_ino,
        is_root=True,
    )
    if (root_st.st_dev, root_st.st_ino) != pinned_dev_ino:
        os.close(root_fd)
        raise RepIsolationError(
            f"rep workspace identity changed (moved or replaced) before cleanup: {root}"
        )

    stack: list[_CleanupFrame] = [_CleanupFrame(name=root_name, dev_ino=pinned_dev_ino, fd=root_fd)]

    def _open_indices() -> list[int]:
        return [i for i, item in enumerate(stack) if item.fd is not None]

    def _evict_one_fd(protected: set[int]) -> None:
        indices = _open_indices()
        if len(indices) < _MAX_CLEANUP_OPEN_FDS:
            return
        candidates = [pos for pos in range(1, len(indices) - 1) if indices[pos] not in protected]
        if not candidates:
            candidates = [pos for pos in range(len(indices)) if indices[pos] not in protected]
        if not candidates:
            return
        victim_pos = min(
            candidates,
            key=lambda pos: (
                indices[pos + 1] - indices[pos - 1] if 0 < pos < len(indices) - 1 else 0
            ),
        )
        victim_frame = stack[indices[victim_pos]]
        if victim_frame.fd is not None:
            os.close(victim_frame.fd)
            victim_frame.fd = None

    def _ensure_frame_fd(target_idx: int) -> int:
        existing = stack[target_idx].fd
        if existing is not None:
            return existing
        anchor_idx = target_idx - 1
        while anchor_idx >= 0 and stack[anchor_idx].fd is None:
            anchor_idx -= 1
        if anchor_idx < 0 or stack[anchor_idx].fd is None:
            raise RepIsolationError(f"internal cleanup state lost root fd for {root}")

        for step_idx in range(anchor_idx + 1, target_idx + 1):
            _evict_one_fd(protected={0, step_idx - 1})
            step_parent_fd = stack[step_idx - 1].fd
            if step_parent_fd is None:
                raise RepIsolationError(f"internal cleanup state missing parent fd for {root}")
            step_frame = stack[step_idx]
            reopened, _step_st = _open_dir_for_cleanup(
                step_parent_fd,
                step_frame.name,
                root=root,
                expected_dev_ino=step_frame.dev_ino,
            )
            step_frame.fd = reopened

        reopened_target = stack[target_idx].fd
        assert reopened_target is not None
        return reopened_target

    try:
        remaining = MAX_CLEANUP_ENTRIES
        while stack:
            if len(stack) > MAX_CLEANUP_DEPTH:
                raise RepIsolationError("cleanup depth exceeded")
            idx = len(stack) - 1
            frame = stack[idx]
            cur_fd = _ensure_frame_fd(idx)

            if not frame.scanned:
                try:
                    st = os.fstat(cur_fd)
                    if (st.st_mode & 0o700) != 0o700:
                        os.fchmod(cur_fd, (st.st_mode & 0o7777) | 0o700)
                    with os.scandir(cur_fd) as it:
                        entries: list[os.DirEntry[str]] = []
                        for item in it:
                            remaining -= 1
                            if remaining < 0:
                                raise RepIsolationError("cleanup entry limit exceeded")
                            entries.append(item)
                except OSError as exc:
                    raise RepIsolationError(f"cleanup scan failed inside {root}: {exc}") from exc

                subdirs: list[str] = []
                for entry in entries:
                    try:
                        is_dir = entry.is_dir(follow_symlinks=False)
                    except OSError as exc:
                        raise RepIsolationError(
                            f"cleanup stat failed for {entry.name!r} inside {root}: {exc}"
                        ) from exc
                    if is_dir:
                        subdirs.append(entry.name)
                    else:
                        try:
                            os.unlink(entry.name, dir_fd=cur_fd)
                        except OSError as exc:
                            raise RepIsolationError(
                                f"cleanup unlink failed for {entry.name!r} inside {root}: {exc}"
                            ) from exc
                frame.pending_subdirs = subdirs
                frame.scanned = True

            if frame.pending_subdirs:
                child_name = frame.pending_subdirs.pop()
                _evict_one_fd(protected={0, idx})
                child_fd, child_st = _open_dir_for_cleanup(
                    cur_fd,
                    child_name,
                    root=root,
                )
                stack.append(
                    _CleanupFrame(
                        name=child_name,
                        dev_ino=(child_st.st_dev, child_st.st_ino),
                        fd=child_fd,
                    )
                )
                continue

            finished = stack.pop()
            if finished.fd is not None:
                os.close(finished.fd)
                finished.fd = None
            if stack:
                parent_idx = len(stack) - 1
                step_parent_fd = _ensure_frame_fd(parent_idx)
                try:
                    os.rmdir(finished.name, dir_fd=step_parent_fd)
                except OSError as exc:
                    raise RepIsolationError(
                        f"cleanup rmdir failed for {finished.name!r} inside {root}: {exc}"
                    ) from exc
            else:
                if pinned_root_fd is not None:
                    try:
                        final_pinned_st = os.fstat(pinned_root_fd)
                    except OSError as exc:
                        raise RepIsolationError(
                            f"unable to stat pinned rep workspace before final rmdir: {root} ({exc})"
                        ) from exc
                    if (
                        final_pinned_st.st_nlink == 0
                        or (final_pinned_st.st_dev, final_pinned_st.st_ino) != pinned_dev_ino
                    ):
                        raise RepIsolationError(
                            f"rep workspace identity changed before final rmdir: {root}"
                        )
                try:
                    lstat_root = os.lstat(root_name, dir_fd=parent_fd)
                except OSError as exc:
                    raise RepIsolationError(
                        f"rep workspace disappeared before final rmdir: {root} ({exc})"
                    ) from exc
                if (
                    not stat.S_ISDIR(lstat_root.st_mode)
                    or (lstat_root.st_dev, lstat_root.st_ino) != pinned_dev_ino
                ):
                    raise RepIsolationError(
                        f"rep workspace identity changed before final rmdir: {root}"
                    )
                try:
                    os.rmdir(root_name, dir_fd=parent_fd)
                except OSError as exc:
                    raise RepIsolationError(f"cleanup rmdir failed for {root}: {exc}") from exc
    finally:
        for frame in stack:
            if frame.fd is not None:
                with contextlib.suppress(OSError):
                    os.close(frame.fd)
                frame.fd = None

    try:
        os.lstat(root_name, dir_fd=parent_fd)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise RepIsolationError(
            f"unable to verify rep workspace removal for {root}: {exc}"
        ) from exc
    raise RepIsolationError(f"cleanup left rep workspace behind: {root}")


@contextlib.contextmanager
def isolated_rep_env(
    base_dir: Path | str,
    *,
    base_env: Mapping[str, str] | None = None,
    prefix: str = "rep-",
    require_clean_base: bool = True,
    apply_to_process_env: bool = False,
) -> Generator[IsolatedRepEnv]:
    """Create a clean per-repetition temp/XDG workspace and remove it fail-closed on exit.

    When ``require_clean_base`` is True (default), refuses to start if ``base_dir``
    contains stale files from an earlier repetition and verifies on exit that the
    repetition did not leave leaked files behind in ``base_dir``.

    ``apply_to_process_env=True`` mutates process-global ``os.environ`` and
    ``tempfile.tempdir`` and is therefore strictly single-threaded and non-overlapping.
    Overlapping or interleaved ``apply_to_process_env=True`` contexts fail closed with
    :class:`RepIsolationError`. Prefer leaving ``apply_to_process_env=False`` and
    passing ``rep.env`` or ``rep.build_env()`` explicitly to child subprocesses.
    """
    validated_prefix = _validate_prefix(prefix)
    lock_acquired = False
    if apply_to_process_env:
        if not _PROCESS_ENV_LOCK.acquire(blocking=False):
            raise RepIsolationError(
                "overlapping apply_to_process_env=True contexts are not allowed; "
                "use single-threaded non-overlapping contexts or pass rep.env / rep.build_env() "
                "explicitly to subprocesses"
            )
        lock_acquired = True

    try:
        base_resolved, parent_fd = _ensure_base_dir(base_dir)
        try:
            if require_clean_base:
                stale = _list_entries_fd(parent_fd, base_resolved)
                if stale:
                    raise RepIsolationError(
                        f"stale entries found in rep base_dir {base_resolved}: {', '.join(stale)}"
                    )

            subdir_names = ("tmp", "xdg-cache", "xdg-config", "xdg-state")
            root_name: str | None = None
            root: Path | None = None
            pinned_root_fd: int | None = None
            expected_dev_ino: tuple[int, int] | None = None

            saved_env: dict[str, str | None] = {}
            saved_tempdir: str | None = tempfile.tempdir
            env_restore_armed = False
            body_exc: BaseException | None = None

            try:
                try:
                    for _ in range(128):
                        candidate = f"{validated_prefix}{secrets.token_hex(8)}"
                        try:
                            os.mkdir(candidate, 0o700, dir_fd=parent_fd)
                        except FileExistsError:
                            continue
                        except OSError as exc:
                            raise RepIsolationError(
                                f"unable to create isolated rep workspace under {base_resolved}: "
                                f"{exc}"
                            ) from exc
                        root_name = candidate
                        break
                    else:
                        raise RepIsolationError(
                            f"unable to allocate unique rep workspace name under {base_resolved}"
                        )

                    root = base_resolved / root_name
                    pinned_root_fd = _open_child_dir_fd(parent_fd, root_name, f"rep root {root}")
                    try:
                        root_st = os.fstat(pinned_root_fd)
                    except OSError as exc:
                        raise RepIsolationError(f"unable to stat rep root {root}: {exc}") from exc
                    expected_dev_ino = (root_st.st_dev, root_st.st_ino)

                    tmp_dir = root / "tmp"
                    xdg_cache_home = root / "xdg-cache"
                    xdg_config_home = root / "xdg-config"
                    xdg_state_home = root / "xdg-state"

                    for sub_name in subdir_names:
                        subdir = root / sub_name
                        try:
                            os.mkdir(sub_name, 0o700, dir_fd=pinned_root_fd)
                        except OSError as exc:
                            raise RepIsolationError(
                                f"unable to create isolated subdir {subdir}: {exc}"
                            ) from exc
                        sub_fd = _open_child_dir_fd(
                            pinned_root_fd, sub_name, f"isolated subdir {subdir}"
                        )
                        try:
                            if _list_entries_fd(sub_fd, subdir):
                                raise RepIsolationError(
                                    f"isolated subdir is not empty on creation: {subdir}"
                                )
                        finally:
                            os.close(sub_fd)

                    overrides_dict: dict[str, str] = {
                        "TMPDIR": str(tmp_dir),
                        "TEMP": str(tmp_dir),
                        "TMP": str(tmp_dir),
                        "XDG_CACHE_HOME": str(xdg_cache_home),
                        "XDG_CONFIG_HOME": str(xdg_config_home),
                        "XDG_STATE_HOME": str(xdg_state_home),
                    }
                    full_env = dict(os.environ if base_env is None else base_env)
                    full_env.update(overrides_dict)

                    rep_env = IsolatedRepEnv(
                        root=root,
                        tmp_dir=tmp_dir,
                        xdg_cache_home=xdg_cache_home,
                        xdg_config_home=xdg_config_home,
                        xdg_state_home=xdg_state_home,
                        env_overrides=MappingProxyType(overrides_dict),
                        env=MappingProxyType(full_env),
                    )

                    if apply_to_process_env:
                        for key in ISOLATED_ENV_KEYS:
                            saved_env[key] = os.environ.get(key)
                        saved_tempdir = tempfile.tempdir
                        # Arm restoration immediately after snapshotting, before the first write.
                        env_restore_armed = True
                        for key, value in overrides_dict.items():
                            os.environ[key] = value
                        tempfile.tempdir = str(tmp_dir)

                    yield rep_env
                except BaseException as exc:
                    body_exc = exc
                    raise
                finally:
                    if env_restore_armed:
                        restore_err: BaseException | None = None
                        for key in ISOLATED_ENV_KEYS:
                            try:
                                previous = saved_env.get(key)
                                if previous is None:
                                    os.environ.pop(key, None)
                                else:
                                    os.environ[key] = previous
                            except BaseException as exc:
                                if restore_err is None:
                                    restore_err = exc
                        try:
                            tempfile.tempdir = saved_tempdir
                        except BaseException as exc:
                            if restore_err is None:
                                restore_err = exc
                        if restore_err is not None:
                            if body_exc is not None:
                                raise restore_err from body_exc
                            raise restore_err
            finally:
                # Independent finally: workspace cleanup always runs even if setup or env restore raised.
                cleanup_error: RepIsolationError | None = None
                try:
                    if root_name is not None:
                        cleanup_root = root if root is not None else base_resolved / root_name
                        if expected_dev_ino is not None and pinned_root_fd is not None:
                            _remove_tree_nofollow(
                                cleanup_root,
                                parent_fd=parent_fd,
                                root_name=root_name,
                                expected_dev_ino=expected_dev_ino,
                                pinned_root_fd=pinned_root_fd,
                            )
                            if require_clean_base:
                                leaked = _list_entries_fd(parent_fd, base_resolved)
                                if leaked:
                                    raise RepIsolationError(
                                        f"files leaked into rep base_dir {base_resolved} after cleanup: "
                                        f"{', '.join(leaked)}"
                                    )
                        else:
                            # Setup failed before expected_dev_ino was captured; remove the empty
                            # rep-* directory created via parent_fd without following symlinks.
                            try:
                                os.rmdir(root_name, dir_fd=parent_fd)
                            except FileNotFoundError:
                                pass
                            except OSError as exc:
                                raise RepIsolationError(
                                    f"early setup cleanup rmdir failed for {cleanup_root}: {exc}"
                                ) from exc
                except RepIsolationError as exc:
                    cleanup_error = exc
                finally:
                    if pinned_root_fd is not None:
                        with contextlib.suppress(OSError):
                            os.close(pinned_root_fd)
                        pinned_root_fd = None
                if cleanup_error is not None:
                    if body_exc is not None:
                        raise cleanup_error from body_exc
                    raise cleanup_error
        finally:
            os.close(parent_fd)
    finally:
        if lock_acquired:
            _PROCESS_ENV_LOCK.release()


def _validate_sidecar_suffix(suffix: object, *, target_stem: str, target_name: str) -> str:
    if type(suffix) is not str:
        raise RepIsolationError("sidecar_suffixes entries must be strings")
    if (
        len(suffix) < 2
        or not suffix.startswith(".")
        or suffix in (".", "..")
        or "/" in suffix
        or "\\" in suffix
        or ".." in suffix
        or "\0" in suffix
        or not suffix.isprintable()
        or any(ch.isspace() for ch in suffix)
    ):
        raise RepIsolationError(f"invalid sidecar suffix: {suffix!r}")
    candidate_name = f"{target_stem}{suffix}"
    if candidate_name == target_name:
        raise RepIsolationError(
            f"sidecar suffix {suffix!r} collides with target artifact {target_name!r}"
        )
    return suffix


def _open_target_parent_within_source_root(
    source_root: Path,
    raw_target: Path,
) -> tuple[Path, Path, int, str]:
    """Walk from ``source_root`` to ``raw_target.parent`` via ``dir_fd`` with ``O_NOFOLLOW``.

    Returns ``(source_root_resolved, target_parent_resolved, target_parent_fd, target_name)``.
    Caller owns ``target_parent_fd``.
    """
    source_root_resolved, root_fd = _open_real_dir_fd(source_root, "source_root")
    try:
        if ".." in raw_target.parts:
            raise RepIsolationError(f"refusing parent traversal in target_path: {raw_target}")
        if raw_target.is_absolute():
            rel: Path | None = None
            for base_candidate in (source_root_resolved, source_root):
                try:
                    rel = raw_target.relative_to(base_candidate)
                    break
                except ValueError:
                    continue
            if rel is None:
                raise RepIsolationError(
                    f"target_path {raw_target} escapes source_root {source_root}"
                )
        else:
            rel = raw_target

        rel_parts = tuple(part for part in rel.parts if part not in ("", "."))
        if not rel_parts:
            raise RepIsolationError(f"invalid target_path inside source_root: {raw_target}")

        cur_fd = root_fd
        cur_path = source_root_resolved
        root_fd = -1
        try:
            for part in rel_parts[:-1]:
                next_path = cur_path / part
                try:
                    next_fd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
                except OSError as exc:
                    if exc.errno == errno.ELOOP or (
                        exc.errno == errno.ENOTDIR and _is_symlink_entry(part, dir_fd=cur_fd)
                    ):
                        raise RepIsolationError(
                            f"refusing symlink component inside source_root: {next_path}"
                        ) from exc
                    raise RepIsolationError(
                        f"target_path parent is not an accessible directory: {next_path} ({exc})"
                    ) from exc
                try:
                    st = os.fstat(next_fd)
                    if not stat.S_ISDIR(st.st_mode):
                        raise RepIsolationError(
                            f"target_path parent is not a directory: {next_path}"
                        )
                except BaseException:
                    os.close(next_fd)
                    raise
                os.close(cur_fd)
                cur_fd = next_fd
                cur_path = next_path
            return source_root_resolved, cur_path, cur_fd, rel_parts[-1]
        except BaseException:
            os.close(cur_fd)
            raise
    except BaseException:
        if root_fd >= 0:
            os.close(root_fd)
        raise


def _read_regular_bytes_fd(
    parent_fd: int,
    filename: str,
    *,
    max_bytes: int,
    label: str,
    display: Path,
) -> bytes:
    try:
        fd = os.open(filename, _FILE_READ_FLAGS, dir_fd=parent_fd)
    except FileNotFoundError:
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise RepIsolationError(f"refusing symlink {label}: {display}") from exc
        raise RepIsolationError(f"unable to open {label} {display}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RepIsolationError(f"{label} is not a regular file: {display}")
        if st.st_size > max_bytes:
            raise RepIsolationError(f"{label} exceeds {max_bytes} bytes: {display}")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(fd, 65_536):
            total += len(chunk)
            if total > max_bytes:
                raise RepIsolationError(f"{label} exceeds {max_bytes} bytes: {display}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _verify_regular_file_fd(
    parent_fd: int,
    filename: str,
    *,
    label: str,
    display: Path,
) -> None:
    try:
        fd = os.open(filename, _FILE_READ_FLAGS, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise RepIsolationError(f"refusing symlink {label}: {display}") from exc
        raise RepIsolationError(f"unable to open {label} {display}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RepIsolationError(f"{label} is not a regular file: {display}")
    finally:
        os.close(fd)


def _write_new_confined_file_fd(
    scratch_fd: int,
    scratch_resolved: Path,
    filename: str,
    data: bytes,
    *,
    created_names: list[str] | None = None,
) -> Path:
    if (
        not filename
        or filename in (".", "..")
        or "/" in filename
        or "\\" in filename
        or "\0" in filename
    ):
        raise RepIsolationError(f"unsafe staged filename: {filename!r}")
    dest = scratch_resolved / filename
    if dest.parent != scratch_resolved:
        raise RepIsolationError(f"staged file escapes scratch_dir: {dest}")

    fd: int | None = None
    handle: IO[bytes] | None = None
    handle_entered = False
    created = False
    try:
        try:
            fd = os.open(filename, _FILE_CREATE_FLAGS, 0o600, dir_fd=scratch_fd)
        except FileExistsError as exc:
            try:
                existing_st = os.lstat(filename, dir_fd=scratch_fd)
                if stat.S_ISLNK(existing_st.st_mode):
                    raise RepIsolationError(
                        f"refusing symlink destination in scratch_dir: {dest}"
                    ) from exc
            except RepIsolationError:
                raise
            except OSError:
                pass
            raise RepIsolationError(f"unable to create staged file {dest}: {exc}") from exc
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise RepIsolationError(
                    f"refusing symlink destination in scratch_dir: {dest}"
                ) from exc
            raise RepIsolationError(f"unable to create staged file {dest}: {exc}") from exc

        created = True
        if created_names is not None:
            created_names.append(filename)

        raw_fd = fd
        fd = None
        try:
            handle = os.fdopen(raw_fd, "wb")
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(raw_fd)
            raise

        with handle:
            handle_entered = True
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException as exc:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        if handle is not None and not handle_entered:
            with contextlib.suppress(OSError):
                handle.close()
        if (created or fd is not None) and (created_names is None or filename not in created_names):
            with contextlib.suppress(OSError):
                os.unlink(filename, dir_fd=scratch_fd)
        if isinstance(exc, OSError):
            raise RepIsolationError(f"failed writing staged file {dest}: {exc}") from exc
        raise

    return dest


def stage_mutated_artifact(
    scratch_dir: Path | str,
    target_path: Path | str,
    content: bytes | str,
    *,
    sidecar_suffixes: Sequence[str] = (),
    source_root: Path | str | None = None,
    require_sidecars: bool = False,
    max_sidecar_bytes: int = DEFAULT_MAX_SIDECAR_BYTES,
) -> StagedArtifact:
    """Stage mutated ``content`` into ``scratch_dir`` preserving suffix and sibling sidecars.

    Generalizes the FlashProve #332 mutation-staging invariant:
    - Preserves ``target_path.name`` (including its original suffix such as ``.thin``).
    - Copies matching sibling sidecars resolved as ``<target.stem><suffix>``
      (for example ``.seal`` and ``.thin.late``) from ``target_path.parent``.
    - Pins both ``scratch_dir`` and the source parent directory via ``O_DIRECTORY |
      O_NOFOLLOW`` descriptors and performs all opens, reads, writes, and rollback
      unlinks via ``dir_fd`` with ``O_NOFOLLOW``.
    - When ``source_root`` is supplied, walks every directory component from
      ``source_root`` to ``target_path`` with ``O_DIRECTORY | O_NOFOLLOW``; when
      omitted, checks ``target_path.parent`` as an anchor directory and ``target_path``
      with ``O_NOFOLLOW``.
    - Rolls back all partially staged files (best-effort across every created file)
      on any ``BaseException``, including ``KeyboardInterrupt``.
    """
    if isinstance(sidecar_suffixes, str | bytes):
        raise RepIsolationError("sidecar_suffixes must be a sequence of suffixes, not a string")
    if type(max_sidecar_bytes) is not int or not 1 <= max_sidecar_bytes <= MAX_SIDECAR_BYTES:
        raise RepIsolationError("max_sidecar_bytes must be a positive integer")
    content_obj = cast(object, content)
    if isinstance(content_obj, bytes):
        payload = content_obj
    elif isinstance(content_obj, str):
        try:
            payload = content_obj.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise RepIsolationError(f"content is not valid UTF-8: {exc}") from exc
    else:
        raise RepIsolationError("content must be bytes or str")

    if len(payload) > MAX_SIDECAR_BYTES or len(sidecar_suffixes) > MAX_SIDECAR_ENTRIES:
        raise RepIsolationError("staging budget exceeded")
    raw_scratch = _validate_path_input(scratch_dir, "scratch_dir")
    raw_target = _validate_path_input(target_path, "target_path")
    raw_source_root = (
        _validate_path_input(source_root, "source_root") if source_root is not None else None
    )
    if ".." in raw_target.parts:
        raise RepIsolationError(f"refusing parent traversal in target_path: {raw_target}")

    scratch_resolved, scratch_fd = _open_real_dir_fd(raw_scratch, "scratch_dir")
    try:
        if raw_source_root is not None:
            (
                _source_root_resolved,
                target_parent_resolved,
                target_parent_fd,
                target_name,
            ) = _open_target_parent_within_source_root(raw_source_root, raw_target)
        else:
            target_name = raw_target.name
            if not target_name or target_name in (".", ".."):
                raise RepIsolationError(f"invalid target artifact name: {target_name!r}")
            target_parent_resolved, target_parent_fd = _open_real_dir_fd(
                raw_target.parent, "target_path parent"
            )

        try:
            target_resolved = target_parent_resolved / target_name
            _verify_regular_file_fd(
                target_parent_fd,
                target_name,
                label="target_path",
                display=target_resolved,
            )

            scratch_st = os.fstat(scratch_fd)
            parent_st = os.fstat(target_parent_fd)
            if (scratch_st.st_dev, scratch_st.st_ino) == (parent_st.st_dev, parent_st.st_ino):
                raise RepIsolationError(
                    "scratch_dir must be distinct from target_path parent directory"
                )

            target_stem = Path(target_name).stem
            if not target_name or not target_stem:
                raise RepIsolationError(f"invalid target artifact name: {target_name!r}")

            validated_suffixes: list[str] = []
            seen_suffixes: set[str] = set()
            for suffix in sidecar_suffixes:
                checked = _validate_sidecar_suffix(
                    suffix, target_stem=target_stem, target_name=target_name
                )
                if checked in seen_suffixes:
                    raise RepIsolationError(f"duplicate sidecar suffix: {checked!r}")
                seen_suffixes.add(checked)
                validated_suffixes.append(checked)

            created_names: list[str] = []
            copied_sidecars: list[Path] = []
            try:
                staged_target = _write_new_confined_file_fd(
                    scratch_fd,
                    scratch_resolved,
                    target_name,
                    payload,
                    created_names=created_names,
                )

                for suffix in validated_suffixes:
                    sidecar_name = f"{target_stem}{suffix}"
                    src_sidecar = target_parent_resolved / sidecar_name
                    try:
                        sidecar_bytes = _read_regular_bytes_fd(
                            target_parent_fd,
                            sidecar_name,
                            max_bytes=max_sidecar_bytes,
                            label="sidecar",
                            display=src_sidecar,
                        )
                    except FileNotFoundError:
                        if require_sidecars:
                            raise RepIsolationError(
                                f"missing required sidecar: {src_sidecar}"
                            ) from None
                        continue
                    dst_sidecar = _write_new_confined_file_fd(
                        scratch_fd,
                        scratch_resolved,
                        sidecar_name,
                        sidecar_bytes,
                        created_names=created_names,
                    )
                    copied_sidecars.append(dst_sidecar)

                # Verify scratch_dir still resolves to the exact pinned directory inode before
                # returning pathnames under scratch_resolved.
                try:
                    post_scratch_st = os.fstat(scratch_fd)
                except OSError as exc:
                    raise RepIsolationError(
                        f"unable to verify scratch_dir after staging: {scratch_resolved} ({exc})"
                    ) from exc
                if not stat.S_ISDIR(post_scratch_st.st_mode) or post_scratch_st.st_nlink == 0:
                    raise RepIsolationError(
                        f"scratch_dir was deleted during staging: {scratch_resolved}"
                    )
                post_dev_ino = (post_scratch_st.st_dev, post_scratch_st.st_ino)
                if post_dev_ino != (scratch_st.st_dev, scratch_st.st_ino):
                    raise RepIsolationError(
                        f"scratch_dir identity changed during staging: {scratch_resolved}"
                    )
                _reopened_scratch, reopened_fd = _open_real_dir_fd(scratch_resolved, "scratch_dir")
                try:
                    reopened_st = os.fstat(reopened_fd)
                except OSError as exc:
                    raise RepIsolationError(
                        f"unable to stat reopened scratch_dir: {scratch_resolved} ({exc})"
                    ) from exc
                finally:
                    os.close(reopened_fd)
                if (reopened_st.st_dev, reopened_st.st_ino) != post_dev_ino:
                    raise RepIsolationError(
                        f"scratch_dir was swapped or replaced during staging: {scratch_resolved}"
                    )
            except BaseException:
                for created_name in reversed(created_names):
                    with contextlib.suppress(OSError):
                        os.unlink(created_name, dir_fd=scratch_fd)
                raise

            return StagedArtifact(
                path=staged_target,
                sidecars=tuple(copied_sidecars),
                source_path=target_resolved,
            )
        finally:
            os.close(target_parent_fd)
    finally:
        os.close(scratch_fd)
