"""Reusable per-repetition temp isolation and sidecar-preserving artifact staging.

Provides two sandbox hygiene primitives shared across benchmark and verification packs:

1. :func:`isolated_rep_env`: creates a clean per-repetition workspace under a base
   directory, binds ``TMPDIR``, ``TEMP``, ``TMP``, ``XDG_CACHE_HOME``,
   ``XDG_CONFIG_HOME``, and ``XDG_STATE_HOME`` to isolated subdirectories, verifies
   no stale files leak across repetitions, and removes the workspace fail-closed.
2. :func:`stage_mutated_artifact`: writes mutated candidate content into a scratch
   directory while preserving the original filename and suffix (for example ``.thin``)
   and copying matching sibling sidecars (for example ``.seal``, ``.thin.late``)
   under strict symlink and path-confinement checks.
"""

from __future__ import annotations

import contextlib
import errno
import os
import stat
import tempfile
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, cast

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
_DIR_OPEN_FLAGS: Final[int] = (
    os.O_RDONLY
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
    """Isolated per-repetition directory layout and environment mapping."""

    root: Path
    tmp_dir: Path
    xdg_cache_home: Path
    xdg_config_home: Path
    xdg_state_home: Path
    env_overrides: Mapping[str, str]
    env: Mapping[str, str]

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


def _open_real_dir(path: Path, label: str) -> Path:
    if path.is_symlink():
        raise RepIsolationError(f"refusing symlink {label}: {path}")
    try:
        fd = os.open(path, _DIR_OPEN_FLAGS)
    except OSError as exc:
        raise RepIsolationError(f"{label} is not an accessible directory: {path} ({exc})") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise RepIsolationError(f"{label} is not a directory: {path}")
    finally:
        os.close(fd)
    return path.resolve()


def _ensure_base_dir(base_dir: Path | str) -> Path:
    raw = Path(base_dir)
    if ".." in raw.parts:
        raise RepIsolationError(f"refusing parent traversal in base_dir: {raw}")
    if raw.is_symlink():
        raise RepIsolationError(f"refusing symlink base_dir: {raw}")
    if not raw.exists():
        missing_chain: list[Path] = []
        cursor = raw
        while not cursor.exists():
            if cursor.is_symlink():
                raise RepIsolationError(f"refusing broken symlink in base_dir: {cursor}")
            missing_chain.append(cursor)
            parent = cursor.parent
            if parent == cursor:
                break
            cursor = parent
        if cursor.is_symlink():
            raise RepIsolationError(f"refusing symlink parent for base_dir: {cursor}")
        for pending in reversed(missing_chain):
            try:
                pending.mkdir(mode=0o700, exist_ok=False)
            except FileExistsError:
                if pending.is_symlink() or not pending.is_dir():
                    raise RepIsolationError(
                        f"non-directory appeared while creating base_dir: {pending}"
                    ) from None
            except OSError as exc:
                raise RepIsolationError(f"unable to create base_dir {pending}: {exc}") from exc
    return _open_real_dir(raw, "base_dir")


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


def _list_entries(directory: Path) -> list[str]:
    try:
        return sorted(entry.name for entry in directory.iterdir())
    except OSError as exc:
        raise RepIsolationError(f"unable to inspect directory {directory}: {exc}") from exc


def _remove_tree_nofollow(root: Path, *, expected_parent: Path) -> None:
    """Recursively delete ``root`` without following symlinks, handling read-only entries."""
    if root.is_symlink():
        raise RepIsolationError(f"refusing to delete symlinked rep root: {root}")
    if not root.exists():
        return
    resolved_root = root.resolve()
    if resolved_root == expected_parent or not resolved_root.is_relative_to(expected_parent):
        raise RepIsolationError(f"rep root escapes base_dir during cleanup: {root}")

    def _unlink_dir(dir_path: Path) -> None:
        if dir_path.is_symlink():
            raise RepIsolationError(f"unexpected symlink directory during cleanup: {dir_path}")
        try:
            st = os.lstat(dir_path)
            if not stat.S_ISDIR(st.st_mode):
                raise RepIsolationError(f"expected directory during cleanup: {dir_path}")
            if (st.st_mode & 0o700) != 0o700:
                os.chmod(dir_path, 0o700)
            with os.scandir(dir_path) as it:
                entries = list(it)
        except OSError as exc:
            raise RepIsolationError(f"cleanup scan failed for {dir_path}: {exc}") from exc

        for entry in entries:
            entry_path = Path(entry.path)
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError as exc:
                raise RepIsolationError(f"cleanup stat failed for {entry_path}: {exc}") from exc
            if is_dir:
                _unlink_dir(entry_path)
            else:
                try:
                    os.unlink(entry_path)
                except OSError as exc:
                    raise RepIsolationError(
                        f"cleanup unlink failed for {entry_path}: {exc}"
                    ) from exc

        try:
            os.rmdir(dir_path)
        except OSError as exc:
            raise RepIsolationError(f"cleanup rmdir failed for {dir_path}: {exc}") from exc

    _unlink_dir(resolved_root)
    if resolved_root.exists() or resolved_root.is_symlink():
        raise RepIsolationError(f"cleanup left rep workspace behind: {resolved_root}")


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
    """
    validated_prefix = _validate_prefix(prefix)
    base_resolved = _ensure_base_dir(base_dir)
    if require_clean_base:
        stale = _list_entries(base_resolved)
        if stale:
            raise RepIsolationError(
                f"stale entries found in rep base_dir {base_resolved}: {', '.join(stale)}"
            )

    try:
        root_str = tempfile.mkdtemp(prefix=validated_prefix, dir=base_resolved)
    except OSError as exc:
        raise RepIsolationError(
            f"unable to create isolated rep workspace under {base_resolved}: {exc}"
        ) from exc

    root = Path(root_str)
    tmp_dir = root / "tmp"
    xdg_cache_home = root / "xdg-cache"
    xdg_config_home = root / "xdg-config"
    xdg_state_home = root / "xdg-state"
    subdirs = (tmp_dir, xdg_cache_home, xdg_config_home, xdg_state_home)

    saved_env: dict[str, str | None] = {}
    saved_tempdir: str | None = tempfile.tempdir
    env_applied = False
    body_exc: BaseException | None = None

    try:
        for subdir in subdirs:
            try:
                subdir.mkdir(mode=0o700, exist_ok=False)
            except OSError as exc:
                raise RepIsolationError(
                    f"unable to create isolated subdir {subdir}: {exc}"
                ) from exc
            resolved_sub = _open_real_dir(subdir, "isolated subdir")
            if not resolved_sub.is_relative_to(root.resolve()):
                raise RepIsolationError(f"isolated subdir escaped rep root: {subdir}")
            if _list_entries(resolved_sub):
                raise RepIsolationError(f"isolated subdir is not empty on creation: {subdir}")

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
            for key, value in overrides_dict.items():
                os.environ[key] = value
            tempfile.tempdir = str(tmp_dir)
            env_applied = True

        try:
            yield rep_env
        except BaseException as exc:
            body_exc = exc
            raise
    finally:
        cleanup_error: RepIsolationError | None = None
        if env_applied:
            for key in ISOLATED_ENV_KEYS:
                previous = saved_env.get(key)
                if previous is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = previous
            tempfile.tempdir = saved_tempdir
        try:
            _remove_tree_nofollow(root, expected_parent=base_resolved)
            if require_clean_base:
                leaked = _list_entries(base_resolved)
                if leaked:
                    raise RepIsolationError(
                        f"files leaked into rep base_dir {base_resolved} after cleanup: "
                        f"{', '.join(leaked)}"
                    )
        except RepIsolationError as exc:
            cleanup_error = exc
        if cleanup_error is not None:
            if body_exc is not None:
                raise cleanup_error from body_exc
            raise cleanup_error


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


def _ensure_no_symlinks_within(root: Path, path: Path) -> Path:
    resolved_root = _open_real_dir(root, "source_root")
    if ".." in path.parts:
        raise RepIsolationError(f"refusing parent traversal in target_path: {path}")
    candidate = path if path.is_absolute() else (resolved_root / path)
    try:
        rel = candidate.relative_to(resolved_root)
    except ValueError:
        try:
            rel = candidate.relative_to(root)
        except ValueError as exc:
            raise RepIsolationError(f"target_path {path} escapes source_root {root}") from exc
    cursor = resolved_root
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise RepIsolationError(f"refusing symlink component inside source_root: {cursor}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(resolved_root):
        raise RepIsolationError(f"target_path {path} escapes source_root {root}")
    return resolved


def _read_regular_bytes(path: Path, *, max_bytes: int, label: str) -> bytes:
    if path.is_symlink():
        raise RepIsolationError(f"refusing symlink {label}: {path}")
    try:
        fd = os.open(path, _FILE_READ_FLAGS)
    except FileNotFoundError:
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise RepIsolationError(f"refusing symlink {label}: {path}") from exc
        raise RepIsolationError(f"unable to open {label} {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RepIsolationError(f"{label} is not a regular file: {path}")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(fd, 65_536):
            total += len(chunk)
            if total > max_bytes:
                raise RepIsolationError(f"{label} exceeds {max_bytes} bytes: {path}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _verify_regular_file(path: Path, *, label: str) -> None:
    if path.is_symlink():
        raise RepIsolationError(f"refusing symlink {label}: {path}")
    try:
        fd = os.open(path, _FILE_READ_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise RepIsolationError(f"refusing symlink {label}: {path}") from exc
        raise RepIsolationError(f"unable to open {label} {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RepIsolationError(f"{label} is not a regular file: {path}")
    finally:
        os.close(fd)


def _write_new_confined_file(scratch_resolved: Path, filename: str, data: bytes) -> Path:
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
    if dest.is_symlink():
        raise RepIsolationError(f"refusing symlink destination in scratch_dir: {dest}")
    try:
        fd = os.open(dest, _FILE_CREATE_FLAGS, 0o600)
    except OSError as exc:
        raise RepIsolationError(f"unable to create staged file {dest}: {exc}") from exc
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
    except OSError as exc:
        dest.unlink(missing_ok=True)
        raise RepIsolationError(f"failed writing staged file {dest}: {exc}") from exc
    if dest.is_symlink() or not dest.resolve().is_relative_to(scratch_resolved):
        dest.unlink(missing_ok=True)
        raise RepIsolationError(f"staged file escaped scratch_dir: {dest}")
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
    - Enforces strict confinement and symlink refusal on both source and destination.
    - Rolls back partial staged files if any check or sidecar copy fails.
    """
    if isinstance(sidecar_suffixes, str | bytes):
        raise RepIsolationError("sidecar_suffixes must be a sequence of suffixes, not a string")
    if type(max_sidecar_bytes) is not int or max_sidecar_bytes < 1:
        raise RepIsolationError("max_sidecar_bytes must be a positive integer")
    content_obj = cast(object, content)
    if isinstance(content_obj, bytes):
        payload = content_obj
    elif isinstance(content_obj, str):
        payload = content_obj.encode("utf-8")
    else:
        raise RepIsolationError("content must be bytes or str")

    scratch_resolved = _open_real_dir(Path(scratch_dir), "scratch_dir")
    raw_target = Path(target_path)
    if ".." in raw_target.parts:
        raise RepIsolationError(f"refusing parent traversal in target_path: {raw_target}")
    if raw_target.is_symlink():
        raise RepIsolationError(f"refusing symlink target_path: {raw_target}")

    if source_root is not None:
        source_root_resolved = _open_real_dir(Path(source_root), "source_root")
        target_resolved = _ensure_no_symlinks_within(source_root_resolved, raw_target)
        target_parent_resolved = _open_real_dir(target_resolved.parent, "target_path parent")
    else:
        source_root_resolved = None
        target_parent_resolved = _open_real_dir(raw_target.parent, "target_path parent")
        target_resolved = target_parent_resolved / raw_target.name
        if target_resolved.is_symlink():
            raise RepIsolationError(f"refusing symlink target_path: {raw_target}")

    _verify_regular_file(target_resolved, label="target_path")

    if scratch_resolved == target_parent_resolved:
        raise RepIsolationError("scratch_dir must be distinct from target_path parent directory")

    target_name = target_resolved.name
    target_stem = target_resolved.stem
    if not target_name or not target_stem:
        raise RepIsolationError(f"invalid target artifact name: {target_name!r}")

    validated_suffixes: list[str] = []
    seen_suffixes: set[str] = set()
    for suffix in sidecar_suffixes:
        checked = _validate_sidecar_suffix(suffix, target_stem=target_stem, target_name=target_name)
        if checked in seen_suffixes:
            raise RepIsolationError(f"duplicate sidecar suffix: {checked!r}")
        seen_suffixes.add(checked)
        validated_suffixes.append(checked)

    created_files: list[Path] = []
    copied_sidecars: list[Path] = []
    try:
        staged_target = _write_new_confined_file(scratch_resolved, target_name, payload)
        created_files.append(staged_target)

        for suffix in validated_suffixes:
            sidecar_name = f"{target_stem}{suffix}"
            src_sidecar = target_parent_resolved / sidecar_name
            if src_sidecar.is_symlink():
                raise RepIsolationError(f"refusing symlink sidecar: {src_sidecar}")
            if not src_sidecar.exists():
                if require_sidecars:
                    raise RepIsolationError(f"missing required sidecar: {src_sidecar}")
                continue
            src_resolved = src_sidecar.resolve()
            if not src_resolved.is_relative_to(target_parent_resolved):
                raise RepIsolationError(f"sidecar escapes target directory: {src_sidecar}")
            if source_root_resolved is not None and not src_resolved.is_relative_to(
                source_root_resolved
            ):
                raise RepIsolationError(f"sidecar escapes source_root: {src_sidecar}")
            sidecar_bytes = _read_regular_bytes(
                src_sidecar, max_bytes=max_sidecar_bytes, label="sidecar"
            )
            dst_sidecar = _write_new_confined_file(scratch_resolved, sidecar_name, sidecar_bytes)
            created_files.append(dst_sidecar)
            copied_sidecars.append(dst_sidecar)
    except BaseException:
        for created in reversed(created_files):
            created.unlink(missing_ok=True)
        raise

    return StagedArtifact(
        path=staged_target,
        sidecars=tuple(copied_sidecars),
        source_path=target_resolved,
    )
