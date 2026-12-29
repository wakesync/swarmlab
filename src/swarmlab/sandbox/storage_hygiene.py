"""Storage watermarks and a fail-closed collector for allowlisted scratch directories.

The collector never discovers what to delete. Callers name a root and a set of
:class:`ScratchRule` entries; anything that does not fully match a rule is invisible to
it. A match is removed only when it is an owned directory reached without following a
symlink, is not claimed by the caller or a running process, holds no mount, block device,
repository or ledger, and has been idle for ``min_age_s``. Doubt always means "keep".
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import time
from collections.abc import Callable, Generator, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

type StorageState = Literal["ok", "warning", "critical", "unknown"]
type SweepAction = Literal["eligible", "removed", "active", "recent", "unsafe", "error"]

DEFAULT_WARNING_PCT = 85.0
DEFAULT_CRITICAL_PCT = 92.0
DEFAULT_MIN_AGE_S = 3600.0
DEFAULT_HOST_MIN_AGE_S = 86400.0
MAX_CANDIDATES = 1024
MAX_TREE_ENTRIES = 1_000_000
# os.fwalk and shutil.rmtree recurse and hold a descriptor per level.
MAX_TREE_DEPTH = 256
MAX_REPORT_ITEMS = 256

_SEVERITY: dict[StorageState, int] = {"unknown": 0, "ok": 1, "warning": 2, "critical": 3}
_LVM_NAME_RE = re.compile(
    r"[A-Za-z0-9_+.][A-Za-z0-9_+.-]{0,126}/[A-Za-z0-9_+.][A-Za-z0-9_+.-]{0,126}"
)
_LEDGER_RE = re.compile(r"ledger|.*\.sqlite3?(?:-wal|-shm)?")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


@dataclass(frozen=True)
class Watermarks:
    warning_pct: float = DEFAULT_WARNING_PCT
    critical_pct: float = DEFAULT_CRITICAL_PCT

    def __post_init__(self) -> None:
        if not 0 < self.warning_pct < self.critical_pct <= 100:
            raise ValueError("watermarks require 0 < warning < critical <= 100")

    def classify(self, used_pct: float | None) -> StorageState:
        if used_pct is None or not math.isfinite(used_pct):
            return "unknown"
        if used_pct >= self.critical_pct:
            return "critical"
        return "warning" if used_pct >= self.warning_pct else "ok"


@dataclass(frozen=True)
class VolumeHealth:
    label: str
    total_bytes: int | None
    used_bytes: int | None
    free_bytes: int | None
    used_pct: float | None
    state: StorageState


@dataclass(frozen=True)
class ThinPoolUsage:
    data_pct: float
    metadata_pct: float


@dataclass(frozen=True)
class StorageHealth:
    state: StorageState
    volumes: tuple[VolumeHealth, ...]
    thin_pool: ThinPoolUsage | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _probe_volume(label: str, path: Path, marks: Watermarks) -> VolumeHealth:
    try:
        st = os.statvfs(path)
    except OSError:
        return VolumeHealth(label, None, None, None, None, "unknown")
    used = (st.f_blocks - st.f_bfree) * st.f_frsize
    free = st.f_bavail * st.f_frsize
    # Same denominator as df: blocks reserved for root are not usable headroom.
    usable = used + free
    # Classify the published value, so a reported 85.0 is never "ok".
    used_pct = round(100 * used / usable, 2) if usable > 0 else None
    return VolumeHealth(
        label,
        st.f_blocks * st.f_frsize,
        used,
        free,
        used_pct,
        marks.classify(used_pct),
    )


def _worse(a: StorageState, b: StorageState) -> StorageState:
    return b if _SEVERITY[b] > _SEVERITY[a] else a


def probe_storage(
    paths: Mapping[str, Path],
    *,
    watermarks: Watermarks | None = None,
    thin_pool: ThinPoolUsage | None = None,
) -> StorageHealth:
    """Classify each labelled filesystem. An unreadable path is ``unknown``, never an error."""
    marks = watermarks or Watermarks()
    volumes = tuple(_probe_volume(label, path, marks) for label, path in paths.items())
    worst: StorageState = "unknown"
    for volume in volumes:
        worst = _worse(worst, volume.state)
    if thin_pool is not None:
        worst = _worse(worst, marks.classify(thin_pool.data_pct))
        worst = _worse(worst, marks.classify(thin_pool.metadata_pct))
    return StorageHealth(worst, volumes, thin_pool)


def probe_lvm_thin_pool(name: str, *, timeout_s: float = 5.0) -> ThinPoolUsage | None:
    """Read ``vg/pool`` usage from lvs, or None without lvs, privileges or a thin pool."""
    if not _LVM_NAME_RE.fullmatch(name):
        raise ValueError("thin pool must be named VG/LV")
    lvs = shutil.which("lvs")
    if lvs is None:
        return None
    try:
        result = subprocess.run(
            [lvs, "--reportformat", "json", "-o", "data_percent,metadata_percent", name],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env={"PATH": os.defpath, "LC_ALL": "C"},
            timeout=timeout_s,
            check=True,
        )
        row = json.loads(result.stdout)["report"][0]["lv"][0]
        data, metadata = float(row["data_percent"]), float(row["metadata_percent"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError):
        return None
    if not (0 <= data <= 100 and 0 <= metadata <= 100):
        return None
    return ThinPoolUsage(data, metadata)


@dataclass(frozen=True)
class ScratchRule:
    """Direct children of ``root/subdir`` whose whole name matches ``pattern``.

    Any repository or ledger inside a match protects it. Set ``disposable_checkouts`` only
    where the owner stages throwaway clones: then only the top level is checked.
    """

    pattern: re.Pattern[str]
    subdir: str = ""
    disposable_checkouts: bool = False

    def __post_init__(self) -> None:
        parts = self.subdir.split("/") if self.subdir else []
        if any(part in ("", ".", "..") or "\0" in part for part in parts):
            raise ValueError("scratch rule subdir must be a normalized relative path")


# Host temp directories a killed coordinator can leave behind. Worktrees, run directories
# and ledger views are deliberately absent: they can hold unpushed or unreplayed work.
HOST_SCRATCH_RULES = (
    ScratchRule(re.compile(r"swarmlab-openswarm-[a-z0-9_]{8}")),
    ScratchRule(re.compile(r"\.[A-Za-z0-9._-]{1,128}\.staging\.[a-z0-9_]{8}")),
)


@dataclass(frozen=True)
class SweepItem:
    path: str
    action: SweepAction
    bytes: int = 0
    reason: str = ""


@dataclass
class SweepReport:
    """``eligible_*`` counts what qualified; ``reclaimed_bytes`` stays 0 in a dry run."""

    dry_run: bool
    scanned: int = 0
    eligible: int = 0
    eligible_bytes: int = 0
    removed: int = 0
    reclaimed_bytes: int = 0
    skipped_active: int = 0
    skipped_recent: int = 0
    skipped_unsafe: int = 0
    truncated: bool = False
    errors: list[str] = field(default_factory=list[str])
    items: list[SweepItem] = field(default_factory=list[SweepItem])

    def add(self, item: SweepItem) -> None:
        if item.action in ("eligible", "removed"):
            self.eligible += 1
            self.eligible_bytes += item.bytes
        if item.action == "removed":
            self.removed += 1
            self.reclaimed_bytes += item.bytes
        elif item.action == "active":
            self.skipped_active += 1
        elif item.action == "recent":
            self.skipped_recent += 1
        elif item.action == "unsafe":
            self.skipped_unsafe += 1
        elif item.action == "error":
            self.errors.append(f"{item.path}: {item.reason}")
        if len(self.items) < MAX_REPORT_ITEMS:
            self.items.append(item)
        else:
            self.truncated = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class _Skip(Exception):
    def __init__(self, action: SweepAction, reason: str) -> None:
        super().__init__(reason)
        self.action: SweepAction = action
        self.reason = reason


@contextlib.contextmanager
def _open_dir(name: str | Path, parent: int | None = None) -> Generator[int]:
    fd = os.open(name, _DIR_FLAGS, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


@contextlib.contextmanager
def _open_subdir(root_fd: int, subdir: str) -> Generator[int]:
    """Descend one component at a time so that no component can be a symlink."""
    with contextlib.ExitStack() as stack:
        fd = root_fd
        for part in subdir.split("/") if subdir else []:
            fd = stack.enter_context(_open_dir(part, fd))
        yield fd


def _mount_points() -> list[Path]:
    """Mounts, including same-device bind mounts that st_dev cannot reveal."""
    try:
        text = Path("/proc/self/mountinfo").read_text(errors="surrogateescape")
    except FileNotFoundError:
        return []  # Not Linux. st_dev comparison still applies.
    return [
        Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), line.split()[4]))
        for line in text.splitlines()
    ]


def _process_references() -> tuple[list[str], list[bytes]]:
    """Paths held by visible processes (cwd, root, exe, fds) and their command lines."""
    links: list[str] = []
    commands: list[bytes] = []
    own = str(os.getpid())
    try:
        pids = [name for name in os.listdir("/proc") if name.isdigit()]
    except FileNotFoundError:
        return links, commands
    for pid in pids:
        proc = Path("/proc") / pid
        if pid != own:  # Our own arguments name the root, not a user of it.
            with contextlib.suppress(OSError):
                commands.append((proc / "cmdline").read_bytes())
        for name in ("cwd", "root", "exe"):
            with contextlib.suppress(OSError):
                links.append(os.readlink(proc / name))
        with contextlib.suppress(OSError):
            for fd in os.listdir(proc / "fd"):
                with contextlib.suppress(OSError):
                    links.append(os.readlink(proc / "fd" / fd))
    return links, commands


def _refuse_durable(names: Iterable[str]) -> None:
    present = set(names)
    if ".git" in present or {"HEAD", "objects", "refs"} <= present:
        raise _Skip("unsafe", "git repository")
    if any(_LEDGER_RE.fullmatch(name) for name in present):
        raise _Skip("unsafe", "ledger")


def _inspect_tree(fd: int, *, cutoff: float, disposable_checkouts: bool) -> int:
    """Return reclaimable bytes, or raise _Skip. Contained symlinks are never followed."""
    top = os.fstat(fd)
    _refuse_durable(os.listdir(fd))

    def fail(exc: OSError) -> None:
        raise exc

    total = entries = 0
    newest = max(top.st_mtime, top.st_ctime)
    linked: dict[int, tuple[int, int]] = {}
    for path, dirs, files, dir_fd in os.fwalk(".", dir_fd=fd, onerror=fail):
        if dirs and path.count("/") >= MAX_TREE_DEPTH:
            raise _Skip("unsafe", "nested too deeply")
        if not disposable_checkouts:
            _refuse_durable((*dirs, *files))
        for name in (*dirs, *files):
            entries += 1
            if entries > MAX_TREE_ENTRIES:
                raise _Skip("unsafe", "too many entries")
            st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            if st.st_dev != top.st_dev:
                raise _Skip("unsafe", "contains a mount")
            if stat.S_ISBLK(st.st_mode):
                raise _Skip("unsafe", "contains a block device")
            newest = max(newest, st.st_mtime)
            if stat.S_ISDIR(st.st_mode):
                # Copies preserve old mtimes, but a directory's ctime cannot be backdated.
                # File ctime is useless: linking a shared rootfs elsewhere refreshes it.
                newest = max(newest, st.st_ctime)
            elif stat.S_ISREG(st.st_mode):
                size = st.st_blocks * 512
                if st.st_nlink == 1:
                    total += size
                    continue
                # A hardlinked rootfs is freed only if every link is inside this tree.
                seen = linked.get(st.st_ino, (0, 0))[0] + 1
                linked[st.st_ino] = (seen, size)
                if seen == st.st_nlink:
                    total += size
    if newest > cutoff:
        raise _Skip("recent", "modified within min_age_s")
    return total


def validate_sweep(root: Path, min_age_s: float) -> Path:
    """Return the resolved sweep root, or raise ValueError or OSError without deleting."""
    if not math.isfinite(min_age_s) or min_age_s < 0:
        raise ValueError("min_age_s must be finite and nonnegative")
    if not root.is_absolute() or ".." in root.parts or "\0" in str(root):
        raise ValueError("sweep root must be an absolute path without '..'")
    if root.is_symlink():
        raise ValueError("sweep root must not be a symlink")
    real_root = root.resolve(strict=True)
    if real_root == Path("/"):
        raise ValueError("refusing to sweep the filesystem root")
    with _open_dir(real_root):
        return real_root


def sweep_stale_artifacts(
    root: Path,
    rules: Iterable[ScratchRule],
    *,
    min_age_s: float = DEFAULT_MIN_AGE_S,
    dry_run: bool = True,
    is_active: Callable[[Path], bool] | None = None,
    protected: Iterable[Path] = (),
    on_removed: Callable[[Path], None] | None = None,
    now: float | None = None,
) -> SweepReport:
    """Collect idle directories under ``root`` that match ``rules``.

    ``is_active`` is consulted after a directory is listed and again just before removal,
    so an owner that registers a name before creating it can never lose a live directory.
    A path that is, contains or lies within a ``protected`` path is refused.
    ``on_removed`` sees every removed directory, unlike the bounded ``report.items``.
    """
    real_root = validate_sweep(root, min_age_s)
    cutoff = (time.time() if now is None else now) - min_age_s
    # A protected symlink needs its own location, as spelled and as resolved through symlinked
    # ancestors, not just its target. An empty name ("/" or ".") joins as a no-op.
    pinned = [
        pin
        for path in protected
        for pin in (path.absolute(), path.parent.resolve() / path.name, path.resolve())
    ]
    report = SweepReport(dry_run=dry_run)
    references = _process_references()

    def check_claims(path: Path, references: tuple[list[str], list[bytes]]) -> None:
        links, commands = references
        if any(p.is_relative_to(path) or path.is_relative_to(p) for p in pinned):
            raise _Skip("unsafe", "protected path")
        if is_active is not None and is_active(path):
            raise _Skip("active", "claimed by its owner")
        text = str(path)
        if any(link == text or link.startswith(text + "/") for link in links) or any(
            os.fsencode(path) in command for command in commands
        ):
            raise _Skip("active", "used by a process")

    def check_mounts(path: Path) -> None:
        if any(mount.is_relative_to(path) for mount in _mount_points()):
            raise _Skip("unsafe", "contains a mount")

    def visit(parent_fd: int, path: Path, rule: ScratchRule) -> SweepItem:
        shown = str(path.relative_to(real_root))
        try:
            before = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
            if not stat.S_ISDIR(before.st_mode):
                raise _Skip("unsafe", "not a real directory")
            if before.st_uid != os.geteuid():
                raise _Skip("unsafe", "foreign owner")
            if before.st_dev != os.fstat(parent_fd).st_dev:
                raise _Skip("unsafe", "mount point")
            check_claims(path, references)
            # Before the walk: a same-device bind mount would otherwise be entered.
            check_mounts(path)
            with _open_dir(path.name, parent_fd) as fd:
                if not os.path.samestat(before, os.fstat(fd)):
                    raise _Skip("active", "replaced during scan")
                size = _inspect_tree(
                    fd, cutoff=cutoff, disposable_checkouts=rule.disposable_checkouts
                )
            if dry_run:
                return SweepItem(shown, "eligible", size)
            # Sizing a large tree takes time, so look for new users and mounts once more.
            check_claims(path, _process_references())
            if not os.path.samestat(
                before, os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
            ):
                raise _Skip("active", "replaced during scan")
            check_mounts(path)
            shutil.rmtree(path.name, dir_fd=parent_fd)
            if on_removed is not None:
                on_removed(path)
            return SweepItem(shown, "removed", size)
        except _Skip as skip:
            return SweepItem(shown, skip.action, reason=skip.reason)
        except FileNotFoundError:
            return SweepItem(shown, "active", reason="changed during scan")
        except OSError as exc:
            return SweepItem(shown, "error", reason=type(exc).__name__)

    with _open_dir(real_root) as root_fd:
        for rule in rules:
            try:
                with _open_subdir(root_fd, rule.subdir) as parent_fd:
                    base = real_root / rule.subdir
                    for name in sorted(os.listdir(parent_fd)):
                        if not rule.pattern.fullmatch(name):
                            continue
                        if report.scanned >= MAX_CANDIDATES:
                            report.truncated = True
                            return report
                        report.scanned += 1
                        report.add(visit(parent_fd, base / name, rule))
            except FileNotFoundError:
                continue
            except OSError as exc:
                # ELOOP or ENOTDIR: a path component is a symlink or not a directory.
                report.add(SweepItem(rule.subdir or ".", "unsafe", reason=type(exc).__name__))
    return report


def thin_usage_from_blocks(data: object, metadata: object) -> ThinPoolUsage | None:
    """Convert device-mapper ``used/total`` block counters, or None if either is unusable."""

    def percent(raw: object) -> float | None:
        match = re.fullmatch(r"([0-9]+)/([0-9]+)", raw) if isinstance(raw, str) else None
        if match is None or not int(match[2]) or int(match[1]) > int(match[2]):
            return None
        return round(100 * int(match[1]) / int(match[2]), 2)

    data_pct, metadata_pct = percent(data), percent(metadata)
    if data_pct is None or metadata_pct is None:
        return None
    return ThinPoolUsage(data_pct, metadata_pct)
