"""Process locks for atomically replaced ledger snapshots."""

from __future__ import annotations

import errno
import fcntl
import math
import os
import random
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

SNAPSHOT_LOCK_TIMEOUT_REASON = "snapshot_lock_timeout"
DEFAULT_LOCK_TIMEOUT_S = 15.0
STARTUP_LOCK_TIMEOUT_S = 60.0
PUBLICATION_LOCK_TIMEOUT_S = 300.0


class SnapshotLockTimeoutError(TimeoutError):
    """Typed infrastructure timeout waiting for a cross-process snapshot lock."""


def fsync_dir(directory: Path) -> None:
    """Best-effort directory fsync so atomic renames survive power loss."""
    try:
        dfd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dfd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.EBADF, errno.EROFS):
            raise
    finally:
        os.close(dfd)


@contextmanager
def snapshot_lock(
    path: Path,
    *,
    timeout: float = DEFAULT_LOCK_TIMEOUT_S,
    check: Callable[[], None] | None = None,
) -> Generator[None]:
    """Lock a stable sibling inode. Never unlink it, even on clean shutdown."""
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout < 0:
        raise ValueError("timeout must be finite and non-negative")
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(f".{path.name}.lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        deadline = time.monotonic() + timeout
        delay = 0.002
        while True:
            if check:
                check()
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SnapshotLockTimeoutError(
                        f"Timed out after {timeout}s waiting for snapshot lock {lock}"
                    ) from None
                sleep_s = min(remaining, 0.025, delay * random.uniform(0.5, 1.5))
                time.sleep(sleep_s)
                delay = min(0.025, delay * 1.5)
        if check:
            check()
        yield
    finally:
        os.close(fd)
