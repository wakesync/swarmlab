"""Process locks for atomically replaced ledger snapshots."""

import fcntl
import os
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def snapshot_lock(
    path: Path, *, timeout: float = 4.0, check: Callable[[], None] | None = None
) -> Generator[None]:
    """Lock a stable sibling inode. Never unlink it, even on clean shutdown."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(f".{path.name}.lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        deadline = time.monotonic() + timeout
        while True:
            if check:
                check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out after {timeout}s waiting for snapshot lock {lock}")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(min(0.002, remaining))
        if check:
            check()
        yield
    finally:
        os.close(fd)
