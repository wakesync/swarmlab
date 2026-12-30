"""One local worker per run, no retries. Both pipes share the pack deadline."""

import math
import os
import selectors
import signal
import subprocess
from contextlib import suppress
from enum import Enum
from pathlib import Path
from time import monotonic
from typing import Final

from pydantic import BaseModel

from swarmlab.common import bounded_io as io
from swarmlab.science.benchmark_worker import MAX_OUTPUT_BYTES

PACK_TIMEOUT_SECONDS: Final = 60


def _unwrap(item: object) -> tuple[bool, object]:
    if isinstance(item, Enum):
        return True, item.value
    if isinstance(item, BaseModel):
        raise ValueError("dump models before hashing")
    return False, item


def check_tree(value: object, *, nodes: int, size: int) -> None:
    """Charge repeated subtrees on every visit, before canonical serialization."""

    io.check_json_tree(
        value,
        max_nodes=nodes,
        max_depth=16,
        depth_mode="all_nodes_zero_based",
        max_string_utf8_bytes=size,
        reject_nul_strings=True,
        max_int_bits=128,
        unwrap_node=_unwrap,
        count_mapping_keys=True,
    )


def run_worker(
    command: tuple[str, ...], cwd: Path, env: dict[str, str], deadline: float, limit: int
) -> subprocess.CompletedProcess[bytes]:
    """Capture at most one framed line plus one overflow sentinel per stream."""
    if (
        type(limit) is not int
        or not 1 <= limit <= MAX_OUTPUT_BYTES
        or type(deadline) not in (float, int)
        or not math.isfinite(deadline)
    ):
        raise ValueError("invalid worker budget")
    if (
        not 2 <= len(command) <= 10
        or any(
            type(arg) is not str
            or not arg
            or len(arg) > 131071
            or "\0" in arg
            or len(arg.encode()) > 131071
            for arg in command
        )
        or sum(len(arg.encode()) + 1 for arg in command) > 160 * 1024
    ):
        raise ValueError("invalid worker argv")
    out, err = bytearray(), bytearray()
    timeout = deadline - monotonic()
    if timeout > PACK_TIMEOUT_SECONDS:
        raise ValueError("worker timeout exceeds pack budget")

    def remaining() -> float:
        left = deadline - monotonic()
        if left <= 0:
            raise subprocess.TimeoutExpired(command, timeout, bytes(out), bytes(err))
        return left

    remaining()
    with (
        selectors.DefaultSelector() as selector,
        subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ) as proc,
    ):
        try:
            assert proc.stdout is not None and proc.stderr is not None
            selector.register(proc.stdout, selectors.EVENT_READ, out)
            selector.register(proc.stderr, selectors.EVENT_READ, err)
            while selector.get_map():
                for key, _ in selector.select(remaining()):
                    buf: bytearray = key.data
                    chunk = os.read(key.fd, limit + 1 - len(buf))
                    if not chunk:
                        selector.unregister(key.fd)
                    buf.extend(chunk)
                    if len(buf) > limit:
                        with suppress(ProcessLookupError):
                            os.killpg(proc.pid, signal.SIGKILL)
                        return subprocess.CompletedProcess(
                            command, proc.wait(timeout=remaining()), bytes(out), bytes(err)
                        )
            code = proc.wait(timeout=remaining())
            remaining()
            return subprocess.CompletedProcess(command, code, bytes(out), bytes(err))
        except subprocess.TimeoutExpired as exc:
            exc.output, exc.stderr = bytes(out), bytes(err)
            raise
        finally:
            # A successful exit cannot guarantee cleanup of detached grandchildren.
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
