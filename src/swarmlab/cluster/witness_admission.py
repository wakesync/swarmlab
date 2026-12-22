"""Per-host Witness admission for processes sharing a private local Linux directory.

Only a held slot flock authorizes a POST. Ticket files (also flocked) order
contenders; the queue mutex is never held during a network call. File existence
alone never implies ownership. Close releases locks, even on process death.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import math
import os
import time
import uuid
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from swarmlab.harness.live_agent import (
    RemoteVerifyResult,
    RemoteWorkerClient,
    ReplayDeferred,
    RepoSource,
    WorkerError,
    WorkerHealth,
    WorkerProtocolError,
    witness_rpc,
)

DEFAULT_WITNESS_ADMISSION_LIMIT = 1
DEFAULT_WITNESS_ADMISSION_TIMEOUT_S = 1800.0


class WitnessAdmissionTimeoutError(ReplayDeferred):
    """Unwind before publishing any receipt, including a partial quorum."""


@dataclass
class AdmissionTiming:
    host: str
    group: str
    limit: int
    stage: str
    slot: int | None = None
    outcome: str = "error"
    queue_wait_ms: float = 0.0
    verify_wall_ms: float = 0.0
    vm_wall_ms: float = 0.0
    retries_429: int = 0
    orphan_waits: int = 0
    run_id: str | None = None

    def to_payload(self) -> dict[str, object]:
        return {
            "witness_host": self.host,
            "admission_group": self.group,
            "admission_limit": self.limit,
            "stage": self.stage,
            "slot": self.slot,
            "outcome": self.outcome,
            "queue_wait_ms": round(self.queue_wait_ms, 3),
            "verify_wall_ms": round(self.verify_wall_ms, 3),
            "vm_wall_ms": round(self.vm_wall_ms, 3),
            "retries_429": self.retries_429,
            "orphan_waits": self.orphan_waits,
            "run_id": self.run_id,
        }


def _key(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _open(path: Path) -> BinaryIO:
    return os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+b")


def _try_lock(file: BinaryIO) -> bool:
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _remaining(deadline: float, cancelled: Callable[[], bool] | None) -> float:
    if cancelled and cancelled():
        raise ReplayDeferred
    left = deadline - time.monotonic()
    if left <= 0:
        raise WitnessAdmissionTimeoutError("witness admission deadline exceeded")
    return left


def _head(root: Path, mine: Path) -> bool:
    # Oldest last grant first, then FIFO. The grant file's mtime is only a
    # fairness hint, never a lease expiration or a source of capacity.
    def rank(ticket: Path) -> tuple[int, str]:
        history = root / ticket.suffix[1:]
        try:
            last = history.stat().st_mtime_ns
        except FileNotFoundError:
            last = 0
        return last, ticket.name

    for ticket in sorted(root.glob("wait-*"), key=rank):
        if ticket == mine:
            return True
        try:
            with ticket.open("rb") as presence:
                if not _try_lock(presence):
                    return False
                ticket.unlink(missing_ok=True)  # crashed or timed-out waiter
        except FileNotFoundError:
            continue
    return False


@dataclass(frozen=True)
class WitnessPermit:
    slot: int
    queue_wait_ms: float


class WitnessAdmissionGate:
    def __init__(
        self,
        admission_dir: Path | str,
        *,
        limit: int = DEFAULT_WITNESS_ADMISSION_LIMIT,
        default_timeout_s: float = DEFAULT_WITNESS_ADMISSION_TIMEOUT_S,
        poll_interval_s: float = 0.05,
    ) -> None:
        if type(limit) is not int or limit < 1 or not 0 < default_timeout_s <= 86400:
            raise ValueError("invalid Witness limit or wait timeout")
        self.root = Path(admission_dir)
        self.limit = limit
        self.default_timeout_s = default_timeout_s
        self.poll_interval_s = poll_interval_s

    def host_dir(self, host: str) -> Path:
        if not host.strip():
            raise ValueError("missing Witness hostname")
        return self.root / _key(host.strip().lower())

    @contextlib.contextmanager
    def acquire(
        self,
        host: str,
        *,
        group: str,
        timeout_s: float | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> Generator[WitnessPermit]:
        start = time.monotonic()
        budget = self.default_timeout_s if timeout_s is None else timeout_s
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("invalid Witness timeout")
        deadline = start + budget
        root = self.host_dir(host)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        group_key = _key(group)
        ticket = root / f"wait-{time.monotonic_ns():020}-{uuid.uuid4().hex}.{group_key}"
        # ExitStack owns the slot immediately, even if updating grant history fails.
        with contextlib.ExitStack() as lease:
            with _open(root / "queue.lock") as mutex, contextlib.ExitStack() as waiting:
                enrolled = False
                slot = None
                while slot is None:
                    _remaining(deadline, cancelled)
                    if _try_lock(mutex):
                        try:
                            if not enrolled:
                                presence = waiting.enter_context(ticket.open("xb"))
                                waiting.callback(ticket.unlink, missing_ok=True)
                                if not _try_lock(presence):
                                    raise OSError("cannot register Witness waiter")
                                enrolled = True
                            if _head(root, ticket):
                                for index in range(self.limit):
                                    candidate = lease.enter_context(_open(root / f"slot-{index}"))
                                    if _try_lock(candidate):
                                        slot = index
                                        (root / group_key).touch(mode=0o600)
                                        ticket.unlink()
                                        break
                                    lease.close()
                        finally:
                            fcntl.flock(mutex, fcntl.LOCK_UN)
                    if slot is None:
                        time.sleep(min(self.poll_interval_s, _remaining(deadline, cancelled)))
            _remaining(deadline, cancelled)
            yield WitnessPermit(slot, (time.monotonic() - start) * 1000)


class AdmittedWitnessClient(RemoteWorkerClient):
    """The harness calls health and verify only. Hold one permit per wire run,
    not per episode, so screens, replicas and hostile checks can interleave.
    """

    def __init__(
        self,
        client: RemoteWorkerClient,
        *,
        gate: WitnessAdmissionGate,
        host: str,
        group: str,
        timeout_s: float,
        on_timing: Callable[[AdmissionTiming], None],
        cancelled: Callable[[], bool] | None = None,
        stage_classifier: Callable[[str], str] = lambda _: "verify",
    ) -> None:
        self._client = client
        self._gate = gate
        self._host = host.strip().lower()
        self._group = group
        self._wait_timeout_s = timeout_s
        self._cancelled = cancelled
        self._stage_classifier = stage_classifier
        self._on_timing = on_timing

    def health(self) -> WorkerHealth:
        return self._client.health()

    def verify(
        self,
        source: RepoSource | None,
        base_sha: str | None,
        patch: str,
        verify_cmd: str,
        *,
        timeout_s: int,
        vcpus: int = 2,
        mem_mib: int = 2048,
        work_mib: int = 512,
    ) -> RemoteVerifyResult:
        timing = AdmissionTiming(
            self._host, self._group, self._gate.limit, self._stage_classifier(verify_cmd)
        )
        start = time.monotonic()
        deadline = start + self._wait_timeout_s
        executing = None
        delay = 0.05

        def interrupted() -> bool:
            _remaining(deadline, self._cancelled)
            return False

        try:
            with self._gate.acquire(
                self._host,
                group=self._group,
                timeout_s=self._wait_timeout_s,
                cancelled=self._cancelled,
            ) as permit:
                timing.slot = permit.slot
                while True:
                    # A dead client's remote VM can outlive its coordinator lock.
                    # Fail closed on probe failure. Never retry an ambiguous POST.
                    health = witness_rpc(interrupted, self.health)
                    if not health.ok or health.node.strip().lower() != self._host:
                        raise WorkerProtocolError("Witness unavailable or host changed")
                    _remaining(deadline, self._cancelled)
                    if (
                        health.active_verifies >= min(self._gate.limit, health.verify_slots)
                        or health.available_verify_slots == 0
                        or (health.exclusive_verify and health.active_sessions)
                    ):
                        timing.orphan_waits += 1
                    else:
                        executing = time.monotonic()
                        try:
                            result = self._client.verify(
                                source,
                                base_sha,
                                patch,
                                verify_cmd,
                                timeout_s=timeout_s,
                                vcpus=vcpus,
                                mem_mib=mem_mib,
                                work_mib=work_mib,
                            )
                        except WorkerError as exc:
                            if exc.status != 429 or isinstance(exc, WorkerProtocolError):
                                raise
                            timing.retries_429 += 1
                            executing = None
                        else:
                            timing.outcome = "ok"
                            timing.vm_wall_ms = result.vm_wall_ms
                            timing.run_id = result.run_id
                            return result
                    time.sleep(min(delay, _remaining(deadline, self._cancelled)))
                    delay = min(2.0, delay * 2)
        except WitnessAdmissionTimeoutError:
            timing.outcome = "timeout"
            raise
        except ReplayDeferred:
            timing.outcome = "cancelled"
            raise
        finally:
            end = time.monotonic()
            timing.queue_wait_ms = ((executing or end) - start) * 1000
            timing.verify_wall_ms = (end - (executing or end)) * 1000
            self._on_timing(timing)
