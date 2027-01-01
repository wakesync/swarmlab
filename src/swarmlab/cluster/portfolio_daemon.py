"""Tick-driven portfolio supervision. Dispatchers enqueue work and return promptly."""

import json
import logging
import math
import os as os  # Re-exported: callers patch file primitives through this module.
import re
import socket
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from dataclasses import replace as _replace
from fractions import Fraction
from heapq import heapify, heappop, heappush
from pathlib import Path
from threading import BoundedSemaphore, Event, Lock, Thread
from typing import Any, cast
from urllib.parse import urlsplit
from urllib.request import Request

from swarmlab.cluster._ops_bounded import (
    Connections,
    check_target,
    loads_json,
    read_file,
    write_file,
)
from swarmlab.cluster.host_pressure import parse_host_pressure
from swarmlab.cluster.registry import (
    WorkerRecord,
    WorkerRegistry,
    WorkerSnapshot,
    parse_hibernation_v1,
    parse_worker_build_sha,
)
from swarmlab.core.portfolio import (
    CREDIT_LIMIT,
    CREDIT_UNIT,
    AllocationPlan,
    HillSpec,
    PoolHeadroom,
    allocate_portfolio,
    credit_limit,
    valid_credit,
)

MAX_STATE_BYTES = 4 * 1024 * 1024
# Never given to reservations: room for new hills, ``extra`` and counters to grow before a save.
STATE_SPARE_BYTES = 512 * 1024
MAX_WIRE_SLOTS = 1 << 20
MAX_WIRE_INT = (1 << 53) - 1
MAX_ROUTER_POOLS = 1024
MAX_HILLS = 4096
# Each reservation is a row in the state file, so its size limit may stop dispatch sooner.
MAX_TRACKED_SLOTS = 16_384
MAX_TIMEOUT_S = 86400.0
MAX_POLL_WORKERS = 1024
MAX_TOKEN_CHARS = 4096
MAX_URL_CHARS = 4096
MAX_NAME_CHARS = 1024
MAX_ERROR_CHARS = 1024
MAX_STDERR_TAIL_CHARS = 4096
_DISPATCH_ID_RE = re.compile(r"d-([0-9]{1,18})-([0-9]{1,18})")
_READ_CHUNK_BYTES = 16384
_NO_ROOM = PoolHeadroom(0, 0)
_STATE_KEYS = frozenset(
    {
        "version",
        "hills",
        "fair_credit",
        "slots",
        "reservations",
        "worker_daemon_ids",
        "worker_epochs",
    }
)
type Payload = Mapping[str, object]
type Dispatch = tuple[str, str, str]


def _mapping(value: object, *, max_items: int | None = None) -> Payload:
    if not isinstance(value, Mapping):
        raise ValueError("expected JSON object")
    raw = cast(Mapping[object, object], value)
    # Before the key check, which reads every key.
    if max_items is not None and len(raw) > max_items:
        raise ValueError(f"expected at most {max_items} entries")
    if not all(isinstance(k, str) for k in raw):
        raise ValueError("expected JSON object")
    return cast(Payload, value)


def _count(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative slot count")
    if value > MAX_WIRE_SLOTS:
        raise ValueError(f"slot count must be <= {MAX_WIRE_SLOTS}")
    return value


def _positive_int(value: object) -> int:
    if type(value) is not int or not 1 <= value <= MAX_WIRE_INT:
        raise ValueError("expected positive integer")
    return value


def _flag(value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError("expected boolean")
    return value


def _seconds(value: object) -> float:
    if (
        not isinstance(value, (float, int))
        or isinstance(value, bool)
        # Before isfinite, which overflows on a huge int.
        or not 0 <= value <= MAX_WIRE_INT
        or not math.isfinite(value)
    ):
        raise ValueError("invalid duration")
    return float(value)


def _positive_seconds(value: object) -> float:
    sec = _seconds(value)
    if sec <= 0:
        raise ValueError("duration must be > 0")
    if sec > MAX_TIMEOUT_S:
        raise ValueError(f"duration must be <= {MAX_TIMEOUT_S}")
    return sec


def _token(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError("invalid auth token")
    if len(value) > MAX_TOKEN_CHARS:
        raise ValueError("auth token is too long")
    return value


def _nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"expected non-empty {name}")
    if len(value) > MAX_NAME_CHARS:
        raise ValueError(f"{name} must be at most {MAX_NAME_CHARS} characters")
    return value


_HILL_COUNTERS = (
    "min_slots",
    "max_slots",
    "active_slots",
    "stall_pause_threshold",
    "consecutive_stalls",
    "recent_improvements",
    "infra_error_pause_threshold",
    "consecutive_infra_errors",
    "infra_error_count",
    "backpressure_count",
    "backpressure_streak",
)


def _increment(counter: int) -> int:
    """Stop at the largest value that ``load_state`` accepts."""
    return min(MAX_WIRE_INT, counter + 1)


def _check_hill(hill: HillSpec) -> HillSpec:
    """``HillSpec`` sets no upper limits. A slot of a hill with a longer id cannot be released."""
    _nonempty_str(hill.hill_id, "hill_id")
    for name in _HILL_COUNTERS:
        if getattr(hill, name) > MAX_WIRE_INT:
            raise ValueError(f"{name} must be <= {MAX_WIRE_INT}")
    return hill


@dataclass(frozen=True)
class RouterHeadroomSnapshot:
    """Parsed router capacity and instantaneous inflight counts.

    ``frontier_limit`` is already net of ``safety_margin``.
    """

    frontier_limit: int
    frontier_inflight: int
    oss_limit: int
    oss_inflight: int

    @property
    def raw_headroom(self) -> PoolHeadroom:
        return PoolHeadroom(
            max(0, self.frontier_limit - self.frontier_inflight),
            max(0, self.oss_limit - self.oss_inflight),
        )


def parse_router_snapshot(payload: Payload, *, safety_margin: int = 0) -> RouterHeadroomSnapshot:
    """Parse router ``/status`` payload into capacity and inflight totals.

    Matches live ``swarm_router_v2.py`` ``/status`` keys:
      - ``pool_limits`` / ``pool_inflight``: provider concurrency limits and
        instantaneous HTTP inflight counts (live router mirrors ``oss-<name>``
        keys here as well as under ``oss_backends``).
      - ``oss_backends[name]``: per-backend ``limit``, ``inflight``, and
        ``cooldown_s`` (backends with ``cooldown_s > 0`` are excluded).

    Optional fallback keys supported for simplified probes/fixtures:
      - ``oss_limits`` / ``oss_inflight`` when ``oss_backends`` omits them.
      - ``oss_backends[name].healthy`` (bool, defaults to ``True``).

    ``safety_margin`` reserves frontier slots from ``frontier_limit``.
    """
    data = _mapping(payload)
    limits = _mapping(data.get("pool_limits", {}), max_items=MAX_ROUTER_POOLS)
    busy = _mapping(data.get("pool_inflight", {}), max_items=MAX_ROUTER_POOLS)
    backends = _mapping(data.get("oss_backends", {}), max_items=MAX_ROUTER_POOLS)
    caps = _mapping(data.get("oss_limits", {}), max_items=MAX_ROUTER_POOLS)
    used = _mapping(data.get("oss_inflight", {}), max_items=MAX_ROUTER_POOLS)
    frontier_limit_raw = 0
    frontier_free_raw = 0
    for name, limit in limits.items():
        cap = _count(limit)
        active = _count(busy.get(name, 0))
        # The live router mirrors OSS counters here as well as in oss_backends.
        if not name.startswith("oss-"):
            frontier_limit_raw += cap
            frontier_free_raw += max(0, cap - active)
    margin = _count(safety_margin)
    frontier_limit = max(0, frontier_limit_raw - margin)
    frontier_free = max(0, frontier_free_raw - margin)
    frontier_inflight = frontier_limit - frontier_free

    oss_limit = 0
    oss_free = 0
    for name in backends.keys() | caps.keys():
        row = _mapping(backends.get(name, {}))
        key = "oss-" + name
        cap = _count(row.get("limit", caps.get(name, limits.get(key, 0))))
        active = _count(row.get("inflight", used.get(name, busy.get(key, 0))))
        if _seconds(row.get("cooldown_s", 0)) == 0 and _flag(row.get("healthy", True)):
            oss_limit += cap
            oss_free += max(0, cap - active)
    oss_inflight = oss_limit - oss_free
    return RouterHeadroomSnapshot(
        frontier_limit=frontier_limit,
        frontier_inflight=frontier_inflight,
        oss_limit=oss_limit,
        oss_inflight=oss_inflight,
    )


def parse_router_headroom(payload: Payload, *, safety_margin: int = 0) -> PoolHeadroom:
    """Parse router ``/status`` into raw instantaneous ``PoolHeadroom``.

    ``safety_margin`` applies to ``frontier_slots``. Note that router
    ``inflight`` counts instantaneous HTTP requests rather than running
    rollouts; use :func:`adjust_headroom_for_active_rollouts` (which
    :class:`PortfolioSupervisor` applies automatically when probing via
    :class:`RouterHeadroomProbe`) to prevent over-admission while rollouts
    execute tools or witness verification.
    """
    return parse_router_snapshot(payload, safety_margin=safety_margin).raw_headroom


def adjust_headroom_for_active_rollouts(
    snapshot: RouterHeadroomSnapshot,
    *,
    frontier_active: int = 0,
    oss_active: int = 0,
    any_active: int = 0,
    assume_exclusive_router: bool = False,
) -> PoolHeadroom:
    """Compute remaining inference headroom accounting for tracked running rollouts.

    Router ``inflight`` reflects instantaneous LLM HTTP calls, so rollouts in
    tool execution or witness verification read as 0. By default
    (``assume_exclusive_router=False``), router inflight requests may belong to
    unrelated clients sharing the router, so this uses the conservative
    non-overlapping bound ``limit - router_inflight - tracked`` per tier and
    deducts ``"any"`` tracked rollouts from remaining OSS then frontier
    headroom (matching Layer-0 ``allocate_portfolio``). Pass
    ``assume_exclusive_router=True`` only when this supervisor is the sole
    client of the router and ``limit - max(router_inflight, tracked)`` is safe.
    """
    f_active = _count(frontier_active)
    o_active = _count(oss_active)
    a_active = _count(any_active)
    exclusive = _flag(assume_exclusive_router)

    if exclusive:
        rem_frontier = max(0, snapshot.frontier_limit - max(snapshot.frontier_inflight, f_active))
        rem_oss = max(0, snapshot.oss_limit - max(snapshot.oss_inflight, o_active))
        unattributed_inflight = max(0, snapshot.frontier_inflight - f_active) + max(
            0, snapshot.oss_inflight - o_active
        )
        extra_any = max(0, a_active - unattributed_inflight)
    else:
        rem_frontier = max(0, snapshot.frontier_limit - snapshot.frontier_inflight - f_active)
        rem_oss = max(0, snapshot.oss_limit - snapshot.oss_inflight - o_active)
        extra_any = a_active

    oss_deduct = min(rem_oss, extra_any)
    rem_oss -= oss_deduct
    rem_frontier = max(0, rem_frontier - (extra_any - oss_deduct))
    return PoolHeadroom(rem_frontier, rem_oss)


def _url(url: str) -> str:
    if len(url) > MAX_URL_CHARS:
        raise ValueError("URL is too long")
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or parts.port == 0
        or any(c.isspace() or ord(c) < 32 for c in url)
        or "\\" in url
    ):
        raise ValueError("invalid HTTP(S) URL")
    return url


def _fetch(
    url: str,
    timeout: float,
    *,
    headers: Mapping[str, str] | None = None,
) -> Payload:
    timeout = _positive_seconds(timeout)
    deadline = time.monotonic() + timeout
    request = Request(_url(url), headers=dict(headers) if headers else {})
    chunks: list[bytes] = []
    total = 0
    connections = Connections()
    opener = connections.opener()
    with connections.cut_after(timeout), opener.open(request, timeout=timeout) as response:
        read_chunk: Callable[[int], bytes] = getattr(response, "read1", response.read)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"read deadline exceeded for {url}")
            fp = getattr(response, "fp", None)
            if fp is not None:
                raw_stream = getattr(fp, "raw", None)
                raw_sock = getattr(raw_stream, "_sock", None)
                if isinstance(raw_sock, socket.socket):
                    raw_sock.settimeout(remaining)
            to_read = min(_READ_CHUNK_BYTES, MAX_STATE_BYTES + 1 - total)
            chunk = read_chunk(to_read)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_STATE_BYTES:
                raise ValueError("response too large")
            chunks.append(chunk)
        # A cut connection reads like a normal end of body.
        if time.monotonic() >= deadline:
            raise TimeoutError(f"read deadline exceeded for {url}")
    return _mapping(loads_json(b"".join(chunks)))


class RouterHeadroomProbe:
    def __init__(
        self,
        status_url: str,
        timeout_s: float = 5.0,
        fallback_headroom: PoolHeadroom = _NO_ROOM,
        fetcher: Callable[[str, float], Payload] | None = None,
        *,
        safety_margin: int = 0,
        bearer_token: str | None = None,
    ):
        self.url = _url(status_url)
        self.timeout = _positive_seconds(timeout_s)
        self.fallback = fallback_headroom
        token = _token(bearer_token)
        self.fetcher: Callable[[str, float], Payload]
        if fetcher is not None:
            self.fetcher = fetcher
        else:
            headers = {"Authorization": f"Bearer {token}"} if token else None
            self.fetcher = lambda u, t: _fetch(u, t, headers=headers)
        self.margin = _count(safety_margin)
        self.last_error: str | None = None

    def probe_snapshot(self) -> RouterHeadroomSnapshot | None:
        try:
            snapshot = parse_router_snapshot(
                self.fetcher(self.url, self.timeout), safety_margin=self.margin
            )
        except Exception as exc:
            self.last_error = repr(exc)[:MAX_ERROR_CHARS]
            return None
        self.last_error = None
        return snapshot

    def probe(self) -> PoolHeadroom:
        snapshot = self.probe_snapshot()
        return self.fallback if snapshot is None else snapshot.raw_headroom

    __call__ = probe


class _ProbeRun:
    __slots__ = ("done", "error", "result", "slot_released", "snap")

    def __init__(self, snap: WorkerSnapshot) -> None:
        self.snap = snap
        self.done = Event()
        self.result: Payload | None = None
        self.error: BaseException | None = None
        self.slot_released = False


class WorkerHealthPoller:
    """Poll worker health on isolated daemon threads with bounded active concurrency.

    At most one daemon thread exists per in-flight worker at any time. Timed-out
    probes release their active concurrency permit for subsequent polls while
    remaining marked in-flight until they unwind, so hung workers can never
    starve healthy workers (even when ``max_workers == 1``) and late results
    never write to the registry.
    """

    def __init__(
        self,
        registry: WorkerRegistry,
        probe: Callable[[WorkerRecord], Payload] | None = None,
        *,
        worker_token: str | None = None,
        timeout_s: float = 2.0,
        max_workers: int = 8,
    ):
        self.registry = registry
        self.timeout = _positive_seconds(timeout_s)
        self.max_workers = _positive_int(max_workers)
        if self.max_workers > MAX_POLL_WORKERS:
            raise ValueError(f"max_workers must be <= {MAX_POLL_WORKERS}")
        token = _token(worker_token)
        headers = {"X-Swarmlab-Worker-Token": token} if token else None
        self.probe: Callable[[WorkerRecord], Payload] = probe or (
            lambda w: _fetch(w.url.rstrip("/") + "/v1/health", self.timeout, headers=headers)
        )
        self._slots_sem = BoundedSemaphore(self.max_workers)
        self._in_flight_workers: dict[str, _ProbeRun] = {}
        self._closed = False
        self._cursor = 0
        self._state_lock = Lock()
        self.lock = Lock()

    def close(self) -> None:
        with self._state_lock:
            self._closed = True

    def _release_slot_once(self, run: _ProbeRun) -> None:
        with self._state_lock:
            if run.slot_released:
                return
            run.slot_released = True
        self._slots_sem.release()

    def _run_probe(self, run: _ProbeRun) -> None:
        wid = run.snap.record.worker_id
        try:
            run.result = self.probe(run.snap.record)
        except BaseException as exc:
            run.error = exc
        finally:
            with self._state_lock:
                if self._in_flight_workers.get(wid) is run:
                    del self._in_flight_workers[wid]
            run.done.set()
            self._release_slot_once(run)

    def _update(self, snap: WorkerSnapshot, data: Payload, now: float | None) -> bool:
        w = snap.record
        if not data or not _flag(data.get("ok", True)):
            return False

        cap: int | None = None
        if "max_slots" in data:
            cap = _count(data["max_slots"])
        elif "max_sessions" in data:
            cap = _count(data["max_sessions"])

        raw_active: int | None = None
        if "active_slots" in data:
            raw_active = _count(data["active_slots"])
        elif "active_sessions" in data:
            raw_active = _count(data["active_sessions"])

        witness_only: bool | None = None
        if "witness_only" in data:
            witness_only = _flag(data["witness_only"])
        elif "exclusive_verify" in data:
            witness_only = _flag(data["exclusive_verify"])

        draining: bool | None = None
        if "draining" in data:
            draining = _flag(data["draining"])

        daemon_id: str | None = None
        if "daemon_id" in data and data["daemon_id"] is not None:
            daemon_id = _nonempty_str(data["daemon_id"], "daemon_id")

        # Reserve legacy (0, False) defaults strictly for payloads omitting host_pressure;
        # explicit null or contradictory/malformed payloads raise ValueError before heartbeat.
        pressure_bps, pressure_saturated = (
            parse_host_pressure(data["host_pressure"]) if "host_pressure" in data else (0, False)
        )

        # Malformed build_sha degrades to None and must never fail worker liveness.
        try:
            build_sha = parse_worker_build_sha(data)
        except ValueError:
            build_sha = None

        # Absent or malformed capacity means no oversubscription, never a guess.
        try:
            hibernation = parse_hibernation_v1(data)
        except ValueError as exc:
            logging.getLogger(__name__).warning(
                "ignoring hibernation_v1 from worker_id=%s: %s", w.worker_id, exc
            )
            hibernation = None

        try:
            return self.registry.heartbeat(
                w.worker_id,
                active_slots=raw_active,
                max_slots=cap,
                draining=draining,
                witness_only=witness_only,
                daemon_id=daemon_id,
                pressure_bps=pressure_bps,
                pressure_saturated=pressure_saturated,
                build_sha=build_sha,
                hibernation=hibernation,
                expected_epoch=snap.epoch,
                clamp_active=True,
                now=now,
            )
        except ValueError:
            return False

    def poll(self, now: float | None = None) -> int:
        with self.lock:
            with self._state_lock:
                if self._closed:
                    return 0
            snapshots = self.registry.snapshot()
            if not snapshots:
                return 0
            start = self._cursor % len(snapshots)
            self._cursor += 1
            ordered = snapshots[start:] + snapshots[:start]

            deadline = time.monotonic() + self.timeout
            wave: list[_ProbeRun] = []
            try:
                for snap in ordered:
                    wid = snap.record.worker_id
                    with self._state_lock:
                        if self._closed:
                            break
                        if wid in self._in_flight_workers:
                            continue
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not self._slots_sem.acquire(timeout=remaining):
                        break

                    run = _ProbeRun(snap)
                    with self._state_lock:
                        if self._closed or wid in self._in_flight_workers:
                            skip = True
                        else:
                            self._in_flight_workers[wid] = run
                            skip = False
                    if skip:
                        self._release_slot_once(run)
                        continue

                    thread = Thread(
                        target=self._run_probe,
                        args=(run,),
                        name=f"swarmlab-health-probe-{wid}",
                        daemon=True,
                    )
                    try:
                        thread.start()
                    except BaseException:
                        with self._state_lock:
                            if self._in_flight_workers.get(wid) is run:
                                del self._in_flight_workers[wid]
                        self._release_slot_once(run)
                        raise
                    wave.append(run)

                for run in wave:
                    remaining = deadline - time.monotonic()
                    if remaining > 0 and not run.done.is_set():
                        run.done.wait(remaining)
            except BaseException:
                for run in wave:
                    if not run.done.is_set():
                        self._release_slot_once(run)
                raise

            updated = 0
            for run in wave:
                if not run.done.is_set():
                    # Release the active concurrency slot so future waves are never
                    # starved, while keeping wid in _in_flight_workers until the
                    # daemon thread unwinds.
                    self._release_slot_once(run)
                    continue
                if run.error is not None or run.result is None:
                    continue
                try:
                    updated += self._update(run.snap, _mapping(run.result), now)
                except Exception:
                    # A bad response or failed probe must not refresh the worker TTL.
                    continue
            return updated


@dataclass(frozen=True)
class DispatchedSlot:
    """One dispatched slot tagged with the worker registration epoch and dispatch id."""

    hill_id: str
    worker_id: str
    url: str
    worker_epoch: int | None = None
    dispatch_id: str | None = None


@dataclass(frozen=True)
class SupervisorTickResult:
    plan: AllocationPlan
    dispatched: tuple[Dispatch, ...]
    dispatch_errors: tuple[str, ...]
    headroom: PoolHeadroom
    healthy_workers: int
    timestamp_s: float
    dispatched_slots: tuple[DispatchedSlot, ...] = ()


def _longest(values: Iterable[str]) -> str:
    """The value that takes the most bytes as JSON."""
    return max(values, key=lambda value: len(json.dumps(value)), default="")


def _split_room(
    plan: AllocationPlan, hills: Mapping[str, HillSpec], headroom: PoolHeadroom, room: int
) -> PoolHeadroom:
    """Share ``room`` between the tiers by what ``plan`` gave each hill.

    Like the allocator, this serves minimums in score order, then the rest in proportion to
    score. A tier without demand gets nothing.
    """
    ranked = sorted(
        (-Fraction(hill.score_numerator, hill.score_denominator), hill_id)
        for hill_id, hill in hills.items()
        if plan.slots_by_hill[hill_id]
    )
    taken: Counter[str] = Counter()
    left = room
    queue: list[tuple[Fraction, str, int]] = []
    unmet: dict[str, int] = {}
    for rank, hill_id in ranked:
        hill = hills[hill_id]
        first = min(plan.slots_by_hill[hill_id], hill.remaining_min_slots, left)
        taken[hill.inference_tier] += first
        left -= first
        unmet[hill_id] = plan.slots_by_hill[hill_id] - first
        if unmet[hill_id]:
            queue.append((rank, hill_id, 1))
    heapify(queue)
    while left and queue:
        rank, hill_id, share = heappop(queue)
        taken[hills[hill_id].inference_tier] += 1
        left -= 1
        unmet[hill_id] -= 1
        if unmet[hill_id]:
            heappush(queue, (rank * share / (share + 1), hill_id, share + 1))
    oss = min(headroom.oss_slots, taken["oss"] + taken["any"])
    return PoolHeadroom(room - left - oss, oss)


class PortfolioSupervisor:
    def __init__(
        self,
        registry: WorkerRegistry,
        dispatcher: Callable[[str, str, str], object],
        *,
        health_poller: WorkerHealthPoller | None = None,
        headroom_probe: Callable[[], PoolHeadroom] | None = None,
        worker_ttl_s: float = 60.0,
    ):
        self.registry = registry
        self.dispatcher = dispatcher
        self.poller = health_poller
        self.probe = headroom_probe
        self.worker_ttl_s = _seconds(worker_ttl_s)
        self._lock = Lock()
        self._ticks = Lock()
        self._hills: dict[str, HillSpec] = {}
        self._credit: dict[str, int] = {}
        self._pending_credit: set[str] = set()
        self._slots: Counter[tuple[str, str, int | None]] = Counter()
        self._reservations: dict[str, tuple[str, str, int | None]] = {}
        self._tick_seq = 0
        self._dispatch_seq = 0
        self._worker_identities: dict[str, tuple[int | None, str]] = {}
        # Size of the ``extra`` keys in the last state saved or loaded.
        self._extra_bytes = 0

    def register_hill(self, hill: HillSpec) -> None:
        _check_hill(hill)
        with self._lock:
            if hill.hill_id in self._hills or hill.active_slots:
                raise ValueError("expected new idle hill")
            if len(self._hills) >= MAX_HILLS:
                raise ValueError(f"at most {MAX_HILLS} hills")
            self._hills[hill.hill_id] = hill

    def remove_hill(self, hill_id: str) -> bool:
        with self._lock:
            if hill_id not in self._hills:
                return False
            if self._hills[hill_id].active_slots:
                raise ValueError("hill still active")
            del self._hills[hill_id]
            self._credit.pop(hill_id, None)
            self._pending_credit.discard(hill_id)
            return True

    def pause_hill(self, hill_id: str) -> None:
        with self._lock:
            self._hills[hill_id] = _replace(self._hills[hill_id], paused=True)

    def resume_hill(self, hill_id: str) -> None:
        with self._lock:
            self._hills[hill_id] = _replace(
                self._hills[hill_id], paused=False, consecutive_stalls=0, consecutive_infra_errors=0
            )

    def get_hill(self, hill_id: str) -> HillSpec:
        with self._lock:
            return self._hills[hill_id]

    def list_hills(self) -> list[HillSpec]:
        with self._lock:
            return [self._hills[k] for k in sorted(self._hills)]

    def active_reservations(self) -> dict[str, tuple[str, str, int | None]]:
        """Return a snapshot mapping active ``dispatch_id`` to ``(hill_id, worker_id, epoch)``."""
        with self._lock:
            return dict(self._reservations)

    def clear_reservations(self) -> int:
        """Drop all tracked slot reservations and reset ``active_slots`` to 0 across all hills.

        Preserves stalls, improvements, manual pause, infra error streaks,
        totals and stderr history. Intended for startup recovery
        after ``load_state`` when a new daemon process owns zero live children.
        """
        with self._lock:
            cleared = sum(self._slots.values())
            self._slots.clear()
            self._reservations.clear()
            self._worker_identities.clear()
            for hid, hill in list(self._hills.items()):
                if hill.active_slots:
                    self._hills[hid] = _replace(hill, active_slots=0)
            return cleared

    def reconcile_hills(self, desired_hills: Sequence[HillSpec]) -> None:
        """Reconcile hills to match ``desired_hills`` while preserving runtime progress.

        Requires all active reservations to be cleared first (e.g. startup after
        ``clear_reservations()``). Static policy config is taken from
        ``desired_hills``; runtime progress (``consecutive_stalls``,
        ``recent_improvements``, manual pause, infra error streaks, totals
        and stderr history) is carried over
        for hills still present; hills absent from ``desired_hills`` are dropped.
        """
        if len(desired_hills) > MAX_HILLS:
            raise ValueError(f"at most {MAX_HILLS} hills")
        for desired in desired_hills:
            _check_hill(desired)
        with self._lock:
            if self._slots or self._reservations:
                raise ValueError("cannot reconcile hills while reservations are active")
            reconciled: dict[str, HillSpec] = {}
            for desired in desired_hills:
                if desired.hill_id in reconciled:
                    raise ValueError(f"duplicate hill_id in reconcile_hills: {desired.hill_id!r}")
                if desired.active_slots:
                    raise ValueError(f"desired hill {desired.hill_id!r} must have active_slots=0")
                prev = self._hills.get(desired.hill_id)
                if prev is not None:
                    reconciled[desired.hill_id] = _replace(
                        desired,
                        consecutive_stalls=prev.consecutive_stalls,
                        consecutive_infra_errors=prev.consecutive_infra_errors,
                        infra_error_count=prev.infra_error_count,
                        backpressure_count=prev.backpressure_count,
                        backpressure_streak=prev.backpressure_streak,
                        backpressure_reason=prev.backpressure_reason,
                        recent_stderr_tails=prev.recent_stderr_tails,
                        recent_improvements=prev.recent_improvements,
                        paused=prev.paused,
                        active_slots=0,
                    )
                else:
                    reconciled[desired.hill_id] = desired
            self._hills = reconciled
            self._pending_credit.intersection_update(reconciled)
            self._credit = {h: self._credit.get(h, 0) for h in reconciled}

    def list_reservations(self) -> tuple[DispatchedSlot, ...]:
        """Return a snapshot of all currently active slot reservations."""
        with self._lock:
            items = sorted(self._reservations.items(), key=lambda kv: kv[0])
            result: list[DispatchedSlot] = []
            for did, (rh, rw, rep) in items:
                rec = self.registry.get(rw)
                url = rec.url if rec is not None else ""
                result.append(
                    DispatchedSlot(
                        hill_id=rh,
                        worker_id=rw,
                        url=url,
                        worker_epoch=rep,
                        dispatch_id=did,
                    )
                )
            return tuple(result)

    def _find_reservation_locked(
        self,
        h: str,
        w: str | None,
        *,
        worker_epoch: int | None = None,
        dispatch_id: str | None = None,
    ) -> tuple[str, tuple[str, str, int | None]] | None:
        if dispatch_id is not None:
            rec = self._reservations.get(dispatch_id)
            if rec is None:
                return None
            rh, rw, rep = rec
            if rh != h:
                return None
            if w is not None and rw != w:
                return None
            if worker_epoch is not None and rep != worker_epoch:
                return None
            return dispatch_id, (rh, rw, rep)
        for did, (rh, rw, rep) in self._reservations.items():
            if rh == h and (w is None or rw == w) and (worker_epoch is None or rep == worker_epoch):
                return did, (rh, rw, rep)
        return None

    def _consume_reservation_locked(self, matched_id: str) -> None:
        key = self._reservations.pop(matched_id)
        self._slots[key] -= 1
        if self._slots[key] <= 0:
            del self._slots[key]
        hill = self._hills.get(key[0])
        if hill is not None:
            self._hills[key[0]] = _replace(hill, active_slots=max(0, hill.active_slots - 1))
        worker_name = key[1]
        if not any(worker == worker_name for (_, worker, _) in self._slots):
            self._worker_identities.pop(worker_name, None)

    def _release_stale_worker_epochs_locked(self, worker_id: str, current_epoch: int | None) -> int:
        keys = [
            (h, w, e)
            for (h, w, e) in self._slots
            if w == worker_id and (current_epoch is None or e != current_epoch)
        ]
        released = 0
        for h, w, e in keys:
            count = self._slots.pop((h, w, e))
            released += count
            hill = self._hills[h]
            self._hills[h] = _replace(hill, active_slots=max(0, hill.active_slots - count))
        stale_ids = [
            did
            for did, (_, rw, rep) in self._reservations.items()
            if rw == worker_id and (current_epoch is None or rep != current_epoch)
        ]
        for did in stale_ids:
            del self._reservations[did]
        if not any(worker == worker_id for (_, worker, _) in self._slots):
            self._worker_identities.pop(worker_id, None)
        return released

    def _release(
        self,
        h: str,
        w: str | None,
        *,
        worker_epoch: int | None = None,
        dispatch_id: str | None = None,
    ) -> bool:
        found = self._find_reservation_locked(
            h,
            w,
            worker_epoch=worker_epoch,
            dispatch_id=dispatch_id,
        )
        if found is None:
            return False
        self._consume_reservation_locked(found[0])
        return True

    def _release_worker_locked(self, worker_id: str) -> int:
        keys = [(h, w, e) for (h, w, e) in self._slots if w == worker_id]
        released = 0
        for h, w, e in keys:
            count = self._slots.pop((h, w, e))
            released += count
            hill = self._hills[h]
            self._hills[h] = _replace(hill, active_slots=max(0, hill.active_slots - count))
        stale_ids = [did for did, (_, rw, _) in self._reservations.items() if rw == worker_id]
        for did in stale_ids:
            del self._reservations[did]
        self._worker_identities.pop(worker_id, None)
        return released

    def release_slot(
        self,
        hill_id: str,
        *,
        worker_id: str | None = None,
        worker_epoch: int | None = None,
        dispatch_id: str | None = None,
    ) -> bool:
        """Release one tracked slot reservation without mutating stall/improvement stats."""
        _nonempty_str(hill_id, "hill_id")
        if worker_id is not None:
            _nonempty_str(worker_id, "worker_id")
        if worker_epoch is not None:
            _positive_int(worker_epoch)
        if dispatch_id is not None:
            _nonempty_str(dispatch_id, "dispatch_id")
        with self._lock:
            if hill_id not in self._hills:
                raise KeyError(hill_id)
            return self._release(
                hill_id,
                worker_id,
                worker_epoch=worker_epoch,
                dispatch_id=dispatch_id,
            )

    def release_worker(self, worker_id: str) -> int:
        """Reclaim all supervisor-tracked slots reserved on ``worker_id``."""
        _nonempty_str(worker_id, "worker_id")
        with self._lock:
            return self._release_worker_locked(worker_id)

    def _record_infra_error_locked(self, hill_id: str, tail: str) -> None:
        """Count a failed episode or launch. With ``infra_error_pause_threshold=0`` errors
        have no pause of their own, so they count as stalls: no hill restarts forever."""
        hill = self._hills.get(hill_id)
        if hill is not None:
            as_stall = hill.infra_error_pause_threshold == 0
            self._hills[hill_id] = _replace(
                hill,
                consecutive_stalls=_increment(hill.consecutive_stalls)
                if as_stall
                else hill.consecutive_stalls,
                consecutive_infra_errors=_increment(hill.consecutive_infra_errors),
                infra_error_count=_increment(hill.infra_error_count),
                recent_stderr_tails=(*hill.recent_stderr_tails, tail),
            )

    def record_episode_outcome(
        self,
        hill_id: str,
        *,
        improved: bool,
        errored: bool = False,
        backpressure: bool = False,
        stderr_tail: str = "",
        worker_id: str | None = None,
        worker_epoch: int | None = None,
        dispatch_id: str | None = None,
        release_slot: bool = True,
    ) -> bool:
        """Record an episode outcome and optionally consume its active slot reservation.

        When a reservation identity (``dispatch_id`` or ``worker_epoch``) is supplied,
        the matching active reservation is atomically verified and consumed FIRST
        under lock. If no matching reservation exists (stale epoch, unknown worker,
        or duplicate completion of an already-consumed ``dispatch_id``), hill
        stall/improvement stats are NOT mutated and ``False`` is returned.
        """
        _flag(improved)
        _flag(errored)
        _flag(backpressure)
        if not isinstance(stderr_tail, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("stderr_tail must be a str")
        # Kept in the state file, where a long one could block every later save.
        stderr_tail = stderr_tail.strip()[-MAX_STDERR_TAIL_CHARS:]
        _flag(release_slot)
        if worker_id is not None:
            _nonempty_str(worker_id, "worker_id")
        if worker_epoch is not None:
            _positive_int(worker_epoch)
        if dispatch_id is not None:
            _nonempty_str(dispatch_id, "dispatch_id")
        has_identity = dispatch_id is not None or worker_epoch is not None
        if has_identity and not release_slot:
            raise ValueError("release_slot must be True when a reservation identity is supplied")
        with self._lock:
            if hill_id not in self._hills:
                raise KeyError(hill_id)
            if has_identity:
                found = self._find_reservation_locked(
                    hill_id,
                    worker_id,
                    worker_epoch=worker_epoch,
                    dispatch_id=dispatch_id,
                )
                if found is None:
                    return False
                matched_id, (_, rw, rep) = found
                if rep is not None:
                    current_epoch = self.registry.epoch(rw)
                    if current_epoch is None or current_epoch != rep:
                        self._release_stale_worker_epochs_locked(rw, current_epoch)
                        return False
                self._consume_reservation_locked(matched_id)
            hill = self._hills[hill_id]
            if not backpressure and hill.backpressure_streak:
                hill = _replace(hill, backpressure_streak=0)
                self._hills[hill_id] = hill
            if backpressure:
                # Neutral: neither a stall nor a breaker strike, but visible to operators.
                self._hills[hill_id] = _replace(
                    hill,
                    backpressure_count=_increment(hill.backpressure_count),
                    backpressure_streak=_increment(hill.backpressure_streak),
                    backpressure_reason=stderr_tail,
                )
            elif errored:
                self._record_infra_error_locked(hill_id, stderr_tail)
            else:
                self._hills[hill_id] = _replace(
                    hill,
                    consecutive_infra_errors=hill.consecutive_infra_errors
                    if hill.circuit_open
                    else 0,
                    consecutive_stalls=0 if improved else _increment(hill.consecutive_stalls),
                    recent_improvements=max(
                        0, min(16, hill.recent_improvements + (1 if improved else -1))
                    ),
                )
            if release_slot and not has_identity:
                self._release(hill_id, worker_id, worker_epoch=None, dispatch_id=None)
            return True

    def _reclaim_stale_workers_locked(self, by_id: Mapping[str, WorkerSnapshot]) -> None:
        reserved_workers = {w for (_, w, _) in self._slots}
        for wid in reserved_workers:
            snap = by_id.get(wid)
            if snap is None or not snap.capability.healthy:
                self._release_worker_locked(wid)
                continue
            current_daemon = snap.record.metadata.get("daemon_id", "")
            prior = self._worker_identities.get(wid)
            if prior is None:
                self._worker_identities[wid] = (snap.epoch, current_daemon)
                continue
            prior_epoch, prior_daemon = prior
            if (prior_epoch is not None and snap.epoch != prior_epoch) or (
                prior_daemon and current_daemon != prior_daemon
            ):
                self._release_worker_locked(wid)
            elif prior_epoch is None or (not prior_daemon and current_daemon):
                self._worker_identities[wid] = (snap.epoch, current_daemon)

    def _tracked_rollouts_by_tier_locked(self) -> tuple[int, int, int]:
        frontier = 0
        oss = 0
        any_tier = 0
        for hill in self._hills.values():
            if hill.inference_tier == "frontier":
                frontier += hill.active_slots
            elif hill.inference_tier == "oss":
                oss += hill.active_slots
            else:
                any_tier += hill.active_slots
        return frontier, oss, any_tier

    def _room_locked(self, snapshots: Sequence[WorkerSnapshot]) -> int:
        """How many more reservations the state file is sure to hold.

        Each one is charged the longest names and all the rows it could add. That is too much
        for most, so later ticks can use what is left over.
        """
        hill = _longest(self._hills)
        worker = _longest(s.record.worker_id for s in snapshots)
        daemon = _longest(s.record.metadata.get("daemon_id", "") for s in snapshots)
        epoch = max((s.epoch for s in snapshots), default=0)
        last_id = f"d-{self._tick_seq + 1}-{self._dispatch_seq + MAX_TRACKED_SLOTS}"
        # The brackets around the rows stand in for separators and growing slot counts.
        rows = [
            [last_id, hill, worker, epoch],
            [hill, worker, MAX_TRACKED_SLOTS, epoch],
            {worker: daemon},
            {worker: epoch},
        ]
        used = (
            len(json.dumps(self._state_locked(diagnostics=False, reserve_credit=True)))
            + self._extra_bytes
        )
        free = MAX_STATE_BYTES - STATE_SPARE_BYTES - used
        slots = MAX_TRACKED_SLOTS - sum(self._slots.values())
        return max(0, min(slots, free // len(json.dumps(rows))))

    def _charge_locked(
        self,
        plan: AllocationPlan,
        limits: Sequence[int],
        successes: Counter[str],
    ) -> None:
        """Map interchangeable launches to minimums, then earliest grants per hill.

        This charges the prefix a smaller successful batch would have used,
        independent of worker order after shifts. Never let a wholly failed
        offer accrue a backlog. Hills without an offer still compete.
        """
        offered = Counter(plan.credit_grants)
        served: Counter[str] = Counter()
        for k, n in offered.items():
            minimum = plan.slots_by_hill[k] - n
            served[k] = max(0, successes[k] - minimum)

        # Collect successful indices once, not once per group.
        owner = {k: i for i, group in enumerate(plan.credit_groups) for k in group}
        indices: list[list[int]] = [[] for _ in plan.credit_groups]
        left = served.copy()
        for index, k in enumerate(plan.credit_grants):
            if k in owner and left[k]:
                indices[owner[k]].append(index)
                left[k] -= 1

        for group, limit, wins in zip(plan.credit_groups, limits, indices, strict=True):
            if not wins:
                continue
            eligible = {
                k: v
                for k, v in group.items()
                if (k not in offered or served[k]) and (not plan.slots_by_hill[k] or successes[k])
            }
            weight = sum(eligible.values())
            # Membership only shrinks. Integrate the per-weight entitlement
            # until each hill's cutoff instead of visiting all peers per grant.
            pos = 0
            rate = 0
            scale = CREDIT_UNIT**2
            for k in sorted(eligible, key=plan.credit_until.__getitem__):
                start = pos
                while pos < len(wins) and wins[pos] < plan.credit_until[k]:
                    pos += 1
                # Round the rate up by <1/scale. Even 16384 grants contribute
                # less than one fixed-point unit of error per hill.
                rate += ((pos - start) * CREDIT_UNIT * scale + weight - 1) // weight
                weight -= eligible[k]
                if pos and k in self._pending_credit:
                    due = rate * eligible[k] // scale
                    old = max(-limit, min(limit, self._credit.get(k, 0)))
                    balance = old + due - served[k] * CREDIT_UNIT
                    self._credit[k] = max(-limit, min(limit, balance))

    def tick(
        self,
        now: float | None = None,
        *,
        headroom: PoolHeadroom | RouterHeadroomSnapshot | None = None,
    ) -> SupervisorTickResult:
        """Balance successful dispatch counts, not time spent holding slots.

        A failing launch may cost an empty tick on every retry until the
        circuit opens. Partly overlapping workers can transmit competition:
        a bridge hill can claim a share on either side, not a fixed quota.
        """
        with self._ticks:
            if self.poller:
                self.poller.poll(now)

            router_snapshot: RouterHeadroomSnapshot | None = None
            raw_headroom: PoolHeadroom | None = None
            if headroom is None:
                if isinstance(self.probe, RouterHeadroomProbe):
                    router_snapshot = self.probe.probe_snapshot()
                    if router_snapshot is None:
                        raw_headroom = self.probe.fallback
                elif self.probe is not None:
                    raw_headroom = self.probe()
                else:
                    raw_headroom = _NO_ROOM
            elif isinstance(headroom, RouterHeadroomSnapshot):
                router_snapshot = headroom
            else:
                raw_headroom = headroom

            ts = time.time() if now is None else _seconds(now)
            with self._lock:
                snapshots = self.registry.snapshot(now=ts, ttl_s=self.worker_ttl_s)
                by_id = {s.record.worker_id: s for s in snapshots}
                self._reclaim_stale_workers_locked(by_id)

                if router_snapshot is not None:
                    f_active, o_active, a_active = self._tracked_rollouts_by_tier_locked()
                    effective_headroom = adjust_headroom_for_active_rollouts(
                        router_snapshot,
                        frontier_active=f_active,
                        oss_active=o_active,
                        any_active=a_active,
                    )
                else:
                    assert raw_headroom is not None
                    effective_headroom = raw_headroom

                room = self._room_locked(snapshots)
                # Either tier may use all the room. The total is enforced below.
                effective_headroom = PoolHeadroom(
                    min(room, effective_headroom.frontier_slots),
                    min(room, effective_headroom.oss_slots),
                )

                tracked: Counter[str] = Counter()
                for (_, worker, _), count in self._slots.items():
                    tracked[worker] += count
                workers = [
                    s.capability.with_tracked(tracked[s.record.worker_id]) for s in snapshots
                ]
                plan = allocate_portfolio(
                    self._hills.values(), workers, effective_headroom, credit=self._credit
                )
                if plan.total_allocated > room:
                    effective_headroom = _split_room(plan, self._hills, effective_headroom, room)
                    plan = allocate_portfolio(
                        self._hills.values(), workers, effective_headroom, credit=self._credit
                    )
                # Reserve the batch before dropping the state lock for external calls.
                self._tick_seq += 1
                tick_num = self._tick_seq
                batch: list[DispatchedSlot] = []
                limits = [credit_limit(group, self._hills) for group in plan.credit_groups]
                for h, placements in sorted(plan.assignments.items()):
                    for w, n in sorted(placements.items()):
                        if not n:
                            continue
                        snap = by_id[w]
                        self._slots[h, w, snap.epoch] += n
                        self._worker_identities[w] = (
                            snap.epoch,
                            snap.record.metadata.get("daemon_id", ""),
                        )
                        hill = self._hills[h]
                        self._hills[h] = _replace(hill, active_slots=hill.active_slots + n)
                        for _ in range(n):
                            self._dispatch_seq += 1
                            did = f"d-{tick_num}-{self._dispatch_seq}"
                            self._reservations[did] = (h, w, snap.epoch)
                            batch.append(
                                DispatchedSlot(
                                    h,
                                    w,
                                    snap.record.url,
                                    snap.epoch,
                                    dispatch_id=did,
                                )
                            )

                self._pending_credit = {k for group in plan.credit_groups for k in group}

            sent: list[Dispatch] = []
            sent_slots: list[DispatchedSlot] = []
            errors: list[str] = []
            successes: Counter[str] = Counter()
            processed = 0
            try:
                for item in batch:
                    if item.dispatch_id is None:
                        processed += 1
                        continue
                    with self._lock:
                        reservation = self._reservations.get(item.dispatch_id)
                        hill = self._hills.get(item.hill_id)
                        if (
                            reservation is None
                            or reservation[2] != self.registry.epoch(item.worker_id)
                            or hill is None
                            or hill.is_paused
                        ):
                            if reservation is not None:
                                self._consume_reservation_locked(item.dispatch_id)
                            processed += 1
                            continue
                    try:
                        self.dispatcher(item.hill_id, item.worker_id, item.url)
                    except Exception as exc:
                        tail = repr(exc)[:MAX_ERROR_CHARS]
                        with self._lock:
                            if item.dispatch_id in self._reservations:
                                self._consume_reservation_locked(item.dispatch_id)
                            self._record_infra_error_locked(item.hill_id, tail)
                        errors.append(f"{item.hill_id}/{item.worker_id}: {tail}")
                        processed += 1
                    else:
                        # A dispatcher may release its reservation before returning.
                        with self._lock:
                            if item.dispatch_id in self._reservations:
                                successes[item.hill_id] += 1
                        sent.append((item.hill_id, item.worker_id, item.url))
                        sent_slots.append(item)
                        processed += 1
            finally:
                with self._lock:
                    # Charge the actual batch once, including a successful prefix
                    # before interruption. Never charge a discarded room-split plan.
                    self._charge_locked(plan, limits, successes)
                    self._pending_credit.clear()
                    if processed < len(batch):
                        for pending_item in batch[processed:]:
                            self._release(
                                pending_item.hill_id,
                                pending_item.worker_id,
                                worker_epoch=pending_item.worker_epoch,
                                dispatch_id=pending_item.dispatch_id,
                            )

            return SupervisorTickResult(
                plan,
                tuple(sent),
                tuple(errors),
                effective_headroom,
                sum(w.healthy for w in workers),
                ts,
                dispatched_slots=tuple(sent_slots),
            )

    def _state_locked(
        self, *, diagnostics: bool, reserve_credit: bool = False
    ) -> dict[str, object]:
        hills = self._hills.values()
        if not diagnostics:
            hills = [_replace(h, recent_stderr_tails=(), backpressure_reason="") for h in hills]
        return {
            "version": 1,
            # Charge the longest possible balance before releasing the lock for dispatch.
            "fair_credit": {
                k: -CREDIT_LIMIT if reserve_credit else self._credit.get(k, 0) for k in self._hills
            },
            "hills": [dict(asdict(h), required_tags=sorted(h.required_tags)) for h in hills],
            "slots": [
                [h, w, n, ep]
                for (h, w, ep), n in sorted(
                    self._slots.items(),
                    key=lambda kv: (kv[0][0], kv[0][1], -1 if kv[0][2] is None else kv[0][2]),
                )
            ],
            "reservations": [
                [did, h, w, ep] for did, (h, w, ep) in sorted(self._reservations.items())
            ],
            "worker_daemon_ids": {
                w: daemon_id
                for w, (_, daemon_id) in sorted(self._worker_identities.items())
                if daemon_id
            },
            "worker_epochs": {
                w: epoch
                for w, (epoch, _) in sorted(self._worker_identities.items())
                if epoch is not None
            },
        }

    def admit_extra(
        self,
        extra: Mapping[str, object],
        *,
        previous: Mapping[str, object],
        max_bytes: int,
    ) -> bool:
        """Charge new ``extra`` keys to the state file, or return False if they do not fit.

        Growth over ``previous`` must keep the whole file within ``max_bytes``. An equal size
        only has to be savable, and a smaller one is always accepted. The charge applies at
        once, so that a tick before the next save cannot give the same room to reservations.
        """
        size = len(json.dumps(dict(extra), allow_nan=False))
        before = len(json.dumps(dict(previous), allow_nan=False))
        with self._lock:
            # A save drops the error texts when they do not fit, so they do not count.
            total = (
                len(
                    json.dumps(
                        self._state_locked(
                            diagnostics=False, reserve_credit=bool(self._pending_credit)
                        )
                    )
                )
                + size
            )
            limit = max_bytes if size > before else MAX_STATE_BYTES
            if size >= before and total > limit:
                return False
            self._extra_bytes = size
            return True

    def save_state(
        self,
        path: Path | str,
        *,
        extra: Mapping[str, object] | None = None,
    ) -> Path:
        target = Path(path)
        check_target(target, "state")
        # Keep an owner mode that is stricter than 0600. Never widen it.
        mode = 0o600
        with suppress(FileNotFoundError):
            mode = os.stat(target, follow_symlinks=False).st_mode & 0o600
        extra_map = _mapping({} if extra is None else extra)
        overlap = extra_map.keys() & _STATE_KEYS
        if overlap:
            raise ValueError(f"extra state keys collide with reserved keys: {sorted(overlap)}")
        extra_bytes = len(json.dumps(dict(extra_map), allow_nan=False))
        with self._lock:
            # Even if this save fails, so that the next tick leaves room for it.
            self._extra_bytes = extra_bytes
            state = self._state_locked(diagnostics=True)
        raw = json.dumps({**state, **extra_map}, allow_nan=False).encode("utf-8")
        if len(raw) > MAX_STATE_BYTES:
            # Recovery needs the reservations. Error texts are only for operators.
            logging.getLogger(__name__).warning("state is too large, saving it without error texts")
            with self._lock:
                state = self._state_locked(diagnostics=False)
            raw = json.dumps({**state, **extra_map}, allow_nan=False).encode("utf-8")
        if len(raw) <= MAX_STATE_BYTES:
            # ``extra`` is free-form. Never replace a good file with one that load would refuse.
            loads_json(raw)
        return write_file(target, raw, max_bytes=MAX_STATE_BYTES, what="state", mode=mode)

    def load_state(self, path: Path | str, *, replace: bool = False) -> int:
        _flag(replace)
        source = Path(path)
        with self._ticks:
            raw = read_file(source, max_bytes=MAX_STATE_BYTES, what="state")

            hills: dict[str, HillSpec] = {}
            slots: Counter[tuple[str, str, int | None]] = Counter()
            reservations: dict[str, tuple[str, str, int | None]] = {}
            totals: Counter[str] = Counter()
            identities: dict[str, tuple[int | None, str]] = {}
            try:
                state = _mapping(loads_json(raw))
                if _count(state["version"]) != 1:
                    raise ValueError("state version")
                hill_rows = _array(state["hills"])
                if len(hill_rows) > MAX_HILLS:
                    raise ValueError(f"at most {MAX_HILLS} hills")
                for entry in hill_rows:
                    fields: dict[str, Any] = dict(_mapping(entry))
                    fields["required_tags"] = frozenset(_array(fields["required_tags"]))
                    tails = _array(fields.get("recent_stderr_tails", []))
                    if not all(isinstance(t, str) for t in tails):
                        raise ValueError("invalid stderr tails")
                    fields["recent_stderr_tails"] = tuple(tails)
                    hill = _check_hill(HillSpec(**fields))
                    if hill.hill_id in hills:
                        raise ValueError("duplicate hill")
                    hills[hill.hill_id] = hill
                for row in _array(state["slots"]):
                    parts = _array(row)
                    if len(parts) == 3:
                        h, w, n = parts
                        ep: int | None = None
                    elif len(parts) == 4:
                        h, w, n, raw_ep = parts
                        ep = None if raw_ep is None else _positive_int(raw_ep)
                    else:
                        raise ValueError("invalid reservation")
                    if (
                        not isinstance(h, str)
                        or h not in hills
                        or not isinstance(w, str)
                        or not w
                        or (h, w, ep) in slots
                        or not _count(n)
                    ):
                        raise ValueError("invalid reservation")
                    slots[h, w, ep] = _count(n)
                    totals[h] += _count(n)
                if any(totals[k] != v.active_slots for k, v in hills.items()):
                    raise ValueError("slot mismatch")
                # Before the loop below makes one reservation per counted slot.
                if sum(totals.values()) > MAX_TRACKED_SLOTS:
                    raise ValueError(f"at most {MAX_TRACKED_SLOTS} reserved slots")
                if "reservations" in state:
                    res_counts: Counter[tuple[str, str, int | None]] = Counter()
                    for row in _array(state["reservations"]):
                        parts = _array(row)
                        if len(parts) != 4:
                            raise ValueError("invalid reservation row")
                        did, rh, rw, raw_ep = parts
                        did_str = _nonempty_str(did, "dispatch_id")
                        ep_val = None if raw_ep is None else _positive_int(raw_ep)
                        if (
                            did_str in reservations
                            or not isinstance(rh, str)
                            or rh not in hills
                            or not isinstance(rw, str)
                            or not rw
                        ):
                            raise ValueError("invalid reservation row")
                        reservations[did_str] = (rh, rw, ep_val)
                        res_counts[rh, rw, ep_val] += 1
                    if res_counts != slots:
                        raise ValueError("reservation mismatch")
                else:
                    syn_seq = 0
                    for (h, w, ep), count in sorted(
                        slots.items(),
                        key=lambda kv: (kv[0][0], kv[0][1], -1 if kv[0][2] is None else kv[0][2]),
                    ):
                        for _ in range(count):
                            syn_seq += 1
                            reservations[f"restored-{syn_seq}"] = (h, w, ep)
                raw_ids = state.get("worker_daemon_ids", {})
                parsed_dids: dict[str, str] = {}
                for wid, did in _mapping(raw_ids).items():
                    if not isinstance(did, str) or not did or did != did.strip():
                        raise ValueError("invalid worker_daemon_ids")
                    parsed_dids[wid] = did
                raw_epochs = state.get("worker_epochs", {})
                parsed_epochs: dict[str, int] = {}
                for wid, raw_ep in _mapping(raw_epochs).items():
                    parsed_epochs[wid] = _positive_int(raw_ep)
                for wid in parsed_dids.keys() | parsed_epochs.keys():
                    identities[wid] = (parsed_epochs.get(wid), parsed_dids.get(wid, ""))
                raw_credit = state.get("fair_credit")
                balances: Payload = (
                    cast(Payload, raw_credit) if isinstance(raw_credit, dict) else {}
                )
                credit = {k: valid_credit(balances.get(k)) for k in hills}
                extra = {key: state[key] for key in state.keys() - _STATE_KEYS}
                extra_bytes = len(json.dumps(extra))
            except (
                UnicodeDecodeError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                RecursionError,
            ) as exc:
                raise ValueError("invalid state") from exc

            with self._lock:
                if self._slots:
                    raise ValueError("cannot replace active portfolio")
                if self._hills and not replace:
                    raise ValueError("cannot replace populated portfolio without replace=True")
                self._hills = hills
                self._credit = credit
                self._slots = slots
                self._reservations = reservations
                self._worker_identities = identities
                self._extra_bytes = extra_bytes
                # Advance monotonic counters past any restored d-<tick>-<seq> ids.
                for did_str in reservations:
                    match = _DISPATCH_ID_RE.fullmatch(did_str)
                    if match is not None:
                        self._tick_seq = max(self._tick_seq, int(match[1]))
                        self._dispatch_seq = max(self._dispatch_seq, int(match[2]))
            return len(hills)


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("expected array")
    return cast(list[object], value)
