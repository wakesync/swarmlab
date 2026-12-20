"""Tick-driven portfolio supervision. Dispatchers enqueue work and return promptly."""

import json
import math
import os
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from threading import Lock
from typing import Any, cast
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from swarmlab.cluster.registry import WorkerRecord, WorkerRegistry
from swarmlab.core.portfolio import AllocationPlan, HillSpec, PoolHeadroom, allocate_portfolio

MAX_STATE_BYTES = 4 * 1024 * 1024
_NO_ROOM = PoolHeadroom(0, 0)
type Payload = Mapping[str, object]
type Dispatch = tuple[str, str, str]


def _mapping(value: object) -> Payload:
    if not isinstance(value, Mapping) or not all(
        isinstance(k, str) for k in cast(Mapping[object, object], value)
    ):
        raise ValueError("expected JSON object")
    return cast(Payload, value)


def _count(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative slot count")
    return value


def _flag(value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError("expected boolean")
    return value


def _seconds(value: object) -> float:
    if (
        not isinstance(value, (float, int))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("invalid duration")
    return value


def parse_router_headroom(payload: Payload, *, safety_margin: int = 0) -> PoolHeadroom:
    data = _mapping(payload)
    limits = _mapping(data.get("pool_limits", {}))
    busy = _mapping(data.get("pool_inflight", {}))
    frontier = 0
    for name, limit in limits.items():
        free = max(0, _count(limit) - _count(busy.get(name, 0)))
        # The live router mirrors OSS counters here as well as in oss_backends.
        if not name.startswith("oss-"):
            frontier += free
    backends = _mapping(data.get("oss_backends", {}))
    caps = _mapping(data.get("oss_limits", {}))
    used = _mapping(data.get("oss_inflight", {}))
    oss = 0
    for name in backends.keys() | caps.keys():
        row = _mapping(backends.get(name, {}))
        key = "oss-" + name
        cap = _count(row.get("limit", caps.get(name, limits.get(key, 0))))
        active = _count(row.get("inflight", used.get(name, busy.get(key, 0))))
        if _seconds(row.get("cooldown_s", 0)) == 0 and _flag(row.get("healthy", True)):
            oss += max(0, cap - active)
    return PoolHeadroom(max(0, frontier - _count(safety_margin)), oss)


def _url(url: str) -> str:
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


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _fetch(url: str, timeout: float, token: str | None = None) -> Payload:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    request = Request(_url(url), headers=headers)
    with build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
        raw: bytes = response.read(MAX_STATE_BYTES + 1)
    if len(raw) > MAX_STATE_BYTES:
        raise ValueError("response too large")
    return _mapping(json.loads(raw))


class RouterHeadroomProbe:
    def __init__(
        self,
        status_url: str,
        timeout_s: float = 5.0,
        fallback_headroom: PoolHeadroom = _NO_ROOM,
        fetcher: Callable[[str, float], Payload] | None = None,
        *,
        safety_margin: int = 0,
    ):
        self.url = _url(status_url)
        self.timeout = _seconds(timeout_s)
        self.fallback = fallback_headroom
        self.fetcher = fetcher or _fetch
        self.margin = _count(safety_margin)
        self.last_error: str | None = None

    def probe(self) -> PoolHeadroom:
        try:
            result = parse_router_headroom(
                self.fetcher(self.url, self.timeout), safety_margin=self.margin
            )
        except Exception as exc:
            self.last_error = repr(exc)
            return self.fallback
        self.last_error = None
        return result

    __call__ = probe


class WorkerHealthPoller:
    """Reuse a bounded pool across ticks. Late results never write to the registry."""

    def __init__(
        self,
        registry: WorkerRegistry,
        probe: Callable[[WorkerRecord], Payload] | None = None,
        *,
        bearer_token: str | None = None,
        timeout_s: float = 2,
        max_workers: int = 8,
    ):
        self.registry = registry
        self.timeout = _seconds(timeout_s)
        self.probe: Callable[[WorkerRecord], Payload] = probe or (
            lambda w: _fetch(w.url.rstrip("/") + "/v1/health", self.timeout, bearer_token)
        )
        self.pool = ThreadPoolExecutor(max_workers=max_workers)
        self.pending: dict[str, Future[Payload]] = {}
        self.lock = Lock()

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    def _update(self, w: WorkerRecord, data: Payload, now: float | None) -> bool:
        if not data or not _flag(data.get("ok", True)) or self.registry.get(w.worker_id) != w:
            return False
        cap = _count(data.get("max_slots", w.max_slots))
        active = min(
            cap, _count(data.get("active_slots", data.get("active_sessions", w.active_slots)))
        )
        new = replace(
            w,
            max_slots=cap,
            active_slots=active,
            draining=_flag(data.get("draining", w.draining)),
            witness_only=_flag(data.get("witness_only", w.witness_only)),
        )
        # Registry.heartbeat supports only counts. Flag changes need a full record.
        if (new.draining, new.witness_only) != (w.draining, w.witness_only):
            if now is not None and now < w.last_heartbeat_s:
                return False
            self.registry.register(new, now=now)
            return True
        return self.registry.heartbeat(w.worker_id, max_slots=cap, active_slots=active, now=now)

    def poll(self, now: float | None = None) -> int:
        with self.lock:
            jobs: dict[Future[Payload], WorkerRecord] = {}
            self.pending = {k: f for k, f in self.pending.items() if not f.done()}
            for w in self.registry.list_workers():
                if w.worker_id not in self.pending:
                    job = self.pool.submit(self.probe, w)
                    self.pending[w.worker_id] = job
                    jobs[job] = w
            done, late = wait(jobs, timeout=self.timeout)
            for job in late:
                job.cancel()
            updated = 0
            for job in done:
                try:
                    updated += self._update(jobs[job], _mapping(job.result()), now)
                except Exception:
                    # A bad response or failed probe must not refresh the worker TTL.
                    continue
            return updated


@dataclass(frozen=True)
class SupervisorTickResult:
    plan: AllocationPlan
    dispatched: tuple[Dispatch, ...]
    dispatch_errors: tuple[str, ...]
    headroom: PoolHeadroom
    healthy_workers: int
    timestamp_s: float


class PortfolioSupervisor:
    def __init__(
        self,
        registry: WorkerRegistry,
        dispatcher: Callable[[str, str, str], object],
        *,
        health_poller: WorkerHealthPoller | None = None,
        headroom_probe: Callable[[], PoolHeadroom] | None = None,
    ):
        self.registry = registry
        self.dispatcher = dispatcher
        self.poller = health_poller
        self.probe = headroom_probe
        self._lock = Lock()
        self._ticks = Lock()
        self._hills: dict[str, HillSpec] = {}
        self._slots: Counter[tuple[str, str]] = Counter()

    def register_hill(self, hill: HillSpec) -> None:
        with self._lock:
            if hill.hill_id in self._hills or hill.active_slots:
                raise ValueError("expected new idle hill")
            self._hills[hill.hill_id] = hill

    def remove_hill(self, hill_id: str) -> bool:
        with self._lock:
            if hill_id not in self._hills:
                return False
            if self._hills[hill_id].active_slots:
                raise ValueError("hill still active")
            del self._hills[hill_id]
            return True

    def pause_hill(self, hill_id: str) -> None:
        with self._lock:
            self._hills[hill_id] = replace(self._hills[hill_id], paused=True)

    def resume_hill(self, hill_id: str) -> None:
        with self._lock:
            self._hills[hill_id] = replace(self._hills[hill_id], paused=False, consecutive_stalls=0)

    def get_hill(self, hill_id: str) -> HillSpec:
        with self._lock:
            return self._hills[hill_id]

    def list_hills(self) -> list[HillSpec]:
        with self._lock:
            return [self._hills[k] for k in sorted(self._hills)]

    def _release(self, h: str, w: str) -> None:
        if self._slots[h, w]:
            self._slots[h, w] -= 1
            if not self._slots[h, w]:
                del self._slots[h, w]
            hill = self._hills[h]
            self._hills[h] = replace(hill, active_slots=hill.active_slots - 1)

    def record_episode_outcome(
        self,
        hill_id: str,
        *,
        improved: bool,
        worker_id: str | None = None,
        release_slot: bool = True,
    ) -> None:
        with self._lock:
            hill = self._hills[hill_id]
            self._hills[hill_id] = replace(
                hill,
                consecutive_stalls=0 if improved else hill.consecutive_stalls + 1,
                recent_improvements=max(
                    0, min(16, hill.recent_improvements + (1 if improved else -1))
                ),
            )
            if release_slot:
                if worker_id is None:
                    worker_id = next((w for h, w in self._slots if h == hill_id), None)
                if worker_id is not None:
                    self._release(hill_id, worker_id)

    def tick(
        self, now: float | None = None, *, headroom: PoolHeadroom | None = None
    ) -> SupervisorTickResult:
        with self._ticks:
            if self.poller:
                self.poller.poll(now)
            if headroom is None:
                headroom = self.probe() if self.probe else PoolHeadroom(0, 0)
            ts = time.time() if now is None else now
            with self._lock:
                tracked: Counter[str] = Counter()
                for (_, worker), count in self._slots.items():
                    tracked[worker] += count
                workers = [
                    replace(
                        w, active_slots=min(w.max_slots, max(w.active_slots, tracked[w.worker_id]))
                    )
                    for w in self.registry.capabilities(now=ts)
                ]
                plan = allocate_portfolio(self._hills.values(), workers, headroom)
                urls = {r.worker_id: r.url for r in self.registry.list_workers()}
                # Reserve the batch before dropping the state lock for external calls.
                batch: list[Dispatch] = []
                for h, placements in sorted(plan.assignments.items()):
                    for w, n in sorted(placements.items()):
                        if not n or w not in urls:
                            continue
                        self._slots[h, w] += n
                        hill = self._hills[h]
                        self._hills[h] = replace(hill, active_slots=hill.active_slots + n)
                        batch.extend([(h, w, urls[w])] * n)
            sent: list[Dispatch] = []
            errors: list[str] = []
            for item in batch:
                try:
                    self.dispatcher(*item)
                except Exception as exc:
                    with self._lock:
                        self._release(item[0], item[1])
                    errors.append(f"{item[0]}/{item[1]}: {exc!r}")
                else:
                    sent.append(item)
            return SupervisorTickResult(
                plan, tuple(sent), tuple(errors), headroom, sum(w.healthy for w in workers), ts
            )

    def save_state(self, path: Path | str) -> Path:
        target = Path(path)
        if target.is_symlink():
            raise ValueError("symlink state")
        with self._lock:
            state = {
                "version": 1,
                "hills": [
                    dict(asdict(h), required_tags=sorted(h.required_tags))
                    for h in self._hills.values()
                ],
                "slots": [[h, w, n] for (h, w), n in self._slots.items()],
            }
        raw = json.dumps(state).encode()
        if len(raw) > MAX_STATE_BYTES:
            raise ValueError("state too large")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
                tmp = Path(f.name)
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, target)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        return target

    def load_state(self, path: Path | str) -> int:
        source = Path(path)
        if source.is_symlink() or not source.is_file():
            raise ValueError("expected regular state file")
        with os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
            raw = f.read(MAX_STATE_BYTES + 1)
        if len(raw) > MAX_STATE_BYTES:
            raise ValueError("state too large")
        hills: dict[str, HillSpec] = {}
        slots: Counter[tuple[str, str]] = Counter()
        totals: Counter[str] = Counter()
        try:
            state = _mapping(json.loads(raw))
            if _count(state["version"]) != 1:
                raise ValueError("state version")
            for entry in _array(state["hills"]):
                fields: dict[str, Any] = dict(_mapping(entry))
                fields["required_tags"] = frozenset(_array(fields["required_tags"]))
                hill = HillSpec(**fields)
                if hill.hill_id in hills:
                    raise ValueError("duplicate hill")
                hills[hill.hill_id] = hill
            for row in _array(state["slots"]):
                h, w, n = _array(row)
                if (
                    not isinstance(h, str)
                    or h not in hills
                    or not isinstance(w, str)
                    or not w
                    or (h, w) in slots
                    or not _count(n)
                ):
                    raise ValueError("invalid reservation")
                slots[h, w] = _count(n)
                totals[h] += _count(n)
            if any(totals[k] != v.active_slots for k, v in hills.items()):
                raise ValueError("slot mismatch")
        except (KeyError, TypeError, RecursionError) as exc:
            raise ValueError("invalid state") from exc
        with self._lock:
            if self._slots:
                raise ValueError("cannot replace active portfolio")
            self._hills, self._slots = hills, slots
        return len(hills)


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("expected array")
    return cast(list[object], value)
