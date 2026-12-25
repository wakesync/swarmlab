"""Pure Layer-0 24/7 portfolio scheduler allocator.

Deterministically allocates rollout slots across concurrent hills given worker
capabilities and global LLM inference headroom. Pure stdlib, no I/O or clocks.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import cmp_to_key
from math import lcm
from typing import Literal, cast

InferenceTier = Literal["frontier", "oss", "any"]
_VALID_INFERENCE_TIERS: frozenset[str] = frozenset({"frontier", "oss", "any"})
_TRACK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class _FrozenMapping[K, V](Mapping[K, V]):
    """Read-only Mapping wrapper using only collections.abc (Layer-0 pure stdlib)."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[K, V]) -> None:
        self._data: dict[K, V] = dict(data)

    def __getitem__(self, key: K) -> V:
        return self._data[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"FrozenMapping({self._data!r})"


def _require_instance[T](value: object, expected: type[T], name: str) -> T:
    if not isinstance(value, expected):
        raise ValueError(f"{name} must be a {expected.__name__}")
    return value


def _require_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string without surrounding whitespace")
    return value


def validate_track_id(value: object, name: str = "track_id") -> str:
    """Validate a safe, non-empty track identifier."""
    if not isinstance(value, str) or not _TRACK_ID_RE.fullmatch(value) or ".." in value:
        raise ValueError(
            f"{name} must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$ without '..', got {value!r}"
        )
    return value


def _require_optional_track_id(value: object, name: str) -> str | None:
    if value is None:
        return None
    return validate_track_id(value, name)


def _require_int(
    value: object,
    name: str,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool)")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


def _require_stderr_tails(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise ValueError(f"{name} must be a tuple of strings")
    for item in cast(tuple[object, ...], value):
        if not isinstance(item, str):
            raise ValueError(f"{name} entries must be strings")
    return tuple(
        "".join(c if c.isprintable() else " " for c in tail[-1024:]).strip() or "infra error"
        for tail in cast(tuple[str, ...], value)[-5:]
    )


def _require_tags(value: object, name: str) -> frozenset[str]:
    if not isinstance(value, frozenset):
        raise ValueError(f"{name} must be a frozenset[str]")
    tags: set[str] = set()
    for entry in cast(frozenset[object], value):
        if not isinstance(entry, str) or not entry or entry != entry.strip():
            raise ValueError(
                f"{name} entries must be non-empty strings without surrounding whitespace"
            )
        tags.add(entry)
    return frozenset(tags)


def _require_inference_tier(value: object, name: str) -> InferenceTier:
    if not isinstance(value, str) or value not in _VALID_INFERENCE_TIERS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_INFERENCE_TIERS)}, got {value!r}")
    return cast(InferenceTier, value)


HIBERNATION_PRESSURE_MODES: frozenset[str] = frozenset(
    {"normal", "mem_pressure", "io_throttle", "io_freeze", "hard_freeze"}
)
_MAX_WIRE_SLOTS = 1 << 20
_MAX_WIRE_INT = (1 << 53) - 1


@dataclass(frozen=True)
class HibernationCapacity:
    """Capacity a worker advertises in ``hibernation_v1``.

    Active slots are physical reservations, including boots, thaws and unsafe teardown.
    A logical session counts once, whether it is resident, moving or asleep.
    """

    worker_epoch: int
    max_active_exec_slots: int
    active_exec_slots: int
    max_hibernated_session_slots: int
    hibernated_session_slots: int
    max_logical_sessions: int
    logical_sessions: int
    wake_queue_depth: int
    admissible_new: int
    pressure_mode: str = "normal"

    def __post_init__(self) -> None:
        _require_int(self.worker_epoch, "worker_epoch", minimum=1, maximum=_MAX_WIRE_INT)
        for name in (
            "max_active_exec_slots",
            "active_exec_slots",
            "max_hibernated_session_slots",
            "hibernated_session_slots",
            "max_logical_sessions",
            "logical_sessions",
            "wake_queue_depth",
            "admissible_new",
        ):
            _require_int(getattr(self, name), name, maximum=_MAX_WIRE_SLOTS)
        for used, limit in (
            ("active_exec_slots", "max_active_exec_slots"),
            ("hibernated_session_slots", "max_hibernated_session_slots"),
            ("logical_sessions", "max_logical_sessions"),
            ("wake_queue_depth", "hibernated_session_slots"),
        ):
            if getattr(self, used) > getattr(self, limit):
                raise ValueError(f"{used} must be <= {limit}")
        if self.max_logical_sessions > (
            self.max_active_exec_slots + self.max_hibernated_session_slots
        ):
            raise ValueError("max_logical_sessions exceeds active plus hibernated capacity")
        if self.pressure_mode not in HIBERNATION_PRESSURE_MODES:
            raise ValueError("unknown pressure_mode")

    @property
    def free_slots(self) -> int:
        """New starts that fit both limits without taking the last wake headroom."""
        if self.pressure_mode == "hard_freeze":
            return 0
        # A one-slot worker cannot both share its slot and hold it back.
        headroom = int(self.hibernated_session_slots > 0 and self.max_active_exec_slots > 1)
        active_room = self.max_active_exec_slots - self.active_exec_slots
        return max(
            0,
            min(
                self.admissible_new,
                active_room - max(headroom, self.wake_queue_depth),
                self.max_logical_sessions - self.logical_sessions,
            ),
        )


@dataclass(frozen=True)
class WorkerCapability:
    """Compute capacity and eligibility snapshot for a single cluster worker."""

    worker_id: str
    hardware: str
    tags: frozenset[str]
    max_slots: int
    active_slots: int
    draining: bool = False
    healthy: bool = True
    witness_only: bool = False
    pressure_bps: int = 0
    pressure_saturated: bool = False
    hibernation: HibernationCapacity | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.worker_id, "worker_id")
        _require_nonempty_str(self.hardware, "hardware")
        _require_tags(self.tags, "tags")
        max_slots = _require_int(self.max_slots, "max_slots", minimum=0)
        active_slots = _require_int(self.active_slots, "active_slots", minimum=0)
        if active_slots > max_slots:
            raise ValueError(f"active_slots ({active_slots}) must be <= max_slots ({max_slots})")
        _require_bool(self.draining, "draining")
        _require_bool(self.healthy, "healthy")
        _require_bool(self.witness_only, "witness_only")
        _require_int(self.pressure_bps, "pressure_bps", minimum=0, maximum=10000)
        _require_bool(self.pressure_saturated, "pressure_saturated")
        if self.hibernation is not None:
            _require_instance(self.hibernation, HibernationCapacity, "hibernation")

    @property
    def free_slots(self) -> int:
        free = self.max_slots - self.active_slots
        return free if self.hibernation is None else min(free, self.hibernation.free_slots)

    def with_tracked(self, tracked: int) -> WorkerCapability:
        """Account for rollouts already dispatched here that the worker may not show yet.

        Without hibernation every rollout occupies a slot. With it, a tracked rollout may
        be asleep, so only those missing from the worker's logical count are added.
        """
        _require_int(tracked, "tracked")
        hib = self.hibernation
        if hib is None:
            return replace(self, active_slots=min(self.max_slots, max(self.active_slots, tracked)))
        unseen = max(0, tracked - hib.logical_sessions)
        return replace(
            self,
            active_slots=min(self.max_slots, self.active_slots + unseen),
            hibernation=replace(
                hib,
                active_exec_slots=min(hib.max_active_exec_slots, hib.active_exec_slots + unseen),
                logical_sessions=min(hib.max_logical_sessions, hib.logical_sessions + unseen),
                admissible_new=max(0, hib.admissible_new - unseen),
            ),
        )

    @property
    def is_rollout_eligible(self) -> bool:
        return self.healthy and not self.draining and not self.witness_only


@dataclass(frozen=True)
class HillSpec:
    """Scheduling policy and live slot counters for one optimization hill.

    ``active_slots`` tracks rollouts already running for this hill across ticks.
    ``active_slots`` may temporarily exceed ``max_slots`` if an operator lowers
    ``max_slots`` while rollouts are in flight; in that case ``remaining_max_slots``
    clamps cleanly to 0 so no new slots are dispatched.
    """

    hill_id: str
    problem_id: str
    required_hardware: str
    required_tags: frozenset[str] = frozenset()
    min_slots: int = 0
    max_slots: int = 8
    priority: int = 1
    paused: bool = False
    consecutive_stalls: int = 0
    recent_improvements: int = 0
    stall_pause_threshold: int = 12
    active_slots: int = 0
    inference_tier: InferenceTier = "any"
    infra_error_pause_threshold: int = 5
    consecutive_infra_errors: int = 0
    infra_error_count: int = 0
    backpressure_count: int = 0
    backpressure_streak: int = 0
    backpressure_reason: str = ""
    recent_stderr_tails: tuple[str, ...] = ()
    track_id: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.hill_id, "hill_id")
        _require_nonempty_str(self.problem_id, "problem_id")
        _require_nonempty_str(self.required_hardware, "required_hardware")
        _require_tags(self.required_tags, "required_tags")
        min_slots = _require_int(self.min_slots, "min_slots", minimum=0)
        max_slots = _require_int(self.max_slots, "max_slots", minimum=0)
        if max_slots < min_slots:
            raise ValueError(f"max_slots ({max_slots}) must be >= min_slots ({min_slots})")
        _require_int(self.priority, "priority", minimum=1, maximum=100)
        _require_bool(self.paused, "paused")
        _require_int(self.infra_error_pause_threshold, "infra_error_pause_threshold", minimum=0)
        _require_int(self.consecutive_infra_errors, "consecutive_infra_errors", minimum=0)
        _require_int(self.infra_error_count, "infra_error_count", minimum=0)
        _require_int(self.backpressure_count, "backpressure_count", minimum=0)
        _require_int(self.backpressure_streak, "backpressure_streak", minimum=0)
        if not isinstance(self.backpressure_reason, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("backpressure_reason must be a str")
        tails = _require_stderr_tails(self.recent_stderr_tails, "recent_stderr_tails")
        object.__setattr__(self, "recent_stderr_tails", tails)
        _require_int(self.consecutive_stalls, "consecutive_stalls", minimum=0)
        _require_int(self.recent_improvements, "recent_improvements", minimum=0)
        _require_int(self.stall_pause_threshold, "stall_pause_threshold", minimum=1)
        _require_int(self.active_slots, "active_slots", minimum=0)
        _require_inference_tier(self.inference_tier, "inference_tier")
        _require_optional_track_id(self.track_id, "track_id")

    @property
    def effective_track_id(self) -> str:
        """Resolved track identifier, defaulting to ``hill_id`` when ``track_id`` is omitted."""
        return self.hill_id if self.track_id is None else self.track_id

    @property
    def is_paused(self) -> bool:
        return self.pause_reason is not None

    @property
    def circuit_open(self) -> bool:
        return 0 < self.infra_error_pause_threshold <= self.consecutive_infra_errors

    @property
    def pause_reason(self) -> str | None:
        if self.paused:
            return "manual"
        if self.circuit_open:
            return "infra_circuit_open"
        if self.consecutive_stalls >= self.stall_pause_threshold:
            return "stall_limit"
        return None

    @property
    def remaining_min_slots(self) -> int:
        return max(0, self.min_slots - self.active_slots)

    @property
    def remaining_max_slots(self) -> int:
        return max(0, self.max_slots - self.active_slots)

    @property
    def score_numerator(self) -> int:
        return self.priority * (1 + self.recent_improvements)

    @property
    def score_denominator(self) -> int:
        return 1 + self.consecutive_stalls

    @property
    def effective_score(self) -> float:
        return self.score_numerator / self.score_denominator


@dataclass(frozen=True)
class PoolHeadroom:
    """Remaining available LLM inference capacity for new dispatches this tick.

    Both ``frontier_slots`` and ``oss_slots`` represent remaining available
    inference slots that may be assigned to newly dispatched rollouts on the
    current scheduling tick (already net of currently running rollouts).
    """

    frontier_slots: int
    oss_slots: int

    def __post_init__(self) -> None:
        _require_int(self.frontier_slots, "frontier_slots", minimum=0)
        _require_int(self.oss_slots, "oss_slots", minimum=0)

    @property
    def total_slots(self) -> int:
        return self.frontier_slots + self.oss_slots


@dataclass(frozen=True)
class AllocationPlan:
    """Immutable, deterministic portfolio allocation result for one scheduling tick.

    ``slots_by_hill`` reports newly allocated rollout slots for each hill this
    tick. ``assignments`` maps each ``hill_id`` to a read-only mapping of
    ``worker_id -> newly_allocated_slots`` such that:
    - ``sum(assignments[h].values()) == slots_by_hill[h]`` for every hill ``h``.
    - ``sum(assignments[h].get(w, 0) for h in assignments) <= w.free_slots`` for
      every eligible worker ``w``.
    """

    slots_by_hill: Mapping[str, int]
    assignments: Mapping[str, Mapping[str, int]]
    paused_hills: tuple[str, ...]
    total_allocated: int
    available_compute_by_hardware: Mapping[str, int]
    capped_by_inference: bool


def _compare_hills(a: HillSpec, b: HillSpec) -> int:
    lhs = a.score_numerator * b.score_denominator
    rhs = b.score_numerator * a.score_denominator
    if lhs != rhs:
        return -1 if lhs > rhs else 1
    if a.hill_id < b.hill_id:
        return -1
    if a.hill_id > b.hill_id:
        return 1
    return 0


def _available_inference_for_tier(
    tier: InferenceTier,
    *,
    frontier_cap: int,
    oss_cap: int,
    frontier_used: int,
    oss_used: int,
    any_used: int,
) -> int:
    """Return remaining feasible inference slots for ``tier`` via 2-bucket Hall bounds.

    Tracking ``(frontier_used, oss_used, any_used)`` separately guarantees a feasible
    bucket assignment exists iff ``frontier_used <= frontier_cap``,
    ``oss_used <= oss_cap``, and ``frontier_used + oss_used + any_used <= frontier_cap + oss_cap``.
    Thus ``"any"`` hills never starve either ``"oss"``-only or ``"frontier"``-only hills.
    """
    total_rem = (frontier_cap + oss_cap) - (frontier_used + oss_used + any_used)
    if total_rem <= 0:
        return 0
    if tier == "frontier":
        return min(frontier_cap - frontier_used, total_rem)
    if tier == "oss":
        return min(oss_cap - oss_used, total_rem)
    return total_rem


def _consume_inference_slot(
    tier: InferenceTier,
    *,
    frontier_cap: int,
    oss_cap: int,
    frontier_used: int,
    oss_used: int,
    any_used: int,
) -> tuple[int, int, int] | None:
    """Reserve one inference slot for ``tier`` if the 2-bucket feasibility bounds hold."""
    if (
        _available_inference_for_tier(
            tier,
            frontier_cap=frontier_cap,
            oss_cap=oss_cap,
            frontier_used=frontier_used,
            oss_used=oss_used,
            any_used=any_used,
        )
        <= 0
    ):
        return None
    if tier == "frontier":
        return frontier_used + 1, oss_used, any_used
    if tier == "oss":
        return frontier_used, oss_used + 1, any_used
    return frontier_used, oss_used, any_used + 1


@dataclass(frozen=True, slots=True)
class _SpreadContext:
    """Exact integer capacity and host pressure state for spread placement."""

    capacity: Mapping[str, int]
    pressure_bps: Mapping[str, int]
    pressure_saturated: Mapping[str, bool]


def _prefer_worker(
    a: str,
    b: str,
    spread: _SpreadContext,
    free: Mapping[str, int],
) -> bool:
    # Only free sinks compete. Unsaturated workers always beat saturated ones.
    sat_a = spread.pressure_saturated[a]
    sat_b = spread.pressure_saturated[b]
    if sat_a != sat_b:
        return not sat_a
    cap_a, cap_b = spread.capacity[a], spread.capacity[b]
    used_a, used_b = cap_a - free[a], cap_b - free[b]
    press_a, press_b = spread.pressure_bps[a], spread.pressure_bps[b]
    eff_a = max(used_a * 10000, press_a * cap_a)
    eff_b = max(used_b * 10000, press_b * cap_b)
    eff_lhs, eff_rhs = eff_a * cap_b, eff_b * cap_a
    if eff_lhs != eff_rhs:
        return eff_lhs < eff_rhs
    slot_lhs, slot_rhs = used_a * cap_b, used_b * cap_a
    if slot_lhs != slot_rhs:
        return slot_lhs < slot_rhs
    if press_a != press_b:
        return press_a < press_b
    return (used_a, -free[a], a) < (used_b, -free[b], b)


def _find_augmenting_path(
    start_hill_id: str,
    matching_by_hill: Mapping[str, tuple[str, ...]],
    worker_remaining: Mapping[str, int],
    worker_to_hills: Mapping[str, dict[str, int]],
    spread_context: _SpreadContext | None = None,
) -> list[tuple[str, str]] | None:
    """Find a deterministic shortest augmenting path from ``start_hill_id`` to a free worker.

    Traverses eligible workers in deterministic ``(len(tags), worker_id)`` order
    and backward edges from full workers in deterministic ``hill_id`` order.
    Spread compares all free destinations at the first feasible BFS depth;
    pack and feasibility probes accept the first reachable destination.
    Returns ``[(h_0, w_0), (h_1, w_1), ..., (h_k, w_k)]`` where ``h_0`` gains +1
    on ``w_0``, each ``h_i`` (``i >= 1``) shifts 1 slot from ``w_{i-1}`` to
    ``w_i``, and ``worker_remaining[w_k]`` decreases by 1.
    """
    parent_worker: dict[str, str] = {}
    parent_hill: dict[str, str | None] = {start_hill_id: None}
    frontier = [start_hill_id]
    sink: str | None = None
    while frontier and sink is None:
        next_frontier: list[str] = []
        for hill_id in frontier:
            for worker_id in matching_by_hill[hill_id]:
                if worker_id in parent_worker:
                    continue
                parent_worker[worker_id] = hill_id
                if worker_remaining[worker_id] > 0:
                    if spread_context is None:
                        sink = worker_id
                        break
                    if sink is None or _prefer_worker(
                        worker_id, sink, spread_context, worker_remaining
                    ):
                        sink = worker_id
                elif sink is None:
                    for assigned_hill_id in sorted(worker_to_hills[worker_id]):
                        if assigned_hill_id not in parent_hill:
                            parent_hill[assigned_hill_id] = worker_id
                            next_frontier.append(assigned_hill_id)
            if sink is not None and spread_context is None:
                break
        frontier = next_frontier

    if sink is None:
        return None
    path: list[tuple[str, str]] = []
    cur_worker = sink
    while True:
        cur_hill = parent_worker[cur_worker]
        path.append((cur_hill, cur_worker))
        prev_worker = parent_hill[cur_hill]
        if prev_worker is None:
            break
        cur_worker = prev_worker
    path.reverse()
    return path


def _try_assign_one_slot(
    hill_id: str,
    matching_by_hill: Mapping[str, tuple[str, ...]],
    worker_remaining: dict[str, int],
    assignments: dict[str, dict[str, int]],
    worker_to_hills: dict[str, dict[str, int]],
    spread_context: _SpreadContext | None,
) -> bool:
    """Grant +1 slot to ``hill_id`` via augmenting-path matching if feasible."""
    path = _find_augmenting_path(
        hill_id, matching_by_hill, worker_remaining, worker_to_hills, spread_context
    )
    if path is None:
        return False

    for idx, (cur_hill, next_worker) in enumerate(path):
        if idx > 0:
            prev_worker = path[idx - 1][1]
            cur_count = assignments[cur_hill][prev_worker]
            if cur_count <= 1:
                del assignments[cur_hill][prev_worker]
                del worker_to_hills[prev_worker][cur_hill]
            else:
                assignments[cur_hill][prev_worker] = cur_count - 1
                worker_to_hills[prev_worker][cur_hill] = cur_count - 1

        next_count = assignments[cur_hill].get(next_worker, 0) + 1
        assignments[cur_hill][next_worker] = next_count
        worker_to_hills[next_worker][cur_hill] = next_count

    sink_worker = path[-1][1]
    worker_remaining[sink_worker] -= 1
    return True


def _reachable_free_slots(
    demand_hills: Iterable[HillSpec],
    matching_by_hill: Mapping[str, tuple[str, ...]],
    worker_remaining: Mapping[str, int],
    worker_to_hills: Mapping[str, dict[str, int]],
) -> int:
    """Sum remaining slots across all workers reachable in the residual graph."""
    visited_hills: set[str] = set()
    visited_workers: set[str] = set()
    queue: deque[str] = deque()
    for hill in demand_hills:
        if hill.hill_id not in visited_hills:
            visited_hills.add(hill.hill_id)
            queue.append(hill.hill_id)

    total_free = 0
    while queue:
        hill_id = queue.popleft()
        for worker_id in matching_by_hill[hill_id]:
            if worker_id in visited_workers:
                continue
            visited_workers.add(worker_id)
            total_free += worker_remaining[worker_id]
            for assigned_hill_id in sorted(worker_to_hills[worker_id]):
                if assigned_hill_id not in visited_hills:
                    visited_hills.add(assigned_hill_id)
                    queue.append(assigned_hill_id)
    return total_free


def _prefer_floor_hill(a: HillSpec, b: HillSpec, allocated: Mapping[str, int]) -> bool:
    """Return True if ``a`` beats ``b`` for the next floor slot within a track.

    Prioritizes unmet per-hill ``remaining_min_slots`` first, then exact integer
    D'Hondt marginal gain ``effective_score / (1 + active + allocated)``,
    breaking ties with ``_compare_hills`` (effective score descending, ``hill_id``).
    """
    a_needs_min = allocated[a.hill_id] < a.remaining_min_slots
    b_needs_min = allocated[b.hill_id] < b.remaining_min_slots
    if a_needs_min != b_needs_min:
        return a_needs_min
    if a_needs_min and b_needs_min:
        return _compare_hills(a, b) < 0
    a_denom = a.score_denominator * (1 + a.active_slots + allocated[a.hill_id])
    b_denom = b.score_denominator * (1 + b.active_slots + allocated[b.hill_id])
    lhs = a.score_numerator * b_denom
    rhs = b.score_numerator * a_denom
    if lhs != rhs:
        return lhs > rhs
    return _compare_hills(a, b) < 0


def _prefer_track_candidate(
    cand_a: tuple[str, int, HillSpec],
    cand_b: tuple[str, int, HillSpec],
) -> bool:
    """Serve the track furthest below its floor; tie-break by hill score then track_id."""
    tid_a, def_a, hill_a = cand_a
    tid_b, def_b, hill_b = cand_b
    if def_a != def_b:
        return def_a > def_b
    cmp_hills = _compare_hills(hill_a, hill_b)
    if cmp_hills != 0:
        return cmp_hills < 0
    return tid_a < tid_b


def _validate_track_floors(
    track_floors: Mapping[str, int] | None,
    hill_list: tuple[HillSpec, ...],
    eligible_workers: tuple[WorkerCapability, ...],
    headroom: PoolHeadroom,
) -> dict[str, int] | None:
    if track_floors is None:
        return None
    if not isinstance(track_floors, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError("track_floors must be a mapping of track_id to non-negative int")

    known_tracks = {hill.effective_track_id for hill in hill_list}
    normalized: dict[str, int] = {}
    for raw_tid, raw_floor in cast(Mapping[object, object], track_floors).items():
        tid = validate_track_id(raw_tid, "track_floors key")
        floor = _require_int(raw_floor, f"track_floors[{tid!r}]", minimum=0)
        if tid not in known_tracks:
            raise ValueError(f"track_floors contains unknown track_id: {tid!r}")
        normalized[tid] = floor

    total_floor = sum(normalized.values())
    total_active_slots = sum(hill.active_slots for hill in hill_list)
    total_headroom_slots = total_active_slots + headroom.total_slots
    total_worker_slots = total_active_slots + sum(w.free_slots for w in eligible_workers)
    total_available_slots = min(total_headroom_slots, total_worker_slots)
    if total_floor > total_available_slots:
        raise ValueError(
            f"sum of track_floors ({total_floor}) exceeds available total slots "
            f"({total_available_slots})"
        )
    return dict(sorted(normalized.items()))


def allocate_portfolio(
    hills: Iterable[HillSpec],
    workers: Iterable[WorkerCapability],
    headroom: PoolHeadroom,
    *,
    placement_strategy: Literal["spread", "pack"] = "spread",
    track_floors: Mapping[str, int] | None = None,
) -> AllocationPlan:
    """Deterministically allocate new rollout slots across active hills.

    1. Excludes unhealthy, draining, and witness-only workers.
    2. Skips manual pauses, stalled hills and open infrastructure circuits.
    3. Accounts for each hill's already-running ``active_slots`` via remaining
       minimum need ``max(0, min_slots - active_slots)`` and ceiling
       ``max(0, max_slots - active_slots)``.
    4. Enforces separate ``frontier`` vs ``oss`` inference headroom budgets via
       exact 2-bucket feasibility bounds so flexible ``"any"`` hills never starve
       either ``"oss"``-only or ``"frontier"``-only hills.
    5. Uses deterministic augmenting-path matching over the hill-worker bipartite
       graph so overlapping worker tag sets never strand feasible hills.
    6. When ``track_floors`` is provided, allocates each active track's
       guaranteed floor first (serving the track furthest below its floor, and
       within each track respecting per-hill ``min_slots``/``max_slots`` and
       deterministic marginal-gain tie-breaking). Paused or exhausted tracks
       release any unused floor slots to slack.
    7. Satisfies remaining per-hill ``min_slots`` in effective-score descending
       order (tie-break ``hill_id``), then proportionally water-fills remaining
       slack capacity.
    8. Spreads across least-utilized workers by default. ``pack`` retains
       legacy fewest-tags-first, then worker ID placement.
    """
    _require_instance(headroom, PoolHeadroom, "headroom")
    if _require_instance(placement_strategy, str, "placement_strategy") not in ("spread", "pack"):
        raise ValueError("placement_strategy must be 'spread' or 'pack'")

    hill_list = tuple(hills)
    seen_hills: set[str] = set()
    for hill in hill_list:
        _require_instance(hill, HillSpec, "hills entry")
        if hill.hill_id in seen_hills:
            raise ValueError(f"duplicate hill_id: {hill.hill_id}")
        seen_hills.add(hill.hill_id)

    worker_list = tuple(workers)
    seen_workers: set[str] = set()
    for worker in worker_list:
        _require_instance(worker, WorkerCapability, "workers entry")
        if worker.worker_id in seen_workers:
            raise ValueError(f"duplicate worker_id: {worker.worker_id}")
        seen_workers.add(worker.worker_id)

    eligible_workers = tuple(
        sorted(
            (w for w in worker_list if w.is_rollout_eligible),
            key=lambda w: (len(w.tags), w.worker_id),
        )
    )
    normalized_floors = _validate_track_floors(
        track_floors,
        hill_list,
        eligible_workers,
        headroom,
    )
    available_by_hw: dict[str, int] = {}
    for worker in eligible_workers:
        available_by_hw[worker.hardware] = (
            available_by_hw.get(worker.hardware, 0) + worker.free_slots
        )
    available_compute_by_hardware = dict(sorted(available_by_hw.items()))

    worker_remaining: dict[str, int] = {w.worker_id: w.free_slots for w in eligible_workers}
    worker_to_hills: dict[str, dict[str, int]] = {w.worker_id: {} for w in eligible_workers}

    spread_context = (
        _SpreadContext(
            capacity={w.worker_id: w.max_slots for w in eligible_workers},
            pressure_bps={w.worker_id: w.pressure_bps for w in eligible_workers},
            pressure_saturated={w.worker_id: w.pressure_saturated for w in eligible_workers},
        )
        if placement_strategy == "spread"
        else None
    )

    paused_ids: list[str] = []
    active_unsorted: list[HillSpec] = []
    for hill in hill_list:
        if hill.is_paused:
            paused_ids.append(hill.hill_id)
        else:
            active_unsorted.append(hill)

    paused_hills = tuple(sorted(paused_ids))
    active_hills = tuple(sorted(active_unsorted, key=cmp_to_key(_compare_hills)))

    sorted_hill_ids = tuple(sorted(hill.hill_id for hill in hill_list))
    allocated: dict[str, int] = {hid: 0 for hid in sorted_hill_ids}
    assignments: dict[str, dict[str, int]] = {hid: {} for hid in sorted_hill_ids}

    matching_by_hill: dict[str, tuple[str, ...]] = {
        hill.hill_id: tuple(
            w.worker_id
            for w in eligible_workers
            if w.hardware == hill.required_hardware and hill.required_tags <= w.tags
        )
        for hill in active_hills
    }

    frontier_cap = headroom.frontier_slots
    oss_cap = headroom.oss_slots
    total_cap = frontier_cap + oss_cap
    frontier_used = 0
    oss_used = 0
    any_used = 0

    # Phase 0: satisfy guaranteed track floors first when configured.
    if normalized_floors:
        track_active: dict[str, int] = {tid: 0 for tid in normalized_floors}
        for hill in hill_list:
            tid = hill.effective_track_id
            if tid in track_active:
                track_active[tid] += hill.active_slots
        track_allocated: dict[str, int] = {tid: 0 for tid in normalized_floors}
        active_by_track: dict[str, list[HillSpec]] = {tid: [] for tid in normalized_floors}
        for hill in active_hills:
            tid = hill.effective_track_id
            if tid in active_by_track:
                active_by_track[tid].append(hill)

        while frontier_used + oss_used + any_used < total_cap:
            best_candidate: tuple[str, int, HillSpec] | None = None
            for tid, floor_slots in normalized_floors.items():
                deficit = floor_slots - (track_active[tid] + track_allocated[tid])
                if deficit <= 0:
                    continue
                chosen_hill: HillSpec | None = None
                for hill in active_by_track[tid]:
                    if allocated[hill.hill_id] >= hill.remaining_max_slots:
                        continue
                    if (
                        _available_inference_for_tier(
                            hill.inference_tier,
                            frontier_cap=frontier_cap,
                            oss_cap=oss_cap,
                            frontier_used=frontier_used,
                            oss_used=oss_used,
                            any_used=any_used,
                        )
                        <= 0
                    ):
                        continue
                    if (
                        _find_augmenting_path(
                            hill.hill_id,
                            matching_by_hill,
                            worker_remaining,
                            worker_to_hills,
                        )
                        is None
                    ):
                        continue
                    if chosen_hill is None or _prefer_floor_hill(hill, chosen_hill, allocated):
                        chosen_hill = hill
                if chosen_hill is None:
                    continue
                candidate = (tid, deficit, chosen_hill)
                if best_candidate is None or _prefer_track_candidate(candidate, best_candidate):
                    best_candidate = candidate

            if best_candidate is None:
                break
            win_tid, _, win_hill = best_candidate
            next_usage = _consume_inference_slot(
                win_hill.inference_tier,
                frontier_cap=frontier_cap,
                oss_cap=oss_cap,
                frontier_used=frontier_used,
                oss_used=oss_used,
                any_used=any_used,
            )
            if next_usage is None:
                break
            if not _try_assign_one_slot(
                win_hill.hill_id,
                matching_by_hill,
                worker_remaining,
                assignments,
                worker_to_hills,
                spread_context,
            ):
                break
            frontier_used, oss_used, any_used = next_usage
            allocated[win_hill.hill_id] += 1
            track_allocated[win_tid] += 1

    # Phase 1: satisfy remaining min_slots in effective-score descending order.
    for hill in active_hills:
        min_need = hill.remaining_min_slots
        while allocated[hill.hill_id] < min_need:
            next_usage = _consume_inference_slot(
                hill.inference_tier,
                frontier_cap=frontier_cap,
                oss_cap=oss_cap,
                frontier_used=frontier_used,
                oss_used=oss_used,
                any_used=any_used,
            )
            if next_usage is None:
                break
            if not _try_assign_one_slot(
                hill.hill_id,
                matching_by_hill,
                worker_remaining,
                assignments,
                worker_to_hills,
                spread_context,
            ):
                break
            frontier_used, oss_used, any_used = next_usage
            allocated[hill.hill_id] += 1

    # Phase 2: proportional water-filling up to remaining_max_slots and tier headroom.
    while frontier_used + oss_used + any_used < total_cap:
        demand_hills: list[HillSpec] = [
            hill
            for hill in active_hills
            if allocated[hill.hill_id] < hill.remaining_max_slots
            and _available_inference_for_tier(
                hill.inference_tier,
                frontier_cap=frontier_cap,
                oss_cap=oss_cap,
                frontier_used=frontier_used,
                oss_used=oss_used,
                any_used=any_used,
            )
            > 0
            and _find_augmenting_path(
                hill.hill_id,
                matching_by_hill,
                worker_remaining,
                worker_to_hills,
            )
            is not None
        ]
        if not demand_hills:
            break

        reachable_free = _reachable_free_slots(
            demand_hills,
            matching_by_hill,
            worker_remaining,
            worker_to_hills,
        )
        remaining_hill_headroom = sum(
            hill.remaining_max_slots - allocated[hill.hill_id] for hill in demand_hills
        )
        total_rem = total_cap - (frontier_used + oss_used + any_used)
        frontier_only_cap = min(
            frontier_cap - frontier_used,
            sum(
                hill.remaining_max_slots - allocated[hill.hill_id]
                for hill in demand_hills
                if hill.inference_tier == "frontier"
            ),
        )
        oss_only_cap = min(
            oss_cap - oss_used,
            sum(
                hill.remaining_max_slots - allocated[hill.hill_id]
                for hill in demand_hills
                if hill.inference_tier == "oss"
            ),
        )
        any_demand = sum(
            hill.remaining_max_slots - allocated[hill.hill_id]
            for hill in demand_hills
            if hill.inference_tier == "any"
        )
        usable_inference = min(total_rem, frontier_only_cap + oss_only_cap + any_demand)
        budget = min(usable_inference, reachable_free, remaining_hill_headroom)
        if budget <= 0:
            break

        common_den = lcm(*(hill.score_denominator for hill in demand_hills))
        weights: dict[str, int] = {
            hill.hill_id: hill.score_numerator * (common_den // hill.score_denominator)
            for hill in demand_hills
        }
        total_weight = sum(weights.values())

        grants: dict[str, int] = {}
        remainders: dict[str, int] = {}
        assigned_floor = 0
        for hill in demand_hills:
            scaled = budget * weights[hill.hill_id]
            floor_share = scaled // total_weight
            grants[hill.hill_id] = floor_share
            remainders[hill.hill_id] = scaled % total_weight
            assigned_floor += floor_share

        leftover = budget - assigned_floor
        if leftover > 0:
            ranked_indices = sorted(
                range(len(demand_hills)),
                key=lambda idx: (
                    -remainders[demand_hills[idx].hill_id],
                    -weights[demand_hills[idx].hill_id],
                    demand_hills[idx].hill_id,
                ),
            )
            for idx in ranked_indices[:leftover]:
                grants[demand_hills[idx].hill_id] += 1

        progressed = False
        for hill in demand_hills:
            target = min(
                grants[hill.hill_id],
                hill.remaining_max_slots - allocated[hill.hill_id],
            )
            if target <= 0:
                continue
            granted_now = 0
            while granted_now < target:
                next_usage = _consume_inference_slot(
                    hill.inference_tier,
                    frontier_cap=frontier_cap,
                    oss_cap=oss_cap,
                    frontier_used=frontier_used,
                    oss_used=oss_used,
                    any_used=any_used,
                )
                if next_usage is None:
                    break
                if not _try_assign_one_slot(
                    hill.hill_id,
                    matching_by_hill,
                    worker_remaining,
                    assignments,
                    worker_to_hills,
                    spread_context,
                ):
                    break
                frontier_used, oss_used, any_used = next_usage
                allocated[hill.hill_id] += 1
                granted_now += 1
                progressed = True

        if not progressed:
            break

    capped_by_inference = any(
        allocated[hill.hill_id] < hill.remaining_max_slots
        and _available_inference_for_tier(
            hill.inference_tier,
            frontier_cap=frontier_cap,
            oss_cap=oss_cap,
            frontier_used=frontier_used,
            oss_used=oss_used,
            any_used=any_used,
        )
        == 0
        and _find_augmenting_path(
            hill.hill_id,
            matching_by_hill,
            worker_remaining,
            worker_to_hills,
        )
        is not None
        for hill in active_hills
    )

    frozen_assignments: Mapping[str, Mapping[str, int]] = _FrozenMapping(
        {hid: _FrozenMapping(dict(sorted(assignments[hid].items()))) for hid in sorted_hill_ids}
    )

    return AllocationPlan(
        slots_by_hill=_FrozenMapping(allocated),
        assignments=frozen_assignments,
        paused_hills=paused_hills,
        total_allocated=sum(allocated.values()),
        available_compute_by_hardware=_FrozenMapping(available_compute_by_hardware),
        capped_by_inference=capped_by_inference,
    )
