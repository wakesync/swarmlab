"""Pure Layer-0 24/7 portfolio scheduler allocator.

Deterministically allocates rollout slots across concurrent hills given worker
capabilities and global LLM inference headroom. Pure stdlib, no I/O or clocks.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import cmp_to_key
from math import lcm
from typing import Literal, cast

InferenceTier = Literal["frontier", "oss", "any"]
_VALID_INFERENCE_TIERS: frozenset[str] = frozenset({"frontier", "oss", "any"})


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
    # Fixed-point score fractions for charging successful phase-two dispatches.
    credit_groups: tuple[Mapping[str, int], ...] = field(default=(), compare=False, repr=False)
    # Phase-two winners in order. A member can share grants with zero-based
    # index < its cutoff. This takes O(hills + grants), not O(hills * grants).
    credit_grants: tuple[str, ...] = field(default=(), compare=False, repr=False)
    credit_until: Mapping[str, int] = field(
        default_factory=lambda: _FrozenMapping[str, int]({}), compare=False, repr=False
    )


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
    This defers bucket choice for flexible hills; it does not promise service.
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
) -> tuple[str, bool] | None:
    """Grant a slot and return (sink, shifted), or None if infeasible."""
    path = _find_augmenting_path(
        hill_id, matching_by_hill, worker_remaining, worker_to_hills, spread_context
    )
    if path is None:
        return None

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
    return sink_worker, len(path) > 1


CREDIT_UNIT = 100_000_000_000
CREDIT_LIMIT = 16384 * CREDIT_UNIT  # Absolute wire bound: supervisor tracked capacity.


def credit_limit(group: Mapping[str, int], hills: Mapping[str, HillSpec]) -> int:
    """One upcoming slot plus the group's held load after minimums.

    Only hills whose minimum was met can still contend. Recompute on entry
    so debt from a previously large group cannot monopolize a smaller one.
    """
    held = sum(max(hills[k].active_slots, hills[k].min_slots) for k in group)
    return min(CREDIT_LIMIT, (held + 1) * CREDIT_UNIT)


def valid_credit(value: object) -> int:
    """Balances are optional hints, never grounds to reject an otherwise valid state."""
    return value if type(value) is int and abs(value) <= CREDIT_LIMIT else 0


def _shares(group: list[HillSpec]) -> Mapping[str, int]:
    """One slot in fixed-point units. Preserve positive shares even below resolution."""
    common = lcm(*(h.score_denominator for h in group))
    weights = {h.hill_id: h.score_numerator * (common // h.score_denominator) for h in group}
    total = sum(weights.values())
    units = {k: max(1, w * CREDIT_UNIT // total) for k, w in weights.items()}
    left = CREDIT_UNIT - sum(units.values())
    if left < 0:
        # Group order is descending score. At most 4096 hills in the daemon.
        units[group[0].hill_id] += left
    elif left:
        for k in sorted(weights, key=lambda k: -(weights[k] * CREDIT_UNIT % total))[:left]:
            units[k] += 1
    return _FrozenMapping(units)


def _blocked_hills(
    eligible: set[str],
    hill_ids: tuple[str, ...],
    neighbors: Mapping[str, int],
    remaining: Mapping[str, int],
    assignments: Mapping[str, Mapping[str, int]],
) -> set[str]:
    """Reverse all augmenting paths in one traversal from the free workers.

    A worker's neighbors form a bit set indexed by hill_ids. Merging dense
    neighborhoods then needs no Python loop over every matching edge.
    Even a hill at its maximum can move a slot to free its assigned worker.
    """
    reached = 0
    for w, room in remaining.items():
        if room:
            reached |= neighbors[w]
    blocked = {k for i, k in enumerate(hill_ids) if k in eligible and not (reached >> i) & 1}
    pending = reached
    while pending and blocked:
        bit = pending & -pending
        pending ^= bit
        k = hill_ids[bit.bit_length() - 1]
        blocked.discard(k)
        for w in assignments[k]:
            pending |= neighbors[w] & ~reached
            reached |= neighbors[w]
    return blocked


def _credit_groups(
    contenders: list[HillSpec],
    matching: Mapping[str, tuple[str, ...]],
    remaining: Mapping[str, int],
    allocated: Mapping[str, int],
    occupied: set[str],
    frontier: int,
    oss: int,
    flexible_used: int,
) -> tuple[Mapping[str, int], ...]:
    """Freeze competitors before phase two. Only potentially binding tiers join workers."""
    parent = {k: k for k in matching}

    def root(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    # Include hills with minimums already placed: their slots can move on a shift.
    wanted = {h.hill_id for h in contenders}
    owner: dict[str, str] = {}
    for k, workers in matching.items():
        if not allocated[k] and k not in wanted:
            continue
        for w in workers:
            if remaining[w] or w in occupied:
                parent[root(k)] = root(owner.setdefault(w, k))
    room: dict[str, int] = {}
    for w, k in owner.items():
        r = root(k)
        room[r] = room.get(r, 0) + remaining[w]
    compute = {h.hill_id: root(h.hill_id) for h in contenders}

    def link_if_scarce(members: list[HillSpec], cap: int) -> None:
        # Each cut charges selected fixed tiers at their capacity and
        # bounds the rest by compute. A tier with excess compute must not
        # turn a slack total into a shared bottleneck.
        demand: dict[str, dict[str, int]] = {}
        for h in members:
            by_tier = demand.setdefault(compute[h.hill_id], {})
            t = h.inference_tier
            by_tier[t] = by_tier.get(t, 0) + h.remaining_max_slots - allocated[h.hill_id]
        bound = sum(min(room[r], sum(d.values())) for r, d in demand.items())
        if len({h.inference_tier for h in members}) > 1:
            for cut in ({"frontier"}, {"oss"}, {"frontier", "oss"}):
                fixed = (frontier if "frontier" in cut else 0) + (oss if "oss" in cut else 0)
                rest = sum(
                    min(room[r], sum(n for tier, n in d.items() if tier not in cut))
                    for r, d in demand.items()
                )
                bound = min(bound, fixed + rest)
        if bound > cap:
            for h in members[1:]:
                parent[root(h.hill_id)] = root(members[0].hill_id)

    for tier, cap in (("frontier", frontier), ("oss", oss)):
        link_if_scarce([h for h in contenders if h.inference_tier == tier], cap)
    if flexible_used or any(h.inference_tier == "any" for h in contenders):
        link_if_scarce(contenders, frontier + oss - flexible_used)
    groups: dict[str, list[HillSpec]] = {}
    for h in contenders:
        groups.setdefault(root(h.hill_id), []).append(h)
    return tuple(_shares(group) for group in groups.values() if len(group) > 1)


def allocate_portfolio(
    hills: Iterable[HillSpec],
    workers: Iterable[WorkerCapability],
    headroom: PoolHeadroom,
    *,
    credit: Mapping[str, int] | None = None,
    total_limit: int | None = None,
    placement_strategy: Literal["spread", "pack"] = "spread",
) -> AllocationPlan:
    """Deterministically allocate new rollout slots across active hills.

    ``total_limit`` optionally caps combined headroom (e.g. daemon reservation
    space) without choosing which inference tier must give up the excess.
    ``capped_by_inference`` is also true when only ``total_limit`` prevents
    a further otherwise placeable grant.

    1. Excludes unhealthy, draining, and witness-only workers.
    2. Skips manual pauses, stalled hills and open infrastructure circuits.
    3. Accounts for each hill's already-running ``active_slots`` via remaining
       minimum need ``max(0, min_slots - active_slots)`` and ceiling
       ``max(0, max_slots - active_slots)``.
    4. Enforces separate ``frontier`` vs ``oss`` inference headroom budgets via
       exact 2-bucket feasibility bounds without preassigning flexible hills.
    5. Uses deterministic augmenting-path matching over the hill-worker bipartite
       graph so overlapping worker tag sets never strand feasible hills.
    6. Satisfies remaining ``min_slots`` in effective-score descending order
       (tie-break ``hill_id``), then orders feasible slots by (held + new + 1/2 - credit)
       divided by effective score. Credit is in CREDIT_UNIT ticks per slot;
       callers omitting it get zero, with no fairness across identical calls.
    7. Spreads across least-utilized workers by default. ``pack`` retains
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
    # Virtual flexible reservations reduce only the total Hall bound. Both
    # tiers can still contend, including for the final tracked reservation.
    any_used = (
        0 if total_limit is None else max(0, total_cap - _require_int(total_limit, "total_limit"))
    )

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

    # Phase 2: merge one-slot queues. The relative order of two hills does not
    # depend on any other queue's budget. Once infeasible, a grant stays so:
    # deleting later grants from a feasible matching would give an earlier one.
    def inference(h: HillSpec) -> tuple[int, int, int] | None:
        return _consume_inference_slot(
            h.inference_tier,
            frontier_cap=frontier_cap,
            oss_cap=oss_cap,
            frontier_used=frontier_used,
            oss_used=oss_used,
            any_used=any_used,
        )

    contenders = [
        h
        for h in active_hills
        if allocated[h.hill_id] < h.remaining_max_slots
        and inference(h) is not None
        and _find_augmenting_path(h.hill_id, matching_by_hill, worker_remaining, worker_to_hills)
        is not None
    ]
    groups = _credit_groups(
        contenders,
        matching_by_hill,
        worker_remaining,
        allocated,
        {w for w, placed in worker_to_hills.items() if placed},
        frontier_cap - frontier_used,
        oss_cap - oss_used,
        any_used,
    )
    by_id = {h.hill_id: h for h in contenders}
    balances = dict.fromkeys(by_id, 0)
    if credit is not None:
        for group in groups:
            limit = credit_limit(group, by_id)
            for k in group:
                balances[k] = max(-limit, min(limit, valid_credit(credit.get(k))))

    def midpoint(h: HillSpec) -> int:
        held = h.active_slots + allocated[h.hill_id]
        return ((2 * held + 1) * CREDIT_UNIT - 2 * balances[h.hill_id]) * h.score_denominator

    def compare(a: HillSpec, b: HillSpec) -> int:
        diff = midpoint(a) * b.score_numerator - midpoint(b) * a.score_numerator
        return diff or _compare_hills(a, b)

    grants: list[str] = []
    until: dict[str, int] = {}
    eligible = {k for group in groups for k in group}
    hill_ids = tuple(matching_by_hill)
    neighbors = dict.fromkeys(worker_remaining, 0)
    if eligible:
        for i, k in enumerate(hill_ids):
            bit = 1 << i
            for w in matching_by_hill[k]:
                neighbors[w] |= bit

    queue = sorted(contenders, key=cmp_to_key(compare), reverse=True)
    while queue and frontier_used + oss_used + any_used < total_cap:
        hill = queue.pop()
        next_usage = inference(hill)
        if next_usage is None:
            continue
        placement = _try_assign_one_slot(
            hill.hill_id,
            matching_by_hill,
            worker_remaining,
            assignments,
            worker_to_hills,
            spread_context,
        )
        if placement is None:
            continue
        sink, shifted = placement
        frontier_used, oss_used, any_used = next_usage
        allocated[hill.hill_id] += 1
        grants.append(hill.hill_id)
        if allocated[hill.hill_id] == hill.remaining_max_slots and hill.hill_id in eligible:
            until[hill.hill_id] = len(grants)
            eligible.remove(hill.hill_id)
        if (hill.inference_tier == "frontier" and frontier_used == frontier_cap) or (
            hill.inference_tier == "oss" and oss_used == oss_cap
        ):
            for k in tuple(eligible):
                if by_id[k].inference_tier == hill.inference_tier:
                    until[k] = len(grants)
                    eligible.remove(k)
        # Moving a slot removes a backward edge from a full worker. Even
        # with room at the sink, another hill may have lost its only path.
        if (
            eligible
            and (shifted or not worker_remaining[sink])
            and frontier_used + oss_used + any_used < total_cap
        ):
            for k in _blocked_hills(eligible, hill_ids, neighbors, worker_remaining, assignments):
                until[k] = len(grants)
                eligible.remove(k)
        if allocated[hill.hill_id] < hill.remaining_max_slots:
            lo, hi = 0, len(queue)
            while lo < hi:
                mid = (lo + hi) // 2
                if compare(hill, queue[mid]) < 0:
                    lo = mid + 1
                else:
                    hi = mid
            queue.insert(lo, hill)

    for k in sorted(eligible):
        until[k] = len(grants)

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
        credit_groups=groups,
        credit_grants=tuple(grants),
        credit_until=_FrozenMapping(dict(sorted(until.items()))),
    )
