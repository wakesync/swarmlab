"""Pure Layer-0 24/7 portfolio scheduler allocator.

Deterministically allocates rollout slots across concurrent hills given worker
capabilities and global LLM inference headroom. Pure stdlib, no I/O or clocks.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cmp_to_key
from math import lcm
from typing import cast


def _require_instance[T](value: object, expected: type[T], name: str) -> T:
    if not isinstance(value, expected):
        raise ValueError(f"{name} must be a {expected.__name__}")
    return value


def _require_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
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


def _require_tags(value: object, name: str) -> frozenset[str]:
    if not isinstance(value, frozenset):
        raise ValueError(f"{name} must be a frozenset[str]")
    tags: set[str] = set()
    for entry in cast(frozenset[object], value):
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(f"{name} entries must be non-empty strings")
        tags.add(entry)
    return frozenset(tags)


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

    def __post_init__(self) -> None:
        _require_nonempty_str(self.worker_id, "worker_id")
        _require_nonempty_str(self.hardware, "hardware")
        _require_tags(self.tags, "tags")
        _require_int(self.max_slots, "max_slots", minimum=0)
        _require_int(self.active_slots, "active_slots", minimum=0)
        _require_bool(self.draining, "draining")
        _require_bool(self.healthy, "healthy")
        _require_bool(self.witness_only, "witness_only")

    @property
    def free_slots(self) -> int:
        return max(0, self.max_slots - self.active_slots)

    @property
    def is_rollout_eligible(self) -> bool:
        return self.healthy and not self.draining and not self.witness_only


@dataclass(frozen=True)
class HillSpec:
    """Scheduling policy and recent progress counters for one optimization hill."""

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
        _require_int(self.consecutive_stalls, "consecutive_stalls", minimum=0)
        _require_int(self.recent_improvements, "recent_improvements", minimum=0)
        _require_int(self.stall_pause_threshold, "stall_pause_threshold", minimum=1)

    @property
    def is_paused(self) -> bool:
        return self.paused or self.consecutive_stalls >= self.stall_pause_threshold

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
    """Global LLM inference slot ceiling across frontier and OSS router tiers."""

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
    """Deterministic portfolio allocation result for one scheduling tick."""

    slots_by_hill: dict[str, int]
    paused_hills: tuple[str, ...]
    total_allocated: int
    available_compute_by_hardware: dict[str, int]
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


def _pick_worker(
    matching_workers: tuple[WorkerCapability, ...],
    worker_remaining: dict[str, int],
) -> str | None:
    """Choose the least-specialized matching worker with remaining capacity.

    Preferring workers with fewer total tags preserves specialized workers
    (e.g. avx512 or high-memory nodes) for hills that require those tags.
    """
    best_id: str | None = None
    best_key: tuple[int, int, str] | None = None
    for worker in matching_workers:
        rem = worker_remaining[worker.worker_id]
        if rem <= 0:
            continue
        key = (len(worker.tags), -rem, worker.worker_id)
        if best_key is None or key < best_key:
            best_key = key
            best_id = worker.worker_id
    return best_id


def allocate_portfolio(
    hills: Iterable[HillSpec],
    workers: Iterable[WorkerCapability],
    headroom: PoolHeadroom,
) -> AllocationPlan:
    """Deterministically allocate rollout slots across active hills.

    1. Excludes unhealthy, draining, and witness-only workers.
    2. Auto-pauses hills with ``paused=True`` or ``consecutive_stalls >= stall_pause_threshold``.
    3. Satisfies ``min_slots`` in effective-score descending order (tie-break ``hill_id``).
    4. Distributes remaining compute capacity proportionally by effective score
       up to each hill's ``max_slots`` and the global inference headroom ceiling.
    """
    _require_instance(headroom, PoolHeadroom, "headroom")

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

    eligible_workers = tuple(w for w in worker_list if w.is_rollout_eligible)
    available_by_hw: dict[str, int] = {}
    for worker in eligible_workers:
        available_by_hw[worker.hardware] = (
            available_by_hw.get(worker.hardware, 0) + worker.free_slots
        )
    available_compute_by_hardware = dict(sorted(available_by_hw.items()))

    worker_remaining: dict[str, int] = {w.worker_id: w.free_slots for w in eligible_workers}

    paused_ids: list[str] = []
    active_unsorted: list[HillSpec] = []
    for hill in hill_list:
        if hill.is_paused:
            paused_ids.append(hill.hill_id)
        else:
            active_unsorted.append(hill)

    paused_hills = tuple(sorted(paused_ids))
    active_hills = tuple(sorted(active_unsorted, key=cmp_to_key(_compare_hills)))

    allocated: dict[str, int] = {
        hill.hill_id: 0 for hill in sorted(hill_list, key=lambda h: h.hill_id)
    }
    matching_by_hill: dict[str, tuple[WorkerCapability, ...]] = {
        hill.hill_id: tuple(
            w
            for w in eligible_workers
            if w.hardware == hill.required_hardware and hill.required_tags <= w.tags
        )
        for hill in active_hills
    }

    inference_remaining = headroom.total_slots

    # Phase 1: satisfy min_slots in effective-score descending order.
    for hill in active_hills:
        matching = matching_by_hill[hill.hill_id]
        while allocated[hill.hill_id] < hill.min_slots and inference_remaining > 0:
            chosen = _pick_worker(matching, worker_remaining)
            if chosen is None:
                break
            worker_remaining[chosen] -= 1
            allocated[hill.hill_id] += 1
            inference_remaining -= 1

    # Phase 2: proportional water-filling of remaining compute up to max_slots and inference headroom.
    while inference_remaining > 0:
        demand_hills = [
            hill
            for hill in active_hills
            if allocated[hill.hill_id] < hill.max_slots
            and any(worker_remaining[w.worker_id] > 0 for w in matching_by_hill[hill.hill_id])
        ]
        if not demand_hills:
            break

        union_worker_ids = {
            w.worker_id
            for hill in demand_hills
            for w in matching_by_hill[hill.hill_id]
            if worker_remaining[w.worker_id] > 0
        }
        union_free_slots = sum(worker_remaining[wid] for wid in union_worker_ids)
        remaining_hill_headroom = sum(
            hill.max_slots - allocated[hill.hill_id] for hill in demand_hills
        )
        budget = min(inference_remaining, union_free_slots, remaining_hill_headroom)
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
            remainder_order = sorted(
                demand_hills,
                key=lambda h: (-remainders[h.hill_id], -weights[h.hill_id], h.hill_id),
            )
            for hill in remainder_order[:leftover]:
                grants[hill.hill_id] += 1

        progressed = False
        for hill in demand_hills:
            target = min(grants[hill.hill_id], hill.max_slots - allocated[hill.hill_id])
            if target <= 0:
                continue
            matching = matching_by_hill[hill.hill_id]
            granted_now = 0
            while granted_now < target and inference_remaining > 0:
                chosen = _pick_worker(matching, worker_remaining)
                if chosen is None:
                    break
                worker_remaining[chosen] -= 1
                allocated[hill.hill_id] += 1
                inference_remaining -= 1
                granted_now += 1
                progressed = True

        if not progressed:
            break

    capped_by_inference = inference_remaining == 0 and any(
        allocated[hill.hill_id] < hill.max_slots
        and any(worker_remaining[w.worker_id] > 0 for w in matching_by_hill[hill.hill_id])
        for hill in active_hills
    )

    return AllocationPlan(
        slots_by_hill=allocated,
        paused_hills=paused_hills,
        total_allocated=sum(allocated.values()),
        available_compute_by_hardware=available_compute_by_hardware,
        capped_by_inference=capped_by_inference,
    )
