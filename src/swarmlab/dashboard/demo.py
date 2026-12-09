"""In-process FlashProve cluster telemetry simulator for the dashboard demo mode.

The simulator produces JSON-compatible dictionaries that mirror the
``ClusterStateSnapshot`` shape served by the cluster coordinator at
``GET /api/state``. It is deterministic for a given seed and tick sequence so
tests can assert on stable structure. It never touches the network or disk.
"""

from __future__ import annotations

import hashlib
import random
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Final

JsonDict = dict[str, object]

NODE_COUNT: Final = 6
CLUSTER_NAME: Final = "swarmlab-demo"
PHASES: Final = ("thinking", "patching", "compiling", "witness-vm", "recorded")
PROBLEMS: Final = ("flashprove-q24", "flashprove-q31", "flashprove-softmax-fused")
MODELS: Final = ("open-coder-32b", "reasoner-70b", "patch-small-8b")
BACKENDS: Final = ("local-vllm-a", "local-vllm-b", "remote-pool")
CONTRIBUTORS: Final = ("agent-aurora", "agent-basalt", "agent-cobalt", "agent-delta", "agent-ember")
RAM_TOTAL_GIB: Final = 251.6
MAX_BUILD_LOCKS: Final = 3
SLOTS_PER_NODE: Final = 4

# Mean seconds spent in each phase before advancing.
PHASE_SECONDS: Final = {
    "thinking": 14.0,
    "patching": 6.0,
    "compiling": 9.0,
    "witness-vm": 7.0,
    "recorded": 3.0,
}

# Starting best metric per problem (lower is better: kernel latency in microseconds).
START_METRIC: Final = {
    "flashprove-q24": 412.0,
    "flashprove-q31": 268.5,
    "flashprove-softmax-fused": 96.25,
}


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _sha(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


@dataclass
class _Rollout:
    rollout_id: str
    node_id: str
    problem_id: str
    worker_slot: str
    model_name: str
    phase_index: int = 0
    phase_elapsed: float = 0.0
    phase_target: float = 10.0
    elapsed_seconds: float = 0.0
    tokens_used: int = 0
    attempt_id: str | None = None
    latest_verifier_line: str = ""
    verdict: str = ""
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def phase(self) -> str:
        return PHASES[self.phase_index]


@dataclass
class _Node:
    node_id: str
    status: str = "online"
    cpu_load_pct: float = 30.0
    ram_used_gib: float = 60.0
    tmpfs_used_pct: float = 12.0
    last_flush: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_hb: datetime = field(default_factory=lambda: datetime.now(UTC))
    status_ticks: int = 0


@dataclass
class _Backend:
    name: str
    total_requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    active: int = 0
    tps: float = 0.0
    cache_hit: float | None = 0.0
    latency_ms: float = 800.0
    errors: int = 0


@dataclass
class _Frontier:
    problem_id: str
    best_metric: float
    best_attempt_id: str
    contributor_id: str
    marginal_delta: float
    updated_at: datetime


class ClusterSimulator:
    """Realistic but synthetic 6-node FlashProve cluster telemetry generator."""

    def __init__(self, *, seed: int = 7, start: datetime | None = None) -> None:
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self._now = start or datetime.now(UTC)
        self._counter = 0
        self._nodes = [_Node(node_id=f"swarm-node-{i}") for i in range(1, NODE_COUNT + 1)]
        for node in self._nodes:
            node.cpu_load_pct = self._rng.uniform(25.0, 70.0)
            node.ram_used_gib = self._rng.uniform(40.0, 120.0)
            node.tmpfs_used_pct = self._rng.uniform(5.0, 30.0)
            node.last_flush = self._now
            node.last_hb = self._now
        self._backends = [_Backend(name=name) for name in BACKENDS]
        self._backends[2].cache_hit = None
        self._frontier: dict[str, _Frontier] = {}
        for problem in PROBLEMS:
            self._frontier[problem] = _Frontier(
                problem_id=problem,
                best_metric=START_METRIC[problem],
                best_attempt_id=_sha(f"seed:{problem}"),
                contributor_id="baseline",
                marginal_delta=0.0,
                updated_at=self._now,
            )
        self._rollouts: list[_Rollout] = []
        for node in self._nodes:
            for slot in range(SLOTS_PER_NODE):
                rollout = self._new_rollout(node.node_id, slot)
                # Stagger phases so the first snapshot is already varied.
                rollout.phase_index = self._rng.randrange(0, len(PHASES) - 1)
                rollout.elapsed_seconds = self._rng.uniform(5.0, 90.0)
                rollout.tokens_used = int(rollout.elapsed_seconds * self._rng.uniform(120, 260))
                self._enter_phase(rollout)
                self._rollouts.append(rollout)

    @property
    def now(self) -> datetime:
        return self._now

    def _next_id(self) -> int:
        self._counter += 1
        return self._counter

    def _new_rollout(self, node_id: str, slot: int) -> _Rollout:
        serial = self._next_id()
        return _Rollout(
            rollout_id=f"ro-{serial:05d}",
            node_id=node_id,
            problem_id=self._rng.choice(PROBLEMS),
            worker_slot=f"{node_id}/slot-{slot}",
            model_name=self._rng.choice(MODELS),
            updated_at=self._now,
        )

    def _enter_phase(self, rollout: _Rollout) -> None:
        mean = PHASE_SECONDS[rollout.phase]
        rollout.phase_elapsed = 0.0
        rollout.phase_target = max(1.0, self._rng.gauss(mean, mean * 0.3))
        rollout.updated_at = self._now
        phase = rollout.phase
        if phase == "thinking":
            rollout.latest_verifier_line = "awaiting proposal"
        elif phase == "patching":
            rollout.attempt_id = _sha(f"{rollout.rollout_id}:{self._counter}")
            files = self._rng.randint(1, 3)
            rollout.latest_verifier_line = (
                f"patch_guard ok: {files} file(s), 0 frozen paths touched"
            )
        elif phase == "compiling":
            rollout.latest_verifier_line = "build: nvcc -O3 kernels/attention.cu (lock acquired)"
        elif phase == "witness-vm":
            rollout.latest_verifier_line = (
                f"witness: fresh checkout base_sha={_sha(rollout.problem_id)[:12]} booting microvm"
            )
        elif phase == "recorded":
            self._record_outcome(rollout)

    def _record_outcome(self, rollout: _Rollout) -> None:
        frontier = self._frontier[rollout.problem_id]
        roll = self._rng.random()
        attempt = rollout.attempt_id or _sha(rollout.rollout_id)
        if roll < 0.18:
            rollout.verdict = "rejected"
            reason = self._rng.choice(
                (
                    "oracle mismatch at tile 17 (max abs err 3.1e-02)",
                    "compile error: undefined symbol __flash_fwd_split",
                    "timeout after 120.0s in witness",
                )
            )
            rollout.latest_verifier_line = f"REJECT {attempt[:12]} {reason}"
            return
        candidate = frontier.best_metric * self._rng.uniform(0.985, 1.06)
        if candidate < frontier.best_metric and roll > 0.55:
            delta = frontier.best_metric - candidate
            contributor = self._rng.choice(CONTRIBUTORS)
            self._frontier[rollout.problem_id] = _Frontier(
                problem_id=rollout.problem_id,
                best_metric=round(candidate, 3),
                best_attempt_id=attempt,
                contributor_id=contributor,
                marginal_delta=round(delta, 3),
                updated_at=self._now,
            )
            rollout.verdict = "frontier"
            rollout.latest_verifier_line = (
                f"PASS {attempt[:12]} metric={candidate:.3f}us delta=-{delta:.3f} FRONTIER"
            )
            return
        rollout.verdict = "pass"
        rollout.latest_verifier_line = (
            f"PASS {attempt[:12]} metric={max(candidate, frontier.best_metric):.3f}us "
            "delta=0.000 no marginal credit"
        )

    def tick(self, seconds: float = 1.0) -> None:
        """Advance simulated time by ``seconds`` and mutate telemetry."""
        with self._lock:
            self._now = self._now + timedelta(seconds=seconds)
            self._tick_nodes(seconds)
            self._tick_rollouts(seconds)
            self._tick_backends(seconds)

    def _tick_nodes(self, seconds: float) -> None:
        rng = self._rng
        for node in self._nodes:
            node.status_ticks = max(0, node.status_ticks - 1)
            if node.status_ticks == 0:
                draw = rng.random()
                if node.status == "online" and draw < 0.01:
                    node.status = "degraded"
                    node.status_ticks = rng.randint(8, 20)
                elif node.status == "online" and draw < 0.012:
                    node.status = "offline"
                    node.status_ticks = rng.randint(6, 14)
                elif node.status != "online":
                    node.status = "online"
            if node.status != "offline":
                node.last_hb = self._now
            drift = (55.0 - node.cpu_load_pct) * 0.05
            node.cpu_load_pct = min(99.0, max(2.0, node.cpu_load_pct + drift + rng.gauss(0.0, 4.0)))
            node.ram_used_gib = min(
                RAM_TOTAL_GIB * 0.95, max(20.0, node.ram_used_gib + rng.gauss(0.0, 2.5))
            )
            node.tmpfs_used_pct = min(95.0, max(1.0, node.tmpfs_used_pct + rng.gauss(0.0, 0.8)))
            if (self._now - node.last_flush).total_seconds() >= 30.0 and node.status != "offline":
                node.last_flush = self._now

    def _tick_rollouts(self, seconds: float) -> None:
        offline = {n.node_id for n in self._nodes if n.status == "offline"}
        replaced: list[_Rollout] = []
        for rollout in self._rollouts:
            if rollout.node_id in offline:
                replaced.append(rollout)
                continue
            rollout.elapsed_seconds += seconds
            rollout.phase_elapsed += seconds
            if rollout.phase in ("thinking", "patching"):
                rollout.tokens_used += int(seconds * self._rng.uniform(140, 320))
            if rollout.phase_elapsed < rollout.phase_target:
                continue
            if rollout.phase == "recorded":
                slot = int(rollout.worker_slot.rsplit("-", 1)[1])
                fresh = self._new_rollout(rollout.node_id, slot)
                self._enter_phase(fresh)
                replaced.append(fresh)
                continue
            if rollout.phase == "patching" and not self._lock_available(rollout.node_id):
                rollout.latest_verifier_line = "build: waiting for compile lock"
                continue
            rollout.phase_index += 1
            self._enter_phase(rollout)
            replaced.append(rollout)
        live: dict[str, _Rollout] = {}
        for rollout in self._rollouts:
            live[rollout.worker_slot] = rollout
        for rollout in replaced:
            if rollout.node_id in offline:
                live.pop(rollout.worker_slot, None)
            else:
                live[rollout.worker_slot] = rollout
        # Restore slots on nodes that came back online.
        for node in self._nodes:
            if node.node_id in offline:
                continue
            for slot in range(SLOTS_PER_NODE):
                key = f"{node.node_id}/slot-{slot}"
                if key not in live:
                    fresh = self._new_rollout(node.node_id, slot)
                    self._enter_phase(fresh)
                    live[key] = fresh
        self._rollouts = sorted(live.values(), key=lambda r: r.worker_slot)

    def _lock_available(self, node_id: str) -> bool:
        compiling = sum(
            1 for r in self._rollouts if r.node_id == node_id and r.phase == "compiling"
        )
        return compiling < MAX_BUILD_LOCKS

    def _tick_backends(self, seconds: float) -> None:
        rng = self._rng
        thinking = sum(1 for r in self._rollouts if r.phase in ("thinking", "patching"))
        weights = (0.45, 0.35, 0.20)
        for backend, weight in zip(self._backends, weights, strict=True):
            backend.active = max(0, round(thinking * weight + rng.gauss(0.0, 0.8)))
            new_requests = max(0, round(backend.active * seconds / 4.0 + rng.random()))
            backend.total_requests += new_requests
            prompt = new_requests * rng.randint(2400, 5200)
            completion = int(backend.active * seconds * rng.uniform(55.0, 95.0))
            backend.prompt_tokens += prompt
            backend.completion_tokens += completion
            backend.tps = round(completion / seconds, 1) if seconds > 0 else 0.0
            if backend.cache_hit is not None:
                backend.cache_hit = round(min(98.0, max(40.0, rng.gauss(78.0, 6.0))), 1)
            backend.latency_ms = round(max(120.0, rng.gauss(900.0 + 120.0 * weight, 140.0)), 1)
            if rng.random() < 0.02:
                backend.errors += 1

    def snapshot(self) -> JsonDict:
        """Return a ClusterStateSnapshot-shaped JSON-compatible dictionary."""
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> JsonDict:
        compiling_by_node: dict[str, int] = {}
        vms_by_node: dict[str, int] = {}
        for rollout in self._rollouts:
            if rollout.phase == "compiling":
                compiling_by_node[rollout.node_id] = compiling_by_node.get(rollout.node_id, 0) + 1
            if rollout.phase in ("compiling", "witness-vm"):
                vms_by_node[rollout.node_id] = vms_by_node.get(rollout.node_id, 0) + 1
        nodes: list[JsonDict] = []
        for node in self._nodes:
            offline = node.status == "offline"
            nodes.append(
                {
                    "node_id": node.node_id,
                    "status": node.status,
                    "cpu_load_pct": 0.0 if offline else round(node.cpu_load_pct, 1),
                    "ecc_ram_used_gib": round(node.ram_used_gib, 1),
                    "ecc_ram_total_gib": RAM_TOTAL_GIB,
                    "tmpfs_used_pct": round(node.tmpfs_used_pct, 1),
                    "active_microvms": 0
                    if offline
                    else SLOTS_PER_NODE + vms_by_node.get(node.node_id, 0),
                    "build_lock": {
                        "used": min(MAX_BUILD_LOCKS, compiling_by_node.get(node.node_id, 0)),
                        "max": MAX_BUILD_LOCKS,
                    },
                    "persist_sync_last_flush": _iso(node.last_flush),
                    "last_heartbeat_at": _iso(node.last_hb),
                }
            )
        rollouts: list[JsonDict] = [
            {
                "rollout_id": r.rollout_id,
                "node_id": r.node_id,
                "problem_id": r.problem_id,
                "attempt_id": r.attempt_id,
                "worker_slot": r.worker_slot,
                "model_name": r.model_name,
                "phase": r.phase,
                "elapsed_seconds": round(r.elapsed_seconds, 1),
                "tokens_used": r.tokens_used,
                "latest_verifier_line": r.latest_verifier_line,
                "updated_at": _iso(r.updated_at),
            }
            for r in self._rollouts
        ]
        backends: list[JsonDict] = [
            {
                "backend_name": b.name,
                "active_requests": b.active,
                "total_requests": b.total_requests,
                "total_prompt_tokens": b.prompt_tokens,
                "total_completion_tokens": b.completion_tokens,
                "tokens_per_second": b.tps,
                "prefix_cache_hit_pct": b.cache_hit,
                "avg_latency_ms": b.latency_ms,
                "error_count": b.errors,
            }
            for b in self._backends
        ]
        frontier: list[JsonDict] = [
            {
                "problem_id": f.problem_id,
                "best_metric": f.best_metric,
                "best_attempt_id": f.best_attempt_id,
                "contributor_id": f.contributor_id,
                "marginal_delta": f.marginal_delta,
                "updated_at": _iso(f.updated_at),
            }
            for f in self._frontier.values()
        ]
        online = sum(1 for n in self._nodes if n.status != "offline")
        total_vms = 0
        for entry in nodes:
            value = entry["active_microvms"]
            if isinstance(value, int):
                total_vms += value
        return {
            "cluster_name": CLUSTER_NAME,
            "generated_at": _iso(self._now),
            "node_count": len(self._nodes),
            "online_nodes": online,
            "total_active_microvms": total_vms,
            "nodes": nodes,
            "active_rollouts": rollouts,
            "inference_backends": backends,
            "frontier": frontier,
        }
