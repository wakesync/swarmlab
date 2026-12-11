"""24/7 multi-purpose fleet runner for live microVM agents across the worker cluster.

``FleetRunner`` fans ``LiveMicroVMAgent`` rollouts out over a pool of worker
daemons (``robot-swarm-1..6`` at ``http://10.77.0.X:18910``):

- Health-checks every worker and routes each rollout session to the
  least-loaded healthy node, then replays the submission on a *different*
  healthy node when one exists so the Witness microVM is independent of the
  microVM the agent worked in.
- Enforces a cluster-wide hard USD cap (``max_budget_usd``) through a parent
  :class:`~swarmlab.harness.live_agent.BudgetMeter`; every rollout additionally
  has its own per-run cap.
- Replays the ledger frontier after every verdict and hands the current best
  verified metric plus a short hint summary to subsequent workers.
- Writes an atomically replaced JSON status snapshot (``ClusterStateSnapshot``
  compatible ``cluster_state`` block) and a ``SwarmEvent`` telemetry stream
  (SQLite WAL :class:`~swarmlab.telemetry.store.TelemetryStore`), and can serve
  ``GET /api/state`` + ``GET /api/events`` so
  ``python -m swarmlab.dashboard --coordinator-url`` shows live runs.

Run bounded with ``--episodes N`` or continuously with ``--daemon``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import queue
import re
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from swarmlab.cluster.config import (
    ClusterStateSnapshot,
    FrontierUpdate,
    NodeTelemetry,
    RolloutPhase,
    RolloutTelemetry,
)
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import (
    LedgerStore,
    ProblemSpec,
    RecordNotFoundError,
    Verdict,
    compute_frontier,
)
from swarmlab.harness.live_agent import (
    AgentLimits,
    BudgetMeter,
    ChatClient,
    FrontierHint,
    LiveMicroVMAgent,
    LiveRunOutcome,
    ModelPricing,
    OpenAICompatibleLLMClient,
    RemoteWorkerClient,
    RepoSource,
    SubmissionGate,
    VMShape,
    WorkerError,
    WorkerHealth,
)
from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig
from swarmlab.telemetry.schema import RUN_ID_PATTERN, EventKind
from swarmlab.telemetry.store import TelemetryStore

__all__ = [
    "FleetConfig",
    "FleetRunner",
    "FleetSummary",
    "FleetTask",
    "NodePool",
    "NodeState",
    "build_parser",
    "main",
]

_NODE_ID_RE = re.compile(r"[^a-z0-9._-]+")
_HINT_DIFF_CHARS = 1500


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _node_slug(text: str) -> str:
    slug = _NODE_ID_RE.sub("-", text.lower()).strip("-.") or "node"
    if not slug[0].isalnum():
        slug = "n" + slug
    return slug[:64]


# ---------------------------------------------------------------------------
# Node pool
# ---------------------------------------------------------------------------


@dataclass
class NodeState:
    url: str
    client: RemoteWorkerClient
    health: WorkerHealth | None = None
    healthy: bool = False
    inflight: int = 0
    last_error: str | None = None
    last_checked: float = 0.0
    failures: int = 0

    @property
    def node_id(self) -> str:
        return _node_slug(self.health.node if self.health else self.url)

    def load(self) -> tuple[float, int]:
        health = self.health
        if health is None or health.max_sessions <= 0:
            return (1.0, self.inflight)
        used = max(health.active_sessions, self.inflight)
        return (used / health.max_sessions, -health.ram_free_mib)

    def has_capacity(self) -> bool:
        health = self.health
        if not self.healthy or health is None:
            return False
        return max(health.active_sessions, self.inflight) < health.max_sessions


class NodePool:
    """Health-checked worker pool with least-loaded routing and local in-flight accounting."""

    def __init__(
        self,
        urls: Sequence[str],
        *,
        token: str | None = None,
        timeout_s: float = 30.0,
        health_ttl_s: float = 5.0,
        client_factory: Callable[[str], RemoteWorkerClient] | None = None,
    ) -> None:
        if not urls:
            raise ValueError("at least one worker URL is required")

        def default_factory(url: str) -> RemoteWorkerClient:
            return RemoteWorkerClient(url, token=token, timeout_s=timeout_s)

        factory = client_factory or default_factory
        self._nodes = [NodeState(url=u, client=factory(u)) for u in dict.fromkeys(urls)]
        self._lock = threading.Lock()
        self._ttl = health_ttl_s
        self._cond = threading.Condition(self._lock)

    @property
    def nodes(self) -> tuple[NodeState, ...]:
        return tuple(self._nodes)

    def refresh(self, *, force: bool = False) -> None:
        now = time.monotonic()
        for node in self._nodes:
            if not force and now - node.last_checked < self._ttl:
                continue
            try:
                health = node.client.health()
            except WorkerError as exc:
                with self._lock:
                    node.healthy, node.last_error = False, str(exc)
                    node.failures += 1
                    node.last_checked = now
                continue
            with self._lock:
                node.health = health
                node.healthy = health.ok
                node.last_error = None if health.ok else "worker reported not ok"
                node.last_checked = now
                node.failures = 0 if health.ok else node.failures + 1

    def healthy_nodes(self) -> list[NodeState]:
        with self._lock:
            return [n for n in self._nodes if n.healthy]

    def acquire(self, *, exclude: str | None = None, timeout_s: float = 30.0) -> NodeState | None:
        """Reserve one in-flight slot on the least-loaded healthy node with capacity."""
        deadline = time.monotonic() + timeout_s
        while True:
            self.refresh()
            with self._lock:
                candidates = [n for n in self._nodes if n.has_capacity() and n.url != exclude]
                if candidates:
                    best = min(candidates, key=lambda n: (n.load(), n.url))
                    best.inflight += 1
                    return best
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(min(remaining, max(0.05, self._ttl / 2)))

    def release(self, node: NodeState, *, failed: bool = False) -> None:
        with self._lock:
            node.inflight = max(0, node.inflight - 1)
            if failed:
                node.failures += 1
                node.healthy = node.failures < 3 and node.healthy
                node.last_checked = 0.0
            self._cond.notify_all()

    def pick_witness(self, session_url: str) -> NodeState | None:
        """Least-loaded healthy node other than ``session_url`` (falls back to any healthy)."""
        with self._lock:
            healthy = [n for n in self._nodes if n.healthy]
            others = [n for n in healthy if n.url != session_url]
            pool = others or healthy
            return min(pool, key=lambda n: (n.load(), n.url)) if pool else None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FleetTask:
    """One verifiable problem the fleet works on, with its repo source and gate."""

    problem: ProblemSpec
    source: RepoSource
    gate: SubmissionGate = field(default_factory=PatchGuardGate)
    weight: int = 1


type LLMFactory = Callable[[int], ChatClient]


@dataclass(frozen=True)
class FleetConfig:
    tasks: tuple[FleetTask, ...]
    worker_urls: tuple[str, ...]
    llm_factory: LLMFactory
    ledger_root: Path
    concurrency: int = 4
    episodes: int | None = 1
    daemon: bool = False
    max_budget_usd: float = 5.0
    limits: AgentLimits = field(default_factory=AgentLimits)
    shape: VMShape = field(default_factory=VMShape)
    worker_token: str | None = None
    worker_timeout_s: float = 30.0
    status_path: Path | None = None
    telemetry_db: Path | None = None
    run_id: str = "fleet"
    tool_mode: Literal["native", "json"] = "native"
    acquire_timeout_s: float = 60.0
    idle_backoff_s: float = 5.0
    max_consecutive_errors: int = 20

    def __post_init__(self) -> None:
        if not self.tasks:
            raise ValueError("at least one task is required")
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if not self.daemon and (self.episodes is None or self.episodes < 1):
            raise ValueError("bounded mode requires episodes >= 1")
        if not math.isfinite(self.max_budget_usd) or self.max_budget_usd < 0:
            raise ValueError("max_budget_usd must be finite and non-negative")
        if not re.fullmatch(RUN_ID_PATTERN, self.run_id):
            raise ValueError("run_id must match the SwarmEvent run id pattern")


@dataclass
class FleetSummary:
    episodes_started: int = 0
    episodes_finished: int = 0
    submitted: int = 0
    passed: int = 0
    rejected: int = 0
    errors: int = 0
    promoted: int = 0
    cost_usd: float = 0.0
    stop_reason: str = ""
    verdicts: dict[str, int] = field(default_factory=dict[str, int])
    best: dict[str, float | None] = field(default_factory=dict[str, float | None])

    def to_dict(self) -> dict[str, object]:
        return {
            "episodes_started": self.episodes_started,
            "episodes_finished": self.episodes_finished,
            "submitted": self.submitted,
            "passed": self.passed,
            "rejected": self.rejected,
            "errors": self.errors,
            "promoted": self.promoted,
            "cost_usd": round(self.cost_usd, 8),
            "stop_reason": self.stop_reason,
            "verdicts": dict(sorted(self.verdicts.items())),
            "best": dict(sorted(self.best.items())),
        }


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


_EVENT_KINDS: dict[str, EventKind] = {
    "vm.session": EventKind.VM_LIFECYCLE,
    "llm.turn": EventKind.LLM_TURN,
    "tool.exec": EventKind.TOOL_EXEC,
    "oracle.started": EventKind.ORACLE_VERDICT,
    "oracle.verdict": EventKind.ORACLE_VERDICT,
    "frontier.update": EventKind.FRONTIER_UPDATE,
    "run.lifecycle": EventKind.RUN_LIFECYCLE,
    "metric.sample": EventKind.METRIC_SAMPLE,
}


class _TelemetryWriter:
    """Single-threaded SwarmEvent writer (SQLite connections are thread-bound)."""

    def __init__(self, path: Path, run_id: str) -> None:
        self._path = path
        self._run_id = run_id
        self._queue: queue.Queue[tuple[str, dict[str, object], dict[str, str | None]] | None] = (
            queue.Queue(maxsize=100_000)
        )
        self._started = time.monotonic()
        self._ready = threading.Event()
        self._error: str | None = None
        self._thread = threading.Thread(target=self._run, name="fleet-telemetry", daemon=True)
        self._thread.start()
        self._ready.wait(10)
        if self._error:
            raise RuntimeError(self._error)

    def emit(self, kind: str, payload: dict[str, object], **identity: str | None) -> None:
        try:
            self._queue.put_nowait((kind, payload, identity))
        except queue.Full:
            return

    def _run(self) -> None:
        try:
            store = TelemetryStore(self._path)
        except Exception as exc:
            self._error = f"telemetry store unavailable: {type(exc).__name__}"
            self._ready.set()
            return
        self._ready.set()
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    return
                kind, payload, identity = item
                elapsed_ms = int((time.monotonic() - self._started) * 1000)
                try:
                    store.append(
                        self._run_id,
                        kind=_EVENT_KINDS.get(kind, EventKind.METRIC_SAMPLE),
                        tick=elapsed_ms // 1000,
                        ts_ms=int(time.time() * 1000),
                        payload={"event": kind, **payload},
                        node_id=identity.get("node_id"),
                        vm_id=identity.get("vm_id"),
                        agent_id=identity.get("agent_id"),
                        model_id=identity.get("model_id"),
                    )
                except Exception:
                    # Telemetry is best-effort and must never stop the fleet.
                    continue
        finally:
            store.close()

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=30)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


@dataclass
class _ActiveRollout:
    rollout_id: str
    node_id: str
    problem_id: str
    worker_slot: str
    model_name: str
    started: float
    phase: RolloutPhase = RolloutPhase.THINKING
    tokens: int = 0
    attempt_id: str | None = None
    last_line: str = ""


@dataclass
class _Frontier:
    best_metric: float | None
    best_attempt_id: str | None
    contributor_id: str | None
    marginal_delta: float
    summary: str
    updated_at: datetime


class FleetRunner:
    """Concurrent live-agent dispatcher with budget, frontier sharing, and telemetry."""

    def __init__(
        self,
        config: FleetConfig,
        *,
        pool: NodePool | None = None,
    ) -> None:
        self._config = config
        self._pool = pool or NodePool(
            config.worker_urls, token=config.worker_token, timeout_s=config.worker_timeout_s
        )
        self._budget = BudgetMeter(config.max_budget_usd)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._ledger_lock = threading.Lock()
        self._summary = FleetSummary()
        self._active: dict[str, _ActiveRollout] = {}
        self._frontiers: dict[str, _Frontier] = {}
        self._task_cycle = itertools.cycle(
            [t for t in config.tasks for _ in range(max(1, t.weight))]
        )
        self._episode_counter = itertools.count()
        self._consecutive_errors = 0
        self._telemetry: _TelemetryWriter | None = None
        self._started_at = _now_iso()
        self._status_server: _StatusServer | None = None
        for task in config.tasks:
            self._refresh_frontier(task.problem)

    @property
    def budget(self) -> BudgetMeter:
        return self._budget

    @property
    def summary(self) -> FleetSummary:
        return self._summary

    @property
    def pool(self) -> NodePool:
        return self._pool

    def stop(self, reason: str = "stopped") -> None:
        with self._lock:
            if not self._summary.stop_reason:
                self._summary.stop_reason = reason
        self._stop.set()

    # -- frontier ---------------------------------------------------------

    def _refresh_frontier(self, problem: ProblemSpec) -> _Frontier:
        store = LedgerStore(self._config.ledger_root)
        with self._ledger_lock:
            attempts = store.list_attempts(problem.problem_id)
            receipts = store.list_receipts(problem.problem_id)
        snapshot = compute_frontier(problem, attempts, receipts)
        summary = ""
        contributor = None
        delta = 0.0
        if snapshot.best_attempt_id is not None:
            try:
                best = store.load_attempt(snapshot.best_attempt_id)
            except (RecordNotFoundError, ValueError):
                best = None
            if best is not None:
                contributor = best.contributor_id
                diff = best.patch_diff
                if len(diff) > _HINT_DIFF_CHARS:
                    diff = diff[:_HINT_DIFF_CHARS] + "\n...[diff truncated]"
                summary = (
                    f"best attempt {best.attempt_id[:16]} by {best.contributor_id} "
                    f"(metric {snapshot.best_metric}): {best.hypothesis[:600]}\n"
                    f"verified diff:\n{diff}"
                )
            if snapshot.frontier_history:
                delta = snapshot.frontier_history[-1].marginal_delta
        frontier = _Frontier(
            best_metric=snapshot.best_metric,
            best_attempt_id=snapshot.best_attempt_id,
            contributor_id=contributor,
            marginal_delta=delta,
            summary=summary,
            updated_at=datetime.now(UTC),
        )
        with self._lock:
            self._frontiers[problem.problem_id] = frontier
            self._summary.best[problem.problem_id] = snapshot.best_metric
        return frontier

    def frontier_hint(self, problem_id: str) -> FrontierHint | None:
        with self._lock:
            frontier = self._frontiers.get(problem_id)
        if frontier is None:
            return None
        return FrontierHint(frontier.best_metric, frontier.best_attempt_id, frontier.summary)

    # -- status -----------------------------------------------------------

    def cluster_state(self) -> ClusterStateSnapshot:
        nodes: list[NodeTelemetry] = []
        now = datetime.now(UTC)
        for node in self._pool.nodes:
            health = node.health
            status: Literal["online", "degraded", "offline"] = (
                "online" if node.healthy else ("degraded" if health else "offline")
            )
            active = max(health.active_sessions if health else 0, node.inflight)
            pct = 0.0
            if health and health.max_sessions > 0:
                pct = min(100.0, 100.0 * active / health.max_sessions)
            nodes.append(
                NodeTelemetry(
                    node_id=node.node_id,
                    status=status,
                    cpu_load_pct=pct,
                    active_microvms=active,
                    last_heartbeat_at=now if node.healthy else None,
                )
            )
        with self._lock:
            rollouts = [
                RolloutTelemetry(
                    rollout_id=r.rollout_id,
                    node_id=r.node_id,
                    problem_id=r.problem_id,
                    attempt_id=r.attempt_id,
                    worker_slot=r.worker_slot,
                    model_name=r.model_name,
                    phase=r.phase,
                    elapsed_seconds=max(0.0, time.monotonic() - r.started),
                    tokens_used=r.tokens,
                    latest_verifier_line=r.last_line[:200],
                    updated_at=now,
                )
                for r in self._active.values()
            ]
            frontier = [
                FrontierUpdate(
                    problem_id=pid,
                    best_metric=f.best_metric,
                    best_attempt_id=f.best_attempt_id,
                    contributor_id=f.contributor_id or "unknown",
                    marginal_delta=max(0.0, f.marginal_delta),
                    updated_at=f.updated_at,
                )
                for pid, f in sorted(self._frontiers.items())
                if f.best_metric is not None and f.best_attempt_id is not None
            ]
        online = sum(1 for n in nodes if n.status == "online")
        return ClusterStateSnapshot(
            cluster_name=f"swarmlab-fleet-{self._config.run_id}",
            generated_at=now,
            node_count=len(nodes),
            online_nodes=online,
            total_active_microvms=sum(n.active_microvms for n in nodes),
            nodes=tuple(nodes),
            active_rollouts=tuple(rollouts),
            inference_backends=(),
            frontier=tuple(frontier),
        )

    def status(self) -> dict[str, object]:
        with self._lock:
            summary = self._summary.to_dict()
        return {
            "schema": "swarmlab.fleet-status.v1",
            "run_id": self._config.run_id,
            "started_at": self._started_at,
            "updated_at": _now_iso(),
            "mode": "daemon" if self._config.daemon else "episodes",
            "episodes_target": None if self._config.daemon else self._config.episodes,
            "concurrency": self._config.concurrency,
            "budget": {
                "cap_usd": self._budget.cap_usd,
                "spent_usd": round(self._budget.spent_usd, 8),
                "remaining_usd": round(self._budget.remaining_usd, 8),
            },
            "summary": summary,
            "nodes": [
                {
                    "url": n.url,
                    "node_id": n.node_id,
                    "healthy": n.healthy,
                    "inflight": n.inflight,
                    "active_sessions": n.health.active_sessions if n.health else None,
                    "max_sessions": n.health.max_sessions if n.health else None,
                    "last_error": n.last_error,
                }
                for n in self._pool.nodes
            ],
            "cluster_state": self.cluster_state().model_dump(mode="json"),
        }

    def write_status(self) -> None:
        path = self._config.status_path
        if path is None:
            return
        data = (json.dumps(self.status(), indent=1, sort_keys=True) + "\n").encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".status-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def _emit(self, kind: str, payload: dict[str, object], **identity: str | None) -> None:
        if self._telemetry is not None:
            self._telemetry.emit(kind, payload, **identity)

    # -- episodes ---------------------------------------------------------

    def _claim_episode(self) -> int | None:
        with self._lock:
            if self._stop.is_set():
                return None
            if not self._config.daemon:
                target = self._config.episodes or 0
                if self._summary.episodes_started >= target:
                    return None
            self._summary.episodes_started += 1
            return next(self._episode_counter)

    def _budget_stop_check(self, outcome: LiveRunOutcome) -> None:
        if self._budget.exhausted:
            self.stop("cluster budget exhausted")
        elif outcome.status == "budget_exhausted" and outcome.turns == 0:
            # Not even one call fit: either the cluster or the per-run cap is too small.
            self.stop("budget exhausted before first call")

    def run_episode(self, index: int, slot: str) -> LiveRunOutcome | None:
        with self._lock:
            task = next(self._task_cycle)
        problem = task.problem
        node = self._pool.acquire(timeout_s=self._config.acquire_timeout_s)
        if node is None:
            with self._lock:
                self._summary.episodes_started -= 1
                self._consecutive_errors += 1
                too_many = self._consecutive_errors >= self._config.max_consecutive_errors
            if too_many:
                self.stop("no healthy worker capacity")
            else:
                self._stop.wait(self._config.idle_backoff_s)
            return None
        witness = self._pool.pick_witness(node.url) or node
        llm = self._config.llm_factory(index)
        model_name = llm.model_info.model_name
        rollout_id = f"{self._config.run_id}-{index:06d}"
        agent_id = f"{slot}-{index:06d}"
        active = _ActiveRollout(
            rollout_id=rollout_id,
            node_id=node.node_id,
            problem_id=problem.problem_id,
            worker_slot=slot,
            model_name=model_name,
            started=time.monotonic(),
        )
        with self._lock:
            self._active[rollout_id] = active

        def on_event(kind: str, payload: dict[str, object]) -> None:
            with self._lock:
                if kind == "llm.turn":
                    active.phase = RolloutPhase.PATCHING
                    tokens = payload.get("prompt_tokens", 0), payload.get("completion_tokens", 0)
                    active.tokens += sum(t for t in tokens if isinstance(t, int))
                elif kind == "tool.exec":
                    active.phase = RolloutPhase.COMPILING
                    active.last_line = f"{payload.get('tool')} exit={payload.get('exit_code')}"
                elif kind == "oracle.started":
                    active.phase = RolloutPhase.WITNESS_VM
                    attempt_id = payload.get("attempt_id")
                    active.attempt_id = attempt_id if isinstance(attempt_id, str) else None
                elif kind == "oracle.verdict":
                    active.phase = RolloutPhase.RECORDED
                    active.last_line = f"verdict={payload.get('verdict')}"
            self._emit(
                kind,
                {"rollout_id": rollout_id, "problem_id": problem.problem_id, **payload},
                node_id=node.node_id,
                agent_id=agent_id,
                model_id=model_name,
            )

        hint = self.frontier_hint(problem.problem_id)
        agent = LiveMicroVMAgent(
            problem=problem,
            llm=llm,
            worker=node.client,
            witness=witness.client,
            gate=task.gate,
            ledger_root=self._config.ledger_root,
            contributor_id=f"fleet-{_node_slug(model_name)}",
            limits=self._config.limits,
            shape=self._config.shape,
            source=task.source,
            budget=self._budget,
            tool_mode=self._config.tool_mode,
            parent_attempt_id=hint.best_attempt_id if hint else None,
            on_event=on_event,
            ledger_lock=self._ledger_lock,
        )
        failed = False
        try:
            outcome = agent.run(hint)
        except Exception as exc:
            failed = True
            outcome = LiveRunOutcome(
                status="worker_error",
                turns=0,
                cost_usd=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                error=f"agent crashed: {type(exc).__name__}",
            )
        finally:
            with self._lock:
                self._active.pop(rollout_id, None)
        failed = failed or outcome.status == "worker_error"
        self._pool.release(node, failed=failed)
        self._account(problem, outcome)
        self._budget_stop_check(outcome)
        self.write_status()
        return outcome

    def _account(self, problem: ProblemSpec, outcome: LiveRunOutcome) -> None:
        verdict = outcome.verdict
        with self._lock:
            summary = self._summary
            summary.episodes_finished += 1
            summary.cost_usd += outcome.cost_usd
            key = verdict.value if verdict is not None else outcome.status
            summary.verdicts[key] = summary.verdicts.get(key, 0) + 1
            if outcome.receipt is not None:
                summary.submitted += 1
            if verdict is Verdict.PASS:
                summary.passed += 1
            elif verdict in (Verdict.REJECTED_HOSTILE, Verdict.REJECTED_VACUOUS):
                summary.rejected += 1
            if outcome.status in ("worker_error", "llm_error") or verdict in (
                Verdict.ERROR,
                Verdict.TIMEOUT,
            ):
                summary.errors += 1
                self._consecutive_errors += 1
            else:
                self._consecutive_errors = 0
            if outcome.promoted:
                summary.promoted += 1
            too_many = self._consecutive_errors >= self._config.max_consecutive_errors
        if too_many:
            self.stop("too many consecutive errors")
        if outcome.receipt is not None:
            before = self.frontier_hint(problem.problem_id)
            frontier = self._refresh_frontier(problem)
            if before is None or frontier.best_attempt_id != before.best_attempt_id:
                self._emit(
                    "frontier.update",
                    {
                        "problem_id": problem.problem_id,
                        "best_metric": frontier.best_metric,
                        "best_attempt_id": frontier.best_attempt_id,
                        "marginal_delta": frontier.marginal_delta,
                    },
                )

    def _worker_loop(self, slot: str) -> None:
        while not self._stop.is_set():
            index = self._claim_episode()
            if index is None:
                return
            self.run_episode(index, slot)

    def run(self) -> FleetSummary:
        config = self._config
        if config.telemetry_db is not None:
            self._telemetry = _TelemetryWriter(config.telemetry_db, config.run_id)
        self._pool.refresh(force=True)
        self._emit(
            "run.lifecycle",
            {
                "phase": "fleet_started",
                "concurrency": config.concurrency,
                "nodes": len(self._pool.nodes),
                "healthy_nodes": len(self._pool.healthy_nodes()),
                "max_budget_usd": config.max_budget_usd,
                "problems": [t.problem.problem_id for t in config.tasks],
            },
        )
        self.write_status()
        status_stop = threading.Event()
        ticker = threading.Thread(
            target=self._status_ticker, args=(status_stop,), name="fleet-status", daemon=True
        )
        ticker.start()
        try:
            with ThreadPoolExecutor(
                max_workers=config.concurrency, thread_name_prefix="fleet-agent"
            ) as executor:
                futures = [
                    executor.submit(self._worker_loop, f"slot-{i:02d}")
                    for i in range(config.concurrency)
                ]
                for future in futures:
                    future.result()
        finally:
            status_stop.set()
            ticker.join(timeout=5)
            with self._lock:
                if not self._summary.stop_reason:
                    self._summary.stop_reason = (
                        "episodes complete" if not config.daemon else "stopped"
                    )
                final = self._summary.to_dict()
            self._emit("run.lifecycle", {"phase": "fleet_finished", "summary": final})
            self.write_status()
            if self._telemetry is not None:
                self._telemetry.close()
        return self._summary

    def _status_ticker(self, stop: threading.Event) -> None:
        while not stop.wait(5.0):
            try:
                self._pool.refresh()
                self.write_status()
            except OSError:
                continue

    # -- dashboard endpoint ----------------------------------------------

    def serve_status(self, host: str = "127.0.0.1", port: int = 18930) -> _StatusServer:
        server = _StatusServer(self, host, port)
        server.start()
        self._status_server = server
        return server


class _StatusServer:
    """Read-only ``/api/state`` + ``/api/events`` (SSE) endpoint for the dashboard proxy."""

    def __init__(self, runner: FleetRunner, host: str, port: int) -> None:
        self._runner = runner
        self._stop = threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 15

            def log_message(self, format: str, *args: object) -> None:
                return

            def _json(self, code: int, payload: dict[str, object]) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/healthz":
                    self._json(200, {"ok": True})
                elif path == "/api/state":
                    self._json(200, owner.state_payload())
                elif path == "/api/fleet":
                    self._json(200, owner._runner.status())
                elif path == "/api/events":
                    self._events()
                else:
                    self._json(404, {"error": "not_found"})

            def _events(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for frame in owner.frames():
                        self.wfile.write(frame)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                    return

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    def state_payload(self) -> dict[str, object]:
        return cast(dict[str, object], self._runner.cluster_state().model_dump(mode="json"))

    def frames(self, interval_s: float = 2.0) -> Iterator[bytes]:
        while not self._stop.is_set():
            data = json.dumps(self.state_payload(), separators=(",", ":"))
            yield f"event: state\ndata: {data}\n\n".encode()
            if self._stop.wait(interval_s):
                return

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_problem(path: Path) -> ProblemSpec:
    text = path.read_text(encoding="utf-8")
    raw: object = (
        yaml.safe_load(text) if path.suffix.lower() in (".yaml", ".yml") else json.loads(text)
    )
    if not isinstance(raw, dict):
        raise ValueError(f"problem file must contain a mapping: {path.name}")
    return ProblemSpec.model_validate(raw)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m swarmlab.cluster.fleet_runner",
        description="Dispatch live Firecracker microVM agents across the worker cluster.",
    )
    parser.add_argument(
        "--worker",
        action="append",
        required=True,
        metavar="URL",
        help="Worker daemon base URL (repeat per node, e.g. http://10.77.0.1:18910).",
    )
    parser.add_argument(
        "--problem", action="append", required=True, type=Path, help="ProblemSpec JSON/YAML file."
    )
    parser.add_argument(
        "--repo-path",
        default=None,
        help="Worker-side mirror path override (must live under the worker repo root).",
    )
    parser.add_argument("--repo-url", default=None, help="Allowlisted remote URL override.")
    parser.add_argument("--ledger", required=True, type=Path, help="Ledger root directory.")
    parser.add_argument("--llm-url", default="https://openrouter.ai/api/v1/chat/completions")
    parser.add_argument(
        "--model", action="append", required=True, help="Model id (repeat to rotate)."
    )
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--price-in", type=float, default=3.0, help="USD per 1M prompt tokens.")
    parser.add_argument(
        "--price-out", type=float, default=15.0, help="USD per 1M completion tokens."
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--tool-mode", choices=("native", "json"), default="native")
    parser.add_argument("--concurrency", type=int, default=6)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--episodes", type=int, help="Run exactly N episodes, then exit.")
    mode.add_argument("--daemon", action="store_true", help="Run continuously until stopped.")
    parser.add_argument("--max-budget-usd", type=float, required=True)
    parser.add_argument("--per-run-budget-usd", type=float, default=1.0)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--exec-timeout-s", type=int, default=120)
    parser.add_argument("--vcpus", type=int, default=2)
    parser.add_argument("--mem-mib", type=int, default=2048)
    parser.add_argument("--work-mib", type=int, default=1024)
    parser.add_argument("--worker-token-env", default="SWARMLAB_WORKER_TOKEN")
    parser.add_argument("--hostile-cmd", action="append", default=[], help="Surface C command.")
    parser.add_argument("--required-ensures", action="append", default=[])
    parser.add_argument("--expected-target", action="append", default=[])
    parser.add_argument("--status-path", type=Path, default=None)
    parser.add_argument("--telemetry-db", type=Path, default=None)
    parser.add_argument("--status-port", type=int, default=None, help="Serve /api/state + SSE.")
    parser.add_argument("--status-host", default="127.0.0.1")
    parser.add_argument("--run-id", default=None)
    return parser


def _make_gate(args: argparse.Namespace) -> PatchGuardGate:
    hostile = cast(list[str], args.hostile_cmd)
    ensures = cast(list[str], args.required_ensures)
    targets = cast(list[str], args.expected_target)
    if not (hostile or ensures or targets):
        return PatchGuardGate()
    return PatchGuardGate(
        AntiVacuityConfig(
            required_ensures=tuple(ensures),
            hostile_commands=tuple(("bash", "-c", cmd) for cmd in hostile),
            expected_targets=tuple(targets),
        )
    )


def config_from_args(args: argparse.Namespace) -> FleetConfig:
    gate = _make_gate(args)
    tasks: list[FleetTask] = []
    for path in cast(list[Path], args.problem):
        problem = _load_problem(path)
        if args.repo_path or args.repo_url:
            source = RepoSource(repo_path=args.repo_path, repo_url=args.repo_url)
        else:
            source = RepoSource.from_problem(problem)
        tasks.append(FleetTask(problem=problem, source=source, gate=gate))
    models = cast(list[str], args.model)
    pricing = ModelPricing(float(args.price_in), float(args.price_out))
    llm_url = str(args.llm_url)
    api_key_env = str(args.api_key_env) if args.api_key_env else None
    max_tokens = int(args.max_tokens)

    def llm_factory(index: int) -> ChatClient:
        return OpenAICompatibleLLMClient(
            llm_url,
            models[index % len(models)],
            api_key_env=api_key_env,
            pricing=pricing,
            max_tokens=max_tokens,
        )

    token_env = str(args.worker_token_env)
    run_id = args.run_id or datetime.now(UTC).strftime("fleet-%Y%m%dT%H%M%SZ")
    return FleetConfig(
        tasks=tuple(tasks),
        worker_urls=tuple(cast(list[str], args.worker)),
        llm_factory=llm_factory,
        ledger_root=Path(args.ledger),
        concurrency=int(args.concurrency),
        episodes=None if args.daemon else int(args.episodes),
        daemon=bool(args.daemon),
        max_budget_usd=float(args.max_budget_usd),
        limits=AgentLimits(
            max_turns=int(args.max_turns),
            exec_timeout_s=int(args.exec_timeout_s),
            per_run_budget_usd=float(args.per_run_budget_usd),
        ),
        shape=VMShape(
            vcpus=int(args.vcpus), mem_mib=int(args.mem_mib), work_mib=int(args.work_mib)
        ),
        worker_token=os.environ.get(token_env) or None,
        status_path=args.status_path,
        telemetry_db=args.telemetry_db,
        run_id=run_id,
        tool_mode=cast(Literal["native", "json"], args.tool_mode),
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        config = config_from_args(args)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    runner = FleetRunner(config)

    def handle_signal(signum: int, frame: Any) -> None:
        runner.stop(f"signal {signum}")

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)
    server = None
    if args.status_port is not None:
        server = runner.serve_status(str(args.status_host), int(args.status_port))
        sys.stderr.write(f"fleet status on http://{args.status_host}:{server.port}/api/state\n")
    try:
        summary = runner.run()
    finally:
        if server is not None:
            server.stop()
    sys.stdout.write(json.dumps(summary.to_dict(), sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
