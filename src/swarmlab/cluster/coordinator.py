"""Lightweight multi-node cluster telemetry coordinator and SSE stream server."""

from __future__ import annotations

import contextlib
import hmac
import json
import math
import queue
import sqlite3
import threading
import time
import urllib.parse
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from swarmlab.contracts.board import BoardValidationError, RunnerReplacedError
from swarmlab.contracts.cohort import MAX_BUDGET_MICROS, CohortRunPlan, CohortSlug, usd_to_micros
from swarmlab.contracts.ledger_db import lock_timeout
from swarmlab.contracts.sqlite_cleanup import TransactionGuard
from swarmlab.core import cluster_coordinator as core

from .config import (
    BuildLockStatus,
    ClusterRosterConfig,
    ClusterStateSnapshot,
    FrontierUpdate,
    InferenceBackendStats,
    NodeHeartbeatPayload,
    NodeTelemetry,
    RolloutTelemetry,
)

# Unlike per-node rollouts, these records accumulate across all heartbeats.
_MAX_RETAINED_TELEMETRY_BYTES = 8 << 20


class TelemetryCapacityError(ValueError):
    """Liveness and rollouts accepted, but the node cannot retain these records."""


class UnknownClusterNodeError(KeyError):
    """Raised when a heartbeat arrives for a node_id not in the configured roster."""


def _ensure_aware_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return ts.astimezone(UTC)


class ClusterStateStore:
    """Thread-safe cluster state aggregator with bounded SSE fan-out."""

    def __init__(
        self,
        roster: ClusterRosterConfig,
        *,
        allow_dynamic_nodes: bool = False,
        max_dynamic_nodes: int = 256,
        max_sse_subscribers: int = 64,
    ) -> None:
        if type(max_dynamic_nodes) is not int or max_dynamic_nodes < 1:
            raise ValueError("max_dynamic_nodes must be an integer >= 1")
        if max_sse_subscribers < 1:
            raise ValueError("max_sse_subscribers must be >= 1")
        self.roster = roster
        self._allow_dynamic_nodes = allow_dynamic_nodes
        self._max_dynamic_nodes = max_dynamic_nodes
        self._max_sse_subscribers = max_sse_subscribers
        self._lock = threading.RLock()
        self._publish_lock = threading.Lock()
        self._publish_gen = 0
        self._last_published_gen = 0
        self._node_order: list[str] = [node.node_id for node in roster.nodes]
        self._nodes: dict[str, NodeTelemetry] = {
            node.node_id: NodeTelemetry(
                node_id=node.node_id,
                status="offline",
                cpu_load_pct=0.0,
                ecc_ram_used_gib=0.0,
                ecc_ram_total_gib=node.ecc_ram_gib,
                tmpfs_used_pct=0.0,
                active_microvms=0,
                build_lock=BuildLockStatus(used=0, max=node.max_build_locks),
                persist_sync_last_flush=None,
                last_heartbeat_at=None,
            )
            for node in roster.nodes
        }
        self._rollouts_by_node: dict[str, tuple[RolloutTelemetry, ...]] = {
            node.node_id: () for node in roster.nodes
        }
        self._inference_stats: dict[str, InferenceBackendStats] = {}
        self._frontier: dict[str, FrontierUpdate] = {}
        # Fixed: 8 MiB divided by roster size. Dynamic: reserve for the full node
        # cap (32 KiB each at 256), or the roster if larger. Joining never cuts a share.
        slots = (
            max(len(roster.nodes), max_dynamic_nodes) if allow_dynamic_nodes else len(roster.nodes)
        )
        self._node_budget = _MAX_RETAINED_TELEMETRY_BYTES // slots
        self._retained_by_node: dict[str, int] = {}
        # (kind, key) -> (last writer, UTF-8 JSON bytes)
        self._charges: dict[tuple[str, str], tuple[str, int]] = {}
        self._subscribers: set[queue.Queue[str | None]] = set()

    def subscribe(self) -> queue.Queue[str | None] | None:
        sub_queue: queue.Queue[str | None] = queue.Queue(maxsize=64)
        with self._lock:
            if len(self._subscribers) >= self._max_sse_subscribers:
                return None
            self._subscribers.add(sub_queue)
        return sub_queue

    def subscribe_with_snapshot(
        self, *, now: datetime | None = None
    ) -> tuple[queue.Queue[str | None], ClusterStateSnapshot] | None:
        current = _ensure_aware_utc(now) if now is not None else datetime.now(UTC)
        sub_queue: queue.Queue[str | None] = queue.Queue(maxsize=64)
        with self._lock:
            if len(self._subscribers) >= self._max_sse_subscribers:
                return None
            self._subscribers.add(sub_queue)
            return sub_queue, self._build_snapshot_locked(current)

    def unsubscribe(self, sub_queue: queue.Queue[str | None]) -> None:
        with self._lock:
            self._subscribers.discard(sub_queue)

    def close_subscribers(self) -> None:
        with self._lock:
            subscribers = tuple(self._subscribers)
            self._subscribers.clear()
            self._publish_gen += 1
            close_gen = self._publish_gen
        if not subscribers:
            return
        with self._publish_lock:
            if close_gen > self._last_published_gen:
                self._last_published_gen = close_gen
            for sub_queue in subscribers:
                self._enqueue_nonblocking(sub_queue, None)

    def record_heartbeat(
        self,
        payload: NodeHeartbeatPayload,
        *,
        received_at: datetime | None = None,
    ) -> ClusterStateSnapshot:
        now = _ensure_aware_utc(received_at) if received_at is not None else datetime.now(UTC)
        node_id = payload.node.node_id
        with self._lock:
            previous = self._nodes.get(node_id)
            if previous is None and (
                not self._allow_dynamic_nodes or len(self._nodes) >= self._max_dynamic_nodes
            ):
                raise UnknownClusterNodeError(node_id)
            # Stage all transfers together. Only the last update per key is retained.
            stats = {stat.backend_name: stat for stat in payload.inference_stats}
            frontier = {update.problem_id: update for update in payload.frontier_updates}
            charges = {
                (kind, key): (node_id, len(record.model_dump_json().encode()))
                for kind, records in (("backend", stats), ("frontier", frontier))
                for key, record in records.items()
            }
            totals = self._retained_by_node.copy()
            totals.setdefault(node_id, 0)
            for key, (_, size) in charges.items():
                if old := self._charges.get(key):
                    owner, old_size = old
                    totals[owner] -= old_size
                totals[node_id] += size
            fits = totals[node_id] <= self._node_budget
            if fits:
                self._charges.update(charges)
                self._retained_by_node = totals
                self._inference_stats.update(stats)
                self._frontier.update(frontier)

            # Capacity refusal never suppresses liveness, rollouts or their SSE update.
            if previous is None:
                self._node_order.append(node_id)
            ecc_total = (
                payload.node.ecc_ram_total_gib
                if payload.node.ecc_ram_total_gib > 0.0
                else (previous.ecc_ram_total_gib if previous is not None else 0.0)
            )
            # Always stamp liveness with server receive time so nodes cannot forge future clocks.
            updated_node = payload.node.model_copy(
                update={
                    "ecc_ram_total_gib": ecc_total,
                    "last_heartbeat_at": now,
                }
            )
            self._nodes[node_id] = updated_node
            self._rollouts_by_node[node_id] = payload.rollouts
            snapshot = self._build_snapshot_locked(now)
            self._publish_gen += 1
            publish_gen = self._publish_gen
            subscribers = tuple(self._subscribers)

        if subscribers:
            self._publish_state(publish_gen, snapshot, subscribers)
        if not fits:
            raise TelemetryCapacityError("heartbeat accepted; records refused: node byte limit")
        return snapshot

    def _publish_state(
        self,
        gen: int,
        snapshot: ClusterStateSnapshot,
        subscribers: tuple[queue.Queue[str | None], ...],
    ) -> None:
        # Serialize outside _lock and _publish_lock, then suppress stale generations
        # under _publish_lock so older snapshots never overtake newer ones. Neither
        # lock is ever nested inside the other.
        event_frame = _format_sse_event("state", snapshot.model_dump_json())
        with self._publish_lock:
            if gen <= self._last_published_gen:
                return
            self._last_published_gen = gen
            for sub_queue in subscribers:
                self._enqueue_nonblocking(sub_queue, event_frame)

    def snapshot(self, *, now: datetime | None = None) -> ClusterStateSnapshot:
        current = _ensure_aware_utc(now) if now is not None else datetime.now(UTC)
        with self._lock:
            return self._build_snapshot_locked(current)

    def _build_snapshot_locked(self, now: datetime) -> ClusterStateSnapshot:
        timeout = self.roster.heartbeat_timeout_seconds
        evaluated_nodes: list[NodeTelemetry] = []
        online_count = 0
        total_vms = 0
        for node_id in self._node_order:
            node = self._nodes[node_id]
            effective = node
            if node.last_heartbeat_at is None:
                if node.status != "offline":
                    effective = node.model_copy(update={"status": "offline"})
            else:
                age = (now - _ensure_aware_utc(node.last_heartbeat_at)).total_seconds()
                if age > timeout:
                    effective = node.model_copy(update={"status": "offline"})
            if effective.status in {"online", "degraded"}:
                online_count += 1
            total_vms += effective.active_microvms
            evaluated_nodes.append(effective)

        rollouts: list[RolloutTelemetry] = []
        for node_id in self._node_order:
            rollouts.extend(self._rollouts_by_node.get(node_id, ()))

        return ClusterStateSnapshot(
            cluster_name=self.roster.cluster_name,
            generated_at=now,
            node_count=len(evaluated_nodes),
            online_nodes=online_count,
            total_active_microvms=total_vms,
            nodes=tuple(evaluated_nodes),
            active_rollouts=tuple(rollouts),
            inference_backends=tuple(
                self._inference_stats[name] for name in sorted(self._inference_stats)
            ),
            frontier=tuple(self._frontier[pid] for pid in sorted(self._frontier)),
        )

    @staticmethod
    def _enqueue_nonblocking(sub_queue: queue.Queue[str | None], item: str | None) -> None:
        try:
            sub_queue.put_nowait(item)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                sub_queue.get_nowait()
            with contextlib.suppress(queue.Full):
                sub_queue.put_nowait(item)


def _format_sse_event(event_name: str, data: str) -> str:
    return f"event: {event_name}\ndata: {data}\n\n"


class _CoordinatorThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        coordinator: ClusterCoordinatorServer,
    ) -> None:
        self.coordinator = coordinator
        super().__init__(server_address, handler_cls)


class _CoordinatorRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(self._coordinator().client_socket_timeout_seconds)

    def log_message(self, format: str, *args: object) -> None:
        return

    def _coordinator(self) -> ClusterCoordinatorServer:
        return cast(_CoordinatorThreadingHTTPServer, self.server).coordinator

    def _send_json_bytes(self, status: int, body: bytes) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            return

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        self._send_json_bytes(status, json.dumps(payload, separators=(",", ":")).encode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/healthz":
            self._send_json(200, {"status": "ok"})
            return
        if parsed.path == "/api/state":
            snapshot = self._coordinator().store.snapshot()
            self._send_json_bytes(200, snapshot.model_dump_json().encode("utf-8"))
            return
        if parsed.path == "/api/events":
            self._stream_events(parsed.query)
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != "/api/heartbeat":
            self._send_json(404, {"error": "not_found"})
            return

        coordinator = self._coordinator()
        ok, bound_node_id = coordinator.authenticate_heartbeat(
            authorization=self.headers.get("Authorization"),
            cluster_token=self.headers.get("X-Cluster-Token"),
        )
        if not ok:
            self._send_json(401, {"error": "unauthorized"})
            return
        if bound_node_id is None and coordinator.node_tokens_enforced:
            # Per-node tokens are configured: the shared token may not speak for any node.
            self._send_json(403, {"error": "shared_token_cannot_impersonate_node"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "invalid_content_length"})
            return
        if length <= 0 or length > coordinator.max_heartbeat_bytes:
            self._send_json(413, {"error": "heartbeat_body_out_of_bounds"})
            return

        try:
            raw = self.rfile.read(length)
        except (TimeoutError, OSError):
            self._send_json(408, {"error": "request_body_timeout"})
            return
        if len(raw) != length:
            self._send_json(400, {"error": "incomplete_request_body"})
            return

        try:
            payload = NodeHeartbeatPayload.model_validate_json(raw)
        except (ValidationError, ValueError):
            self._send_json(422, {"error": "invalid_heartbeat_payload"})
            return

        if bound_node_id is not None and payload.node.node_id != bound_node_id:
            self._send_json(403, {"error": "node_token_mismatch"})
            return

        try:
            snapshot = coordinator.store.record_heartbeat(payload)
        except TelemetryCapacityError:
            self._send_json(413, {"error": "heartbeat_accepted_records_refused_node_byte_limit"})
            return
        except UnknownClusterNodeError:
            self._send_json(403, {"error": "unknown_cluster_node"})
            return

        self._send_json(
            200,
            {
                "ok": True,
                "node_id": payload.node.node_id,
                "online_nodes": snapshot.online_nodes,
            },
        )

    def _stream_events(self, query_string: str) -> None:
        coordinator = self._coordinator()
        params = urllib.parse.parse_qs(query_string)
        max_events: int | None = None
        if params.get("max_events"):
            try:
                parsed_max = int(params["max_events"][0])
            except ValueError:
                self._send_json(400, {"error": "invalid_max_events"})
                return
            if parsed_max < 1:
                self._send_json(400, {"error": "invalid_max_events"})
                return
            max_events = parsed_max

        subscribed = coordinator.store.subscribe_with_snapshot()
        if subscribed is None:
            self._send_json(503, {"error": "too_many_subscribers"})
            return
        sub_queue, initial = subscribed

        sent = 0
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            self.wfile.write(_format_sse_event("state", initial.model_dump_json()).encode("utf-8"))
            self.wfile.flush()
            sent += 1
            if max_events is not None and sent >= max_events:
                return

            while not coordinator.stop_event.is_set():
                try:
                    frame = sub_queue.get(timeout=0.5)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                if frame is None:
                    break
                self.wfile.write(frame.encode("utf-8"))
                self.wfile.flush()
                sent += 1
                if max_events is not None and sent >= max_events:
                    break
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            return
        finally:
            coordinator.store.unsubscribe(sub_queue)


class ClusterCoordinatorServer:
    """HTTP + SSE coordinator tracking N-node bare-metal SwarmLab cluster telemetry.

    Note: ``GET /api/state`` and ``GET /api/events`` are intended for loopback or
    private-mesh access; terminate authentication externally if exposed further.

    Token scoping: when ``node_tokens`` is non-empty, every node write
    (``POST /api/heartbeat``) must present that node's own token. The shared
    ``auth_token`` is then an operator/admin credential only and is refused with
    ``403`` on node writes, so it can never impersonate a roster node.
    """

    def __init__(
        self,
        roster: ClusterRosterConfig,
        *,
        auth_token: str | None = None,
        node_tokens: Mapping[str, str] | None = None,
        allow_dynamic_nodes: bool = False,
        max_dynamic_nodes: int = 256,
        max_sse_subscribers: int = 64,
        max_heartbeat_bytes: int = 1024 * 1024,
        client_socket_timeout_seconds: float = 15.0,
    ) -> None:
        cleaned_token = auth_token.strip() if auth_token is not None else ""
        cleaned_node_tokens: dict[str, str] = {}
        if node_tokens is not None:
            for node_id, token in node_tokens.items():
                stripped_tok = token.strip()
                if not node_id.strip() or not stripped_tok:
                    raise ValueError("node_tokens entries must be non-empty")
                if stripped_tok in cleaned_node_tokens.values():
                    raise ValueError("node_tokens values must be unique across node_ids")
                cleaned_node_tokens[node_id] = stripped_tok
        if cleaned_token and cleaned_token in cleaned_node_tokens.values():
            raise ValueError("shared auth_token must differ from every per-node token")
        if not cleaned_token and not cleaned_node_tokens:
            raise ValueError("cluster auth_token or non-empty node_tokens is required")
        if client_socket_timeout_seconds <= 0.0:
            raise ValueError("client_socket_timeout_seconds must be positive")
        self.roster = roster
        self._auth_token = cleaned_token
        self._node_tokens = cleaned_node_tokens
        self.max_heartbeat_bytes = max_heartbeat_bytes
        self.client_socket_timeout_seconds = client_socket_timeout_seconds
        self.store = ClusterStateStore(
            roster,
            allow_dynamic_nodes=allow_dynamic_nodes,
            max_dynamic_nodes=max_dynamic_nodes,
            max_sse_subscribers=max_sse_subscribers,
        )
        self.stop_event = threading.Event()
        self._httpd: _CoordinatorThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __repr__(self) -> str:
        return (
            f"ClusterCoordinatorServer(cluster={self.roster.cluster_name!r}, "
            f"bind={self.roster.coordinator_bind_host}:{self.server_port}, "
            f"nodes={len(self.roster.nodes)})"
        )

    @property
    def server_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.roster.coordinator_bind_port

    @property
    def url(self) -> str:
        return f"http://{self.roster.coordinator_bind_host}:{self.server_port}"

    @property
    def node_tokens_enforced(self) -> bool:
        """True when node writes require a per-node token instead of the shared token."""
        return bool(self._node_tokens)

    def authenticate_heartbeat(
        self,
        *,
        authorization: str | None,
        cluster_token: str | None,
    ) -> tuple[bool, str | None]:
        """Authenticate a heartbeat and return (ok, bound_node_id_or_None)."""
        candidate = ""
        if cluster_token is not None and cluster_token.strip():
            candidate = cluster_token.strip()
        elif authorization is not None:
            parts = authorization.strip().split(" ", 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                candidate = parts[1].strip()
        if not candidate:
            return False, None

        candidate_bytes = candidate.encode("utf-8")
        matched_node: str | None = None
        for node_id, expected in self._node_tokens.items():
            if hmac.compare_digest(candidate_bytes, expected.encode("utf-8")):
                matched_node = node_id
        if matched_node is not None:
            return True, matched_node
        if self._auth_token and hmac.compare_digest(
            candidate_bytes, self._auth_token.encode("utf-8")
        ):
            return True, None
        return False, None

    def verify_auth_headers(
        self,
        *,
        authorization: str | None,
        cluster_token: str | None,
    ) -> bool:
        ok, _ = self.authenticate_heartbeat(
            authorization=authorization,
            cluster_token=cluster_token,
        )
        return ok

    def start(self) -> None:
        if self._httpd is not None:
            return
        self.stop_event.clear()
        self._httpd = _CoordinatorThreadingHTTPServer(
            (self.roster.coordinator_bind_host, self.roster.coordinator_bind_port),
            _CoordinatorRequestHandler,
            self,
        )
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="swarmlab-cluster-coordinator",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.store.close_subscribers()
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None:
            thread.join(timeout=5.0)

    def __enter__(self) -> ClusterCoordinatorServer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()


class ClusterCapacityError(ValueError):
    """Raised when requested swarm VMs exceed safe multi-node RAM or slot capacity."""


_MAX_NODE_SLOTS = 512


class NodeCapacitySpec(BaseModel):
    """Capacity and cgroup v2 resource reservation spec for one bare-metal Firecracker host."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    node_id: str = Field(max_length=128, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    max_slots: int = Field(default=50, ge=1, le=_MAX_NODE_SLOTS)
    total_ram_gib: float = Field(default=96.0, gt=0.0)
    host_overhead_gib: float = Field(default=10.0, ge=0.0)
    rootfs_ramdisk_gib: float = Field(default=6.0, ge=0.0)
    guest_ram_gib: float = Field(default=1.25, ge=0.25, le=32.0)
    overlay_mib: int = Field(default=512, ge=64, le=16384)
    cgroup_cpu_weight: int = Field(default=100, ge=1, le=10000)
    cgroup_cpu_quota_pct: int = Field(default=150, ge=10, le=1600)

    @field_validator("total_ram_gib", "host_overhead_gib", "rootfs_ramdisk_gib", "guest_ram_gib")
    @classmethod
    def _check_finite_ram(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("RAM values must be finite")
        return value

    @property
    def usable_ram_gib(self) -> float:
        return max(0.0, self.total_ram_gib - self.host_overhead_gib - self.rootfs_ramdisk_gib)

    @property
    def per_vm_ram_gib(self) -> float:
        return self.guest_ram_gib + (self.overlay_mib / 1024.0)

    @property
    def safe_slot_capacity(self) -> int:
        if self.usable_ram_gib >= self.per_vm_ram_gib * self.max_slots:
            return self.max_slots
        return math.floor(self.usable_ram_gib / self.per_vm_ram_gib)


class ShardPlacement(BaseModel):
    """Deterministic allocation of one cohort slice onto one cluster node."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    run_id: CohortSlug
    node_id: str = Field(max_length=128, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    cohort_id: CohortSlug
    slot_start: int = Field(ge=0, lt=_MAX_NODE_SLOTS)
    slot_count: int = Field(ge=1, le=_MAX_NODE_SLOTS)
    estimated_ram_gib: float = Field(gt=0.0)
    budget_cap_micros: int = Field(ge=0, le=MAX_BUDGET_MICROS)
    cgroup_cpu_weight: int = Field(ge=1, le=10000)
    cgroup_cpu_quota_pct: int = Field(ge=10, le=1600)

    @model_validator(mode="before")
    @classmethod
    def _accept_usd(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        fields = dict(cast(dict[str, object], data))
        if "budget_cap_usd" in fields:
            if "budget_cap_micros" in fields:
                raise ValueError("provide only one budget cap")
            fields["budget_cap_micros"] = usd_to_micros(fields.pop("budget_cap_usd"))
        return fields

    @model_validator(mode="after")
    def _check_slot_range(self) -> ShardPlacement:
        if self.slot_start + self.slot_count > _MAX_NODE_SLOTS:
            raise ValueError("shard range exceeds the physical slot ceiling")
        return self

    @property
    def budget_cap_usd(self) -> float:
        return self.budget_cap_micros / 1_000_000


class DensityRampStage(BaseModel):
    """One stage in a staged microVM density ramp (for example 60 -> 150 -> 300)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    stage_index: int = Field(ge=1)
    target_vms: int = Field(ge=1)
    per_node_slots: dict[str, int]
    placements: tuple[ShardPlacement, ...]


class DensityRampPlan(BaseModel):
    """Ordered density ramp plan verifying safe staged scale-up across nodes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1, max_length=64)
    total_target_vms: int = Field(strict=True, ge=1)
    stages: tuple[DensityRampStage, ...]


def plan_cohort_shards(
    plan: CohortRunPlan,
    nodes: Sequence[NodeCapacitySpec],
) -> tuple[ShardPlacement, ...]:
    """Deterministically balance cohorts across cluster nodes, failing closed on overcommit."""
    if not nodes:
        raise ClusterCapacityError("at least one NodeCapacitySpec is required")
    ordered_nodes = sorted(nodes, key=lambda n: n.node_id)
    seen_node_ids: set[str] = set()
    for node in ordered_nodes:
        if node.node_id in seen_node_ids:
            raise ClusterCapacityError(f"duplicate node_id in capacity roster: {node.node_id!r}")
        seen_node_ids.add(node.node_id)

    remaining: dict[str, int] = {node.node_id: node.safe_slot_capacity for node in ordered_nodes}
    total_safe = sum(remaining.values())
    if plan.total_agents > total_safe:
        raise ClusterCapacityError(
            f"requested {plan.total_agents} agents exceeds safe cluster capacity ({total_safe})"
        )

    # Track allocations per (node_id, cohort_id) while balancing each cohort across nodes.
    alloc: dict[tuple[str, str], int] = {}
    node_cursor = 0
    num_nodes = len(ordered_nodes)
    for cohort in plan.cohorts:
        left = cohort.agent_count
        while left > 0:
            placed_this_pass = False
            for offset in range(num_nodes):
                idx = (node_cursor + offset) % num_nodes
                nid = ordered_nodes[idx].node_id
                if remaining[nid] > 0:
                    key = (nid, cohort.cohort_id)
                    alloc[key] = alloc.get(key, 0) + 1
                    remaining[nid] -= 1
                    left -= 1
                    placed_this_pass = True
                    if left == 0:
                        node_cursor = (idx + 1) % num_nodes
                        break
            if not placed_this_pass:
                raise ClusterCapacityError("unable to place remaining agents within node capacity")

    node_by_id = {node.node_id: node for node in ordered_nodes}
    # Apportion integer micro-dollars so shard caps never exceed plan.max_budget_usd.
    total_micros = usd_to_micros(plan.max_budget_usd)
    shard_specs: list[tuple[str, str, int, int]] = []
    for node in ordered_nodes:
        slot_cursor = 0
        for cohort in plan.cohorts:
            count = alloc.get((node.node_id, cohort.cohort_id), 0)
            if count <= 0:
                continue
            shard_specs.append((node.node_id, cohort.cohort_id, slot_cursor, count))
            slot_cursor += count

    shares = [divmod(total_micros * item[3], plan.total_agents) for item in shard_specs]
    alloc_micros = [whole for whole, _ in shares]
    rem_micros = total_micros - sum(alloc_micros)
    if rem_micros > 0:
        rem_order = sorted(
            range(len(shard_specs)),
            key=lambda i: (
                -shares[i][1],
                shard_specs[i][0],
                shard_specs[i][1],
            ),
        )
        for idx in rem_order[:rem_micros]:
            alloc_micros[idx] += 1

    placements: list[ShardPlacement] = []
    for (nid, cid, slot_start, count), micros in zip(shard_specs, alloc_micros, strict=True):
        node = node_by_id[nid]
        est_ram = round(count * node.per_vm_ram_gib, 4)
        placements.append(
            ShardPlacement(
                run_id=plan.run_id,
                node_id=nid,
                cohort_id=cid,
                slot_start=slot_start,
                slot_count=count,
                estimated_ram_gib=est_ram,
                budget_cap_micros=micros,
                cgroup_cpu_weight=node.cgroup_cpu_weight,
                cgroup_cpu_quota_pct=node.cgroup_cpu_quota_pct,
            )
        )
    return tuple(placements)


def _scale_plan_for_target(plan: CohortRunPlan, target_vms: int) -> CohortRunPlan:
    if target_vms == plan.total_agents:
        return plan
    cohorts = plan.cohorts
    raw_shares = [c.agent_count * target_vms / plan.total_agents for c in cohorts]
    counts = [math.floor(share) for share in raw_shares]
    if target_vms >= len(cohorts):
        for idx, count in enumerate(counts):
            if count == 0:
                counts[idx] = 1
    diff = target_vms - sum(counts)
    if diff > 0:
        remainders = sorted(
            range(len(cohorts)),
            key=lambda i: (-(raw_shares[i] - counts[i]), cohorts[i].cohort_id),
        )
        for idx in remainders[:diff]:
            counts[idx] += 1
    elif diff < 0:
        excess = -diff
        while excess > 0:
            candidates = [i for i in range(len(cohorts)) if counts[i] > 1]
            if not candidates:
                candidates = [i for i in range(len(cohorts)) if counts[i] > 0]
            candidates.sort(key=lambda i: (raw_shares[i] - counts[i], cohorts[i].cohort_id))
            counts[candidates[0]] -= 1
            excess -= 1
    assert sum(counts) == target_vms
    scaled_cohorts = tuple(
        cohort.model_copy(update={"agent_count": count})
        for cohort, count in zip(cohorts, counts, strict=True)
        if count > 0
    )
    scaled_micros = max(1, usd_to_micros(plan.max_budget_usd) * target_vms // plan.total_agents)
    return CohortRunPlan(
        run_id=plan.run_id,
        arena_id=plan.arena_id,
        cohorts=scaled_cohorts,
        total_agents=sum(c.agent_count for c in scaled_cohorts),
        shared_seed=plan.shared_seed,
        max_budget_usd=scaled_micros / 1_000_000,
    )


def plan_density_ramp(
    plan: CohortRunPlan,
    nodes: Sequence[NodeCapacitySpec],
    *,
    stages: Sequence[int] = (60, 150, 300),
) -> DensityRampPlan:
    """Build a deterministic staged ramp schedule (default 60 -> 150 -> 300)."""
    if not stages:
        raise ValueError("stages must be non-empty")
    prev = 0
    for target in stages:
        if type(target) is not int or target <= prev:
            raise ValueError("stages must be strictly increasing positive integers")
        prev = target
    # Verify full target capacity up front fail-closed.
    plan_cohort_shards(plan, nodes)
    effective_targets = [t for t in stages if t < plan.total_agents]
    effective_targets.append(plan.total_agents)
    ramp_stages: list[DensityRampStage] = []
    for stage_idx, target in enumerate(effective_targets, start=1):
        staged_plan = _scale_plan_for_target(plan, target)
        placements = plan_cohort_shards(staged_plan, nodes)
        per_node: dict[str, int] = {}
        for placement in placements:
            per_node[placement.node_id] = per_node.get(placement.node_id, 0) + placement.slot_count
        ramp_stages.append(
            DensityRampStage(
                stage_index=stage_idx,
                target_vms=target,
                per_node_slots=dict(sorted(per_node.items())),
                placements=placements,
            )
        )
    return DensityRampPlan(
        run_id=plan.run_id,
        total_target_vms=plan.total_agents,
        stages=tuple(ramp_stages),
    )


class SlotLeaseRecord(BaseModel):
    """Active or released microVM slot lease tracked in CoordinatorStateStore."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lease_id: str
    run_id: str
    node_id: str
    slot_index: int = Field(strict=True, ge=0)
    cohort_id: str
    agent_id: str
    vm_id: str
    state: str
    acquired_at: float = Field(strict=True)
    expires_at: float = Field(strict=True)


MAX_RUNNER_EPOCH = 10**18 - 1
RUNNER_EPOCHS = (
    "CREATE TABLE IF NOT EXISTS runner_epochs (run_id TEXT PRIMARY KEY, "
    "epoch INTEGER NOT NULL, owner TEXT NOT NULL)"
)


def runner_row(db: sqlite3.Connection, run_id: str | None) -> tuple[int | None, str]:
    row: tuple[object, object] | None = None
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='runner_epochs'").fetchone():
        sql = "SELECT epoch, owner FROM runner_epochs WHERE run_id=?"
        row = db.execute(sql, (run_id,)).fetchone()
    if row is None:
        return None, ""
    epoch, owner = row
    if type(epoch) is not int or not 0 < epoch <= MAX_RUNNER_EPOCH or type(owner) is not str:
        raise BoardValidationError(f"invalid runner epoch of run {run_id!r}")
    return epoch, owner


def next_epoch(epoch: int) -> int:
    if epoch >= MAX_RUNNER_EPOCH:  # Before any write: no record could hold the next one.
        raise BoardValidationError("runner epochs exhausted")
    return epoch + 1


def _store_epoch(db: sqlite3.Connection, run_id: str, epoch: int, owner: str) -> None:
    db.execute(RUNNER_EPOCHS)
    db.execute("INSERT OR REPLACE INTO runner_epochs VALUES (?,?,?)", (run_id, epoch, owner))


def claim_runner(
    paths: Iterable[Path],
    run_id: str,
    epoch: int,
    owner: str,
    *,
    previous: Path | None,
    check: Callable[[], object],
) -> int:
    """Lock every board, then fence older runners in all of them. Returns after the commits.

    ``previous`` comes from the budget record, so it must still carry exactly ``owner``.
    Any other board may be new or used only by stores without a budget.
    """
    candidate = next_epoch(epoch)
    with contextlib.ExitStack() as stack:
        dbs: list[sqlite3.Connection] = []
        for path in sorted(paths):
            if path != previous:
                path.parent.mkdir(parents=True, exist_ok=True)
            uri = f"{path.as_uri()}?mode={'rw' if path == previous else 'rwc'}"
            try:
                db = sqlite3.connect(uri, uri=True, isolation_level=None, timeout=5)
                stack.callback(db.close)
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
                stored, known = runner_row(db, run_id)
            except sqlite3.Error as exc:
                if lock_timeout(exc):
                    raise
                raise BoardValidationError(f"board database unusable: {path}") from exc
            if path == previous and stored is None:
                raise BoardValidationError(f"no board of run {run_id!r} in {path}")
            if known != owner and (known or path == previous):
                raise BoardValidationError(f"board of run {run_id!r} has another owner: {path}")
            if stored is not None:
                candidate = max(candidate, next_epoch(stored))
            dbs.append(db)
        check()
        for db in dbs:
            _store_epoch(db, run_id, candidate, owner)
        for db in dbs:
            db.execute("COMMIT")
    return candidate


def require_runner(db: sqlite3.Connection, run_id: str | None, epoch: int | None) -> None:
    """Call inside the write transaction."""
    stored, _ = runner_row(db, run_id)
    if not core.current_runner(stored, epoch):
        raise RunnerReplacedError(f"runner replaced: {run_id!r} epoch {epoch}, now {stored}")


class CoordinatorStateStore:
    """SQLite WAL lease, slot, and per-shard budget state store for 300-VM runs."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        run_id: str | None = None,
        clock: Callable[[], float] = time.time,
        nodes: Sequence[NodeCapacitySpec] | None = None,
        epoch: int | None = None,
    ) -> None:
        if run_id is not None:
            if type(run_id) is not str:
                raise ValueError("run_id must be a non-empty string")
            try:
                run_id.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise ValueError("run_id contains invalid UTF-8 characters") from exc
            if not run_id.strip() or run_id != run_id.strip() or len(run_id) > 64:
                raise ValueError(
                    "run_id must be 1..64 non-blank characters without outer whitespace"
                )
        self._run_id: str | None = run_id
        self._epoch = epoch
        # A supplied roster is authoritative, including an empty one.
        self._slot_limits: dict[str, int] | None = None
        if nodes is not None:
            self._slot_limits = {}
            for supplied in nodes:
                node = NodeCapacitySpec.model_validate(vars(supplied))
                if node.node_id in self._slot_limits:
                    raise ClusterCapacityError(
                        f"duplicate node_id in capacity roster: {node.node_id!r}"
                    )
                self._slot_limits[node.node_id] = node.safe_slot_capacity
        self._clock = clock
        self._db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._transactions = TransactionGuard()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()

    @contextlib.contextmanager
    def _write_tx(self, *, check: bool = True) -> Generator[None]:
        with self._lock:
            self._transactions.check_idle(self._conn)
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                if check:
                    require_runner(self._conn, self._run_id, self._epoch)
                yield
                self._conn.execute("COMMIT")
            except BaseException as cause:
                self._transactions.undo(self._conn, cause)
                raise

    def _init_schema(self) -> None:
        with self._write_tx(check=False):
            self._conn.execute(RUNNER_EPOCHS)
            if self._epoch is None and self._run_id is not None:
                # Its own takeover. A store without a budget keeps the owner it finds.
                stored, owner = runner_row(self._conn, self._run_id)
                self._epoch = next_epoch(stored or 0)
                _store_epoch(self._conn, self._run_id, self._epoch, owner)
            require_runner(self._conn, self._run_id, self._epoch)
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS shards ("
                "run_id TEXT NOT NULL, node_id TEXT NOT NULL, cohort_id TEXT NOT NULL, "
                "slot_start INTEGER NOT NULL, slot_count INTEGER NOT NULL, "
                "budget_cap_micros INTEGER NOT NULL CHECK(typeof(budget_cap_micros)='integer' "
                f"AND budget_cap_micros BETWEEN 0 AND {MAX_BUDGET_MICROS}), "
                "spent_micros INTEGER NOT NULL DEFAULT 0 CHECK(typeof(spent_micros)='integer' "
                "AND spent_micros BETWEEN 0 AND budget_cap_micros), "
                "status TEXT NOT NULL DEFAULT 'active', "
                "PRIMARY KEY (run_id, node_id, cohort_id))"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS slot_leases ("
                "lease_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, node_id TEXT NOT NULL, "
                "slot_index INTEGER NOT NULL, cohort_id TEXT NOT NULL, agent_id TEXT NOT NULL, "
                "vm_id TEXT NOT NULL, state TEXT NOT NULL, acquired_at REAL NOT NULL, "
                "expires_at REAL NOT NULL, exclusive INTEGER NOT NULL DEFAULT 0)"
            )
            columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(shards)")}
            if "budget_cap_micros" not in columns:
                raise ValueError("legacy coordinator schema: archive it and start a fresh run")
            lease_columns = {
                row["name"] for row in self._conn.execute("PRAGMA table_info(slot_leases)")
            }
            if "exclusive" not in lease_columns:
                self._conn.execute(
                    "ALTER TABLE slot_leases ADD COLUMN exclusive INTEGER NOT NULL DEFAULT 0"
                )
            # Migrate legacy global (node_id, slot_index) active unique index to per-run scope
            # so concurrent or successor run-scoped owners on the same slot do not collide.
            legacy_idx = self._conn.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type = 'index' AND name = 'idx_leases_active_physical'"
            ).fetchone()
            if legacy_idx is not None:
                self._conn.execute("DROP INDEX idx_leases_active_physical")
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_leases_active_run_slot "
                "ON slot_leases(run_id, node_id, slot_index) WHERE state = 'active'"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_leases_active_slot "
                "ON slot_leases(node_id, slot_index) WHERE state = 'active'"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_leases_run_state ON slot_leases(run_id, state)"
            )
            # An unscoped owner retires every active lease. A run-scoped owner fences only
            # its own prior generations; peer runs keep their leases.
            before = core.State(self._clock(), leases=self._load_leases("state = 'active'"))
            self._store_leases(before, core.transition(before, core.Restart(self._run_id)).state)

    @property
    def epoch(self) -> int | None:
        return self._epoch

    @property
    def run_id(self) -> str | None:
        return self._run_id

    def _require_run_scope(self, run_id: str) -> None:
        if not core.owns(self._run_id, run_id):
            raise ValueError(
                f"coordinator store is scoped to run_id={self._run_id!r}, got {run_id!r}"
            )

    def close(self) -> None:
        with self._lock:
            self._transactions.close(self._conn)

    def __enter__(self) -> CoordinatorStateStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # -- reducer state: load the rows an event can touch, persist only the difference

    def _load_leases(self, where: str, params: Sequence[object] = ()) -> tuple[core.Lease, ...]:
        rows = self._conn.execute(
            f"SELECT * FROM slot_leases WHERE {where} ORDER BY acquired_at, lease_id",
            tuple(params),
        ).fetchall()
        return tuple(
            core.Lease(
                lease_id=str(row["lease_id"]),
                who=core.Identity(
                    run=str(row["run_id"]),
                    node=str(row["node_id"]),
                    cohort=str(row["cohort_id"]),
                    agent=str(row["agent_id"]),
                    vm=str(row["vm_id"]),
                ),
                slot=int(row["slot_index"]),
                acquired=float(row["acquired_at"]),
                expires=float(row["expires_at"]),
                exclusive=bool(row["exclusive"]),
                state=str(row["state"]),
            )
            for row in rows
        )

    def _load_shards(
        self, key: tuple[str, str, str], *, active_only: bool = False
    ) -> tuple[core.Shard, ...]:
        row = self._conn.execute(
            "SELECT slot_start, slot_count, budget_cap_micros, spent_micros, status FROM shards "
            "WHERE run_id = ? AND node_id = ? AND cohort_id = ?",
            key,
        ).fetchone()
        if row is None or (active_only and row["status"] != "active"):
            return ()
        return (
            core.Shard(
                *key,
                start=int(row["slot_start"]),
                count=int(row["slot_count"]),
                cap=int(row["budget_cap_micros"]),
                spent=int(row["spent_micros"]),
            ),
        )

    def _store_leases(self, before: core.State, after: core.State) -> None:
        # Terminal rows first, so a successor never collides with the row it replaces.
        known = {lease.lease_id: lease for lease in before.leases}
        for lease in after.leases:
            old = known.get(lease.lease_id)
            if old is not None and old.state != lease.state:
                self._conn.execute(
                    "UPDATE slot_leases SET state = ? WHERE lease_id = ?",
                    (lease.state, lease.lease_id),
                )
        for lease in after.leases:
            if lease.lease_id not in known:
                self._conn.execute(
                    "INSERT INTO slot_leases (lease_id, run_id, node_id, slot_index, "
                    "cohort_id, agent_id, vm_id, state, acquired_at, expires_at, exclusive) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        lease.lease_id,
                        lease.who.run,
                        lease.who.node,
                        lease.slot,
                        lease.who.cohort,
                        lease.who.agent,
                        lease.who.vm,
                        lease.state,
                        lease.acquired,
                        lease.expires,
                        int(lease.exclusive),
                    ),
                )

    def _slot_limit(self, node_id: str) -> int:
        if self._slot_limits is None:
            return _MAX_NODE_SLOTS
        if node_id not in self._slot_limits:
            raise ClusterCapacityError(f"unknown node in capacity roster: {node_id!r}")
        return self._slot_limits[node_id]

    def register_placements(self, placements: Sequence[ShardPlacement]) -> None:
        """Atomically retire displaced lease generations and publish the new shard ranges.

        Leases inside the replacement range retain their board authorization.
        """
        with self._write_tx():
            for supplied in placements:
                # model_construct/model_copy can bypass validation at the caller.
                placement = ShardPlacement.model_validate(vars(supplied))
                self._require_run_scope(placement.run_id)
                end = placement.slot_start + placement.slot_count
                if end > self._slot_limit(placement.node_id):
                    raise ClusterCapacityError("shard range exceeds configured node capacity")
                key = (placement.run_id, placement.node_id, placement.cohort_id)
                before = core.State(
                    self._clock(),
                    shards=self._load_shards(key),
                    leases=self._load_leases(
                        "run_id = ? AND node_id = ? AND cohort_id = ? AND state = 'active'", key
                    ),
                )
                wanted = core.Shard(
                    *key,
                    start=placement.slot_start,
                    count=placement.slot_count,
                    cap=placement.budget_cap_micros,
                )
                decision = core.transition(before, core.Place(self._run_id, wanted))
                shard = decision.state.shard(key)
                if not decision.accepted or shard is None:
                    raise ValueError("budget cap cannot be below accrued spend")
                self._store_leases(before, decision.state)
                self._conn.execute(
                    "INSERT INTO shards (run_id, node_id, cohort_id, slot_start, "
                    "slot_count, budget_cap_micros, spent_micros, status) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 'active') "
                    "ON CONFLICT(run_id, node_id, cohort_id) DO UPDATE SET "
                    "slot_start = excluded.slot_start, "
                    "slot_count = excluded.slot_count, "
                    "budget_cap_micros = excluded.budget_cap_micros, "
                    "spent_micros = excluded.spent_micros, "
                    "status = excluded.status",
                    (*key, shard.start, shard.count, shard.cap, shard.spent),
                )

    def acquire_lease(
        self,
        *,
        lease_id: str,
        run_id: str,
        node_id: str,
        slot_index: int,
        cohort_id: str,
        agent_id: str,
        vm_id: str,
        expires_at: datetime,
        acquired_at: datetime | None = None,
    ) -> SlotLeaseRecord:
        self._require_run_scope(run_id)
        if type(slot_index) is not int or slot_index < 0:
            raise ValueError("slot_index must be >= 0")
        if slot_index >= self._slot_limit(node_id):
            raise ClusterCapacityError("slot_index exceeds node capacity")
        now_ts = _ensure_aware_utc(acquired_at).timestamp() if acquired_at else self._clock()
        exp_ts = _ensure_aware_utc(expires_at).timestamp()
        if exp_ts <= max(now_ts, self._clock()):
            raise ValueError("expires_at must be strictly after acquired_at")
        record = SlotLeaseRecord(
            lease_id=lease_id,
            run_id=run_id,
            node_id=node_id,
            slot_index=slot_index,
            cohort_id=cohort_id,
            agent_id=agent_id,
            vm_id=vm_id,
            state="active",
            acquired_at=now_ts,
            expires_at=exp_ts,
        )
        lease = core.Lease(
            lease_id=lease_id,
            who=core.Identity(run_id, node_id, cohort_id, agent_id, vm_id),
            slot=slot_index,
            acquired=now_ts,
            expires=exp_ts,
            exclusive=self._run_id is None,
        )
        try:
            with self._write_tx():
                before = core.State(
                    self._clock(),
                    shards=self._load_shards(lease.shard, active_only=True),
                    leases=self._load_leases(
                        "(node_id = ? AND slot_index = ? AND state = 'active') OR lease_id = ?",
                        (node_id, slot_index, lease_id),
                    ),
                )
                decision = core.transition(before, core.Acquire(self._run_id, lease))
                if decision.outcome == "no_shard":
                    raise ValueError(
                        f"no active shard placement for {run_id}/{node_id}/{cohort_id}"
                    )
                if decision.outcome == "out_of_range":
                    held = before.shards[0]
                    raise ValueError(
                        f"slot_index {slot_index} outside shard range "
                        f"[{held.start}, {held.start + held.count})"
                    )
                if decision.outcome == "bad_expiry":
                    raise ValueError("expires_at must be strictly after acquired_at")
                if not decision.accepted:
                    raise ValueError(f"slot lease conflict for {node_id}/{slot_index}")
                self._store_leases(before, decision.state)
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"slot lease conflict for {node_id}/{slot_index}") from exc
        return record

    def release_lease(self, lease_id: str, *, state: str = "released") -> bool:
        if state == "active":
            raise ValueError("release_lease requires a non-active terminal state")
        with contextlib.suppress(RunnerReplacedError), self._write_tx():
            before = core.State(
                self._clock(), leases=self._load_leases("lease_id = ?", (lease_id,))
            )
            decision = core.transition(before, core.Release(self._run_id, lease_id, state))
            self._store_leases(before, decision.state)
            return decision.accepted
        return False  # The successor retires every older lease itself.

    def active_leases(self, run_id: str) -> tuple[SlotLeaseRecord, ...]:
        self._require_run_scope(run_id)
        with self._lock:
            now = self._clock()
            leases = self._load_leases("run_id = ? AND state = 'active'", (run_id,))
        return tuple(
            SlotLeaseRecord(
                lease_id=lease.lease_id,
                run_id=lease.who.run,
                node_id=lease.who.node,
                slot_index=lease.slot,
                cohort_id=lease.who.cohort,
                agent_id=lease.who.agent,
                vm_id=lease.who.vm,
                state=lease.state,
                acquired_at=lease.acquired,
                expires_at=lease.expires,
            )
            for lease in sorted(leases, key=lambda x: (x.who.node, x.slot))
            if lease.live(now)
        )

    def record_shard_spend(
        self,
        run_id: str,
        node_id: str,
        cohort_id: str,
        delta_usd: float,
    ) -> float:
        self._require_run_scope(run_id)
        delta = usd_to_micros(delta_usd)
        with self._write_tx():
            key = (run_id, node_id, cohort_id)
            before = core.State(self._clock(), shards=self._load_shards(key))
            decision = core.transition(before, core.Spend(self._run_id, key, delta))
            shard = decision.state.shard(key)
            if shard is None:
                raise KeyError(f"unknown shard: {run_id}/{node_id}/{cohort_id}")
            if not decision.accepted:
                raise ValueError(f"shard budget exceeded for {node_id}/{cohort_id}")
            self._conn.execute(
                "UPDATE shards SET spent_micros = ? "
                "WHERE run_id = ? AND node_id = ? AND cohort_id = ?",
                (shard.spent, *key),
            )
            return shard.spent / 1_000_000

    def get_shard_budget(self, run_id: str, node_id: str, cohort_id: str) -> tuple[float, float]:
        """Return (budget_spent_usd, budget_cap_usd) for a registered shard."""
        self._require_run_scope(run_id)
        with self._lock:
            row = self._conn.execute(
                "SELECT spent_micros, budget_cap_micros FROM shards "
                "WHERE run_id = ? AND node_id = ? AND cohort_id = ?",
                (run_id, node_id, cohort_id),
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown shard: {run_id}/{node_id}/{cohort_id}")
        return int(row["spent_micros"]) / 1_000_000, int(row["budget_cap_micros"]) / 1_000_000
