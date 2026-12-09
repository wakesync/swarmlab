"""Lightweight multi-node cluster telemetry coordinator and SSE stream server."""

from __future__ import annotations

import contextlib
import hmac
import json
import queue
import threading
import urllib.parse
from collections.abc import Mapping
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import cast

from pydantic import ValidationError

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
        if max_dynamic_nodes < 1:
            raise ValueError("max_dynamic_nodes must be >= 1")
        if max_sse_subscribers < 1:
            raise ValueError("max_sse_subscribers must be >= 1")
        self.roster = roster
        self._allow_dynamic_nodes = allow_dynamic_nodes
        self._max_dynamic_nodes = max_dynamic_nodes
        self._max_sse_subscribers = max_sse_subscribers
        self._lock = threading.RLock()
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
        self._subscribers: set[queue.Queue[str | None]] = set()

    def subscribe(self) -> queue.Queue[str | None] | None:
        sub_queue: queue.Queue[str | None] = queue.Queue(maxsize=64)
        with self._lock:
            if len(self._subscribers) >= self._max_sse_subscribers:
                return None
            self._subscribers.add(sub_queue)
        return sub_queue

    def unsubscribe(self, sub_queue: queue.Queue[str | None]) -> None:
        with self._lock:
            self._subscribers.discard(sub_queue)

    def close_subscribers(self) -> None:
        with self._lock:
            subscribers = tuple(self._subscribers)
            self._subscribers.clear()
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
            if node_id not in self._nodes:
                if not self._allow_dynamic_nodes or len(self._nodes) >= self._max_dynamic_nodes:
                    raise UnknownClusterNodeError(node_id)
                self._node_order.append(node_id)
            previous = self._nodes.get(node_id)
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
            for stat in payload.inference_stats:
                self._inference_stats[stat.backend_name] = stat
            for update in payload.frontier_updates:
                self._frontier[update.problem_id] = update
            snapshot = self._build_snapshot_locked(now)
            event_frame = _format_sse_event("state", snapshot.model_dump_json())
            subscribers = tuple(self._subscribers)

        for sub_queue in subscribers:
            self._enqueue_nonblocking(sub_queue, event_frame)
        return snapshot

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

        sub_queue = coordinator.store.subscribe()
        if sub_queue is None:
            self._send_json(503, {"error": "too_many_subscribers"})
            return

        sent = 0
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            initial = coordinator.store.snapshot()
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
