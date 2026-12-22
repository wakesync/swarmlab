"""24/7 multi-purpose fleet runner for live microVM agents across the worker cluster.

``FleetRunner`` fans ``LiveMicroVMAgent`` rollouts out over a pool of worker
daemons (``robot-swarm-1..6`` at ``http://10.77.0.X:18910``):

- Health-checks workers and atomically reserves a session on the
  least-loaded healthy node together with Witness capacity on a healthy
  worker whose ``daemon_id`` differs from the work session daemon (and on a
  different host whenever one is healthy). When no independent daemon is
  available the episode is deferred: it never falls back to verifying on the
  work daemon unless ``allow_same_node_witness`` is set for local debugging,
  in which case receipts are capped at ``LIMITED`` without security acceptance.
- Enforces a cluster-wide hard USD cap (``max_budget_usd``) through a parent
  :class:`~swarmlab.harness.live_agent.BudgetMeter`; every rollout additionally
  has its own per-run cap.
- Replays the ledger frontier from eligible attested receipts only
  (security-accepted, at or above ``evidence_floor``) after every verdict and
  hands the best metric plus a neutralized, untrusted hint to later workers.
- Writes an atomically replaced JSON status snapshot (``ClusterStateSnapshot``
  compatible ``cluster_state`` block) and a ``SwarmEvent`` telemetry stream
  (SQLite WAL :class:`~swarmlab.telemetry.store.TelemetryStore`), and can serve
  ``GET /api/state`` + ``GET /api/events`` so
  ``python -m swarmlab.dashboard --coordinator-url`` shows live runs.

Run bounded with ``--episodes N`` or continuously with ``--daemon``.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import fcntl
import hashlib
import itertools
import json
import logging
import math
import os
import queue
import random
import re
import secrets
import shlex
import signal
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, BinaryIO, Literal, Never, cast
from urllib.parse import urlsplit

import yaml

from swarmlab.cluster.board import BoardError, BoardIntegrityError, BoardPost, post_digest
from swarmlab.cluster.config import (
    ClusterStateSnapshot,
    FrontierUpdate,
    NodeTelemetry,
    RolloutPhase,
    RolloutTelemetry,
)
from swarmlab.cluster.ed25519 import generate_keypair, keypair_from_seed
from swarmlab.cluster.fleet_board import BoardEpisode, FleetBoard, FleetBoardConfig, board_slug
from swarmlab.cluster.fleet_dvr import (
    FLEET_EVENT_KINDS,
    board_post_event,
    episode_vm_id,
    frontier_event,
    leg_table,
    project_fleet_payload,
)
from swarmlab.cluster.gateway_lease import (
    GatewayLeaseError,
    GatewayRoute,
    GatewaySlotBusyError,
    GatewaySlotLease,
    GatewaySlotPool,
)
from swarmlab.cluster.live_gate import (
    PatchGuardGate,
    TransientPreflightError,
)
from swarmlab.cluster.service_guard import (
    BoundedThreadingHTTPServer,
    bearer_ok,
    require_safe_bind,
)
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ProblemSpec,
    RecordNotFoundError,
    Verdict,
)
from swarmlab.contracts.fp2 import FP2_IDS, fp2_screen_command_allowed
from swarmlab.core import fleet_runner as lifecycle
from swarmlab.core import relay
from swarmlab.core.map_elites import (
    InsertResult,
    NicheArchive,
    NicheAxis,
    NicheConfig,
    NicheEntry,
    describe_unified_diff,
)
from swarmlab.core.referee import RefereeConfig
from swarmlab.core.witness_pool import accepts_shape, has_slot
from swarmlab.harness.file_lock import (
    DEFAULT_LOCK_TIMEOUT_S,
    SNAPSHOT_LOCK_TIMEOUT_REASON,
    STARTUP_LOCK_TIMEOUT_S,
    SnapshotLockTimeoutError,
    snapshot_lock,
)
from swarmlab.harness.live_agent import (
    DEFAULT_EVIDENCE_FLOOR,
    AgentLimits,
    BoardKindFilter,
    BoardReader,
    BoardReadResult,
    BudgetMeter,
    ChatClient,
    FrontierHint,
    LedgerPreload,
    LiveMicroVMAgent,
    LiveRunOutcome,
    ModelPricing,
    NicheReference,
    OpenAICompatibleLLMClient,
    RemoteWorkerClient,
    ReplayDeferred,
    RepoSource,
    SubmissionGate,
    TurnRefereeHook,
    VMShape,
    WitnessReservation,
    WitnessScreenPolicy,
    WorkerError,
    WorkerHealth,
    WorkerProtocolError,
    guarded_frontier,
    is_substantive_unified_diff,
    preload_ledger_snapshot,
    resolve_effective_baseline,
    sanitize_untrusted_hint,
    validate_worker_token,
    verify_ledger_attempt,
    verify_ledger_attempts,
    witness_rpc,
)
from swarmlab.harness.referee_adapter import make_two_gate_referee_factory
from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig
from swarmlab.telemetry.schema import RUN_ID_PATTERN, EventKind, LegRecord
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
    "parse_price_table",
]

_NODE_ID_RE = re.compile(r"[^a-z0-9._-]+")
_SAFE_ARCHIVE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_HINT_DIFF_CHARS = 1500
_NICHE_AXIS_CHOICES: tuple[NicheAxis, ...] = ("path", "path_size", "path_scope", "dir_scope")
_NICHE_ELIGIBLE_STATUSES: frozenset[str] = frozenset({"submitted", "max_turns", "budget_exhausted"})
_FLEET_ARCHIVE_VERSION = 1
_MAX_ARCHIVE_BYTES = 8 * 1024 * 1024
_FLEET_ARCHIVE_KEYS: frozenset[str] = frozenset(
    {
        "fleet_archive_version",
        "problem_id",
        "base_sha",
        "evidence_floor",
        "min_replicates",
        "archive",
    }
)
_JAIL_ERROR = (
    "verified_oracle requires an independent healthy Witness reporting jailed_verify=true "
    "on /v1/health; start the Witness with --jailed-verify and check --witness-host"
)


@dataclass(frozen=True)
class _FleetArchiveEnvelope:
    """Metadata header binding a persisted NicheArchive to one problem, base, and policy."""

    problem_id: str
    base_sha: str
    evidence_floor: str
    min_replicates: int

    def wrap(self, archive: NicheArchive) -> dict[str, object]:
        return {
            "fleet_archive_version": _FLEET_ARCHIVE_VERSION,
            "problem_id": self.problem_id,
            "base_sha": self.base_sha,
            "evidence_floor": self.evidence_floor,
            "min_replicates": self.min_replicates,
            "archive": archive.to_dict(),
        }


@dataclass
class _NicheReservation:
    """Transient in-flight seed reservation separated from committed archive selections."""

    attempt_id: str
    niche_key: str
    slot: int
    problem_id: str
    committed: bool = False
    released: bool = False


def _default_archive_path(ledger_root: Path, problem: ProblemSpec) -> Path:
    safe_pid = _SAFE_ARCHIVE_ID_RE.sub("_", problem.problem_id).strip("._-") or "problem"
    safe_pid = safe_pid[:64]
    safe_sha = re.sub(r"[^A-Za-z0-9_-]+", "", problem.base_sha)[:12] or "base"
    return ledger_root / f"niche_archive_{safe_pid}_{safe_sha}.json"


def _anchor_path(path: Path) -> Path:
    return path if path.is_absolute() else Path.cwd() / path


def _reject_symlink_path(path: Path, *, trusted_root: Path | None = None) -> None:
    """Reject symlinks at/inside ``trusted_root`` and ``path`` while tolerating symlinked host ancestors."""
    anchored = _anchor_path(path)
    if anchored.is_symlink():
        raise ValueError(f"niche archive path must not be a symlink: {path}")
    if trusted_root is None:
        if anchored.parent.is_symlink():
            raise ValueError(f"niche archive path ancestor must not be a symlink: {path.parent}")
        return
    root = _anchor_path(trusted_root)
    if root.is_symlink():
        raise ValueError(f"niche archive ledger root must not be a symlink: {trusted_root}")
    root_parts = root.parts
    target_parts = anchored.parts
    common_len = 0
    for rp, tp in zip(root_parts, target_parts, strict=False):
        if rp != tp:
            break
        common_len += 1
    if common_len == 0:
        if anchored.parent.is_symlink():
            raise ValueError(f"niche archive path ancestor must not be a symlink: {path.parent}")
        return
    start = common_len if common_len < len(target_parts) else max(1, len(target_parts) - 1)
    cursor = Path(*target_parts[:start])
    if cursor == root and cursor.is_symlink():
        raise ValueError(f"niche archive path ancestor must not be a symlink: {cursor}")
    for part in target_parts[start:]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"niche archive path must not be a symlink: {cursor}")


def _reject_nonfinite_archive_json(constant: str) -> object:
    raise ValueError(f"niche archive contains forbidden non-finite JSON constant: {constant!r}")


def _reject_duplicate_archive_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"niche archive contains duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _parse_archive_envelope(raw_text: str) -> tuple[_FleetArchiveEnvelope, NicheArchive]:
    try:
        decoded: object = json.loads(
            raw_text,
            parse_constant=_reject_nonfinite_archive_json,
            object_pairs_hook=_reject_duplicate_archive_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid niche archive JSON: {exc}") from exc
    if type(decoded) is not dict:
        raise ValueError("niche archive root must be a JSON object")
    obj = cast(dict[object, object], decoded)
    keys = {k for k in obj if type(k) is str}
    if len(keys) != len(obj):
        raise ValueError("niche archive keys must be strings")
    missing = _FLEET_ARCHIVE_KEYS - keys
    extra = keys - _FLEET_ARCHIVE_KEYS
    if missing:
        raise ValueError(f"niche archive envelope missing required keys: {sorted(missing)}")
    if extra:
        raise ValueError(f"niche archive envelope contains unexpected keys: {sorted(extra)}")
    version = obj["fleet_archive_version"]
    if type(version) is not int or version != _FLEET_ARCHIVE_VERSION:
        raise ValueError(
            f"unsupported fleet_archive_version {version!r} (expected {_FLEET_ARCHIVE_VERSION})"
        )
    problem_id = obj["problem_id"]
    if type(problem_id) is not str or not problem_id.strip():
        raise ValueError("niche archive problem_id must be a non-empty string")
    base_sha = obj["base_sha"]
    if type(base_sha) is not str or not base_sha.strip():
        raise ValueError("niche archive base_sha must be a non-empty string")
    evidence_floor = obj["evidence_floor"]
    if type(evidence_floor) is not str or not evidence_floor.strip():
        raise ValueError("niche archive evidence_floor must be a non-empty string")
    min_replicates = obj["min_replicates"]
    if type(min_replicates) is not int or min_replicates < 1:
        raise ValueError("niche archive min_replicates must be an int >= 1")
    archive = NicheArchive.from_dict(obj["archive"])
    return (
        _FleetArchiveEnvelope(
            problem_id=problem_id,
            base_sha=base_sha,
            evidence_floor=evidence_floor,
            min_replicates=min_replicates,
        ),
        archive,
    )


def _load_archive(
    path: Path, *, trusted_root: Path | None = None
) -> tuple[_FleetArchiveEnvelope, NicheArchive] | None:
    """Load and strictly validate a versioned fleet NicheArchive JSON file, refusing symlinks and FIFOs."""
    _reject_symlink_path(path, trusted_root=trusted_root)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"niche archive path must not be a symlink: {path}") from None
        raise ValueError(
            f"cannot open niche archive {path}: {exc.strerror or type(exc).__name__}"
        ) from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"niche archive path must be a regular file: {path}")
        if st.st_size > _MAX_ARCHIVE_BYTES:
            raise ValueError(
                f"niche archive exceeds maximum size of {_MAX_ARCHIVE_BYTES} bytes: {path}"
            )
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            raw_bytes = handle.read(_MAX_ARCHIVE_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw_bytes) > _MAX_ARCHIVE_BYTES:
        raise ValueError(
            f"niche archive exceeds maximum size of {_MAX_ARCHIVE_BYTES} bytes: {path}"
        )
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"niche archive is not valid UTF-8: {path}") from exc
    return _parse_archive_envelope(raw_text)


_BACKPRESSURE_REASONS = frozenset({SNAPSHOT_LOCK_TIMEOUT_REASON, "witness_admission_timeout"})


def _pending_niche_dir(archive_path: Path) -> Path:
    return archive_path.parent / f".{archive_path.name}.pending"


def _record_pending_niche_insert(archive_path: Path, problem_id: str, attempt_id: str) -> None:
    """Record a zero-trust attempt ID marker so a skipped niche insert recovers from the ledger."""
    pending_dir = _pending_niche_dir(archive_path)
    try:
        pending_dir.mkdir(parents=True, exist_ok=True)
        marker = pending_dir / f"{attempt_id}.json"
        if marker.exists():
            return
        payload = json.dumps(
            {"attempt_id": attempt_id, "problem_id": problem_id}, sort_keys=True
        ).encode("utf-8")
        fd, tmp = tempfile.mkstemp(prefix=".pending-niche-", suffix=".tmp", dir=pending_dir)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, marker)
        finally:
            Path(tmp).unlink(missing_ok=True)
    except OSError:
        return


def _clean_archive_temps(path: Path) -> str:
    # Caller owns this archive's lock, not other archives in the directory.
    prefix = f".niche-archive-{hashlib.sha256(os.fsencode(path.name)).hexdigest()}-"
    for stale in path.parent.glob(f"{prefix}*.tmp"):
        with contextlib.suppress(OSError):
            if stat.S_ISREG(stale.lstat().st_mode):
                stale.unlink()
    return prefix


def _save_archive(
    path: Path,
    archive: NicheArchive,
    *,
    envelope: _FleetArchiveEnvelope,
    trusted_root: Path | None = None,
) -> None:
    """Persist ``archive`` wrapped in ``envelope`` atomically via temp file + fsync + os.replace."""
    _reject_symlink_path(path, trusted_root=trusted_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_path(path, trusted_root=trusted_root)
    parent_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        parent_fd = os.open(path.parent, parent_flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(
                f"niche archive parent directory must not be a symlink: {path.parent}"
            ) from None
        raise
    os.close(parent_fd)

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        existing_fd = os.open(path, flags)
    except FileNotFoundError:
        existing_fd = -1
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"niche archive path must not be a symlink: {path}") from None
        raise
    if existing_fd >= 0:
        try:
            st = os.fstat(existing_fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"niche archive path must be a regular file: {path}")
        finally:
            os.close(existing_fd)

    payload_text = json.dumps(
        envelope.wrap(archive), sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    data = (payload_text + "\n").encode("utf-8")
    if len(data) > _MAX_ARCHIVE_BYTES:
        raise ValueError(
            f"serialized niche archive exceeds maximum size of {_MAX_ARCHIVE_BYTES} bytes"
        )
    fd, tmp = tempfile.mkstemp(prefix=_clean_archive_temps(path), suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if path.is_symlink():
            raise ValueError(f"niche archive path must not be a symlink: {path}")
        os.replace(tmp, path)
    finally:
        if fd >= 0:
            os.close(fd)
        Path(tmp).unlink(missing_ok=True)
    try:
        dir_fd = os.open(path.parent, parent_flags)
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _format_frontier_niches_summary(
    archive: NicheArchive, *, selected_niche_key: str, max_items: int = 8
) -> str:
    summary = archive.lineage_summary()
    niches = cast(list[dict[str, object]], summary["niches_by_metric"])
    if not niches:
        return ""
    lines = [
        f"Active niches ({len(niches)}/{archive.config.max_niches}, axis={archive.config.axis}):"
    ]
    for item in niches[:max_items]:
        key = re.sub(r"[\r\n\x00-\x1f\x7f]+", " ", str(item["niche_key"]))[:128]
        primary = re.sub(r"[\r\n\x00-\x1f\x7f]+", " ", str(item["primary_path"]))[:128]
        marker = "*" if str(item["niche_key"]) == selected_niche_key else "-"
        lines.append(
            f"  {marker} {key}: metric={item['metric']} "
            f"path={primary} churn={item['churn_lines']} "
            f"sel={item['selections']} imp={item['offspring_improvements']}"
        )
    if len(niches) > max_items:
        lines.append(f"  ... ({len(niches) - max_items} more niches)")
    return "\n".join(lines)


def _improves_over(
    metric: float,
    reference: float,
    *,
    direction: Literal["minimize", "maximize"],
    min_delta: float,
    noise_floor_ratio: float,
) -> bool:
    threshold = max(min_delta, abs(reference) * noise_floor_ratio)
    if direction == "minimize":
        return metric < reference - threshold
    return metric > reference + threshold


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
    bookings: list[tuple[str, str | None]] = field(default_factory=list[tuple[str, str | None]])
    last_error: str | None = None
    last_checked: float = 0.0
    failures: int = 0
    witness_retry_at: float = 0.0
    alias_of: str | None = None

    @property
    def witness_inflight(self) -> int:
        return len(self.bookings)

    @property
    def identity(self) -> tuple[str, str | None]:
        return (self.node_name or "").strip().lower(), self.daemon_id

    # Concurrent bookings are interchangeable: admission blocks identity drift
    # until the last outstanding booking has drained, including across refresh.
    @property
    def reserved_host(self) -> str:
        return self.bookings[-1][0] if self.bookings else ""

    @property
    def reserved_daemon(self) -> str | None:
        return self.bookings[-1][1] if self.bookings else None

    @property
    def node_id(self) -> str:
        return _node_slug(self.health.node if self.health else self.url)

    @property
    def daemon_id(self) -> str | None:
        return self.health.daemon_id if self.health else None

    @property
    def node_name(self) -> str | None:
        return self.health.node if self.health else None

    @property
    def build_sha(self) -> str | None:
        return self.health.build_sha if self.health else None

    daemon_peers: tuple[NodeState, ...] = field(default=(), init=False, repr=False, compare=False)

    @property
    def daemon_inflight(self) -> int:
        return self.inflight + sum(n.inflight for n in self.daemon_peers)

    @property
    def daemon_witness_inflight(self) -> int:
        return self.witness_inflight + sum(n.witness_inflight for n in self.daemon_peers)

    def load(self) -> tuple[float, int]:
        health = self.health
        if health is None or health.max_sessions <= 0:
            return (1.0, self.daemon_inflight)
        used = max(health.active_sessions, self.daemon_inflight)
        return (used / health.max_sessions, -health.ram_free_mib)

    def has_capacity(self, *, witness: bool = False) -> bool:
        health = self.health
        if not self.healthy or health is None or self.alias_of is not None:
            return False
        work = max(health.active_sessions, self.daemon_inflight - self.daemon_witness_inflight)
        verifies = max(health.active_verifies, self.daemon_witness_inflight)
        exclusive = health.exclusive_verify or health.verify_pins
        if witness:
            if work and (exclusive or work + verifies >= health.max_sessions):
                return False
            return has_slot(
                health.verify_slots,
                health.active_verifies,
                self.daemon_witness_inflight,
                health.available_verify_slots,
            )
        return not (exclusive and verifies) and work + verifies < health.max_sessions


class _LaneDeadline(WorkerError):
    pass


def _normalize_hosts(single: str | None, hosts: tuple[str, ...]) -> tuple[str, ...]:
    values = hosts if single is None else (single, *hosts)
    names = dict.fromkeys(part.strip().lower() for value in values for part in value.split(","))
    if "" in names:
        raise ValueError("empty witness host")
    return tuple(names)


class NodePool:
    """Health-checked worker pool with least-loaded routing and local in-flight accounting.

    Nodes are identified by the per-process ``daemon_id`` each worker reports on
    ``/v1/health``. Two URLs that report the same ``daemon_id`` are aliases of
    one daemon: only the first is routable, so aliases never pose as an
    independent Witness.
    """

    def __init__(
        self,
        urls: Sequence[str],
        *,
        token: str | None = None,
        timeout_s: float = 30.0,
        health_ttl_s: float = 5.0,
        client_factory: Callable[[str], RemoteWorkerClient] | None = None,
        witness_host: str | None = None,
        witness_hosts: tuple[str, ...] = (),
    ) -> None:
        if not urls:
            raise ValueError("at least one worker URL is required")

        def default_factory(url: str) -> RemoteWorkerClient:
            return RemoteWorkerClient(url, token=token, timeout_s=timeout_s)

        factory = client_factory or default_factory
        self._nodes = [NodeState(url=u, client=factory(u)) for u in dict.fromkeys(urls)]
        # SIGINT/SIGTERM can interrupt the main thread while it holds this lock.
        # runner.stop() -> wake_waiters() must be able to reacquire it.
        self._lock = threading.RLock()
        # Leave a selection window after each asynchronous probe, even at TTL zero.
        self._ttl = max(0.05, health_ttl_s)
        self._probe_timeout_s = timeout_s
        self._checking: dict[str, threading.Event] = {}
        self.witness_concurrency = 1
        self.witness_hosts = _normalize_hosts(witness_host, witness_hosts)
        self.witness_host = ",".join(self.witness_hosts) or None
        self._cond = threading.Condition(self._lock)

    @property
    def nodes(self) -> tuple[NodeState, ...]:
        return tuple(self._nodes)

    def refresh(self, force: bool = False, *, timeout_s: float | None = None) -> None:
        """Wait one shared budget; unfinished probes retain ownership of their URLs."""
        deadline = time.monotonic() + (self._probe_timeout_s if timeout_s is None else timeout_s)
        for done in self.schedule_health(force):
            if not done.wait(max(0.0, deadline - time.monotonic())):
                break

    def schedule_health(self, force: bool = False, *, grace: bool = False) -> list[threading.Event]:
        """Coalesce concurrent probes per URL; return completion events."""
        pending: list[threading.Event] = []
        with self._lock:
            now = time.monotonic()
            for node in self._nodes:
                if node.url in self._checking:
                    pending.append(self._checking[node.url])
                elif (
                    (
                        force
                        and (
                            not grace
                            or self.witness_host is None
                            or not self._work_host(node)
                            or not node.healthy
                        )
                    )
                    or not node.last_checked
                    or now - node.last_checked >= self._ttl
                ):
                    done = self._checking[node.url] = threading.Event()
                    pending.append(done)
                    try:
                        threading.Thread(target=self._probe, args=(node,), daemon=True).start()
                    except BaseException:
                        self._checking.pop(node.url, None)
                        done.set()
                        raise
        return pending

    def _probe(self, node: NodeState) -> None:
        health = None
        error = "health probe failed"
        try:
            health = node.client.health()
            error = "worker reported not ok"
        except Exception as exc:
            error = str(exc)
        finally:
            with self._lock:
                if health is not None:
                    node.health = health
                node.healthy = health is not None and health.ok
                node.last_error = None if node.healthy else error
                node.last_checked = time.monotonic()
                node.failures = 0 if node.healthy else node.failures + 1
                self._mark_aliases_locked()
                self._checking.pop(node.url).set()
                self._cond.notify_all()

    def _mark_aliases_locked(self) -> None:
        # Keep reservations on the URL that must release them, including when
        # that URL is unhealthy. Only the admission owner changes on recovery.
        groups: dict[str, list[NodeState]] = {}
        for node in self._nodes:
            node.alias_of = None
            node.daemon_peers = ()
            if node.daemon_id is not None:
                groups.setdefault(node.daemon_id, []).append(node)
        for group in groups.values():
            owner = next((n for n in group if n.healthy), None)
            for node in group:
                node.daemon_peers = tuple(n for n in group if n is not node)
                if owner is not None and node is not owner:
                    node.alias_of = owner.url
                    if node.healthy:
                        node.last_error = "alias of another worker URL (same daemon_id)"

    def healthy_nodes(self) -> list[NodeState]:
        with self._lock:
            return [n for n in self._nodes if n.healthy and n.alias_of is None]

    def has_healthy_work(self) -> bool:
        with self._lock:
            return any(n.healthy and n.alias_of is None and self._work_host(n) for n in self._nodes)

    def wake_waiters(self) -> None:
        """Notify under the same lock as the stop check so a wakeup cannot be lost."""
        with self._cond:
            self._cond.notify_all()

    def _wait(
        self,
        choose: Callable[[], tuple[NodeState, ...]],
        timeout_s: float,
        stopped: Callable[[], bool] = lambda: False,
        *,
        witness_only: bool = False,
    ) -> tuple[NodeState, ...]:
        """Choose and reserve the entire request under one lock, or hold nothing."""
        deadline = time.monotonic() + timeout_s
        while True:
            self.schedule_health()
            with self._lock:
                if stopped():
                    return ()
                best = choose()
                if best:
                    for index, node in enumerate(best):
                        node.inflight += 1
                        if witness_only or index == 1:
                            node.bookings.append(node.identity)
                    return best
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return ()
                self._cond.wait(min(remaining, max(0.05, self._ttl / 2)))

    def _work_host(self, node: NodeState) -> bool:
        name = (node.node_name or "").strip().lower()
        return self.witness_host is None or bool(name and name not in self.witness_hosts)

    def _work_ready(self, node: NodeState) -> bool:
        return node.url not in self._checking and node.has_capacity() and self._work_host(node)

    def acquire(
        self,
        *,
        exclude: str | None = None,
        timeout_s: float = 30.0,
        stopped: Callable[[], bool] = lambda: False,
    ) -> NodeState | None:
        """Reserve one in-flight slot on the least-loaded healthy node with capacity."""

        def choose() -> tuple[NodeState, ...]:
            candidates = [n for n in self._nodes if self._work_ready(n) and n.url != exclude]
            return (min(candidates, key=lambda n: (n.load(), n.url)),) if candidates else ()

        nodes = self._wait(choose, timeout_s, stopped)
        return nodes[0] if nodes else None

    def has_jailed_witness(
        self,
        timeout_s: float = 0.0,
        *,
        force: bool = False,
        stopped: Callable[[], bool] = lambda: False,
    ) -> bool:
        # No retry budget means one fresh pass bounded by the client timeout.
        once = timeout_s <= 0
        deadline = time.monotonic() + (self._probe_timeout_s if once else timeout_s)
        force = force or once
        while not stopped():
            for done in self.schedule_health(force, grace=not once):
                while not done.is_set():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or stopped():
                        return False
                    done.wait(min(0.05, remaining))
            with self._lock:
                if self._jailed_pair_locked():
                    return True
                if once or all(n.healthy for n in self._nodes):
                    return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            retry = time.monotonic() + min(0.5, remaining / 2 if not force else remaining)
            while (delay := retry - time.monotonic()) > 0:
                if stopped():
                    return False
                time.sleep(min(0.05, delay))
            if time.monotonic() >= deadline:
                return False
            force = True
        return False

    def _jailed_pair_locked(self) -> bool:
        # Dedicated lanes are reserved lazily. Check capability, not current capacity,
        # before paying for research; a busy lane can still serve the eventual replay.
        nodes = [n for n in self._nodes if n.healthy and n.alias_of is None]
        return any(
            w.health is not None
            and w.health.jailed_verify is True
            and (
                self.witness_host is None
                or (w.node_name or "").strip().lower() in self.witness_hosts
            )
            and any(n.daemon_id != w.daemon_id and self._work_host(n) for n in nodes)
            for w in nodes
        )

    def acquire_research(
        self,
        *,
        timeout_s: float,
        allow_same_node_witness: bool,
        require_jailed: bool = False,
        stopped: Callable[[], bool] = lambda: False,
    ) -> tuple[NodeState, NodeState | None] | None:
        # Only a disjoint lane can safely wait for replay while holding work.
        if self.witness_host is None:
            return self.acquire_pair(
                timeout_s=timeout_s,
                allow_same_node_witness=allow_same_node_witness,
                require_jailed=require_jailed,
                stopped=stopped,
            )
        work = self.acquire(timeout_s=timeout_s, stopped=stopped)
        return (work, None) if work is not None else None

    def has_eligible_jailed_witness(
        self, work: NodeState, excluded: frozenset[str] = frozenset()
    ) -> bool:
        # A reservation timeout says nothing about capability: a peer may be
        # refreshing, booked, or already free again by the time we take the lock.
        with self._lock:
            if work.daemon_id is None or not self._work_host(work):
                return False
            return any(
                n.alias_of is None
                and n.identity[0] in self.witness_hosts
                and n.url not in excluded
                and n.url != work.url
                and n.daemon_id is not None
                and n.daemon_id != work.daemon_id
                and n.healthy
                and n.health is not None
                and n.health.jailed_verify is True
                for n in self._nodes
            )

    def lane_busy(self, *, require_jailed: bool = False) -> bool:
        with self._lock:
            busy = self._busy_hosts_locked()
            eligible = [
                n
                for n in self._nodes
                if n.alias_of is None
                and n.identity[0] in self.witness_hosts
                and (n.healthy or n.daemon_inflight)
                and (
                    not require_jailed
                    or (n.healthy and n.health and n.health.jailed_verify is True)
                )
            ]
            return bool(eligible) and all(
                n.identity[0] in busy or any(b != n.identity for b in n.bookings) for n in eligible
            )

    def _busy_hosts_locked(self) -> set[str]:
        # Daemons on the same physical host share a cap; URL aliases are
        # already folded into daemon_inflight. Keep other hosts independent.
        used: dict[str, int] = {}
        for node in self._nodes:
            for booked_host, _ in node.bookings:
                used[booked_host] = used.get(booked_host, 0) + 1
        busy = {host for host, count in used.items() if count >= self.witness_concurrency}
        for node in self._nodes:
            host = (node.node_name or "").strip().lower()
            if node.alias_of is not None or host not in self.witness_hosts:
                continue
            remote = node.health.active_verifies if node.healthy and node.health else 0
            local = sum(
                booking == node.identity
                for peer in (node, *node.daemon_peers)
                for booking in peer.bookings
            )
            work = node.daemon_inflight - node.daemon_witness_inflight
            used[host] = used.get(host, 0) + max(work, remote - local)
            if used[host] >= self.witness_concurrency or self._lane_node_busy(node):
                busy.add(host)
        return busy

    def _lane_node_busy(self, n: NodeState) -> bool:
        if n.alias_of is not None:
            return False
        # In-process reservations, plus advisory sessions and one-shot verifies that
        # other schedulers started, as last seen by the health probe.
        h = n.health if n.healthy else None
        slots = min(self.witness_concurrency, h.verify_slots) if h else 1
        return bool(
            (h and (h.active_sessions or not n.has_capacity(witness=True)))
            or max(n.daemon_inflight, h.active_verifies if h else 0) >= slots
        )

    def wait_for_lane(
        self,
        work: NodeState,
        timeout_s: float,
        stopped: Callable[[], bool],
        deadline_s: float | None = None,
        *,
        require_jailed: bool = False,
    ) -> NodeState:
        # A healthy busy lane can outlast many acquisition windows.
        end = None if deadline_s is None else time.monotonic() + max(0.0, deadline_s)
        while not stopped():
            step = max(0.05, timeout_s)
            if end is not None:
                if (left := end - time.monotonic()) <= 0:
                    raise _LaneDeadline("independent witness lane wait deadline exceeded")
                step = min(step, left)
            witness = self.acquire_witness(
                work, timeout_s=step, require_jailed=require_jailed, stopped=stopped
            )
            if witness is not None:
                return witness
            if not self.lane_busy(require_jailed=require_jailed):
                # A failed probe can hide a busy lane for the entire health TTL.
                # Never pass an expired budget as zero (a full client-timeout pass).
                if require_jailed:
                    grace = timeout_s if end is None else min(timeout_s, end - time.monotonic())
                    if grace <= 0 or not self.has_jailed_witness(
                        grace, force=True, stopped=stopped
                    ):
                        break
                # A release may have raced the timeout. Retry before failing closed.
                retry = 0.05 if end is None else min(0.05, end - time.monotonic())
                if stopped() or retry <= 0:
                    break
                witness = self.acquire_witness(
                    work, timeout_s=retry, require_jailed=require_jailed, stopped=stopped
                )
                if witness is not None:
                    return witness
                if not self.lane_busy(require_jailed=require_jailed):
                    break
        raise WorkerError("independent witness lane unavailable")

    def acquire_pair(
        self,
        *,
        timeout_s: float,
        allow_same_node_witness: bool = False,
        require_jailed: bool = False,
        stopped: Callable[[], bool] = lambda: False,
    ) -> tuple[NodeState, NodeState | None] | None:
        """Reserve a work slot and an independent replay slot without partial holds."""

        def choose() -> tuple[NodeState, ...]:
            available = sorted(
                (n for n in self._nodes if self._work_ready(n)), key=lambda n: (n.load(), n.url)
            )
            for work in available:
                witnesses = self._witness_candidates_locked(work, require_jailed)
                if witnesses:
                    return work, min(witnesses, key=self._witness_rank)
            if (
                available
                and not require_jailed
                and allow_same_node_witness
                and self.witness_host is None
            ):
                return (available[0],)
            return ()

        nodes = self._wait(choose, timeout_s, stopped)
        if not nodes:
            return None
        return nodes[0], nodes[1] if len(nodes) == 2 else None

    def _witness_candidates_locked(
        self, work: NodeState, require_jailed: bool = False
    ) -> list[NodeState]:
        work_daemon = work.daemon_id
        if work_daemon is None:
            return []
        candidates = [
            n
            for n in self._nodes
            if n.url not in self._checking
            and n.has_capacity(witness=True)
            and all(booking == n.identity for booking in n.bookings)
            and n.daemon_id is not None
            and (not require_jailed or (n.health is not None and n.health.jailed_verify is True))
            and n.daemon_id != work_daemon
            and n.url != work.url
        ]
        if self.witness_host is not None:
            if not self._work_host(work):
                return []
            ready = set(self.witness_hosts) - self._busy_hosts_locked()
            return [n for n in candidates if (n.node_name or "").strip().lower() in ready]
        distinct_hosts = [n for n in candidates if n.node_name != work.node_name]
        return distinct_hosts or candidates

    @staticmethod
    def _witness_rank(node: NodeState) -> tuple[float, tuple[float, int], str]:
        return max(0.0, node.witness_retry_at - time.monotonic()), node.load(), node.url

    def acquire_witness(
        self,
        work: NodeState,
        *,
        timeout_s: float = 30.0,
        require_jailed: bool = False,
        stopped: Callable[[], bool] = lambda: False,
        excluded: frozenset[str] = frozenset(),
    ) -> NodeState | None:
        """Reserve capacity on a healthy daemon independent of ``work``.

        The Witness must report a different ``daemon_id`` than the work node,
        and a different host name whenever any such host is available. Returns
        None (fail closed) when no independent daemon has capacity in time.
        """

        def choose() -> tuple[NodeState, ...]:
            candidates = [
                n
                for n in self._witness_candidates_locked(work, require_jailed)
                if n.url not in excluded
            ]
            return (min(candidates, key=self._witness_rank),) if candidates else ()

        nodes = self._wait(choose, timeout_s, stopped, witness_only=True)
        return nodes[0] if nodes else None

    def release(self, node: NodeState, *, failed: bool = False, witness: bool = False) -> None:
        with self._lock:
            node.inflight = max(0, node.inflight - 1)
            if (witness or node.witness_inflight > node.inflight) and node.bookings:
                node.bookings.pop()
            if failed:
                if witness:
                    node.witness_retry_at = time.monotonic() + 30.0
                node.failures += 1
                node.healthy = node.failures < 3 and node.healthy
                node.last_checked = 0.0
            self._cond.notify_all()

    def pick_witness(self, work: NodeState) -> NodeState | None:
        """Least-loaded independent daemon for ``work`` without reserving capacity."""
        with self._lock:
            candidates = self._witness_candidates_locked(work)
            return min(candidates, key=self._witness_rank) if candidates else None

    def witness_status(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {
                host: {
                    "capacity": self.witness_concurrency,
                    "inflight": sum(
                        booked == host for n in self._nodes for booked, _ in n.bookings
                    ),
                }
                for host in self.witness_hosts
            }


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

    def preflight(self) -> None:
        """SubmissionGate has no preflight hook; non-PatchGuardGate gates skip this check."""
        if isinstance(self.gate, PatchGuardGate):
            if self.problem.problem_id in FP2_IDS:
                self.gate.preflight(self.problem, require_pin=True)
            else:
                self.gate.preflight(self.problem)


type LLMFactory = Callable[[int], ChatClient]


class _DerivedHosts(tuple[str, ...]):
    """Keep explicit tuple input separate when dataclasses.replace copies both fields."""

    # dataclasses.asdict(FleetConfig) loses this provenance; do not round-trip it.
    explicit: tuple[str, ...] = ()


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
    worker_token: str | None = field(default=None, repr=False)
    worker_timeout_s: float = 30.0
    allow_same_node_witness: bool = False
    witness_host: str | None = None
    evidence_floor: EvidenceLevel = DEFAULT_EVIDENCE_FLOOR
    journal_dir: Path | None = None
    require_worker_token: bool = True
    status_path: Path | None = None
    telemetry_db: Path | None = None
    run_id: str = "fleet"
    tool_mode: Literal["native", "json"] = "native"
    acquire_timeout_s: float = 60.0
    idle_backoff_s: float = 5.0
    max_consecutive_errors: int = 20
    # Signed board wiring (findings + coordinator FAILURE dead ends). None = no board.
    board: FleetBoardConfig | None = None
    # Signed-board sharing is independent of the relay prompt. Only the
    # code+summary arm includes the previous hypothesis and diff directly.
    share_frontier_summary: bool = True
    handoff: Literal["code", "code+notes", "code+summary", "none"] = "code+notes"
    noise_floor_ratio: float = 0.0
    min_delta: float = 0.0
    min_witness_replicates: int = 1
    enable_stretch_tiers: bool = True
    # Gateway-backed inference (audit C-04): one leased gateway slot per episode
    # plus deterministic per-turn keys. None keeps direct-endpoint behaviour.
    gateway: GatewayRoute | None = None
    launch_stagger_s: float = 0.0
    async_witness: bool = False
    witness_queue_max: int = 64
    witness_shape: VMShape | None = None
    witness_concurrency: int = 1
    witness_drain_s: float = 300.0
    witness_hosts: tuple[str, ...] = ()
    witness_screen: WitnessScreenPolicy | None = None
    referee_hook: TurnRefereeHook | None = None
    referee_hook_factory: Callable[[], TurnRefereeHook] | None = None
    niche_archive: bool = False
    niche_axis: NicheAxis = "path"
    niche_max_niches: int = 32
    niche_exploration_c: float = 1.414
    niche_archive_path: Path | None = None

    def __post_init__(self) -> None:
        if self.niche_axis not in _NICHE_AXIS_CHOICES:
            raise ValueError(
                f"niche_axis must be one of {_NICHE_AXIS_CHOICES}, got {self.niche_axis!r}"
            )
        if type(self.niche_max_niches) is not int or self.niche_max_niches < 1:
            raise ValueError("niche_max_niches must be an int >= 1")
        if (
            isinstance(self.niche_exploration_c, bool)
            or not math.isfinite(self.niche_exploration_c)
            or self.niche_exploration_c < 0
        ):
            raise ValueError("niche_exploration_c must be finite and >= 0")
        if self.niche_archive and len({task.problem.problem_id for task in self.tasks}) > 1:
            raise ValueError("niche_archive requires a single problem")
        if (
            self.handoff not in ("code", "code+notes", "code+summary", "none")
            or self.min_witness_replicates < 1
            or not all(
                math.isfinite(x) and x >= 0 for x in (self.noise_floor_ratio, self.min_delta)
            )
        ):
            raise ValueError("invalid relay policy")
        if self.board is not None:
            if self.board.board_scope == "isolated":
                object.__setattr__(self, "share_frontier_summary", False)
            elif len({task.problem.problem_id for task in self.tasks}) > 1:
                raise ValueError("shared board requires a single problem")
        explicit = self.witness_hosts
        if isinstance(explicit, _DerivedHosts):
            explicit = explicit.explicit
        hosts = _normalize_hosts(self.witness_host, explicit)
        if self.witness_host:
            hosts = _DerivedHosts(hosts)
            hosts.explicit = explicit
        object.__setattr__(self, "witness_hosts", hosts)
        if self.async_witness and self.board is not None:
            raise ValueError("async witness cannot retain a board slot across episodes")
        if self.witness_concurrency < 1 or not 0 < self.witness_drain_s <= 86400:
            raise ValueError("invalid witness concurrency or drain timeout")
        if self.async_witness and (self.witness_queue_max < 1 or not self.witness_hosts):
            raise ValueError(
                "async witness requires a dedicated witness_host and positive queue size"
            )
        if self.witness_hosts and self.allow_same_node_witness:
            raise ValueError("witness_host conflicts with allow_same_node_witness")
        if self.witness_screen is not None and self.allow_same_node_witness:
            raise ValueError("witness_screen conflicts with allow_same_node_witness")
        if self.referee_hook is not None and self.referee_hook_factory is not None:
            raise ValueError("referee_hook and referee_hook_factory are mutually exclusive")
        if self.witness_screen is not None:
            for task in self.tasks:
                if task.problem.problem_id in FP2_IDS and not fp2_screen_command_allowed(
                    task.problem.problem_id, self.witness_screen.command
                ):
                    raise ValueError(
                        "witness_screen command is not an allowlisted FP2 screen command for "
                        f"{task.problem.problem_id}"
                    )
        if not self.tasks:
            raise ValueError("at least one task is required")
        if (
            not 0 <= self.launch_stagger_s <= 3600
            or self.launch_stagger_s * max(0, self.concurrency - 1) > 3600
        ):
            raise ValueError(
                "launch_stagger_s must be finite and in [0, 3600]; total launch delay must not exceed 3600 seconds"
            )
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if not self.daemon and (self.episodes is None or self.episodes < 1):
            raise ValueError("bounded mode requires episodes >= 1")
        if not math.isfinite(self.max_budget_usd) or self.max_budget_usd < 0:
            raise ValueError("max_budget_usd must be finite and non-negative")
        if not re.fullmatch(RUN_ID_PATTERN, self.run_id):
            raise ValueError("run_id must match the SwarmEvent run id pattern")
        if self.require_worker_token:
            validate_worker_token(self.worker_token)
        if self.board is not None and self.concurrency > self.board.max_slots_per_node:
            raise ValueError("concurrency exceeds board max_slots_per_node")
        if self.board is not None and (
            len(self.run_id) > 64 or board_slug(self.run_id) != self.run_id
        ):
            # Validate, never normalize: "Fleet.A" and "fleet-a" must not share a board.
            raise ValueError("with a board, run_id must match ^[a-z0-9][a-z0-9_-]*$ (max 64)")


@dataclass
class FleetSummary:
    episodes_started: int = 0
    episodes_finished: int = 0
    submitted: int = 0
    passed: int = 0
    rejected: int = 0
    errors: int = 0
    promoted: int = 0
    deferred: int = 0
    cost_usd: float = 0.0
    stop_reason: str = ""
    verdicts: dict[str, int] = field(default_factory=dict[str, int])
    legs: list[LegRecord] = field(default_factory=list[LegRecord])
    leg_niches: list[dict[str, object] | None] = field(
        default_factory=list[dict[str, object] | None]
    )
    best: dict[str, float | None] = field(default_factory=dict[str, float | None])
    infrastructure_error: str | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "episodes_started": self.episodes_started,
            "episodes_finished": self.episodes_finished,
            "submitted": self.submitted,
            "passed": self.passed,
            "rejected": self.rejected,
            "errors": self.errors,
            "promoted": self.promoted,
            "deferred": self.deferred,
            "cost_usd": round(self.cost_usd, 8),
            "stop_reason": self.stop_reason,
            "verdicts": dict(sorted(self.verdicts.items())),
            "best": dict(sorted(self.best.items())),
            **leg_table(self.legs, niche_meta=self.leg_niches or None),
        }
        if self.infrastructure_error and not self.promoted and not self.submitted:
            out["infra_error"] = True
            out["infra_error_reason"] = self.infrastructure_error
        return out


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


# Typed fleet -> SwarmEvent v1 mapping lives in fleet_dvr (DVR projection contract).
_EVENT_KINDS: dict[str, EventKind] = FLEET_EVENT_KINDS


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
                        payload={"event": kind, **project_fleet_payload(kind, payload)},
                        node_id=identity.get("node_id"),
                        vm_id=identity.get("vm_id"),
                        agent_id=identity.get("agent_id"),
                        cohort=identity.get("cohort"),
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
    seed: relay.SeedCandidate | None = None


class FleetRunner:
    """Concurrent live-agent dispatcher with budget, frontier sharing, and telemetry."""

    def __init__(
        self,
        config: FleetConfig,
        *,
        pool: NodePool | None = None,
    ) -> None:
        for task in config.tasks:
            task.preflight()
        self._config = config
        self._pool = pool or NodePool(
            config.worker_urls,
            token=config.worker_token,
            timeout_s=config.worker_timeout_s,
            witness_hosts=config.witness_hosts,
        )
        if self._pool.witness_host is not None and config.allow_same_node_witness:
            raise ValueError("witness_host conflicts with allow_same_node_witness")
        if config.witness_hosts and set(self._pool.witness_hosts) != set(config.witness_hosts):
            raise ValueError("pool does not enforce configured witness host")
        self._budget = BudgetMeter(config.max_budget_usd)
        self._stop = threading.Event()
        self._launch_done = threading.Event()
        self._lock = threading.RLock()
        self._ledger_lock = threading.Lock()
        # Serializes ledger read, frontier snapshot, in-memory write, change check,
        # step allocation and emission so a stale snapshot can never be published
        # after (or overwrite) a newer one. Reentrant: _account holds it across
        # _refresh_frontier and _emit_frontier.
        self._frontier_lock = threading.RLock()
        # Per-process generation: episode identity (rollout, agent, vm, lease) is
        # unique across restarts of the same run_id, with or without a board.
        self.generation = secrets.token_hex(4)
        self._status_lease: BinaryIO | None = None
        self._phase = "running"
        self._summary = FleetSummary()
        self._replays: ThreadPoolExecutor | None = None
        self._pool.witness_concurrency = config.witness_concurrency
        self._pending = 0
        self._waiting = 0
        self._cancel_replay = threading.Event()
        self._drain_timer: threading.Timer | None = None
        self._replay_error: BaseException | None = None
        self._active_replays: set[threading.Event] = set()
        self._capacity = threading.BoundedSemaphore(
            config.witness_queue_max if config.async_witness else 1
        )
        self._active: dict[str, _ActiveRollout] = {}
        self._quarantined: set[str] = set()
        self._policy = relay.Policy(
            config.min_delta, config.noise_floor_ratio, config.min_witness_replicates
        )
        self._relay: dict[str, relay.RelayState] = {}
        self._frontiers: dict[str, _Frontier] = {}
        self._task_cycle = itertools.cycle(
            [t for t in config.tasks for _ in range(max(1, t.weight))]
        )
        self._episode_counter = itertools.count()
        self._consecutive_errors = 0
        self._telemetry: _TelemetryWriter | None = None
        self._started_at = _now_iso()
        self._status_server: _StatusServer | None = None
        self._frontier_step = 0
        self._board: FleetBoard | None = None
        self._board_stats: dict[str, int] = {
            "findings": 0,
            "failures": 0,
            "milestones": 0,
            "reads": 0,
        }
        self._gateway_slots: GatewaySlotPool | None = (
            GatewaySlotPool.for_route(config.gateway, run_id=config.run_id)
            if config.gateway is not None
            else None
        )
        self._archive_lock = threading.Lock()
        self._archive: NicheArchive | None = None
        self._archive_path: Path | None = None
        self._archive_envelope: _FleetArchiveEnvelope | None = None
        self._niche_inflight: dict[str, int] = {}
        self._niche_wave_selected: set[str] = set()
        preloads: dict[str, LedgerPreload] = {}
        if config.niche_archive:
            problem0 = config.tasks[0].problem
            preloads[problem0.problem_id] = preload_ledger_snapshot(
                config.ledger_root, problem0.problem_id, include_attempts=True
            )
            self._init_niche_archive(preloaded=preloads[problem0.problem_id])
        for task in config.tasks:
            self._refresh_frontier(
                task.problem,
                timeout=STARTUP_LOCK_TIMEOUT_S,
                preloaded=preloads.get(task.problem.problem_id),
            )

    def _init_niche_archive(self, *, preloaded: LedgerPreload | None = None) -> None:
        config = self._config
        problem = config.tasks[0].problem
        archive_path = (
            config.niche_archive_path
            if config.niche_archive_path is not None
            else _default_archive_path(config.ledger_root, problem)
        )
        _reject_symlink_path(archive_path, trusted_root=config.ledger_root)
        snapshot = (
            preloaded
            if preloaded is not None
            else preload_ledger_snapshot(
                config.ledger_root, problem.problem_id, include_attempts=False
            )
        )
        deadline = time.monotonic() + STARTUP_LOCK_TIMEOUT_S
        delay = 0.02
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SnapshotLockTimeoutError(
                    f"Timed out after {STARTUP_LOCK_TIMEOUT_S}s initializing niche archive {archive_path}"
                )
            with snapshot_lock(archive_path, timeout=remaining):
                _clean_archive_temps(archive_path)
                relay_budget = min(remaining, 2.0) if remaining > 2.5 else remaining
                try:
                    self._initialize_locked(
                        archive_path,
                        preloaded=snapshot,
                        relay_timeout=relay_budget,
                    )
                    return
                except TimeoutError:
                    if relay_budget >= remaining:
                        raise
            left = deadline - time.monotonic()
            if left <= 0:
                raise SnapshotLockTimeoutError(
                    f"Timed out after {STARTUP_LOCK_TIMEOUT_S}s initializing niche archive {archive_path}"
                )
            time.sleep(min(left, delay * random.uniform(0.5, 1.5)))
            delay = min(0.25, delay * 1.5)

    def _apply_pending_niche_inserts_locked(
        self,
        archive_path: Path,
        problem: ProblemSpec,
        archive: NicheArchive,
        envelope: _FleetArchiveEnvelope,
        *,
        preloaded: LedgerPreload | None = None,
        relay_timeout: float = DEFAULT_LOCK_TIMEOUT_S,
        persist: bool = True,
    ) -> tuple[NicheArchive, bool, list[Path]]:
        """Recover niche inserts skipped by earlier archive timeouts from verified ledger batches."""
        pending_dir = _pending_niche_dir(archive_path)
        if not pending_dir.is_dir():
            return archive, False, []
        markers: list[tuple[str, Path]] = []
        stale_paths: list[Path] = []
        for path in sorted(pending_dir.glob("*.json"), key=lambda p: p.name):
            if path.name.startswith("."):
                continue
            try:
                raw = json.loads(path.read_text("utf-8"))
            except (OSError, ValueError):
                stale_paths.append(path)
                continue
            if not isinstance(raw, dict):
                stale_paths.append(path)
                continue
            marker_obj = cast(dict[str, object], raw)
            aid = marker_obj.get("attempt_id")
            pid = marker_obj.get("problem_id")
            if not isinstance(aid, str) or not aid or pid != problem.problem_id:
                stale_paths.append(path)
                continue
            if aid in archive.seen_attempt_ids:
                stale_paths.append(path)
                continue
            markers.append((aid, path))
        for stale in stale_paths:
            with contextlib.suppress(OSError):
                stale.unlink(missing_ok=True)
        if not markers:
            return archive, False, []
        config = self._config
        direction = problem.verifier.direction.value
        effective_baseline = resolve_effective_baseline(problem, config.limits.baseline_metric)
        with self._ledger_lock:
            verified_map = verify_ledger_attempts(
                config.ledger_root,
                problem,
                [aid for aid, _ in markers],
                config.evidence_floor,
                config.min_witness_replicates,
                timeout=relay_timeout,
                preloaded=preloaded,
            )
        updated = archive
        changed = False
        resolved_paths: list[Path] = []
        for aid, path in markers:
            verified = verified_map.get(aid)
            if verified is None:
                continue
            attempt, candidate = verified
            descriptor = describe_unified_diff(attempt.patch_diff, axis=updated.config.axis)
            if not descriptor.touched_paths:
                resolved_paths.append(path)
                continue
            baseline_ok = effective_baseline is None or (
                candidate.metric <= effective_baseline
                if direction == "minimize"
                else candidate.metric >= effective_baseline
            )
            if not baseline_ok:
                resolved_paths.append(path)
                continue
            entry = NicheEntry(
                attempt_id=attempt.attempt_id,
                niche_key=descriptor.niche_key,
                metric=candidate.metric,
                parent_attempt_id=attempt.parent_attempt_id,
                descriptor=descriptor,
                step_added=len(updated.seen_attempt_ids) + 1,
            )
            parent_entry = (
                updated.get_by_attempt_id(attempt.parent_attempt_id)
                if attempt.parent_attempt_id
                else None
            )
            next_archive, insert_result = updated.insert(entry)
            if insert_result.accepted:
                if (
                    attempt.parent_attempt_id is not None
                    and parent_entry is not None
                    and _improves_over(
                        entry.metric,
                        parent_entry.metric,
                        direction=next_archive.direction,
                        min_delta=next_archive.config.min_delta,
                        noise_floor_ratio=next_archive.config.noise_floor_ratio,
                    )
                ):
                    next_archive = next_archive.record_offspring_outcome(
                        attempt.parent_attempt_id, improved=True
                    )
                updated = next_archive
                changed = True
            resolved_paths.append(path)
        if persist:
            if changed:
                _save_archive(
                    archive_path,
                    updated,
                    envelope=envelope,
                    trusted_root=config.ledger_root,
                )
            for path in resolved_paths:
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)
            resolved_paths = []
        return updated, changed, resolved_paths

    def _initialize_locked(
        self,
        archive_path: Path,
        *,
        preloaded: LedgerPreload | None = None,
        relay_timeout: float = DEFAULT_LOCK_TIMEOUT_S,
    ) -> None:
        config = self._config
        problem = config.tasks[0].problem
        direction = problem.verifier.direction.value
        effective_baseline = resolve_effective_baseline(problem, config.limits.baseline_metric)
        expected_envelope = _FleetArchiveEnvelope(
            problem_id=problem.problem_id,
            base_sha=problem.base_sha,
            evidence_floor=config.evidence_floor.name.lower(),
            min_replicates=config.min_witness_replicates,
        )
        expected_cfg = NicheConfig(
            axis=config.niche_axis,
            max_niches=config.niche_max_niches,
            noise_floor_ratio=config.noise_floor_ratio,
            min_delta=config.min_delta,
            exploration_c=config.niche_exploration_c,
        )
        loaded = _load_archive(archive_path, trusted_root=config.ledger_root)
        if loaded is not None:
            loaded_env, loaded_archive = loaded
            if loaded_env.problem_id != expected_envelope.problem_id:
                raise ValueError(
                    f"niche archive problem_id {loaded_env.problem_id!r} does not match "
                    f"problem {expected_envelope.problem_id!r}"
                )
            if loaded_env.base_sha != expected_envelope.base_sha:
                raise ValueError(
                    f"niche archive base_sha {loaded_env.base_sha!r} does not match "
                    f"problem base_sha {expected_envelope.base_sha!r}"
                )
            if loaded_env.evidence_floor != expected_envelope.evidence_floor:
                raise ValueError(
                    f"niche archive evidence_floor {loaded_env.evidence_floor!r} does not match "
                    f"configured evidence_floor {expected_envelope.evidence_floor!r}"
                )
            if loaded_env.min_replicates != expected_envelope.min_replicates:
                raise ValueError(
                    f"niche archive min_replicates {loaded_env.min_replicates!r} does not match "
                    f"configured min_witness_replicates {expected_envelope.min_replicates!r}"
                )
            if loaded_archive.direction != direction:
                raise ValueError(
                    f"niche archive direction {loaded_archive.direction!r} does not match "
                    f"problem direction {direction!r}"
                )
            if loaded_archive.baseline_metric != effective_baseline:
                raise ValueError(
                    f"niche archive baseline_metric {loaded_archive.baseline_metric!r} does not "
                    f"match problem baseline {effective_baseline!r}"
                )
            for cfg_field in (
                "axis",
                "max_niches",
                "noise_floor_ratio",
                "min_delta",
                "exploration_c",
            ):
                loaded_val = getattr(loaded_archive.config, cfg_field)
                expected_val = getattr(expected_cfg, cfg_field)
                if loaded_val != expected_val:
                    raise ValueError(
                        f"niche archive config.{cfg_field} {loaded_val!r} does not match "
                        f"configured {cfg_field} {expected_val!r}"
                    )

            valid_entries: dict[str, NicheEntry] = {}
            dropped_ids: set[str] = set()
            sorted_entries = sorted(loaded_archive.entries.items())
            with self._ledger_lock:
                verified_map = verify_ledger_attempts(
                    config.ledger_root,
                    problem,
                    [entry.attempt_id for _, entry in sorted_entries],
                    config.evidence_floor,
                    config.min_witness_replicates,
                    timeout=relay_timeout,
                    preloaded=preloaded,
                )
            for key, entry in sorted_entries:
                verified = verified_map.get(entry.attempt_id)
                if verified is None:
                    dropped_ids.add(entry.attempt_id)
                    continue
                attempt, candidate = verified
                recomputed = describe_unified_diff(attempt.patch_diff, axis=config.niche_axis)
                baseline_ok = effective_baseline is None or (
                    candidate.metric <= effective_baseline
                    if direction == "minimize"
                    else candidate.metric >= effective_baseline
                )
                if (
                    recomputed != entry.descriptor
                    or recomputed.niche_key != entry.niche_key
                    or candidate.metric != entry.metric
                    or attempt.parent_attempt_id != entry.parent_attempt_id
                    or not baseline_ok
                ):
                    dropped_ids.add(entry.attempt_id)
                    continue
                valid_entries[key] = entry
            if dropped_ids:
                logging.getLogger(__name__).warning(
                    "Dropped %d niche archive entries failing ledger reconciliation for %s",
                    len(dropped_ids),
                    problem.problem_id,
                )
                archive = NicheArchive(
                    direction=loaded_archive.direction,
                    baseline_metric=loaded_archive.baseline_metric,
                    config=loaded_archive.config,
                    entries=valid_entries,
                    seen_attempt_ids=loaded_archive.seen_attempt_ids - dropped_ids,
                )
                archive, _, resolved_markers = self._apply_pending_niche_inserts_locked(
                    archive_path,
                    problem,
                    archive,
                    expected_envelope,
                    preloaded=preloaded,
                    relay_timeout=relay_timeout,
                    persist=False,
                )
                _save_archive(
                    archive_path,
                    archive,
                    envelope=expected_envelope,
                    trusted_root=config.ledger_root,
                )
                for marker in resolved_markers:
                    with contextlib.suppress(OSError):
                        marker.unlink(missing_ok=True)
            else:
                archive, _, _ = self._apply_pending_niche_inserts_locked(
                    archive_path,
                    problem,
                    loaded_archive,
                    expected_envelope,
                    preloaded=preloaded,
                    relay_timeout=relay_timeout,
                    persist=True,
                )
        else:
            archive = NicheArchive(
                direction=direction,
                baseline_metric=effective_baseline,
                config=expected_cfg,
            )
            archive, _, resolved_markers = self._apply_pending_niche_inserts_locked(
                archive_path,
                problem,
                archive,
                expected_envelope,
                preloaded=preloaded,
                relay_timeout=relay_timeout,
                persist=False,
            )
            _save_archive(
                archive_path,
                archive,
                envelope=expected_envelope,
                trusted_root=config.ledger_root,
            )
            for marker in resolved_markers:
                with contextlib.suppress(OSError):
                    marker.unlink(missing_ok=True)
        self._archive_path = archive_path
        self._archive_envelope = expected_envelope
        self._archive = archive

    @contextlib.contextmanager
    def _archive_update(
        self,
        problem_id: str,
        operation: str,
        *,
        on_timeout: Callable[[], None] | None = None,
    ) -> Generator[bool]:
        """Serialize local reservations first, then rebase on the latest disk state."""
        with contextlib.ExitStack() as stack:
            stack.enter_context(self._archive_lock)
            path = self._archive_path
            if path is None or self._archive is None:
                yield False
                return
            try:
                stack.enter_context(snapshot_lock(path))
                loaded = _load_archive(path, trusted_root=self._config.ledger_root)
                if loaded is None:
                    raise ValueError("niche archive disappeared during run")
                envelope, current = loaded
                if (
                    envelope != self._archive_envelope
                    or current.config != self._archive.config
                    or current.direction != self._archive.direction
                    or current.baseline_metric != self._archive.baseline_metric
                ):
                    raise ValueError("niche archive configuration changed during run")
                self._archive = current
            except (OSError, ValueError) as exc:
                stack.close()
                if isinstance(exc, TimeoutError) and on_timeout is not None:
                    on_timeout()
                self._emit(
                    "niche.error",
                    {
                        "problem_id": problem_id,
                        "operation": operation,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:256],
                    },
                )
                yield False
                return
            yield True

    @property
    def budget(self) -> BudgetMeter:
        return self._budget

    @property
    def summary(self) -> FleetSummary:
        return self._summary

    @property
    def pool(self) -> NodePool:
        return self._pool

    @property
    def gateway_slots(self) -> GatewaySlotPool | None:
        return self._gateway_slots

    def _cancel_waiters(self) -> None:
        with self._lock:
            if self._phase == "stopped":
                return
            self._phase = lifecycle.drain(self._phase, stop=True, force=True)
            self._cancel_replay.set()
        self._pool.wake_waiters()
        if self._gateway_slots is not None:
            self._gateway_slots.stop()

    def _begin_drain(self) -> None:
        with self._lock:
            if (
                self._replays is not None
                and self._phase == "draining_stop"
                and self._drain_timer is None
            ):
                self._drain_timer = threading.Timer(
                    self._config.witness_drain_s, self._cancel_waiters
                )
                self._drain_timer.daemon = True
                self._drain_timer.start()

    def stop(self, reason: str = "stopped", *, cancel_replays: bool = False) -> None:
        with self._lock:
            if self._phase == "stopped":
                return
            self._summary.stop_reason = lifecycle.reason_after(
                self._summary.stop_reason, reason, _JAIL_ERROR
            )
            self._phase = lifecycle.drain(self._phase, stop=True, force=cancel_replays)
            self._stop.set()
            escalated = self._phase == "escalated"
            if escalated:
                self._cancel_replay.set()
        self._pool.wake_waiters()
        self._launch_done.set()
        self._begin_drain()
        # Signal dispatch runs on a worker, outside the runner lock.
        if self._gateway_slots is not None:
            if escalated:
                self._gateway_slots.stop()
            else:
                self._gateway_slots.close_admission()

    # -- frontier ---------------------------------------------------------

    def _refresh_frontier(
        self,
        problem: ProblemSpec,
        *,
        timeout: float = DEFAULT_LOCK_TIMEOUT_S,
        preloaded: LedgerPreload | None = None,
    ) -> _Frontier:
        with self._frontier_lock:
            return self._refresh_frontier_locked(problem, timeout=timeout, preloaded=preloaded)

    def _refresh_frontier_locked(
        self,
        problem: ProblemSpec,
        *,
        timeout: float = DEFAULT_LOCK_TIMEOUT_S,
        preloaded: LedgerPreload | None = None,
    ) -> _Frontier:
        store = LedgerStore(self._config.ledger_root)
        effective_baseline = resolve_effective_baseline(
            problem, self._config.limits.baseline_metric
        )
        with self._ledger_lock:
            seed, delta, _, _ = guarded_frontier(
                self._config.ledger_root,
                problem,
                self._config.evidence_floor,
                self._policy,
                baseline_metric=self._config.limits.baseline_metric,
                timeout=timeout,
                preloaded=preloaded,
            )
        score = seed.metric if seed else effective_baseline
        summary = ""
        contributor = None
        if seed:
            try:
                best = store.load_attempt(seed.attempt_id)
            except (RecordNotFoundError, ValueError):
                best = None
            if best is not None:
                contributor = best.contributor_id
                diff = best.patch_diff
                if len(diff) > _HINT_DIFF_CHARS:
                    diff = diff[:_HINT_DIFF_CHARS] + "\n...[diff truncated]"
                summary = sanitize_untrusted_hint(
                    f"best attempt {best.attempt_id[:16]} by {best.contributor_id} "
                    f"(metric {score}): {best.hypothesis[:600]}\n"
                    f"verified diff:\n{diff}"
                )
        frontier = _Frontier(
            seed=seed,
            best_metric=score,
            best_attempt_id=seed.attempt_id if seed else None,
            contributor_id=contributor,
            marginal_delta=delta,
            summary=summary,
            updated_at=datetime.now(UTC),
        )
        with self._lock:
            self._frontiers[problem.problem_id] = frontier
            self._summary.best[problem.problem_id] = score
        return frontier

    def frontier_hint(self, problem_id: str) -> FrontierHint | None:
        with self._lock:
            frontier = self._frontiers.get(problem_id)
        if frontier is None:
            return None
        return FrontierHint(
            frontier.best_metric,
            frontier.best_attempt_id,
            frontier.summary
            if self._config.share_frontier_summary and self._config.handoff == "code+summary"
            else "",
            handoff=self._config.handoff,
            seed_patch=frontier.seed.patch_diff
            if frontier.seed and self._config.handoff != "none"
            else None,
            seed_attempt_id=frontier.best_attempt_id if self._config.handoff != "none" else None,
        )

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
            pending = self._pending
            waiting = self._waiting
        status: dict[str, object] = {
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
                    "build_sha": n.build_sha,
                    "last_error": n.last_error,
                }
                for n in self._pool.nodes
            ],
            "cluster_state": self.cluster_state().model_dump(mode="json"),
        }
        if self._config.async_witness or self._config.witness_hosts:
            status["witness_shape"] = asdict(self._config.witness_shape or self._config.shape)
            status["witness_concurrency"] = self._config.witness_concurrency
            status["witness_hosts"] = list(self._config.witness_hosts)
            status["witness_by_host"] = self._pool.witness_status()
        if self._config.async_witness:
            status["waiting_producers"] = waiting
            status["pending_verifies"] = pending
            status["episodes_completed"] = summary["episodes_finished"]
        # Gateway runs only, so direct-mode v1 status keys stay unchanged.
        if self._gateway_slots is not None:
            status["gateway_nonce"] = self._gateway_slots.nonce
        # Like gateway_nonce: board status appears only when a board is configured,
        # so direct no-board status keys stay exactly the v1 set.
        board_status = self._board_status()
        if board_status is not None:
            status["board"] = board_status
        # Effective frontier evidence floor: always present with a board (experiment
        # runs), and whenever it differs from the default, so the v1 key set holds for
        # plain direct runs.
        if board_status is not None or self._config.evidence_floor != DEFAULT_EVIDENCE_FLOOR:
            status["evidence_floor"] = self._config.evidence_floor.name.lower()
        niche_status = self._niche_archive_status()
        if niche_status is not None:
            status["niche_archive"] = niche_status
        return status

    def _niche_archive_status(self) -> dict[str, object] | None:
        if not self._config.niche_archive:
            return None
        with self._archive_lock:
            archive = self._archive
            path = self._archive_path
        if archive is None:
            return None
        return {
            "enabled": True,
            "axis": archive.config.axis,
            "max_niches": archive.config.max_niches,
            "exploration_c": archive.config.exploration_c,
            "archive_path": str(path) if path is not None else None,
            **archive.lineage_summary(),
        }

    def write_status(self) -> None:
        path = self._config.status_path
        if path is None:
            return
        data = (json.dumps(self.status(), indent=1, sort_keys=True) + "\n").encode("utf-8")
        # Keep the v1 latest snapshot for existing consumers. A generation is
        # unique even when siblings reuse the same run_id.
        sibling = path.parent / f"{path.name}.runs" / f"{self.generation}.json"
        with snapshot_lock(path):
            self._publish_status(sibling, data)
            if self._status_lease is not None:
                self._status_lease.close()
                self._status_lease = None
            if self._phase != "stopped":
                self._status_lease = sibling.open("rb")
                fcntl.flock(self._status_lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
            self._publish_status(path, data)
            # Active generations hold their current inode until replacement or exit.
            files = sorted(sibling.parent.glob("*.json"), key=lambda p: p.lstat().st_mtime_ns)
            for old in files[:-32]:
                if not stat.S_ISREG(old.lstat().st_mode):
                    continue
                with contextlib.suppress(OSError), old.open("rb") as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    old.unlink()

    @staticmethod
    def _publish_status(path: Path, data: bytes) -> None:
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
                if self._summary.episodes_started + 1 >= target:
                    self._launch_done.set()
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

    def _defer(self, reason: str, *, backpressure: bool = False) -> None:
        with self._lock:
            self._summary.episodes_started -= 1
            self._summary.deferred += 1
            if not backpressure:
                self._consecutive_errors += 1
            too_many = (
                not backpressure and self._consecutive_errors >= self._config.max_consecutive_errors
            )
        if too_many:
            self.stop(reason)
        else:
            self._stop.wait(self._config.idle_backoff_s)

    def run_episode(self, index: int, slot: str) -> LiveRunOutcome | None:
        with self._lock:
            task = next(self._task_cycle)
        problem = task.problem
        rollout_id = f"{self._config.run_id}-{self.generation}-{index:06d}"
        hint: FrontierHint | None = None
        agent_id = f"{slot}-{self.generation}-{index:06d}"
        vm_id = episode_vm_id(rollout_id)
        cohort = self._cohort_id()
        strict = self._config.evidence_floor == EvidenceLevel.VERIFIED_ORACLE
        if strict and not self._pool.has_jailed_witness(self._config.acquire_timeout_s):
            self.stop(_JAIL_ERROR)
            with self._lock:
                self._summary.episodes_started = max(0, self._summary.episodes_started - 1)
            return None
        lease: GatewaySlotLease | None = None
        if self._gateway_slots is not None:
            try:
                lease = self._gateway_slots.acquire(slot, rollout_id)
            except GatewaySlotBusyError:
                # Ordinary contention, like a busy witness lane: wait, do not count it.
                self._defer("gateway slot busy", backpressure=True)
                return None
            except GatewayLeaseError:
                self._defer("gateway slot unavailable")
                return None
        try:
            pair = self._pool.acquire_research(
                timeout_s=self._config.acquire_timeout_s,
                allow_same_node_witness=self._config.allow_same_node_witness,
                require_jailed=strict,
            )
        except BaseException:
            self._release_gateway_lease(lease)
            raise
        if pair is None:
            self._release_gateway_lease(lease)
            healthy_work = self._pool.has_healthy_work()
            self._defer(
                "no independent witness daemon" if healthy_work else "no healthy worker capacity",
                backpressure=healthy_work and self._pool.lane_busy(require_jailed=strict),
            )
            return None
        node, witness = pair
        reservation = WitnessReservation(require_jailed=strict)
        failed = False
        submission: Callable[[], None] | None = None
        board_episode: BoardEpisode | None = None
        board_notes = ""
        board_post_seqs: tuple[int, ...] = ()
        board_post_hashes: tuple[str, ...] = ()
        try:
            board_episode, board_notes, board_post_seqs, board_post_hashes = self._board_open(
                rollout_id, agent_id, vm_id, node.node_id, slot
            )
        except Exception as exc:
            # Fail closed: never run an agent on unverified or unauthorized board state.
            self._release_gateway_lease(lease)
            if witness is not None:
                self._pool.release(witness, witness=True)
            self._pool.release(node)
            with self._lock:
                self._summary.episodes_started -= 1
            reason = (
                "board integrity failure"
                if isinstance(exc, BoardIntegrityError)
                else f"board unavailable: {type(exc).__name__}"
            )
            self.stop(reason)
            return None
        try:
            # A stop prevents new episodes, not already accepted replays.
            replay_stop = self._cancel_replay if self._replays else self._stop

            cancelled = replay_stop.is_set

            rejected: set[str] = set()

            def exhausted(end: float) -> Never:
                if cancelled():
                    raise ReplayDeferred
                if not strict or time.monotonic() >= end:
                    raise WorkerError("no alternate witness available")
                if self._pool.has_eligible_jailed_witness(node, frozenset(rejected)):
                    raise WorkerError("independent jailed witness acquisition timed out")
                self.stop(_JAIL_ERROR)
                raise WorkerError(_JAIL_ERROR)

            def retry_witness(end: float) -> RemoteWorkerClient:
                nonlocal witness
                assert witness is not None
                rejected.add(witness.url)
                self._pool.release(witness, failed=True, witness=True)
                witness = None
                remaining = min(self._config.acquire_timeout_s, end - time.monotonic())
                if remaining > 0:
                    witness = self._pool.acquire_witness(
                        node,
                        timeout_s=remaining,
                        require_jailed=strict,
                        stopped=cancelled,
                        excluded=frozenset(rejected),
                    )
                if cancelled():
                    raise ReplayDeferred
                if witness is None:
                    exhausted(end)
                return witness_client(end)

            if len(self._pool.witness_hosts) > 1:
                reservation.retry = retry_witness

            def witness_client(end: float = float("inf")) -> RemoteWorkerClient:
                nonlocal witness
                if witness is None and self._pool.witness_host is not None:
                    try:
                        witness = self._pool.wait_for_lane(
                            node,
                            self._config.acquire_timeout_s,
                            replay_stop.is_set,
                            deadline_s=self._config.witness_drain_s if self._replays else None,
                            require_jailed=strict,
                        )
                    except WorkerError as exc:
                        if cancelled() or (
                            self._replays is not None and isinstance(exc, _LaneDeadline)
                        ):
                            raise ReplayDeferred from exc
                        if not strict or self._pool.has_eligible_jailed_witness(node):
                            raise
                        self.stop(_JAIL_ERROR)
                        raise WorkerError(_JAIL_ERROR) from exc
                if strict:
                    # A daemon may have restarted since the research reservation.
                    deadline = min(end, time.monotonic() + self._config.acquire_timeout_s)

                    def interrupted() -> bool:
                        return cancelled() or (bool(rejected) and time.monotonic() >= deadline)

                    while witness is not None and not cancelled():
                        try:
                            health = witness_rpc(interrupted, witness.client.health)
                        except WorkerProtocolError:
                            raise
                        except (ReplayDeferred, WorkerError):
                            health = None
                        if interrupted():
                            self._pool.release(witness, witness=True)
                            witness = None
                            if cancelled():
                                raise ReplayDeferred
                            raise WorkerError("alternate witness health deadline exceeded")
                        hosts = self._pool.witness_hosts
                        if (
                            health
                            and health.ok
                            and health.jailed_verify is True
                            and health.daemon_id == witness.reserved_daemon
                            and health.daemon_id != node.daemon_id
                            and health.node.strip().lower() == witness.reserved_host
                            and (not hosts or witness.reserved_host in hosts)
                        ):
                            break
                        remaining = deadline - time.monotonic()
                        if len(hosts) < 2 and (not health or not health.ok) and remaining > 0:
                            if replay_stop.wait(min(0.5, remaining)):
                                raise ReplayDeferred
                            continue
                        rejected.add(witness.url)
                        self._pool.release(witness, failed=True, witness=True)
                        witness = None
                        remaining = deadline - time.monotonic()
                        if (
                            len(hosts) < 2
                            or remaining <= 0
                            or not any(
                                n.url not in rejected
                                and (n.node_name or "").strip().lower() in hosts
                                for n in self._pool.nodes
                            )
                        ):
                            break
                        witness = self._pool.acquire_witness(
                            node,
                            timeout_s=remaining,
                            require_jailed=True,
                            stopped=cancelled,
                            excluded=frozenset(rejected),
                        )
                    if cancelled():
                        raise ReplayDeferred
                    if witness is None:
                        exhausted(end)
                if witness is not None:
                    reservation.host = witness.reserved_host
                    reservation.daemon_id = witness.reserved_daemon
                return witness.client if witness is not None else node.client

            llm = self._episode_llm(index, lease)
            model_name = llm.model_info.model_name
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
                        tokens = (
                            payload.get("prompt_tokens", 0),
                            payload.get("completion_tokens", 0),
                        )
                        active.tokens += sum(t for t in tokens if isinstance(t, int))
                    elif kind == "tool.exec":
                        active.phase = RolloutPhase.COMPILING
                        active.last_line = f"{payload.get('tool')} exit={payload.get('exit_code')}"
                    elif kind == "oracle.started":
                        active.phase = RolloutPhase.WITNESS_VM
                        attempt_id = payload.get("attempt_id")
                        active.attempt_id = attempt_id if isinstance(attempt_id, str) else None
                    elif kind == "witness.screen":
                        active.phase = RolloutPhase.WITNESS_VM
                        active.last_line = (
                            f"screen passed={payload.get('passed')} "
                            f"escalated={payload.get('escalated')}"
                        )
                    elif kind == "referee.verdict" and payload.get("stop"):
                        active.last_line = f"referee stop={payload.get('action')}"
                    elif kind == "oracle.verdict":
                        active.phase = RolloutPhase.RECORDED
                        active.last_line = f"verdict={payload.get('verdict')}"
                extra: dict[str, object] = {}
                if kind in ("oracle.started", "oracle.verdict", "witness.screen"):
                    # Witness placement is recorded separately from research placement.
                    extra["witness_node_id"] = (
                        witness.node_id if witness is not None else node.node_id
                    )
                self._emit(
                    kind,
                    {
                        "rollout_id": rollout_id,
                        "problem_id": problem.problem_id,
                        **payload,
                        **extra,
                    },
                    node_id=node.node_id,
                    vm_id=vm_id,
                    agent_id=agent_id,
                    cohort=cohort,
                    model_id=model_name,
                )

            slot_number = int(slot.split("-")[-1]) if slot.split("-")[-1].isdigit() else index
            niche_reservation: _NicheReservation | None = None
            excluded_seeds: set[str] = set()
            try:
                base_episode_hint, niche_reservation = self._prepare_episode_frontier_hint(
                    problem, slot_number
                )
                hint = self._with_board_notes(
                    base_episode_hint,
                    board_notes,
                    board_post_seqs=board_post_seqs,
                    board_post_hashes=board_post_hashes,
                )
                if self._config.handoff in ("code", "none") and hint:
                    hint = replace(
                        hint,
                        handoff=self._config.handoff,
                        board_notes="",
                        board_post_seqs=(),
                        board_post_hashes=(),
                        frontier_niches_summary="",
                    )
                board_reader = (
                    self._make_board_reader(board_episode)
                    if board_episode is not None
                    and self._config.handoff in ("code+notes", "code+summary")
                    else None
                )

                def on_seed_committed(attempt_id: str) -> None:
                    if niche_reservation is not None and niche_reservation.attempt_id == attempt_id:
                        self._commit_niche_reservation(niche_reservation)

                journal_dir = self._config.journal_dir
                agent = LiveMicroVMAgent(
                    problem=problem,
                    llm=llm,
                    worker=node.client,
                    witness=witness_client,
                    gate=task.gate,
                    ledger_root=self._config.ledger_root,
                    contributor_id=f"fleet-{_node_slug(model_name)}",
                    limits=self._config.limits,
                    shape=self._config.shape,
                    witness_shape=self._config.witness_shape,
                    replay_cancelled=lambda: (
                        not lifecycle.may_publish(cancelled=self._cancel_replay.is_set())
                    ),
                    source=task.source,
                    budget=self._budget,
                    tool_mode=self._config.tool_mode,
                    on_event=on_event,
                    ledger_lock=self._ledger_lock,
                    allow_same_node_witness=self._config.allow_same_node_witness,
                    journal_path=(
                        journal_dir / f"{rollout_id}.jsonl" if journal_dir is not None else None
                    ),
                    evidence_floor=self._config.evidence_floor,
                    sensitive_values=tuple(v for v in (self._config.worker_token,) if v),
                    board_reader=board_reader,
                    policy=self._policy,
                    witness_screen=self._config.witness_screen,
                    referee_hook=(
                        self._config.referee_hook_factory()
                        if self._config.referee_hook_factory is not None
                        else self._config.referee_hook
                    ),
                    niche_reference=(
                        self._niche_reference_for_patch if self._config.niche_archive else None
                    ),
                    on_seed_committed=(on_seed_committed if self._config.niche_archive else None),
                )
                try:
                    agent.witness_reservation = reservation
                    if self._replays is not None:
                        agent.defer_submission = True
                    outcome = agent.run(hint)
                    if hint and outcome.seed_stale:
                        if self._config.niche_archive and hint.seed_attempt_id:
                            excluded_seeds.add(hint.seed_attempt_id)
                        self._release_niche_reservation(niche_reservation, remove_from_wave=True)
                        niche_reservation = None
                        self._refresh_frontier(problem)
                        retry_hint, niche_reservation = self._prepare_episode_frontier_hint(
                            problem,
                            slot_number,
                            exclude_attempt_ids=frozenset(excluded_seeds),
                        )
                        hint = self._with_board_notes(
                            retry_hint,
                            hint.board_notes,
                            board_post_seqs=hint.board_post_seqs,
                            board_post_hashes=hint.board_post_hashes,
                        )
                        if self._config.handoff in ("code", "none") and hint:
                            hint = replace(
                                hint,
                                handoff=self._config.handoff,
                                board_notes="",
                                board_post_seqs=(),
                                board_post_hashes=(),
                                frontier_niches_summary="",
                            )
                        outcome = agent.run(hint)
                    if hint and hint.seed_attempt_id and outcome.seed_rejected:
                        self._release_niche_reservation(niche_reservation, remove_from_wave=True)
                        niche_reservation = None
                        with self._lock:
                            self._quarantined.add(hint.seed_attempt_id)
                        hint = replace(
                            hint,
                            seed_attempt_id=None,
                            seed_patch=None,
                            seed_niche_key=None,
                            seed_primary_path=None,
                            seed_parent_metric=None,
                            frontier_niches_summary="",
                            summary="",
                            hint_tier=None,
                            stretch_target=None,
                        )
                        outcome = agent.run(hint)
                    if self._replays is not None:
                        submission = agent.pending_submission
                        agent.pending_submission = None
                    failed = (
                        outcome.status == "worker_error" and outcome.infrastructure_error is None
                    )
                except Exception as exc:
                    failed = True
                    outcome = agent.partial_outcome or LiveRunOutcome(
                        status="worker_error",
                        turns=0,
                        cost_usd=0.0,
                        prompt_tokens=0,
                        completion_tokens=0,
                    )
                    outcome.status = "worker_error"
                    if isinstance(exc, BoardIntegrityError):
                        outcome.error = "board integrity failure"
                        self.stop("board integrity failure")
                    else:
                        outcome.error = f"agent crashed: {type(exc).__name__}"
            finally:
                self._release_niche_reservation(
                    niche_reservation,
                    remove_from_wave=not (
                        niche_reservation.committed if niche_reservation is not None else False
                    ),
                )
                niche_reservation = None
        except Exception as exc:
            failed = True
            outcome = LiveRunOutcome(
                status="worker_error",
                turns=0,
                cost_usd=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                error=f"episode setup failed: {type(exc).__name__}",
            )
        finally:
            self._release_gateway_lease(lease)
            with self._lock:
                self._active.pop(rollout_id, None)
            if witness is not None:
                self._pool.release(witness, failed=reservation.failed, witness=True)
            self._pool.release(node, failed=failed)
        outcome.leg_id = rollout_id
        outcome.leg_hint = (
            replace(
                hint,
                seed_patch=None,
                summary="",
                board_notes="",
                frontier_niches_summary="",
            )
            if hint
            else None
        )
        if submission is not None and self._replays is not None:
            self._budget_stop_check(outcome)
            # submit may enqueue before a worker start fails. The inline fallback
            # and the queued callback must not both finalize or release capacity.
            claimed = False

            def replay(job: Callable[[], None]) -> None:
                nonlocal claimed
                assert done is not None
                with self._lock:
                    if claimed:
                        return
                    claimed = True
                try:
                    try:
                        if self._cancel_replay.is_set():
                            raise ReplayDeferred
                        job()
                    except ReplayDeferred:
                        outcome.status = "worker_error"
                        outcome.error = "witness replay deferred: deadline expired"
                    except Exception as exc:
                        outcome.status = "worker_error"
                        outcome.error = f"submission failed: {type(exc).__name__}"
                    finally:
                        if witness is not None:
                            self._pool.release(witness, failed=reservation.failed, witness=True)
                        self._finish(
                            problem,
                            board_episode,
                            outcome,
                            outcome.status == "worker_error"
                            and outcome.infrastructure_error is None,
                            queued=True,
                        )
                except BaseException as exc:
                    with self._lock:
                        self._replay_error = self._replay_error or exc
                    self.stop("witness finalization failed")
                finally:
                    try:
                        self._capacity.release()
                    finally:
                        with self._lock:
                            done.set()
                            self._active_replays.remove(done)

            acquired = queued = False
            done: threading.Event | None = None
            try:
                with self._lock:
                    self._waiting += 1
                try:
                    while not self._cancel_replay.is_set():
                        if self._capacity.acquire(timeout=0.05):
                            acquired = True
                            break
                finally:
                    with self._lock:
                        self._waiting -= 1
                        if acquired:
                            self._pending += 1
                            queued = True
                if acquired:
                    done = threading.Event()
                    with self._lock:
                        self._active_replays.add(done)
            except BaseException as exc:
                # No callback owns the episode until barrier setup succeeds.
                try:
                    if done is not None:
                        with self._lock:
                            self._active_replays.discard(done)
                    outcome.status = "worker_error"
                    outcome.error = f"replay setup failed: {type(exc).__name__}"
                    self._finish(problem, board_episode, outcome, True, queued=queued)
                except BaseException as cleanup:
                    raise exc from cleanup
                finally:
                    if acquired:
                        self._capacity.release()
                raise
            if done is None:
                outcome.status = "worker_error"
                outcome.error = "witness replay deferred: drain expired"
                return self._finish(problem, board_episode, outcome, True)

            try:
                self._replays.submit(replay, submission)
            except BaseException as exc:
                # Thread.start can succeed before executor registration fails.
                try:
                    replay(submission)
                    done.wait()
                except BaseException as cleanup:
                    if not isinstance(exc, Exception):
                        raise exc from cleanup
                    raise
                if not isinstance(exc, Exception):
                    raise
            return None
        return self._finish(problem, board_episode, outcome, failed)

    def _finish(
        self,
        problem: ProblemSpec,
        board_episode: BoardEpisode | None,
        outcome: LiveRunOutcome,
        failed: bool,
        *,
        queued: bool = False,
    ) -> LiveRunOutcome:
        board_failed = False
        try:
            if board_episode is not None:
                self._board_after(board_episode, problem.problem_id, outcome, failed=failed)
        except Exception:
            board_failed = True
            raise
        finally:
            # Preserve the outcome and budget stop reason before the board
            # exception reaches future.result(). Stop sibling workers too.
            self._account(problem, outcome, queued=queued)
            self._budget_stop_check(outcome)
            if board_failed:
                self.stop("board finalization failed")
        try:
            self.write_status()
        except TimeoutError as exc:
            logging.getLogger(__name__).warning(
                "Non-fatal status snapshot lock timeout for %s: %s",
                problem.problem_id,
                exc,
            )
        return outcome

    def _episode_llm(self, index: int, lease: GatewaySlotLease | None) -> ChatClient:
        route = self._config.gateway
        if lease is None or route is None or self._gateway_slots is None:
            return self._config.llm_factory(index)
        factory = route.client_factory
        return self._gateway_slots.chat_client(
            lease, lambda token, headers: factory(index, token, headers)
        )

    def _release_gateway_lease(self, lease: GatewaySlotLease | None) -> None:
        if lease is not None and self._gateway_slots is not None:
            self._gateway_slots.release(lease)

    def _frontier_from_recorded_outcome(
        self,
        problem: ProblemSpec,
        outcome: LiveRunOutcome,
        before: FrontierHint | None,
    ) -> _Frontier | None:
        """Fallback frontier update from an already-published outcome if refresh times out."""
        if not outcome.promoted or outcome.candidate is None or outcome.attempt is None:
            with self._lock:
                return self._frontiers.get(problem.problem_id)
        candidate = outcome.candidate
        attempt = outcome.attempt
        diff = attempt.patch_diff
        if len(diff) > _HINT_DIFF_CHARS:
            diff = diff[:_HINT_DIFF_CHARS] + "\n...[diff truncated]"
        summary = sanitize_untrusted_hint(
            f"best attempt {attempt.attempt_id[:16]} by {attempt.contributor_id} "
            f"(metric {candidate.metric}): {attempt.hypothesis[:600]}\n"
            f"verified diff:\n{diff}"
        )
        frontier = _Frontier(
            seed=candidate,
            best_metric=candidate.metric,
            best_attempt_id=attempt.attempt_id,
            contributor_id=attempt.contributor_id,
            marginal_delta=outcome.marginal_delta,
            summary=summary,
            updated_at=datetime.now(UTC),
        )
        with self._lock:
            existing = self._frontiers.get(problem.problem_id)
            if (
                existing is not None
                and existing.best_metric is not None
                and before is not None
                and existing.best_attempt_id != before.best_attempt_id
            ):
                return existing
            self._frontiers[problem.problem_id] = frontier
            self._summary.best[problem.problem_id] = candidate.metric
        return frontier

    def _account(
        self, problem: ProblemSpec, outcome: LiveRunOutcome, *, queued: bool = False
    ) -> None:
        verdict = outcome.verdict
        with self._lock:
            summary = self._summary
            if queued:
                self._pending -= 1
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
                if outcome.infrastructure_error not in _BACKPRESSURE_REASONS:
                    self._consecutive_errors += 1
            else:
                self._consecutive_errors = 0
            too_many = self._consecutive_errors >= self._config.max_consecutive_errors
        if too_many:
            self.stop("too many consecutive errors")
        if outcome.receipt is not None:
            with self._frontier_lock:
                before = self.frontier_hint(problem.problem_id)
                try:
                    frontier: _Frontier | None = self._refresh_frontier(problem)
                except TimeoutError as exc:
                    logging.getLogger(__name__).warning(
                        "Non-fatal post-publication frontier refresh timeout for %s: %s",
                        problem.problem_id,
                        exc,
                    )
                    frontier = self._frontier_from_recorded_outcome(problem, outcome, before)
                if frontier is not None and (
                    before is None or frontier.best_attempt_id != before.best_attempt_id
                ):
                    self._emit_frontier(problem.problem_id, frontier)

        hint = outcome.leg_hint
        attempt = outcome.attempt
        receipt = outcome.receipt
        seed_niche_key = hint.seed_niche_key if hint else None
        leg_niche_idx: int | None = None
        with self._lock:
            win = outcome.candidate if outcome.promoted else None
            if win:
                summary.promoted += 1
            state = self._relay.get(problem.problem_id, relay.RelayState())
            if outcome.infrastructure_error:
                self._relay[problem.problem_id] = state
                if (
                    summary.infrastructure_error is None
                    or summary.infrastructure_error in _BACKPRESSURE_REASONS
                ):
                    summary.infrastructure_error = outcome.infrastructure_error
            else:
                self._relay[problem.problem_id] = relay.record_leg_outcome(state, win)
            seed_score = (
                (
                    hint.seed_parent_metric
                    if hint.seed_parent_metric is not None
                    else hint.best_metric
                )
                if hint
                else None
            )
            try:
                leg = LegRecord(
                    leg_id=outcome.leg_id,
                    attempt_id=attempt.attempt_id if attempt else None,
                    parent_attempt_id=attempt.parent_attempt_id
                    if attempt
                    else (hint.seed_attempt_id if hint else None),
                    seed_attempt_id=hint.seed_attempt_id if hint else None,
                    seed_score=seed_score,
                    leg_best=outcome.candidate.metric
                    if outcome.candidate
                    else (receipt.metric_value if receipt and verdict is Verdict.PASS else None),
                    improved=win is not None,
                    spent_usd=outcome.cost_usd,
                    stop_reason=outcome.status,
                    hint_tier=hint.hint_tier if hint else None,
                    handoff=self._config.handoff,
                )
            except ValueError:
                logging.getLogger(__name__).exception(
                    "Invalid leg record for %s", problem.problem_id
                )
                return
            self._summary.legs.append(leg)
            if self._config.niche_archive:
                self._summary.leg_niches.append(
                    {
                        "seed_niche_key": seed_niche_key,
                        "result_niche_key": None,
                    }
                )
                leg_niche_idx = len(self._summary.leg_niches) - 1
            stalls = self._relay[problem.problem_id].stalls

        result_niche_key: str | None = None
        if self._config.niche_archive:
            insert_result = self._insert_niche(problem, outcome)
            result_niche_key = insert_result.niche_key if insert_result is not None else None
            if leg_niche_idx is not None:
                with self._lock:
                    meta = self._summary.leg_niches[leg_niche_idx]
                    if meta is not None:
                        meta["result_niche_key"] = result_niche_key

        leg_payload: dict[str, object] = {
            "problem_id": problem.problem_id,
            **leg.model_dump(),
            "metric": outcome.candidate.metric if outcome.candidate else None,
            "promoted": leg.improved,
            "stretch_tier": leg.hint_tier,
            "stretch_target": hint.stretch_target if hint else None,
            "replicates": outcome.replicates,
            "stalls": stalls,
        }
        if self._config.niche_archive:
            leg_payload["seed_niche_key"] = seed_niche_key
            leg_payload["result_niche_key"] = result_niche_key
        self._emit("leg.completed", leg_payload)

    def _niche_reference_for_patch(self, patch_diff: str) -> NicheReference | None:
        """Return niche escalation target for ``patch_diff``, or None if not niche-eligible."""
        if not self._config.niche_archive or not is_substantive_unified_diff(patch_diff):
            return None
        with self._archive_lock:
            archive = self._archive
        if archive is None:
            return None
        descriptor = describe_unified_diff(patch_diff, axis=archive.config.axis)
        if not descriptor.touched_paths:
            return None
        existing = archive.entries.get(descriptor.niche_key)
        if existing is not None:
            return NicheReference(
                reference=existing.metric,
                niche_key=descriptor.niche_key,
                allow_equal=False,
            )
        if len(archive.entries) < archive.config.max_niches:
            return NicheReference(
                reference=archive.baseline_metric,
                niche_key=descriptor.niche_key,
                allow_equal=True,
            )
        best = archive.global_best()
        non_best = [
            item
            for item in archive.entries.values()
            if best is None or item.niche_key != best.niche_key
        ]
        if not non_best:
            return None
        minimize = archive.direction == "minimize"
        worst = max(
            non_best,
            key=lambda e: (e.metric if minimize else -e.metric, e.attempt_id),
        )
        return NicheReference(
            reference=worst.metric,
            niche_key=descriptor.niche_key,
            allow_equal=False,
        )

    def _insert_niche(self, problem: ProblemSpec, outcome: LiveRunOutcome) -> InsertResult | None:
        """Zero-trust insertion gate for verified Tier-2 Witness PASS attempts."""
        if not self._config.niche_archive or self._archive_path is None:
            return None
        if outcome.screen_rejected or outcome.status not in _NICHE_ELIGIBLE_STATUSES:
            return None
        attempt = outcome.attempt
        receipt = outcome.receipt
        candidate = outcome.candidate
        if attempt is None or receipt is None or candidate is None:
            return None
        if (
            outcome.replicates < self._config.min_witness_replicates
            or candidate.witness_replicates < self._config.min_witness_replicates
        ):
            return None
        if (
            attempt.problem_id != problem.problem_id
            or attempt.base_sha != problem.base_sha
            or not is_substantive_unified_diff(attempt.patch_diff)
        ):
            return None
        if (
            receipt.attempt_id != attempt.attempt_id
            or receipt.problem_id != problem.problem_id
            or receipt.replayed_from_base_sha != problem.base_sha
            or receipt.verdict is not Verdict.PASS
            or receipt.security_acceptance is not True
            or receipt.evidence_level < self._config.evidence_floor
            or receipt.metric_value is None
            or not math.isfinite(receipt.metric_value)
        ):
            return None
        if (
            candidate.attempt_id != attempt.attempt_id
            or candidate.problem_id != problem.problem_id
            or candidate.base_sha != problem.base_sha
            or candidate.patch_diff != attempt.patch_diff
            or candidate.security_accepted is not True
            or candidate.passed is not True
            or candidate.evidence < int(self._config.evidence_floor)
            or not math.isfinite(candidate.metric)
        ):
            return None
        descriptor = describe_unified_diff(attempt.patch_diff, axis=self._config.niche_axis)
        if not descriptor.touched_paths:
            return None

        event_kind: str | None = None
        event_payload: dict[str, object] | None = None
        error_payload: dict[str, object] | None = None
        returned_result: InsertResult | None = None
        archive_path = self._archive_path
        with self._archive_update(
            problem.problem_id,
            "insert",
            on_timeout=lambda: _record_pending_niche_insert(
                archive_path, problem.problem_id, attempt.attempt_id
            ),
        ) as ready:
            if not ready:
                return None
            archive = self._archive
            envelope = self._archive_envelope
            if archive is None or envelope is None:
                return None
            with contextlib.suppress(TimeoutError):
                archive, recovered_changed, _ = self._apply_pending_niche_inserts_locked(
                    archive_path,
                    problem,
                    archive,
                    envelope,
                    persist=True,
                )
                if recovered_changed:
                    self._archive = archive
            step_added = len(archive.seen_attempt_ids) + 1
            entry = NicheEntry(
                attempt_id=attempt.attempt_id,
                niche_key=descriptor.niche_key,
                metric=candidate.metric,
                parent_attempt_id=attempt.parent_attempt_id,
                descriptor=descriptor,
                step_added=step_added,
            )
            parent_entry = (
                archive.get_by_attempt_id(attempt.parent_attempt_id)
                if attempt.parent_attempt_id
                else None
            )
            next_archive, insert_result = archive.insert(entry)
            returned_result = insert_result
            if insert_result.accepted:
                if (
                    attempt.parent_attempt_id is not None
                    and parent_entry is not None
                    and _improves_over(
                        entry.metric,
                        parent_entry.metric,
                        direction=next_archive.direction,
                        min_delta=next_archive.config.min_delta,
                        noise_floor_ratio=next_archive.config.noise_floor_ratio,
                    )
                ):
                    next_archive = next_archive.record_offspring_outcome(
                        attempt.parent_attempt_id, improved=True
                    )
                try:
                    _save_archive(
                        self._archive_path,
                        next_archive,
                        envelope=envelope,
                        trusted_root=self._config.ledger_root,
                    )
                except (OSError, ValueError) as exc:
                    logging.getLogger(__name__).warning(
                        "Non-fatal niche archive persistence failure on insert for %s: %s",
                        problem.problem_id,
                        exc,
                    )
                    error_payload = {
                        "problem_id": problem.problem_id,
                        "operation": "insert",
                        "niche_key": insert_result.niche_key,
                        "attempt_id": entry.attempt_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:256],
                    }
                    returned_result = None
                else:
                    self._archive = next_archive
                    event_kind = (
                        "niche.updated"
                        if insert_result.reason == "replaced_incumbent"
                        else "niche.inserted"
                    )
                    event_payload = {
                        "problem_id": problem.problem_id,
                        "niche_key": insert_result.niche_key,
                        "primary_path": descriptor.primary_path,
                        "attempt_id": entry.attempt_id,
                        "parent_attempt_id": entry.parent_attempt_id,
                        "replaced_attempt_id": insert_result.replaced_attempt_id,
                        "metric": entry.metric,
                        "is_global_best": insert_result.is_global_best,
                        "reason": insert_result.reason,
                        "niche_count": len(next_archive.entries),
                        "step": entry.step_added,
                    }
        if error_payload is not None:
            self._emit("niche.error", error_payload)
        elif event_kind is not None and event_payload is not None:
            self._emit(event_kind, event_payload)
        return returned_result

    def leg_table(self) -> dict[str, list[dict[str, object]]]:
        with self._lock:
            return leg_table(self._summary.legs, niche_meta=self._summary.leg_niches or None)

    def _worker_loop(self, slot_index: int) -> None:
        if not self._config.daemon and slot_index >= (self._config.episodes or 0):
            return
        delay = slot_index * self._config.launch_stagger_s
        if delay > 0 and self._launch_done.wait(delay):
            return
        slot = f"slot-{slot_index:02d}"
        while not self._stop.is_set():
            index = self._claim_episode()
            if index is None:
                return
            self.run_episode(index, slot)

    def run(self) -> FleetSummary:
        config = self._config
        # Board first: a wrong key or foreign database fails closed before any thread starts.
        self._board_start()
        try:
            if config.telemetry_db is not None:
                self._seed_frontier_step(config.telemetry_db)
                self._telemetry = _TelemetryWriter(config.telemetry_db, config.run_id)
            return self._run_fleet()
        finally:
            try:
                if self._telemetry is not None:
                    self._telemetry.close()
            finally:
                self._board_stop()

    def _run_fleet(self) -> FleetSummary:
        config = self._config
        self._pool.refresh(force=True, timeout_s=min(2.0, max(0.05, config.acquire_timeout_s)))
        discovered = {(n.node_name or "").strip().lower() for n in self._pool.nodes}
        missing = sorted(set(config.witness_hosts) - discovered)
        if missing:
            logging.getLogger(__name__).warning("Missing configured witness hosts: %s", missing)
            self._emit("run.lifecycle", {"phase": "warning", "missing_witness_hosts": missing})
        for node in self._pool.healthy_nodes():
            if (
                self._pool.witness_host
                and (node.node_name or "").strip().lower() not in self._pool.witness_hosts
            ):
                continue
            if node.health and not accepts_shape(
                node.health.verify_pins, (config.witness_shape or config.shape).vcpus
            ):
                raise ValueError("pinned witness requires --witness-vcpus 1")
        self._emit(
            "run.lifecycle",
            {
                "phase": "started",
                "fleet_phase": "fleet_started",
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
        if config.async_witness:
            self._replays = ThreadPoolExecutor(
                # Size for configured hosts: temporarily offline lanes may recover mid-run.
                max_workers=config.witness_concurrency * len(config.witness_hosts),
                thread_name_prefix="fleet-witness",
            )
        try:
            with ThreadPoolExecutor(
                max_workers=config.concurrency, thread_name_prefix="fleet-agent"
            ) as executor:
                # A failed submit may leave a running thread invisible to shutdown.
                # Close unclaimed slots under the same lock used by worker entry.
                claimed = [False] * config.concurrency
                done = [threading.Event() for _ in range(config.concurrency)]

                def agent(index: int) -> None:
                    with self._lock:
                        if claimed[index]:
                            return
                        claimed[index] = True
                    try:
                        self._worker_loop(index)
                    finally:
                        done[index].set()

                try:
                    futures = [executor.submit(agent, i) for i in range(config.concurrency)]
                except BaseException:
                    with self._lock:
                        for index, event in enumerate(done):
                            if not claimed[index]:
                                claimed[index] = True
                                event.set()
                    try:
                        self.stop("agent submission failed")
                    finally:
                        for event in done:
                            event.wait()
                    raise
                for future in futures:
                    future.result()
        finally:
            with self._lock:
                self._phase = lifecycle.drain(self._phase, stop=False)
            if self._replays is not None:
                self._replays.shutdown(wait=True)
                # An unregistered thread can also pick up later queue entries.
                with self._lock:
                    outstanding = tuple(self._active_replays)
                for event in outstanding:
                    event.wait()
                self._replays = None
            interrupted: BaseException | None = None
            try:
                if self._gateway_slots is not None:
                    self._gateway_slots.stop()
            except BaseException as exc:
                interrupted = exc
                raise
            finally:
                try:
                    status_stop.set()
                    ticker.join(timeout=5)
                    with self._lock:
                        self._phase = "stopped"
                        if self._drain_timer is not None:
                            self._drain_timer.cancel()
                        if not self._summary.stop_reason:
                            self._summary.stop_reason = (
                                "episodes complete" if not config.daemon else "stopped"
                            )
                        final = self._summary.to_dict()
                    self._emit(
                        "run.lifecycle",
                        {"phase": "finished", "fleet_phase": "fleet_finished", "summary": final},
                    )
                    self.write_status()
                except BaseException as cleanup_error:
                    if interrupted is None:
                        raise
                    interrupted.add_note(f"Runner cleanup also failed: {cleanup_error!r}")
        if self._replay_error is not None:
            raise self._replay_error
        return self._summary

    # -- DVR projection + signed board (fleet_dvr / fleet_board) ------------

    def _cohort_id(self) -> str:
        board = self._config.board
        return board.cohort_id if board is not None else "fleet"

    def _seed_frontier_step(self, path: Path) -> None:
        """Continue FRONTIER_UPDATE steps after the last one persisted for this run."""
        last = 0
        with TelemetryStore(path) as store:
            for event in store.iter_events(self._config.run_id):
                if event.kind is not EventKind.FRONTIER_UPDATE:
                    continue
                step = event.payload.get("step")
                if isinstance(step, int) and not isinstance(step, bool):
                    last = max(last, step)
        with self._frontier_lock:
            self._frontier_step = max(self._frontier_step, last)

    def _emit_frontier(self, problem_id: str, frontier: _Frontier) -> None:
        # Step allocation and enqueue are one atomic unit (emit is put_nowait),
        # so step order always equals telemetry seq order.
        with self._frontier_lock:
            self._frontier_step += 1
            self._emit(
                "frontier.update",
                frontier_event(
                    problem_id=problem_id,
                    best_metric=frontier.best_metric,
                    best_attempt_id=frontier.best_attempt_id,
                    marginal_delta=frontier.marginal_delta,
                    step=self._frontier_step,
                ),
            )

    @property
    def board(self) -> FleetBoard | None:
        return self._board

    def _board_start(self) -> None:
        config = self._config.board
        if config is None or self._board is not None:
            return
        self._board = FleetBoard(config, self._config.run_id, sanitize_untrusted_hint)

    def _board_stop(self) -> None:
        board, self._board = self._board, None
        if board is not None:
            board.close()

    def _board_open(
        self, rollout_id: str, agent_id: str, vm_id: str, node_id: str, slot: str
    ) -> tuple[BoardEpisode | None, str, tuple[int, ...], tuple[str, ...]]:
        """Lease + slot + verified scope-filtered read; raises BoardError to fail closed."""
        board = self._board
        if board is None:
            return None, "", (), ()
        slot_index = int(slot.rsplit("-", 1)[-1])
        episode = board.open_episode(
            lease_id=rollout_id,
            agent_id=agent_id,
            vm_id=vm_id,
            node_id=node_id,
            slot_index=slot_index,
        )
        try:
            posts = board.read_notes(episode)
        except BaseException:
            board.close_episode(episode, failed=True)
            raise
        with self._lock:
            self._board_stats["reads"] += 1
        notes, kept = board.render_notes(
            posts, strip_diff_summary=not self._config.share_frontier_summary
        )
        post_seqs = tuple(post.seq for post in kept)
        post_hashes = tuple(post_digest(post) for post in kept)
        return episode, notes, post_seqs, post_hashes

    def _make_board_reader(self, episode: BoardEpisode) -> BoardReader | None:
        """Build a mid-episode verified board reader; returns None for isolated arms."""
        board = self._board
        board_cfg = self._config.board
        if board is None or board_cfg is None or board_cfg.board_scope == "isolated":
            return None
        strip_diff = not self._config.share_frontier_summary

        def read_board(after_seq: int, kind: BoardKindFilter) -> BoardReadResult:
            posts = board.read_notes_since(episode, after_seq=after_seq, kind=kind)
            notes, kept = board.render_notes(
                posts, strip_diff_summary=strip_diff, oldest_first=True
            )
            with self._lock:
                self._board_stats["reads"] += 1
            seqs = tuple(post.seq for post in kept)
            hashes = tuple(post_digest(post) for post in kept)
            next_cursor = max(seqs, default=after_seq)
            return BoardReadResult(
                notes_text=notes,
                post_seqs=seqs,
                post_hashes=hashes,
                after_seq=after_seq,
                kind_filter=kind,
                next_cursor=next_cursor,
            )

        return read_board

    def _reserve_niche_seed(
        self,
        problem: ProblemSpec,
        slot: int,
        *,
        exclude_attempt_ids: frozenset[str] = frozenset(),
    ) -> tuple[NicheEntry, Attempt, str, _NicheReservation] | None:
        """Reserve a diverse verified niche parent without committing persisted selection counts."""
        if not self._config.niche_archive or self._archive_path is None:
            return None
        with self._lock:
            quarantined = frozenset(self._quarantined)
        cfg = self._config
        include_overview = cfg.share_frontier_summary and cfg.handoff in (
            "code+notes",
            "code+summary",
        )
        with self._archive_lock:
            archive = self._archive
            if archive is None or not archive.entries:
                return None
            unusable: set[str] = set()
            while True:
                if len(self._niche_wave_selected) >= max(1, cfg.concurrency):
                    self._niche_wave_selected.clear()
                inflight_ids = frozenset(
                    aid for aid, count in self._niche_inflight.items() if count > 0
                )
                hard_excluded = quarantined | unusable | exclude_attempt_ids
                spread_excluded = hard_excluded | inflight_ids | self._niche_wave_selected
                reserve_best = (
                    cfg.concurrency > 1 and not inflight_ids and not self._niche_wave_selected
                )
                inflight_total = sum(self._niche_inflight.values())
                step = archive.total_selections + inflight_total + max(0, slot)
                picked = archive.select_parents(
                    1,
                    seed_step=step,
                    exclude_attempt_ids=spread_excluded,
                    reserve_global_best=reserve_best,
                )
                if not picked and self._niche_wave_selected:
                    self._niche_wave_selected.clear()
                    picked = archive.select_parents(
                        1,
                        seed_step=step,
                        exclude_attempt_ids=hard_excluded | inflight_ids,
                        reserve_global_best=cfg.concurrency > 1 and not inflight_ids,
                    )
                if not picked and inflight_ids:
                    # All eligible niches are currently in-flight: pick among least-loaded niches.
                    eligible_entries = [
                        e for e in archive.entries.values() if e.attempt_id not in hard_excluded
                    ]
                    if eligible_entries:
                        min_load = min(
                            self._niche_inflight.get(e.attempt_id, 0) for e in eligible_entries
                        )
                        overloaded = frozenset(
                            e.attempt_id
                            for e in eligible_entries
                            if self._niche_inflight.get(e.attempt_id, 0) > min_load
                        )
                        picked = archive.select_parents(
                            1,
                            seed_step=step,
                            exclude_attempt_ids=hard_excluded | overloaded,
                            reserve_global_best=False,
                        )
                if not picked:
                    return None
                candidate_entry = picked[0]
                with self._ledger_lock:
                    verified = verify_ledger_attempt(
                        cfg.ledger_root,
                        problem,
                        candidate_entry.attempt_id,
                        cfg.evidence_floor,
                        cfg.min_witness_replicates,
                    )
                if verified is None:
                    unusable.add(candidate_entry.attempt_id)
                    continue
                verified_attempt, verified_candidate = verified
                recomputed = describe_unified_diff(
                    verified_attempt.patch_diff, axis=archive.config.axis
                )
                if (
                    recomputed != candidate_entry.descriptor
                    or recomputed.niche_key != candidate_entry.niche_key
                    or verified_candidate.metric != candidate_entry.metric
                ):
                    unusable.add(candidate_entry.attempt_id)
                    continue
                self._niche_inflight[candidate_entry.attempt_id] = (
                    self._niche_inflight.get(candidate_entry.attempt_id, 0) + 1
                )
                self._niche_wave_selected.add(candidate_entry.attempt_id)
                reservation = _NicheReservation(
                    attempt_id=candidate_entry.attempt_id,
                    niche_key=candidate_entry.niche_key,
                    slot=slot,
                    problem_id=problem.problem_id,
                )
                niches_summary = (
                    _format_frontier_niches_summary(
                        archive, selected_niche_key=candidate_entry.niche_key
                    )
                    if include_overview
                    else ""
                )
                return candidate_entry, verified_attempt, niches_summary, reservation

    def _commit_niche_reservation(self, reservation: _NicheReservation) -> None:
        """Persist ``record_selection`` only after a verified seed has booted on a worker."""
        event_payload: dict[str, object] | None = None
        error_payload: dict[str, object] | None = None
        with self._archive_update(reservation.problem_id, "select") as ready:
            if (
                not ready
                or reservation.committed
                or reservation.released
                or self._archive is None
                or self._archive_path is None
                or self._archive_envelope is None
            ):
                return
            archive = self._archive
            envelope = self._archive_envelope
            if archive.get_by_attempt_id(reservation.attempt_id) is None:
                reservation.committed = True
                return
            updated_archive = archive.record_selection(reservation.attempt_id)
            try:
                _save_archive(
                    self._archive_path,
                    updated_archive,
                    envelope=envelope,
                    trusted_root=self._config.ledger_root,
                )
            except (OSError, ValueError) as exc:
                logging.getLogger(__name__).warning(
                    "Non-fatal niche archive persistence failure on select for %s: %s",
                    reservation.problem_id,
                    exc,
                )
                reservation.committed = True
                error_payload = {
                    "problem_id": reservation.problem_id,
                    "operation": "select",
                    "niche_key": reservation.niche_key,
                    "attempt_id": reservation.attempt_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:256],
                }
            else:
                self._archive = updated_archive
                reservation.committed = True
                updated_entry = updated_archive.get_by_attempt_id(reservation.attempt_id)
                if updated_entry is not None:
                    event_payload = {
                        "problem_id": reservation.problem_id,
                        "niche_key": updated_entry.niche_key,
                        "primary_path": updated_entry.descriptor.primary_path,
                        "attempt_id": updated_entry.attempt_id,
                        "metric": updated_entry.metric,
                        "selections": updated_entry.selections,
                        "total_selections": updated_archive.total_selections,
                        "niche_count": len(updated_archive.entries),
                        "slot": reservation.slot,
                        "step": updated_archive.total_selections,
                    }
        if error_payload is not None:
            self._emit("niche.error", error_payload)
        elif event_payload is not None:
            self._emit("niche.selected", event_payload)

    def _release_niche_reservation(
        self, reservation: _NicheReservation | None, *, remove_from_wave: bool = False
    ) -> None:
        """Release transient in-flight spread reservation when an episode finishes or fails."""
        if reservation is None:
            return
        with self._archive_lock:
            if reservation.released:
                return
            reservation.released = True
            current = self._niche_inflight.get(reservation.attempt_id, 0)
            if current <= 1:
                self._niche_inflight.pop(reservation.attempt_id, None)
            else:
                self._niche_inflight[reservation.attempt_id] = current - 1
            if remove_from_wave:
                self._niche_wave_selected.discard(reservation.attempt_id)

    def _prepare_episode_frontier_hint(
        self,
        problem: ProblemSpec,
        slot: int = 0,
        *,
        exclude_attempt_ids: frozenset[str] = frozenset(),
    ) -> tuple[FrontierHint | None, _NicheReservation | None]:
        cfg = self._config
        with self._lock:
            base_hint = self.frontier_hint(problem.problem_id)
            stalls = self._relay.get(problem.problem_id, relay.RelayState()).stalls
        hint = base_hint
        reservation: _NicheReservation | None = None
        if cfg.niche_archive and cfg.handoff != "none":
            chosen = self._reserve_niche_seed(
                problem, slot, exclude_attempt_ids=exclude_attempt_ids
            )
            if chosen is not None:
                entry, attempt, niches_summary, reservation = chosen
                summary = ""
                if cfg.share_frontier_summary and cfg.handoff == "code+summary":
                    diff = attempt.patch_diff
                    if len(diff) > _HINT_DIFF_CHARS:
                        diff = diff[:_HINT_DIFF_CHARS] + "\n...[diff truncated]"
                    summary = sanitize_untrusted_hint(
                        f"niche {entry.niche_key} attempt {attempt.attempt_id[:16]} "
                        f"by {attempt.contributor_id} (metric {entry.metric}): "
                        f"{attempt.hypothesis[:600]}\nverified diff:\n{diff}"
                    )
                global_best_metric = base_hint.best_metric if base_hint is not None else None
                global_best_attempt_id = (
                    base_hint.best_attempt_id if base_hint is not None else None
                )
                hint = FrontierHint(
                    best_metric=global_best_metric,
                    best_attempt_id=global_best_attempt_id,
                    summary=summary,
                    handoff=cfg.handoff,
                    seed_patch=attempt.patch_diff,
                    seed_attempt_id=entry.attempt_id,
                    seed_niche_key=entry.niche_key,
                    seed_primary_path=entry.descriptor.primary_path,
                    seed_parent_metric=entry.metric,
                    frontier_niches_summary=niches_summary,
                )
        if not hint:
            self._release_niche_reservation(reservation, remove_from_wave=True)
            return None, None
        if not cfg.share_frontier_summary or cfg.handoff in ("code", "none"):
            hint = replace(hint, summary="", frontier_niches_summary="")
        with self._lock:
            is_quarantined = hint.seed_attempt_id in self._quarantined
        is_excluded = bool(
            exclude_attempt_ids
            and (
                hint.seed_attempt_id in exclude_attempt_ids
                or (reservation is None and hint.best_attempt_id in exclude_attempt_ids)
            )
        )
        if is_quarantined or is_excluded:
            self._release_niche_reservation(reservation, remove_from_wave=True)
            reservation = None
            hint = replace(
                hint,
                seed_attempt_id=None,
                seed_patch=None,
                seed_niche_key=None,
                seed_primary_path=None,
                seed_parent_metric=None,
                frontier_niches_summary="",
                summary="",
                hint_tier=None,
                stretch_target=None,
            )
        if not hint.seed_patch:
            return hint, reservation
        tier = (
            relay.select_stretch_tier(slot, stalls)
            if cfg.enable_stretch_tiers and hint.best_metric is not None
            else None
        )
        target = (
            relay.compute_stretch_target(
                hint.best_metric, tier, minimize=problem.verifier.direction.value == "minimize"
            )
            if tier and hint.best_metric is not None
            else None
        )
        return (
            replace(
                hint,
                hint_tier=(
                    cast(Literal["tight", "medium", "bold"], tier.name.lower()) if tier else None
                ),
                stretch_target=target,
            ),
            reservation,
        )

    def _episode_frontier_hint(self, problem: ProblemSpec, slot: int = 0) -> FrontierHint | None:
        hint, _ = self._prepare_episode_frontier_hint(problem, slot)
        return hint

    @staticmethod
    def _with_board_notes(
        hint: FrontierHint | None,
        notes: str,
        *,
        board_post_seqs: tuple[int, ...] = (),
        board_post_hashes: tuple[str, ...] = (),
    ) -> FrontierHint | None:
        if not notes and not board_post_seqs:
            return hint
        if hint is None:
            return FrontierHint(
                None,
                None,
                "",
                board_notes=notes,
                board_post_seqs=board_post_seqs,
                board_post_hashes=board_post_hashes,
            )
        return replace(
            hint,
            board_notes=notes,
            board_post_seqs=board_post_seqs,
            board_post_hashes=board_post_hashes,
        )

    def _board_after(
        self, episode: BoardEpisode, problem_id: str, outcome: LiveRunOutcome, *, failed: bool
    ) -> None:
        """Post FINDING, receipt-backed FAILURE, and frontier MILESTONE, then release the slot."""
        board = self._board
        if board is None:
            return
        posted: list[BoardPost] = []
        try:
            attempt, receipt = outcome.attempt, outcome.receipt
            if attempt is not None and receipt is not None:
                # Text from an attempt rejected for cheating is never rebroadcast.
                if receipt.verdict is not Verdict.REJECTED_HOSTILE:
                    finding = board.post_finding(episode, attempt)
                    if finding is not None:
                        posted.append(finding)
                try:
                    failure = board.post_failure(episode, attempt, receipt)
                except BoardError:
                    failure = None
                if failure is not None:
                    posted.append(failure)
                if outcome.promoted:
                    board_cfg = self._config.board
                    include_diff = (
                        self._config.share_frontier_summary
                        and board_cfg is not None
                        and board_cfg.board_scope != "isolated"
                    )
                    try:
                        milestone = board.post_frontier_improvement(
                            episode,
                            attempt,
                            receipt,
                            prev_best_metric=outcome.reference_best,
                            replicate_median=outcome.candidate.metric
                            if outcome.candidate and outcome.replicates > 1
                            else None,
                            include_diff_summary=include_diff,
                        )
                    except BoardError:
                        milestone = None
                    if milestone is not None:
                        posted.append(milestone)
        finally:
            board.close_episode(episode, failed=failed)
        for post in posted:
            if "milestone" in post.tags:
                kind = "milestones"
            elif "failure" in post.tags:
                kind = "failures"
            else:
                kind = "findings"
            with self._lock:
                self._board_stats[kind] += 1
            # Envelope node_id is the DVR node id, matching VM_LIFECYCLE for this VM.
            payload, identity = board_post_event(post, node_id=episode.node_id)
            self._emit("board.post", {"problem_id": problem_id, **payload}, **identity)

    def board_stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._board_stats)

    def _board_status(self) -> dict[str, object] | None:
        config = self._config.board
        if config is None:
            return None
        share = self._config.share_frontier_summary
        # Both sharing arms read the board with scope "shared"; the arm name and the
        # summary flag tell an operator which experimental arm this run actually is.
        return {
            "cohort_id": config.cohort_id,
            "board_scope": config.board_scope,
            "board_arm": board_arm_name(config.board_scope, share),
            "share_frontier_summary": share,
            "evidence_floor": self._config.evidence_floor.name.lower(),
            "pubkey_hex": config.keypair.public_key_hex,
            **self.board_stats(),
        }

    def _status_ticker(self, stop: threading.Event) -> None:
        while not stop.wait(5.0):
            try:
                self._pool.schedule_health()
                self.write_status()
            except OSError:
                continue

    # -- dashboard endpoint ----------------------------------------------

    def serve_status(
        self,
        host: str = "127.0.0.1",
        port: int = 18930,
        *,
        auth_token: str | None = None,
        max_connections: int = 16,
    ) -> _StatusServer:
        server = _StatusServer(
            self, host, port, auth_token=auth_token, max_connections=max_connections
        )
        server.start()
        self._status_server = server
        return server


class _StatusServer:
    """Read-only ``/api/state`` + ``/api/events`` (SSE) endpoint for the dashboard proxy."""

    def __init__(
        self,
        runner: FleetRunner,
        host: str,
        port: int,
        *,
        auth_token: str | None = None,
        max_connections: int = 16,
    ) -> None:
        self._token = require_safe_bind(host, auth_token, service="fleet status server")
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
                if not bearer_ok(self.headers.get("Authorization"), owner._token):
                    self._json(401, {"error": "unauthorized"})
                    return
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

        self._httpd = BoundedThreadingHTTPServer(
            (host, port), Handler, max_connections=max_connections
        )
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def httpd(self) -> BoundedThreadingHTTPServer:
        return self._httpd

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
    mirrors = parser.add_mutually_exclusive_group()
    mirrors.add_argument(
        "--guard-repo-path", dest="gate_mirror", type=Path, help="Alias for --gate-mirror"
    )
    mirrors.add_argument(
        "--gate-mirror",
        default=None,
        type=Path,
        help="Coordinator-local git checkout/mirror for PatchGuardGate anti-vacuity and "
        "FP2 post-patch checks (defaults to --repo-path when unset).",
    )
    parser.add_argument(
        "--async-witness",
        action="store_true",
        help="Release compute slots before replay on a dedicated witness host (no board)",
    )
    parser.add_argument("--witness-vcpus", type=int, help="vCPUs per witness VM")
    parser.add_argument("--witness-mem-mib", type=int, help="RAM per witness VM in MiB")
    parser.add_argument("--witness-work-mib", type=int, help="Workspace per witness VM in MiB")
    parser.add_argument(
        "--witness-concurrency",
        type=int,
        default=1,
        help="Maximum replays per dedicated host, capped by advertised slots (default: 1)",
    )
    parser.add_argument(
        "--witness-drain-s",
        type=float,
        default=300.0,
        help="Async lane wait and shutdown drain timeout in seconds",
    )
    parser.add_argument(
        "--witness-queue-max",
        type=int,
        default=64,
        help="Maximum running plus queued async replays before producers wait",
    )
    parser.add_argument("--repo-url", default=None, help="Allowlisted remote URL override.")
    parser.add_argument("--ledger", required=True, type=Path, help="Ledger root directory.")
    parser.add_argument("--llm-url", default="https://openrouter.ai/api/v1/chat/completions")
    parser.add_argument(
        "--model", action="append", required=True, help="Model id (repeat to rotate)."
    )
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument(
        "--price",
        action="append",
        default=[],
        metavar="MODEL=IN,OUT",
        help="Verified USD per 1M prompt,completion token ceiling for one model (repeat). "
        "Every paid model needs its own entry; unknown paid models fail closed.",
    )
    parser.add_argument(
        "--free-model",
        action="append",
        default=[],
        help="Model id that is an explicitly free route (repeat). ':free' ids are free too.",
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--max-tokens-field",
        choices=MAX_TOKENS_FIELD_CHOICES,
        default="auto",
        help="Request field carrying --max-tokens. auto sends max_completion_tokens to "
        "OpenAI and Azure OpenAI except legacy models, and max_tokens elsewhere; force "
        "max_completion_tokens for compatible proxies that require it.",
    )
    parser.add_argument("--tool-mode", choices=("native", "json"), default="native")
    parser.add_argument(
        "--launch-stagger-s", type=float, default=0.0, help="Seconds between initial worker starts"
    )
    parser.add_argument("--concurrency", type=int, default=6)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--episodes", type=int, help="Run exactly N episodes, then exit.")
    mode.add_argument("--daemon", action="store_true", help="Run continuously until stopped.")
    parser.add_argument("--max-budget-usd", type=float, required=True)
    parser.add_argument("--per-run-budget-usd", type=float, default=1.0)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--harness-profile", choices=("v1", "v2"), default="v1")
    parser.add_argument(
        "--baseline-metric",
        type=float,
        help=(
            "Fallback baseline metric for prompts, Tier 1 Witness screening, Tier 2 quorum "
            "confirmation, and initial promotion when ProblemSpec.baseline_metric is None "
            "(never overrides a non-None spec baseline)."
        ),
    )
    parser.add_argument("--noise-floor-pct", type=float, default=0.5)
    parser.add_argument("--profile-summary", default="")
    parser.add_argument(
        "--profile-summary-file",
        type=Path,
        default=None,
        help="Regular non-symlink UTF-8 file (truncated at 4096 bytes) for v2 profile summary text.",
    )
    parser.add_argument(
        "--witness-screen-cmd",
        default=None,
        help="Optional Tier 1 fast isolated Witness screen command (parsed with shlex.split).",
    )
    parser.add_argument(
        "--witness-screen-timeout-s",
        type=int,
        default=300,
        help="Timeout in seconds for Tier 1 Witness screen execution (default: 300).",
    )
    parser.add_argument(
        "--witness-screen-margin-ratio",
        type=float,
        default=0.0,
        help="Relative margin around incumbent/baseline allowed to escalate from Tier 1 to Tier 2 (default: 0.0).",
    )
    parser.add_argument(
        "--referee-enabled",
        action="store_true",
        default=False,
        help="Enable the per-turn two-gate plateau referee (Gate 1 deterministic-only unless --referee-model is set).",
    )
    parser.add_argument(
        "--referee-model",
        default=None,
        help="Optional Gate 2 referee LLM model id (e.g. openai:tier:referee); requires --referee-enabled and --price or --free-model unless ending in :free.",
    )
    parser.add_argument(
        "--referee-base-url",
        default=None,
        help="Optional OpenAI-compatible base URL for the Gate 2 referee (defaults to --llm-url).",
    )
    parser.add_argument(
        "--referee-api-key-env",
        default=None,
        help="Optional env var holding the Gate 2 referee API key (defaults to --api-key-env).",
    )
    parser.add_argument(
        "--referee-min-turns",
        type=int,
        default=10,
        help="Minimum turns before Gate 1 can escalate (default: 10).",
    )
    parser.add_argument(
        "--referee-min-tool-calls",
        type=int,
        default=8,
        help="Minimum tool calls before Gate 1 can escalate (default: 8).",
    )
    parser.add_argument(
        "--referee-stall-window",
        type=int,
        default=6,
        help="Turns without improvement before Gate 1 escalates (default: 6).",
    )
    parser.add_argument(
        "--referee-confidence-threshold",
        type=int,
        default=80,
        help="Minimum Gate 2 confidence (0..100) required to stop an episode (default: 80).",
    )
    parser.add_argument("--tool-output-bytes", type=int, default=8000, help="v2 per-call cap")
    parser.add_argument("--bench-timeout-s", type=int, default=900)
    parser.add_argument("--exec-timeout-s", type=int, default=120)
    parser.add_argument("--vcpus", type=int, default=2)
    parser.add_argument("--mem-mib", type=int, default=2048)
    parser.add_argument(
        "--work-mib",
        type=int,
        default=512,
        help="Guest /work ext4 size for sessions and Witness replays (32..4096).",
    )
    parser.add_argument(
        "--allow-same-node-witness",
        action="store_true",
        help="Single-node debugging only: receipts are capped at LIMITED, never accepted.",
    )
    parser.add_argument(
        "--witness-host",
        action="append",
        help="Reserve self-reported hostnames for replay (repeatable or comma-separated).",
    )
    parser.add_argument("--journal-dir", type=Path, default=None)
    parser.add_argument("--status-token-env", default="SWARMLAB_STATUS_TOKEN")
    parser.add_argument("--status-max-connections", type=int, default=16)
    parser.add_argument("--worker-token-env", default="SWARMLAB_WORKER_TOKEN")
    parser.add_argument("--hostile-cmd", action="append", default=[], help="Surface C command.")
    parser.add_argument("--required-ensures", action="append", default=[])
    parser.add_argument("--expected-target", action="append", default=[])
    parser.add_argument("--status-path", type=Path, default=None)
    parser.add_argument("--telemetry-db", type=Path, default=None)
    parser.add_argument("--status-port", type=int, default=None, help="Serve /api/state + SSE.")
    parser.add_argument("--status-host", default="127.0.0.1")
    parser.add_argument(
        "--run-id",
        default=None,
        help="Run id (default: a fresh UTC timestamp). With --board-db, pass the same "
        "explicit id plus the same --board-key-env seed to resume a board run.",
    )
    parser.add_argument(
        "--handoff",
        choices=("code", "code+notes", "code+summary", "none"),
        default=None,
        help="Defaults to code+summary for shared_artifacts, code+notes otherwise.",
    )
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--noise-floor-ratio", type=float, default=0.0)
    parser.add_argument("--min-witness-replicates", type=int, default=1)
    parser.add_argument(
        "--niche-archive",
        action="store_true",
        default=False,
        help="Enable MAP-Elites branched niche frontier archive (default: off).",
    )
    parser.add_argument(
        "--niche-axis",
        choices=_NICHE_AXIS_CHOICES,
        default="path",
        help="Structural diff niche axis for MAP-Elites archive (default: path).",
    )
    parser.add_argument(
        "--niche-max-niches",
        type=int,
        default=32,
        help="Maximum active niches in the MAP-Elites archive (default: 32, must be >= 1).",
    )
    parser.add_argument(
        "--niche-exploration-c",
        type=float,
        default=1.414,
        help="UCB exploration coefficient for niche parent selection (default: 1.414, finite >= 0).",
    )
    parser.add_argument(
        "--niche-archive-path",
        type=Path,
        default=None,
        help="Path to persist the MAP-Elites archive JSON (defaults to <ledger>/niche_archive_<problem_id>_<base_sha[:12]>.json).",
    )
    parser.add_argument(
        "--board-db",
        type=Path,
        default=None,
        help="Signed board SQLite database (coordinator-private). Omit for no board.",
    )
    parser.add_argument(
        "--board-scope",
        choices=BOARD_SCOPE_CHOICES,
        default=None,
        help="Board arm (requires --board-db, default isolated): isolated sees no other "
        "agent's notes or frontier text, shared_notes shares signed board notes only, "
        "shared_artifacts also shares the verified frontier diff summary unless --handoff overrides it. Trusted best_metric and "
        "parent lineage flow across all arms.",
    )
    parser.add_argument(
        "--cohort-id",
        default=None,
        help="Board cohort id slug (requires --board-db, default 'default').",
    )
    parser.add_argument(
        "--board-key-env",
        default="SWARMLAB_BOARD_SEED",
        help="Env var holding a 64-hex Ed25519 run key seed. The board binds the key per "
        "--run-id (not per --board-db file). Resuming a run needs the same explicit --run-id "
        "AND the same seed; reopening that run id with another or an ephemeral key (env unset) "
        "is refused. Without --run-id each invocation gets a fresh timestamp run id, which "
        "opens a new run with an empty board in the same database.",
    )
    parser.add_argument(
        "--evidence-floor",
        choices=tuple(EVIDENCE_FLOOR_CHOICES),
        default=None,
        help="Minimum evidence level a receipt needs to move the trusted frontier.",
    )
    return parser


MAX_TOKENS_FIELD_CHOICES = ("auto", "max_tokens", "max_completion_tokens")
BOARD_SCOPE_CHOICES = ("isolated", "shared_notes", "shared_artifacts")
# CLI arm name -> (signed board read scope, share verified frontier summary text).
_BOARD_ARMS: dict[str, tuple[Literal["isolated", "shared"], bool]] = {
    "isolated": ("isolated", False),
    "shared_notes": ("shared", False),
    "shared_artifacts": ("shared", True),
}


def board_arm_name(board_scope: str, share_frontier_summary: bool) -> str:
    """CLI arm name for a (board read scope, frontier summary sharing) pair."""
    for name, (scope, share) in _BOARD_ARMS.items():
        if (scope, share) == (board_scope, share_frontier_summary):
            return name
    return f"{board_scope}+summary" if share_frontier_summary else board_scope


EVIDENCE_FLOOR_CHOICES: dict[str, EvidenceLevel] = {
    "limited": EvidenceLevel.LIMITED,
    "replicated": EvidenceLevel.REPLICATED,
    "verified_oracle": EvidenceLevel.VERIFIED_ORACLE,
}


def _board_from_args(args: argparse.Namespace) -> tuple[FleetBoardConfig | None, bool]:
    """Build the signed-board config from CLI flags. Returns (board, share_frontier_summary)."""
    db = cast(Path | None, getattr(args, "board_db", None))
    scope = cast(str | None, getattr(args, "board_scope", None))
    cohort = cast(str | None, getattr(args, "cohort_id", None))
    if db is None:
        if scope is not None or cohort is not None:
            raise ValueError("--board-scope and --cohort-id require --board-db")
        return None, True
    concurrency = int(args.concurrency)
    if concurrency > 512:
        raise ValueError("--concurrency must be <= 512 in board mode")
    arm = scope or "isolated"
    if arm not in _BOARD_ARMS:
        raise ValueError(f"invalid --board-scope {arm!r}")
    board_scope, share_summary = _BOARD_ARMS[arm]
    if args.run_id is not None and board_slug(args.run_id) != args.run_id:
        raise ValueError("--run-id must be a lowercase board slug of at most 64 characters")
    key_env = str(getattr(args, "board_key_env", "") or "")
    raw_seed = os.environ.get(key_env, "").strip() if key_env else ""
    if raw_seed:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", raw_seed):
            raise ValueError(f"{key_env} must be a 64-hex Ed25519 seed")
        keypair = keypair_from_seed(bytes.fromhex(raw_seed))
    else:
        if args.run_id is not None:
            sys.stderr.write(
                "warning: explicit --run-id with --board-db uses an ephemeral key; "
                "set the --board-key-env seed before starting to allow resume.\n"
            )
        keypair = generate_keypair()
    board = FleetBoardConfig(
        # Restarting the same run_id at lower concurrency can shrink the shard
        # and retire leases above the new ceiling.
        max_slots_per_node=max(64, concurrency),
        db_path=Path(db),
        keypair=keypair,
        cohort_id="default" if cohort is None else cohort,
        board_scope=board_scope,
    )
    return board, share_summary


def _make_gate(args: argparse.Namespace) -> PatchGuardGate:
    hostile = cast(list[str], args.hostile_cmd)
    ensures = cast(list[str], args.required_ensures)
    targets = cast(list[str], args.expected_target)
    gate_mirror = cast(Path | None, getattr(args, "gate_mirror", None))
    if not (hostile or ensures or targets):
        return PatchGuardGate(mirror=gate_mirror)
    mirror = (
        gate_mirror
        if gate_mirror is not None
        else (Path(args.repo_path) if args.repo_path else None)
    )
    return PatchGuardGate(
        AntiVacuityConfig(
            required_ensures=tuple(ensures),
            hostile_commands=tuple(("bash", "-c", cmd) for cmd in hostile),
            expected_targets=tuple(targets),
        ),
        mirror=mirror,
    )


def parse_price_table(entries: Sequence[str]) -> dict[str, ModelPricing]:
    """Parse ``MODEL=IN,OUT`` ceilings (USD per 1M tokens). Duplicates are rejected."""
    table: dict[str, ModelPricing] = {}
    for entry in entries:
        model, sep, rest = entry.rpartition("=")
        parts = rest.split(",")
        if not sep or not model or len(parts) != 2:
            raise ValueError(f"invalid --price entry {entry!r}; expected MODEL=IN,OUT")
        if model in table:
            raise ValueError(f"duplicate --price entry for {model!r}")
        try:
            table[model] = ModelPricing(float(parts[0]), float(parts[1]))
        except ValueError:
            raise ValueError(f"invalid --price entry {entry!r}") from None
    return table


_MAX_PROFILE_SUMMARY_BYTES = 4096


def _load_profile_summary(args: argparse.Namespace) -> str:
    inline = str(getattr(args, "profile_summary", "") or "")
    summary_file = cast(Path | None, getattr(args, "profile_summary_file", None))
    if summary_file is None:
        return inline
    if inline:
        raise ValueError("--profile-summary and --profile-summary-file are mutually exclusive")
    if summary_file.is_symlink():
        raise ValueError(f"--profile-summary-file must not be a symlink: {summary_file}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(summary_file, flags)
    except FileNotFoundError:
        raise ValueError(f"--profile-summary-file does not exist: {summary_file}") from None
    except OSError as exc:
        raise ValueError(
            f"cannot open --profile-summary-file {summary_file}: {exc.strerror or type(exc).__name__}"
        ) from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"--profile-summary-file must be a regular file: {summary_file}")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            raw = handle.read(_MAX_PROFILE_SUMMARY_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    chunk = raw[:_MAX_PROFILE_SUMMARY_BYTES]
    if len(raw) > _MAX_PROFILE_SUMMARY_BYTES:
        for trim in range(4):
            candidate = chunk[: len(chunk) - trim] if trim else chunk
            try:
                return candidate.decode("utf-8")
            except UnicodeDecodeError as exc:
                if exc.reason != "unexpected end of data":
                    raise ValueError(
                        f"--profile-summary-file must be valid UTF-8: {summary_file}"
                    ) from exc
        raise ValueError(f"--profile-summary-file must be valid UTF-8: {summary_file}")
    try:
        return chunk.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"--profile-summary-file must be valid UTF-8: {summary_file}") from exc


def _witness_screen_from_args(args: argparse.Namespace) -> WitnessScreenPolicy | None:
    raw_cmd = cast(str | None, getattr(args, "witness_screen_cmd", None))
    timeout_s = int(getattr(args, "witness_screen_timeout_s", 300))
    margin_ratio = float(getattr(args, "witness_screen_margin_ratio", 0.0))
    if raw_cmd is None:
        if timeout_s < 1 or timeout_s > 86400:
            raise ValueError("--witness-screen-timeout-s must be an integer in 1..86400")
        if not math.isfinite(margin_ratio) or margin_ratio < 0.0:
            raise ValueError("--witness-screen-margin-ratio must be finite and >= 0.0")
        return None
    try:
        parts = tuple(shlex.split(raw_cmd))
    except ValueError as exc:
        raise ValueError(f"invalid --witness-screen-cmd: {exc}") from None
    if not parts:
        raise ValueError("--witness-screen-cmd must not be empty")
    return WitnessScreenPolicy(
        command=parts,
        timeout_seconds=timeout_s,
        margin_ratio=margin_ratio,
    )


def _referee_hook_factory_from_args(
    args: argparse.Namespace,
    *,
    tasks: Sequence[FleetTask],
    llm_url: str,
    api_key_env: str | None,
    prices: dict[str, ModelPricing],
    free: set[str],
    max_tokens: int,
    max_tokens_field: Literal["auto", "max_tokens", "max_completion_tokens"],
) -> Callable[[], TurnRefereeHook] | None:
    enabled = bool(getattr(args, "referee_enabled", False))
    raw_model = cast(str | None, getattr(args, "referee_model", None))
    raw_base_url = cast(str | None, getattr(args, "referee_base_url", None))
    raw_api_key_env = cast(str | None, getattr(args, "referee_api_key_env", None))
    min_turns = getattr(args, "referee_min_turns", 10)
    min_tool_calls = getattr(args, "referee_min_tool_calls", 8)
    stall_window = getattr(args, "referee_stall_window", 6)
    confidence_threshold = getattr(args, "referee_confidence_threshold", 80)

    # Validate bounds unconditionally so malformed referee flags fail fast even
    # when --referee-enabled is omitted.
    policy = RefereeConfig(
        enabled=enabled,
        min_turns=min_turns,
        min_tool_calls=min_tool_calls,
        stall_window=stall_window,
        confidence_threshold=confidence_threshold,
        gate1_only=(raw_model is None),
    )

    if not enabled:
        if raw_model is not None:
            raise ValueError("--referee-model requires --referee-enabled")
        if raw_base_url is not None:
            raise ValueError("--referee-base-url requires --referee-enabled")
        if raw_api_key_env is not None:
            raise ValueError("--referee-api-key-env requires --referee-enabled")
        return None

    referee_client: ChatClient | None = None
    if raw_model is not None:
        referee_model = raw_model.strip()
        if not referee_model:
            raise ValueError("--referee-model must not be empty")
        if (
            referee_model not in prices
            and referee_model not in free
            and not referee_model.endswith(":free")
        ):
            raise ValueError(
                f"no verified --price ceiling for paid referee model {referee_model!r}"
            )
        if raw_base_url is not None:
            referee_base_url = raw_base_url.strip()
            if not referee_base_url:
                raise ValueError("--referee-base-url must not be empty")
        else:
            referee_base_url = llm_url
        if raw_api_key_env is not None:
            referee_api_key_env: str | None = raw_api_key_env.strip()
            if not referee_api_key_env:
                raise ValueError("--referee-api-key-env must not be empty")
        else:
            referee_origin = urlsplit(referee_base_url)
            main_origin = urlsplit(llm_url)
            if (
                raw_base_url is not None
                and api_key_env
                and (referee_origin.scheme.lower(), referee_origin.netloc.lower())
                != (main_origin.scheme.lower(), main_origin.netloc.lower())
            ):
                raise ValueError(
                    "--referee-api-key-env is required when --referee-base-url uses a different origin from --llm-url"
                )
            referee_api_key_env = api_key_env
        referee_client = OpenAICompatibleLLMClient(
            referee_base_url,
            referee_model,
            api_key_env=referee_api_key_env,
            pricing=prices.get(referee_model),
            is_free_route=referee_model in free,
            timeout_s=30.0,
            max_tokens=min(512, max_tokens),
            max_tokens_field=max_tokens_field,
        )
    else:
        if raw_base_url is not None:
            raise ValueError("--referee-base-url requires --referee-model")
        if raw_api_key_env is not None:
            raise ValueError("--referee-api-key-env requires --referee-model")

    directions_by_problem: dict[str, MetricDirection] = {}
    for task in tasks:
        pid = task.problem.problem_id
        direction = task.problem.verifier.direction
        existing = directions_by_problem.get(pid)
        if existing is not None and existing is not direction:
            raise ValueError(f"conflicting verifier directions for problem {pid!r}")
        directions_by_problem[pid] = direction
    default_direction = tasks[0].problem.verifier.direction if tasks else MetricDirection.MINIMIZE
    return make_two_gate_referee_factory(
        policy,
        llm_client=referee_client,
        direction=default_direction,
        directions_by_problem=directions_by_problem,
    )


def config_from_args(args: argparse.Namespace) -> FleetConfig:
    models = cast(list[str], args.model)
    prices = parse_price_table(cast(list[str], args.price))
    free = set(cast(list[str], args.free_model))
    for model in models:
        if model not in prices and model not in free and not model.endswith(":free"):
            raise ValueError(f"no verified --price ceiling for paid model {model!r}")
    gate = _make_gate(args)
    tasks: list[FleetTask] = []
    for path in cast(list[Path], args.problem):
        problem = _load_problem(path)
        if args.repo_path or args.repo_url:
            source = RepoSource(repo_path=args.repo_path, repo_url=args.repo_url)
        else:
            source = RepoSource.from_problem(problem)
        task_gate = gate
        if problem.problem_id in FP2_IDS and task_gate.mirror is None and args.repo_path:
            task_gate = replace(task_gate, mirror=Path(args.repo_path))
        tasks.append(FleetTask(problem=problem, source=source, gate=task_gate))
    llm_url = str(args.llm_url)
    api_key_env = str(args.api_key_env) if args.api_key_env else None
    max_tokens = int(args.max_tokens)
    max_tokens_field = cast(
        Literal["auto", "max_tokens", "max_completion_tokens"],
        getattr(args, "max_tokens_field", "auto") or "auto",
    )
    if max_tokens_field not in MAX_TOKENS_FIELD_CHOICES:
        raise ValueError(f"invalid --max-tokens-field {max_tokens_field!r}")

    def llm_factory(index: int) -> ChatClient:
        model = models[index % len(models)]
        return OpenAICompatibleLLMClient(
            llm_url,
            model,
            api_key_env=api_key_env,
            pricing=prices.get(model),
            is_free_route=model in free,
            max_tokens=max_tokens,
            max_tokens_field=max_tokens_field,
        )

    token_env = str(args.worker_token_env)
    board, share_summary = _board_from_args(args)
    floor_name = cast(str | None, getattr(args, "evidence_floor", None))
    if floor_name is not None and floor_name not in EVIDENCE_FLOOR_CHOICES:
        raise ValueError(f"invalid --evidence-floor {floor_name!r}")
    run_id = args.run_id or datetime.now(UTC).strftime(
        "fleet-%Y%m%dt%H%M%Sz" if board is not None else "fleet-%Y%m%dT%H%M%SZ"
    )
    extra: dict[str, Any] = {
        key: getattr(args, key)
        for key in ("handoff", "min_delta", "noise_floor_ratio", "min_witness_replicates")
        if getattr(args, key, None) is not None
    }
    if board is not None:
        if share_summary:
            extra.setdefault("handoff", "code+summary")
        extra["board"] = board
        extra["share_frontier_summary"] = share_summary
    if floor_name is not None:
        extra["evidence_floor"] = EVIDENCE_FLOOR_CHOICES[floor_name]
    profile_summary = _load_profile_summary(args)
    witness_screen = _witness_screen_from_args(args)
    referee_hook_factory = _referee_hook_factory_from_args(
        args,
        tasks=tasks,
        llm_url=llm_url,
        api_key_env=api_key_env,
        prices=prices,
        free=free,
        max_tokens=max_tokens,
        max_tokens_field=max_tokens_field,
    )
    return FleetConfig(
        tasks=tuple(tasks),
        worker_urls=tuple(cast(list[str], args.worker)),
        llm_factory=llm_factory,
        ledger_root=Path(args.ledger),
        concurrency=int(args.concurrency),
        launch_stagger_s=float(args.launch_stagger_s),
        episodes=None if args.daemon else int(args.episodes),
        daemon=bool(args.daemon),
        max_budget_usd=float(args.max_budget_usd),
        limits=AgentLimits(
            max_turns=int(args.max_turns),
            harness_profile=args.harness_profile,
            baseline_metric=args.baseline_metric,
            noise_floor_pct=args.noise_floor_pct,
            profile_summary=profile_summary,
            tool_output_bytes=args.tool_output_bytes,
            exec_timeout_s=int(args.exec_timeout_s),
            bench_timeout_s=args.bench_timeout_s,
            per_run_budget_usd=float(args.per_run_budget_usd),
        ),
        shape=VMShape(
            vcpus=int(args.vcpus), mem_mib=int(args.mem_mib), work_mib=int(args.work_mib)
        ),
        worker_token=os.environ.get(token_env) or None,
        allow_same_node_witness=bool(args.allow_same_node_witness),
        witness_host=",".join(args.witness_host) if args.witness_host else None,
        async_witness=args.async_witness,
        witness_queue_max=args.witness_queue_max,
        witness_concurrency=args.witness_concurrency,
        witness_drain_s=args.witness_drain_s,
        witness_shape=VMShape(
            vcpus=args.vcpus if args.witness_vcpus is None else args.witness_vcpus,
            mem_mib=args.mem_mib if args.witness_mem_mib is None else args.witness_mem_mib,
            work_mib=args.work_mib if args.witness_work_mib is None else args.witness_work_mib,
        ),
        witness_screen=witness_screen,
        referee_hook_factory=referee_hook_factory,
        niche_archive=bool(getattr(args, "niche_archive", False)),
        niche_axis=cast(NicheAxis, getattr(args, "niche_axis", "path")),
        niche_max_niches=int(getattr(args, "niche_max_niches", 32)),
        niche_exploration_c=float(getattr(args, "niche_exploration_c", 1.414)),
        niche_archive_path=getattr(args, "niche_archive_path", None),
        journal_dir=args.journal_dir,
        status_path=args.status_path,
        telemetry_db=args.telemetry_db,
        run_id=run_id,
        tool_mode=cast(Literal["native", "json"], args.tool_mode),
        **extra,
    )


@contextlib.contextmanager
def _dispatch_signals(runner: FleetRunner) -> Generator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    # A handler can interrupt stop() itself while it holds a non-reentrant lock.
    def handle_signal(signum: int, frame: Any) -> None:
        try:  # noqa: SIM105 - keep the signal handler free of context managers
            os.write(writer, bytes([signum & 0xFF]))
        except OSError:
            pass

    # start() can raise after launching the thread. Only the claimant may close the reader.
    def claim_reader(claimant: str) -> int | None:
        nonlocal owner
        with reader_lock:
            previous_owner = owner
            owner = lifecycle.claim_reader(owner, claimant)
            return reader if previous_owner != owner else None

    def dispatch() -> None:
        reader = claim_reader("dispatcher")
        if reader is None:
            return
        try:
            received_signal = False
            while data := os.read(reader, 256):
                for signum in data:
                    if not signum:
                        return
                    runner.stop(f"signal {signum}", cancel_replays=received_signal)
                    received_signal = True
        finally:
            os.close(reader)

    candidate: threading.Thread | None = None
    reader_lock = threading.Lock()
    previous: dict[signal.Signals, Any] = {}
    reader, writer = os.pipe()
    owner = "none"
    try:
        os.set_blocking(writer, False)
        candidate = threading.Thread(target=dispatch, daemon=True, name="fleet-signals")
        candidate.start()
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, handle_signal)
        yield
    finally:
        try:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        finally:
            with contextlib.suppress(OSError):
                os.write(writer, b"\x00")
            # Closing the writer also delivers EOF if the pipe was full.
            with contextlib.suppress(OSError):
                os.close(writer)
            unclaimed = claim_reader("cleanup")
            if unclaimed is not None:
                with contextlib.suppress(OSError):
                    os.close(unclaimed)
            elif candidate is not None:
                candidate.join(timeout=1)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        config = config_from_args(args)
        runner = FleetRunner(config)
    except TransientPreflightError as exc:
        sys.stderr.write(f"error: {exc}; retry later\n")
        return 1
    except TimeoutError as exc:
        sys.stderr.write(f"error: {exc}; retry later\n")
        summary = FleetSummary(
            stop_reason=SNAPSHOT_LOCK_TIMEOUT_REASON,
            infrastructure_error=SNAPSHOT_LOCK_TIMEOUT_REASON,
        )
        sys.stdout.write(json.dumps(summary.to_dict(), sort_keys=True) + "\n")
        return 0
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    server = None
    if args.status_port is not None:
        status_token = os.environ.get(str(args.status_token_env)) or None
        try:
            server = runner.serve_status(
                str(args.status_host),
                int(args.status_port),
                auth_token=status_token,
                max_connections=int(args.status_max_connections),
            )
        except ValueError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
        sys.stderr.write(f"fleet status on http://{args.status_host}:{server.port}/api/state\n")
    try:
        with _dispatch_signals(runner):
            summary = runner.run()
    finally:
        if server is not None:
            server.stop()
    code = lifecycle.exit_code(summary.stop_reason, _JAIL_ERROR)
    if code:
        sys.stderr.write(f"error: {_JAIL_ERROR}\n")
        return code
    sys.stdout.write(json.dumps(summary.to_dict(), sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
