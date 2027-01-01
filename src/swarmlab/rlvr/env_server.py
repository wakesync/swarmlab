"""RLVR environment server bridging the Firecracker + Witness cluster into RL trainers.

``RLVREnvServer`` exposes a small HTTP/JSON environment API that any multi-turn
RL loop (``verl`` agent loops, ``prime-rl`` / ``verifiers`` environments, or a
custom GRPO driver) can call without importing SwarmLab:

- ``POST /env/reset`` ``{"task_id": str}``: allocates a live microVM session on
  the least-loaded healthy worker and returns ``env_id``, the system prompt,
  the initial observation (task prompt), the tool schemas, and ``max_turns``.
- ``POST /env/step`` ``{"env_id": str, "action": ...}``: executes one tool call
  inside the microVM and returns ``observation``, ``reward`` (always ``0.0``
  until scoring), ``done``, and ``info``. ``action`` may be
  ``{"tool": name, "args": {...}}``, an OpenAI ``tool_call`` object, or raw
  assistant text containing the JSON action protocol.
- ``POST /env/score`` ``{"env_id": str}``: snapshots the session ``git diff``,
  runs the patch guard and anti-vacuity gate, replays the patch on an
  independent fresh Witness microVM (``POST /v1/verify`` on another node),
  records attempt, receipt, trajectory, and transcript into the ledger, and
  returns the scalar verified reward plus the anti-vacuity audit.
- ``DELETE /env/{env_id}``: releases the microVM session.
- ``GET /env/health``: liveness plus pool health.

Capacity and exposure invariants:

- ``max_envs`` counts live *and* pending environments. A slot is reserved
  atomically under the server lock before any remote VM is allocated, and it
  is released only after the remote delete completes (or creation fails).
- The Witness runs on a worker daemon whose ``daemon_id`` differs from the
  session daemon. Both slots are reserved at reset, which returns ``503``
  when a pair is unavailable. ``allow_same_node_witness`` is a
  single-node debugging override capped at ``LIMITED`` without acceptance.
- /env/reset returns 422 for permanent task or mirror misconfiguration and 503 for
  transient preflight or capacity failures. It returns 429 when max_envs is reached.
- verifiers_rollout_adapter masks the failure of one environment as an untrainable
  sample: every 5xx, 429, and after a successful reset also 404, 409 and 410
  (environment gone, busy or closing). An unknown task (404 at reset), 400, 401,
  413 and 422 are caller errors and are re-raised.
- The first /env/score freezes the episode (done = True). Later /env/step calls
  return episode_done even across a 502 or 503 score retry.
- An environment is idle from the end of its last operation, not from its start.
- A step is not idempotent. If its reply is lost, the command has still run, and
  a client that sends the step again runs it again.
- A finished verification is kept on its environment until the ledger commits it.
  When the ledger stays unavailable, /env/score returns 503 and a retry publishes
  the same evidence under the same publication ID, without another Witness replay.
- ``trusted_witness_pubkeys`` is the operator's frozen signer allowlist (bare keys, or
  host or daemon ID to key). It implies ``require_signed_witness``, which in turn needs
  pins, and so does an ``evidence_floor`` of ``VERIFIED_ORACLE`` or above. All of this is
  checked before the port is bound. Every primary, failover and hostile reply must then be
  signed by a pinned key, and ledger history counts toward frontier credit only under the
  same pins. Keys seen in discovery are never added.
- One nonce registry covers all scores of a server. A nonce is claimed atomically and
  never evicted. When the registry is full, /env/score returns 503 before any Witness
  call, until the server is restarted. A score that finds it full midway also returns 503.
  It publishes nothing, and the Witness is not marked as failed.
- A non-loopback bind without an auth token is refused at construction, and
  concurrent HTTP connections are bounded (excess connections get ``503``).

The learning reward uses the fixed task baseline, not ledger order. Witness
errors are masked (null reward, trainable false). Order-dependent frontier
credit (``frontier_reward``, ``marginal_delta``, ``promoted``) is reported only
under ``info`` and is never a training signal.

:class:`RLVREnvClient` is the stdlib Python client, and
:func:`verifiers_rollout_adapter` is the drop-in rollout hook (see its
docstring for the exact ``verl`` / ``prime-rl`` integration).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from http.client import HTTPException, InvalidURL
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import MappingProxyType
from typing import IO, Literal, cast

from swarmlab.cluster.fleet_runner import FleetTask, NodePool, NodeState
from swarmlab.cluster.live_gate import (
    FP2_RUST_MIRROR_IDS,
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
    ModelInfo,
    ToolStep,
    Verdict,
    VerificationReceipt,
)
from swarmlab.contracts.ledger_db import PUBLICATION_LOCK_TIMEOUT_S, LedgerUnavailableError
from swarmlab.contracts.models import normalize_host_name
from swarmlab.core.rlvr_env import Env, transition
from swarmlab.core.rlvr_session import Lifecycle, Session
from swarmlab.harness.live_agent import (
    DEFAULT_EVIDENCE_FLOOR,
    TOOL_NAMES,
    AgentLimits,
    DiffResult,
    MicroVMToolbox,
    RemoteWorkerClient,
    SessionInfo,
    TrustedPubkeys,
    VMShape,
    WitnessReservation,
    WitnessTrace,
    WorkerError,
    WorkerProtocolError,
    build_live_attempt,
    build_live_system_prompt,
    build_live_task_prompt,
    find_sensitive_content,
    learning_reward,
    openai_tool_schemas,
    parse_json_action,
    record_live_attempt,
    verify_with_remote_witness,
)
from swarmlab.harness.scrub import scrub_text

__all__ = [
    "EnvSession",
    "RLVREnvClient",
    "RLVREnvError",
    "RLVREnvServer",
    "parse_env_action",
    "verifiers_rollout_adapter",
]

_LOG = logging.getLogger(__name__)
_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_ENV_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_STEP_CHARS = 16_000
_PUBKEY_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
_WITNESS_NAME_RE = re.compile(r"[0-9a-z._:%-]{1,253}", re.ASCII)
# One nonce per primary and per hostile replay, for the lifetime of one server.
_MAX_SEEN_NONCES = 1 << 20
# A verified score may still commit this long after a stop or close was requested.
_STOP_PUBLISH_GRACE_S = 5.0
# After a successful reset these mean that this one environment is gone, busy or closing.
_LOST_ENV_STATUSES = frozenset({404, 409, 410})


class RLVREnvError(RuntimeError):
    """Raised by the client (and internally by the server) on environment API failures."""

    def __init__(self, message: str, status: int = 500) -> None:
        super().__init__(message)
        self.status = status


def _scrub(text: str, limit: int = _STEP_CHARS) -> str:
    cleaned, _ = scrub_text(text)
    return cleaned if len(cleaned) <= limit else cleaned[:limit] + "...[truncated]"


def parse_env_action(action: object) -> tuple[str, dict[str, object]] | None:
    """Normalize a step action into ``(tool_name, args)``.

    Accepts ``{"tool", "args"}``, OpenAI ``{"function": {"name", "arguments"}}``
    tool calls, ``{"name", "arguments"}``, or a string with the JSON action protocol.
    """
    if isinstance(action, str):
        return parse_json_action(action)
    if not isinstance(action, dict):
        return None
    obj = cast(dict[str, object], action)
    function = obj.get("function")
    if isinstance(function, dict):
        obj = cast(dict[str, object], function)
    name = obj.get("tool", obj.get("name"))
    raw_args = obj.get("args", obj.get("arguments", {}))
    if isinstance(raw_args, str):
        try:
            parsed: object = json.loads(raw_args or "{}")
        except ValueError:
            return (name, {"__invalid_json__": raw_args[:2000]}) if isinstance(name, str) else None
        raw_args = parsed
    if not isinstance(name, str) or not isinstance(raw_args, dict):
        return None
    return name, cast(dict[str, object], raw_args)


def _pin_key(raw: object) -> str:
    key = raw.strip().lower() if isinstance(raw, str) else ""
    if not _PUBKEY_RE.fullmatch(key):
        raise ValueError("trusted_witness_pubkeys must contain 64-hex Ed25519 public keys")
    return key


def _freeze_witness_pins(pins: TrustedPubkeys | None) -> TrustedPubkeys | None:
    """Validate the operator's pins and copy them, so the caller cannot change them later."""
    if pins is None:
        return None
    # Emptiness is checked on the copy: an exhausted iterator is truthy.
    if not isinstance(pins, Mapping):
        keys = tuple(dict.fromkeys(_pin_key(raw) for raw in pins))
        if not keys:
            raise ValueError("trusted_witness_pubkeys must not be empty")
        return keys
    frozen: dict[str, str] = {}
    for raw_name, raw_key in cast(Mapping[object, object], pins).items():
        name = normalize_host_name(raw_name) if isinstance(raw_name, str) else ""
        if not _WITNESS_NAME_RE.fullmatch(name):
            raise ValueError("trusted_witness_pubkeys has a malformed witness host")
        if name in frozen:
            raise ValueError(f"trusted_witness_pubkeys names witness host {name!r} twice")
        frozen[name] = _pin_key(raw_key)
    if not frozen:
        raise ValueError("trusted_witness_pubkeys must not be empty")
    return MappingProxyType(frozen)


def _registry_full() -> RLVREnvError:
    return RLVREnvError("witness nonce registry full; restart the server", 503)


class _NonceRegistry(set[str]):
    """Nonces accepted by any score of one server. ``add`` claims a nonce exactly once.

    The envelope check looks a nonce up, verifies two signatures, then adds it. Two scores
    can both pass the lookup, so the claim itself refuses the second one. This needs no
    lock around the remote replay.

    A replayed nonce is a WorkerProtocolError, which makes that replay an ERROR. A full
    registry is this server's own limit. RLVREnvError is not a WorkerError, so it leaves
    ``verify_with_remote_witness`` without a receipt and without blaming the Witness.
    """

    def __init__(self, limit: int) -> None:
        super().__init__()
        self._limit = limit
        self._lock = threading.Lock()

    @property
    def full(self) -> bool:
        with self._lock:
            return len(self) >= self._limit

    def __contains__(self, nonce: object, /) -> bool:
        with self._lock:
            return super().__contains__(nonce)

    def add(self, nonce: str, /) -> None:
        with self._lock:
            # The lock is not reentrant, so ``in self`` and ``self.full`` would deadlock.
            if super().__contains__(nonce):
                raise WorkerProtocolError("witness request_nonce replayed")
            if len(self) >= self._limit:
                raise _registry_full()
            super().add(nonce)


def _mirror_generation(mirror: Path) -> tuple[tuple[int, int, int] | None, ...] | None:
    """Bounded invalidation hint, not a recursive inventory.

    Stamping the mirror, objects, objects/pack and packed-refs catches mirror
    replacement, pack/ref updates from fetch or gc, and new fan-out directories.
    Adding or pruning loose objects inside an existing objects/xx/ changes only
    that directory's mtime. A cached success may then miss a missing object,
    but base_sha is content-addressed and inspect() runs uncached on each patch.
    """
    stamps: list[tuple[int, int, int] | None] = []
    try:
        root = mirror / ".git" if (mirror / ".git").is_dir() else mirror
        for path in (mirror, root / "objects", root / "objects/pack", root / "packed-refs"):
            try:
                info = path.stat()
            except FileNotFoundError:
                if path == mirror:
                    return None
                stamps.append(None)
            else:
                stamps.append((info.st_dev, info.st_ino, info.st_mtime_ns))
    except OSError:
        return None  # Bypass cache; let the gate diagnose the mirror.
    return tuple(stamps)


@dataclass
class _PreflightEntry:
    consecutive_transients: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    generation: tuple[tuple[int, int, int] | None, ...] | None = None


@dataclass(eq=False)
class _Reservation:
    """One logical work/witness pair. All transitions hold the registry lock."""

    state: Session = field(default_factory=Session)
    protocol: Env = field(default_factory=Env)

    def advance(self, op: str) -> None:
        node = 0 if op in ("stop", "stopped") else 1
        self.state = Lifecycle().step(self.state, (op, node))
        if self.state.closing:
            # The only join of both reducers: close and stop fence the environment too.
            self.protocol = transition(self.protocol, "close", limit=0).post


@dataclass(frozen=True)
class _PendingScore:
    """Finished verification whose publication has not been confirmed yet."""

    publication_id: str
    attempt: Attempt
    receipt: VerificationReceipt
    trace: WitnessTrace
    steps: tuple[ToolStep, ...]


@dataclass
class EnvSession:
    env_id: str
    task: FleetTask
    node: NodeState
    session_id: str
    toolbox: MicroVMToolbox
    system_prompt: str
    task_prompt: str
    model: ModelInfo
    max_turns: int
    created: float = field(default_factory=time.monotonic)
    touched: float = field(default_factory=time.monotonic)
    finish_summary: str = ""
    steps: list[ToolStep] = field(default_factory=list[ToolStep])
    transcript: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    scored: dict[str, object] | None = None
    pending: _PendingScore | None = None
    witness: NodeState | None = None
    witness_binding: WitnessReservation = field(default_factory=WitnessReservation)
    reservation: _Reservation = field(default_factory=_Reservation)
    lock: threading.Lock = field(default_factory=threading.Lock)
    daemon_id: str = ""
    session_base_sha: str | None = None

    @property
    def protocol(self) -> Env:
        return self.reservation.protocol

    @property
    def closing(self) -> bool:
        return self.protocol.closing

    @property
    def turns(self) -> int:
        return self.protocol.turns

    def apply(self, op: str) -> bool:
        """Put one event to the reducer. Every caller holds the registry lock."""
        outcome = transition(self.protocol, op, limit=self.max_turns)
        self.reservation.protocol = outcome.post
        return outcome.accepted

    def advance(self, op: str) -> None:
        if not self.apply(op):
            raise RuntimeError(f"environment protocol refused {op}")


class RLVREnvServer:
    """Thread-safe HTTP environment server over a pool of Firecracker worker daemons."""

    def __init__(
        self,
        tasks: Mapping[str, FleetTask],
        pool: NodePool,
        ledger_root: Path,
        *,
        host: str = "127.0.0.1",
        port: int = 18940,
        limits: AgentLimits | None = None,
        shape: VMShape | None = None,
        auth_token: str | None = None,
        max_envs: int = 64,
        idle_ttl_s: float = 900.0,
        tool_mode: Literal["native", "json"] = "native",
        policy_model: ModelInfo | None = None,
        max_connections: int = 64,
        allow_same_node_witness: bool = False,
        witness_timeout_s: float = 30.0,
        witness_wait_deadline_s: float = 120.0,
        evidence_floor: EvidenceLevel = DEFAULT_EVIDENCE_FLOOR,
        publication_timeout_s: float = PUBLICATION_LOCK_TIMEOUT_S,
        trusted_witness_pubkeys: TrustedPubkeys | None = None,
        require_signed_witness: bool = False,
    ) -> None:
        if not tasks:
            raise ValueError("at least one task is required")
        if max_envs < 1:
            raise ValueError("max_envs must be >= 1")
        if pool.witness_hosts and allow_same_node_witness:
            raise ValueError("witness_host conflicts with allow_same_node_witness")
        pins = _freeze_witness_pins(trusted_witness_pubkeys)
        # Same rule as FleetConfig: oracle evidence is always signed, whatever the caller passed.
        if evidence_floor >= EvidenceLevel.VERIFIED_ORACLE:
            require_signed_witness = True
        if require_signed_witness and pins is None:
            raise ValueError("require_signed_witness needs pinned trusted_witness_pubkeys")
        self._trusted_witness_pubkeys = pins
        self._require_signed_witness = pins is not None
        self._seen_nonces = _NonceRegistry(_MAX_SEEN_NONCES)
        self._tasks = dict(tasks)
        self._pool = pool
        self._ledger_root = Path(ledger_root)
        self._limits = limits or AgentLimits()
        self._shape = shape or VMShape()
        self._token = require_safe_bind(host, auth_token, service="RLVR env server")
        self._max_envs = max_envs
        self._reservations: set[_Reservation] = set()
        self._allow_same_node_witness = allow_same_node_witness
        self._witness_timeout_s = witness_timeout_s
        # Overall bound on waiting for a busy dedicated lane at score time. On
        # expiry the score fails closed as ERROR and the env lock is released.
        self._witness_wait_deadline_s = witness_wait_deadline_s
        self._evidence_floor = evidence_floor
        self._publication_timeout_s = publication_timeout_s
        self._ttl = idle_ttl_s
        self._tool_mode: Literal["native", "json"] = tool_mode
        self._model = policy_model or ModelInfo(
            family="rlvr-policy", model_name="policy", inference_mode="local_gpu"
        )
        self._envs: dict[str, EnvSession] = {}
        self._lock = threading.Lock()
        self._preflights: dict[tuple[object, ...], _PreflightEntry] = {}
        self._server = _Reservation()
        self._stop = threading.Event()
        self._httpd = BoundedThreadingHTTPServer(
            (host, port), self._handler(), max_connections=max_connections
        )
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._reaper = threading.Thread(target=self._reap, daemon=True)

    # -- lifecycle --------------------------------------------------------

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        host = str(self._httpd.server_address[0])
        return f"http://{host}:{self.port}"

    def start(self) -> None:
        self._pool.refresh(force=True)
        self._thread.start()
        self._reaper.start()

    def stop(self) -> None:
        with self._lock:
            if not self._stopping:
                self._server.advance("stop")
                for slot in self._reservations:
                    slot.advance("stop")
                self._check_drained()
        self._pool.wake_waiters()
        self._stop.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)
        if self._reaper.is_alive():
            self._reaper.join(timeout=5)
        with self._lock:
            env_ids = list(self._envs)
        for env_id in env_ids:
            try:
                self.close(env_id)
            except RLVREnvError:
                continue

    def __enter__(self) -> RLVREnvServer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def _reap(self) -> None:
        while not self._stop.wait(min(30.0, max(0.5, self._ttl / 4))):
            self.reap_stale()

    def reap_stale(self) -> list[str]:
        """Close idle environments, rechecking freshness under the lock before each close."""
        now = time.monotonic()
        with self._lock:
            candidates = [
                e for e, s in self._envs.items() if s.closing or now - s.touched > self._ttl
            ]
        reaped: list[str] = []
        for env_id in candidates:
            try:
                if self._close(env_id, only_if_stale=True):
                    reaped.append(env_id)
            except RLVREnvError:
                continue
        return reaped

    # -- environment API --------------------------------------------------

    def _get(self, env_id: object) -> EnvSession:
        if not isinstance(env_id, str) or not _ENV_ID_RE.fullmatch(env_id):
            raise RLVREnvError("invalid env_id", 400)
        with self._lock:
            env = self._envs.get(env_id)
            if env is not None and env.closing:
                raise RLVREnvError("environment closing", 410)
        if env is None:
            raise RLVREnvError("unknown env_id", 404)
        return env

    @property
    def pending_envs(self) -> int:
        with self._lock:
            return self._pending

    @property
    def _pending(self) -> int:
        return len(self._reservations) - len(self._envs)

    @property
    def _stopping(self) -> bool:
        return self._server.state.status != "serving"

    def _check_drained(self) -> None:
        if not self._reservations and self._server.state.status == "stopping":
            self._server.advance("stopped")

    def _reserve_slot(self) -> _Reservation:
        with self._lock:
            if self._stopping:
                raise RLVREnvError("server stopping", 503)
            if len(self._envs) + self._pending >= self._max_envs:
                raise RLVREnvError("environment capacity exhausted", 429)
            slot = _Reservation()
            slot.advance("reset")
            self._reservations.add(slot)
            return slot

    def _release_slot(self, slot: _Reservation) -> None:
        with self._lock:
            try:
                if slot.state.phase in ("creating", "created"):
                    slot.advance("fail")
                elif slot.state.owner:
                    # A retryable score keeps its logical witness until retry or teardown.
                    if slot.state.phase == "scoring":
                        slot.advance("finish")
                    slot.advance("drain")
            finally:
                self._reservations.remove(slot)
                self._check_drained()

    def _preflight(self, task: FleetTask) -> None:
        gate, problem = task.gate, task.problem
        needs_fp2_mirror = problem.problem_id in FP2_RUST_MIRROR_IDS
        if not isinstance(gate, PatchGuardGate) or (
            gate.anti_vacuity is None and not needs_fp2_mirror
        ):
            return
        mirror = gate.mirror or Path(problem.repo_url)
        # Different policies and declared paths can require stronger tree checks.
        key = (mirror, problem.base_sha, gate.anti_vacuity, tuple(problem.allowed_paths))
        with self._lock:
            entry = self._preflights.setdefault(key, _PreflightEntry())
        # Serialize only identical checks, never hold the server lock over git I/O.
        with entry.lock:
            generation = _mirror_generation(mirror)
            if generation is not None and entry.generation == generation:
                return
            entry.generation = None
            try:
                task.preflight()
            except TransientPreflightError:
                entry.consecutive_transients += 1
                count = entry.consecutive_transients
                # Warn on the first failure and each doubling of the streak.
                if count & (count - 1) == 0:
                    tag = hashlib.sha256(repr(key).encode()).hexdigest()[:12]
                    _LOG.warning("transient preflight 503 key=%s consecutive=%d", tag, count)
                raise
            except ValueError:
                entry.consecutive_transients = 0
                raise
            entry.consecutive_transients = 0
            entry.generation = generation

    def reset(self, task_id: str) -> dict[str, object]:
        task = self._tasks.get(task_id)
        if task is None:
            raise RLVREnvError("unknown task_id", 404)
        try:
            self._preflight(task)
        except TransientPreflightError as exc:
            raise RLVREnvError(str(exc), 503) from None
        except ValueError as exc:
            raise RLVREnvError(str(exc), 422) from None
        slot = self._reserve_slot()
        registered = False
        pair: tuple[NodeState, NodeState | None] | None = None
        session: SessionInfo | None = None
        try:
            pair = self._pool.acquire_research(
                stopped=lambda: self._stopping,
                timeout_s=self._witness_timeout_s,
                allow_same_node_witness=self._allow_same_node_witness,
            )
            if pair is None:
                raise RLVREnvError("no worker and witness capacity", 503)
            node, witness = pair
            hosts = self._pool.witness_hosts
            candidates = (
                [witness or node]
                if not hosts
                else [
                    n
                    for n in self._pool.healthy_nodes()
                    if (n.node_name or "").strip().lower() in hosts
                ]
            )
            if self._stopping or any(
                n.health and n.health.verify_pins and self._shape.vcpus != 1 for n in candidates
            ):
                # Shutdown and shape rejection are not worker failures.
                pair = None
                self._pool.release(node)
                if witness is not None:
                    self._pool.release(witness, witness=True)
                if self._stopping:
                    raise RLVREnvError("server stopping", 503)
                raise RLVREnvError("pinned witness requires vcpus=1", 422)
            try:
                session = node.client.create_session(
                    task.source, task.problem.base_sha, self._shape
                )
            except WorkerError as exc:
                raise RLVREnvError(f"session allocation failed: {exc}", 502) from None
            with self._lock:
                slot.advance("create")
            env, payload = self._build_env(task_id, task, node, session)
            env.witness = witness
            with self._lock:
                # Daemonic HTTP handlers can outlive server_close().
                slot.advance("handoff")
                if not slot.state.owner:
                    raise RLVREnvError("server stopping", 503)
                env.reservation = slot
                self._envs[env.env_id] = env
                registered = True
            return payload
        finally:
            if not registered:
                try:
                    if pair is not None:
                        self._release_session(
                            pair[0], session.session_id if session else None, pair[1]
                        )
                finally:
                    self._release_slot(slot)

    def _release_session(
        self, node: NodeState, session_id: str | None, witness: NodeState | None
    ) -> bool:
        # Logical drain after a failed DELETE does not prove physical remote teardown.
        ok = False
        try:
            if session_id is not None:
                ok = node.client.delete_session(session_id)
        except WorkerError:
            return False
        finally:
            self._pool.release(node, failed=not ok)
            if witness is not None:
                self._pool.release(witness, witness=True)
        return ok

    def _build_env(
        self, task_id: str, task: FleetTask, node: NodeState, session: SessionInfo
    ) -> tuple[EnvSession, dict[str, object]]:
        env_id = uuid.uuid4().hex
        system_prompt = build_live_system_prompt(task.problem, tool_mode=self._tool_mode)
        task_prompt = build_live_task_prompt(task.problem)
        env = EnvSession(
            env_id=env_id,
            task=task,
            node=node,
            session_id=session.session_id,
            toolbox=MicroVMToolbox(
                node.client,
                session.session_id,
                max_observation_chars=self._limits.max_observation_chars,
                exec_timeout_s=self._limits.exec_timeout_s,
                max_write_bytes=self._limits.max_write_bytes,
            ),
            system_prompt=system_prompt,
            task_prompt=task_prompt,
            model=self._model,
            max_turns=self._limits.max_turns,
            daemon_id=session.daemon_id,
        )
        env.steps.append(
            ToolStep(
                step_index=0,
                tool_name="prompt",
                input_summary=_scrub(system_prompt + "\n\n" + task_prompt),
                output_summary="",
            )
        )
        payload: dict[str, object] = {
            "env_id": env_id,
            "task_id": task_id,
            "problem_id": task.problem.problem_id,
            "node": session.node,
            "boot_ms": session.boot_ms,
            "restored_from_snapshot": session.restored_from_snapshot,
            "system_prompt": system_prompt,
            "observation": task_prompt,
            "tools": openai_tool_schemas(),
            "tool_names": list(TOOL_NAMES),
            "max_turns": env.max_turns,
        }
        return env, payload

    def _advance(self, env: EnvSession, op: str) -> None:
        with self._lock:
            env.advance(op)

    @contextlib.contextmanager
    def _operation(self, env: EnvSession, op: str) -> Generator[str]:
        """Run a step or score. The caller has taken env.lock, this releases it.

        Yields the first remote call, or "" if none is needed. The idle time starts at the
        very end, also after an exception. A refused operation does not restart it.
        """
        begun = False
        try:
            with self._lock:
                if not env.apply(op):
                    raise RLVREnvError("environment closed", 410)
                begun = True
                if op == "score" and env.protocol.call and env.reservation.state.phase != "scoring":
                    env.reservation.advance("score")
                call = env.protocol.call
            yield call
        finally:
            with self._lock:
                env.apply("fail")  # Refused if the call has already ended with a result.
                if begun:
                    env.touched = time.monotonic()
            env.lock.release()
            # If shutdown timed out on this operation, finish its cleanup now.
            if self._stop.is_set():
                with contextlib.suppress(RLVREnvError):
                    self.close(env.env_id)

    def step(self, env_id: str, action: object) -> dict[str, object]:
        env = self._get(env_id)
        if not env.lock.acquire(timeout=1.0):
            raise RLVREnvError("environment busy", 409)
        with self._operation(env, "step") as call:
            if not call:
                return {
                    "observation": "episode is done; call /env/score",
                    "reward": 0.0,
                    "done": True,
                    "info": {"turn": env.turns, "error": "episode_done"},
                }
            finished = False
            parsed = parse_env_action(action)
            if parsed is None:
                observation = "error: no valid tool call; use one of " + ", ".join(TOOL_NAMES)
                info: dict[str, object] = {"error": "invalid_action"}
                ok, exit_code, duration = False, None, 0
                name, args = "invalid_action", {}
            else:
                name, args = parsed
                try:
                    result = env.toolbox.execute(name, args)
                except WorkerError as exc:
                    raise RLVREnvError(f"worker error: {exc}", 502) from None
                observation, ok = result.observation, result.ok
                exit_code, duration = result.exit_code, result.duration_ms
                info = {"tool": name, "ok": ok, "exit_code": exit_code}
                if result.finished:
                    finished = True
                    env.finish_summary = result.summary
                    info["finished"] = True
            self._advance(env, "step_finish" if finished else "step_ok")
            info["turn"] = env.turns
            env.steps.append(
                ToolStep(
                    step_index=len(env.steps),
                    tool_name=name if name in TOOL_NAMES else "unknown_tool",
                    input_summary=_scrub(json.dumps(args, sort_keys=True, default=str)),
                    output_summary=_scrub(observation),
                    exit_code=exit_code,
                    duration_ms=duration,
                )
            )
            env.transcript.append(
                {"turn": env.turns, "action": action, "observation": _scrub(observation)}
            )
            done = env.protocol.frozen
            if done and not finished:
                info["truncated"] = True
            return {"observation": observation, "reward": 0.0, "done": done, "info": info}

    def score(self, env_id: str) -> dict[str, object]:
        env = self._get(env_id)
        if not env.lock.acquire(timeout=5.0):
            raise RLVREnvError("environment busy", 409)
        with self._operation(env, "score") as call:
            if not call:
                return cast(dict[str, object], env.scored)
            if call == "publish":
                scored = self._publish_score(env, cast(_PendingScore, env.pending))
            else:
                scored = self._verify_score(env)
            scored["learning_reward"] = scored["reward"]
            scored["trainable"] = scored["reward"] is not None
            if env.witness is not None:
                self._pool.release(env.witness, failed=env.witness_binding.failed, witness=True)
                env.witness = None
            with self._lock:
                env.advance("commit" if env.protocol.call == "publish" else "diff_final")
                env.reservation.advance("finish")
                env.scored = scored
                env.pending = None
            return scored

    def _verify_score(self, env: EnvSession) -> dict[str, object]:
        try:
            diff = env.node.client.diff(env.session_id)
        except WorkerError as exc:
            if not isinstance(exc, WorkerProtocolError) and (
                exc.status is None or exc.status >= 500 or exc.status in (408, 409, 429)
            ):
                raise RLVREnvError("session diff unavailable; retry score", 502) from None
            return self._unverified_score(env, "worker_error", None, "session diff unavailable")
        env.session_base_sha = diff.base_sha
        try:
            # On retryable failure logical slots stay (1, 1); NodePool owns physical lane release.
            return self._score_diff(env, diff)
        finally:
            if self._pool.witness_hosts and env.witness is not None:
                self._pool.release(env.witness, failed=env.witness_binding.failed, witness=True)
                env.witness = None

    @staticmethod
    def _unverified_score(
        env: EnvSession, status: str, reward: float | None, reason: str
    ) -> dict[str, object]:
        return {
            "env_id": env.env_id,
            "reward": reward,
            "verdict": None,
            "status": status,
            "metric_value": None,
            "failure_reason": reason,
            "anti_vacuity": {"checked": False, "state": "not_run", "ok": None, "reason": reason},
        }

    def _score_diff(self, env: EnvSession, diff: DiffResult) -> dict[str, object]:
        problem = env.task.problem
        if diff.base_sha != problem.base_sha:
            return self._unverified_score(
                env, "worker_error", None, "session diff base does not match the pinned base"
            )
        if not diff.diff.strip():
            return self._unverified_score(env, "no_patch", 0.0, "empty diff")
        leak = find_sensitive_content(diff.diff)
        if leak is not None:
            return self._unverified_score(
                env,
                "sensitive_patch",
                -1.0,
                f"patch contains sensitive content ({leak}); not persisted",
            )
        attempt = build_live_attempt(
            problem,
            contributor_id=f"rlvr-{env.model.model_name}",
            model=env.model,
            hypothesis=env.finish_summary or f"rlvr episode after {env.turns} turns",
            diff=diff,
            metadata={
                "harness": "rlvr_env_server.v1",
                "env_id": env.env_id,
                "turns": str(env.turns),
                "session_node": env.node.node_id,
                "session_daemon_id": env.daemon_id,
            },
        )

        rejected: set[str] = set()
        deadline = time.monotonic() + self._witness_wait_deadline_s

        # Match wait_for_lane: stop/close yields ERROR, and acquisition stays
        # non-strict under RLVR's existing witness policy.
        def retry_witness(end: float) -> RemoteWorkerClient:
            assert env.witness is not None
            rejected.add(env.witness.url)
            self._pool.release(env.witness, witness=True, failed=True)
            env.witness = None
            remaining = min(deadline, end) - time.monotonic()
            if remaining > 0:
                env.witness = self._pool.acquire_witness(
                    env.node,
                    timeout_s=min(remaining, self._witness_timeout_s),
                    stopped=lambda: self._stopping or env.closing,
                    excluded=frozenset(rejected),
                )
            if env.witness is None:
                raise WorkerError("no alternate witness available")
            return witness_client()

        if len(self._pool.witness_hosts) > 1:
            env.witness_binding.retry = retry_witness

        def witness_client() -> RemoteWorkerClient:
            if self._pool.witness_hosts and env.witness is None:
                env.witness = self._pool.wait_for_lane(
                    env.node,
                    self._witness_timeout_s,
                    lambda: self._stopping or env.closing,
                    deadline_s=self._witness_wait_deadline_s,
                )
            if env.witness is not None:
                env.witness_binding.host = env.witness.reserved_host
                env.witness_binding.daemon_id = env.witness.reserved_daemon
                env.witness_binding.pubkey_hex = self._pool.pinned_witness_pubkey(
                    env.witness.reserved_daemon
                )
            return (env.witness or env.node).client

        if self._seen_nonces.full:
            raise _registry_full()
        self._advance(env, "diff_ok")
        receipt, trace = verify_with_remote_witness(
            problem,
            attempt,
            gate=env.task.gate,
            witness=witness_client,
            reservation=env.witness_binding,
            source=env.task.source,
            session_daemon_id=env.daemon_id,
            session_base_sha=diff.base_sha,
            session_host=env.node.node_name,
            allow_same_host_witness=self._pool.allow_same_host_witness,
            shape=self._shape,
            allow_same_node_witness=self._allow_same_node_witness,
            trusted_witness_pubkeys=self._trusted_witness_pubkeys,
            require_signed_witness=self._require_signed_witness,
            seen_nonces=self._seen_nonces,
        )
        steps = (
            *env.steps,
            ToolStep(
                step_index=len(env.steps),
                tool_name="witness.verify",
                input_summary="independent witness replay",
                output_summary=_scrub(
                    f"verdict={receipt.verdict.value} metric={receipt.metric_value} "
                    f"node={trace.node} reason={receipt.failure_reason}"
                ),
                duration_ms=max(0, int(trace.vm_wall_ms)),
            ),
        )
        # Kept before the first try, so every score retry publishes this same evidence.
        env.pending = _PendingScore(uuid.uuid4().hex, attempt, receipt, trace, steps)
        self._advance(env, "verified")
        return self._publish_score(env, env.pending)

    def _publish_score(self, env: EnvSession, pending: _PendingScore) -> dict[str, object]:
        problem = env.task.problem
        attempt, receipt, trace = pending.attempt, pending.receipt, pending.trace
        cancel_at: float | None = None

        def check() -> None:
            nonlocal cancel_at
            if not (self._stopping or env.closing):
                return
            now = time.monotonic()
            if cancel_at is None:
                cancel_at = now + _STOP_PUBLISH_GRACE_S
            if now >= cancel_at:
                raise RLVREnvError("environment closing; score not confirmed", 503)

        try:
            recorded = record_live_attempt(
                self._ledger_root,
                problem,
                attempt,
                receipt,
                pending.steps,
                env.system_prompt + "\n\n" + env.task_prompt,
                {
                    "env_id": env.env_id,
                    "turns": env.transcript,
                    "session_daemon_id": env.daemon_id,
                    **trace.metadata(),
                },
                evidence_floor=self._evidence_floor,
                publication_id=pending.publication_id,
                trusted_witness_pubkeys=self._trusted_witness_pubkeys,
                require_signed=self._require_signed_witness,
                timeout=self._publication_timeout_s,
                check=check,
            )
        except LedgerUnavailableError as exc:
            raise RLVREnvError(f"{exc.reason}; retry score", 503) from exc
        reward = learning_reward(problem, receipt, self._evidence_floor)
        gate_rejected = not trace.gate.ok
        vacuous = receipt.verdict is Verdict.REJECTED_VACUOUS
        if receipt.verdict is Verdict.ERROR:
            state = "not_run"
        elif gate_rejected:
            state = "rejected_static"
        elif trace.verifier_ran:
            state = "rejected_vacuous" if vacuous else "ok"
        else:
            # Transport or attestation failure: no verifier ran, nothing was checked.
            state = "not_run"
        return {
            "env_id": env.env_id,
            "reward": reward,
            # Order-dependent ledger bookkeeping. Never a training signal.
            "info": {
                "frontier_reward": recorded.reward_scalar,
                "marginal_delta": recorded.marginal_delta,
                "promoted": recorded.promoted,
            },
            "verdict": receipt.verdict.value,
            "status": "scored",
            "metric_value": receipt.metric_value,
            "metrics": dict(receipt.metrics),
            "evidence_level": int(receipt.evidence_level),
            "security_acceptance": receipt.security_acceptance,
            "attempt_id": attempt.attempt_id,
            "receipt_id": receipt.receipt_id,
            "trajectory_id": recorded.trajectory.trajectory_id if recorded.trajectory else None,
            "witness_node": trace.node,
            "witness_daemon_id": trace.daemon_id,
            "witness_environment_digest": receipt.environment_digest,
            "session_node": env.node.node_id,
            "session_daemon_id": env.daemon_id,
            "failure_reason": receipt.failure_reason,
            "anti_vacuity": {
                "checked": state != "not_run",
                "state": state,
                "ok": None if state == "not_run" else state == "ok",
                "gate_ok": trace.gate.ok,
                "gate_verdict": trace.gate.verdict.value if trace.gate.verdict else None,
                "patch_guard_rejected": gate_rejected
                and trace.gate.verdict is Verdict.REJECTED_HOSTILE,
                "vacuous": vacuous,
                "hostile_runs": trace.hostile_runs,
                "touched_paths": list(trace.gate.touched_paths),
                "reason": receipt.failure_reason if (gate_rejected or vacuous) else None,
            },
        }

    def close(self, env_id: str) -> dict[str, object]:
        ok = self._close(env_id, only_if_stale=False)
        return {"ok": True, "env_id": env_id, "session_released": ok}

    def _close(self, env_id: str, *, only_if_stale: bool) -> bool:
        """Delete the remote session while the capacity slot stays reserved.

        The env leaves ``_envs`` only after it is marked closing; its reservation
        stays in ``_reservations`` until the remote delete attempt finishes, so
        a concurrent reset can never overshoot ``max_envs`` during cleanup.
        """
        with self._lock:
            env = self._envs.get(env_id)
            if env is None:
                if only_if_stale:
                    return False
                raise RLVREnvError("unknown env_id", 404)
            if not only_if_stale and not env.closing:
                env.reservation.advance("close")
        if not only_if_stale:
            # A scorer may hold env.lock while waiting for the witness lane.
            self._pool.wake_waiters()
        if not env.lock.acquire(timeout=0.0 if only_if_stale else 1.0):
            if only_if_stale:
                return False
            raise RLVREnvError("environment busy; retry close", 409)
        try:
            with self._lock:
                if self._envs.get(env_id) is not env:
                    return False
                if time.monotonic() - env.touched > self._ttl:
                    env.apply("tick")
                if not env.apply("drain"):
                    # Still open, so this is the reaper. A close or stop marks it closing first.
                    if not env.apply("reap"):
                        return False
                    env.reservation.advance("close")
                del self._envs[env_id]
            ok = False
            try:
                ok = self._release_session(env.node, env.session_id, env.witness)
                return ok
            finally:
                with self._lock:
                    env.apply("deleted" if ok else "fail")
                self._release_slot(env.reservation)
        finally:
            env.lock.release()

    def health(self) -> dict[str, object]:
        with self._lock:
            active = len(self._envs)
            pending = self._pending
        return {
            "ok": True,
            "active_envs": active,
            "pending_envs": pending,
            "max_envs": self._max_envs,
            "tasks": sorted(self._tasks),
            "nodes": [
                {
                    "url": n.url,
                    "healthy": n.healthy,
                    "inflight": n.inflight,
                    "daemon_id": n.daemon_id,
                    "alias_of": n.alias_of,
                }
                for n in self._pool.nodes
            ],
        }

    # -- HTTP -------------------------------------------------------------

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 60

            def log_message(self, format: str, *args: object) -> None:
                return

            def _reply(self, code: int, payload: Mapping[str, object]) -> None:
                data = json.dumps(payload, allow_nan=False, default=str).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self) -> dict[str, object]:
                if self.headers.get("Transfer-Encoding"):
                    raise RLVREnvError("chunked bodies are not supported", 400)
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    raise RLVREnvError("invalid Content-Length", 400) from None
                if not 0 <= size <= _MAX_REQUEST_BYTES:
                    raise RLVREnvError("request too large", 413)
                raw = self.rfile.read(size) if size else b"{}"
                try:
                    obj: object = json.loads(raw.decode("utf-8") or "{}")
                except (UnicodeDecodeError, ValueError):
                    raise RLVREnvError("invalid JSON body", 400) from None
                if not isinstance(obj, dict):
                    raise RLVREnvError("body must be a JSON object", 400)
                return cast(dict[str, object], obj)

            def _authorized(self) -> bool:
                return bearer_ok(self.headers.get("Authorization"), owner._token)

            def _dispatch(self, method: str) -> None:
                path = self.path.split("?", 1)[0]
                try:
                    if not self._authorized():
                        raise RLVREnvError("unauthorized", 401)
                    if method == "GET" and path == "/env/health":
                        self._reply(200, owner.health())
                        return
                    if method == "POST" and path == "/env/reset":
                        task_id = self._body().get("task_id")
                        if not isinstance(task_id, str):
                            raise RLVREnvError("task_id must be a string", 400)
                        self._reply(200, owner.reset(task_id))
                        return
                    if method == "POST" and path == "/env/step":
                        body = self._body()
                        env_id = body.get("env_id")
                        self._reply(200, owner.step(cast(str, env_id), body.get("action")))
                        return
                    if method == "POST" and path == "/env/score":
                        env_id = self._body().get("env_id")
                        self._reply(200, owner.score(cast(str, env_id)))
                        return
                    match = re.fullmatch(r"/env/([0-9a-f]{32})", path)
                    if method == "DELETE" and match:
                        self._reply(200, owner.close(match.group(1)))
                        return
                    raise RLVREnvError("not found", 404)
                except RLVREnvError as exc:
                    self._reply(exc.status, {"error": str(exc)})
                except Exception as exc:
                    self._reply(500, {"error": f"internal error: {type(exc).__name__}"})

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

            def do_DELETE(self) -> None:
                self._dispatch("DELETE")

        return Handler


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


class RLVREnvClient:
    """Stdlib client for :class:`RLVREnvServer` (usable from any trainer process)."""

    def __init__(self, base_url: str, *, token: str | None = None, timeout_s: float = 900.0):
        url = base_url.strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an http:// or https:// URL")
        self._url = url
        self._token = token
        self._timeout = timeout_s
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def __repr__(self) -> str:
        return f"RLVREnvClient({self._url!r}, token={'set' if self._token else 'unset'})"

    def _call(
        self, method: str, path: str, payload: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        headers = {"Accept": "application/json"}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        request = urllib.request.Request(
            self._url + path, data=data, headers=headers, method=method
        )
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                raw = cast(IO[bytes], response).read(_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read(4096).decode("utf-8", errors="replace")
            except (OSError, HTTPException) as error:
                raise RLVREnvError(
                    f"incomplete error body: {type(error).__name__}", exc.code
                ) from None
            finally:
                exc.close()
            message = body
            with contextlib.suppress(ValueError):
                parsed: object = json.loads(body)
                if isinstance(parsed, dict):
                    error = cast(dict[str, object], parsed).get("error")
                    message = error if isinstance(error, str) else body
            raise RLVREnvError(_scrub(message, 300), exc.code) from None
        except InvalidURL:
            raise
        except (OSError, HTTPException) as exc:
            raise RLVREnvError(f"env server unreachable: {type(exc).__name__}", 503) from None
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise RLVREnvError("env server response too large", 502)
        try:
            obj: object = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise RLVREnvError("env server returned invalid JSON", 502) from None
        if not isinstance(obj, dict):
            raise RLVREnvError("env server returned a non-object", 502)
        return cast(dict[str, object], obj)

    def health(self) -> dict[str, object]:
        return self._call("GET", "/env/health")

    def reset(self, task_id: str) -> dict[str, object]:
        return self._call("POST", "/env/reset", {"task_id": task_id})

    def step(self, env_id: str, action: object) -> dict[str, object]:
        return self._call("POST", "/env/step", {"env_id": env_id, "action": action})

    def score(self, env_id: str) -> dict[str, object]:
        return self._call("POST", "/env/score", {"env_id": env_id})

    def close(self, env_id: str) -> dict[str, object]:
        return self._call("DELETE", f"/env/{env_id}")


def _tool_call_id(call: object) -> str | None:
    if not isinstance(call, dict):
        return None
    call_id = cast(dict[str, object], call).get("id")
    return call_id if isinstance(call_id, str) else None


type PolicyFn = Callable[[Sequence[Mapping[str, object]]], object]


def verifiers_rollout_adapter(
    client: RLVREnvClient,
    task_id: str,
    policy: PolicyFn,
    *,
    max_turns: int | None = None,
) -> dict[str, object]:
    """Run one full verified multi-turn rollout and return a trainer-ready record.

    ``policy(messages)`` returns either assistant text (JSON action protocol)
    or an assistant message dict (``{"role": "assistant", "content": ...,
    "tool_calls": [...]}``). The return value has ``prompt``, ``completion``
    (OpenAI chat messages), ``env_id`` (null when no environment was allocated),
    ``reward`` (null on infrastructure failures),
    ``trainable`` (drop the sample when false), and ``info``
    (the full ``/env/score`` payload including the anti-vacuity audit).
    A full server and a lost, busy or closing environment give an untrainable
    record, so one rollout cannot abort a batch. Caller errors are raised.

    Exact integration hook (no ML dependency inside SwarmLab)::

        from swarmlab.rlvr import RLVREnvClient, verifiers_rollout_adapter
        env = RLVREnvClient("http://coordinator:18940")

        # prime-rl / verifiers: MultiTurnEnv.rollout override
        async def rollout(self, client, model, prompt, answer, task, info, **kw):
            def policy(msgs):
                r = client.chat.completions.create(model=model, messages=msgs, tools=TOOLS)
                return r.choices[0].message.model_dump()
            out = await asyncio.to_thread(verifiers_rollout_adapter, env, task, policy)
            return out["completion"], {"reward": out["reward"], **out["info"]}

        # verl: only write out["reward"] into reward_tensor when out["trainable"]
    """
    env_id: str | None = None
    prompt: list[dict[str, object]] = []
    completion: list[dict[str, object]] = []
    try:
        reset = client.reset(task_id)
        env_id = cast(str, reset["env_id"])
        limit = max_turns or cast(int, reset.get("max_turns", 24))
        prompt = [
            {"role": "system", "content": cast(str, reset["system_prompt"])},
            {"role": "user", "content": cast(str, reset["observation"])},
        ]
        for _ in range(limit):
            reply = policy([*prompt, *completion])
            message: dict[str, object]
            if isinstance(reply, dict):
                message = dict(cast(dict[str, object], reply))
                message.setdefault("role", "assistant")
            else:
                message = {"role": "assistant", "content": str(reply)}
            completion.append(message)
            raw_calls = message.get("tool_calls")
            calls: list[object] = (
                list(cast(list[object], raw_calls)) if isinstance(raw_calls, list) else []
            )
            actions: list[tuple[str | None, object]] = []
            for call in calls:
                actions.append((_tool_call_id(call), call))
            if not actions:
                actions = [(None, message.get("content") or "")]
            done = False
            observations: list[str] = []
            for call_id, action in actions:
                result = client.step(env_id, action)
                observation = cast(str, result.get("observation", ""))
                if call_id is not None:
                    completion.append(
                        {"role": "tool", "tool_call_id": call_id, "content": observation}
                    )
                else:
                    observations.append(observation)
                done = bool(result.get("done"))
                if done:
                    break
            if observations:
                completion.append({"role": "user", "content": "\n\n".join(observations)})
            if done:
                break
        scored = client.score(env_id)
    except RLVREnvError as exc:
        lost = env_id is not None and exc.status in _LOST_ENV_STATUSES
        if exc.status < 500 and exc.status != 429 and not lost:
            raise
        scored = {
            "error": _scrub(str(exc)),
            "status": exc.status,
            "trainable": False,
            "reward": None,
        }
    finally:
        if env_id is not None:
            with contextlib.suppress(RLVREnvError):
                client.close(env_id)
    reward = scored.get("reward")
    return {
        "task_id": task_id,
        "env_id": env_id,
        "prompt": prompt,
        "completion": completion,
        "reward": reward,
        "trainable": scored.get("trainable", reward is not None),
        "info": scored,
    }
