"""Per-episode inference gateway slot leases and deterministic turn keys (audit C-04).

When fleet inference is routed through :class:`~swarmlab.cluster.inference_gateway.
InferenceGatewayServer`, every concurrent episode needs its own gateway slot so
agents never share one slot's wall clock or token budget. This module provides:

- :func:`derive_turn_key`: a deterministic, domain-separated 64-hex
  ``X-SwarmLab-Turn-Key`` for one ``(run_id, runner nonce, episode_id, turn)``.
  The nonce is random per pool, so two runners that reuse a ``run_id`` never
  share keys. Within one runner a retried turn sends the same key, so the
  gateway can replay a cached reply, or answer ``425`` while the original is
  still in flight. If the original failed, the retry can call upstream again.
- :class:`GatewaySlotPool`: host-side lease bookkeeping. ``acquire`` gives one
  episode exclusive use of one gateway slot (across every pool in the process
  that shares the authority) and re-arms its deadline and token
  counters through the host-only ``reset_slot_budget``. ``release`` is
  idempotent, non-blocking and never raises, so it is safe on every exit path.
  Every send attempt pins its lease; a lease released mid-attempt is closed at
  once but its slot stays reserved (busy) until the attempt finishes, and only
  then is the budget reset and the slot handed to the next episode.
- :class:`GatewayChatClient`: a :class:`~swarmlab.harness.live_agent.ChatClient`
  that sends the lease's slot token and per-turn headers. The turn index only
  advances after a successful completion, so a retry after a failure reuses
  the key. It refuses to start an attempt once its lease is released.

The slot token is stable across episodes on the same slot (it is cached by the
pool), which keeps the gateway replay identity intact across episode resets.
Direct-endpoint fleets do not use any of this.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import math
import re
import secrets
import threading
import time
import weakref
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Protocol, cast

from swarmlab.core.gateway_lease import Slot, transition
from swarmlab.harness.live_agent import (
    BudgetMeter,
    ChatClient,
    ChatCompletion,
    LLMClientError,
    ModelInfo,
    ModelPricing,
    OpenAICompatibleLLMClient,
    note_uncertain_attempt,
    observe_judge_call,
    supports_reasoning_effort,
    supports_session_affinity,
    supports_temperature,
)

__all__ = [
    "ATTEMPT_ID_HEADER",
    "DEADLINE_HEADER",
    "TOKEN_BUDGET_HEADER",
    "TURN_KEY_HEADER",
    "GatewayChatClient",
    "GatewayLeaseError",
    "GatewayRoute",
    "GatewaySlotAuthority",
    "GatewaySlotBusyError",
    "GatewaySlotLease",
    "GatewaySlotPool",
    "derive_turn_key",
    "openai_gateway_client_factory",
]

TURN_KEY_HEADER = "X-SwarmLab-Turn-Key"
ATTEMPT_ID_HEADER = "X-SwarmLab-Attempt-Id"
DEADLINE_HEADER = "X-SwarmLab-Deadline-Seconds"
TOKEN_BUDGET_HEADER = "X-SwarmLab-Token-Budget"

_TURN_KEY_DOMAIN = "swarmlab-turn-key/v2"
_SLOT_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_MAX_ATTEMPT_LABEL = 128
_NONCE_RE = re.compile(r"[0-9a-f]{32}")
# The gateway's own refusal of an expired slot deadline (inference_gateway.py
# answers 504 with error "attempt_deadline_exceeded" before any upstream call),
# as rendered by OpenAICompatibleLLMClient. Retrying it can only fail again.
_DEADLINE_EXPIRED = "HTTP 504: attempt_deadline_exceeded"


class GatewayLeaseError(RuntimeError):
    """A gateway slot could not be leased (already leased, invalid id, or reset failed)."""


class GatewaySlotBusyError(GatewayLeaseError):
    """The slot is held (or still draining) by another lease: ordinary contention."""


def _check_identifier(name: str, value: object) -> str:
    """Require a non-empty ``str`` of Unicode scalar values (no surrogate code points).

    JSON with ``ensure_ascii`` renders a non-BMP character and its explicit
    surrogate pair identically, so surrogates are rejected before hashing.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError(f"{name} must not contain surrogate code points")
    return value


def derive_turn_key(run_id: str, episode_id: str, turn: int, *, nonce: str) -> str:
    """Deterministic 64-hex turn key for one episode turn of one runner.

    The key is a SHA-256 over a canonical JSON array with a version domain, so
    distinct ``(run_id, nonce, episode_id, turn)`` tuples never collide by
    string concatenation and the same tuple always yields the same key.
    ``nonce`` is the 32-hex per-runner value from :class:`GatewaySlotPool`; it
    keeps two runners apart even when they reuse ``run_id``.
    """
    # Runtime checks on caller input that the annotations cannot enforce.
    _check_identifier("run_id", cast(object, run_id))
    _check_identifier("episode_id", cast(object, episode_id))
    raw_nonce = cast(object, nonce)
    raw_turn = cast(object, turn)
    if not isinstance(raw_nonce, str) or not _NONCE_RE.fullmatch(raw_nonce):
        raise ValueError("nonce must be 32 lowercase hex characters")
    if not isinstance(raw_turn, int) or isinstance(raw_turn, bool) or raw_turn < 0:
        raise ValueError("turn must be a non-negative integer")
    material = json.dumps(
        [_TURN_KEY_DOMAIN, run_id, nonce, episode_id, turn],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(material.encode("ascii")).hexdigest()


class GatewaySlotAuthority(Protocol):
    """Host-side slot control. :class:`InferenceGatewayServer` satisfies this."""

    def issue_slot_token(self, slot_id: str, *, token: str | None = None) -> str: ...

    def slot_token(self, slot_id: str) -> str: ...

    def reset_slot_budget(self, slot_id: str) -> None: ...


@dataclass(frozen=True)
class GatewaySlotLease:
    """Exclusive use of one gateway slot by one episode."""

    slot_id: str
    run_id: str
    episode_id: str
    generation: int
    token: str = field(repr=False)
    deadline_s: float | None = None
    token_budget: int | None = None
    nonce: str = field(default="", repr=False)

    def turn_key(self, turn: int) -> str:
        return derive_turn_key(self.run_id, self.episode_id, turn, nonce=self.nonce)

    def headers(self, turn: int) -> dict[str, str]:
        """Non-credential request headers for one turn (the token goes in ``Authorization``)."""
        headers = {
            TURN_KEY_HEADER: self.turn_key(turn),
            ATTEMPT_ID_HEADER: self.episode_id[:_MAX_ATTEMPT_LABEL],
        }
        if self.deadline_s is not None:
            headers[DEADLINE_HEADER] = repr(float(self.deadline_s))
        if self.token_budget is not None:
            headers[TOKEN_BUDGET_HEADER] = str(self.token_budget)
        return headers


type MakeClient = Callable[[str, Mapping[str, str]], ChatClient]


def _validate_limits(slots: object, attempts: object) -> None:
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (slots, attempts)):
        raise ValueError("slot and attempt limits must be positive integers")


@dataclass(frozen=True)
class GatewayRoute:
    """Fleet configuration for gateway-backed inference.

    ``client_factory(episode_index, slot_token, headers)`` builds one client for
    one request. It must send ``slot_token`` as the bearer credential and every
    entry of ``headers`` unchanged.
    """

    authority: GatewaySlotAuthority
    client_factory: Callable[[int, str, Mapping[str, str]], ChatClient]
    slot_prefix: str = "fleet-"
    deadline_s: float | None = None
    token_budget: int | None = None
    turn_retries: int = 1
    retry_backoff_s: float = 1.0

    max_slots: int = 65536
    max_attempts_per_slot: int = 1024

    def __post_init__(self) -> None:
        _validate_limits(self.max_slots, self.max_attempts_per_slot)
        if not 0 <= self.turn_retries <= 5:
            raise ValueError("turn_retries must be between 0 and 5")
        if not math.isfinite(self.retry_backoff_s) or not 0 <= self.retry_backoff_s <= 60:
            raise ValueError("retry_backoff_s must be between 0 and 60")
        if not re.fullmatch(r"[A-Za-z0-9._-]{0,32}", self.slot_prefix):
            raise ValueError("slot_prefix must be at most 32 of [A-Za-z0-9._-]")
        if self.deadline_s is not None and (
            not math.isfinite(self.deadline_s) or self.deadline_s <= 0
        ):
            raise ValueError("deadline_s must be finite and positive")
        if self.token_budget is not None and self.token_budget < 1:
            raise ValueError("token_budget must be positive")


def openai_gateway_client_factory(
    base_url: str | Callable[[], str],
    models: Sequence[str],
    *,
    pricing: Mapping[str, ModelPricing] | None = None,
    free_models: frozenset[str] = frozenset(),
    max_tokens: int = 4096,
    timeout_s: float = 180.0,
) -> Callable[[int, str, Mapping[str, str]], ChatClient]:
    """``GatewayRoute.client_factory`` for OpenAI-compatible clients behind the gateway.

    Rotates ``models`` by episode index like the direct-endpoint fleet. The slot
    token is the bearer credential; per-turn headers ride as extra headers.
    ``base_url`` may be a callable so a gateway bound to port 0 resolves its
    address after it starts.
    """
    if not models:
        raise ValueError("at least one model is required")
    prices = dict(pricing or {})
    model_list = tuple(models)

    def factory(index: int, token: str, headers: Mapping[str, str]) -> ChatClient:
        model = model_list[index % len(model_list)]
        return OpenAICompatibleLLMClient(
            base_url() if callable(base_url) else base_url,
            model,
            api_key=token,
            pricing=prices.get(model),
            is_free_route=model in free_models,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            extra_headers=headers,
        )

    return factory


# Process-wide slot claims per authority object, so two pools (for example two
# FleetRunners) on one gateway can never hold the same slot at once. Keyed by
# id(authority); each entry also holds the authority, so its id cannot be reused
# while any claim exists. Values map slot_id to the owning pool's private owner
# object, compared by identity (never by nonce, which a caller may reuse).
_CLAIMS_LOCK = threading.Lock()
_CLAIMS: dict[int, tuple[object, dict[str, object]]] = {}
# Claims of collected pools. The GC finalizer may run on any thread, including
# one that already holds _CLAIMS_LOCK, so it only appends here (deque.append is
# atomic and takes no lock). _claim and _unclaim drain it under the lock.
_PENDING_UNCLAIMS: collections.deque[tuple[int, object]] = collections.deque()


def _enqueue_unclaim(key: int, owner: object) -> None:
    """``weakref.finalize`` callback: never takes a lock."""
    _PENDING_UNCLAIMS.append((key, owner))


def _unclaim_locked(key: int, owner: object, slot_id: str | None) -> None:
    entry = _CLAIMS.get(key)
    if entry is None:
        return
    slots = entry[1]
    for slot in [slot_id] if slot_id is not None else list(slots):
        if slots.get(slot) is owner:
            del slots[slot]
    if not slots:
        del _CLAIMS[key]


def _drain_pending_locked() -> None:
    while True:
        try:
            key, owner = _PENDING_UNCLAIMS.popleft()
        except IndexError:
            return
        _unclaim_locked(key, owner, None)


def _claim(authority: object, slot_id: str, owner: object) -> bool:
    with _CLAIMS_LOCK:
        _drain_pending_locked()
        _, slots = _CLAIMS.setdefault(id(authority), (authority, {}))
        return slots.setdefault(slot_id, owner) is owner


def _unclaim(key: int, owner: object, slot_id: str | None = None) -> None:
    """Drop ``owner``'s claim on ``slot_id`` (or all of its claims) for one authority."""
    with _CLAIMS_LOCK:
        _drain_pending_locked()
        _unclaim_locked(key, owner, slot_id)


@dataclass(eq=False)
class _SlotState:
    """One reserved slot: its lease, in-flight attempt pins and closing flag."""

    lease: GatewaySlotLease
    slot: Slot


class GatewaySlotPool:
    """Lease gateway slots to episodes, one active lease per slot.

    Exclusivity is per authority, not per pool: another pool on the same
    authority gets ``already leased`` for a slot this pool holds. Each pool
    draws a random 32-hex ``nonce`` that goes into every turn key, so replies
    the gateway cached for one runner never answer another runner's turns.
    Claim ownership uses a private per-pool object, separate from the nonce.

    Each send attempt runs inside :meth:`attempt`, which pins the lease. A
    release during a pinned attempt closes the lease at once (no new attempt
    can start) but keeps the slot reserved until the last pin drains; only then
    is the budget reset and the claim dropped. This closes the client-side
    release-before-send race. A request still on the wire after a client
    timeout is outside this pool and remains a gateway-side admission boundary.
    """

    def __init__(
        self,
        authority: GatewaySlotAuthority,
        *,
        run_id: str,
        slot_prefix: str = "fleet-",
        deadline_s: float | None = None,
        token_budget: int | None = None,
        mint_missing_tokens: bool = True,
        turn_retries: int = 1,
        retry_backoff_s: float = 1.0,
        nonce: str | None = None,
        max_slots: int = 65536,
        max_attempts_per_slot: int = 1024,
    ) -> None:
        _check_identifier("run_id", cast(object, run_id))
        if nonce is not None and not _NONCE_RE.fullmatch(nonce):
            raise ValueError("nonce must be 32 lowercase hex characters")
        self._nonce = nonce if nonce is not None else secrets.token_hex(16)
        _validate_limits(max_slots, max_attempts_per_slot)
        self._capacity = max_slots
        self._limit = max_attempts_per_slot
        self._stopped = False
        self._owner = object()
        self._turn_retries = turn_retries
        self._retry_backoff_s = retry_backoff_s
        self._authority = authority
        self._run_id = run_id
        self._prefix = slot_prefix
        self._deadline_s = deadline_s
        self._token_budget = token_budget
        self._mint = mint_missing_tokens
        self._lock = threading.Lock()
        self._active: dict[str, _SlotState] = {}
        self._tokens: dict[str, str] = {}
        self._idle: dict[str, Slot] = {}
        # A pool dropped with leases still active frees its claims when collected.
        weakref.finalize(self, _enqueue_unclaim, id(authority), self._owner)

    @classmethod
    def for_route(cls, route: GatewayRoute, *, run_id: str) -> GatewaySlotPool:
        return cls(
            route.authority,
            run_id=run_id,
            slot_prefix=route.slot_prefix,
            max_slots=route.max_slots,
            max_attempts_per_slot=route.max_attempts_per_slot,
            deadline_s=route.deadline_s,
            token_budget=route.token_budget,
            turn_retries=route.turn_retries,
            retry_backoff_s=route.retry_backoff_s,
        )

    @property
    def nonce(self) -> str:
        """Random per-pool turn-key nonce, recorded in the fleet status."""
        return self._nonce

    def slot_id_for(self, worker_slot: str) -> str:
        slot_id = f"{self._prefix}{worker_slot}"
        if not _SLOT_ID_RE.fullmatch(slot_id):
            raise GatewayLeaseError("invalid gateway slot id")
        return slot_id

    def _token_locked(self, slot_id: str) -> str:
        token = self._tokens.get(slot_id)
        if token is not None:
            return token
        try:
            token = self._authority.slot_token(slot_id)
        except KeyError:
            if not self._mint:
                raise GatewayLeaseError("gateway slot has no registered token") from None
            token = self._authority.issue_slot_token(slot_id)
        self._tokens[slot_id] = token
        return token

    def acquire(self, worker_slot: str, episode_id: str) -> GatewaySlotLease:
        """Lease the worker's gateway slot for one episode and re-arm its budget."""
        try:
            _check_identifier("episode_id", cast(object, episode_id))
        except ValueError as exc:
            raise GatewayLeaseError(str(exc)) from None
        slot_id = self.slot_id_for(worker_slot)
        with self._lock:
            current = self._active.get(slot_id)
            prior = current.slot if current else self._idle.get(slot_id, Slot())
            if self._stopped and prior.phase == "free":
                prior = replace(prior, stopped=True)
            slot = transition(prior, "acquire", prior.generation, limit=self._limit)
            if slot is prior:
                if self._stopped:
                    raise GatewayLeaseError("gateway pool stopped")
                raise GatewaySlotBusyError("gateway slot is already leased")
            if len(self._active) >= self._capacity:
                raise GatewaySlotBusyError("gateway slot capacity exhausted")
            # A closing slot still draining a pinned attempt is busy too.
            if slot_id in self._active or not _claim(self._authority, slot_id, self._owner):
                raise GatewaySlotBusyError("gateway slot is already leased")
            try:
                token = self._token_locked(slot_id)
                # Fresh wall clock, token counters and accounting epoch for this
                # episode. Late settlements from a previous epoch are dropped.
                self._authority.reset_slot_budget(slot_id)
                bind_run = getattr(self._authority, "bind_slot_run", None)
                if bind_run is not None:
                    bind_run(slot_id, self._run_id)
            except BaseException as exc:
                _unclaim(id(self._authority), self._owner, slot_id)
                if not isinstance(exc, Exception) or isinstance(exc, GatewayLeaseError):
                    raise
                raise GatewayLeaseError(
                    f"gateway slot setup failed: {type(exc).__name__}"
                ) from None
            generation = slot.generation
            lease = GatewaySlotLease(
                slot_id=slot_id,
                run_id=self._run_id,
                episode_id=episode_id,
                generation=generation,
                token=token,
                deadline_s=self._deadline_s,
                token_budget=self._token_budget,
                nonce=self._nonce,
            )
            self._active[slot_id] = _SlotState(lease, slot)
            return lease

    def _state_locked(self, lease: GatewaySlotLease) -> _SlotState | None:
        state = self._active.get(lease.slot_id)
        return state if state is not None and state.lease is lease else None

    def is_active(self, lease: GatewaySlotLease) -> bool:
        """True while ``lease`` holds its slot and has not been released."""
        with self._lock:
            state = self._state_locked(lease)
            return state is not None and state.slot.phase == "open"

    @contextlib.contextmanager
    def attempt(self, lease: GatewaySlotLease) -> Generator[None]:
        """Pin ``lease`` for one send attempt (client construction plus dispatch).

        Raises :class:`GatewayLeaseError` if the lease is released or replaced.
        The pool lock is only held to pin and unpin, never across the attempt.
        If the lease was released meanwhile, the last pin to drain resets the
        slot budget and frees the slot.
        """
        with self._lock:
            state = self._state_locked(lease)
            if state is None or state.slot.phase != "open":
                raise GatewayLeaseError("gateway slot lease is no longer active")
            pinned = transition(state.slot, "pin", lease.generation, limit=self._limit)
            if pinned is state.slot:
                raise GatewaySlotBusyError("gateway attempt capacity exhausted")
            state.slot = pinned
        try:
            yield
        finally:
            with self._lock:
                state.slot = transition(state.slot, "finish", lease.generation, limit=self._limit)
                drained = state.slot.phase == "free"
            if drained:
                self._finish(state)

    def _finish(self, state: _SlotState) -> None:
        """Reset a closed, unpinned slot, then free it. Called without the pool lock.

        The slot entry and the authority claim stay in place while the reset
        runs, so no acquire (in this pool or another) can take the slot first.
        """
        slot_id = state.lease.slot_id
        try:
            unbind = getattr(self._authority, "unbind_slot_run", None)
            if unbind is not None:
                unbind(slot_id)
            # The next acquire re-arms the slot anyway; release must not fail.
            with contextlib.suppress(Exception):
                self._authority.reset_slot_budget(slot_id)
        finally:
            with self._lock:
                if self._active.get(slot_id) is state:
                    self._idle[slot_id] = Slot(generation=state.slot.generation)
                    del self._active[slot_id]
                _unclaim(id(self._authority), self._owner, slot_id)

    def release(self, lease: GatewaySlotLease | None) -> bool:
        """End a lease. Idempotent, non-blocking and never raises.

        Returns True if the lease was active. The lease closes immediately. If
        an attempt is still pinned, the slot stays reserved (busy) and is reset
        and freed when that attempt finishes; release never waits for it, so a
        caller on the attempt's own thread cannot deadlock.
        """
        if lease is None:
            return False
        with self._lock:
            state = self._state_locked(lease)
            if state is None or state.slot.phase != "open":
                return False
            state.slot = transition(state.slot, "release", lease.generation, limit=self._limit)
            drained = state.slot.phase == "free"
        if drained:
            self._finish(state)
        return True

    def close_admission(self) -> None:
        """Reject new episodes without sending a stop event to accepted slots."""
        with self._lock:
            self._stopped = True

    def stop(self) -> None:
        """Close admission atomically. Existing attempts retain claims through reset."""
        ready: list[_SlotState] = []
        with self._lock:
            self._stopped = True
            for state in self._active.values():
                if state.slot.phase == "free":
                    continue  # another thread owns reset
                state.slot = transition(
                    state.slot, "stop", state.lease.generation, limit=self._limit
                )
                if state.slot.phase == "free":
                    ready.append(state)
        interrupted: BaseException | None = None
        for state in ready:
            try:
                self._finish(state)
            except BaseException as exc:
                if interrupted is None:
                    interrupted = exc
        if interrupted is not None:
            raise interrupted

    def _record_turn(self, lease: GatewaySlotLease, key: str) -> None:
        with self._lock:
            state = self._state_locked(lease)
            if state is not None:
                state.slot = transition(
                    state.slot, "charge", lease.generation, limit=self._limit, key=key
                )

    def completed_turns(self, lease: GatewaySlotLease) -> int:
        """Distinct successful keys still reserved, not upstream billing or retry spend."""
        with self._lock:
            state = self._state_locked(lease)
            return state.slot.charges if state else 0

    def active_leases(self) -> tuple[GatewaySlotLease, ...]:
        """Leases not yet released (a closed slot that is still draining is excluded)."""
        with self._lock:
            leases = [s.lease for s in self._active.values() if s.slot.phase == "open"]
        return tuple(sorted(leases, key=lambda lease: lease.slot_id))

    def chat_client(self, lease: GatewaySlotLease, make_client: MakeClient) -> GatewayChatClient:
        return GatewayChatClient(
            lease,
            make_client,
            pin=lambda: self.attempt(lease),
            record=lambda key: self._record_turn(lease, key),
            retries=self._turn_retries,
            retry_backoff_s=self._retry_backoff_s,
        )


class GatewayChatClient:
    """ChatClient bound to one gateway slot lease with deterministic per-turn keys.

    An ambiguous transport failure (timeout, dropped connection, 5xx) is retried
    up to ``retries`` times with the *same* turn key. The gateway makes no second
    upstream call while the original is in flight, while its completed reply is
    cached, or while the fingerprint of an evicted or oversized reply is kept.
    Otherwise a retry can call upstream again, and the provider may charge for
    both calls: for example after an upstream error or timeout, an incomplete
    reply, a backend preemption or a gateway restart. Convergence is not
    guaranteed either: a retry that finds the original still in flight gets
    ``425`` and ends the episode.
    Definite rejections (``billing="not_billed"``) are not retried, and neither
    is the gateway's ``504 attempt_deadline_exceeded`` (refused before any
    upstream call, so a retry can only fail again). The retry
    waits ``retry_backoff_s`` first so a still-running original can finish and be
    replayed (a duplicate that arrives while it is in flight gets ``425``, which
    surfaces as a definite rejection, never a second upstream call). Each attempt
    reserves its own budget upper bound and an ambiguous attempt keeps its
    reservation held, so retries can only over-count spend, never under-count.

    With ``pin`` (from :meth:`GatewaySlotPool.attempt`), every attempt, retries
    included, pins the lease across client construction and dispatch. A lease
    released before an attempt starts refuses it; one released mid-attempt
    keeps its slot reserved until that attempt returns, so the next episode's
    budget is never spent by this client. The construction-time probe only reads
    ``model_info`` and never sends.
    """

    def __init__(
        self,
        lease: GatewaySlotLease,
        make_client: MakeClient,
        *,
        pin: Callable[[], AbstractContextManager[None]] | None = None,
        retries: int = 1,
        retry_backoff_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        record: Callable[[str], None] | None = None,
    ) -> None:
        if not 0 <= retries <= 5:
            raise ValueError("retries must be between 0 and 5")
        if not math.isfinite(retry_backoff_s) or retry_backoff_s < 0:
            raise ValueError("retry_backoff_s must be finite and non-negative")
        self._backoff = retry_backoff_s
        self._sleep = sleep
        self._lease = lease
        self._make = make_client
        self._record = record
        self._pin = pin
        self._retries = retries
        self._turn = 0
        self._lock = threading.Lock()
        self._model_info = make_client(lease.token, lease.headers(0)).model_info

    def __repr__(self) -> str:
        return f"GatewayChatClient(slot={self._lease.slot_id!r}, turn={self._turn})"

    @property
    def model_info(self) -> ModelInfo:
        return self._model_info

    @property
    def lease(self) -> GatewaySlotLease:
        return self._lease

    @property
    def turn(self) -> int:
        """Index of the next turn; advances only after a successful completion."""
        return self._turn

    @observe_judge_call
    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
        session_affinity: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> ChatCompletion:
        with self._lock:
            turn = self._turn
            headers = self._lease.headers(turn)
            attempt = 0
            while True:
                try:
                    with contextlib.ExitStack() as stack:
                        self._pin_attempt(stack)
                        client = self._make(self._lease.token, headers)
                        send: Callable[..., ChatCompletion] = client.complete
                        if reasoning_effort not in (None, "none"):
                            if not supports_reasoning_effort(client):
                                raise LLMClientError(
                                    "client cannot send reasoning_effort", billing="not_billed"
                                )
                            send = partial(send, reasoning_effort=reasoning_effort)
                        if temperature is not None:
                            if not supports_temperature(client):
                                raise LLMClientError(
                                    "client cannot send temperature", billing="not_billed"
                                )
                            send = partial(send, temperature=temperature)
                        if session_affinity is not None and supports_session_affinity(client):
                            send = partial(send, session_affinity=session_affinity)
                        completion = send(messages, tools=tools, budget=budget)
                        if self._record is not None:
                            self._record(headers[TURN_KEY_HEADER])
                except LLMClientError as exc:
                    if (
                        exc.billing != "ambiguous"
                        or attempt >= self._retries
                        or _DEADLINE_EXPIRED in str(exc)
                    ):
                        raise
                    note_uncertain_attempt()
                    attempt += 1
                    if self._backoff:
                        self._sleep(self._backoff)
                    continue
                self._turn = turn + 1
                return completion

    def _pin_attempt(self, stack: contextlib.ExitStack) -> None:
        """Pin the lease for this attempt, or refuse it as a definite rejection."""
        if self._pin is None:
            return
        try:
            stack.enter_context(self._pin())
        except GatewaySlotBusyError as exc:
            raise LLMClientError(str(exc), billing="not_billed") from None
        except GatewayLeaseError:
            raise LLMClientError(
                "gateway slot lease is no longer active", billing="not_billed"
            ) from None
