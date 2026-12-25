"""Per-episode gateway slot leases and deterministic turn keys in the fleet (audit C-04)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster.config import InferenceGatewayConfig
from swarmlab.cluster.fleet_runner import FleetConfig, FleetRunner, FleetTask, NodePool
from swarmlab.cluster.gateway_lease import (
    ATTEMPT_ID_HEADER,
    DEADLINE_HEADER,
    TOKEN_BUDGET_HEADER,
    TURN_KEY_HEADER,
    GatewayChatClient,
    GatewayLeaseError,
    GatewayRoute,
    GatewaySlotBusyError,
    GatewaySlotLease,
    GatewaySlotPool,
    derive_turn_key,
    openai_gateway_client_factory,
)
from swarmlab.cluster.inference_gateway import InferenceGatewayServer
from swarmlab.contracts import MetricDirection, ModelInfo, ProblemSpec, VerifierSpec
from swarmlab.harness.live_agent import (
    BudgetMeter,
    ChatClient,
    ChatCompletion,
    ChatToolCall,
    DiffResult,
    ExecResult,
    LLMClientError,
    LLMUsage,
    OpenAICompatibleLLMClient,
    RemoteWorkerClient,
    RepoSource,
    SessionInfo,
    VMShape,
    WorkerHealth,
)

WORKER_TOKEN = "worker-token-0123456789abcdef0123"
MODEL = "gw-model:free"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeWorkerClient(RemoteWorkerClient):
    """In-process worker: sessions always succeed and produce an empty diff."""

    def __init__(self, url: str, node: str) -> None:
        super().__init__(url)
        self.node = node
        self.lock = threading.Lock()
        self.active = 0
        self.created = 0

    def health(self) -> WorkerHealth:
        with self.lock:
            active = self.active
        return WorkerHealth(
            ok=True,
            node=self.node,
            daemon_id=f"daemon-{self.node}",
            vcpus=12,
            ram_free_mib=10_000,
            ramdisk_free_mib=10_000,
            active_sessions=active,
            max_sessions=16,
            snapshots_cached=(),
        )

    def create_session(
        self,
        source: RepoSource | None,
        base_sha: str | None,
        shape: VMShape | None = None,
        *,
        seed_patch: str | None = None,
        seed_patch_sha256: str | None = None,
        allowed_paths: tuple[str, ...] = (),
        frozen_paths: tuple[str, ...] = (),
    ) -> SessionInfo:
        with self.lock:
            self.active += 1
            self.created += 1
            sid = f"s{self.created}"
        return SessionInfo(sid, self.node, f"daemon-{self.node}", 3, 1.0, True)

    def exec(
        self, session_id: str, cmd: str, *, cwd: str = "/work/repo", timeout_s: int = 120
    ) -> ExecResult:
        return ExecResult(0, "ok\n", "", 1.0)

    def diff(self, session_id: str) -> DiffResult:
        return DiffResult("", (), None)

    def delete_session(self, session_id: str) -> bool:
        with self.lock:
            self.active -= 1
        return True


def fake_pool() -> NodePool:
    nodes = {"http://10.0.0.1:1": "n1", "http://10.0.0.2:1": "n2"}
    return NodePool(list(nodes), client_factory=lambda url: FakeWorkerClient(url, nodes[url]))


def toy_problem() -> ProblemSpec:
    return ProblemSpec(
        problem_id="gw-toy",
        title="toy",
        description="toy",
        repo_url="mirror/toy",
        base_sha="a" * 40,
        allowed_paths=("value.txt",),
        verifier=VerifierSpec(
            command=("python3", "check.py"),
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
    )


def _stub_llm(index: int) -> ChatClient:
    return StubChat()


def fleet_config(tmp_path: Path, gateway: GatewayRoute | None, **kwargs: Any) -> FleetConfig:
    problem = toy_problem()
    base: dict[str, Any] = {
        "tasks": (FleetTask(problem, RepoSource(repo_path="mirror/toy")),),
        "worker_urls": ("http://10.0.0.1:1", "http://10.0.0.2:1"),
        "llm_factory": _stub_llm,
        "ledger_root": tmp_path / "ledger",
        "concurrency": 1,
        "episodes": 1,
        "max_budget_usd": 1.0,
        "worker_token": WORKER_TOKEN,
        "run_id": "gw-run",
        "idle_backoff_s": 0.0,
        "acquire_timeout_s": 0.5,
        "gateway": gateway,
    }
    base.update(kwargs)
    return FleetConfig(**base)


@dataclass
class StubChat:
    """ChatClient that finishes immediately, recording the headers it was built with."""

    headers: Mapping[str, str] = field(default_factory=dict[str, str])
    token: str = ""
    raise_in_complete: BaseException | None = None
    calls: int = 0
    model_info: ModelInfo = field(
        default_factory=lambda: ModelInfo(family="test", model_name=MODEL, inference_mode="api")
    )

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        self.calls += 1
        if self.raise_in_complete is not None:
            raise self.raise_in_complete
        return ChatCompletion(
            content=None,
            tool_calls=(ChatToolCall("c1", "finish", {"summary": "done"}, ""),),
            usage=LLMUsage(10, 1, 11, 0.0, "free"),
            finish_reason="tool_calls",
            latency_ms=1,
            model=MODEL,
        )


@dataclass
class FakeAuthority:
    tokens: dict[str, str] = field(default_factory=dict[str, str])
    resets: list[str] = field(default_factory=list[str])
    fail_reset: bool = False

    def issue_slot_token(self, slot_id: str, *, token: str | None = None) -> str:
        value = token or f"tok-{slot_id}-0123456789abcdef0123"
        self.tokens[slot_id] = value
        return value

    def slot_token(self, slot_id: str) -> str:
        return self.tokens[slot_id]

    def reset_slot_budget(self, slot_id: str) -> None:
        if self.fail_reset:
            raise RuntimeError("reset failed")
        self.resets.append(slot_id)


# ---------------------------------------------------------------------------
# Turn keys and lease bookkeeping
# ---------------------------------------------------------------------------


NONCE = "0123456789abcdef" * 2
OTHER_NONCE = "fedcba9876543210" * 2


def lease_for(
    episode: str, token: str, deadline_s: float | None = None, token_budget: int | None = None
) -> GatewaySlotLease:
    return GatewaySlotLease(
        "fleet-a", "run", episode, 1, token, deadline_s, token_budget, nonce=NONCE
    )


def test_turn_key_is_deterministic_hex_and_domain_separated() -> None:
    key = derive_turn_key("run", "ep-1", 0, nonce=NONCE)
    assert key == derive_turn_key("run", "ep-1", 0, nonce=NONCE)
    assert len(key) == 64 and all(c in "0123456789abcdef" for c in key)
    distinct = {
        key,
        derive_turn_key("run", "ep-1", 1, nonce=NONCE),
        derive_turn_key("run", "ep-2", 0, nonce=NONCE),
        derive_turn_key("run2", "ep-1", 0, nonce=NONCE),
        derive_turn_key("ru", "nep-1", 0, nonce=NONCE),
        derive_turn_key("run", "ep-10", 0, nonce=NONCE),
        derive_turn_key("run", "ep-1", 0, nonce=OTHER_NONCE),
    }
    assert len(distinct) == 7
    bad_args = cast(
        tuple[tuple[str, str, int], ...],
        (
            ("", "e", 0),
            ("r", "", 0),
            ("r", "e", -1),
            ("r", "e", True),
            ("r", "e", 1.0),
            ("r", "e", "1"),
        ),
    )
    for bad in bad_args:
        with pytest.raises(ValueError):
            derive_turn_key(*bad, nonce=NONCE)
    for bad_nonce in ("", "ab", NONCE.upper(), NONCE + "0"):
        with pytest.raises(ValueError):
            derive_turn_key("r", "e", 0, nonce=bad_nonce)


def test_turn_key_rejects_non_string_and_surrogate_identifiers() -> None:
    bad_ids = cast(tuple[str, ...], (0, 1, True, False, None, ["r"], ("r",), b"r"))
    for bad in bad_ids:
        with pytest.raises(ValueError, match="non-empty string"):
            derive_turn_key(bad, "e", 0, nonce=NONCE)
        with pytest.raises(ValueError, match="non-empty string"):
            derive_turn_key("r", bad, 0, nonce=NONCE)
    # ensure_ascii would render the pair and the scalar alike; refuse surrogates.
    pair = "\ud83d\ude00"
    for bad in (pair, "x\ud800", "\udfff"):
        with pytest.raises(ValueError, match="surrogate"):
            derive_turn_key(bad, "e", 0, nonce=NONCE)
        with pytest.raises(ValueError, match="surrogate"):
            derive_turn_key("r", bad, 0, nonce=NONCE)
    scalar = "\U0001f600"
    key = derive_turn_key(scalar, scalar, 0, nonce=NONCE)
    assert len(key) == 64 and key != derive_turn_key("r", scalar, 0, nonce=NONCE)
    with pytest.raises(ValueError, match="run_id"):
        GatewaySlotPool(FakeAuthority(), run_id=pair)
    with pytest.raises(GatewayLeaseError, match="episode_id"):
        GatewaySlotPool(FakeAuthority(), run_id="run").acquire("slot-00", pair)


def test_pool_nonce_is_random_per_pool_and_bound_into_leases() -> None:
    first = GatewaySlotPool(FakeAuthority(), run_id="run")
    second = GatewaySlotPool(FakeAuthority(), run_id="run")
    assert first.nonce != second.nonce and len(first.nonce) == 32
    a = first.acquire("slot-00", "run-000000")
    b = second.acquire("slot-00", "run-000000")
    assert a.nonce == first.nonce and b.nonce == second.nonce
    assert a.turn_key(0) != b.turn_key(0)
    assert first.nonce not in repr(a)
    with pytest.raises(ValueError):
        GatewaySlotPool(FakeAuthority(), run_id="run", nonce="short")
    assert GatewaySlotPool(FakeAuthority(), run_id="run", nonce=NONCE).nonce == NONCE


def test_lease_headers_carry_turn_key_attempt_and_optional_limits() -> None:
    lease = lease_for("run-000001", "secret-token")
    assert lease.headers(3) == {
        TURN_KEY_HEADER: derive_turn_key("run", "run-000001", 3, nonce=NONCE),
        ATTEMPT_ID_HEADER: "run-000001",
    }
    limited = lease_for("e" * 300, "t", 42.5, 9000)
    headers = limited.headers(0)
    assert headers[DEADLINE_HEADER] == "42.5" and headers[TOKEN_BUDGET_HEADER] == "9000"
    assert headers[ATTEMPT_ID_HEADER] == "e" * 128
    assert "secret-token" not in repr(lease)
    assert all("secret-token" not in v for v in lease.headers(0).values())


def test_pool_leases_are_exclusive_reset_and_released_idempotently() -> None:
    authority = FakeAuthority()
    pool = GatewaySlotPool(authority, run_id="run")
    first = pool.acquire("slot-00", "run-000000")
    assert first.slot_id == "fleet-slot-00" and first.generation == 1
    assert authority.resets == ["fleet-slot-00"]
    with pytest.raises(GatewayLeaseError, match="already leased"):
        pool.acquire("slot-00", "run-000001")
    other = pool.acquire("slot-01", "run-000002")
    assert pool.active_leases() == (first, other)
    assert pool.release(first) is True
    assert pool.release(first) is False
    assert pool.release(None) is False
    second = pool.acquire("slot-00", "run-000003")
    assert second.generation == 2 and second.token == first.token
    assert authority.resets == ["fleet-slot-00", "fleet-slot-01", "fleet-slot-00", "fleet-slot-00"]
    assert pool.release(first) is False and pool.is_active(second)


def test_two_pools_on_one_authority_cannot_hold_the_same_slot() -> None:
    authority = FakeAuthority()
    pool_a = GatewaySlotPool(authority, run_id="run")
    pool_b = GatewaySlotPool(authority, run_id="run")
    held = pool_a.acquire("slot-00", "a")
    with pytest.raises(GatewayLeaseError, match="already leased"):
        pool_b.acquire("slot-00", "b")
    # B's refusal must not touch the slot A is using.
    assert authority.resets == ["fleet-slot-00"] and pool_a.is_active(held)
    other = pool_b.acquire("slot-01", "b")
    assert pool_a.release(held) is True
    taken = pool_b.acquire("slot-00", "b2")
    with pytest.raises(GatewayLeaseError, match="already leased"):
        pool_a.acquire("slot-00", "a2")
    assert pool_b.release(taken) and pool_b.release(other)
    # A separate authority is a separate gateway: no cross-talk.
    assert GatewaySlotPool(FakeAuthority(), run_id="run").acquire("slot-00", "c")


def test_dropped_pool_frees_its_claims() -> None:
    import gc

    authority = FakeAuthority()
    pool = GatewaySlotPool(authority, run_id="run")
    pool.acquire("slot-00", "leaked")
    del pool
    gc.collect()
    assert GatewaySlotPool(authority, run_id="run").acquire("slot-00", "next")


def test_shared_explicit_nonce_never_shares_slot_ownership() -> None:
    import gc

    authority = FakeAuthority()
    first = GatewaySlotPool(authority, run_id="run-a", nonce=NONCE)
    second = GatewaySlotPool(authority, run_id="run-b", nonce=NONCE)
    held = first.acquire("slot-00", "a")
    with pytest.raises(GatewaySlotBusyError, match="already leased"):
        second.acquire("slot-00", "b")
    assert authority.resets == ["fleet-slot-00"]
    assert first.is_active(held)
    # Collecting an unused sibling with the same nonce leaves the claim alone.
    del second
    gc.collect()
    with pytest.raises(GatewaySlotBusyError):
        GatewaySlotPool(authority, run_id="run-c", nonce=NONCE).acquire("slot-00", "c")
    assert authority.resets == ["fleet-slot-00"] and first.is_active(held)
    assert first.release(held)
    assert GatewaySlotPool(authority, run_id="run-d", nonce=NONCE).acquire("slot-00", "d")


def test_gc_finalizer_never_deadlocks_on_the_claims_lock() -> None:
    import gc

    from swarmlab.cluster import gateway_lease

    authority = FakeAuthority()
    # Deterministic: collect a cyclic dropped pool on a thread that already
    # holds _CLAIMS_LOCK, as the cyclic GC can when it fires inside _claim.
    done = threading.Event()

    def collect_while_locked() -> None:
        with gateway_lease._CLAIMS_LOCK:
            dropped = GatewaySlotPool(authority, run_id="dropped")
            cycle: list[object] = [dropped]
            cycle.append(cycle)
            del dropped, cycle
            gc.collect()
        done.set()

    holder = threading.Thread(target=collect_while_locked, daemon=True)
    holder.start()
    holder.join(timeout=10)
    assert done.is_set(), "finalizer re-entered _CLAIMS_LOCK"

    live = GatewaySlotPool(authority, run_id="live")
    rival = GatewaySlotPool(authority, run_id="rival")
    errors: list[BaseException] = []

    def churn() -> None:
        try:
            for i in range(1500):
                # A dropped pool reachable only through a cycle: freed by the
                # cyclic GC, which can fire inside _claim or _unclaim.
                dropped = GatewaySlotPool(authority, run_id="dropped")
                dropped.acquire(f"d-{i % 7}", "x")
                cycle: list[object] = [dropped]
                cycle.append(cycle)
                del dropped, cycle
                lease = live.acquire("slot-00", f"ep-{i}")
                try:
                    rival.acquire("slot-00", "steal")
                except GatewaySlotBusyError:
                    pass
                else:
                    raise AssertionError("claim not enforced")
                live.release(lease)
        except BaseException as exc:
            errors.append(exc)

    old = gc.get_threshold()
    gc.set_threshold(1)
    try:
        worker = threading.Thread(target=churn, daemon=True)
        worker.start()
        worker.join(timeout=60)
    finally:
        gc.set_threshold(*old)
    assert not worker.is_alive(), "acquire/release wedged on _CLAIMS_LOCK"
    assert errors == []
    gc.collect()
    # Every dropped pool's claims were drained, so its slots are free again.
    assert rival.acquire("d-0", "after") and rival.acquire("slot-00", "after")


def test_pool_fails_closed_on_bad_ids_reset_failure_and_missing_tokens() -> None:
    authority = FakeAuthority(fail_reset=True)
    pool = GatewaySlotPool(authority, run_id="run")
    with pytest.raises(GatewayLeaseError, match="setup failed"):
        pool.acquire("slot-00", "ep")
    assert pool.active_leases() == ()
    # A failed setup leaves no claim behind for other pools on the authority.
    authority.fail_reset = False
    assert GatewaySlotPool(authority, run_id="run").acquire("slot-00", "ep")
    with pytest.raises(GatewayLeaseError, match="invalid"):
        GatewaySlotPool(FakeAuthority(), run_id="run").acquire("bad slot", "ep")
    with pytest.raises(GatewayLeaseError, match="episode_id"):
        GatewaySlotPool(FakeAuthority(), run_id="run").acquire("slot-00", "")
    strict = GatewaySlotPool(FakeAuthority(), run_id="run", mint_missing_tokens=False)
    with pytest.raises(GatewayLeaseError, match="no registered token"):
        strict.acquire("slot-00", "ep")
    # Release swallows authority failures so it is safe on every exit path.
    flaky = FakeAuthority()
    pool = GatewaySlotPool(flaky, run_id="run")
    lease = pool.acquire("slot-00", "ep")
    flaky.fail_reset = True
    assert pool.release(lease) is True and pool.active_leases() == ()


def test_route_validation() -> None:
    authority = FakeAuthority()
    cases: tuple[dict[str, Any], ...] = (
        {"slot_prefix": "bad prefix"},
        {"deadline_s": 0.0},
        {"deadline_s": float("inf")},
        {"token_budget": 0},
        {"turn_retries": 6},
        {"retry_backoff_s": -1.0},
    )
    for kwargs in cases:
        with pytest.raises(ValueError):
            GatewayRoute(authority, lambda i, t, h: StubChat(), **kwargs)


# ---------------------------------------------------------------------------
# GatewayChatClient turn semantics
# ---------------------------------------------------------------------------


@dataclass
class Recorder:
    built: list[tuple[str, dict[str, str]]] = field(
        default_factory=list[tuple[str, dict[str, str]]]
    )
    failures: list[BaseException] = field(default_factory=list[BaseException])
    # The client builds one probe for model_info at construction; arm afterwards.
    armed: bool = False

    def make(self, token: str, headers: Mapping[str, str]) -> ChatClient:
        self.built.append((token, dict(headers)))
        error = self.failures.pop(0) if self.failures and self.armed else None
        return StubChat(headers=headers, token=token, raise_in_complete=error)


def test_turn_advances_only_on_success_and_ambiguous_retry_reuses_key() -> None:
    lease = lease_for("ep", "tok")
    rec = Recorder(failures=[LLMClientError("timed out")])
    sleeps: list[float] = []
    client = GatewayChatClient(
        lease, rec.make, retries=1, retry_backoff_s=0.25, sleep=sleeps.append
    )
    rec.armed = True
    assert client.model_info.model_name == MODEL and client.turn == 0
    client.complete([])
    assert client.turn == 1 and sleeps == [0.25]
    keys = [h[TURN_KEY_HEADER] for _, h in rec.built[1:]]
    assert keys == [lease.turn_key(0), lease.turn_key(0)]
    client.complete([])
    assert rec.built[-1][1][TURN_KEY_HEADER] == lease.turn_key(1)
    assert all(token == "tok" for token, _ in rec.built)


def test_definite_rejection_and_exhausted_retries_do_not_advance_turn() -> None:
    lease = lease_for("ep", "tok")
    rec = Recorder(failures=[LLMClientError("HTTP 429", billing="not_billed")])
    client = GatewayChatClient(lease, rec.make, retries=3, retry_backoff_s=0.0)
    rec.armed = True
    with pytest.raises(LLMClientError, match="429"):
        client.complete([])
    assert client.turn == 0 and len(rec.built) == 2
    rec.armed = False
    client = GatewayChatClient(lease, rec.make, retries=1, retry_backoff_s=0.0)
    rec.failures = [LLMClientError("lost"), LLMClientError("lost again")]
    rec.armed = True
    with pytest.raises(LLMClientError, match="again"):
        client.complete([])
    assert client.turn == 0
    client.complete([])
    assert client.turn == 1
    # Two probes, one rejected send, two ambiguous sends, one success: all turn 0.
    assert len(rec.built) == 6
    assert all(h[TURN_KEY_HEADER] == lease.turn_key(0) for _, h in rec.built)
    with pytest.raises(ValueError):
        GatewayChatClient(lease, rec.make, retries=-1)


def test_gateway_deadline_expired_504_is_definite_not_retried() -> None:
    lease = lease_for("ep", "tok")
    expired = LLMClientError("chat completions returned HTTP 504: attempt_deadline_exceeded")
    assert expired.billing == "ambiguous"
    rec = Recorder(failures=[expired])
    sleeps: list[float] = []
    client = GatewayChatClient(lease, rec.make, retries=3, retry_backoff_s=1.0, sleep=sleeps.append)
    rec.armed = True
    with pytest.raises(LLMClientError, match="attempt_deadline_exceeded"):
        client.complete([])
    # One probe plus one send: no retry, no backoff, turn unchanged.
    assert len(rec.built) == 2 and sleeps == [] and client.turn == 0
    # An upstream 504 timeout from the gateway is still ambiguous and retried.
    rec.failures = [LLMClientError("chat completions returned HTTP 504: upstream_timeout")]
    client.complete([])
    assert client.turn == 1 and sleeps == [1.0] and len(rec.built) == 4


def test_client_refuses_to_send_after_lease_release() -> None:
    pool = GatewaySlotPool(FakeAuthority(), run_id="run")
    lease = pool.acquire("slot-00", "ep")
    rec = Recorder()
    client = pool.chat_client(lease, rec.make)
    client.complete([])
    pool.release(lease)
    with pytest.raises(LLMClientError, match="no longer active") as info:
        client.complete([])
    assert info.value.billing == "not_billed"
    assert len(rec.built) == 2


def test_release_during_client_construction_keeps_slot_until_attempt_ends() -> None:
    """Astra R1 repro: the factory releases X and tries to acquire Y mid-attempt."""
    authority = FakeAuthority()
    pool = GatewaySlotPool(authority, run_id="run")
    rival = GatewaySlotPool(authority, run_id="run")
    x = pool.acquire("slot-00", "x")
    order: list[str] = []
    armed = {"on": False}

    def make(token: str, headers: Mapping[str, str]) -> ChatClient:
        if armed["on"]:
            armed["on"] = False
            order.append("start")
            assert pool.release(x) is True and not pool.is_active(x)
            assert pool.release(x) is False
            for contender in (pool, rival):
                try:
                    contender.acquire("slot-00", "y")
                    order.append("Y acquired")
                except GatewaySlotBusyError:
                    order.append("Y busy")
            # The slot is still X's: no reset happened during the attempt.
            assert authority.resets == ["fleet-slot-00"]
        stub = StubChat(headers=headers, token=token)
        return _OrderedChat(stub, order)

    client = pool.chat_client(x, make)
    armed["on"] = True
    client.complete([])
    assert order == ["start", "Y busy", "Y busy", "X sent"]
    # Drained after X's attempt: one reset, then the slot is free.
    assert authority.resets == ["fleet-slot-00", "fleet-slot-00"]
    assert pool.active_leases() == ()
    with pytest.raises(LLMClientError, match="no longer active"):
        client.complete([])
    y = rival.acquire("slot-00", "y")
    assert rival.is_active(y) and len(authority.resets) == 3


@dataclass
class _OrderedChat:
    inner: StubChat
    order: list[str]

    @property
    def model_info(self) -> ModelInfo:
        return self.inner.model_info

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        self.order.append("X sent")
        return self.inner.complete(messages, tools=tools, budget=budget)


def test_concurrent_release_waits_for_pinned_attempt_before_handoff() -> None:
    authority = FakeAuthority()
    pool = GatewaySlotPool(authority, run_id="run")
    x = pool.acquire("slot-00", "x")
    entered = threading.Event()
    proceed = threading.Event()
    armed = {"on": False}

    def make(token: str, headers: Mapping[str, str]) -> ChatClient:
        if armed["on"]:
            entered.set()
            assert proceed.wait(10)
        return StubChat(headers=headers, token=token)

    client = pool.chat_client(x, make)
    armed["on"] = True
    results: list[object] = []
    thread = threading.Thread(target=lambda: results.append(client.complete([])))
    thread.start()
    try:
        assert entered.wait(10)
        started = time.monotonic()
        assert pool.release(x) is True
        assert time.monotonic() - started < 1.0  # release never blocks on the pin
        assert not pool.is_active(x) and pool.active_leases() == ()
        with pytest.raises(GatewaySlotBusyError):
            pool.acquire("slot-00", "y")
        assert authority.resets == ["fleet-slot-00"]
    finally:
        proceed.set()
        thread.join(10)
    assert not thread.is_alive() and len(results) == 1
    assert authority.resets == ["fleet-slot-00", "fleet-slot-00"]
    y = pool.acquire("slot-00", "y")
    assert pool.is_active(y) and authority.resets == ["fleet-slot-00"] * 3


def test_retry_re_pins_and_refuses_a_lease_closed_mid_attempt() -> None:
    authority = FakeAuthority()
    pool = GatewaySlotPool(authority, run_id="run", turn_retries=3, retry_backoff_s=0.0)
    lease = pool.acquire("slot-00", "ep")
    built: list[str] = []
    armed = {"on": False}

    def make(token: str, headers: Mapping[str, str]) -> ChatClient:
        if not armed["on"]:
            return StubChat()
        built.append(headers[TURN_KEY_HEADER])
        pool.release(lease)
        return StubChat(raise_in_complete=LLMClientError("connection reset"))

    client = pool.chat_client(lease, make)
    armed["on"] = True
    with pytest.raises(LLMClientError, match="no longer active") as info:
        client.complete([])
    assert info.value.billing == "not_billed"
    assert len(built) == 1 and client.turn == 0
    assert authority.resets == ["fleet-slot-00", "fleet-slot-00"]
    assert pool.acquire("slot-00", "next")


# ---------------------------------------------------------------------------
# Fleet integration: lease lifecycle on every exit path
# ---------------------------------------------------------------------------


def stub_route(
    authority: FakeAuthority, built: list[tuple[int, str, dict[str, str]]], **kwargs: Any
) -> GatewayRoute:
    def factory(index: int, token: str, headers: Mapping[str, str]) -> ChatClient:
        built.append((index, token, dict(headers)))
        return StubChat(headers=headers, token=token)

    return GatewayRoute(authority, factory, **kwargs)


def test_direct_endpoint_mode_is_unchanged(tmp_path: Path) -> None:
    calls: list[int] = []

    def factory(index: int) -> ChatClient:
        calls.append(index)
        return StubChat()

    runner = FleetRunner(fleet_config(tmp_path, None, llm_factory=factory), pool=fake_pool())
    assert runner.gateway_slots is None
    summary = runner.run()
    assert summary.episodes_finished == 1 and calls == [0]
    # Direct-mode v1 status keys are exactly the ones on main.
    assert set(runner.status()) == DIRECT_STATUS_KEYS


DIRECT_STATUS_KEYS = {
    "schema",
    "run_id",
    "started_at",
    "updated_at",
    "mode",
    "episodes_target",
    "concurrency",
    "budget",
    "summary",
    "nodes",
    "cluster_state",
}


def test_gateway_nonce_is_reported_only_for_gateway_runs(tmp_path: Path) -> None:
    direct = FleetRunner(fleet_config(tmp_path / "d", None), pool=fake_pool()).status()
    assert "gateway_nonce" not in direct and set(direct) == DIRECT_STATUS_KEYS
    runner = FleetRunner(
        fleet_config(tmp_path / "g", stub_route(FakeAuthority(), [])), pool=fake_pool()
    )
    gateway = runner.status()
    slots = runner.gateway_slots
    assert slots is not None and gateway["gateway_nonce"] == slots.nonce
    assert set(gateway) == DIRECT_STATUS_KEYS | {"gateway_nonce"}


def test_fleet_leases_one_slot_per_episode_and_releases_it(tmp_path: Path) -> None:
    authority = FakeAuthority()
    built: list[tuple[int, str, dict[str, str]]] = []
    direct: list[int] = []

    def direct_llm(index: int) -> ChatClient:
        direct.append(index)
        return StubChat()

    config = fleet_config(
        tmp_path,
        stub_route(authority, built),
        llm_factory=direct_llm,
        concurrency=2,
        episodes=4,
    )
    runner = FleetRunner(config, pool=fake_pool())
    summary = runner.run()
    slots = runner.gateway_slots
    assert slots is not None
    assert summary.episodes_finished == 4 and summary.verdicts == {"no_patch": 4}
    assert direct == [] and slots.active_leases() == ()
    attempts = {h[ATTEMPT_ID_HEADER] for _, _, h in built}
    assert attempts == {f"gw-run-{runner.generation}-{i:06d}" for i in range(4)}
    for _, token, headers in built:
        assert token in authority.tokens.values()
        assert headers[TURN_KEY_HEADER] == derive_turn_key(
            "gw-run", headers[ATTEMPT_ID_HEADER], 0, nonce=slots.nonce
        )
    # The per-runner turn-key nonce is part of the run's recorded metadata.
    assert runner.status()["gateway_nonce"] == slots.nonce
    # Every acquire and every release re-arms the slot budget.
    assert len(authority.resets) == 8
    assert set(authority.resets) <= {"fleet-slot-00", "fleet-slot-01"}


@pytest.mark.parametrize("failure", ["factory", "complete", "no_capacity", "acquire_raises"])
def test_lease_released_on_every_exit_path(
    tmp_path: Path, failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    authority = FakeAuthority()

    def factory(index: int, token: str, headers: Mapping[str, str]) -> ChatClient:
        if failure == "factory":
            raise RuntimeError("client init failed")
        if failure == "complete":
            return StubChat(raise_in_complete=RuntimeError("model crashed"))
        return StubChat()

    pool = fake_pool()
    if failure == "no_capacity":
        pool = NodePool(["http://10.0.0.9:1"], client_factory=lambda u: FakeWorkerClient(u, "n9"))
    route = GatewayRoute(authority, factory)
    config = fleet_config(tmp_path, route, max_consecutive_errors=1, acquire_timeout_s=0.05)
    runner = FleetRunner(config, pool=pool)
    if failure == "acquire_raises":

        def boom(**kwargs: object) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(pool, "acquire_research", boom)
        with pytest.raises(KeyboardInterrupt):
            runner.run_episode(0, "slot-00")
    else:
        runner.run()
    slots = runner.gateway_slots
    assert slots is not None and slots.active_leases() == ()
    assert authority.resets and len(authority.resets) % 2 == 0
    if failure in ("factory", "complete"):
        assert runner.summary.errors == 1
        assert all(n.inflight == 0 for n in pool.nodes)
    if failure == "no_capacity":
        assert runner.summary.deferred == 1


def test_busy_gateway_slot_defers_episode(tmp_path: Path) -> None:
    authority = FakeAuthority()
    built: list[tuple[int, str, dict[str, str]]] = []
    runner = FleetRunner(
        fleet_config(tmp_path, stub_route(authority, built), max_consecutive_errors=1),
        pool=fake_pool(),
    )
    slots = runner.gateway_slots
    assert slots is not None
    held = slots.acquire("slot-00", "someone-else")
    assert runner.run_episode(0, "slot-00") is None
    assert runner.summary.deferred == 1 and built == []
    assert slots.active_leases() == (held,)
    assert all(n.inflight == 0 for n in runner.pool.nodes)
    # Contention is backpressure: even a threshold of one does not stop the fleet.
    assert runner.summary.stop_reason == "" and not runner._stop.is_set()


def test_busy_gateway_slot_backs_off_then_resumes(tmp_path: Path) -> None:
    authority = FakeAuthority()
    built: list[tuple[int, str, dict[str, str]]] = []
    config = fleet_config(
        tmp_path, stub_route(authority, built), max_consecutive_errors=1, idle_backoff_s=0.01
    )
    runner = FleetRunner(config, pool=fake_pool())
    slots = runner.gateway_slots
    assert slots is not None
    # Another runner on the same gateway holds slot-00 for a while.
    other = GatewaySlotPool(authority, run_id="other")
    held = other.acquire("slot-00", "someone-else")
    timer = threading.Timer(0.3, other.release, args=(held,))
    timer.start()
    try:
        summary = runner.run()
    finally:
        timer.cancel()
    assert summary.deferred >= 1 and summary.episodes_finished == 1
    assert summary.verdicts == {"no_patch": 1}
    assert summary.stop_reason == "episodes complete" and len(built) >= 1


def test_gateway_setup_failure_still_trips_the_error_stop(tmp_path: Path) -> None:
    authority = FakeAuthority(fail_reset=True)
    config = fleet_config(tmp_path, stub_route(authority, []), max_consecutive_errors=1)
    runner = FleetRunner(config, pool=fake_pool())
    summary = runner.run()
    assert summary.stop_reason == "gateway slot unavailable"
    assert summary.episodes_finished == 0 and summary.deferred == 1


# ---------------------------------------------------------------------------
# End to end through a real InferenceGatewayServer
# ---------------------------------------------------------------------------


@dataclass
class Upstream:
    """Fake OpenAI upstream: one bash call, then finish. Records gateway session keys."""

    usage_tokens: int = 5000
    calls: int = 0
    run_ids: list[str] = field(default_factory=list[str])
    request_ids: list[str | None] = field(default_factory=list[str | None])
    session_keys: list[str] = field(default_factory=list[str])
    lock: threading.Lock = field(default_factory=threading.Lock)

    def reply(self, body: dict[str, Any]) -> bytes:
        messages = body.get("messages", [])
        if len(messages) <= 2:
            call_id, name, args = "c1", "bash", {"cmd": "true"}
        else:
            call_id, name, args = "c2", "finish", {"summary": "done"}
        function = {"name": name, "arguments": json.dumps(args)}
        call = {"id": call_id, "type": "function", "function": function}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return json.dumps(
            {
                "model": body.get("model"),
                "choices": [{"message": message, "finish_reason": "tool_calls"}],
                "usage": {
                    "prompt_tokens": self.usage_tokens - 10,
                    "completion_tokens": 10,
                    "total_tokens": self.usage_tokens,
                },
            }
        ).encode()

    @contextmanager
    def serve(self) -> Generator[str]:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                with owner.lock:
                    owner.calls += 1
                    owner.run_ids.append(self.headers.get("X-SwarmLab-Run-Id", ""))
                    owner.request_ids.append(self.headers.get("X-Request-Id"))
                    owner.session_keys.append(self.headers.get("X-SwarmLab-Session-Key", ""))
                data = owner.reply(json.loads(raw))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


def real_gateway(upstream_url: str, *, token_budget: int) -> InferenceGatewayServer:
    return InferenceGatewayServer(
        InferenceGatewayConfig(
            upstream_base_url=upstream_url,
            bind_port=0,
            default_token_budget=token_budget,
        ),
        upstream_api_key="dummy-upstream-key",
    )


@pytest.mark.slow
def test_six_agents_two_episodes_each_through_real_gateway(tmp_path: Path) -> None:
    upstream = Upstream()
    # Two calls of 5000 tokens fit one episode; a second episode on the same slot
    # only fits because the lease re-arms the slot budget.
    with upstream.serve() as url, real_gateway(url, token_budget=12_000) as gateway:
        factory = openai_gateway_client_factory(
            lambda: gateway.url + "/v1", [MODEL], max_tokens=64, timeout_s=10.0
        )
        config = fleet_config(tmp_path, GatewayRoute(gateway, factory), concurrency=6, episodes=12)
        runner = FleetRunner(config, pool=fake_pool())
        summary = runner.run()
        events = gateway.telemetry_events()
    assert summary.episodes_finished == 12, summary.to_dict()
    assert summary.verdicts == {"no_patch": 12} and summary.errors == 0
    assert upstream.calls == 24
    assert len(set(upstream.session_keys)) == 6
    assert {e.slot_id for e in events} == {f"fleet-slot-{i:02d}" for i in range(6)}
    # Episode ids carry the runner's per-process generation (PR #43 restart identity).
    assert {e.attempt_id for e in events} == {
        f"gw-run-{runner.generation}-{i:06d}" for i in range(12)
    }
    assert all(e.status_code == 200 for e in events)
    slots = runner.gateway_slots
    assert slots is not None and slots.active_leases() == ()


@pytest.mark.slow
@pytest.mark.parametrize("fixed_generation", [False, True], ids=["fresh-generation", "nonce-only"])
def test_sequential_runners_reusing_run_id_never_replay_each_other(
    tmp_path: Path, fixed_generation: bool
) -> None:
    """Two runners with the same run_id on one long-lived gateway each call upstream."""
    upstream = Upstream()
    with upstream.serve() as url, real_gateway(url, token_budget=100_000) as gateway:
        factory = openai_gateway_client_factory(
            lambda: gateway.url + "/v1", [MODEL], max_tokens=64, timeout_s=10.0
        )
        nonces: list[str] = []
        generations: list[str] = []
        for run in range(2):
            config = fleet_config(
                tmp_path / f"r{run}", GatewayRoute(gateway, factory), run_id="same-run"
            )
            runner = FleetRunner(config, pool=fake_pool())
            if fixed_generation:
                runner.generation = "1234abcd"
            summary = runner.run()
            assert summary.verdicts == {"no_patch": 1}, summary.to_dict()
            slots = runner.gateway_slots
            assert slots is not None
            nonces.append(slots.nonce)
            generations.append(runner.generation)
        events = gateway.telemetry_events()
    assert upstream.run_ids == ["same-run"] * upstream.calls
    # With identical episode IDs, only the nonce separates the turn keys.
    assert nonces[0] != nonces[1]
    assert (generations[0] == generations[1]) is fixed_generation
    assert upstream.calls == 4
    assert len(events) == 4 and all(e.status_code == 200 for e in events)
    assert {e.attempt_id for e in events} == {f"same-run-{g}-000000" for g in generations}


@pytest.mark.slow
def test_real_gateway_deadline_504_is_not_retried() -> None:
    """Pins the gateway's 504 text the client matches on to the real server."""
    upstream = Upstream()
    with upstream.serve() as url, real_gateway(url, token_budget=100_000) as gateway:
        factory = openai_gateway_client_factory(gateway.url + "/v1", [MODEL], max_tokens=64)
        pool = GatewaySlotPool(gateway, run_id="dl", deadline_s=0.2, retry_backoff_s=0.0)
        client = pool.chat_client(pool.acquire("slot-00", "dl-0"), lambda t, h: factory(0, t, h))
        client.complete([{"role": "user", "content": "go"}])
        time.sleep(0.4)
        with pytest.raises(LLMClientError, match="attempt_deadline_exceeded"):
            client.complete([{"role": "user", "content": "again"}])
        codes = [e.status_code for e in gateway.telemetry_events()]
    assert codes == [200, 504] and upstream.calls == 1 and client.turn == 1


@pytest.mark.slow
def test_shared_slot_without_lease_exhausts_budget_control(tmp_path: Path) -> None:
    """Negative control: direct mode with one shared slot token hits the shared budget."""
    upstream = Upstream()
    with upstream.serve() as url, real_gateway(url, token_budget=12_000) as gateway:
        token = gateway.issue_slot_token("shared")

        def llm(index: int) -> ChatClient:
            return OpenAICompatibleLLMClient(
                gateway.url + "/v1", MODEL, api_key=token, max_tokens=64, timeout_s=10.0
            )

        config = fleet_config(tmp_path, None, llm_factory=llm, episodes=2)
        summary = FleetRunner(config, pool=fake_pool()).run()
    # Episode 0 spends 10k of the shared 12k; episode 1's second call is refused.
    assert summary.verdicts == {"no_patch": 1, "llm_error": 1}
    assert upstream.calls == 3


@pytest.mark.slow
def test_retried_turn_replays_without_second_upstream_call() -> None:
    upstream = Upstream()
    with upstream.serve() as url, real_gateway(url, token_budget=100_000) as gateway:
        factory = openai_gateway_client_factory(gateway.url + "/v1", [MODEL], max_tokens=64)
        pool = GatewaySlotPool(gateway, run_id="replay", retry_backoff_s=0.0)
        lease = pool.acquire("slot-00", "replay-000000")
        lost = {"armed": True}

        def make(token: str, headers: Mapping[str, str]) -> ChatClient:
            inner = factory(0, token, headers)

            class LoseFirstReply:
                model_info = inner.model_info

                def complete(
                    self,
                    messages: Sequence[Mapping[str, object]],
                    *,
                    tools: Sequence[Mapping[str, object]] | None = None,
                    budget: BudgetMeter | None = None,
                ) -> ChatCompletion:
                    completion = inner.complete(messages, tools=tools, budget=budget)
                    if lost["armed"]:
                        lost["armed"] = False
                        raise LLMClientError("connection lost after send")
                    return completion

            return LoseFirstReply()

        client = pool.chat_client(lease, make)
        messages: list[dict[str, object]] = [{"role": "user", "content": "go"}]
        first = client.complete(messages)
        assert upstream.calls == 1 and client.turn == 1
        assert first.tool_calls[0].name == "bash"
        # A fresh client for the same episode (worker respawn) replays turn 0.
        pool.release(lease)
        again = pool.acquire("slot-00", "replay-000000")
        respawned = pool.chat_client(again, lambda t, h: factory(0, t, h))
        replay = respawned.complete(messages)
        assert upstream.calls == 1 and replay.tool_calls == first.tool_calls
        assert respawned.turn == 1
        # A different payload under the same turn key is refused, not forwarded.
        conflicting = pool.chat_client(again, lambda t, h: factory(0, t, h))
        with pytest.raises(LLMClientError, match="409") as info:
            conflicting.complete([*messages, {"role": "user", "content": "x"}])
        assert info.value.billing == "not_billed" and conflicting.turn == 0
        assert upstream.calls == 1


def test_cancelled_reset_releases_every_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    authority = FakeAuthority()
    pool = GatewaySlotPool(authority, run_id="r")
    other = GatewaySlotPool(authority, run_id="other")
    first = pool.acquire("x", "one")
    second = pool.acquire("y", "two")

    def reset(slot_id: str) -> None:
        if slot_id == first.slot_id:
            raise asyncio.CancelledError
        authority.resets.append(slot_id)

    with monkeypatch.context() as patch:
        patch.setattr(authority, "reset_slot_budget", reset)
        with pytest.raises(asyncio.CancelledError):
            pool.stop()
        pool.stop()
        assert authority.resets.count(second.slot_id) == 2
        assert other.release(other.acquire("y", "three"))
        with pytest.raises(asyncio.CancelledError):
            other.acquire("x", "four")
    fresh = GatewaySlotPool(authority, run_id="fresh")
    assert fresh.release(fresh.acquire("x", "five"))


def test_fleet_stop_and_route_limits(tmp_path: Path) -> None:
    route = stub_route(FakeAuthority(), [], max_slots=1, max_attempts_per_slot=1)
    runner = FleetRunner(fleet_config(tmp_path, route), pool=fake_pool())
    slots = runner.gateway_slots
    assert slots is not None
    lease = slots.acquire("x", "one")
    with pytest.raises(GatewaySlotBusyError, match="capacity"):
        slots.acquire("y", "two")
    client = slots.chat_client(lease, lambda token, headers: StubChat(headers, token))
    with slots.attempt(lease), pytest.raises(LLMClientError, match="attempt capacity") as error:
        client.complete([])
    assert error.value.billing == "not_billed"
    runner.stop("graceful")
    assert slots.is_active(lease)
    runner.stop("forced", cancel_replays=True)
    assert not slots.active_leases()
    with pytest.raises(GatewayLeaseError, match="stopped"):
        slots.acquire("x", "three")


@pytest.mark.parametrize("field_name", ["max_slots", "max_attempts_per_slot"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_route_limits(field_name: str, value: Any) -> None:
    with pytest.raises(ValueError, match="positive"):
        stub_route(FakeAuthority(), [], **{field_name: value})
    with pytest.raises(ValueError, match="positive"):
        GatewaySlotPool(FakeAuthority(), run_id="r", **{field_name: value})


def test_acquire_races_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    authority = FakeAuthority()
    pool = GatewaySlotPool(authority, run_id="r")
    barrier = threading.Barrier(2, timeout=5)

    def reset(slot_id: str) -> None:
        if not authority.resets:
            barrier.wait()
            barrier.wait()
        authority.resets.append(slot_id)

    monkeypatch.setattr(authority, "reset_slot_budget", reset)
    with ThreadPoolExecutor(2) as executor:
        acquired = executor.submit(pool.acquire, "x", "one")
        barrier.wait()
        stopped = executor.submit(pool.stop)
        barrier.wait()
        lease = acquired.result(timeout=5)
        stopped.result(timeout=5)
    assert authority.resets == [lease.slot_id] * 2
    with pytest.raises(GatewayLeaseError, match="stopped"):
        pool.acquire("x", "two")


def test_stop_during_last_unpin_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    authority = FakeAuthority()
    pool = GatewaySlotPool(authority, run_id="r")
    other = GatewaySlotPool(authority, run_id="other")
    lease = pool.acquire("x", "one")
    barrier = threading.Barrier(2, timeout=5)

    def reset(slot_id: str) -> None:
        authority.resets.append(slot_id)
        barrier.wait()
        barrier.wait()

    def send() -> None:
        with pool.attempt(lease):
            barrier.wait()
            barrier.wait()

    with monkeypatch.context() as patch, ThreadPoolExecutor(1) as executor:
        patch.setattr(authority, "reset_slot_budget", reset)
        future = executor.submit(send)
        barrier.wait()
        pool.stop()
        barrier.wait()
        barrier.wait()
        pool.stop()
        with pytest.raises(GatewaySlotBusyError):
            other.acquire("x", "two")
        barrier.wait()
        future.result(timeout=5)
    assert authority.resets == [lease.slot_id] * 2
    assert other.release(other.acquire("x", "two"))


def test_concurrent_same_key_failure_then_retry() -> None:
    pool = GatewaySlotPool(FakeAuthority(), run_id="r", retry_backoff_s=0)
    lease = pool.acquire("x", "one")
    barrier = threading.Barrier(2, timeout=5)

    def send() -> list[str]:
        keys: list[str] = []

        def make(token: str, headers: Mapping[str, str]) -> StubChat:
            keys.append(headers[TURN_KEY_HEADER])
            # The first construction only reads model_info. Synchronize both actual sends.
            if len(keys) == 2:
                barrier.wait()
                return StubChat(headers, token, LLMClientError("retry", billing="ambiguous"))
            return StubChat(headers, token)

        pool.chat_client(lease, make).complete([])
        return keys[1:]

    with ThreadPoolExecutor(2) as executor:
        futures = [executor.submit(send) for _ in range(2)]
        assert [f.result(timeout=5) for f in futures] == [
            [lease.headers(0)[TURN_KEY_HEADER]] * 2
        ] * 2
    assert pool.completed_turns(lease) == 1


def test_graceful_stop_between_gateway_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[tuple[int, str, dict[str, str]]] = []
    runner = FleetRunner(
        fleet_config(tmp_path, stub_route(FakeAuthority(), built)), pool=fake_pool()
    )
    slots = runner.gateway_slots
    assert slots is not None
    complete = GatewayChatClient.complete
    turns = 0

    def turn(self: GatewayChatClient, *args: Any, **kwargs: Any) -> ChatCompletion:
        nonlocal turns
        result = complete(self, *args, **kwargs)
        turns += 1
        if turns == 1:
            runner.stop("graceful")
            assert slots is not None
            with pytest.raises(GatewayLeaseError, match="pool stopped"):
                slots.acquire("other", "new")
            return replace(result, tool_calls=(ChatToolCall("bash1", "bash", {"cmd": "true"}, ""),))
        return result

    monkeypatch.setattr(GatewayChatClient, "complete", turn)
    summary = runner.run()
    assert turns == 2
    assert summary.verdicts == {"no_patch": 1}
    assert not slots.active_leases()


def test_cancelled_final_gateway_reset_stops_ticker(tmp_path: Path) -> None:
    tickers: list[threading.Thread] = []

    class Authority(FakeAuthority):
        def reset_slot_budget(self, slot_id: str) -> None:
            if slot_id == "fleet-held" and slot_id in self.resets:
                tickers.extend(t for t in threading.enumerate() if t.name == "fleet-status")
                raise asyncio.CancelledError("final reset")
            super().reset_slot_budget(slot_id)

    runner = FleetRunner(fleet_config(tmp_path, stub_route(Authority(), [])), pool=fake_pool())
    slots = runner.gateway_slots
    assert slots is not None
    slots.acquire("held", "extra")
    with pytest.raises(asyncio.CancelledError, match="final reset"):
        runner.run()
    assert runner._phase == "stopped"
    assert tickers and not any(t.is_alive() for t in tickers)
    assert not slots.active_leases()


def test_run_binding_only_during_successful_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    upstream = Upstream()
    with upstream.serve() as url, real_gateway(url, token_budget=100_000) as gateway:
        pool = GatewaySlotPool(gateway, run_id="retired", slot_prefix="")

        def fail(slot_id: str) -> None:
            raise RuntimeError(slot_id)

        with monkeypatch.context() as patch:
            patch.setattr(gateway, "reset_slot_budget", fail)
            with pytest.raises(GatewayLeaseError, match="setup failed"):
                pool.acquire("shared", "failed")
            assert gateway.slot_run("shared") is None
        lease = pool.acquire("shared", "ok")
        assert gateway.slot_run("shared") == "retired"
        assert pool.release(lease)
        assert gateway.slot_run("shared") is None
        client = OpenAICompatibleLLMClient(
            gateway.url + "/v1",
            MODEL,
            api_key=gateway.slot_token("shared"),
            max_tokens=64,
            timeout_s=10.0,
        )
        client.complete([{"role": "user", "content": "hi"}])
        assert upstream.run_ids == [""]


def test_blank_gateway_run_id(tmp_path: Path) -> None:
    from swarmlab.cluster.gateway_cli import load_gateway

    gateway = load_gateway(
        tmp_path / "missing.env",
        {
            "SWARMLAB_RUN_ID": "",
            "SWARMLAB_UPSTREAM_URL": "https://example.org",
            "SWARMLAB_POOL_API_KEY": "dummy-upstream-key",
        },
    )
    assert gateway.config.run_id is None


def test_gateway_strips_folded_headers() -> None:
    upstream = Upstream()
    with upstream.serve() as url, real_gateway(url, token_budget=10000) as gateway:
        for value in ("ok", "a\r b", "a\n b", "a\r\n b"):
            gateway.forward_to_upstream(
                method="POST",
                path="/v1/chat/completions",
                request_headers={"X-Request-Id": value},
                body=b"{}",
                session_key="test",
                timeout_seconds=5,
            )
    assert upstream.request_ids == ["ok", None, None, None]
