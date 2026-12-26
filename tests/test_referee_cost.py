"""Per-call referee evidence, read back from FleetRunner's real telemetry store."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import io
import json
import math
import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from email.message import Message
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from swarmlab.cluster.fleet_runner import FleetRunner
from swarmlab.cluster.gateway_lease import GatewayChatClient
from swarmlab.core.referee import RefereeConfig
from swarmlab.harness.live_agent import (
    AgentLimits,
    BudgetExceededError,
    BudgetMeter,
    ChatClient,
    ChatCompletion,
    LLMClientError,
    LLMUsage,
    ModelPricing,
    OpenAICompatibleLLMClient,
    TurnRefereeHook,
    TurnRefereeInput,
    TurnRefereeResult,
    supports_session_affinity,
)
from swarmlab.harness.referee_adapter import make_two_gate_referee_factory
from swarmlab.telemetry.schema import EventKind, SwarmEvent
from swarmlab.telemetry.store import TelemetryStore
from test_gateway_lease import fake_pool, fleet_config, lease_for
from test_live_agent_and_rlvr import FakeLLM
from test_two_stage_witness import ScriptedChatClient

_PRICE = ModelPricing(2, 6)
_POLICY = RefereeConfig(min_turns=1, min_tool_calls=1, stall_window=2)
_REPLY = '{"action":"continue","confidence":90,"reason":"scripted"}'
_PAID = {"judge_calls": 1, "cost_source": "provider", "cost_usd": 0.02}
_PRICED = {"judge_calls": 1, "cost_source": "pricing", "cost_usd": 0.00026}
_NONE = {"judge_calls": 0, "cost_source": "no_call", "cost_usd": 0.0}
_REFUSED = {"judge_calls": 1, "cost_source": "not_billed", "cost_usd": 0.0}
_FREE = {"judge_calls": 1, "cost_source": "free", "cost_usd": 0.0}
_UNKNOWN = {"judge_calls": 1, "cost_source": "unknown"}
_OPAQUE = {"cost_source": "unknown"}


def _body(message: dict[str, object], cost: float | None, *, missing: bool = False) -> io.BytesIO:
    usage: dict[str, object] = {} if missing else {"prompt_tokens": 100, "completion_tokens": 10}
    if cost is not None and not missing:
        usage["cost"] = cost
    return io.BytesIO(json.dumps({"choices": [{"message": message}], "usage": usage}).encode())


def _client(
    model: str,
    send: Callable[[urllib.request.Request], io.BytesIO],
    *,
    free: bool = False,
    price: ModelPricing = _PRICE,
) -> OpenAICompatibleLLMClient:
    client = OpenAICompatibleLLMClient(
        "http://127.0.0.1:1/v1", model, pricing=price, is_free_route=free
    )

    def open_request(request: urllib.request.Request, *, timeout: float) -> io.BytesIO:
        return send(request)

    vars(client)["_opener"] = SimpleNamespace(open=open_request)
    return client


def _run(
    tmp_path: Path,
    factory: Callable[[], TurnRefereeHook],
    count: int = 1,
    *,
    max_turns: int = 3,
    cap: float = 1.0,
    companion_turn: int | None = None,
    outside_leg: float = 0.0,
    sequential: bool = False,
    open_usd: float = 0.0,
    fleet_cap: float | None = None,
    third_turn: Callable[[], None] | None = None,
) -> tuple[list[SwarmEvent], float]:
    def actor(index: int) -> ChatClient:
        tool = {
            "id": "read",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": json.dumps({"path": f"actor{index}.txt"}),
            },
        }

        calls = 0

        def send(_: urllib.request.Request) -> io.BytesIO:
            nonlocal calls
            calls += 1
            if calls == 3 and third_turn is not None:
                third_turn()
            # A previous hook (including a throwing one) must have left this context.
            assert all(
                var.name not in ("judge_turn", "judge_frame") for var in contextvars.copy_context()
            )
            return _body({"content": None, "tool_calls": [tool]}, 0.01)

        return _client(f"actor{index}", send)

    db = tmp_path / "events.sqlite"
    config = fleet_config(
        tmp_path,
        None,
        episodes=count,
        concurrency=1 if sequential else count,
        limits=AgentLimits(max_turns=max_turns, per_run_budget_usd=cap),
        max_budget_usd=cap if fleet_cap is None else fleet_cap,
        llm_factory=actor,
        referee_hook_factory=factory,
        telemetry_db=db,
    )
    runner = FleetRunner(config, pool=fake_pool())
    summary = runner.run()
    assert summary.episodes_finished == count and not summary.errors
    assert abs(runner.budget.reserved_usd - open_usd) < 1e-14
    assert math.isclose(runner.budget.spent_usd, summary.cost_usd + outside_leg, rel_tol=1e-14)
    with TelemetryStore(db) as store:
        events = list(store.iter_events(config.run_id))
    assert sum(e.kind is EventKind.LEG_COMPLETED for e in events) == count
    keys = [
        (e.payload["rollout_id"], e.payload["turn"])
        for e in events
        if e.payload["event"].startswith("referee.")
    ]
    assert len(keys) == len(set(keys)) <= count + int(companion_turn is not None)
    return events, runner.budget.held_usd


def _check(
    events: list[SwarmEvent],
    evidence: Mapping[str, object] | None,
    *,
    gate: str = "gate2_continue",
    reason: str = "scripted",
    confidence: int = 90,
    extra: float = 0,
    index: int = 0,
    companion_turn: int | None = None,
    max_turns: int = 3,
) -> None:
    (leg,) = (
        e
        for e in events
        if e.kind is EventKind.LEG_COMPLETED and e.payload["leg_id"].endswith(f"-{index:06d}")
    )
    rollout = leg.payload["leg_id"]
    own = [e for e in events if e.payload.get("rollout_id") == rollout]
    turns = [e for e in own if e.kind is EventKind.LLM_TURN]
    refs = [e for e in own if e.payload["event"].startswith("referee.")]
    stop = gate in ("gate1_stop", "gate2_stop")
    assert [e.payload["turn"] for e in turns] == list(range(2 if stop else max_turns))
    assert all(e.model_id == f"actor{index}" and e.payload["cost_usd"] == 0.01 for e in turns)
    assert len(refs) == int(evidence is not None) + int(companion_turn is not None)
    spent = sum(e.payload["cost_usd"] for e in turns)
    if evidence is not None:
        (ref,) = (r for r in refs if r.payload["turn"] == 2)
        assert turns[1].seq < ref.seq < leg.seq
        assert ref.kind is EventKind.METRIC_SAMPLE and ref.model_id == turns[1].model_id
        expected: dict[str, object] = {
            "rollout_id": rollout,
            "problem_id": "gw-toy",
            "turn": 2,
            "step": 2,
            **evidence,
        }
        if gate == "error":
            expected.update(
                event="referee.error",
                name="referee_error",
                value=1.0,
                error="TypeError" if reason.startswith("expected ") else "RuntimeError",
                detail=reason,
            )
        else:
            action = "stop_plateau" if stop else "continue"
            expected.update(
                event="referee.verdict",
                name=f"referee_verdict:{action}",
                value=float(confidence),
                max_turns=max_turns,
                tool_calls=2,
                turns_without_edit=2,
                stop=stop,
                action=action,
                gate=gate,
                confidence=confidence,
                reason=reason,
            )
        assert ref.payload == expected
        if companion_turn is not None:
            (other,) = (r for r in refs if r.payload["turn"] == companion_turn)
            assert turns[companion_turn - 1].seq < other.seq < leg.seq
            assert other.kind is EventKind.METRIC_SAMPLE and other.model_id == ref.model_id
            repeated = {
                k: v
                for k, v in expected.items()
                if k not in ("judge_calls", "cost_usd", "cost_source")
            }
            repeated.update(
                turn=companion_turn,
                step=companion_turn,
                tool_calls=companion_turn,
                turns_without_edit=companion_turn,
                **_UNKNOWN,
            )
            assert other.payload == repeated and type(other.payload["judge_calls"]) is int
        if "judge_calls" in evidence:
            assert type(ref.payload["judge_calls"]) is int
        if "cost_usd" in evidence:
            assert type(ref.payload["cost_usd"]) is float
            spent += ref.payload["cost_usd"]
    assert math.isclose(leg.payload["spent_usd"], spent + extra, rel_tol=1e-14)


@pytest.mark.parametrize(
    ("case", "evidence", "gate", "reason", "confidence", "hold"),
    [
        ("paid", _PAID, "gate2_continue", "scripted", 90, False),
        ("stop", _PAID, "gate2_stop", "scripted", 90, False),
        ("garbled", _PAID, "gate2_fallback", "invalid referee response", 0, False),
        ("zero", _PRICED, "gate2_continue", "scripted", 90, False),
        ("tokens", _PRICED, "gate2_continue", "scripted", 90, False),
        ("free", _FREE, "gate2_continue", "scripted", 90, False),
        ("free_paid", _UNKNOWN, "gate2_continue", "scripted", 90, False),
        ("free_missing", _UNKNOWN, "gate2_continue", "scripted", 90, False),
        ("pass", None, "", "", 0, False),
        ("disabled", None, "", "", 0, False),
        ("gate1", _NONE, "gate1_stop", "2 turns without edit", 100, False),
        ("budget", _NONE, "gate2_fallback", "judge error: BudgetExceededError", 0, False),
        ("refused", _REFUSED, "gate2_fallback", "judge error: LLMClientError", 0, False),
        ("dns", _REFUSED, "gate2_fallback", "judge error: LLMClientError", 0, False),
        ("bare", _UNKNOWN, "gate2_fallback", "judge error: LLMClientError", 0, False),
        ("refused_read", _UNKNOWN, "gate2_fallback", "judge error: LLMClientError", 0, False),
        ("400", _UNKNOWN, "gate2_fallback", "judge error: LLMClientError", 0, False),
        ("500", _UNKNOWN, "gate2_fallback", "judge error: LLMClientError", 0, True),
        ("timeout", _UNKNOWN, "gate2_fallback", "judge error: LLMClientError", 0, True),
        ("lost", _UNKNOWN, "gate2_fallback", "judge error: LLMClientError", 0, True),
        ("broken", _UNKNOWN, "gate2_fallback", "judge error: LLMClientError", 0, True),
        ("missing", _UNKNOWN, "gate2_continue", "scripted", 90, True),
        ("retry_refused", _UNKNOWN, "gate2_fallback", "judge error: LLMClientError", 0, True),
        ("retry_budget", _UNKNOWN, "gate2_fallback", "judge error: BudgetExceededError", 0, True),
        ("retry_paid", _UNKNOWN, "gate2_continue", "scripted", 90, True),
        ("always_refused", _REFUSED, "gate2_fallback", "judge error: LLMClientError", 0, False),
    ],
)
def test_referee_call(
    tmp_path: Path,
    case: str,
    evidence: Mapping[str, object] | None,
    gate: str,
    reason: str,
    confidence: int,
    hold: bool,
) -> None:
    attempts = 0

    def send(request: urllib.request.Request) -> io.BytesIO:
        nonlocal attempts
        attempts += 1
        if case == "timeout" or (case.startswith("retry_") and attempts == 1):
            raise TimeoutError
        if case == "bare":
            raise ConnectionRefusedError
        if case == "refused":
            raise urllib.error.URLError(ConnectionRefusedError())
        if case in ("retry_refused", "always_refused", "dns"):
            raise urllib.error.URLError(
                socket.gaierror() if case == "dns" else ConnectionRefusedError()
            )
        if case in ("400", "500"):
            raise urllib.error.HTTPError(
                request.full_url, int(case), "failed", Message(), io.BytesIO()
            )
        if case == "refused_read":

            class BrokenBody(io.BytesIO):
                def read(self, size: int | None = -1, /) -> bytes:
                    raise urllib.error.URLError(ConnectionRefusedError())

            return BrokenBody()
        if case == "lost":
            raise ConnectionResetError
        if case == "broken":
            return io.BytesIO(b"{")
        text = {"stop": _REPLY.replace("continue", "stop_plateau"), "garbled": "{"}.get(
            case, _REPLY
        )
        cost = {"tokens": None, "zero": 0.0, "free": 0.0}.get(case, 0.02)
        return _body({"content": text}, cost, missing=case.endswith("missing"))

    price = {"budget": ModelPricing(1000, 1000), "retry_budget": ModelPricing(2, 160)}.get(
        case, _PRICE
    )
    client = _client("judge", send, free=case.startswith("free"), price=price)
    judge: ChatClient = client
    if case.startswith("retry_") or case == "always_refused":
        judge = GatewayChatClient(
            lease_for("episode", "dummy"), lambda _token, _headers: client, retry_backoff_s=0
        )
    # Wrapping complete must retain the signature used for request routing.
    assert supports_session_affinity(judge)
    policy = RefereeConfig(
        enabled=case != "disabled",
        min_turns=1,
        min_tool_calls=1,
        stall_window=5 if case == "pass" else 2,
        gate1_only=case == "gate1",
    )
    events, held = _run(tmp_path, make_two_gate_referee_factory(policy, llm_client=judge))
    # Gateway does not retry definite refusals, even with retries enabled.
    assert attempts == (
        2 if case in ("retry_paid", "retry_refused") else int(evidence not in (None, _NONE))
    )
    assert (held > 0) is hold
    _check(
        events,
        evidence,
        gate=gate,
        reason=reason,
        confidence=confidence,
        extra=held + (0.02 if case == "retry_paid" else 0),
    )


@pytest.mark.parametrize(
    ("case", "evidence", "gate"),
    [
        ("before", _OPAQUE, "error"),
        ("after", _PAID, "error"),
        ("wrong_type", _PAID, "error"),
        ("free_pass", _FREE, "gate1_pass"),
        ("free_disabled", _FREE, "disabled"),
        ("free_throttle", _FREE, "gate2_throttled"),
        ("two", _OPAQUE, "custom"),
        ("opaque", _OPAQUE, "custom"),
        ("timeout", _UNKNOWN, "custom"),
        ("gateway", _UNKNOWN, "custom"),
        ("silent", _PAID, "gate1_pass"),
    ],
)
def test_custom_hook(tmp_path: Path, case: str, evidence: Mapping[str, object], gate: str) -> None:
    attempts = 0

    def send(_: urllib.request.Request) -> io.BytesIO:
        nonlocal attempts
        attempts += 1
        if case == "timeout" or (case == "gateway" and attempts == 1):
            raise TimeoutError
        return _body({"content": _REPLY}, 0.0 if case.startswith("free_") else 0.02)

    inner = _client("judge", send, free=case.startswith("free_"))
    client: ChatClient = inner
    if case == "gateway":
        client = GatewayChatClient(
            lease_for("custom", "dummy"), lambda _token, _headers: inner, retry_backoff_s=0
        )

    def hook(turn: TurnRefereeInput) -> TurnRefereeResult:
        if turn.turn != 2:
            return TurnRefereeResult(False)
        if case == "before":
            raise RuntimeError("scripted")
        for _ in range({"two": 2, "opaque": 0}.get(case, 1)):
            try:
                client.complete([{"role": "user", "content": "judge"}], budget=turn.budget)
            except LLMClientError:
                assert case == "timeout"
        if case == "wrong_type":
            return cast(TurnRefereeResult, object())
        if case == "after":
            raise RuntimeError("scripted")
        return TurnRefereeResult(False, gate=gate, confidence=90, reason="scripted")

    events, held = _run(tmp_path, lambda: hook)
    assert (held > 0) == (case in ("timeout", "gateway"))
    _check(
        events,
        evidence,
        gate=gate,
        reason="expected TurnRefereeResult, got object" if case == "wrong_type" else "scripted",
        extra=held + {"two": 0.04, "gateway": 0.02}.get(case, 0),
    )


def test_shared_judge_and_fleet_meter(tmp_path: Path) -> None:
    overlap = threading.Barrier(2, timeout=5)

    def send(request: urllib.request.Request) -> io.BytesIO:
        overlap.wait()
        body = request.data
        assert isinstance(body, bytes)
        assert (b"actor0.txt" in body) != (b"actor1.txt" in body)
        return _body({"content": _REPLY}, 0.02 if b"actor0.txt" in body else 0.01)

    client = _client("judge", send)
    events, held = _run(tmp_path, make_two_gate_referee_factory(_POLICY, llm_client=client), 2)
    assert held == 0
    _check(events, _PAID)
    _check(events, {**_PAID, "cost_usd": 0.01}, index=1)


def test_paid_loopback_to_store(tmp_path: Path) -> None:
    server = FakeLLM([{"content": _REPLY}], cost=0.02).start()
    try:
        client = OpenAICompatibleLLMClient(server.url, "judge", pricing=_PRICE)
        events, held = _run(tmp_path, make_two_gate_referee_factory(_POLICY, llm_client=client))
        assert len(server.requests) == 1 and server.requests[0]["model"] == "judge"
        assert held == 0
        _check(events, _PAID)
    finally:
        server.stop()


@pytest.mark.parametrize(
    "usage",
    [
        LLMUsage(1, 1, 2, 0.1, "free"),
        LLMUsage(1, 1, 2, 0.0, "provider"),
        LLMUsage(1, 1, 2, -1.0, "pricing"),
        LLMUsage(1, 1, 2, True, "provider"),
        LLMUsage(1, 1, 2, math.inf, "provider"),
        LLMUsage(1, 1, 2, math.nan, "pricing"),
        LLMUsage(1, 1, 2, 10**400, "provider"),
        cast(LLMUsage, SimpleNamespace(cost_source="free", cost_usd=0.0)),
    ],
)
def test_unusable_client_evidence(tmp_path: Path, usage: LLMUsage) -> None:
    client = ScriptedChatClient([ChatCompletion(_REPLY, (), usage, "stop", 1, "judge")])
    events, held = _run(tmp_path, make_two_gate_referee_factory(_POLICY, llm_client=client))
    assert held == 0 and client.calls == 1
    _check(events, _UNKNOWN)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_callable_judge_is_not_itself_a_completion(tmp_path: Path, count: int) -> None:
    client = _client("judge", lambda _: _body({"content": _REPLY}, 0.02))

    def factory() -> TurnRefereeHook:
        budget: BudgetMeter | None = None

        def judge(messages: list[dict[str, object]]) -> str:
            for _ in range(count):
                client.complete(messages, budget=budget)
            return "{"

        referee = make_two_gate_referee_factory(_POLICY, llm_client=judge)()

        def hook(turn: TurnRefereeInput) -> TurnRefereeResult:
            nonlocal budget
            budget = turn.budget
            return referee(turn)

        return hook

    events, held = _run(tmp_path, factory)
    assert held == 0
    _check(
        events,
        _PAID if count == 1 else _OPAQUE,
        gate="gate2_fallback",
        confidence=0,
        reason="invalid referee response",
        extra=0.04 if count == 2 else 0,
    )


@pytest.mark.parametrize(
    ("first", "last"),
    [
        ("timeout", "paid"),
        ("400", "paid"),
        ("timeout", "refused"),
        ("400", "refused"),
        ("timeout", "budget"),
        ("400", "budget"),
        ("paid", "budget"),
        ("paid", "free"),
        ("paid", "paid"),
        ("paid", "refused"),
        ("other", "paid"),
        ("refused", "paid"),
        ("refused", "refused"),
        ("paid", "rewrite"),
        ("budget", "synthetic"),
    ],
)
def test_wrapped_attempts(tmp_path: Path, first: str, last: str) -> None:
    def client(case: str) -> OpenAICompatibleLLMClient:
        def send(request: urllib.request.Request) -> io.BytesIO:
            if case == "timeout":
                raise TimeoutError
            if case == "other":
                raise RuntimeError
            if case == "400":
                raise urllib.error.HTTPError(
                    request.full_url, 400, "failed", Message(), io.BytesIO()
                )
            if case == "refused":
                raise urllib.error.URLError(ConnectionRefusedError())
            return _body({"content": _REPLY}, 0 if case == "free" else 0.02)

        return _client(
            "judge",
            send,
            free=case == "free",
            price=ModelPricing(1000, 1000) if case == "budget" else _PRICE,
        )

    class Wrapper:
        model_info = client(first).model_info

        def complete(
            self,
            messages: Sequence[Mapping[str, object]],
            *,
            tools: Sequence[Mapping[str, object]] | None = None,
            budget: BudgetMeter | None = None,
        ) -> ChatCompletion:
            with contextlib.suppress(RuntimeError):
                client(first).complete(messages, budget=budget)
            if last in ("rewrite", "synthetic"):
                return ChatCompletion(
                    _REPLY, (), LLMUsage(1, 1, 2, 0.0, "free"), "stop", 1, "judge"
                )
            return client(last).complete(messages, budget=budget)

    events, held = _run(tmp_path, make_two_gate_referee_factory(_POLICY, llm_client=Wrapper()))
    assert (held > 0) == (first in ("timeout", "other"))
    known = {("refused", "paid"): _PAID, ("refused", "refused"): _REFUSED}.get((first, last))
    extra = held + (0 if known else (first, last).count("paid") * 0.02)
    if last in ("budget", "refused"):
        error = "BudgetExceededError" if last == "budget" else "LLMClientError"
        _check(
            events,
            known or _UNKNOWN,
            gate="gate2_fallback",
            confidence=0,
            reason=f"judge error: {error}",
            extra=extra,
        )
    else:
        _check(events, known or _UNKNOWN, extra=extra)


@pytest.mark.parametrize(
    "case",
    [
        "parallel",
        "pool",
        "thread",
        "mixed",
        "thread_budget",
        "outside_budget",
        "only_budget",
        "outside_silent",
        "outside_paid",
        "wrapped",
        "thread_wrapped",
        "callback",
        "generator",
        "stale_frame",
    ],
)
def test_hook_boundaries(tmp_path: Path, case: str) -> None:
    barrier = threading.Barrier(2, timeout=5)

    def send(_: urllib.request.Request) -> io.BytesIO:
        if case == "parallel":
            barrier.wait()
        return _body({"content": _REPLY}, 0.02)

    paid = _client("judge", send)
    expensive = _client("judge", send, price=ModelPricing(1000, 1000))
    adapter = make_two_gate_referee_factory(replace(_POLICY, gate1_only=True))()

    def hook(turn: TurnRefereeInput) -> TurnRefereeResult:
        if turn.turn != 2:
            return TurnRefereeResult(False)
        budget = turn.budget
        assert budget is not None

        def call() -> ChatCompletion:
            return paid.complete([], budget=budget)

        if case == "parallel":

            async def together() -> None:
                await asyncio.gather(asyncio.to_thread(call), asyncio.to_thread(call))

            asyncio.run(together())
        elif case == "thread":
            worker = threading.Thread(target=call)
            worker.start()
            worker.join()
        elif case.startswith("outside"):
            assert budget.reserve(0.01)
            budget.settle(0.01, 0.01)
        elif case == "generator":
            list(call() for _ in range(2))
        elif case == "stale_frame":
            contexts: list[contextvars.Context] = []

            def refuse(_: urllib.request.Request) -> io.BytesIO:
                contexts.append(contextvars.copy_context())
                raise urllib.error.URLError(ConnectionRefusedError())

            with pytest.raises(LLMClientError):
                _client("judge", refuse).complete([], budget=budget)
            contexts[0].run(call)
        elif case not in ("wrapped", "only_budget"):
            with ThreadPoolExecutor(1) as pool:
                future = pool.submit(call)
                if case == "callback":
                    future.add_done_callback(lambda _: call())
                future.result()
        if case.endswith("wrapped"):
            return adapter(turn)
        if case in ("mixed", "outside_paid"):
            call()
        if case.endswith("budget"):
            with pytest.raises(BudgetExceededError):
                expensive.complete([], budget=budget)
        return TurnRefereeResult(
            False,
            gate="gate1_pass" if case in ("pool", "thread", "outside_silent") else "custom",
            confidence=90,
            reason="scripted",
        )

    events, held = _run(tmp_path, lambda: hook)
    assert held == 0
    if case.endswith("wrapped"):
        _check(
            events,
            _OPAQUE,
            gate="gate1_stop",
            reason="2 turns without edit",
            confidence=100,
            extra=0.02 if case == "thread_wrapped" else 0,
        )
    elif case == "only_budget":
        _check(events, _OPAQUE, gate="custom")
    elif case == "outside_silent":
        _check(events, _OPAQUE, gate="gate1_pass", extra=0.01)
    elif case in ("pool", "thread"):
        _check(events, _PAID, gate="gate1_pass")
    else:
        extra = {
            "stale_frame": 0.02,
            "thread_budget": 0.02,
            "outside_budget": 0.01,
            "outside_paid": 0.03,
        }.get(case, 0.04)
        _check(events, _OPAQUE, gate="custom", extra=extra)


@pytest.mark.parametrize(
    "usage",
    [
        {"cost": False},
        {"cost": -1},
        {"cost": "0"},
        {"cost": None},
        {"prompt_tokens": -1},
        {"completion_tokens": True},
        {"total_tokens": -1},
        {"junk": 1},
    ],
)
def test_bad_free_usage(tmp_path: Path, usage: Mapping[str, object]) -> None:
    raw = (
        dict(usage) if "junk" in usage else {"prompt_tokens": 100, "completion_tokens": 10, **usage}
    )

    def send(_: urllib.request.Request) -> io.BytesIO:
        return io.BytesIO(
            json.dumps({"choices": [{"message": {"content": _REPLY}}], "usage": raw}).encode()
        )

    events, held = _run(
        tmp_path,
        make_two_gate_referee_factory(_POLICY, llm_client=_client("judge", send, free=True)),
    )
    assert held == 0
    _check(events, _UNKNOWN)


@pytest.mark.parametrize("case", ["none", "callable", "opaque"])
def test_zero_attestation(tmp_path: Path, case: str) -> None:
    def judge(_: list[dict[str, object]]) -> str:
        assert case == "opaque"
        return "{"

    events, held = _run(
        tmp_path,
        make_two_gate_referee_factory(
            replace(_POLICY, gate1_only=case == "callable"),
            llm_client=None if case == "none" else judge,
        ),
        max_turns=2 if case == "none" else 3,
    )
    assert held == 0
    if case == "opaque":
        _check(
            events, _OPAQUE, gate="gate2_fallback", confidence=0, reason="invalid referee response"
        )
    elif case == "none":
        _check(
            events,
            _NONE,
            gate="gate2_fallback",
            reason="gate2 unavailable",
            confidence=0,
            max_turns=2,
        )
    else:
        _check(events, _NONE, gate="gate1_stop", reason="2 turns without edit", confidence=100)


@pytest.mark.parametrize("follow", [False, True])
def test_redirect_after_post(tmp_path: Path, follow: bool) -> None:
    seen: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen.append(self.rfile.read(int(self.headers["Content-Length"])))
            if not follow:
                self.server.server_close()
            self.send_response(302)
            self.send_header("Location", "/v1/again")
            self.end_headers()

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(_body({"content": _REPLY}, 0.02).getvalue())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.timeout = 5

        def serve() -> None:
            server.handle_request()
            if follow:
                server.handle_request()

        worker = threading.Thread(target=serve)
        worker.start()
        client = OpenAICompatibleLLMClient(
            f"http://127.0.0.1:{server.server_port}/v1", "judge", pricing=_PRICE
        )
        events, held = _run(tmp_path, make_two_gate_referee_factory(_POLICY, llm_client=client))
        worker.join()
    assert held == 0 and len(seen) == 1 and seen[0]
    if follow:
        _check(events, _UNKNOWN, extra=0.02)
    else:
        _check(
            events,
            _UNKNOWN,
            gate="gate2_fallback",
            reason="judge error: LLMClientError",
            confidence=0,
        )


@pytest.mark.parametrize(
    "case",
    [
        "int",
        "integer_paid",
        "hold",
        "conflict",
        "double",
        "released",
        "refused",
        "spoof",
        "retry",
        "retry_refusal",
        "broken_usage",
    ],
)
def test_custom_billing_record(tmp_path: Path, case: str) -> None:
    attempts = 0

    class Client:
        model_info = _client("judge", lambda _: io.BytesIO()).model_info

        def complete(
            self,
            messages: Sequence[Mapping[str, object]],
            *,
            tools: Sequence[Mapping[str, object]] | None = None,
            budget: BudgetMeter | None = None,
        ) -> ChatCompletion:
            nonlocal attempts
            attempts += 1
            assert budget is not None
            if case == "integer_paid":
                assert budget.reserve(1.1)
                budget.settle(1.1, 1.0)
                return ChatCompletion(
                    _REPLY, (), LLMUsage(1, 1, 2, 1, "provider"), "stop", 1, "judge"
                )
            if case == "broken_usage":

                class BadReply:
                    content = _REPLY

                    @property
                    def usage(self) -> LLMUsage:
                        raise RuntimeError

                return cast(ChatCompletion, BadReply())
            if case == "retry_refusal" and attempts == 2:
                raise BudgetExceededError
            if case == "spoof" or (case.startswith("retry") and attempts == 1):
                exc = LLMClientError("ambiguous")
                vars(exc)["pre_send"] = True
                raise exc
            for _ in range(2 if case == "double" else 1):
                assert budget.reserve(0.01)
                if case == "hold":
                    budget.hold(0.01)
                elif case == "released":
                    budget.release(0.01)
                else:
                    budget.settle(0.01, 0.01 if case in ("conflict", "refused") else 0.0)
            if case == "refused":
                raise BudgetExceededError
            return ChatCompletion(_REPLY, (), LLMUsage(1, 1, 2, 0, "free"), "stop", 1, "judge")

    client = Client()
    judge: ChatClient = client
    if case.startswith("retry"):
        judge = GatewayChatClient(
            lease_for("custom", "dummy"), lambda _token, _headers: client, retry_backoff_s=0
        )
    events, held = _run(tmp_path, make_two_gate_referee_factory(_POLICY, llm_client=judge), cap=2.0)
    assert held == (0.01 if case == "hold" else 0.0)
    if case == "integer_paid":
        _check(events, {**_PAID, "cost_usd": 1.0})
    elif case in ("refused", "spoof", "retry_refusal"):
        error = "LLMClientError" if case == "spoof" else "BudgetExceededError"
        _check(
            events,
            _UNKNOWN,
            gate="gate2_fallback",
            confidence=0,
            reason=f"judge error: {error}",
            extra=0.01 if case == "refused" else 0,
        )
    else:
        _check(
            events, _FREE if case == "int" else _UNKNOWN, extra=0.01 if case == "conflict" else held
        )


def test_inflight_at_hook_return(tmp_path: Path) -> None:
    started, release = threading.Event(), threading.Event()

    def send(_: urllib.request.Request) -> io.BytesIO:
        started.set()
        assert release.wait(10)
        return _body({"content": _REPLY}, 0.02)

    client = _client("judge", send)
    with ThreadPoolExecutor(1) as pool:

        def hook(turn: TurnRefereeInput) -> TurnRefereeResult:
            if turn.turn != 2:
                return TurnRefereeResult(False)
            pool.submit(contextvars.copy_context().run, client.complete, [])
            assert started.wait(5)
            return TurnRefereeResult(False, gate="custom", confidence=90, reason="scripted")

        try:
            events, held = _run(tmp_path, lambda: hook)
            assert held == 0
            _check(events, _UNKNOWN, gate="custom")
        finally:
            release.set()


class _Forward:
    """An ordinary client that delegates to another client at dispatch time."""

    def __init__(self, send: Callable[[BudgetMeter], ChatCompletion]) -> None:
        self.send = send
        self.model_info = _client("judge", lambda _: io.BytesIO()).model_info

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        assert budget is not None
        return self.send(budget)


@pytest.mark.parametrize("case", ["paid", "refused", "400", "timeout", "pending"])
def test_hedge_finishes_after_gateway_refusal(tmp_path: Path, case: str) -> None:
    started, release = threading.Event(), threading.Event()
    pending: list[Future[ChatCompletion]] = []

    def slow(request: urllib.request.Request) -> io.BytesIO:
        started.set()
        assert release.wait(5)
        if case == "refused":
            raise urllib.error.URLError(ConnectionRefusedError())
        if case == "400":
            raise urllib.error.HTTPError(request.full_url, 400, "failed", Message(), io.BytesIO())
        if case == "timeout":
            raise TimeoutError
        return _body({"content": _REPLY}, 0.02)

    hedge = _client("judge", slow)
    expensive = _client("judge", slow, price=ModelPricing(1000, 1000))
    with ThreadPoolExecutor(1) as pool:

        def race(budget: BudgetMeter) -> ChatCompletion:
            pending.append(
                pool.submit(
                    contextvars.copy_context().run,
                    hedge.complete,
                    [],
                    budget=None if case == "pending" else budget,
                )
            )
            assert started.wait(5)
            return expensive.complete([], budget=budget)

        gateway = GatewayChatClient(
            lease_for("hedge", "dummy"), lambda _token, _headers: _Forward(race), retry_backoff_s=0
        )

        def join(budget: BudgetMeter) -> ChatCompletion:
            try:
                return gateway.complete([], budget=budget)
            finally:
                if case != "pending":
                    release.set()
                    pending[0].exception(timeout=5)

        try:
            events, held = _run(
                tmp_path, make_two_gate_referee_factory(_POLICY, llm_client=_Forward(join))
            )
        finally:
            release.set()
    assert (held > 0) == (case == "timeout")
    _check(
        events,
        _OPAQUE,
        gate="gate2_fallback",
        reason="judge error: BudgetExceededError",
        confidence=0,
        extra=held + (0.02 if case == "paid" else 0),
    )


def test_late_binding_of_complete(tmp_path: Path) -> None:
    def fail(_: urllib.request.Request) -> io.BytesIO:
        raise TimeoutError

    initial = _client("judge", fail)
    replacement = _client("judge", lambda _: _body({"content": _REPLY}, 0.02))
    factory = make_two_gate_referee_factory(_POLICY, llm_client=initial)

    def swapped() -> TurnRefereeHook:
        hook = factory()
        vars(initial)["complete"] = replacement.complete
        return hook

    events, held = _run(tmp_path, swapped)
    assert held == 0
    _check(events, _PAID)


@pytest.mark.parametrize(
    "case", ["same", "another", "dropped", "pool", "no_booking_free", "error", "no_billing"]
)
def test_reply_needs_its_own_booking(tmp_path: Path, case: str) -> None:
    class MissingMetadata(LLMClientError):
        def __init__(self) -> None:
            RuntimeError.__init__(self, "failed")
            if case == "no_billing":
                vars(self)["pre_send"] = True

    replies: list[ChatCompletion] = []
    client = _client("judge", lambda _: _body({"content": _REPLY}, 0.02))

    def cached(budget: BudgetMeter) -> ChatCompletion:
        if case in ("error", "no_billing"):
            raise MissingMetadata
        if case == "dropped":
            return client.complete([])
        if case == "pool":
            with ThreadPoolExecutor(1) as pool:
                return pool.submit(client.complete, []).result()
        if case == "no_booking_free":
            return ChatCompletion(_REPLY, (), LLMUsage(1, 1, 2, 0.0, "free"), "stop", 1, "judge")
        if not replies:
            replies.append(client.complete([], budget=budget))
        return replies[0]

    policy = replace(_POLICY, check_interval_turns=1) if case == "same" else _POLICY
    companion = 3 if case == "same" else None
    events, held = _run(
        tmp_path,
        make_two_gate_referee_factory(policy, llm_client=_Forward(cached)),
        count=2 if case == "another" else 1,
        sequential=True,
        companion_turn=companion,
    )
    assert held == 0
    if case in ("error", "no_billing"):
        _check(
            events,
            _UNKNOWN,
            gate="gate2_fallback",
            reason="judge error: MissingMetadata",
            confidence=0,
        )
    elif case in ("same", "another"):
        _check(events, _PAID, companion_turn=companion)
        if case == "another":
            _check(events, _UNKNOWN, index=1)
    else:
        _check(events, _UNKNOWN)


def test_equality_does_not_attest_zero(tmp_path: Path) -> None:
    judge = make_two_gate_referee_factory(replace(_POLICY, gate1_only=True))()

    class Equal:
        def __eq__(self, other: object) -> bool:
            return True

        def __call__(self, turn_input: TurnRefereeInput) -> TurnRefereeResult:
            return judge(turn_input)

    events, held = _run(tmp_path, Equal)
    assert held == 0
    _check(events, _OPAQUE, gate="gate1_stop", confidence=100, reason="2 turns without edit")


@pytest.mark.parametrize("case", ["inflight", "late", "released", "proxy", "copy"])
def test_unmatched_meter_activity(tmp_path: Path, case: str) -> None:
    started, release = threading.Event(), threading.Event()
    pending: list[Future[ChatCompletion]] = []

    def send(_: urllib.request.Request) -> io.BytesIO:
        started.set()
        assert release.wait(5)
        return _body({"content": _REPLY}, 0.02)

    client = _client("judge", send)
    companion = 1 if case == "inflight" else None
    with ThreadPoolExecutor(1) as pool:

        def hook(turn: TurnRefereeInput) -> TurnRefereeResult:
            budget = turn.budget
            assert budget is not None
            if turn.turn == 1 and case in ("inflight", "late"):

                def worker() -> ChatCompletion:
                    if case == "late":
                        assert release.wait(5)
                    return client.complete([], budget=budget)

                pending.append(pool.submit(contextvars.copy_context().run, worker))
                if case == "inflight":
                    assert started.wait(5)
            if turn.turn == 2:
                release.set()
                if case == "released":
                    assert budget.reserve(0.01)
                    budget.release(0.01)
                elif case in ("proxy", "copy"):

                    class Proxy:
                        def __getattr__(self, name: str) -> object:
                            return getattr(budget, name)

                    meter = copy.copy(budget) if case == "copy" else cast(BudgetMeter, Proxy())
                    pool.submit(client.complete, [], budget=meter).result()
                else:
                    pending[0].result(timeout=5)
            return TurnRefereeResult(False, gate="gate1_pass", confidence=90, reason="scripted")

        events, held = _run(
            tmp_path,
            lambda: hook,
            companion_turn=companion,
            outside_leg=0.02 if case == "copy" else 0,
        )
    assert held == 0
    _check(
        events,
        _OPAQUE,
        gate="gate1_pass",
        companion_turn=companion,
        extra=0 if case in ("released", "copy") else 0.02,
    )


def test_dispatch_does_not_probe_descriptor_again(tmp_path: Path) -> None:
    client = _client("judge", lambda _: _body({"content": _REPLY}, 0.02))
    lookups: list[int] = []

    class Dynamic:
        model_info = client.model_info

        @property
        def complete(self) -> Callable[..., ChatCompletion]:
            lookups.append(1)
            return client.complete

    events, held = _run(
        tmp_path, make_two_gate_referee_factory(_POLICY, llm_client=cast(ChatClient, Dynamic()))
    )
    # One validation lookup, one episode setup lookup, one actual call.
    assert len(lookups) == 3 and held == 0
    _check(events, _PAID)


@pytest.mark.parametrize(
    "case",
    [
        "plain_paid",
        "ctx_paid",
        "plain_refusal",
        "ctx_refusal",
        "child_refusal",
        "silent",
        "actor_phase",
        "observed",
    ],
)
def test_inflight_reservations(tmp_path: Path, case: str) -> None:
    """A worker holds a reservation across the snapshot, not necessarily a frame."""
    started, release = threading.Event(), threading.Event()
    jobs: list[Future[ChatCompletion]] = []
    fast = _client("judge", lambda _: _body({"content": _REPLY}, 0.02))

    def slow(budget: BudgetMeter) -> ChatCompletion:
        if case == "child_refusal":
            budget = BudgetMeter(0.5, parent=budget)
        assert budget.reserve(0.05)
        started.set()
        assert release.wait(10)
        budget.settle(0.05, 0.02)
        return ChatCompletion(_REPLY, (), LLMUsage(1, 1, 2, 0.02, "provider"), "stop", 1, "judge")

    def finish() -> None:
        release.set()
        jobs[0].result(timeout=5)

    with ThreadPoolExecutor(1) as pool:

        def start(budget: BudgetMeter) -> None:
            if case == "observed":
                # A second observed client, still pending after a paid reply.
                def wire(_: urllib.request.Request) -> io.BytesIO:
                    started.set()
                    assert release.wait(10)
                    return _body({"content": _REPLY}, 0.02)

                client = _client("judge", wire)
                jobs.append(
                    pool.submit(contextvars.copy_context().run, client.complete, [], budget=budget)
                )
            elif case.startswith("ctx_"):
                jobs.append(pool.submit(contextvars.copy_context().run, slow, budget))
            else:
                jobs.append(pool.submit(slow, budget))
            assert started.wait(5)

        def judge(budget: BudgetMeter) -> ChatCompletion:
            if case == "observed":
                result = fast.complete([], budget=budget)
                start(budget)
                return result
            start(budget)
            if case.endswith("refusal"):
                assert not budget.reserve(99)
                raise BudgetExceededError
            return fast.complete([], budget=budget)

        def silent(turn: TurnRefereeInput) -> TurnRefereeResult:
            if turn.turn == 2:
                assert turn.budget is not None
                start(turn.budget)
            return TurnRefereeResult(False, confidence=90, reason="scripted")

        factory = make_two_gate_referee_factory(_POLICY, llm_client=_Forward(judge))
        late = case == "actor_phase"
        reservation = (
            _client("judge", lambda _: io.BytesIO()).estimate_max_cost([])
            if case == "observed"
            else 0.05
        )
        try:
            events, held = _run(
                tmp_path,
                (lambda: silent) if case == "silent" else factory,
                third_turn=finish if late else None,
                open_usd=0 if late else reservation,
                outside_leg=0.02 if late else 0,
            )
        finally:
            release.set()
        finish()
    assert held == 0
    if case.endswith("refusal"):
        _check(
            events,
            _OPAQUE,
            gate="gate2_fallback",
            reason="judge error: BudgetExceededError",
            confidence=0,
        )
    elif case == "silent":
        _check(events, _OPAQUE, gate="gate1_pass")
    else:
        _check(events, _UNKNOWN if case == "observed" else _OPAQUE, extra=0.02)


@pytest.mark.parametrize("case", ["provider", "remaining", "thread", "open", "parent", "local"])
def test_budget_error_needs_refusal(tmp_path: Path, case: str) -> None:
    def judge(budget: BudgetMeter) -> ChatCompletion:
        if case == "open":
            assert budget.reserve(0.05)
        elif case == "remaining":
            assert budget.remaining_usd < 99
        elif case == "thread":
            with ThreadPoolExecutor(1) as pool:
                assert not pool.submit(budget.reserve, 99).result()
        elif case in ("parent", "local"):
            assert not budget.reserve(1.1 if case == "parent" else 99)
            assert budget.reserved_usd < 1e-14
        raise BudgetExceededError("quota")

    events, held = _run(
        tmp_path,
        make_two_gate_referee_factory(_POLICY, llm_client=_Forward(judge)),
        cap=2,
        fleet_cap=1,
        open_usd=0.05 if case == "open" else 0,
    )
    assert held == 0
    evidence = _NONE if case in ("parent", "local") else _OPAQUE if case == "open" else _UNKNOWN
    _check(
        events,
        evidence,
        gate="gate2_fallback",
        reason="judge error: BudgetExceededError",
        confidence=0,
    )


def test_proxy_budget_needs_booking(tmp_path: Path) -> None:
    class Proxy:
        def __init__(self, meter: BudgetMeter | None) -> None:
            self.meter = meter

        def __getattr__(self, name: str) -> object:
            return getattr(self.meter, name)

    def cached(_: BudgetMeter) -> ChatCompletion:
        return ChatCompletion(_REPLY, (), LLMUsage(1, 1, 2, 0.02, "provider"), "stop", 1, "judge")

    adapter = make_two_gate_referee_factory(_POLICY, llm_client=_Forward(cached))()

    def hook(turn: TurnRefereeInput) -> TurnRefereeResult:
        return adapter(replace(turn, budget=cast(BudgetMeter, Proxy(turn.budget))))

    events, held = _run(tmp_path, lambda: hook)
    assert held == 0
    _check(events, _UNKNOWN)


def test_judge_required_tools_keyword(tmp_path: Path) -> None:
    client = _client("judge", lambda _: _body({"content": _REPLY}, 0.02))

    class Required:
        model_info = client.model_info

        def complete(
            self,
            messages: Sequence[Mapping[str, object]],
            *,
            tools: Sequence[Mapping[str, object]] | None,
            budget: BudgetMeter | None = None,
        ) -> ChatCompletion:
            assert tools is None
            return client.complete(messages, budget=budget)

    events, held = _run(
        tmp_path, make_two_gate_referee_factory(_POLICY, llm_client=cast(ChatClient, Required()))
    )
    assert held == 0
    _check(events, _PAID)


def test_raising_error_metadata_preserves_reason(tmp_path: Path) -> None:
    class RaisingMeta(LLMClientError):
        def __getattribute__(self, name: str) -> object:
            if name == "billing":
                raise ValueError("metadata")
            return super().__getattribute__(name)

    def fail(_: BudgetMeter) -> ChatCompletion:
        error = RaisingMeta("original")
        vars(error)["pre_send"] = True
        raise error

    events, held = _run(tmp_path, make_two_gate_referee_factory(_POLICY, llm_client=_Forward(fail)))
    assert held == 0
    _check(events, _UNKNOWN, gate="gate2_fallback", reason="judge error: RaisingMeta", confidence=0)


def test_usage_interrupt_not_swallowed(tmp_path: Path) -> None:
    class Interrupted:
        content = _REPLY

        @property
        def usage(self) -> LLMUsage:
            raise KeyboardInterrupt

    client = _Forward(lambda _: cast(ChatCompletion, Interrupted()))
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, make_two_gate_referee_factory(_POLICY, llm_client=client))
