"""End-to-end offline tests for scripts/stress_gateway.py and tests/mock_pool_upstream.py."""

from __future__ import annotations

import http.client
import importlib.util
import json
import math
import os
import socket
import stat
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol, cast

import pytest

from mock_pool_upstream import (
    SPEC_LATENCY_DISTRIBUTION,
    MockPoolUpstreamConfig,
    MockPoolUpstreamServer,
    UpstreamFault,
)
from swarmlab.cluster.config import InferenceGatewayConfig
from swarmlab.cluster.gateway_lease import (
    TURN_KEY_HEADER,
    GatewayRoute,
    GatewaySlotPool,
    openai_gateway_client_factory,
)
from swarmlab.cluster.inference_gateway import InferenceGatewayServer

ROOT = Path(__file__).resolve().parents[1]


class _LiveInterlockError(RuntimeError):
    code: str
    message: str


class _StressGatewayModule(Protocol):
    MAX_LIVE_BUDGET_USD: Decimal
    MAX_LIVE_CALLS_PER_PROVIDER: int
    MAX_LIVE_INPUT_TOKENS: int
    MAX_LIVE_OUTPUT_TOKENS: int
    LIVE_PROMPT_FRAMING_OVERHEAD_TOKENS: int
    LiveInterlockError: type[_LiveInterlockError]
    ModelPrice: Callable[..., Any]
    ProviderQuota: Callable[..., Any]
    LiveInterlockPolicy: Callable[..., Any]
    LiveReservation: Callable[..., Any]
    LiveBudgetGuard: Callable[..., Any]
    KneePolicy: Callable[..., Any]
    WindowObservation: Callable[..., Any]
    LadderConfig: Callable[..., Any]

    def validate_live_policy(self, policy: Any) -> dict[str, dict[str, int]]: ...

    def detect_knee(self, windows: Sequence[Any], policy: Any | None = None) -> Any: ...

    def next_bisection_rpm(self, report: Any, *, min_step_rpm: float = 1.0) -> float | None: ...

    def send_gateway_turn(
        self,
        gateway_url: str,
        *,
        slot_token: str,
        headers: Mapping[str, str],
        payload: Mapping[str, object],
        path: str = "/v1/chat/completions",
        timeout_s: float = 15.0,
    ) -> Any: ...

    def run_dedupe_and_accounting_oracle(
        self,
        gateway: InferenceGatewayServer,
        upstream: Any,
        *,
        run_id: str = "stress-oracle-run",
        model: str = "mock-openai-model",
        unique_turns: int = 3,
        duplicate_replays: int = 3,
    ) -> Any: ...

    def run_gateway_load_ladder(
        self,
        gateway: InferenceGatewayServer,
        *,
        ladder_config: Any,
        knee_policy: Any | None = None,
        upstream: Any | None = None,
    ) -> Any: ...

    def build_receipt(
        self,
        payload: Mapping[str, object],
        *,
        extra_secrets: Sequence[str] = (),
        hostnames: Sequence[str] | None = None,
    ) -> dict[str, object]: ...

    def write_receipt(
        self,
        output_path: Path,
        payload: Mapping[str, object],
        *,
        extra_secrets: Sequence[str] = (),
        max_bytes: int = ...,
    ) -> dict[str, object]: ...

    def verify_receipt_digest(self, receipt: Mapping[str, object]) -> bool: ...

    def scan_for_secrets(self, text: str, extra_secrets: Sequence[str] = ()) -> list[str]: ...

    def assert_receipt_clean(
        self,
        serialized_json: str,
        *,
        extra_secrets: Sequence[str] = (),
        hostnames: Sequence[str] | None = None,
    ) -> None: ...

    def redact_headers(
        self, headers: Mapping[str, str], *, extra_secrets: Sequence[str] = ()
    ) -> dict[str, str]: ...

    def build_parser(self) -> Any: ...

    def main(self, argv: Sequence[str] | None = None) -> int: ...


def _load_stress_gateway() -> _StressGatewayModule:
    name = "swarmlab_test_stress_gateway_mod"
    existing = sys.modules.get(name)
    if existing is not None:
        return cast(_StressGatewayModule, existing)
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "stress_gateway.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = previous
    return cast(_StressGatewayModule, mod)


SG = _load_stress_gateway()
DUMMY_UPSTREAM_KEY = "mock-test-upstream-key-offline-only"


def _make_gateway(
    upstream_url: str,
    *,
    max_tracked_slots: int = 128,
    max_connections: int = 128,
    default_token_budget: int = 10_000_000,
    default_deadline_seconds: float = 120.0,
    max_deadline_seconds: float = 600.0,
    upstream_timeout_seconds: float = 10.0,
) -> InferenceGatewayServer:
    cfg = InferenceGatewayConfig(
        bind_host="127.0.0.1",
        bind_port=0,
        upstream_base_url=upstream_url,
        max_tracked_slots=max_tracked_slots,
        default_token_budget=default_token_budget,
        default_deadline_seconds=default_deadline_seconds,
        max_deadline_seconds=max_deadline_seconds,
        upstream_timeout_seconds=upstream_timeout_seconds,
    )
    return InferenceGatewayServer(
        cfg,
        upstream_api_key=DUMMY_UPSTREAM_KEY,
        max_connections=max_connections,
    )


class _VirtualClock:
    def __init__(self, start: float = 1000.0) -> None:
        self._lock = threading.Lock()
        self._now = start

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._now += seconds


# ---------------------------------------------------------------------------
# 1. MockPoolUpstreamServer contract, limits, and fault injection
# ---------------------------------------------------------------------------


def test_mock_upstream_openai_and_anthropic_contracts_and_redacted_recorder() -> None:
    cfg = MockPoolUpstreamConfig(
        provider="anthropic",
        seat_count=2,
        prompt_tokens=640,
        completion_tokens=96,
        expected_auth_header="Authorization",
        expected_auth_value=f"Bearer {DUMMY_UPSTREAM_KEY}",
    )
    with MockPoolUpstreamServer(cfg) as upstream, _make_gateway(upstream.url) as gw:
        assert upstream.url.startswith("http://127.0.0.1:")
        slot_token = gw.issue_slot_token("contract-slot")

        oai_res = SG.send_gateway_turn(
            gw.url,
            slot_token=slot_token,
            headers={},
            payload={
                "model": "mock-openai",
                "messages": [{"role": "user", "content": "hello"}],
            },
            path="/v1/chat/completions",
        )
        assert oai_res.status_code == 200
        assert oai_res.prompt_tokens == 640
        assert oai_res.completion_tokens == 96
        assert oai_res.total_tokens == 736

        anth_res = SG.send_gateway_turn(
            gw.url,
            slot_token=slot_token,
            headers={"anthropic-version": "2023-06-01"},
            payload={
                "model": "mock-claude",
                "messages": [{"role": "user", "content": "hello anthropic"}],
                "max_tokens": 96,
            },
            path="/v1/messages",
        )
        assert anth_res.status_code == 200
        assert anth_res.prompt_tokens == 640
        assert anth_res.completion_tokens == 96
        assert anth_res.total_tokens == 736

        recs = upstream.records()
        assert len(recs) == 2
        assert all(r.auth_present and r.auth_matched for r in recs)
        # Recorder stores booleans, never the raw secret key.
        assert DUMMY_UPSTREAM_KEY not in repr(recs)
        assert gw.stats().total_prompt_tokens == upstream.total_prompt_tokens == 1280
        assert gw.stats().total_completion_tokens == upstream.total_completion_tokens == 192


def test_mock_upstream_rpm_tpm_retry_after_and_503_drop_faults() -> None:
    clock = _VirtualClock()
    cfg = MockPoolUpstreamConfig(
        provider="openai",
        seat_count=1,
        seat_rpm_limit=2,
        seat_tpm_limit=2500,
        window_seconds=60.0,
        retry_after_seconds=7.0,
        prompt_tokens=1000,
        completion_tokens=100,
        fault_schedule={
            5: UpstreamFault(status_code=503, reason="preempted_503"),
            6: UpstreamFault(drop_connection=True, reason="tcp_drop"),
        },
    )
    with MockPoolUpstreamServer(cfg, clock=clock) as upstream, _make_gateway(upstream.url) as gw:
        token = gw.issue_slot_token("limits-slot")
        payload: dict[str, object] = {
            "model": "mock-openai",
            "messages": [{"role": "user", "content": "ping"}],
        }

        r1 = SG.send_gateway_turn(gw.url, slot_token=token, headers={}, payload=payload)
        r2 = SG.send_gateway_turn(gw.url, slot_token=token, headers={}, payload=payload)
        r3 = SG.send_gateway_turn(gw.url, slot_token=token, headers={}, payload=payload)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r3.status_code == 429
        assert r3.retry_after_s is not None and r3.retry_after_s >= 7.0
        assert upstream.records()[2].reason == "seat_rpm_429"

        # Advance virtual clock past window -> 4th call succeeds.
        clock.advance(61.0)
        r4 = SG.send_gateway_turn(gw.url, slot_token=token, headers={}, payload=payload)
        assert r4.status_code == 200

        # Scripted call #5 -> 503 preemption; call #6 -> TCP drop (gateway maps to 502).
        r5 = SG.send_gateway_turn(gw.url, slot_token=token, headers={}, payload=payload)
        r6 = SG.send_gateway_turn(gw.url, slot_token=token, headers={}, payload=payload)
        assert r5.status_code == 503
        assert r6.status_code == 502
        assert upstream.billed_requests == 3
        assert upstream.request_count == 6


def test_mock_upstream_deterministic_latency_distribution_with_injected_sleep() -> None:
    recorded_sleeps: list[float] = []
    cfg = MockPoolUpstreamConfig(
        provider="codex",
        seed=2312,
        seat_count=2,
        latency_distribution=SPEC_LATENCY_DISTRIBUTION,
        latency_scale=1.0,
    )
    with (
        MockPoolUpstreamServer(cfg, sleep_fn=recorded_sleeps.append) as upstream,
        _make_gateway(upstream.url) as gw,
    ):
        token = gw.issue_slot_token("lat-slot")
        for i in range(20):
            res = SG.send_gateway_turn(
                gw.url,
                slot_token=token,
                headers={},
                payload={"model": "codex", "messages": [{"role": "user", "content": f"m{i}"}]},
            )
            assert res.status_code == 200
        assert len(recorded_sleeps) == 20
        assert set(recorded_sleeps) <= {3.0, 15.0, 60.0}


# ---------------------------------------------------------------------------
# 2. Multi-slot concurrency & exact token accounting
# ---------------------------------------------------------------------------


def test_multi_slot_concurrency_and_exact_token_accounting() -> None:
    cfg = MockPoolUpstreamConfig(
        provider="openai",
        seed=2312,
        seat_count=4,
        prompt_tokens=512,
        completion_tokens=64,
    )
    slot_count = 12
    turns_per_slot = 4
    with (
        MockPoolUpstreamServer(cfg) as upstream,
        _make_gateway(upstream.url, max_tracked_slots=64, max_connections=64) as gw,
    ):
        route = GatewayRoute(
            authority=gw,
            client_factory=openai_gateway_client_factory(gw.url, ("mock-openai",)),
            slot_prefix="conc-",
            deadline_s=30.0,
            token_budget=500_000,
        )
        pool = GatewaySlotPool.for_route(route, run_id="conc-run-1")

        def _run_slot(slot_idx: int) -> tuple[int, int, int]:
            lease = pool.acquire(f"w{slot_idx:02d}", f"ep-{slot_idx:02d}")
            p_sum = 0
            c_sum = 0
            ok_count = 0
            try:
                for turn in range(turns_per_slot):
                    payload: dict[str, object] = {
                        "model": "mock-openai",
                        "messages": [{"role": "user", "content": f"slot-{slot_idx}-turn-{turn}"}],
                    }
                    res = SG.send_gateway_turn(
                        gw.url,
                        slot_token=lease.token,
                        headers=lease.headers(turn),
                        payload=payload,
                    )
                    assert res.status_code == 200
                    ok_count += 1
                    p_sum += res.prompt_tokens
                    c_sum += res.completion_tokens
            finally:
                pool.release(lease)
            return ok_count, p_sum, c_sum

        with ThreadPoolExecutor(max_workers=slot_count) as executor:
            results = list(executor.map(_run_slot, range(slot_count)))

        total_ok = sum(r[0] for r in results)
        client_prompt = sum(r[1] for r in results)
        client_completion = sum(r[2] for r in results)
        expected_turns = slot_count * turns_per_slot

        assert total_ok == expected_turns
        assert pool.active_leases() == ()
        assert upstream.request_count == expected_turns
        assert upstream.billed_requests == expected_turns
        assert client_prompt == upstream.total_prompt_tokens == gw.stats().total_prompt_tokens
        assert (
            client_completion
            == upstream.total_completion_tokens
            == gw.stats().total_completion_tokens
        )
        assert client_prompt == expected_turns * 512
        assert client_completion == expected_turns * 64


# ---------------------------------------------------------------------------
# 3. X-SwarmLab-Turn-Key idempotent dedupe, 409 conflict, 425 pending
# ---------------------------------------------------------------------------


def test_turn_key_dedupe_oracle_zero_duplicate_hits_and_409_conflict() -> None:
    cfg = MockPoolUpstreamConfig(
        provider="openai",
        seed=2312,
        seat_count=2,
        prompt_tokens=1024,
        completion_tokens=128,
    )
    with MockPoolUpstreamServer(cfg) as upstream, _make_gateway(upstream.url) as gw:
        report = SG.run_dedupe_and_accounting_oracle(
            gw,
            upstream,
            run_id="oracle-e2e",
            unique_turns=4,
            duplicate_replays=3,
        )
        assert report.passed, f"oracle failed: {report.failures}"
        assert report.duplicate_replays_matched_bytes == 3
        assert report.duplicate_upstream_calls == 0
        assert report.double_charged_tokens == 0
        assert report.conflict_status_code == 409
        assert report.conflict_upstream_calls == 0
        assert report.conflict_charged_tokens == 0
        assert report.cross_slot_isolated is True
        assert report.upstream_total_calls == report.expected_upstream_calls == 5
        assert report.gateway_prompt_tokens == report.upstream_prompt_tokens == 5 * 1024
        assert report.gateway_completion_tokens == report.upstream_completion_tokens == 5 * 128
        assert report.gateway_total_tokens == report.upstream_total_tokens == 5 * 1152


def test_inflight_duplicate_turn_key_returns_425_with_zero_extra_upstream_calls() -> None:
    started = threading.Event()
    release_gate = threading.Event()
    cfg = MockPoolUpstreamConfig(provider="openai", prompt_tokens=200, completion_tokens=50)
    with (
        MockPoolUpstreamServer(
            cfg,
            gate_event=release_gate,
            on_request_started=lambda _seq: started.set(),
        ) as upstream,
        _make_gateway(upstream.url) as gw,
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        pool = GatewaySlotPool(gw, run_id="pending-test", slot_prefix="p-")
        lease = pool.acquire("slot-1", "ep-1")
        try:
            headers = lease.headers(0)
            payload: dict[str, object] = {
                "model": "mock-openai",
                "messages": [{"role": "user", "content": "slow-turn"}],
            }
            fut = executor.submit(
                SG.send_gateway_turn,
                gw.url,
                slot_token=lease.token,
                headers=headers,
                payload=payload,
            )
            assert started.wait(timeout=3.0)

            # Duplicate key while in flight -> 425 turn_pending, 0 extra upstream hits.
            dup_res = SG.send_gateway_turn(
                gw.url,
                slot_token=lease.token,
                headers=headers,
                payload=payload,
            )
            assert dup_res.status_code == 425
            assert upstream.request_count == 1

            # Conflicting payload while in flight -> 409 turn_key_payload_mismatch.
            conflict_res = SG.send_gateway_turn(
                gw.url,
                slot_token=lease.token,
                headers=headers,
                payload={
                    "model": "mock-openai",
                    "messages": [{"role": "user", "content": "different"}],
                },
            )
            assert conflict_res.status_code == 409
            assert upstream.request_count == 1

            release_gate.set()
            first_res = fut.result(timeout=5.0)
            assert first_res.status_code == 200
            assert upstream.request_count == 1

            # Post-completion replay returns cached reply with 0 extra upstream hits.
            cached_res = SG.send_gateway_turn(
                gw.url,
                slot_token=lease.token,
                headers=headers,
                payload=payload,
            )
            assert cached_res.status_code == 200
            assert cached_res.body == first_res.body
            assert upstream.request_count == 1
        finally:
            release_gate.set()
            pool.release(lease)


def test_gateway_chat_client_retries_503_then_succeeds_via_gateway_route() -> None:
    cfg = MockPoolUpstreamConfig(
        provider="openai",
        prompt_tokens=300,
        completion_tokens=40,
        fault_schedule={1: UpstreamFault(status_code=503, reason="transient_preempt")},
    )
    with MockPoolUpstreamServer(cfg) as upstream, _make_gateway(upstream.url) as gw:
        factory = openai_gateway_client_factory(
            gw.url,
            ("mock-openai",),
            free_models=frozenset({"mock-openai"}),
            timeout_s=5.0,
        )
        route = GatewayRoute(
            authority=gw,
            client_factory=factory,
            slot_prefix="gc-",
            turn_retries=1,
            retry_backoff_s=0.01,
        )
        pool = GatewaySlotPool.for_route(route, run_id="gc-retry")
        lease = pool.acquire("slot-0", "ep-0")
        try:
            client = pool.chat_client(lease, lambda tok, hdrs: factory(0, tok, hdrs))
            completion = client.complete([{"role": "user", "content": "recover from 503"}])
            assert completion.content is not None and completion.content.startswith("ok:openai:")
            assert client.turn == 1
            assert upstream.request_count == 2
            assert upstream.billed_requests == 1
            assert gw.stats().total_prompt_tokens == 300
            assert gw.stats().total_completion_tokens == 40
            # Verify turn key header is 64-hex deterministic.
            assert len(lease.headers(0)[TURN_KEY_HEADER]) == 64
        finally:
            pool.release(lease)


# ---------------------------------------------------------------------------
# 4. Knee detection & bracket / lower-bound / inconclusive reporting
# ---------------------------------------------------------------------------


def _win(
    rpm: float,
    idx: int,
    *,
    calls: int | None = None,
    duration: float = 300.0,
    u429: int = 0,
    l429: int = 0,
    l504: int = 0,
    e5xx: int = 0,
    timeouts: int = 0,
    other_err: int = 0,
    completed: int | None = None,
    qp95: float = 0.2,
    goodput: float | None = None,
    tpm: float | None = None,
    seats: int = 4,
    configured_duration: float | None = None,
) -> Any:
    actual_calls = max(50, round(rpm * duration / 60.0)) if calls is None else calls
    comp = (
        max(0, actual_calls - u429 - l429 - l504 - e5xx - timeouts - other_err)
        if completed is None
        else completed
    )
    gp = ((comp / duration) * 60.0 if duration > 0.0 else 0.0) if goodput is None else goodput
    return SG.WindowObservation(
        offered_rpm=rpm,
        window_index=idx,
        duration_seconds=duration,
        offered_calls=actual_calls,
        completed_calls=comp,
        upstream_429_count=u429,
        local_429_count=l429,
        local_504_count=l504,
        queue_p95_seconds=qp95,
        achieved_goodput_rpm=gp,
        achieved_tpm=(gp * 1152.0) if tpm is None else tpm,
        active_seats=seats,
        error_5xx_count=e5xx,
        timeout_count=timeouts,
        other_error_count=other_err,
        configured_duration_seconds=configured_duration,
    )


def test_knee_detection_brackets_429_and_never_invents_exact_knee() -> None:
    windows = [
        _win(40.0, 0, calls=200, u429=0, goodput=40.0),
        _win(40.0, 1, calls=200, u429=2, goodput=40.0),  # 1% < 2% -> passes
        _win(48.0, 0, calls=240, u429=5, goodput=48.0),  # 2.08% >= 2% -> fails
        _win(48.0, 1, calls=240, u429=10, goodput=48.0),  # 4.17% >= 2% -> fails (repeated)
    ]
    report = SG.detect_knee(windows)
    assert report.status == "bracketed"
    assert report.last_passing_rpm == 40.0
    assert report.first_failing_rpm == 48.0
    assert math.isclose(report.last_passing_tpm, 40.0 * 1152.0, rel_tol=1e-9)
    assert math.isclose(report.first_failing_tpm, 48.0 * 1152.0, rel_tol=1e-9)
    assert report.active_seats == 4
    assert report.exact_knee_rpm is None
    assert report.spec_window_compliant is True
    assert SG.next_bisection_rpm(report) == 44.0


def test_knee_detection_queue_p95_and_goodput_saturation_rule() -> None:
    # Queue p95 > 5s WITH >= 5% goodput gain MUST pass (linear scaling, not saturated).
    # Queue p95 > 5s WITH < 5% goodput gain over >= 10% load increase MUST fail.
    windows = [
        _win(100.0, 0, goodput=100.0, qp95=1.0),
        _win(100.0, 1, goodput=100.0, qp95=1.2),
        _win(120.0, 0, goodput=115.0, qp95=6.0),  # +15% gain >= 5% -> still scaling
        _win(120.0, 1, goodput=116.0, qp95=6.2),
        _win(140.0, 0, goodput=118.0, qp95=7.5),  # +2.16% gain < 5% over +16.7% load -> fails
        _win(140.0, 1, goodput=119.0, qp95=8.0),  # +3.03% gain < 5% -> fails
    ]
    report = SG.detect_knee(windows)
    assert report.status == "bracketed"
    assert report.last_passing_rpm == 120.0
    assert report.first_failing_rpm == 140.0
    assert report.exact_knee_rpm is None
    assert "queue_p95_and_goodput_saturation" in report.levels[2].triggers


def test_knee_detection_lower_bound_and_inconclusive_cases() -> None:
    # All passing up to cap -> lower_bound (never invents an exact knee).
    passing_only = [
        _win(20.0, 0, u429=0),
        _win(20.0, 1, u429=0),
        _win(30.0, 0, u429=0),
        _win(30.0, 1, u429=0),
    ]
    lb = SG.detect_knee(passing_only)
    assert lb.status == "lower_bound"
    assert lb.last_passing_rpm == 30.0
    assert lb.lower_bound_rpm == 30.0
    assert lb.first_failing_rpm is None
    assert lb.exact_knee_rpm is None
    assert SG.next_bisection_rpm(lb) is None

    # Insufficient sample (< 50 calls/window) -> inconclusive.
    undersampled = [
        _win(20.0, 0, calls=20, u429=0),
        _win(20.0, 1, calls=20, u429=0),
        _win(40.0, 0, calls=20, u429=5),
        _win(40.0, 1, calls=20, u429=5),
    ]
    inc_sample = SG.detect_knee(undersampled)
    assert inc_sample.status == "inconclusive"
    assert inc_sample.exact_knee_rpm is None

    # Single-window unrepeated failure does not bracket.
    unrepeated = [
        _win(20.0, 0, u429=0),
        _win(20.0, 1, u429=0),
        _win(40.0, 0, u429=10),  # 5% -> fail
        _win(40.0, 1, u429=0),  # pass
    ]
    unrep_report = SG.detect_knee(unrepeated)
    assert unrep_report.status == "lower_bound"
    assert unrep_report.last_passing_rpm == 20.0
    assert unrep_report.first_failing_rpm is None
    assert unrep_report.levels[1].verdict == "inconclusive"

    # First tested level already fails (no passing baseline) -> inconclusive.
    first_fail = [
        _win(50.0, 0, u429=15),
        _win(50.0, 1, u429=15),
    ]
    inc_first = SG.detect_knee(first_fail)
    assert inc_first.status == "inconclusive"
    assert inc_first.last_passing_rpm is None
    assert inc_first.first_failing_rpm == 50.0
    assert inc_first.exact_knee_rpm is None


def test_end_to_end_offline_load_ladder_brackets_429_knee_and_lower_bound(
    tmp_path: Path,
) -> None:
    # Pool allows 35 requests per 0.40s sliding window (~5250 RPM).
    # At 3600 RPM (60 rps -> ~24 reqs / 0.4s): passes with 0% 429s.
    # At 8400 RPM (~56 requests per 0.4s) both windows exceed the pool limit.
    cfg = MockPoolUpstreamConfig(
        provider="openai",
        seed=2312,
        seat_count=4,
        pool_rpm_limit=35,
        window_seconds=0.40,
        retry_after_seconds=0.05,
        prompt_tokens=256,
        completion_tokens=32,
    )
    with MockPoolUpstreamServer(cfg) as upstream, _make_gateway(upstream.url) as gw:
        ladder_cfg = SG.LadderConfig(
            rpm_levels=(3600.0, 8400.0),
            windows_per_level=2,
            calls_per_window=50,
            window_duration_seconds=0.20,
            logical_slots=8,
            max_workers=12,
            pace_requests=True,
            honor_retry_after=False,  # Open-loop mock saturation at a fixed offered rate.
        )
        result = SG.run_gateway_load_ladder(
            gw,
            ladder_config=ladder_cfg,
            knee_policy=SG.KneePolicy(
                min_window_duration_seconds=0.20,
                min_calls_per_window=50,
            ),
            upstream=upstream,
        )
        assert result.cross_slot_mismatches == 0
        assert result.leaked_leases == 0
        assert result.knee.status == "bracketed"
        assert result.knee.last_passing_rpm == 3600.0
        assert result.knee.first_failing_rpm == 8400.0
        assert result.knee.exact_knee_rpm is None
        assert result.knee.active_seats >= 1

    # Unlimited mock pool -> lower_bound (and stop-file check).
    cfg_unlimited = MockPoolUpstreamConfig(provider="openai", seat_count=2)
    with MockPoolUpstreamServer(cfg_unlimited) as upstream, _make_gateway(upstream.url) as gw:
        result_lb = SG.run_gateway_load_ladder(
            gw,
            ladder_config=SG.LadderConfig(
                rpm_levels=(12000.0,),
                windows_per_level=2,
                calls_per_window=50,
                window_duration_seconds=0.05,
                logical_slots=4,
                pace_requests=True,
            ),
            knee_policy=SG.KneePolicy(min_window_duration_seconds=0.05, min_calls_per_window=50),
            upstream=upstream,
        )
        assert result_lb.knee.status == "lower_bound"
        assert result_lb.knee.last_passing_rpm == 12000.0
        assert result_lb.knee.first_failing_rpm is None
        assert result_lb.knee.exact_knee_rpm is None

        # Pre-existing stop file aborts cleanly with 0 requests dispatched.
        stop_file = tmp_path / "stop.flag"
        stop_file.write_text("stop\n", encoding="utf-8")
        aborted = SG.run_gateway_load_ladder(
            gw,
            ladder_config=SG.LadderConfig(
                rpm_levels=(6000.0,),
                windows_per_level=2,
                calls_per_window=50,
                window_duration_seconds=0.05,
                logical_slots=2,
                stop_file=stop_file,
            ),
            upstream=upstream,
        )
        assert aborted.aborted_by_stop_file is True
        assert aborted.total_offered_calls == 0
        assert aborted.leaked_leases == 0


# ---------------------------------------------------------------------------
# 5. Live-mode safety interlocks (SPEC-1000 §3)
# ---------------------------------------------------------------------------


def _valid_live_policy(**overrides: Any) -> Any:
    base: dict[str, Any] = {
        "live_enabled": True,
        "authorization_ref": "APPROVAL-2026-12-30-TEST",
        "budget_cap_usd": Decimal("5.00"),
        "max_calls_per_provider": 300,
        "max_input_tokens": 1024,
        "max_output_tokens": 128,
        "max_inflight_per_seat": 1,
        "retries": 0,
        "cooldown_seconds": 30.0,
        "sustained_429_threshold": 3,
        "pricing": {
            ("openai", "gpt-test"): SG.ModelPrice(
                input_usd_per_1m=Decimal("5.00"),
                output_usd_per_1m=Decimal("15.00"),
            )
        },
        "quotas": {
            "openai": SG.ProviderQuota(
                approved_rpm=100,
                approved_tpm=100_000,
                documented_remaining_rpm=200,
                documented_remaining_tpm=200_000,
                documented_remaining_daily_calls=2000,
                seat_count=2,
            )
        },
        "target_models": (("openai", "gpt-test"),),
    }
    base.update(overrides)
    return SG.LiveInterlockPolicy(**base)


def test_live_interlocks_refuse_invalid_caps_missing_budget_and_missing_pricing() -> None:
    # Default live_enabled=False -> refused.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        SG.validate_live_policy(_valid_live_policy(live_enabled=False))
    assert exc_info.value.code == "live_disabled"

    # Missing written authorization -> refused.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        SG.validate_live_policy(_valid_live_policy(authorization_ref=None))
    assert exc_info.value.code == "missing_authorization"

    # Missing budget cap -> refused.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        SG.validate_live_policy(_valid_live_policy(budget_cap_usd=None))
    assert exc_info.value.code == "missing_budget_cap"

    # Over-$5 budget cap -> refused.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        SG.validate_live_policy(_valid_live_policy(budget_cap_usd=Decimal("5.01")))
    assert exc_info.value.code == "budget_cap_exceeded"

    # Over-300 calls/provider -> refused.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        SG.validate_live_policy(_valid_live_policy(max_calls_per_provider=301))
    assert exc_info.value.code == "calls_cap_exceeded"

    # Over-1024 input tokens or over-128 output tokens -> refused.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        SG.validate_live_policy(_valid_live_policy(max_input_tokens=1025))
    assert exc_info.value.code == "input_tokens_exceeded"

    with pytest.raises(SG.LiveInterlockError) as exc_info:
        SG.validate_live_policy(_valid_live_policy(max_output_tokens=129))
    assert exc_info.value.code == "output_tokens_exceeded"

    # Automatic retries forbidden in live mode.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        SG.validate_live_policy(_valid_live_policy(retries=1))
    assert exc_info.value.code == "retries_forbidden_in_live_mode"

    # Missing pricing -> refused.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        SG.validate_live_policy(_valid_live_policy(pricing={}))
    assert exc_info.value.code == "missing_pricing"

    # Missing documented remaining quota -> refused.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        SG.validate_live_policy(_valid_live_policy(quotas={}))
    assert exc_info.value.code == "missing_quota"

    # Valid policy computes lower of approved and 10% documented remaining quota.
    caps = SG.validate_live_policy(_valid_live_policy())
    assert caps["openai"]["effective_rpm_cap"] == 20  # min(100, floor(200 * 0.10))
    assert caps["openai"]["effective_tpm_cap"] == 20_000
    assert caps["openai"]["effective_calls_cap"] == 200  # min(300, floor(2000 * 0.10))


def test_live_budget_guard_atomic_reservation_cooldown_halt_and_secret_refusal() -> None:
    clock = _VirtualClock(start=500.0)
    # Worst-case cost per 1024/128 call at $1000/1M in, $2000/1M out:
    # (1024*1000 + 128*2000) / 1_000_000 = $1.28 -> budget $2.00 fits 1 call, refuses 2nd.
    policy = _valid_live_policy(
        budget_cap_usd=Decimal("2.00"),
        pricing={
            ("openai", "gpt-test"): SG.ModelPrice(
                input_usd_per_1m=Decimal("1000.00"),
                output_usd_per_1m=Decimal("2000.00"),
            )
        },
        sustained_429_threshold=2,
        cooldown_seconds=10.0,
    )
    guard = SG.LiveBudgetGuard(policy, clock=clock)

    # Secret leak in outbound payload is refused before reservation.
    synthetic_secret = "sk" + "-proj-" + "A" * 24
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-0",
            prompt_text=f"leak {synthetic_secret}",
            input_tokens=100,
            max_output_tokens=32,
        )
    assert exc_info.value.code == "secret_leak_detected"

    # Atomic reservation enforces 1 in-flight per seat AND worst-case budget cap.
    res1 = guard.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text="clean prompt",
        input_tokens=1024,
        max_output_tokens=128,
    )
    assert res1.reserved_usd == Decimal("1.28")

    # Second concurrent call on same seat refused.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-0",
            prompt_text="clean prompt 2",
            input_tokens=32,
            max_output_tokens=10,
        )
    assert exc_info.value.code == "seat_inflight_limit"

    # Concurrent call on different seat that would exceed $2.00 worst-case budget refused & halts.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-1",
            prompt_text="clean prompt 3",
            input_tokens=1024,
            max_output_tokens=128,
        )
    assert exc_info.value.code == "budget_exhausted"
    assert guard.halted is True

    # Fresh guard to verify cooldown on first 429 and halt on sustained throttling.
    guard2 = SG.LiveBudgetGuard(
        _valid_live_policy(sustained_429_threshold=2, cooldown_seconds=10.0), clock=clock
    )
    r_a = guard2.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text="hello",
        input_tokens=64,
        max_output_tokens=32,
    )
    guard2.settle_call(
        r_a,
        status_code=429,
        prompt_tokens=0,
        completion_tokens=0,
        retry_after_s=15.0,
    )
    assert guard2.halted is False
    # During 15s cooldown -> refused.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard2.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-0",
            prompt_text="hello again",
            input_tokens=64,
            max_output_tokens=32,
        )
    assert exc_info.value.code == "cooldown_active"

    # After cooldown expires, second 429 hits sustained_429_threshold=2 -> halts guard!
    clock.advance(16.0)
    r_b = guard2.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text="after cooldown",
        input_tokens=64,
        max_output_tokens=32,
    )
    guard2.settle_call(
        r_b,
        status_code=429,
        prompt_tokens=0,
        completion_tokens=0,
        retry_after_s=5.0,
    )
    assert guard2.halted is True
    assert guard2.halt_reason is not None and "sustained_throttling" in guard2.halt_reason

    # Missing telemetry on 200 settles worst-case cost and halts immediately.
    guard3 = SG.LiveBudgetGuard(_valid_live_policy(), clock=clock)
    r_c = guard3.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text="missing telemetry test",
        input_tokens=1000,
        max_output_tokens=100,
    )
    guard3.settle_call(
        r_c,
        status_code=200,
        prompt_tokens=None,
        completion_tokens=None,
        telemetry_present=False,
    )
    assert guard3.halted is True
    assert guard3.halt_reason == "missing_telemetry"
    assert Decimal(str(guard3.snapshot()["spent_usd"])) == r_c.reserved_usd


# ---------------------------------------------------------------------------
# 6. Redacted structured JSON receipts & CLI
# ---------------------------------------------------------------------------


def test_receipt_redaction_strips_secrets_headers_hostnames_and_verifies_sha256() -> None:
    fake_api_key = "sk" + "-ant-" + "9" * 24
    fake_pem = "-----BEGIN " + "PRIVATE KEY-----"
    local_host = socket.gethostname()
    raw_payload: dict[str, object] = {
        "mode": "mock",
        "hostname": local_host,
        "upstream_base_url": "https://api.example.internal:8443/v1",
        "headers": {
            "Authorization": f"Bearer {fake_api_key}",
            "X-Api-Key": fake_api_key,
            "Content-Type": "application/json",
            "X-Note": f"seen on {local_host} via https://secret.example.com/v1",
        },
        "nested": {
            "note": f"key={fake_api_key} pem={fake_pem} secret={DUMMY_UPSTREAM_KEY}",
            "total_tokens": 1152,
        },
    }
    receipt = SG.build_receipt(raw_payload, extra_secrets=(DUMMY_UPSTREAM_KEY,))
    serialized = json.dumps(receipt, sort_keys=True, allow_nan=False)

    assert fake_api_key not in serialized
    assert fake_pem not in serialized
    assert DUMMY_UPSTREAM_KEY not in serialized
    assert "api.example.internal" not in serialized
    assert "secret.example.com" not in serialized
    if local_host and local_host.lower() not in {"localhost", "127.0.0.1"} and len(local_host) >= 3:
        assert local_host not in serialized
    assert cast(dict[str, object], receipt["nested"])["total_tokens"] == 1152
    assert SG.verify_receipt_digest(receipt) is True

    # Tampering invalidates SHA-256 digest.
    tampered = dict(receipt)
    tampered["mode"] = "tampered"
    assert SG.verify_receipt_digest(tampered) is False

    # assert_receipt_clean fails closed on leaked secrets or hostnames.
    with pytest.raises(ValueError, match="receipt redaction check failed"):
        SG.assert_receipt_clean(json.dumps({"leak": fake_api_key}, allow_nan=False))


def test_cli_dry_run_mock_execution_and_live_refusal(tmp_path: Path) -> None:
    # --live without caps/auth -> refused with exit code 2.
    assert SG.main(["--live"]) == 2
    assert SG.main(["--live", "--live-budget-usd", "9.99", "--live-max-calls", "10"]) == 2

    # --dry-run writes clean receipt with valid SHA-256 digest.
    dry_out = tmp_path / "dry_receipt.json"
    assert SG.main(["--dry-run", "--out", str(dry_out)]) == 0
    dry_receipt = cast(dict[str, object], json.loads(dry_out.read_text(encoding="utf-8")))
    assert dry_receipt["mode"] == "dry_run"
    assert dry_receipt["live_enabled"] is False
    assert SG.verify_receipt_digest(dry_receipt) is True

    # Default offline mock run exercises real gateway + mock upstream and emits signed receipt.
    mock_out = tmp_path / "mock_receipt.json"
    rc = SG.main(
        [
            "--rpm-levels",
            "12000",
            "--windows-per-level",
            "2",
            "--calls-per-window",
            "50",
            "--window-seconds",
            "0.05",
            "--slots",
            "4",
            "--out",
            str(mock_out),
        ]
    )
    assert rc == 0
    mock_receipt = cast(dict[str, object], json.loads(mock_out.read_text(encoding="utf-8")))
    assert mock_receipt["mode"] == "mock"
    assert SG.verify_receipt_digest(mock_receipt) is True
    oracle_dict = cast(dict[str, object], mock_receipt["dedupe_oracle"])
    assert oracle_dict["passed"] is True
    assert oracle_dict["duplicate_upstream_calls"] == 0
    assert oracle_dict["double_charged_tokens"] == 0
    assert oracle_dict["conflict_status_code"] == 409


# ---------------------------------------------------------------------------
# 7. Round 2 regression tests (P1 #1-#6, P2 #7-#10, P3 #11)
# ---------------------------------------------------------------------------


def test_r2_complete_redaction_api_suffixes_pem_body_hosts_ips_and_dict_keys() -> None:
    ant_suffix = "AntSecretSuffix9876543210"
    proj_suffix = "ProjSecretSuffix1234567890"
    svc_suffix = "SvcAcctSecretSuffix555555"
    plain_suffix = "PlainSecretSuffixABCDEF1234"
    classic_suffix = "GhpSecretSuffix777777777"
    ghpat_suffix = "GhPatSecretSuffix888888888"
    bearer_suffix = "BearerTokenSecretSuffix424242"
    pem_body_line = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwUniquePemBodyXYZ"

    ant_key = "sk" + "-ant-" + ant_suffix
    proj_key = "sk" + "-proj-" + proj_suffix
    svc_key = "sk" + "-svcacct-" + svc_suffix
    plain_key = "sk" + "-" + plain_suffix
    classic_key = "gh" + "p_" + classic_suffix
    ghpat_key = "github" + "_pat_" + ghpat_suffix
    pem_block = (
        "-----BEGIN "
        + "RSA PRIVATE KEY-----\n"
        + pem_body_line
        + "\nSECONDLINEOFPRIVATEKEYBODY==\n"
        + "-----END RSA PRIVATE KEY-----"
    )

    payload: dict[str, object] = {
        "mode": "mock",
        "notes": [
            f"tokens: {ant_key} {proj_key} {svc_key} {plain_key} {classic_key} {ghpat_key}",
            f"auth: Bearer {bearer_suffix}",
            pem_block,
            "hosts: robot-swarm-1 robot-swarm-6 api.openai.com db.corp.internal:5432",
            "ips: 203.0.113.42 8.8.8.8:443 2001:db8::42 [2a01:4f8:c2c:1d5a::1]:8443",
            "loopback_ok: 127.0.0.1 localhost ::1",
        ],
        "custom_api_key": "raw-unprefixed-secret-value-1",
        "headers": {"X-" + ant_key: "secret-header-value"},
        proj_key: "secret-key-value",
        "nested": {"customAccessToken": "unprefixed-camel-case"},
        "client_secret": "raw-unprefixed-secret-value-2",
        "service_token": "raw-unprefixed-secret-value-3",
        "db_password": "raw-unprefixed-secret-value-4",
        "remote_host": "hidden-node-name",
        "public_ip": "198.51.100.99",
        "total_tokens": 2048,
    }
    receipt = SG.build_receipt(payload)
    serialized = json.dumps(receipt, sort_keys=True, allow_nan=False)

    for forbidden in (
        ant_suffix,
        proj_suffix,
        svc_suffix,
        plain_suffix,
        classic_suffix,
        ghpat_suffix,
        bearer_suffix,
        pem_body_line,
        "SECONDLINEOFPRIVATEKEYBODY",
        "robot-swarm-1",
        "robot-swarm-6",
        "api.openai.com",
        "db.corp.internal",
        "203.0.113.42",
        "8.8.8.8",
        "2001:db8::42",
        "2a01:4f8:c2c:1d5a::1",
        "secret-header-value",
        "secret-key-value",
        "unprefixed-camel-case",
        "raw-unprefixed-secret-value-1",
        "raw-unprefixed-secret-value-2",
        "raw-unprefixed-secret-value-3",
        "raw-unprefixed-secret-value-4",
        "hidden-node-name",
        "198.51.100.99",
    ):
        assert forbidden not in serialized, f"leaked {forbidden!r} in receipt"

    assert receipt["total_tokens"] == 2048
    assert "127.0.0.1" in serialized
    assert SG.verify_receipt_digest(receipt) is True

    # assert_receipt_clean must fail closed on robot-swarm host, public IP, and PEM blocks.
    for leak_obj in (
        {"host": "robot-swarm-1"},
        {"ip": "203.0.113.42"},
        {"ip6": "2001:db8::42"},
        {"pem": pem_block},
        {"bare": "api.openai.com"},
    ):
        with pytest.raises(ValueError, match="receipt redaction check failed"):
            SG.assert_receipt_clean(json.dumps(leak_obj, allow_nan=False))


def test_r3_punctuation_boundary_redaction_ipv4_ipv6_and_hostnames() -> None:
    sample_digest = "a1b2c3d4e5f60718293a4b5c6d7e8f90" * 2
    payload: dict[str, object] = {
        "mode": "mock",
        "timestamp_utc": "2026-12-31T02:40:23.123456+00:00",
        "notes": [
            "reached peer at 136.243.47.243.",
            "tls failed at 136.243.47.243:8443.",
            "endpoints: 198.51.100.7, 203.0.113.9; (192.0.2.5) [198.51.100.8] 203.0.113.10: ok",
            "connected to api.internal.corp.",
            "host db.internal.corp: timeout; (edge.internal.corp) [proxy.internal.corp], ok",
            "worker robot-swarm-1.",
            "worker robot-swarm-6.internal.corp.",
            "worker robot-swarm-2:22.",
            "ipv6 sentence-final 2001:db8::42.",
            "ipv6 trailing colon 2001:db8::43: timeout",
            "ipv6 full trailing colon 2001:db8:0:0:0:0:0:1: failed",
            "ipv6 bracketed sentence-final [2a01:4f8:c2c:1d5a::1].",
            "ipv6 bracketed trailing colon [2a01:4f8:c2c:1d5a::2]: failed",
            "ipv6 bracketed port period [2a01:4f8:c2c:1d5a::3]:8443.",
            "peer:2001:db8::42",
            "addr:2a01:4f8:c2c:1d5a::1",
            "ip:2001:db8:0:0:0:0:0:1",
            "node:2001:db8:0:0:0:0:0:1",
            "peer1:2600:1f18:1234:5600:abcd:ef01:2345:6789",
            "abc123:2001:db8::42",
            "robot-swarm-1-eth0",
            "node-robot-swarm-1",
            "robot-swarm-1- down",
            "host_api.internal.corp",
            "db_1.internal.corp",
            "...api.internal.corp",
            "api.internal.corp- down",
            "...203.0.113.9",
            "app.203.0.113.9.sslip.io",
            "safe versions: 1.2.3.4.5 and 3.12.1 and 0.25",
            f"safe digest: {sample_digest}",
            "safe loopback: 127.0.0.1. localhost. ::1.",
        ],
    }
    receipt = SG.build_receipt(payload)
    serialized = json.dumps(receipt, sort_keys=True, allow_nan=False)

    for forbidden in (
        "136.243.47.243",
        "198.51.100.7",
        "203.0.113.9",
        "192.0.2.5",
        "198.51.100.8",
        "203.0.113.10",
        "api.internal.corp",
        "db.internal.corp",
        "edge.internal.corp",
        "proxy.internal.corp",
        "host_api.internal.corp",
        "db_1.internal.corp",
        "...api.internal.corp",
        "api.internal.corp- down",
        "1.internal.corp",
        "...203.0.113.9",
        "app.203.0.113.9.sslip.io",
        "robot-swarm-1",
        "robot-swarm-1-eth0",
        "node-robot-swarm-1",
        "robot-swarm-1- down",
        "robot-swarm-6",
        "robot-swarm-2",
        "2001:db8::42",
        "peer:2001:db8::42",
        "2001:db8::43",
        "2001:db8:0:0:0:0:0:1",
        "ip:2001:db8:0:0:0:0:0:1",
        "node:2001:db8:0:0:0:0:0:1",
        "2600:1f18:1234:5600:abcd:ef01:2345:6789",
        "peer1:2600:1f18:1234:5600:abcd:ef01:2345:6789",
        "abc123:2001:db8::42",
        "2a01:4f8:c2c:1d5a::1",
        "addr:2a01:4f8:c2c:1d5a::1",
        "2a01:4f8:c2c:1d5a::2",
        "2a01:4f8:c2c:1d5a::3",
    ):
        assert forbidden not in serialized, f"leaked {forbidden!r} in receipt"

    # Valid version numbers, SHA-256 digests, schema version, timestamps, and loopback survive.
    for preserved in (
        "1.2.3.4.5",
        "3.12.1",
        "0.25",
        sample_digest,
        "127.0.0.1.",
        "localhost.",
        "::1.",
        "2026-12-31T02:40:23.123456+00:00",
        "swarmlab.stress_gateway.receipt.v1",
    ):
        assert preserved in serialized, f"unexpectedly scrubbed {preserved!r}"
    assert SG.verify_receipt_digest(receipt) is True

    # assert_receipt_clean MUST fail closed on every punctuation-boundary leak variant.
    for raw_leak in (
        {"msg": "at 136.243.47.243."},
        {"msg": "at 136.243.47.243:8443."},
        {"msg": "...203.0.113.9"},
        {"msg": "app.203.0.113.9.sslip.io"},
        {"msg": "host api.internal.corp."},
        {"msg": "host_api.internal.corp"},
        {"msg": "db_1.internal.corp"},
        {"msg": "...api.internal.corp"},
        {"msg": "api.internal.corp- down"},
        {"msg": "worker robot-swarm-1."},
        {"msg": "worker robot-swarm-1.internal.corp."},
        {"msg": "robot-swarm-1-eth0"},
        {"msg": "node-robot-swarm-1"},
        {"msg": "robot-swarm-1- down"},
        {"msg": "peer 2001:db8::42."},
        {"msg": "peer 2001:db8::42: timeout"},
        {"msg": "peer 2001:db8:0:0:0:0:0:1: failed"},
        {"msg": "peer:2001:db8::42"},
        {"msg": "addr:2a01:4f8:c2c:1d5a::1"},
        {"msg": "ip:2001:db8:0:0:0:0:0:1"},
        {"msg": "node:2001:db8:0:0:0:0:0:1"},
        {"msg": "peer1:2600:1f18:1234:5600:abcd:ef01:2345:6789"},
        {"msg": "abc123:2001:db8::42"},
        {"msg": "peer [2a01:4f8:c2c:1d5a::1]."},
        {"msg": "peer [2a01:4f8:c2c:1d5a::1]: timeout"},
    ):
        with pytest.raises(ValueError, match="receipt redaction check failed"):
            SG.assert_receipt_clean(json.dumps(raw_leak, allow_nan=False))

    # IPv4 matcher specifically catches dotted-prefix IPv4 without false-positiving on versions.
    assert "non_loopback_ip" in SG.scan_for_secrets("...203.0.113.9")
    assert "non_loopback_ip" in SG.scan_for_secrets("app.203.0.113.9.sslip.io")
    assert "non_loopback_ip" not in SG.scan_for_secrets("1.2.3.4.5")
    assert SG.scan_for_secrets("swarmlab.stress_gateway.receipt.v1") == []


def test_r2_real_window_duration_offered_rate_duplicate_index_and_threshold_50() -> None:
    # 1. Duplicate window_index cannot count as 2 qualifying windows.
    dup_windows = [
        _win(40.0, 0, calls=200, duration=300.0, u429=0),
        _win(40.0, 0, calls=200, duration=300.0, u429=0),
    ]
    dup_report = SG.detect_knee(dup_windows)
    assert dup_report.status == "inconclusive"
    assert dup_report.spec_window_compliant is False
    assert "duplicate_window_index" in dup_report.levels[0].triggers

    # 2. Offered-rate mismatch (claiming 100 RPM with only 60 calls in 300s = 12 RPM) fails qualification.
    mismatch_windows = [
        _win(100.0, 0, calls=60, duration=300.0, u429=0),
        _win(100.0, 1, calls=60, duration=300.0, u429=0),
    ]
    mm_report = SG.detect_knee(mismatch_windows)
    assert mm_report.status == "inconclusive"
    assert mm_report.spec_window_compliant is False
    assert "offered_rate_mismatch" in mm_report.levels[0].triggers

    # 3. Premature short-circuit (duration < configured_duration_seconds) fails qualification.
    short_windows = [
        _win(40.0, 0, calls=200, duration=300.0, configured_duration=600.0, u429=0),
        _win(40.0, 1, calls=200, duration=300.0, configured_duration=600.0, u429=0),
    ]
    short_report = SG.detect_knee(short_windows)
    assert short_report.status == "inconclusive"
    assert short_report.spec_window_compliant is False

    # 4. Unpaced fast window records true measured elapsed_seconds (NOT fabricated configured duration).
    cfg = MockPoolUpstreamConfig(provider="openai", seat_count=2)
    with MockPoolUpstreamServer(cfg) as upstream, _make_gateway(upstream.url) as gw:
        res = SG.run_gateway_load_ladder(
            gw,
            ladder_config=SG.LadderConfig(
                rpm_levels=(600.0,),
                windows_per_level=2,
                calls_per_window=50,
                window_duration_seconds=300.0,
                logical_slots=4,
                pace_requests=False,
            ),
            upstream=upstream,
        )
        assert all(w.elapsed_seconds < 300.0 for w in res.windows)
        assert res.knee.status == "inconclusive"
        assert res.knee.spec_window_compliant is False

        # 5. Default policy NEVER lowers min_calls_per_window below 50 to match calls_per_window=20.
        res_20 = SG.run_gateway_load_ladder(
            gw,
            ladder_config=SG.LadderConfig(
                rpm_levels=(12000.0,),
                windows_per_level=2,
                calls_per_window=20,
                window_duration_seconds=0.05,
                logical_slots=4,
                pace_requests=True,
            ),
            upstream=upstream,
        )
        assert res_20.knee.status == "inconclusive"
        assert res_20.knee.spec_window_compliant is False


def test_r2_lease_renewal_past_deadline_horizon_and_timeout_zero_goodput_gating() -> None:
    # 1. Run a window >3x longer than gateway max_deadline_seconds (simulating >30s window vs 30s lease).
    cfg = MockPoolUpstreamConfig(provider="openai", seat_count=2)
    with (
        MockPoolUpstreamServer(cfg) as upstream,
        _make_gateway(
            upstream.url,
            default_deadline_seconds=0.25,
            max_deadline_seconds=0.25,
        ) as gw,
    ):
        res = SG.run_gateway_load_ladder(
            gw,
            ladder_config=SG.LadderConfig(
                rpm_levels=(3600.0,),
                windows_per_level=1,
                calls_per_window=55,
                window_duration_seconds=0.90,
                logical_slots=2,
                max_workers=4,
                pace_requests=True,
                lease_deadline_seconds=0.25,
            ),
            knee_policy=SG.KneePolicy(
                required_windows=1,
                min_calls_per_window=50,
                min_window_duration_seconds=0.80,
            ),
            upstream=upstream,
        )
        assert res.lease_renewals >= 2
        assert res.leaked_leases == 0
        assert res.windows[0].local_504_count == 0
        assert res.windows[0].timeout_count == 0
        assert res.windows[0].other_error_count == 0
        assert res.windows[0].completed_calls == res.windows[0].offered_calls >= 55

    # 2. Timeout / 5xx / zero-goodput windows MUST NOT pass or claim lower_bound_rpm.
    timeout_wins = [
        _win(40.0, 0, calls=200, duration=300.0, timeouts=200, completed=0, goodput=0.0),
        _win(40.0, 1, calls=200, duration=300.0, timeouts=200, completed=0, goodput=0.0),
    ]
    to_report = SG.detect_knee(timeout_wins)
    assert to_report.status == "inconclusive"
    assert to_report.lower_bound_rpm is None
    assert to_report.levels[0].verdict == "fail"

    local_504_wins = [
        _win(40.0, 0, calls=200, duration=300.0, l504=10),
        _win(40.0, 1, calls=200, duration=300.0, l504=10),
    ]
    l504_report = SG.detect_knee(local_504_wins)
    assert l504_report.status == "inconclusive"
    assert l504_report.lower_bound_rpm is None
    assert l504_report.levels[0].verdict == "inconclusive"

    # End-to-end 100% 503 upstream -> zero goodput, never claims pass or lower_bound_rpm.
    cfg_503 = MockPoolUpstreamConfig(provider="openai", seat_count=2, inject_503_rate=1.0)
    with MockPoolUpstreamServer(cfg_503) as upstream, _make_gateway(upstream.url) as gw:
        res_503 = SG.run_gateway_load_ladder(
            gw,
            ladder_config=SG.LadderConfig(
                rpm_levels=(12000.0,),
                windows_per_level=2,
                calls_per_window=50,
                window_duration_seconds=0.05,
                logical_slots=4,
                pace_requests=True,
            ),
            knee_policy=SG.KneePolicy(min_window_duration_seconds=0.05, min_calls_per_window=50),
            upstream=upstream,
        )
        assert res_503.total_completed_calls == 0
        assert all(w.error_5xx_count >= 50 for w in res_503.windows)
        assert res_503.knee.status == "inconclusive"
        assert res_503.knee.lower_bound_rpm is None


def test_r2_live_budget_guard_rpm_tpm_seats_targets_prompt_estimate_and_settlement() -> None:
    clock = _VirtualClock(start=2000.0)
    # Effective caps: RPM = min(100, floor(20*0.1))=2, TPM = min(100000, floor(15000*0.1))=1500, seat_count=2.
    policy = _valid_live_policy(
        pricing={
            ("openai", "gpt-test"): SG.ModelPrice(
                input_usd_per_1m=Decimal("10.00"),
                output_usd_per_1m=Decimal("20.00"),
            ),
            ("openai", "gpt-unapproved"): SG.ModelPrice(
                input_usd_per_1m=Decimal("1.00"),
                output_usd_per_1m=Decimal("1.00"),
            ),
        },
        quotas={
            "openai": SG.ProviderQuota(
                approved_rpm=100,
                approved_tpm=100_000,
                documented_remaining_rpm=20,
                documented_remaining_tpm=15_000,
                documented_remaining_daily_calls=1000,
                seat_count=2,
            )
        },
        target_models=(("openai", "gpt-test"),),
    )
    guard = SG.LiveBudgetGuard(policy, clock=clock)

    # 1. Conservative prompt_text upper bound (1 token/UTF-8 byte + framing) blocks under-reserving.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-0",
            prompt_text="a" * 400,
            input_tokens=1,
            max_output_tokens=16,
        )
    assert exc_info.value.code == "input_tokens_understated"

    # Dense punctuation/symbol prompt: 220 UTF-8 bytes (bytes/4=55 would pass input_tokens=60,
    # but conservative 1 token/byte + framing MUST reject input_tokens=60 fail-closed!).
    dense_prompt = "!@#$%^&*()[]{}<>?/\\|~`" * 10
    assert len(dense_prompt.encode("utf-8")) == 220
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-0",
            prompt_text=dense_prompt,
            input_tokens=60,
            max_output_tokens=16,
        )
    assert exc_info.value.code == "input_tokens_understated"

    # Multibyte UTF-8 / CJK prompt (80 chars = 240 UTF-8 bytes) rejects 100 declared tokens.
    cjk_prompt = "中" * 80
    assert len(cjk_prompt.encode("utf-8")) == 240
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-0",
            prompt_text=cjk_prompt,
            input_tokens=100,
            max_output_tokens=16,
        )
    assert exc_info.value.code == "input_tokens_understated"

    # Dense prompt whose conservative byte upper bound exceeds max_input_tokens is rejected.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-0",
            prompt_text="!" * SG.MAX_LIVE_INPUT_TOKENS,
            input_tokens=SG.MAX_LIVE_INPUT_TOKENS,
            max_output_tokens=16,
        )
    assert exc_info.value.code == "input_tokens_exceeded"

    # Dense prompt at its conservative upper bound charges full conservative tokens & USD.
    guard_dense = SG.LiveBudgetGuard(policy, clock=clock)
    dense_bound = len(dense_prompt.encode("utf-8")) + SG.LIVE_PROMPT_FRAMING_OVERHEAD_TOKENS
    r_dense = guard_dense.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text=dense_prompt,
        input_tokens=dense_bound,
        max_output_tokens=16,
    )
    assert r_dense.reserved_input_tokens == dense_bound
    assert r_dense.reserved_usd == policy.pricing[("openai", "gpt-test")].cost_usd(dense_bound, 16)
    assert guard_dense.snapshot()["reserved_tokens"] == dense_bound + 16
    guard_dense.settle_call(
        r_dense, status_code=200, prompt_tokens=dense_bound, completion_tokens=16
    )

    # Empty prompt still enforces LIVE_PROMPT_FRAMING_OVERHEAD_TOKENS (4): 1 is rejected, 4 succeeds.
    guard_empty = SG.LiveBudgetGuard(policy, clock=clock)
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard_empty.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-0",
            prompt_text="",
            input_tokens=1,
            max_output_tokens=16,
        )
    assert exc_info.value.code == "input_tokens_understated"
    r_empty = guard_empty.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text="",
        input_tokens=SG.LIVE_PROMPT_FRAMING_OVERHEAD_TOKENS,
        max_output_tokens=16,
    )
    assert r_empty.reserved_input_tokens == SG.LIVE_PROMPT_FRAMING_OVERHEAD_TOKENS == 4
    guard_empty.settle_call(
        r_empty,
        status_code=200,
        prompt_tokens=SG.LIVE_PROMPT_FRAMING_OVERHEAD_TOKENS,
        completion_tokens=16,
    )

    # 2. Rolling 60s TPM cap enforced (1500 TPM cap).
    r1 = guard.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text="hello",
        input_tokens=900,
        max_output_tokens=100,
    )
    guard.settle_call(r1, status_code=200, prompt_tokens=900, completion_tokens=100)
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-1",
            prompt_text="hello",
            input_tokens=500,
            max_output_tokens=100,  # 1000 + 600 > 1500 TPM
        )
    assert exc_info.value.code == "tpm_cap_exceeded"

    # 3. Rolling 60s RPM cap enforced (2 RPM cap), and seat_count=2 enforced.
    r2 = guard.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-1",
        prompt_text="hello",
        input_tokens=100,
        max_output_tokens=50,
    )
    guard.settle_call(r2, status_code=200, prompt_tokens=100, completion_tokens=50)
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-0",
            prompt_text="hello",
            input_tokens=10,
            max_output_tokens=10,
        )
    assert exc_info.value.code == "rpm_cap_exceeded"

    # Advance clock > 60s -> rolling window clears, now excess 3rd seat is rejected!
    clock.advance(61.0)
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-2-excess",
            prompt_text="hello",
            input_tokens=10,
            max_output_tokens=10,
        )
    assert exc_info.value.code == "seat_count_exceeded"

    # 4. Unapproved target_models entry halts fail-closed.
    guard_unapproved = SG.LiveBudgetGuard(policy, clock=clock)
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard_unapproved.reserve_call(
            provider="openai",
            model="gpt-unapproved",
            seat_id="seat-0",
            prompt_text="hello",
            input_tokens=10,
            max_output_tokens=10,
        )
    assert exc_info.value.code == "unapproved_target"
    assert guard_unapproved.halted is True

    # 5. Missing pricing during reserve_call MUST halt guard fail-closed.
    guard_missing = SG.LiveBudgetGuard(policy, clock=clock)
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard_missing.reserve_call(
            provider="openai",
            model="no-such-model",
            seat_id="seat-0",
            prompt_text="hello",
            input_tokens=10,
            max_output_tokens=10,
        )
    assert exc_info.value.code == "missing_pricing"
    assert guard_missing.halted is True

    mutable_policy = _valid_live_policy()
    missing_quota = SG.LiveBudgetGuard(mutable_policy)
    mutable_policy.quotas.clear()
    with pytest.raises(SG.LiveInterlockError, match="missing_quota"):
        missing_quota.reserve_call(
            provider="openai",
            model="gpt-test",
            seat_id="seat-0",
            prompt_text="hello",
            input_tokens=10,
            max_output_tokens=10,
        )
    assert missing_quota.halted

    # 6. Settlement binds strictly to guard_id and every stored reservation field (rejects forged/foreign).
    guard_tampered = SG.LiveBudgetGuard(policy, clock=clock)
    real_res = guard_tampered.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text="hello",
        input_tokens=500,
        max_output_tokens=100,
    )
    tampered = SG.LiveReservation(
        reservation_id=real_res.reservation_id,
        provider="openai",
        model="gpt-unapproved",
        seat_id="seat-1",
        reserved_usd=Decimal("0.00"),
        reserved_input_tokens=9999,
        reserved_output_tokens=9999,
        guard_id=real_res.guard_id,
    )
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard_tampered.settle_call(
            tampered, status_code=200, prompt_tokens=500, completion_tokens=100
        )
    assert exc_info.value.code == "reservation_mismatch"
    assert guard_tampered.halted is True
    # Active reservation and seat were NOT released or settled by the tampered call.
    tampered_snap = guard_tampered.snapshot()
    assert Decimal(str(tampered_snap["reserved_usd"])) == real_res.reserved_usd
    assert tampered_snap["reserved_tokens"] == 600
    assert Decimal(str(tampered_snap["spent_usd"])) == Decimal("0")

    # Foreign-guard reservation with colliding reservation_id=1 MUST be rejected fail-closed.
    guard_other = SG.LiveBudgetGuard(policy, clock=clock)
    guard_target = SG.LiveBudgetGuard(policy, clock=clock)
    res_other = guard_other.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text="hello",
        input_tokens=500,
        max_output_tokens=100,
    )
    res_target = guard_target.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text="hello",
        input_tokens=500,
        max_output_tokens=100,
    )
    assert res_other.reservation_id == res_target.reservation_id == 1
    assert res_other.guard_id != res_target.guard_id
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard_target.settle_call(
            res_other, status_code=200, prompt_tokens=500, completion_tokens=100
        )
    assert exc_info.value.code == "foreign_reservation"
    assert guard_target.halted is True
    target_snap = guard_target.snapshot()
    assert Decimal(str(target_snap["reserved_usd"])) == res_target.reserved_usd
    assert target_snap["reserved_tokens"] == 600
    assert Decimal(str(target_snap["spent_usd"])) == Decimal("0")

    # Unknown reservation_id with matching guard_id is also rejected fail-closed.
    guard_unknown = SG.LiveBudgetGuard(policy, clock=clock)
    ghost = SG.LiveReservation(
        reservation_id=999,
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        reserved_usd=Decimal("0.01"),
        reserved_input_tokens=50,
        reserved_output_tokens=10,
        guard_id=guard_unknown.guard_id,
    )
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard_unknown.settle_call(ghost, status_code=200, prompt_tokens=50, completion_tokens=10)
    assert exc_info.value.code == "unknown_reservation"
    assert guard_unknown.halted is True

    # Legitimate reservation settles cleanly, frees seat-0, and negative usage halts guard.
    guard_settle = SG.LiveBudgetGuard(policy, clock=clock)
    valid_res = guard_settle.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text="hello",
        input_tokens=500,
        max_output_tokens=100,
    )
    guard_settle.settle_call(valid_res, status_code=200, prompt_tokens=500, completion_tokens=100)
    expected_usd = policy.pricing[("openai", "gpt-test")].cost_usd(500, 100)
    assert Decimal(str(guard_settle.snapshot()["spent_usd"])) == expected_usd
    r_next = guard_settle.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text="hello again",
        input_tokens=50,
        max_output_tokens=10,
    )
    # Negative usage halts guard and raises.
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard_settle.settle_call(r_next, status_code=200, prompt_tokens=-5, completion_tokens=10)
    assert exc_info.value.code == "invalid_usage"
    assert guard_settle.halted is True

    # Usage exceeding reservation charges max(reserved, actual), halts guard, and raises.
    guard_over = SG.LiveBudgetGuard(policy, clock=clock)
    r_over = guard_over.reserve_call(
        provider="openai",
        model="gpt-test",
        seat_id="seat-0",
        prompt_text="hello",
        input_tokens=50,
        max_output_tokens=10,
    )
    with pytest.raises(SG.LiveInterlockError) as exc_info:
        guard_over.settle_call(r_over, status_code=200, prompt_tokens=500, completion_tokens=100)
    assert exc_info.value.code == "usage_exceeded_reservation"
    assert guard_over.halted is True
    assert Decimal(str(guard_over.snapshot()["spent_usd"])) == policy.pricing[
        ("openai", "gpt-test")
    ].cost_usd(500, 100)


def test_r2_write_receipt_refuses_symlinks_enforces_cap_and_atomic_0600(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("DO NOT OVERWRITE\n", encoding="utf-8")
    link_target = tmp_path / "receipt_link.json"
    link_target.symlink_to(victim)

    with pytest.raises(OSError, match="symlink"):
        SG.write_receipt(link_target, {"mode": "dry_run"})
    assert victim.read_text(encoding="utf-8") == "DO NOT OVERWRITE\n"

    # Symlink parent directory also refused.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(OSError, match="symlink"):
        SG.write_receipt(link_dir / "receipt.json", {"mode": "dry_run"})

    # Size cap enforced fail-closed.
    with pytest.raises(ValueError, match="exceeds cap"):
        SG.write_receipt(tmp_path / "tiny.json", {"mode": "dry_run"}, max_bytes=32)

    # Valid atomic write produces 0o600 regular file with zero leftover temp files.
    out = tmp_path / "clean_receipt.json"
    written = SG.write_receipt(out, {"mode": "dry_run", "total_tokens": 42})
    assert SG.verify_receipt_digest(written) is True
    mode = stat.S_IMODE(os.lstat(out).st_mode)
    assert mode == 0o600
    assert not list(tmp_path.glob("*.tmp"))


def test_r2_mock_upstream_zero_raw_body_bounded_reads_and_clean_draining() -> None:
    # 1. Zero raw body or secret identifier retention in UpstreamRequestRecord.
    secret_prompt = "TOP-SECRET-PROMPT-CONTENT-99999"
    secret_req_id = "req-secret-id-88888"
    cfg = MockPoolUpstreamConfig(provider="openai", max_request_body_bytes=256)
    with MockPoolUpstreamServer(cfg) as upstream, _make_gateway(upstream.url) as gw:
        token = gw.issue_slot_token("rec-slot")
        res = SG.send_gateway_turn(
            gw.url,
            slot_token=token,
            headers={"X-Request-Id": secret_req_id},
            payload={
                "model": "mock-openai",
                "messages": [{"role": "user", "content": secret_prompt}],
            },
        )
        assert res.status_code == 200
        recs = upstream.records()
        assert len(recs) == 1
        assert not hasattr(recs[0], "parsed_body")
        assert secret_prompt not in repr(recs[0])
        assert secret_req_id not in repr(recs[0])

        # 2. Oversized Content-Length rejected with 413; negative Content-Length rejected with 400.
        conn = http.client.HTTPConnection("127.0.0.1", upstream.server_port, timeout=3.0)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=b"x" * 512,
                headers={"Content-Type": "application/json", "Content-Length": "512"},
            )
            resp_big = conn.getresponse()
            resp_big.read()
            assert resp_big.status == 413
        finally:
            conn.close()

        raw_sock = socket.create_connection(("127.0.0.1", upstream.server_port), timeout=3.0)
        try:
            raw_sock.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: -5\r\n\r\n"
            )
            raw_resp = raw_sock.recv(4096)
            assert b"400" in raw_resp
        finally:
            raw_sock.close()

        with socket.create_connection(("127.0.0.1", upstream.server_port), timeout=3) as sock:
            sock.sendall(b"POST /v1/messages HTTP/1.0\r\nContent-Length: 5\r\n\r\n{}")
            sock.shutdown(socket.SHUT_WR)
            assert b"400" in sock.recv(4096)
        assert upstream.request_count == 1

    # 3. Active handlers drain cleanly and interruptibly on stop() / context exit.
    started = threading.Event()
    slow_cfg = MockPoolUpstreamConfig(
        provider="openai",
        base_latency_s=30.0,
        socket_timeout_seconds=1.0,
    )
    server = MockPoolUpstreamServer(slow_cfg, on_request_started=lambda _seq: started.set())
    server.start()
    client_done = threading.Event()

    def _hit_slow() -> None:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5.0)
        try:
            conn.request(
                "POST", "/v1/chat/completions", body=b"{}", headers={"Content-Length": "2"}
            )
            conn.getresponse().read()
        except Exception:
            pass
        finally:
            conn.close()
            client_done.set()

    t = threading.Thread(target=_hit_slow, daemon=True)
    t.start()
    assert started.wait(timeout=3.0)
    t0 = time.monotonic()
    server.stop()
    stop_elapsed = time.monotonic() - t0
    t.join(timeout=2.0)
    assert stop_elapsed < 2.0
    assert server.active_handler_count == 0
    assert client_done.is_set() and not t.is_alive()
    assert all(stats["inflight"] == 0 for stats in server.seat_stats().values())


def test_r2_loopback_enforcement_accurate_overhead_and_retry_after_honoring() -> None:
    # 1. Loopback enforcement refuses remote hosts and non-http schemes.
    for bad_url in (
        "https://api.openai.com",
        "http://203.0.113.10:8080",
        "http://robot-swarm-1:8080",
        "http://0.0.0.0:8080",
    ):
        with pytest.raises(ValueError, match=r"loopback|http"):
            SG.send_gateway_turn(
                bad_url,
                slot_token="dummy",
                headers={},
                payload={"model": "m", "messages": []},
            )

    # 2. Accurate gateway_overhead_p95_ms subtracts upstream processing time.
    slow_up_cfg = MockPoolUpstreamConfig(provider="openai", seat_count=2, base_latency_s=0.12)
    with MockPoolUpstreamServer(slow_up_cfg) as upstream, _make_gateway(upstream.url) as gw:
        res = SG.run_gateway_load_ladder(
            gw,
            ladder_config=SG.LadderConfig(
                rpm_levels=(6000.0,),
                windows_per_level=1,
                calls_per_window=4,
                window_duration_seconds=0.05,
                logical_slots=4,
                max_workers=4,
                pace_requests=False,
            ),
            upstream=upstream,
        )
        win = res.windows[0]
        assert win.client_e2e_p95_ms >= 100.0
        assert win.client_e2e_p95_ms - win.gateway_overhead_p95_ms >= 110.0

    # 3. Retry-After is ON by default, CLI-wired, and NEVER dispatches before cooldown expires.
    assert SG.LadderConfig().honor_retry_after is True
    default_cli = SG.build_parser().parse_args([])
    assert default_cli.honor_retry_after is True
    assert default_cli.max_retry_after_sleep_s is None
    override_cli = SG.build_parser().parse_args(
        ["--no-honor-retry-after", "--max-retry-after-sleep-s", "0.5"]
    )
    assert override_cli.honor_retry_after is False
    assert override_cli.max_retry_after_sleep_s == 0.5
    assert SG.main(["--dry-run", "--max-retry-after-sleep-s", "-0.1"]) != 0
    assert SG.main(["--dry-run", "--max-retry-after-sleep-s", "nan"]) != 0

    # Capped Retry-After (< requested cooldown) MUST NOT dispatch early AND MUST NOT claim honored.
    ra_cfg = MockPoolUpstreamConfig(
        provider="openai",
        seat_count=1,
        fault_schedule={
            1: UpstreamFault(status_code=429, reason="scripted_429", retry_after_s=0.25)
        },
    )
    with MockPoolUpstreamServer(ra_cfg) as upstream, _make_gateway(upstream.url) as gw:
        capped = SG.run_gateway_load_ladder(
            gw,
            ladder_config=SG.LadderConfig(
                rpm_levels=(6000.0,),
                windows_per_level=1,
                calls_per_window=2,
                window_duration_seconds=0.01,
                logical_slots=2,  # A new slot cannot bypass a shared provider cooldown.
                max_workers=1,
                pace_requests=False,
                max_retry_after_sleep_s=0.05,
            ),
            upstream=upstream,
        )
        assert capped.windows[0].retry_after_honored_count == 0
        assert capped.windows[0].upstream_429_count == 1
        # Cooled-down 2nd call was skipped rather than dispatched before the 0.25s deadline.
        assert upstream.request_count == 1
        assert len(upstream.records()) == 1

    # Default honor_retry_after=True (not passed explicitly) waits full cooldown before dispatching!
    ra_cfg2 = MockPoolUpstreamConfig(
        provider="openai",
        seat_count=1,
        fault_schedule={
            1: UpstreamFault(status_code=429, reason="scripted_429", retry_after_s=0.12)
        },
    )
    with MockPoolUpstreamServer(ra_cfg2) as upstream, _make_gateway(upstream.url) as gw:
        # Window 0 sends 1 call (gets 429 + Retry-After 0.12s); Window 1 honors the persisted cooldown!
        persisted = SG.run_gateway_load_ladder(
            gw,
            ladder_config=SG.LadderConfig(
                rpm_levels=(6000.0,),
                windows_per_level=2,
                calls_per_window=1,
                window_duration_seconds=0.01,
                logical_slots=1,
                max_workers=1,
                pace_requests=False,
            ),
            upstream=upstream,
        )
        assert persisted.windows[0].upstream_429_count == 1
        assert persisted.windows[1].retry_after_honored_count == 1
        recs = upstream.records()
        assert len(recs) == 2
        assert recs[1].timestamp_monotonic - recs[0].timestamp_monotonic >= 0.12

    # Same-window subsequent request on cooled-down seat also never dispatches before cooldown expires.
    ra_cfg3 = MockPoolUpstreamConfig(
        provider="openai",
        seat_count=1,
        fault_schedule={
            1: UpstreamFault(status_code=429, reason="scripted_429", retry_after_s=0.12)
        },
    )
    with MockPoolUpstreamServer(ra_cfg3) as upstream, _make_gateway(upstream.url) as gw:
        same_win = SG.run_gateway_load_ladder(
            gw,
            ladder_config=SG.LadderConfig(
                rpm_levels=(6000.0,),
                windows_per_level=1,
                calls_per_window=2,
                window_duration_seconds=0.01,
                logical_slots=1,
                max_workers=1,
                pace_requests=False,
            ),
            upstream=upstream,
        )
        assert same_win.windows[0].upstream_429_count == 1
        assert same_win.windows[0].retry_after_honored_count == 1
        recs3 = upstream.records()
        assert len(recs3) == 2
        assert recs3[1].timestamp_monotonic - recs3[0].timestamp_monotonic >= 0.12


def test_r2_stop_file_before_oracle_strict_cli_nan_and_p3_cleanups(tmp_path: Path) -> None:
    # 1. Pre-existing --stop-file aborts BEFORE oracle (0 upstream calls) and returns nonzero.
    stop_file = tmp_path / "preexisting.stop"
    stop_file.write_text("halt\n", encoding="utf-8")
    abort_out = tmp_path / "abort_receipt.json"
    rc = SG.main(["--stop-file", str(stop_file), "--out", str(abort_out)])
    assert rc != 0
    abort_receipt = cast(dict[str, object], json.loads(abort_out.read_text(encoding="utf-8")))
    assert abort_receipt["aborted_by_stop_file"] is True
    assert abort_receipt["dedupe_oracle"] is None
    assert cast(dict[str, object], abort_receipt["upstream_summary"])["request_count"] == 0

    # 1b. Mid-run stop-file creation cancels/skips remaining queued work immediately.
    mid_stop = tmp_path / "midrun.stop"

    def _trigger_mid_stop(seq: int) -> None:
        if seq == 2:
            mid_stop.write_text("stop-mid-run\n", encoding="utf-8")

    mid_cfg = MockPoolUpstreamConfig(provider="openai", seat_count=1, base_latency_s=0.05)
    with (
        MockPoolUpstreamServer(mid_cfg, on_request_started=_trigger_mid_stop) as upstream_mid,
        _make_gateway(upstream_mid.url) as gw_mid,
    ):
        mid_res = SG.run_gateway_load_ladder(
            gw_mid,
            ladder_config=SG.LadderConfig(
                rpm_levels=(6000.0,),
                windows_per_level=2,
                calls_per_window=40,
                window_duration_seconds=0.5,
                logical_slots=2,
                max_workers=2,
                pace_requests=False,
                stop_file=mid_stop,
            ),
            upstream=upstream_mid,
        )
        assert mid_res.aborted_by_stop_file is True
        assert mid_res.total_offered_calls < 20
        assert mid_res.leaked_leases == 0

    # 2. Strict numeric CLI validation rejects nan/inf/non-positive fail-closed.
    assert SG.main(["--dry-run", "--window-seconds", "nan"]) != 0
    assert SG.main(["--dry-run", "--window-seconds", "inf"]) != 0
    assert SG.main(["--dry-run", "--window-seconds", "-1"]) != 0
    assert SG.main(["--dry-run", "--calls-per-window", "0"]) != 0
    assert SG.main(["--dry-run", "--slots", "0"]) != 0
    assert SG.main(["--dry-run", "--rpm-levels", "nan"]) != 0
    assert SG.main(["--dry-run", "--live-budget-usd", "inf"]) != 0

    # Strict finite JSON rejects NaN/Inf in build_receipt.
    with pytest.raises(ValueError):
        SG.build_receipt({"mode": "mock", "bad_metric": float("nan")})

    # Undersampled CLI run (--calls-per-window 20 < 50) returns nonzero because ladder is inconclusive.
    under_out = tmp_path / "under_receipt.json"
    rc_under = SG.main(
        [
            "--rpm-levels",
            "12000",
            "--windows-per-level",
            "2",
            "--calls-per-window",
            "20",
            "--window-seconds",
            "0.05",
            "--slots",
            "4",
            "--out",
            str(under_out),
        ]
    )
    assert rc_under != 0

    # 3. P3: next_bisection_rpm never returns < last_passing_rpm even for fractional brackets.
    frac_report = SG.detect_knee(
        [
            _win(10.6, 0, calls=53, duration=300.0, u429=0),
            _win(10.6, 1, calls=53, duration=300.0, u429=0),
            _win(11.3, 0, calls=57, duration=300.0, u429=5),
            _win(11.3, 1, calls=57, duration=300.0, u429=5),
        ]
    )
    assert frac_report.status == "bracketed"
    mid = SG.next_bisection_rpm(frac_report, min_step_rpm=0.5)
    assert mid is not None and 10.6 < mid < 11.3

    # 4. P3: Per-window active_seats is not polluted by prior oracle seats, and unexpected 4xx counted.
    cfg_401 = MockPoolUpstreamConfig(
        provider="openai",
        seat_count=4,
        fault_schedule={5: UpstreamFault(status_code=410, reason="gone_410")},
    )
    with MockPoolUpstreamServer(cfg_401) as upstream, _make_gateway(upstream.url) as gw:
        # Oracle uses 4 requests (hits 2 seats).
        oracle = SG.run_dedupe_and_accounting_oracle(
            gw, upstream, unique_turns=3, duplicate_replays=1
        )
        assert oracle.passed
        # Single-call ladder hits 1 seat and gets 410 (unexpected 4xx counted in other_error_count).
        res_410 = SG.run_gateway_load_ladder(
            gw,
            ladder_config=SG.LadderConfig(
                rpm_levels=(6000.0,),
                windows_per_level=1,
                calls_per_window=1,
                window_duration_seconds=0.01,
                logical_slots=1,
                max_workers=1,
                pace_requests=False,
            ),
            upstream=upstream,
        )
        assert res_410.windows[0].active_seats == 1
        assert res_410.windows[0].other_error_count == 1
