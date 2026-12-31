"""End-to-end offline tests for scripts/stress_gateway.py and tests/mock_pool_upstream.py."""

from __future__ import annotations

import importlib.util
import json
import math
import socket
import sys
import threading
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
    LiveInterlockError: type[_LiveInterlockError]
    ModelPrice: Callable[..., Any]
    ProviderQuota: Callable[..., Any]
    LiveInterlockPolicy: Callable[..., Any]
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

    def verify_receipt_digest(self, receipt: Mapping[str, object]) -> bool: ...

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
) -> InferenceGatewayServer:
    cfg = InferenceGatewayConfig(
        bind_host="127.0.0.1",
        bind_port=0,
        upstream_base_url=upstream_url,
        max_tracked_slots=max_tracked_slots,
        default_token_budget=default_token_budget,
        upstream_timeout_seconds=10.0,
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
    calls: int = 60,
    duration: float = 300.0,
    u429: int = 0,
    qp95: float = 0.2,
    goodput: float | None = None,
    tpm: float | None = None,
    seats: int = 4,
) -> Any:
    gp = rpm if goodput is None else goodput
    return SG.WindowObservation(
        offered_rpm=rpm,
        window_index=idx,
        duration_seconds=duration,
        offered_calls=calls,
        completed_calls=max(0, calls - u429),
        upstream_429_count=u429,
        local_429_count=0,
        queue_p95_seconds=qp95,
        achieved_goodput_rpm=gp,
        achieved_tpm=(gp * 1152.0) if tpm is None else tpm,
        active_seats=seats,
    )


def test_knee_detection_brackets_429_and_never_invents_exact_knee() -> None:
    windows = [
        _win(40.0, 0, calls=100, u429=0),
        _win(40.0, 1, calls=100, u429=1),  # 1% < 2% -> passes
        _win(48.0, 0, calls=100, u429=2),  # 2% >= 2% -> fails
        _win(48.0, 1, calls=100, u429=4),  # 4% >= 2% -> fails (repeated in 2 windows)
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
        _win(20.0, 0, calls=60, u429=0),
        _win(20.0, 1, calls=60, u429=0),
        _win(40.0, 0, calls=60, u429=5),  # fail
        _win(40.0, 1, calls=60, u429=0),  # pass
    ]
    unrep_report = SG.detect_knee(unrepeated)
    assert unrep_report.status == "lower_bound"
    assert unrep_report.last_passing_rpm == 20.0
    assert unrep_report.first_failing_rpm is None
    assert unrep_report.levels[1].verdict == "inconclusive"

    # First tested level already fails (no passing baseline) -> inconclusive.
    first_fail = [
        _win(50.0, 0, calls=60, u429=5),
        _win(50.0, 1, calls=60, u429=5),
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
    # At 24000 RPM (400 rps -> 50 reqs in ~0.13s < 0.4s): >= 15/50 (30% >= 2%) 429s in both windows.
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
            rpm_levels=(3600.0, 24000.0),
            windows_per_level=2,
            calls_per_window=50,
            window_duration_seconds=0.20,
            logical_slots=8,
            max_workers=12,
            pace_requests=True,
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
        assert result.knee.first_failing_rpm == 24000.0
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
                pace_requests=False,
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
            input_tokens=10,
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
    serialized = json.dumps(receipt, sort_keys=True)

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
        SG.assert_receipt_clean(json.dumps({"leak": fake_api_key}))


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
            "20",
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
