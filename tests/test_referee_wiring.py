"""Tests for TwoGateReferee adapter, fleet_runner CLI wiring, and DVR telemetry mapping."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster.fleet_dvr import FLEET_EVENT_KINDS, project_fleet_payload
from swarmlab.cluster.fleet_runner import (
    FleetRunner,
    build_parser,
    config_from_args,
)
from swarmlab.contracts import (
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    ToolStep,
    VerifierSpec,
)
from swarmlab.core.referee import RefereeConfig
from swarmlab.harness.live_agent import (
    BudgetMeter,
    ChatCompletion,
    ChatToolCall,
    LLMUsage,
    TurnRefereeInput,
    TurnRefereeResult,
)
from swarmlab.harness.referee import MAX_RECENT_STEPS, TwoGateReferee
from swarmlab.harness.referee_adapter import (
    extract_bench_samples,
    make_two_gate_referee_factory,
    snapshot_from_turn_input,
    steps_to_recent_dicts,
)
from swarmlab.telemetry.flusher import flush_bundle, load_and_verify_bundle
from swarmlab.telemetry.schema import DetailLevel, EventKind, SourceRuntime, build_event
from swarmlab.telemetry.scrubber import event_leak_count, project_event_for_export
from swarmlab.telemetry.store import TelemetryStore
from test_live_agent_and_rlvr import WORKER_TOKEN, FakeWorker, _git

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeChatClient:
    def __init__(self, responses: Sequence[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.messages_seen: list[list[dict[str, object]]] = []
        self.model_info = ModelInfo(family="test", model_name="fake-referee")

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        del tools, budget
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        self.messages_seen.append([dict(m) for m in messages])
        reply = self._responses[idx]
        if isinstance(reply, Exception):
            raise reply
        return ChatCompletion(
            content=reply,
            tool_calls=(),
            usage=LLMUsage(
                prompt_tokens=20,
                completion_tokens=10,
                total_tokens=30,
                cost_usd=0.0,
                cost_source="free",
            ),
            model="fake-referee",
            finish_reason="stop",
            latency_ms=4,
        )


def _step(
    index: int,
    tool_name: str,
    output: str,
    *,
    input_summary: str = "{}",
    exit_code: int | None = 0,
) -> ToolStep:
    return ToolStep(
        step_index=index,
        tool_name=tool_name,
        input_summary=input_summary,
        output_summary=output,
        exit_code=exit_code,
        duration_ms=10,
    )


def _turn_input(**kw: Any) -> TurnRefereeInput:
    defaults: dict[str, Any] = {
        "turn": 12,
        "max_turns": 24,
        "tool_calls": 10,
        "steps": (_step(0, "llm.turn", "t1", exit_code=None), _step(1, "read_file", "ok")),
        "turns_without_edit": 8,
        "baseline_metric": 1.0,
        "incumbent_metric": 0.95,
        "problem_id": "prob-min",
    }
    defaults.update(kw)
    return TurnRefereeInput(**defaults)


def _write_problem(
    tmp_path: Path,
    name: str,
    *,
    problem_id: str,
    direction: MetricDirection = MetricDirection.MINIMIZE,
    repo_dir: Path | None = None,
    base_sha: str | None = None,
) -> Path:
    spec = ProblemSpec(
        problem_id=problem_id,
        title=f"Problem {problem_id}",
        description="Optimize app.VALUE",
        repo_url=str(repo_dir or tmp_path),
        base_sha=base_sha or ("a" * 40),
        allowed_paths=("app.py",),
        frozen_paths=("verify.py",),
        verifier=VerifierSpec(
            command=("python3", "verify.py"),
            timeout_seconds=30,
            metric_key="score",
            direction=direction,
            parse_mode="json_stdout",
        ),
        baseline_metric=10.0,
    )
    path = tmp_path / name
    path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    return path


def _base_cli_args(tmp_path: Path, *problem_paths: Path) -> list[str]:
    problems = problem_paths or (_write_problem(tmp_path, "p1.json", problem_id="p-min"),)
    args = [
        "--worker",
        "http://127.0.0.1:19991",
        "--ledger",
        str(tmp_path / "ledger"),
        "--model",
        "test-model:free",
        "--episodes",
        "1",
        "--max-budget-usd",
        "1.0",
    ]
    for p in problems:
        args.extend(["--problem", str(p)])
    return args


# ---------------------------------------------------------------------------
# 1. Adapter unit tests
# ---------------------------------------------------------------------------


def test_extract_bench_samples_handles_reference_bench_json_delta_and_bad_outputs() -> None:
    steps = (
        _step(0, "llm.turn", "turn 1", exit_code=None),
        _step(
            1,
            "bench",
            (
                "exit_code=0\n[stdout]\n"
                "baseline core 0 n 3 median_s 1.000 spread_s 0.002\n"
                "current core 0 n 3 median_s 0.920 spread_s 0.001\n"
                "summary delta_pct -8.0 baseline_cached 1 fixture_cached 1\n"
            ),
        ),
        _step(2, "llm.turn", "turn 2", exit_code=None),
        _step(3, "bench", "exit_code=1\n[stderr]\ncompile failed\n", exit_code=1),
        _step(4, "bench", "exit_code=0\n[stdout]\nnot parseable at all\n", exit_code=0),
        _step(
            5,
            "bench",
            (
                "exit_code=0\n[stdout]\n"
                "baseline core 0 n 3 median_s 1.0\n"
                "current core 0 n 3 median_s 0.9\n"
                "current core 0 n 3 median_s 0.8\n"
                "summary delta_pct -15.0\n"
            ),
            exit_code=0,
        ),
        _step(6, "llm.turn", "turn 3", exit_code=None),
        _step(
            7,
            "bench",
            'exit_code=0\n[stdout]\n{"current_metric": 0.85, "baseline_metric": 1.0}\n',
        ),
        _step(8, "llm.turn", "turn 4", exit_code=None),
        _step(
            9,
            "bench",
            'exit_code=0\n[stdout]\n{"delta_pct": -20.0}\n',
        ),
        _step(10, "llm.turn", "turn 5", exit_code=None),
        _step(11, "bench", "exit_code=0\n[stdout]\nsummary delta_pct -5.0\n"),
        _step(12, "bench", '{"score": true}\n'),
        _step(13, "bench", '{"score": NaN}\n'),
        # Non-bench tools with numeric JSON must be ignored.
        _step(14, "bash", '{"score": 0.01}\n'),
    )

    samples = extract_bench_samples(steps, current_turn=6, baseline_metric=2.0)
    assert len(samples) == 4
    assert samples[0].turn == 1
    assert math.isclose(samples[0].current_metric, 0.92, rel_tol=1e-9)
    assert samples[0].baseline_metric is not None
    assert math.isclose(samples[0].baseline_metric, 1.0, rel_tol=1e-9)
    assert samples[1].turn == 3
    assert math.isclose(samples[1].current_metric, 0.85, rel_tol=1e-9)
    assert samples[1].baseline_metric is not None
    assert math.isclose(samples[1].baseline_metric, 1.0, rel_tol=1e-9)
    assert samples[2].turn == 4
    assert math.isclose(samples[2].current_metric, 1.6, rel_tol=1e-9)
    assert samples[2].baseline_metric is not None
    assert math.isclose(samples[2].baseline_metric, 2.0, rel_tol=1e-9)
    assert samples[3].turn == 5
    assert math.isclose(samples[3].current_metric, 1.9, rel_tol=1e-9)
    assert samples[3].baseline_metric is not None
    assert math.isclose(samples[3].baseline_metric, 2.0, rel_tol=1e-9)


def test_steps_to_recent_dicts_bounds_count_and_field_lengths() -> None:
    steps = tuple(
        _step(i, "bash", "Y" * 1000, input_summary="X" * 1000) for i in range(MAX_RECENT_STEPS + 10)
    )
    recent = steps_to_recent_dicts(steps)
    assert len(recent) == MAX_RECENT_STEPS
    assert recent[-1]["step_index"] == MAX_RECENT_STEPS + 9
    assert len(str(recent[0]["input_summary"])) <= 400
    assert len(str(recent[0]["output_summary"])) <= 400


def test_per_episode_factory_isolation_across_concurrent_threads() -> None:
    lock = threading.Lock()
    call_count = 0

    def judge(_messages: list[dict[str, object]]) -> str:
        nonlocal call_count
        with lock:
            call_count += 1
        return json.dumps({"action": "continue", "confidence": 40, "reason": "keep trying"})

    policy = RefereeConfig(
        min_turns=4,
        min_tool_calls=2,
        stall_window=2,
        check_interval_turns=5,
        gate1_only=False,
    )
    factory = make_two_gate_referee_factory(policy, llm_client=judge)
    hook_a = factory()
    hook_b = factory()

    barrier = threading.Barrier(2)
    results: dict[str, tuple[TurnRefereeResult, TurnRefereeResult]] = {}

    def run_episode(name: str, hook: Any) -> None:
        barrier.wait()
        r1 = hook(_turn_input(turn=6, tool_calls=5, turns_without_edit=4))
        # Turn 7 within check_interval_turns=5 MUST be throttled within the same episode.
        r2 = hook(_turn_input(turn=7, tool_calls=6, turns_without_edit=5))
        results[name] = (r1, r2)

    t1 = threading.Thread(target=run_episode, args=("a", hook_a))
    t2 = threading.Thread(target=run_episode, args=("b", hook_b))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # Each hook ran Gate 2 once on turn 6 (never blocked by the other hook!)
    # and throttled itself on turn 7.
    assert call_count == 2
    assert results["a"][0].gate == "gate2_continue"
    assert results["b"][0].gate == "gate2_continue"
    assert results["a"][1].gate == "gate2_throttled"
    assert results["b"][1].gate == "gate2_throttled"


def test_adapter_gate1_pass_stop_plateau_and_stop_regressed() -> None:
    policy = RefereeConfig(
        min_turns=4,
        min_tool_calls=2,
        stall_window=3,
        max_consecutive_regressions=2,
        gate1_only=True,
    )
    factory = make_two_gate_referee_factory(policy, llm_client=None)

    # Gate 1 pass (below min_turns)
    res_pass = factory()(_turn_input(turn=2, tool_calls=5, turns_without_edit=5))
    assert res_pass.stop is False
    assert res_pass.action == "continue"
    assert res_pass.gate == "gate1_pass"

    # Gate 1 stop_plateau (turns_without_edit >= stall_window)
    res_plateau = factory()(_turn_input(turn=6, tool_calls=5, turns_without_edit=3))
    assert res_plateau.stop is True
    assert res_plateau.action == "stop_plateau"
    assert res_plateau.gate == "gate1_stop"
    assert res_plateau.confidence == 100

    # Gate 1 stop_regressed (2 consecutive worse bench readings for MINIMIZE)
    reg_steps = (
        _step(0, "llm.turn", "", exit_code=None),
        _step(1, "bench", '{"current_metric": 1.0, "baseline_metric": 1.0}'),
        _step(2, "llm.turn", "", exit_code=None),
        _step(3, "bench", '{"current_metric": 1.2, "baseline_metric": 1.0}'),
        _step(4, "llm.turn", "", exit_code=None),
        _step(5, "bench", '{"current_metric": 1.4, "baseline_metric": 1.0}'),
    )
    res_reg = factory()(_turn_input(turn=5, tool_calls=5, steps=reg_steps, turns_without_edit=0))
    assert res_reg.stop is True
    assert res_reg.action == "stop_regressed"
    assert res_reg.gate == "gate1_stop"


def test_adapter_gate2_chat_client_stop_low_confidence_and_error_failsafe() -> None:
    policy = RefereeConfig(
        min_turns=4,
        min_tool_calls=2,
        stall_window=2,
        confidence_threshold=80,
        gate1_only=False,
    )
    stop_client = _FakeChatClient(
        [json.dumps({"action": "stop_plateau", "confidence": 85, "reason": "spinning"})]
    )
    res_stop = make_two_gate_referee_factory(policy, llm_client=stop_client)()(
        _turn_input(turn=6, tool_calls=4, turns_without_edit=3)
    )
    assert res_stop.stop is True
    assert res_stop.action == "stop_plateau"
    assert res_stop.gate == "gate2_stop"
    assert res_stop.confidence == 85
    assert stop_client.calls == 1

    low_conf_client = _FakeChatClient(
        [json.dumps({"action": "stop_plateau", "confidence": 79, "reason": "uncertain"})]
    )
    res_low = make_two_gate_referee_factory(policy, llm_client=low_conf_client)()(
        _turn_input(turn=6, tool_calls=4, turns_without_edit=3)
    )
    assert res_low.stop is False
    assert res_low.action == "continue"
    assert res_low.gate == "gate2_continue"
    assert res_low.confidence == 79

    err_client = _FakeChatClient([RuntimeError("upstream 502")])
    res_err = make_two_gate_referee_factory(policy, llm_client=err_client)()(
        _turn_input(turn=6, tool_calls=4, turns_without_edit=3)
    )
    assert res_err.stop is False
    assert res_err.action == "continue"
    assert res_err.gate == "gate2_fallback"
    assert res_err.confidence == 0


def test_adapter_failsafe_on_unexpected_internal_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(_turn_input: TurnRefereeInput) -> Any:
        raise RuntimeError("unexpected snapshot crash")

    monkeypatch.setattr("swarmlab.harness.referee_adapter.snapshot_from_turn_input", _boom)
    hook = make_two_gate_referee_factory(RefereeConfig(gate1_only=True))()
    res = hook(_turn_input())
    assert res.stop is False
    assert res.action == "continue"
    assert res.gate == "adapter_error"
    assert res.confidence == 0
    assert "RuntimeError" in res.reason


def test_adapter_direction_and_multi_problem_directions() -> None:
    # Two bench readings: 10.0 -> 12.0 -> 14.0.
    # For MINIMIZE: 2 consecutive regressions -> stop_regressed!
    # For MAXIMIZE: improving every turn -> gate1_pass (continue)!
    steps = (
        _step(0, "llm.turn", "", exit_code=None),
        _step(1, "bench", '{"current_metric": 10.0}'),
        _step(2, "llm.turn", "", exit_code=None),
        _step(3, "bench", '{"current_metric": 12.0}'),
        _step(4, "llm.turn", "", exit_code=None),
        _step(5, "bench", '{"current_metric": 14.0}'),
    )
    policy = RefereeConfig(
        min_turns=4,
        min_tool_calls=2,
        stall_window=10,
        max_consecutive_regressions=2,
        gate1_only=True,
    )
    factory = make_two_gate_referee_factory(
        policy,
        direction=MetricDirection.MINIMIZE,
        directions_by_problem={
            "prob-min": MetricDirection.MINIMIZE,
            "prob-max": MetricDirection.MAXIMIZE,
        },
    )

    min_res = factory()(
        _turn_input(
            problem_id="prob-min",
            turn=4,
            tool_calls=4,
            steps=steps,
            turns_without_edit=0,
            baseline_metric=10.0,
        )
    )
    max_res = factory()(
        _turn_input(
            problem_id="prob-max",
            turn=4,
            tool_calls=4,
            steps=steps,
            turns_without_edit=0,
            baseline_metric=10.0,
        )
    )
    assert min_res.stop is True and min_res.action == "stop_regressed"
    assert max_res.stop is False and max_res.gate == "gate1_pass"
    snap = snapshot_from_turn_input(_turn_input(turn=4, steps=steps, baseline_metric=10.0))
    assert len(snap.bench_samples) == 3


# ---------------------------------------------------------------------------
# 2. CLI parsing + config_from_args + end-to-end FleetRunner tests
# ---------------------------------------------------------------------------


def test_cli_referee_disabled_by_default_and_gate1_only_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    p_max = _write_problem(
        tmp_path, "p_max.json", problem_id="p-max", direction=MetricDirection.MAXIMIZE
    )

    # Disabled by default -> referee_hook_factory is None
    cfg_off = config_from_args(build_parser().parse_args(_base_cli_args(tmp_path, p_max)))
    assert cfg_off.referee_hook_factory is None

    # Enabled without --referee-model -> Gate 1 deterministic-only using problem direction
    cfg_g1 = config_from_args(
        build_parser().parse_args(
            [
                *_base_cli_args(tmp_path, p_max),
                "--referee-enabled",
                "--referee-min-turns",
                "4",
                "--referee-min-tool-calls",
                "2",
                "--referee-stall-window",
                "3",
            ]
        )
    )
    assert cfg_g1.referee_hook_factory is not None
    hook = cfg_g1.referee_hook_factory()
    # Decreasing metrics on a MAXIMIZE problem trigger stop_regressed on Gate 1.
    reg_steps = (
        _step(0, "llm.turn", "", exit_code=None),
        _step(1, "bench", '{"current_metric": 10.0}'),
        _step(2, "llm.turn", "", exit_code=None),
        _step(3, "bench", '{"current_metric": 8.0}'),
        _step(4, "llm.turn", "", exit_code=None),
        _step(5, "bench", '{"current_metric": 6.0}'),
        _step(6, "llm.turn", "", exit_code=None),
        _step(7, "bench", '{"current_metric": 4.0}'),
    )
    res = hook(
        _turn_input(
            problem_id="p-max",
            turn=5,
            tool_calls=5,
            steps=reg_steps,
            turns_without_edit=0,
            baseline_metric=10.0,
        )
    )
    assert res.stop is True
    assert res.action == "stop_regressed"
    assert res.gate == "gate1_stop"


def test_cli_referee_model_wires_base_url_and_api_key_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    monkeypatch.setenv("CUSTOM_REF_KEY", "ref-secret-token-12345")

    captured: dict[str, Any] = {}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            captured["run_id"] = self.headers.get("X-SwarmLab-Run-Id")
            raw = self.rfile.read(length)
            captured["path"] = self.path
            captured["auth"] = self.headers.get("Authorization")
            captured["body"] = json.loads(raw.decode("utf-8"))
            reply = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "stop_plateau",
                                    "confidence": 92,
                                    "reason": "stuck reading same file",
                                }
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65},
                "model": "openai:tier:referee",
            }
            payload = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        args = build_parser().parse_args(
            [
                *_base_cli_args(tmp_path),
                "--run-id",
                "trusted-test-run",
                "--scout-episodes",
                "1",
                "--llm-url",
                f"http://127.0.0.1:{port}/v1",
                "--api-key-env",
                "CUSTOM_REF_KEY",
                "--referee-enabled",
                "--referee-model",
                "openai:tier:referee",
                "--free-model",
                "openai:tier:referee",
                "--referee-base-url",
                f"http://127.0.0.1:{port}/v1",
                "--referee-api-key-env",
                "CUSTOM_REF_KEY",
                "--referee-min-turns",
                "4",
                "--referee-min-tool-calls",
                "2",
                "--referee-stall-window",
                "2",
                "--referee-confidence-threshold",
                "85",
            ]
        )
        cfg = config_from_args(args)
        assert cfg.referee_hook_factory is not None
        res = cfg.referee_hook_factory()(_turn_input(turn=6, tool_calls=4, turns_without_edit=3))
        assert res.stop is True
        assert res.action == "stop_plateau"
        assert res.gate == "gate2_stop"
        assert res.confidence == 92
        assert captured["path"] == "/v1/chat/completions"
        assert captured["auth"] == "Bearer ref-secret-token-12345"
        assert captured.pop("run_id") == cfg.run_id == "trusted-test-run"
        assert cfg.scout_episodes == 1
        assert captured["body"]["model"] == "openai:tier:referee"
        cfg.llm_factory(0).complete([{"role": "user", "content": "test"}])
        assert captured["run_id"] == cfg.run_id
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.parametrize(
    ("extra_args", "match"),
    [
        (["--referee-model", "m:free"], "--referee-model requires --referee-enabled"),
        (["--referee-base-url", "http://127.0.0.1:9999"], "--referee-base-url requires"),
        (["--referee-api-key-env", "FOO"], "--referee-api-key-env requires"),
        (
            ["--referee-enabled", "--referee-base-url", "http://127.0.0.1:9999"],
            "--referee-base-url requires --referee-model",
        ),
        (
            ["--referee-enabled", "--referee-api-key-env", "FOO"],
            "--referee-api-key-env requires --referee-model",
        ),
        (["--referee-enabled", "--referee-model", "   "], "must not be empty"),
        (
            ["--referee-enabled", "--referee-model", "paid-referee"],
            "no verified --price ceiling for paid referee model",
        ),
        (["--referee-min-turns", "0"], "min_turns"),
        (["--referee-min-tool-calls", "0"], "min_tool_calls"),
        (["--referee-stall-window", "1"], "stall_window"),
        (["--referee-confidence-threshold", "-1"], "confidence_threshold"),
        (["--referee-confidence-threshold", "101"], "confidence_threshold"),
    ],
)
def test_cli_referee_flag_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    match: str,
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    with pytest.raises(ValueError, match=match):
        config_from_args(build_parser().parse_args([*_base_cli_args(tmp_path), *extra_args]))


def test_fleet_runner_e2e_stops_spinning_episode_and_records_dvr_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "app.py").write_text("VALUE = 10\n", encoding="utf-8")
    (repo / "verify.py").write_text(
        "import json, app; print(json.dumps({'score': float(app.VALUE)}))\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    sha = _git(repo, "rev-parse", "HEAD").strip()

    problem_file = _write_problem(
        tmp_path,
        "spin.json",
        problem_id="fleet-referee-spin",
        direction=MetricDirection.MINIMIZE,
        repo_dir=repo,
        base_sha=sha,
    )

    w1_dir = tmp_path / "w1"
    w2_dir = tmp_path / "w2"
    w1_dir.mkdir()
    w2_dir.mkdir()
    w1 = FakeWorker("node-1", w1_dir, token=WORKER_TOKEN).start()
    w2 = FakeWorker("node-2", w2_dir, token=WORKER_TOKEN).start()
    telemetry_db = tmp_path / "telemetry.sqlite3"
    llm_calls = 0

    class _SpinningLLM:
        model_info = ModelInfo(family="test", model_name="spinner:free")

        def complete(
            self,
            messages: Sequence[Mapping[str, object]],
            *,
            tools: Sequence[Mapping[str, object]] | None = None,
            budget: BudgetMeter | None = None,
        ) -> ChatCompletion:
            nonlocal llm_calls
            del messages, tools, budget
            llm_calls += 1
            return ChatCompletion(
                content=None,
                tool_calls=(
                    ChatToolCall(
                        call_id=f"c{llm_calls}",
                        name="read_file",
                        arguments={"path": "app.py"},
                        raw_arguments=json.dumps({"path": "app.py"}),
                    ),
                ),
                usage=LLMUsage(
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                    cost_usd=0.0,
                    cost_source="free",
                ),
                model="spinner:free",
                finish_reason="tool_calls",
                latency_ms=2,
            )

    try:
        args = build_parser().parse_args(
            [
                "--worker",
                w1.url,
                "--worker",
                w2.url,
                "--problem",
                str(problem_file),
                "--ledger",
                str(tmp_path / "ledger"),
                "--model",
                "spinner:free",
                "--episodes",
                "1",
                "--concurrency",
                "1",
                "--max-turns",
                "12",
                "--max-budget-usd",
                "1.0",
                "--telemetry-db",
                str(telemetry_db),
                "--run-id",
                "run-1",
                "--referee-enabled",
                "--referee-min-turns",
                "3",
                "--referee-min-tool-calls",
                "3",
                "--referee-stall-window",
                "3",
            ]
        )
        base_cfg = config_from_args(args)
        assert base_cfg.referee_hook_factory is not None

        # Swap only llm_factory to the local deterministic spinning client.
        def _spinning_factory(_i: int) -> _SpinningLLM:
            return _SpinningLLM()

        cfg = replace(base_cfg, llm_factory=_spinning_factory)
        summary = FleetRunner(cfg).run()

        assert summary.episodes_finished == 1
        assert summary.errors == 0
        # Stopped at turn 3 instead of burning all 12 turns!
        assert llm_calls == 3

        # Inspect telemetry DB and verify full + summary DVR bundle flush.
        store = TelemetryStore(telemetry_db)
        try:
            events = list(store.iter_events("run-1"))
        finally:
            store.close()
        referee_events = [e for e in events if e.payload.get("event") == "referee.verdict"]
        assert len(referee_events) == 1
        assert referee_events[0].kind is EventKind.METRIC_SAMPLE
        assert referee_events[0].payload["stop"] is True
        assert referee_events[0].payload["action"] == "stop_plateau"
        assert referee_events[0].payload["name"] == "referee_verdict:stop_plateau"
        assert referee_events[0].payload["step"] == 3

        for level in (DetailLevel.FULL, DetailLevel.SUMMARY_ONLY):
            out = tmp_path / f"bundle-{level.value}"
            flush_bundle(
                events,
                out,
                "run-1",
                detail_level=level,
                source_runtime=SourceRuntime.SWARMLAB_FIRECRACKER,
            )
            verified = load_and_verify_bundle(out, "run-1")
            assert len(verified.events) == len(events)
            # In SUMMARY_ONLY, the referee metric event must retain non-empty typed fields.
            if level is DetailLevel.SUMMARY_ONLY:
                ref_exported = [
                    e
                    for e in verified.events
                    if e.kind is EventKind.METRIC_SAMPLE and e.payload.get("step") == 3
                ]
                assert len(ref_exported) == 1
                assert "name" in ref_exported[0].payload
                assert ref_exported[0].payload["value"] == 100.0
    finally:
        w1.stop()
        w2.stop()


# ---------------------------------------------------------------------------
# 3. DVR projection + scrubber tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fleet_kind", "raw_payload", "expected_name", "expected_value", "expected_step"),
    [
        (
            "witness.screen",
            {
                "attempt_id": "a" * 24,
                "passed": True,
                "metric": 0.875,
                "reference": 1.0,
                "escalated": True,
                "reason": "metric improved",
                "vm_wall_ms": 420.0,
                "node": "witness-1",
            },
            "witness_screen_escalated",
            0.875,
            None,
        ),
        (
            "witness.screen",
            {
                "attempt_id": "b" * 24,
                "passed": False,
                "metric": None,
                "reference": 1.0,
                "escalated": False,
                "reason": "nonzero exit code",
                "vm_wall_ms": 110.0,
                "node": "witness-1",
            },
            "witness_screen_rejected",
            0.0,
            None,
        ),
        (
            "referee.verdict",
            {
                "turn": 11,
                "max_turns": 24,
                "tool_calls": 9,
                "turns_without_edit": 6,
                "stop": True,
                "action": "stop_plateau",
                "gate": "gate2_stop",
                "confidence": 90,
                "reason": "no improvement for 6 turns",
            },
            "referee_verdict:stop_plateau",
            90.0,
            11,
        ),
        (
            "referee.error",
            {
                "turn": 7,
                "error": "RuntimeError",
                "detail": "transient error",
            },
            "referee_error",
            1.0,
            7,
        ),
    ],
)
def test_dvr_projection_and_scrubber_preserve_screen_and_referee_events(
    fleet_kind: str,
    raw_payload: dict[str, object],
    expected_name: str,
    expected_value: float,
    expected_step: int | None,
) -> None:
    assert fleet_kind in FLEET_EVENT_KINDS
    event_kind = FLEET_EVENT_KINDS[fleet_kind]
    assert event_kind is EventKind.METRIC_SAMPLE

    projected_payload = {"event": fleet_kind, **project_fleet_payload(fleet_kind, raw_payload)}
    assert projected_payload["name"] == expected_name
    projected_val = projected_payload["value"]
    assert isinstance(projected_val, float) and math.isclose(
        projected_val, expected_value, rel_tol=1e-9
    )
    if expected_step is not None:
        assert projected_payload["step"] == expected_step

    ev = build_event(
        run_id="run-1",
        seq=1,
        tick=1,
        ts_ms=1_700_000_000_000,
        kind=event_kind,
        payload=projected_payload,
        node_id="node-1",
        vm_id="ep-1-vm",
        agent_id="agent-1",
        model_id="test-model",
    )

    full = project_event_for_export(ev, DetailLevel.FULL)
    assert event_leak_count(full) == 0
    assert full.payload["event"] == fleet_kind
    assert full.payload["name"] == expected_name

    summary = project_event_for_export(ev, DetailLevel.SUMMARY_ONLY)
    assert event_leak_count(summary) == 0
    assert summary.payload, f"{fleet_kind} was silently dropped to empty payload"
    assert isinstance(summary.payload["name"], str)
    summary_val = summary.payload["value"]
    assert isinstance(summary_val, float) and math.isclose(
        summary_val, expected_value, rel_tol=1e-9
    )
    if expected_step is not None:
        assert summary.payload["step"] == expected_step

    # Round-trip summary verification must also succeed cleanly.
    verified_summary = project_event_for_export(summary, DetailLevel.SUMMARY_ONLY, verify=True)
    assert verified_summary.payload == summary.payload


def test_dvr_projection_tool_exec_bench_category() -> None:
    projected = project_fleet_payload("tool.exec", {"tool": "bench", "exit_code": 0})
    assert projected["category"] == "shell"


def test_cli_multi_task_directions_and_default_url_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    p_min = _write_problem(
        tmp_path, "p_min.json", problem_id="multi-min", direction=MetricDirection.MINIMIZE
    )
    p_max = _write_problem(
        tmp_path, "p_max.json", problem_id="multi-max", direction=MetricDirection.MAXIMIZE
    )

    cfg = config_from_args(
        build_parser().parse_args(
            [
                *_base_cli_args(tmp_path, p_min, p_max),
                "--referee-enabled",
                "--referee-min-turns",
                "4",
                "--referee-min-tool-calls",
                "2",
                "--referee-stall-window",
                "10",
            ]
        )
    )
    assert cfg.referee_hook_factory is not None
    # Increasing metrics: regression for MINIMIZE, improvement for MAXIMIZE.
    inc_steps = (
        _step(0, "llm.turn", "", exit_code=None),
        _step(1, "bench", '{"current_metric": 10.0}'),
        _step(2, "llm.turn", "", exit_code=None),
        _step(3, "bench", '{"current_metric": 12.0}'),
        _step(4, "llm.turn", "", exit_code=None),
        _step(5, "bench", '{"current_metric": 14.0}'),
        _step(6, "llm.turn", "", exit_code=None),
        _step(7, "bench", '{"current_metric": 16.0}'),
    )
    r_min = cfg.referee_hook_factory()(
        _turn_input(
            problem_id="multi-min",
            turn=5,
            tool_calls=5,
            steps=inc_steps,
            turns_without_edit=0,
            baseline_metric=10.0,
        )
    )
    r_max = cfg.referee_hook_factory()(
        _turn_input(
            problem_id="multi-max",
            turn=5,
            tool_calls=5,
            steps=inc_steps,
            turns_without_edit=0,
            baseline_metric=10.0,
        )
    )
    assert r_min.stop is True and r_min.action == "stop_regressed"
    assert r_max.stop is False and r_max.gate == "gate1_pass"

    # Also verify --referee-model with --price and omitted --referee-base-url / --referee-api-key-env
    # falls back to --llm-url and --api-key-env without raising.
    cfg_priced = config_from_args(
        build_parser().parse_args(
            [
                *_base_cli_args(tmp_path, p_min),
                "--referee-enabled",
                "--referee-model",
                "openai:tier:referee",
                "--price",
                "openai:tier:referee=0.1,0.4",
            ]
        )
    )
    assert cfg_priced.referee_hook_factory is not None


def test_paid_gate2_referee_enforces_budget_accounting_exhaustion_and_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra + Opus R1 B1: paid Gate 2 judge calls reserve/settle against episode & fleet meters."""
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    monkeypatch.setenv("TEST_REFEREE_KEY", "sk-test-referee")

    call_count = 0
    call_lock = threading.Lock()

    class _PaidJudgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            nonlocal call_count
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with call_lock:
                call_count += 1
            body = json.dumps(
                {
                    "id": "chatcmpl-ref",
                    "object": "chat.completion",
                    "model": "openai:tier:referee",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "action": "stop_plateau",
                                        "confidence": 92,
                                        "reason": "no edits across stall window",
                                    }
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 500,
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _PaidJudgeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        prob = _write_problem(
            tmp_path,
            "paid_ref.json",
            problem_id="paid-ref-budget",
            direction=MetricDirection.MINIMIZE,
        )
        cfg = config_from_args(
            build_parser().parse_args(
                [
                    *_base_cli_args(tmp_path, prob),
                    "--llm-url",
                    base_url,
                    "--api-key-env",
                    "TEST_REFEREE_KEY",
                    "--referee-enabled",
                    "--referee-model",
                    "openai:tier:referee",
                    "--price",
                    "openai:tier:referee=10.0,20.0",
                    "--referee-min-turns",
                    "2",
                    "--referee-min-tool-calls",
                    "2",
                    "--referee-stall-window",
                    "2",
                ]
            )
        )
        assert cfg.referee_hook_factory is not None

        # Price: 1000 prompt @ $10/M ($0.01) + 500 completion @ $20/M ($0.01) = $0.02 per call.
        fleet_meter = BudgetMeter(1.0)
        ep_meter_1 = BudgetMeter(0.5, parent=fleet_meter)
        ep_meter_2 = BudgetMeter(0.5, parent=fleet_meter)

        hook1 = cfg.referee_hook_factory()
        hook2 = cfg.referee_hook_factory()

        results: list[TurnRefereeResult] = []
        res_lock = threading.Lock()

        def _invoke(hook: Any, meter: BudgetMeter) -> None:
            res = hook(
                _turn_input(
                    problem_id="paid-ref-budget",
                    turn=4,
                    tool_calls=4,
                    turns_without_edit=4,
                    budget=meter,
                )
            )
            with res_lock:
                results.append(res)

        t1 = threading.Thread(target=_invoke, args=(hook1, ep_meter_1))
        t2 = threading.Thread(target=_invoke, args=(hook2, ep_meter_2))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

        assert len(results) == 2
        assert all(r.stop is True and r.action == "stop_plateau" for r in results)
        assert call_count == 2
        assert math.isclose(ep_meter_1.spent_usd, 0.02, rel_tol=1e-6)
        assert math.isclose(ep_meter_2.spent_usd, 0.02, rel_tol=1e-6)
        assert math.isclose(fleet_meter.spent_usd, 0.04, rel_tol=1e-6)

        # Exhausted meter must fail safe to CONTINUE without making an upstream LLM call.
        empty_meter = BudgetMeter(0.0, parent=fleet_meter)
        hook3 = cfg.referee_hook_factory()
        exhausted_res = hook3(
            _turn_input(
                problem_id="paid-ref-budget",
                turn=4,
                tool_calls=4,
                turns_without_edit=4,
                budget=empty_meter,
            )
        )
        assert exhausted_res.stop is False
        assert exhausted_res.action == "continue"
        assert call_count == 2
        assert empty_meter.spent_usd == 0.0
    finally:
        server.shutdown()
        server.server_close()


def test_referee_cross_origin_requires_explicit_api_key_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", WORKER_TOKEN)
    prob = _write_problem(
        tmp_path, "cross_origin.json", problem_id="cross-origin", direction=MetricDirection.MINIMIZE
    )
    with pytest.raises(ValueError, match="--referee-api-key-env is required"):
        config_from_args(
            build_parser().parse_args(
                [
                    *_base_cli_args(tmp_path, prob),
                    "--llm-url",
                    "http://127.0.0.1:18830",
                    "--api-key-env",
                    "MAIN_SECRET_KEY",
                    "--referee-enabled",
                    "--referee-model",
                    "openai:tier:referee",
                    "--free-model",
                    "openai:tier:referee",
                    "--referee-base-url",
                    "https://other-host.example.com",
                ]
            )
        )


def test_paired_reference_bench_scale_not_overridden_by_mismatched_prompt_baseline() -> None:
    """Opus N2: paired reference_bench median_s must not be compared against 16-run verify_j1_wall_s."""
    bench_out = (
        "exit_code=0\n[stdout]\n"
        "baseline core 0 n 5 median_s 0.0580 spread_s 0.0005\n"
        "current  core 0 n 5 median_s 0.0640 spread_s 0.0005\n"
    )
    steps = (
        _step(0, "llm.turn", "", exit_code=None),
        _step(1, "bench", bench_out),
    )
    snap = snapshot_from_turn_input(
        _turn_input(
            problem_id="fp2-proved-fast-cpu",
            turn=1,
            tool_calls=1,
            steps=steps,
            turns_without_edit=0,
            baseline_metric=0.935,  # 16-run prompt baseline on different unit scale
        )
    )
    assert len(snap.bench_samples) == 1
    assert snap.bench_samples[0].baseline_metric is not None
    assert math.isclose(snap.bench_samples[0].baseline_metric, 0.0580, rel_tol=1e-9)
    assert snap.baseline_metric is None


# Captured from real indexer benches: attempt 0239334c0a (the seed), then its child
# fc9749631d, which the Witness scored about 9% faster at opt-level=3.
_INDEX_SEED_BENCH = """exit_code=0
[stdout]
baseline core 0 n 2 median_s 10.59871256351471 spread_s 2.466794103384018
current core 0 n 2 median_s 2.6775504741817713 spread_s 0.310605201870203
summary delta_pct -74.73702151901881 baseline_cached 1 fixture_cached 1
Advisory single-core opt-level=1 only. Compare paired deltas, not Witness seconds or scores.
"""
_INDEX_WIN_BENCH = """exit_code=0
[stdout]
baseline core 0 n 2 median_s 10.202840665355325 spread_s 1.2063080109655857
current core 0 n 2 median_s 2.5578712578862906 spread_s 0.08512810990214348
summary delta_pct -74.92981276702893 baseline_cached 1 fixture_cached 1
Advisory single-core opt-level=1 only. Compare paired deltas, not Witness seconds or scores.
"""


def _index_input(benches: Mapping[int, str], *, turn: int, idle: int) -> TurnRefereeInput:
    steps: list[ToolStep] = []
    for n in range(1, turn + 1):
        steps.append(_step(len(steps), "llm.turn", "", exit_code=None))
        if n in benches:
            steps.append(_step(len(steps), "bench", benches[n]))
    return _turn_input(
        problem_id="fp2-verifier-indexer-cpu",
        turn=turn,
        tool_calls=turn,
        steps=tuple(steps),
        turns_without_edit=idle,
        baseline_metric=5.0,
        incumbent_metric=1.4930448519997412,
    )


def test_indexer_never_forwards_witness_scale_incumbent() -> None:
    for benches in ({}, {2: _INDEX_SEED_BENCH}, {2: _INDEX_SEED_BENCH, 9: _INDEX_WIN_BENCH}):
        snap = snapshot_from_turn_input(_index_input(benches, turn=12, idle=0))
        assert snap.incumbent_metric is None and len(snap.bench_samples) == len(benches)
    client = _FakeChatClient(['{"action": "continue", "confidence": 50, "reason": "ok"}'])
    hook = make_two_gate_referee_factory(RefereeConfig(), llm_client=client)()
    hook(_index_input({2: _INDEX_SEED_BENCH, 3: _INDEX_WIN_BENCH}, turn=12, idle=0))
    assert client.calls == 1 and "1.4930448519997412" not in str(client.messages_seen)
    other = _turn_input(problem_id="fp2-proved-fast-cpu")
    assert snapshot_from_turn_input(other).incumbent_metric == 0.95


def test_one_indexer_sample_does_not_start_stall_clock_while_editing() -> None:
    hook = make_two_gate_referee_factory(RefereeConfig(gate1_only=True))()
    for benches in ({2: _INDEX_SEED_BENCH}, {2: _INDEX_WIN_BENCH}):
        assert not hook(_index_input(benches, turn=14, idle=1)).stop
        # No edits for a whole stall window is still a stall.
        assert hook(_index_input(benches, turn=14, idle=6)).action == "stop_plateau"
    # Even two samples cannot stop an episode that is still editing. They can only
    # ask a Gate 2 judge, from the later sample onwards.
    both = {2: _INDEX_SEED_BENCH, 10: _INDEX_WIN_BENCH}
    snap = snapshot_from_turn_input(_index_input(both, turn=14, idle=0))
    assert [s.turn for s in snap.bench_samples] == [2, 10]
    assert not hook(_index_input(both, turn=30, idle=0)).stop
    client = _FakeChatClient(['{"action": "continue", "confidence": 50, "reason": "ok"}'])
    judged = make_two_gate_referee_factory(RefereeConfig(), llm_client=client)()
    judged(_index_input(both, turn=15, idle=0))
    assert client.calls == 0
    judged(_index_input(both, turn=16, idle=0))
    assert client.calls == 1 and "best_relative" in str(client.messages_seen)


def _paired(current: float, baseline: float) -> str:
    return (
        f"baseline core 0 n 2 median_s {baseline} spread_s 0.1\n"
        f"current core 0 n 2 median_s {current} spread_s 0.1\n"
    )


def test_indexer_improving_against_paired_baselines_is_not_a_regression() -> None:
    # 10% to 37.5% faster than its own baseline while the host slows down.
    benches = {2: _paired(9, 10), 5: _paired(9.6, 12), 8: _paired(9.8, 14), 10: _paired(10, 16)}
    turn_input = _index_input(benches, turn=10, idle=1)
    result = make_two_gate_referee_factory(RefereeConfig(gate1_only=True))()(turn_input)
    assert not result.stop and result.gate == "gate1_pass"
    signal = TwoGateReferee(RefereeConfig(gate1_only=True)).gate1(
        snapshot_from_turn_input(turn_input)
    )
    assert not signal.should_escalate and signal.consecutive_regressions == 0
    assert signal.turns_since_improvement == 0
    assert signal.best_metric == 10.0 and signal.best_relative == 0.625


@pytest.mark.parametrize(
    "currents",
    [(10.0, 10.8, 9.3, 10.6, 10.9, 9.9), (9.0, 10.8, 11.0, 11.2, 11.4, 11.6)],
    ids=["noisy-flat", "steady-regression"],
)
def test_indexer_bench_noise_or_regressions_never_stop_an_editing_agent(
    currents: tuple[float, ...],
) -> None:
    benches = {2 * n: _paired(value, 10.0) for n, value in enumerate(currents, start=1)}
    hook = make_two_gate_referee_factory(RefereeConfig(gate1_only=True))()
    for turn in range(10, 31):
        assert not hook(_index_input(benches, turn=turn, idle=1)).stop
    # Still a stall, and labelled as one, once the agent stops editing.
    stalled = hook(_index_input(benches, turn=30, idle=6))
    assert stalled.action == "stop_plateau" and stalled.reason == "6 turns without edit"


def test_indexer_no_edit_stall_still_stops() -> None:
    hook = make_two_gate_referee_factory(RefereeConfig(gate1_only=True))()
    flat = {n: _paired(10, 10) for n in (2, 5, 8, 11)}
    for benches in ({}, flat):
        assert not hook(_index_input(benches, turn=12, idle=5)).stop
        stalled = hook(_index_input(benches, turn=12, idle=6))
        assert stalled.stop and stalled.action == "stop_plateau"
    # A fresh improvement delays the stall by one window, not forever.
    late_win = {2: _paired(10, 10), 11: _paired(8, 10)}
    assert not hook(_index_input(late_win, turn=12, idle=6)).stop
    assert hook(_index_input(late_win, turn=17, idle=11)).stop


def test_huge_int_metric_does_not_raise_overflow_in_adapter_or_dvr() -> None:
    huge = 10**400
    steps = (
        _step(0, "llm.turn", "", exit_code=None),
        _step(1, "bench", json.dumps({"current_metric": huge})),
    )
    assert extract_bench_samples(steps, current_turn=1) == ()
    projected = project_fleet_payload(
        "witness.screen",
        {"metric": huge, "passed": True, "escalated": False, "turn": 3},
    )
    assert projected["name"] == "witness_screen_rejected"
    assert projected["value"] == 0.0


@pytest.mark.parametrize("output", ['{"delta_pct":-20}', "summary delta_pct -20"])
def test_indexer_delta_pct_only_never_fabricates_improvement_or_masks_stall(output: str) -> None:
    turn_input = _index_input({10: output}, turn=10, idle=6)
    snap = snapshot_from_turn_input(turn_input)
    assert snap.baseline_metric is None
    assert snap.bench_samples == ()

    gate1_res = make_two_gate_referee_factory(RefereeConfig(gate1_only=True))()(turn_input)
    assert gate1_res.stop is True and gate1_res.action == "stop_plateau"
    assert gate1_res.reason == "6 turns without edit"

    client = _FakeChatClient(['{"action": "continue", "confidence": 50, "reason": "ok"}'])
    make_two_gate_referee_factory(RefereeConfig(), llm_client=client)()(turn_input)
    assert client.calls == 1
    summary = json.loads(str(client.messages_seen[0][1]["content"]).splitlines()[1])
    assert summary["baseline_metric"] is None
    assert summary["bench_samples"] == []
    assert summary["best_metric"] is None
    assert summary["best_relative"] is None


@pytest.mark.parametrize(
    "output",
    ['{"current_metric": 4.0}', '{"current_metric": 4.0, "baseline": 0.0}'],
)
def test_indexer_current_only_sample_is_unusable_everywhere_including_judge(output: str) -> None:
    turn_input = _index_input({10: output}, turn=10, idle=6)
    snap = snapshot_from_turn_input(turn_input)
    assert snap.baseline_metric is None
    assert len(snap.bench_samples) == 1
    assert snap.bench_samples[0].valid is False
    assert snap.bench_samples[0].usable is False
    assert snap.bench_samples[0].relative_metric is None

    gate1_res = make_two_gate_referee_factory(RefereeConfig(gate1_only=True))()(turn_input)
    assert gate1_res.stop is True and gate1_res.action == "stop_plateau"
    assert gate1_res.reason == "6 turns without edit"

    client = _FakeChatClient(['{"action": "continue", "confidence": 50, "reason": "ok"}'])
    make_two_gate_referee_factory(RefereeConfig(), llm_client=client)()(turn_input)
    assert client.calls == 1
    summary = json.loads(str(client.messages_seen[0][1]["content"]).splitlines()[1])
    assert summary["baseline_metric"] is None
    assert summary["best_metric"] is None
    assert summary["best_relative"] is None
    assert summary["bench_samples"] == [
        {"turn": 10, "current": None, "baseline": None, "valid": False, "relative": None}
    ]
