"""Adapter wiring ``TwoGateReferee`` into ``LiveMicroVMAgent``'s ``TurnRefereeHook``.

Each call to :func:`make_two_gate_referee_factory` returns a factory whose calls
construct an isolated per-episode :class:`~swarmlab.harness.referee.TwoGateReferee`
so concurrent episodes and threads never share Gate 2 throttling state. Any
unexpected error inside the adapter fails safe to ``CONTINUE`` with
``gate="adapter_error"``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from math import isfinite
from typing import TypeGuard, cast

from swarmlab.contracts import MetricDirection, ToolStep
from swarmlab.contracts.fp2 import FP2_INDEX
from swarmlab.core.referee import BenchSample, RefereeConfig, RefereeDecision
from swarmlab.harness._bounded import loads
from swarmlab.harness.live_agent import (
    BudgetMeter,
    ChatClient,
    ChatCompletion,
    TurnRefereeHook,
    TurnRefereeInput,
    TurnRefereeResult,
    note_referee_adapter,
    observe_judge_call,
)
from swarmlab.harness.referee import (
    MAX_RECENT_STEPS,
    EpisodeSnapshot,
    Judge,
    Message,
    TwoGateReferee,
    parse_reference_bench_output,
)

__all__ = [
    "RefereeLLMClient",
    "RefereePolicy",
    "decision_to_turn_result",
    "extract_bench_samples",
    "make_two_gate_referee_factory",
    "snapshot_from_turn_input",
    "steps_to_recent_dicts",
]

RefereePolicy = RefereeConfig
type RefereeLLMClient = ChatClient | Judge

_MAX_STEP_FIELD_CHARS = 400
_BENCH_LINE_HINT = re.compile(r"^(?:baseline|current)[ \t]+core[ \t]+", re.MULTILINE)
_DELTA_PCT_RE = re.compile(r"\bdelta_pct[ \t]+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")
_JSON_CURRENT_KEYS: tuple[str, ...] = (
    "current_metric",
    "current",
    "current_median_s",
    "median_s",
    "metric",
    "score",
    "value",
)
_JSON_BASELINE_KEYS: tuple[str, ...] = (
    "baseline_metric",
    "baseline",
    "baseline_median_s",
)


def _finite_float(value: object) -> float | None:
    if type(value) is int:
        try:
            out = float(value)
        except OverflowError:
            return None
        return out if isfinite(out) else None
    if type(value) is float and isfinite(value):
        return value
    return None


def _truncate_field(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = " ... "
    if limit <= len(marker):
        return text[:limit]
    room = limit - len(marker)
    return text[: (room + 1) // 2] + marker + text[len(text) - room // 2 :]


def _parse_json_bench_object(
    obj: Mapping[object, object], *, fallback_baseline: float | None
) -> tuple[float, float | None] | None:
    current: float | None = None
    for key in _JSON_CURRENT_KEYS:
        if key in obj:
            current = _finite_float(obj[key])
            if current is not None:
                break
    baseline: float | None = None
    for key in _JSON_BASELINE_KEYS:
        if key in obj:
            baseline = _finite_float(obj[key])
            if baseline is not None:
                break
    if current is not None:
        return current, baseline
    if "delta_pct" in obj:
        delta_pct = _finite_float(obj["delta_pct"])
        ref_base = baseline if baseline is not None else _finite_float(fallback_baseline)
        if delta_pct is not None and ref_base is not None and ref_base > 0.0:
            derived = ref_base * (1.0 + delta_pct / 100.0)
            if isfinite(derived):
                return derived, ref_base
    return None


def _parse_json_bench_output(
    text: str, *, fallback_baseline: float | None
) -> tuple[float, float | None] | None:
    candidates: list[str] = []
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    for line in reversed(text.splitlines()):
        line_stripped = line.strip()
        if line_stripped.startswith("{") and line_stripped.endswith("}"):
            candidates.append(line_stripped)
    for candidate in candidates:
        try:
            parsed: object = loads(candidate)
        except (ValueError, RecursionError):
            continue
        if isinstance(parsed, dict):
            result = _parse_json_bench_object(
                cast(Mapping[object, object], parsed), fallback_baseline=fallback_baseline
            )
            if result is not None:
                return result
    return None


def _parse_bench_output(
    text: str, *, fallback_baseline: float | None
) -> tuple[float, float | None] | None:
    if type(text) is not str or len(text) > 1048576 or not text.strip():
        return None
    current, baseline = parse_reference_bench_output(text)
    if current is not None:
        return current, baseline
    # Do not fall back to looser formats if reference_bench lines were present
    # but malformed or conflicting.
    if _BENCH_LINE_HINT.search(text):
        return None
    json_parsed = _parse_json_bench_output(text, fallback_baseline=fallback_baseline)
    if json_parsed is not None or re.search(r'\{\s*"', text):
        return json_parsed
    match = _DELTA_PCT_RE.search(text)
    if match is not None:
        ref_base = _finite_float(fallback_baseline)
        if ref_base is not None and ref_base > 0.0:
            try:
                delta_pct = float(match.group(1))
            except ValueError:
                return None
            if isfinite(delta_pct):
                derived = ref_base * (1.0 + delta_pct / 100.0)
                if isfinite(derived):
                    return derived, ref_base
    return None


def extract_bench_samples(
    steps: Sequence[ToolStep],
    *,
    current_turn: int,
    baseline_metric: float | None = None,
    require_paired_baseline: bool = False,
) -> tuple[BenchSample, ...]:
    """Extract valid advisory :class:`BenchSample` records from episode ``ToolStep``s."""
    if type(current_turn) is not int or not 0 <= current_turn <= 1000000 or len(steps) > 100000:
        raise ValueError("invalid episode bounds")
    max_turn = max(0, current_turn) if type(current_turn) is int else 0
    fallback = None if require_paired_baseline else baseline_metric
    llm_turns_seen = 0
    samples: list[BenchSample] = []
    for step in steps:
        if step.tool_name == "llm.turn":
            llm_turns_seen += 1
            continue
        if step.tool_name != "bench":
            continue
        if step.exit_code is not None and step.exit_code != 0:
            continue
        parsed = _parse_bench_output(step.output_summary, fallback_baseline=fallback)
        if parsed is None:
            continue
        current_metric, sample_baseline = parsed
        if llm_turns_seen > 0:
            sample_turn = min(llm_turns_seen, max_turn) if max_turn > 0 else llm_turns_seen
        elif max_turn > 0:
            sample_turn = min(max(0, step.step_index + 1), max_turn)
        else:
            sample_turn = 0
        paired_ok = (
            sample_baseline is not None and isfinite(sample_baseline) and sample_baseline > 0.0
        )
        samples.append(
            BenchSample(
                turn=sample_turn,
                current_metric=current_metric,
                baseline_metric=sample_baseline,
                valid=paired_ok if require_paired_baseline else True,
            )
        )
    return tuple(samples)


def steps_to_recent_dicts(
    steps: Sequence[ToolStep],
    *,
    max_steps: int = MAX_RECENT_STEPS,
    max_field_chars: int = _MAX_STEP_FIELD_CHARS,
) -> tuple[dict[str, object], ...]:
    """Convert the most recent ``ToolStep`` entries to bounded JSON-safe dicts."""
    if (
        type(max_steps) is not int
        or not 0 <= max_steps <= 4096
        or type(max_field_chars) is not int
        or not 1 <= max_field_chars <= 1048576
    ):
        raise ValueError("invalid excerpt limits")
    if max_steps <= 0:
        return ()
    tail = steps[-max_steps:]
    return tuple(
        {
            "step_index": step.step_index,
            "tool_name": step.tool_name,
            "input_summary": _truncate_field(step.input_summary, max_field_chars),
            "output_summary": _truncate_field(step.output_summary, max_field_chars),
            "exit_code": step.exit_code,
            "duration_ms": step.duration_ms,
        }
        for step in tail
    )


def snapshot_from_turn_input(turn_input: TurnRefereeInput) -> EpisodeSnapshot:
    """Adapt a :class:`TurnRefereeInput` into an :class:`EpisodeSnapshot`.

    When bench samples already carry their own paired baselines (e.g. from
    ``reference_bench.py``), leave ``EpisodeSnapshot.baseline_metric`` unset so
    Gate 1 initializes from the paired sample scale rather than mixing a
    prompt-only verifier baseline with single-run bench timings.

    Indexer benches are opt-level=1 while the incumbent is a Witness opt-level=3
    metric, so the incumbent is never forwarded for that problem. One sample may
    only measure the seed, so it does not start the bench stall clock. The quick
    bench could not reliably show a known 9% win, so its samples are advisory:
    compared relative to their own paired baselines, never a stop by themselves.
    """
    indexer = turn_input.problem_id == FP2_INDEX
    samples = extract_bench_samples(
        turn_input.steps,
        current_turn=turn_input.turn,
        baseline_metric=None if indexer else turn_input.baseline_metric,
        require_paired_baseline=indexer,
    )
    has_paired_baseline = any(s.baseline_metric is not None for s in samples)
    return EpisodeSnapshot(
        turn=turn_input.turn,
        max_turns=turn_input.max_turns,
        tool_calls=turn_input.tool_calls,
        recent_steps=steps_to_recent_dicts(turn_input.steps),
        bench_samples=samples,
        turns_without_edit=turn_input.turns_without_edit,
        baseline_metric=None if (indexer or has_paired_baseline) else turn_input.baseline_metric,
        incumbent_metric=None if indexer else turn_input.incumbent_metric,
        problem_id=turn_input.problem_id,
        stall_min_samples=2 if indexer else 1,
        bench_advisory=indexer,
    )


def decision_to_turn_result(decision: RefereeDecision) -> TurnRefereeResult:
    """Convert a :class:`RefereeDecision` into a :class:`TurnRefereeResult`."""
    return TurnRefereeResult(
        stop=decision.should_stop,
        action=decision.action.value,
        gate=decision.gate,
        confidence=decision.confidence,
        reason=decision.reason,
    )


def _is_chat_client(obj: object) -> TypeGuard[ChatClient]:
    return callable(getattr(obj, "complete", None))


def _build_judge(
    llm_client: RefereeLLMClient | None,
    *,
    budget: BudgetMeter | None = None,
    budget_getter: Callable[[], BudgetMeter | None] | None = None,
) -> Judge | None:
    if llm_client is None:
        return None
    if _is_chat_client(llm_client):
        client = llm_client

        @observe_judge_call
        def complete(messages: list[Message], *, budget: BudgetMeter | None) -> ChatCompletion:
            # Preserve late binding for failover and instrumented clients.
            return client.complete(messages, tools=None, budget=budget)

        def _judge(messages: list[Message]) -> str:
            active_budget = budget_getter() if budget_getter is not None else budget
            completion = complete(messages, budget=active_budget)
            return completion.content or ""

        return _judge
    if callable(llm_client):
        # Opaque string judges need not make a client call. Observe any real
        # completions inside them, rather than counting the callback as one.
        return llm_client
    raise TypeError("llm_client must implement ChatClient.complete or be a callable judge")


def make_two_gate_referee_factory(
    policy: RefereePolicy,
    *,
    llm_client: RefereeLLMClient | None = None,
    direction: MetricDirection = MetricDirection.MINIMIZE,
    directions_by_problem: Mapping[str, MetricDirection] | None = None,
    budget: BudgetMeter | None = None,
    max_excerpt_chars: int = 4000,
) -> Callable[[], TurnRefereeHook]:
    """Return a factory producing an isolated per-episode ``TurnRefereeHook``.

    Each invocation of the returned factory constructs fresh :class:`TwoGateReferee`
    state so concurrent episodes never share Gate 2 throttling cursors. When a
    ``TurnRefereeInput`` supplies an episode :class:`BudgetMeter`, Gate 2 LLM
    calls reserve and settle against that episode's meter (and its fleet parent),
    falling back to *budget* when omitted. An injected *llm_client* may be shared
    across concurrent episodes and must therefore be thread-safe for concurrent
    ``complete()`` calls.
    """
    if not isinstance(policy, RefereeConfig):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError("policy must be a RefereeConfig")
    if not isinstance(direction, MetricDirection):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError("direction must be a MetricDirection")
    problem_directions: dict[str, MetricDirection] = {}
    if directions_by_problem is not None:
        for problem_id, prob_dir in directions_by_problem.items():
            if not isinstance(prob_dir, MetricDirection):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ValueError(f"direction for problem {problem_id!r} must be a MetricDirection")
            problem_directions[str(problem_id)] = prob_dir

    validation_judge = _build_judge(llm_client, budget=budget)
    default_config = replace(policy, minimize=(direction is MetricDirection.MINIMIZE))
    # Fail fast on setup if referee parameters are invalid.
    TwoGateReferee(default_config, judge=validation_judge, max_excerpt_chars=max_excerpt_chars)

    def _factory() -> TurnRefereeHook:
        active_budget: list[BudgetMeter | None] = [budget]
        episode_judge = _build_judge(
            llm_client,
            budget=budget,
            budget_getter=lambda: active_budget[0],
        )
        default_referee = TwoGateReferee(
            default_config, judge=episode_judge, max_excerpt_chars=max_excerpt_chars
        )
        per_problem: dict[str, TwoGateReferee] = {}

        # _build_judge passes opaque callables through by identity. Avoid a
        # second lookup of a potentially stateful complete descriptor.
        calls_observable = (
            episode_judge is None or policy.gate1_only or episode_judge is not llm_client
        )

        def _hook(turn_input: TurnRefereeInput) -> TurnRefereeResult:
            if calls_observable:
                note_referee_adapter(_hook)
            previous_budget = active_budget[0]
            if turn_input.budget is not None:
                active_budget[0] = turn_input.budget
            try:
                prob_dir = problem_directions.get(turn_input.problem_id)
                if prob_dir is None or prob_dir is direction:
                    referee = default_referee
                else:
                    referee = per_problem.get(turn_input.problem_id)
                    if referee is None:
                        referee = TwoGateReferee(
                            replace(policy, minimize=(prob_dir is MetricDirection.MINIMIZE)),
                            judge=episode_judge,
                            max_excerpt_chars=max_excerpt_chars,
                        )
                        per_problem[turn_input.problem_id] = referee
                snapshot = snapshot_from_turn_input(turn_input)
                decision = referee.decide(snapshot)
                return decision_to_turn_result(decision)
            except Exception as exc:
                return TurnRefereeResult(
                    stop=False,
                    action="continue",
                    gate="adapter_error",
                    confidence=0,
                    reason=f"adapter error: {type(exc).__name__}",
                )
            finally:
                active_budget[0] = previous_budget

        return _hook

    return _factory
