"""Pure two-gate plateau referee policy.

Gate 1 is a deterministic stall/regression detector over trajectory counters and
advisory bench samples. Gate 2 is an optional qualitative verdict supplied by the
caller. The invariant: in two-gate mode an episode stops early only when Gate 1
escalates AND a valid Gate 2 verdict asks to stop with confidence at or above the
threshold. Anything missing, invalid or uncertain resolves to CONTINUE.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Literal

Gate = Literal[
    "disabled",
    "gate1_pass",
    "gate1_stop",
    "gate2_stop",
    "gate2_continue",
    "gate2_fallback",
    "gate2_throttled",
]

_MAX_COUNT = 2**63 - 1


class RefereeAction(StrEnum):
    CONTINUE = "continue"
    STOP_PLATEAU = "stop_plateau"
    STOP_REGRESSED = "stop_regressed"


STOP_ACTIONS = frozenset({RefereeAction.STOP_PLATEAU, RefereeAction.STOP_REGRESSED})


def _count(name: str, value: object, low: int = 0, high: int = _MAX_COUNT) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}")
    return value


def _number(name: str, value: object) -> float:
    if type(value) is int or type(value) is float:
        return float(value)  # pyright: ignore[reportArgumentType]
    raise ValueError(f"{name} must be a number")


def _flag(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool")
    return value


@dataclass(frozen=True)
class RefereeConfig:
    enabled: bool = True
    min_tool_calls: int = 8
    min_turns: int = 10
    stall_window: int = 6
    max_consecutive_regressions: int = 3
    confidence_threshold: int = 80
    check_interval_turns: int = 2
    minimize: bool = True
    noise_floor_ratio: float = 0.01
    gate1_only: bool = False

    def __post_init__(self) -> None:
        _flag("enabled", self.enabled)
        _flag("minimize", self.minimize)
        _flag("gate1_only", self.gate1_only)
        _count("min_tool_calls", self.min_tool_calls, 1)
        _count("min_turns", self.min_turns, 1)
        _count("stall_window", self.stall_window, 2)
        _count("max_consecutive_regressions", self.max_consecutive_regressions, 1)
        _count("confidence_threshold", self.confidence_threshold, 0, 100)
        _count("check_interval_turns", self.check_interval_turns, 1)
        ratio = _number("noise_floor_ratio", self.noise_floor_ratio)
        if not isfinite(ratio) or ratio < 0.0:
            raise ValueError("noise_floor_ratio must be finite and nonnegative")


@dataclass(frozen=True)
class BenchSample:
    """One advisory bench reading. Non-finite or invalid samples are ignored."""

    turn: int
    current_metric: float
    baseline_metric: float | None = None
    valid: bool = True

    def __post_init__(self) -> None:
        _count("turn", self.turn)
        _number("current_metric", self.current_metric)
        if self.baseline_metric is not None:
            _number("baseline_metric", self.baseline_metric)
        _flag("valid", self.valid)

    @property
    def usable(self) -> bool:
        return self.valid and isfinite(self.current_metric)

    @property
    def relative_metric(self) -> float | None:
        """``current / baseline``, or None without a finite positive paired baseline."""
        paired = _finite(self.baseline_metric)
        if not self.usable or paired is None or paired <= 0.0:
            return None
        return _finite(self.current_metric / paired)


@dataclass(frozen=True)
class Gate1Signal:
    should_escalate: bool
    reason: str
    turns_since_improvement: int
    consecutive_regressions: int
    best_metric: float | None
    best_relative: float | None = None
    bench_advisory: bool = False


@dataclass(frozen=True)
class Gate2Verdict:
    action: RefereeAction
    confidence: int
    reason: str
    raw_valid: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.action, RefereeAction):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("action must be a RefereeAction")
        _count("confidence", self.confidence, 0, 100)
        if type(self.reason) is not str:
            raise ValueError("reason must be a string")
        _flag("raw_valid", self.raw_valid)


@dataclass(frozen=True)
class RefereeDecision:
    action: RefereeAction
    gate: Gate
    confidence: int
    reason: str
    gate1: Gate1Signal | None = None

    @property
    def should_stop(self) -> bool:
        return self.action in STOP_ACTIONS


def _finite(value: float | None) -> float | None:
    return value if value is not None and isfinite(value) else None


def _beats(candidate: float, reference: float, config: RefereeConfig) -> bool:
    """True when candidate is better than reference by more than the noise floor."""
    margin = abs(reference) * config.noise_floor_ratio
    if config.minimize:
        return candidate < reference - margin
    return candidate > reference + margin


def _worsens(candidate: float, reference: float, config: RefereeConfig) -> bool:
    """True when candidate is worse than reference by more than reference's noise floor."""
    margin = abs(reference) * config.noise_floor_ratio
    if config.minimize:
        return candidate > reference + margin
    return candidate < reference - margin


def evaluate_gate1(
    config: RefereeConfig,
    *,
    turn: int,
    tool_calls: int,
    bench_samples: Sequence[BenchSample],
    turns_without_edit: int,
    baseline_metric: float | None = None,
    stall_min_samples: int = 1,
    bench_advisory: bool = False,
) -> Gate1Signal:
    """Deterministic plateau/regression detector. Never stops anything by itself.

    Invalid or future-dated samples (``sample.turn > turn``) are ignored without
    resetting the consecutive-regression streak. The bench stall clock starts no
    earlier than usable sample number ``stall_min_samples``; until then only turns
    without an edit count.

    ``bench_advisory`` is for benches too noisy to stop an episode. Samples are
    compared as ``current / paired baseline``, starting from 1.0, so host drift
    between benches cancels out. A sample without a finite positive paired baseline
    is ignored like an invalid one, and ``baseline_metric`` is unused because it is
    not paired. ``best_metric`` stays the raw reading of the best relative sample.
    Under ``gate1_only`` only turns without an edit can then escalate, and a bench
    improvement can delay that. With a Gate 2 judge, bench signals may still ask it.
    """
    _flag("bench_advisory", bench_advisory)
    _count("stall_min_samples", stall_min_samples, 1)
    _count("turn", turn)
    _count("tool_calls", tool_calls)
    _count("turns_without_edit", turns_without_edit)
    if baseline_metric is not None:
        _number("baseline_metric", baseline_metric)
    for sample in bench_samples:
        if not isinstance(sample, BenchSample):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("bench_samples must contain BenchSample values")

    best = 1.0 if bench_advisory else _finite(baseline_metric)
    best_raw: float | None = None
    usable_turns: list[int] = []
    last_improvement: int | None = None
    regressions = 0
    for sample in sorted(bench_samples, key=lambda s: s.turn):
        if not sample.usable or sample.turn > turn:
            continue
        metric = sample.relative_metric if bench_advisory else sample.current_metric
        if metric is None:
            continue
        usable_turns.append(sample.turn)
        paired = _finite(sample.baseline_metric)
        if best is None:
            best = paired
        if best is None or _beats(metric, best, config):
            best = metric
            best_raw = sample.current_metric
            last_improvement = sample.turn
            regressions = 0
            continue
        regressions = regressions + 1 if _worsens(metric, best, config) else 0

    bench_can_stop = not (bench_advisory and config.gate1_only)
    if not bench_can_stop or len(usable_turns) < stall_min_samples:
        since = turns_without_edit
        if last_improvement is not None:
            since = min(since, turn - last_improvement)
        stall_source = "without edit"
    elif last_improvement is not None:
        since = turn - max(last_improvement, usable_turns[stall_min_samples - 1])
        stall_source = "since last bench improvement"
    else:
        bench_since = turn - usable_turns[stall_min_samples - 1]
        if bench_since >= turns_without_edit:
            since = bench_since
            stall_source = "without bench improvement"
        else:
            since = turns_without_edit
            stall_source = "without edit"

    def signal(escalate: bool, reason: str) -> Gate1Signal:
        if not bench_advisory:
            return Gate1Signal(escalate, reason, since, regressions, best)
        relative = best if best_raw is not None else None
        return Gate1Signal(escalate, reason, since, regressions, best_raw, relative, True)

    if not config.enabled:
        return signal(False, "referee disabled")
    if tool_calls < config.min_tool_calls:
        return signal(False, f"tool_calls {tool_calls} < min {config.min_tool_calls}")
    if turn < config.min_turns:
        return signal(False, f"turn {turn} < min {config.min_turns}")
    if bench_can_stop and regressions >= config.max_consecutive_regressions:
        return signal(True, f"{regressions} consecutive bench regressions")
    if since >= config.stall_window:
        return signal(True, f"{since} turns {stall_source}")
    return signal(False, "progressing")


def gate1_stop_action(config: RefereeConfig, gate1: Gate1Signal) -> RefereeAction:
    regressed = gate1.consecutive_regressions >= config.max_consecutive_regressions
    if regressed and not gate1.bench_advisory:
        return RefereeAction.STOP_REGRESSED
    return RefereeAction.STOP_PLATEAU


def combine_gates(
    config: RefereeConfig, gate1: Gate1Signal, gate2: Gate2Verdict | None
) -> RefereeDecision:
    """Fold both gates. Two-gate mode fails safe to CONTINUE on any doubt."""
    if not config.enabled:
        return RefereeDecision(RefereeAction.CONTINUE, "disabled", 0, "referee disabled", gate1)
    if not gate1.should_escalate:
        return RefereeDecision(RefereeAction.CONTINUE, "gate1_pass", 0, gate1.reason, gate1)
    if config.gate1_only:
        action = gate1_stop_action(config, gate1)
        return RefereeDecision(action, "gate1_stop", 100, gate1.reason, gate1)
    if gate2 is None or not gate2.raw_valid:
        reason = "gate2 unavailable" if gate2 is None else gate2.reason
        return RefereeDecision(RefereeAction.CONTINUE, "gate2_fallback", 0, reason, gate1)
    if gate2.action in STOP_ACTIONS and gate2.confidence >= config.confidence_threshold:
        return RefereeDecision(gate2.action, "gate2_stop", gate2.confidence, gate2.reason, gate1)
    return RefereeDecision(
        RefereeAction.CONTINUE, "gate2_continue", gate2.confidence, gate2.reason, gate1
    )
