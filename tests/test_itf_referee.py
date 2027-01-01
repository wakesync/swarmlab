"""Replay independent referee calls and exhaust the bounded input/output relation."""

import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import pytest

from swarmlab.core.itf import load_itf_trace
from swarmlab.core.referee import (
    BenchSample,
    Gate2Verdict,
    RefereeAction,
    RefereeConfig,
    combine_gates,
    evaluate_gate1,
    gate1_stop_action,
)

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/referee_two_gate.qnt"
HISTORIES: tuple[tuple[tuple[int, int], ...], ...] = (
    (),
    ((5, 10),),
    ((4, 10), (5, 10)),
    ((3, 10), (4, 10), (5, 10)),
    ((3, 10), (-4, 6), (5, 10)),
    ((3, 10), (-4, 10)),
    ((4, 10), (6, 6)),
    ((4, 10), (6, 10)),
    ((1, 10), (5, 9)),
    ((1, 10), (5, 7)),
    ((1, 10), (5, 6)),
    ((1, 6), (4, 7), (5, 8)),
    ((1, 8),),
    ((1, 6),),
    ((3, 10), (4, 10)),
)


@dataclass(frozen=True)
class Case:
    on: bool
    only: bool
    advisory: bool
    turn: int
    calls: int
    edits: int
    history: int
    verdict: str
    confidence: int


COUNTERS = [
    (c, t, h)
    for h in range(len(HISTORIES))
    for c, t in product(range(2, 5), range(4, 7))
    if h in (0, 14) or (c, t) == (3, 5)
]
VERDICTS = [("missing", 0), ("invalid", 81)] + [
    (a.value, c) for a, c in product(RefereeAction, range(79, 82))
]
CASES = tuple(
    Case(on, only, advisory, t, c, e, h, v, score)
    for (v, score), (c, t, h), e in product(VERDICTS, COUNTERS, range(2, 5))
    for advisory, only, on in product((False, True), repeat=3)
)

type Result = dict[str, str | bool | int]


def call(x: Case) -> Result:
    cfg = RefereeConfig(
        enabled=x.on,
        gate1_only=x.only,
        min_turns=5,
        min_tool_calls=3,
        max_consecutive_regressions=2,
        stall_window=3,
        confidence_threshold=80,
        noise_floor_ratio=0.125,
    )
    samples = [
        BenchSample(abs(t), 2 * m if x.advisory else m, 16 if x.advisory else None, valid=t > 0)
        for t, m in HISTORIES[x.history]
    ]
    signal = evaluate_gate1(
        cfg,
        turn=x.turn,
        tool_calls=x.calls,
        turns_without_edit=x.edits,
        bench_samples=samples,
        bench_advisory=x.advisory,
        baseline_metric=8,
    )
    proposal = gate1_stop_action(cfg, signal)
    verdict = None
    if x.verdict != "missing":
        valid = x.verdict != "invalid"
        verdict = Gate2Verdict(
            RefereeAction(x.verdict) if valid else RefereeAction.STOP_REGRESSED,
            x.confidence,
            "judge",
            raw_valid=valid,
        )
    decision = combine_gates(cfg, signal, verdict)
    assert decision.gate1 == signal and signal.bench_advisory is x.advisory
    assert decision.should_stop is (decision.action != RefereeAction.CONTINUE)
    since, streak = signal.turns_since_improvement, signal.consecutive_regressions
    sources = {
        "referee disabled": "disabled",
        f"tool_calls {x.calls} < min 3": "calls",
        f"turn {x.turn} < min 5": "turn",
        "progressing": "progress",
        f"{streak} consecutive bench regressions": "regression",
        f"{since} turns without bench improvement": "bench",
        f"{since} turns since last bench improvement": "improvement",
        f"{since} turns without edit": "edit",
    }
    if decision.gate.startswith("gate2_"):
        assert decision.reason == ("gate2 unavailable" if verdict is None else "judge")
    else:
        assert decision.reason == signal.reason
    # Best 8 represents the initial baseline, not an observed improvement.
    if x.advisory:
        relative = signal.best_relative
        assert (relative is None) == (signal.best_metric is None)
        best = 8 if relative is None else 8 * relative
        assert signal.best_metric == (None if best == 8 else 2 * best)
    else:
        assert signal.best_relative is None and signal.best_metric is not None
        best = signal.best_metric
    assert best == int(best)
    return dict(
        since=since,
        streak=streak,
        best=int(best),
        source=sources[signal.reason],
        escalate=signal.should_escalate,
        proposal=proposal.value,
        gate=decision.gate,
        choice=decision.action.value,
        score=decision.confidence,
    )


# Pin the entire final observation, including the input and the exact changes
# from the real call. A different failure of the same invariant is not enough.
CONTROLS: dict[str, tuple[str, int, Result]] = {
    "uncertain": ("inv_two_gate", 3825, dict(gate="gate2_stop", choice="stop_plateau")),
    "forceDisabled": ("inv_disabled", 104, dict(choice="stop_plateau")),
    "dropStop": ("inv_single", 107, dict(choice="continue")),
    "early": (
        "inv_minimums",
        11,
        dict(escalate=True, gate="gate1_stop", score=100, choice="stop_plateau"),
    ),
    "trustBench": (
        "inv_advisory",
        247,
        dict(
            source="regression", escalate=True, gate="gate1_stop", score=100, choice="stop_plateau"
        ),
    ),
    "resetIgnored": (
        "inv_streak",
        289,
        dict(
            streak=1, source="progress", escalate=False, gate="gate1_pass", proposal="stop_plateau"
        ),
    ),
}
WITNESSES = (
    "atThreshold",
    "doubtful",
    "fallback",
    "singleRegression",
    "advisoryPass",
    "improved",
    "ignoredMiddle",
)


def run(path: Path, step: str, steps: int, samples: int = 1) -> str:
    declared = re.findall(r"\bval\s+(inv_\w+)", SPEC.read_text())
    assert sorted(declared) == sorted(name for name, _, _ in CONTROLS.values())
    env = dict(os.environ, NO_COLOR="1")
    env.pop("FORCE_COLOR", None)
    extra = ["--witnesses", *WITNESSES, f"--n-traces={samples}"] if samples > 1 else []
    proc = subprocess.run(
        [
            "quint",
            "run",
            str(SPEC),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            f"--max-samples={samples}",
            f"--max-steps={steps}",
            "--verbosity=1",
            f"--step={step}",
            f"--out-itf={path}",
            "--invariants",
            *declared,
            *extra,
        ],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=90,
        check=False,
    )
    if step in CONTROLS:
        assert proc.returncode == 1 and "[violation]" in proc.stdout, proc.stdout
        assert re.findall(r"^\s*\N{CROSS MARK} (\w+)$", proc.stdout, re.MULTILINE) == [
            CONTROLS[step][0]
        ], proc.stdout
    else:
        assert proc.returncode == 0 and "[ok] No violation found" in proc.stdout, proc.stdout
    return proc.stdout


def replay(path: Path, steps: int, control: str | None = None) -> list[Result]:
    text = path.read_text()
    actual = load_itf_trace(text)
    start = int(json.loads(text)["states"][0]["index"]["#bigint"])
    assert 0 <= start < len(CASES)
    indices = [(start + n) % len(CASES) for n in range(steps + 1)]
    fault = None
    if control:
        _, indices[-1], fault = CONTROLS[control]
    results: list[Result] = []
    for n, (i, state) in enumerate(zip(indices, actual, strict=True)):
        assert 0 <= i < len(CASES), f"unmapped action {i}"
        x = CASES[i]
        result = call(x)
        if fault is not None and n == len(indices) - 1:
            assert all(result[k] != v for k, v in fault.items())
            result.update(fault)
        row = {
            "index": i,
            "x": asdict(x),
            "samples": [{"#tup": p} for p in HISTORIES[x.history]],
            "r": result,
        }
        # Compare type-tagged ITF, not Python's True == 1.
        (expected,) = load_itf_trace(json.dumps({"vars": list(row), "states": [row]}))
        assert state == expected, (n, x, result)
        results.append(result)
    return results


def test_complete_relation(tmp_path: Path) -> None:
    assert len(set(CASES)) == len(CASES) == 8184
    path = tmp_path / "sweep.json"
    # Include wraparound: every case must occur as a successor, not just init.
    run(path, "step", len(CASES))
    rows = replay(path, len(CASES))[1:]
    assert {r["gate"] for r in rows} == {
        "disabled",
        "gate1_pass",
        "gate1_stop",
        "gate2_fallback",
        "gate2_continue",
        "gate2_stop",
    }
    assert {r["choice"] for r in rows} == {a.value for a in RefereeAction}
    assert {r["proposal"] for r in rows} == {"stop_plateau", "stop_regressed"}
    assert {r["source"] for r in rows} == {
        "disabled",
        "calls",
        "turn",
        "progress",
        "regression",
        "edit",
        "bench",
        "improvement",
    }


def test_step_replay(tmp_path: Path) -> None:
    output = run(tmp_path / "trace_{seq}.json", "step", 40, 200)
    reached = re.findall(
        r"^(\w+) was witnessed in [1-9]\d* trace\(s\) out of 200 explored", output, re.MULTILINE
    )
    assert set(reached) == set(WITNESSES), output
    paths = list(tmp_path.glob("trace_*.json"))
    assert len(paths) == 200
    for path in paths:
        replay(path, 40)


@pytest.mark.parametrize("step", CONTROLS)
def test_isolated_control(tmp_path: Path, step: str) -> None:
    path = tmp_path / "fault.json"
    run(path, step, 1)
    replay(path, 1, step)


# Direct expectations outside the Quint product. With a second configuration,
# the indexer clock starts on the second usable reading, never the first.
ALT = RefereeConfig(
    min_turns=7,
    min_tool_calls=4,
    stall_window=4,
    max_consecutive_regressions=3,
    confidence_threshold=65,
    noise_floor_ratio=0.125,
    minimize=False,
)


def test_second_sample_clock() -> None:
    for first in (8, 10):  # unchanged or improved before the clock starts
        samples = [BenchSample(1, first), BenchSample(4, first), BenchSample(6, first)]
        for count in (1, 2, 3):
            for turn, age in ((7, 3), (8, 4), (9, 5)):
                signal = evaluate_gate1(
                    ALT,
                    turn=turn,
                    tool_calls=4,
                    turns_without_edit=1,
                    bench_samples=samples[:count],
                    baseline_metric=8,
                    stall_min_samples=2,
                )
                assert signal.turns_since_improvement == (1 if count == 1 else age)
                assert signal.should_escalate is (count >= 2 and turn >= 8)


def test_maximize_noise_band() -> None:
    # Exact band [7,9] around 8. 9.125 beats 8, but not by 1/8 of 9.125.
    for metric, best, streak in (
        (6, 8, 1),
        (7, 8, 0),
        (8, 8, 0),
        (9, 8, 0),
        (9.125, 9.125, 0),
        (10, 10, 0),
    ):
        signal = evaluate_gate1(
            ALT,
            turn=7,
            tool_calls=4,
            turns_without_edit=0,
            bench_samples=[BenchSample(7, metric)],
            baseline_metric=8,
        )
        assert (signal.best_metric, signal.consecutive_regressions) == (best, streak)
        assert not signal.should_escalate


def test_alternate_limits() -> None:
    samples = [BenchSample(t, 6) for t in (4, 5, 6)]
    for turn, calls, count, expected in (
        (6, 4, 3, False),
        (7, 3, 3, False),
        (7, 4, 2, False),
        (7, 4, 3, True),
    ):
        signal = evaluate_gate1(
            ALT,
            turn=turn,
            tool_calls=calls,
            turns_without_edit=0,
            bench_samples=samples[:count],
            baseline_metric=8,
        )
        assert signal.should_escalate is expected
        for confidence in (64, 65, 66):
            verdict = Gate2Verdict(RefereeAction.STOP_REGRESSED, confidence, "judge")
            assert combine_gates(ALT, signal, verdict).should_stop is (
                expected and confidence >= 65
            )


def test_gate1_only_alternate_regression_limit() -> None:
    config = replace(ALT, gate1_only=True)
    samples = [BenchSample(t, 6) for t in (4, 5, 6)]
    for count, expected in ((2, RefereeAction.STOP_PLATEAU), (3, RefereeAction.STOP_REGRESSED)):
        signal = evaluate_gate1(
            config,
            turn=7,
            tool_calls=4,
            turns_without_edit=4,
            bench_samples=samples[:count],
            baseline_metric=8,
        )
        assert signal.consecutive_regressions == count
        assert combine_gates(config, signal, None).action is expected


def test_order_and_baselines() -> None:
    # Chronological order seeds from 8, then two regressions. Non-finite
    # readings in between cannot reset the streak or become the best.
    signal = evaluate_gate1(
        ALT,
        turn=7,
        tool_calls=4,
        turns_without_edit=0,
        bench_samples=[BenchSample(7, 6), BenchSample(6, float("inf")), BenchSample(5, 6, 8)],
    )
    assert (signal.best_metric, signal.consecutive_regressions) == (8, 2)
    for paired in (None, 0, -1):
        advisory = evaluate_gate1(
            ALT,
            turn=7,
            tool_calls=4,
            turns_without_edit=0,
            bench_samples=[BenchSample(7, 6, paired)],
            bench_advisory=True,
        )
        assert advisory.best_relative is None and advisory.best_metric is None
        assert advisory.consecutive_regressions == 0
