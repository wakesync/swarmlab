"""Replay independent referee calls and exhaust the bounded input/output relation."""

import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass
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


COUNTERS = [(c, t, 0) for c, t in product(range(2, 5), range(4, 7))] + [
    (3, 5, h) for h in range(1, len(HISTORIES))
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
    "uncertain": ("inv_two_gate", 2745, dict(gate="gate2_stop", choice="stop_plateau")),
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
    assert len(set(CASES)) == len(CASES) == 5808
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
