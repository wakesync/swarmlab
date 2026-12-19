"""Replay sampled Quint inputs in Python and Python transitions in Quint."""

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from swarmlab.core import relay

SPEC = Path("specs/quint/relay_lineage.qnt")
pytestmark = pytest.mark.skipif(not shutil.which("quint"), reason="requires quint")


def advance(
    state: relay.RelayState, ledger: int, fault: int, gain: int, mode: int
) -> tuple[relay.RelayState, int, str]:
    score = state.incumbent.metric if state.incumbent else 0
    seed = state.incumbent if mode != 2 else None
    parent = seed.attempt_id if seed else "0"
    tier = relay.select_stretch_tier(2, state.stalls)
    candidate = relay.SeedCandidate(
        str(ledger + 1),
        "2" if fault == 4 else "1",
        "8" if fault == 5 else "7",
        "patch",
        score + gain,
        fault != 1,
        fault != 2,
        1 if fault == 3 else 2,
    )
    eligible = relay.select_seed(candidate, "1", "7", 2)
    win = (
        eligible
        if eligible
        and fault != 6
        and relay.can_promote_frontier(eligible, score, minimize=False, min_delta=1)
        else None
    )
    return (
        relay.record_leg_outcome(state, win),
        ledger + int(fault != 6),
        f"s.parent == {parent} and s.tier == {tier.value}",
    )


def decode(obj: dict[str, Any]) -> Any:
    return int(obj["#bigint"]) if "#bigint" in obj else obj


def test_quint_to_python(tmp_path: Path) -> None:
    subprocess.run(
        [
            "quint",
            "run",
            str(SPEC),
            "--invariant=safety",
            "--max-samples=20",
            "--max-steps=20",
            "--n-traces=20",
            f"--out-itf={tmp_path}/trace_{{seq}}.json",
            "--verbosity=0",
        ],
        check=True,
        timeout=60,
    )
    paths = list(tmp_path.glob("*.json"))
    assert len(paths) == 20
    for path in paths:
        state = relay.RelayState()
        ledger = 0
        for row in json.loads(path.read_text(), object_hook=decode)["states"][1:]:
            s = row["s"]
            assert s["tier"] == relay.select_stretch_tier(2, state.stalls)
            seed = state.incumbent if s["inputMode"] != 2 else None
            assert s["parent"] == (int(seed.attempt_id) if seed else 0)
            state, ledger, _ = advance(
                state, ledger, s["inputFault"], s["inputGain"], s["inputMode"]
            )
            assert (s["ledger"], s["stalls"]) == (ledger, state.stalls)
            assert s["score"] == (state.incumbent.metric if state.incumbent else 0)
            assert s["best"]["id"] == (int(state.incumbent.attempt_id) if state.incumbent else 0)


def test_python_to_quint(tmp_path: Path) -> None:
    state = relay.RelayState()
    ledger = 0
    run = "run pythonTraceTest = init"
    for fault, gain, mode in [(0, 3, 0), (6, 3, 1), (0, 1, 0), (0, 2, 2), (3, 3, 0), (0, 3, 1)]:
        state, ledger, checks = advance(state, ledger, fault, gain, mode)
        score = state.incumbent.metric if state.incumbent else 0
        run += f".then(advance({fault},{gain},{mode})).expect({checks} and s.score == {score} and s.stalls == {state.stalls} and s.ledger == {ledger} and safety)"
    spec = tmp_path / SPEC.name
    spec.write_text(SPEC.read_text().rstrip()[:-1] + run + "\n}\n")
    subprocess.run(["quint", "test", str(spec)], check=True, timeout=60)
