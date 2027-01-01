"""Live Rust Quint replay, including a counterexample per safety property."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from swarmlab.core.itf import replay_itf_trace
from swarmlab.core.remote_witness import Lifecycle, Replay, actions, advance

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/remote_witness_lifecycle.qnt"
FAULTS = {
    "lateRetry": "inv_deadline",
    "changedHost": "inv_reservation",
    "reuseNonce": "inv_nonce",
    "swapParent": "inv_parent",
    "skipMirror": "inv_mirror",
    "skipSignature": "inv_signature",
    "countAccepted": "inv_hostile",
    "promote": "inv_cap",
    "trustDraft": "inv_receipt",
}


def simulate(seed: int, *args: str) -> subprocess.CompletedProcess[str]:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint, "Quint not installed"
    return subprocess.run(
        [
            quint,
            "run",
            str(SPEC),
            "--backend=rust",
            "--n-threads=1",
            f"--seed={seed}",
            "--verbosity=1",
            *args,
            "--invariants",
            *FAULTS.values(),
        ],
        check=False,
        timeout=90,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("seed", [35, 107, 812])
def test_live(tmp_path: Path, seed: int) -> None:
    run = simulate(
        seed,
        "--max-steps=9",
        "--max-samples=100",
        "--n-traces=100",
        f"--out-itf={tmp_path}/trace_{{seq}}.json",
    )
    assert run.returncode == 0, run.stdout + run.stderr
    traces = list(tmp_path.glob("trace_*.json"))
    assert len(traces) == 100
    states = [replay_itf_trace(Lifecycle(), trace.read_text()) for trace in traces]
    assert all(s.phase == "done" for s in states)
    assert any(s.held == 2 for s in states)


@pytest.mark.parametrize(("fault", "target"), FAULTS.items())
def test_control(tmp_path: Path, fault: str, target: str) -> None:
    path = tmp_path / "fault.json"
    run = simulate(
        35, "--max-samples=2000", "--max-steps=40", f"--step={fault}", f"--out-itf={path}"
    )
    assert run.returncode == 1, run.stdout + run.stderr
    assert re.findall(r"^\s*\N{CROSS MARK} (\w+)$", run.stdout, re.MULTILINE) == [target], (
        run.stdout
    )
    with pytest.raises(ValueError, match=r"step [1-9]\d*: "):
        replay_itf_trace(Lifecycle(), path.read_text())


def test_inventory_and_reachability() -> None:
    text = SPEC.read_text()
    assert set(re.findall(r"val (inv_\w+)", text)) == set(FAULTS.values())
    assert set(re.findall(r"action (\w+) = protocol", text)) == set(FAULTS) | {"step"}
    todo = [Replay()]
    seen: set[Replay] = set()
    while todo:
        s = todo.pop()
        if s in seen:
            continue
        seen.add(s)
        for event in actions(s):
            after = advance(s, event)
            assert after.level >= s.level
            if event in {
                "mirror",
                "signature",
                "replay",
                "wrongParent",
                "inconclusive",
                "accepted",
                "expired",
            }:
                assert after.phase == "done" and not after.level and after.nonce == s.nonce
            todo.append(after)
    assert any(s.spare and s.eligible for s in seen)
    assert any(s.spare and not s.independent and s.level == 1 for s in seen)
    assert any(s.spare and s.required == 0 and s.level == 1 for s in seen)
    assert {s.held for s in seen if s.event == "mirror" and s.parent} == {0, 1}
    assert any(not s.signed and s.level == 1 for s in seen)
    assert any(not s.secure and s.level == 1 for s in seen)
    with pytest.raises(ValueError):
        advance(Replay(), "ok")


def test_seeded_witnesses() -> None:
    names = ("recovered", "fenced", "capped", "hostileDrift", "refusedReplay")
    run = simulate(35, "--max-samples=2000", "--max-steps=40", "--witnesses", *names)
    assert run.returncode == 0, run.stdout + run.stderr
    for name in names:
        assert re.search(rf"^{name} was witnessed in [1-9]", run.stdout, re.MULTILINE), run.stdout
