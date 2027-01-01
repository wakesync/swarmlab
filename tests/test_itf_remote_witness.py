"""Live Rust Quint replay, including a counterexample per safety property."""

import json
import re
import shutil
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from swarmlab.core.itf import load_itf_trace, replay_itf_trace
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
# The only events whose meaning each fault changes.
FAULT_EVENTS = {
    "lateRetry": {"expired"},
    "changedHost": {"changed"},
    "reuseNonce": {"replay"},
    "swapParent": {"wrongParent"},
    "skipMirror": {"mirror"},
    "skipSignature": {"signature"},
    "countAccepted": {"accepted"},
    "promote": {"ok", "weak", "unsigned"},
    "trustDraft": {"tampered"},
}
# Written out by hand, not derived from either model. Busy (primary or spare
# health) and weak (hostile after a secure primary) refuse only conditionally.
REFUSALS = {
    "health": {"changed", "cancel", "expired"},
    "primary": {
        "mirror",
        "signature",
        "identity",
        "replay",
        "transport",
        "lateBusy",
        "failed",
    },
    "hostile": {
        "mirror",
        "signature",
        "identity",
        "replay",
        "transport",
        "wrongParent",
        "accepted",
        "inconclusive",
    },
}
ADVANCES = {
    "health": {"ready", "debug", "bare"},
    "primary": {"ok", "weak", "unsigned"},
    "hostile": {"ok"},
}
# Evaluates the unmodified spec definitions over their whole reachable set.
# Twelve rounds exceed the longest path; closed proves the fixed point.
EDGES = """module remote_witness_edges {
  import remote_witness_lifecycle.* from "./remote_witness_lifecycle"
  type Edge = { before: Replay, event: str, after: Replay }
  var edges: Set[Edge]
  var closed: bool
  pure def successors(xs: Set[Replay]): Set[Replay] =
    xs.map(x => choices(x).map(e => advance(x, e, ""))).flatten()
  pure val reachable = 1.to(12).fold(Set(empty), (xs, _) => xs.union(successors(xs)))
  action start = all {
    init,
    edges' = reachable.map(x =>
      choices(x).map(e => { before: x, event: e, after: advance(x, e, "") })).flatten(),
    closed' = successors(reachable).subseteq(reachable),
  }
  action idle = all { s' = s, edges' = edges, closed' = closed }
}
"""


def quint_binary() -> str:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint, "Quint not installed"
    return quint


def reachable() -> set[Replay]:
    todo, seen = [Replay()], set[Replay]()
    while todo:
        state = todo.pop()
        if state not in seen:
            seen.add(state)
            todo.extend(advance(state, event) for event in actions(state))
    return seen


def simulate(seed: int, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            quint_binary(),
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
    # Quint stops at the first violation, so the final edge is the faulty one.
    trace = json.loads(path.read_text())
    last = len(trace["states"]) - 1
    assert last > 0
    assert trace["states"][last]["s"]["event"] in FAULT_EVENTS[fault]
    visited: list[Replay] = []
    with pytest.raises(ValueError, match=rf"^step {last}: "):
        replay_itf_trace(Lifecycle(), json.dumps(trace), visit=visited.append)
    assert len(visited) == last
    trace["states"].pop()
    assert replay_itf_trace(Lifecycle(), json.dumps(trace)) == visited[-1]


def test_exhaustive_edge_parity(tmp_path: Path) -> None:
    shutil.copy(SPEC, tmp_path)
    module, path = tmp_path / "remote_witness_edges.qnt", tmp_path / "edges.json"
    module.write_text(EDGES)
    run = subprocess.run(
        [
            quint_binary(),
            "run",
            str(module),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--init=start",
            "--step=idle",
            "--max-samples=1",
            "--max-steps=1",
            "--verbosity=1",
            "--invariant=closed",
            f"--out-itf={path}",
        ],
        check=False,
        timeout=90,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    edges = [
        {"before": asdict(state), "event": event, "after": asdict(advance(state, event))}
        for state in reachable()
        for event in actions(state)
    ]
    assert len(edges) == 711
    expected = {"vars": ["edges"], "states": [{"edges": {"#set": edges}}]}
    quint_edges = load_itf_trace(path.read_text())[0]["edges"]
    python_edges = load_itf_trace(json.dumps(expected))[0]["edges"]
    assert isinstance(quint_edges, frozenset) and isinstance(python_edges, frozenset)
    assert not quint_edges - python_edges, "Quint edges missing from Python"
    assert not python_edges - quint_edges, "Python edges missing from Quint"


def test_every_refusal_and_advance() -> None:
    covered: set[tuple[str, int, bool, str]] = set()
    for state in reachable():
        for event in actions(state):
            after = advance(state, event)
            covered.add((state.phase, state.held, state.spare, event))
            if state.phase == "done":
                assert event == "stop" and after == state
            elif state.phase == "receipt":
                eligible = event == "trusted" and state.level == 2
                assert after == replace(state, phase="done", event=event, eligible=eligible)
            elif event == "busy" and not state.spare:
                assert after == replace(state, phase="health", event=event, spare=True)
            elif (
                event in REFUSALS[state.phase]
                or event == "busy"
                or (state.phase == "hostile" and event == "weak" and state.secure)
            ):
                assert after == replace(state, phase="done", event=event)
                assert not after.level and not after.eligible
            else:
                assert event in ADVANCES[state.phase] or (
                    state.phase == "hostile" and event == "weak" and not state.secure
                )
                assert after.phase in {"primary", "hostile", "receipt"}
                assert after.nonce == state.nonce + (state.phase != "health")
                assert after.held == state.held + (state.phase == "hostile")
    for spare in (False, True):
        health = {"ready", "changed", "busy", "cancel"}
        health |= {"expired"} if spare else {"debug", "bare"}
        want = {("health", 0, event) for event in health}
        want |= {
            ("primary", 0, event) for event in REFUSALS["primary"] | ADVANCES["primary"] | {"busy"}
        }
        want |= {
            ("hostile", held, event)
            for held in (0, 1)
            for event in REFUSALS["hostile"] | {"ok", "weak"}
        }
        want |= {("receipt", held, event) for held in (0, 2) for event in ("trusted", "tampered")}
        want |= {("done", held, "stop") for held in (0, 1, 2)}
        assert {(p, h, e) for p, h, s, e in covered if s is spare} == want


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
