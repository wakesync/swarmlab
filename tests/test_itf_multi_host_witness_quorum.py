"""Compare both complete labelled graphs, then replay actual protocol traces."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest

from swarmlab.cluster import witness_quorum_audit as audit
from swarmlab.cluster.witness_admission import (
    AdmittedWitnessClient,
    WitnessAdmissionError,
    WitnessAdmissionGate,
)
from swarmlab.contracts import Attempt, ModelInfo, Verdict, compute_attempt_id
from swarmlab.core import multi_host_witness_quorum as q
from swarmlab.core.itf import replay_itf_trace
from swarmlab.harness.live_agent import (
    RemoteWorkerClient,
    WitnessReservation,
    WorkerError,
    WorkerProtocolError,
)
from swarmlab.mcp.demo import make_diff
from swarmlab.mcp.witness import SAMPLE_BOUNTIES, sample_witness
from test_two_stage_witness import StubWorker
from test_witness_quorum_audit import _fleet, _receipt, _write_registry

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/multi_host_witness_quorum.qnt"


def run(spec: Path, *args: str) -> None:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint
    subprocess.run(
        [
            quint,
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--verbosity=0",
            *args,
        ],
        check=True,
        timeout=90,
    )


# Compute closure inside Quint, not from a Python transcription of advance.
# Equality to a worklist fixed point also checks that 12 rounds suffice.
GRAPH = """
module graph {
 import multi_host_witness_quorum.*
 pure def expand(xs) = xs.union(xs.map(x => events.map(e => advance(x,e,""))).flatten())
 pure val reached = 1.to(12).fold(Set(initial), (xs, i) => expand(xs))
 var edges: Set[{before:State,event:str,after:State}]
 action start = edges' = reached.map(x => events.map(e => {before:x,event:e,after:advance(x,e,"")})).flatten()
 action stay = edges' = edges
}
"""


def decode(row: dict[str, Any]) -> q.State:
    return q.State(
        row["phase"],
        row["host"],
        row["free"],
        row["drift"],
        row["origin"],
        frozenset(row["votes"]["#set"]),
        int(row["count"]["#bigint"]),
    )


def test_both_graphs(tmp_path: Path) -> None:
    spec = tmp_path / "graph.qnt"
    spec.write_text(SPEC.read_text() + GRAPH)
    trace = tmp_path / "graph.json"
    run(
        spec,
        "--main=graph",
        "--init=start",
        "--step=stay",
        "--max-samples=1",
        "--max-steps=0",
        f"--out-itf={trace}",
    )
    rows = json.loads(trace.read_text())["states"][0]["edges"]["#set"]
    expected = {(decode(r["before"]), r["event"], decode(r["after"])) for r in rows}
    pending = {q.State()}
    seen: set[q.State] = set()
    actual: set[tuple[q.State, str, q.State]] = set()
    while pending:
        state = pending.pop()
        seen.add(state)
        assert not state.violations()
        for event in q.EVENTS:
            after = q.transition(state, event)
            actual.add((state, event, after))
            if after not in seen:
                pending.add(after)
    assert actual == expected
    assert len(seen) == 176 and len(actual) == 2640


class Machine:
    def initial(self) -> q.State:
        return q.State()

    def actions(self, state: q.State) -> tuple[str, ...]:
        return q.EVENTS

    def step(self, state: q.State, action: str) -> q.State:
        return q.transition(state, action)

    def project(self, state: q.State) -> dict[str, object]:
        return {"s": {**asdict(state), "votes": {"#set": sorted(state.votes)}}}


def test_seeded_itf(tmp_path: Path) -> None:
    run(
        SPEC,
        "--max-samples=200",
        "--max-steps=40",
        "--n-traces=200",
        f"--out-itf={tmp_path}/trace_{{seq}}.json",
    )
    paths = list(tmp_path.glob("*.json"))
    assert len(paths) == 200
    states: list[q.State] = []
    for path in paths:
        replay_itf_trace(Machine(), path.read_text(), visit=states.append)
    assert len(states) == 8200 and all(not s.violations() for s in states)
    assert {"approved", "rejected", "unknown", "busy", "fenced"} <= {s.phase for s in states}
    assert any(s.origin == "busy" and s.phase == "running" for s in states)
    assert any(s.votes == {"a", "c"} for s in states)


@pytest.mark.parametrize(
    ("fault", "path"),
    [
        ("capacity", "full"),
        ("binding", "a restart"),
        ("binding", "a execute patch"),
        ("independence", "a execute pass c execute pass"),
        ("threshold", "a execute pass"),
        ("retry", "a execute unknown retry"),
        ("retry", "a execute reject retry"),
        ("retry", "a execute pass b execute pass retry"),
    ],
)
def test_guard_drop(monkeypatch: pytest.MonkeyPatch, fault: str, path: str) -> None:
    def play() -> set[str]:
        state = q.State()
        for event in path.split():
            assert not state.violations()
            state = q.transition(state, event)
        return state.violations()

    assert not play()
    if fault == "binding":
        monkeypatch.setattr(q.Booking, "matches", Mock(return_value=True))
    elif fault in ("capacity", "retry"):
        monkeypatch.setattr(
            q, "capacity" if fault == "capacity" else "retry_post", Mock(return_value=True)
        )
    else:

        def broken(operators: Iterable[str], threshold: int, dissent: bool) -> q.Tally:
            votes = list(operators)
            n = len(votes) if fault == "independence" else len(set(votes))
            enough = n >= threshold or fault == "threshold"
            return q.Tally(n, enough, enough and not dissent)

        monkeypatch.setattr(q, "tally", broken)
    assert play() == {"inv_" + fault}


def test_operator_registry(tmp_path: Path) -> None:
    def load(*operators: str | None) -> audit.Registry:
        fleet = _fleet(
            len(operators), **{f"w{i}": {"operator_id": op} for i, op in enumerate(operators)}
        )
        return audit.load_registry(_write_registry(tmp_path / "registry", fleet))

    pair = [_receipt(0), _receipt(1)]
    shared = load("west", "west", "east")
    with pytest.raises(audit.AuditInputError):
        audit.audit(pair, shared, min_quorum=cast(Any, 2.5))
    with pytest.raises(audit.AuditInputError):
        audit.audit(pair, shared, wall_ratio=True)
    report = audit.audit(pair, shared)
    assert report.verdict == "QUORUM_INCOMPLETE" and report.groups[0].votes == 1
    assert "OPERATOR_COUNTED_ONCE" in report.groups[0].remarks
    assert audit.audit([*pair, _receipt(2)], shared).verdict == "QUORUM_VERIFIED"
    with pytest.raises(audit.AuditInputError):
        audit.audit(pair, load("east", None))


@pytest.mark.parametrize(
    "fault",
    [
        "node",
        "daemon_id",
        "base_sha",
        "patch_sha256",
        "verify_cmd_sha256",
        "ambiguous",
        "protocol",
        "restart",
    ],
)
def test_admission_fences(tmp_path: Path, fault: str) -> None:
    worker = StubWorker(
        "a", "original", "b" * 40, verify_handler=lambda cmd, patch: (0, "", False, True)
    )
    good = worker.verify(None, worker.base_sha, "patch", "verify")
    wire = Mock(spec=RemoteWorkerClient)
    wire.health.return_value = worker.health()
    if fault == "restart":
        wire.health.side_effect = [worker.health(), replace(worker.health(), daemon_id="new")]
        wire.verify.side_effect = [WorkerError("busy", 429), good]
    elif fault in ("ambiguous", "protocol"):
        wire.verify.side_effect = [
            WorkerError("unknown") if fault == "ambiguous" else WorkerProtocolError("bad", 429),
            good,
        ]
    else:
        wire.verify.return_value = replace(good, **{fault: "different"})
    reservation = WitnessReservation()
    client = AdmittedWitnessClient(
        cast(RemoteWorkerClient, wire),
        reservation=reservation,
        gate=WitnessAdmissionGate(tmp_path),
        host="a",
        group="g",
        timeout_s=2,
        on_timing=lambda _: None,
    )
    with pytest.raises(WitnessAdmissionError):
        client.verify(None, worker.base_sha, "patch", "verify", timeout_s=1)
    assert reservation.failed is (fault not in ("restart", "ambiguous"))
    assert wire.verify.call_count == 1 and not client.completed_primary


def test_local_attempt_binding() -> None:
    bounty = SAMPLE_BOUNTIES[0]
    problem = bounty.problem
    path = problem.allowed_paths[0]
    patch = make_diff(path, bounty.base_files[path], "0 1 6 10 23 26 34 41 53 55\n")
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        contributor_id="local",
        model=ModelInfo(family="local", model_name="test"),
        hypothesis="test",
        patch_diff=patch,
        created_at=datetime.now(UTC),
    )
    witness = sample_witness()
    assert (
        witness(problem, draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})).verdict
        is Verdict.PASS
    )
    assert witness(problem, draft).verdict is Verdict.ERROR
    moved = draft.model_copy(update={"problem_id": "other"})
    assert (
        witness(problem, moved.model_copy(update={"attempt_id": compute_attempt_id(moved)})).verdict
        is Verdict.ERROR
    )
