"""Seeded protocol campaigns and invariant negative controls."""

import os
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace

import pytest

from swarmlab.core import multi_host_witness_quorum as quorum
from swarmlab.sim.dst_cluster import MAX_QUEUE, MAX_STEPS, Faults, Packet, SimulatedCluster


def test_exact_replay() -> None:
    a, b = SimulatedCluster(73), SimulatedCluster(73)
    for _ in range(150):
        a.step()
        b.step()
        assert a.event_trace_digest == b.event_trace_digest
        assert a.queue == b.queue
    for c in (a, b):
        c.run(50)
    assert a.event_trace_digest == b.event_trace_digest
    assert (a.now_ms, a.job, a.pool, a.runner, a.votes, a.coverage, a.rng.getstate()) == (
        b.now_ms,
        b.job,
        b.pool,
        b.runner,
        b.votes,
        b.coverage,
        b.rng.getstate(),
    )


def test_hostile_campaign() -> None:
    counts: Counter[str] = Counter()
    for seed in range(64):
        c = SimulatedCluster(seed)
        c.run(150)
        assert c.complete and not c.pool.busy and not c.runner.held
        assert c.coverage["tick"] == 150
        counts.update(c.coverage)
    required = [
        "network_drop",
        "signer_lost",
        "duplicate",
        "reorder",
        "partition",
        "heal",
        "delay",
        "crash",
        "restart",
        "supervisor",
        "issuer_crash",
        "issuer_restart",
        "issuer_unavailable",
        "timeout",
        "refuse",
        "lost_ack",
        "shared_operator",
        "approve",
        "request",
        "publish",
        "hold",
        "release",
        "commit",
        "send",
        "dispatch",
        "create",
        "arm",
        "spawn",
        "record",
        "run",
        "exit",
        "close",
        "finalize",
        "settlement",
        "replay",
        "open",
        "queued",
        "start",
        "committing",
        "uncertain",
        "lookup",
        "published",
        "normal",
        "finish",
        "conflict",
    ]
    assert not set(required) - counts.keys()
    assert counts["ticket"] == counts["approve"] + counts["refuse"]
    assert counts["approve"] == counts["finish"] + counts["conflict"] + counts["nonredemption"]
    assert counts["nonredemption"] == counts["release"] > 0
    assert counts["quarantine"] == counts["sweep"] > 0
    assert counts["settlement"] == counts["finish"]
    assert counts["uncertain"] == counts["lookup"]
    assert counts["partition"] == counts["heal"]


def test_saturated_partition_recovers() -> None:
    c = SimulatedCluster(
        22, Faults(partition=100, heal=0, duplicate=100, drop=0, crash=0, issuer_crash=0)
    )
    for _ in range(80):
        c.step()
    assert len(c.queue) == MAX_QUEUE and c.coverage["overflow"]
    assert not c.approved
    c.run(0)
    assert c.complete and c.job.settles == 1


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("launch", "inv_at_most_one_launch"),
        ("settle", "inv_single_settlement"),
        ("epoch", "epoch regression"),
        ("quorum", "operator quorum"),
        ("queue", "queue bound"),
        ("slot", "slot ownership"),
        ("admit", "admission without approval"),
        ("visible", "early publication"),
        ("pending", "early publication"),
        ("conflict", "unsafe conflict"),
        ("drain", "drain leak"),
        ("release", "released publication"),
        ("reject", "dissent admitted"),
    ],
)
def test_corruption_reports_exact_replay(fault: str, reason: str) -> None:
    reports: list[str] = []
    for _ in range(2):
        c = SimulatedCluster(313)
        c.step()
        if fault == "launch":
            c.job = replace(c.job, launches=2, evidence="commit")
        elif fault == "settle":
            c.job = replace(c.job, settles=2)
        elif fault == "epoch":
            c.job = replace(c.job, epoch=0)
        elif fault == "quorum":
            c.votes = {"a", "c"}
            c.approved = True
        elif fault == "queue":
            c.queue = [Packet(2, "vote", 0)] * (MAX_QUEUE + 1)
        elif fault == "admit":
            c.job = replace(c.job, adm="held")
        elif fault == "drain":
            c.runner = replace(c.runner, phase="stopped", held=True)
        elif fault in {"pending", "visible", "reject", "conflict", "release"}:
            c.runner = replace(c.runner, visible=2)
            c.dissent = fault == "reject"
            if fault == "pending":
                c.job = replace(
                    c.job,
                    grant="settled",
                    settles=1,
                    evidence="commit",
                    report="ran",
                    endRow="pending",
                )
            if fault == "conflict":
                c.job = replace(c.job, grant="conflict_held")
            elif fault == "release":
                c.job = replace(c.job, grant="released", settles=1, endRow="acked")
        else:
            c.pool = c.pool.reserve(1, 1)
        with pytest.raises(AssertionError) as failure:
            c.step()
        reports.append(str(failure.value))
        assert reports[-1] == (
            f"(seed=313, step=2, event_trace_digest={c.event_trace_digest}, steps=None, faults={c.faults}) {reason}"
        )
    assert reports[0] == reports[1]


def test_bounds() -> None:
    with pytest.raises(ValueError):
        Faults(drop=101)
    with pytest.raises(ValueError):
        SimulatedCluster(1).run(MAX_STEPS + 1)
    with pytest.raises(ValueError):
        SimulatedCluster(1).run(True)


def test_host_count_mutant(monkeypatch: pytest.MonkeyPatch) -> None:
    def count_hosts(operators: Iterable[str], threshold: int, dissent: bool) -> quorum.Tally:
        count = len(tuple(operators))
        return quorum.Tally(count, count >= threshold, count >= threshold and not dissent)

    monkeypatch.setattr(quorum, "tally", count_hosts)
    with pytest.raises(AssertionError, match=r"operator quorum$"):
        SimulatedCluster(1).run(1000)


def test_unknown_retry_mutant(monkeypatch: pytest.MonkeyPatch) -> None:
    def retry_all(status: int | None, protocol_error: bool) -> bool:
        return True

    monkeypatch.setattr(quorum, "retry_post", retry_all)
    faults = Faults(timeout=100, crash=0, partition=0, drop=0, delay=0)
    with pytest.raises(AssertionError, match=r"unsafe retry$") as failure:
        SimulatedCluster(1, faults).run(10)
    assert f"steps=10, faults={faults}" in str(failure.value)


def test_hash_seed_replay() -> None:
    script = "from swarmlab.sim.dst_cluster import SimulatedCluster; c=SimulatedCluster(73); c.run(500); print(c.event_trace_digest)"
    results = [
        subprocess.check_output(
            [sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": seed}
        )
        for seed in ("1", "999")
    ]
    assert results[0] == results[1]
