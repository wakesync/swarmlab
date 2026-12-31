"""Synthetic Phase 1 directories: the external writer is not shipped here."""

import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

import test_fleet_dvr_board as fleet_test
from swarmlab.cluster.fleet_runner import FleetConfig, FleetRunner, FleetTask
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import ProblemSpec
from swarmlab.contracts.hashing import canonical_json, canonical_sha256
from swarmlab.harness.live_agent import BudgetMeter, ChatCompletion, GateDecision, RepoSource
from swarmlab.rsi import ab_report_verifier as verifier
from swarmlab.rsi.ab_report_verifier import ARMS, audit, emit
from swarmlab.telemetry.store import TelemetryStore
from test_live_agent_and_rlvr import WORKER_TOKEN, FakeWorker

type Row = dict[str, Any]


WIN, TIE = "UNVERIFIED_WIN", "UNVERIFIED_TIE"


def put(path: Path, body: Row) -> None:
    path.write_text(json.dumps(body))


def get(path: Path) -> Row:
    return json.loads(path.read_bytes())


def fixture(
    root: Path,
    n: int = 1,
    scores: tuple[int, ...] = (8, 7, 5),
    *,
    failure: str = "rejected",
    report: bool = False,
) -> list[Path]:
    blocks: list[Path] = []
    for i in range(n):
        block = root / str(i)
        blocks.append(block)
        claims: list[Row] = []
        for arm, score in zip(ARMS, scores, strict=True):
            folder = block / arm
            folder.mkdir(parents=True)
            run = f"run-{i}-{arm}"
            meta = dict(
                arm=arm,
                run_id=run,
                started_epoch_s=1000,
                finished_epoch_s=1120,
                wall_s=120,
                status="done",
                returncode=0,
                router_before=dict(requests=4, equiv_cost_usd=9),
                router_after=dict(requests=9, equiv_cost_usd=9.25),
            )
            put(folder / "meta.json", meta)
            summary: Row = dict(episodes_finished=2, promoted=1, best={"p": score}, cost_usd=0.3)
            status = dict(
                schema="swarmlab.fleet-status.v1",
                run_id=run,
                summary=summary,
                episodes_target=2,
                budget=dict(cap_usd=1, spent_usd=0.3, remaining_usd=0.7),
                base_sha="a" * 40,
                baseline_metric=10,
                per_run_budget_usd=0.5,
                max_turns=12,
                witness_policy="independent-v1",
            )
            put(folder / "status.json", status)
            reason = failure if arm == ARMS[0] else "rejected"
            legs = [
                dict(
                    spent_usd=0.1,
                    stop_reason=reason,
                    metric=1,
                    promoted=False,
                    result_niche_key=None,
                ),
                dict(
                    spent_usd=0.2,
                    stop_reason="verified",
                    metric=score,
                    promoted=True,
                    result_niche_key="special",
                    evidence_level=4,
                    security_acceptance=True,
                ),
            ]
            summary["legs"] = [
                dict(
                    spent_usd=leg["spent_usd"],
                    stop_reason=leg["stop_reason"],
                    metric=leg["metric"],
                    promoted=leg["promoted"],
                )
                for leg in legs
            ]
            put(folder / "status.json", status)
            events = [
                dict(ts_ms=1060000 + j * (60000 - i) - (i * 3 + ARMS.index(arm)), payload=leg)
                for j, leg in enumerate(legs)
            ]
            (folder / "ledger.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            claims.append(
                dict(
                    arm=arm,
                    episodes_completed=2,
                    promotions=1,
                    best_verified_s=score,
                    baseline_s=10,
                    improvement_s=10 - score,
                    speedup_x=round(10 / score, 4),
                    router_requests=5,
                    router_equiv_usd=0.25,
                    delta_s_per_equiv_usd=(10 - score) / 0.25,
                    niche_count=1,
                    board_posts=0,
                    board_reads=0,
                    wall_min=2,
                    returncode=0,
                    verdict_counts={reason: 1, "verified": 1},
                    curve=[
                        dict(
                            episode=j + 1,
                            elapsed_min=round(j + 1 - (i * 3 + ARMS.index(arm) + j * i) / 60000, 4),
                            cum_list_usd=[0.1, 0.3][j],
                            metric=leg["metric"],
                            promoted=leg["promoted"],
                            best_so_far=[10, score][j],
                            stop_reason=leg["stop_reason"],
                            result_niche_key=leg["result_niche_key"],
                        )
                        for j, leg in enumerate(legs)
                    ],
                )
            )
        if report:
            put(
                block / "report.json",
                dict(
                    arms=claims,
                    problem_id="p",
                    baseline_s=10,
                    verdict="TIE" if len(set(scores)) == 1 else "SWARM_WINS",
                ),
            )
    return blocks


def check(blocks: list[Path], **options: Any) -> Row:
    return audit(blocks, direction="minimize", **options)


def outcome(result: Row) -> str | None:
    """The unverified outcome of a completed audit. The verdict itself never claims one."""
    assert (result["verdict"], result["score_evidence"]) == ("INCONCLUSIVE", "unverified_telemetry")
    return result["telemetry_outcome"]


def inconclusive(result: Row) -> bool:
    return result["verdict"] == "INCONCLUSIVE" and result["telemetry_outcome"] is None


def _record_turns(roots: list[Path]) -> None:
    """Add synthetic served-model evidence to each compact paid leg."""
    for folder in (root / arm for root in roots for arm in ARMS):
        ledger = folder / "ledger.jsonl"
        rows = _events(ledger)
        turns: list[Row] = []
        for row in rows:
            if row.get("kind", "leg.completed") == "leg.completed":
                leg = row["payload"]
                key = leg.setdefault("leg_id", str(len(turns)))
                turns.append(
                    dict(
                        kind="llm.turn",
                        ts_ms=1050000,
                        payload=dict(
                            turn=0,
                            rollout_id=key,
                            cost_usd=leg["spent_usd"],
                            served_model="scripted",
                            provider_model="scripted",
                            cost_source="provider",
                        ),
                    )
                )
        _save(ledger, turns + rows)


def test_exact_block_statistics(tmp_path: Path) -> None:
    blocks = fixture(tmp_path, 6, report=True)
    _record_turns(blocks)
    one = check(blocks[:1], target="6")
    assert inconclusive(one) and not one["flags"]
    a, _, c = one["blocks"][0]
    assert a["episodes_to_target"] is None and c["episodes_to_target"] == 2
    assert c["aupc"] == "13/2" and c["spend_usd"] == "3/10"
    assert c["unverified_pass_rate"] == "1/2" and c["best_unverified_s"] == "5"
    assert c["curve"][0]["best_so_far"] == 10 and c["niche_count"] == 1
    assert inconclusive(check(blocks[:5]))
    result = check(blocks)
    assert outcome(result) == WIN
    assert "No Witness signatures checked" in result["scope"]
    assert result == check(blocks)
    for test in result["comparisons"].values():
        assert test["sign_flip_p"] == "1/64" and test["wins"] == 6
        assert test["u"] == "36" and test["dominance"] == "1" and test["mann_whitney_p"] == "1/924"
    assert check([blocks[0]] * 6)["verdict"] == "REFUSED"


def test_tied_rank_and_magnitude() -> None:
    assert verifier._flips(list(map(Fraction, [1, 2, -3]))) == Fraction(5, 8)
    assert verifier._ranks(list(map(Fraction, [2, 3])), list(map(Fraction, [1, 2]))) == dict(
        u=Fraction(7, 2), dominance=Fraction(7, 8), mann_whitney_p=Fraction(1, 3)
    )


def test_both_controls_and_tie(tmp_path: Path) -> None:
    tied = fixture(tmp_path / "tie", 6, (6, 6, 6))
    _record_turns(tied)
    assert inconclusive(check(tied[:1]))
    assert outcome(check(tied)) == TIE
    assert inconclusive(check(fixture(tmp_path / "solo", 6, (4, 7, 5))))
    assert inconclusive(check(fixture(tmp_path / "parallel", 6, (7, 4, 5))))
    high = fixture(tmp_path / "high", 6, (11, 12, 13))
    _record_turns(high)
    assert outcome(audit(high, direction="maximize")) == WIN


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_turns", 13),
        ("per_run_budget_usd", 0.4),
        ("witness_policy", "different"),
        ("base_sha", "b" * 40),
        ("baseline_metric", 11),
        ("episodes_target", 3),
        ("problem_id", "other"),
        ("max_budget_usd", 2),
    ],
)
def test_unmatched(tmp_path: Path, key: str, value: Any) -> None:
    blocks = fixture(tmp_path, 6)
    path = blocks[0] / ARMS[1] / "status.json"
    s = get(path)
    if key == "max_budget_usd":
        s["budget"].update(cap_usd=2, remaining_usd=1.7)
    elif key == "problem_id":
        s["summary"]["best"] = {"other": 7}
    else:
        s[key] = value
    put(path, s)
    assert check(blocks)["verdict"] == "REFUSED"
    result = check(blocks, allow_unmatched=True)
    assert inconclusive(result) and "COMPARISON_UNMATCHED" in result["flags"]
    assert result["conditions"][key] == "mismatch"


def test_unknown_is_not_matched(tmp_path: Path) -> None:
    blocks = fixture(tmp_path, 6)
    for root in blocks:
        for arm in ARMS:
            path = root / arm / "status.json"
            s = get(path)
            del s["witness_policy"]
            s["evidence_floor"] = "verified_oracle"
            put(path, s)
    result = check(blocks)
    assert inconclusive(result) and result["conditions"]["witness_policy"] == "not recorded"
    assert result["conditions"]["evidence_floor"] == "matched"


@pytest.mark.parametrize(
    "reason", ["infra_error", "timeout", "worker_error", "witness_admission_timeout"]
)
def test_asymmetry(tmp_path: Path, reason: str) -> None:
    result = check(fixture(tmp_path, 6, failure=reason))
    assert inconclusive(result) and result["flags"]


def test_contention_and_missing(tmp_path: Path) -> None:
    blocks = fixture(tmp_path, 6, report=True)
    path = blocks[0] / ARMS[1] / "status.json"
    s = get(path)
    s["summary"]["witness_admission"] = dict(retries_429=1)
    put(path, s)
    assert check(blocks)["flags"] == ["witness_contention"]
    path.with_name("ledger.jsonl").unlink()
    result = check(blocks)
    assert inconclusive(result) and "incomplete_telemetry" in result["flags"]


def test_fabricated_summaries_listed(tmp_path: Path) -> None:
    blocks = fixture(tmp_path, report=True)
    path = blocks[0] / "report.json"
    r = get(path)
    r["arms"][0].update(router_requests=400, promotions=True, niche_count=88, best_verified_s=2)
    r["arms"][1]["curve"][1]["metric"] = 0
    put(path, r)
    status = blocks[0] / ARMS[2] / "status.json"
    s = get(status)
    s["summary"].update(best={"p": 1}, episodes_finished=100, cost_usd=200)
    put(status, s)
    result = check(blocks)
    assert result["verdict"] == "REFUSED"
    assert {e.split(".")[-1] for e in result["errors"]} == {
        "best",
        "episodes_finished",
        "cost_usd",
        "metric",
        "niche_count",
        "promotions",
        "best_verified_s",
        "router_requests",
    }


@pytest.mark.parametrize("key", ["wall_s", "run_id", "returncode", "status", "started_epoch_s"])
def test_meta(tmp_path: Path, key: str) -> None:
    blocks = fixture(tmp_path)
    path = blocks[0] / ARMS[0] / "meta.json"
    put(path, {**get(path), key: 99})
    assert check(blocks)["verdict"] == "REFUSED"


def test_compact_sqlite_dual_sources(tmp_path: Path) -> None:
    blocks = fixture(tmp_path, report=True)
    folder = blocks[0] / ARMS[2]
    db = folder / "telemetry.sqlite"
    run = get(folder / "meta.json")["run_id"]
    ledger = folder / "ledger.jsonl"
    with closing(sqlite3.connect(db)) as con:
        con.execute("CREATE TABLE events(run_id,seq,kind,event_json)")
        for i, line in enumerate(ledger.read_text().splitlines(), 1):
            con.execute("INSERT INTO events VALUES (?,?,?,?)", (run, i, "leg.completed", line))
        con.commit()
    original = db.read_bytes()
    assert inconclusive(check(blocks)) and original == db.read_bytes()
    ledger.write_text(ledger.read_text().replace("0.1", "0.2"))
    assert check(blocks)["verdict"] == "REFUSED"
    ledger.unlink()
    assert inconclusive(check(blocks))
    for suffix in ("-wal", "-shm", "-journal"):
        side = folder / (db.name + suffix)
        side.touch()
        assert check(blocks)["verdict"] == "REFUSED"
        side.unlink()


def test_real_store_and_fleet_shapes(tmp_path: Path) -> None:
    blocks = fixture(tmp_path)
    folder = blocks[0] / ARMS[0]
    path = folder / "status.json"
    s = get(path)
    for key in ("baseline_metric", "max_turns", "per_run_budget_usd", "base_sha", "witness_policy"):
        del s[key]
    run = s["run_id"]
    leg = dict(
        leg_id="leg",
        attempt_id="a",
        leg_best=8,
        improved=True,
        spent_usd=0.2,
        stop_reason="submitted",
        handoff="none",
        hint_tier=None,
        seed_attempt_id=None,
        parent_attempt_id=None,
        seed_score=None,
    )
    failed = dict(
        leg,
        leg_id="failed",
        attempt_id=None,
        leg_best=None,
        improved=False,
        spent_usd=0.1,
        stop_reason="no_patch",
    )
    summary = s["summary"]
    summary.update(
        episodes_started=2,
        submitted=1,
        passed=1,
        rejected=0,
        errors=0,
        legs=[failed, leg],
        verdicts={"no_patch": 1, "pass": 1},
    )
    put(path, s)
    (folder / "ledger.jsonl").unlink()
    db = folder / "telemetry.sqlite"
    events: list[tuple[str, Row]] = [
        ("run.lifecycle", dict(phase="started", problems=["p"], max_budget_usd=1)),
        ("frontier.update", dict(best_attempt_id=None, best_metric=10, value=10)),
        (
            "leg.completed",
            dict(**failed, metric=None, promoted=False, problem_id="p", replicates=0),
        ),
        (
            "oracle.verdict",
            dict(
                attempt_id="a",
                verdict="pass",
                promoted=True,
                median=8,
                metric_value=8,
                evidence_level=4,
                security_acceptance=True,
                replicates=1,
            ),
        ),
        ("frontier.update", dict(best_attempt_id="a", best_metric=8, value=8)),
        ("leg.completed", dict(**leg, metric=8, promoted=True, problem_id="p", replicates=1)),
        ("run.lifecycle", dict(phase="finished", summary=summary)),
    ]
    with TelemetryStore(db) as store:
        for i, (kind, payload) in enumerate(events):
            store.append(run, kind=kind, payload=payload, tick=i, ts_ms=1000000 + i)
    result = check(blocks)
    assert inconclusive(result) and result["flags"] == ["missing_conditions"]
    assert result["blocks"][0][0]["aupc"] == "43/5"
    # Edit an otherwise unused field to isolate digest verification from the
    # independent consistency checks on scores, promotions and verdicts.
    with closing(sqlite3.connect(db)) as con:
        con.execute(
            "UPDATE events SET event_json=replace(event_json,'1000003','1000004') WHERE seq=4"
        )
        con.commit()
    assert check(blocks)["verdict"] == "REFUSED"
    with closing(sqlite3.connect(db)) as con:
        con.execute(
            "UPDATE events SET event_json=replace(event_json,'1000004','1000003') WHERE seq=4"
        )
        con.execute("UPDATE events SET event_json=replace(event_json,'pass','fail') WHERE seq=4")
        con.commit()
    assert check(blocks)["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    ("before", "after", "flagged"),
    [
        ((), ("finished",), False),
        ((), (), True),
        ((), ("finished", "vm"), True),  # No reader keeps this row, but the finish is not last.
        (("started",), ("finished",), True),
        (("vm",), ("finished",), False),
    ],
)
def test_a_full_recording_must_be_whole(
    tmp_path: Path, before: tuple[str, ...], after: tuple[str, ...], flagged: bool
) -> None:
    blocks = fixture(tmp_path)
    for arm in ARMS[:2]:
        folder = blocks[0] / arm
        run = get(folder / "meta.json")["run_id"]
        summary = get(folder / "status.json")["summary"]
        legs = [json.loads(line) for line in (folder / "ledger.jsonl").read_text().splitlines()]
        (folder / "ledger.jsonl").unlink()
        start = {"phase": "started", "max_budget_usd": 1}
        payloads: dict[str, Row] = {
            "started": start | ({"gap_tracking": 1} if arm == ARMS[0] else {}),
            "finished": {"phase": "finished", "summary": summary},
            "vm": {"state": "reaped"},
        }
        first, last = legs[0]["ts_ms"], legs[-1]["ts_ms"]
        rows = [(name, first) for name in ("started", *before)] + [("leg", 0)]
        rows += [(name, last) for name in after]
        with TelemetryStore(folder / "telemetry.sqlite") as store:
            for name, at in rows:
                for ts, payload in (
                    [(leg["ts_ms"], leg["payload"]) for leg in legs]
                    if name == "leg"
                    else [(at, payloads[name])]
                ):
                    kinds = {"leg": "leg.completed", "vm": "vm.lifecycle"}
                    kind = kinds.get(name, "run.lifecycle")
                    store.append(run, kind=kind, tick=0, ts_ms=ts, payload=payload)
    result = check(blocks)
    assert result["verdict"] == "INCONCLUSIVE"
    assert ("incomplete_telemetry" in result["flags"]) is flagged
    # The third arm is a compact report. It is no fault, but it shows no gap tracking either.
    (note,) = result["notes"]
    clean = "vm" not in after  # A row after the finish belongs to no tracked segment.
    assert note.startswith(f"{2 if clean else 3} of 3 arms: ") and "gap tracking" in note


@pytest.mark.parametrize(
    "bad",
    [
        "NaN",
        "Infinity",
        "-Infinity",
        "1e999",
        "9" * 100,
        "[" * 2000 + "]" * 2000,
        '0,"bad":1',
        "true",
    ],
)
def test_strict(tmp_path: Path, bad: str) -> None:
    blocks = fixture(tmp_path)
    path = blocks[0] / ARMS[0] / "ledger.jsonl"
    path.write_text(path.read_text().replace("0.1", bad if bad == "true" else '0.1,"bad":' + bad))
    assert check(blocks)["verdict"] == "REFUSED"


def test_boundary(tmp_path: Path) -> None:
    blocks = fixture(tmp_path)
    link = tmp_path / "alias"
    link.symlink_to(blocks[0])
    assert check([link])["verdict"] == "REFUSED"
    path = blocks[0] / "report.json"
    os.mkfifo(path)
    assert check(blocks)["verdict"] == "REFUSED"
    path.unlink()
    path.symlink_to("missing")
    assert check(blocks)["verdict"] == "REFUSED"
    path.unlink()
    with path.open("wb") as f:
        f.truncate(17 * 1024 * 1024)
    assert check(blocks)["verdict"] == "REFUSED"
    with pytest.raises(OSError):
        emit(link, check(blocks))
    out = tmp_path / "out"
    out.mkdir()
    (out / "audit.md").symlink_to(path)
    with pytest.raises(FileExistsError):
        emit(out, check(blocks))
    assert not (out / "audit.json").exists()


def test_cli(tmp_path: Path) -> None:
    blocks = fixture(tmp_path)
    path = blocks[0] / ARMS[0] / "ledger.jsonl"
    path.write_text(path.read_text().replace("special", r"```\n# secret\u001b[31m"))
    out = tmp_path / "out"
    args = [
        sys.executable,
        "scripts/verify_ab_report.py",
        str(blocks[0]),
        "--direction",
        "minimize",
        "--out",
        str(out),
    ]
    first = subprocess.run(args, check=True, capture_output=True, text=True)
    assert inconclusive(json.loads(first.stdout))
    assert (out / "audit.json").read_text() == first.stdout
    assert "secret" not in first.stdout + (out / "audit.md").read_text()
    assert subprocess.run(args, check=False, capture_output=True).returncode == 2
    assert (out / "audit.json").read_text() == first.stdout
    path.write_text("not JSON")
    args[-1] = str(tmp_path / "refused")
    bad = subprocess.run(args, check=False, capture_output=True)
    assert bad.returncode == 2 and json.loads(bad.stdout)["verdict"] == "REFUSED"


def test_partial_stream_and_forged_frontier(tmp_path: Path) -> None:
    blocks = fixture(tmp_path, 6, report=True)
    path = blocks[0] / ARMS[2] / "ledger.jsonl"
    raw = path.read_text()
    path.write_text(raw.splitlines()[0] + "\n")
    partial = check(blocks)
    assert inconclusive(partial) and "incomplete_telemetry" in partial["flags"]
    path.write_text(
        raw
        + json.dumps(
            dict(ts_ms=1120000, kind="frontier.update", payload=dict(best_metric=1, metric=1))
        )
    )
    assert check(blocks)["verdict"] == "REFUSED"


def test_witness_signals_in_metric_sample(tmp_path: Path) -> None:
    blocks = fixture(tmp_path, 6)
    path = blocks[0] / ARMS[1] / "ledger.jsonl"
    sample = dict(name="witness_admission", queue_wait_ms=1500, outcome="done")
    with path.open("a") as stream:
        stream.write(json.dumps(dict(kind="metric.sample", ts_ms=1120000, payload=sample)) + "\n")
    result = check(blocks)
    assert result["flags"] == ["witness_contention"] and inconclusive(result)


def test_sqlite_rejects_view_and_foreign_rows(tmp_path: Path) -> None:
    blocks = fixture(tmp_path)
    folder = blocks[0] / ARMS[0]
    with closing(sqlite3.connect(folder / "telemetry.sqlite")) as db:
        db.execute(
            "CREATE VIEW events AS SELECT 'foreign' run_id, 1 seq, 'leg.completed' kind, '{}' event_json"
        )
        db.commit()
        assert check(blocks)["verdict"] == "REFUSED"
        db.execute("CREATE TABLE snapshots AS SELECT * FROM events")
        db.execute("DROP VIEW events")
        db.execute("ALTER TABLE snapshots RENAME TO events")
        db.commit()
        assert check(blocks)["verdict"] == "REFUSED"


def test_unequal_final_bests_preclude_tie(tmp_path: Path) -> None:
    # Every completion spends the last dollar, so all three AUPCs equal baseline.
    blocks = fixture(tmp_path, 6)
    for block in blocks:
        for arm in ARMS:
            path = block / arm / "status.json"
            status = get(path)
            status["budget"].update(cap_usd=0.3, remaining_usd=0)
            put(path, status)
    result = check(blocks)
    assert inconclusive(result)
    assert result["comparisons"][ARMS[1]]["ties"] == 6


# Reuse the repo's loopback workers and git-backed toy problem, not a paid model.
toy_problem = fleet_test.problem
toy_workers = fleet_test.workers


class ToyGate(PatchGuardGate):
    def inspect(self, problem: ProblemSpec, patch_diff: str) -> GateDecision:
        # The bounded scanner subprocess can import the production gate, not this test.
        return PatchGuardGate().inspect(problem, patch_diff)

    @property
    def hostile_commands(self) -> tuple[str, ...]:
        from witness_signing import REJECT_CMD

        return (REJECT_CMD,)


class SplitChat(fleet_test.NoteChat):
    prices = (0.1, 0.2)

    def complete(
        self,
        messages: Sequence[Any],
        *,
        tools: Sequence[Any] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        price = self.prices[self.calls]
        result = super().complete(messages, tools=tools)
        assert budget is not None and budget.reserve(price)
        budget.settle(price, price)
        return replace(result, usage=replace(result.usage, cost_usd=price))


def _fleet(
    root: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    *,
    narrow: bool = False,
    residue: bool = False,
    tail: bool = False,
) -> list[Path]:
    for worker in workers:
        worker.signed = True
    blocks: list[Path] = []
    for i in range(6):
        block = root / str(i)
        blocks.append(block)
        for arm, score in zip(ARMS, (6, 6, 8) if narrow or tail else (4, 6, 6), strict=True):
            folder = block / arm
            folder.mkdir(parents=True)
            start = time.time()

            late = narrow and i == 5 and arm == ARMS[2]

            def factory(
                index: int,
                score: int = score,
                late: bool = late,
                swarm: bool = arm == ARMS[2],
                last: bool = i == 5,
            ) -> fleet_test.NoteChat:
                if residue:
                    chat = SplitChat(8 if swarm and not last else 6, [])
                    if swarm:
                        chat.prices = (0.15, 0.15)
                    return chat
                return fleet_test.NoteChat(-1 if late and index == 0 else score + index, [])

            cfg = FleetConfig(
                tasks=(FleetTask(problem, RepoSource.from_problem(problem), ToyGate()),),
                worker_urls=tuple(w.url for w in workers),
                llm_factory=factory,
                ledger_root=folder / "ledger",
                concurrency=1,
                episodes=1 if residue else 3 if tail else 2,
                # Two $0.02 episodes leave half of the next $0.01 reservation.
                max_budget_usd=0.045 if tail else 0.05 if narrow else 5.0,
                telemetry_db=folder / "telemetry.sqlite",
                status_path=folder / "status.json",
                run_id=f"phase-{i}-{arm}",
                worker_token=WORKER_TOKEN,
                board=fleet_test._board_config(folder) if arm == ARMS[2] else None,
            )
            FleetRunner(cfg).run()
            end = time.time()
            spent = get(folder / "status.json")["summary"]["cost_usd"]
            put(
                folder / "meta.json",
                dict(
                    arm=arm,
                    run_id=cfg.run_id,
                    started_epoch_s=start,
                    finished_epoch_s=end,
                    wall_s=end - start,
                    returncode=0,
                    status="done",
                    base_sha=problem.base_sha,
                    baseline_metric=problem.baseline_metric,
                    per_run_budget_usd=cfg.limits.per_run_budget_usd,
                    max_turns=cfg.limits.max_turns,
                    witness_policy="toy",
                    router_before=dict(requests=0, equiv_cost_usd=0),
                    router_after=dict(requests=2 if residue else 4, equiv_cost_usd=spent),
                ),
            )
    return blocks


@pytest.mark.slow
def test_one_file_cannot_manufacture_win(
    tmp_path: Path, toy_problem: ProblemSpec, toy_workers: list[FakeWorker]
) -> None:
    """Finite property: perturb one field or ordering, then restore before the next edit."""
    for fleet in (False, True):
        roots = (
            _fleet(tmp_path / "real", toy_problem, toy_workers)
            if fleet
            else fixture(tmp_path / "compact", 6, (8, 7, 7))
        )
        direction = "maximize" if fleet else "minimize"
        honest = audit(roots, direction=direction)
        assert inconclusive(honest) and not honest["flags"], honest.get("location")
        assert honest["comparisons"][ARMS[1]]["ties"] == 6
        for arm in ARMS:
            folder = roots[-1] / arm
            for file in ("status.json", "meta.json"):
                path = folder / file
                original = path.read_bytes()
                for key in (
                    "max_turns",
                    "baseline_metric",
                    "witness_policy",
                    "per_run_budget_usd",
                    "base_sha",
                    "run_id",
                    "episodes_target",
                    "returncode",
                    "wall_s",
                    "cost_usd",
                    "best",
                    "promoted",
                    "errors",
                ):
                    row = get(path)
                    fields = row if key in row else row.get("summary", {})
                    if key in fields:
                        fields[key] = 0
                        put(path, row)
                        assert audit(roots, direction=direction)["telemetry_outcome"] != WIN, key
                        path.write_bytes(original)
            if fleet:
                path = folder / "telemetry.sqlite"
                original = path.read_bytes()
                for edit in (
                    "UPDATE events SET event_json=replace(event_json,'submitted','verified') WHERE kind='leg.completed'",
                    "UPDATE events SET seq=1000-seq",
                ):
                    with closing(sqlite3.connect(path)) as db:
                        db.execute(edit)
                        db.commit()
                    assert audit(roots, direction=direction)["verdict"] == "REFUSED"
                    path.write_bytes(original)
            else:
                path = folder / "ledger.jsonl"
                original = path.read_bytes()
                for key, value in [
                    ("metric", 0),
                    ("spent_usd", 0),
                    ("stop_reason", "verified"),
                    ("promoted", True),
                    ("order", None),
                ]:
                    rows: list[Row] = [json.loads(line) for line in original.splitlines()]
                    if key == "order":
                        rows.reverse()
                    else:
                        rows[0]["payload"][key] = value
                    path.write_text("".join(json.dumps(e) + "\n" for e in rows))
                    assert audit(roots, direction=direction)["telemetry_outcome"] != WIN, key
                path.write_bytes(original)


def _events(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _save(path: Path, rows: list[Row]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("cost", [0, 1e-9, 1e-7])
@pytest.mark.parametrize("all_arms", [False, True])
def test_unmetered_spend_quarantines_wins(tmp_path: Path, cost: float, all_arms: bool) -> None:
    roots = fixture(tmp_path, 6)
    arms = ARMS if all_arms else ARMS[2:]
    for root in roots:
        for arm in arms:
            folder = root / arm
            meta = get(folder / "meta.json")
            del meta["router_before"], meta["router_after"]
            put(folder / "meta.json", meta)
            rows = _events(folder / "ledger.jsonl")
            status = get(folder / "status.json")
            for row, leg in zip(rows, status["summary"]["legs"], strict=True):
                row["payload"]["spent_usd"] = leg["spent_usd"] = cost
            _save(folder / "ledger.jsonl", rows)
            status["summary"]["cost_usd"] = 2 * cost
            status["budget"].update(spent_usd=2 * cost, remaining_usd=1 - 2 * cost)
            put(folder / "status.json", status)
    result = check(roots)
    assert inconclusive(result)
    for block in result["blocks"]:
        for name, arm_result in zip(ARMS, block, strict=True):
            assert ("unmetered_spend" in arm_result["flags"]) == (name in arms)


def test_router_spend_mismatch_on_one_control(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6)
    path = roots[0] / ARMS[0] / "meta.json"
    meta = get(path)
    meta["router_after"]["equiv_cost_usd"] = 13
    put(path, meta)
    result = check(roots)
    assert inconclusive(result)
    assert "router_spend_mismatch" in result["blocks"][0][0]["flags"]


@pytest.mark.parametrize("reason", ["max_turns", "rejected"])
@pytest.mark.parametrize("first_cost", [0, 1e-9])
@pytest.mark.parametrize("router_delta", [0.7, None])
def test_unscored_unmetered_leg_quarantines_win(
    tmp_path: Path, reason: str, first_cost: float, router_delta: float | None
) -> None:
    # C burns an unscored first leg (hidden $0.30 booked as 0 or 1e-9) before a $0.40 promotion.
    # Even with a $0.70 router delta (within 2x of booked $0.40), the unmetered leg must quarantine.
    roots = fixture(tmp_path, 6, (7, 7, 6))
    for root in roots:
        folder = root / ARMS[2]
        rows = _events(folder / "ledger.jsonl")
        status = get(folder / "status.json")
        pair = (first_cost, 0.4)
        for i, (row, leg) in enumerate(zip(rows, status["summary"]["legs"], strict=True)):
            row["payload"]["spent_usd"] = leg["spent_usd"] = pair[i]
        rows[0]["payload"].update(stop_reason=reason, metric=None)
        status["summary"]["legs"][0].update(stop_reason=reason, metric=None)
        total = round(sum(pair), 10)
        status["summary"]["cost_usd"] = total
        status["budget"].update(spent_usd=total, remaining_usd=round(1 - total, 10))
        _save(folder / "ledger.jsonl", rows)
        put(folder / "status.json", status)
        meta = get(folder / "meta.json")
        if router_delta is None:
            del meta["router_before"], meta["router_after"]
        else:
            meta["router_after"]["equiv_cost_usd"] = 9 + router_delta
        put(folder / "meta.json", meta)
    result = check(roots)
    assert inconclusive(result)
    assert "unmetered_spend" in result["flags"]
    expected = (
        ["missing_router_spend", "unmetered_spend"] if router_delta is None else ["unmetered_spend"]
    )
    for block in result["blocks"]:
        assert block[2]["flags"] == expected


@pytest.mark.parametrize("cost", [2e-7, 1e-5, 2e-5, 0.1])
@pytest.mark.parametrize("router_delta", [None, 0, 1e-7])
def test_missing_or_frozen_router_spend_quarantines_wins(
    tmp_path: Path, cost: float, router_delta: float | None
) -> None:
    roots = fixture(tmp_path, 6, (7, 7, 6))
    for root in roots:
        folder = root / ARMS[2]
        meta = get(folder / "meta.json")
        if router_delta is None:
            del meta["router_before"], meta["router_after"]
        else:
            meta["router_before"]["equiv_cost_usd"] = 0
            meta["router_after"]["equiv_cost_usd"] = router_delta
        put(folder / "meta.json", meta)
        rows = _events(folder / "ledger.jsonl")
        status = get(folder / "status.json")
        for row, leg in zip(rows, status["summary"]["legs"], strict=True):
            row["payload"]["spent_usd"] = leg["spent_usd"] = cost
        total = round(2 * cost, 12)
        status["summary"]["cost_usd"] = total
        status["budget"].update(spent_usd=total, remaining_usd=round(1 - total, 12))
        _save(folder / "ledger.jsonl", rows)
        put(folder / "status.json", status)
    result = check(roots)
    assert inconclusive(result)
    assert "missing_router_spend" in result["flags"]
    for block in result["blocks"]:
        assert block[2]["flags"] == ["missing_router_spend"]


def _turns(
    roots: list[Path],
    costs: Sequence[float],
    *,
    tail: Row | None = None,
    first: bool = False,
    ids: bool = True,
) -> Row:
    """Give each arm one priced turn per cost (leg n is named n), and maybe a zero-cost third leg."""
    for folder in (root / arm for root in roots for arm in ARMS):
        rows = _events(folder / "ledger.jsonl")
        status = get(folder / "status.json")
        legs = status["summary"]["legs"]
        if tail is not None:
            extra = dict(spent_usd=0.0, stop_reason="no_patch", metric=None, promoted=False)
            extra |= tail
            if "attempt_id" in tail:
                extra.update(attempt_id=status["run_id"] + "-hidden", replicates=0)
            at = 0 if first else 2
            rows.insert(at, dict(ts_ms=rows[0 if first else 1]["ts_ms"], payload=dict(extra)))
            legs.insert(at, extra)
            status["episodes_target"] = status["summary"]["episodes_finished"] = 3
        for i, (row, leg) in enumerate(zip(rows, legs, strict=True)):
            row["payload"]["leg_id"] = leg["leg_id"] = str(i)
        turns = [
            dict(
                kind="llm.turn",
                ts_ms=1050000,
                payload=dict(
                    turn=0,
                    served_model="scripted",
                    provider_model="scripted",
                    cost_source="provider",
                    cost_usd=cost,
                    **({"rollout_id": str(i)} if ids else {}),
                ),
            )
            for i, cost in enumerate(costs)
            if cost >= 0
        ]
        if not ids:
            # Serial compact stream: no rollout IDs for per-leg cost reconciliation.
            status["concurrency"] = 1
            for i, turn in enumerate(turns):
                turn["ts_ms"] = rows[i]["ts_ms"]
            rows = [event for i, leg in enumerate(rows) for event in [*turns[i : i + 1], leg]]
        else:
            rows = turns + rows
        _save(folder / "ledger.jsonl", rows)
        put(folder / "status.json", status)
    return check(roots)


def test_trailing_leg_without_calls_keeps_win(tmp_path: Path) -> None:
    result = _turns(fixture(tmp_path, 6, (7, 7, 6)), (0.1, 0.2), tail={})
    assert outcome(result) == WIN and not result["flags"]


# A negative cost here means that leg has no turn event.
@pytest.mark.parametrize(
    ("costs", "tail", "options"),
    [
        ((0.1, 0.2, 0), {}, {}),
        ((0.1, 0.2, 1e-9), {}, {}),
        ((0.1, 0.2), dict(spent_usd=1e-9), {}),
        *(
            ((0.1, 0.2), dict(stop_reason=reason), {})
            for reason in ("submitted", "rejected", "screen_rejected", "max_turns")
        ),
        ((0.1, 0.2), dict(metric=6), {}),
        ((0.1, 0.2), dict(leg_best=6), {}),
        ((0.1, 0.2), dict(attempt_id="hidden"), {}),
        ((), {}, {}),
        ((-1, 0.2), {}, {}),
        ((0.1, 0.2), {}, dict(ids=False)),
        ((-1, 0.1, 0.2), {}, dict(first=True)),
    ],
)
def test_unmetered_leg_cannot_pose_as_trailing_leg_without_calls(
    tmp_path: Path, costs: tuple[float, ...], tail: Row, options: dict[str, bool]
) -> None:
    result = _turns(fixture(tmp_path, 6, (7, 7, 6)), costs, tail=tail, **options)
    assert inconclusive(result)
    for block in result["blocks"]:
        assert all("unmetered_spend" in arm["flags"] for arm in block)


@pytest.mark.parametrize("ids", [False, True])
def test_turn_costs_cannot_exceed_booked_legs(tmp_path: Path, ids: bool) -> None:
    matched = _turns(fixture(tmp_path / "matched", 6, (7, 7, 6)), (0.1, 0.2), ids=ids)
    assert outcome(matched) == WIN and not matched["flags"]
    double = _turns(fixture(tmp_path / "double", 6, (7, 7, 6)), (0.3, 0.3), ids=ids)
    assert inconclusive(double) and double["flags"] == ["turn_spend_mismatch"]


@pytest.mark.parametrize("tied", [False, True], ids=["winning", "tied"])
@pytest.mark.parametrize("ids", [False, True], ids=["serial", "rollout_ids"])
@pytest.mark.parametrize("costs", [(0.25, 0.05), (0.2, 0.1), (0.05, 0.25)])
def test_turn_costs_cannot_move_between_legs(
    tmp_path: Path, tied: bool, ids: bool, costs: tuple[float, float]
) -> None:
    # Legs book 0.10 then 0.20. Totals agree, but one leg cannot pay for its own turns.
    scores = (6, 6, 6) if tied else (7, 7, 6)
    honest = _turns(fixture(tmp_path / "honest", 6, scores), (0.1, 0.2), ids=ids)
    assert outcome(honest) == (TIE if tied else WIN) and not honest["flags"]
    result = _turns(fixture(tmp_path / "moved", 6, scores), costs, ids=ids)
    assert inconclusive(result) and result["flags"] == ["turn_spend_mismatch"]
    assert all(
        # The other leg is left with spend that its turns do not explain.
        arm["flags"] == ["turn_spend_mismatch"] and arm["model_issues"] == ["unexplained_leg_spend"]
        for block in result["blocks"]
        for arm in block
    )


@pytest.mark.parametrize("tied", [False, True], ids=["winning", "tied"])
@pytest.mark.parametrize("leg_ids", [False, True])
def test_serial_turn_costs_in_one_arm(tmp_path: Path, tied: bool, leg_ids: bool) -> None:
    roots = fixture(tmp_path, 6, (6, 6, 6) if tied else (7, 7, 6))
    _turns(roots, (0.1, 0.2), ids=False)
    if not leg_ids:
        for folder in (root / arm for root in roots for arm in ARMS):
            rows = _events(folder / "ledger.jsonl")
            status = get(folder / "status.json")
            for leg in [row["payload"] for row in rows] + status["summary"]["legs"]:
                leg.pop("leg_id", None)
            _save(folder / "ledger.jsonl", rows)
            put(folder / "status.json", status)
    ledger = roots[-1] / ARMS[2] / "ledger.jsonl"
    rows = _events(ledger)
    # Several turns in one leg add up, and stay within its booked spend.
    rows[0]["payload"]["cost_usd"] = 0.05
    rows.insert(1, dict(rows[0], payload=dict(rows[0]["payload"], turn=1)))
    _save(ledger, rows)
    honest = check(roots)
    assert outcome(honest) == (TIE if tied else WIN) and not honest["flags"]
    rows[1]["payload"]["cost_usd"] = 0.1
    rows[3]["payload"]["cost_usd"] = 0.15
    _save(ledger, rows)
    result = check(roots)
    assert inconclusive(result) and result["flags"] == ["turn_spend_mismatch"]
    assert [arm["flags"] for arm in result["blocks"][-1]] == [[], [], ["turn_spend_mismatch"]]


@pytest.mark.parametrize("tied", [False, True], ids=["winning", "tied"])
@pytest.mark.parametrize("ids", [False, True], ids=["serial", "rollout_ids"])
@pytest.mark.parametrize(
    ("cost", "gap"), [(0.02, True), (0.1999998, True), (0.19999995, False), (0.2, False)]
)
def test_turns_must_explain_leg_spend(
    tmp_path: Path, tied: bool, ids: bool, cost: float, gap: bool
) -> None:
    roots = fixture(tmp_path, 6, (6, 6, 6) if tied else (7, 7, 6))
    honest = _turns(roots, (0.1, 0.2), ids=ids)
    ledger = roots[-1] / ARMS[2] / "ledger.jsonl"
    rows = _events(ledger)
    turn = [row for row in rows if row.get("kind") == "llm.turn"][1]
    turn["payload"]["cost_usd"] = cost
    _save(ledger, rows)
    result = check(roots)
    arm = result["blocks"][-1][2]
    assert not result["flags"] and result["comparisons"] == honest["comparisons"]
    if gap:
        assert inconclusive(result)
        assert arm["model_issues"] == ["unexplained_leg_spend"]
        assert Fraction(arm["unexplained_spend_usd"]) == Fraction("0.2") - Fraction(str(cost))
    else:
        assert outcome(result) == (TIE if tied else WIN)
        assert not arm["model_issues"] and Fraction(arm["unexplained_spend_usd"]) == 0


@pytest.mark.parametrize("tied", [False, True], ids=["winning", "tied"])
@pytest.mark.parametrize("ids", [False, True], ids=["serial", "rollout_ids"])
@pytest.mark.parametrize("other", ["sibling", "unknown", None, 7])
def test_turn_payload_from_another_run(
    tmp_path: Path, tied: bool, ids: bool, other: str | int | None
) -> None:
    roots = fixture(tmp_path, 6, (6, 6, 6) if tied else (7, 7, 6))
    _turns(roots, (0.1, 0.2), ids=ids)
    for folder in (root / arm for root in roots for arm in ARMS):
        rows = _events(folder / "ledger.jsonl")
        for row in rows:
            if row.get("kind") == "llm.turn":
                row["payload"]["run_id"] = get(folder / "meta.json")["run_id"]
        _save(folder / "ledger.jsonl", rows)
    honest = check(roots)
    assert outcome(honest) == (TIE if tied else WIN) and not honest["flags"]
    folder = roots[-1] / ARMS[2]
    rows = _events(folder / "ledger.jsonl")
    turn = next(row for row in rows if row.get("kind") == "llm.turn")
    if other == "sibling":
        other = get(roots[-1] / ARMS[0] / "meta.json")["run_id"]
    turn["payload"]["run_id"] = other
    _save(folder / "ledger.jsonl", rows)
    result = check(roots)
    assert result["verdict"] == "REFUSED"
    assert result["location"] == dict(
        arm=ARMS[2], block=6, file="ledger.jsonl", reason="conflicting_turn_run_id"
    )


@pytest.mark.slow
def test_real_fleet_tail_without_budget_for_a_call(
    tmp_path: Path, toy_problem: ProblemSpec, toy_workers: list[FakeWorker]
) -> None:
    roots = _fleet(tmp_path, toy_problem, toy_workers, tail=True)
    for root in roots:
        for arm in ARMS:
            last = get(root / arm / "status.json")["summary"]["legs"][-1]
            assert (last["stop_reason"], last["spent_usd"]) == ("no_patch", 0)
            assert last["attempt_id"] is None and last["leg_best"] is None
            # Synthetic turn provenance: the current event writer omits it.
            with closing(sqlite3.connect(root / arm / "telemetry.sqlite")) as db:
                for (line,) in db.execute(
                    "SELECT event_json FROM events WHERE kind='llm.turn'"
                ).fetchall():
                    event = json.loads(line)
                    event["payload"].update(served_model="scripted", provider_model="scripted")
                    del event["event_sha256"]
                    event["event_sha256"] = canonical_sha256(event)
                    db.execute(
                        "UPDATE events SET event_json=?,event_sha256=? WHERE seq=?",
                        (canonical_json(event), event["event_sha256"], event["seq"]),
                    )
                db.commit()
    result = audit(roots, direction="maximize")
    assert outcome(result) == WIN and not result["flags"]


def test_nominal_llm_turns_above_cost_eps_quarantine_win(tmp_path: Path) -> None:
    # 150 nominal 1e-9 turns sum to 1.5e-7 > COST_EPS, even with matching router counters.
    roots = fixture(tmp_path, 6, (7, 7, 6))
    folder = roots[0] / ARMS[2]
    ledger = folder / "ledger.jsonl"
    rows = _events(ledger)
    turn_cost = 1e-9
    turns = 150
    leg_cost = round(turns * turn_cost, 12)
    turn_events = [
        dict(
            kind="llm.turn",
            ts_ms=1050000 + t,
            payload=dict(turn=t + 1, prompt_tokens=100, completion_tokens=10, cost_usd=turn_cost),
        )
        for t in range(turns)
    ]
    rows[0]["payload"]["spent_usd"] = leg_cost
    rows[0]["payload"]["stop_reason"] = "max_turns"
    rows[0]["payload"]["metric"] = None
    _save(ledger, [*turn_events, *rows])
    status = get(folder / "status.json")
    status["summary"]["legs"][0].update(spent_usd=leg_cost, stop_reason="max_turns", metric=None)
    total = round(leg_cost + 0.2, 12)
    status["summary"]["cost_usd"] = total
    status["budget"].update(spent_usd=total, remaining_usd=round(1 - total, 12))
    put(folder / "status.json", status)
    result = check(roots)
    assert inconclusive(result)
    assert "unmetered_spend" in result["blocks"][0][2]["flags"]


def test_arm_flags_stay_sorted_with_unequal_infra_errors(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6, failure="infra_error")
    folder = roots[0] / ARMS[0]
    rows = _events(folder / "ledger.jsonl")
    status = get(folder / "status.json")
    rows[0]["payload"]["spent_usd"] = status["summary"]["legs"][0]["spent_usd"] = 0
    status["summary"]["cost_usd"] = 0.2
    status["budget"].update(spent_usd=0.2, remaining_usd=0.8)
    _save(folder / "ledger.jsonl", rows)
    put(folder / "status.json", status)
    result = check(roots)
    assert inconclusive(result)
    arm_flags = result["blocks"][0][0]["flags"]
    assert arm_flags == ["unequal_infra_errors", "unmetered_spend"]
    assert arm_flags == sorted(arm_flags)


def test_primary_endpoint_and_final_gain_both_required(tmp_path: Path) -> None:
    blocks = fixture(tmp_path, 6, (7, 7, 7))
    assert inconclusive(check(blocks[:5]))
    for root in blocks:
        # C achieves exactly the same best earlier, not a win or an exact tie.
        folder = root / ARMS[2]
        path = folder / "ledger.jsonl"
        rows = _events(path)
        rows[0]["payload"], rows[1]["payload"] = rows[1]["payload"], rows[0]["payload"]
        _save(path, rows)
        status = get(folder / "status.json")
        status["summary"]["legs"].reverse()
        put(folder / "status.json", status)
    result = check(blocks)
    assert inconclusive(result)
    assert result["comparisons"][ARMS[0]]["sign_flip_p"] == "1/64"
    assert not result["comparisons"][ARMS[0]]["significant"]
    five = check(fixture(tmp_path / "five", 5))["comparisons"][ARMS[0]]
    assert five["sign_flip_p"] == "1/32" and not five["significant"]


def test_moved_spend_and_missing_second_sources(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6, (7, 7, 6))
    for root in roots:
        folder = root / ARMS[2]
        ledger = folder / "ledger.jsonl"
        rows = _events(ledger)
        rows[0]["payload"], rows[1]["payload"] = rows[1]["payload"], rows[0]["payload"]
        rows[0]["payload"]["spent_usd"] = 0.49
        rows[1]["payload"]["spent_usd"] = 0.01
        _save(ledger, rows)
        status = get(folder / "status.json")
        status["budget"].update(spent_usd=0.5, remaining_usd=0.5)
        status["summary"].update(cost_usd=0.5, legs=[row["payload"] for row in rows])
        put(folder / "status.json", status)
    # 7.96 loses to 7.9, moving the same 0.50 spend gives 6.04 instead.
    honest = check(roots)
    assert inconclusive(honest) and honest["comparisons"][ARMS[0]]["losses"] == 6
    for root in roots:
        ledger = root / ARMS[2] / "ledger.jsonl"
        rows = _events(ledger)
        rows[0]["payload"]["spent_usd"] = 0.01
        rows[1]["payload"]["spent_usd"] = 0.49
        _save(ledger, rows)
    assert check(roots)["verdict"] == "REFUSED"
    for root in roots:
        path = root / ARMS[2] / "status.json"
        s = get(path)
        del s["summary"]["legs"]
        put(path, s)
    result = check(roots)
    assert inconclusive(result) and result["flags"] == ["unreconciled_legs"]
    assert result["blocks"][0][2]["aupc"] == "151/25"
    roots = fixture(tmp_path / "missing", 6, report=True)
    path = roots[0] / ARMS[2] / "status.json"
    s = get(path)
    s["problem_id"] = "p"
    s["summary"] = {"episodes_finished": 2}
    put(path, s)
    assert check(roots)["flags"] == ["unreconciled_summary"]


def test_unpromoted_pass_and_copied_rows(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6, (7, 7, 7))
    for root in roots:
        folder = root / ARMS[2]
        ledger = folder / "ledger.jsonl"
        rows = _events(ledger)
        rows[0]["payload"].update(
            stop_reason="verified", evidence_level=4, security_acceptance=True
        )
        _save(ledger, rows)
        s = get(folder / "status.json")
        s["summary"]["legs"][0]["stop_reason"] = "verified"
        put(folder / "status.json", s)
    _record_turns(roots)
    result = check(roots, target="2")
    assert outcome(result) == TIE
    c = result["blocks"][0][2]
    assert (
        c["unverified_passes"] == 2
        and c["best_unverified_s"] == "7"
        and c["episodes_to_target"] is None
    )
    roots = fixture(tmp_path / "copies", 6)
    (roots[1] / ARMS[2] / "ledger.jsonl").write_bytes(
        (roots[0] / ARMS[2] / "ledger.jsonl").read_bytes()
    )
    assert check(roots)["verdict"] == "REFUSED"


@pytest.mark.parametrize("sqlite", [False, True])
def test_time_reversal(tmp_path: Path, sqlite: bool) -> None:
    roots = fixture(tmp_path)
    folder = roots[0] / ARMS[0]
    path = folder / "ledger.jsonl"
    rows = _events(path)
    rows[0]["ts_ms"], rows[1]["ts_ms"] = rows[1]["ts_ms"], rows[0]["ts_ms"]
    if sqlite:
        path.unlink()
        with closing(sqlite3.connect(folder / "telemetry.sqlite")) as db:
            db.execute("CREATE TABLE events(run_id,seq,kind,event_json)")
            for i, row in enumerate(rows, 1):
                db.execute(
                    "INSERT INTO events VALUES (?,?,?,?)",
                    (get(folder / "meta.json")["run_id"], i, "leg.completed", json.dumps(row)),
                )
            db.commit()
    else:
        _save(path, rows)
    result = check(roots)
    assert inconclusive(result) and "clock_step_back" in result["flags"]


@pytest.mark.parametrize(
    ("key", "one", "other"),
    [
        ("problem_digest", "b" * 64, "a" * 64),
        ("witness_concurrency", 1, 2),
        ("served_model", "first", "second"),
    ],
)
def test_recorded_extra_conditions(tmp_path: Path, key: str, one: Any, other: Any) -> None:
    roots = fixture(tmp_path, 6)
    for i, arm in enumerate(ARMS):
        path = roots[0] / arm / "meta.json"
        put(path, {**get(path), key: one if i == 0 else other})
        if i == 0:
            assert "missing_conditions" in check(roots)["flags"]
    result = check(roots)
    assert result["verdict"] == "REFUSED" and result["conditions"][key] == "mismatch"
    if key == "served_model":
        assert (
            result["blocks"][0][0]["served_model_sha256"]
            != result["blocks"][0][1]["served_model_sha256"]
        )
        assert "first" not in json.dumps(result)


@pytest.mark.parametrize(
    ("field", "value", "flag"),
    [
        ("stop_reason", "unexpected", "nonstandard_stop"),
        ("witness_admission", {"queue_wait_ms": 1000}, "witness_contention"),
        ("board", {"reads": 0}, "incomplete_board_telemetry"),
        ("phase", "warning", "lifecycle_warning"),
        ("attempt_id", "missing", "missing_oracle"),
        ("evidence_level", 2, "insufficient_oracle_evidence"),
    ],
)
def test_quarantine(tmp_path: Path, field: str, value: Any, flag: str) -> None:
    roots = fixture(tmp_path, 6)
    folder = roots[0] / ARMS[0]
    path = folder / "ledger.jsonl"
    rows = _events(path)
    s = get(folder / "status.json")
    if field in ("stop_reason", "witness_admission"):
        s["summary"][field] = value
    elif field in ("board", "phase"):
        if field == "board":
            s["board"] = value
        rows.append(
            dict(
                kind="board.read" if field == "board" else "run.lifecycle",
                ts_ms=1120000,
                payload={field: value},
            )
        )
    else:
        rows[1]["payload"][field] = value
    put(folder / "status.json", s)
    _save(path, rows)
    result = check(roots)
    assert inconclusive(result) and flag in result["flags"]
    assert flag in result["blocks"][0][0]["flags"]


def test_rounding_unknown_billing_and_exhaustion(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6)
    for root in roots:
        for arm in ARMS:
            path = root / arm / "status.json"
            s = get(path)
            s["summary"].update(cost_usd=0.30000001, stop_reason="cluster budget exhausted")
            s["episodes_target"] = 3
            s["budget"].update(cap_usd=0.3, spent_usd=0.29999999, remaining_usd=0.00000001)
            if arm == ARMS[2]:
                # C promotes before spending the last dollar, unlike A and B.
                ledger = path.with_name("ledger.jsonl")
                rows = _events(ledger)
                rows[0]["payload"], rows[1]["payload"] = rows[1]["payload"], rows[0]["payload"]
                _save(ledger, rows)
                s["summary"]["legs"].reverse()
            put(path, s)
    _record_turns(roots)
    assert outcome(check(roots)) == WIN
    assert not check(roots)["flags"]
    roots = fixture(tmp_path / "billing", 6)
    path = roots[0] / ARMS[0] / "status.json"
    s = get(path)
    s["budget"].update(spent_usd=0.31, remaining_usd=0.69)
    put(path, s)
    result = check(roots)
    assert inconclusive(result) and result["flags"] == ["unattributed_spend"]
    s["budget"].update(spent_usd=0.29, remaining_usd=0.71)
    put(path, s)
    assert check(roots)["verdict"] == "REFUSED"


def test_descriptive_differences_and_partial_claims(tmp_path: Path) -> None:
    roots = fixture(tmp_path, report=True)
    result = check(roots)
    assert inconclusive(result)
    c = result["blocks"][0][2]
    assert (c["speedup_x"], c["delta_s"], c["delta_s_per_equiv_usd"]) == ("2", "5", "20")
    assert c["against"][ARMS[0]]["speedup_x"] == "8/5"
    assert c["against"][ARMS[1]]["delta_s_per_equiv_usd"] == "8"
    emit(tmp_path / "out", result)
    assert "mean best gain 3" in (tmp_path / "out/audit.md").read_text()
    (roots[0] / ARMS[1] / "ledger.jsonl").unlink()
    partial = check(roots)
    assert inconclusive(partial)
    assert any(x.endswith(".best_verified_s") for x in partial["report_disagreements"])
    (roots[0] / "report.json").unlink()
    path = roots[0] / ARMS[2] / "meta.json"
    m = get(path)
    # A frozen router counter leaves the ratio undefined and quarantines the arm.
    m["router_after"] = m["router_before"]
    put(path, m)
    c = check(roots)["blocks"][0][2]
    assert "missing_router_spend" in c["flags"]
    assert (
        c["delta_s_per_equiv_usd"] is None
        and c["unavailable"]["delta_s_per_equiv_usd"] == "zero denominator"
    )


@pytest.mark.parametrize(
    "case",
    [
        "budget_remaining",
        "errors",
        "direction",
        "board_posts",
        "total_cap",
        "per_run",
        "cluster",
        "finished",
        "attempt_id",
        "leg_id",
        "frontier_attempt",
        "outside",
        "baseline",
        "report_rounding",
        "report_win",
        "report_tie",
        "summary_leg",
    ],
)
def test_reconciliation_guards(tmp_path: Path, case: str) -> None:
    roots = fixture(
        tmp_path,
        report=case.startswith("report"),
        scores=(6, 6, 6) if case == "report_win" else (8, 7, 5),
    )
    folder = roots[0] / ARMS[0]
    path = folder / "status.json"
    s = get(path)
    ledger = folder / "ledger.jsonl"
    rows = _events(ledger)
    if case == "budget_remaining":
        s["budget"]["remaining_usd"] = 0.5
    elif case == "errors":
        s["summary"]["errors"] = 1
    elif case == "direction":
        s["direction"] = "maximize"
    elif case == "board_posts":
        s["board"] = dict(findings=1, failures=0, milestones=0)
    elif case == "total_cap":
        s["budget"].update(cap_usd=0.29, remaining_usd=0)
    elif case == "per_run":
        s["per_run_budget_usd"] = 0.19
    elif case == "cluster":
        s["cluster_state"] = dict(frontier=[dict(problem_id="p", best_metric=6)])
    elif case == "finished":
        rows.append(
            dict(kind="run.lifecycle", ts_ms=1120000, payload=dict(phase="finished", summary={}))
        )
    elif case in ("attempt_id", "leg_id"):
        for row in rows:
            row["payload"][case] = "duplicate"
        if case == "leg_id":
            for leg in s["summary"]["legs"]:
                leg["leg_id"] = "duplicate"
    elif case == "frontier_attempt":
        rows.append(
            dict(
                kind="frontier.update",
                ts_ms=1120000,
                payload=dict(best_attempt_id="other", best_metric=8),
            )
        )
    elif case == "outside":
        rows[0]["ts_ms"] = 900000
    elif case == "baseline":
        s["baseline_metric"] = 8
    elif case == "summary_leg":
        s["summary"]["legs"][0]["spent_usd"] = 0.01
    else:
        report = get(roots[0] / "report.json")
        if case == "report_rounding":
            report["arms"][0]["speedup_x"] += 0.001
        else:
            report["verdict"] = "SWARM_WINS" if case == "report_win" else "TIE"
        put(roots[0] / "report.json", report)
    _save(ledger, rows)
    put(path, s)
    assert check(roots, allow_unmatched=True)["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    "field", ["base_sha", "baseline_metric", "per_run_budget_usd", "max_turns", "witness_policy"]
)
def test_required_fields_from_meta(tmp_path: Path, field: str) -> None:
    roots = fixture(tmp_path, 6)
    for root in roots:
        for arm in ARMS:
            path = root / arm / "status.json"
            s = get(path)
            m = get(path.with_name("meta.json"))
            m[field] = s.pop(field)
            put(path, s)
            put(path.with_name("meta.json"), m)
    _record_turns(roots)
    assert outcome(check(roots)) == WIN
    meta = roots[0] / ARMS[1] / "meta.json"
    m = get(meta)
    del m[field]
    put(meta, m)
    result = check(roots)
    assert inconclusive(result) and result["conditions"][field] == "not recorded"


def test_oracle_median_and_level(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6)
    folder = roots[0] / ARMS[0]
    ledger = folder / "ledger.jsonl"
    rows = _events(ledger)
    rows[1]["payload"].update(stop_reason="submitted", attempt_id="a", leg_best=8, replicates=1)
    oracle = dict(
        attempt_id="a",
        verdict="pass",
        promoted=True,
        median=8,
        metric_value=8,
        evidence_level=4,
        security_acceptance=True,
        replicates=1,
    )
    rows.insert(1, dict(kind="oracle.verdict", ts_ms=1100000, payload=oracle))
    s = get(folder / "status.json")
    s["summary"]["legs"][1]["stop_reason"] = "submitted"
    put(folder / "status.json", s)
    _save(ledger, rows)
    _record_turns(roots)
    assert outcome(check(roots)) == WIN
    oracle["evidence_level"] = 2
    _save(ledger, rows)
    result = check(roots)
    assert inconclusive(result) and "insufficient_oracle_evidence" in result["flags"]
    # A verdict event always records both fields, so one without them is damaged.
    for field in ("evidence_level", "security_acceptance"):
        kept = oracle.pop(field)
        _save(ledger, rows)
        assert check(roots)["verdict"] == "REFUSED"
        oracle[field] = kept
    oracle.update(evidence_level=4, median=4)
    _save(ledger, rows)
    assert check(roots)["verdict"] == "REFUSED"


def test_run_identity_and_per_leg_evidence(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6)
    folder = roots[1] / ARMS[1]
    path = folder / "status.json"
    status = get(path)
    del status["summary"]["legs"][0]["spent_usd"]
    put(path, status)
    result = check(roots)
    assert inconclusive(result) and "unreconciled_legs" in result["flags"]
    for filename in ("status.json", "meta.json"):
        original = get(roots[0] / ARMS[1] / filename)
        path = folder / filename
        put(path, {**get(path), "run_id": original["run_id"]})
    assert check(roots)["verdict"] == "REFUSED"


def _swap_fleet_events(path: Path, whole: bool) -> None:
    """Move payloads, not timestamps, and refresh both event hashes."""
    with closing(sqlite3.connect(path)) as db:
        events: list[Row] = [
            json.loads(line) for (line,) in db.execute("SELECT event_json FROM events ORDER BY seq")
        ]
        kinds = {"leg.completed"}
        if whole:
            kinds.update(("oracle.verdict", "frontier.update"))
        slots = [e for e in events if e["kind"] in kinds]
        assert [e["kind"] for e in slots] == (
            [
                "oracle.verdict",
                "leg.completed",
                "oracle.verdict",
                "frontier.update",
                "leg.completed",
            ]
            if whole
            else ["leg.completed", "leg.completed"]
        )
        pivot = 2 if whole else 1
        moved = [(e["kind"], e["payload"]) for e in slots[pivot:] + slots[:pivot]]
        for e, (kind, payload) in zip(slots, moved, strict=True):
            e.update(kind=kind, payload=payload)
            del e["event_sha256"]
            e["event_sha256"] = canonical_sha256(e)
            db.execute(
                "UPDATE events SET kind=?,event_json=?,event_sha256=? WHERE seq=?",
                (kind, canonical_json(e), e["event_sha256"], e["seq"]),
            )
        db.commit()


@pytest.mark.slow
def test_one_file_narrow_fleet_loss(
    tmp_path: Path, toy_problem: ProblemSpec, toy_workers: list[FakeWorker]
) -> None:
    roots = _fleet(tmp_path / "narrow", toy_problem, toy_workers, narrow=True)
    honest = audit(roots, direction="maximize")
    assert inconclusive(honest) and not honest["flags"]
    assert honest["comparisons"][ARMS[0]]["sign_flip_p"] == "7/64"
    folder = roots[-1] / ARMS[2]
    db = folder / "telemetry.sqlite"
    original = db.read_bytes()
    for whole in (False, True):
        _swap_fleet_events(db, whole)
        result = audit(roots, direction="maximize")
        assert result["verdict"] == "REFUSED"
        if whole:
            assert any(k.endswith(".legs.order") for k in result["errors"])
        else:
            assert result["location"]["file"] == "telemetry.sqlite"
        db.write_bytes(original)
    path = folder / "status.json"
    initial = path.read_bytes()
    for edit in ("cost_only", "exhausted", "order"):
        status = get(path)
        summary = status["summary"]
        if edit == "cost_only":
            summary["legs"] = [dict(spent_usd=x["spent_usd"]) for x in summary["legs"]]
        elif edit == "exhausted":
            summary["stop_reason"] = "cluster budget exhausted"
        else:
            summary["legs"].reverse()
        put(path, status)
        assert audit(roots, direction="maximize")["verdict"] == "REFUSED"
        path.write_bytes(initial)


def _narrow(tmp_path: Path) -> list[Path]:
    # C's first promotion is poor on the final block. Changing it to 6.95
    # would turn a one-sided p of 1/32 into 1/64 without changing the best.
    roots = fixture(tmp_path, 6, (7, 7, 5))
    folder = roots[-1] / ARMS[2]
    ledger = folder / "ledger.jsonl"
    rows = _events(ledger)
    rows[0]["payload"].update(spent_usd=0.2, stop_reason="verified", metric=9.9, promoted=True)
    rows[0]["payload"].update(evidence_level=4, security_acceptance=True)
    rows[1]["payload"].update(spent_usd=0.5, metric=6.9)
    _save(ledger, rows)
    s = get(folder / "status.json")
    s["summary"].update(
        best={"p": 6.9}, promoted=2, cost_usd=0.7, legs=[e["payload"] for e in rows]
    )
    s["budget"].update(spent_usd=0.7, remaining_usd=0.3)
    put(folder / "status.json", s)
    return roots


@pytest.mark.parametrize(
    "mirror", ["full", "cost", "cost_stop", "no_metric", "no_promotion", "no_stop"]
)
def test_one_file_narrow_compact_loss(tmp_path: Path, mirror: str) -> None:
    roots = _narrow(tmp_path)
    honest = check(roots)
    assert inconclusive(honest) and honest["comparisons"][ARMS[0]]["sign_flip_p"] == "1/32"
    folder = roots[-1] / ARMS[2]
    path = folder / "status.json"
    s = get(path)
    for leg in s["summary"]["legs"]:
        for key in {
            "full": (),
            "cost": ("stop_reason", "metric", "promoted"),
            "cost_stop": ("metric", "promoted"),
            "no_metric": ("metric",),
            "no_promotion": ("promoted",),
            "no_stop": ("stop_reason",),
        }[mirror]:
            del leg[key]
    put(path, s)
    if mirror != "full":
        assert "unreconciled_legs" in check(roots)["flags"]
    path = folder / "ledger.jsonl"
    original = path.read_bytes()
    for edit in ("metric", "swap", "reverse", "stop"):
        rows = _events(path)
        if edit == "metric":
            rows[0]["payload"]["metric"] = 6.95
        elif edit == "swap":
            rows[0]["payload"], rows[1]["payload"] = rows[1]["payload"], rows[0]["payload"]
        elif edit == "reverse":
            rows.reverse()
        else:
            rows[0]["payload"]["stop_reason"] = "rejected"
        _save(path, rows)
        result = check(roots)
        assert result["telemetry_outcome"] != WIN
        if edit == "metric" and mirror in ("cost", "cost_stop"):
            assert inconclusive(result) and "unreconciled_legs" in result["flags"]
        path.write_bytes(original)


@pytest.mark.parametrize("concurrency", [1, 3])
def test_leg_id_order(tmp_path: Path, concurrency: int) -> None:
    roots = fixture(tmp_path, 6)
    folder = roots[-1] / ARMS[2]
    s = get(folder / "status.json")
    rows = _events(folder / "ledger.jsonl")
    for i, row in enumerate(rows):
        row["payload"]["leg_id"] = str(i)
    _save(folder / "ledger.jsonl", rows)
    s["concurrency"] = concurrency
    put(folder / "status.json", s)
    _record_turns(roots)
    assert outcome(check(roots)) == WIN
    s["summary"]["legs"] = [row["payload"] for row in reversed(rows)]
    put(folder / "status.json", s)
    result = check(roots)
    if concurrency == 1:
        assert result["verdict"] == "REFUSED"
    else:
        assert inconclusive(result) and "unreconciled_leg_order" in result["flags"]


def test_one_file_stopped_early(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6)
    folder = roots[-1] / ARMS[2]
    ledger = folder / "ledger.jsonl"
    rows = _events(ledger)[1:]
    _save(ledger, rows)
    path = folder / "status.json"
    s = get(path)
    s["summary"].update(
        episodes_finished=1,
        legs=[rows[0]["payload"]],
        cost_usd=0.2,
        stop_reason="too many consecutive errors",
    )
    s["budget"].update(spent_usd=0.2, remaining_usd=0.8)
    for stop in ("too many consecutive errors", "cluster budget exhausted", None):
        s["summary"]["stop_reason"] = stop
        put(path, s)
        result = check(roots)
        assert inconclusive(result) and "incomplete_telemetry" in result["flags"]


@pytest.mark.parametrize(
    ("stop", "target", "finished"),
    [
        ("episodes complete", 3, 2),
        ("cluster budget exhausted", 1, 2),
        ("cluster budget exhausted", 3, 3),
    ],
)
def test_exhaustion_needs_counts_and_reason(
    tmp_path: Path, stop: str, target: int, finished: int
) -> None:
    roots = fixture(tmp_path)
    path = roots[0] / ARMS[0] / "status.json"
    s = get(path)
    s["budget"].update(cap_usd=0.3, remaining_usd=0)
    s["episodes_target"] = target
    s["summary"].update(stop_reason=stop, episodes_finished=finished)
    put(path, s)
    result = check(roots, allow_unmatched=True)
    assert "incomplete_telemetry" in result["blocks"][0][0]["flags"]


@pytest.mark.parametrize("key", ["best", "cost_usd", "promoted"])
def test_one_missing_total(tmp_path: Path, key: str) -> None:
    roots = fixture(tmp_path, 6)
    path = roots[0] / ARMS[0] / "status.json"
    s = get(path)
    s["problem_id"] = "p"
    del s["summary"][key]
    put(path, s)
    result = check(roots)
    assert inconclusive(result) and "unreconciled_summary" in result["flags"]


def test_verified_control_holds_baseline(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6)
    for root in roots:
        folder = root / ARMS[0]
        path = folder / "ledger.jsonl"
        rows = _events(path)
        rows[1]["payload"].update(metric=11, promoted=False)
        _save(path, rows)
        s = get(folder / "status.json")
        s["summary"].update(best={"p": 10}, promoted=0, legs=[e["payload"] for e in rows])
        put(folder / "status.json", s)
    _record_turns(roots)
    result = check(roots)
    assert outcome(result) == WIN
    a = result["blocks"][0][0]
    assert a["best_unverified_s"] == 10 and a["aupc"] == "10" and a["episodes_to_target"] is None


def test_caps_and_exact_area_with_float_residue(tmp_path: Path) -> None:
    roots = fixture(tmp_path)
    for arm in ARMS:
        folder = roots[0] / arm
        rows = _events(folder / "ledger.jsonl")
        rows[0]["payload"]["spent_usd"] = 0.1 + 0.2
        rows[1]["payload"]["spent_usd"] = 0.7 + 1e-9
        _save(folder / "ledger.jsonl", rows)
        s = get(folder / "status.json")
        s["per_run_budget_usd"] = 0.7
        s["budget"].update(spent_usd=1, remaining_usd=0)
        s["summary"].update(legs=[e["payload"] for e in rows], cost_usd=1)
        put(folder / "status.json", s)
    result = check(roots)
    assert inconclusive(result) and not result["flags"]
    assert result["blocks"][0][2]["aupc"] == "10"
    path = roots[0] / ARMS[0] / "status.json"
    s = get(path)
    s["summary"]["cost_usd"] = 1.00001
    put(path, s)
    assert check(roots)["verdict"] == "REFUSED"


def test_cost_rounding_needs_independent_mirror(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6, report=True)
    report = roots[0] / "report.json"
    body = get(report)
    curve = body["arms"][0]["curve"]
    curve[1]["cum_list_usd"] = 0.30001
    put(report, body)
    _record_turns(roots)
    assert outcome(check(roots)) == WIN
    path = roots[0] / ARMS[0] / "status.json"
    s = get(path)
    del s["summary"]["legs"]
    put(path, s)
    assert check(roots)["verdict"] == "REFUSED"
    curve[1]["cum_list_usd"] = 0.1 + 0.2
    put(report, body)
    assert outcome(check(roots)) == WIN
    body["verdict"] = "TIE"
    put(report, body)
    assert "1.report.verdict" in check(roots)["report_disagreements"]


def test_total_wait_and_model_set(tmp_path: Path) -> None:
    roots = fixture(tmp_path)
    path = roots[0] / ARMS[0] / "ledger.jsonl"
    rows = _events(path)
    for i in range(2):
        rows[i]["payload"].update(queue_wait_ms=500, served_model=f"model-{i}")
    _save(path, rows)
    result = check(roots)
    assert "witness_contention" in result["flags"]
    assert len(result["blocks"][0][0]["served_model_sha256"]) == 2
    rows[0]["payload"]["queue_wait_ms"] = -1
    _save(path, rows)
    assert check(roots)["verdict"] == "REFUSED"


def test_directional_descriptions_and_markdown(tmp_path: Path) -> None:
    roots = fixture(tmp_path, scores=(12, 13, 15))
    path = roots[0] / ARMS[2] / "meta.json"
    m = get(path)
    m["router_after"]["equiv_cost_usd"] = 9.5
    put(path, m)
    result = audit(roots, direction="maximize")
    assert result["conditions"]["evidence_floor"] == "not recorded"
    c = result["blocks"][0][2]
    assert c["delta_s"] == "5" and c["speedup_x"] == "3/2"
    assert c["against"][ARMS[0]]["delta_s_per_equiv_usd"] == "6"
    emit(tmp_path / "out", result)
    assert "1 wins, 0 losses" in (tmp_path / "out/audit.md").read_text()
    roots = fixture(tmp_path / "failure", failure="infra_error")
    assert "unequal_infra_errors" in check(roots)["blocks"][0][0]["flags"]


def test_time_shifted_copy(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6)
    for arm in ARMS:
        rows = _events(roots[0] / arm / "ledger.jsonl")
        for row in rows:
            row["ts_ms"] -= 1000
            row["payload"]["note"] = "ignored"
        _save(roots[1] / arm / "ledger.jsonl", rows)
    result = check(roots)
    assert inconclusive(result) and "possible_copied_block" in result["flags"]


def test_same_timestamp_and_status_aliases(tmp_path: Path) -> None:
    roots = fixture(tmp_path)
    path = roots[0] / ARMS[0] / "ledger.jsonl"
    rows = _events(path)
    rows[1]["ts_ms"] = rows[0]["ts_ms"]
    _save(path, rows)
    path = path.with_name("status.json")
    s = get(path)
    for leg in s["summary"]["legs"]:
        leg["leg_best"] = leg.pop("metric")
        leg["improved"] = leg.pop("promoted")
    put(path, s)
    result = check(roots)
    assert inconclusive(result) and not result["flags"]
    s["summary"]["legs"][1]["leg_best"] = 1
    put(path, s)
    assert check(roots)["verdict"] == "REFUSED"
    path.write_bytes(b"bad")
    assert check(roots)["location"] == dict(block=1, arm=ARMS[0], file="status.json")


def test_floor_and_more_reads_than_notes(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6)
    for root in roots:
        for name in ARMS:
            path = root / name / "status.json"
            s = get(path)
            s["problem_digest"] = "c" * 64
            if name == ARMS[2]:
                s.update(board=dict(reads=3), evidence_floor="limited")
            put(path, s)
    _record_turns(roots)
    assert outcome(check(roots)) == WIN


def test_oracle_must_precede_its_own_leg(tmp_path: Path) -> None:
    roots = fixture(tmp_path)
    folder = roots[0] / ARMS[0]
    path = folder / "ledger.jsonl"
    rows = _events(path)
    rows[1]["payload"].update(attempt_id="a", stop_reason="submitted", replicates=1, leg_best=8)
    rows.append(
        dict(
            kind="oracle.verdict",
            ts_ms=1120000,
            payload=dict(
                attempt_id="a",
                verdict="pass",
                metric_value=8,
                median=8,
                promoted=True,
                security_acceptance=True,
                evidence_level=4,
                replicates=1,
            ),
        )
    )
    s = get(folder / "status.json")
    s["summary"]["legs"][1]["stop_reason"] = "submitted"
    put(folder / "status.json", s)
    _save(path, rows)
    result = check(roots)
    assert result["verdict"] == "REFUSED" and result["location"]["file"] == "ledger.jsonl"
    rows[1], rows[2] = rows[2], rows[1]
    _save(path, rows)
    assert not check(roots)["flags"]


def _five_wins(result: Row) -> None:
    assert inconclusive(result) and not result["flags"]
    for t in result["comparisons"].values():
        assert (t["wins"], t["losses"], t["ties"]) == (5, 0, 1)
        assert t["sign_flip_p"] == t["sign_p"] == "1/32"
        assert t["u"] == "33" and t["dominance"] == "11/12" and t["mann_whitney_p"] == "1/132"


@pytest.mark.slow
def test_real_fleet_float_residue(
    tmp_path: Path, toy_problem: ProblemSpec, toy_workers: list[FakeWorker]
) -> None:
    roots = _fleet(tmp_path, toy_problem, toy_workers, residue=True)
    result = audit(roots, direction="maximize")
    a, _, c = result["blocks"][-1]
    assert a["spend_usd"] != c["spend_usd"] and a["aupc"] != c["aupc"]
    assert c["aupc_radius"] == "1/10000000"
    _five_wins(result)


def test_cost_nudge_cannot_break_sixth_tie(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6, (7, 7, 5), report=True)
    folder = roots[-1] / ARMS[2]
    path = folder / "ledger.jsonl"
    rows = _events(path)
    rows[1]["payload"]["metric"] = 7
    status = get(folder / "status.json")
    status["summary"]["best"] = {"p": 7}
    del status["summary"]["legs"]
    put(folder / "status.json", status)
    report = get(folder.parent / "report.json")
    report["verdict"] = "TIE"
    claim = report["arms"][2]
    claim.update(
        best_verified_s=7, improvement_s=3, speedup_x=round(10 / 7, 4), delta_s_per_equiv_usd=12
    )
    claim["curve"][1].update(metric=7, best_so_far=7)
    put(folder.parent / "report.json", report)
    for cost in (0.1, 0.09999995, 0.09999991, 0.1000001):
        rows[0]["payload"]["spent_usd"] = cost
        _save(path, rows)
        _five_wins(check(roots))
    rows[0]["payload"]["spent_usd"] = 0.0999998
    _save(path, rows)
    assert check(roots)["verdict"] == "REFUSED"


def test_one_leg_ties_and_margin_boundary(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6, (7, 7, 7))
    for root in roots:
        for arm in ARMS:
            folder = root / arm
            ledger = folder / "ledger.jsonl"
            rows = _events(ledger)[1:]
            cost = 0.3000002 if arm == ARMS[2] else 0.3
            rows[0]["payload"]["spent_usd"] = cost
            _save(ledger, rows)
            status = get(folder / "status.json")
            status["episodes_target"] = 1
            status["summary"].update(episodes_finished=1, cost_usd=cost, legs=[rows[0]["payload"]])
            status["budget"].update(spent_usd=cost, remaining_usd=1 - cost)
            put(folder / "status.json", status)
    _record_turns(roots)
    result = check(roots)
    assert outcome(result) == TIE and not result["flags"]
    t = result["comparisons"][ARMS[0]]
    assert (
        t["ties"] == 6
        and t["dominance"] == "1/2"
        and t["sign_flip_p"] == t["mann_whitney_p"] == "1"
    )
    # Two radii meet at exactly 2e-7 here. One more nanodollar is a loss.
    path = roots[-1] / ARMS[2] / "ledger.jsonl"
    rows = _events(path)
    rows[-1]["payload"]["spent_usd"] = 0.300000201
    _save(path, rows)
    status = get(path.with_name("status.json"))
    status["summary"]["legs"] = [rows[-1]["payload"]]
    put(path.with_name("status.json"), status)
    result = check(roots)
    assert inconclusive(result) and result["comparisons"][ARMS[0]]["losses"] == 1


def test_no_verified_control_in_one_block(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6)
    folder = roots[-1] / ARMS[0]
    path = folder / "ledger.jsonl"
    rows = _events(path)
    rows[1]["payload"].update(metric=None, stop_reason="rejected", promoted=False)
    _save(path, rows)
    s = get(folder / "status.json")
    s["summary"].update(best={"p": 10}, promoted=0, legs=[row["payload"] for row in rows])
    put(folder / "status.json", s)
    result = check(roots)
    assert inconclusive(result) and result["flags"] == ["no_score"]
    assert result["blocks"][-1][0]["best_unverified_s"] is None
    del rows[1]["payload"]["metric"]
    _save(path, rows)
    refused = check(roots)
    assert refused["verdict"] == "REFUSED" and refused["location"]["field"] == "metric"


@pytest.mark.parametrize("change", ["metric", "spent_usd"])
def test_equal_intervals_distinct_histories(tmp_path: Path, change: str) -> None:
    roots = fixture(tmp_path, 6)
    for i, root in enumerate(roots):
        for arm in ARMS:
            folder = root / arm
            rows = _events(folder / "ledger.jsonl")
            rows[0]["ts_ms"] = rows[1]["ts_ms"] - 60000
            s = get(folder / "status.json")
            if arm == ARMS[0]:
                if change == "metric":
                    rows[1]["payload"]["metric"] = 8 + i / 100
                    s["summary"]["best"] = {"p": 8 + i / 100}
                else:
                    rows[0]["payload"]["spent_usd"] = 0.1 + i / 100
                    rows[1]["payload"]["spent_usd"] = 0.2 - i / 100
                s["summary"]["legs"] = [row["payload"] for row in rows]
                put(folder / "status.json", s)
            _save(folder / "ledger.jsonl", rows)
    _record_turns(roots)
    assert outcome(check(roots)) == WIN


def test_negative_speedup_unavailable() -> None:
    data = verifier._differences(-2, -1, 1, False)
    assert data["delta_s"] == -1 and data["speedup_x"] is None
    assert data["unavailable"]["speedup_x"] == "negative score or reference"


@pytest.mark.parametrize("budget_short", [False, True])
def test_both_spend_readings_must_reach_cap(tmp_path: Path, budget_short: bool) -> None:
    roots = fixture(tmp_path)
    folder = roots[0] / ARMS[0]
    path = folder / "status.json"
    status = get(path)
    # Readings agree to 1e-7 but straddle the exhaustion cutoff.
    status["episodes_target"] = 3
    status["summary"]["stop_reason"] = "cluster budget exhausted"
    if budget_short:
        status["budget"].update(cap_usd=0.30000008, spent_usd=0.29999995, remaining_usd=0.00000013)
    else:
        status["budget"].update(cap_usd=0.30000013, spent_usd=0.30000005, remaining_usd=0.00000008)
    put(path, status)
    result = check(roots, allow_unmatched=True)
    assert "incomplete_telemetry" in result["blocks"][0][0]["flags"]


def test_nontransitive_intervals_and_close_flip_sums() -> None:
    # [0,2] overlaps [2,4], which overlaps [4,6], but the outer pair is decisive.
    x = list(map(Fraction, [1, 3]))
    y = list(map(Fraction, [3, 5]))
    assert verifier._ranks(x, y, [Fraction(1)] * 4)["u"] == Fraction(3, 2)

    def arm(area: int) -> Row:
        return dict(aupc=Fraction(area), aupc_radius=Fraction(1), best_verified_s=Fraction(area))

    blocks = [[arm(10), arm(10), arm(16)], [arm(10), arm(10), arm(5)]]
    # Flipping both is within the combined margin even though 6 - 5 > 0.
    result = verifier._compare(blocks, 0, True)
    assert result["sign_flip_p"] == Fraction(3, 4) and result["ties"] == 0


def test_tied_loss_cannot_lower_p(tmp_path: Path) -> None:
    def arm(area: int, radius: int = 0) -> Row:
        return dict(
            aupc=Fraction(area), aupc_radius=Fraction(radius), best_verified_s=Fraction(area)
        )

    control = arm(0)
    scores = [arm(100) for _ in range(4)] + [arm(4), arm(4), arm(-5, 5)]
    blocks = [[control, control, score] for score in scores]
    test = verifier._compare(blocks, 0, True)
    assert (test["wins"], test["losses"], test["ties"]) == (6, 0, 1)
    assert test["sign_flip_p"] == Fraction(5, 128) and not test["significant"]
    # The report must distinguish descriptive counts from the decision p.
    result = check(fixture(tmp_path, 7))
    emit(tmp_path / "out", result)
    text = (tmp_path / "out/audit.md").read_text()
    assert "7 wins, 0 losses, 0 ties, sign-flip p=1/128" in text
    assert "lower endpoint of every difference, including ties" in text


def test_shifted_copies_with_one_leg_controls(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6)
    for root in roots:
        for arm in ARMS:
            folder = root / arm
            path = folder / "status.json"
            status = get(path)
            status["per_run_budget_usd"] = 1
            rows = _events(folder / "ledger.jsonl")
            if arm != ARMS[2]:
                rows = rows[1:]
                rows[0]["payload"]["spent_usd"] = 1
                status["summary"].update(
                    episodes_finished=1,
                    cost_usd=1,
                    legs=[rows[0]["payload"]],
                    stop_reason="cluster budget exhausted",
                )
                status["budget"].update(spent_usd=1, remaining_usd=0)
            else:
                rows[0]["ts_ms"] = rows[1]["ts_ms"] - 60000
            put(path, status)
            _save(folder / "ledger.jsonl", rows)
    result = check(roots)
    assert inconclusive(result) and result["flags"] == ["possible_copied_block"]


def test_rank_radii_follow_their_own_arm() -> None:
    def arm(area: int, radius: int = 0) -> Row:
        return dict(
            aupc=Fraction(area), aupc_radius=Fraction(radius), best_verified_s=Fraction(area)
        )

    # C's [3,7] ties both 4 and 6, while 9 beats both. Giving the radius to
    # the first control instead would turn 5 vs 6 into a loss.
    result = verifier._compare([[arm(4), arm(4), arm(5, 2)], [arm(6), arm(6), arm(9)]], 0, True)
    assert result["u"] == 3 and result["dominance"] == Fraction(3, 4)


def test_promoted_leg_best_must_match_metric(tmp_path: Path) -> None:
    # Isolate the summary check: _score independently rejects the same
    # contradiction at ingestion, before _summary would normally see it.
    folder = fixture(tmp_path)[0] / ARMS[0]
    status = verifier._parse((folder / "status.json").read_bytes())
    events = [
        dict(kind="leg.completed", **verifier._parse(line))
        for line in (folder / "ledger.jsonl").read_bytes().splitlines()
    ]
    config = verifier._conditions(status, {}, events)
    result, raw = verifier._compute(events, config, False, None, Fraction(1000), set(), set())
    claim = status["summary"]["legs"][1]
    del claim["metric"]
    claim["leg_best"] = raw["legs"][1]["leg_best"] = 7
    errors: set[str] = set()
    verifier._summary(status, {}, events, config, result, raw, "arm", errors, set())
    assert errors == {"arm.legs.1"}


@pytest.mark.parametrize(
    ("area", "radius", "p"),
    [
        (0, 5, Fraction(1, 32)),  # exact tie
        (1, 5, Fraction(1, 32)),  # tied gain
        (-3, 2, Fraction(1, 32)),  # clear loss
        (0, 3, Fraction(1, 64)),  # a smaller margin must not refuse the win
    ],
)
def test_flips_use_every_lower_endpoint(area: int, radius: int, p: Fraction) -> None:
    def arm(area: int, radius: int = 0) -> Row:
        return dict(
            aupc=Fraction(area), aupc_radius=Fraction(radius), best_verified_s=Fraction(area)
        )

    scores = [arm(100) for _ in range(4)] + [arm(4), arm(4), arm(area, radius)]
    result = verifier._compare([[arm(0), arm(0), score] for score in scores], 0, True)
    assert result["sign_flip_p"] == p and result["significant"] == (p <= Fraction(1, 40))


@pytest.mark.slow
def test_real_writers_other_model_in_c(
    tmp_path: Path,
    toy_problem: ProblemSpec,
    toy_workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers: list[tuple[int, str]] = []

    class Chat(fleet_test.NoteChat):
        def complete(
            self,
            messages: Sequence[Any],
            *,
            tools: Sequence[Any] | None = None,
            budget: BudgetMeter | None = None,
        ) -> ChatCompletion:
            answer = super().complete(messages, tools=tools, budget=budget)
            # In the tail fixture only 6,7 (controls) and 8,9 (C) get budget.
            model = "bigger-model" if self.value >= 8 else "scripted"
            answer = replace(answer, model=model)
            answers.append((self.value, answer.model))
            return answer

    monkeypatch.setattr(fleet_test, "NoteChat", Chat)
    roots = _fleet(tmp_path, toy_problem, toy_workers, tail=True)
    assert (
        answers
        == (
            ([(6, "scripted")] * 2 + [(7, "scripted")] * 2) * 2
            + [(8, "bigger-model")] * 2
            + [(9, "bigger-model")] * 2
        )
        * 6
    )
    for folder in (root / arm for root in roots for arm in ARMS):
        with closing(sqlite3.connect(folder / "telemetry.sqlite")) as db:
            turns = [
                json.loads(line)["payload"]
                for (line,) in db.execute("SELECT event_json FROM events WHERE kind='llm.turn'")
            ]
            assert len(turns) == 4 and all("served_model" not in turn for turn in turns)
    result = audit(roots, direction="maximize")
    assert inconclusive(result)
    assert result["conditions"]["served_model"] == "not recorded"
    assert all(
        arm["model_issues"] == ["missing_served_model"]
        for block in result["blocks"]
        for arm in block
    )


@pytest.mark.parametrize("scope", ["turn", "arm", "block", "all_mixed", "declaration"])
def test_mixed_served_models(tmp_path: Path, scope: str) -> None:
    roots = fixture(tmp_path, 6)
    _record_turns(roots)
    for root in roots if scope == "all_mixed" else roots[-1:]:
        for arm in ARMS if scope in ("block", "all_mixed") else ARMS[2:]:
            ledger = root / arm / "ledger.jsonl"
            rows = _events(ledger)
            if scope == "declaration":
                path = ledger.with_name("meta.json")
                put(path, dict(get(path), served_model="Scripted"))
            else:
                for row in rows[: 1 if scope in ("turn", "all_mixed") else 2]:
                    row["payload"].update(served_model="Scripted", provider_model="Scripted")
                _save(ledger, rows)
    result = check(roots)
    assert "Scripted" not in json.dumps(result)
    c = result["blocks"][-1][2]
    assert c["block"] == 6 and c["arm"] == ARMS[2]
    if scope == "all_mixed":
        assert inconclusive(result) and not result["errors"] and not result["flags"]
        assert c["model_issues"] == ["mixed_served_models"]
        assert result["comparisons"][ARMS[0]]["sign_flip_p"] == "1/64"
    else:
        assert result["verdict"] == "REFUSED" and result["errors"] == ["unmatched_conditions"]
        assert "served_model_mismatch" in c["model_issues"]
        if scope in ("turn", "declaration"):
            assert "mixed_served_models" in c["model_issues"]
    assert inconclusive(check(roots, allow_unmatched=True))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"served_model": None}, "partial_served_model"),
        ({"served_model": "unknown"}, "ambiguous_model_provenance"),
        ({"provider_model": "Scripted"}, "ambiguous_model_provenance"),
        ({"provider_model_verified": False}, "ambiguous_model_provenance"),
        (
            {"rights_class": "closed_frontier_quarantined", "provider_model": "other"},
            "ambiguous_model_provenance",
        ),
        ({"rights_class": "unverified_quarantined"}, "ambiguous_model_provenance"),
        (
            {"rights_class": "open_weight_oss", "provider_model": "other"},
            "ambiguous_model_provenance",
        ),
        ({"served_models": "second,scripted"}, "ambiguous_model_provenance"),
        ({"provider_models": "second,scripted"}, "ambiguous_model_provenance"),
        ({"rollout_id": None}, "ambiguous_turn_assignment"),
        ({"turn": 1}, "incomplete_turn_sequence"),
        ({"turn_index": 3}, "incomplete_turn_sequence"),
        ({}, "missing_leg_turns"),
    ],
)
def test_turn_evidence(tmp_path: Path, change: Row, reason: str) -> None:
    roots = fixture(tmp_path, 6)
    _record_turns(roots)
    ledger = roots[3] / ARMS[1] / "ledger.jsonl"
    rows = _events(ledger)
    if change:
        rows[1]["payload"].update(change)
    else:
        del rows[1]
    _save(ledger, rows)
    result = check(roots)
    arm = result["blocks"][3][1]
    assert arm["block"] == 4 and arm["arm"] == ARMS[1] and reason in arm["model_issues"]
    assert result["verdict"] == (
        "REFUSED" if change.get("served_model") == "unknown" else "INCONCLUSIVE"
    )
    assert result["telemetry_outcome"] is None
    assert "Scripted" not in json.dumps(result)


@pytest.mark.parametrize("value", ["", "   ", 12, False, [], {}])
def test_invalid_served_model(tmp_path: Path, value: object) -> None:
    roots = fixture(tmp_path, 6)
    _record_turns(roots)
    ledger = roots[0] / ARMS[0] / "ledger.jsonl"
    rows = _events(ledger)
    rows[0]["payload"]["served_model"] = value
    _save(ledger, rows)
    result = check(roots)
    assert result["verdict"] == "REFUSED"
    assert result["location"] == dict(
        arm=ARMS[0], block=1, file="conditions", reason="invalid_served_model"
    )


@pytest.mark.parametrize("source", ["none", "requested", "provider", "meta", "status", "leg"])
def test_no_turn_identity(tmp_path: Path, source: str) -> None:
    roots = fixture(tmp_path, 6)
    if source != "none":
        _record_turns(roots)
    for folder in (root / arm for root in roots for arm in ARMS):
        ledger = folder / "ledger.jsonl"
        rows = _events(ledger)
        for row in rows:
            p = row["payload"]
            p.pop("served_model", None)
            p.pop("provider_model", None)
            if source == "requested":
                p.update(
                    model="x",
                    model_name="x",
                    contributor_id="x",
                    router="x",
                    config={"served_model": "x"},
                )
            if source == "provider":
                p["provider_model"] = "x"
            if source == "leg" and "kind" not in row:
                p["served_model"] = "x"
        _save(ledger, rows)
        if source in ("meta", "status"):
            path = folder / f"{source}.json"
            put(path, dict(get(path), served_model="x"))
    result = check(roots)
    assert inconclusive(result)
    assert all(
        "missing_served_model" in arm["model_issues"] for block in result["blocks"] for arm in block
    )
    assert result["comparisons"][ARMS[0]]["sign_flip_p"] == "1/64"


@pytest.mark.parametrize("tied", [False, True], ids=["winning", "tied"])
@pytest.mark.parametrize("difference", ["served_model", "provider_model_verified", "kind", "ts_ms"])
def test_turn_exports_disagree(tmp_path: Path, tied: bool, difference: str) -> None:
    roots = fixture(tmp_path, 6, (6, 6, 6) if tied else (8, 7, 5))
    _record_turns(roots)
    folder = roots[-1] / ARMS[2]
    ledger = folder / "ledger.jsonl"
    rows = _events(ledger)
    if difference != "served_model":
        rows.insert(
            0,
            dict(
                kind="x.custom", ts_ms=rows[0]["ts_ms"], payload=dict(provider_model_verified=True)
            ),
        )
        _save(ledger, rows)
    run = get(folder / "meta.json")["run_id"]
    with closing(sqlite3.connect(folder / "telemetry.sqlite")) as db:
        db.execute("CREATE TABLE events(run_id,seq,kind,event_json)")
        for i, row in enumerate(rows, 1):
            db.execute(
                "INSERT INTO events VALUES (?,?,?,?)",
                (run, i, row.get("kind", "leg.completed"), json.dumps(row)),
            )
        db.commit()
    assert outcome(check(roots)) == (TIE if tied else WIN)
    if difference == "kind":
        rows[0]["kind"] = "llm.error"
    elif difference == "ts_ms":
        rows[0]["ts_ms"] -= 1
    elif difference == "provider_model_verified":
        rows[0]["payload"]["provider_model_verified"] = False
    else:
        rows[1]["payload"]["served_model"] = "other"
    _save(ledger, rows)
    result = check(roots)
    assert result["verdict"] == "REFUSED"
    assert result["location"] == dict(
        arm=ARMS[2], block=6, file="ledger.jsonl", reason="conflicting_event_copies"
    )


def test_model_evidence_cli(tmp_path: Path) -> None:
    args = [sys.executable, str(Path("scripts/verify_ab_report.py").resolve())]
    help_text = subprocess.run(
        [*args, "--help"], cwd="/", text=True, capture_output=True, check=True
    ).stdout
    assert all(term in help_text for term in ("served_model", "llm.turn", "FleetRunner", "Referee"))
    assert "provider_model" in help_text and "equivalent" in help_text
    # argparse wraps the description at any space.
    flat = " ".join(help_text.split())
    assert "FleetRunner writes served_model and provider_model on llm.turn only if" in flat
    assert "absent or unknown are INCONCLUSIVE at best" in flat and "does not yet" not in flat
    assert "judge_calls, cost_usd and cost_source" in flat and "confirmed invoice" in flat
    roots = fixture(tmp_path, 6)
    out = tmp_path / "out"
    run = subprocess.run(
        [*args, *roots, "--direction", "minimize", "--out", out],
        cwd="/",
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(run.stdout)
    assert result == get(out / "audit.json") and inconclusive(result)
    assert "missing_served_model" in (out / "audit.md").read_text()


@pytest.mark.parametrize("model", ["unknown", "bad name", "x" * 257, "sk" + "-example"])
def test_unusable_identity_everywhere(tmp_path: Path, model: str) -> None:
    roots = fixture(tmp_path, 6)
    _record_turns(roots)
    for folder in (root / arm for root in roots for arm in ARMS):
        ledger = folder / "ledger.jsonl"
        rows = _events(ledger)
        for turn in rows[:2]:
            turn["payload"].update(served_model=model, provider_model=model)
        _save(ledger, rows)
    result = check(roots)
    assert inconclusive(result)
    assert result["blocks"][0][0]["model_issues"] == ["ambiguous_model_provenance"]


def test_second_turn_missing_identity(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 6)
    _record_turns(roots)
    ledger = roots[-1] / ARMS[2] / "ledger.jsonl"
    rows = _events(ledger)
    first = rows[0]["payload"]
    first["cost_usd"] = 0.05
    second = dict(first, turn=1, provider_model="scripted")
    rows.insert(1, dict(rows[0], payload=second))
    _save(ledger, rows)
    assert outcome(check(roots)) == WIN
    del second["served_model"]
    _save(ledger, rows)
    result = check(roots)
    assert inconclusive(result)
    assert result["blocks"][-1][2]["model_issues"] == ["partial_served_model"]


@pytest.mark.parametrize(
    ("case", "verdict", "issue"),
    [
        ("complete", TIE, None),
        ("no_turns", "INCONCLUSIVE", "missing_leg_turns"),
        ("unnamed", "INCONCLUSIVE", "missing_served_model"),
        ("partial", "INCONCLUSIVE", "partial_served_model"),
        ("mixed", "INCONCLUSIVE", "mixed_served_models"),
        ("different", "REFUSED", "served_model_mismatch"),
    ],
)
def test_tie_requires_comparable_models(
    tmp_path: Path, case: str, verdict: str, issue: str | None
) -> None:
    roots = fixture(tmp_path, 6, (6, 6, 6))
    if case != "no_turns":
        _record_turns(roots)
        for root in roots:
            for arm in ARMS:
                path = root / arm / "ledger.jsonl"
                rows = _events(path)
                if case == "unnamed":
                    for turn in rows[:2]:
                        del turn["payload"]["served_model"]
                elif case == "partial" and root == roots[-1] and arm == ARMS[2]:
                    del rows[0]["payload"]["served_model"]
                elif case == "mixed":
                    rows[0]["payload"].update(served_model="other", provider_model="other")
                elif case == "different" and arm == ARMS[2]:
                    for turn in rows[:2]:
                        turn["payload"].update(served_model="other", provider_model="other")
                _save(path, rows)
    result = check(roots)
    if verdict == "INCONCLUSIVE":
        assert inconclusive(result)
    else:
        assert (outcome(result) if verdict == TIE else result["verdict"]) == verdict
    if issue:
        assert issue in result["blocks"][-1][2]["model_issues"]
    if verdict != "REFUSED":
        assert all(t["ties"] == 6 for t in result["comparisons"].values())


@pytest.mark.parametrize(
    ("case", "issue"),
    [
        ("no_concurrency", "ambiguous_turn_assignment"),
        ("parallel", "ambiguous_turn_assignment"),
        ("late", "ambiguous_turn_assignment"),
        ("pending", "missing_leg_turns"),
        ("cheap", "missing_leg_turns"),
        ("provider", "ambiguous_model_provenance"),
        ("closed", "ambiguous_model_provenance"),
    ],
)
def test_turn_assignment_and_provenance(tmp_path: Path, case: str, issue: str) -> None:
    roots = fixture(tmp_path, 6)
    _record_turns(roots)
    for folder in (root / arm for root in roots for arm in ARMS):
        ledger = folder / "ledger.jsonl"
        rows = _events(ledger)
        first, second, a, b = rows
        if case in ("no_concurrency", "parallel"):
            for turn, leg in ((first, a), (second, b)):
                del turn["payload"]["rollout_id"]
                turn["ts_ms"] = leg["ts_ms"]
            rows = [first, a, second, b]
            if case == "parallel":
                path = folder / "status.json"
                put(path, dict(get(path), concurrency=2))
        elif case == "late":
            first["payload"]["cost_usd"] = 0.05
            extra = dict(first["payload"])
            del extra["turn"]
            rows.append(dict(first, ts_ms=b["ts_ms"], payload=extra))
        elif case in ("pending", "cheap"):
            # The second turn cannot cover a cheap first leg, even if already pending.
            rows = [second, a, b] if case == "pending" else [a, dict(second, ts_ms=a["ts_ms"]), b]
        elif case == "provider":
            a["payload"]["provider_model"] = "other"
        elif case == "closed":
            for turn in (first, second):
                turn["payload"].update(
                    served_model="claude-opus-5-6",
                    provider_model="claude-opus-5-6",
                    rights_class="open_weight_oss",
                )
        _save(ledger, rows)
    result = check(roots)
    assert inconclusive(result) and not result["flags"]
    assert issue in result["blocks"][0][0]["model_issues"]
    assert result["comparisons"][ARMS[0]]["sign_flip_p"] == "1/64"


_CLOSED = "closed_frontier_quarantined"
_OPEN = "open_weight_oss"
_CLOSED_NAME = "claude-opus-5-6"
_OPEN_NAME = "qwen/qwen3-coder"


_IDENTITY_CASES: list[tuple[str, str, str | None, Row]] = [
    *[
        (
            f"placeholder {placeholder} vs {valid}",
            valid,
            None,
            {"served_model": placeholder, "provider_model": placeholder},
        )
        for placeholder, valid in (
            ("NuLL", "null-model"),
            ("NONE", "nonesuch-7b"),
            ("n/A", "local/none-7b"),
            ("TiEr:work", "tiered-7b"),
            ("openai:tier:swarm", "openai:tiered-7b"),
            ("OpenAI:TiEr:swarm", "openai:frontier:swarm"),
            ("openai/tier:swarm", "openai/my-tier:free"),
            ("router/openai:tier:swarm", "router/openai:gpt-tier"),
        )
    ],
    ("only served_model", _OPEN_NAME, None, {"provider_model": None}),
    ("only provider_model", _OPEN_NAME, None, {"served_model": None}),
    (
        "closed label without names",
        _CLOSED_NAME,
        _CLOSED,
        {"served_model": None, "provider_model": None},
    ),
    ("different names", _OPEN_NAME, None, {"provider_model": "other"}),
    ("names differing only in case", _OPEN_NAME, None, {"provider_model": _OPEN_NAME.upper()}),
    (
        "open model whose provider adds :free",
        _OPEN_NAME,
        _OPEN,
        {"provider_model": _OPEN_NAME + ":free"},
    ),
    ("unknown in served_model", _OPEN_NAME, None, {"served_model": "Unknown"}),
    ("unknown in provider_model", _OPEN_NAME, None, {"provider_model": "UNKNOWN"}),
    (
        "unknown in both",
        _OPEN_NAME,
        None,
        {"served_model": "unknown", "provider_model": "unknown"},
    ),
    (
        "failed verification with a closed label",
        _CLOSED_NAME,
        _CLOSED,
        {"provider_model_verified": False},
    ),
    (
        "failed verification with an open label",
        _OPEN_NAME,
        _OPEN,
        {"provider_model_verified": False},
    ),
    ("failed verification with no label", _OPEN_NAME, None, {"provider_model_verified": False}),
    ("turn without names - closed label on leg", _CLOSED_NAME, _CLOSED, {}),
    ("turn without names - no label on leg", _OPEN_NAME, None, {}),
    ("unverified_quarantined", _OPEN_NAME, None, {"rights_class": "unverified_quarantined"}),
    ("closed name labelled open", _CLOSED_NAME, _CLOSED, {"rights_class": _OPEN}),
    (
        "requested name present but observed names missing",
        _OPEN_NAME,
        None,
        {"served_model": None, "provider_model": None},
    ),
    (
        "one turn of several without evidence although the leg summary names the model",
        _OPEN_NAME,
        None,
        {},
    ),
    ("bare closed label on leg cannot hide missing turn", _CLOSED_NAME, _CLOSED, {}),
]


@pytest.mark.parametrize("tied", [False, True], ids=["winning", "tied"])
@pytest.mark.parametrize(
    ("case", "model", "rights", "change"),
    _IDENTITY_CASES,
    ids=[case[0] for case in _IDENTITY_CASES],
)
def test_identity_contract(
    tmp_path: Path, tied: bool, case: str, model: str, rights: str | None, change: Row
) -> None:
    roots = fixture(tmp_path, 6, (6, 6, 6) if tied else (8, 7, 5))
    _record_turns(roots)
    # L75 emits only the two names. Its leg summaries may still contain rights.
    identity: Row = dict(served_model=model, provider_model=model)
    if rights is not None:
        identity["rights_class"] = rights
    for folder in (root / arm for root in roots for arm in ARMS):
        ledger = folder / "ledger.jsonl"
        rows = _events(ledger)
        for turn in rows[:2]:
            p = turn["payload"]
            p.update(identity)
            if "provider_model_verified" in change:
                p["provider_model_verified"] = True
            if case.startswith("requested"):
                p.update(model=model, model_name=model, contributor_id=model)
            if not change:
                p.pop("rights_class", None)
        if not change:
            if case.startswith("bare closed"):
                rows[2]["payload"]["rights_class"] = _CLOSED
            else:
                rows[2]["payload"].update(identity)
            rows[0]["payload"]["cost_usd"] = 0.05
            rows.insert(1, dict(rows[0], payload=dict(rows[0]["payload"], turn=1)))
        _save(ledger, rows)
    positive = check(roots)
    assert outcome(positive) == (TIE if tied else WIN)
    for folder in (root / arm for root in roots for arm in ARMS):
        ledger = folder / "ledger.jsonl"
        rows = _events(ledger)
        if change:
            for turn in rows[:2]:
                for key, value in change.items():
                    if value is None:
                        del turn["payload"][key]
                    else:
                        turn["payload"][key] = value
        else:
            for key in ("served_model", "provider_model"):
                del rows[1]["payload"][key]
        _save(ledger, rows)
    negative = check(roots)
    assert inconclusive(negative)
    assert negative["comparisons"] == positive["comparisons"]
    assert all(arm["model_issues"] for block in negative["blocks"] for arm in block)


@pytest.mark.parametrize("tied", [False, True], ids=["winning", "tied"])
@pytest.mark.parametrize(
    ("source", "change"),
    [
        ("llm.error", {"provider_model_verified": False}),
        pytest.param(
            "llm.error", {"provider_model_verified": None}, id="llm.error-null-verification"
        ),
        pytest.param(
            "llm.error",
            {"provider_model": "scripted", "provider_model_verified": False},
            id="llm.error-matching-provider-failed-verification",
        ),
        ("vm.lifecycle", {"provider_model": "other"}),
        ("oracle.started", {"rights_class": "unverified_quarantined"}),
        ("witness.screen", {"served_models": "scripted,other"}),
        ("vm.lifecycle", {"provider_models": "scripted,other"}),
        ("llm.turn", {"provider_model": None}),
        ("llm.turn", {"provider_model_verified": None}),
        ("llm.turn", {"provider_model_verified": 1}),
        ("llm.turn", {"provider_model_verified": "true"}),
        ("llm.turn", {"rights_class": "public_domain"}),
        ("status.json", {"provider_model_verified": False}),
        ("status.summary", {"provider_model_verified": False}),
        ("meta.json", {"provider_model_verified": False}),
    ],
)
def test_single_run_identity_conflict(tmp_path: Path, tied: bool, source: str, change: Row) -> None:
    roots = fixture(tmp_path, 6, (6, 6, 6) if tied else (8, 7, 5))
    _record_turns(roots)
    folder = roots[-1] / ARMS[2]
    ledger = folder / "ledger.jsonl"
    rows = _events(ledger)
    if source not in ("status.json", "status.summary", "meta.json", "llm.turn"):
        # A rights label alone in another event is neutral.
        rows.insert(
            0, dict(kind=source, ts_ms=rows[0]["ts_ms"], payload=dict(rights_class=_CLOSED))
        )
        _save(ledger, rows)
    positive = check(roots)
    assert outcome(positive) == (TIE if tied else WIN)
    missing = source == "llm.turn" and "provider_model" in change
    if source == "status.summary":
        path = folder / "status.json"
        status = get(path)
        status["summary"].update(change)
        put(path, status)
    elif source in ("status.json", "meta.json"):
        path = folder / source
        put(path, {**get(path), **change})
    else:
        if missing:
            del rows[0]["payload"]["provider_model"]
        elif source == "llm.turn":
            rows[0]["payload"].update(change)
        else:
            rows[0]["payload"] = change
        _save(ledger, rows)
    result = check(roots)
    assert inconclusive(result) and result["comparisons"] == positive["comparisons"]
    assert result["blocks"][-1][2]["model_issues"] == [
        "missing_provider_model" if missing else "ambiguous_model_provenance"
    ]


@pytest.mark.parametrize("tied", [False, True], ids=["winning", "tied"])
@pytest.mark.parametrize("all_blocks", [False, True], ids=["one", "all"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider_model", "scripted"),
        ("provider_model_verified", True),
        ("rights_class", _CLOSED),
        ("served_models", "scripted"),
        ("provider_models", "scripted"),
    ],
)
def test_identity_only_event_cannot_hide_copy(
    tmp_path: Path, tied: bool, all_blocks: bool, field: str, value: object
) -> None:
    roots = fixture(tmp_path, 6, (6, 6, 6) if tied else (7, 7, 5))
    _record_turns(roots)
    for root in roots if all_blocks else roots[-1:]:
        rows = _events(root / ARMS[0] / "ledger.jsonl")
        extra = dict(kind="x.custom", ts_ms=rows[0]["ts_ms"], payload={field: value})
        _save(root / ARMS[1] / "ledger.jsonl", [extra, *rows])
    result = check(roots)
    assert result["verdict"] == "REFUSED"
    assert result["location"] == dict(
        block=1 if all_blocks else 6, arm=ARMS[1], file="ledger.jsonl"
    )


@pytest.mark.parametrize("tied", [False, True], ids=["winning", "tied"])
@pytest.mark.parametrize(
    ("kind", "signal"),
    [("llm.error", {"outcome": "error"}), ("tool.exec", {"queue_wait_ms": 1500})],
)
def test_identity_only_event_does_not_supply_signals(
    tmp_path: Path, tied: bool, kind: str, signal: Row
) -> None:
    roots = fixture(tmp_path, 6, (6, 6, 6) if tied else (7, 7, 5))
    _record_turns(roots)
    original = check(roots)
    assert outcome(original) == (TIE if tied else WIN)
    ledger = roots[0] / ARMS[2] / "ledger.jsonl"
    rows = _events(ledger)
    extra = dict(kind=kind, ts_ms=rows[0]["ts_ms"], payload=dict(signal, rights_class=_CLOSED))
    _save(ledger, [extra, *rows])
    assert check(roots) == original


# Telemetry is not proof ----------------------------------------------------


@pytest.mark.parametrize(("scores", "expected"), [((8, 7, 5), WIN), ((7, 7, 7), TIE)])
def test_telemetry_alone_gives_no_verified_verdict(
    tmp_path: Path, scores: tuple[int, ...], expected: str
) -> None:
    roots = fixture(tmp_path, 6, scores, report=True)
    _record_turns(roots)
    out = tmp_path / "out"
    command = [sys.executable, "scripts/verify_ab_report.py", *map(str, roots)]
    run = subprocess.run(
        [*command, "--direction", "minimize", "--out", str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(run.stdout)
    assert result == check(roots) == get(out / "audit.json")
    assert result["verdict"] == "INCONCLUSIVE" and not result["flags"]
    assert result["telemetry_outcome"] == expected
    assert result["score_evidence"] == "unverified_telemetry"
    # The numbers stay, but no name presents them as verified.
    for block in result["blocks"]:
        for arm, score in zip(block, scores, strict=True):
            assert (arm["unverified_passes"], arm["unverified_pass_rate"]) == (1, "1/2")
            assert arm["best_unverified_s"] == str(score)
            assert not {name for name in arm if re.search("(?<!un)verified", name)}
    text = (out / "audit.md").read_text()
    assert text.startswith("# Phase 1 audit: INCONCLUSIVE\n\n**Scores are unverified telemetry")
    assert f"Telemetry outcome: {expected}." in text
    assert text.count("(unverified telemetry): ") == 2
    for claim in ("VERIFIED_WIN", "TIE"):
        assert not re.search(rf'"verdict": "{claim}"|audit: {claim}', text + run.stdout)


@pytest.mark.parametrize("missing", ["evidence_level", "security_acceptance"])
@pytest.mark.parametrize("scores", [(8, 7, 5), (7, 7, 7)])
def test_missing_evidence_field_is_no_evidence(
    tmp_path: Path, scores: tuple[int, ...], missing: str
) -> None:
    roots = fixture(tmp_path, 6, scores)
    _record_turns(roots)
    path = roots[0] / ARMS[2] / "ledger.jsonl"
    rows = _events(path)
    leg = next(r["payload"] for r in rows if r["payload"].get("stop_reason") == "verified")
    del leg[missing]
    _save(path, rows)
    result = check(roots)
    assert inconclusive(result) and "insufficient_oracle_evidence" in result["flags"]
    arm = result["blocks"][0][2]
    assert (arm["unverified_passes"], arm["best_unverified_s"]) == (0, None)
    # The recorded number itself is not hidden.
    assert arm["curve"][1]["metric"] == scores[2] and arm["curve"][1]["best_so_far"] == 10


def test_report_without_an_outcome_stays_inconclusive(tmp_path: Path) -> None:
    roots = fixture(tmp_path, 5)
    _record_turns(roots)
    result = check(roots)
    assert inconclusive(result) and not result["flags"] and result["comparisons"]
    emit(tmp_path / "out", result)
    text = (tmp_path / "out/audit.md").read_text()
    assert "Telemetry outcome: none." in text and "**Scores are unverified telemetry" in text
    refused = check([roots[0]] * 6)
    assert (refused["verdict"], refused["telemetry_outcome"]) == ("REFUSED", None)
    assert refused["score_evidence"] == "unverified_telemetry"


def test_help_explains_the_label_and_exit_code() -> None:
    command = [sys.executable, "scripts/verify_ab_report.py", "--help"]
    text = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    flat = " ".join(text.split())
    assert "All scores are unverified telemetry" in flat and "never a verified win or tie" in flat
    assert "Exit 0: the audit is complete, which says nothing about verification." in flat
