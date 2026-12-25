"""Synthetic Phase 1 directories: the external writer is not shipped here."""

import json
import os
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


def test_exact_block_statistics(tmp_path: Path) -> None:
    blocks = fixture(tmp_path, 6, report=True)
    one = check(blocks[:1], target="6")
    assert one["verdict"] == "INCONCLUSIVE" and not one["flags"]
    a, _, c = one["blocks"][0]
    assert a["episodes_to_target"] is None and c["episodes_to_target"] == 2
    assert c["aupc"] == "13/2" and c["spend_usd"] == "3/10"
    assert c["verified_pass_rate"] == "1/2" and c["best_verified_s"] == "5"
    assert c["curve"][0]["best_so_far"] == 10 and c["niche_count"] == 1
    assert check(blocks[:5])["verdict"] == "INCONCLUSIVE"
    result = check(blocks)
    assert result["verdict"] == "VERIFIED_WIN"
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
    assert check(tied[:1])["verdict"] == "INCONCLUSIVE"
    assert check(tied)["verdict"] == "TIE"
    assert check(fixture(tmp_path / "solo", 6, (4, 7, 5)))["verdict"] == "INCONCLUSIVE"
    assert check(fixture(tmp_path / "parallel", 6, (7, 4, 5)))["verdict"] == "INCONCLUSIVE"
    high = fixture(tmp_path / "high", 6, (11, 12, 13))
    assert audit(high, direction="maximize")["verdict"] == "VERIFIED_WIN"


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
    assert result["verdict"] == "INCONCLUSIVE" and "COMPARISON_UNMATCHED" in result["flags"]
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
    assert (
        result["verdict"] == "INCONCLUSIVE"
        and result["conditions"]["witness_policy"] == "not recorded"
    )
    assert result["conditions"]["evidence_floor"] == "matched"


@pytest.mark.parametrize(
    "reason", ["infra_error", "timeout", "worker_error", "witness_admission_timeout"]
)
def test_asymmetry(tmp_path: Path, reason: str) -> None:
    result = check(fixture(tmp_path, 6, failure=reason))
    assert result["verdict"] == "INCONCLUSIVE" and result["flags"]


def test_contention_and_missing(tmp_path: Path) -> None:
    blocks = fixture(tmp_path, 6, report=True)
    path = blocks[0] / ARMS[1] / "status.json"
    s = get(path)
    s["summary"]["witness_admission"] = dict(retries_429=1)
    put(path, s)
    assert check(blocks)["flags"] == ["witness_contention"]
    path.with_name("ledger.jsonl").unlink()
    result = check(blocks)
    assert result["verdict"] == "INCONCLUSIVE" and "incomplete_telemetry" in result["flags"]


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
    assert check(blocks)["verdict"] == "INCONCLUSIVE" and original == db.read_bytes()
    ledger.write_text(ledger.read_text().replace("0.1", "0.2"))
    assert check(blocks)["verdict"] == "REFUSED"
    ledger.unlink()
    assert check(blocks)["verdict"] == "INCONCLUSIVE"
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
    assert result["verdict"] == "INCONCLUSIVE" and result["flags"] == ["missing_conditions"]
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
    assert json.loads(first.stdout)["verdict"] == "INCONCLUSIVE"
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
    assert partial["verdict"] == "INCONCLUSIVE" and "incomplete_telemetry" in partial["flags"]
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
    assert result["flags"] == ["witness_contention"] and result["verdict"] == "INCONCLUSIVE"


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
    assert result["verdict"] == "INCONCLUSIVE"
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
        return ("false",)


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
        assert honest["verdict"] == "INCONCLUSIVE" and not honest["flags"], honest.get("location")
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
                        assert audit(roots, direction=direction)["verdict"] != "VERIFIED_WIN", key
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
                    assert audit(roots, direction=direction)["verdict"] != "VERIFIED_WIN", key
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
    assert result["verdict"] == "INCONCLUSIVE"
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
    assert result["verdict"] == "INCONCLUSIVE"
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
    assert result["verdict"] == "INCONCLUSIVE"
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
    assert result["verdict"] == "INCONCLUSIVE"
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
                payload=dict(turn=0, cost_usd=cost, **({"rollout_id": str(i)} if ids else {})),
            )
            for i, cost in enumerate(costs)
            if cost >= 0
        ]
        _save(folder / "ledger.jsonl", turns + rows)
        put(folder / "status.json", status)
    return check(roots)


def test_trailing_leg_without_calls_keeps_win(tmp_path: Path) -> None:
    result = _turns(fixture(tmp_path, 6, (7, 7, 6)), (0.1, 0.2), tail={})
    assert result["verdict"] == "VERIFIED_WIN" and not result["flags"]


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
    assert result["verdict"] == "INCONCLUSIVE"
    for block in result["blocks"]:
        assert all("unmetered_spend" in arm["flags"] for arm in block)


@pytest.mark.parametrize("ids", [False, True])
def test_turn_costs_cannot_exceed_booked_legs(tmp_path: Path, ids: bool) -> None:
    matched = _turns(fixture(tmp_path / "matched", 6, (7, 7, 6)), (0.1, 0.2), ids=ids)
    assert matched["verdict"] == "VERIFIED_WIN" and not matched["flags"]
    # Referee spend is booked on the leg without a turn event.
    referee = _turns(fixture(tmp_path / "referee", 6, (7, 7, 6)), (0.05, 0.2), ids=ids)
    assert referee["verdict"] == "VERIFIED_WIN" and not referee["flags"]
    double = _turns(fixture(tmp_path / "double", 6, (7, 7, 6)), (0.3, 0.3), ids=ids)
    assert double["verdict"] == "INCONCLUSIVE" and double["flags"] == ["turn_spend_mismatch"]


def test_turn_costs_cannot_move_between_legs(tmp_path: Path) -> None:
    # The totals agree, but the cost of the first leg was booked after its promotion.
    result = _turns(fixture(tmp_path, 6, (7, 7, 6)), (0.2, 0.1))
    assert result["verdict"] == "INCONCLUSIVE" and result["flags"] == ["turn_spend_mismatch"]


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
    result = audit(roots, direction="maximize")
    assert result["verdict"] == "VERIFIED_WIN" and not result["flags"]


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
    assert result["verdict"] == "INCONCLUSIVE"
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
    assert result["verdict"] == "INCONCLUSIVE"
    arm_flags = result["blocks"][0][0]["flags"]
    assert arm_flags == ["unequal_infra_errors", "unmetered_spend"]
    assert arm_flags == sorted(arm_flags)


def test_primary_endpoint_and_final_gain_both_required(tmp_path: Path) -> None:
    blocks = fixture(tmp_path, 6, (7, 7, 7))
    assert check(blocks[:5])["verdict"] == "INCONCLUSIVE"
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
    assert result["verdict"] == "INCONCLUSIVE"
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
    assert honest["verdict"] == "INCONCLUSIVE" and honest["comparisons"][ARMS[0]]["losses"] == 6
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
    assert result["verdict"] == "INCONCLUSIVE" and result["flags"] == ["unreconciled_legs"]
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
        rows[0]["payload"]["stop_reason"] = "verified"
        _save(ledger, rows)
        s = get(folder / "status.json")
        s["summary"]["legs"][0]["stop_reason"] = "verified"
        put(folder / "status.json", s)
    result = check(roots, target="2")
    assert result["verdict"] == "TIE"
    c = result["blocks"][0][2]
    assert c["verified"] == 2 and c["best_verified_s"] == "7" and c["episodes_to_target"] is None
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
    assert result["verdict"] == "INCONCLUSIVE" and "clock_step_back" in result["flags"]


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
    assert result["verdict"] == "INCONCLUSIVE" and flag in result["flags"]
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
    assert check(roots)["verdict"] == "VERIFIED_WIN"
    assert not check(roots)["flags"]
    roots = fixture(tmp_path / "billing", 6)
    path = roots[0] / ARMS[0] / "status.json"
    s = get(path)
    s["budget"].update(spent_usd=0.31, remaining_usd=0.69)
    put(path, s)
    result = check(roots)
    assert result["verdict"] == "INCONCLUSIVE" and result["flags"] == ["unattributed_spend"]
    s["budget"].update(spent_usd=0.29, remaining_usd=0.71)
    put(path, s)
    assert check(roots)["verdict"] == "REFUSED"


def test_descriptive_differences_and_partial_claims(tmp_path: Path) -> None:
    roots = fixture(tmp_path, report=True)
    result = check(roots)
    assert result["verdict"] == "INCONCLUSIVE"
    c = result["blocks"][0][2]
    assert (c["speedup_x"], c["delta_s"], c["delta_s_per_equiv_usd"]) == ("2", "5", "20")
    assert c["against"][ARMS[0]]["speedup_x"] == "8/5"
    assert c["against"][ARMS[1]]["delta_s_per_equiv_usd"] == "8"
    emit(tmp_path / "out", result)
    assert "mean best gain 3" in (tmp_path / "out/audit.md").read_text()
    (roots[0] / ARMS[1] / "ledger.jsonl").unlink()
    partial = check(roots)
    assert partial["verdict"] == "INCONCLUSIVE"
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
    assert check(roots)["verdict"] == "VERIFIED_WIN"
    meta = roots[0] / ARMS[1] / "meta.json"
    m = get(meta)
    del m[field]
    put(meta, m)
    result = check(roots)
    assert result["verdict"] == "INCONCLUSIVE" and result["conditions"][field] == "not recorded"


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
    assert check(roots)["verdict"] == "VERIFIED_WIN"
    oracle["evidence_level"] = 2
    _save(ledger, rows)
    result = check(roots)
    assert result["verdict"] == "INCONCLUSIVE" and "insufficient_oracle_evidence" in result["flags"]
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
    assert result["verdict"] == "INCONCLUSIVE" and "unreconciled_legs" in result["flags"]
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
    assert honest["verdict"] == "INCONCLUSIVE" and not honest["flags"]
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
    assert (
        honest["verdict"] == "INCONCLUSIVE"
        and honest["comparisons"][ARMS[0]]["sign_flip_p"] == "1/32"
    )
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
        assert result["verdict"] != "VERIFIED_WIN"
        if edit == "metric" and mirror in ("cost", "cost_stop"):
            assert result["verdict"] == "INCONCLUSIVE" and "unreconciled_legs" in result["flags"]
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
    assert check(roots)["verdict"] == "VERIFIED_WIN"
    s["summary"]["legs"] = [row["payload"] for row in reversed(rows)]
    put(folder / "status.json", s)
    result = check(roots)
    if concurrency == 1:
        assert result["verdict"] == "REFUSED"
    else:
        assert result["verdict"] == "INCONCLUSIVE" and "unreconciled_leg_order" in result["flags"]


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
        assert result["verdict"] == "INCONCLUSIVE" and "incomplete_telemetry" in result["flags"]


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
    assert result["verdict"] == "INCONCLUSIVE" and "unreconciled_summary" in result["flags"]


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
    result = check(roots)
    assert result["verdict"] == "VERIFIED_WIN"
    a = result["blocks"][0][0]
    assert a["best_verified_s"] == 10 and a["aupc"] == "10" and a["episodes_to_target"] is None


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
    assert result["verdict"] == "INCONCLUSIVE" and not result["flags"]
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
    assert check(roots)["verdict"] == "VERIFIED_WIN"
    path = roots[0] / ARMS[0] / "status.json"
    s = get(path)
    del s["summary"]["legs"]
    put(path, s)
    assert check(roots)["verdict"] == "REFUSED"
    curve[1]["cum_list_usd"] = 0.1 + 0.2
    put(report, body)
    assert check(roots)["verdict"] == "VERIFIED_WIN"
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
    assert result["verdict"] == "INCONCLUSIVE" and "possible_copied_block" in result["flags"]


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
    assert result["verdict"] == "INCONCLUSIVE" and not result["flags"]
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
    assert check(roots)["verdict"] == "VERIFIED_WIN"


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
    assert result["verdict"] == "INCONCLUSIVE" and not result["flags"]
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
    result = check(roots)
    assert result["verdict"] == "TIE" and not result["flags"]
    t = result["comparisons"][ARMS[0]]
    assert (
        t["ties"] == 6
        and t["dominance"] == "1/2"
        and t["sign_flip_p"] == t["mann_whitney_p"] == "1"
    )
    # Two radii meet at exactly 2e-7 here. One more nanodollar is a loss.
    path = roots[-1] / ARMS[2] / "ledger.jsonl"
    rows = _events(path)
    rows[0]["payload"]["spent_usd"] = 0.300000201
    _save(path, rows)
    status = get(path.with_name("status.json"))
    status["summary"]["legs"] = [rows[0]["payload"]]
    put(path.with_name("status.json"), status)
    result = check(roots)
    assert result["verdict"] == "INCONCLUSIVE" and result["comparisons"][ARMS[0]]["losses"] == 1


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
    assert result["verdict"] == "INCONCLUSIVE" and result["flags"] == ["no_verified_score"]
    assert result["blocks"][-1][0]["best_verified_s"] is None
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
    assert check(roots)["verdict"] == "VERIFIED_WIN"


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
    assert result["verdict"] == "INCONCLUSIVE" and result["flags"] == ["possible_copied_block"]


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
