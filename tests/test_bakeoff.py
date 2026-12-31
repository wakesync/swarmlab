import contextlib
import json
import sqlite3
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from swarmlab.cluster import ed25519
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    ProblemSpec,
    VerificationReceipt,
    compute_attempt_id,
)
from swarmlab.rsi import bakeoff
from swarmlab.rsi.bakeoff import (
    InvalidPool,
    Job,
    Pack,
    Spec,
    _problem,
    closed_events,
    execute,
    gap_tracked,
    ingest,
    main,
    observe_pool,
    paired_test,
    plan,
    pool_events,
    report,
    write_report,
)
from swarmlab.telemetry import TelemetryStore
from witness_signing import REJECT_CMD, WITNESS_KEY, seal, sign_receipt

type Edit = Callable[[VerificationReceipt, ProblemSpec, Attempt], VerificationReceipt]


def spec() -> Spec:
    return Spec.model_validate(
        dict(
            arms=[
                dict(name="base", model="m"),
                dict(
                    name="new",
                    mix={"a-{effort}": 2, "b-{effort}": 1},
                    reasoning_effort="high",
                    board=True,
                ),
            ],
            packs=[
                dict(name=p, problem=p + ".json", baseline=100, evidence_floor="limited")
                for p in ("one", "two")
            ],
            holdout_packs=["hidden"],
            budget_per_arm_equiv_usd=32,
        )
    )


def test_plan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s = spec()
    jobs = plan(s, tmp_path)
    assert len({j.directory for j in jobs}) == 32
    assert [j.arm for j in jobs[:6]] == ["base", "new", "new", "base", "new", "base"]
    for a, b in zip(jobs[::2], jobs[1::2], strict=True):
        assert (a.pack, a.seed) == (b.pack, b.seed)
        assert a.pack != "hidden" and a.budget == b.budget == 2
    assert all("--no-witness-futility-stop" in j.argv for j in jobs)
    assert "--board-db" not in jobs[0].argv and jobs[1].argv.count("a-high") == 2
    config = tmp_path / "spec.yaml"
    config.write_text(
        "budget_per_arm_equiv_usd: 8\narms: [{name: a, model: m}, {name: b, model: n}]\npacks: [{name: x, problem: x.json, baseline: 1}]"
    )
    assert main([str(config), "--dry-run", "--root", str(tmp_path)]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert len(preview) == 16 and "argv" not in preview[0]
    assert jobs[0].argv[jobs[0].argv.index("--problem") + 1] == "one.json"
    assert list(tmp_path.iterdir()) == [config]
    private = s.arms[1].model_copy(update=dict(extra_args=("--llm-url=private-value",)))
    result = report(s.model_copy(update=dict(arms=(s.arms[0], private))), tmp_path)
    assert result["argv_differences"]["new"]["variant"] == ["--llm-url"]
    assert "private-value" not in json.dumps(result)
    for change in [
        dict(holdout_packs=["two"]),
        dict(extra_args=["--max-budget=5"]),
        dict(extra_args=["--witness-futility-stop"]),
        dict(extra_args=["--no-witness-futility-stop"]),
        dict(seeds=[1] * 8),
    ]:
        with pytest.raises(ValueError):
            Spec.model_validate({**s.model_dump(by_alias=True), **change})


BASE = "a" * 40


def problem(p: Pack, base: str | None = BASE) -> dict[str, Any]:
    return dict(
        problem_id=p.name,
        title="p",
        description="d",
        repo_url="test",
        base_sha=base,
        baseline_metric=p.baseline,
        verifier=dict(direction=p.direction, command=["check"], metric_key="x"),
    )


def artifact(
    j: Job,
    p: Pack,
    metric: float,
    *,
    identity: str | None = None,
    replay: str | None = None,
    quorum: int = 3,
    omit: str = "",
    edit: Edit | None = None,
    batch: Sequence[tuple[float, Edit]] = (),
    base: str | None = BASE,
) -> bool:
    """Run one fake pool. ``batch`` gives each replicate its own receipt, the middle one selected."""
    d = j.directory

    def fleet(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        for directory in ("attempts", "receipts", "problems", "transcripts", "relay"):
            (d / "ledger" / directory).mkdir(parents=True)
        (d / "router").mkdir()
        (d / "ledger/problems" / f"{j.pack}.json").write_text(json.dumps(problem(p, base)))
        ts = "2026-01-01T00:00:00Z"
        blank = "0" * 64
        model = j.models[0]
        a = Attempt.model_validate(
            dict(
                attempt_id=blank,
                problem_id=j.pack,
                base_sha=base,
                contributor_id="test",
                model=dict(family="test", model_name=model),
                hypothesis=identity or j.run_id,
                patch_diff="change",
                created_at=ts,
            )
        )
        aid = compute_attempt_id(a)
        (d / f"ledger/attempts/{aid}.json").write_text(
            a.model_copy(update={"attempt_id": aid}).model_dump_json()
        )
        r = VerificationReceipt.model_validate(
            dict(
                receipt_id=blank,
                attempt_id=aid,
                problem_id=j.pack,
                verdict="pass",
                metric_value=metric,
                evidence_level=2,
                sandbox_kind="openswarm_firecracker",
                security_acceptance=True,
                stdout_sha256=blank,
                stderr_sha256=blank,
                duration_seconds=1,
                environment_digest=blank,
                replayed_from_base_sha=a.base_sha,
                verified_at=ts,
            )
        )
        contract = ProblemSpec.model_validate(problem(p, base))
        if edit is not None:
            r = edit(r, contract, a)
        samples = [
            seal(change(r.model_copy(update=dict(metric_value=value)), contract, a))
            for value, change in batch
        ] or [seal(r)] * quorum
        for sample in samples:
            (d / f"ledger/receipts/{sample.receipt_id}.json").write_text(sample.model_dump_json())
        r = samples[len(samples) // 2]
        key = r.receipt_id
        runs = [
            dict(
                # The live transcript names the run that a signed receipt names.
                run_id=sample.run_id
                if sample.run_id and (batch or i == 0)
                else f"{replay or j.run_id}-{i}",
                receipt_id=sample.receipt_id,
                metric=sample.metric_value,
            )
            for i, sample in enumerate(samples)
        ]
        relay = [[sample.receipt_id for sample in samples]]
        (d / f"ledger/relay/{j.pack}.json").write_text(json.dumps(relay))
        (d / f"ledger/transcripts/{aid}.json").write_text(
            json.dumps(
                dict(
                    schema="swarmlab.live-transcript.v2",
                    trajectory_id=aid,
                    attempt_id=aid,
                    receipt_id=key,
                    problem_id=j.pack,
                    replicates=len(samples),
                    transcript=dict(witness_runs=runs),
                )
            )
        )
        (d / "status.json").write_text(
            json.dumps(
                dict(
                    run_id=j.run_id,
                    episodes_target=1,
                    started_at=ts,
                    updated_at=ts,
                    summary=dict(episodes_finished=1, submitted=1, legs=[dict(attempt_id=aid)]),
                )
            )
        )
        rollout = j.run_id + "-abcde012-000000"
        events: list[tuple[str, dict[str, Any]]] = [
            ("vm.lifecycle", dict(phase="started")),
            ("llm.turn", {}),
            (
                "oracle.verdict",
                dict(
                    attempt_id=aid,
                    receipt_id=key,
                    verdict="pass",
                    metric_value=r.metric_value,
                    security_acceptance=True,
                    evidence_level=int(r.evidence_level),
                    replicates=len(samples),
                ),
            ),
            ("vm.lifecycle", dict(phase="deleted")),
        ]
        with TelemetryStore(d / "telemetry.sqlite") as db:
            for i, (kind, data) in enumerate(events):
                if kind != omit:
                    db.append(
                        j.run_id,
                        kind=kind,
                        tick=i,
                        ts_ms=i * 1000,
                        model_id=model,
                        vm_id=rollout + "-vm",
                        payload=dict(rollout_id=rollout, problem_id=j.pack, **data),
                    )
            db.append(
                j.run_id, kind="run.lifecycle", tick=9, ts_ms=9000, payload=dict(phase="finished")
            )
        (d / "router/events.jsonl").write_text(
            json.dumps(
                dict(
                    http=200,
                    paid_nusd=500000000,
                    equiv_cost_usd=2,
                    prompt_tokens=12,
                    completion_tokens=1,
                )
            )
        )
        return subprocess.CompletedProcess(j.argv, 0)

    with patch("swarmlab.rsi.bakeoff.subprocess.run", side_effect=fleet):
        return execute(j, p, _problem(problem(p, base), p))


@pytest.mark.parametrize("transfer", [False, True])
def test_report(tmp_path: Path, transfer: bool) -> None:
    s = spec()
    packs = {p.name: p for p in s.packs}
    for j in plan(s, tmp_path):
        assert artifact(
            j, packs[j.pack], 90 if j.arm == "new" and (transfer or j.pack == "one") else 99
        )
    result = report(s, tmp_path)
    comparison = result["comparisons"]["new"]
    assert comparison["significant"] and comparison["sampling"] == "unseeded"
    assert comparison["exploratory_win"] is transfer
    assert comparison["promote"] is False
    assert comparison["transfer"] == (["one", "two"] if transfer else ["one"])
    assert result["arms"]["base"]["verified_gains"] == 0
    assert not result["arms"]["base"]["pareto"]
    row = result["arms"]["new"]
    assert row["verified_gains"] == (16 if transfer else 8)
    assert row["solve_rate"] == row["submit_rate"] == 1
    assert (row["tokens"], row["turns"], row["cash_usd"], row["vm_seconds"]) == (208, 16, 8, 48)
    pool = result["pools"][1]
    assert (pool["best_metric"], pool["relative_improvement"], pool["improvement_per_100"]) == (
        90,
        0.1,
        5,
    )
    assert len(pool["improvements"][0]["receipt_ids"]) == 3
    write_report(result, tmp_path)
    assert "hidden" not in (tmp_path / "report.json").read_text()
    assert "new\t32" in (tmp_path / "pareto.tsv").read_text()


def test_sign_test() -> None:
    ties = paired_test([0] * 5 + [50] * 3)
    assert ties["p_value"] == 0.125 and not ties["significant"]
    assert not paired_test([1] * 7)["significant"]
    assert paired_test([0] * 8)["p_value"] == 1
    assert paired_test([1] * 8)["significant"]
    assert not paired_test([-1] * 8)["significant"]
    assert paired_test([1] * 7 + [-20])["p_value"] == 129 / 256
    assert not paired_test([1] * 8, alpha=0.001)["significant"]
    assert not paired_test([1] * 5 + [0] * 3, min_nonzero_pairs=6)["significant"]
    assert paired_test([1] * 17) == paired_test([1] * 17)


@pytest.mark.parametrize(
    ("quorum", "floor", "wins"), [(3, "limited", 1), (2, "limited", 0), (3, "verified_oracle", 0)]
)
def test_quorum_uses_observations_not_files(
    tmp_path: Path, quorum: int, floor: str, wins: int
) -> None:
    s = spec()
    p = s.packs[0].model_copy(
        update=dict(direction="maximize", min_witness_replicates=3, evidence_floor=floor)
    )
    j = plan(s.model_copy(update=dict(packs=(p,))), tmp_path)[0]
    assert artifact(j, p, 105, quorum=quorum)
    assert len(list((j.directory / "ledger/receipts").glob("*.json"))) == 1
    assert ingest(j, p)["verified_gains"] == wins
    next((j.directory / "ledger/receipts").glob("*.json")).rename(
        j.directory / "ledger/receipts/wrong.json"
    )
    with pytest.raises(ValueError, match="binding"):
        ingest(j, p)


@pytest.mark.parametrize("change", ["duplicate", "metric", "replace"])
def test_replay_binding(tmp_path: Path, change: str) -> None:
    s = spec()
    j = plan(s, tmp_path)[0]
    p = s.packs[0]
    assert artifact(j, p, 90)
    path = next((j.directory / "ledger/transcripts").glob("*.json"))
    t = json.loads(path.read_text())
    runs = t["transcript"]["witness_runs"]
    if change == "duplicate":
        runs[1] = runs[0]
    elif change == "metric":
        runs[1]["metric"] = 1
    else:
        runs[1]["run_id"] = "another-run"
    path.write_text(json.dumps(t))
    with pytest.raises(ValueError, match=r"duplicate|outcome|changed"):
        ingest(j, p)


@pytest.mark.parametrize("reuse", ["identity", "replay"])
def test_no_evidence_reuse(tmp_path: Path, reuse: str) -> None:
    s = spec()
    for j in plan(s, tmp_path):
        if j.arm == "base" and j.pack == "one" and j.seed in (0, 1):
            assert artifact(
                j,
                s.packs[0],
                90,
                identity="shared" if reuse == "identity" else None,
                replay="shared" if reuse == "replay" else None,
            )
    result = report(s, tmp_path)
    assert len([r for r in result["pools"] if "reused" in r["failure"]]) == 2
    assert result["arms"]["base"]["verified_gains"] == 0


# Lost telemetry ------------------------------------------------------------


def export(job: Job, events: list[dict[str, Any]]) -> None:
    """Give the pool an export instead of its database, which is set aside."""
    stored = job.directory / "telemetry.sqlite"
    if stored.exists():
        stored.rename(stored.with_name("kept"))
    text = "".join(json.dumps(event) + "\n" for event in events)
    (job.directory / "events.jsonl").write_text(text)


def edit_store(job: Job, *statements: str) -> None:
    with contextlib.closing(sqlite3.connect(job.directory / "telemetry.sqlite")) as db, db:
        for statement in statements:
            db.execute(statement)


def whole(job: Job) -> str:
    try:
        return "" if list(closed_events(job)) else "empty"
    except InvalidPool as exc:
        return str(exc)


@pytest.fixture
def pool(tmp_path: Path) -> tuple[Job, Pack]:
    s = spec()
    job = plan(s, tmp_path)[0]
    assert artifact(job, s.packs[0], 90)
    return job, s.packs[0]


@pytest.mark.parametrize("seq", [1, 2, 4, 5])
def test_a_pool_with_a_lost_event_is_refused(pool: tuple[Job, Pack], seq: int) -> None:
    job, pack = pool
    edit_store(job, f"DELETE FROM events WHERE seq = {seq}")
    reason = "no finish" if seq == 5 else "events are missing"
    assert reason in whole(job)
    with pytest.raises(InvalidPool, match=f"telemetry_incomplete: .*{reason}"):
        ingest(job, pack)


def test_only_a_lifecycle_event_is_a_finish(pool: tuple[Job, Pack]) -> None:
    job, _ = pool
    *events, last = pool_events(job)
    export(job, [*events, dict(last, kind="metric.sample")])
    assert "no finish" in whole(job)


def test_an_export_is_judged_as_it_is_and_never_hides_the_database(pool: tuple[Job, Pack]) -> None:
    job, _ = pool
    stored = job.directory / "telemetry.sqlite"
    events = list(pool_events(job))
    export(job, events)
    assert not whole(job)
    export(job, [{key: e[key] for key in e if key != "seq"} for e in events])
    assert "events are missing" in whole(job)  # Not numbered again.
    export(job, events)
    stored.with_name("kept").rename(stored)
    edit_store(job, "DELETE FROM events WHERE seq = 2")
    assert "events are missing" in whole(job)  # The whole export does not count here.


def test_the_finish_of_another_run_does_not_close_a_pool(pool: tuple[Job, Pack]) -> None:
    job, _ = pool
    *events, last = pool_events(job)
    export(job, [*events, dict(last, run_id="other")])
    assert len(list(pool_events(job))) == 5  # Accounting still sees what was recorded.
    assert whole(job) == "mixed or corrupt telemetry" and not gap_tracked(job)


@pytest.mark.parametrize("marked", [False, True])
def test_an_old_pool_stays_valid_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marked: bool
) -> None:
    real = TelemetryStore.append

    def append(self: TelemetryStore, run_id: str, **fields: Any) -> Any:
        if not self.count_events(run_id):
            start = {"phase": "started", "gap_tracking": 1} if marked else {"phase": "started"}
            real(self, run_id, kind="run.lifecycle", tick=0, ts_ms=0, payload=start)
        return real(self, run_id, **fields)

    monkeypatch.setattr(TelemetryStore, "append", append)
    s = spec()
    job = plan(s, tmp_path)[0]
    assert artifact(job, s.packs[0], 90)
    row = ingest(job, s.packs[0])
    assert row["verified_gains"] == 1
    assert any("gap tracking" in text for text in row["warnings"]) is not marked
    # The warnings, here also one about the router, are not added to the caller's observations.
    assert any("router rows" in text for text in row["warnings"])
    digest = json.loads(job.manifest.read_text().splitlines()[0])["problem_digest"]
    seen = observe_pool(job, s.packs[0], digest)
    with patch("swarmlab.rsi.bakeoff.observe_pool", return_value=seen):
        assert ingest(job, s.packs[0]) == ingest(job, s.packs[0]) == row


def test_router_and_invalid_pairs(tmp_path: Path) -> None:
    s = spec()
    p = s.packs[0]
    jobs = plan(s, tmp_path)
    a, b = jobs[:2]
    assert artifact(a, p, 50) and artifact(b, p, 97)
    first = a.directory / "router/events.jsonl"
    success = json.loads(first.read_text())
    first.write_text(
        json.dumps(success)
        + "\n"
        + json.dumps(dict(http=503, paid_nusd=None, reservation_nusd=250000000))
    )
    row = ingest(a, p)
    assert row["cash_usd"] == 0.75 and row["estimated_charges"] == 1
    assert row["improvement_per_100"] > ingest(b, p)["improvement_per_100"]
    first.write_text(json.dumps(dict(success, equiv_cost_usd=3)))
    assert report(s, tmp_path)["pools"][0]["failure"] == "over budget"
    first.write_text("")
    result = report(s, tmp_path)
    assert "unpriced" in result["pools"][0]["failure"]
    comparison = result["comparisons"]["new"]
    assert len(comparison["failed_pairs"]) == 16 and not comparison["promote"]
    assert comparison["p_value"] == 1 and all(
        pair["outcome"] == "loss" for pair in comparison["failed_pairs"]
    )
    write_report(result, tmp_path)


@pytest.mark.parametrize("omit", ["oracle.verdict", "vm.lifecycle", "llm.turn"])
def test_interrupted_or_incomplete_pool_cannot_be_replaced(tmp_path: Path, omit: str) -> None:
    s = spec()
    j = plan(s, tmp_path)[0]
    p = s.packs[0]
    artifact(j, p, 90, omit=omit)
    row = report(s, tmp_path)["pools"][0]
    assert row["valid"] is (omit != "oracle.verdict")
    if row["valid"]:
        assert row["warnings"]
    j.directory.rename(tmp_path / "discarded")
    with pytest.raises(FileExistsError):
        artifact(j, p, 90)


def test_manifest_and_symlinks(tmp_path: Path) -> None:
    s = spec()
    j = plan(s, tmp_path)[0]
    p = s.packs[0]
    assert artifact(j, p, 90)
    with pytest.raises(ValueError, match="wrong planned"):
        ingest(j.model_copy(update=dict(seed=88)), p)
    status = j.directory / "status.json"
    status.rename(tmp_path / "outside")
    status.symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="symlink"):
        ingest(j, p)
    (tmp_path / "report.json").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="symlink"):
        write_report(report(s, tmp_path), tmp_path)


@pytest.mark.parametrize("failure", ["budget", "K"])
def test_reuse_before_late_failure(tmp_path: Path, failure: str) -> None:
    s = spec()
    if failure == "K":
        s = s.model_copy(update=dict(arms=(s.arms[0], s.arms[1].model_copy(update=dict(k=2)))))
    a, b = plan(s, tmp_path)[:2]
    assert a.arm == "base" and b.arm == "new"
    for job in (a, b):
        assert artifact(job, s.packs[0], 90, replay="shared")
    if failure == "budget":
        path = b.directory / "router/events.jsonl"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), equiv_cost_usd=3)))
    assert all(
        not r["valid"] and "reused" in r["failure"] for r in report(s, tmp_path)["pools"][:2]
    )


def test_failed_pairs_block_significant_maximize_win(tmp_path: Path) -> None:
    s = spec()
    p = s.packs[0].model_copy(update=dict(direction="maximize"))
    s = s.model_copy(update=dict(packs=(p,)))
    for j in plan(s, tmp_path):
        if j.arm == "base" or j.seed < 5:
            assert artifact(j, p, 100 if j.arm == "base" else 500)
    comparison = report(s, tmp_path)["comparisons"]["new"]
    assert comparison["significant"] and len(comparison["failed_pairs"]) == 3
    assert not comparison["exploratory_win"]


def test_failed_variant_no_better_than_zero_gain(tmp_path: Path) -> None:
    s = spec()
    p = s.packs[0].model_copy(update=dict(direction="maximize"))
    s = s.model_copy(update=dict(packs=(p,)))
    for j in plan(s, tmp_path):
        if j.seed < 2 and (j.arm == "base" or j.seed == 0):
            assert artifact(j, p, 400 if j.arm == "base" else 100)
    comparison = report(s, tmp_path)["comparisons"]["new"]
    assert comparison["pack_deltas"][p.name][:2] == [-3, -3]


# Signed evidence -----------------------------------------------------------

OTHER_KEY = ed25519.keypair_from_seed(b"\x08" * 32)
HIGH = (EvidenceLevel.REPLICATED, EvidenceLevel.VERIFIED_ORACLE)
SIGNATURE = ("signature_hex", "signer_pubkey_hex", "hostile_set_sha256", "hostile_attestations")


def gains(
    tmp_path: Path,
    edit: Edit,
    floor: str = "limited",
    pins: tuple[str, ...] = (),
    base: str | None = BASE,
) -> int:
    """Run one pool whose only receipt went through ``edit``, and count its verified gains."""
    s = spec()
    p = s.packs[0].model_copy(update=dict(evidence_floor=floor))
    extra = tuple(arg for pin in pins for arg in ("--witness-pubkey", pin))
    j = plan(s.model_copy(update=dict(packs=(p,), extra_args=extra)), tmp_path)[0]
    assert artifact(j, p, 90, quorum=1, edit=edit, base=base)
    before = {f: f.read_bytes() for f in (j.directory / "ledger").rglob("*.json")}
    row = ingest(j, p)
    assert before == {f: f.read_bytes() for f in (j.directory / "ledger").rglob("*.json")}
    assert row["submits"] == 1 and row["solves"] == row["verified_gains"]
    return row["verified_gains"]


def level_to(level: EvidenceLevel) -> Edit:
    return lambda r, _p, _a: r.model_copy(update=dict(evidence_level=level))


def signing(level: EvidenceLevel, run: str = "run", **options: Any) -> Edit:
    """An honest signed receipt at ``level``, unless ``options`` say otherwise."""
    options = dict(hostile=(REJECT_CMD,), run_id=run) | options

    def edit(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
        return sign_receipt(r.model_copy(update=dict(evidence_level=level)), p, a, **options)

    return edit


def then(edit: Edit, **changes: object) -> Edit:
    return lambda r, p, a: seal(edit(r, p, a).model_copy(update=changes))


@pytest.mark.parametrize("level", HIGH)
def test_current_proof_counts_at_every_floor(tmp_path: Path, level: EvidenceLevel) -> None:
    pinned = (WITNESS_KEY.public_key_hex,)
    for i, pins in enumerate(((), pinned, (f"Witness-A.={pinned[0]}",))):
        for floor in ("limited", level.name.lower()):
            assert gains(tmp_path / f"{i}{floor}", signing(level), floor, pins) == 1


@pytest.mark.parametrize("level", HIGH)
@pytest.mark.parametrize("floor", ["limited", "same"])
def test_unproven_high_level_earns_nothing(
    tmp_path: Path, level: EvidenceLevel, floor: str
) -> None:
    good, limited = signing(level), signing(EvidenceLevel.LIMITED, hostile=())
    cases = dict(
        unsigned=level_to(level),
        legacy=signing(level, legacy=True),
        stripped=then(good, **dict.fromkeys(SIGNATURE)),
        no_proof=then(good, hostile_attestations=None),
        tampered_label=then(limited, evidence_level=level),
        tampered_signature=then(good, signature_hex="1" * 128),
    )
    want = level.name.lower() if floor == "same" else floor
    found = {name: gains(tmp_path / name, edit, want) for name, edit in cases.items()}
    assert found == dict.fromkeys(cases, 0)


def test_limited_evidence_keeps_its_rule(tmp_path: Path) -> None:
    limited = EvidenceLevel.LIMITED
    pins = (WITNESS_KEY.public_key_hex,)
    plain, signed = level_to(limited), signing(limited, hostile=())
    assert gains(tmp_path / "unsigned", plain) == 1
    assert gains(tmp_path / "signed", signed, pins=pins) == 1
    # With pins fleet requires a signature at every level, and so does the score.
    assert gains(tmp_path / "unsigned-pinned", plain, pins=pins) == 0
    # A present signature must be valid, and a committed suite needs its results.
    assert gains(tmp_path / "broken", then(signed, signature_hex="1" * 128)) == 0
    assert gains(tmp_path / "legacy", signing(limited, legacy=True)) == 0


@pytest.mark.parametrize("level", (EvidenceLevel.LIMITED, *HIGH))
def test_only_a_pinned_key_counts(tmp_path: Path, level: EvidenceLevel) -> None:
    foreign = signing(level, key=OTHER_KEY)
    trusted, daemon = WITNESS_KEY.public_key_hex, "d" * 32
    assert gains(tmp_path / "unpinned", foreign) == 1
    for i, pins in enumerate(
        (
            (trusted,),
            (f"host={trusted}",),
            # A pin for this daemon is not excused by another host that has the key.
            (f"{daemon}={trusted}", f"host={OTHER_KEY.public_key_hex}"),
        )
    ):
        assert gains(tmp_path / str(i), foreign, pins=pins) == 0
    assert gains(tmp_path / "two", foreign, pins=(trusted, OTHER_KEY.public_key_hex)) == 1


@pytest.mark.parametrize("level", (EvidenceLevel.LIMITED, *HIGH))
def test_proof_is_bound_to_its_patch_and_command(tmp_path: Path, level: EvidenceLevel) -> None:
    """The signature does not cover attempt_id, so a valid proof can be moved to another patch."""

    def other_patch(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
        return signing(level)(r, p, a.model_copy(update=dict(patch_diff="another change")))

    def other_command(r: VerificationReceipt, p: ProblemSpec, a: Attempt) -> VerificationReceipt:
        weak = p.verifier.model_copy(update=dict(command=("true",)))
        return signing(level)(r, p.model_copy(update=dict(verifier=weak)), a)

    assert gains(tmp_path / "patch", other_patch) == 0
    assert gains(tmp_path / "command", other_command) == 0


def skip_base_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load records with any base, as ``model_construct`` would."""
    for model in (ProblemSpec, Attempt, VerificationReceipt):
        name = "replayed_from_base_sha" if model is VerificationReceipt else "base_sha"
        real: Callable[[object], Any] = model.model_validate

        def load(raw: Any, model: Any = model, name: str = name, real: Any = real) -> Any:
            fields = dict(raw)
            return model.model_construct(
                **{**dict(real({**fields, name: BASE})), name: fields[name]}
            )

        def load_json(raw: str | bytes, load: Any = load) -> Any:
            return load(json.loads(raw))

        monkeypatch.setattr(model, "model_validate", load)
        monkeypatch.setattr(model, "model_validate_json", load_json)


@pytest.mark.parametrize("level", (EvidenceLevel.LIMITED, *HIGH))
def test_a_blank_base_earns_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level: EvidenceLevel
) -> None:
    edits = dict(signed=signing(level), plain=level_to(EvidenceLevel.LIMITED))
    # Seven spaces are long enough for the models themselves.
    for name, edit in edits.items():
        assert gains(tmp_path / name, edit, base=" " * 7) == 0
    skip_base_checks(monkeypatch)
    for name, edit in edits.items():
        assert gains(tmp_path / f"{name}-control", edit) == 1
        for index, base in enumerate(("", None)):
            assert gains(tmp_path / f"{name}-{index}", edit, base=base) == 0


def test_one_signed_run_cannot_fill_a_quorum(tmp_path: Path) -> None:
    s = spec()
    p = s.packs[0].model_copy(update=dict(min_witness_replicates=3))
    j = plan(s.model_copy(update=dict(packs=(p,))), tmp_path)[0]
    assert not artifact(j, p, 90, edit=signing(EvidenceLevel.VERIFIED_ORACLE))
    with pytest.raises(ValueError, match="replay outcome mismatch"):
        ingest(j, p)


@pytest.mark.parametrize("level", HIGH)
def test_signed_quorum_needs_every_sample(tmp_path: Path, level: EvidenceLevel) -> None:
    s = spec()
    floor = level.name.lower()
    p = s.packs[0].model_copy(update=dict(min_witness_replicates=3, evidence_floor=floor))
    s = s.model_copy(update=dict(packs=(p,)))

    def score(name: str, bad: Edit | None = None, at: int = 0) -> tuple[int, int, float]:
        j = plan(s, tmp_path / name)[0]
        batch = [(value, signing(level, f"run-{value}")) for value in (88.0, 90.0, 92.0)]
        if bad is not None:
            batch[at] = (batch[at][0], bad)
        assert artifact(j, p, 90, batch=batch)
        assert len(list((j.directory / "ledger/receipts").glob("*.json"))) == 3
        row = ingest(j, p)
        return row["solves"], row["verified_gains"], row["best_metric"]

    assert score("good") == (1, 1, 90)
    # The fleet reports the middle sample, so its valid proof must not cover for the others.
    for at in (0, 2):
        assert score(f"unsigned{at}", level_to(level), at) == (0, 0, 100)
        assert score(f"legacy{at}", signing(level, "old", legacy=True), at) == (0, 0, 100)


def test_pool_sealed_before_the_check_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def trusting(_receipt: VerificationReceipt, *, trusted_pubkeys: object) -> bool:
        return True

    s = spec()
    j, p = plan(s, tmp_path)[0], s.packs[0]
    with monkeypatch.context() as old:
        old.setattr(bakeoff, "receipt_evidence_supported", trusting)
        assert artifact(j, p, 90, quorum=1, edit=level_to(EvidenceLevel.VERIFIED_ORACLE))
        assert ingest(j, p)["verified_gains"] == 1
    row = report(s, tmp_path)["pools"][0]
    assert not row["valid"] and "observations changed" in row["failure"]


@pytest.mark.parametrize(
    "pins", [("--witness-pubkey",), ("--witness-pubkey", "a=1", "--witness-pubkey", "b")]
)
def test_unreadable_pins_are_refused(tmp_path: Path, pins: tuple[str, ...]) -> None:
    s = spec()
    j, p = plan(s, tmp_path)[0], s.packs[0]
    assert not artifact(j.model_copy(update=dict(argv=(*j.argv, *pins))), p, 90)
    sealed = json.loads(j.manifest.read_text().splitlines()[-1])
    assert sealed == {"failure": "invalid Witness key pin"}
