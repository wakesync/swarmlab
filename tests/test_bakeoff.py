import json
from pathlib import Path

import pytest

from swarmlab.contracts import Attempt, VerificationReceipt, compute_attempt_id, compute_receipt_id
from swarmlab.rsi.bakeoff import (
    Job,
    Pack,
    Spec,
    ingest,
    main,
    paired_ci,
    plan,
    report,
    thompson_sample,
    write_report,
)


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
            budget_equiv_usd=32,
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
    assert "--board-db" not in jobs[0].argv and jobs[1].argv.count("a-high") == 2
    config = tmp_path / "spec.yaml"
    config.write_text(
        "budget_equiv_usd: 8\narms: [{name: a, model: m}, {name: b, model: n}]\npacks: [{name: x, problem: x.json, baseline: 1}]"
    )
    assert main([str(config), "--dry-run", "--root", str(tmp_path)]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 16
    assert list(tmp_path.iterdir()) == [config]
    for change in [
        dict(holdout_packs=["two"]),
        dict(extra_args=["--max-budget=5"]),
        dict(seeds=[1] * 8),
    ]:
        with pytest.raises(ValueError):
            Spec.model_validate({**s.model_dump(by_alias=True), **change})


def artifact(j: Job, metric: float, direction: str = "minimize") -> None:
    d = j.directory
    (d / "ledger/attempts").mkdir(parents=True)
    (d / "ledger/receipts").mkdir()
    (d / "router").mkdir()
    (d / "ledger/problems").mkdir()
    (d / "ledger/problems" / f"{j.pack}.json").write_text(
        json.dumps(dict(problem_id=j.pack, base_sha="a" * 40, verifier=dict(direction=direction)))
    )
    ts = "2026-01-01T00:00:00Z"
    blank = "0" * 64
    a = Attempt.model_validate(
        dict(
            attempt_id=blank,
            problem_id=j.pack,
            base_sha="a" * 40,
            contributor_id="test",
            model=dict(family="test", model_name="test"),
            hypothesis="test",
            patch_diff="change",
            created_at=ts,
        )
    )
    aid = compute_attempt_id(a)
    (d / f"ledger/attempts/{aid}.json").write_text(
        a.model_copy(update={"attempt_id": aid}).model_dump_json()
    )
    for i in range(3):
        r = VerificationReceipt.model_validate(
            dict(
                receipt_id=blank,
                attempt_id=aid,
                problem_id=j.pack,
                verdict="pass",
                metric_value=metric if i else 1.0,
                evidence_level=2,
                sandbox_kind="openswarm_firecracker",
                security_acceptance=True,
                stdout_sha256=str(i) * 64,
                stderr_sha256=blank,
                duration_seconds=1,
                environment_digest=blank,
                replayed_from_base_sha=a.base_sha,
                verified_at=ts,
            )
        )
        key = compute_receipt_id(r)
        (d / f"ledger/receipts/{key}.json").write_text(
            r.model_copy(update={"receipt_id": key}).model_dump_json()
        )
    (d / "status.json").write_text(
        json.dumps(
            dict(run_id=j.run_id, episodes_target=1, summary=dict(episodes_finished=1, submitted=1))
        )
    )
    events = [
        dict(kind="vm.lifecycle", vm_id="v", ts_ms=i * 3000, payload=dict(phase=phase))
        for i, phase in enumerate(("started", "deleted"))
    ]
    events.insert(1, dict(kind="llm.turn"))
    (d / "events.jsonl").write_text(
        "\n".join(json.dumps(dict(run_id=j.run_id, **e)) for e in events)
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


@pytest.mark.parametrize("transfer", [False, True])
def test_report(tmp_path: Path, transfer: bool) -> None:
    s = spec()
    for j in plan(s, tmp_path):
        artifact(j, 90 if j.arm == "new" and (transfer or j.pack == "one") else 99)
    result = report(s, tmp_path)
    comparison = result["comparisons"]["new"]
    assert comparison["ci95"][0] > 0 and comparison["promote"] is transfer
    assert result["arms"]["base"]["verified_gains"] == 0
    assert not result["arms"]["base"]["pareto"]
    row = result["arms"]["new"]
    assert row["verified_gains"] == (16 if transfer else 8)
    assert row["solve_rate"] == row["submit_rate"] == 1
    assert (row["tokens"], row["turns"], row["cash_usd"], row["vm_seconds"]) == (208, 16, 8, 48)
    assert len(result["pools"][1]["improvements"][0]["receipt_ids"]) == 3
    write_report(result, tmp_path)
    assert "hidden" not in (tmp_path / "report.json").read_text()
    assert "new\t32" in (tmp_path / "pareto.tsv").read_text()


def test_evidence(tmp_path: Path) -> None:
    j = plan(spec(), tmp_path)[0]
    artifact(j, 105, "maximize")
    p = Pack(name=j.pack, problem="p", baseline=100, direction="maximize")
    assert ingest(j.directory, p)["verified_gains"] == 0
    assert (
        ingest(j.directory, p.model_copy(update={"evidence_floor": "limited"}))["verified_gains"]
        == 1
    )
    next((j.directory / "ledger/receipts").glob("*.json")).rename(
        j.directory / "ledger/receipts/wrong.json"
    )
    with pytest.raises(ValueError, match="binding"):
        ingest(j.directory, p)


def test_sampling() -> None:
    lo, hi = paired_ci([-1, 1] * 4)
    assert lo < 0 < hi
    counts = {"b": (0, 50), "a": (50, 0)}
    assert (
        thompson_sample(counts, 5)
        == thompson_sample(dict(reversed(list(counts.items()))), 5)
        == "a"
    )
    assert {thompson_sample({"a": (0, 0), "b": (0, 0)}, i) for i in range(20)} == {"a", "b"}
    with pytest.raises(ValueError):
        thompson_sample({"a": (-1, 0)}, 1)


def test_cost_normalization_and_incomplete_pairs(tmp_path: Path) -> None:
    s = spec()
    jobs = plan(s, tmp_path)
    for j in jobs:
        artifact(j, 90)
    assert not report(s, tmp_path)["comparisons"]["new"]["promote"]
    for j in jobs:
        if j.arm == "new":
            path = j.directory / "router/events.jsonl"
            event = json.loads(path.read_text())
            event["equiv_cost_usd"] = 1
            path.write_text(json.dumps(event))
    assert report(s, tmp_path)["comparisons"]["new"]["ci95"] == (50, 50)
    first = jobs[0].directory / "router/events.jsonl"
    first.write_text(json.dumps({**json.loads(first.read_text()), "equiv_cost_usd": 3}))
    with pytest.raises(ValueError, match="over budget"):
        report(s, tmp_path)
    first.write_text("")
    with pytest.raises(ValueError, match="unpriced"):
        report(s, tmp_path)
