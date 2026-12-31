"""Phase 1 receipt packager: recomputation, verdicts, hostile inputs and publication."""

import copy
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    canonical_json,
    compute_attempt_id,
)
from swarmlab.harness._secret_guard import detect_credential
from swarmlab.telemetry import phase1_packager as p
from swarmlab.telemetry.store import TelemetryStore
from witness_signing import WITNESS_KEY, seal, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/package_phase1_receipts.py"
KEY = WITNESS_KEY.public_key_hex
NOW = datetime(2026, 1, 1, tzinfo=UTC)
START = 1_760_000_000
BASE = "a" * 40
FILES = {"summary.json", "SUMMARY.md", "curves.svg", "bundle_manifest.json"}
HOME = "/" + "home/someone/run"
TOKEN = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"

type Json = dict[str, Any]


def put(path: Path, data: str | bytes) -> None:
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    path.chmod(0o644)


def problem(
    direction: str = "minimize", base: str = BASE, command: tuple[str, ...] = ("bench", "--json")
) -> ProblemSpec:
    return ProblemSpec(
        problem_id="demo-problem",
        title="Demo",
        description="Demo",
        repo_url="https://example.invalid/demo",
        base_sha=base,
        verifier=VerifierSpec(
            command=command, metric_key="m", direction=MetricDirection(direction)
        ),
        baseline_metric=10.0,
    )


def with_verifier(**changes: object) -> ProblemSpec:
    spec = problem()
    return spec.model_copy(update={"verifier": spec.verifier.model_copy(update=changes)})


def attempt(
    arm: str, episode: int, patch: str, parent: str | None = None, base: str = BASE
) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id="demo-problem",
        parent_attempt_id=parent,
        base_sha=base,
        contributor_id=arm,
        model=ModelInfo(family="demo", model_name="demo"),
        hypothesis=f"episode {episode}",
        patch_diff=patch,
        created_at=NOW,
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def receipt(spec: ProblemSpec, item: Attempt, metric: float, signed: bool) -> VerificationReceipt:
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=item.attempt_id,
        problem_id=item.problem_id,
        verdict=Verdict.PASS,
        metric_value=metric,
        evidence_level=EvidenceLevel.LIMITED,
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        stdout_sha256="1" * 64,
        stderr_sha256="2" * 64,
        duration_seconds=1.0,
        environment_digest="3" * 64,
        replayed_from_base_sha=item.base_sha,
        verified_at=NOW,
    )
    return sign_receipt(draft, spec, item) if signed else seal(draft)


# (metric or None for a rejected episode, promoted, patch text)
type Episode = tuple[float | None, bool, str]


def episodes(final: float, middle: float = 9.0) -> list[Episode]:
    return [(middle, True, f"first {final}"), (None, False, ""), (final, True, f"last {final}")]


def write_arm(
    folder: Path,
    arm: str,
    plan: list[Episode],
    *,
    direction: str = "minimize",
    signed: bool = True,
    finished: bool = True,
    spend: float = 30.0,
    spec: ProblemSpec | None = None,
    work_base: str | None = None,
    ledger_parents: dict[int, str] | None = None,
    verdicts: tuple[tuple[str, bool | None], ...] = (("pass", True),),
) -> None:
    folder.mkdir()
    spec = spec or problem(direction)
    records: list[Json] = [{"kind": "problems", "record": spec.model_dump(mode="json")}]
    run = f"run-{arm}"
    with TelemetryStore(folder / "telemetry.sqlite") as store:

        def emit(kind: str, second: int, payload: Json) -> None:
            store.append(
                run, kind=kind, tick=second, ts_ms=(START + second) * 1000, payload=payload
            )

        width = 1 if arm == p.SOLO else 6
        emit("run.lifecycle", 0, {"phase": "started", "concurrency": width, "max_budget_usd": 60.0})
        best: str | None = None
        for index, (metric, promoted, patch) in enumerate(plan, 1):
            second = index * 60
            emit("llm.turn", second - 30, {"prompt_tokens": 90, "completion_tokens": 10})
            parent = (ledger_parents or {}).get(index, best)
            base = work_base or spec.base_sha
            item = attempt(arm, index, patch, parent, base) if metric is not None else None
            if item is not None and metric is not None:
                records.append({"kind": "attempts", "record": item.model_dump(mode="json")})
                proof = receipt(spec, item, metric, signed).model_dump(mode="json")
                records.append({"kind": "receipts", "record": proof})
                for verdict, accepted in verdicts:
                    decision: Json = {"attempt_id": item.attempt_id, "verdict": verdict}
                    if accepted is not None:
                        decision["security_acceptance"] = accepted
                    emit("oracle.verdict", second - 1, decision)
            emit(
                "leg.completed",
                second,
                {
                    "problem_id": "demo-problem",
                    "attempt_id": item.attempt_id if item else None,
                    "parent_attempt_id": best if item else None,
                    "metric": metric,
                    "promoted": promoted,
                    "replicates": 1 if item else 0,
                    "stop_reason": "submitted" if item else "no_patch",
                    "result_niche_key": f"{HOME}/{index}" if item else None,
                },
            )
            if item is not None and promoted:
                best = item.attempt_id
        if arm == p.SWARM:
            emit("board.post", 100, {"tag": "FINDING"})
            emit("board.read", 101, {"count": 1})
        if finished:
            emit("run.lifecycle", 200, {"phase": "finished"})
    meta: Json = {
        "arm": arm,
        "run_id": run,
        "status": "done",
        "returncode": 0,
        "started_epoch_s": START,
        "finished_epoch_s": START + 240,
        "wall_s": 240.0,
        "router_before": {"requests": 5, "equiv_cost_usd": 100.0},
        "router_after": {"requests": 8, "equiv_cost_usd": 100.0 + spend},
    }
    put(folder / "meta.json", json.dumps(meta))
    put(folder / "ledger.jsonl", "".join(canonical_json(r) + "\n" for r in records))
    for path in folder.iterdir():
        path.chmod(0o644)


def write_config(root: Path, **changes: object) -> None:
    config: Json = {
        "problem_id": "demo-problem",
        "baseline_metric": 10.0,
        "direction": "minimize",
        "episodes": 3,
        "parallel_concurrency": 6,
        "max_budget_usd": 60.0,
        "created_utc": "2026-01-01T00:00:00Z",
    }
    put(root / "config.json", json.dumps(config | changes))


def experiment(root: Path, a: float = 7.0, b: float = 6.0, c: float = 5.0, **options: Any) -> Path:
    folder = root / "experiment"
    folder.mkdir()
    write_config(folder, direction=options.get("direction", "minimize"))
    for arm, final in ((p.SOLO, a), (p.PARALLEL, b), (p.SWARM, c)):
        middle = 11.0 if options.get("direction") == "maximize" else 9.0
        write_arm(folder / arm, arm, episodes(final, middle), **options)
    return folder


def build(folder: Path, *keys: str) -> p.Summary:
    return p.build_summary(folder, detect_credential, keys or (KEY,))


def edit_json(path: Path, change: Callable[[Json], object]) -> None:
    value = json.loads(path.read_text())
    change(value)
    put(path, json.dumps(value))


def edit_ledger(folder: Path, change: Callable[[list[Json]], object]) -> None:
    path = folder / "ledger.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    change(rows)
    put(path, "".join(json.dumps(row) + "\n" for row in rows))


def rewrite_swarm(folder: Path, plan: list[Episode] | None = None, **options: Any) -> None:
    """Replace the winning swarm arm with one built from ``options``."""
    arm = folder / p.SWARM
    for path in arm.iterdir():
        path.unlink()
    arm.rmdir()
    write_arm(arm, p.SWARM, plan or episodes(5.0), **options)


def refused(folder: Path) -> p.Summary:
    """Build a bundle that must neither declare a winner nor exit cleanly."""
    summary = build(folder)
    assert summary.exit_code == 1
    assert summary.verdict in ("UNVERIFIED_PROVENANCE", "DISCREPANCY")
    return summary


def snapshot(folder: Path) -> dict[str, bytes]:
    return {str(f.relative_to(folder)): f.read_bytes() for f in folder.rglob("*") if f.is_file()}


# Verdicts ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("direction", "metrics", "verdict", "advantages"),
    [
        ("minimize", (7.0, 6.0, 5.0), "SWARM_WINS", (2.0, 1.0)),
        ("minimize", (5.0, 6.0, 7.0), "NO_SWARM_EDGE", (-2.0, -1.0)),
        ("minimize", (5.0, 7.0, 6.0), "NO_SWARM_EDGE", (-1.0, 1.0)),
        ("minimize", (5.0, 6.0, 5.0), "TIE", (0.0, 1.0)),
        ("maximize", (15.0, 16.0, 17.0), "SWARM_WINS", (2.0, 1.0)),
        ("maximize", (17.0, 16.0, 15.0), "NO_SWARM_EDGE", (-2.0, -1.0)),
    ],
)
def test_verdict_and_exact_deltas(
    tmp_path: Path,
    direction: str,
    metrics: tuple[float, float, float],
    verdict: str,
    advantages: tuple[float, float],
) -> None:
    summary = build(experiment(tmp_path, *metrics, direction=direction))
    assert summary.discrepancies == ()
    assert (summary.verdict, summary.exit_code) == (verdict, 0)
    assert summary.comparison is not None
    found = summary.comparison
    assert (found.advantage_over_solo, found.advantage_over_parallel) == advantages
    # A loss is printed with its sign, not hidden.
    assert f"{advantages[0]:+.6g}" in p.render_markdown(summary)


def test_noise_floor_makes_a_small_edge_a_tie(tmp_path: Path) -> None:
    folder = experiment(tmp_path, 7.0, 6.0, 5.99)
    assert build(folder).verdict == "SWARM_WINS"
    write_config(folder, noise_floor_ratio=0.01)
    assert build(folder).verdict == "TIE"


def test_curves_and_measures_come_from_the_raw_arm(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    shared = "same patch"
    (folder / p.SWARM / "ledger.jsonl").unlink()
    for path in (folder / p.SWARM).iterdir():
        path.unlink()
    (folder / p.SWARM).rmdir()
    plan: list[Episode] = [(9.5, False, shared), (9.4, False, shared), (5.0, True, "new")]
    write_arm(folder / p.SWARM, p.SWARM, plan)
    arm = build(folder).arms[p.SWARM]
    assert [(x.episode, x.wall_min, x.best) for x in arm.curve] == [
        (1, 1.0, 10.0),
        (2, 2.0, 10.0),
        (3, 3.0, 5.0),
    ]
    assert [round(x.spend_usd or 0, 9) for x in arm.curve] == [10.0, 20.0, 30.0]
    assert (arm.spend_usd, arm.router_requests, arm.wall_min) == (30.0, 3, 4.0)
    assert (arm.patches.duplicates, arm.patches.dead_end_repeats) == (1, 1)
    assert arm.patches.duplicate_rate == 1 / 3
    assert (arm.niches.count, arm.board_posts, arm.board_reads, arm.promotions) == (3, 1, 1, 1)


def test_equal_spend_uses_the_cheapest_arm(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    edit_json(
        folder / p.SWARM / "meta.json",
        lambda m: m["router_after"].update(equiv_cost_usd=190.0),
    )
    summary = build(folder)
    assert summary.verdict == "SWARM_WINS"
    assert summary.equal_spend is not None
    # The swarm had spent 30 of its 90 dollars after one episode, at metric 9.
    assert summary.equal_spend.spend_usd == 30.0
    assert summary.equal_spend.comparison.swarm == 9.0
    assert summary.equal_spend.comparison.outcome == "NO_SWARM_EDGE"
    assert summary.arms[p.SWARM].over_budget is True
    assert "At equal spend the outcome is NO_SWARM_EDGE instead." in p.render_markdown(summary)


# Incomplete arms -----------------------------------------------------------


def test_missing_arm_is_incomplete_with_no_winner(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    (folder / p.SOLO).rename(tmp_path / "elsewhere")
    summary = build(folder)
    assert (summary.verdict, summary.exit_code) == ("INCOMPLETE", 2)
    assert summary.comparison is None and summary.equal_spend is None
    assert "WINS" not in "".join(
        data.decode() for data in p.render_bundle(summary, detect_credential).values()
    )


def test_unfinished_failed_or_short_arm_is_incomplete(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    meta = folder / p.SOLO / "meta.json"
    original = meta.read_bytes()
    edit_json(meta, lambda m: m.update(returncode=1))
    assert build(folder).arms[p.SOLO].incomplete_reasons == ("run_not_successful",)
    put(meta, original)
    write_config(folder, episodes=4)
    assert build(folder).verdict == "INCOMPLETE"
    write_config(folder)
    (folder / p.SOLO).rename(tmp_path / "old")
    write_arm(folder / p.SOLO, p.SOLO, episodes(7.0), finished=False)
    assert build(folder).arms[p.SOLO].incomplete_reasons == ("no_finish_event",)


def test_running_arm_reports_no_spend(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    edit_json(folder / p.SOLO / "meta.json", lambda m: m.pop("router_after"))
    arm = build(folder).arms[p.SOLO]
    assert (arm.spend_usd, arm.spend_basis) == (None, "router_total_pending")


# Provenance ----------------------------------------------------------------


def test_unsigned_receipts_are_never_a_win(tmp_path: Path) -> None:
    summary = build(experiment(tmp_path, signed=False))
    assert (summary.verdict, summary.exit_code) == ("UNVERIFIED_PROVENANCE", 1)
    assert summary.arms[p.SWARM].provenance.unsigned == 2
    assert "They are not a result." in p.render_markdown(summary)


def test_signatures_need_a_pinned_key(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    for keys in ((), ("b" * 64,)):
        summary = p.build_summary(folder, detect_credential, keys)
        assert summary.verdict == "UNVERIFIED_PROVENANCE"
        assert summary.arms[p.SOLO].provenance.unpinned_signatures == 2
    with pytest.raises(p.PackagerError, match="witness key"):
        build(folder, "not-a-key")


def test_promotion_without_receipt_is_unaccepted(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    edit_ledger(folder / p.SWARM, lambda rows: rows.pop())
    summary = build(folder)
    audit = summary.arms[p.SWARM].provenance
    assert summary.verdict == "UNVERIFIED_PROVENANCE"
    assert (audit.promotions_accepted, audit.promotions_unaccepted) == (1, 1)
    assert "missing_receipt" in audit.promotions[-1].reasons


def test_missing_ledger_is_unverified(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    (folder / p.PARALLEL / "ledger.jsonl").unlink()
    assert build(folder).verdict == "UNVERIFIED_PROVENANCE"


def test_edited_receipt_is_refused(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    edit_ledger(folder / p.SWARM, lambda rows: rows[-1]["record"].update(metric_value=1.0))
    with pytest.raises(p.RefusedError, match="does not match its ID"):
        build(folder)


def test_resealed_receipt_fails_its_signature(tmp_path: Path) -> None:
    folder = experiment(tmp_path)

    def forge(rows: list[Json]) -> None:
        item = VerificationReceipt.model_validate(rows[-1]["record"])
        rows[-1]["record"] = seal(item.model_copy(update={"metric_value": 1.0})).model_dump(
            mode="json"
        )

    edit_ledger(folder / p.SWARM, forge)
    summary = build(folder)
    assert summary.arms[p.SWARM].provenance.invalid_signatures == 1
    assert (summary.verdict, summary.exit_code) == ("DISCREPANCY", 1)


def reseal(row: Json, **changes: object) -> None:
    item = VerificationReceipt.model_validate(row["record"])
    row["record"] = seal(item.model_copy(update=changes)).model_dump(mode="json")


MEASURED: list[Episode] = [(9.5, False, "slow"), (None, False, ""), (5.0, True, "fast")]


@pytest.mark.parametrize(
    "changes",
    [
        {"signature_hex": "0" * 128},
        {"stdout_sha256": "9" * 64},
        {"patch_sha256": "9" * 64},
        {"command_sha256": "9" * 64},
    ],
)
def test_forged_receipt_of_an_unpromoted_episode_fails(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    folder = experiment(tmp_path)
    rewrite_swarm(folder, MEASURED)
    assert build(folder).verdict == "SWARM_WINS"
    edit_ledger(folder / p.SWARM, lambda rows: reseal(rows[2], **changes))
    summary = refused(folder)
    audit = summary.arms[p.SWARM].provenance
    assert (audit.verified, audit.invalid_signatures, audit.promotions_unaccepted) == (False, 1, 0)
    assert audit.reasons == ("unverified_measurements", "invalid_signatures")
    assert "no: unverified_measurements, invalid_signatures" in p.render_markdown(summary)


def test_unsigned_unpromoted_measurement_is_unverified(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    rewrite_swarm(folder, MEASURED)
    unsigned = {"signature_hex": None, "signer_pubkey_hex": None}
    edit_ledger(folder / p.SWARM, lambda rows: reseal(rows[2], **unsigned))
    audit = refused(folder).arms[p.SWARM].provenance
    assert audit.reasons == ("unverified_measurements",)


@pytest.mark.parametrize("known", [True, False])
def test_unreferenced_forged_receipt_fails(tmp_path: Path, known: bool) -> None:
    folder = experiment(tmp_path)
    spec, extra = problem(), attempt(p.SWARM, 99, "never ran")
    forged = receipt(spec, extra, 1.0, True).model_dump(mode="json")

    def add(rows: list[Json]) -> None:
        if known:
            rows.append({"kind": "attempts", "record": extra.model_dump(mode="json")})
        rows.append({"kind": "receipts", "record": forged})
        reseal(rows[-1], signature_hex="0" * 128)

    edit_ledger(folder / p.SWARM, add)
    audit = refused(folder).arms[p.SWARM].provenance
    assert audit.reasons == ("invalid_signatures",)
    # An unfinished experiment does not soften a forgery to exit code 2.
    (folder / p.SOLO).rename(tmp_path / "elsewhere")
    summary = build(folder)
    assert (summary.verdict, summary.exit_code) == ("INCOMPLETE", 1)


def test_unsigned_rejected_receipt_without_a_metric_is_allowed(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    extra = attempt(p.SWARM, 99, "hostile")
    draft = receipt(problem(), extra, 1.0, False)
    rejected = {
        "verdict": Verdict.REJECTED_HOSTILE,
        "metric_value": None,
        "evidence_level": EvidenceLevel.UNTESTED,
        "security_acceptance": False,
    }

    def add(rows: list[Json]) -> None:
        rows.append({"kind": "attempts", "record": extra.model_dump(mode="json")})
        rows.append({"kind": "receipts", "record": draft.model_dump(mode="json")})
        reseal(rows[-1], **rejected)

    edit_ledger(folder / p.SWARM, add)
    summary = build(folder)
    assert (summary.verdict, summary.exit_code) == ("SWARM_WINS", 0)
    assert summary.arms[p.SWARM].provenance.unsigned == 1


def test_work_on_another_base_is_unaccepted(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    # The attempt and its signed receipt agree with each other, but not with the problem.
    rewrite_swarm(folder, work_base="b" * 40)
    audit = refused(folder).arms[p.SWARM].provenance
    assert (audit.pinned_signatures, audit.promotions_accepted) == (2, 0)
    assert audit.promotions[0].reasons == ("wrong_base", "receipt_for_other_work")


@pytest.mark.parametrize(
    ("spec", "field"),
    [
        (problem(command=("bench", "--easy")), "verifier.command"),
        (problem(base="b" * 40), "base_sha"),
        (problem().model_copy(update={"repo_url": "https://example.invalid/fork"}), "repo_url"),
        (with_verifier(parse_mode="exit_code"), "verifier.parse_mode"),
        (with_verifier(timeout_seconds=301), "verifier.timeout_seconds"),
        (with_verifier(metric_key="other"), "verifier.metric_key"),
        (problem().model_copy(update={"allowed_paths": (HOME,)}), "allowed_paths"),
        (problem().model_copy(update={"frozen_paths": (HOME,)}), "frozen_paths"),
    ],
)
def test_arms_must_share_one_problem(tmp_path: Path, spec: ProblemSpec, field: str) -> None:
    folder = experiment(tmp_path)
    rewrite_swarm(folder, spec=spec)
    summary = refused(folder)
    assert (summary.verdict, summary.exit_code) == ("DISCREPANCY", 1)
    # The arm is sound on its own. Only the comparison with the others fails.
    assert summary.arms[p.SWARM].provenance.verified
    # The field is named, but neither value is published.
    assert summary.discrepancies == (
        p.Discrepancy("ledger", p.SWARM, f"{field} differs between arms", None, None),
    )
    assert HOME not in repr(summary)


@pytest.mark.parametrize(
    "verdicts",
    [
        (("fail", False), ("pass", True)),
        (("pass", True), ("fail", False)),
        (("pass", None), ("pass", True)),
        (("pass", False), ("pass", True)),
    ],
)
def test_any_rejecting_oracle_verdict_counts(
    tmp_path: Path, verdicts: tuple[tuple[str, bool | None], ...]
) -> None:
    folder = experiment(tmp_path)
    rewrite_swarm(folder, verdicts=(("pass", True), ("pass", True)))
    assert build(folder).verdict == "SWARM_WINS"
    rewrite_swarm(folder, verdicts=verdicts)
    audit = refused(folder).arms[p.SWARM].provenance
    assert audit.promotions[-1].reasons == ("no_accepted_oracle_verdict",)


def test_ledger_parent_from_outside_the_arm_is_flagged(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    solo = attempt(p.SOLO, 1, "first 7.0").attempt_id
    for parent in ("f" * 64, solo):
        rewrite_swarm(folder, ledger_parents={3: parent})
        fields = {(d.source, d.field) for d in refused(folder).discrepancies}
        assert fields == {("ledger", "episode 3 outside parent"), ("ledger", "episode 3 parent")}


def test_parent_from_a_later_episode_is_flagged(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    later = attempt(p.SWARM, 3, "last 5.0").attempt_id
    # Episode 1 claims episode 3 as its parent, which had not run yet.
    plan: list[Episode] = [(9.0, False, "first 5.0"), (None, False, ""), (5.0, True, "last 5.0")]
    rewrite_swarm(folder, plan, ledger_parents={1: later})
    fields = {d.field for d in refused(folder).discrepancies}
    assert "episode 1 outside parent" in fields


def test_live_sqlite_ledger_is_read(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    source = folder / p.SWARM / "ledger.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    source.unlink()
    (folder / p.SWARM / "ledger").mkdir()
    path = folder / p.SWARM / "ledger/ledger.sqlite3"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE records (kind TEXT, id TEXT, body BLOB, PRIMARY KEY (kind, id))")
    for index, row in enumerate(rows):
        body = canonical_json(row["record"]).encode()
        db.execute("INSERT INTO records VALUES (?, ?, ?)", (row["kind"], str(index), body))
    db.commit()
    db.close()
    path.chmod(0o644)
    summary = build(folder)
    assert summary.verdict == "SWARM_WINS"
    assert "ledger/ledger.sqlite3" in summary.arms[p.SWARM].inputs


# Discrepancies -------------------------------------------------------------


def results(summary: p.Summary) -> Json:
    return {
        "problem_id": "demo-problem",
        "verdict": summary.verdict,
        "arms": [
            {
                "arm": "arm_a_strong_solo" if name == p.SOLO else name,
                "episodes_completed": arm.episodes,
                "promotions": arm.promotions,
                "best_verified_s": arm.best_metric,
                "router_equiv_usd": arm.spend_usd,
                "verdict_counts": arm.stop_reasons,
                "curve": [
                    {"episode": x.episode, "best_so_far": x.best, "promoted": x.promoted}
                    for x in arm.curve
                ],
            }
            for name, arm in summary.arms.items()
        ],
    }


def test_matching_results_pass_and_any_drift_is_flagged(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    good = results(build(folder))
    put(folder / "results.json", json.dumps(good))
    assert build(folder).verdict == "SWARM_WINS"

    def drift(change: Callable[[Json], object]) -> None:
        claims = copy.deepcopy(good)
        change(claims)
        put(folder / "results.json", json.dumps(claims))
        summary = build(folder)
        assert (summary.verdict, summary.exit_code) == ("DISCREPANCY", 1)

    drift(lambda r: r["arms"][2].update(best_verified_s=4.0))
    drift(lambda r: r["arms"][0].update(router_equiv_usd=1.0))
    drift(lambda r: r["arms"][1].update(verdict_counts={}))
    drift(lambda r: r["arms"][1]["curve"][0].update(best_so_far=1.0))
    drift(lambda r: r["arms"][1]["curve"].pop())
    drift(lambda r: r.update(verdict="SWARM_DID_NOT_WIN"))


@pytest.mark.parametrize(
    ("metrics", "accepted"),
    [
        ((7.0, 6.0, 5.0), {"SWARM_WINS"}),
        ((5.0, 6.0, 7.0), {"NO_SWARM_EDGE", "SWARM_DID_NOT_WIN"}),
        ((5.0, 7.0, 6.0), {"NO_SWARM_EDGE", "SWARM_DID_NOT_WIN", "MIXED_BEATS_PARALLEL_ONLY"}),
        ((5.0, 6.0, 5.0), {"TIE", "SWARM_DID_NOT_WIN", "MIXED_BEATS_PARALLEL_ONLY"}),
    ],
)
def test_claimed_verdict_must_fit_the_figures(
    tmp_path: Path, metrics: tuple[float, float, float], accepted: set[str]
) -> None:
    folder = experiment(tmp_path, *metrics)
    actual = build(folder).verdict
    for claim in sorted(p._RUNNER_VERDICTS - {"UNVERIFIED_PROVENANCE"}):
        put(folder / "results.json", json.dumps({"verdict": claim}))
        summary = build(folder)
        expected = (actual, 0) if claim in accepted else ("DISCREPANCY", 1)
        assert (summary.verdict, summary.exit_code) == expected, claim


def test_claimed_win_with_a_missing_arm_is_flagged(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    put(folder / "results.json", json.dumps(results(build(folder))))
    (folder / p.SOLO).rename(tmp_path / "elsewhere")
    summary = build(folder)
    assert (summary.verdict, summary.exit_code) == ("INCOMPLETE", 1)


def test_arm_report_drift_is_flagged(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    put(folder / p.SOLO / "report.json", json.dumps({"best_metric": 7.0}))
    assert build(folder).verdict == "SWARM_WINS"
    put(folder / p.SOLO / "report.json", json.dumps({"best_metric": 9.0}))
    assert build(folder).verdict == "DISCREPANCY"


def test_copied_arm_and_wrong_settings_are_flagged(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    write_config(folder, parallel_concurrency=4)
    assert {d.field for d in build(folder).discrepancies} == {"concurrency"}
    write_config(folder)
    for name in ("telemetry.sqlite", "ledger.jsonl"):
        put(folder / p.PARALLEL / name, (folder / p.SWARM / name).read_bytes())
    fields = {d.field for d in build(folder).discrepancies}
    assert {"run shared between arms", "attempt shared between arms"} <= fields


# Hostile input -------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        '{"episodes": 3, "episodes": 4}',
        '{"baseline_s": NaN}',
        '{"baseline_s": Infinity}',
        '{"baseline_s": 1e999}',
        '{"a":' * 60 + "1" + "}" * 60,
        "[" * 100_000,
        "[]",
        "\udcff".encode("utf-8", "surrogateescape").decode("latin-1"),
    ],
)
def test_strict_json(text: str) -> None:
    with pytest.raises(p.PackagerError):
        p.strict_object(text, "test")


@pytest.mark.parametrize("name", ["config.json", f"{p.SOLO}/meta.json", f"{p.SOLO}/ledger.jsonl"])
def test_symlink_fifo_and_oversize_files(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = experiment(tmp_path)
    path = folder / name
    data = path.read_bytes()
    path.rename(tmp_path / "real")
    path.symlink_to(tmp_path / "real")
    with pytest.raises(p.PackagerError, match="symlink"):
        build(folder)
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(p.PackagerError, match="not a regular file"):
        build(folder)
    path.unlink()
    put(path, data)
    monkeypatch.setattr(p, "MAX_JSON_BYTES", 10)
    monkeypatch.setattr(p, "MAX_LEDGER_BYTES", 10)
    with pytest.raises(p.PackagerError, match="size limit"):
        build(folder)


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm"])
def test_symlinked_database_files(tmp_path: Path, suffix: str) -> None:
    folder = experiment(tmp_path)
    path = folder / p.SOLO / f"telemetry.sqlite{suffix}"
    put(tmp_path / "real", path.read_bytes() if path.exists() else b"")
    path.unlink(missing_ok=True)
    path.symlink_to(tmp_path / "real")
    with pytest.raises(p.PackagerError, match="symlink"):
        build(folder)


def test_symlinked_or_traversing_directories(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    (tmp_path / "link").symlink_to(folder)
    for path in (tmp_path / "link", folder / ".." / folder.name):
        with pytest.raises(p.PackagerError):
            build(path)
    (folder / p.SOLO).rename(tmp_path / "solo")
    (folder / p.SOLO).symlink_to(tmp_path / "solo")
    with pytest.raises(p.PackagerError, match="not a plain directory"):
        build(folder)


def test_corrupt_and_oversized_databases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = experiment(tmp_path)
    path = folder / p.SOLO / "telemetry.sqlite"
    data = path.read_bytes()
    for bad in (b"not a database" * 100, data[: len(data) // 2]):
        put(path, bad)
        with pytest.raises(p.PackagerError, match="database"):
            build(folder)
    put(path, data)
    monkeypatch.setattr(p, "MAX_EVENTS", 3)
    with pytest.raises(p.PackagerError, match="too many rows"):
        build(folder)
    monkeypatch.setattr(p, "MAX_DB_BYTES", 100)
    with pytest.raises(p.PackagerError, match="size limit"):
        build(folder)


def test_view_in_place_of_events_is_refused(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    db = sqlite3.connect(folder / p.SOLO / "telemetry.sqlite")
    db.execute("ALTER TABLE events RENAME TO hidden")
    db.execute("CREATE VIEW events AS SELECT * FROM hidden")
    db.commit()
    db.close()
    with pytest.raises(p.PackagerError, match="no events table"):
        build(folder)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE events SET event_json=replace(event_json, '7.0', '1.0') WHERE kind='leg.completed'",
        "DELETE FROM events WHERE seq=4",
        "UPDATE events SET tick=tick+1 WHERE seq=2",
    ],
)
def test_edited_events_are_refused(tmp_path: Path, statement: str) -> None:
    folder = experiment(tmp_path)
    db = sqlite3.connect(folder / p.SOLO / "telemetry.sqlite")
    db.execute(statement)
    db.commit()
    db.close()
    with pytest.raises(p.RefusedError):
        build(folder)


def test_live_wal_is_read_without_touching_the_input(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    arm = folder / p.SOLO
    db = sqlite3.connect(arm / "telemetry.sqlite", isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL").fetchone()
    db.execute("PRAGMA wal_autocheckpoint=0")
    db.execute("DELETE FROM events WHERE seq=4")
    assert (arm / "telemetry.sqlite-wal").stat().st_size > 0
    before = snapshot(folder)
    # The deletion exists only in the WAL, so noticing it proves the WAL was read.
    with pytest.raises(p.RefusedError, match="missing events"):
        build(folder)
    assert snapshot(folder) == before
    db.close()


def test_input_directory_is_unchanged(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    before = snapshot(folder)
    p.package_experiment(folder, tmp_path / "out", detect=detect_credential, witness_pubkeys=(KEY,))
    assert snapshot(folder) == before


# Output --------------------------------------------------------------------


def test_bundle_is_safe_reproducible_and_bound(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    for name in ("one", "two"):
        p.package_experiment(
            folder, tmp_path / name, detect=detect_credential, witness_pubkeys=(KEY,)
        )
    bundle = snapshot(tmp_path / "one")
    assert bundle == snapshot(tmp_path / "two")
    assert bundle.keys() == FILES
    manifest = json.loads(bundle["bundle_manifest.json"])
    assert manifest["files"] == {
        name: {"bytes": len(bundle[name]), "sha256": hashlib.sha256(bundle[name]).hexdigest()}
        for name in FILES - {"bundle_manifest.json"}
    }
    # Niche keys held a host path. Only counts of them are published.
    assert not any(b"someone" in data or b"/" + b"home" in data for data in bundle.values())
    svg = ET.fromstring(bundle["curves.svg"])
    tags = {element.tag.rpartition("}")[2] for element in svg.iter()}
    assert tags == {"svg", "title", "rect", "line", "text", "path"}
    assert not any("href" in key for element in svg.iter() for key in element.attrib)
    # Three arms in each of three panels.
    assert sum(element.tag.endswith("path") for element in svg.iter()) == 9
    assert {path.name for path in tmp_path.iterdir()} == {"experiment", "one", "two"}


@pytest.mark.parametrize(
    "text",
    [HOME, "see /tmp/x", "file:///x", "C:\\x", "~/x", TOKEN, "a\x1bb", "a\u202eb", "10.0.0.7"],
)
def test_firewall_refuses_unsafe_text(text: str) -> None:
    with pytest.raises(p.RefusedError) as caught:
        p._firewall(text, detect_credential)
    assert text not in str(caught.value)


def test_firewall_accepts_ordinary_text() -> None:
    p._firewall("a/b 3/4 12.5% `x` | <text> </text> http://www.w3.org/2000/svg", detect_credential)


@pytest.mark.parametrize("value", [TOKEN, HOME, "UPPER", "a b", 7])
def test_unsafe_problem_id_is_refused(tmp_path: Path, value: object) -> None:
    folder = experiment(tmp_path)
    write_config(folder, problem_id=value)
    with pytest.raises(p.PackagerError) as caught:
        build(folder)
    assert str(value) not in str(caught.value)


def test_output_is_never_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = experiment(tmp_path)
    files = p.render_bundle(build(folder), detect_credential)
    taken = tmp_path / "taken"
    taken.mkdir()
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "nowhere")
    linked = tmp_path / "linked"
    linked.symlink_to(taken)
    bad = (taken, dangling, linked / "out", tmp_path / "a" / ".." / "out", folder / "out")
    for output in bad:
        with pytest.raises(p.PackagerError, match="output"):
            p.package_experiment(folder, output, detect=detect_credential)
    # Even if the path appears after the first check, the rename refuses it.
    for output in (taken, dangling):
        with pytest.raises(p.PackagerError, match="already exists"):
            p.publish(files, output)
    assert list(taken.iterdir()) == []

    def fail(*_: object) -> None:
        raise OSError("rename failed")

    monkeypatch.setattr(p, "atomic_place_new", fail)
    with pytest.raises(p.PackagerError, match="cannot be written"):
        p.publish(files, tmp_path / "new")
    left = {path.name for path in tmp_path.iterdir()}
    assert left == {"experiment", "taken", "dangling", "linked"}


# Command line --------------------------------------------------------------


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *args],
        cwd="/",
        env={"PATH": os.environ.get("PATH", "")},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.slow
def test_cli_from_root_directory(tmp_path: Path) -> None:
    usage = cli("--help")
    assert usage.returncode == 0 and "--witness-pubkey" in usage.stdout
    folder = experiment(tmp_path)

    def package(name: str, *extra: str) -> subprocess.CompletedProcess[str]:
        return cli("--experiment", str(folder), "--out", str(tmp_path / name), *extra)

    done = package("good", "--witness-pubkey", KEY)
    assert (done.returncode, done.stderr) == (0, "")
    assert json.loads(done.stdout) == {"verdict": "SWARM_WINS", "discrepancies": 0}
    assert {path.name for path in (tmp_path / "good").iterdir()} == FILES
    again = package("good", "--witness-pubkey", KEY)
    assert again.returncode == 4 and str(tmp_path) not in again.stderr
    assert package("unpinned").returncode == 1
    (folder / p.SOLO).rename(tmp_path / "elsewhere")
    assert package("partial", "--witness-pubkey", KEY).returncode == 2
    write_config(folder, problem_id=TOKEN)
    leak = package("leak", "--witness-pubkey", KEY)
    assert leak.returncode == 1 and TOKEN not in leak.stderr
    assert not (tmp_path / "leak").exists()
    put(folder / "config.json", "{")
    assert package("broken").returncode == 4
    invalid = cli("--unknown", HOME)
    assert invalid.returncode == 4 and HOME not in invalid.stderr


def add_event(folder: Path, arm: str, kind: str, payload: Json) -> None:
    with TelemetryStore(folder / arm / "telemetry.sqlite") as store:
        store.append(f"run-{arm}", kind=kind, tick=201, ts_ms=(START + 201) * 1000, payload=payload)


def test_only_a_finish_in_the_last_row_completes_an_arm(tmp_path: Path) -> None:
    folder = experiment(tmp_path)
    assert build(folder).verdict == "SWARM_WINS"
    add_event(folder, p.SOLO, "metric.sample", {"phase": "finished"})
    assert build(folder).arms[p.SOLO].incomplete_reasons == ("no_finish_event",)
    add_event(folder, p.SOLO, "run.lifecycle", {"phase": "finished"})
    assert build(folder).verdict == "SWARM_WINS"
    for phase in ("started", "started", "finished"):
        add_event(folder, p.SOLO, "run.lifecycle", {"phase": phase})
    summary = build(folder)
    assert summary.arms[p.SOLO].incomplete_reasons == ("restarted_without_finish",)
    assert summary.verdict == "INCOMPLETE" and summary.exit_code != 0


def test_arms_without_gap_tracking_are_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = TelemetryStore.append

    def append(self: TelemetryStore, run: str, *, payload: Json, **fields: Any) -> Any:
        if payload.get("phase") == "started" and run != f"run-{p.SOLO}":
            payload = payload | {"gap_tracking": 1}
        return real(self, run, payload=payload, **fields)

    monkeypatch.setattr(TelemetryStore, "append", append)
    limits = build(experiment(tmp_path)).limits
    assert limits[: len(p.LIMITS)] == p.LIMITS
    (warning,) = limits[len(p.LIMITS) :]
    assert warning.startswith(f"{p.SOLO}: ") and "gap tracking" in warning
