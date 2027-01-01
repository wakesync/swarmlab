"""Offline tests of the GRPO confirmatory evaluation. Every grade here is synthetic."""

import json
import random
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from typing import Any, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr import gym_grpo_eval as e
from swarmlab.rlvr import heldout_eval_packs as h
from test_gym_eval import full as full
from test_gym_eval import full_gym as full_gym

type Rows = list[e.Row]
type Passes = Callable[[str, int, str], int]

TASKS = h.load_gym_tasks()
SPLITS = {s: [t.problem_id for t in found] for s, found in h.assign_splits(TASKS).items()}
TRAIN = sorted(t.problem_id for t in TASKS if not t.held_out)
REPO, HARNESS = SPLITS[h.REPO], SPLITS[h.HARNESS]
GYM = g.Gym(
    sha=g.digest("manifest"),
    arms={},
    tasks=sorted(REPO + HARNESS),
    budget=1,
    heldout_sha=json.loads(h.render_bundle(TASKS)[h.MANIFEST])["sha256"],
    splits=SPLITS,
)
REPO_DECODING: e.Row = dict(
    temperature=0.8, top_p=0.95, max_tokens=2048, max_turns=8, seed_policy="sha256-v1"
)
HARNESS_DECODING: e.Row = {**REPO_DECODING, "max_turns": 1}
DIGESTS = {
    h.REPO: e.Decoding(**REPO_DECODING).sha256,
    h.HARNESS: e.Decoding(**HARNESS_DECODING).sha256,
}
# Passes out of 32. Lifts: D-A 10/32, D-C 6/32, G-D 4/32, G-S 5/32.
RATES = dict(A=8, B=10, C=12, D=18, G=22, S=17)
ORDER = ["D-A", "D-C", "G-D", "G-S"]
# The comparisons that also need every seed positive and no pack negative.
STRICT = [("D", "A"), ("G", "D"), ("G", "S")]
SHUFFLE_SEED = 20270101


def default_passes(arm: str, seed: int, task: str) -> int:
    return RATES[arm]


def checkpoints() -> Rows:
    rows: Rows = []
    for arm, seeds in e.ARM_SEEDS.items():
        for seed in seeds:
            child = arm in ("G", "S")
            rows.append(
                dict(
                    manifest_sha256=GYM.sha,
                    checkpoint_id=f"{arm}-{seed}",
                    arm=arm,
                    seed=seed,
                    weights_sha256=g.digest(f"{arm}-{seed}"),
                    repo_decoding=dict(REPO_DECODING),
                    harness_decoding=dict(HARNESS_DECODING),
                    parent_checkpoint_id=f"D-{seed}" if child else None,
                    reference_sha256=g.digest(f"D-{seed}") if child else None,
                )
            )
    return rows


def episodes(passes: Passes = default_passes) -> tuple[Rows, Rows]:
    grades: Rows = []
    evidence: Rows = []
    for arm, seeds in e.ARM_SEEDS.items():
        for seed in seeds:
            for task in GYM.tasks:
                wins = passes(arm, seed, task)
                split = h.REPO if task in REPO else h.HARNESS
                for sample in range(g.SAMPLES):
                    passed = sample < wins
                    key: e.Row = dict(
                        manifest_sha256=GYM.sha,
                        checkpoint_id=f"{arm}-{seed}",
                        arm=arm,
                        seed=seed,
                        task_id=task,
                        sample_index=sample,
                    )
                    name = f"{arm}-{seed}-{task}-{sample}"
                    grades.append(
                        dict(
                            **key,
                            passed=passed,
                            decoding_sha256=DIGESTS[split],
                            generated_tokens=100,
                            verifier_ms=20,
                            cost_microusd=3,
                        )
                    )
                    evidence.append(
                        dict(
                            **key,
                            status="scored",
                            failure_class=None if passed else "witness_fail",
                            verdict="pass" if passed else "fail",
                            backend="openswarm_firecracker",
                            security_acceptance=True,
                            evidence_level=4 if passed else 0,
                            receipt_id=f"receipt-{name}",
                            attempt_id=f"attempt-{name}",
                            signer_key_id="witness-1",
                            distinct_hosts_verified=True,
                            hostile_verified=passed,
                            metric_value=(1.0 if task.startswith(h.OSS) else 1.5)
                            if passed
                            else None,
                        )
                    )
    return grades, evidence


def run(passes: Passes = default_passes) -> e.Row:
    return e.evaluate(GYM, checkpoints(), *episodes(passes), training())


def steps(report: e.Row, endpoint: str = "primary") -> dict[str, e.Row]:
    found = cast(Rows, report[endpoint]["comparisons"])
    assert [row["comparison"] for row in found] == ORDER
    return {row["comparison"]: row for row in found}


def confirmed(report: e.Row) -> list[bool]:
    return [row["confirmatory_passed"] for row in steps(report).values()]


def position(rows: Rows, arm: str = "D", *, passed: bool = True, task: str = REPO[0]) -> int:
    """Index of the first matching episode. Grades and evidence share their order."""
    return next(
        i
        for i, row in enumerate(rows)
        if (row["arm"], row["task_id"], row["passed"]) == (arm, task, passed)
    )


# Gates ---------------------------------------------------------------------


def test_full_chain_passes() -> None:
    report = run()
    assert confirmed(report) == [True] * 4
    primary = report["primary"]
    assert primary["split"] == h.REPO and primary["tasks"] == REPO
    assert primary["confirmatory_passed"] is True and primary["stopped_at"] is None
    first = steps(report)["D-A"]
    # The base passes 8 of 32 once, and is paired with each of three seeds.
    assert first["task_delta_counts"] == dict.fromkeys(REPO, 30)
    assert first["seed_delta_counts"] == {"1": 120, "2": 120, "3": 120}
    assert first["lift"] == 10 / 32 and first["p"] == 1 / 4096
    assert first["paired_draws"] == 12 * 3 * 32
    arms = primary["arms"]
    assert arms["A"]["episodes"] == 12 * 32 and arms["G"]["episodes"] == 12 * 96
    assert arms["D"]["task_pass_fractions"] == dict.fromkeys(REPO, 18 / 32)
    assert arms["G"]["costs"] == dict(
        generated_tokens=115200, verifier_ms=23040, cost_microusd=3456
    )
    assert report["episodes"] == 12288 and len(report["training"]) == 6
    assert not any(primary[name] for name in primary if name.startswith("blocked_by"))


def test_missing_training_blocks_only_the_grpo_claims() -> None:
    report = e.evaluate(GYM, checkpoints(), *episodes())
    full = run()
    primary = report["primary"]
    assert report["training"] is None and primary["blocked_by_missing_training"] is True
    assert primary["confirmatory_passed"] is False and primary["stopped_at"] == "G-D"
    found = list(steps(report).values())
    assert [row["confirmatory_allowed"] for row in found] == [True, True, False, False]
    assert confirmed(report) == [True, True, False, False]
    # Every statistic is the same as with the reward logs.
    assert primary["arms"] == full["primary"]["arms"]
    assert report["secondary"] == full["secondary"]
    for row, other in zip(found, steps(full).values(), strict=True):
        assert row["criteria_met"] is True
        assert {k: v for k, v in row.items() if not k.startswith("confirmatory")} == {
            k: v for k, v in other.items() if not k.startswith("confirmatory")
        }


@pytest.mark.parametrize(
    ("wins", "allowed"),
    # The closest base counts out of 384 on each side of 5% and 60%.
    [(0, False), (19, False), (20, True), (230, True), (231, False), (384, False)],
)
def test_primary_base_headroom_gates_claims(wins: int, allowed: bool) -> None:
    def passes(arm: str, seed: int, task: str) -> int:
        if arm != "A":
            return {**RATES, "D": 28, "G": 32, "S": 27}[arm]
        if task in HARNESS:
            return 8
        each, extra = divmod(wins, len(REPO))
        return each + (REPO.index(task) < extra)

    report = run(passes)
    primary = report["primary"]
    assert primary["arms"]["A"]["passed"] == wins
    assert primary["base_headroom_ok"] is allowed
    assert primary["blocked_by_base_headroom"] is not allowed
    assert report["secondary"]["base_headroom_ok"] is True
    found = steps(report)
    assert found["D-A"]["confirmatory_allowed"] is allowed
    assert all(len(row["task_delta_counts"]) == 12 for row in found.values())
    assert len(steps(report, "secondary")) == 4
    if allowed:
        assert confirmed(report) == [True] * 4
        assert primary["stopped_at"] is None
    else:
        assert confirmed(report) == [False] * 4
        assert primary["stopped_at"] == "D-A" and primary["confirmatory_passed"] is False


def test_secondary_base_headroom_does_not_gate_claims() -> None:
    report = run(lambda arm, seed, task: 0 if arm == "A" and task in HARNESS else RATES[arm])
    assert report["secondary"]["base_headroom_ok"] is False
    assert confirmed(report) == [True] * 4


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        (dict(D=14, G=22, S=17, C=4), 0),
        (dict(C=16), 1),
        (dict(G=19), 2),
        (dict(S=21), 3),
    ],
)
def test_claims_stop_at_the_first_failure(change: dict[str, int], failed: int) -> None:
    rates = {**RATES, **change}
    report = run(lambda arm, seed, task: rates[arm])
    found = list(steps(report).values())
    assert [row["criteria_met"] for row in found] == [i != failed for i in range(4)]
    assert [row["confirmatory_allowed"] for row in found] == [i <= failed for i in range(4)]
    assert confirmed(report) == [i < failed for i in range(4)]
    assert report["primary"]["stopped_at"] == ORDER[failed]
    # Later steps keep their statistics.
    assert all(row["p"] <= 0.05 and len(row["task_delta_counts"]) == 12 for row in found)


@pytest.mark.parametrize(("treatment", "control"), STRICT)
@pytest.mark.parametrize("delta", [0, -1])
def test_every_seed_must_be_positive(treatment: str, control: str, delta: int) -> None:
    """Seed 1 of the treatment ties or loses. The other two seeds keep the lift and p."""
    rates: dict[str, int] = dict(A=2, B=2, C=2, D=2, G=2, S=2)

    def passes(arm: str, seed: int, task: str) -> int:
        if arm == treatment:
            return 2 + delta if seed == 1 else 32
        return rates[arm]

    row = steps(run(passes))[f"{treatment}-{control}"]
    assert row["criteria"] == dict(
        lift=True, p=True, every_seed_positive=False, no_negative_pack=True
    )
    assert row["confirmatory_passed"] is False


@pytest.mark.parametrize(("treatment", "control"), STRICT)
def test_no_pack_may_be_negative(treatment: str, control: str) -> None:
    def passes(arm: str, seed: int, task: str) -> int:
        if arm == treatment:
            return 7 if task.startswith(h.OSS) else 30
        return 8

    row = steps(run(passes))[f"{treatment}-{control}"]
    assert row["criteria"] == dict(
        lift=True, p=True, every_seed_positive=True, no_negative_pack=False
    )
    assert row["pack_delta_counts"][h.OSS] == -6
    assert row["confirmatory_passed"] is False


@pytest.mark.parametrize("fault", ["seed", "pack"])
def test_d_c_needs_only_lift_and_p(fault: str) -> None:
    """C beats D in one seed or one pack. D-C still passes, as it does in gym_eval."""

    def passes(arm: str, seed: int, task: str) -> int:
        if arm == "C":
            worse = seed == 1 if fault == "seed" else task.startswith(h.OSS)
            return 19 if worse else 8
        return RATES[arm]

    report = run(passes)
    row = steps(report)["D-C"]
    assert row["criteria"] == dict(lift=True, p=True)
    deltas = row["seed_delta_counts" if fault == "seed" else "pack_delta_counts"]
    assert min(deltas.values()) < 0
    assert confirmed(report) == [True] * 4


def test_p_above_limit_fails() -> None:
    """Three tasks of 12 carry the whole lift, so the exact p is 1/8."""
    big = [next(t for t in REPO if t.startswith(pack)) for pack in h.PACKS]

    def passes(arm: str, seed: int, task: str) -> int:
        return 32 if arm == "D" and task in big else 2

    row = steps(run(passes))["D-A"]
    assert row["p"] == 0.125 and row["lift"] == 90 / 384
    assert row["criteria"] == dict(
        lift=True, p=False, every_seed_positive=True, no_negative_pack=True
    )
    assert row["confirmatory_passed"] is False


def test_splits_are_never_pooled() -> None:
    def only(split: list[str]) -> Passes:
        return lambda arm, seed, task: RATES[arm] if task in split else 8

    strong_harness = run(only(HARNESS))
    assert confirmed(strong_harness) == [False] * 4
    assert all(row["criteria_met"] for row in steps(strong_harness, "secondary").values())
    strong_repo = run(only(REPO))
    assert confirmed(strong_repo) == [True] * 4
    assert not any(row["criteria_met"] for row in steps(strong_repo, "secondary").values())
    for report in (strong_harness, strong_repo):
        assert report["secondary"]["tasks"] == HARNESS
        assert "confirmatory_passed" not in g.canonical(report["secondary"])


_COUNT = st.integers(0, g.SAMPLES)


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(_COUNT, _COUNT, _COUNT, _COUNT), min_size=12, max_size=12))
def test_comparison_matches_a_direct_count(counts: list[tuple[int, int, int, int]]) -> None:
    """Base count, then D counts for seeds 1 to 3, for each repo task."""
    passed: Any = e.Counter[e.Cell]()
    for task, (base, *tuned) in zip(REPO, counts, strict=True):
        passed["A", 0, task] = base
        for seed, wins in zip(g.SEEDS, tuned, strict=True):
            passed["D", seed, task] = wins
    row = e._compare(passed, e.Counter(), REPO, "D", "A", Fraction(1, 5), True)
    deltas = [sum(tuned) - 3 * base for base, *tuned in counts]
    assert list(row["task_delta_counts"].values()) == deltas
    assert sum(row["seed_delta_counts"].values()) == sum(deltas)
    assert sum(row["pack_delta_counts"].values()) == sum(deltas)
    assert row["p"] == float(g.sign_flip(deltas))
    assert row["criteria"]["lift"] is (5 * sum(deltas) >= 12 * 96)


# Evidence ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (dict(backend="bwrap"), "backend"),
        # The enum name is not the wire value.
        (dict(backend="OPENSWARM_FIRECRACKER"), "backend"),
        (dict(evidence_level=0), "evidence_level"),
        (dict(evidence_level=1), "evidence_level"),
        (dict(security_acceptance=False), "security_acceptance"),
        (dict(distinct_hosts_verified=False), "distinct_hosts_verified"),
        (dict(hostile_verified=False), "hostile_verified"),
        (dict(receipt_id=None), "receipt_id"),
        (dict(attempt_id=None), "attempt_id"),
        (dict(signer_key_id=None), "signer_key_id"),
        (dict(verdict="fail"), "verdict"),
        (dict(metric_value=None), "metric_value"),
        (dict(metric_value=1.01), "metric_value"),
        (dict(failure_class="witness_fail"), "failure_class"),
    ],
)
@pytest.mark.parametrize("task", [REPO[0], HARNESS[0]])
def test_unproven_pass_refuses_the_grid(change: e.Row, named: str, task: str) -> None:
    grades, evidence = episodes()
    evidence[position(grades, task=task)].update(change)
    with pytest.raises(ValueError, match=rf"unproven pass \(.*{named}"):
        e.evaluate(GYM, checkpoints(), grades, evidence)


@pytest.mark.parametrize(
    "change",
    [
        dict(backend="bwrap"),
        # The enum name is not the wire value.
        dict(backend="OPENSWARM_FIRECRACKER"),
        dict(evidence_level=1),
        dict(evidence_level=4),
        dict(hostile_verified=True),
        dict(metric_value=0.0),
        dict(metric_value=1.5),
        dict(attempt_id=None),
        dict(security_acceptance=False),
        dict(receipt_id=None),
        dict(signer_key_id=None),
        dict(distinct_hosts_verified=False),
        dict(failure_class=None),
        dict(verdict="timeout"),
        dict(verdict="pass"),
    ],
)
def test_unproven_control_failure_refuses_the_grid(change: e.Row) -> None:
    grades, evidence = episodes()
    evidence[position(grades, "C", passed=False)].update(change)
    with pytest.raises(ValueError, match="unproven failure"):
        e.evaluate(GYM, checkpoints(), grades, evidence)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "1.5"])
def test_metric_must_be_a_finite_number(value: object) -> None:
    grades, evidence = episodes()
    evidence[position(grades)]["metric_value"] = value
    with pytest.raises(ValueError, match="metric_value"):
        e.evaluate(GYM, checkpoints(), grades, evidence)


def _without_proof(row: e.Row, status: str) -> e.Row:
    identity = {k: row[k] for k in e._Episode.model_fields}
    resolved = status not in ("error", "missing_proof")
    found = dict(**identity, status=status, failure_class=status if resolved else None)
    if status == "static_reject":
        found.update(
            verdict="rejected_hostile",
            backend="openswarm_firecracker",
            receipt_id=row["receipt_id"],
            attempt_id=row["attempt_id"],
        )
    return found


NO_RECEIPT = ["no_patch", "malformed_action", "sensitive_patch"]


@pytest.mark.parametrize(
    ("status", "change", "named"),
    [
        (status, change, named)
        for status in [*NO_RECEIPT, "static_reject"]
        for change, named in (
            (dict(signer_key_id="witness-1"), "signer_key_id"),
            (dict(metric_value=0.0), "metric_value"),
            (dict(evidence_level=1), "evidence_level"),
            (dict(hostile_verified=True), "hostile_verified"),
            (dict(distinct_hosts_verified=True), "distinct_hosts_verified"),
            (dict(security_acceptance=True), "security_acceptance"),
            (dict(verdict="fail"), "verdict"),
            (dict(failure_class="witness_fail"), "failure_class"),
            (dict(backend="FIRECRACKER"), "backend"),
        )
    ]
    + [
        (status, change, named)
        for status in NO_RECEIPT
        for change, named in (
            (dict(receipt_id="receipt-00000001"), "receipt_id"),
            (dict(attempt_id="attempt-00000001"), "attempt_id"),
            (dict(backend="openswarm_firecracker"), "backend"),
            (dict(verdict="rejected_hostile"), "verdict"),
        )
    ]
    + [
        ("static_reject", dict(verdict=None), "verdict"),
        ("static_reject", dict(verdict="pass"), "verdict"),
        ("static_reject", dict(verdict="REJECTED_HOSTILE"), "verdict"),
        ("static_reject", dict(backend=None), "backend"),
        ("static_reject", dict(verdict=None, backend=None), "verdict, backend"),
        ("static_reject", dict(receipt_id=None), "receipt_id"),
        ("static_reject", dict(attempt_id=None), "attempt_id"),
        ("static_reject", dict(receipt_id=None, attempt_id=None), "receipt_id, attempt_id"),
    ],
)
def test_policy_failure_shape_is_exact(status: str, change: e.Row, named: str) -> None:
    grades, evidence = episodes()
    at = position(grades, passed=False)
    grade = e.Grade.model_validate(grades[at])
    row = _without_proof(evidence[at], status)
    assert e._outcome(grade, e.Evidence.model_validate(row)) == status
    with pytest.raises(ValueError, match=rf"invalid {status} record \({named}\)"):
        e._outcome(grade, e.Evidence.model_validate({**row, **change}))


@pytest.mark.parametrize("verdict", ["rejected_hostile", "rejected_vacuous"])
def test_static_reject_keeps_its_receipt_fields(verdict: str) -> None:
    grades, evidence = episodes()
    at = position(grades, passed=False)
    row = _without_proof(evidence[at], "static_reject")
    row.update(verdict=verdict, backend="openswarm_firecracker")
    proof = e.Evidence.model_validate(row)
    assert e._outcome(e.Grade.model_validate(grades[at]), proof) == "static_reject"


@pytest.mark.parametrize("change", [dict(verdict=None), dict(backend=None)])
def test_incomplete_static_reject_refuses_the_grid(change: e.Row) -> None:
    grades, evidence = episodes()
    at = position(grades, passed=False)
    evidence[at] = {**_without_proof(evidence[at], "static_reject"), **change}
    with pytest.raises(ValueError, match="invalid static_reject record"):
        e.evaluate(GYM, checkpoints(), grades, evidence)


@pytest.mark.parametrize("kind", ["pass", "witness_fail", "static_reject"])
@pytest.mark.parametrize("name", ["receipt_id", "attempt_id"])
def test_proof_ids_have_receipt_bounds(kind: str, name: str) -> None:
    grades, evidence = episodes()
    at = position(grades, passed=kind == "pass")
    row = evidence[at]
    if kind == "static_reject":
        row = _without_proof(row, kind)
    grade = e.Grade.model_validate(grades[at])
    for value in ("x" * 16, "x" * 128):
        assert e._outcome(grade, e.Evidence.model_validate({**row, name: value})) == kind
    for value in ("", "x", "x" * 15, "x" * 129, " " * 16, " " + "x" * 16, "x" * 16 + "\n"):
        evidence[at] = {**row, name: value}
        with pytest.raises(ValueError, match=name):
            e.evaluate(GYM, checkpoints(), grades, evidence)


@pytest.mark.parametrize("status", [*NO_RECEIPT, "static_reject"])
def test_policy_failures_are_conclusive(status: str) -> None:
    grades, evidence = episodes()
    at = position(grades, passed=False)
    evidence[at] = _without_proof(evidence[at], status)
    report = e.evaluate(GYM, checkpoints(), grades, evidence, training())
    assert confirmed(report) == [True] * 4
    assert report["primary"]["arms"]["D"]["outcomes"][status] == 1
    won = position(grades)
    evidence[won] = _without_proof(evidence[won], status)
    with pytest.raises(ValueError, match=f"invalid {status} record"):
        e.evaluate(GYM, checkpoints(), grades, evidence)


@pytest.mark.parametrize("status", ["error", "missing_proof"])
@pytest.mark.parametrize("task", [REPO[0], HARNESS[0]])
def test_unresolved_episode_is_counted_and_blocks_claims(status: str, task: str) -> None:
    grades, evidence = episodes()
    at = position(grades, "C", passed=False, task=task)
    evidence[at] = _without_proof(evidence[at], status)
    for passed in (False, True):
        grades[at]["passed"] = passed
        with pytest.raises(ValueError, match="cannot carry a grade"):
            e.evaluate(GYM, checkpoints(), grades, evidence)
    grades[at]["passed"] = None
    report = e.evaluate(GYM, checkpoints(), grades, evidence)
    assert report["unresolved_episodes"] == 1
    assert report["primary"]["blocked_by_unresolved"] is True
    assert report["primary"]["stopped_at"] == "D-A" and confirmed(report) == [False] * 4
    assert all(row["criteria_met"] for row in steps(report).values())
    endpoint = "primary" if task in REPO else "secondary"
    arm = report[endpoint]["arms"]["C"]
    assert (arm["episodes"], arm["unresolved"]) == (12 * 96, 1)
    row = steps(report, endpoint)["D-C"]
    assert row["unresolved_draws"] == {"treatment": 0, "control": 1}
    assert row["lift_bounds"] == [(6 * 36 - 1) / 1152, 6 * 36 / 1152]


def test_resolved_evidence_needs_a_grade() -> None:
    grades, evidence = episodes()
    grades[0]["passed"] = None
    with pytest.raises(ValueError, match="without a grade"):
        e.evaluate(GYM, checkpoints(), grades, evidence)


@pytest.mark.parametrize("name", ["receipt_id", "attempt_id"])
def test_proof_cannot_be_reused(name: str) -> None:
    grades, evidence = episodes()
    evidence[1][name] = evidence[0][name]
    with pytest.raises(ValueError, match=f"share one {name}"):
        e.evaluate(GYM, checkpoints(), grades, evidence)


# Grid ----------------------------------------------------------------------


@pytest.mark.parametrize("target", [0, 1])
@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("missing", "1 of 12288 episodes are missing"),
        ("extra", "more rows than the grid"),
        ("duplicate", "duplicate episode"),
        ("train", "train or unknown task"),
        ("manifest", "not bound"),
        ("checkpoint", "not bound"),
        ("seed", "not bound"),
        ("sample", "sample_index"),
        ("bool_seed", "seed"),
        ("field", "Extra inputs"),
    ],
)
def test_grid_is_exact(target: int, fault: str, message: str) -> None:
    both = episodes()
    rows = both[target]
    changes: dict[str, e.Row] = dict(
        train=dict(task_id=TRAIN[0]),
        manifest=dict(manifest_sha256=g.digest("other")),
        checkpoint=dict(checkpoint_id="D-1"),
        seed=dict(seed=1),
        sample=dict(sample_index=32),
        bool_seed=dict(seed=False),
        field=dict(note="x"),
    )
    if fault == "missing":
        rows.pop()
    elif fault == "extra":
        rows.append(rows[0])
    elif fault == "duplicate":
        rows[1] = rows[0]
    else:
        rows[0].update(changes[fault])
    with pytest.raises(ValueError, match=message):
        e.evaluate(GYM, checkpoints(), *both)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(decoding_sha256=DIGESTS[h.HARNESS]), "another decoding config"),
        (dict(generated_tokens=2049), "token limit"),
        (dict(passed=1), "passed"),
    ],
)
def test_grade_fields_are_checked(change: e.Row, message: str) -> None:
    grades, evidence = episodes()
    grades[position(grades)].update(change)
    with pytest.raises(ValueError, match=message):
        e.evaluate(GYM, checkpoints(), grades, evidence)


def test_gym_must_be_the_pinned_bundle() -> None:
    moved = {h.REPO: HARNESS, h.HARNESS: REPO}
    for gym, message in (
        (replace(GYM, splits=None), "bound to a held-out bundle"),
        (replace(GYM, heldout_sha=None), "bound to a held-out bundle"),
        (replace(GYM, heldout_sha=g.digest("other")), "pinned"),
        (replace(GYM, splits=moved), "pinned"),
        (replace(GYM, tasks=[*GYM.tasks[1:], TRAIN[0]]), "pinned"),
    ):
        with pytest.raises(ValueError, match=message):
            e.evaluate(gym, [], [], [])


def test_gym_from_preflight_is_accepted(full_gym: g.Gym) -> None:
    assert e._check_gym(full_gym) == (SPLITS, set(TRAIN))
    assert (full_gym.tasks, full_gym.heldout_sha) == (GYM.tasks, GYM.heldout_sha)


# Checkpoints ---------------------------------------------------------------


@pytest.mark.parametrize("arm", ["G", "S"])
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(parent_checkpoint_id="D-2"), "lineage"),
        (dict(parent_checkpoint_id="C-1"), "lineage"),
        (dict(parent_checkpoint_id=None), "lineage"),
        (dict(reference_sha256=g.digest("D-2")), "lineage"),
        (dict(reference_sha256=None), "lineage"),
        (dict(repo_decoding={**REPO_DECODING, "temperature": 0.7}), "decoding differs"),
        (dict(repo_decoding={**REPO_DECODING, "top_p": 0.9}), "decoding differs"),
        (dict(repo_decoding={**REPO_DECODING, "max_turns": 9}), "decoding differs"),
        (dict(harness_decoding={**HARNESS_DECODING, "max_tokens": 1}), "decoding differs"),
        (dict(harness_decoding={**HARNESS_DECODING, "seed_policy": "x"}), "decoding differs"),
        (dict(manifest_sha256=g.digest("other")), "other manifest"),
        (dict(weights_sha256=g.digest("D-1")), "share one weights_sha256"),
        (dict(checkpoint_id="D-1"), "share one checkpoint_id"),
        (dict(seed=2), "every arm and seed"),
    ],
)
def test_checkpoint_mismatch_is_refused(arm: str, change: e.Row, message: str) -> None:
    rows = checkpoints()
    next(row for row in rows if (row["arm"], row["seed"]) == (arm, 1)).update(change)
    with pytest.raises(ValueError, match=message):
        e.evaluate(GYM, rows, [], [])


def test_other_checkpoint_rules() -> None:
    with pytest.raises(ValueError, match="every arm and seed"):
        e.evaluate(GYM, checkpoints()[1:], [], [])
    rows = checkpoints()
    rows[1]["parent_checkpoint_id"] = "A-0"
    with pytest.raises(ValueError, match="only G and S"):
        e.evaluate(GYM, rows, [], [])
    rows = checkpoints()
    for row in rows:
        row["harness_decoding"] = dict(REPO_DECODING)
    with pytest.raises(ValueError, match="single shot"):
        e.evaluate(GYM, rows, [], [])


# Training logs -------------------------------------------------------------


def _seal(run: e.Row) -> None:
    groups = [e.RewardGroup.model_validate(group) for group in run["groups"]]
    run["reward_log_sha256"] = e.reward_log_digest(groups)


def training(informative: int = 16) -> Rows:
    runs: Rows = []
    for arm in "GS":
        for seed in g.SEEDS:
            order = random.Random(seed)
            tasks = order.sample(TRAIN, 32) + order.sample(TRAIN, 32)
            groups: Rows = []
            for i, task in enumerate(tasks):
                original = [1.0, 0.5, *[0.0] * 6] if i < informative else [0.0] * 8
                permutation = list(range(8))
                if arm == "S":
                    permutation = list(e.expected_shuffle_permutation(SHUFFLE_SEED, seed, i))
                groups.append(
                    dict(
                        group_index=i,
                        task_id=task,
                        original=original,
                        permutation=permutation,
                        assigned=[original[j] for j in permutation],
                    )
                )
            run: e.Row = dict(
                checkpoint_id=f"{arm}-{seed}",
                arm=arm,
                seed=seed,
                shuffle_seed=SHUFFLE_SEED if arm == "S" else None,
                informative_groups=informative,
                evaluation_shuffled=False,
                groups=groups,
            )
            _seal(run)
            runs.append(run)
    return runs


def _summaries(runs: Rows) -> Rows:
    found = {(p.arm, p.seed): p for p in map(e.Checkpoint.model_validate, checkpoints())}
    return e._check_training([e.TrainingRun.model_validate(run) for run in runs], found, set(TRAIN))


def test_training_logs_are_summarized() -> None:
    report = e.evaluate(GYM, checkpoints(), *episodes(), training()[::-1])
    assert [(r["arm"], r["seed"]) for r in report["training"]] == [
        (arm, seed) for arm in "GS" for seed in g.SEEDS
    ]
    for row in report["training"]:
        assert (row["informative_groups"], row["constant_groups"]) == (16, 48)
        if row["arm"] == "S":
            assert row["permuted_groups"] > 0 and 0 < row["changed_groups"] <= 16
            assert (row["shuffle_seed"], row["shuffle_schedule"]) == (SHUFFLE_SEED, "v1")
        else:
            assert row["permuted_groups"] == row["changed_groups"] == 0
            assert row["shuffle_seed"] is row["shuffle_schedule"] is None


def test_shuffle_schedule_is_pinned() -> None:
    """A change to these values needs a new SHUFFLE_SCHEDULE_VERSION."""
    assert e.SHUFFLE_SCHEDULE_VERSION == "v1"
    assert [e.expected_shuffle_permutation(0, 1, i) for i in range(2)] == [
        (6, 4, 7, 5, 0, 2, 1, 3),
        (0, 4, 5, 1, 3, 2, 7, 6),
    ]
    drawn = {
        e.expected_shuffle_permutation(root, seed, i)
        for root in range(2)
        for seed in g.SEEDS
        for i in range(e.GROUPS)
    }
    assert all(sorted(order) == list(range(8)) for order in drawn)
    # 384 draws from 40,320 orders. Ignoring any one input would leave 192 or fewer.
    assert len(drawn) > 370


@settings(max_examples=60, deadline=None)
@given(st.integers(0), st.integers(0, 9), st.integers(0, 63), st.integers(1, 16))
def test_shuffle_is_a_permutation(root: int, seed: int, index: int, size: int) -> None:
    order = e.expected_shuffle_permutation(root, seed, index, size)
    assert sorted(order) == list(range(size))
    assert order == e.expected_shuffle_permutation(root, seed, index, size)


def test_shuffle_must_change_an_informative_group() -> None:
    """Rewards that are equal along one cycle of the scheduled order do not change."""
    runs = training()
    run = runs[3]
    informative = 0
    for group in cast(Rows, run["groups"]):
        order = group["permutation"]
        cycle, at = {0}, order[0]
        while at not in cycle:
            cycle.add(at)
            at = order[at]
        original = [float(i in cycle) for i in range(8)]
        group.update(original=original, assigned=[original[i] for i in order])
        assert group["assigned"] == original
        informative += len(cycle) < 8
    assert informative >= 16
    run["informative_groups"] = informative
    _seal(run)
    with pytest.raises(ValueError, match="changed no informative group"):
        _summaries(runs)


def test_too_few_informative_groups() -> None:
    with pytest.raises(ValueError, match="fewer than 16"):
        _summaries(training(15))


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("missing", "every G and S seed"),
        ("checkpoint", "other checkpoint"),
        ("evaluation", "evaluation rewards"),
        ("digest", "digest mismatch"),
        ("count", "count mismatch"),
        ("assigned", "follow the permutation"),
        ("repeat", "follow the permutation"),
        ("unshuffled", "differ from the shuffle schedule"),
        ("hand_picked", "differ from the shuffle schedule"),
        ("other_seed", "share one shuffle_seed"),
        ("other_root", "differ from the shuffle schedule"),
        ("no_root", "S needs a shuffle_seed"),
        ("index", "not in training order"),
        ("held_out", "two passes"),
        ("order", "task order differs"),
        ("bool", "permutation"),
    ],
)
def test_bad_training_log_is_refused(fault: str, message: str) -> None:
    runs = training()
    run = runs[3]
    assert (run["arm"], run["seed"]) == ("S", 1)
    groups = cast(Rows, run["groups"])
    if fault == "missing":
        runs.pop()
    elif fault == "checkpoint":
        run["checkpoint_id"] = "G-1"
    elif fault == "evaluation":
        run["evaluation_shuffled"] = True
    elif fault == "count":
        run["informative_groups"] = 17
    elif fault == "bool":
        groups[0]["permutation"][0] = True
    elif fault == "unshuffled":
        for group in groups:
            group.update(permutation=list(range(8)), assigned=group["original"])
    elif fault == "hand_picked":
        # One constant group, so the assigned rewards stay correct.
        groups[-1]["permutation"] = groups[-1]["permutation"][::-1]
    elif fault == "other_seed":
        run["shuffle_seed"] = SHUFFLE_SEED + 1
    elif fault in ("other_root", "no_root"):
        for shuffled in runs[3:]:
            shuffled["shuffle_seed"] = SHUFFLE_SEED + 1 if fault == "other_root" else None
    elif fault == "index":
        groups[0]["group_index"], groups[1]["group_index"] = 1, 0
    elif fault == "held_out":
        groups[0]["task_id"] = REPO[0]
    elif fault == "order":
        groups[0]["task_id"], groups[1]["task_id"] = groups[1]["task_id"], groups[0]["task_id"]
    elif fault == "repeat":
        groups[0]["permutation"] = [0] * 8
        groups[0]["assigned"] = [1.0] * 8
    else:
        groups[0]["assigned"] = [0.0] * 8
    if fault not in ("digest", "bool"):
        _seal(run)
    with pytest.raises(ValueError, match=message):
        _summaries(runs)


def test_g_rewards_are_never_shuffled() -> None:
    runs = training()
    runs[0]["groups"] = runs[3]["groups"]
    _seal(runs[0])
    with pytest.raises(ValueError, match="only S shuffles"):
        _summaries(runs)
    runs = training()
    runs[0]["shuffle_seed"] = SHUFFLE_SEED
    with pytest.raises(ValueError, match="only S shuffles"):
        _summaries(runs)


# Report --------------------------------------------------------------------


def test_report_is_deterministic() -> None:
    grades, evidence = episodes()
    report = e.evaluate(GYM, checkpoints(), grades, evidence, training())
    text = e.render_report(report)
    assert json.loads(text) == report and text == g.canonical(report) + "\n"
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    assert report["report_sha256"] == g.digest(g.canonical(body))

    shuffled = random.Random(7)
    shuffled.shuffle(grades)
    shuffled.shuffle(evidence)
    # Records and JSON rows give the same bytes.
    records = [e.Grade.model_validate(row) for row in grades]
    again = e.evaluate(GYM, checkpoints()[::-1], records, evidence, training()[::-1])
    assert e.render_report(again) == text

    evidence[0]["signer_key_id"] = "witness-2"
    changed = e.evaluate(GYM, checkpoints(), grades, evidence, training())
    assert changed["evidence_sha256"] != report["evidence_sha256"]
    assert changed["report_sha256"] != report["report_sha256"]
    report["primary"]["confirmatory_passed"] = False
    with pytest.raises(ValueError, match="digest mismatch"):
        e.render_report(report)


def test_records_are_frozen_and_checked_again() -> None:
    grades, evidence = episodes()
    record = e.Grade.model_validate(grades[0])
    with pytest.raises(ValueError, match="frozen"):
        record.__setattr__("passed", False)
    forged = record.model_copy(update=dict(passed="yes"))
    with pytest.raises(ValueError, match="passed"):
        e.evaluate(GYM, checkpoints(), [forged, *grades[1:]], evidence)


def test_null_result_is_published() -> None:
    report = run(lambda arm, seed, task: 8)
    for row in steps(report).values():
        assert (row["lift"], row["p"], row["criteria_met"]) == (0.0, 1.0, False)
    assert confirmed(report) == [False] * 4
    assert report["primary"]["arms"]["S"]["passed"] == 8 * 36
    assert e.render_report(report)
