"""Confirmatory evaluation of GRPO (G) and its shuffled-reward control (S), offline.

``evaluate`` takes a ``gym_eval.Gym`` from ``preflight(manifest, bundle)``, 16 checkpoints, and
one grade plus one evidence sidecar for each of 12,288 episodes: arm A at seed 0 and arms
B, C, D, G and S at seeds 1 to 3, over 24 held-out tasks, with 32 draws each.

The sidecars state what the score validator found. This module checks that those statements
are complete and consistent. It does not verify signatures, and hashes detect changes, not
authorship.

Three kinds of result are kept apart:

- A pass needs accepted Firecracker evidence. A pass without it refuses the whole grid.
- A conclusive failure is a Witness ``fail`` or a deterministic policy failure.
- Anything else is unresolved: ``passed`` is None. It stays in every denominator as not
  passed, is counted, and blocks every confirmatory claim.

The caller turns validated scores into sidecars before they get here:

- ``backend`` and ``verdict`` are the lowercase wire values of ``SandboxKind`` and ``Verdict``.
  An absent evidence level becomes 0 and an absent security acceptance becomes False.
- A Witness ``pass`` or ``fail`` becomes ``scored``. A ``fail`` has evidence level 0, no
  hostile replay and no metric.
- ``no_patch``, ``malformed_action`` and ``sensitive_patch`` end before the ledger, so they
  have no receipt, attempt or backend. A static gate rejection (``static_patch_guard``),
  hostile or vacuous, becomes ``static_reject``. It must have the receipt's verdict, backend,
  receipt ID and attempt ID, but it has no Witness signature.
- A Witness timeout becomes ``error``, even when it is signed and the score validator calls it
  negative, because a slow host can cause it. A Witness or worker error and a Witness-stage
  ``rejected_vacuous`` also become ``error``.
- A score whose receipt or signature is missing or invalid becomes ``missing_proof``.

``held_out_repo`` is the primary endpoint and ``held_out_harness`` the secondary one. They are
never pooled. Four comparisons are tested on the primary endpoint in a fixed order, and
confirmatory claims stop at the first failure. No claim is allowed when the primary base rate
is outside 5% to 60%, and no claim about G is allowed without the reward logs. All statistics
are published either way.
"""

import json
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from swarmlab.contracts.models import EvidenceLevel, SandboxKind, Verdict
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr import heldout_eval_packs as h

type Row = dict[str, Any]
type Arm = Literal["A", "B", "C", "D", "G", "S"]
type Key = tuple[str, str, str, int, str, int]
type Cell = tuple[str, int, str]
type PolicyFailure = Literal["no_patch", "malformed_action", "sensitive_patch", "static_reject"]
type Unresolved = Literal["error", "missing_proof"]

SCHEMA_VERSION = "swarmlab.gym_grpo_eval.v1"
ARM_SEEDS: dict[Arm, tuple[int, ...]] = {
    "A": (0,),
    "B": g.SEEDS,
    "C": g.SEEDS,
    "D": g.SEEDS,
    "G": g.SEEDS,
    "S": g.SEEDS,
}
# Treatment, control, the smallest lift, and whether every seed must be positive and no pack
# negative, in test order. D-C needs only lift and p, as in ``gym_eval``.
SEQUENCE: tuple[tuple[Arm, Arm, Fraction, bool], ...] = (
    ("D", "A", Fraction(20, 100), True),
    ("D", "C", Fraction(10, 100), False),
    ("G", "D", Fraction(5, 100), True),
    ("G", "S", Fraction(5, 100), True),
)
MAX_P = Fraction(5, 100)
FIRECRACKER = SandboxKind.OPENSWARM_FIRECRACKER.value
# The speedup that the two performance packs need before they report an improvement.
MIN_SPEEDUP = 1.15
GROUPS = 64
GROUP_SIZE = 8
MIN_INFORMATIVE_GROUPS = 16
SHUFFLE_SCHEDULE_VERSION = "v1"

_BACKENDS = frozenset(kind.value for kind in SandboxKind)
_SHA256 = r"^[0-9a-f]{64}$"
_ID = r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,255}$"


class _Record(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        hide_input_in_errors=True,
        # Copies made with model_copy(update=...) are not validated until they get here.
        revalidate_instances="always",
    )


class Decoding(_Record):
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    # Generated tokens over the whole episode, not for each turn.
    max_tokens: int = Field(ge=1)
    max_turns: int = Field(ge=1)
    seed_policy: str = Field(pattern=_ID)

    @property
    def sha256(self) -> str:
        return g.digest(g.canonical(self.model_dump(mode="json")))


class Checkpoint(_Record):
    manifest_sha256: str = Field(pattern=_SHA256)
    checkpoint_id: str = Field(pattern=_ID)
    arm: Arm
    seed: int
    weights_sha256: str = Field(pattern=_SHA256)
    repo_decoding: Decoding
    harness_decoding: Decoding
    # Only G and S have these. Both must name the D checkpoint of the same seed.
    parent_checkpoint_id: str | None = None
    reference_sha256: str | None = None


class _Episode(_Record):
    manifest_sha256: str = Field(pattern=_SHA256)
    checkpoint_id: str = Field(pattern=_ID)
    arm: Arm
    seed: int
    task_id: str
    sample_index: int = Field(ge=0, lt=g.SAMPLES)

    @property
    def key(self) -> Key:
        return (
            self.manifest_sha256,
            self.checkpoint_id,
            self.arm,
            self.seed,
            self.task_id,
            self.sample_index,
        )


class Grade(_Episode):
    # None means unresolved. It is never a synonym for failed.
    passed: bool | None
    decoding_sha256: str = Field(pattern=_SHA256)
    generated_tokens: int = Field(ge=0)
    verifier_ms: int = Field(ge=0)
    cost_microusd: int = Field(ge=0)


class Evidence(_Episode):
    status: Literal["scored"] | PolicyFailure | Unresolved
    failure_class: Literal["witness_fail"] | PolicyFailure | None = None
    verdict: str | None = None
    backend: str | None = None
    security_acceptance: bool = False
    evidence_level: int = Field(default=0, ge=0, le=int(EvidenceLevel.VERIFIED_ORACLE))
    # The same length limits as in ``VerificationReceipt``.
    receipt_id: str | None = Field(default=None, min_length=16, max_length=128, pattern=_ID)
    attempt_id: str | None = Field(default=None, min_length=16, max_length=128, pattern=_ID)
    signer_key_id: str | None = Field(default=None, pattern=_ID)
    distinct_hosts_verified: bool = False
    hostile_verified: bool = False
    metric_value: float | None = None


class RewardGroup(_Record):
    """One training group. ``assigned[i]`` must be ``original[permutation[i]]``."""

    group_index: int = Field(ge=0, lt=GROUPS)
    task_id: str
    # Not strict about the container, because a tuple read back from JSON is a list.
    original: tuple[float, ...] = Field(min_length=GROUP_SIZE, max_length=GROUP_SIZE, strict=False)
    permutation: tuple[int, ...] = Field(min_length=GROUP_SIZE, max_length=GROUP_SIZE, strict=False)
    assigned: tuple[float, ...] = Field(min_length=GROUP_SIZE, max_length=GROUP_SIZE, strict=False)


class TrainingRun(_Record):
    """The reward log of one G or S branch, in training order."""

    checkpoint_id: str = Field(pattern=_ID)
    arm: Literal["G", "S"]
    seed: int
    # Only S has one, and all S seeds share it. Fix it before training.
    shuffle_seed: int | None = Field(default=None, ge=0)
    informative_groups: int = Field(ge=0, le=GROUPS)
    evaluation_shuffled: bool
    groups: tuple[RewardGroup, ...] = Field(min_length=GROUPS, max_length=GROUPS, strict=False)
    reward_log_sha256: str = Field(pattern=_SHA256)


_CHECKPOINTS = TypeAdapter(tuple[Checkpoint, ...])
_GRADES = TypeAdapter(tuple[Grade, ...])
_EVIDENCE = TypeAdapter(tuple[Evidence, ...])
_TRAINING = TypeAdapter(tuple[TrainingRun, ...])


def _rows_digest(rows: Sequence[_Record]) -> str:
    return g.digest("".join(g.canonical(row.model_dump(mode="json")) + "\n" for row in rows))


def reward_log_digest(groups: Sequence[RewardGroup]) -> str:
    return _rows_digest(groups)


def expected_shuffle_permutation(
    shuffle_seed: int, seed: int, group_index: int, size: int = GROUP_SIZE
) -> tuple[int, ...]:
    """Return the one permutation that arm S may use for this group.

    This is a Fisher-Yates shuffle. SHA-256 supplies each draw, so the result does not depend
    on a library's random generator. Change ``SHUFFLE_SCHEDULE_VERSION`` if this changes.
    """
    order = list(range(size))
    for i in range(size - 1, 0, -1):
        draw = g.digest(
            g.canonical(
                ["gym_grpo_shuffle", SHUFFLE_SCHEDULE_VERSION, shuffle_seed, seed, group_index, i]
            )
        )
        j = int(draw, 16) % (i + 1)
        order[i], order[j] = order[j], order[i]
    return tuple(order)


# Input checks --------------------------------------------------------------


def _check_gym(gym: g.Gym) -> tuple[dict[str, list[str]], set[str]]:
    """Return the held-out splits and the train tasks, both derived again from the packs."""
    if gym.splits is None or gym.heldout_sha is None:
        raise ValueError("expected a gym bound to a held-out bundle")
    try:
        tasks = h.load_gym_tasks()
        manifest: Row = json.loads(h.render_bundle(tasks)[h.MANIFEST])
        splits = {
            split: [task.problem_id for task in found]
            for split, found in h.assign_splits(tasks).items()
        }
    except h.HeldoutError as exc:
        raise ValueError(f"Gym packs: {exc}") from None
    if (
        gym.heldout_sha != manifest["sha256"]
        or gym.splits != splits
        or gym.tasks != sorted(task for found in splits.values() for task in found)
    ):
        raise ValueError("gym splits differ from the pinned held-out packs")
    return splits, {task.problem_id for task in tasks if not task.held_out}


def _check_checkpoints(gym: g.Gym, rows: Sequence[Checkpoint]) -> dict[tuple[str, int], Checkpoint]:
    found = {(row.arm, row.seed): row for row in rows}
    grid = {(arm, seed) for arm, seeds in ARM_SEEDS.items() for seed in seeds}
    if len(found) != len(rows) or set(found) != grid:
        raise ValueError("expected one checkpoint for every arm and seed")
    for name in ("checkpoint_id", "weights_sha256"):
        if len({getattr(row, name) for row in rows}) != len(rows):
            raise ValueError(f"two checkpoints share one {name}")
    first = rows[0]
    if first.harness_decoding.max_turns != 1:
        raise ValueError("the harness split is single shot")
    for row in rows:
        where = f"checkpoint {row.arm}{row.seed}"
        if row.manifest_sha256 != gym.sha:
            raise ValueError(f"{where}: other manifest")
        if (row.repo_decoding, row.harness_decoding) != (
            first.repo_decoding,
            first.harness_decoding,
        ):
            raise ValueError(f"{where}: decoding differs between checkpoints")
        lineage = (row.parent_checkpoint_id, row.reference_sha256)
        if row.arm in ("G", "S"):
            parent = found["D", row.seed]
            if lineage != (parent.checkpoint_id, parent.weights_sha256):
                raise ValueError(f"{where}: lineage is not the D checkpoint of the same seed")
        elif lineage != (None, None):
            raise ValueError(f"{where}: only G and S have a parent")
    return found


def _index[T: _Episode](
    rows: Sequence[T], expected: set[Key], tasks: set[str], role: str
) -> dict[Key, T]:
    """Require exactly one row for each expected episode."""
    found: dict[Key, T] = {}
    for row in rows:
        if row.key in found:
            raise ValueError(f"{role}: duplicate episode")
        if row.task_id not in tasks:
            raise ValueError(f"{role}: train or unknown task")
        if row.key not in expected:
            raise ValueError(f"{role}: episode is not bound to this manifest and checkpoint")
        found[row.key] = row
    if missing := len(expected) - len(found):
        raise ValueError(f"{role}: {missing} of {len(expected)} episodes are missing")
    return found


def _eligible_metric(task: str, value: float | None) -> bool:
    if value is None:
        return False
    return value == 1 if task.startswith(h.OSS + ":") else value >= MIN_SPEEDUP


def _policy_faults(grade: Grade, proof: Evidence) -> dict[str, bool]:
    # The static gate is the only policy failure for which the server writes a receipt.
    static = proof.status == "static_reject"
    verdicts = (Verdict.REJECTED_HOSTILE.value, Verdict.REJECTED_VACUOUS.value)
    return {
        "passed": grade.passed is not False,
        "failure_class": proof.failure_class != proof.status,
        "verdict": proof.verdict not in (verdicts if static else (None,)),
        # A static receipt names the configured backend, although nothing ran on it.
        "backend": proof.backend not in (_BACKENDS if static else (None,)),
        "security_acceptance": proof.security_acceptance,
        "evidence_level": proof.evidence_level != EvidenceLevel.UNTESTED,
        "receipt_id": (proof.receipt_id is not None) != static,
        "attempt_id": (proof.attempt_id is not None) != static,
        "signer_key_id": proof.signer_key_id is not None,
        "distinct_hosts_verified": proof.distinct_hosts_verified,
        "hostile_verified": proof.hostile_verified,
        "metric_value": proof.metric_value is not None,
    }


def _outcome(grade: Grade, proof: Evidence) -> str:
    """Return ``pass``, a failure class or an unresolved status. Refuse any contradiction."""
    where = f"{grade.arm}{grade.seed} {grade.task_id} #{grade.sample_index}"
    if proof.status in ("error", "missing_proof"):
        if grade.passed is not None or proof.failure_class is not None:
            raise ValueError(f"{where}: unresolved evidence cannot carry a grade")
        return proof.status
    if grade.passed is None:
        raise ValueError(f"{where}: resolved evidence without a grade")

    if proof.status != "scored":
        if bad := [name for name, fault in _policy_faults(grade, proof).items() if fault]:
            raise ValueError(f"{where}: invalid {proof.status} record ({', '.join(bad)})")
        return proof.status

    # A weak failure in a control arm inflates a lift just as a weak pass does in the
    # treatment arm, so both need an accepted, signed replay on a separate host.
    faults = {
        "backend": proof.backend != FIRECRACKER,
        "security_acceptance": not proof.security_acceptance,
        "receipt_id": proof.receipt_id is None,
        "attempt_id": proof.attempt_id is None,
        "signer_key_id": proof.signer_key_id is None,
        "distinct_hosts_verified": not proof.distinct_hosts_verified,
    }
    if grade.passed:
        faults |= {
            "verdict": proof.verdict != Verdict.PASS.value,
            "failure_class": proof.failure_class is not None,
            "evidence_level": proof.evidence_level < EvidenceLevel.LIMITED,
            "hostile_verified": not proof.hostile_verified,
            "metric_value": not _eligible_metric(grade.task_id, proof.metric_value),
        }
    else:
        # Failures always have evidence level 0 and no metric, and no mutants are replayed.
        faults |= {
            "verdict": proof.verdict != Verdict.FAIL.value,
            "failure_class": proof.failure_class != "witness_fail",
            "evidence_level": proof.evidence_level != EvidenceLevel.UNTESTED,
            "hostile_verified": proof.hostile_verified,
            "metric_value": proof.metric_value is not None,
        }
    if bad := [name for name, fault in faults.items() if fault]:
        kind = "pass" if grade.passed else "failure"
        raise ValueError(f"{where}: unproven {kind} ({', '.join(bad)})")
    return "pass" if grade.passed else "witness_fail"


def _check_training(
    runs: Sequence[TrainingRun], checkpoints: dict[tuple[str, int], Checkpoint], train: set[str]
) -> list[Row]:
    """Check the reward logs of all six branches and summarize them."""
    found = {(run.arm, run.seed): run for run in runs}
    if len(found) != len(runs) or set(found) != {(a, s) for a in ("G", "S") for s in g.SEEDS}:
        raise ValueError("training: expected one run for every G and S seed")
    if len({run.shuffle_seed for run in runs if run.arm == "S"}) != 1:
        raise ValueError("training: the S seeds must share one shuffle_seed")
    summary: list[Row] = []
    for (arm, seed), run in sorted(found.items()):
        where = f"training {arm}{seed}"
        if run.checkpoint_id != checkpoints[arm, seed].checkpoint_id:
            raise ValueError(f"{where}: other checkpoint")
        if run.evaluation_shuffled:
            raise ValueError(f"{where}: evaluation rewards were shuffled")
        if run.reward_log_sha256 != reward_log_digest(run.groups):
            raise ValueError(f"{where}: reward log digest mismatch")
        if [group.group_index for group in run.groups] != list(range(GROUPS)):
            raise ValueError(f"{where}: groups are not in training order")
        order = [group.task_id for group in run.groups]
        # Two passes over the 32 train tasks. This also refuses every held-out task.
        half = GROUPS // 2
        if sorted(order[:half]) != sorted(train) or sorted(order[half:]) != sorted(train):
            raise ValueError(f"{where}: groups are not two passes over the train tasks")
        if order != [group.task_id for group in found["G", seed].groups]:
            raise ValueError(f"{where}: task order differs from G")
        identity = tuple(range(GROUP_SIZE))
        for group in run.groups:
            if tuple(sorted(group.permutation)) != identity or group.assigned != tuple(
                group.original[i] for i in group.permutation
            ):
                raise ValueError(f"{where}: assigned rewards do not follow the permutation")
        moved = sum(group.permutation != identity for group in run.groups)
        if arm == "G":
            if moved or run.shuffle_seed is not None:
                raise ValueError(f"{where}: only S shuffles training rewards")
        elif run.shuffle_seed is None:
            raise ValueError(f"{where}: S needs a shuffle_seed")
        elif any(
            group.permutation
            != expected_shuffle_permutation(
                run.shuffle_seed, seed, group.group_index, len(group.original)
            )
            for group in run.groups
        ):
            raise ValueError(f"{where}: permutations differ from the shuffle schedule")
        # Permuting equal rewards changes nothing, so only informative groups can change.
        changed = sum(group.assigned != group.original for group in run.groups)
        if arm == "S" and not changed:
            raise ValueError(f"{where}: the shuffle changed no informative group")
        informative = sum(len(set(group.original)) > 1 for group in run.groups)
        if informative != run.informative_groups:
            raise ValueError(f"{where}: informative group count mismatch")
        if informative < MIN_INFORMATIVE_GROUPS:
            raise ValueError(f"{where}: fewer than {MIN_INFORMATIVE_GROUPS} informative groups")
        summary.append(
            dict(
                arm=arm,
                seed=seed,
                informative_groups=informative,
                constant_groups=GROUPS - informative,
                permuted_groups=moved,
                changed_groups=changed,
                shuffle_seed=run.shuffle_seed,
                shuffle_schedule=SHUFFLE_SCHEDULE_VERSION if arm == "S" else None,
                reward_log_sha256=run.reward_log_sha256,
            )
        )
    return summary


# Statistics ----------------------------------------------------------------


def _arm_summary(
    arm: Arm, tasks: list[str], grades: Sequence[Grade], outcomes: dict[Key, str]
) -> Row:
    rows = [row for row in grades if row.arm == arm and row.task_id in tasks]
    classes = Counter(outcomes[row.key] for row in rows)
    draws = len(ARM_SEEDS[arm]) * g.SAMPLES
    passed = Counter(row.task_id for row in rows if row.passed)
    unresolved = classes["error"] + classes["missing_proof"]
    return dict(
        seeds=list(ARM_SEEDS[arm]),
        episodes=len(rows),
        passed=classes["pass"],
        failed=len(rows) - classes["pass"] - unresolved,
        unresolved=unresolved,
        outcomes=dict(classes),
        pass_fraction=classes["pass"] / len(rows),
        draws_per_task=draws,
        task_pass_counts={task: passed[task] for task in tasks},
        task_pass_fractions={task: passed[task] / draws for task in tasks},
        costs=dict(
            generated_tokens=sum(row.generated_tokens for row in rows),
            verifier_ms=sum(row.verifier_ms for row in rows),
            cost_microusd=sum(row.cost_microusd for row in rows),
        ),
    )


def _compare(
    passed: Counter[Cell],
    unresolved: Counter[Cell],
    tasks: list[str],
    treatment: Arm,
    control: Arm,
    min_lift: Fraction,
    consistent: bool,
) -> Row:
    """Compare two arms over one split, pairing by task and by seed."""

    def count(table: Counter[Cell], arm: Arm, seed: int, task: str) -> int:
        # The one base checkpoint is paired with every seed.
        return table[arm, 0 if arm == "A" else seed, task]

    cells = {
        (seed, task): count(passed, treatment, seed, task) - count(passed, control, seed, task)
        for seed in g.SEEDS
        for task in tasks
    }
    by_task = {task: sum(cells[seed, task] for seed in g.SEEDS) for task in tasks}
    by_seed = {seed: sum(cells[seed, task] for task in tasks) for seed in g.SEEDS}
    by_pack: Counter[str] = Counter()
    for task, delta in by_task.items():
        by_pack[task.partition(":")[0]] += delta
    open_treatment, open_control = (
        sum(count(unresolved, arm, seed, task) for seed in g.SEEDS for task in tasks)
        for arm in (treatment, control)
    )
    runs = len(tasks) * len(g.SEEDS) * g.SAMPLES
    total = sum(by_task.values())
    p = g.sign_flip(list(by_task.values()))
    criteria = dict(lift=Fraction(total, runs) >= min_lift, p=p <= MAX_P)
    if consistent:
        criteria |= dict(
            every_seed_positive=min(by_seed.values()) > 0,
            no_negative_pack=min(by_pack.values()) >= 0,
        )
    return dict(
        comparison=f"{treatment}-{control}",
        min_lift=float(min_lift),
        max_p=float(MAX_P),
        lift=total / runs,
        # The lift if every unresolved episode had gone against, or for, the treatment.
        lift_bounds=[(total - open_control) / runs, (total + open_treatment) / runs],
        p=float(p),
        delta_count=total,
        paired_draws=runs,
        draws_per_task=len(g.SEEDS) * g.SAMPLES,
        task_delta_counts=by_task,
        seed_delta_counts={str(seed): delta for seed, delta in by_seed.items()},
        pack_delta_counts=dict(by_pack),
        unresolved_draws={"treatment": open_treatment, "control": open_control},
        criteria=criteria,
        criteria_met=all(criteria.values()),
    )


def _split_report(tasks: list[str], grades: Sequence[Grade], outcomes: dict[Key, str]) -> Row:
    passed: Counter[Cell] = Counter()
    unresolved: Counter[Cell] = Counter()
    for row in grades:
        if row.passed:
            passed[row.arm, row.seed, row.task_id] += 1
        elif row.passed is None:
            unresolved[row.arm, row.seed, row.task_id] += 1
    arms = {arm: _arm_summary(arm, tasks, grades, outcomes) for arm in ARM_SEEDS}
    try:
        g.headroom(arms["A"]["pass_fraction"])
        headroom = True
    except ValueError:
        headroom = False
    return dict(
        tasks=tasks,
        arms=arms,
        # On the primary split this also gates every confirmatory claim.
        base_headroom_ok=headroom,
        comparisons=[_compare(passed, unresolved, tasks, *step) for step in SEQUENCE],
    )


def evaluate(
    gym: g.Gym,
    checkpoints: Sequence[Checkpoint | Row],
    grades: Sequence[Grade | Row],
    evidence: Sequence[Evidence | Row],
    training: Sequence[TrainingRun | Row] | None = None,
) -> Row:
    """Check every input, then score both splits. Raises ``ValueError`` on any broken rule.

    Without ``training`` the report holds ``"training": null``. D-A and D-C can still be
    confirmed, but G-D, G-S and the primary result cannot.
    """
    splits, train = _check_gym(gym)
    points = _check_checkpoints(gym, _CHECKPOINTS.validate_python(tuple(checkpoints)))
    expected = {
        (gym.sha, point.checkpoint_id, arm, seed, task, sample)
        for (arm, seed), point in points.items()
        for task in gym.tasks
        for sample in range(g.SAMPLES)
    }
    if max(len(grades), len(evidence)) > len(expected):
        raise ValueError("duplicate or unbound episodes: more rows than the grid holds")
    tasks = set(gym.tasks)
    graded = _index(_GRADES.validate_python(tuple(grades)), expected, tasks, "grades")
    proofs = _index(_EVIDENCE.validate_python(tuple(evidence)), expected, tasks, "evidence")

    base = points["A", 0]
    decoding = {h.REPO: base.repo_decoding, h.HARNESS: base.harness_decoding}
    digests = {split: config.sha256 for split, config in decoding.items()}
    split_of = {task: split for split, found in splits.items() for task in found}
    outcomes: dict[Key, str] = {}
    for key, grade in graded.items():
        split = split_of[grade.task_id]
        if grade.decoding_sha256 != digests[split]:
            raise ValueError("grades: episode used another decoding config")
        if grade.generated_tokens > decoding[split].max_tokens:
            raise ValueError("grades: episode exceeds the token limit")
        outcomes[key] = _outcome(grade, proofs[key])
    for name in ("receipt_id", "attempt_id"):
        ids = [value for row in proofs.values() if (value := getattr(row, name)) is not None]
        if len(set(ids)) != len(ids):
            raise ValueError(f"evidence: two episodes share one {name}")
    runs = (
        None
        if training is None
        else _check_training(_TRAINING.validate_python(tuple(training)), points, train)
    )

    rows = [graded[key] for key in sorted(graded)]
    unresolved = sum(row.passed is None for row in rows)
    reports = {split: _split_report(found, rows, outcomes) for split, found in splits.items()}
    headroom = reports[h.REPO]["base_headroom_ok"]
    allowed = unresolved == 0 and headroom
    stopped_at: str | None = None
    for step in cast(list[Row], reports[h.REPO]["comparisons"]):
        if runs is None and step["comparison"].startswith("G-"):
            allowed = False
        step["confirmatory_allowed"] = allowed
        allowed = step["confirmatory_passed"] = allowed and step["criteria_met"]
        if not allowed and stopped_at is None:
            stopped_at = step["comparison"]
    report: Row = dict(
        schema_version=SCHEMA_VERSION,
        manifest_sha256=gym.sha,
        heldout_manifest_sha256=gym.heldout_sha,
        checkpoints=[points[key].model_dump(mode="json") for key in sorted(points)],
        decoding_sha256=digests,
        grades_sha256=_rows_digest(rows),
        evidence_sha256=_rows_digest([proofs[key] for key in sorted(proofs)]),
        signer_key_ids=sorted({p.signer_key_id for p in proofs.values() if p.signer_key_id}),
        episodes=len(rows),
        unresolved_episodes=unresolved,
        training=runs,
        primary=dict(
            split=h.REPO,
            **reports[h.REPO],
            confirmatory_passed=stopped_at is None,
            stopped_at=stopped_at,
            blocked_by_unresolved=unresolved > 0,
            blocked_by_base_headroom=not headroom,
            blocked_by_missing_training=runs is None,
        ),
        # Descriptive only. Its comparisons have no confirmatory fields.
        secondary=dict(split=h.HARNESS, **reports[h.HARNESS]),
    )
    return {**report, "report_sha256": g.digest(g.canonical(report))}


def render_report(report: Row) -> str:
    """Serialize a report as one canonical JSON line after checking its digest."""
    body = {key: value for key, value in report.items() if key != "report_sha256"}
    if report.get("report_sha256") != g.digest(g.canonical(body)):
        raise ValueError("report digest mismatch")
    return g.canonical(report) + "\n"
