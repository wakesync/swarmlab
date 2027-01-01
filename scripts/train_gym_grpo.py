"""Offline-testable V1-E-06 GRPO (G) and shuffled-reward control (S) trainer.

Implements the preregistered V1-E-06 RLVR protocol:
- Forks each D checkpoint (seeds 1, 2, 3) identically into GRPO arm G and
  shuffled-reward control arm S with a frozen D reference digest pinned per seed.
- Executes two deterministic SHA-256 permutations of the 32 locked Gym train
  tasks (64 groups per branch/seed, 8 independent on-policy episodes per group =
  512 episodes per run, 3,072 episodes across all 6 runs).
- Pairs prompt order, per-episode sampling seeds, and compute caps across G and S
  for the same seed without pairing trajectories after policies diverge.
- Never shuffles evaluation (evaluation_shuffled = False) and performs no
  best-checkpoint selection.
- Normalizes group rewards using population SD + 1e-8 (for arm S, after uniformly
  permuting within each group via gym_grpo_eval.expected_shuffle_permutation).
- Skips both optimizer steps on constant groups, counts and reports them, and
  never backfills. Aborts loudly if fewer than 16 informative groups occur.
- Bounds infrastructure retries (Witness timeout, invalid_group, INFRA_ERROR, or
  transport error) to at most one identical replay retry per episode, then aborts
  loudly without silently dropping or backfilling episodes.

torch, transformers, and peft are lazily imported only inside the live GPU backend
so planning, scheduling, GRPO loss math, rollout orchestration with injected fakes,
and validated TrainingRun / JSONL metric emission run 100% offline on CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import signal
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, Protocol, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.contracts.models import Attempt, EvidenceLevel, Verdict, VerificationReceipt
from swarmlab.harness.live_agent import SubmissionGate
from swarmlab.rlvr import gym_eval as g
from swarmlab.rlvr import gym_grpo_eval as e
from swarmlab.rlvr import gym_rollout as r
from swarmlab.rlvr import heldout_eval_packs as h
from swarmlab.rlvr._bounded import (
    DEFAULT_MAX_JSON_BYTES,
    is_finite_number,
    is_strict_int,
    loads_strict_json,
    read_bounded_bytes,
    require_int,
    write_file_atomic,
)
from swarmlab.rlvr.env_server import RLVREnvError
from swarmlab.rlvr.gym_fleet import GymTaskBinding

type Row = dict[str, Any]
type GRPOArm = Literal["G", "S"]

# Preregistered constants reused directly from gym_grpo_eval / gym_eval (zero divergence).
GROUPS: int = e.GROUPS
GROUP_SIZE: int = e.GROUP_SIZE
MIN_INFORMATIVE_GROUPS: int = e.MIN_INFORMATIVE_GROUPS
SEEDS: tuple[int, ...] = g.SEEDS
SHUFFLE_SCHEDULE_VERSION: str = e.SHUFFLE_SCHEDULE_VERSION
expected_shuffle_permutation = e.expected_shuffle_permutation
RewardGroup = e.RewardGroup
TrainingRun = e.TrainingRun
reward_log_digest = e.reward_log_digest

ARMS: tuple[GRPOArm, ...] = ("G", "S")
PASSES_PER_RUN: int = 2
TRAIN_TASKS_COUNT: int = GROUPS // PASSES_PER_RUN
EPISODES_PER_RUN: int = GROUPS * GROUP_SIZE
TOTAL_RUNS: int = len(ARMS) * len(SEEDS)
TOTAL_EPISODES: int = TOTAL_RUNS * EPISODES_PER_RUN

# Decoding protocol (Plan section 5).
TEMPERATURE: float = 0.8
TOP_P: float = 0.95
MAX_TURNS: int = 8
MAX_GENERATED_TOKENS: int = 2048
SEED_POLICY: str = "sha256-v1"

# Optimizer and GRPO update protocol (Plan section 5).
STUDENT: str = g.STUDENT
DTYPE: str = "bfloat16"
OPTIMIZER: str = "AdamW"
OPTIMIZER_STEPS_PER_GROUP: int = 2
MAX_OPTIMIZER_STEPS_PER_RUN: int = GROUPS * OPTIMIZER_STEPS_PER_GROUP
TOTAL_MAX_OPTIMIZER_STEPS: int = TOTAL_RUNS * MAX_OPTIMIZER_STEPS_PER_RUN
LR: float = 1e-6
CLIP_RATIO: float = 0.2
KL_COEFF: float = 0.02
GRAD_NORM_CAP: float = 1.0
ADVANTAGE_EPS: float = 1e-8
KL_ESTIMATOR: str = "schulman_k3"

# Control / retry / evaluation protocol invariants.
MAX_INFRA_RETRIES: int = 1
EVALUATION_SHUFFLED: bool = False
BEST_CHECKPOINT_SELECTION: bool = False
SCHEDULE_VERSION: str = "v1"
PLAN_SCHEMA_VERSION: str = "swarmlab.train_gym_grpo.plan.v1"
METRICS_SCHEMA_VERSION: str = "swarmlab.train_gym_grpo.metrics.v1"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,255}$")
_REWARD_ABS_TOL: float = 1e-9
_POLICY_FAILURE_MALFORMED_REWARD: float = 0.0

if (
    e.ARM_SEEDS["G"] != SEEDS
    or e.ARM_SEEDS["S"] != SEEDS
    or GROUPS != 64
    or GROUP_SIZE != 8
    or MIN_INFORMATIVE_GROUPS != 16
    or TRAIN_TASKS_COUNT != 32
):
    raise RuntimeError("GRPO protocol constants drifted from gym_grpo_eval")


class GRPOAbortError(RuntimeError):
    """Fail-closed abort triggered by infra retry exhaustion or protocol gates."""


class EpisodeInfraError(RuntimeError):
    """Retryable infrastructure error raised during episode rollout or scoring."""


@dataclass(frozen=True, slots=True)
class ParentCheckpoint:
    """Pinned D checkpoint from which matching G and S seeds fork identically."""

    seed: int
    checkpoint_id: str
    weights_sha256: str
    adapter_path: str | None = None

    def __post_init__(self) -> None:
        if not is_strict_int(self.seed) or self.seed not in SEEDS:
            raise ValueError(f"parent checkpoint seed must be in {SEEDS}, got {self.seed!r}")
        if not _ID_RE.fullmatch(self.checkpoint_id):
            raise ValueError(f"invalid parent checkpoint_id: {self.checkpoint_id!r}")
        if not _SHA256_RE.fullmatch(self.weights_sha256):
            raise ValueError(f"invalid parent weights_sha256: {self.weights_sha256!r}")
        if self.adapter_path is not None and not self.adapter_path.strip():
            raise ValueError("adapter_path must be None or non-empty")


@dataclass(frozen=True, slots=True)
class GRPOLossMetrics:
    """Scalar GRPO step metrics returned by both pure-Python and Torch backends."""

    loss: float
    mean_kl: float
    clip_fraction: float
    generated_tokens: int
    episode_losses: tuple[float, ...]
    episode_kls: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class EpisodeRequest:
    """Deterministic identity and sampling seed for one on-policy episode."""

    arm: GRPOArm
    seed: int
    group_index: int
    episode_index: int
    task_id: str
    sampling_seed: int
    attempt: int = 0


@dataclass(frozen=True, slots=True)
class EpisodeSample:
    """One executed, Witness-validated episode plus stored behavior/reference logprobs."""

    episode_result: r.EpisodeResult
    validation: r.ScoreValidationResult
    behavior_logprobs: tuple[float, ...] = ()
    reference_logprobs: tuple[float, ...] = ()
    generated_mask: tuple[int, ...] = ()
    token_ids: tuple[int, ...] = ()
    generated_tokens: int = 0
    verifier_ms: int = 0
    cost_microusd: int = 0

    def __post_init__(self) -> None:
        if not is_strict_int(self.generated_tokens) or self.generated_tokens < 0:
            raise ValueError("generated_tokens must be a non-negative int")
        if not is_strict_int(self.verifier_ms) or self.verifier_ms < 0:
            raise ValueError("verifier_ms must be a non-negative int")
        if not is_strict_int(self.cost_microusd) or self.cost_microusd < 0:
            raise ValueError("cost_microusd must be a non-negative int")
        if self.generated_mask:
            n = len(self.generated_mask)
            if self.behavior_logprobs and len(self.behavior_logprobs) != n:
                raise ValueError("behavior_logprobs length must match generated_mask")
            if self.reference_logprobs and len(self.reference_logprobs) != n:
                raise ValueError("reference_logprobs length must match generated_mask")
            if self.token_ids and len(self.token_ids) != n:
                raise ValueError("token_ids length must match generated_mask")


@dataclass(frozen=True, slots=True)
class GroupUpdateRequest:
    """Input to one GRPO optimizer step on an informative group."""

    arm: GRPOArm
    seed: int
    group_index: int
    step_index: int
    reward_group: RewardGroup
    advantages: tuple[float, ...]
    samples: tuple[EpisodeSample, ...]
    clip_ratio: float = CLIP_RATIO
    kl_coeff: float = KL_COEFF
    grad_norm_cap: float = GRAD_NORM_CAP
    lr: float = LR


@dataclass(frozen=True, slots=True)
class BranchRunResult:
    """Validated TrainingRun plus per-group JSONL metrics and run summary."""

    training_run: TrainingRun
    metrics_rows: tuple[Row, ...]
    summary: Row


class EpisodeRunner(Protocol):
    def __call__(self, request: EpisodeRequest) -> EpisodeSample: ...


class GroupUpdater(Protocol):
    def __call__(self, request: GroupUpdateRequest) -> GRPOLossMetrics: ...


class ScoreValidator(Protocol):
    def __call__(
        self,
        request: EpisodeRequest,
        binding: GymTaskBinding,
        episode: r.EpisodeResult,
    ) -> r.ScoreValidationResult: ...


class EpisodeArtifactResolver(Protocol):
    def __call__(
        self,
        request: EpisodeRequest,
        episode: r.EpisodeResult,
    ) -> tuple[Attempt | None, bytes | None, VerificationReceipt | None]: ...


class LogprobScorer(Protocol):
    def __call__(
        self,
        request: EpisodeRequest,
        episode: r.EpisodeResult,
    ) -> tuple[tuple[float, ...], tuple[float, ...], tuple[int, ...], tuple[int, ...]]: ...


# Validation helpers --------------------------------------------------------


def _check_sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{name} must be 64 lowercase hex characters")
    return value


def _check_id(value: object, name: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ValueError(f"{name} must match {_ID_RE.pattern}")
    return value


def _check_arm(arm: object) -> GRPOArm:
    if arm == "G":
        return "G"
    if arm == "S":
        return "S"
    raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")


def _check_seed(seed: object) -> int:
    if not is_strict_int(seed) or seed not in SEEDS:
        raise ValueError(f"seed must be in {SEEDS}, got {seed!r}")
    return seed


def _check_non_negative_seed(value: object, name: str) -> int:
    return require_int(value, name=name, low=0)


def _normalize_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _coerce_parent_checkpoints(
    raw: Mapping[int, ParentCheckpoint | Mapping[str, Any]],
) -> dict[int, ParentCheckpoint]:
    raw_obj = cast(object, raw)
    if not isinstance(raw_obj, Mapping):
        raise ValueError("parent_checkpoints must be a mapping keyed by seed")
    raw_map = cast(Mapping[object, object], raw_obj)
    if set(raw_map.keys()) != set(SEEDS) or any(not is_strict_int(k) for k in raw_map):
        raise ValueError(f"parent_checkpoints must contain exact seeds {SEEDS}")
    out: dict[int, ParentCheckpoint] = {}
    seen_ids: set[str] = set()
    seen_digests: set[str] = set()
    for seed in SEEDS:
        entry = raw_map[seed]
        if isinstance(entry, ParentCheckpoint):
            cp = entry
        elif isinstance(entry, Mapping):
            entry_map = cast(Mapping[str, Any], entry)
            entry_seed = entry_map.get("seed", seed)
            if not is_strict_int(entry_seed):
                raise ValueError(f"parent checkpoint seed for {seed} must be an int")
            cid = _check_id(
                entry_map.get("checkpoint_id"), f"parent_checkpoints[{seed}].checkpoint_id"
            )
            wsha = _check_sha256(
                entry_map.get("weights_sha256"), f"parent_checkpoints[{seed}].weights_sha256"
            )
            raw_path = entry_map.get("adapter_path")
            if raw_path is not None and not isinstance(raw_path, str):
                raise ValueError(f"parent_checkpoints[{seed}].adapter_path must be str or None")
            cp = ParentCheckpoint(
                seed=entry_seed,
                checkpoint_id=cid,
                weights_sha256=wsha,
                adapter_path=raw_path,
            )
        else:
            raise ValueError(f"parent_checkpoints[{seed}] must be ParentCheckpoint or mapping")
        if cp.seed != seed:
            raise ValueError(f"parent_checkpoints[{seed}] seed mismatch: got {cp.seed}")
        if cp.checkpoint_id in seen_ids:
            raise ValueError(f"duplicate parent checkpoint_id: {cp.checkpoint_id}")
        if cp.weights_sha256 in seen_digests:
            raise ValueError(f"duplicate parent weights_sha256: {cp.weights_sha256}")
        seen_ids.add(cp.checkpoint_id)
        seen_digests.add(cp.weights_sha256)
        out[seed] = cp
    return out


# Locked train tasks and deterministic paired scheduling --------------------


def load_locked_train_tasks(problems: Path | None = None) -> tuple[str, ...]:
    """Load the 32 locked train task IDs from heldout_eval_packs.load_gym_tasks()."""
    gym_tasks = h.load_gym_tasks() if problems is None else h.load_gym_tasks(problems)
    train = sorted(task.problem_id for task in gym_tasks if not task.held_out)
    held_out = sorted(task.problem_id for task in gym_tasks if task.held_out)
    if len(train) != TRAIN_TASKS_COUNT or len(held_out) != 24:
        raise ValueError(
            f"unexpected locked Gym split counts: train={len(train)}, held_out={len(held_out)}"
        )
    if set(train) & set(held_out):
        raise ValueError("train and held-out task sets overlap")
    return tuple(train)


def validate_train_tasks(
    tasks: Sequence[str],
    *,
    problems: Path | None = None,
) -> tuple[str, ...]:
    """Validate that ``tasks`` is the exact 32-task locked train split; refuse any held-out task."""
    if isinstance(tasks, str | bytes):
        raise ValueError("tasks must be a sequence of task IDs, not str/bytes")
    gym_tasks = h.load_gym_tasks() if problems is None else h.load_gym_tasks(problems)
    locked_train = {task.problem_id for task in gym_tasks if not task.held_out}
    locked_held_out = {task.problem_id for task in gym_tasks if task.held_out}
    if len(locked_train) != TRAIN_TASKS_COUNT:
        raise ValueError(f"unexpected locked train task count: {len(locked_train)}")

    raw_items: list[object] = list(tasks)
    items: list[str] = []
    for t in raw_items:
        if not isinstance(t, str) or not t:
            raise ValueError("every task ID must be a non-empty string")
        items.append(t)
    if len(set(items)) != len(items):
        raise ValueError("duplicate task IDs in training task list")

    item_set = set(items)
    leaked = sorted(item_set & locked_held_out)
    if leaked:
        raise ValueError(f"held-out task(s) refused for training: {', '.join(leaked[:4])}")
    unknown = sorted(item_set - locked_train)
    if unknown:
        raise ValueError(f"unknown task(s) not in locked train split: {', '.join(unknown[:4])}")
    missing = sorted(locked_train - item_set)
    if missing:
        raise ValueError(
            f"incomplete train split: missing {len(missing)} of {TRAIN_TASKS_COUNT} locked tasks"
        )
    return tuple(sorted(item_set))


def _sha256_permutation(items: Sequence[str], domain: list[object]) -> tuple[str, ...]:
    order = list(items)
    for i in range(len(order) - 1, 0, -1):
        draw = g.digest(g.canonical([*domain, i]))
        j = int(draw, 16) % (i + 1)
        order[i], order[j] = order[j], order[i]
    return tuple(order)


def build_task_schedule(
    tasks: Sequence[str],
    seed: int,
    schedule_seed: int,
    *,
    problems: Path | None = None,
) -> tuple[str, ...]:
    """Build two deterministic SHA-256 permutations of the 32 locked train tasks (64 groups).

    Depends only on ``(schedule_seed, seed)``, never on arm, so G and S for the
    same seed always share the exact same 64-group prompt order.
    """
    locked = validate_train_tasks(tasks, problems=problems)
    checked_seed = _check_seed(seed)
    checked_schedule_seed = _check_non_negative_seed(schedule_seed, "schedule_seed")

    schedule: list[str] = []
    for pass_index in range(PASSES_PER_RUN):
        perm = _sha256_permutation(
            locked,
            [
                "gym_grpo_task_schedule",
                SCHEDULE_VERSION,
                checked_schedule_seed,
                checked_seed,
                pass_index,
            ],
        )
        schedule.extend(perm)
    if len(schedule) != GROUPS:
        raise ValueError(f"expected {GROUPS} groups in task schedule, got {len(schedule)}")
    return tuple(schedule)


def episode_sampling_seed(
    schedule_seed: int,
    seed: int,
    group_index: int,
    episode_index: int,
) -> int:
    """Derive a deterministic 31-bit per-episode sampling seed shared by G and S of a seed."""
    checked_schedule_seed = _check_non_negative_seed(schedule_seed, "schedule_seed")
    checked_seed = _check_seed(seed)
    checked_group = require_int(group_index, name="group_index", low=0, high=GROUPS - 1)
    checked_episode = require_int(episode_index, name="episode_index", low=0, high=GROUP_SIZE - 1)
    digest = g.digest(
        g.canonical(
            [
                "gym_grpo_episode_seed",
                SCHEDULE_VERSION,
                checked_schedule_seed,
                checked_seed,
                checked_group,
                checked_episode,
            ]
        )
    )
    return int(digest[:16], 16) & 0x7FFF_FFFF


def training_decoding_config() -> e.Decoding:
    """Return the preregistered on-policy rollout decoding configuration."""
    return e.Decoding(
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_GENERATED_TOKENS,
        max_turns=MAX_TURNS,
        seed_policy=SEED_POLICY,
    )


# Preregistered dry-run plan builder ----------------------------------------


def plan(
    *,
    manifest_sha256: str,
    parent_checkpoints: Mapping[int, ParentCheckpoint | Mapping[str, Any]],
    shuffle_seed: int,
    schedule_seed: int,
    max_episodes: int = TOTAL_EPISODES,
    max_optimizer_steps: int = TOTAL_MAX_OPTIMIZER_STEPS,
    tasks: Sequence[str] | None = None,
    arms: Sequence[str] = ARMS,
    seeds: Sequence[int] = SEEDS,
    max_budget_usd: float | None = None,
    usd_per_hour: float | None = None,
    student_tokenizer_sha256: str | None = None,
    problems: Path | None = None,
) -> Row:
    """Validate and emit the complete 6-run preregistered GRPO + S plan offline on CPU."""
    checked_manifest = _check_sha256(manifest_sha256, "manifest_sha256")
    checked_shuffle_seed = _check_non_negative_seed(shuffle_seed, "shuffle_seed")
    checked_schedule_seed = _check_non_negative_seed(schedule_seed, "schedule_seed")

    if tuple(arms) != ARMS:
        raise ValueError(f"partial or invalid arms refused: expected {ARMS}, got {tuple(arms)!r}")
    if any(not is_strict_int(s) for s in seeds) or tuple(seeds) != SEEDS:
        raise ValueError(
            f"partial or invalid seeds refused: expected {SEEDS}, got {tuple(seeds)!r}"
        )

    parents = _coerce_parent_checkpoints(parent_checkpoints)
    locked_tasks = (
        load_locked_train_tasks(problems)
        if tasks is None
        else validate_train_tasks(tasks, problems=problems)
    )

    checked_max_episodes = require_int(max_episodes, name="max_episodes", low=1)
    if checked_max_episodes < TOTAL_EPISODES:
        raise ValueError(
            f"max_episodes ({checked_max_episodes}) below full 6-run protocol ({TOTAL_EPISODES})"
        )
    checked_max_steps = require_int(max_optimizer_steps, name="max_optimizer_steps", low=1)
    if checked_max_steps < TOTAL_MAX_OPTIMIZER_STEPS:
        raise ValueError(
            f"max_optimizer_steps ({checked_max_steps}) below full 6-run protocol "
            f"({TOTAL_MAX_OPTIMIZER_STEPS})"
        )

    budget_block: Row | None = None
    if max_budget_usd is not None or usd_per_hour is not None:
        if max_budget_usd is None or usd_per_hour is None:
            raise ValueError("max_budget_usd and usd_per_hour must be provided together")
        if not (
            is_finite_number(max_budget_usd)
            and float(max_budget_usd) > 0.0
            and is_finite_number(usd_per_hour)
            and float(usd_per_hour) > 0.0
        ):
            raise ValueError("max_budget_usd and usd_per_hour must be finite and > 0")
        max_seconds = math.floor(3600.0 * float(max_budget_usd) / float(usd_per_hour))
        if max_seconds < 1:
            raise ValueError("budget too small (< 1 second)")
        budget_block = dict(
            max_budget_usd=float(max_budget_usd),
            usd_per_hour=float(usd_per_hour),
            max_seconds=max_seconds,
        )

    if student_tokenizer_sha256 is not None:
        _check_sha256(student_tokenizer_sha256, "student_tokenizer_sha256")

    decoding = training_decoding_config()
    parent_ids = {cp.checkpoint_id for cp in parents.values()}

    # Build paired per-seed schedules once so G and S are provably identical per seed.
    schedules_by_seed: dict[int, tuple[str, ...]] = {
        seed: build_task_schedule(locked_tasks, seed, checked_schedule_seed, problems=problems)
        for seed in SEEDS
    }
    sampling_seeds_by_seed: dict[int, list[list[int]]] = {
        seed: [
            [
                episode_sampling_seed(checked_schedule_seed, seed, group_idx, ep_idx)
                for ep_idx in range(GROUP_SIZE)
            ]
            for group_idx in range(GROUPS)
        ]
        for seed in SEEDS
    }

    runs: list[Row] = []
    for arm in ARMS:
        for seed in SEEDS:
            parent = parents[seed]
            checkpoint_id = f"{arm}-{seed}"
            if checkpoint_id in parent_ids:
                raise ValueError(f"checkpoint_id {checkpoint_id!r} collides with a parent D ID")
            task_schedule = list(schedules_by_seed[seed])
            ep_seeds = sampling_seeds_by_seed[seed]
            runs.append(
                dict(
                    arm=arm,
                    seed=seed,
                    checkpoint_id=checkpoint_id,
                    parent_checkpoint_id=parent.checkpoint_id,
                    reference_sha256=parent.weights_sha256,
                    adapter_path=parent.adapter_path,
                    groups=GROUPS,
                    group_size=GROUP_SIZE,
                    episodes=EPISODES_PER_RUN,
                    min_informative_groups=MIN_INFORMATIVE_GROUPS,
                    optimizer_steps_per_group=OPTIMIZER_STEPS_PER_GROUP,
                    max_optimizer_steps=MAX_OPTIMIZER_STEPS_PER_RUN,
                    shuffle_seed=None if arm == "G" else checked_shuffle_seed,
                    shuffle_schedule_version=None if arm == "G" else SHUFFLE_SCHEDULE_VERSION,
                    evaluation_shuffled=EVALUATION_SHUFFLED,
                    best_checkpoint_selection=BEST_CHECKPOINT_SELECTION,
                    task_schedule=task_schedule,
                    task_schedule_sha256=g.digest(g.canonical(task_schedule)),
                    sampling_seeds=ep_seeds,
                    sampling_seeds_sha256=g.digest(g.canonical(ep_seeds)),
                )
            )

    body: Row = dict(
        schema_version=PLAN_SCHEMA_VERSION,
        manifest_sha256=checked_manifest,
        student=STUDENT,
        dtype=DTYPE,
        schedule_seed=checked_schedule_seed,
        schedule_version=SCHEDULE_VERSION,
        shuffle_seed=checked_shuffle_seed,
        shuffle_schedule_version=SHUFFLE_SCHEDULE_VERSION,
        evaluation_shuffled=EVALUATION_SHUFFLED,
        best_checkpoint_selection=BEST_CHECKPOINT_SELECTION,
        train_tasks=list(locked_tasks),
        train_tasks_sha256=g.digest(g.canonical(list(locked_tasks))),
        groups=GROUPS,
        group_size=GROUP_SIZE,
        passes_per_run=PASSES_PER_RUN,
        episodes_per_run=EPISODES_PER_RUN,
        total_runs=TOTAL_RUNS,
        total_episodes=TOTAL_EPISODES,
        min_informative_groups=MIN_INFORMATIVE_GROUPS,
        max_infra_retries=MAX_INFRA_RETRIES,
        max_episodes=checked_max_episodes,
        max_optimizer_steps=checked_max_steps,
        decoding=decoding.model_dump(mode="json"),
        decoding_sha256=decoding.sha256,
        optimizer=dict(
            name=OPTIMIZER,
            lr=LR,
            optimizer_steps_per_group=OPTIMIZER_STEPS_PER_GROUP,
            clip_ratio=CLIP_RATIO,
            kl_coeff=KL_COEFF,
            kl_estimator=KL_ESTIMATOR,
            grad_norm_cap=GRAD_NORM_CAP,
            advantage_eps=ADVANTAGE_EPS,
        ),
        parent_checkpoints={
            str(seed): dict(
                seed=parents[seed].seed,
                checkpoint_id=parents[seed].checkpoint_id,
                weights_sha256=parents[seed].weights_sha256,
                adapter_path=parents[seed].adapter_path,
            )
            for seed in SEEDS
        },
        runs=runs,
    )
    if budget_block is not None:
        body["budget"] = budget_block
    if student_tokenizer_sha256 is not None:
        body["student_tokenizer_sha256"] = student_tokenizer_sha256
    return {**body, "plan_sha256": g.digest(g.canonical(body))}


# Pure-Python GRPO reward normalization, shuffling, and loss math -----------


def normalize_group_rewards(
    rewards: Sequence[float],
) -> tuple[tuple[float, ...], float, bool]:
    """Normalize a group of ``GROUP_SIZE`` finite rewards via population SD + 1e-8.

    Returns ``(advantages, population_sd, informative)``.
    Constant groups (``min(rewards) == max(rewards)``) return zero advantages,
    ``sd = 0.0``, and ``informative = False`` so the caller skips both optimizer
    steps without backfilling.
    """
    if isinstance(rewards, str | bytes):
        raise ValueError("rewards must be a sequence of finite floats, not str/bytes")
    if len(rewards) != GROUP_SIZE:
        raise ValueError(f"expected exactly {GROUP_SIZE} rewards per group, got {len(rewards)}")
    vals: list[float] = []
    for idx, value in enumerate(rewards):
        if not is_finite_number(value):
            raise ValueError(f"reward[{idx}] must be a finite number (not bool/NaN/Inf)")
        vals.append(_normalize_zero(float(value)))

    if min(vals) == max(vals):
        return (0.0,) * GROUP_SIZE, 0.0, False

    mu = sum(vals) / GROUP_SIZE
    variance = sum((r_val - mu) ** 2 for r_val in vals) / GROUP_SIZE
    if not math.isfinite(variance) or variance < 0.0:
        raise ValueError("non-finite reward variance in group normalization")
    sd = math.sqrt(variance)
    denom = sd + ADVANTAGE_EPS
    if not math.isfinite(denom) or denom <= 0.0:
        raise ValueError("non-finite reward normalization denominator")
    advantages = tuple(_normalize_zero((r_val - mu) / denom) for r_val in vals)
    if any(not math.isfinite(a) for a in advantages):
        raise ValueError("non-finite advantage after normalization")
    return advantages, sd, True


def assign_group_rewards(
    arm: GRPOArm,
    original_rewards: Sequence[float],
    *,
    task_id: str,
    shuffle_seed: int | None,
    seed: int,
    group_index: int,
) -> RewardGroup:
    """Assign rewards for arm G (identity) or arm S (preregistered group permutation).

    Permutes arm S rewards BEFORE normalization using
    ``gym_grpo_eval.expected_shuffle_permutation`` and returns a schema-validated
    ``gym_grpo_eval.RewardGroup``.
    """
    checked_arm = _check_arm(arm)
    checked_seed = _check_seed(seed)
    checked_group = require_int(group_index, name="group_index", low=0, high=GROUPS - 1)
    raw_task_id = cast(object, task_id)
    if not isinstance(raw_task_id, str) or not raw_task_id.strip():
        raise ValueError("task_id must be a non-empty string")
    if isinstance(original_rewards, str | bytes):
        raise ValueError("original_rewards must be a sequence of finite floats")
    if len(original_rewards) != GROUP_SIZE:
        raise ValueError(
            f"expected exactly {GROUP_SIZE} original rewards, got {len(original_rewards)}"
        )

    original: list[float] = []
    for idx, value in enumerate(original_rewards):
        if not is_finite_number(value):
            raise ValueError(f"original_rewards[{idx}] must be a finite number")
        original.append(_normalize_zero(float(value)))
    original_tuple = tuple(original)

    if checked_arm == "G":
        if shuffle_seed is not None:
            raise ValueError("arm G must not set shuffle_seed")
        perm = tuple(range(GROUP_SIZE))
        assigned = original_tuple
    else:
        if not is_strict_int(shuffle_seed) or shuffle_seed < 0:
            raise ValueError("arm S requires a non-negative integer shuffle_seed")
        perm = expected_shuffle_permutation(
            shuffle_seed,
            checked_seed,
            checked_group,
            size=GROUP_SIZE,
        )
        assigned = tuple(original_tuple[p] for p in perm)

    return RewardGroup(
        group_index=checked_group,
        task_id=task_id,
        original=original_tuple,
        permutation=perm,
        assigned=assigned,
    )


def _check_mask_bit(bit: object, episode_index: int, token_index: int) -> bool:
    if isinstance(bit, bool):
        return bit
    if type(bit) is int and bit in (0, 1):
        return bit == 1
    raise ValueError(
        f"generated_masks[{episode_index}][{token_index}] must be 0/1 or bool, got {bit!r}"
    )


def compute_grpo_step_loss(
    behavior_logprobs: Sequence[Sequence[float]],
    current_logprobs: Sequence[Sequence[float]],
    reference_logprobs: Sequence[Sequence[float]],
    generated_masks: Sequence[Sequence[int | bool]],
    advantages: Sequence[float],
    *,
    clip_ratio: float = CLIP_RATIO,
    kl_coeff: float = KL_COEFF,
) -> GRPOLossMetrics:
    """Pure-Python reference GRPO clipped-surrogate + Schulman k3 KL loss.

    - Strictly masks prompt and tool-output tokens (mask == 0): modifying
      logprobs at masked positions never alters loss, KL, clip_fraction, or
      generated_tokens.
    - Computes per-token PPO/GRPO ratio ``exp(cur - beh)`` clipped to
      ``[1 - clip_ratio, 1 + clip_ratio]`` and nonnegative per-token KL
      ``exp(ref - cur) - (ref - cur) - 1`` weighted by ``kl_coeff``.
    - Averages over generated tokens within each episode FIRST, then averages
      equally across episodes in the group.
    - Fails closed on zero generated tokens in any episode or any non-finite
      inputs/intermediates.
    """
    if not is_finite_number(clip_ratio) or not (0.0 < float(clip_ratio) < 1.0):
        raise ValueError(f"clip_ratio must be finite in (0, 1), got {clip_ratio!r}")
    if not is_finite_number(kl_coeff) or float(kl_coeff) < 0.0:
        raise ValueError(f"kl_coeff must be finite and >= 0, got {kl_coeff!r}")
    eps = float(clip_ratio)
    beta = float(kl_coeff)

    n_episodes = len(advantages)
    if n_episodes == 0:
        raise ValueError("advantages must be non-empty")
    if (
        len(behavior_logprobs) != n_episodes
        or len(current_logprobs) != n_episodes
        or len(reference_logprobs) != n_episodes
        or len(generated_masks) != n_episodes
    ):
        raise ValueError("all per-episode GRPO inputs must have equal length")

    low_clip = 1.0 - eps
    high_clip = 1.0 + eps
    ep_losses: list[float] = []
    ep_kls: list[float] = []
    ep_clips: list[float] = []
    total_generated_tokens = 0

    for ep_idx in range(n_episodes):
        raw_adv = advantages[ep_idx]
        if not is_finite_number(raw_adv):
            raise ValueError(f"advantages[{ep_idx}] must be a finite number")
        adv = float(raw_adv)

        beh = behavior_logprobs[ep_idx]
        cur = current_logprobs[ep_idx]
        ref = reference_logprobs[ep_idx]
        mask = generated_masks[ep_idx]
        seq_len = len(mask)
        if seq_len == 0 or len(beh) != seq_len or len(cur) != seq_len or len(ref) != seq_len:
            raise ValueError(
                f"episode {ep_idx}: logprobs and generated_mask must be non-empty with equal length"
            )

        tok_loss_sum = 0.0
        tok_kl_sum = 0.0
        tok_clip_count = 0
        gen_count = 0

        for tok_idx in range(seq_len):
            if not _check_mask_bit(mask[tok_idx], ep_idx, tok_idx):
                continue

            b_val = beh[tok_idx]
            c_val = cur[tok_idx]
            r_val = ref[tok_idx]
            if not (
                is_finite_number(b_val) and is_finite_number(c_val) and is_finite_number(r_val)
            ):
                raise ValueError(
                    f"episode {ep_idx} token {tok_idx}: active logprobs must be finite numbers"
                )
            b_f = float(b_val)
            c_f = float(c_val)
            r_f = float(r_val)

            log_ratio = c_f - b_f
            try:
                ratio = math.exp(log_ratio)
            except OverflowError as exc:
                raise ValueError(
                    f"episode {ep_idx} token {tok_idx}: policy ratio overflow"
                ) from exc
            if not math.isfinite(ratio):
                raise ValueError(f"episode {ep_idx} token {tok_idx}: non-finite policy ratio")

            clipped_ratio = min(max(ratio, low_clip), high_clip)
            surr1 = ratio * adv
            surr2 = clipped_ratio * adv
            surrogate = surr1 if surr1 <= surr2 else surr2

            ref_delta = r_f - c_f
            try:
                kl_raw = math.exp(ref_delta) - ref_delta - 1.0
            except OverflowError as exc:
                raise ValueError(f"episode {ep_idx} token {tok_idx}: KL overflow") from exc
            if not math.isfinite(kl_raw):
                raise ValueError(f"episode {ep_idx} token {tok_idx}: non-finite KL")
            kl_t = 0.0 if kl_raw < 0.0 else kl_raw

            tok_loss = -surrogate + beta * kl_t
            if not math.isfinite(tok_loss):
                raise ValueError(f"episode {ep_idx} token {tok_idx}: non-finite token loss")

            tok_loss_sum += tok_loss
            tok_kl_sum += kl_t
            if ratio < low_clip or ratio > high_clip:
                tok_clip_count += 1
            gen_count += 1

        if gen_count == 0:
            raise ValueError(f"episode {ep_idx} has zero generated tokens")

        ep_losses.append(tok_loss_sum / gen_count)
        ep_kls.append(tok_kl_sum / gen_count)
        ep_clips.append(tok_clip_count / gen_count)
        total_generated_tokens += gen_count

    group_loss = sum(ep_losses) / n_episodes
    group_kl = sum(ep_kls) / n_episodes
    group_clip = sum(ep_clips) / n_episodes
    if not (math.isfinite(group_loss) and math.isfinite(group_kl) and math.isfinite(group_clip)):
        raise ValueError("non-finite group GRPO loss or KL")

    return GRPOLossMetrics(
        loss=group_loss,
        mean_kl=group_kl,
        clip_fraction=group_clip,
        generated_tokens=total_generated_tokens,
        episode_losses=tuple(ep_losses),
        episode_kls=tuple(ep_kls),
    )


def compute_grpo_step_loss_torch(
    behavior_logprobs: Sequence[Any],
    current_logprobs: Sequence[Any],
    reference_logprobs: Sequence[Any],
    generated_masks: Sequence[Any],
    advantages: Sequence[float],
    *,
    clip_ratio: float = CLIP_RATIO,
    kl_coeff: float = KL_COEFF,
) -> tuple[Any, GRPOLossMetrics]:
    """Optional Torch adapter matching :func:`compute_grpo_step_loss` exactly.

    Lazily imports ``torch`` so offline CPU planning and unit tests never require it.
    Returns ``(loss_tensor, GRPOLossMetrics)`` where ``loss_tensor`` retains gradients
    with respect to ``current_logprobs`` on active generated tokens only.
    """
    torch = import_module("torch")

    if not is_finite_number(clip_ratio) or not (0.0 < float(clip_ratio) < 1.0):
        raise ValueError(f"clip_ratio must be finite in (0, 1), got {clip_ratio!r}")
    if not is_finite_number(kl_coeff) or float(kl_coeff) < 0.0:
        raise ValueError(f"kl_coeff must be finite and >= 0, got {kl_coeff!r}")
    eps = float(clip_ratio)
    beta = float(kl_coeff)

    n_episodes = len(advantages)
    if n_episodes == 0:
        raise ValueError("advantages must be non-empty")
    if (
        len(behavior_logprobs) != n_episodes
        or len(current_logprobs) != n_episodes
        or len(reference_logprobs) != n_episodes
        or len(generated_masks) != n_episodes
    ):
        raise ValueError("all per-episode GRPO inputs must have equal length")

    low_clip = 1.0 - eps
    high_clip = 1.0 + eps
    ep_loss_tensors: list[Any] = []
    ep_losses: list[float] = []
    ep_kls: list[float] = []
    ep_clips: list[float] = []
    total_generated_tokens = 0

    for ep_idx in range(n_episodes):
        raw_adv = advantages[ep_idx]
        if not is_finite_number(raw_adv):
            raise ValueError(f"advantages[{ep_idx}] must be a finite number")
        cur_t = current_logprobs[ep_idx]
        beh_t = torch.as_tensor(behavior_logprobs[ep_idx], dtype=cur_t.dtype, device=cur_t.device)
        ref_t = torch.as_tensor(reference_logprobs[ep_idx], dtype=cur_t.dtype, device=cur_t.device)
        mask_raw = torch.as_tensor(generated_masks[ep_idx], device=cur_t.device)
        if not (cur_t.shape == beh_t.shape == ref_t.shape == mask_raw.shape) or cur_t.ndim != 1:
            raise ValueError(f"episode {ep_idx}: expected matching 1D tensors")
        if mask_raw.dtype != torch.bool and not bool(((mask_raw == 0) | (mask_raw == 1)).all()):
            raise ValueError(f"episode {ep_idx}: generated_mask must contain only 0/1 or bool")
        active = mask_raw.to(dtype=torch.bool)
        gen_count = int(active.sum().item())
        if gen_count == 0:
            raise ValueError(f"episode {ep_idx} has zero generated tokens")

        cur_active = cur_t[active]
        beh_active = beh_t[active].detach()
        ref_active = ref_t[active].detach()
        if not bool(
            torch.isfinite(cur_active).all()
            and torch.isfinite(beh_active).all()
            and torch.isfinite(ref_active).all()
        ):
            raise ValueError(f"episode {ep_idx}: active logprobs must be finite")

        ratio = torch.exp(cur_active - beh_active)
        if not bool(torch.isfinite(ratio).all()):
            raise ValueError(f"episode {ep_idx}: non-finite policy ratio")
        clipped_ratio = torch.clamp(ratio, low_clip, high_clip)
        adv_t = torch.as_tensor(float(raw_adv), dtype=cur_active.dtype, device=cur_active.device)
        surrogate = torch.minimum(ratio * adv_t, clipped_ratio * adv_t)

        ref_delta = ref_active - cur_active
        kl = torch.clamp(torch.exp(ref_delta) - ref_delta - 1.0, min=0.0)
        if not bool(torch.isfinite(kl).all()):
            raise ValueError(f"episode {ep_idx}: non-finite KL")

        ep_loss_t = (-surrogate + beta * kl).mean()
        ep_kl_val = float(kl.mean().item())
        ep_clip_val = float(
            ((ratio < low_clip) | (ratio > high_clip)).to(cur_active.dtype).mean().item()
        )
        ep_loss_val = float(ep_loss_t.item())
        if not (math.isfinite(ep_loss_val) and math.isfinite(ep_kl_val)):
            raise ValueError(f"episode {ep_idx}: non-finite episode loss or KL")

        ep_loss_tensors.append(ep_loss_t)
        ep_losses.append(ep_loss_val)
        ep_kls.append(ep_kl_val)
        ep_clips.append(ep_clip_val)
        total_generated_tokens += gen_count

    group_loss_t = torch.stack(ep_loss_tensors).mean()
    group_loss = float(group_loss_t.item())
    group_kl = sum(ep_kls) / n_episodes
    group_clip = sum(ep_clips) / n_episodes
    if not (math.isfinite(group_loss) and math.isfinite(group_kl) and math.isfinite(group_clip)):
        raise ValueError("non-finite group GRPO loss or KL")

    metrics = GRPOLossMetrics(
        loss=group_loss,
        mean_kl=group_kl,
        clip_fraction=group_clip,
        generated_tokens=total_generated_tokens,
        episode_losses=tuple(ep_losses),
        episode_kls=tuple(ep_kls),
    )
    return group_loss_t, metrics


# Witness score classification and rollout wiring ---------------------------


def classify_episode_for_grpo(
    episode_result: r.EpisodeResult,
    validation: r.ScoreValidationResult,
) -> tuple[bool, float | None, str]:
    """Map an ``EpisodeResult`` + ``ScoreValidationResult`` to GRPO reward or retry.

    Returns ``(retryable_infra, scalar_reward, status_label)``:
    - Verified Witness pass (``positive_eligible=True``), verified Witness fail
      (``VERIFIED_NEGATIVE`` with ``verdict == Verdict.FAIL``), and deterministic
      ``POLICY_FAILURE`` return ``(False, finite_reward, label)``.
    - Witness timeout, ``invalid_group=True``, ``valid=False``, ``INVALID``,
      ``INFRA_ERROR``, or missing/non-finite/mismatched reward return
      ``(True, None, reason)`` so the caller triggers at most one identical
      replay retry before aborting loudly.
    """
    if episode_result.outcome is r.EpisodeOutcome.INFRA_ERROR:
        return True, None, "infra_error"
    if (
        validation.invalid_group
        or not validation.valid
        or validation.classification is r.ScoreClassification.INVALID
    ):
        return True, None, "invalid_group"
    if validation.verdict is Verdict.TIMEOUT:
        return True, None, "witness_timeout"

    label: str
    if validation.classification is r.ScoreClassification.VERIFIED_PASS:
        if not validation.positive_eligible or validation.verdict is not Verdict.PASS:
            return True, None, "pass_not_positive_eligible"
        label = "verified_pass"
    elif validation.classification is r.ScoreClassification.VERIFIED_NEGATIVE:
        if validation.verdict is not Verdict.FAIL:
            return True, None, f"unaccepted_negative:{validation.verdict}"
        label = "verified_fail"
    elif validation.classification is r.ScoreClassification.POLICY_FAILURE:
        kind = (
            validation.policy_failure_kind.value
            if validation.policy_failure_kind is not None
            else "unknown"
        )
        label = f"policy_failure:{kind}"
    else:
        return True, None, f"unexpected_classification:{validation.classification}"

    if (
        episode_result.score_payload is None
        and episode_result.outcome is r.EpisodeOutcome.POLICY_FAILURE
        and episode_result.policy_failure_kind is r.PolicyFailureKind.MALFORMED_ACTION
        and validation.classification is r.ScoreClassification.POLICY_FAILURE
    ):
        if validation.reward is None or not is_finite_number(validation.reward):
            return True, None, "missing_malformed_reward"
        return False, _normalize_zero(float(validation.reward)), label

    if episode_result.score_payload is None or "reward" not in episode_result.score_payload:
        return True, None, "missing_score_payload_reward"

    raw_reward = episode_result.score_payload["reward"]
    if not is_finite_number(raw_reward):
        return True, None, "non_finite_score_payload_reward"
    payload_reward = _normalize_zero(float(raw_reward))

    if validation.reward is None or not is_finite_number(validation.reward):
        return True, None, "missing_validation_reward"
    if not math.isclose(
        payload_reward, float(validation.reward), rel_tol=0.0, abs_tol=_REWARD_ABS_TOL
    ):
        return True, None, "reward_mismatch"

    return False, payload_reward, label


def extract_turn_logprobs(
    episode: r.EpisodeResult,
) -> tuple[tuple[float, ...], tuple[int, ...], tuple[int, ...]]:
    """Extract concatenated ``(behavior_logprobs, generated_mask, token_ids)`` from turns.

    Prompt and tool-output tokens receive ``mask = 0``; assistant-generated
    ``action_token_ids`` receive ``mask = 1``.
    """
    logprobs: list[float] = []
    mask: list[int] = []
    token_ids: list[int] = []
    for turn in episode.turns:
        if turn.prompt_token_ids:
            prompt_len = len(turn.prompt_token_ids)
            token_ids.extend(turn.prompt_token_ids)
            mask.extend([0] * prompt_len)
            logprobs.extend([0.0] * prompt_len)
        if turn.action_token_ids:
            act_len = len(turn.action_token_ids)
            token_ids.extend(turn.action_token_ids)
            mask.extend([1] * act_len)
            if turn.completion_logprobs:
                logprobs.extend(turn.completion_logprobs)
            else:
                logprobs.extend([0.0] * act_len)
    return tuple(logprobs), tuple(mask), tuple(token_ids)


def make_gym_rollout_runner(
    *,
    client: r.EnvClientProtocol,
    bindings: Mapping[str, GymTaskBinding],
    policy_factory: Callable[[EpisodeRequest], r.RolloutPolicy],
    trusted_witness_pubkeys: Mapping[str, str] | Collection[str],
    artifact_resolver: EpisodeArtifactResolver | None = None,
    score_validator: ScoreValidator | None = None,
    logprob_scorer: LogprobScorer | None = None,
    expected_hostile_commands: Mapping[str, Sequence[str]] | None = None,
    session_host: str | None = None,
    gates: Mapping[str, SubmissionGate] | None = None,
    seen_nonces: set[str] | None = None,
    require_distinct_hosts: bool = True,
    require_distinct_daemons: bool = True,
    min_evidence_level: EvidenceLevel = EvidenceLevel.LIMITED,
    max_turns: int = MAX_TURNS,
) -> EpisodeRunner:
    """Build an :class:`EpisodeRunner` backed by ``gym_rollout.run_episode`` and ``validate_score``."""

    def _run(request: EpisodeRequest) -> EpisodeSample:
        binding = bindings.get(request.task_id)
        if binding is None:
            raise GRPOAbortError(f"missing GymTaskBinding for train task {request.task_id!r}")
        if binding.split != "train":
            raise GRPOAbortError(f"refusing non-train binding split {binding.split!r}")

        policy = policy_factory(request)
        episode = r.run_episode(client, binding, policy, max_turns=max_turns)

        if score_validator is not None:
            validation = score_validator(request, binding, episode)
        elif episode.score_payload is None:
            if (
                episode.outcome is r.EpisodeOutcome.POLICY_FAILURE
                and episode.policy_failure_kind is r.PolicyFailureKind.MALFORMED_ACTION
            ):
                validation = r.ScoreValidationResult(
                    valid=True,
                    positive_eligible=False,
                    invalid_group=False,
                    classification=r.ScoreClassification.POLICY_FAILURE,
                    policy_failure_kind=r.PolicyFailureKind.MALFORMED_ACTION,
                    verdict=None,
                    reward=_POLICY_FAILURE_MALFORMED_REWARD,
                    expected_reward=_POLICY_FAILURE_MALFORMED_REWARD,
                    metric_value=None,
                    evidence_level=EvidenceLevel.UNTESTED,
                    security_acceptance=False,
                    signature_verified=False,
                    hostile_verified=False,
                    distinct_hosts_verified=False,
                    patch_sha256=None,
                    receipt_id=None,
                    attempt_id=None,
                    reasons=(),
                )
            else:
                validation = r.ScoreValidationResult(
                    valid=False,
                    positive_eligible=False,
                    invalid_group=True,
                    classification=r.ScoreClassification.INVALID,
                    policy_failure_kind=None,
                    verdict=None,
                    reward=None,
                    expected_reward=None,
                    metric_value=None,
                    evidence_level=None,
                    security_acceptance=None,
                    signature_verified=False,
                    hostile_verified=False,
                    distinct_hosts_verified=False,
                    patch_sha256=None,
                    receipt_id=None,
                    attempt_id=None,
                    reasons=("episode ended without score_payload",),
                )
        else:
            ledger_attempt: Attempt | None = None
            expected_patch_bytes: bytes | None = None
            signed_receipt: VerificationReceipt | None = None
            if artifact_resolver is not None:
                ledger_attempt, expected_patch_bytes, signed_receipt = artifact_resolver(
                    request, episode
                )
            validation = r.validate_score(
                score_payload=episode.score_payload,
                binding=binding,
                trusted_witness_pubkeys=trusted_witness_pubkeys,
                ledger_attempt=ledger_attempt,
                expected_patch_bytes=expected_patch_bytes,
                signed_receipt=signed_receipt,
                expected_env_id=episode.env_id,
                expected_hostile_commands=(
                    expected_hostile_commands.get(request.task_id)
                    if expected_hostile_commands is not None
                    else None
                ),
                session_host=session_host,
                gate=gates.get(request.task_id) if gates is not None else None,
                seen_nonces=seen_nonces,
                require_distinct_hosts=require_distinct_hosts,
                require_distinct_daemons=require_distinct_daemons,
                min_evidence_level=min_evidence_level,
            )

        if logprob_scorer is not None:
            beh_lp, ref_lp, gen_mask, tok_ids = logprob_scorer(request, episode)
        else:
            beh_lp, gen_mask, tok_ids = extract_turn_logprobs(episode)
            ref_lp = beh_lp

        generated_tokens = (
            sum(1 for bit in gen_mask if bit)
            if gen_mask
            else sum(len(turn.action_token_ids) for turn in episode.turns)
        )
        raw_ms = episode.score_payload.get("verifier_ms") if episode.score_payload else 0
        raw_cost = episode.score_payload.get("cost_microusd") if episode.score_payload else 0
        verifier_ms = raw_ms if is_strict_int(raw_ms) and raw_ms >= 0 else 0
        cost_microusd = raw_cost if is_strict_int(raw_cost) and raw_cost >= 0 else 0

        return EpisodeSample(
            episode_result=episode,
            validation=validation,
            behavior_logprobs=beh_lp,
            reference_logprobs=ref_lp,
            generated_mask=gen_mask,
            token_ids=tok_ids,
            generated_tokens=generated_tokens,
            verifier_ms=verifier_ms,
            cost_microusd=cost_microusd,
        )

    return _run


def _default_reference_updater(request: GroupUpdateRequest) -> GRPOLossMetrics:
    """Pure-Python reference updater evaluating the exact GRPO step objective."""
    beh = [sample.behavior_logprobs for sample in request.samples]
    ref = [sample.reference_logprobs for sample in request.samples]
    masks = [sample.generated_mask for sample in request.samples]
    return compute_grpo_step_loss(
        beh,
        beh,
        ref,
        masks,
        request.advantages,
        clip_ratio=request.clip_ratio,
        kl_coeff=request.kl_coeff,
    )


# Branch execution with bounded infra retries and abort gates ---------------


def run_branch(
    *,
    arm: GRPOArm,
    seed: int,
    checkpoint_id: str,
    parent_checkpoint: ParentCheckpoint,
    schedule_seed: int,
    shuffle_seed: int | None,
    episode_runner: EpisodeRunner,
    group_updater: GroupUpdater | None = None,
    tasks: Sequence[str] | None = None,
    out_dir: Path | None = None,
    max_wall_seconds: float | None = None,
    max_cost_microusd: int | None = None,
    clock: Callable[[], float] = time.monotonic,
    problems: Path | None = None,
) -> BranchRunResult:
    """Execute one full 64-group GRPO (G) or shuffled-reward (S) branch.

    Enforces:
    - Exact 32 locked train tasks in 2 deterministic seeded permutations (64 groups).
    - Exact 8 independent on-policy episodes per group with paired sampling seeds.
    - At most ``MAX_INFRA_RETRIES`` (1) identical replay retry on infra error,
      Witness timeout, or ``invalid_group=True``; aborts loudly if retry fails.
    - Constant groups skip BOTH optimizer steps, are counted and reported, and are
      never backfilled.
    - Informative groups execute exactly ``OPTIMIZER_STEPS_PER_GROUP`` (2) steps.
    - Aborts loudly (``GRPOAbortError``) if fewer than ``MIN_INFORMATIVE_GROUPS``
      (16) informative groups occur, or if arm S changes zero informative groups.
    - Emits a schema-validated ``gym_grpo_eval.TrainingRun`` and full JSONL metrics.
    """
    checked_arm = _check_arm(arm)
    checked_seed = _check_seed(seed)
    checked_cid = _check_id(checkpoint_id, "checkpoint_id")
    if parent_checkpoint.seed != checked_seed:
        raise ValueError(
            f"parent_checkpoint seed ({parent_checkpoint.seed}) != branch seed ({checked_seed})"
        )
    if checked_cid == parent_checkpoint.checkpoint_id:
        raise ValueError("checkpoint_id must differ from parent_checkpoint.checkpoint_id")
    checked_schedule_seed = _check_non_negative_seed(schedule_seed, "schedule_seed")
    if checked_arm == "G":
        if shuffle_seed is not None:
            raise ValueError("arm G must set shuffle_seed=None")
    else:
        if not is_strict_int(shuffle_seed) or shuffle_seed < 0:
            raise ValueError("arm S requires a non-negative integer shuffle_seed")

    if max_wall_seconds is not None and (
        not is_finite_number(max_wall_seconds) or float(max_wall_seconds) <= 0.0
    ):
        raise ValueError("max_wall_seconds must be finite and > 0")
    if max_cost_microusd is not None:
        require_int(max_cost_microusd, name="max_cost_microusd", low=1)

    locked_tasks = (
        load_locked_train_tasks(problems)
        if tasks is None
        else validate_train_tasks(tasks, problems=problems)
    )
    task_schedule = build_task_schedule(
        locked_tasks,
        checked_seed,
        checked_schedule_seed,
        problems=problems,
    )
    updater = _default_reference_updater if group_updater is None else group_updater
    start_time = clock()

    reward_groups: list[RewardGroup] = []
    metrics_rows: list[Row] = []
    informative_groups = 0
    skipped_constant_groups = 0
    total_optimizer_steps = 0
    total_infra_retries = 0
    total_generated_tokens = 0
    total_verifier_ms = 0
    total_cost_microusd = 0
    all_step_losses: list[float] = []
    all_step_kls: list[float] = []
    all_step_clips: list[float] = []

    for group_index, task_id in enumerate(task_schedule):
        if max_wall_seconds is not None and (clock() - start_time) > float(max_wall_seconds):
            raise GRPOAbortError(
                f"{checked_arm}{checked_seed}: wall-time budget ({max_wall_seconds}s) exceeded "
                f"before group {group_index}"
            )

        samples: list[EpisodeSample] = []
        original_rewards: list[float] = []
        episode_statuses: list[str] = []
        retries_in_group = 0

        for ep_index in range(GROUP_SIZE):
            ep_seed = episode_sampling_seed(
                checked_schedule_seed, checked_seed, group_index, ep_index
            )
            accepted_sample: EpisodeSample | None = None
            accepted_reward: float | None = None
            accepted_status: str = ""
            last_failure_reason = "unknown infra failure"

            for attempt in range(MAX_INFRA_RETRIES + 1):
                req = EpisodeRequest(
                    arm=checked_arm,
                    seed=checked_seed,
                    group_index=group_index,
                    episode_index=ep_index,
                    task_id=task_id,
                    sampling_seed=ep_seed,
                    attempt=attempt,
                )
                try:
                    sample = episode_runner(req)
                except (RLVREnvError, EpisodeInfraError, TimeoutError, OSError) as exc:
                    last_failure_reason = f"{type(exc).__name__}: {exc}"
                    if attempt < MAX_INFRA_RETRIES:
                        retries_in_group += 1
                        total_infra_retries += 1
                        continue
                    raise GRPOAbortError(
                        f"{checked_arm}{checked_seed} group {group_index} episode {ep_index} "
                        f"({task_id}): infra failure persisted after {MAX_INFRA_RETRIES} "
                        f"identical replay retry ({last_failure_reason})"
                    ) from exc

                if sample.episode_result.qualified_id != task_id:
                    raise GRPOAbortError(
                        f"{checked_arm}{checked_seed} group {group_index} episode {ep_index}: "
                        f"task mismatch ({sample.episode_result.qualified_id!r} != {task_id!r})"
                    )
                if sample.generated_tokens > MAX_GENERATED_TOKENS:
                    raise GRPOAbortError(
                        f"{checked_arm}{checked_seed} group {group_index} episode {ep_index}: "
                        f"generated_tokens ({sample.generated_tokens}) exceeds "
                        f"MAX_GENERATED_TOKENS ({MAX_GENERATED_TOKENS})"
                    )

                retryable_infra, reward, status_label = classify_episode_for_grpo(
                    sample.episode_result,
                    sample.validation,
                )
                if retryable_infra:
                    last_failure_reason = status_label
                    if attempt < MAX_INFRA_RETRIES:
                        retries_in_group += 1
                        total_infra_retries += 1
                        continue
                    raise GRPOAbortError(
                        f"{checked_arm}{checked_seed} group {group_index} episode {ep_index} "
                        f"({task_id}): {status_label} persisted after {MAX_INFRA_RETRIES} "
                        f"identical replay retry"
                    )

                assert reward is not None
                accepted_sample = sample
                accepted_reward = reward
                accepted_status = status_label
                break

            assert accepted_sample is not None and accepted_reward is not None
            samples.append(accepted_sample)
            original_rewards.append(accepted_reward)
            episode_statuses.append(accepted_status)
            total_generated_tokens += accepted_sample.generated_tokens
            total_verifier_ms += accepted_sample.verifier_ms
            total_cost_microusd += accepted_sample.cost_microusd

            if max_cost_microusd is not None and total_cost_microusd > max_cost_microusd:
                raise GRPOAbortError(
                    f"{checked_arm}{checked_seed}: cost budget ({max_cost_microusd} microusd) "
                    f"exceeded at group {group_index} episode {ep_index}"
                )

        reward_group = assign_group_rewards(
            checked_arm,
            original_rewards,
            task_id=task_id,
            shuffle_seed=shuffle_seed,
            seed=checked_seed,
            group_index=group_index,
        )
        advantages, reward_sd, informative = normalize_group_rewards(reward_group.assigned)
        reward_mean = sum(reward_group.assigned) / GROUP_SIZE
        reward_variance = reward_sd * reward_sd

        step_metrics: list[GRPOLossMetrics] = []
        if informative:
            informative_groups += 1
            samples_tuple = tuple(samples)
            for step_index in range(OPTIMIZER_STEPS_PER_GROUP):
                update_req = GroupUpdateRequest(
                    arm=checked_arm,
                    seed=checked_seed,
                    group_index=group_index,
                    step_index=step_index,
                    reward_group=reward_group,
                    advantages=advantages,
                    samples=samples_tuple,
                    clip_ratio=CLIP_RATIO,
                    kl_coeff=KL_COEFF,
                    grad_norm_cap=GRAD_NORM_CAP,
                    lr=LR,
                )
                step_out = updater(update_req)
                if not (
                    math.isfinite(step_out.loss)
                    and math.isfinite(step_out.mean_kl)
                    and math.isfinite(step_out.clip_fraction)
                ):
                    raise GRPOAbortError(
                        f"{checked_arm}{checked_seed} group {group_index} step {step_index}: "
                        f"non-finite optimizer step metrics"
                    )
                step_metrics.append(step_out)
                all_step_losses.append(step_out.loss)
                all_step_kls.append(step_out.mean_kl)
                all_step_clips.append(step_out.clip_fraction)
                total_optimizer_steps += 1
        else:
            skipped_constant_groups += 1

        reward_groups.append(reward_group)
        group_gen_tokens = sum(s.generated_tokens for s in samples)
        group_verifier_ms = sum(s.verifier_ms for s in samples)
        group_cost = sum(s.cost_microusd for s in samples)
        metrics_rows.append(
            dict(
                schema_version=METRICS_SCHEMA_VERSION,
                arm=checked_arm,
                seed=checked_seed,
                checkpoint_id=checked_cid,
                parent_checkpoint_id=parent_checkpoint.checkpoint_id,
                reference_sha256=parent_checkpoint.weights_sha256,
                group_index=group_index,
                task_id=task_id,
                permutation=list(reward_group.permutation),
                original_rewards=list(reward_group.original),
                assigned_rewards=list(reward_group.assigned),
                advantages=list(advantages),
                reward_mean=reward_mean,
                reward_variance=reward_variance,
                reward_sd=reward_sd,
                informative=informative,
                skipped_constant=not informative,
                shuffle_changed=reward_group.assigned != reward_group.original,
                optimizer_steps=len(step_metrics),
                mean_loss=(
                    sum(m.loss for m in step_metrics) / len(step_metrics) if step_metrics else None
                ),
                mean_kl=(
                    sum(m.mean_kl for m in step_metrics) / len(step_metrics)
                    if step_metrics
                    else None
                ),
                mean_clip_fraction=(
                    sum(m.clip_fraction for m in step_metrics) / len(step_metrics)
                    if step_metrics
                    else None
                ),
                step_losses=[m.loss for m in step_metrics],
                step_kls=[m.mean_kl for m in step_metrics],
                step_clip_fractions=[m.clip_fraction for m in step_metrics],
                generated_tokens=group_gen_tokens,
                infra_retries=retries_in_group,
                verifier_ms=group_verifier_ms,
                cost_microusd=group_cost,
                episode_statuses=episode_statuses,
            )
        )

    if informative_groups < MIN_INFORMATIVE_GROUPS:
        raise GRPOAbortError(
            f"{checked_arm}{checked_seed}: only {informative_groups} informative groups "
            f"(minimum required {MIN_INFORMATIVE_GROUPS}; skipped {skipped_constant_groups} constant)"
        )

    changed_groups = sum(grp.assigned != grp.original for grp in reward_groups)
    if checked_arm == "S" and changed_groups == 0:
        raise GRPOAbortError(f"S{checked_seed}: reward shuffle changed zero informative groups")

    groups_tuple = tuple(reward_groups)
    training_run = TrainingRun(
        checkpoint_id=checked_cid,
        arm=checked_arm,
        seed=checked_seed,
        shuffle_seed=shuffle_seed,
        informative_groups=informative_groups,
        evaluation_shuffled=EVALUATION_SHUFFLED,
        groups=groups_tuple,
        reward_log_sha256=reward_log_digest(groups_tuple),
    )

    summary: Row = dict(
        schema_version=METRICS_SCHEMA_VERSION,
        arm=checked_arm,
        seed=checked_seed,
        checkpoint_id=checked_cid,
        parent_checkpoint_id=parent_checkpoint.checkpoint_id,
        reference_sha256=parent_checkpoint.weights_sha256,
        shuffle_seed=shuffle_seed,
        shuffle_schedule_version=SHUFFLE_SCHEDULE_VERSION if checked_arm == "S" else None,
        evaluation_shuffled=EVALUATION_SHUFFLED,
        groups=GROUPS,
        episodes=EPISODES_PER_RUN,
        informative_groups=informative_groups,
        skipped_constant_groups=skipped_constant_groups,
        changed_groups=changed_groups,
        optimizer_steps=total_optimizer_steps,
        infra_retries=total_infra_retries,
        mean_loss=sum(all_step_losses) / len(all_step_losses) if all_step_losses else None,
        mean_kl=sum(all_step_kls) / len(all_step_kls) if all_step_kls else None,
        mean_clip_fraction=(sum(all_step_clips) / len(all_step_clips) if all_step_clips else None),
        total_generated_tokens=total_generated_tokens,
        total_verifier_ms=total_verifier_ms,
        total_cost_microusd=total_cost_microusd,
        reward_log_sha256=training_run.reward_log_sha256,
    )

    if out_dir is not None:
        _write_branch_artifacts(out_dir, training_run, metrics_rows, summary)

    return BranchRunResult(
        training_run=training_run,
        metrics_rows=tuple(metrics_rows),
        summary=summary,
    )


def _write_branch_artifacts(
    out_dir: Path,
    training_run: TrainingRun,
    metrics_rows: Sequence[Row],
    summary: Row,
) -> None:
    """Atomically write TrainingRun, JSONL metrics, and summary without following symlinks."""
    run_bytes = (g.canonical(training_run.model_dump(mode="json")) + "\n").encode("utf-8")
    metrics_bytes = "".join(g.canonical(row) + "\n" for row in metrics_rows).encode("utf-8")
    summary_bytes = (g.canonical(summary) + "\n").encode("utf-8")
    write_file_atomic(out_dir / "training_run.json", run_bytes)
    write_file_atomic(out_dir / "group_metrics.jsonl", metrics_bytes)
    write_file_atomic(out_dir / "branch_summary.json", summary_bytes)


# Lazy-imported live GPU backend (never imported during dry-run/offline CPU) -


def _directory_weights_digest(adapter_dir: Path) -> str:
    """Compute a deterministic SHA-256 over regular files in an adapter directory."""
    if not adapter_dir.is_dir() or adapter_dir.is_symlink():
        raise ValueError(f"adapter directory unavailable: {adapter_dir}")
    h_obj = hashlib.sha256()
    files = sorted(
        (p for p in adapter_dir.rglob("*") if p.is_file() and not p.is_symlink()),
        key=lambda p: p.relative_to(adapter_dir).as_posix(),
    )
    if not files:
        raise ValueError(f"adapter directory has no regular files: {adapter_dir}")
    for path in files:
        rel = path.relative_to(adapter_dir).as_posix().encode("utf-8")
        h_obj.update(rel + b"\0" + path.read_bytes() + b"\0")
    return h_obj.hexdigest()


class TorchGRPOUpdater:
    """Live GPU GRPO updater using AdamW, clip_ratio=0.2, kl_coeff=0.02, grad_norm_cap=1.0."""

    def __init__(self, model: Any, *, lr: float = LR) -> None:
        torch = import_module("torch")
        self._torch = torch
        self._model = model
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise ValueError("GRPO model has no trainable parameters")
        self._trainable = trainable
        self._optimizer = torch.optim.AdamW(trainable, lr=lr)

    def _sequence_logprobs(self, token_ids: tuple[int, ...]) -> Any:
        torch = self._torch
        if len(token_ids) < 2:
            raise ValueError("episode token_ids must have at least 2 tokens for logprobs")
        device = next(self._model.parameters()).device
        ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        logits = self._model(input_ids=ids, use_cache=False).logits[:, :-1, :]
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        targets = ids[:, 1:].unsqueeze(-1)
        gathered = log_probs.gather(dim=-1, index=targets).squeeze(-1).squeeze(0)
        # Prepend 0.0 for position 0 (always masked out as prompt) so index aligns with token_ids.
        pad = torch.zeros(1, dtype=gathered.dtype, device=device)
        return torch.cat([pad, gathered], dim=0)

    def __call__(self, request: GroupUpdateRequest) -> GRPOLossMetrics:
        torch = self._torch
        self._model.train()
        cur_logprobs = [self._sequence_logprobs(sample.token_ids) for sample in request.samples]
        beh_logprobs = [sample.behavior_logprobs for sample in request.samples]
        ref_logprobs = [sample.reference_logprobs for sample in request.samples]
        gen_masks = [sample.generated_mask for sample in request.samples]

        loss_tensor, metrics = compute_grpo_step_loss_torch(
            beh_logprobs,
            cur_logprobs,
            ref_logprobs,
            gen_masks,
            request.advantages,
            clip_ratio=request.clip_ratio,
            kl_coeff=request.kl_coeff,
        )
        self._optimizer.zero_grad(set_to_none=True)
        loss_tensor.backward()
        torch.nn.utils.clip_grad_norm_(self._trainable, request.grad_norm_cap)
        self._optimizer.step()
        return metrics


def _verify_live_prerequisites(
    config: Row,
    out_dir: Path,
    *,
    env_server_url: str | None,
    witness_pubkeys_path: Path | None,
) -> tuple[Any, Any, Any]:
    """Validate all live-GPU preconditions and lazily import torch/transformers/peft."""
    if not env_server_url or not env_server_url.strip():
        raise ValueError("--env-server-url is required for --live runs")
    if witness_pubkeys_path is None:
        raise ValueError("--witness-pubkeys is required for --live runs")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"--out directory already exists and is non-empty: {out_dir}")

    raw_keys = loads_strict_json(
        read_bounded_bytes(witness_pubkeys_path, max_bytes=DEFAULT_MAX_JSON_BYTES).decode("utf-8")
    )
    if not isinstance(raw_keys, Mapping) or not raw_keys:
        raise ValueError("--witness-pubkeys must be a non-empty JSON object")

    parents_cfg = cast(Mapping[str, Row], config["parent_checkpoints"])
    for seed_str in (str(s) for s in SEEDS):
        adapter_path = parents_cfg[seed_str].get("adapter_path")
        if not isinstance(adapter_path, str) or not adapter_path.strip():
            raise ValueError(
                f"parent checkpoint for seed {seed_str} missing adapter_path for --live"
            )
        actual_sha = _directory_weights_digest(Path(adapter_path))
        expected_sha = str(parents_cfg[seed_str]["weights_sha256"])
        if actual_sha != expected_sha:
            raise ValueError(
                f"parent D-{seed_str} adapter digest mismatch: expected {expected_sha}, got {actual_sha}"
            )

    torch = import_module("torch")
    hf = import_module("transformers")
    peft = import_module("peft")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for --live GRPO training")
    return torch, hf, peft


# CLI loading and entrypoint ------------------------------------------------


def _load_parent_checkpoints_file(path: Path) -> dict[int, ParentCheckpoint]:
    raw = read_bounded_bytes(path, max_bytes=DEFAULT_MAX_JSON_BYTES).decode("utf-8")
    parsed = loads_strict_json(raw)
    mapping: dict[int, Mapping[str, Any]] = {}
    if isinstance(parsed, Mapping):
        for raw_key, entry in cast(Mapping[str, Any], parsed).items():
            if not raw_key.isdigit():
                raise ValueError(f"parent checkpoint key must be an integer seed, got {raw_key!r}")
            seed = int(raw_key)
            if not isinstance(entry, Mapping):
                raise ValueError(f"parent checkpoint entry for seed {seed} must be an object")
            mapping[seed] = cast(Mapping[str, Any], entry)
    elif isinstance(parsed, list):
        for idx, item in enumerate(cast(list[Any], parsed)):
            if not isinstance(item, Mapping):
                raise ValueError(f"parent checkpoint item[{idx}] must be an object")
            item_map = cast(Mapping[str, Any], item)
            seed = item_map.get("seed")
            if not is_strict_int(seed):
                raise ValueError(f"parent checkpoint item[{idx}] missing integer seed")
            if seed in mapping:
                raise ValueError(f"duplicate parent checkpoint seed: {seed}")
            mapping[seed] = item_map
    else:
        raise ValueError("parent checkpoints file must be a JSON object or list")
    return _coerce_parent_checkpoints(mapping)


def _resolve_manifest_sha256(manifest_path: Path | None, manifest_sha256: str | None) -> str:
    if manifest_sha256 is not None:
        return _check_sha256(manifest_sha256, "manifest_sha256")
    if manifest_path is None:
        raise ValueError("provide either --manifest or --manifest-sha256")
    raw_bytes = read_bounded_bytes(manifest_path, max_bytes=DEFAULT_MAX_JSON_BYTES)
    parsed = loads_strict_json(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, Mapping):
        raise ValueError("manifest file must be a JSON object")
    manifest_map = cast(Mapping[str, Any], parsed)
    if "manifest_sha256" in manifest_map:
        return _check_sha256(manifest_map["manifest_sha256"], "manifest.manifest_sha256")
    if "sha256" in manifest_map:
        return _check_sha256(manifest_map["sha256"], "manifest.sha256")
    return g.digest(g.canonical(dict(manifest_map)))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    manifest_group = parser.add_mutually_exclusive_group(required=True)
    manifest_group.add_argument("--manifest", type=Path, help="Path to pinned sweep manifest JSON")
    manifest_group.add_argument(
        "--manifest-sha256",
        metavar="HEX",
        help="64-hex SHA-256 digest of the pinned sweep manifest",
    )
    parser.add_argument(
        "--parent-checkpoints",
        type=Path,
        required=True,
        help="JSON file pinning parent D checkpoints and reference digests for seeds 1, 2, 3",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        required=True,
        help="Preregistered non-negative integer shuffle seed shared across all 3 arm S seeds",
    )
    parser.add_argument(
        "--schedule-seed",
        type=int,
        required=True,
        help="Preregistered non-negative integer schedule seed for paired task/episode seeds",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=TOTAL_EPISODES,
        help=f"Aggregate episode cap across all 6 runs (minimum {TOTAL_EPISODES})",
    )
    parser.add_argument(
        "--max-optimizer-steps",
        type=int,
        default=TOTAL_MAX_OPTIMIZER_STEPS,
        help=f"Aggregate optimizer step cap across all 6 runs (minimum {TOTAL_MAX_OPTIMIZER_STEPS})",
    )
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--usd-per-hour", type=float, default=None)
    parser.add_argument("--student-tokenizer-sha256", metavar="HEX", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--env-server-url", default=None)
    parser.add_argument("--witness-pubkeys", type=Path, default=None)

    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--plan-only",
        "--dry-run",
        action="store_true",
        dest="plan_only",
        help="Validate and emit the canonical JSON plan offline on CPU without GPU imports",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Explicit opt-in for guarded live GPU training (requires budget cap and env server)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        manifest_sha = _resolve_manifest_sha256(args.manifest, args.manifest_sha256)
        parents = _load_parent_checkpoints_file(args.parent_checkpoints)

        if args.live:
            if args.out is None:
                parser.error("--out is required for --live runs")
            if args.max_budget_usd is None or args.usd_per_hour is None:
                parser.error("--max-budget-usd and --usd-per-hour are required for --live runs")

        config = plan(
            manifest_sha256=manifest_sha,
            parent_checkpoints=parents,
            shuffle_seed=args.shuffle_seed,
            schedule_seed=args.schedule_seed,
            max_episodes=args.max_episodes,
            max_optimizer_steps=args.max_optimizer_steps,
            max_budget_usd=args.max_budget_usd,
            usd_per_hour=args.usd_per_hour,
            student_tokenizer_sha256=args.student_tokenizer_sha256,
        )
        canonical_text = g.canonical(config)

        if args.plan_only:
            if args.out is not None:
                out_path: Path = args.out
                target = out_path if out_path.suffix == ".json" else out_path / "plan.json"
                write_file_atomic(target, (canonical_text + "\n").encode("utf-8"))
            print(canonical_text, flush=True)
            return 0

        # Live path: enforce process wall-time budget alarm and verify GPU/pin prerequisites.
        budget = cast(Row, config["budget"])
        max_seconds = int(budget["max_seconds"])
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_REAL, max_seconds)

        out_dir = cast(Path, args.out)
        _verify_live_prerequisites(
            config,
            out_dir,
            env_server_url=args.env_server_url,
            witness_pubkeys_path=args.witness_pubkeys,
        )
        write_file_atomic(out_dir / "plan.json", (canonical_text + "\n").encode("utf-8"))
        print(canonical_text, flush=True)
        raise GRPOAbortError(
            "live GPU rollout policy loop requires an explicit live inference backend attachment"
        )
    except (
        GRPOAbortError,
        KeyError,
        TypeError,
        ValueError,
        OSError,
        OverflowError,
        RuntimeError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
