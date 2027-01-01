"""Offline-testable V1-E-06 GRPO (G) and shuffled-reward control (S) trainer.

Implements the preregistered V1-E-06 RLVR protocol:
- Forks each D checkpoint (seeds 1, 2, 3) identically into GRPO arm G and
  shuffled-reward control arm S with a separate frozen D reference model/scorer
  bound to ``reference_sha256`` per seed.
- Executes two deterministic SHA-256 permutations of the 32 locked Gym train
  tasks (64 groups per branch/seed, 8 independent on-policy episodes per group =
  512 episodes per run, 3,072 episodes across all 6 runs).
- Pairs prompt order, per-episode sampling seeds, and compute caps across G and S
  for the same seed without pairing trajectories after policies diverge.
- Never shuffles evaluation (``evaluation_shuffled = False``) and performs no
  best-checkpoint selection.
- Normalizes group rewards using population SD + 1e-8 (for arm S, after uniformly
  permuting within each group via ``gym_grpo_eval.expected_shuffle_permutation``).
- Pins raw temperature-1.0 log-softmax of unprocessed model logits
  (``raw_temperature_1``) as the single logprob convention for behavior, current,
  and frozen D reference logprobs, and fails closed on optimizer step 1 if
  ``max(|exp(cur - beh) - 1.0|) > 1e-4``.
- Preregistered zero-token policy-failure rule: deterministic ``POLICY_FAILURE``
  episodes of kind ``malformed_action`` (e.g. >16 tool calls where ``gym_rollout``
  breaks before recording a turn) may have 0 generated tokens. They STILL
  participate in the 8-episode group reward normalization (never dropped or
  backfilled), contribute ``0.0`` to the policy-gradient/KL objective, and are
  excluded from the active-episode objective denominator (averaging equally over
  episodes with generated tokens). Fails closed if the whole group or every
  episode with nonzero advantage has 0 generated tokens.
- Skips both optimizer steps on constant groups, counts and reports them, and
  never backfills. Aborts loudly if fewer than 16 informative groups occur.
- Bounds infrastructure retries (Witness timeout, ``invalid_group``, ``INFRA_ERROR``,
  or transport error) to at most one identical replay retry per episode, charges
  every attempted rollout before retry classification, flushes abort evidence
  atomically before raising ``GRPOAbortError``, and never drops or backfills.

``torch``, ``transformers``, and ``peft`` are lazily imported only inside the live
GPU backend so planning, scheduling, GRPO loss math, rollout orchestration with
injected fakes, and validated ``TrainingRun`` / JSONL metric emission run 100%
offline on CPU.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import hmac
import math
import os
import re
import signal
import stat
import sys
import time
import weakref
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, NoReturn, Protocol, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.contracts.ledger import (
    LedgerIntegrityError,
    LedgerStore,
    RecordNotFoundError,
)
from swarmlab.contracts.ledger_db import LedgerUnavailableError
from swarmlab.contracts.models import Attempt, EvidenceLevel, Verdict, VerificationReceipt
from swarmlab.contracts.secret_guard import refuse_symlinks_in_path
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
    open_bounded_regular_stream,
    read_bounded_bytes,
    require_int,
    write_file_atomic,
)
from swarmlab.rlvr.env_server import RLVREnvClient, RLVREnvError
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
WEIGHT_DECAY: float = 0.0
CLIP_RATIO: float = 0.2
KL_COEFF: float = 0.02
GRAD_NORM_CAP: float = 1.0
ADVANTAGE_EPS: float = 1e-8
KL_ESTIMATOR: str = "schulman_k3"
LOGPROB_CONVENTION: str = "raw_temperature_1"
STEP1_RATIO_TOL: float = 1e-4
ZERO_TOKEN_POLICY_RULE: str = "include_in_group_norm_zero_objective_active_episode_denominator"

# Control / retry / evaluation protocol invariants.
MAX_INFRA_RETRIES: int = 1
DEFAULT_MAX_EPISODES: int = TOTAL_EPISODES * (1 + MAX_INFRA_RETRIES)
EVALUATION_SHUFFLED: bool = False
BEST_CHECKPOINT_SELECTION: bool = False
SCHEDULE_VERSION: str = "v1"
PLAN_SCHEMA_VERSION: str = "swarmlab.train_gym_grpo.plan.v1"
METRICS_SCHEMA_VERSION: str = "swarmlab.train_gym_grpo.metrics.v1"
LIVE_MANIFEST_SCHEMA_VERSION: str = "swarmlab.train_gym_grpo.live_manifest.v1"

MAX_ADAPTER_FILE_BYTES: int = 1 << 30  # 1 GiB per file
MAX_ADAPTER_FILES: int = 4_096
_READ_CHUNK_BYTES: int = 65_536

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,255}$")
_REWARD_ABS_TOL: float = 1e-9
_LOGPROB_EPS: float = 1e-8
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

    def __init__(
        self,
        message: str,
        *,
        cost_microusd: int | None = None,
        verifier_ms: int = 0,
        generated_tokens: int = 0,
    ) -> None:
        super().__init__(message)
        if cost_microusd is not None and (not is_strict_int(cost_microusd) or cost_microusd < 0):
            raise ValueError("cost_microusd must be None or a non-negative int")
        if not is_strict_int(verifier_ms) or verifier_ms < 0:
            raise ValueError("verifier_ms must be a non-negative int")
        if not is_strict_int(generated_tokens) or generated_tokens < 0:
            raise ValueError("generated_tokens must be a non-negative int")
        self.cost_microusd = cost_microusd
        self.verifier_ms = verifier_ms
        self.generated_tokens = generated_tokens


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
    active_episodes: int = 0

    def __post_init__(self) -> None:
        if not is_strict_int(self.generated_tokens) or self.generated_tokens < 0:
            raise ValueError("generated_tokens must be a non-negative int")
        if not is_strict_int(self.active_episodes) or self.active_episodes < 0:
            raise ValueError("active_episodes must be a non-negative int")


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
    """One executed, Witness-validated episode plus stored raw temp-1 behavior/reference logprobs."""

    episode_result: r.EpisodeResult
    validation: r.ScoreValidationResult
    behavior_logprobs: tuple[float, ...] = ()
    reference_logprobs: tuple[float, ...] = ()
    generated_mask: tuple[int, ...] = ()
    token_ids: tuple[int, ...] = ()
    generated_tokens: int = 0
    verifier_ms: int = 0
    cost_microusd: int | None = 0
    reference_sha256: str | None = None

    def __post_init__(self) -> None:
        if not is_strict_int(self.generated_tokens) or self.generated_tokens < 0:
            raise ValueError("generated_tokens must be a non-negative int")
        if not is_strict_int(self.verifier_ms) or self.verifier_ms < 0:
            raise ValueError("verifier_ms must be a non-negative int")
        if self.cost_microusd is not None and (
            not is_strict_int(self.cost_microusd) or self.cost_microusd < 0
        ):
            raise ValueError("cost_microusd must be None or a non-negative int")
        if self.reference_sha256 is not None:
            _check_sha256(self.reference_sha256, "reference_sha256")
        if self.generated_mask:
            n = len(self.generated_mask)
            if self.generated_mask[0] != 0:
                raise ValueError("generated_mask[0] must be 0 (prompt token required at index 0)")
            if self.behavior_logprobs and len(self.behavior_logprobs) != n:
                raise ValueError("behavior_logprobs length must match generated_mask")
            if self.reference_logprobs and len(self.reference_logprobs) != n:
                raise ValueError("reference_logprobs length must match generated_mask")
            if self.token_ids and len(self.token_ids) != n:
                raise ValueError("token_ids length must match generated_mask")
        elif self.behavior_logprobs or self.reference_logprobs or self.token_ids:
            raise ValueError(
                "behavior_logprobs, reference_logprobs, and token_ids must be empty when "
                "generated_mask is empty"
            )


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


class ReferenceLogprobScorer(Protocol):
    """Frozen D reference logprob scorer pinned to ``reference_sha256`` at raw temperature 1.0."""

    @property
    def reference_sha256(self) -> str: ...

    def __call__(
        self,
        token_ids: tuple[int, ...],
        generated_mask: tuple[int, ...],
    ) -> tuple[float, ...]: ...


class BehaviorLogprobScorer(Protocol):
    """Optional override returning raw temperature-1.0 behavior logprobs for an episode."""

    def __call__(
        self,
        request: EpisodeRequest,
        episode: r.EpisodeResult,
        token_ids: tuple[int, ...],
        generated_mask: tuple[int, ...],
    ) -> tuple[float, ...]: ...


@dataclass(frozen=True, slots=True)
class BoundReferenceScorer:
    """Bind a reference logprob callable to a verified frozen D ``reference_sha256``."""

    reference_sha256: str
    fn: Callable[[tuple[int, ...], tuple[int, ...]], Sequence[float]]

    def __post_init__(self) -> None:
        _check_sha256(self.reference_sha256, "reference_sha256")
        if not callable(self.fn):
            raise ValueError("BoundReferenceScorer.fn must be callable")

    def __call__(
        self,
        token_ids: tuple[int, ...],
        generated_mask: tuple[int, ...],
    ) -> tuple[float, ...]:
        raw = self.fn(token_ids, generated_mask)
        return _validate_sequence_logprobs(
            raw, expected_len=len(token_ids), generated_mask=generated_mask, name="reference"
        )


@dataclass(frozen=True, slots=True)
class LiveBranchHandle:
    """Forked trainable G or S model handles plus save and cleanup callbacks."""

    policy_factory: Callable[[EpisodeRequest], r.RolloutPolicy]
    reference_scorer: ReferenceLogprobScorer
    group_updater: GroupUpdater
    save_adapter: Callable[[Path], None]
    close: Callable[[], None] = lambda: None


class LiveTrainingBackend(Protocol):
    """Injectable live training backend (CUDA Torch/PEFT by default; fakeable on CPU)."""

    def load_reference(self, parent_checkpoint: ParentCheckpoint) -> ReferenceLogprobScorer: ...

    def release_reference(self, reference_scorer: ReferenceLogprobScorer) -> None: ...

    def fork_branch(
        self,
        *,
        arm: GRPOArm,
        seed: int,
        parent_checkpoint: ParentCheckpoint,
        reference_scorer: ReferenceLogprobScorer,
    ) -> LiveBranchHandle: ...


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


def _validate_sequence_logprobs(
    values: Sequence[float],
    *,
    expected_len: int,
    generated_mask: Sequence[int],
    name: str,
) -> tuple[float, ...]:
    if isinstance(values, str | bytes):
        raise ValueError(f"{name} logprobs must be a sequence of floats, not str/bytes")
    if len(values) != expected_len:
        raise ValueError(
            f"{name} logprobs length ({len(values)}) does not match sequence length ({expected_len})"
        )
    out: list[float] = []
    for idx, val in enumerate(values):
        if generated_mask[idx]:
            if not is_finite_number(val):
                raise ValueError(f"{name} logprob[{idx}] must be finite on active token")
            fval = float(val)
            if fval > _LOGPROB_EPS:
                raise ValueError(f"{name} logprob[{idx}] must be <= 0 on active token, got {fval}")
            out.append(fval)
        else:
            out.append(0.0 if not is_finite_number(val) else float(val))
    return tuple(out)


def _is_legitimate_zero_token_policy_failure(
    episode: r.EpisodeResult,
    validation: r.ScoreValidationResult | None = None,
) -> bool:
    """True iff ``episode`` is a deterministic POLICY_FAILURE:malformed_action."""
    if (
        episode.outcome is not r.EpisodeOutcome.POLICY_FAILURE
        or episode.policy_failure_kind is not r.PolicyFailureKind.MALFORMED_ACTION
    ):
        return False
    return validation is None or (
        validation.classification is r.ScoreClassification.POLICY_FAILURE
        and validation.policy_failure_kind is r.PolicyFailureKind.MALFORMED_ACTION
    )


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
    max_episodes: int = DEFAULT_MAX_EPISODES,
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
            weight_decay=WEIGHT_DECAY,
            optimizer_steps_per_group=OPTIMIZER_STEPS_PER_GROUP,
            clip_ratio=CLIP_RATIO,
            kl_coeff=KL_COEFF,
            kl_estimator=KL_ESTIMATOR,
            grad_norm_cap=GRAD_NORM_CAP,
            advantage_eps=ADVANTAGE_EPS,
            logprob_convention=LOGPROB_CONVENTION,
            step1_ratio_tol=STEP1_RATIO_TOL,
            zero_token_policy_rule=ZERO_TOKEN_POLICY_RULE,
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
    max_ratio_deviation: float | None = None,
) -> GRPOLossMetrics:
    """Pure-Python reference GRPO clipped-surrogate + Schulman k3 KL loss.

    Logprob convention:
    - Behavior, current, and frozen D reference logprobs MUST all be computed
      under raw temperature-1.0 log-softmax of unprocessed logits
      (``LOGPROB_CONVENTION == "raw_temperature_1"``).
    - When ``max_ratio_deviation`` is set (e.g. ``STEP1_RATIO_TOL = 1e-4`` on
      step 1 before weights move), fails closed if ``|exp(cur - beh) - 1.0|``
      exceeds ``max_ratio_deviation`` on any active generated token.

    Masking and preregistered zero-token rule:
    - Strictly masks prompt and tool-output tokens (``mask == 0``): modifying
      logprobs at masked positions never alters loss, KL, clip_fraction, or
      generated_tokens.
    - Enforces ``mask[0] == 0`` on every non-empty sequence because position 0
      has no causal next-token prediction.
    - Computes per-token PPO/GRPO ratio ``exp(cur - beh)`` clipped to
      ``[1 - clip_ratio, 1 + clip_ratio]`` and nonnegative per-token KL
      ``exp(ref - cur) - (ref - cur) - 1`` weighted by ``kl_coeff``.
    - Averages over generated tokens within each active episode FIRST, then
      averages equally across active episodes (episodes with >= 1 generated token).
    - A zero-token episode (permitted for deterministic ``POLICY_FAILURE:malformed_action``)
      stays in the 8-episode reward normalization, contributes ``0.0`` to episode
      loss/KL/clip, and is excluded from the active-episode objective denominator.
    - Fails closed if the whole group has 0 generated tokens, if every episode
      with nonzero advantage has 0 generated tokens, or on any non-finite
      inputs/intermediates.
    """
    if not is_finite_number(clip_ratio) or not (0.0 < float(clip_ratio) < 1.0):
        raise ValueError(f"clip_ratio must be finite in (0, 1), got {clip_ratio!r}")
    if not is_finite_number(kl_coeff) or float(kl_coeff) < 0.0:
        raise ValueError(f"kl_coeff must be finite and >= 0, got {kl_coeff!r}")
    ratio_tol: float | None = None
    if max_ratio_deviation is not None:
        if not is_finite_number(max_ratio_deviation) or float(max_ratio_deviation) < 0.0:
            raise ValueError(
                f"max_ratio_deviation must be finite and >= 0, got {max_ratio_deviation!r}"
            )
        ratio_tol = float(max_ratio_deviation)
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
    ep_gen_counts: list[int] = []
    parsed_advs: list[float] = []
    total_generated_tokens = 0

    for ep_idx in range(n_episodes):
        raw_adv = advantages[ep_idx]
        if not is_finite_number(raw_adv):
            raise ValueError(f"advantages[{ep_idx}] must be a finite number")
        adv = float(raw_adv)
        parsed_advs.append(adv)

        beh = behavior_logprobs[ep_idx]
        cur = current_logprobs[ep_idx]
        ref = reference_logprobs[ep_idx]
        mask = generated_masks[ep_idx]
        seq_len = len(mask)
        if len(beh) != seq_len or len(cur) != seq_len or len(ref) != seq_len:
            raise ValueError(
                f"episode {ep_idx}: logprobs and generated_mask must have equal length"
            )
        if seq_len == 0:
            ep_losses.append(0.0)
            ep_kls.append(0.0)
            ep_clips.append(0.0)
            ep_gen_counts.append(0)
            continue

        if _check_mask_bit(mask[0], ep_idx, 0):
            raise ValueError(
                f"episode {ep_idx}: mask[0] must be 0 (position 0 has no causal next-token logprob)"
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
            if ratio_tol is not None and abs(ratio - 1.0) > ratio_tol:
                raise ValueError(
                    f"episode {ep_idx} token {tok_idx}: step-1 policy ratio mismatch "
                    f"|ratio - 1.0| = {abs(ratio - 1.0):.6g} > {ratio_tol} "
                    f"(expected {LOGPROB_CONVENTION} logprobs)"
                )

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
            ep_losses.append(0.0)
            ep_kls.append(0.0)
            ep_clips.append(0.0)
            ep_gen_counts.append(0)
            continue

        ep_losses.append(tok_loss_sum / gen_count)
        ep_kls.append(tok_kl_sum / gen_count)
        ep_clips.append(tok_clip_count / gen_count)
        ep_gen_counts.append(gen_count)
        total_generated_tokens += gen_count

    active_episodes = sum(1 for c in ep_gen_counts if c > 0)
    if active_episodes == 0:
        raise ValueError("group has zero generated tokens across all episodes")
    has_nonzero_adv = any(adv != 0.0 for adv in parsed_advs)
    if has_nonzero_adv and not any(
        ep_gen_counts[i] > 0 and parsed_advs[i] != 0.0 for i in range(n_episodes)
    ):
        raise ValueError("all episodes with nonzero advantage have zero generated tokens")

    group_loss = sum(ep_losses) / active_episodes
    group_kl = sum(ep_kls) / active_episodes
    group_clip = sum(ep_clips) / active_episodes
    if not (math.isfinite(group_loss) and math.isfinite(group_kl) and math.isfinite(group_clip)):
        raise ValueError("non-finite group GRPO loss or KL")

    return GRPOLossMetrics(
        loss=group_loss,
        mean_kl=group_kl,
        clip_fraction=group_clip,
        generated_tokens=total_generated_tokens,
        episode_losses=tuple(ep_losses),
        episode_kls=tuple(ep_kls),
        active_episodes=active_episodes,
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
    max_ratio_deviation: float | None = None,
) -> tuple[Any, GRPOLossMetrics]:
    """Optional Torch adapter matching :func:`compute_grpo_step_loss` exactly.

    Lazily imports ``torch`` so offline CPU planning and unit tests never require it.
    Returns ``(loss_tensor, GRPOLossMetrics)`` where ``loss_tensor`` retains gradients
    with respect to ``current_logprobs`` on active generated tokens only.
    Enforces ``mask[0] == 0``, the preregistered zero-token episode rule, and
    optional ``max_ratio_deviation`` (step-1 unit-ratio verification).
    """
    torch = import_module("torch")

    if not is_finite_number(clip_ratio) or not (0.0 < float(clip_ratio) < 1.0):
        raise ValueError(f"clip_ratio must be finite in (0, 1), got {clip_ratio!r}")
    if not is_finite_number(kl_coeff) or float(kl_coeff) < 0.0:
        raise ValueError(f"kl_coeff must be finite and >= 0, got {kl_coeff!r}")
    ratio_tol: float | None = None
    if max_ratio_deviation is not None:
        if not is_finite_number(max_ratio_deviation) or float(max_ratio_deviation) < 0.0:
            raise ValueError(
                f"max_ratio_deviation must be finite and >= 0, got {max_ratio_deviation!r}"
            )
        ratio_tol = float(max_ratio_deviation)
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
    ep_gen_counts: list[int] = []
    parsed_advs: list[float] = []
    total_generated_tokens = 0

    for ep_idx in range(n_episodes):
        raw_adv = advantages[ep_idx]
        if not is_finite_number(raw_adv):
            raise ValueError(f"advantages[{ep_idx}] must be a finite number")
        adv_val = float(raw_adv)
        parsed_advs.append(adv_val)

        cur_t = current_logprobs[ep_idx]
        beh_t = torch.as_tensor(behavior_logprobs[ep_idx], dtype=cur_t.dtype, device=cur_t.device)
        ref_t = torch.as_tensor(reference_logprobs[ep_idx], dtype=cur_t.dtype, device=cur_t.device)
        mask_raw = torch.as_tensor(generated_masks[ep_idx], device=cur_t.device)
        if not (cur_t.shape == beh_t.shape == ref_t.shape == mask_raw.shape) or cur_t.ndim != 1:
            raise ValueError(f"episode {ep_idx}: expected matching 1D tensors")
        if int(mask_raw.shape[0]) == 0:
            ep_losses.append(0.0)
            ep_kls.append(0.0)
            ep_clips.append(0.0)
            ep_gen_counts.append(0)
            continue
        if mask_raw.dtype != torch.bool and not bool(((mask_raw == 0) | (mask_raw == 1)).all()):
            raise ValueError(f"episode {ep_idx}: generated_mask must contain only 0/1 or bool")
        active = mask_raw.to(dtype=torch.bool)
        if bool(active[0].item()):
            raise ValueError(
                f"episode {ep_idx}: mask[0] must be 0 (position 0 has no causal next-token logprob)"
            )
        gen_count = int(active.sum().item())
        if gen_count == 0:
            ep_losses.append(0.0)
            ep_kls.append(0.0)
            ep_clips.append(0.0)
            ep_gen_counts.append(0)
            continue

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
        if ratio_tol is not None:
            max_dev = float(torch.max(torch.abs(ratio - 1.0)).item())
            if not math.isfinite(max_dev) or max_dev > ratio_tol:
                raise ValueError(
                    f"episode {ep_idx}: step-1 policy ratio mismatch "
                    f"max |ratio - 1.0| = {max_dev:.6g} > {ratio_tol} "
                    f"(expected {LOGPROB_CONVENTION} logprobs)"
                )

        clipped_ratio = torch.clamp(ratio, low_clip, high_clip)
        adv_t = torch.as_tensor(adv_val, dtype=cur_active.dtype, device=cur_active.device)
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
        ep_gen_counts.append(gen_count)
        total_generated_tokens += gen_count

    active_episodes = len(ep_loss_tensors)
    if active_episodes == 0:
        raise ValueError("group has zero generated tokens across all episodes")
    has_nonzero_adv = any(adv != 0.0 for adv in parsed_advs)
    if has_nonzero_adv and not any(
        ep_gen_counts[i] > 0 and parsed_advs[i] != 0.0 for i in range(n_episodes)
    ):
        raise ValueError("all episodes with nonzero advantage have zero generated tokens")

    group_loss_t = torch.stack(ep_loss_tensors).mean()
    group_loss = float(group_loss_t.item())
    group_kl = sum(ep_kls) / active_episodes
    group_clip = sum(ep_clips) / active_episodes
    if not (math.isfinite(group_loss) and math.isfinite(group_kl) and math.isfinite(group_clip)):
        raise ValueError("non-finite group GRPO loss or KL")

    metrics = GRPOLossMetrics(
        loss=group_loss,
        mean_kl=group_kl,
        clip_fraction=group_clip,
        generated_tokens=total_generated_tokens,
        episode_losses=tuple(ep_losses),
        episode_kls=tuple(ep_kls),
        active_episodes=active_episodes,
    )
    return group_loss_t, metrics


# Witness score classification and rollout wiring ---------------------------


def classify_episode_for_grpo(
    episode_result: r.EpisodeResult,
    validation: r.ScoreValidationResult,
) -> tuple[bool, float | None, str]:
    """Map an ``EpisodeResult`` + ``ScoreValidationResult`` to GRPO reward or retry.

    Returns ``(retryable_infra, scalar_reward, status_label)``:
    - Verified Witness pass (``positive_eligible=True``, ``signature_verified=True``,
      ``distinct_hosts_verified=True``), verified Witness fail (``VERIFIED_NEGATIVE``
      with ``verdict == Verdict.FAIL``, ``signature_verified=True``,
      ``distinct_hosts_verified=True``), and deterministic ``POLICY_FAILURE`` return
      ``(False, finite_reward, label)``.
    - Witness timeout, ``invalid_group=True``, ``valid=False``, ``INVALID``,
      ``INFRA_ERROR``, missing Witness signature or distinct-host verification, or
      missing/non-finite/mismatched reward return ``(True, None, reason)`` so the
      caller triggers at most one identical replay retry before aborting loudly.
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
        if not validation.signature_verified:
            return True, None, "witness_signature_not_verified"
        if not validation.distinct_hosts_verified:
            return True, None, "distinct_hosts_not_verified"
        label = "verified_pass"
    elif validation.classification is r.ScoreClassification.VERIFIED_NEGATIVE:
        if validation.verdict is not Verdict.FAIL:
            return True, None, f"unaccepted_negative:{validation.verdict}"
        if not validation.signature_verified:
            return True, None, "witness_signature_not_verified"
        if not validation.distinct_hosts_verified:
            return True, None, "distinct_hosts_not_verified"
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

    if episode_result.score_payload is None and _is_legitimate_zero_token_policy_failure(
        episode_result, validation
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
    """Extract aligned ``(behavior_logprobs, generated_mask, token_ids)`` across turns.

    Enforces cumulative multi-turn token alignment matching
    ``swarmlab.rlvr.spot_gpu_bridge.align_multiturn_tokens``:
    - Turn 0 must carry non-empty ``prompt_token_ids`` so position 0 is ALWAYS
      masked (``mask[0] == 0``).
    - Every subsequent turn ``t > 0`` must carry non-empty cumulative
      ``prompt_token_ids`` whose exact prefix equals the accumulated ``token_ids``
      from turns ``0..t-1``; only the new observation delta
      ``turn.prompt_token_ids[len(prev):]`` is appended with ``mask = 0``.
    - Every recorded turn must carry non-empty ``action_token_ids`` and exact
      matching ``completion_logprobs`` (never fabricating ``0.0`` for missing
      logprobs).
    - Empty ``episode.turns`` is permitted ONLY for deterministic
      ``POLICY_FAILURE:malformed_action`` (returning ``((), (), ())``).
    """
    if not episode.turns:
        if _is_legitimate_zero_token_policy_failure(episode):
            return (), (), ()
        raise ValueError(
            "episode has zero turns (zero-token episodes are permitted only for "
            "POLICY_FAILURE:malformed_action)"
        )

    logprobs: list[float] = []
    mask: list[int] = []
    token_ids: list[int] = []

    for turn_idx, turn in enumerate(episode.turns):
        if not turn.prompt_token_ids:
            raise ValueError(f"turn {turn_idx}: missing prompt_token_ids")
        if turn_idx == 0:
            prompt_delta = turn.prompt_token_ids
        else:
            prev_len = len(token_ids)
            if len(turn.prompt_token_ids) < prev_len or turn.prompt_token_ids[:prev_len] != tuple(
                token_ids
            ):
                raise ValueError(
                    f"turn {turn_idx}: prompt_token_ids prefix mismatch with prior accumulated "
                    f"sequence (expected prefix length {prev_len})"
                )
            prompt_delta = turn.prompt_token_ids[prev_len:]

        if prompt_delta:
            delta_len = len(prompt_delta)
            token_ids.extend(prompt_delta)
            mask.extend([0] * delta_len)
            logprobs.extend([0.0] * delta_len)

        if not turn.action_token_ids:
            raise ValueError(f"turn {turn_idx}: missing action_token_ids")
        act_len = len(turn.action_token_ids)
        if len(turn.completion_logprobs) != act_len:
            raise ValueError(
                f"turn {turn_idx}: missing or mismatched completion_logprobs "
                f"(got {len(turn.completion_logprobs)}, expected {act_len})"
            )
        for lp_idx, lp in enumerate(turn.completion_logprobs):
            if not is_finite_number(lp) or float(lp) > _LOGPROB_EPS:
                raise ValueError(
                    f"turn {turn_idx} token {lp_idx}: completion_logprob must be finite and <= 0"
                )
        token_ids.extend(turn.action_token_ids)
        mask.extend([1] * act_len)
        logprobs.extend(float(lp) for lp in turn.completion_logprobs)

    if not mask or mask[0] != 0:
        raise ValueError("mask[0] must be 0 (prompt token required at position 0)")
    return tuple(logprobs), tuple(mask), tuple(token_ids)


def make_ledger_artifact_resolver(ledger_dir: Path) -> EpisodeArtifactResolver:
    """Build an :class:`EpisodeArtifactResolver` backed by a verified ``LedgerStore``."""
    refuse_symlinks_in_path(ledger_dir)
    if not ledger_dir.is_dir() or ledger_dir.is_symlink():
        raise ValueError(f"ledger directory unavailable: {ledger_dir}")
    store = LedgerStore(ledger_dir, verify_content_ids=True)

    def _resolve(
        request: EpisodeRequest,
        episode: r.EpisodeResult,
    ) -> tuple[Attempt | None, bytes | None, VerificationReceipt | None]:
        del request
        payload = episode.score_payload
        if payload is None:
            return None, None, None

        attempt: Attempt | None = None
        patch_bytes: bytes | None = None
        receipt: VerificationReceipt | None = None

        raw_attempt_id = payload.get("attempt_id")
        if isinstance(raw_attempt_id, str) and raw_attempt_id.strip():
            try:
                attempt = store.load_attempt(raw_attempt_id.strip())
                patch_bytes = attempt.patch_diff.encode("utf-8")
            except RecordNotFoundError:
                attempt = None
                patch_bytes = None
            except LedgerUnavailableError as exc:
                raise EpisodeInfraError(f"ledger unavailable loading attempt: {exc}") from exc

        raw_receipt_id = payload.get("receipt_id")
        if isinstance(raw_receipt_id, str) and raw_receipt_id.strip():
            try:
                receipt = store.load_receipt(raw_receipt_id.strip())
            except RecordNotFoundError:
                receipt = None
            except LedgerUnavailableError as exc:
                raise EpisodeInfraError(f"ledger unavailable loading receipt: {exc}") from exc

        return attempt, patch_bytes, receipt

    return _resolve


def _extract_payload_cost_and_ms(
    score_payload: object,
) -> tuple[int, int | None]:
    """Return ``(verifier_ms, cost_microusd)`` where missing/malformed cost is ``None``."""
    if not isinstance(score_payload, Mapping):
        return 0, None
    payload = cast(Mapping[str, object], score_payload)
    raw_ms = payload.get("verifier_ms", 0)
    verifier_ms = raw_ms if is_strict_int(raw_ms) and raw_ms >= 0 else 0
    if "cost_microusd" not in payload:
        return verifier_ms, None
    raw_cost = payload["cost_microusd"]
    if is_strict_int(raw_cost) and raw_cost >= 0:
        return verifier_ms, raw_cost
    return verifier_ms, None


def make_gym_rollout_runner(
    *,
    client: r.EnvClientProtocol,
    bindings: Mapping[str, GymTaskBinding],
    policy_factory: Callable[[EpisodeRequest], r.RolloutPolicy],
    trusted_witness_pubkeys: Mapping[str, str] | Collection[str],
    reference_sha256: str,
    reference_scorer: ReferenceLogprobScorer,
    artifact_resolver: EpisodeArtifactResolver,
    session_host: str,
    seen_nonces: set[str],
    score_validator: ScoreValidator | None = None,
    behavior_scorer: BehaviorLogprobScorer | None = None,
    expected_hostile_commands: Mapping[str, Sequence[str]] | None = None,
    gates: Mapping[str, SubmissionGate] | None = None,
    require_distinct_hosts: bool = True,
    require_distinct_daemons: bool = True,
    min_evidence_level: EvidenceLevel = EvidenceLevel.LIMITED,
    max_turns: int = MAX_TURNS,
) -> EpisodeRunner:
    """Build an :class:`EpisodeRunner` backed by ``gym_rollout.run_episode`` and ``validate_score``.

    Enforces fail-closed mandatory Witness and reference-model controls:
    - ``reference_scorer`` MUST be provided and bound to ``reference_sha256``
      (never defaulting ``ref_lp = beh_lp``).
    - ``artifact_resolver``, non-empty ``session_host``, non-None ``seen_nonces``
      set, and non-empty ``trusted_witness_pubkeys`` are mandatory.
    - ``require_distinct_hosts`` and ``require_distinct_daemons`` must be True,
      and every Witness-scored result (``PASS``/``FAIL``) is verified to have
      ``validation.distinct_hosts_verified is True``.
    """
    checked_ref_sha = _check_sha256(reference_sha256, "reference_sha256")
    raw_ref_scorer = cast(object, reference_scorer)
    if raw_ref_scorer is None or not callable(raw_ref_scorer):
        raise ValueError("reference_scorer is required (never default ref_lp = beh_lp)")
    scorer_sha = getattr(raw_ref_scorer, "reference_sha256", None)
    if scorer_sha != checked_ref_sha:
        raise ValueError(
            f"reference_scorer.reference_sha256 ({scorer_sha!r}) does not match "
            f"pinned reference_sha256 ({checked_ref_sha!r})"
        )

    raw_resolver = cast(object, artifact_resolver)
    if raw_resolver is None or not callable(raw_resolver):
        raise ValueError("artifact_resolver is required for Witness score validation")
    raw_host = cast(object, session_host)
    if not isinstance(raw_host, str) or not raw_host.strip():
        raise ValueError("session_host must be a non-empty string")
    checked_session_host = raw_host.strip()
    raw_nonces = cast(object, seen_nonces)
    if not isinstance(raw_nonces, set):
        raise ValueError("seen_nonces must be a non-None mutable set[str]")
    if not trusted_witness_pubkeys:
        raise ValueError("trusted_witness_pubkeys must be non-empty")
    if require_distinct_hosts is not True:
        raise ValueError("require_distinct_hosts must be True")
    if require_distinct_daemons is not True:
        raise ValueError("require_distinct_daemons must be True")

    def _run(request: EpisodeRequest) -> EpisodeSample:
        binding = bindings.get(request.task_id)
        if binding is None:
            raise GRPOAbortError(f"missing GymTaskBinding for train task {request.task_id!r}")
        if binding.split != "train":
            raise GRPOAbortError(f"refusing non-train binding split {binding.split!r}")

        policy = policy_factory(request)
        measured_ms = 0
        generated = 0
        payload: Mapping[str, object] | None = None

        class MeteredClient:
            def reset(self, task_id: str) -> Mapping[str, object]:
                return client.reset(task_id)

            def close(self, env_id: str) -> Mapping[str, object]:
                return client.close(env_id)

            def step(self, env_id: str, action: object) -> Mapping[str, object]:
                result = client.step(env_id, action)
                if isinstance(policy, _TorchRolloutPolicy) and policy.exhausted:
                    return {**result, "done": True}
                return result

            def score(self, env_id: str) -> Mapping[str, object]:
                nonlocal measured_ms, payload
                start = time.monotonic()
                try:
                    payload = client.score(env_id)
                    return payload
                finally:
                    measured_ms += math.ceil(1000 * (time.monotonic() - start))

        def measured_policy(messages: Sequence[Mapping[str, object]], /) -> Any:
            nonlocal generated
            reply = policy(messages)
            if isinstance(reply, r.PolicyTurn):
                generated += len(reply.action_token_ids)
            return reply

        try:
            episode = r.run_episode(MeteredClient(), binding, measured_policy, max_turns=max_turns)
            return _evaluate(request, binding, episode, measured_ms)
        except Exception as exc:
            ms, cost = _extract_payload_cost_and_ms(payload)
            if isinstance(exc, EpisodeInfraError):
                generated = max(generated, exc.generated_tokens)
                ms = ms or exc.verifier_ms
                if cost is None:
                    cost = exc.cost_microusd
            charge = EpisodeInfraError(
                str(exc),
                generated_tokens=generated,
                verifier_ms=ms or measured_ms,
                cost_microusd=cost,
            )
            if isinstance(exc, (RLVREnvError, EpisodeInfraError, TimeoutError, OSError)):
                raise charge from exc
            cast(Any, exc).rollout_charge = charge
            raise

    def _evaluate(
        request: EpisodeRequest, binding: GymTaskBinding, episode: r.EpisodeResult, measured_ms: int
    ) -> EpisodeSample:
        if score_validator is not None:
            validation = score_validator(request, binding, episode)
        elif episode.score_payload is None:
            if _is_legitimate_zero_token_policy_failure(episode):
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
                session_host=checked_session_host,
                gate=gates.get(request.task_id) if gates is not None else None,
                seen_nonces=seen_nonces,
                require_distinct_hosts=require_distinct_hosts,
                require_distinct_daemons=require_distinct_daemons,
                min_evidence_level=min_evidence_level,
            )

        # Defense-in-depth: Witness-scored PASS/FAIL MUST have distinct_hosts_verified is True.
        if (
            validation.classification
            in (r.ScoreClassification.VERIFIED_PASS, r.ScoreClassification.VERIFIED_NEGATIVE)
            and validation.verdict in (Verdict.PASS, Verdict.FAIL)
            and validation.distinct_hosts_verified is not True
        ):
            validation = r.ScoreValidationResult(
                valid=False,
                positive_eligible=False,
                invalid_group=True,
                classification=r.ScoreClassification.INVALID,
                policy_failure_kind=None,
                verdict=validation.verdict,
                reward=validation.reward,
                expected_reward=validation.expected_reward,
                metric_value=validation.metric_value,
                evidence_level=validation.evidence_level,
                security_acceptance=validation.security_acceptance,
                signature_verified=validation.signature_verified,
                hostile_verified=validation.hostile_verified,
                distinct_hosts_verified=False,
                patch_sha256=validation.patch_sha256,
                receipt_id=validation.receipt_id,
                attempt_id=validation.attempt_id,
                reasons=(
                    *validation.reasons,
                    "distinct_hosts_verified must be True for Witness-scored PASS/FAIL",
                ),
            )

        retryable_infra, _, _ = classify_episode_for_grpo(episode, validation)
        if retryable_infra:
            beh_lp = ()
            ref_lp = ()
            gen_mask = ()
            tok_ids = ()
            generated_tokens = sum(len(turn.action_token_ids) for turn in episode.turns)
        else:
            beh_lp, gen_mask, tok_ids = extract_turn_logprobs(episode)
            if tok_ids:
                if behavior_scorer is not None:
                    beh_lp = _validate_sequence_logprobs(
                        behavior_scorer(request, episode, tok_ids, gen_mask),
                        expected_len=len(tok_ids),
                        generated_mask=gen_mask,
                        name="behavior",
                    )
                ref_lp = _validate_sequence_logprobs(
                    reference_scorer(tok_ids, gen_mask),
                    expected_len=len(tok_ids),
                    generated_mask=gen_mask,
                    name="reference",
                )
            else:
                ref_lp = ()
            generated_tokens = sum(1 for bit in gen_mask if bit)

        verifier_ms, cost_microusd = _extract_payload_cost_and_ms(episode.score_payload)
        if episode.score_payload is None and _is_legitimate_zero_token_policy_failure(episode):
            cost_microusd = 0
        elif (
            not isinstance(episode.score_payload, Mapping)
            or not episode.score_payload
            or "verifier_ms" not in episode.score_payload
        ):
            verifier_ms = measured_ms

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
            reference_sha256=checked_ref_sha,
        )

    return _run


# Branch execution with bounded infra retries and abort gates ---------------


def _write_abort_evidence(
    out_dir: Path,
    *,
    arm: GRPOArm,
    seed: int,
    checkpoint_id: str,
    parent_checkpoint: ParentCheckpoint,
    shuffle_seed: int | None,
    reward_groups: Sequence[RewardGroup],
    metrics_rows: Sequence[Row],
    informative_groups: int,
    skipped_constant_groups: int,
    total_optimizer_steps: int,
    total_infra_retries: int,
    total_attempted_episodes: int,
    total_generated_tokens: int,
    total_verifier_ms: int,
    total_cost_microusd: int,
    unknown_cost_attempts: int,
    all_step_losses: Sequence[float],
    all_step_kls: Sequence[float],
    all_step_clips: Sequence[float],
    elapsed_seconds: float,
    abort_reason: str,
    aborted_at_group: int | None,
    aborted_at_episode: int | None,
    in_progress_retries: int,
    in_progress_episode_statuses: Sequence[str],
) -> None:
    """Atomically flush partial metrics, reward_log, and abort summary BEFORE raising.

    Intentionally never writes ``training_run.json`` so an aborted branch can
    never be mistaken for a completed, protocol-valid ``TrainingRun``.
    """
    reward_log_sha = reward_log_digest(reward_groups)
    changed_groups = sum(grp.assigned != grp.original for grp in reward_groups)
    reward_log_payload: Row = dict(
        schema_version=METRICS_SCHEMA_VERSION,
        aborted=True,
        abort_reason=abort_reason,
        arm=arm,
        seed=seed,
        checkpoint_id=checkpoint_id,
        completed_groups=len(reward_groups),
        reward_log_sha256=reward_log_sha,
        groups=[grp.model_dump(mode="json") for grp in reward_groups],
    )
    summary: Row = dict(
        schema_version=METRICS_SCHEMA_VERSION,
        aborted=True,
        abort_reason=abort_reason,
        aborted_at_group=aborted_at_group,
        aborted_at_episode=aborted_at_episode,
        arm=arm,
        seed=seed,
        checkpoint_id=checkpoint_id,
        parent_checkpoint_id=parent_checkpoint.checkpoint_id,
        reference_sha256=parent_checkpoint.weights_sha256,
        shuffle_seed=shuffle_seed,
        shuffle_schedule_version=SHUFFLE_SCHEDULE_VERSION if arm == "S" else None,
        evaluation_shuffled=EVALUATION_SHUFFLED,
        completed_groups=len(reward_groups),
        groups=GROUPS,
        episodes=EPISODES_PER_RUN,
        informative_groups=informative_groups,
        skipped_constant_groups=skipped_constant_groups,
        changed_groups=changed_groups,
        optimizer_steps=total_optimizer_steps,
        infra_retries=total_infra_retries,
        in_progress_group_retries=in_progress_retries,
        in_progress_episode_statuses=list(in_progress_episode_statuses),
        total_attempted_episodes=total_attempted_episodes,
        mean_loss=sum(all_step_losses) / len(all_step_losses) if all_step_losses else None,
        mean_kl=sum(all_step_kls) / len(all_step_kls) if all_step_kls else None,
        mean_clip_fraction=(sum(all_step_clips) / len(all_step_clips) if all_step_clips else None),
        total_generated_tokens=total_generated_tokens,
        total_verifier_ms=total_verifier_ms,
        total_cost_microusd=total_cost_microusd,
        unknown_cost_attempts=unknown_cost_attempts,
        cost_microusd_known=not unknown_cost_attempts,
        elapsed_seconds=elapsed_seconds,
        reward_log_sha256=reward_log_sha,
    )
    metrics_bytes = "".join(g.canonical(row) + "\n" for row in metrics_rows).encode("utf-8")
    reward_log_bytes = (g.canonical(reward_log_payload) + "\n").encode("utf-8")
    summary_bytes = (g.canonical(summary) + "\n").encode("utf-8")
    write_file_atomic(out_dir / "group_metrics.jsonl", metrics_bytes)
    write_file_atomic(out_dir / "reward_log.json", reward_log_bytes)
    write_file_atomic(out_dir / "branch_summary.json", summary_bytes)


def _write_branch_artifacts(
    out_dir: Path,
    training_run: TrainingRun,
    metrics_rows: Sequence[Row],
    summary: Row,
) -> None:
    """Write evidence before the separately published TrainingRun commit marker."""
    reward_log_payload: Row = dict(
        schema_version=METRICS_SCHEMA_VERSION,
        aborted=False,
        abort_reason=None,
        arm=training_run.arm,
        seed=training_run.seed,
        checkpoint_id=training_run.checkpoint_id,
        completed_groups=len(training_run.groups),
        reward_log_sha256=training_run.reward_log_sha256,
        groups=[grp.model_dump(mode="json") for grp in training_run.groups],
    )
    reward_log_bytes = (g.canonical(reward_log_payload) + "\n").encode("utf-8")
    metrics_bytes = "".join(g.canonical(row) + "\n" for row in metrics_rows).encode("utf-8")
    summary_bytes = (g.canonical(summary) + "\n").encode("utf-8")
    write_file_atomic(out_dir / "reward_log.json", reward_log_bytes)
    write_file_atomic(out_dir / "group_metrics.jsonl", metrics_bytes)
    write_file_atomic(out_dir / "branch_summary.json", summary_bytes)


def _publish_run(out_dir: Path, run: TrainingRun) -> None:
    data = (g.canonical(run.model_dump(mode="json")) + "\n").encode("utf-8")
    write_file_atomic(out_dir / "training_run.json", data)


def run_branch(
    *,
    arm: GRPOArm,
    seed: int,
    checkpoint_id: str,
    parent_checkpoint: ParentCheckpoint,
    schedule_seed: int,
    shuffle_seed: int | None,
    episode_runner: EpisodeRunner,
    group_updater: GroupUpdater,
    tasks: Sequence[str] | None = None,
    out_dir: Path | None = None,
    max_wall_seconds: float | None = None,
    max_cost_microusd: int | None = None,
    clock: Callable[[], float] = time.monotonic,
    problems: Path | None = None,
    defer_publish_training_run: bool = False,
    attempt_limit: int | None = None,
) -> BranchRunResult:
    """Preserve partial evidence even when a backend raises unexpectedly."""
    evidence: list[Callable[[str], None]] = []
    try:
        result = _execute_branch(
            arm=arm,
            seed=seed,
            checkpoint_id=checkpoint_id,
            parent_checkpoint=parent_checkpoint,
            schedule_seed=schedule_seed,
            shuffle_seed=shuffle_seed,
            episode_runner=episode_runner,
            group_updater=group_updater,
            tasks=tasks,
            out_dir=out_dir,
            max_wall_seconds=max_wall_seconds,
            max_cost_microusd=max_cost_microusd,
            clock=clock,
            problems=problems,
            evidence=evidence,
            attempt_limit=attempt_limit,
        )
        if out_dir is not None and not defer_publish_training_run:
            _publish_run(out_dir, result.training_run)
        return result
    except Exception as exc:
        if evidence:
            evidence[0](str(exc) or type(exc).__name__)
        raise


def _execute_branch(
    evidence: list[Callable[[str], None]],
    attempt_limit: int | None,
    *,
    arm: GRPOArm,
    seed: int,
    checkpoint_id: str,
    parent_checkpoint: ParentCheckpoint,
    schedule_seed: int,
    shuffle_seed: int | None,
    episode_runner: EpisodeRunner,
    group_updater: GroupUpdater,
    tasks: Sequence[str] | None = None,
    out_dir: Path | None = None,
    max_wall_seconds: float | None = None,
    max_cost_microusd: int | None = None,
    clock: Callable[[], float] = time.monotonic,
    problems: Path | None = None,
) -> BranchRunResult:
    """Execute one full 64-group GRPO (G) or shuffled-reward (S) branch.

    Enforces:
    - Mandatory explicit ``group_updater`` (never silently defaults to a no-op).
    - Exact 32 locked train tasks in 2 deterministic seeded permutations (64 groups).
    - Exact 8 independent on-policy episodes per group with paired sampling seeds.
    - Exact cost, verifier_ms, and token accounting on EVERY attempted rollout
      (including failed attempts and retries) BEFORE retry classification, failing
      closed if cost is missing/malformed while ``max_cost_microusd`` is active.
    - Wall-time and cost cap enforcement before every group, after every episode
      attempt/retry, after every optimizer step, and before publishing.
    - At most ``MAX_INFRA_RETRIES`` (1) identical replay retry on infra error,
      Witness timeout, or ``invalid_group=True``; aborts loudly if retry fails.
    - Constant groups skip BOTH optimizer steps, are counted and reported, and
      never backfilled.
    - Informative groups execute exactly ``OPTIMIZER_STEPS_PER_GROUP`` (2) steps.
    - Aborts loudly (``GRPOAbortError``) if fewer than ``MIN_INFORMATIVE_GROUPS``
      (16) informative groups occur, or if arm S changes zero informative groups.
    - Atomically flushes abort evidence (``reward_log.json``, ``group_metrics.jsonl``,
      and ``branch_summary.json`` with ``aborted=True``) BEFORE raising
      ``GRPOAbortError`` whenever ``out_dir`` is set.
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

    raw_updater = cast(object, group_updater)
    if raw_updater is None or not callable(raw_updater):
        raise ValueError("group_updater is required and must be callable")
    raw_runner = cast(object, episode_runner)
    if raw_runner is None or not callable(raw_runner):
        raise ValueError("episode_runner is required and must be callable")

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
    start_time = clock()

    reward_groups: list[RewardGroup] = []
    metrics_rows: list[Row] = []
    informative_groups = 0
    skipped_constant_groups = 0
    total_optimizer_steps = 0
    total_infra_retries = 0
    total_attempted_episodes = 0
    total_generated_tokens = 0
    total_verifier_ms = 0
    total_cost_microusd = 0
    unknown_cost_attempts = 0
    all_step_losses: list[float] = []
    all_step_kls: list[float] = []
    all_step_clips: list[float] = []

    current_group_idx: int | None = None
    current_ep_idx: int | None = None
    current_group_retries = 0
    current_group_statuses: list[str] = []

    def _flush(reason: str) -> None:
        if out_dir is not None:
            _write_abort_evidence(
                out_dir,
                arm=checked_arm,
                seed=checked_seed,
                checkpoint_id=checked_cid,
                parent_checkpoint=parent_checkpoint,
                shuffle_seed=shuffle_seed,
                reward_groups=reward_groups,
                metrics_rows=metrics_rows,
                informative_groups=informative_groups,
                skipped_constant_groups=skipped_constant_groups,
                total_optimizer_steps=total_optimizer_steps,
                total_infra_retries=total_infra_retries,
                total_attempted_episodes=total_attempted_episodes,
                total_generated_tokens=total_generated_tokens,
                total_verifier_ms=total_verifier_ms,
                total_cost_microusd=total_cost_microusd,
                unknown_cost_attempts=unknown_cost_attempts,
                all_step_losses=all_step_losses,
                all_step_kls=all_step_kls,
                all_step_clips=all_step_clips,
                elapsed_seconds=max(0.0, clock() - start_time),
                abort_reason=reason,
                aborted_at_group=current_group_idx,
                aborted_at_episode=current_ep_idx,
                in_progress_retries=current_group_retries,
                in_progress_episode_statuses=current_group_statuses,
            )

    evidence.append(_flush)

    def _abort(reason: str, *, cause: Exception | None = None) -> NoReturn:
        if cause is not None:
            raise GRPOAbortError(reason) from cause
        raise GRPOAbortError(reason)

    def _check_budgets(stage: str) -> None:
        if max_wall_seconds is not None:
            elapsed = clock() - start_time
            if not math.isfinite(elapsed) or elapsed >= float(max_wall_seconds):
                _abort(
                    f"{checked_arm}{checked_seed}: wall-time budget ({max_wall_seconds}s) "
                    f"exceeded {stage} (elapsed={elapsed:.3f}s)"
                )
        if max_cost_microusd is not None and total_cost_microusd > max_cost_microusd:
            _abort(
                f"{checked_arm}{checked_seed}: cost budget ({max_cost_microusd} microusd) "
                f"exceeded {stage} (spent={total_cost_microusd} microusd)"
            )

    for group_index, task_id in enumerate(task_schedule):
        current_group_idx = group_index
        current_ep_idx = None
        current_group_retries = 0
        current_group_statuses = []

        _check_budgets(f"before group {group_index}")

        samples: list[EpisodeSample] = []
        original_rewards: list[float] = []
        episode_statuses: list[str] = []
        retries_in_group = 0
        group_gen_tokens = 0
        group_verifier_ms = 0
        group_cost = 0
        unknown_before = unknown_cost_attempts

        for ep_index in range(GROUP_SIZE):
            current_ep_idx = ep_index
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
                if attempt_limit is not None and total_attempted_episodes >= attempt_limit:
                    _abort("cumulative episodes exceeded max_episodes")
                total_attempted_episodes += 1
                try:
                    sample = episode_runner(req)
                except Exception as exc:
                    charge = getattr(exc, "rollout_charge", exc)
                    if isinstance(charge, EpisodeInfraError):
                        total_generated_tokens += charge.generated_tokens
                        total_verifier_ms += charge.verifier_ms
                        group_gen_tokens += charge.generated_tokens
                        group_verifier_ms += charge.verifier_ms
                    if isinstance(charge, EpisodeInfraError) and charge.cost_microusd is not None:
                        total_cost_microusd += charge.cost_microusd
                        group_cost += charge.cost_microusd
                    else:
                        unknown_cost_attempts += 1
                    if not isinstance(
                        exc, (RLVREnvError, EpisodeInfraError, TimeoutError, OSError)
                    ):
                        raise
                    if max_cost_microusd is not None and unknown_cost_attempts:
                        _abort("missing cost_microusd on failed attempt under cap", cause=exc)
                    last_failure_reason = f"{type(exc).__name__}: {exc}"
                    if attempt < MAX_INFRA_RETRIES:
                        retries_in_group += 1
                        current_group_retries = retries_in_group
                        total_infra_retries += 1
                        _check_budgets(
                            f"after group {group_index} episode {ep_index} attempt {attempt} error"
                        )
                        continue
                    _check_budgets(
                        f"after group {group_index} episode {ep_index} attempt {attempt} error"
                    )
                    _abort(
                        f"{checked_arm}{checked_seed} group {group_index} episode {ep_index} "
                        f"({task_id}): infra failure persisted after {MAX_INFRA_RETRIES} "
                        f"identical replay retry ({last_failure_reason})",
                        cause=exc,
                    )

                # Charge EVERY attempted rollout BEFORE retry classification or validation.
                total_generated_tokens += sample.generated_tokens
                total_verifier_ms += sample.verifier_ms
                group_gen_tokens += sample.generated_tokens
                group_verifier_ms += sample.verifier_ms
                if sample.cost_microusd is None:
                    unknown_cost_attempts += 1
                    if max_cost_microusd is not None:
                        _abort(
                            f"{checked_arm}{checked_seed} group {group_index} episode {ep_index} "
                            f"attempt {attempt}: missing or malformed cost_microusd while "
                            f"max_cost_microusd ({max_cost_microusd}) cap is active"
                        )
                else:
                    total_cost_microusd += sample.cost_microusd
                    group_cost += sample.cost_microusd

                _check_budgets(f"after group {group_index} episode {ep_index} attempt {attempt}")

                if sample.episode_result.qualified_id != task_id:
                    _abort(
                        f"{checked_arm}{checked_seed} group {group_index} episode {ep_index}: "
                        f"task mismatch ({sample.episode_result.qualified_id!r} != {task_id!r})"
                    )
                if sample.generated_tokens > MAX_GENERATED_TOKENS:
                    _abort(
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
                        current_group_retries = retries_in_group
                        total_infra_retries += 1
                        continue
                    _abort(
                        f"{checked_arm}{checked_seed} group {group_index} episode {ep_index} "
                        f"({task_id}): {status_label} persisted after {MAX_INFRA_RETRIES} "
                        f"identical replay retry"
                    )

                if sample.reference_sha256 != parent_checkpoint.weights_sha256:
                    _abort(
                        f"{checked_arm}{checked_seed} group {group_index} episode {ep_index}: "
                        f"reference_sha256 missing or mismatch ({sample.reference_sha256!r} != "
                        f"{parent_checkpoint.weights_sha256!r})"
                    )
                if sample.generated_tokens == 0 and not _is_legitimate_zero_token_policy_failure(
                    sample.episode_result, sample.validation
                ):
                    _abort(
                        f"{checked_arm}{checked_seed} group {group_index} episode {ep_index}: "
                        f"zero generated tokens refused for status {status_label!r}"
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
            current_group_statuses = list(episode_statuses)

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

        if not any(sample.generated_tokens for sample in samples):
            _abort("group has zero generated tokens across all episodes")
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
                try:
                    step_out = group_updater(update_req)
                except (ValueError, RuntimeError) as exc:
                    _abort(
                        f"{checked_arm}{checked_seed} group {group_index} step {step_index}: "
                        f"optimizer step failed: {exc}",
                        cause=exc,
                    )
                if not (
                    math.isfinite(step_out.loss)
                    and math.isfinite(step_out.mean_kl)
                    and math.isfinite(step_out.clip_fraction)
                ):
                    _abort(
                        f"{checked_arm}{checked_seed} group {group_index} step {step_index}: "
                        f"non-finite optimizer step metrics"
                    )
                step_metrics.append(step_out)
                all_step_losses.append(step_out.loss)
                all_step_kls.append(step_out.mean_kl)
                all_step_clips.append(step_out.clip_fraction)
                total_optimizer_steps += 1
                _check_budgets(f"after group {group_index} optimizer step {step_index}")
        else:
            skipped_constant_groups += 1

        reward_groups.append(reward_group)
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
                cost_microusd_known=unknown_before == unknown_cost_attempts,
                unknown_cost_attempts=unknown_cost_attempts - unknown_before,
                episode_statuses=episode_statuses,
            )
        )

    current_group_idx = None
    current_ep_idx = None
    current_group_retries = 0
    current_group_statuses = []

    if informative_groups < MIN_INFORMATIVE_GROUPS:
        _abort(
            f"{checked_arm}{checked_seed}: only {informative_groups} informative groups "
            f"(minimum required {MIN_INFORMATIVE_GROUPS}; skipped {skipped_constant_groups} constant)"
        )

    changed_groups = sum(grp.assigned != grp.original for grp in reward_groups)
    if checked_arm == "S" and changed_groups == 0:
        _abort(f"S{checked_seed}: reward shuffle changed zero informative groups")

    _check_budgets("before publishing branch artifacts")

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
        aborted=False,
        abort_reason=None,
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
        total_attempted_episodes=total_attempted_episodes,
        mean_loss=sum(all_step_losses) / len(all_step_losses) if all_step_losses else None,
        mean_kl=sum(all_step_kls) / len(all_step_kls) if all_step_kls else None,
        mean_clip_fraction=(sum(all_step_clips) / len(all_step_clips) if all_step_clips else None),
        total_generated_tokens=total_generated_tokens,
        total_verifier_ms=total_verifier_ms,
        total_cost_microusd=total_cost_microusd,
        unknown_cost_attempts=unknown_cost_attempts,
        cost_microusd_known=not unknown_cost_attempts,
        elapsed_seconds=max(0.0, clock() - start_time),
        reward_log_sha256=training_run.reward_log_sha256,
    )

    if out_dir is not None:
        _write_branch_artifacts(out_dir, training_run, metrics_rows, summary)

    return BranchRunResult(
        training_run=training_run,
        metrics_rows=tuple(metrics_rows),
        summary=summary,
    )


# Symlink-safe adapter hashing ----------------------------------------------


def hash_adapter_dir(adapter_dir: Path) -> str:
    """Compute a deterministic, symlink-refusing SHA-256 over an adapter directory.

    Refuses symlinks anywhere in ``adapter_dir``'s ancestor path
    (``refuse_symlinks_in_path``) AND refuses any symlink file or subdirectory
    entry inside ``adapter_dir`` (``entry.is_symlink()``), as well as any
    non-regular special file (FIFO, socket, device).
    """
    refuse_symlinks_in_path(adapter_dir)
    try:
        root_stat = os.lstat(adapter_dir)
    except OSError as exc:
        raise ValueError(f"adapter directory unavailable: {adapter_dir}") from exc
    if stat.S_ISLNK(root_stat.st_mode) or not stat.S_ISDIR(root_stat.st_mode):
        raise ValueError(f"adapter directory unavailable: {adapter_dir}")

    regular_files: list[Path] = []
    stack: list[Path] = [adapter_dir]
    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            entries = sorted(it, key=lambda item: item.name)
        for entry in entries:
            if entry.is_symlink():
                raise ValueError(f"refusing symlink inside adapter directory: {entry.path}")
            entry_path = Path(entry.path)
            entry_stat = entry.stat(follow_symlinks=False)
            if stat.S_ISDIR(entry_stat.st_mode):
                stack.append(entry_path)
            elif stat.S_ISREG(entry_stat.st_mode):
                regular_files.append(entry_path)
                if len(regular_files) > MAX_ADAPTER_FILES:
                    raise ValueError(
                        f"adapter directory exceeds MAX_ADAPTER_FILES ({MAX_ADAPTER_FILES})"
                    )
            else:
                raise ValueError(
                    f"refusing non-regular file inside adapter directory: {entry.path}"
                )

    if not regular_files:
        raise ValueError(f"adapter directory has no regular files: {adapter_dir}")

    regular_files.sort(key=lambda p: p.relative_to(adapter_dir).as_posix())
    h_obj = hashlib.sha256()
    for path in regular_files:
        rel = path.relative_to(adapter_dir).as_posix().encode("utf-8")
        h_obj.update(rel + b"\0")
        with open_bounded_regular_stream(
            path,
            max_bytes=MAX_ADAPTER_FILE_BYTES,
            refuse_ancestor_symlinks=True,
        ) as stream:
            while True:
                chunk = stream.read(_READ_CHUNK_BYTES)
                if not chunk:
                    break
                h_obj.update(chunk)
        h_obj.update(b"\0")
    return h_obj.hexdigest()


_directory_weights_digest = hash_adapter_dir


# Lazy-imported live GPU backend (never imported during dry-run/offline CPU) -


def _causal_sequence_logprobs(torch: Any, model: Any, token_ids: tuple[int, ...]) -> Any:
    """Compute exact raw temperature-1.0 causal logprobs aligned with ``token_ids``.

    Position 0 is padded with ``0.0`` (and always masked out by ``mask[0] == 0``).
    Position ``i >= 1`` is ``log_softmax(logits[i - 1].float(), dim=-1)[token_ids[i]]``.
    """
    if len(token_ids) < 2:
        raise ValueError("episode token_ids must have at least 2 tokens for causal logprobs")
    device = next(iter(model.parameters())).device
    ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[
        :, :-1, :
    ]
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    targets = ids[:, 1:].unsqueeze(-1)
    gathered = log_probs.gather(dim=-1, index=targets).squeeze(-1).squeeze(0)
    pad = torch.zeros(1, dtype=gathered.dtype, device=device)
    return torch.cat([pad, gathered], dim=0)


class FrozenReferenceScorer:
    """Frozen D reference model scorer computing exact raw temperature-1.0 logprobs."""

    def __init__(self, model: Any, *, reference_sha256: str) -> None:
        torch = import_module("torch")
        self._torch = torch
        self._reference_sha256 = _check_sha256(reference_sha256, "reference_sha256")
        self._model = model
        self._model.eval()
        for param in self._model.parameters():
            if param.requires_grad:
                param.requires_grad_(False)

    @property
    def reference_sha256(self) -> str:
        return self._reference_sha256

    def __call__(
        self,
        token_ids: tuple[int, ...],
        generated_mask: tuple[int, ...],
    ) -> tuple[float, ...]:
        if len(token_ids) != len(generated_mask):
            raise ValueError("token_ids and generated_mask lengths must match")
        if not token_ids:
            return ()
        if generated_mask[0] != 0:
            raise ValueError("generated_mask[0] must be 0")
        self._model.eval()
        with self._torch.no_grad():
            seq_lp = _causal_sequence_logprobs(self._torch, self._model, token_ids)
            raw_vals = [float(v) for v in seq_lp.detach().cpu().tolist()]
        return _validate_sequence_logprobs(
            raw_vals,
            expected_len=len(token_ids),
            generated_mask=generated_mask,
            name="reference",
        )


class TorchGRPOUpdater:
    """Live GPU GRPO updater using AdamW (weight_decay=0.0), per-episode backward, and fail-closed guards.

    Hardening invariants:
    - Pins ``weight_decay=0.0`` and honors ``request.lr`` explicitly before every step.
    - Backpropagates ONE episode at a time with ``1 / n_active_episodes`` loss scaling
      so 8 full-vocab autograd graphs are never retained simultaneously.
    - Supports legitimate zero-token ``POLICY_FAILURE:malformed_action`` episodes by
      skipping forward/backward for them while averaging over active episodes.
    - Enforces raw temperature-1.0 step-1 ratio invariant (``max(|ratio - 1.0|) <= step1_ratio_tol``)
      on ``request.step_index == 0`` before any weight update.
    - Calls ``clip_grad_norm_(..., error_if_nonfinite=True)`` BEFORE ``optimizer.step()``
      so NaN/Inf gradients abort fail-closed without mutating weights.
    """

    def __init__(
        self,
        model: Any,
        *,
        lr: float = LR,
        weight_decay: float = WEIGHT_DECAY,
        step1_ratio_tol: float = STEP1_RATIO_TOL,
    ) -> None:
        torch = import_module("torch")
        if not is_finite_number(lr) or float(lr) <= 0.0:
            raise ValueError(f"lr must be finite and > 0, got {lr!r}")
        if not is_finite_number(weight_decay) or float(weight_decay) != 0.0:
            raise ValueError(f"weight_decay must be pinned to 0.0, got {weight_decay!r}")
        if not is_finite_number(step1_ratio_tol) or float(step1_ratio_tol) < 0.0:
            raise ValueError(f"step1_ratio_tol must be finite and >= 0, got {step1_ratio_tol!r}")
        self._torch = torch
        self._model = model
        self._step1_ratio_tol = float(step1_ratio_tol)
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise ValueError("GRPO model has no trainable parameters")
        self._trainable = trainable
        self._optimizer = torch.optim.AdamW(
            trainable,
            lr=float(lr),
            weight_decay=WEIGHT_DECAY,
        )

    def close(self) -> None:
        self._trainable.clear()
        self._model = None
        self._optimizer = None

    def _sequence_logprobs(self, token_ids: tuple[int, ...]) -> Any:
        return _causal_sequence_logprobs(self._torch, self._model, token_ids)

    def __call__(self, request: GroupUpdateRequest) -> GRPOLossMetrics:
        if self._model is None or self._optimizer is None:
            raise RuntimeError("TorchGRPOUpdater is closed")
        torch = self._torch
        if not is_finite_number(request.lr) or float(request.lr) <= 0.0:
            raise ValueError(f"request.lr must be finite and > 0, got {request.lr!r}")
        if not is_finite_number(request.grad_norm_cap) or float(request.grad_norm_cap) <= 0.0:
            raise ValueError(
                f"request.grad_norm_cap must be finite and > 0, got {request.grad_norm_cap!r}"
            )

        n_episodes = len(request.samples)
        if n_episodes == 0 or len(request.advantages) != n_episodes:
            raise ValueError(
                "request.samples and request.advantages must be non-empty and equal length"
            )

        # Validate active vs zero-token episodes BEFORE touching gradients.
        ep_gen_counts: list[int] = []
        parsed_advs: list[float] = []
        for ep_idx, sample in enumerate(request.samples):
            raw_adv = request.advantages[ep_idx]
            if not is_finite_number(raw_adv):
                raise ValueError(f"advantages[{ep_idx}] must be a finite number")
            parsed_advs.append(float(raw_adv))
            mask = sample.generated_mask
            if (
                len(sample.token_ids) != len(mask)
                or len(sample.behavior_logprobs) != len(mask)
                or len(sample.reference_logprobs) != len(mask)
            ):
                raise ValueError(
                    f"episode {ep_idx}: token_ids, masks, and logprobs must have equal length"
                )
            if mask and mask[0] != 0:
                raise ValueError(f"episode {ep_idx}: mask[0] must be 0")
            gen_count = sum(1 for bit in mask if bit)
            if gen_count == 0 and not _is_legitimate_zero_token_policy_failure(
                sample.episode_result, sample.validation
            ):
                raise ValueError(
                    f"episode {ep_idx}: zero generated tokens permitted only for "
                    f"POLICY_FAILURE:malformed_action"
                )
            ep_gen_counts.append(gen_count)

        n_active_episodes = sum(1 for c in ep_gen_counts if c > 0)
        if n_active_episodes == 0:
            raise ValueError("group has zero generated tokens across all episodes")
        if any(a != 0.0 for a in parsed_advs) and not any(
            ep_gen_counts[i] > 0 and parsed_advs[i] != 0.0 for i in range(n_episodes)
        ):
            raise ValueError("all episodes with nonzero advantage have zero generated tokens")

        # Honor request.lr explicitly and keep weight_decay pinned to 0.0.
        for param_group in self._optimizer.param_groups:
            param_group["lr"] = float(request.lr)
            param_group["weight_decay"] = WEIGHT_DECAY

        self._model.train()
        self._optimizer.zero_grad(set_to_none=True)

        ep_losses: list[float] = []
        ep_kls: list[float] = []
        ep_clips: list[float] = []
        total_generated_tokens = 0
        ratio_tol = self._step1_ratio_tol if request.step_index == 0 else None

        try:
            for ep_idx, sample in enumerate(request.samples):
                if ep_gen_counts[ep_idx] == 0:
                    ep_losses.append(0.0)
                    ep_kls.append(0.0)
                    ep_clips.append(0.0)
                    continue

                cur_lp = self._sequence_logprobs(sample.token_ids)
                ep_loss_t, ep_metrics = compute_grpo_step_loss_torch(
                    [sample.behavior_logprobs],
                    [cur_lp],
                    [sample.reference_logprobs],
                    [sample.generated_mask],
                    [parsed_advs[ep_idx]],
                    clip_ratio=request.clip_ratio,
                    kl_coeff=request.kl_coeff,
                    max_ratio_deviation=ratio_tol,
                )
                scaled_loss_t = ep_loss_t / float(n_active_episodes)
                scaled_loss_t.backward()

                ep_losses.append(ep_metrics.episode_losses[0])
                ep_kls.append(ep_metrics.episode_kls[0])
                ep_clips.append(ep_metrics.clip_fraction)
                total_generated_tokens += ep_metrics.generated_tokens

                # Release per-episode autograd graph immediately before the next episode.
                del cur_lp, ep_loss_t, scaled_loss_t

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self._trainable,
                float(request.grad_norm_cap),
                error_if_nonfinite=True,
            )
            grad_norm_val = float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm)
            if not math.isfinite(grad_norm_val):
                raise RuntimeError(
                    f"non-finite gradient norm before optimizer step: {grad_norm_val}"
                )
            self._optimizer.step()
        except Exception:
            self._optimizer.zero_grad(set_to_none=True)
            raise

        group_loss = sum(ep_losses) / n_active_episodes
        group_kl = sum(ep_kls) / n_active_episodes
        group_clip = sum(ep_clips) / n_active_episodes
        if not (
            math.isfinite(group_loss) and math.isfinite(group_kl) and math.isfinite(group_clip)
        ):
            raise ValueError("non-finite group GRPO loss or KL")

        return GRPOLossMetrics(
            loss=group_loss,
            mean_kl=group_kl,
            clip_fraction=group_clip,
            generated_tokens=total_generated_tokens,
            episode_losses=tuple(ep_losses),
            episode_kls=tuple(ep_kls),
            active_episodes=n_active_episodes,
        )


def _is_chat_template_error(exc: Exception) -> bool:
    try:
        jinja2 = import_module("jinja2")
    except ModuleNotFoundError:
        jinja2 = None
    if jinja2 is not None and isinstance(exc, jinja2.TemplateError):
        return True
    return any(cls.__name__.endswith("TemplateError") for cls in type(exc).__mro__)


class _TorchRolloutPolicy:
    """On-policy multi-turn rollout generator recording exact raw temperature-1.0 logprobs."""

    def __init__(
        self,
        *,
        torch: Any,
        model: Any,
        tokenizer: Any,
        request: EpisodeRequest,
        max_generated_tokens: int = MAX_GENERATED_TOKENS,
    ) -> None:
        self._torch = torch
        self._model = model
        self._tokenizer = tokenizer
        self._request = request
        self._remaining_tokens = max_generated_tokens
        self._turn_index = 0
        self._prefix: tuple[int, ...] = ()
        self._next_message = 0
        vocab = tokenizer.get_vocab()
        unk_id = getattr(tokenizer, "unk_token_id", None)
        convert = getattr(tokenizer, "convert_tokens_to_ids", None)

        def _resolve_stop_token(token: str) -> int | None:
            tok_id: object = None
            if callable(convert):
                tok_id = convert(token)
            if not is_strict_int(tok_id):
                tok_id = vocab.get(token)
            if not is_strict_int(tok_id) or tok_id < 0:
                return None
            if is_strict_int(unk_id) and tok_id == unk_id:
                return None
            return tok_id

        im_end_id = _resolve_stop_token("<|im_end|>")
        eot_id = _resolve_stop_token("<|eot_id|>")
        endoftext_id = _resolve_stop_token("<|endoftext|>")
        eos_id = tokenizer.eos_token_id
        self._stops = list(
            dict.fromkeys(
                x for x in (eos_id, im_end_id, eot_id, endoftext_id) if is_strict_int(x) and x >= 0
            )
        )
        if not self._stops:
            raise ValueError("no tokenizer stop token")
        self._end = (
            im_end_id
            if im_end_id is not None
            else (eot_id if eot_id is not None else self._stops[0])
        )

    @property
    def exhausted(self) -> bool:
        return self._remaining_tokens <= 0

    def _render_template(
        self,
        messages: list[dict[str, object]],
        *,
        add_generation_prompt: bool,
    ) -> tuple[int, ...]:
        prompt_raw = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=add_generation_prompt,
        )
        if isinstance(prompt_raw, Mapping):
            prompt_raw = cast(Any, prompt_raw["input_ids"])
        return tuple(int(tok) for tok in prompt_raw)

    def _render_incremental_messages(
        self, new_messages: list[dict[str, object]]
    ) -> tuple[int, ...]:
        try:
            return self._render_template(new_messages, add_generation_prompt=True)
        except Exception as exc:
            if not self._prefix or not _is_chat_template_error(exc):
                raise
            anchor: list[dict[str, object]] = [
                {"role": "user", "content": ""},
                {"role": "assistant", "content": ""},
            ]
            anchor_prefix = self._render_template(anchor, add_generation_prompt=False)
            anchored_full = self._render_template(
                [*anchor, *new_messages], add_generation_prompt=True
            )
            if (
                not anchor_prefix
                or len(anchored_full) <= len(anchor_prefix)
                or anchored_full[: len(anchor_prefix)] != anchor_prefix
            ):
                raise ValueError(
                    "chat template anchor prefix mismatch while rendering incremental messages"
                ) from exc
            return anchored_full[len(anchor_prefix) :]

    def __call__(self, messages: Sequence[Mapping[str, object]], /) -> r.PolicyTurn:
        torch = self._torch
        if self._remaining_tokens <= 0:
            return r.PolicyTurn(
                message={"role": "assistant", "content": ""},
                action={"tool": "finish", "args": {}},
                finish_reason="length",
            )

        new_messages = [dict(m) for m in messages[self._next_message :]]
        rendered_new = self._render_incremental_messages(new_messages)
        # Qwen drops old reasoning when rendering history. Keep sampled IDs verbatim.
        prefix = self._prefix
        if prefix:
            if prefix[-1] != self._end:
                prefix += (self._end,)
            prefix += tuple(self._tokenizer.encode("\n", add_special_tokens=False))
        prompt_ids = prefix + rendered_new
        if not prompt_ids:
            raise ValueError("chat template produced empty prompt_token_ids")

        device = next(iter(self._model.parameters())).device
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        turn_seed = (self._request.sampling_seed + self._turn_index * 1009) & 0x7FFF_FFFF
        self._turn_index += 1

        self._model.eval()
        with torch.no_grad():
            torch.manual_seed(turn_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(turn_seed)
            generated = self._model.generate(
                input_ids=prompt_tensor,
                attention_mask=torch.ones_like(prompt_tensor),
                eos_token_id=self._stops,
                top_k=0,
                max_new_tokens=self._remaining_tokens,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                pad_token_id=self._stops[0],
            )
            full_ids = tuple(int(tok) for tok in generated[0].detach().cpu().tolist())
            action_ids = full_ids[len(prompt_ids) :]
            if not action_ids:
                raise ValueError("model.generate returned zero action tokens")
            seq_lp = _causal_sequence_logprobs(torch, self._model, full_ids)
            completion_lp = tuple(
                float(v) for v in seq_lp[len(prompt_ids) :].detach().cpu().tolist()
            )

        self._prefix = full_ids
        self._next_message = len(messages) + 1
        prev_remaining = self._remaining_tokens
        self._remaining_tokens -= len(action_ids)
        content = str(self._tokenizer.decode(list(action_ids), skip_special_tokens=True))
        finish_reason = "length" if len(action_ids) >= prev_remaining else "stop"
        return r.PolicyTurn(
            message={"role": "assistant", "content": content},
            prompt_token_ids=prompt_ids,
            action_token_ids=action_ids,
            completion_logprobs=completion_lp,
            finish_reason=finish_reason,
        )


class _DefaultTorchLiveBackend:
    """Real GPU backend matching ``scripts/train_gym_lora.py`` (transformers + PEFT + torch)."""

    def __init__(
        self,
        *,
        config: Row,
        student_tokenizer_path: Path | None,
    ) -> None:
        if config.get("student_tokenizer_sha256") is not None and student_tokenizer_path is None:
            raise ValueError("--student-tokenizer-sha256 requires --student-tokenizer")
        torch = import_module("torch")
        hf = import_module("transformers")
        peft = import_module("peft")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for --live GRPO training")
        self._torch = torch
        self._hf = hf
        self._peft = peft
        self._device = "cuda"

        expected_tok_sha = cast(str | None, config.get("student_tokenizer_sha256"))
        if student_tokenizer_path is not None:
            gym_chat = import_module("swarmlab.rlvr.gym_chat")
            self._tokenizer, _ = gym_chat.load_tokenizer(student_tokenizer_path, expected_tok_sha)
        else:
            self._tokenizer = hf.AutoTokenizer.from_pretrained(
                STUDENT, local_files_only=True, trust_remote_code=False
            )

        self._ref_models: dict[int, tuple[Any, Any]] = {}

    def load_reference(self, parent_checkpoint: ParentCheckpoint) -> ReferenceLogprobScorer:
        if parent_checkpoint.adapter_path is None:
            raise ValueError(
                f"parent checkpoint {parent_checkpoint.checkpoint_id} missing adapter_path"
            )
        adapter_dir = Path(parent_checkpoint.adapter_path)
        actual_sha = hash_adapter_dir(adapter_dir)
        if actual_sha != parent_checkpoint.weights_sha256:
            raise ValueError(
                f"parent {parent_checkpoint.checkpoint_id} adapter digest mismatch: "
                f"expected {parent_checkpoint.weights_sha256}, got {actual_sha}"
            )
        ref_base = self._hf.AutoModelForCausalLM.from_pretrained(
            STUDENT, local_files_only=True, dtype=self._torch.bfloat16
        )
        ref_model = (
            self._peft.PeftModel.from_pretrained(ref_base, str(adapter_dir), is_trainable=False)
            .to(self._device)
            .eval()
        )
        scorer = FrozenReferenceScorer(
            ref_model,
            reference_sha256=parent_checkpoint.weights_sha256,
        )
        self._ref_models[id(scorer)] = (ref_base, ref_model)
        return scorer

    def release_reference(self, reference_scorer: ReferenceLogprobScorer) -> None:
        pair = self._ref_models.pop(id(reference_scorer), None)
        if pair is not None:
            cast(Any, reference_scorer)._model = None
            del pair
            gc.collect()
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()

    def fork_branch(
        self,
        *,
        arm: GRPOArm,
        seed: int,
        parent_checkpoint: ParentCheckpoint,
        reference_scorer: ReferenceLogprobScorer,
    ) -> LiveBranchHandle:
        del arm
        if parent_checkpoint.adapter_path is None:
            raise ValueError(
                f"parent checkpoint {parent_checkpoint.checkpoint_id} missing adapter_path"
            )
        if reference_scorer.reference_sha256 != parent_checkpoint.weights_sha256:
            raise ValueError("reference_scorer digest does not match parent_checkpoint")
        adapter_dir = Path(parent_checkpoint.adapter_path)
        actual_sha = hash_adapter_dir(adapter_dir)
        if actual_sha != parent_checkpoint.weights_sha256:
            raise ValueError(
                f"parent {parent_checkpoint.checkpoint_id} adapter digest mismatch: "
                f"expected {parent_checkpoint.weights_sha256}, got {actual_sha}"
            )

        self._hf.set_seed(seed)
        base = self._hf.AutoModelForCausalLM.from_pretrained(
            STUDENT, local_files_only=True, dtype=self._torch.bfloat16
        )
        policy_model = self._peft.PeftModel.from_pretrained(
            base, str(adapter_dir), is_trainable=True
        ).to(self._device)
        updater = TorchGRPOUpdater(policy_model, lr=LR, weight_decay=WEIGHT_DECAY)

        def _policy_factory(request: EpisodeRequest) -> r.RolloutPolicy:
            return _TorchRolloutPolicy(
                torch=self._torch,
                model=weakref.proxy(policy_model),
                tokenizer=self._tokenizer,
                request=request,
            )

        def _save_adapter(target_dir: Path) -> None:
            refuse_symlinks_in_path(target_dir)
            target_dir.mkdir(parents=True, exist_ok=False)
            policy_model.save_pretrained(str(target_dir))

        closed = False

        def _close() -> None:
            nonlocal closed, base, policy_model, updater
            if closed:
                return
            closed = True
            updater.close()
            del updater, policy_model, base
            gc.collect()
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()

        return LiveBranchHandle(
            policy_factory=_policy_factory,
            reference_scorer=reference_scorer,
            group_updater=updater,
            save_adapter=_save_adapter,
            close=_close,
        )


def _create_default_torch_backend(
    config: Row,
    out_dir: Path,
    student_tokenizer_path: Path | None,
) -> LiveTrainingBackend:
    del out_dir
    return _DefaultTorchLiveBackend(
        config=config,
        student_tokenizer_path=student_tokenizer_path,
    )


def _load_witness_pubkeys_file(path: Path) -> dict[str, str]:
    raw_keys = loads_strict_json(
        read_bounded_bytes(path, max_bytes=DEFAULT_MAX_JSON_BYTES).decode("utf-8")
    )
    if not isinstance(raw_keys, Mapping) or not raw_keys:
        raise ValueError("--witness-pubkeys must be a non-empty JSON object")
    out: dict[str, str] = {}
    for k, v in cast(Mapping[object, object], raw_keys).items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, str):
            raise ValueError("--witness-pubkeys entries must map non-empty strings to 64-hex keys")
        out[k.strip()] = _check_sha256(v, f"witness_pubkeys[{k!r}]")
    return out


def _verify_live_parent_adapters(config: Row) -> dict[int, ParentCheckpoint]:
    parents_cfg = cast(Mapping[str, Row], config["parent_checkpoints"])
    parents: dict[int, ParentCheckpoint] = {}
    for seed in SEEDS:
        entry = parents_cfg[str(seed)]
        adapter_path = entry.get("adapter_path")
        if not isinstance(adapter_path, str) or not adapter_path.strip():
            raise ValueError(f"parent checkpoint for seed {seed} missing adapter_path for --live")
        expected_sha = _check_sha256(entry["weights_sha256"], f"D-{seed}.weights_sha256")
        actual_sha = hash_adapter_dir(Path(adapter_path))
        if actual_sha != expected_sha:
            raise ValueError(
                f"parent D-{seed} adapter digest mismatch: expected {expected_sha}, got {actual_sha}"
            )
        parents[seed] = ParentCheckpoint(
            seed=seed,
            checkpoint_id=str(entry["checkpoint_id"]),
            weights_sha256=expected_sha,
            adapter_path=adapter_path,
        )
    return parents


def train_live(
    config: Row,
    out_dir: Path,
    *,
    session_host: str,
    env_server_url: str | None = None,
    witness_pubkeys_path: Path | None = None,
    trusted_witness_pubkeys: Mapping[str, str] | Collection[str] | None = None,
    ledger_dir: Path | None = None,
    artifact_resolver: EpisodeArtifactResolver | None = None,
    mirror_root: Path | None = None,
    bindings: Mapping[str, GymTaskBinding] | None = None,
    client: r.EnvClientProtocol | None = None,
    env_server_token: str | None = None,
    student_tokenizer: Path | None = None,
    max_cost_microusd: int | None = None,
    seen_nonces: set[str] | None = None,
    live_backend_factory: Callable[[Row, Path, Path | None], LiveTrainingBackend] | None = None,
    clock: Callable[[], float] = time.monotonic,
    problems: Path | None = None,
) -> Row:
    """Execute the full 6-run live V1-E-06 GRPO + shuffled-reward training protocol.

    Performs fail-closed preflight verification of output directory, parent D
    adapters (symlink-safe SHA-256), Witness controls (``trusted_witness_pubkeys``,
    ``artifact_resolver`` / ``ledger_dir``, ``session_host``, shared ``seen_nonces``),
    locked 32-task train bindings, and budget caps. For each seed ``(1, 2, 3)``:
    - Loads a separate frozen D reference scorer pinned to ``reference_sha256``.
    - Forks independent trainable G and S models from the pinned D checkpoint.
    - Runs 64 groups x 8 episodes via ``make_gym_rollout_runner`` + ``run_branch``.
    - Saves and hashes each trained G/S adapter via symlink-safe ``hash_adapter_dir``.
    - Atomically emits ``plan.json``, ``training_runs.json``, ``live_manifest.json``,
      and ``live_summary.json``.
    """
    refuse_symlinks_in_path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"--out directory already exists and is non-empty: {out_dir}")

    raw_host = cast(object, session_host)
    if not isinstance(raw_host, str) or not raw_host.strip():
        raise ValueError("--session-host is required for --live runs")
    checked_session_host = raw_host.strip()

    budget_raw = config.get("budget")
    if not isinstance(budget_raw, Mapping):
        raise ValueError("live training requires a validated wall-time budget in plan config")
    budget_map = cast(Mapping[str, object], budget_raw)
    raw_max_seconds = budget_map.get("max_seconds")
    if not is_strict_int(raw_max_seconds):
        raise ValueError("live training requires a validated wall-time budget in plan config")
    total_max_seconds = float(raw_max_seconds)
    if total_max_seconds <= 0.0:
        raise ValueError("budget.max_seconds must be > 0")

    if max_cost_microusd is not None:
        require_int(max_cost_microusd, name="max_cost_microusd", low=1)

    if trusted_witness_pubkeys is not None:
        resolved_pubkeys: Mapping[str, str] | Collection[str] = trusted_witness_pubkeys
        if not resolved_pubkeys:
            raise ValueError("trusted_witness_pubkeys must be non-empty")
    elif witness_pubkeys_path is not None:
        resolved_pubkeys = _load_witness_pubkeys_file(witness_pubkeys_path)
    else:
        raise ValueError("--witness-pubkeys is required for --live runs")

    if artifact_resolver is not None:
        resolved_artifact_resolver = artifact_resolver
    elif ledger_dir is not None:
        resolved_artifact_resolver = make_ledger_artifact_resolver(ledger_dir)
    else:
        raise ValueError("--ledger-dir (or artifact_resolver) is required for --live runs")

    if client is not None:
        resolved_client = client
    elif env_server_url is not None and env_server_url.strip():
        resolved_client = RLVREnvClient(env_server_url.strip(), token=env_server_token)
    else:
        raise ValueError("--env-server-url (or client) is required for --live runs")

    train_tasks = validate_train_tasks(
        cast(Sequence[str], config["train_tasks"]), problems=problems
    )
    if bindings is not None:
        resolved_bindings = dict(bindings)
    elif mirror_root is not None:
        gym_fleet = import_module("swarmlab.rlvr.gym_fleet")
        _, binding_manifest = gym_fleet.build_tasks("train", mirror_root, allow_held_out=False)
        resolved_bindings = {b.qualified_id: b for b in binding_manifest.bindings}
    else:
        raise ValueError("--mirror-root (or bindings) is required for --live runs")

    missing_bindings = sorted(set(train_tasks) - set(resolved_bindings))
    if missing_bindings:
        raise ValueError(
            f"missing GymTaskBinding for {len(missing_bindings)} locked train task(s): "
            f"{', '.join(missing_bindings[:4])}"
        )
    for task_id in train_tasks:
        if resolved_bindings[task_id].split != "train":
            raise ValueError(f"refusing non-train binding split for {task_id!r}")

    parents = _verify_live_parent_adapters(config)
    schedule_seed = require_int(config["schedule_seed"], name="schedule_seed", low=0)
    shuffle_seed = require_int(config["shuffle_seed"], name="shuffle_seed", low=0)
    max_episodes = require_int(
        config.get("max_episodes", DEFAULT_MAX_EPISODES),
        name="max_episodes",
        low=TOTAL_EPISODES,
    )
    max_optimizer_steps = require_int(
        config["max_optimizer_steps"], name="max_optimizer_steps", low=TOTAL_MAX_OPTIMIZER_STEPS
    )

    shared_seen_nonces: set[str] = seen_nonces if seen_nonces is not None else set()
    backend_factory = live_backend_factory or _create_default_torch_backend
    if config.get("student_tokenizer_sha256") is not None and student_tokenizer is None:
        raise ValueError("--student-tokenizer-sha256 requires --student-tokenizer")
    run_start = clock()
    aggregate_deadline = run_start + total_max_seconds

    def remaining() -> float:
        seconds = aggregate_deadline - clock()
        if not math.isfinite(seconds) or seconds <= 0:
            raise GRPOAbortError("aggregate wall-time budget exceeded")
        return seconds

    backend = backend_factory(config, out_dir, student_tokenizer)
    write_file_atomic(out_dir / "plan.json", (g.canonical(config) + "\n").encode("utf-8"))

    cumulative_cost = 0
    unknown_cost_attempts = 0
    cumulative_steps = 0
    cumulative_episodes = 0
    checkpoint_entries: list[Row] = []
    training_runs: list[TrainingRun] = []

    for seed in SEEDS:
        parent = parents[seed]
        ref_scorer = backend.load_reference(parent)
        if getattr(ref_scorer, "reference_sha256", None) != parent.weights_sha256:
            backend.release_reference(ref_scorer)
            raise ValueError(
                f"backend reference_scorer digest mismatch for seed {seed}: "
                f"expected {parent.weights_sha256}"
            )
        try:
            for arm in ARMS:
                remaining()
                remaining_cost: int | None = None
                if max_cost_microusd is not None:
                    remaining_cost = max_cost_microusd - cumulative_cost
                    if remaining_cost <= 0:
                        raise GRPOAbortError(
                            f"{arm}{seed}: aggregate cost budget ({max_cost_microusd} microusd) "
                            f"exhausted before branch start"
                        )

                checkpoint_id = f"{arm}-{seed}"
                branch_dir = out_dir / checkpoint_id
                handle = backend.fork_branch(
                    arm=arm,
                    seed=seed,
                    parent_checkpoint=parent,
                    reference_scorer=ref_scorer,
                )
                completed: BranchRunResult | None = None
                try:
                    runner = make_gym_rollout_runner(
                        client=resolved_client,
                        bindings=resolved_bindings,
                        policy_factory=handle.policy_factory,
                        trusted_witness_pubkeys=resolved_pubkeys,
                        reference_sha256=parent.weights_sha256,
                        reference_scorer=handle.reference_scorer,
                        artifact_resolver=resolved_artifact_resolver,
                        session_host=checked_session_host,
                        seen_nonces=shared_seen_nonces,
                    )
                    res = run_branch(
                        defer_publish_training_run=True,
                        attempt_limit=max_episodes - cumulative_episodes,
                        arm=arm,
                        seed=seed,
                        checkpoint_id=checkpoint_id,
                        parent_checkpoint=parent,
                        schedule_seed=schedule_seed,
                        shuffle_seed=None if arm == "G" else shuffle_seed,
                        episode_runner=runner,
                        group_updater=handle.group_updater,
                        tasks=train_tasks,
                        out_dir=branch_dir,
                        max_wall_seconds=remaining(),
                        max_cost_microusd=remaining_cost,
                        clock=clock,
                        problems=problems,
                    )

                    completed = res
                    # Re-check aggregate budgets before saving adapter checkpoint.
                    branch_cost = int(res.summary["total_cost_microusd"])
                    branch_steps = int(res.summary["optimizer_steps"])
                    branch_episodes = int(res.summary["total_attempted_episodes"])
                    unknown_cost_attempts += int(res.summary["unknown_cost_attempts"])
                    cumulative_cost += branch_cost
                    cumulative_steps += branch_steps
                    cumulative_episodes += branch_episodes
                    remaining()
                    if max_cost_microusd is not None and cumulative_cost > max_cost_microusd:
                        raise GRPOAbortError(
                            f"{arm}{seed}: aggregate cost budget exceeded before saving adapter"
                        )
                    if cumulative_steps > max_optimizer_steps:
                        raise GRPOAbortError(
                            f"{arm}{seed}: cumulative optimizer steps ({cumulative_steps}) "
                            f"exceeded max_optimizer_steps ({max_optimizer_steps})"
                        )
                    if cumulative_episodes > max_episodes:
                        raise GRPOAbortError(
                            f"{arm}{seed}: cumulative episodes ({cumulative_episodes}) "
                            f"exceeded max_episodes ({max_episodes})"
                        )

                    adapter_out_dir = branch_dir / "adapter"
                    handle.save_adapter(adapter_out_dir)
                    weights_sha = hash_adapter_dir(adapter_out_dir)
                    remaining()
                except Exception as exc:
                    if completed is not None:
                        failed = dict(completed.summary, aborted=True, abort_reason=str(exc))
                        write_file_atomic(
                            branch_dir / "branch_summary.json",
                            (g.canonical(failed) + "\n").encode("utf-8"),
                        )
                    raise
                finally:
                    handle.close()

                training_runs.append(res.training_run)
                checkpoint_entries.append(
                    dict(
                        checkpoint_id=checkpoint_id,
                        arm=arm,
                        seed=seed,
                        parent_checkpoint_id=parent.checkpoint_id,
                        reference_sha256=parent.weights_sha256,
                        adapter_path=str(adapter_out_dir),
                        weights_sha256=weights_sha,
                        reward_log_sha256=res.training_run.reward_log_sha256,
                        informative_groups=res.training_run.informative_groups,
                        skipped_constant_groups=int(res.summary["skipped_constant_groups"]),
                        optimizer_steps=branch_steps,
                        infra_retries=int(res.summary["infra_retries"]),
                        total_generated_tokens=int(res.summary["total_generated_tokens"]),
                        total_verifier_ms=int(res.summary["total_verifier_ms"]),
                        total_cost_microusd=branch_cost,
                        cost_microusd_known=res.summary["cost_microusd_known"],
                    )
                )
        finally:
            backend.release_reference(ref_scorer)

    runs_payload = [run.model_dump(mode="json") for run in training_runs]

    manifest_body: Row = dict(
        schema_version=LIVE_MANIFEST_SCHEMA_VERSION,
        manifest_sha256=str(config["manifest_sha256"]),
        plan_sha256=str(config["plan_sha256"]),
        student=STUDENT,
        session_host=checked_session_host,
        total_runs=len(checkpoint_entries),
        total_episodes=cumulative_episodes,
        total_optimizer_steps=cumulative_steps,
        total_cost_microusd=cumulative_cost,
        unknown_cost_attempts=unknown_cost_attempts,
        cost_microusd_known=not unknown_cost_attempts,
        elapsed_seconds=max(0.0, clock() - run_start),
        unique_witness_nonces=len(shared_seen_nonces),
        checkpoints=checkpoint_entries,
    )
    live_manifest: Row = {**manifest_body, "sha256": g.digest(g.canonical(manifest_body))}
    # Publish only after every adapter, release, and aggregate check succeeded.
    outputs = [(out_dir / run.checkpoint_id / "training_run.json", run) for run in training_runs]
    published: list[Path] = []
    try:
        for path, run in outputs:
            remaining()
            published.append(path)
            _publish_run(path.parent, run)
        for name, body in (
            ("training_runs.json", runs_payload),
            ("live_manifest.json", live_manifest),
            ("live_summary.json", live_manifest),
        ):
            data = (g.canonical(body) + "\n").encode("utf-8")
            remaining()
            published.append(out_dir / name)
            write_file_atomic(out_dir / name, data)
        remaining()
    except Exception:
        for path in reversed(published):
            path.unlink(missing_ok=True)
        raise
    return live_manifest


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
    """Resolve and cryptographically verify the sweep manifest SHA-256 digest.

    Never trusts a self-reported ``sha256`` / ``manifest_sha256`` field blindly:
    - When ``manifest_path`` is a full ``gym_eval`` sweep manifest (contains
      ``splits``), delegates to ``gym_eval.preflight(manifest_path)`` which
      verifies the canonical manifest digest, student pin, and every split file.
    - Otherwise, recomputes ``gym_eval.digest(gym_eval.canonical(body))`` after
      popping any claimed ``sha256`` (or ``manifest_sha256``) field and fails
      closed if the recomputed digest differs from the claimed value.
    """
    if manifest_sha256 is not None:
        return _check_sha256(manifest_sha256, "manifest_sha256")
    if manifest_path is None:
        raise ValueError("provide either --manifest or --manifest-sha256")
    raw_bytes = read_bounded_bytes(manifest_path, max_bytes=DEFAULT_MAX_JSON_BYTES)
    parsed = loads_strict_json(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, Mapping):
        raise ValueError("manifest file must be a JSON object")
    manifest_map = cast(Mapping[str, Any], parsed)

    if "splits" in manifest_map:
        return g.preflight(manifest_path).sha

    body = dict(manifest_map)
    if "student" in body and body["student"] != STUDENT:
        raise ValueError(
            f"manifest student mismatch: expected {STUDENT!r}, got {body['student']!r}"
        )

    has_sha = "sha256" in body
    has_msha = "manifest_sha256" in body
    if has_sha and has_msha:
        raise ValueError("manifest must not contain both 'sha256' and 'manifest_sha256'")
    if has_sha:
        claimed = _check_sha256(body.pop("sha256"), "manifest.sha256")
        recomputed = g.digest(g.canonical(body))
        if not hmac.compare_digest(recomputed, claimed):
            raise ValueError(
                f"manifest sha256 mismatch: claimed {claimed}, recomputed {recomputed}"
            )
        return recomputed
    if has_msha:
        claimed = _check_sha256(body.pop("manifest_sha256"), "manifest.manifest_sha256")
        recomputed = g.digest(g.canonical(body))
        if not hmac.compare_digest(recomputed, claimed):
            raise ValueError(
                f"manifest manifest_sha256 mismatch: claimed {claimed}, recomputed {recomputed}"
            )
        return recomputed
    return g.digest(g.canonical(body))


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
        default=DEFAULT_MAX_EPISODES,
        help=(
            f"Aggregate episode attempt cap across all 6 runs "
            f"(default {DEFAULT_MAX_EPISODES} = {TOTAL_EPISODES} * (1 + MAX_INFRA_RETRIES), "
            f"allowing up to MAX_INFRA_RETRIES={MAX_INFRA_RETRIES} retry per episode; "
            f"minimum {TOTAL_EPISODES})"
        ),
    )
    parser.add_argument(
        "--max-optimizer-steps",
        type=int,
        default=TOTAL_MAX_OPTIMIZER_STEPS,
        help=f"Aggregate optimizer step cap across all 6 runs (minimum {TOTAL_MAX_OPTIMIZER_STEPS})",
    )
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--usd-per-hour", type=float, default=None)
    parser.add_argument(
        "--max-cost-microusd",
        type=int,
        default=None,
        help=(
            "Optional aggregate verifier cost cap in micro-USD. "
            "Note: env_server.py does not emit cost_microusd, so setting "
            "--max-cost-microusd fails closed unless the server/client supplies cost_microusd"
        ),
    )
    parser.add_argument("--student-tokenizer", type=Path, default=None)
    parser.add_argument("--student-tokenizer-sha256", metavar="HEX", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--env-server-url", default=None)
    parser.add_argument("--witness-pubkeys", type=Path, default=None)
    parser.add_argument(
        "--ledger-dir",
        "--artifact-ledger-dir",
        dest="ledger_dir",
        type=Path,
        default=None,
        help="Path to verified LedgerStore directory for Witness artifact resolution (--live)",
    )
    parser.add_argument(
        "--session-host",
        default=None,
        help="Session host identity for Witness distinct-host verification (--live)",
    )
    parser.add_argument(
        "--mirror-root",
        type=Path,
        default=None,
        help="Trusted mirror root for locked 32-task Gym bindings (--live)",
    )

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
        help="Explicit opt-in for guarded live GPU training (requires budget cap, env server, "
        "witness pubkeys, ledger dir, session host, and mirror root)",
    )
    return parser


def _wall_interrupt(_signum: int, _frame: object) -> NoReturn:
    raise GRPOAbortError("wall_time_exceeded:sigalrm")


def main(
    argv: Sequence[str] | None = None,
    *,
    live_backend_factory: Callable[[Row, Path, Path | None], LiveTrainingBackend] | None = None,
    live_client: r.EnvClientProtocol | None = None,
    live_bindings: Mapping[str, GymTaskBinding] | None = None,
    live_artifact_resolver: EpisodeArtifactResolver | None = None,
    live_clock: Callable[[], float] = time.monotonic,
) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.student_tokenizer_sha256 is not None and args.student_tokenizer is None:
        parser.error("--student-tokenizer-sha256 requires --student-tokenizer")
    try:
        manifest_sha = _resolve_manifest_sha256(args.manifest, args.manifest_sha256)
        parents = _load_parent_checkpoints_file(args.parent_checkpoints)

        if args.live:
            if args.out is None:
                parser.error("--out is required for --live runs")
            if args.max_budget_usd is None or args.usd_per_hour is None:
                parser.error("--max-budget-usd and --usd-per-hour are required for --live runs")
            if not args.session_host or not str(args.session_host).strip():
                parser.error("--session-host is required for --live runs")
            if args.witness_pubkeys is None:
                parser.error("--witness-pubkeys is required for --live runs")
            if args.ledger_dir is None and live_artifact_resolver is None:
                parser.error("--ledger-dir is required for --live runs")
            if args.env_server_url is None and live_client is None:
                parser.error("--env-server-url is required for --live runs")
            if args.mirror_root is None and live_bindings is None:
                parser.error("--mirror-root is required for --live runs")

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

        # Live path: arm process wall-time budget alarm (cleared on normal completion/abort).
        budget = cast(Row, config["budget"])
        max_seconds = int(budget["max_seconds"])
        prev_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _wall_interrupt)
        try:
            signal.setitimer(signal.ITIMER_REAL, max_seconds + 1)
            out_dir = cast(Path, args.out)
            live_manifest = train_live(
                config,
                out_dir,
                session_host=str(args.session_host),
                env_server_url=args.env_server_url,
                witness_pubkeys_path=args.witness_pubkeys,
                ledger_dir=args.ledger_dir,
                artifact_resolver=live_artifact_resolver,
                mirror_root=args.mirror_root,
                bindings=live_bindings,
                client=live_client,
                env_server_token=os.environ.get("SWARMLAB_ENV_SERVER_TOKEN"),
                student_tokenizer=args.student_tokenizer,
                max_cost_microusd=args.max_cost_microusd,
                live_backend_factory=live_backend_factory,
                clock=live_clock,
            )
            print(g.canonical(live_manifest), flush=True)
            return 0
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, prev_handler)
    except (
        GRPOAbortError,
        LedgerIntegrityError,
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
