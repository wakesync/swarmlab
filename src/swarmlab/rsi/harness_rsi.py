"""Fail-closed gates, proposer firewall and archive for the outer harness RSI loop.

The loop changes only :class:`~swarmlab.contracts.HarnessPolicy`. A candidate is
promoted when a paired train comparison is significant and no held-out pack
regresses. The proposer sees train evidence only. Held-out results leave
:func:`evaluate_holdout_gate` as per-pack aggregates and reach the proposer as
a single PASS or FAIL.

``TaskObservation.error`` means the episode could not be measured
(infrastructure). A wrong answer is ``passed=False`` with an empty error.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import stat
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from statistics import fmean, pvariance
from typing import Final, Literal, NamedTuple, Self, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from swarmlab.contracts import (
    DEFAULT_HARNESS_POLICY,
    HarnessPolicy,
    load_harness_policy,
    save_harness_policy_atomic,
)
from swarmlab.contracts.harness_policy import (
    fsync_dir,
    loads_strict_json,
    read_regular_file,
    refuse_symlinks,
    restore_files,
    snapshot_files,
    write_file_atomic,
)
from swarmlab.core.srps_harness_rsi import (
    admit_harness_promotion,
    admit_proposer_splits,
    decide_holdout_gate,
    decide_train_gate,
    merge_rights_classes,
    validate_distinct_policies,
    visible_result,
)

__all__ = [
    "CPU_PACK",
    "MANAGED_FILES",
    "TICKET_PACK",
    "HoldoutGateResult",
    "PackDeltaSummary",
    "PairedGateResult",
    "RSIArchive",
    "RSIGateConfig",
    "RSIGenerationRecord",
    "RightsClass",
    "TaskObservation",
    "append_line",
    "build_proposer_messages",
    "evaluate_holdout_gate",
    "evaluate_train_gate",
    "merge_rights",
    "paired_randomization_test",
    "parse_candidate_proposals",
    "score_observation",
]

CPU_PACK: Final[str] = "cpu-perf-regression-v1"
TICKET_PACK: Final[str] = "oss-ticket-pack-v1"
MANAGED_FILES: Final[tuple[str, ...]] = (
    "archive.jsonl",
    "incumbent.json",
    "incumbent.json.bak",
    "pending-promotion.json",
    "status.json",
    "episodes.jsonl",
    "lock",
)
_EXACT_LIMIT: Final[int] = 16
_MAX_ARCHIVE_BYTES: Final[int] = 64 * 1024 * 1024
_MAX_PENDING_BYTES: Final[int] = 1024 * 1024
_MAX_PROPOSAL_CHARS: Final[int] = 200_000
_EPS: Final[float] = 1e-12

type Split = Literal["train", "held_out"]
type TrainVerdict = Literal["PROMOTE", "REJECT", "INSUFFICIENT_DATA"]
type HoldoutVerdict = Literal["PASS", "FAIL"]
type RightsClass = Literal[
    "open_weight_oss", "unverified_quarantined", "closed_frontier_quarantined"
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class RSIGateConfig(_Strict):
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    min_pairs: int = Field(default=8, ge=1)
    min_nonzero_pairs: int = Field(default=4, ge=1)
    min_mean_delta: float = Field(default=0.03, ge=0.0)
    max_candidate_error_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    max_pack_regression: float = Field(default=0.01, ge=0.0)
    require_holdout: bool = True
    max_holdout_regression: float = Field(default=0.0, ge=0.0)
    turn_penalty: float = Field(default=0.03, ge=0.0)
    cost_penalty: float = Field(default=0.05, ge=0.0)
    speedup_cap: float = Field(default=1000.0, gt=0.0)
    randomization_samples: int = Field(default=10_000, ge=100, le=10_000_000)
    randomization_seed: int = 42


class TaskObservation(_Strict):
    pack: str = Field(min_length=1, max_length=128)
    task_id: str = Field(min_length=1, max_length=256)
    seed: int
    split: Split
    policy_id: str = Field(min_length=1, max_length=64)
    passed: bool
    speedup: float | None = None
    turns: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    latency_s: float = Field(ge=0.0)
    error: str = Field(default="", max_length=2000)
    score: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _failed_scores_zero(self) -> Self:
        if self.passed and self.error:
            raise ValueError("an errored observation cannot pass")
        if not self.passed and self.score != 0.0:
            raise ValueError("a failed observation must score 0.0")
        return self


class PackDeltaSummary(_Strict):
    """``n_pairs`` counts tasks, here and in both gate results. Seeds are averaged first."""

    pack: str
    n_pairs: int = Field(ge=1)
    incumbent_mean: float
    candidate_mean: float
    mean_delta: float


class PairedGateResult(_Strict):
    verdict: TrainVerdict
    reasons: tuple[str, ...] = ()
    incumbent_policy_id: str
    candidate_policy_id: str
    n_pairs: int = Field(ge=0)
    nonzero_pairs: int = Field(ge=0)
    mean_delta: float
    p_value: float = Field(ge=0.0, le=1.0)
    alpha: float
    incumbent_error_rate: float = Field(ge=0.0, le=1.0)
    candidate_error_rate: float = Field(ge=0.0, le=1.0)
    packs: tuple[PackDeltaSummary, ...] = ()


class HoldoutGateResult(_Strict):
    """Aggregates only. It has no field that could carry a task ID or an error text."""

    verdict: HoldoutVerdict
    incumbent_policy_id: str
    candidate_policy_id: str
    n_pairs: int = Field(ge=1)
    incumbent_error_rate: float = Field(ge=0.0, le=1.0)
    candidate_error_rate: float = Field(ge=0.0, le=1.0)
    packs: tuple[PackDeltaSummary, ...]


def merge_rights(sources: Iterable[RightsClass]) -> RightsClass:
    """The most restrictive class. No source at all counts as unverified."""
    return cast(RightsClass, merge_rights_classes(sources))


class RSIGenerationRecord(_Strict):
    schema_version: Literal["swarmlab.harness-rsi-generation.v1"] = (
        "swarmlab.harness-rsi-generation.v1"
    )
    generation: int = Field(ge=0)
    name: str = Field(min_length=1, max_length=120)
    proposer: str = Field(default="", max_length=200)
    proposer_model: str = Field(default="unknown", max_length=200)
    proposer_rights_class: RightsClass = "unverified_quarantined"
    # Covers the whole lineage: the proposer and every policy the text came from.
    policy_rights_class: RightsClass = "unverified_quarantined"
    incumbent_policy_id: str
    candidate_policy_id: str
    candidate_policy: HarnessPolicy
    train_gate: PairedGateResult
    holdout_gate: HoldoutGateResult | None = None
    promoted: bool = False
    created_at: str = Field(default="", max_length=64)

    @property
    def holdout_verdict(self) -> Literal["PASS", "FAIL", "NOT_RUN"]:
        return "NOT_RUN" if self.holdout_gate is None else self.holdout_gate.verdict

    @model_validator(mode="after")
    def _bound(self) -> Self:
        if self.candidate_policy.policy_id != self.candidate_policy_id:
            raise ValueError("candidate_policy does not match candidate_policy_id")
        if not validate_distinct_policies(self.incumbent_policy_id, self.candidate_policy_id):
            raise ValueError("candidate_policy_id must differ from incumbent_policy_id")
        rights = self.policy_rights_class
        if merge_rights([rights, self.proposer_rights_class]) != rights:
            raise ValueError("policy rights must not be wider than the proposer's rights")
        for gate in (self.train_gate, self.holdout_gate):
            if gate is not None and (gate.incumbent_policy_id, gate.candidate_policy_id) != (
                self.incumbent_policy_id,
                self.candidate_policy_id,
            ):
                raise ValueError("gate result belongs to other policies")
        if self.promoted and (
            self.train_gate.verdict != "PROMOTE" or self.holdout_verdict == "FAIL"
        ):
            raise ValueError("a promoted record needs passing gates")
        return self


# ---------------------------------------------------------------------------
# Scoring and statistics
# ---------------------------------------------------------------------------


def score_observation(
    pack: str,
    *,
    passed: bool,
    speedup: float | None,
    turns: int,
    cost_usd: float,
    config: RSIGateConfig,
) -> float:
    """Score one verified episode. Non-finite inputs raise ``ValueError``."""
    if not math.isfinite(turns) or not math.isfinite(cost_usd):
        raise ValueError("turns and cost_usd must be finite")
    if speedup is not None and not math.isfinite(speedup):
        raise ValueError("speedup must be finite")
    if not passed:
        return 0.0
    base = 1.0
    if pack == CPU_PACK:
        if speedup is None or speedup <= 0:
            return 0.0
        base = 1.0 + math.log1p(min(speedup, config.speedup_cap))
    penalty = config.turn_penalty * max(0, turns - 1) + config.cost_penalty * max(0.0, cost_usd)
    return max(0.0, base - penalty)


def paired_randomization_test(
    deltas: Sequence[float], *, seed: int = 42, samples: int = 10000
) -> float:
    """One-sided upper-tail sign-flip p-value: exact up to 16 nonzero deltas, else seeded MC."""
    if samples < 1:
        raise ValueError("samples must be positive")
    if not all(math.isfinite(d) for d in deltas):
        raise ValueError("deltas must be finite")
    nonzero = [float(d) for d in deltas if d != 0.0]
    observed = math.fsum(nonzero)
    if not nonzero or observed <= 0.0:
        return 1.0
    # Ties with the observed sum count as hits, also when summed in another order.
    threshold = observed - 1e-9 * math.fsum(abs(d) for d in nonzero)
    if len(nonzero) <= _EXACT_LIMIT:
        sums = [0.0]
        for d in nonzero:
            sums = [s + sign for s in sums for sign in (d, -d)]
        return sum(s >= threshold for s in sums) / len(sums)
    rng = random.Random(seed)
    hits = 0
    for _ in range(samples):
        bits = rng.getrandbits(len(nonzero))
        total = sum(d if bits >> i & 1 else -d for i, d in enumerate(nonzero))
        hits += total >= threshold
    return (hits + 1) / (samples + 1)


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------

type _Key = tuple[str, str, int]


def _index(observations: Sequence[TaskObservation], split: Split) -> dict[_Key, TaskObservation]:
    out: dict[_Key, TaskObservation] = {}
    for obs in observations:
        if obs.split != split:
            raise ValueError(f"expected only {split} observations")
        if not math.isfinite(obs.score):
            raise ValueError("observation score must be finite")
        key = (obs.pack, obs.task_id, obs.seed)
        if key in out:
            raise ValueError("duplicate observation key")
        out[key] = obs
    if len({obs.policy_id for obs in observations}) > 1:
        raise ValueError("each arm must use a single policy_id")
    return out


def _pairs(
    incumbent: Sequence[TaskObservation], candidate: Sequence[TaskObservation], split: Split
) -> list[tuple[TaskObservation, TaskObservation]]:
    left, right = _index(incumbent, split), _index(candidate, split)
    if left.keys() != right.keys():
        # Counts only: a held-out key must not reach a log through this message.
        raise ValueError(
            f"arms are not matched one to one ({len(left.keys() ^ right.keys())} unmatched)"
        )
    return [(left[key], right[key]) for key in sorted(left)]


def _delta(incumbent: TaskObservation, candidate: TaskObservation) -> float:
    delta = candidate.score - incumbent.score
    # An unmeasured incumbent scores 0.0. That must never count as a candidate win.
    return min(0.0, delta) if incumbent.error else delta


class _TaskMean(NamedTuple):
    pack: str
    incumbent: float
    candidate: float
    delta: float


def _task_means(pairs: Sequence[tuple[TaskObservation, TaskObservation]]) -> list[_TaskMean]:
    """Average the seeds of each task. Repeats of one task are not independent evidence."""
    groups: dict[tuple[str, str], list[tuple[TaskObservation, TaskObservation]]] = defaultdict(list)
    for pair in pairs:
        groups[pair[0].pack, pair[0].task_id].append(pair)
    out: list[_TaskMean] = []
    for (pack, _), group in sorted(groups.items()):
        delta = fmean(_delta(a, b) for a, b in group)
        out.append(
            _TaskMean(
                pack,
                fmean(a.score for a, _ in group),
                fmean(b.score for _, b in group),
                # Seeds that cancel out must not leave a rounding residue that counts as nonzero.
                0.0 if abs(delta) <= _EPS else delta,
            )
        )
    return out


def _pack_summaries(tasks: Sequence[_TaskMean]) -> tuple[PackDeltaSummary, ...]:
    groups: dict[str, list[_TaskMean]] = defaultdict(list)
    for task in tasks:
        groups[task.pack].append(task)
    return tuple(
        PackDeltaSummary(
            pack=pack,
            n_pairs=len(group),
            incumbent_mean=fmean(t.incumbent for t in group),
            candidate_mean=fmean(t.candidate for t in group),
            mean_delta=fmean(t.delta for t in group),
        )
        for pack, group in sorted(groups.items())
    )


def _error_rate(observations: Sequence[TaskObservation]) -> float:
    return sum(bool(o.error) for o in observations) / len(observations) if observations else 0.0


def evaluate_train_gate(
    incumbent_obs: Sequence[TaskObservation],
    candidate_obs: Sequence[TaskObservation],
    config: RSIGateConfig,
) -> PairedGateResult:
    """Paired train comparison. Malformed or unmatched evidence raises ``ValueError``."""
    tasks = _task_means(_pairs(incumbent_obs, candidate_obs, "train"))
    incumbent_policy_id = incumbent_obs[0].policy_id if incumbent_obs else ""
    candidate_policy_id = candidate_obs[0].policy_id if candidate_obs else ""
    if incumbent_obs and not validate_distinct_policies(incumbent_policy_id, candidate_policy_id):
        raise ValueError("incumbent and candidate must use distinct policy_id")
    deltas = [task.delta for task in tasks]
    mean_delta = fmean(deltas) if deltas else 0.0
    nonzero = sum(d != 0.0 for d in deltas)
    p_value = paired_randomization_test(
        deltas, seed=config.randomization_seed, samples=config.randomization_samples
    )
    packs = _pack_summaries(tasks)
    incumbent_errors, candidate_errors = _error_rate(incumbent_obs), _error_rate(candidate_obs)

    raw_verdict, reasons = decide_train_gate(
        n_pairs=len(tasks),
        nonzero_pairs=nonzero,
        min_pairs=config.min_pairs,
        min_nonzero_pairs=config.min_nonzero_pairs,
        mean_delta=mean_delta,
        min_mean_delta=config.min_mean_delta,
        p_value=p_value,
        alpha=config.alpha,
        candidate_error_rate=candidate_errors,
        incumbent_error_rate=incumbent_errors,
        max_error_rate=config.max_candidate_error_rate,
        pack_deltas=[(p.pack, p.mean_delta) for p in packs],
        max_pack_regression=config.max_pack_regression,
        eps=_EPS,
    )
    verdict = cast(TrainVerdict, raw_verdict)
    return PairedGateResult(
        verdict=verdict,
        reasons=reasons,
        incumbent_policy_id=incumbent_policy_id,
        candidate_policy_id=candidate_policy_id,
        n_pairs=len(tasks),
        nonzero_pairs=nonzero,
        mean_delta=mean_delta,
        p_value=p_value,
        alpha=config.alpha,
        incumbent_error_rate=incumbent_errors,
        candidate_error_rate=candidate_errors,
        packs=packs,
    )


def evaluate_holdout_gate(
    incumbent_obs: Sequence[TaskObservation],
    candidate_obs: Sequence[TaskObservation],
    config: RSIGateConfig,
) -> HoldoutGateResult:
    """Non-regression check on held-out packs. Returns per-pack aggregates only.

    Any incumbent error fails the gate, because an unmeasured incumbent could
    hide a regression.
    """
    if not incumbent_obs or not candidate_obs:
        raise ValueError("holdout observations must be non-empty")
    tasks = _task_means(_pairs(incumbent_obs, candidate_obs, "held_out"))
    incumbent_policy_id = incumbent_obs[0].policy_id
    candidate_policy_id = candidate_obs[0].policy_id
    if not validate_distinct_policies(incumbent_policy_id, candidate_policy_id):
        raise ValueError("incumbent and candidate must use distinct policy_id")
    packs = _pack_summaries(tasks)
    incumbent_errors, candidate_errors = _error_rate(incumbent_obs), _error_rate(candidate_obs)
    verdict = cast(
        HoldoutVerdict,
        decide_holdout_gate(
            incumbent_error_rate=incumbent_errors,
            candidate_error_rate=candidate_errors,
            max_candidate_error_rate=config.max_candidate_error_rate,
            pack_deltas=[p.mean_delta for p in packs],
            max_holdout_regression=config.max_holdout_regression,
            eps=_EPS,
        ),
    )
    return HoldoutGateResult(
        verdict=verdict,
        incumbent_policy_id=incumbent_policy_id,
        candidate_policy_id=candidate_policy_id,
        n_pairs=len(tasks),
        incumbent_error_rate=incumbent_errors,
        candidate_error_rate=candidate_errors,
        packs=packs,
    )


# ---------------------------------------------------------------------------
# Proposer
# ---------------------------------------------------------------------------

_PROPOSER_SYSTEM: Final[str] = """You improve the harness policy of a coding agent.
The agent solves Python optimization tasks (score rises with log speedup) and bug tickets
(pass or fail). Every extra turn and every dollar lowers the score. A candidate policy is
compared with the incumbent on the same tasks and must win by a statistically significant
margin without making any task pack worse. Unseen tasks are checked afterwards.

Propose general changes to how the agent works. Never write task-specific answers.
Do not repeat a policy from the archive. Prefer one or two lever changes per candidate, so
that a result can be attributed to them. Make the candidates different from each other.

Constraints: refinement_turns > 0 requires continue_after_pass=true. When
escalate_model_on_stall=true, escalation_turn must be <= max_turns. system_strategy is at
most 2000 characters. Refinement turns apply only to tasks with a continuous score.
Some model routes ignore temperature, and reasoning_effort "none" means the route default,
so prefer the other levers unless the archive shows that these two have an effect.

Reply with JSON only:
{"candidates": [{"name": "short-name", "patch": {"<field>": <value>}}]}"""


def _task_evidence(observations: Sequence[TaskObservation], limit: int) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[TaskObservation]] = defaultdict(list)
    for obs in observations:
        groups[obs.pack, obs.task_id].append(obs)
    pack_mean = {
        pack: fmean(o.score for o in observations if o.pack == pack)
        for pack in {o.pack for o in observations}
    }

    def priority(item: tuple[tuple[str, str], list[TaskObservation]]) -> tuple[float, str, str]:
        (pack, task_id), group = item
        scores = [o.score for o in group]
        # Low relative to the pack, or unstable across seeds.
        return (fmean(scores) - pack_mean[pack] - math.sqrt(pvariance(scores)), pack, task_id)

    rows: list[dict[str, object]] = []
    for (pack, task_id), group in sorted(groups.items(), key=priority)[:limit]:
        speedups = [o.speedup for o in group if o.speedup is not None]
        rows.append(
            {
                "pack": pack,
                "task": task_id,
                "runs": len(group),
                "failures": sum(not o.passed and not o.error for o in group),
                "infrastructure_errors": sum(bool(o.error) for o in group),
                "mean_score": round(fmean(o.score for o in group), 4),
                "score_stdev": round(math.sqrt(pvariance([o.score for o in group])), 4),
                "mean_speedup": round(fmean(speedups), 3) if speedups else None,
                "mean_turns": round(fmean(o.turns for o in group), 2),
                "mean_cost_usd": round(fmean(o.cost_usd for o in group), 5),
            }
        )
    return rows


def _archive_row(record: RSIGenerationRecord, incumbent: HarnessPolicy) -> dict[str, object]:
    current = incumbent.model_dump(mode="json")
    gate = record.train_gate
    return {
        "generation": record.generation,
        "name": record.name,
        "differs_from_incumbent": {
            key: value
            for key, value in record.candidate_policy.model_dump(mode="json").items()
            if value != current[key]
        },
        "train_verdict": gate.verdict,
        "train_mean_delta": round(gate.mean_delta, 4),
        "train_p_value": round(gate.p_value, 4),
        "train_pack_deltas": {p.pack: round(p.mean_delta, 4) for p in gate.packs},
        "holdout_verdict": visible_result(record.holdout_gate is not None, record.holdout_verdict),
        "promoted": record.promoted,
    }


def build_proposer_messages(
    incumbent: HarnessPolicy,
    archive: Sequence[RSIGenerationRecord],
    train_observations: Sequence[TaskObservation],
    num_candidates: int = 2,
) -> list[dict[str, object]]:
    """Build the proposer prompt from train evidence and the archive.

    Raises ``ValueError`` on any observation outside the train split. Held-out
    evidence appears only as each archive record's PASS, FAIL or NOT_RUN.
    """
    if not admit_proposer_splits(obs.split for obs in train_observations):
        raise ValueError("proposer may only see train observations")
    if num_candidates < 1:
        raise ValueError("num_candidates must be positive")
    schema = HarnessPolicy.model_json_schema()["properties"]
    schema.pop("schema_version", None)
    wins = [r for r in archive if r.promoted][-8:]
    dead_ends = [r for r in archive if not r.promoted][-16:]
    context = {
        "policy_fields": schema,
        "incumbent": incumbent.model_dump(mode="json"),
        "weakest_or_most_variable_train_tasks": _task_evidence(train_observations, 12),
        "promoted_before": [_archive_row(r, incumbent) for r in wins],
        "dead_ends": [_archive_row(r, incumbent) for r in dead_ends],
    }
    return [
        {"role": "system", "content": _PROPOSER_SYSTEM},
        {
            "role": "user",
            "content": json.dumps(context, indent=1, sort_keys=True, allow_nan=False)
            + f"\n\nPropose exactly {num_candidates} candidate(s).",
        },
    ]


_FENCE = re.compile(r"```[A-Za-z]*[ \t]*\r?\n(.*?)```", re.DOTALL)


def _proposal_items(raw_text: str) -> list[object]:
    text = raw_text[:_MAX_PROPOSAL_CHARS]
    sources: list[str] = [text, *_FENCE.findall(text)]
    for opening, closing in ("{}", "[]"):
        start, end = text.find(opening), text.rfind(closing)
        if 0 <= start < end:
            sources.append(text[start : end + 1])
    for source in sources:
        try:
            parsed = loads_strict_json(source.strip())
        except ValueError:
            continue
        if isinstance(parsed, dict):
            obj = cast(dict[str, object], parsed)
            parsed = obj.get("candidates", [obj] if "patch" in obj else None)
        if isinstance(parsed, list):
            return cast(list[object], parsed)
    return []


def parse_candidate_proposals(
    raw_text: str,
    incumbent: HarnessPolicy,
    seen_policy_ids: set[str],
    *,
    max_candidates: int = 3,
) -> list[tuple[str, HarnessPolicy]]:
    """Return valid new ``(name, policy)`` candidates. Bad entries are skipped."""
    seen = {*seen_policy_ids, incumbent.policy_id}
    out: list[tuple[str, HarnessPolicy]] = []
    for index, item in enumerate(_proposal_items(raw_text)):
        if len(out) >= max_candidates:
            break
        if not isinstance(item, dict):
            continue
        entry = cast(dict[str, object], item)
        patch = entry.get("patch")
        if not isinstance(patch, dict) or not patch:
            continue
        try:
            policy = HarnessPolicy.model_validate(
                {**incumbent.model_dump(), **cast(dict[str, object], patch)}, strict=True
            )
            policy_id = policy.policy_id
        except (ValidationError, ValueError):
            continue
        if policy_id in seen:
            continue
        seen.add(policy_id)
        raw_name = entry.get("name")
        name = re.sub(r"[^A-Za-z0-9 ._-]+", "-", raw_name) if isinstance(raw_name, str) else ""
        out.append((name.strip()[:80] or f"candidate-{index + 1}", policy))
    return out


# ---------------------------------------------------------------------------
# Archive
# ---------------------------------------------------------------------------


def append_line(path: Path, line: str) -> None:
    """Durably append one line, dropping a torn last line left by a crash. Refuses symlinks."""
    refuse_symlinks(path)
    flags = os.O_RDWR | os.O_CREAT | os.O_APPEND
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "r+b", buffering=0) as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError(f"path is not a regular file: {path}")
        size = handle.seek(0, os.SEEK_END)
        if size:
            handle.seek(size - 1)
            if handle.read(1) != b"\n":
                handle.seek(0)
                handle.truncate(handle.readall().rfind(b"\n") + 1)
        view = memoryview((line + "\n").encode("utf-8"))
        while view:
            view = view[handle.write(view) :]
        os.fsync(handle.fileno())
    if not size:
        fsync_dir(path.parent)


class _PendingPromotion(_Strict):
    """Written before a promotion changes anything, removed after its last step."""

    schema_version: Literal["swarmlab.harness-rsi-pending.v1"] = "swarmlab.harness-rsi-pending.v1"
    record: RSIGenerationRecord
    live_policy_out: str | None


def _backup(path: Path) -> Path:
    return path.with_name(path.name + ".bak")


def _json_line(model: BaseModel) -> str:
    # ASCII only: U+0085, U+2028 and U+2029 are line breaks to some readers.
    return json.dumps(model.model_dump(mode="json"), ensure_ascii=True, allow_nan=False)


class RSIArchive:
    """Append-only generation log plus the current incumbent. One writer at a time."""

    def __init__(
        self,
        state_dir: Path | str,
        *,
        config: RSIGateConfig | None = None,
        live_policy_out: Path | str | None = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.config = config or RSIGateConfig()
        self.archive_path = self.state_dir / "archive.jsonl"
        self.incumbent_path = self.state_dir / "incumbent.json"
        self.pending_path = self.state_dir / "pending-promotion.json"
        self.live_policy_out = None if live_policy_out is None else Path(live_policy_out).absolute()
        refuse_symlinks(self.state_dir)
        if self.live_policy_out is not None:
            refuse_symlinks(self.live_policy_out)
            live = self.live_policy_out.resolve()
            managed = {(self.state_dir / name).resolve() for name in MANAGED_FILES}
            state = self.state_dir.resolve()
            if managed & {live, _backup(live), *live.parents} or {live, _backup(live)} & {
                state,
                *state.parents,
            }:
                raise ValueError("live_policy_out must not be an archive file or its backup")
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def initialize_incumbent(self, default: HarnessPolicy) -> HarnessPolicy:
        """Return the stored incumbent, or store ``default``.

        Finishes a promotion that a crash interrupted. Otherwise it never touches
        the live policy. The caller must hold the state directory's lock.
        """
        refuse_symlinks(self.incumbent_path)
        self._finish_pending()
        if self.incumbent_path.exists():
            return load_harness_policy(self.incumbent_path)
        save_harness_policy_atomic(self.incumbent_path, default)
        return default

    def load_incumbent(self) -> HarnessPolicy:
        return load_harness_policy(self.incumbent_path)

    def _raw(self) -> bytes | None:
        """The exact archive bytes. ``None`` means that the archive is absent."""
        try:
            return read_regular_file(self.archive_path, max_bytes=_MAX_ARCHIVE_BYTES)
        except FileNotFoundError:
            return None

    def _complete(self) -> bytes:
        raw = self._raw() or b""
        # A crash can leave a last line without a newline. It was never acknowledged.
        return raw[: raw.rfind(b"\n") + 1]

    def _lines(self) -> Iterator[str]:
        # Only b"\n" ends a record. str.splitlines would also split inside a policy text.
        for line in self._complete().split(b"\n")[:-1]:
            yield line.decode("utf-8")

    def records(self) -> list[RSIGenerationRecord]:
        """Load every complete record. A corrupt complete line raises ``ValueError``."""
        out: list[RSIGenerationRecord] = []
        for line in self._lines():
            loads_strict_json(line)
            out.append(RSIGenerationRecord.model_validate_json(line, strict=True))
        return out

    def append(self, record: RSIGenerationRecord) -> None:
        append_line(self.archive_path, _json_line(record))

    def seen_policy_ids(self) -> set[str]:
        seen = {self.load_incumbent().policy_id}
        for record in self.records():
            seen |= {record.incumbent_policy_id, record.candidate_policy_id}
        return seen

    def policy_rights(self, policy: HarnessPolicy) -> RightsClass:
        """Rights of a stored policy, from the archive records with its ID or strategy text.

        Only the built-in default is known to be free of model output.
        """
        text = policy.system_strategy.strip()
        found: list[RightsClass] = [
            record.policy_rights_class
            for record in self.records()
            if record.candidate_policy_id == policy.policy_id
            or (text and record.candidate_policy.system_strategy.strip() == text)
        ]
        if not found and policy == DEFAULT_HARNESS_POLICY:
            return "open_weight_oss"
        return merge_rights(found)

    def proposal_rights(self, incumbent: HarnessPolicy, proposer: RightsClass) -> RightsClass:
        """Rights of a new proposal: the proposer plus every archived proposal.

        An open proposer that has read a closed model's strategy or name may repeat it.
        """
        shown: list[RightsClass] = [record.policy_rights_class for record in self.records()]
        return merge_rights([proposer, self.policy_rights(incumbent), *shown])

    def _policy_paths(self) -> list[Path]:
        live = self.live_policy_out
        return [self.incumbent_path] if live is None else [self.incumbent_path, live]

    def _live_name(self) -> str | None:
        return None if self.live_policy_out is None else str(self.live_policy_out)

    def _require_passing_gates(self, record: RSIGenerationRecord) -> None:
        err = admit_harness_promotion(
            train_verdict=record.train_gate.verdict,
            holdout_verdict=None if record.holdout_gate is None else record.holdout_gate.verdict,
            require_holdout=self.config.require_holdout,
            record_incumbent_id=record.incumbent_policy_id,
            current_incumbent_id=record.incumbent_policy_id,
            candidate_policy_id=record.candidate_policy_id,
            has_pending=False,
        )
        if err is not None:
            raise ValueError(err)

    def promote_incumbent(self, record: RSIGenerationRecord) -> RSIGenerationRecord:
        """Archive ``record`` as promoted, then replace the incumbent and the live policy.

        Raises ``ValueError`` unless the gates pass. The archive line is durable
        before any policy changes. On failure every policy file, every ``.bak`` and
        the archive go back to their previous bytes. If that also fails, or the
        process dies, the pending file stays and the next start finishes the promotion.
        """
        record = RSIGenerationRecord.model_validate(record.model_dump(), strict=True)
        refuse_symlinks(self.pending_path)
        err = admit_harness_promotion(
            train_verdict=record.train_gate.verdict,
            holdout_verdict=None if record.holdout_gate is None else record.holdout_gate.verdict,
            require_holdout=self.config.require_holdout,
            record_incumbent_id=record.incumbent_policy_id,
            current_incumbent_id=self.load_incumbent().policy_id,
            candidate_policy_id=record.candidate_policy_id,
            has_pending=self.pending_path.exists(),
        )
        if err is not None:
            raise ValueError(err)
        record = record.model_copy(update={"promoted": True})
        policies = snapshot_files(
            path for policy in self._policy_paths() for path in (policy, _backup(policy))
        )
        archive_raw = self._raw()
        try:
            pending = _PendingPromotion(record=record, live_policy_out=self._live_name())
            write_file_atomic(self.pending_path, _json_line(pending).encode())
            self._apply(record)
        except BaseException as exc:
            try:
                restore_files(policies)
                self._restore_archive(archive_raw)
                self._clear_pending()
            except (OSError, ValueError) as failed:
                exc.add_note(f"rollback is incomplete, the next start will finish: {failed}")
            raise
        return record

    def _apply(self, record: RSIGenerationRecord) -> None:
        """Every step is skipped when it is already done, so a restart can repeat this."""
        if record not in self.records():
            self.append(record)
        for path in self._policy_paths():
            save_harness_policy_atomic(path, record.candidate_policy)
        self._clear_pending()

    def _finish_pending(self) -> None:
        try:
            raw = read_regular_file(self.pending_path, max_bytes=_MAX_PENDING_BYTES)
        except FileNotFoundError:
            return
        text = raw.decode("utf-8")
        loads_strict_json(text)
        pending = _PendingPromotion.model_validate_json(text, strict=True)
        record = pending.record
        self._require_passing_gates(record)
        if pending.live_policy_out != self._live_name():
            raise ValueError(
                "an unfinished promotion used another live policy path: "
                f"{pending.live_policy_out or 'none'}"
            )
        if self.load_incumbent().policy_id not in (
            record.incumbent_policy_id,
            record.candidate_policy_id,
        ):
            raise ValueError("an unfinished promotion does not match the incumbent")
        self._apply(record)

    def _clear_pending(self) -> None:
        self.pending_path.unlink(missing_ok=True)
        fsync_dir(self.state_dir)

    def _restore_archive(self, original: bytes | None) -> None:
        """Put the archive back to its bytes from before a failed promotion.

        Complete lines are never rewritten. Only what follows them can differ: the
        failed promotion's line, or a torn last line that the append dropped.
        """
        refuse_symlinks(self.archive_path)
        if original is None:
            self.archive_path.unlink(missing_ok=True)
            fsync_dir(self.state_dir)
            return
        clean = original.rfind(b"\n") + 1
        with self.archive_path.open("r+b") as handle:
            if handle.seek(0, os.SEEK_END) < clean:
                raise ValueError(f"archive lost complete lines: {self.archive_path}")
            handle.truncate(clean)
            handle.seek(clean)
            handle.write(original[clean:])
            handle.flush()
            os.fsync(handle.fileno())
