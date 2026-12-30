"""Paired fleet experiments on operator-owned artifacts."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import shlex
import sqlite3
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing
from datetime import datetime
from hashlib import sha256
from importlib import import_module
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any, Literal, Self, cast

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from swarmlab.contracts import (
    UNTRACKED,
    Attempt,
    ProblemSpec,
    StreamCheck,
    VerificationReceipt,
    canonical_sha256,
    compute_attempt_id,
    compute_receipt_id,
    sha256_text,
)
from swarmlab.contracts.frontier import is_real_base
from swarmlab.contracts.ledger_import import file_view
from swarmlab.contracts.models import receipt_evidence_supported
from swarmlab.core.relay import SeedCandidate, can_promote_frontier, witnessed_median
from swarmlab.rsi import _bounded

type Row = dict[str, Any]
type Name = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")]
FLOORS = {"limited": 2, "replicated": 3, "verified_oracle": 4}
RESERVED = [
    "--problem",
    "--baseline-metric",
    "--ledger",
    "--journal-dir",
    "--status-path",
    "--telemetry-db",
    "--run-id",
    "--model",
    "--concurrency",
    "--episodes",
    "--daemon",
    "--max-turns",
    "--max-budget-usd",
    "--handoff",
    "--noise-floor-ratio",
    "--min-delta",
    "--min-witness-replicates",
    "--evidence-floor",
    "--board-db",
    "--board-scope",
    "--harness-profile",
    "--allow-same-node-witness",
    "--witness-futility-stop",
    "--no-witness-futility-stop",
]


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


Count = Annotated[int, Field(strict=True, ge=1, le=4096)]


def _coerce_finite_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("expected finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("number out of range") from exc
    if not math.isfinite(number):
        raise ValueError("expected finite number")
    return number


FiniteNumber = Annotated[float, BeforeValidator(_coerce_finite_float)]


class Pack(Config):
    name: Name
    problem: str = Field(min_length=1)
    baseline: FiniteNumber
    direction: Literal["minimize", "maximize"] = "minimize"
    noise_floor_ratio: FiniteNumber = Field(default=0.01, ge=0, lt=1)
    min_delta: FiniteNumber = Field(default=0, ge=0)
    min_witness_replicates: Count = 1
    evidence_floor: Literal["limited", "replicated", "verified_oracle"] = "verified_oracle"


class Arm(Config):
    name: Name
    model: str | None = None
    models: tuple[str, ...] = ()
    mix: dict[str, Annotated[int, Field(strict=True, gt=0, le=512)]] = Field(default_factory=dict)
    reasoning_effort: Name | None = None
    harness_profile: Name = "v1"
    k: int = Field(strict=True, default=1, ge=1, le=512, alias="K")
    max_turns: Count = 24
    handoff: Literal["code", "code+notes", "code+summary", "none"] = "code"
    board: bool = False
    extra_args: tuple[str, ...] = ()

    def rotation(self, seed: int) -> list[str]:
        if max(len(self.models), sum(self.mix.values())) > 512:
            raise ValueError("model rotation limit")
        models = list(self.models) or (
            [self.model]
            if self.model
            else [m for m, n in sorted(self.mix.items()) for _ in range(n)]
        )
        if sum(map(bool, (self.model, self.models, self.mix))) != 1 or any(
            not m or m.startswith("-") for m in models
        ):
            raise ValueError("choose exactly one of model, models or mix")
        if self.reasoning_effort and not all("{effort}" in m for m in models):
            raise ValueError("reasoning_effort requires router model aliases containing {effort}")
        random.Random(seed).shuffle(models)
        return [m.replace("{effort}", self.reasoning_effort or "default") for m in models]


class Spec(Config):
    arms: tuple[Arm, ...] = Field(min_length=2)
    packs: tuple[Pack, ...] = Field(min_length=1)
    holdout_packs: tuple[Name, ...] = ()
    pools_per_arm: Count = 8
    seeds: tuple[Annotated[int, Field(strict=True)], ...] | None = None
    alpha: FiniteNumber = Field(default=0.05, gt=0, lt=1)
    min_nonzero_pairs: Count = 5
    budget_per_arm_equiv_usd: FiniteNumber = Field(gt=0)
    extra_args: tuple[str, ...] = ()

    @property
    def paired_seeds(self) -> tuple[int, ...]:
        return self.seeds if self.seeds is not None else tuple(range(self.pools_per_arm))

    @model_validator(mode="after")
    def matched(self) -> Self:
        if len(self.arms) * len(self.packs) * self.pools_per_arm > 4096:
            raise ValueError("job limit")
        if (
            len(set(self.paired_seeds)) != self.pools_per_arm
            or len(self.paired_seeds) != self.pools_per_arm
        ):
            raise ValueError("one distinct seed per pool required")
        if len({a.name for a in self.arms}) != len(self.arms):
            raise ValueError("duplicate arm")
        names = {p.name for p in self.packs}
        if len(names) != len(self.packs) or names.intersection(self.holdout_packs):
            raise ValueError("duplicate or held-out pack")
        if any(p.baseline == 0 for p in self.packs):
            raise ValueError("relative improvement requires a nonzero baseline")
        for arm in self.arms:
            arm.rotation(0)
            for arg in self.extra_args + arm.extra_args:
                if arg.startswith("--") and any(
                    flag.startswith(arg.partition("=")[0]) for flag in RESERVED
                ):
                    raise ValueError("planner owns option")
        return self


class Job(Config):
    run_id: str
    arm: str
    pack: str
    seed: int = Field(strict=True)
    budget: float = Field(strict=True, gt=0)
    directory: Path
    models: tuple[str, ...]
    argv: tuple[str, ...] = Field(repr=False, exclude=True)

    @property
    def identity(self) -> Row:
        return self.model_dump(mode="json", exclude={"directory", "models"})

    @property
    def manifest(self) -> Path:
        return self.directory.parent / "attempts" / f"{self.run_id}.jsonl"


def plan(spec: Spec, root: Path) -> list[Job]:
    root = root.resolve(strict=root.is_symlink())
    jobs: list[Job] = []
    cap = spec.budget_per_arm_equiv_usd / (len(spec.packs) * spec.pools_per_arm)
    for i, seed in enumerate(spec.paired_seeds):
        for j, p in enumerate(spec.packs):
            offset = (i + j) % len(spec.arms)
            for a in spec.arms[offset:] + spec.arms[:offset]:
                identity = json.dumps(
                    [p.model_dump(), a.model_dump(), seed, cap, spec.extra_args], sort_keys=True
                )
                rid = "pool-" + sha256(identity.encode()).hexdigest()[:24]
                d = root / rid
                args = [
                    sys.executable,
                    "-B",
                    "-m",
                    "swarmlab.cluster.fleet_runner",
                    *spec.extra_args,
                    *a.extra_args,
                    "--problem",
                    p.problem,
                    "--run-id",
                    rid,
                    "--ledger",
                    str(d / "ledger"),
                    "--status-path",
                    str(d / "status.json"),
                    "--telemetry-db",
                    str(d / "telemetry.sqlite"),
                    "--journal-dir",
                    str(d / "journals"),
                    "--concurrency",
                    str(a.k),
                    "--episodes",
                    str(a.k),
                    "--handoff",
                    a.handoff,
                    "--max-turns",
                    str(a.max_turns),
                    "--max-budget-usd",
                    str(cap),
                    "--noise-floor-ratio",
                    str(p.noise_floor_ratio),
                    "--min-delta",
                    str(p.min_delta),
                    "--min-witness-replicates",
                    str(p.min_witness_replicates),
                    "--evidence-floor",
                    p.evidence_floor,
                    # A solve needs a full quorum, even one that cannot promote.
                    "--no-witness-futility-stop",
                ]
                models = a.rotation(seed)
                for m in models:
                    args.extend(["--model", m])
                if a.board:
                    args.extend(
                        ["--board-db", str(d / "board.sqlite"), "--board-scope", "shared_notes"]
                    )
                if a.harness_profile != "v1":
                    args.extend(["--harness-profile", a.harness_profile])
                jobs.append(
                    Job(
                        run_id=rid,
                        arm=a.name,
                        pack=p.name,
                        seed=seed,
                        budget=cap,
                        directory=d,
                        models=tuple(models),
                        argv=tuple(args),
                    )
                )
    return jobs


class InvalidPool(ValueError):
    """Safe, operator-facing reason for excluding a planned observation."""


ARTIFACT_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    OverflowError,
    sqlite3.Error,
)


def _safe(path: Path) -> Path:
    # Operator-owned, quiescent tree. Reject even dangling links before opening.
    if any(part.is_symlink() for part in (*reversed(path.parents), path)):
        raise InvalidPool("symlink in artifact path")
    return path


MAX_FILE = 16 << 20
MAX_LOG = 64 << 20
MAX_LINE = 1 << 20
# Per-pool retained telemetry, independent of the shared router scan budget.
MAX_ROWS = 500_000
MAX_ROUTER_LINES = 1_000_000
MAX_ROUTER_BYTES = 256 << 20
MAX_ENTRIES = 4096


def _files(directory: Path) -> Iterator[Path]:
    try:
        entries = os.scandir(_safe(directory))
    except FileNotFoundError:
        return
    with entries:
        for index, entry in enumerate(entries):
            if index >= MAX_ENTRIES:
                raise InvalidPool("directory entry limit")
            if entry.name.endswith(".json"):
                yield _safe(Path(entry.path))


def _artifact(path: Path) -> bytes:
    raw = _bounded.read(_safe(path), MAX_FILE)
    _bounded.loads(raw)
    return raw


def _object(raw: bytes | str) -> Row:
    value = _bounded.loads(raw)
    if type(value) is not dict:
        raise InvalidPool("expected JSON object")
    return cast(Row, value)


def _json(path: Path) -> Row:
    return _object(_bounded.read(_safe(path), MAX_FILE))


def _router_lines(path: Path) -> Iterator[Row]:
    fd = os.open(_safe(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with _bounded.regular(fd, "rb", max_bytes=MAX_ROUTER_BYTES) as stream:
        total = 0
        for index in range(MAX_ROUTER_LINES + 1):
            line = stream.readline(MAX_LINE + 1)
            if not line:
                return
            total += len(line)
            if index >= MAX_ROUTER_LINES or total > MAX_ROUTER_BYTES or len(line) > MAX_LINE:
                raise InvalidPool("router scan limit")
            if not line.strip():
                continue
            yield _object(line)


def _lines(path: Path, *, sealed: bool = False) -> Iterator[Row]:
    if not sealed:
        yield from _router_lines(path)
        return
    with io.BytesIO(_bounded.read(_safe(path), MAX_LOG)) as stream:
        for index, line in enumerate(stream):
            if index >= MAX_ROWS or len(line) > MAX_LINE or (sealed and not line.endswith(b"\n")):
                raise InvalidPool("oversized or truncated log")
            yield _object(line)


def pool_events(job: Job) -> Iterator[Row]:
    """What was recorded, whole or not. Accounting reads this, evidence ``closed_events``."""
    d = job.directory
    exported = _safe(d / "events.jsonl")
    # Only read closed coordinator databases, never follow journal sidecars.
    db_path = _safe(d / "telemetry.sqlite")
    # An export can be older than the database, so it only counts without one.
    if exported.exists() and not db_path.exists():
        yield from _lines(exported, sealed=True)
        return
    if any(
        _safe(d / f"telemetry.sqlite-{suffix}").exists() for suffix in ("wal", "shm", "journal")
    ):
        raise InvalidPool("uncheckpointed telemetry")
    image = bytearray(_bounded.read(db_path, 256 << 20))
    # deserialize requires rollback-journal mode even for a checkpointed WAL image.
    if image.startswith(b"SQLite format 3\0") and bytes(image[18:20]) == b"\2\2":
        image[18:20] = b"\1\1"
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(image)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_LINE)
        ticks = iter(range(10000))
        db.set_progress_handler(lambda: next(ticks, None) is None, 1000)
        total = 0
        for index, (line, digest) in enumerate(
            db.execute(
                "SELECT event_json,event_sha256 FROM events ORDER BY seq LIMIT ?", (MAX_ROWS + 1,)
            )
        ):
            if type(line) is not str:
                raise InvalidPool("invalid event encoding")
            total += len(line.encode())
            if index >= MAX_ROWS or total > MAX_LOG:
                raise InvalidPool("telemetry limit")
            event = _object(line)
            if event["event_sha256"] != digest:
                raise InvalidPool("telemetry digest mismatch")
            yield event


def closed_events(job: Job) -> Iterator[Row]:
    """The same events, all of this job. Raises at the end unless they are a whole recording."""
    check = StreamCheck()
    for event in pool_events(job):
        if event.get("run_id") != job.run_id:
            raise InvalidPool("mixed or corrupt telemetry")
        check.add(event.get("seq"), event["kind"], event["payload"])
        yield event
    if fault := check.fault():
        raise InvalidPool(fault)


def gap_tracked(job: Job) -> bool:
    """Whether a runner that leaves gaps recorded the pool. False if that cannot be shown."""
    check = StreamCheck()
    try:
        for event in pool_events(job):
            if event["run_id"] != job.run_id:
                return False
            check.add(event.get("seq"), event["kind"], event["payload"])
    except ARTIFACT_ERRORS:
        return False
    return check.tracked


def _telemetry(job: Job, n: int) -> tuple[Row, dict[str, Row]]:
    starts: dict[str, int] = {}
    rollouts: dict[str, str] = {}
    verdicts: dict[str, Row] = {}
    submitted: set[str] = set()
    turns = seconds = deleted = 0
    warnings: list[str] = []
    for event in closed_events(job):
        if event.pop("event_sha256") != canonical_sha256(event) or event["run_id"] != job.run_id:
            raise InvalidPool("mixed or corrupt telemetry")
        kind = event["kind"]
        if kind not in ("vm.lifecycle", "llm.turn", "oracle.verdict"):
            continue
        data = event["payload"]
        rollout = data["rollout_id"]
        match = re.fullmatch(rf"{job.run_id}-[0-9a-f]{{8}}-([0-9]{{6,}})", rollout)
        model = event["model_id"]
        if (
            not match
            or model != job.models[int(match[1]) % len(job.models)]
            or event["vm_id"] != rollout + "-vm"
            or data["problem_id"] != job.pack
        ):
            raise InvalidPool("rollout binding mismatch")
        rollouts[rollout] = model
        if kind == "vm.lifecycle" and data["phase"] == "started":
            if rollout in starts:
                raise InvalidPool("duplicate rollout")
            starts[rollout] = event["ts_ms"]
        elif kind == "vm.lifecycle" and data["phase"] == "deleted":
            if rollout not in starts:
                continue
            deleted += 1
            duration = event["ts_ms"] - starts.pop(rollout)
            if duration < 0:
                raise InvalidPool("negative VM duration")
            seconds += duration
        elif kind == "llm.turn":
            turns += 1
        elif kind == "oracle.verdict":
            aid = data["attempt_id"]
            if aid in verdicts or rollout in submitted:
                raise InvalidPool("duplicate submission")
            submitted.add(rollout)
            verdicts[aid] = dict(data, model=model)
    if starts or deleted != n or len(rollouts) != n:
        warnings.append(
            f"VM lifecycle: {deleted=} episodes={n} rollouts={len(rollouts)} unmatched_starts={len(starts)}"
        )
    return dict(
        rollouts=rollouts, turns=turns, vm_seconds=seconds / 1000, warnings=warnings
    ), verdicts


def _problem(raw: Row, p: Pack, *, fallback: float | None = None) -> str:
    problem = ProblemSpec.model_validate(raw)
    if (
        problem.problem_id != p.name
        or problem.verifier.direction != p.direction
        or (problem.baseline_metric if problem.baseline_metric is not None else fallback)
        != p.baseline
    ):
        raise InvalidPool("pack id, direction or baseline mismatch")
    return canonical_sha256(problem.model_dump(mode="json"))


type Pins = Mapping[str, str] | tuple[str, ...]


def _witness_pins(argv: Sequence[str]) -> Pins | None:
    """The Witness keys that the planned fleet command trusts, or None if it pins none."""
    # Like fleet, accept a unique prefix. A command that fleet refused left no evidence.
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--witness-pubkey", action="append", default=[])
    try:
        values: list[str] = parser.parse_known_args(argv)[0].witness_pubkey
    except argparse.ArgumentError as exc:
        raise InvalidPool("invalid Witness key pin") from exc
    hosts = dict(value.split("=", 1) for value in values if "=" in value)
    if hosts and len(hosts) != len(values):
        raise InvalidPool("invalid Witness key pin")
    return hosts or tuple(values) or None


def _frontier(
    root: Path,
    p: Pack,
    digest: str,
    verdicts: dict[str, Row],
    *,
    fallback: float | None = None,
    pins: Pins | None = None,
) -> Row:
    # No submission means fleet may not have created a ledger at all.
    pack_path = _safe(root / "problems" / f"{p.name}.json")
    problem = _json(pack_path) if verdicts or pack_path.exists() else None
    if problem is not None and _problem(problem, p, fallback=fallback) != digest:
        raise InvalidPool("ledger problem mismatch")
    attempts: dict[str, Attempt] = {}
    for path in _files(root / "attempts"):
        a = Attempt.model_validate_json(_artifact(path))
        if (
            not problem
            or a.problem_id != p.name
            or a.base_sha != problem["base_sha"]
            or a.attempt_id != path.stem
            or compute_attempt_id(a) != a.attempt_id
            or a.attempt_id not in verdicts
            or a.model.model_name != verdicts[a.attempt_id]["model"]
        ):
            raise InvalidPool("attempt binding mismatch")
        attempts[a.attempt_id] = a
    receipts: dict[str, VerificationReceipt] = {}
    for path in _files(root / "receipts"):
        r = VerificationReceipt.model_validate_json(_artifact(path))
        if (
            r.problem_id != p.name
            or r.attempt_id not in attempts
            or r.receipt_id != path.stem
            or compute_receipt_id(r) != r.receipt_id
        ):
            raise InvalidPool("receipt binding mismatch")
        receipts[r.receipt_id] = r
    transcripts: dict[str, Row] = {}
    for path in _files(root / "transcripts"):
        t = _json(path)
        aid = t["attempt_id"]
        if (
            aid in transcripts
            or t["problem_id"] != p.name
            or t["trajectory_id"] != path.stem
            or t["schema"] != "swarmlab.live-transcript.v2"
        ):
            raise InvalidPool("transcript binding mismatch")
        transcripts[aid] = t
    if attempts.keys() != verdicts.keys() or transcripts.keys() != verdicts.keys():
        raise InvalidPool("missing coordinator evidence")
    relay = _safe(root / "relay" / f"{p.name}.json")
    batches: list[list[str]] = (
        _bounded.loads(_bounded.read(relay, MAX_FILE)) if verdicts or relay.exists() else []
    )
    if (
        type(batches) is not list
        or len(batches) > MAX_ENTRIES
        or any(type(batch) is not list or not batch for batch in batches)
        or sum(map(len, batches)) > MAX_ENTRIES
    ):
        raise InvalidPool("invalid relay batches")
    best = p.baseline
    command = sha256_text(shlex.join(problem["verifier"]["command"])) if problem else None
    minimize = p.direction == "minimize"
    solves = 0
    gains: list[Row] = []
    seen: set[str] = set()
    observed: dict[str, Row] = {}
    replay_ids: set[str] = set()
    for batch in batches:
        samples = [receipts[key] for key in batch]
        aid = samples[0].attempt_id
        v = verdicts[aid]
        t = transcripts[aid]
        selected = receipts[v["receipt_id"]]
        runs: list[Row] = t["transcript"]["witness_runs"]
        if (
            aid in observed
            or selected.receipt_id != t["receipt_id"]
            or selected not in samples
            or selected.verdict != v["verdict"]
            or selected.metric_value != v["metric_value"]
            or selected.security_acceptance != v["security_acceptance"]
            or selected.evidence_level != v["evidence_level"]
            or not (len(runs) == v["replicates"] == t["replicates"] == len(samples))
        ):
            raise InvalidPool("coordinator verdict mismatch")
        # Batch positions are observations, not distinct content hashes. The
        # live transcript records the actual Witness run for every position.
        for run, r in zip(runs, samples, strict=True):
            if (
                r.attempt_id != aid
                or run["receipt_id"] != r.receipt_id
                or run["metric"] != r.metric_value
            ):
                raise InvalidPool("replay outcome mismatch")
            wid = run["run_id"]
            if r.run_id not in (None, wid):
                raise InvalidPool("replay outcome mismatch")
            if wid is None and r.verdict != "pass":
                continue  # static rejection before a Witness RPC
            if not isinstance(wid, str) or not wid.strip() or wid in replay_ids:
                raise InvalidPool("missing or duplicate Witness run")
            replay_ids.add(wid)
        observed[aid] = dict(
            rollout_id=v["rollout_id"],
            receipt_ids=batch,
            witness_runs=[run["run_id"] for run in runs],
        )
        a = attempts[aid]
        patch = sha256_text(a.patch_diff)
        if len(samples) < p.min_witness_replicates or not all(
            r.verdict == "pass"
            and r.security_acceptance
            and r.sandbox_kind == "openswarm_firecracker"
            and r.evidence_level >= FLOORS[p.evidence_floor]
            and r.environment_digest == selected.environment_digest
            and r.replayed_from_base_sha == a.base_sha
            and is_real_base(a.base_sha)
            and r.metric_value is not None
            and math.isfinite(r.metric_value)
            # As in fleet: a stored level is only a claim, and a proof covers one patch.
            and r.patch_sha256 in (None, patch)
            and r.command_sha256 in (None, command)
            and receipt_evidence_supported(r, trusted_pubkeys=pins)
            for r in samples
        ):
            continue
        solves += 1
        if not a.patch_diff or a.patch_diff in seen:
            continue
        seen.add(a.patch_diff)
        # Match fleet's worse middle sample and publication order.
        values = [r.metric_value for r in samples if r.metric_value is not None]
        value = witnessed_median(values, minimize=minimize)
        candidate = SeedCandidate(
            aid,
            p.name,
            a.base_sha,
            a.patch_diff,
            value,
            True,
            True,
            min(r.evidence_level for r in samples),
            len(runs),
        )
        if can_promote_frontier(
            candidate,
            best,
            minimize=minimize,
            min_delta=p.min_delta,
            noise_floor_ratio=p.noise_floor_ratio,
            min_witness_replicates=p.min_witness_replicates,
        ):
            gains.append(dict(attempt_id=aid, metric=value, receipt_ids=batch))
            best = value
    if observed.keys() != attempts.keys() or set(receipts) != {k for b in batches for k in b}:
        raise InvalidPool("unaccounted ledger evidence")
    improvement = abs(best - p.baseline) / abs(p.baseline)
    if not math.isfinite(improvement):
        raise InvalidPool("nonfinite improvement")
    return dict(
        submits=len(attempts),
        solves=solves,
        verified_gains=len(gains),
        improvements=gains,
        best_metric=best,
        relative_improvement=improvement,
        observations=observed,
    )


def observe_pool(
    job: Job,
    p: Pack,
    digest: str,
    *,
    fallback: float | None = None,
    allow_episode_errors: bool = False,
    allow_budget_stop: bool = False,
) -> Row:
    """Replay a closed pool. Pass fallback only for explicit --baseline-metric runs."""
    status = _json(job.directory / "status.json")
    summary = status["summary"]
    n = summary["episodes_finished"]
    if (
        any(
            type(count) is not int or not 0 <= count <= MAX_ROWS
            for count in (n, status["episodes_target"], summary["submitted"])
        )
        or len(summary["legs"]) > MAX_ROWS
    ):
        raise InvalidPool("invalid episode counts")
    capped = (
        allow_budget_stop
        and summary.get("stop_reason")
        in ("cluster budget exhausted", "budget exhausted before first call")
        and 0 < n < status["episodes_target"]
    )
    if status["run_id"] != job.run_id or not n or (n != status["episodes_target"] and not capped):
        raise InvalidPool("wrong run or incomplete pool")
    telemetry, verdicts = _telemetry(job, n)
    ids = [leg["attempt_id"] for leg in summary["legs"] if leg["attempt_id"] is not None]
    if (
        (summary.get("errors") and not allow_episode_errors)
        or set(ids) != verdicts.keys()
        or len(ids) != len(verdicts)
    ):
        raise InvalidPool("failed episode or mismatched coordinator attempts")
    if summary["submitted"] != len(verdicts):
        raise InvalidPool("missing oracle verdicts")
    with file_view(_safe(job.directory / "ledger")) as ledger:
        score = _frontier(
            ledger, p, digest, verdicts, fallback=fallback, pins=_witness_pins(job.argv)
        )
    return dict(
        **score,
        **telemetry,
        episodes=n,
        problem_digest=digest,
        started_at=status["started_at"],
        updated_at=status["updated_at"],
    )


def execute(job: Job, p: Pack, digest: str) -> bool:
    """Claim outside the disposable pool directory, then seal observed evidence."""
    path = _safe(job.manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    claim = json.dumps(dict(**job.identity, problem_digest=digest)) + "\n"
    _bounded.publish(path, claim, exclusive=True)
    try:
        _safe(job.directory).mkdir()
        code = subprocess.run(job.argv, check=False).returncode
        if code:
            raise InvalidPool(f"fleet exited {code}")
        observed = observe_pool(job, p, digest)
        result = dict(observation_digest=canonical_sha256(observed))
    except ARTIFACT_ERRORS as exc:
        result = dict(
            failure=str(exc) if isinstance(exc, InvalidPool) else "fleet or evidence error"
        )
    _bounded.publish(path, claim + json.dumps(result) + "\n")
    return "failure" not in result


def ingest(
    job: Job, p: Pack, *, router: Path | None = None, register: Callable[[Row], None] | None = None
) -> Row:
    records = list(_lines(job.manifest, sealed=True))
    if len(records) != 2:
        raise InvalidPool("interrupted or repeated execution")
    start, end = records
    digest = start["problem_digest"]
    if start != dict(**job.identity, problem_digest=digest):
        raise InvalidPool("wrong planned pool")
    if "failure" in end:
        raise InvalidPool(f"execution failed: {end['failure']}")
    score = observe_pool(job, p, digest)
    if register is not None:
        register(score["observations"])
    if canonical_sha256(score) != end["observation_digest"]:
        raise InvalidPool("coordinator observations changed")
    # A copy: the caller's observations must still match their digest.
    score = dict(score, warnings=[*score["warnings"]])
    if not gap_tracked(job):
        score["warnings"].append(f"telemetry: {UNTRACKED}")
    equiv = cash = 0.0
    tokens = calls = unknown = fallback = 0
    retained = 0
    for e in _lines(router or job.directory / "router/events.jsonl"):
        if "run_id" in e:
            if e["run_id"] != job.run_id:
                continue
        elif router is not None and not (
            datetime.fromisoformat(score["started_at"]).timestamp()
            <= e["ts"]
            <= datetime.fromisoformat(score["updated_at"]).timestamp()
        ):
            continue
        retained += 1
        if retained > MAX_ROWS:
            raise InvalidPool("router row limit")
        if "run_id" not in e:
            fallback += 1
        charge = e.get("paid_nusd")
        if charge is None:
            unknown += 1
            charge = e["reservation_nusd"]
        if type(charge) not in (int, float) or charge < 0 or not math.isfinite(charge):
            raise InvalidPool("invalid cash charge")
        cash += charge / 1e9
        if not math.isfinite(cash):
            raise InvalidPool("cash total overflow")
        if e["http"] == 200:
            if (
                type(e["prompt_tokens"]) is not int
                or type(e["completion_tokens"]) is not int
                or type(e["equiv_cost_usd"]) not in (int, float)
                or min(e["equiv_cost_usd"], e["prompt_tokens"], e["completion_tokens"]) < 0
            ):
                raise InvalidPool("invalid usage")
            calls += 1
            tokens += e["prompt_tokens"] + e["completion_tokens"]
            equiv += e["equiv_cost_usd"]
    if calls != score["turns"]:
        score["warnings"].append(f"router: {calls=} turns={score['turns']}")
    if fallback:
        score["warnings"].append(
            f"{fallback} router rows without run_id: "
            + ("time-window fallback" if router else "local log fallback")
        )
    if not math.isfinite(equiv) or equiv <= 0:
        raise InvalidPool("unmatched or unpriced turns")
    if equiv > job.budget + 1e-9:
        raise InvalidPool("over budget")
    rate = 100 * score["relative_improvement"] / equiv
    if not math.isfinite(rate):
        raise InvalidPool("nonfinite improvement rate")
    if not all(map(math.isfinite, (rate, cash, tokens))):
        raise InvalidPool("nonfinite cost or score")
    return dict(
        **score,
        tokens=tokens,
        cash_usd=cash,
        estimated_charges=unknown,
        equiv_usd=equiv,
        improvement_per_100=rate,
    )


def paired_test(deltas: Sequence[float], *, alpha: float = 0.05, min_nonzero_pairs: int = 5) -> Row:
    """One-sided randomization test on the sum. Zero flips cancel exactly."""
    if (
        type(min_nonzero_pairs) is not int
        or not 1 <= min_nonzero_pairs <= 4096
        or not 0 < alpha < 1
        or not 0 < len(deltas) <= 4096
        or not all(type(d) in (int, float) and math.isfinite(d) for d in deltas)
    ):
        raise ValueError("missing or invalid pairs")
    values = [d for d in deltas if d]
    observed = math.fsum(values)
    n = len(values)

    def extreme(signs: Sequence[int]) -> bool:
        return math.fsum(x * y for x, y in zip(values, signs, strict=True)) >= observed

    if n <= 16:
        probability = sum(extreme(signs) for signs in product((-1, 1), repeat=n)) / (1 << n)
    else:
        rng = random.Random(0)
        hits = sum(extreme(rng.choices((-1, 1), k=n)) for _ in range(20000))
        probability = (hits + 1) / 20001
    return dict(
        mean_delta=fmean(deltas),
        nonzero=n,
        p_value=probability,
        significant=len(deltas) >= 8
        and n >= min_nonzero_pairs
        and observed > 0
        and probability <= alpha,
    )


def _comparison(spec: Spec, arm: str, control: str, pools: list[Row]) -> Row:
    index = {(r["arm"], r["pack"], r["seed"]): r for r in pools}
    failed: list[Row] = []
    by_pack: dict[str, list[float]] = defaultdict(list)
    pairs: list[Row] = []
    for p in spec.packs:
        for seed in spec.paired_seeds:
            a, b = index[arm, p.name, seed], index[control, p.name, seed]
            invalid = not (a["valid"] and b["valid"])
            delta = (
                min(-1.0, -abs(b.get("relative_improvement", 0.0)))
                if invalid
                else a["relative_improvement"] - b["relative_improvement"]
            )
            # Steps decide tied outcomes but cannot manufacture statistical evidence.
            decision = delta or (a["verified_gains"] - b["verified_gains"])
            pair = dict(
                pack=p.name,
                seed=seed,
                runs=[a["run_id"], b["run_id"]],
                delta=delta,
                outcome="win" if decision > 0 else "loss" if decision < 0 else "tie",
            )
            pairs.append(pair)
            if invalid:
                failed.append(pair)
            by_pack[p.name].append(delta)

    def test(ds: Sequence[float]) -> Row:
        return paired_test(ds, alpha=spec.alpha, min_nonzero_pairs=spec.min_nonzero_pairs)

    tests = {p: test(ds) for p, ds in by_pack.items()}
    overall = test([fmean(group) for group in zip(*by_pack.values(), strict=True)])
    transfer = [p for p, t in tests.items() if t["significant"]]
    return dict(
        **overall,
        sampling="unseeded",
        note="Paired wins are not seed-controlled.",
        pairs=pairs,
        failed_pairs=failed,
        pack_deltas=by_pack,
        pack_tests=tests,
        transfer=transfer,
        exploratory_win=not failed
        and overall["significant"]
        and len(transfer) >= min(2, len(spec.packs)),
        # A rotation block is not evidence that provider sampling used the seed.
        promote=False,
    )


def _option_names(arm: Arm) -> list[str]:
    """Flag differences are useful; values can contain private router configuration."""
    return [arg.partition("=")[0] for arg in arm.extra_args if arg.startswith("--")]


def report(spec: Spec, root: Path, router: Path | None = None) -> Row:
    packs = {p.name: p for p in spec.packs}
    arms = {a.name: a for a in spec.arms}
    pools: list[Row] = []
    evidence: dict[str, list[Row]] = defaultdict(list)
    digests: dict[str, set[str]] = defaultdict(set)
    for job in plan(spec, root):
        row: Row = dict(**job.identity, valid=False)

        def register(observations: Row, row: Row = row) -> None:
            for aid, observation in observations.items():
                evidence["attempt:" + aid].append(row)
                for key in set(observation["receipt_ids"]):
                    evidence["receipt:" + key].append(row)
                for wid in observation["witness_runs"]:
                    if wid is not None:
                        evidence["witness:" + wid].append(row)

        try:
            score = ingest(job, packs[job.pack], router=router, register=register)
            if score["episodes"] != arms[job.arm].k:
                raise InvalidPool("unmatched K")
            row.update(valid=True, **score)
            digests[job.pack].add(row["problem_digest"])
        except ARTIFACT_ERRORS as exc:
            reason = str(exc) if isinstance(exc, InvalidPool) else "missing or invalid artifacts"
            row["failure"] = reason
        pools.append(row)
    # No first-writer advantage: invalidate both sides of a collision.
    for owners in evidence.values():
        if len(owners) > 1:
            for row in owners:
                row.update(valid=False, failure="evidence reused across pools")
    for row in pools:
        if len(digests[row["pack"]]) > 1:
            row.update(valid=False, failure="problem changed between pools")
    control = spec.arms[0].name
    totals: dict[str, Row] = {}
    comparisons: dict[str, Row] = {}
    for arm in arms:
        rows = [r for r in pools if r["arm"] == arm and r["valid"]]
        keys = "episodes submits solves verified_gains turns tokens vm_seconds equiv_usd cash_usd estimated_charges relative_improvement"
        t: Row = {k: sum(r[k] for r in rows) for k in keys.split()}
        t.update(
            failed_pools=len(packs) * spec.pools_per_arm - len(rows),
            solve_rate=t["solves"] / t["episodes"] if rows else None,
            submit_rate=t["submits"] / t["episodes"] if rows else None,
            improvement_per_100=100 * t["relative_improvement"] / t["equiv_usd"] if rows else None,
        )
        totals[arm] = t
        if arm != control:
            comparisons[arm] = _comparison(spec, arm, control, pools)
    for t in totals.values():
        t["pareto"] = not t["failed_pools"] and not any(
            not o["failed_pools"]
            and o["equiv_usd"] <= t["equiv_usd"]
            and o["relative_improvement"] >= t["relative_improvement"]
            and (
                o["equiv_usd"] < t["equiv_usd"]
                or o["relative_improvement"] > t["relative_improvement"]
            )
            for o in totals.values()
        )
    return dict(
        control=control,
        alpha=spec.alpha,
        min_nonzero_pairs=spec.min_nonzero_pairs,
        argv_differences={
            a.name: dict(control=_option_names(spec.arms[0]), variant=_option_names(a))
            for a in spec.arms[1:]
            if a.extra_args != spec.arms[0].extra_args
        },
        arms=totals,
        pools=pools,
        comparisons=comparisons,
        policies=[p.model_dump() for p in spec.packs],
    )


def write_report(result: Row, root: Path, plot: bool = False) -> None:
    root = root.resolve(strict=root.is_symlink())
    _safe(root).mkdir(parents=True, exist_ok=True)
    _bounded.publish(
        _safe(root / "report.json"), json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    lines = ["arm\tequiv_usd\trelative_improvement\tpareto\tfailed_pools"]
    arms: dict[str, Row] = result["arms"]
    for name, t in sorted(arms.items(), key=lambda pair: pair[1]["equiv_usd"]):
        lines.append(
            f"{name}\t{t['equiv_usd']}\t{t['relative_improvement']}\t{t['pareto']}\t{t['failed_pools']}"
        )
    _bounded.publish(_safe(root / "pareto.tsv"), "\n".join(lines) + "\n")
    if plot:
        try:
            fig = import_module("matplotlib.figure").Figure()
        except ImportError:
            return
        ax = fig.subplots()
        for name, t in arms.items():
            if t["failed_pools"]:
                continue
            xy = t["equiv_usd"], t["relative_improvement"]
            ax.scatter(*xy, marker="*" if t["pareto"] else "o")
            ax.annotate(name, xy)
        ax.set(xlabel="Equivalent USD", ylabel="Sum of relative improvements")
        image = io.BytesIO()
        fig.savefig(image, format="png", bbox_inches="tight")
        _bounded.publish(_safe(root / "pareto.png"), image.getvalue())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".runs/bakeoff"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--report", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--router-events", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args(argv)
    try:
        spec = Spec.model_validate(yaml.safe_load(_bounded.read(_safe(args.spec), MAX_FILE)))
        if args.report:
            result = report(spec, args.root, args.router_events)
            write_report(result, args.root, args.plot)
            return int(any(not r["valid"] for r in result["pools"]))
        jobs = plan(spec, args.root)
        if not args.execute:
            sys.stdout.write(json.dumps([j.identity for j in jobs], indent=2) + "\n")
            return 0
        packs = {p.name: p for p in spec.packs}
        digests = {
            p.name: _problem(yaml.safe_load(_bounded.read(_safe(Path(p.problem)), MAX_FILE)), p)
            for p in spec.packs
        }
        if any(_safe(j.manifest).exists() or _safe(j.directory).exists() for j in jobs):
            parser.error("pool already attempted; use a fresh study root")
        failed = False
        for job in jobs:
            if not execute(job, packs[job.pack], digests[job.pack]):
                failed = True
        return int(failed)
    except (*ARTIFACT_ERRORS, yaml.YAMLError) as exc:
        parser.error(
            str(exc)
            if isinstance(exc, InvalidPool)
            else f"invalid spec or artifacts ({type(exc).__name__})"
        )


if __name__ == "__main__":
    raise SystemExit(main())
