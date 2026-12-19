"""Paired fleet experiments on operator-owned artifacts."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sqlite3
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from datetime import datetime
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from statistics import fmean, median
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from swarmlab.contracts import Attempt, VerificationReceipt, compute_attempt_id, compute_receipt_id

type Row = dict[str, Any]
type Name = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")]
FLOORS = {"limited": 2, "replicated": 3, "verified_oracle": 4}
RESERVED = [
    "--problem",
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
]


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class Pack(Config):
    name: Name
    problem: str = Field(min_length=1)
    baseline: float
    direction: Literal["minimize", "maximize"] = "minimize"
    noise_floor_ratio: float = Field(default=0.01, ge=0, lt=1)
    min_witness_replicates: PositiveInt = 1
    evidence_floor: Literal["limited", "replicated", "verified_oracle"] = "verified_oracle"


class Arm(Config):
    name: Name
    model: str | None = None
    models: tuple[str, ...] = ()
    mix: dict[str, Annotated[int, Field(gt=0, le=512)]] = Field(default_factory=dict)
    reasoning_effort: Name | None = None
    harness_profile: Name = "v1"
    k: int = Field(default=1, ge=1, le=512, alias="K")
    max_turns: PositiveInt = 24
    handoff: Literal["code", "code+notes", "code+summary", "none"] = "code"
    board: bool = False
    extra_args: tuple[str, ...] = ()

    def rotation(self, seed: int) -> list[str]:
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
    pools_per_arm: PositiveInt = 8
    seeds: tuple[int, ...] | None = None
    budget_equiv_usd: float = Field(gt=0)
    extra_args: tuple[str, ...] = ()

    @property
    def paired_seeds(self) -> tuple[int, ...]:
        return self.seeds if self.seeds is not None else tuple(range(self.pools_per_arm))

    @model_validator(mode="after")
    def matched(self) -> Self:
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
        for arm in self.arms:
            arm.rotation(0)
            for arg in self.extra_args + arm.extra_args:
                if arg.startswith("--") and any(
                    flag.startswith(arg.partition("=")[0]) for flag in RESERVED
                ):
                    raise ValueError(f"planner owns option: {arg}")
        return self


class Job(Config):
    run_id: str
    arm: str
    pack: str
    seed: int
    budget: float
    directory: Path
    argv: tuple[str, ...]


def plan(spec: Spec, root: Path) -> list[Job]:
    jobs: list[Job] = []
    cap = spec.budget_equiv_usd / (len(spec.packs) * spec.pools_per_arm)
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
                    "--min-witness-replicates",
                    str(p.min_witness_replicates),
                    "--evidence-floor",
                    p.evidence_floor,
                ]
                for m in a.rotation(seed):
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
                        argv=tuple(args),
                    )
                )
    return jobs


def thompson_sample(counts: Mapping[str, tuple[int, int]], seed: int) -> str:
    """One draw with uniform priors and (wins, misses) per model."""
    if not counts or any(min(pair) < 0 for pair in counts.values()):
        raise ValueError("expected nonnegative counts")
    rng = random.Random(seed)
    return max(sorted(counts), key=lambda k: rng.betavariate(counts[k][0] + 1, counts[k][1] + 1))


def paired_ci(deltas: Sequence[float], seed: int = 0) -> tuple[float, float]:
    """Percentile 95% interval; each draw resamples whole matched pools."""
    if not deltas or not all(map(math.isfinite, deltas)):
        raise ValueError("missing or invalid pairs")
    rng = random.Random(seed)
    means = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(5000))
    return means[125], means[-126]


def _check_problem(problem: Row, p: Pack) -> None:
    if problem["problem_id"] != p.name or problem["verifier"]["direction"] != p.direction:
        raise ValueError("pack id or direction mismatch")
    if problem.get("baseline_metric") not in (None, p.baseline):
        raise ValueError("pack baseline mismatch")


def _frontier(root: Path, p: Pack) -> Row:
    problem = json.loads((root / "problems" / f"{p.name}.json").read_text())
    _check_problem(problem, p)
    digest = sha256(json.dumps(problem, sort_keys=True).encode()).hexdigest()
    attempts: dict[str, Attempt] = {}
    for path in (root / "attempts").glob("*.json"):
        a = Attempt.model_validate_json(path.read_bytes())
        if (
            a.problem_id != p.name
            or a.base_sha != problem["base_sha"]
            or a.attempt_id != path.stem
            or compute_attempt_id(a) != a.attempt_id
        ):
            raise ValueError("attempt binding mismatch")
        attempts[a.attempt_id] = a
    groups: dict[str, list[VerificationReceipt]] = defaultdict(list)
    for path in sorted((root / "receipts").glob("*.json")):
        r = VerificationReceipt.model_validate_json(path.read_bytes())
        if (
            r.problem_id != p.name
            or r.attempt_id not in attempts
            or r.receipt_id != path.stem
            or compute_receipt_id(r) != r.receipt_id
        ):
            raise ValueError("receipt binding mismatch")
        groups[r.attempt_id].append(r)
    if groups.keys() != attempts.keys():
        raise ValueError("missing receipts")
    candidates: list[tuple[datetime, str, float]] = []
    for aid, rs in groups.items():
        if len(rs) < p.min_witness_replicates or not all(
            r.verdict == "pass"
            and r.security_acceptance
            and r.evidence_level >= FLOORS[p.evidence_floor]
            and r.replayed_from_base_sha == attempts[aid].base_sha
            and r.metric_value is not None
            and math.isfinite(r.metric_value)
            for r in rs
        ):
            continue
        candidates.append(
            (
                max(r.verified_at for r in rs),
                aid,
                median(r.metric_value for r in rs if r.metric_value is not None),
            )
        )
    best = p.baseline
    gains: list[Row] = []
    seen: set[str] = set()
    for _, aid, value in sorted(candidates):
        diff = attempts[aid].patch_diff
        if not diff or diff in seen:
            continue
        seen.add(diff)
        delta = best - value if p.direction == "minimize" else value - best
        if delta > abs(best) * p.noise_floor_ratio:
            gains.append(
                dict(attempt_id=aid, metric=value, receipt_ids=[r.receipt_id for r in groups[aid]])
            )
            best = value
    return dict(
        problem_digest=digest,
        submits=len(attempts),
        solves=len(candidates),
        verified_gains=len(gains),
        improvements=gains,
    )


def _lines(path: Path) -> Iterator[Row]:
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _events(d: Path, rid: str) -> Iterator[Row]:
    if (d / "events.jsonl").exists():
        yield from _lines(d / "events.jsonl")
    else:
        uri = (d / "telemetry.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            for (line,) in db.execute(
                "SELECT event_json FROM events WHERE run_id=? ORDER BY seq", (rid,)
            ):
                yield json.loads(line)


def ingest(d: Path, p: Pack, *, router: Path | None = None, run_id: str | None = None) -> Row:
    status = json.loads((d / "status.json").read_text())
    rid = status["run_id"]
    if run_id is not None and rid != run_id:
        raise ValueError("wrong run")
    summary = status["summary"]
    n = summary["episodes_finished"]
    score = _frontier(d / "ledger", p)
    if not n or n != status["episodes_target"] or summary["submitted"] != score["submits"]:
        raise ValueError("incomplete pool")
    starts: dict[str, int] = {}
    turns = seconds = deleted = 0
    for e in _events(d, rid):
        if e["run_id"] != rid:
            raise ValueError("mixed telemetry")
        if e["kind"] == "llm.turn":
            turns += 1
        if e["kind"] == "vm.lifecycle":
            vm = e["vm_id"]
            phase = e["payload"]["phase"]
            if phase == "started":
                starts[vm] = e["ts_ms"]
            if phase == "deleted":
                seconds += e["ts_ms"] - starts.pop(vm)
                deleted += 1
    if starts or deleted != n:
        raise ValueError("incomplete VM lifecycle")
    equiv = cash = 0.0
    tokens = calls = 0
    for e in _lines(router or d / "router/events.jsonl"):
        if "run_id" in e:
            if e["run_id"] != rid:
                continue
        elif router is not None and not (
            datetime.fromisoformat(status["started_at"]).timestamp()
            <= e["ts"]
            <= datetime.fromisoformat(status["updated_at"]).timestamp()
        ):
            continue
        if e["paid_nusd"] < 0 or not math.isfinite(e["paid_nusd"]):
            raise ValueError("invalid cash charge")
        cash += e["paid_nusd"] / 1e9
        if e["http"] == 200:
            if min(e["equiv_cost_usd"], e["prompt_tokens"], e["completion_tokens"]) < 0:
                raise ValueError("invalid usage")
            calls += 1
            tokens += e["prompt_tokens"] + e["completion_tokens"]
            equiv += e["equiv_cost_usd"]
    if calls != turns or not math.isfinite(equiv) or equiv <= 0:
        raise ValueError("unmatched or unpriced turns")
    return dict(
        **score,
        episodes=n,
        turns=turns,
        vm_seconds=seconds / 1000,
        tokens=tokens,
        cash_usd=cash,
        equiv_usd=equiv,
        gains_per_100=100 * score["verified_gains"] / equiv,
    )


def report(spec: Spec, root: Path, router: Path | None = None) -> Row:
    packs = {p.name: p for p in spec.packs}
    arms = {a.name: a for a in spec.arms}
    pools: list[Row] = []
    scores: dict[tuple[str, str, int], float] = {}
    digests: dict[str, str] = {}
    for job in plan(spec, root):
        row = ingest(job.directory, packs[job.pack], router=router, run_id=job.run_id)
        if digests.setdefault(job.pack, row["problem_digest"]) != row["problem_digest"]:
            raise ValueError("problem changed between pools")
        if row["episodes"] != arms[job.arm].k or row["equiv_usd"] > job.budget + 1e-9:
            raise ValueError(f"{job.run_id}: unmatched K or over budget")
        pools.append(dict(run_id=job.run_id, arm=job.arm, pack=job.pack, seed=job.seed, **row))
        scores[job.arm, job.pack, job.seed] = row["gains_per_100"]
    control = spec.arms[0].name
    totals: dict[str, Row] = {}
    comparisons: dict[str, Row] = {}
    for arm in arms:
        rows = [r for r in pools if r["arm"] == arm]
        keys = "episodes submits solves verified_gains turns tokens vm_seconds equiv_usd cash_usd"
        t: Row = {k: sum(r[k] for r in rows) for k in keys.split()}
        t.update(
            solve_rate=t["solves"] / t["episodes"],
            submit_rate=t["submits"] / t["episodes"],
            gains_per_100=100 * t["verified_gains"] / t["equiv_usd"],
        )
        totals[arm] = t
        if arm == control:
            continue
        # Keep correlated packs together when resampling a paired seed.
        by_pack = {
            p: [scores[arm, p, s] - scores[control, p, s] for s in spec.paired_seeds] for p in packs
        }
        deltas = [fmean(group) for group in zip(*by_pack.values(), strict=True)]
        ci = paired_ci(deltas)
        transfer = [p for p, x in by_pack.items() if paired_ci(x)[0] > 0]
        comparisons[arm] = dict(
            mean_delta=fmean(deltas),
            ci95=ci,
            pack_deltas=by_pack,
            transfer=transfer,
            promote=len(deltas) >= 8 and ci[0] > 0 and len(transfer) >= min(2, len(packs)),
        )
    for t in totals.values():
        t["pareto"] = not any(
            o["equiv_usd"] <= t["equiv_usd"]
            and o["verified_gains"] >= t["verified_gains"]
            and (o["equiv_usd"] < t["equiv_usd"] or o["verified_gains"] > t["verified_gains"])
            for o in totals.values()
        )
    return dict(
        control=control,
        arms=totals,
        pools=pools,
        comparisons=comparisons,
        policies=[p.model_dump() for p in spec.packs],
    )


def write_report(result: Row, root: Path, plot: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["arm\tequiv_usd\tverified_gains\tpareto"]
    arms: dict[str, Row] = result["arms"]
    for name, t in sorted(arms.items(), key=lambda pair: pair[1]["equiv_usd"]):
        lines.append(f"{name}\t{t['equiv_usd']}\t{t['verified_gains']}\t{t['pareto']}")
    (root / "pareto.tsv").write_text("\n".join(lines) + "\n")
    if plot:
        try:
            fig = import_module("matplotlib.figure").Figure()
        except ImportError:
            return
        ax = fig.subplots()
        for name, t in arms.items():
            xy = t["equiv_usd"], t["verified_gains"]
            ax.scatter(*xy, marker="*" if t["pareto"] else "o")
            ax.annotate(name, xy)
        ax.set(xlabel="Equivalent USD", ylabel="Verified gains")
        fig.savefig(root / "pareto.png", bbox_inches="tight")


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
        spec = Spec.model_validate(yaml.safe_load(args.spec.read_text()))
        if args.report:
            write_report(report(spec, args.root, args.router_events), args.root, args.plot)
        else:
            jobs = plan(spec, args.root)
            if not args.execute:
                sys.stdout.write(
                    json.dumps([j.model_dump(mode="json") for j in jobs], indent=2) + "\n"
                )
                return 0
            for p in spec.packs:
                _check_problem(yaml.safe_load(Path(p.problem).read_text()), p)
            for job in jobs:
                job.directory.mkdir(parents=True, exist_ok=False)
                subprocess.run(
                    job.argv, check=True, env={**os.environ, "SWARMLAB_POOL_SEED": str(job.seed)}
                )
    except (
        KeyError,
        ValueError,
        TypeError,
        OSError,
        sqlite3.Error,
        yaml.YAMLError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
