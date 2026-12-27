"""Paired FleetRunner studies. Dry by default. See --help for the study format.

One public ProblemSpec per study (a separate root per hill/task). Example JSON:
{"study":"trial01", "problem":"fp2.json", "baseline":2.0,
 "arms":["PScNM","PScNMR","PScNMP"], "seed":42, "blocks":8,
 "episodes":12, "parallel":4, "budget":80, "models":["model"],
 "fleet":{"worker":["https://worker.example"], "llm-url":["https://router.example"],
          "price":["model=2,10"], "hostile-cmd":["<locked mutant command>"],
          "witness-pubkey":["<public key>"]}}

Use a fresh study slug per experiment. Use private paths for the root and config.
Fleet values are lists of strings (one per occurrence); secrets stay in the environment.
--live --total-budget USD starts or resumes; use --retry-failed for fresh attempts.
Allow the full per-run cap for each prior attempt as well as each new one.
Set SWARMLAB_BOARD_SEED and SWARMLAB_WORKER_TOKEN in the environment for live use.
Without a worker token only argument parsing, not full Fleet config validation, runs.
Use one root per task. ASR is restricted to planning and offline evaluation.
Before spending, obtain a signed baseline receipt with the same hostile-cmd list.
Check that each command fails for the intended reason: any nonzero exit, even
command not found, counts as a rejection. An exit of zero rejects every patch.
Without hostile-cmd, live use requires --allow-non-exportable and cannot export.
Time to best is elapsed to the last improving verdict, null if no improvement over baseline.
--report --router-events events.jsonl reconciles a shared router log (run_id from
X-SwarmLab-Run-Id; router list price and cash are separate from Fleet bookings).
--export DIR also needs --publisher-seed FILE (private hex), --baseline-receipt FILE,
--code-commit SHA and --hostile-mutant SHA256 (repeat in plan.hostile_mutants order).
Each SRPS executable lock covers one patch, so multi-patch studies produce sibling
bundles. Verify each with scripts/srps.py verify and independent public key pins.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import random
import re
import shlex
import signal
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from pydantic import Field, PositiveInt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.cluster import fleet_runner
from swarmlab.contracts import ProblemSpec, VerificationReceipt, canonical_sha256, ed25519
from swarmlab.contracts import publication as srps
from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.fp2 import FP2_FAST, FP2_INDEX, fp2_bound, fp2_screen_command_allowed
from swarmlab.contracts.hashing import sha256_text
from swarmlab.contracts.ledger_import import file_view
from swarmlab.contracts.models import hostile_set_digest, verify_receipt_signature
from swarmlab.rsi import bakeoff
from swarmlab.rsi.bakeoff import Job, Pack, Row
from swarmlab.rsi.controlled_ab import sign_test


@dataclass(frozen=True)
class Settings:
    concurrency: int
    scouts: int
    scope: str
    handoff: str
    notes: bool
    niches: bool = False
    policy: str = "reject"
    threshold: float = 0.0


def definitions(parallel: int, scouts: int) -> dict[str, Settings]:
    serial = Settings(1, 0, "shared_notes", "code+notes", True)
    isolated = Settings(parallel, 0, "isolated", "code", False)
    shared = replace(serial, concurrency=parallel, scouts=scouts)
    niches = replace(shared, niches=True)
    return {
        "S": serial,
        "P": isolated,
        "PSc": replace(isolated, scouts=scouts),
        "PScN": shared,
        "PScNM": niches,
        "PScNMR": replace(niches, policy="rebase", threshold=0.05),
        "PScNMP": replace(niches, policy="port", threshold=0.05),
    }


SHARED = [
    "--per-run-budget-usd",
    "12.00",
    "--max-tokens",
    "8192",
    "--max-tokens-field",
    "auto",
    "--tool-mode",
    "native",
    "--harness-profile",
    "v2",
    "--noise-floor-pct",
    "1.0",
    "--evidence-floor",
    "limited",
    "--witness-concurrency",
    "1",
    "--vcpus",
    "2",
    "--mem-mib",
    "8192",
    "--work-mib",
    "4096",
    "--witness-screen-margin-ratio",
    "0.0",
    "--witness-futility-stop",
    "--referee-enabled",
    "--referee-min-turns",
    "12",
    "--referee-min-tool-calls",
    "8",
    "--referee-stall-window",
    "6",
]


ASR = "asr-turn-taking-pack-v1"
CAP_STOPS = ("cluster budget exhausted", "budget exhausted before first call")
COUNTERS = (
    "stale_patches_saved",
    "stale_rebase_merged",
    "stale_port_attempted",
    "stale_port_succeeded",
    "stale_skipped_dominated",
)
type Option = Literal[
    "worker",
    "repo-path",
    "gate-mirror",
    "witness-host",
    "witness-pubkey",
    "llm-url",
    "api-key-env",
    "price",
    "free-model",
    "hostile-cmd",
    "bench-timeout-s",
]


class Study(bakeoff.Config):
    study: bakeoff.Name
    problem: Path
    baseline: float = Field(gt=0)
    arms: tuple[str, ...] = Field(min_length=2)
    seed: int
    blocks: PositiveInt
    episodes: PositiveInt = 12
    parallel: PositiveInt = 4
    scouts: PositiveInt = 2
    max_turns: PositiveInt = 24
    budget: Decimal = Field(default=Decimal("80.00"), gt=0, decimal_places=9)
    models: tuple[str, ...] = Field(min_length=1)
    fleet: dict[Option, tuple[Annotated[str, Field(min_length=1)], ...]]
    replicates: PositiveInt = 3
    noise_floor_ratio: float = Field(default=0.01, ge=0, lt=1)

    @property
    def hostile_mutants(self) -> list[str]:
        commands = self.fleet.get("hostile-cmd", ())
        for cmd in commands:
            if not cmd.strip() or re.fullmatch(r"(?:false|exit\s+[+-]?\d+)\s*;?", cmd.strip()):
                raise ValueError("hostile-cmd must be a real domain check, not a stub")
        return [sha256_text(shlex.join(("bash", "-c", cmd))) for cmd in commands]

    @property
    def pins(self) -> list[str]:
        return [key.split("=")[-1].strip().lower() for key in self.fleet.get("witness-pubkey", ())]


def plan(s: Study, root: Path) -> tuple[ProblemSpec, list[Job], Row]:
    problem = ProblemSpec.model_validate_json(s.problem.read_bytes())
    pid = problem.problem_id
    if not fp2_bound(problem) or problem.baseline_metric not in (None, s.baseline):
        raise ValueError("problem pin or baseline mismatch")
    options = definitions(s.parallel, s.scouts)
    if len(set(s.arms)) != len(s.arms) or not set(s.arms) <= options.keys():
        raise ValueError("unknown or duplicate arm")
    if not s.fleet.get("worker") or not s.fleet.get("llm-url") or not s.pins:
        raise ValueError("worker, llm-url and witness-pubkey required")
    if any(len(pin) != 64 or len(bytes.fromhex(pin)) != 32 for pin in s.pins):
        raise ValueError("invalid Witness pin")
    if any(not m or m.startswith("-") for m in s.models):
        raise ValueError("invalid model")
    profile = {FP2_INDEX: "verifier-indexer", FP2_FAST: "proved-fast"}.get(pid)
    screen = (
        f"python3 -B scripts/bench_fp2_verifier.py --profile {profile} --reps 3 --warmup 1 --json"
    )
    common = [f"--{name}={value}" for name, values in sorted(s.fleet.items()) for value in values]
    if not profile:
        screen = shlex.join(problem.verifier.command)
    common.extend(["--witness-screen-cmd", screen])
    settings = {name: options[name] for name in s.arms}
    for name, a in settings.items():
        if a.policy != "reject" and (
            not fp2_screen_command_allowed(pid, screen) or not a.handoff.startswith("code")
        ):
            raise ValueError(f"{name} requires certified FP2 Witness screening and code handoff")
    if not profile and not (
        pid.startswith(ASR + ".") and len(pid) > len(ASR) + 1 and ASR in problem.tags
    ):
        raise ValueError("unsupported hill")
    digest = canonical_sha256(problem.model_dump(mode="json"))
    design = dict(
        schema="coordination-v4-wave2-1",
        study=s.model_dump(mode="json"),
        problem_digest=digest,
        base=problem.base_sha,
        hill=pid,
        srps_exportable=bool(s.fleet.get("hostile-cmd")),
        hostile_mutants=s.hostile_mutants,
        export_requires="hostile-cmd and signed baseline and patch receipts with matching mutants",
        screen=screen,
        settings={k: asdict(v) for k, v in settings.items()},
    )
    prefix = canonical_sha256(design)[:16]
    jobs: list[Job] = []
    parser = fleet_runner.build_parser()
    for block in range(s.blocks):
        seed = s.seed + block
        order = list(s.arms)
        random.Random(seed).shuffle(order)
        for name in order:
            a = settings[name]
            rid = f"ab-{prefix}-{block}-{name.lower()}"
            d = root / rid
            args = [
                sys.executable,
                "-B",
                "-m",
                "swarmlab.cluster.fleet_runner",
                *common,
                "--problem",
                str(s.problem),
                "--baseline-metric",
                str(s.baseline),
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
                str(a.concurrency),
                "--episodes",
                str(s.episodes),
                "--max-turns",
                str(s.max_turns),
                "--max-budget-usd",
                str(s.budget),
                *SHARED,
                "--noise-floor-ratio",
                str(s.noise_floor_ratio),
                "--min-witness-replicates",
                str(s.replicates),
                "--scout-episodes",
                str(a.scouts),
                "--board-db",
                str(d / "board.sqlite"),
                "--board-scope",
                a.scope,
                "--handoff",
                a.handoff,
                "--stale-patch-policy",
                a.policy,
                "--stale-patch-threshold",
                str(a.threshold),
            ]
            if a.notes:
                args.append("--require-note-delivery")
            if a.niches:
                args.append("--niche-archive")
            args.extend(f"--model={m}" for m in s.models)
            parsed = parser.parse_args(args[4:])
            if block == 0 and os.environ.get(parsed.worker_token_env):
                fleet_runner.config_from_args(parsed)
            jobs.append(
                Job(
                    run_id=rid,
                    pack=pid,
                    arm=name,
                    seed=seed,
                    budget=float(s.budget),
                    directory=d,
                    models=s.models,
                    argv=tuple(args),
                )
            )
    return (
        problem,
        jobs,
        dict(
            **design,
            order=[dict(**j.identity, argv=list(j.argv)) for j in jobs],
            total_usd=str(s.budget * len(jobs)),
        ),
    )


def read(path: Path) -> Row:
    return srps.parse(path.read_bytes())


def create(path: Path, row: Row) -> None:
    with path.open("x") as stream:
        json.dump(row, stream, allow_nan=False, sort_keys=True)


@dataclass(frozen=True)
class Attempt:
    job: Job
    started: str
    failure: str | None


def retry_job(original: Job, number: int) -> Job:
    if not number:
        return original
    rid = f"{original.run_id}-r{number}"
    directory = original.directory.with_name(rid)
    argv = list(original.argv)
    argv[argv.index("--run-id") + 1] = rid
    for flag in ("--board-db", "--ledger", "--journal-dir", "--telemetry-db", "--status-path"):
        i = argv.index(flag) + 1
        argv[i] = str(directory / Path(argv[i]).name)
    return original.model_copy(update=dict(run_id=rid, directory=directory, argv=tuple(argv)))


def terminal_error(job: Job, status: Row, design: Row) -> str | None:
    summary = status["summary"]
    reason = summary["stop_reason"]
    if summary.get("infra_error"):
        return "fleet infrastructure failure"
    if reason not in ("episodes complete", *CAP_STOPS):
        return reason or "missing terminal reason"
    n = summary["episodes_finished"]
    target = design["study"]["episodes"]
    if not 0 < n <= target or (n < target and reason not in CAP_STOPS):
        return "incomplete episodes"
    if (
        status["run_id"] != job.run_id
        or status["problem_digest"] != design["problem_digest"]
        or status["episodes_target"] != target
        or status["budget"]["cap_usd"] != job.budget
    ):
        return "foreign status or unmatched conditions"
    if not any(
        e["kind"] == "llm.turn" and e["run_id"] == job.run_id for e in bakeoff.pool_events(job)
    ):
        return "no recorded model turn"
    return None


def history(original: Job) -> list[Attempt]:
    prior: list[Attempt] = []
    while True:
        job = retry_job(original, len(prior))
        if not job.manifest.exists():
            if job.directory.exists():
                raise ValueError(f"unclaimed run directory: {job.run_id}")
            return prior
        claim = read(job.manifest)
        if claim["argv"] != list(job.argv):
            raise ValueError("planned command changed")
        finish = job.directory / "finished.json"
        error = "interrupted: no final record"
        if finish.exists():
            record = read(finish)
            if record["run_id"] != job.run_id:
                raise ValueError("foreign completion record")
            error = record["failure"]
        prior.append(Attempt(job, claim["started_at"], error))
        if error is None:
            return prior


def launch(s: Study, job: Job, design: Row, lock: int) -> Attempt:
    if (
        canonical_sha256(
            ProblemSpec.model_validate_json(s.problem.read_bytes()).model_dump(mode="json")
        )
        != design["problem_digest"]
    ):
        raise ValueError("problem changed")
    d = job.directory
    job.manifest.parent.mkdir(exist_ok=True)
    started = datetime.now(UTC).isoformat()
    create(
        job.manifest,
        dict(
            **job.identity,
            started_at=started,
            settings=design["settings"][job.arm],
            argv=list(job.argv),
        ),
    )
    d.mkdir()
    path = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([path, os.environ.get("PYTHONPATH", "")]))
    # Fleet inherits the study lock, including when its parent dies unexpectedly.
    digest = None
    # Terminal SIGINT reaches the whole foreground group. Avoid the standard
    # subprocess.run KeyboardInterrupt kill timer while Fleet drains its workers.
    interrupted = False

    def stop(_number: int, _frame: object) -> None:
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGINT, stop)
    try:
        code = subprocess.run(
            job.argv, check=False, stdout=sys.stderr, env=env, pass_fds=(lock,)
        ).returncode
        if code:
            error = f"fleet exited {code}"
        else:
            status = read(d / "status.json")
            digest = canonical_sha256(status)
            error = terminal_error(job, status, design)
    except bakeoff.ARTIFACT_ERRORS as exc:
        error = f"launch or final status failed: {type(exc).__name__}"
    finally:
        signal.signal(signal.SIGINT, previous)
    if interrupted or error == "signal 2":
        error = "stopped by hand"
    create(d / "finished.json", dict(**job.identity, status_digest=digest, failure=error))
    return Attempt(job, started, error)


def code_digest() -> Row:
    script = Path(__file__).resolve()
    source = script.parents[1] / "src"
    files = {
        str(p.relative_to(source)): sha256(p.read_bytes()).hexdigest()
        for p in source.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    return dict(
        source_sha256=canonical_sha256(files), script_sha256=sha256(script.read_bytes()).hexdigest()
    )


def run(
    s: Study,
    jobs: list[Job],
    design: Row,
    root: Path,
    total: Decimal,
    *,
    retry_failed: bool = False,
    allow_non_exportable: bool = False,
) -> list[Row]:
    if design["hill"].startswith(ASR + "."):
        raise ValueError(
            "ASR live comparisons refused: agents can read reference policies in the checkout"
        )
    if not s.hostile_mutants and not allow_non_exportable:
        raise ValueError(
            "SRPS export requires hostile-cmd; use --allow-non-exportable for a live study without it"
        )
    if (
        not os.environ.get("SWARMLAB_WORKER_TOKEN")
        or not os.environ.get("SWARMLAB_BOARD_SEED", "").strip()
    ):
        raise ValueError("live execution needs SWARMLAB_WORKER_TOKEN and SWARMLAB_BOARD_SEED")
    if not total.is_finite() or total < s.budget * len(jobs):
        raise ValueError("explicit total budget must cover the whole plan")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / "study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("study or fleet still running") from exc
        code = code_digest()
        if not (root / "plan.json").exists():
            create(root / "code.json", code)
            create(root / "plan.json", design)
        if read(root / "code.json") != code:
            raise ValueError("source or script changed since the study started")
        if read(root / "plan.json") != design:
            raise ValueError("plan changed")
        failures: list[Row] = []
        pending: list[Job] = []
        attempts = 0
        for job in jobs:
            prior = history(job)
            attempts += len(prior)
            if not prior:
                pending.append(job)
            elif prior[-1].failure:
                if retry_failed:
                    pending.append(retry_job(job, len(prior)))
                else:
                    failures.append(dict(**prior[-1].job.identity, reason=prior[-1].failure))
        # Conservatively reserve the full cap even for interrupted attempts.
        required = s.budget * (attempts + len(pending))
        if total < required:
            raise ValueError(f"all attempts and remaining runs require --total-budget {required}")
        for job in pending:
            result = launch(s, job, design, lock.fileno())
            if result.failure:
                failures.append(dict(**job.identity, reason=result.failure))
                if result.failure == "stopped by hand":
                    break
        return failures


def nonnegative(value: object) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("invalid amount")
    return float(value)


def router_rows(router: Path, run_ids: set[str]) -> dict[str, list[Row]]:
    """Scan a shared log once; never attribute untagged traffic by time."""
    rows: dict[str, list[Row]] = {rid: [] for rid in run_ids}
    try:
        with router.open("rb") as stream:
            for line in stream:
                try:
                    event = srps.parse(line)
                except ValueError:
                    if line.endswith(b"\n"):
                        raise
                    break  # unfinished final write to a shared log
                rid = event.get("run_id")
                if rid in rows:
                    rows[rid].append(event)
    except bakeoff.ARTIFACT_ERRORS:
        return {}
    return rows


def charges(calls: list[Row], run_id: str) -> Row:
    """The router settles charges. Non-200 rows do not represent model turns."""
    paid = 0
    ids: set[tuple[str, str]] = set()
    successes: list[Row] = []
    ambiguous = False
    for event in calls:
        if (
            event["run_id"] != run_id
            or type(event["paid_nusd"]) is not int
            or event["paid_nusd"] < 0
        ):
            raise ValueError("foreign or unsettled request")
        for field in ("request_id", "id"):
            if field in event:
                key = (field, str(event[field]))
                if key in ids:
                    raise ValueError("duplicate request")
                ids.add(key)
        paid += event["paid_nusd"]
        http = event["http"]
        if http == 200:
            successes.append(event)
        elif type(http) is int and 400 <= http <= 599:
            if event["paid_nusd"] or event.get("equiv_cost_usd", 0) != 0:
                raise ValueError("contradictory charge on a rejection")
            ambiguous |= http >= 500 or http in (408, 499)
        else:
            raise ValueError("invalid response status")
    equiv = math.fsum(nonnegative(e["equiv_cost_usd"]) for e in successes)
    return dict(
        equiv_usd=equiv,
        paid_nusd=paid,
        calls=len(calls),
        rejected=len(calls) - len(successes),
        may_hold=ambiguous,
        served_models=sorted({e["served_model"] for e in successes})
        if all(e.get("served_model") for e in successes)
        else None,
    )


def spend(
    calls: list[Row] | None,
    status: Row,
    turns: list[Row],
    cap: float,
    ledger_usage: dict[str, Row] | None = None,
) -> Row | None:
    """Separate router charges from the conservative Fleet reservation book."""
    try:
        if calls is None:
            return None
        result = charges(calls, status["run_id"])

        def usage(row: Row) -> tuple[int, int]:
            return tuple_tokens(row["prompt_tokens"], row["completion_tokens"])

        answered = Counter(usage(e) for e in calls if e["http"] == 200)
        lost = answered.total() - len(turns)
        if Counter(map(usage, turns)) - answered:
            return None
        summary = status["summary"]
        for leg in summary["legs"]:
            if ledger_usage is not None and (aid := leg["attempt_id"]) is not None:
                recorded = ledger_usage[aid]
                actual = [t for t in turns if t["rollout_id"] == recorded["rollout_id"]]
                if (
                    (not actual and recorded["cost_usd"] != 0)
                    or any(
                        sum(t[k] for t in actual) != recorded[k]
                        for k in ("prompt_tokens", "completion_tokens")
                    )
                    or abs(nonnegative(recorded["cost_usd"]) - nonnegative(leg["spent_usd"])) > 1e-9
                ):
                    return None
        # Fleet's turn prices exclude router cache discounts and write premiums.
        # Compare only Fleet amounts, including its eight-decimal status totals.
        priced = math.fsum(nonnegative(t["cost_usd"]) for t in turns)
        legs = math.fsum(nonnegative(leg["spent_usd"]) for leg in summary["legs"])
        booked = nonnegative(status["budget"]["spent_usd"])
        tolerance = 5.01e-9
        held = booked - priced
        if (
            booked > cap + tolerance
            or held < -tolerance
            or max(abs(t - priced) for t in (nonnegative(summary["cost_usd"]), legs)) > tolerance
        ):
            return None
        if (held > tolerance and not (result["may_hold"] or lost)) or (lost and held <= tolerance):
            return None
        return dict(
            **result,
            booked_usd=booked,
            held_usd=held if held > tolerance else 0.0,
            lost_replies=lost,
        )
    except bakeoff.ARTIFACT_ERRORS:
        return None


def tuple_tokens(prompt: int, completion: int) -> tuple[int, int]:
    if type(prompt) is not int or type(completion) is not int or min(prompt, completion) < 0:
        raise ValueError("invalid token count")
    return prompt, completion


def never_called(job: Job, s: Study) -> bool:
    """Whether a closed failed run provably sent no billable request."""
    if not (job.directory / "finished.json").exists():
        return False
    if not (job.directory / "telemetry.sqlite").exists():
        return True  # Fleet opens it before its first episode.
    status = read(job.directory / "status.json")
    free = s.fleet.get("free-model") or any(m.endswith(":free") for m in s.models)
    return (
        not free  # a free route books zero even for an ambiguous call
        and read(job.directory / "finished.json")["status_digest"] == canonical_sha256(status)
        and bool(status["summary"]["stop_reason"])  # final, not a periodic snapshot
        and status["budget"]["spent_usd"] == 0
        and not any(e["kind"] == "llm.turn" for e in bakeoff.pool_events(job))
    )


def evaluate(
    s: Study, problem: ProblemSpec, jobs: list[Job], design: Row, router: Path
) -> tuple[Row, list[VerificationReceipt]]:
    pack = Pack(
        name=problem.problem_id,
        problem=str(s.problem),
        baseline=s.baseline,
        direction=problem.verifier.direction.value,
        noise_floor_ratio=s.noise_floor_ratio,
        min_witness_replicates=s.replicates,
        evidence_floor="limited",
    )
    rows: list[Row] = []
    receipts: list[VerificationReceipt] = []
    seen: set[str] = set()
    histories = [(j, history(j)) for j in jobs]
    calls = router_rows(router, {a.job.run_id for _, prior in histories for a in prior})
    failures: list[Row] = []
    missing: list[Row] = []
    for original, prior in histories:
        if not prior:
            missing.append(dict(**original.identity, reason="not started"))
            continue
        for attempt in prior:
            j = attempt.job
            if attempt.failure:
                # A crash may leave no closed ledger. Preserve actual tagged
                # charges even then; never substitute the cap for measured cost.
                failed_spend = None
                tagged = calls.get(j.run_id)
                with contextlib.suppress(*bakeoff.ARTIFACT_ERRORS):
                    if tagged or (tagged is not None and never_called(j, s)):
                        failed_spend = charges(tagged, j.run_id)
                errors = None
                with contextlib.suppress(*bakeoff.ARTIFACT_ERRORS):
                    status = read(j.directory / "status.json")
                    if status["run_id"] == j.run_id:
                        errors = status["summary"].get("errors", 0)
                failures.append(
                    dict(
                        **j.identity,
                        failed_episodes=errors,
                        started_at=attempt.started,
                        reason=attempt.failure,
                        spend=failed_spend,
                    )
                )
        last = prior[-1]
        if last.failure:
            missing.append(dict(**last.job.identity, reason=last.failure))
            continue
        try:
            row, evidence = observation(
                last, pack, problem, design, calls.get(last.job.run_id), s.pins, seen.copy()
            )
        except bakeoff.ARTIFACT_ERRORS as exc:
            reason = (
                str(exc)
                if type(exc) in (ValueError, bakeoff.InvalidPool)
                else "missing or invalid coordinator evidence"
            )
            missing.append(dict(**last.job.identity, reason=reason))
            continue
        rows.append(row)
        receipts.extend(evidence)
        seen.update(r.attempt_id for r in evidence)
        seen.update(r.run_id for r in evidence if r.run_id)
    report = paired(s, design, rows, pack.direction, failures)
    report.update(
        missing_cells=missing, failed_attempts=failures, study_spend=costs([*rows, *failures])
    )
    return report, receipts


def observation(
    attempt: Attempt,
    pack: Pack,
    problem: ProblemSpec,
    design: Row,
    calls: list[Row] | None,
    pins: list[str],
    seen: set[str],
) -> tuple[Row, list[VerificationReceipt]]:
    j = attempt.job
    status = read(j.directory / "status.json")
    if read(j.directory / "finished.json")["status_digest"] != canonical_sha256(status):
        raise ValueError("status changed")
    error = terminal_error(j, status, design)
    if error:
        raise ValueError(error)
    summary = status["summary"]
    if len(summary["legs"]) != summary["episodes_finished"]:
        raise ValueError("unmatched completed episodes")
    receipts: list[VerificationReceipt] = []
    try:
        score = bakeoff.observe_pool(
            j,
            pack,
            design["problem_digest"],
            fallback=pack.baseline,
            allow_episode_errors=True,
            allow_budget_stop=True,
        )
    except KeyError as exc:
        raise ValueError(f"{j.run_id}: missing receipt or incomplete coordinator records") from exc
    start = datetime.fromisoformat(status["started_at"]).timestamp()
    wall = datetime.fromisoformat(status["updated_at"]).timestamp() - start
    gains = score["improvements"]
    best = gains[-1]["attempt_id"] if gains else None
    elapsed = None
    turns: list[Row] = []
    for event in bakeoff.pool_events(j):
        data = event["payload"]
        if event["kind"] == "llm.turn":
            turns.append(data)
        if best and event["kind"] == "oracle.verdict" and data["attempt_id"] == best:
            elapsed = event["ts_ms"] / 1000 - start
    if wall < 0 or (best and (elapsed is None or not -0.001 <= elapsed <= wall)):
        raise ValueError("inconsistent coordinator timestamps")
    ids: list[str] = []
    unsigned: list[str] = []
    ledger_usage: dict[str, Row] = {}
    with file_view(j.directory / "ledger") as ledger:
        for path in (ledger / "transcripts").glob("*.json"):
            transcript = read(path)
            aid = transcript["attempt_id"]
            usage = transcript["transcript"].get("usage")
            if usage is not None:
                ledger_usage[aid] = dict(usage, rollout_id=score["observations"][aid]["rollout_id"])
        for aid, obs in score["observations"].items():
            if aid in seen:
                raise ValueError("reused attempt")
            seen.add(aid)
            patch = read(ledger / "attempts" / f"{aid}.json")["patch_diff"]
            for rid, wid in zip(obs["receipt_ids"], obs["witness_runs"], strict=True):
                r = VerificationReceipt.model_validate_json(
                    (ledger / "receipts" / f"{rid}.json").read_bytes()
                )
                if r.verdict != "pass" and r.signature_hex is None:
                    unsigned.append(rid)
                    continue
                if (
                    r.run_id != wid
                    or r.replayed_from_base_sha != problem.base_sha
                    or not verify_receipt_signature(
                        r,
                        trusted_pubkeys=pins,
                        require_signed=True,
                        expected_patch_sha256=sha256_text(patch),
                        expected_command_sha256=sha256_text(shlex.join(problem.verifier.command)),
                    )
                ):
                    raise ValueError("unsigned or untrusted Witness receipt")
                if not r.run_id or r.run_id in seen:
                    raise ValueError("reused Witness evidence")
                seen.add(r.run_id)
                ids.append(rid)
                receipts.append(r)
    return dict(
        **j.identity,
        started_at=attempt.started,
        fleet_started_at=status["started_at"],
        stop_reason=summary["stop_reason"],
        budget_capped=summary["stop_reason"] in CAP_STOPS,
        episodes_finished=summary["episodes_finished"],
        episodes_target=status["episodes_target"],
        failed_episodes=summary.get("errors", 0),
        quality=score["best_metric"],
        time_to_best_s=max(0, elapsed) if elapsed is not None else None,
        wall_s=wall,
        spend=spend(calls, status, turns, j.budget, ledger_usage),
        receipts=ids,
        unsigned_rejections=unsigned,
        gains=gains,
        **{k: summary[k] for k in COUNTERS},
    ), receipts


def costs(attempts: list[Row]) -> Row:
    measured = [r["spend"] for r in attempts if r["spend"] is not None]
    return dict(
        known_equiv_usd=math.fsum(r["equiv_usd"] for r in measured),
        known_paid_nusd=sum(r["paid_nusd"] for r in measured),
        unknown_attempts=len(attempts) - len(measured),
    )


def paired(
    s: Study, design: Row, rows: list[Row], direction: str, failures: Sequence[Row] = ()
) -> Row:
    arms = [arm for arm in definitions(s.parallel, s.scouts) if arm in s.arms]
    totals: Row = {}
    index: dict[tuple[str, int], Row] = {}
    for arm in arms:
        successes = [r for r in rows if r["arm"] == arm]
        failed = [r for r in failures if r["arm"] == arm]
        attempts = [*failed, *successes]
        totals[arm] = dict(
            failed_runs=len(failed),
            retries=len(attempts) - len({r["seed"] for r in attempts}),
            failed_episodes=sum(r.get("failed_episodes") or 0 for r in attempts),
            never_improved=sum(r["time_to_best_s"] is None for r in successes),
            **costs(attempts),
        )
        for r in successes:
            # A successful retry does not erase the cost of earlier attempts in its cell.
            spent = costs([r, *(f for f in failed if f["seed"] == r["seed"])])
            cell = (
                None
                if spent["unknown_attempts"]
                else dict(equiv_usd=spent["known_equiv_usd"], paid_nusd=spent["known_paid_nusd"])
            )
            index[arm, r["seed"]] = dict(r, spend=cell)
    comparisons: Row = {}
    for arm in arms[1:]:
        preferred = {
            "PSc": "P",
            "PScN": "PSc",
            "PScNM": "PScN",
            "PScNMR": "PScNM",
            "PScNMP": "PScNM",
        }.get(arm)
        control = preferred if preferred in arms else arms[0]
        seeds = [
            i
            for i in range(s.seed, s.seed + s.blocks)
            if (arm, i) in index and (control, i) in index
        ]
        pairs = [(index[arm, i], index[control, i]) for i in seeds]
        stats: Row = dict(
            control=control,
            paired_seeds=seeds,
            complete=len(pairs) == s.blocks,
            changed=[
                key
                for key, v in design["settings"][arm].items()
                if v != design["settings"][control][key]
            ],
        )
        for metric in ("quality", "time_to_best_s", "wall_s", "equiv_usd", "paid_nusd", *COUNTERS):

            def value(row: Row, key: str = metric) -> float | None:
                if key in row:
                    return row[key]
                return row["spend"][key] if row["spend"] else None

            deltas = [
                x - y
                for a, b in pairs
                if (x := value(a)) is not None and (y := value(b)) is not None
            ]
            stats[metric] = dict(pairs=len(deltas), variant_minus_control=deltas)
            if metric == "time_to_best_s":
                stats[metric].update(
                    note="only pairs where both arms improved; not evidence of an advantage",
                    never_improved={
                        name: totals[name]["never_improved"] for name in (control, arm)
                    },
                )
            if metric == "quality":
                stats[metric]["exploratory_win"] = False
                if len(pairs) < 8:
                    stats[metric]["note"] = "insufficient blocks for win claim"
                if not pairs:
                    continue
                directed = [d if direction == "maximize" else -d for d in deltas]
                test = bakeoff.paired_test(directed, alpha=0.05 / (len(s.arms) - 1))
                if len(pairs) < s.blocks or any(not a["spend"] or not b["spend"] for a, b in pairs):
                    test["significant"] = False
                    stats[metric]["incomplete"] = True
                signs = sign_test([(d > 0) - (d < 0) for d in directed])
                stats[metric].update(
                    test=test,
                    sign_counts={k: signs[k] for k in ("wins", "ties", "losses")},
                    exploratory_win=test["significant"],
                )
        comparisons[arm] = stats
    return dict(
        reference=arms[0],
        srps_exportable=design["srps_exportable"],
        arm_totals=totals,
        note="S versus P changes both concurrency and notes",
        settings=design["settings"],
        baseline=s.baseline,
        direction=direction,
        replicates=s.replicates,
        episodes=s.episodes,
        noise_floor_ratio=s.noise_floor_ratio,
        problem_digest=design["problem_digest"],
        runs=rows,
        paired=comparisons,
        sampling="order randomized, provider unseeded",
        promote=False,
    )


def export(
    s: Study,
    problem: ProblemSpec,
    report: Row,
    receipts: list[VerificationReceipt],
    args: argparse.Namespace,
) -> None:
    """SRPS v0.1 (#301). Each lock binds exactly one non-baseline patch."""
    if not (
        args.baseline_receipt and args.publisher_seed and args.code_commit and args.hostile_mutant
    ):
        raise ValueError(
            "export needs a signed baseline, publisher seed, code commit and hostile mutant digests"
        )
    if not s.hostile_mutants or args.hostile_mutant != s.hostile_mutants:
        raise ValueError(
            "--hostile-mutant values must match the study hostile-cmd digests in order"
        )
    if report["missing_cells"] or not receipts or report["study_spend"]["unknown_attempts"]:
        raise ValueError("missing receipts or unknown spend")
    if any(not row["spend"]["served_models"] for row in report["runs"]):
        raise ValueError("missing router served_model for publication")
    with TemporaryDirectory(dir=args.export.parent) as tmp:
        stage = Path(tmp) / "study"
        build_bundles(s, problem, report, receipts, args, stage)
        atomic_place_new(stage, args.export)


def build_bundles(
    s: Study,
    problem: ProblemSpec,
    report: Row,
    receipts: list[VerificationReceipt],
    args: argparse.Namespace,
    stage: Path,
) -> None:
    seed = bytes.fromhex(srps.read_input(args.publisher_seed, private=True).decode())
    public = ed25519.keypair_from_seed(seed).public_key_hex
    base = VerificationReceipt.model_validate_json(srps.read_input(args.baseline_receipt))
    if (
        not verify_receipt_signature(base, trusted_pubkeys=s.pins, require_signed=True)
        or base.verdict != "pass"
        or base.metric_value is None
        or abs(base.metric_value - s.baseline) > s.noise_floor_ratio * s.baseline
        or base.patch_sha256 != sha256_text("")
        or not base.hostile_attestations
        or base.hostile_set_sha256 != hostile_set_digest(args.hostile_mutant)
    ):
        raise ValueError("missing or invalid signed baseline")
    signed = {r.patch_sha256 for r in receipts if r.patch_sha256}
    patches = {r.patch_sha256 for r in receipts if r.patch_sha256 and r.verdict in ("pass", "fail")}
    if not patches:
        raise ValueError("no publishable PASS or FAIL receipt")
    omitted: list[str] = []
    if signed - patches:
        omitted.append(
            f"Patches omitted for lack of a PASS or FAIL receipt: {len(signed - patches)}"
        )
    if failed := report["failed_attempts"]:
        omitted.append(
            f"Failed Fleet runs excluded from the episode ledger: {len(failed)}. "
            "Their spend is included and the audit trace lists them."
        )
    traces = json.dumps(report, sort_keys=True)
    total = report["study_spend"]["known_equiv_usd"]
    for patch in sorted(patches):
        group = [r for r in receipts if r.patch_sha256 == patch]
        ids = {r.receipt_id for r in group}
        episodes: Row = {}
        totals = dict.fromkeys(
            (
                "promoted",
                "verified_not_promoted",
                "screened_out",
                "rejected",
                "no_patch",
                "infra_error",
            ),
            0,
        )
        for row in report["runs"]:
            legs = read(args.root / row["run_id"] / "status.json")["summary"]["legs"]
            for i, leg in enumerate(legs):
                aid = leg["attempt_id"]
                evidence = [r for r in receipts if r.attempt_id == aid]
                outcome = (
                    "screened_out" if leg.get("stop_reason") == "screen_rejected" else "no_patch"
                )
                if aid:
                    outcome = "rejected"
                elif leg.get("stop_reason") in ("llm_error", "worker_error"):
                    outcome = "infra_error"
                if evidence:
                    outcome = (
                        "verified_not_promoted"
                        if all(r.verdict == "pass" for r in evidence)
                        else "rejected"
                    )
                    if any(g["attempt_id"] == aid for g in row["gains"]):
                        outcome = "promoted"
                totals[outcome] += 1
                episodes[f"{row['run_id']}.{i}"] = dict(
                    outcome=outcome,
                    hypothesis="coordination changes verified quality",
                    conditions=f"{row['arm']} block {row['seed']}",
                    evidence=aid or leg["stop_reason"],
                    retry="paired blocks",
                    receipts=[r.receipt_id for r in evidence if r.receipt_id in ids],
                )
        # Claims concern observations only, not a win or independent replication.
        claims: Row = {}
        lines: list[str] = []
        for i, r in enumerate(group):
            if r.verdict not in ("pass", "fail"):
                continue
            claims[f"r{i}"] = dict(
                tier="executable",
                status="supported" if r.verdict == "pass" else "refuted",
                evidence=[dict(receipt_id=r.receipt_id)],
            )
            lines.append(f"Witness {r.verdict.value} for {r.attempt_id} [r{i}]")
        if not claims:
            raise ValueError("no publishable PASS or FAIL for patch")
        bundle = srps.Bundle.model_validate(
            dict(
                metadata=dict(
                    schema="swarmlab-srps/v0.1",
                    version=1,
                    parent_publication_id=None,
                    track_class="executable",
                    track_id=problem.problem_id,
                    topic="Coordination ablation",
                    created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    swarm=dict(
                        code_commit=args.code_commit,
                        models=[
                            dict(served_model=m, role="builder")
                            for m in sorted(
                                {
                                    name
                                    for row in report["runs"]
                                    for name in row["spend"]["served_models"]
                                }
                            )
                        ],
                        episodes=len(episodes),
                        spend_basis="router equiv_cost_usd at list prices, entire study, not cash paid",
                        spend_usd=format(Decimal(str(total)), "f"),
                    ),
                    heldout=dict(status="public_benchmark", split_sha256=None, sealed_runs=0),
                    limitations=[
                        "Exploratory only; one receipt per observation claim",
                        "Study ledger and spend repeated per patch; other patches have sibling locks",
                        *omitted,
                    ],
                ),
                report="\n".join(lines),
                corpus=dict(sources={}, registry={}),
                graph=dict(conflicts="See every Witness outcome", claims=claims),
                ledger=dict(started=len(episodes), totals=totals, episodes=episodes),
                harness=dict(
                    repo_url=problem.repo_url,
                    base_commit=problem.base_sha,
                    problem_id=problem.problem_id,
                    patch_sha256=patch,
                    verifier_command=list(problem.verifier.command),
                    metric=problem.verifier.metric_key,
                    direction=problem.verifier.direction.value,
                    environment_digest=base.environment_digest,
                    dataset_digests=[],
                    replicate_count=1,
                    noise_floor=s.noise_floor_ratio * s.baseline,
                    baseline_metric=s.baseline,
                    hostile_mutants=args.hostile_mutant,
                ),
                audit=dict(checks={}, baseline_receipt_id=base.receipt_id, traces=[traces]),
                receipts=[base, *group],
            )
        )
        digest = srps.component_digests(bundle)[srps.LOCK]
        for key in ("baseline", "hostile_mutants"):
            bundle.audit.checks[key] = srps.Check(
                version="signed-witness-v1", inputs=[digest, base.receipt_id], result="pass"
            )
        dest = stage if len(patches) == 1 else stage / patch
        if len(patches) > 1:
            stage.mkdir(exist_ok=True)
        srps.build_srps_bundle(bundle, dest, seed)
        result = srps.verify_srps_bundle(
            dest, trusted_publisher_keys=[public], trusted_witness_keys=s.pins
        )
        if result.exit_code:
            raise ValueError(f"SRPS verification failed: {result.codes}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("study", type=Path)
    parser.add_argument("--root", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--allow-non-exportable", action="store_true")
    parser.add_argument(
        "--blocks", type=int, help="override the study block count (pilot runs allowed)"
    )
    mode.add_argument("--report", action="store_true")
    mode.add_argument("--export", type=Path)
    parser.add_argument(
        "--total-budget",
        type=Decimal,
        help="USD cap for the entire planned study, including completed arms",
    )
    parser.add_argument("--router-events", type=Path)
    parser.add_argument("--publisher-seed", type=Path)
    parser.add_argument("--baseline-receipt", type=Path)
    parser.add_argument("--code-commit")
    parser.add_argument("--hostile-mutant", action="append")
    args = parser.parse_args(argv)
    try:
        if args.allow_non_exportable and not args.live:
            parser.error("--allow-non-exportable requires --live")
        if args.retry_failed and not args.live:
            parser.error("--retry-failed requires --live")
        # Evidence readers refuse symlinks, so do not pay for runs below one.
        args.root = args.root.resolve()
        config = read(args.study)
        if args.blocks is not None:
            config["blocks"] = args.blocks
        s = Study.model_validate(config)
        problem, jobs, design = plan(s, args.root)
        if args.live:
            if args.total_budget is None:
                parser.error("--live requires --total-budget")
            failures = run(
                s,
                jobs,
                design,
                args.root,
                args.total_budget,
                retry_failed=args.retry_failed,
                allow_non_exportable=args.allow_non_exportable,
            )
            if failures:
                print(json.dumps(dict(failed=failures)), file=sys.stderr)
                return 1
        elif args.report or args.export:
            if not args.router_events or read(args.root / "plan.json") != design:
                parser.error("need matching plan and --router-events")
            report, receipts = evaluate(s, problem, jobs, design, args.router_events)
            if args.export:
                export(s, problem, report, receipts, args)
            print(json.dumps(report, indent=2, allow_nan=False))
            return int(bool(report["missing_cells"] or report["study_spend"]["unknown_attempts"]))
        else:
            print(json.dumps(design, indent=2, allow_nan=False))
        return 0
    except FileNotFoundError:
        parser.error("missing input, interrupted claim or missing receipt")
    except bakeoff.ARTIFACT_ERRORS as exc:
        parser.error(
            str(exc)
            if type(exc) in (ValueError, bakeoff.InvalidPool)
            else f"invalid configuration or artifacts ({type(exc).__name__})"
        )


if __name__ == "__main__":
    raise SystemExit(main())
