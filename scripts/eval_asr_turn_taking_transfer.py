"""Evaluate the promoted patch of one asr-turn-taking-pack-v1 run on held-out tasks.

Default in-repo mode: pipeline smoke only until the pack is decoupled from the swarmlab repo: agents
with a full checkout can read the reference policies, so a score is no model result.

1. Take the frontier winner from the run's ledger. Its Witness receipts must be signed
   by a pinned key and bind this problem, base commit, patch and verifier command.
2. Check out the base commit, apply the patch and reproduce the signed train score with
   the unchanged verifier command.
3. With --allow-held-out, score patch and baseline on the held-out tasks of the same
   family, per cohort (public, jitter, ood).

The ledger is only read. Held-out rows are numbered, not named, and go only to --out,
which must lie outside every ledger. Never feed that file back into a run.

A held-out task counts as improved if the patch passes all gates, the pack calls it
improved (lower quality loss) and turn_taking_loss falls below that task's own baseline by
more than max(min_delta, abs(baseline) * noise_floor_ratio), pooled and in every cohort.

Exit 0: done, and the patch improved every held-out task if they were opened. Exit 1: it
did not, or a saved transcript of the run names one of them. Exit 4: refused, no report.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.adapters import asr_standalone
from swarmlab.adapters import asr_turn_taking_pack as pack
from swarmlab.cluster import fleet_runner
from swarmlab.contracts import Attempt, EvidenceLevel, LedgerStore, ProblemSpec
from swarmlab.contracts.ledger import LedgerError
from swarmlab.contracts.ledger_db import DB_NAME
from swarmlab.contracts.witness_output import observe_verifier_output
from swarmlab.core.relay import Policy, SeedCandidate
from swarmlab.harness import live_agent
from swarmlab.harness.live_agent import (
    measured_candidate,
    sha256_utf8,
)

ROOT = Path(__file__).resolve().parents[1]
FLOORS = {level.name.lower(): level for level in EvidenceLevel if level >= EvidenceLevel.LIMITED}
COHORTS = ("public", "jitter", "ood")
USE = "pipeline smoke only until the pack is decoupled from the swarmlab repo"
SCOPE = (
    "The pack is public and synthetic (public_control_synthetic). This is transfer to tasks "
    "the run was not scored on, not a blind evaluation: agents that can read the repository "
    "can also read the generator and the reference policies. public, jitter and ood are "
    "cohorts inside every task, so the patch was already scored on all three for its train task."
)


# These are internal runner interfaces, not independent implementations. Pin
# their contracts here so offline replay never invokes the ledger initializer.
class Frontier(Protocol):
    seed: SeedCandidate | None
    batches: list[list[str]]

    def extend(self, raw: Sequence[object]) -> None: ...


parse_keys: Callable[[Sequence[str]], dict[str, str] | tuple[str, ...] | None] = vars(fleet_runner)[
    "_parse_trusted_witness_pubkeys"
]
new_frontier: Callable[..., Frontier] = vars(live_agent)["_FrontierReplay"]
raw_batches: Callable[[sqlite3.Connection, ProblemSpec], Sequence[object]] = vars(live_agent)[
    "_raw_batches"
]


class Refused(ValueError):
    """The evidence, the inputs or the output path are not acceptable."""


def load_problem(path: Path, standalone: bool = False) -> tuple[ProblemSpec, pack.Task, pack.Seeds]:
    """Accept only a spec the pack itself builds, so no field can be loosened."""
    problem = ProblemSpec.model_validate_json(path.read_text(encoding="utf-8"))
    command = problem.verifier.command
    try:
        task = pack.load_task(command[command.index("--task") + 1])
        at = command.index("--replay-seeds")
        seeds = (int(command[at + 1]), int(command[at + 2]))
        build = asr_standalone.build_problem if standalone else pack.build_asr_turn_taking_problem
        expected = build(
            task_id=task.task_id,
            base_sha=problem.base_sha,
            repo_url=problem.repo_url,
            replay_seeds=seeds,
        )
    except (ValueError, IndexError):
        raise Refused("--problem is not a train task of this pack") from None
    if problem != expected:
        raise Refused("--problem differs from the spec this pack builds for its task")
    return problem, task, seeds


def check_out(out: Path, ledger: Path) -> Path:
    out = out.resolve()
    if out.exists():
        raise Refused("--out already exists")
    if any(p == ledger.resolve() or (p / DB_NAME).exists() for p in out.parents):
        raise Refused("--out must not lie inside a ledger")
    if not out.parent.is_dir():
        raise Refused("the directory of --out does not exist")
    return out


def load_winner(
    args: argparse.Namespace, problem: ProblemSpec, keys: tuple[str, ...]
) -> tuple[Attempt, float, list[str]]:
    """The frontier winner, its signed score and the receipts of the batch that promoted it."""
    if not (args.ledger / DB_NAME).is_file():
        raise Refused(f"--ledger has no {DB_NAME}")
    # A read-only SQLite connection can still create or change a WAL index. Copy
    # the finished run first, never attaching SQLite to the original directory.
    with tempfile.TemporaryDirectory(prefix="asr-ledger-") as tmp:
        root = Path(tmp).resolve()
        db = args.ledger / DB_NAME
        wal = db.with_name(DB_NAME + "-wal")
        journal = db.with_name(DB_NAME + "-journal")

        def fingerprint() -> list[tuple[int, int, int]]:
            if journal.exists() or db.is_symlink() or wal.is_symlink():
                raise Refused("unsafe or unfinished ledger")
            return [
                (st.st_ino, st.st_size, st.st_mtime_ns)
                for p in (db, wal)
                if p.exists()
                for st in (p.stat(),)
            ]

        before = fingerprint()
        for path in (db, wal):
            if path.exists():
                shutil.copyfile(path, root / path.name)
        if before != fingerprint():
            raise Refused("ledger changed during snapshot")
        with closing(sqlite3.connect((root / DB_NAME).as_uri() + "?mode=ro", uri=True)) as source:
            return replay(args, problem, keys, source, root / "snapshot")


def replay(
    args: argparse.Namespace,
    problem: ProblemSpec,
    keys: tuple[str, ...],
    source: sqlite3.Connection,
    root: Path,
) -> tuple[Attempt, float, list[str]]:
    # LedgerStore expects a rollback journal. Materialize committed pages only.
    root.mkdir()
    with closing(sqlite3.connect(root / DB_NAME)) as snapshot:
        source.backup(snapshot)
        snapshot.execute("PRAGMA journal_mode=DELETE")
    store = LedgerStore(root)
    if store.load_problem(problem.problem_id) != problem:
        raise Refused("the ledger was written for a different version of this problem")
    floor = FLOORS[args.evidence_floor]
    frontier = new_frontier(
        problem,
        floor,
        Policy(args.min_delta, args.noise_floor_ratio, args.min_witness_replicates),
        None,
        trusted_witness_pubkeys=keys,
        require_signed=True,
    )
    frontier.extend(raw_batches(source, problem))
    seed, batches = frontier.seed, frontier.batches
    if seed is None:
        raise Refused("no promoted patch with valid receipts from the pinned Witness keys")
    attempt = store.load_attempt(seed.attempt_id)
    stored = {r.receipt_id: r for r in store.list_receipts(problem.problem_id)}
    # A patch gets one try with a full quorum, so the first batch that yields the seed decided.
    deciding = next(
        batch
        for batch in batches
        if len(batch) >= args.min_witness_replicates
        and seed
        == measured_candidate(
            problem,
            attempt,
            [stored[receipt_id] for receipt_id in batch],
            floor,
            trusted_witness_pubkeys=keys,
            require_signed=True,
        )
    )
    return attempt, seed.metric, deciding


def run(command: list[str], cwd: Path, *, stdin: str | None = None) -> tuple[int, str]:
    done = subprocess.run(
        command, cwd=cwd, input=stdin, capture_output=True, text=True, timeout=600, check=False
    )
    return done.returncode, done.stdout


def checkout(repo: Path, problem: ProblemSpec, patch: str, dest: Path) -> tuple[Path, Path]:
    """Return the patched target and a copy of the baseline target at the pinned commit."""
    if not pack.validate_candidate_patch(patch, problem=problem).ok:
        raise Refused("the patch touches something other than the editable target")
    steps: list[tuple[list[str], str | None]] = [
        (["clone", "-q", "--shared", "--no-checkout", str(repo.resolve()), str(dest)], None),
        (["-C", str(dest), "checkout", "-q", "--detach", problem.base_sha], None),
    ]
    for args, stdin in steps:
        if run(["git", *args], dest.parent, stdin=stdin)[0]:
            raise Refused("--repo cannot provide the pinned base commit")
    target = dest / problem.allowed_paths[0]
    baseline = dest.parent / "baseline.py"
    baseline.write_bytes(target.read_bytes())
    if run(["git", "-C", str(dest), "apply", "-"], dest.parent, stdin=patch)[0]:
        raise Refused("the patch does not apply to the pinned base commit")
    return target, baseline


def reproduce(problem: ProblemSpec, tree: Path) -> float:
    command = problem.verifier.command
    code, stdout = run([sys.executable, *command[1:]], tree)
    seen = observe_verifier_output(
        stdout,
        exit_code=code,
        timed_out=False,
        command=command,
        problem_id=problem.problem_id,
        metric_key=problem.verifier.metric_key,
        parse_mode=problem.verifier.parse_mode,
    )
    if seen.outcome != "pass" or seen.metric_value is None:
        raise Refused("the patch does not pass the train verifier here")
    return seen.metric_value


def score(tree: Path, task: pack.Task, source: Path, seeds: pack.Seeds) -> dict[str, Any]:
    """Score one source with the pinned commit's own code. Returns floats per cohort."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp).resolve() / "report"
        command = [sys.executable, "-B", "scripts/verify_asr_turn_taking.py"]
        command += ["--task", task.task_id, "--candidate", str(source), "--out-dir", str(out)]
        command += ["--replay-seeds", str(seeds[0]), str(seeds[1])]
        if task.never_train:
            command.append("--allow-held-out")
        code, _ = run(command, tree)
        if code not in (0, 1):
            raise Refused("the pinned commit could not score a task")
        raw = json.loads((out / "report.json").read_text(encoding="utf-8"))

    def floats(row: dict[str, Any]) -> dict[str, float]:
        return {k: float(Fraction(v)) for k, v in row.items() if k != "niche"}

    return {
        "verdict": raw["verdict"],
        "error": raw["error"],
        "improved": raw["improved"],
        "pooled": floats(raw["metrics"]) if raw["metrics"] else None,
        "cohorts": {name: floats(row) for name, row in raw["cohorts"].items()},
    }


def compare(
    tree: Path, task: pack.Task, target: Path, baseline: Path, seeds: pack.Seeds
) -> dict[str, Any]:
    return {
        "variant": task.variant,
        "candidate": score(tree, task, target, seeds),
        "baseline": score(tree, task, baseline, seeds),
    }


def improves(row: dict[str, Any], delta: float, ratio: float) -> bool:
    """The transfer decision for one task. A missing score is never a success."""
    candidate, baseline = row["candidate"], row["baseline"]
    if not candidate["improved"] or candidate["verdict"] != "pass" or baseline["verdict"] != "pass":
        return False
    for key in ("pooled", *COHORTS):
        a = candidate["pooled"] if key == "pooled" else candidate["cohorts"].get(key)
        b = baseline["pooled"] if key == "pooled" else baseline["cohorts"].get(key)
        if not a or not b:
            return False
        reference = b["turn_taking_loss"]
        if not a["turn_taking_loss"] < reference - max(delta, abs(reference) * ratio):
            return False
    return True


def by_cohort(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """Mean turn_taking_loss over tasks. None if a source produced no score on some task."""

    def mean(side: str, cohort: str) -> float | None:
        cells = [cast(dict[str, Any], row[side]["cohorts"]).get(cohort) for row in rows]
        losses = [cell["turn_taking_loss"] for cell in cells if cell]
        return sum(losses) / len(rows) if len(losses) == len(rows) else None

    return {c: {side: mean(side, c) for side in ("candidate", "baseline")} for c in COHORTS}


def names_seen(ledger: Path, tasks: list[pack.Task]) -> tuple[bool | None, dict[str, int]]:
    """Whether a saved file of the run names a held-out task, and how many were scanned.

    These files are optional. With none of them the answer is None: unknown, not clean.
    """
    files = {
        kind: sorted((ledger / kind).glob("*.json*")) for kind in ("transcripts", "trajectories")
    }
    scanned = {kind: len(paths) for kind, paths in files.items()}
    if not any(scanned.values()):
        return None, scanned
    names = [task.task_id.encode() for task in tasks]
    found = any(
        name in data
        for paths in files.values()
        for path in paths
        for data in (path.read_bytes(),)
        for name in names
    )
    return found, scanned


def evaluate(args: argparse.Namespace) -> tuple[Path, dict[str, Any], bool]:
    # Receipts carry no host name, so HOST=64HEX pins the key exactly as in the runner.
    parsed = parse_keys(args.witness_pubkey)
    if not parsed:
        raise Refused("missing --witness-pubkey")
    keys = tuple(parsed.values()) if isinstance(parsed, dict) else parsed
    out = check_out(args.out, args.ledger)
    problem, task, seeds = load_problem(args.problem, args.standalone)
    if args.standalone:
        asr_standalone.verify_standalone(args.repo, problem.base_sha)
    attempt, signed, receipts = load_winner(args, problem, keys)
    report: dict[str, Any] = {
        "schema": "swarmlab.asr-turn-taking-transfer.v1",
        "mode": "standalone" if args.standalone else "in-repo",
        "use": "standalone synthetic transfer" if args.standalone else USE,
        "scope": "Public synthetic generator and scoring code; not a blind evaluation."
        if args.standalone
        else SCOPE,
        "problem_id": problem.problem_id,
        "family": task.family,
        "base_sha": problem.base_sha,
        "replay_seeds": list(seeds),
        "attempt_id": attempt.attempt_id,
        "patch_sha256": sha256_utf8(attempt.patch_diff),
        "deciding_receipt_ids": receipts,
        "selection": {
            "evidence_floor": args.evidence_floor,
            "min_witness_replicates": args.min_witness_replicates,
            "min_delta": args.min_delta,
            "noise_floor_ratio": args.noise_floor_ratio,
        },
        "witness_pubkeys": list(keys),
        "held_out": None,
    }
    ok = True
    with tempfile.TemporaryDirectory(prefix="asr-transfer-") as tmp:
        tree = Path(tmp).resolve() / "tree"
        target, baseline = checkout(args.repo, problem, attempt.patch_diff, tree)
        local = reproduce(problem, tree)
        if local != signed:
            raise Refused(f"train score {local} does not reproduce the signed score {signed}")
        scoring_tree = ROOT if args.standalone else tree
        report["train"] = {
            "signed_score": signed,
            "reproduced_score": local,
            **compare(scoring_tree, task, target, baseline, seeds),
        }
        if args.allow_held_out:
            tasks = [
                t
                for t in pack.load_tasks("held_out", allow_held_out=True)
                if t.family == task.family
            ]
            rows = [compare(scoring_tree, t, target, baseline, seeds) for t in tasks]
            seen, scanned = names_seen(args.ledger, tasks)
            for row in rows:
                row["improved"] = improves(row, args.min_delta, args.noise_floor_ratio)
            transferred = bool(rows) and all(row["improved"] for row in rows)
            ok = transferred and not seen
            report["held_out"] = {
                "transferred": transferred,
                "margin": {
                    "min_delta": args.min_delta,
                    "noise_floor_ratio": args.noise_floor_ratio,
                },
                "named_in_run_transcripts": seen,
                "run_files_scanned": scanned,
                "tasks_passed": sum(row["candidate"]["verdict"] == "pass" for row in rows),
                "tasks_improved": sum(row["improved"] for row in rows),
                "tasks_total": len(rows),
                "mean_turn_taking_loss": by_cohort(rows),
                "tasks": rows,
            }
    return out, report, ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--ledger", required=True, type=Path, help="Ledger of the finished run.")
    parser.add_argument("--problem", required=True, type=Path, help="Spec file the run used.")
    parser.add_argument(
        "--witness-pubkey",
        required=True,
        action="append",
        help="Trusted Witness key, 64HEX or HOST=64HEX as in the run (repeatable).",
    )
    parser.add_argument("--out", required=True, type=Path, help="New report file.")
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Replay a train-only export and score transfer with this checkout.",
    )
    parser.add_argument("--repo", type=Path, default=ROOT, help="Local clone with the base commit.")
    parser.add_argument(
        "--allow-held-out", action="store_true", help="Open the held-out tasks of this family."
    )
    # These four select the winner. Give the same values as the run. The last two are also
    # the margin a held-out task must clear.
    parser.add_argument("--evidence-floor", choices=tuple(FLOORS), default="limited")
    parser.add_argument("--min-witness-replicates", type=int, default=1)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--noise-floor-ratio", type=float, default=0.0)
    args = parser.parse_args(argv)
    try:
        out, report, ok = evaluate(args)
        with out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    except (LedgerError, sqlite3.Error, OSError, ValueError, subprocess.SubprocessError) as exc:
        # Only our own messages: a subprocess error would quote a held-out task name.
        reason = str(exc) if isinstance(exc, Refused) else type(exc).__name__
        print(f"error: {reason}", file=sys.stderr)
        return 4
    held_out = report["held_out"]
    summary = {
        "attempt_id": report["attempt_id"],
        "train_score_reproduced": report["train"]["reproduced_score"],
        "held_out": held_out and {k: v for k, v in held_out.items() if k != "tasks"},
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
