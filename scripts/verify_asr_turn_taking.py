"""Offline verification of a synthetic streaming policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import stat
import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.adapters import asr_turn_taking_pack as pack
from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.secret_guard import detect_credential, detect_in_object

NOTICE = (
    (
        pack.__doc__
        or "Unsigned synthetic only. Not a sandbox. Supply an isolated Witness guest with resource limits. Public splits, finite probes only. No real speech transfer or spend."
    )
    + """
Supply a trusted output parent and one ASCII Python function, e.g.:
"""
    + pack.REFERENCES["streaming_vad"]
    + """
Frame indices: energy, pitch, flux, running silence in ms. Output: speech bool,
endpoint pulse bool, overlap int (0 none, 1 barge, 2 backchannel), next state
(four integers 0..65535, initially zero). One tuple return with literal
frame and state indices, bool or 0..65535 literals, comparisons,
+/- and conditional expressions only. Max 2048 bytes and 128 return AST nodes.
Seeds in order: jitter, OOD. Timing is diagnostic only on stderr.
The interface prevents look-ahead by construction. No submission can trigger
causality_violation: probes self-check the runner, including state.
On publication failure a hidden .asr- staging directory may remain in the
trusted parent; inspect it before manual cleanup. Never reuse a target.
Improvement excludes operation cost; ranking includes it.
Both pooled and individual cohorts must pass. See score() for metric definitions.
Rates, loss and operation-based rtfx are exact rational strings.
Exit 0 pass, 1 candidate failure, 4 usage, selection or I/O failure.
"""
)


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(4, "invalid arguments\n")


_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def parent(path: Path) -> Generator[int]:
    if not path.name or ".." in path.parts:
        raise ValueError("invalid path")
    fd = os.open(path.anchor or ".", _DIR)
    try:
        for part in path.parts[bool(path.anchor) : -1]:
            nxt = os.open(part, _DIR, dir_fd=fd)
            os.close(fd)
            fd = nxt
        yield fd
    finally:
        os.close(fd)


def read_source(path: Path) -> str:
    with parent(path) as folder:
        fd = os.open(
            path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_NOCTTY, dir_fd=folder
        )
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("not regular")
            raw = f.read(pack.MAX_CANDIDATE_BYTES + 1)
            if len(raw) > pack.MAX_CANDIDATE_BYTES:
                raise ValueError("too large")
            return raw.decode("ascii")


def publish(path: Path, report: dict[str, object]) -> None:
    text = json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if detect_in_object(report) or detect_credential(text):
        raise ValueError("unsafe report")
    with parent(path) as folder:
        staging = ".asr-" + secrets.token_hex(16)
        root = Path(f"/proc/self/fd/{folder}")
        # Never clean up by name after failure; the caller owns the parent.
        os.mkdir(staging, 0o700, dir_fd=folder)
        fd = os.open(staging, _DIR, dir_fd=folder)
        try:
            file = os.open(
                "report.json",
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=fd,
            )
            with os.fdopen(file, "w", encoding="ascii") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.fsync(fd)
            if not os.path.samestat(
                os.fstat(fd), os.stat(staging, dir_fd=folder, follow_symlinks=False)
            ):
                raise ValueError("staging changed")
            atomic_place_new(root / staging, root / path.name)
            os.fsync(folder)
        finally:
            os.close(fd)


def metrics(row: pack.Metrics | None) -> dict[str, object] | None:
    if row is None:
        return None
    values = {k: str(v) if isinstance(v, Fraction) else v for k, v in asdict(row).items()}
    return {**values, "niche": row.niche, "quality_loss": str(row.quality_loss)}


def main(argv: list[str] | None = None) -> int:
    parser = Parser(
        prog="verify_asr_turn_taking.py",
        description=NOTICE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--task", help="e.g. train_streaming_vad_0")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--allow-held-out", action="store_true")
    parser.add_argument("--replay-seeds", nargs=2, type=int)
    parser.add_argument(
        "--json-stdout",
        action="store_true",
        help="Emit single-line FleetRunner json_stdout to stdout.",
    )
    parser.add_argument(
        "--emit-problem-json",
        action="store_true",
        help="Emit a FleetRunner ProblemSpec JSON object to stdout and exit.",
    )
    parser.add_argument(
        "--base-sha",
        default="0" * 40,
        help="Base commit SHA for --emit-problem-json (default: 40 zeros).",
    )
    parser.add_argument(
        "--repo-url",
        default=pack.DEFAULT_REPO_URL,
        help="Repository URL for --emit-problem-json.",
    )
    args = parser.parse_args(argv)
    if args.emit_problem_json:
        if args.allow_held_out or args.candidate is not None or args.out_dir is not None:
            print("invalid arguments", file=sys.stderr)
            return 4
        try:
            task_id = pack.DEFAULT_TASK_ID if args.task is None else args.task
            seeds = (
                pack.DEFAULT_REPLAY_SEEDS
                if args.replay_seeds is None
                else (args.replay_seeds[0], args.replay_seeds[1])
            )
            problem = pack.build_asr_turn_taking_problem(
                task_id=task_id,
                base_sha=args.base_sha,
                repo_url=args.repo_url,
                replay_seeds=seeds,
            )
            print(
                json.dumps(
                    problem.model_dump(mode="json"),
                    sort_keys=True,
                    indent=2,
                    allow_nan=False,
                )
            )
        except ValueError:
            print("verification unavailable", file=sys.stderr)
            return 4
        return 0
    if (
        args.task is None
        or args.candidate is None
        or (args.out_dir is None and not args.json_stdout)
    ):
        print("invalid arguments", file=sys.stderr)
        return 4
    try:
        task = pack.load_task(args.task, allow_held_out=args.allow_held_out)
        source = read_source(args.candidate)
        seeds = None if args.replay_seeds is None else (args.replay_seeds[0], args.replay_seeds[1])
        result = pack.verify_candidate(
            task.task_id, source, allow_held_out=args.allow_held_out, replay_seeds=seeds
        )
        if args.out_dir is not None:
            publish(
                args.out_dir,
                {
                    "notice": NOTICE,
                    "task": task.canonical_id,
                    "never_train": task.never_train,
                    "candidate_sha256": hashlib.sha256(source.encode()).hexdigest(),
                    "seeds": result.seeds,
                    "verdict": result.verdict,
                    "error": result.error,
                    "improved": result.improved,
                    "metrics": metrics(result.metrics),
                    "baseline": metrics(result.baseline),
                    "cohorts": {
                        key: metrics(m)
                        for key, m in zip(
                            ("public", "jitter", "ood") if result.cohorts else (),
                            result.cohorts,
                            strict=True,
                        )
                    },
                    "frames": result.frame_count,
                },
            )
        if args.json_stdout:
            payload = pack.format_fleet_stdout(task, source, result)
            print(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False))
    except (OSError, ValueError, OverflowError):
        print("verification unavailable", file=sys.stderr)
        return 4
    if result.elapsed_ns is not None:
        duration = result.frame_count * pack.FRAME_MS * 1_000_000
        measured = (
            str(Fraction(duration, result.elapsed_ns)) if result.elapsed_ns > 0 else "unavailable"
        )
        print(
            f"measured_ns={result.elapsed_ns} frames={result.frame_count} measured_rtfx={measured}",
            file=sys.stderr,
        )
    return 0 if result.verdict == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
