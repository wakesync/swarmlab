#!/usr/bin/env python3
"""Frozen FleetRunner verifier for problems/asr-turn-taking-pack-v1.

Evaluates a causal streaming policy (defaulting to the sibling target file for
the selected task's family: ``target.py`` for ``joint_turn_policy``,
``target_streaming_vad.py``, ``target_eot_endpointing.py``, or
``target_bargein_backchannel.py``) under the AST/size sandbox guard,
multi-cohort quality gates (public, jitter, OOD), and strict prefix-invariance
causality probe, then emits a single-line JSON object on stdout compatible with
SwarmLab's ``json_stdout`` Witness parser.

Exit codes:
  0: candidate passed all gates and causality probes
  1: candidate rejected (invalid_source, causality_violation, invalid_action, quality_gate)
  4: usage, task selection, firewall, or file I/O failure
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from collections.abc import Generator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import NoReturn

_PACK_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PACK_DIR.parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from swarmlab.adapters import asr_turn_taking_pack as pack  # noqa: E402


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(4, "invalid arguments\n")


class _CandidateFormatError(ValueError):
    """Candidate file failed size or encoding constraints."""

    def __init__(self, message: str, *, digest: str = "") -> None:
        super().__init__(message)
        self.digest = digest


_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def _open_parent(path: Path) -> Generator[int]:
    if not path.name or ".." in path.parts:
        raise ValueError("invalid path")
    fd = os.open(path.anchor or ".", _DIR_FLAGS)
    try:
        for part in path.parts[bool(path.anchor) : -1]:
            nxt = os.open(part, _DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = nxt
        yield fd
    finally:
        os.close(fd)


def _read_candidate_bytes(path: Path) -> bytes:
    with _open_parent(path) as folder:
        fd = os.open(
            path.name,
            os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_NOCTTY,
            dir_fd=folder,
        )
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("not a regular file")
            raw = stream.read(pack.MAX_CANDIDATE_BYTES + 1)
            if len(raw) > pack.MAX_CANDIDATE_BYTES:
                raise _CandidateFormatError(
                    "candidate exceeds byte limit", digest=hashlib.sha256(raw).hexdigest()
                )
            return raw


def _decode_candidate(raw: bytes) -> str:
    try:
        return raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise _CandidateFormatError(
            "candidate must be pure ASCII", digest=hashlib.sha256(raw).hexdigest()
        ) from exc


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        prog="bench.py",
        description="Frozen FleetRunner verifier for asr-turn-taking-pack-v1.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--task",
        default=pack.DEFAULT_TASK_ID,
        help=f"Task ID or canonical ID (default: {pack.DEFAULT_TASK_ID}).",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=None,
        help="Optional path to candidate source (default: sibling target file for task family).",
    )
    parser.add_argument(
        "--allow-held-out",
        action="store_true",
        help="Explicit opt-in required to evaluate held_out tasks.",
    )
    parser.add_argument(
        "--replay-seeds",
        nargs=2,
        type=int,
        default=None,
        metavar=("JITTER_SEED", "OOD_SEED"),
        help="Optional deterministic pair of 63-bit replay seeds.",
    )
    args = parser.parse_args(argv)

    try:
        task = pack.load_task(args.task, allow_held_out=args.allow_held_out)
        seeds: pack.Seeds | None = (
            None if args.replay_seeds is None else (args.replay_seeds[0], args.replay_seeds[1])
        )
        if seeds is not None:
            pack.validate_replay_seeds(seeds)
        candidate_path = (
            _PACK_DIR / pack.target_filename_for_family(task.family)
            if args.candidate is None
            else args.candidate
        )
    except ValueError:
        sys.stderr.write("verification unavailable\n")
        return 4

    try:
        raw_bytes = _read_candidate_bytes(candidate_path)
        source = _decode_candidate(raw_bytes)
    except _CandidateFormatError as exc:
        payload = pack.format_rejected_json(
            task,
            error="invalid_source",
            reason=str(exc),
            candidate_sha256=exc.digest,
            seeds=seeds,
        )
        sys.stdout.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        return 1
    except (OSError, ValueError):
        sys.stderr.write("verification unavailable\n")
        return 4

    try:
        result = pack.verify_candidate(
            task.task_id,
            source,
            allow_held_out=args.allow_held_out,
            replay_seeds=seeds,
        )
    except (OSError, ValueError, OverflowError):
        sys.stderr.write("verification unavailable\n")
        return 4

    payload = pack.format_fleet_stdout(task, source, result)
    sys.stdout.write(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
    if result.elapsed_ns is not None:
        duration_ns = result.frame_count * pack.FRAME_MS * 1_000_000
        measured = (
            str(Fraction(duration_ns, result.elapsed_ns))
            if result.elapsed_ns > 0
            else "unavailable"
        )
        sys.stderr.write(
            f"measured_ns={result.elapsed_ns} frames={result.frame_count} "
            f"measured_rtfx={measured}\n"
        )
    return 0 if result.verdict == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
