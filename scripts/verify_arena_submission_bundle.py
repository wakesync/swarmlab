#!/usr/bin/env python3
"""Verify one Arena submission bundle offline and publish a new JSON and Markdown verdict.

Trusted keys and pins come from these arguments and from the problems/ directory of this
checkout, never from the bundle. Nothing is submitted and no bundle code runs.

A receipt may spell verified_at in any way that gives the same instant, to the microsecond.
A board must pass as a whole: a missing pin for another problem on it is REFUSED.

The output directory must not exist yet. It appears in one step with both files in it, so a
reader never sees one without the other.

Exit codes:
    0  ADMITTED
    1  REFUSED
    2  INCOMPLETE: a bundle file, trusted key or trusted pin is missing
    4  bad arguments, unusable checkout, or the verdict could not be written
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spec_lock import check_all_problem_locks
from swarmlab.contracts import EvidenceLevel
from swarmlab.mcp.board_signer import PUBLIC_PACKS, ProblemPin
from swarmlab.mcp.submission_bundle_verifier import (
    BundleInputError,
    Trust,
    publish,
    require_outside,
    verify_bundle,
)

ROOT = Path(__file__).resolve().parents[1]
EXIT_CODES = {"ADMITTED": 0, "REFUSED": 1, "INCOMPLETE": 2}
INPUT_ERROR = 4
LEVELS = {level.name.lower(): level for level in EvidenceLevel}


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse quotes its input in some messages, and exits with 2, which is INCOMPLETE.
        self.exit(INPUT_ERROR, "error: invalid or missing arguments\n")


def _unix_time(text: str) -> int:
    if not re.fullmatch(r"[0-9]{1,12}", text, re.ASCII):
        raise ValueError
    return int(text)


def _problem_pin(text: str) -> ProblemPin:
    problem_id, _, pins = text.partition("=")
    command, _, base = pins.partition(":")
    (problem,) = [pack[problem_id] for pack in PUBLIC_PACKS.values() if problem_id in pack]
    return ProblemPin(
        problem_id=problem_id,
        direction=problem.direction,
        command_sha256=command,
        base_sha=base,
    )


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    pin = "PROBLEM_ID=COMMAND_SHA256:BASE_SHA"
    parser.add_argument("--bundle", type=Path, required=True, help="bundle directory")
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="new directory outside the bundle; its parent must exist",
    )
    parser.add_argument(
        "--as-of",
        type=_unix_time,
        required=True,
        help="Unix seconds; later receipts and boards are refused",
    )
    parser.add_argument(
        "--witness-public-key",
        action="append",
        default=[],
        help="trusted Witness key, 64 lowercase hex characters (repeatable)",
    )
    parser.add_argument(
        "--problem-pin",
        action="append",
        type=_problem_pin,
        default=[],
        metavar=pin,
        help="required for problems whose command and base are not fixed in the registry",
    )
    parser.add_argument("--board-public-key", help="trusted board key; makes board.json mandatory")
    parser.add_argument(
        "--board-problem-pin",
        action="append",
        type=_problem_pin,
        default=[],
        metavar=pin,
        help="pin for another problem on the same board (repeatable); without it the board, and so "
        "the bundle, is REFUSED unless the registry fixes that problem's pin",
    )
    parser.add_argument(
        "--min-evidence-level",
        choices=sorted(LEVELS),
        default="verified_oracle",
        help="default: verified_oracle; the receipt's level is an unsigned field",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        require_outside(args.bundle, args.out_dir, "the output directory")
        trust = Trust(
            problems_dir=ROOT / "problems",
            as_of=args.as_of,
            witness_public_keys=tuple(args.witness_public_key),
            problem_pins=tuple(args.problem_pin),
            board_public_key=args.board_public_key,
            board_problem_pins=tuple(args.board_problem_pin),
            min_evidence_level=LEVELS[args.min_evidence_level],
        )
        if check_all_problem_locks(ROOT):
            raise BundleInputError("problem locks do not verify; run scripts/spec_lock.py")
        report = verify_bundle(args.bundle, trust)
        publish(report, args.out_dir)
    except BundleInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return INPUT_ERROR
    except (OSError, ValueError):
        print("error: unusable path or file", file=sys.stderr)
        return INPUT_ERROR
    print(report.verdict)
    for name, check in report.checks.items():
        if check.status in ("FAIL", "MISSING"):
            print(f"{check.status} {name}: {check.detail}")
    return EXIT_CODES[report.verdict]


if __name__ == "__main__":
    raise SystemExit(main())
