"""Print a reviewed FP2 Surface C command for one pack, for fleet ``--hostile-cmd``.

The pinned FP2 mirror holds no negative control, so the command carries the source of
scripts/fp2_negative_check.py itself. Workers bind the mirror digest only for commands
whose digests ``swarmlab.contracts.fp2`` pins. After a reviewed change to the checker,
update those pins.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.contracts.fp2 import (
    FP2_HOSTILE_MUTANTS,
    FP2_SCREEN_PROFILES,
    fp2_hostile_command_allowed,
)
from swarmlab.contracts.witness_output import HOSTILE_FLAG

CHECKER = Path(__file__).resolve().with_name("fp2_negative_check.py")


def render(problem_id: str, mutant: str | None = None) -> str:
    # The hostile protocol refuses newlines in arguments. An ASCII JSON string is also
    # a Python literal, so the source stays readable in the command.
    profile = FP2_SCREEN_PROFILES[problem_id]
    mutants = FP2_HOSTILE_MUTANTS[problem_id]
    selected = mutants[0] if mutant is None else mutant
    if selected not in mutants:
        raise ValueError(f"unknown mutant {selected!r} for {problem_id}; expected one of {mutants}")
    source = json.dumps(CHECKER.read_text(encoding="utf-8"))
    argv = ["python3", "-I", "-S", "-B", "-c", f"exec({source})", "--profile", profile]
    if selected != mutants[0]:
        argv.extend(["--mutant", selected])
    argv.append(HOSTILE_FLAG)
    return shlex.join(argv)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("problem_id", choices=sorted(FP2_SCREEN_PROFILES))
    parser.add_argument(
        "--mutant",
        default=None,
        help="Named negative control for the pack (defaults to the primary mutant).",
    )
    args = parser.parse_args(argv)
    try:
        command = render(args.problem_id, args.mutant)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not fp2_hostile_command_allowed(args.problem_id, command):
        print("scripts/fp2_negative_check.py differs from its reviewed pin", file=sys.stderr)
        return 1
    print(command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
