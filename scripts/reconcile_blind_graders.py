#!/usr/bin/env python3
"""Compare blind gradings of the same claims by different model families. Offline.

    uv run python -B scripts/reconcile_blind_graders.py a.json b.json --claims claims.json \\
        --grader-key grader-01:anthropic:PUBKEY_HEX --grader-key grader-02:openai:PUBKEY_HEX \\
        --out-dir reconciliation

Writes grader_reconciliation.json and GRADER_RECONCILIATION.md into a new directory.

The caller has to supply the claim set and one --grader-key per grader. The key pin is what vouches
for a grader's model family. Without them, or with an unsigned submission, the verdict is at most
INCOMPLETE; the comparison is still published. The report is not signed.

Choose distinctive grader IDs such as grader-7f3a, not ordinary words or model names: every literal
match of another grader's ID in a rationale counts as a leak and refuses the run. IDs that differ
only in hyphens or case, such as grader01 and grader-01, are ambiguous: the verdict is REFUSED.
Submissions and pins are compared together.

Arguments are checked first. A malformed or repeated pin stops the run before any file is read:
exit status 4 and no report, even if a file would have been refused.

Files cannot prove that graders did not talk to each other, or when a commitment was made. No
writer for the input formats exists in this repository; they are described in
src/swarmlab/telemetry/blind_grader_reconciler.py.

Exit status: 0 RECONCILED, 1 REFUSED, 2 INCOMPLETE or DISAGREEMENT_OPEN (see the printed verdict),
4 invalid arguments or an unusable output directory.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.telemetry.blind_grader_reconciler import EXIT, parse_pin, run


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # argparse would repeat the arguments.
        self.exit(4, "Invalid arguments. See --help.\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = Parser(
        prog="reconcile_blind_graders",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "submissions", type=Path, nargs="+", metavar="SUBMISSION", help="one JSON file per grader"
    )
    parser.add_argument("--claims", type=Path, metavar="FILE", help="the claim set that was graded")
    parser.add_argument(
        "--grader-key",
        type=parse_pin,
        action="append",
        default=[],
        metavar="GRADER_ID:FAMILY:PUBKEY_HEX",
        help="trusted Ed25519 key and model family of one grader; repeat for each",
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True, metavar="DIR", help="new directory for both reports"
    )
    args = parser.parse_args(argv)
    try:
        verdict = run(args.claims, args.submissions, args.out_dir, args.grader_key)
    except (OSError, ValueError):
        sys.stderr.write("Invalid arguments, or the reports could not be written.\n")
        return 4
    sys.stdout.write(verdict + "\n")
    return EXIT[verdict]


if __name__ == "__main__":
    raise SystemExit(main())
