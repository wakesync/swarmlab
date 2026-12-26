"""Grade the extractions of an offline research corpus for SRPS v0.1.

You supply corpus_manifest.json, extractions/<content_sha256>.json, optional
texts/<content_sha256>.txt for quotes, and an optional bibliography index with its digest.

Checks unsigned extractions that somebody made from the sources, not the sources themselves.
A wrong or selective extraction cannot be detected. The input formats are described in
swarmlab/telemetry/antislop_grader.py; nothing in this repository writes them.

A figure that exact arithmetic rules out is flagged, unless one of four binary64 calculation
orders prints it. Some are not simulated and only give a warning: means with a total score above
2**53, means that need more than 10,000 combinations, means beyond 50 different cases in one
source (the 50 smallest absolute scores are admitted), and share sums where at least one of the
shares that are one step off has more than 3 decimals in percent or 5 in a proportion. For shares
only two of the orders are tried (divide then scale, scale then divide), and their total is
assumed to be at most 10**10.

Writes a new directory with anti_slop_audit.json (SRPS), grades.json and GRADES.md.
Exit codes: 0 no source rejected, 1 rejected sources, 2 incomplete, 4 invalid call or files.
"""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.telemetry.antislop_grader import EXIT, SizeError, run


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(4, "Invalid arguments. See --help.\n")


def main() -> int:
    parser = Parser(
        prog="grade_research_corpus",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("bundle", type=Path, help="directory with corpus_manifest.json")
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="new directory in an existing one, published in one step (Linux)",
    )
    parser.add_argument(
        "--bibliography",
        type=Path,
        help="srps-bibliography/v1 index. Without a complete one, unknown citations are unresolved",
    )
    parser.add_argument(
        "--bibliography-sha256", help="expected digest of the index, from a source you trust"
    )
    args = parser.parse_args()
    try:
        verdict = run(args.bundle, args.out_dir, args.bibliography, args.bibliography_sha256)
    except SizeError:
        sys.stderr.write(
            "anti_slop_audit.json would exceed the 4 MiB limit of SRPS v0.1. Nothing was published.\n"
        )
        return 4
    except (ValueError, OSError, OverflowError, RecursionError):
        sys.stderr.write("Invalid corpus, or input or output not accessible.\n")
        return 4
    sys.stdout.write(verdict + "\n")
    return EXIT[verdict]


if __name__ == "__main__":
    raise SystemExit(main())
