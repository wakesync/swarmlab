"""Compare explicitly assigned ablation JSONL, pack roots or CPU/OSS task directories.

Repeat --train and --held-out to mix inputs. Exit 0 clean, 1 overlap, 2 incomplete.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rlvr.decontamination import DEFAULT_THRESHOLD, check


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(2, '{"error":"invalid arguments"}\n')


def main() -> int:
    parser = Parser(description=__doc__, allow_abbrev=False)
    for flag in ("--train", "--held-out"):
        parser.add_argument(flag, action="append", type=Path, required=True)
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="minimum containment in (0,1] (default %(default)s)",
    )
    args = parser.parse_args()
    try:
        report = check(args.train, args.held_out, args.threshold)
        print(json.dumps(report, sort_keys=True, allow_nan=False))
        if report["matches"]:
            return 1
        if report["status"] != "clean":
            return 2
        return 0
    except (ValueError, OSError, KeyError, MemoryError, RecursionError, OverflowError):
        print('{"error":"invalid input or resource limit; audit incomplete"}', file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
