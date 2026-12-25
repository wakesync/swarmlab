"""Plan a multi-block A/B study from pilot data, offline. Never runs it."""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.rsi.multiblock_planner import INPUT, NOTES, compile_plan, publish


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(4, "Invalid arguments. See --help.\n")


def main() -> int:
    parser = _Parser(
        prog="plan_multiblock_ab.py",
        description=" ".join((INPUT, *NOTES)),
        epilog="Exit codes: 0 READY, 1 REFUSED, 2 INCOMPLETE, 4 bad arguments or file error.",
        allow_abbrev=False,
    )
    parser.add_argument("--pilot", type=Path, required=True, help="multiblock-pilot/v1 JSON")
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="New directory in trusted existing parent"
    )
    args = parser.parse_args()
    try:
        result = compile_plan(args.pilot)
        publish(args.out_dir, result)
        print(result["verdict"])
        return {"READY": 0, "REFUSED": 1, "INCOMPLETE": 2}[result["verdict"]]
    except (OSError, ValueError):
        sys.stderr.write("Unable to read the pilot or publish a new plan.\n")
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
