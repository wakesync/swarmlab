"""Run an offline matched-block power audit."""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.telemetry.ab_power_audit import EXIT, run


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(4, "Invalid audit arguments. See --help.\n")


def main() -> int:
    parser = Parser(prog="audit_ab_power", description=__doc__, allow_abbrev=False)
    parser.add_argument("pilot", type=Path, help="ab-power/v1 JSON")
    parser.add_argument("output", type=Path, help="new output directory")
    args = parser.parse_args()
    try:
        verdict = run(args.pilot, args.output)
    except (ValueError, OSError, OverflowError, RecursionError):
        sys.stderr.write("Invalid pilot or inaccessible input/output.\n")
        return 4
    sys.stdout.write(verdict + "\n")
    return EXIT[verdict]


if __name__ == "__main__":
    raise SystemExit(main())
