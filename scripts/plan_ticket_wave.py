"""Plan one ticket JSON document offline. Write plan.json and plan.md without replacement."""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.cluster.ticket_wave_planner import Refusal, plan_ticket_wave, write_plan


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(2, "Invalid arguments; see --help.\n")


def main() -> int:
    parser = _Parser(description=__doc__, prog="plan_ticket_wave", allow_abbrev=False)
    parser.add_argument("tickets", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="existing directory")
    parser.add_argument("--open-pr-files", type=Path)
    parser.add_argument("--active-lane-files", type=Path)
    parser.add_argument(
        "--frozen-paths", type=Path, help="case-insensitive prefixes or *, ?, ** globs"
    )
    parser.add_argument(
        "--max-wave-size", type=int, default=5, help="1 to coordinator MAX_AGENTS (8; default 5)"
    )
    parser.add_argument("--max-wave-usd", default="20")
    parser.add_argument("--max-ticket-usd", default="4")
    args = vars(parser.parse_args())
    output = args.pop("output_dir")
    try:
        plan = plan_ticket_wave(**args)
    except Refusal as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, ArithmeticError, RecursionError):
        print("Refused: invalid ticket, listing or file operation.", file=sys.stderr)
        return 1
    try:
        write_plan(plan, output)
    except (OSError, ValueError, RecursionError):
        print(
            "Refused: output unavailable or already exists. If partial, retry in a new empty directory.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
