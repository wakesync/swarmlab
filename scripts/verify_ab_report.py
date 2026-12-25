"""Audit one or more closed Phase 1 blocks. Each directory supplies all three arms.
A win or TIE needs both served_model and provider_model to name one identical
model on every llm.turn (including escalation) and turns for every paid leg.
Turn numbers, if present, start at 0. Requested names and summaries do not
suffice. Failed verification or conflicting provenance can withhold either
verdict. The closed_frontier_quarantined rights label remains unchanged;
identity checks give no permission for training, export or reuse.
Recordings whose llm.turn events lack either name, including all FleetRunner
recordings made before it wrote them, cannot certify a win or TIE.
Referee and other unrecorded calls
within covered legs cannot be checked. TIE means equal best scores and
overlapping cost areas in every block, not that the arms are equivalent.
"""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rsi.ab_report_verifier import audit, emit
from swarmlab.rsi.controlled_ab import canonical


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(2, "Invalid arguments; see --help.\n")


def main() -> int:
    parser = Parser(description=__doc__, prog="verify_ab_report.py", allow_abbrev=False)
    parser.add_argument("blocks", nargs="+", type=Path)
    parser.add_argument("--direction", choices=("minimize", "maximize"), required=True)
    parser.add_argument("--target", help="Inclusive score target (default: recorded baseline)")
    parser.add_argument(
        "--allow-unmatched",
        action="store_true",
        help="Describe only; never certify mismatched arms",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Create audit.json and audit.md without overwrite"
    )
    args = parser.parse_args()
    result = audit(
        args.blocks,
        direction=args.direction,
        target=args.target,
        allow_unmatched=args.allow_unmatched,
    )
    try:
        emit(args.out, result)
    except (OSError, ValueError):
        sys.stderr.write("Cannot publish audit.\n")
        return 2
    sys.stdout.write(canonical(result) + "\n")
    return 2 if result["verdict"] == "REFUSED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
