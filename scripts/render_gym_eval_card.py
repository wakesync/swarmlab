"""Render a held-out-safe Gym evaluation card (card.json and card.md) in a new directory.

Exit codes: 0 card written, whatever the verdict. 1 input refused. 2 invalid arguments.
3 output not written. Input formats are described in swarmlab.rlvr.eval_card.
"""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rlvr.eval_card import EvalCardError, build_card, publish


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # argparse messages quote the arguments, which may hold paths.
        self.exit(2, "Invalid arguments. Run with --help for usage.\n")


def main() -> int:
    parser = _Parser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--manifest", type=Path, required=True, help="build_ablation manifest.json")
    parser.add_argument(
        "--predictions", type=Path, required=True, help="Grade rows given to eval_gym_student.py"
    )
    parser.add_argument(
        "--report", type=Path, required=True, help="report.json from eval_gym_student.py"
    )
    parser.add_argument("--checkpoints", type=Path, help="Optional checkpoint digests")
    parser.add_argument("--measurements", type=Path, help="Optional token, latency and cost totals")
    parser.add_argument("--date", required=True, help="Card date, YYYY-MM-DD")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    try:
        card = build_card(
            args.manifest,
            args.predictions,
            args.report,
            args.date,
            args.checkpoints,
            args.measurements,
        )
    except EvalCardError as exc:
        print(f"Card refused: {exc}.", file=sys.stderr)
        return 1
    try:
        publish(card, args.out)
    except EvalCardError as exc:
        print(f"Card not written: {exc}.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
