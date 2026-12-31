"""Audit one or more closed Phase 1 blocks. Each directory supplies all three arms.
All scores are unverified telemetry, whatever evidence level they state: no receipts
are read. The verdict is INCONCLUSIVE or REFUSED, never a verified win or tie.
telemetry_outcome says UNVERIFIED_WIN or UNVERIFIED_TIE if the unsigned records agree
and the tests pass. A win or TIE below means only that outcome. A leg without a recorded
evidence level or acceptance has no score.
Exit 0: the audit is complete, which says nothing about verification. Exit 2: refused.
A win or TIE needs both served_model and provider_model to name one identical
model on every llm.turn (including escalation) and turns for every paid leg.
Turn numbers, if present, start at 0. Requested names and summaries do not
suffice. Failed verification or conflicting provenance can withhold either
verdict. The closed_frontier_quarantined rights label remains unchanged;
identity checks give no permission for training, export or reuse.
Turn costs plus priced referee events must explain each leg's booked spend
within 1e-7 USD. Any larger gap is reported and withholds either verdict.
Each referee event needs judge_calls, cost_usd and cost_source that agree with
its gate, and must precede the completion of the leg named by its rollout_id.
Otherwise it withholds either verdict. Matching copies count once. Differing
copies, and events whose payload.event contradicts their kind, are refused.
A metric.sample with a referee metric name but a missing or unrelated
payload.event is still a referee event, and withholds either verdict.
A pricing cost is derived from tokens, not a confirmed invoice.
Compatibility: a referee event without cost_source has an unknown cost and
withholds either verdict, even if totals balance and the referee looks free.
Descriptive statistics remain. Recordings without referee events are unaffected
by this rule.
Every llm.turn needs cost_source provider or pricing. A held timeout reservation
is not a known cost. If a writer mislabels one as provider or pricing, this
command cannot detect it, because the leg books the same amount.
Writer: FleetRunner writes served_model and provider_model on llm.turn only if the
reply names one identical model without doubt. It writes judge_calls, cost_usd and
cost_source on referee events as far as they are known: an unknown cost has
cost_source unknown and no cost_usd. Recordings where these fields are absent or
unknown are INCONCLUSIVE at best. That includes older recordings, also those with paid
Referee calls but no referee cost. They cannot be upgraded, and this command does not
add missing fields.
Calls neither emitted nor booked on a leg cannot be checked. TIE means equal best scores and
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
