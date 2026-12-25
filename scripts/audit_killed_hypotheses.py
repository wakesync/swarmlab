"""Audit a signed killed-hypothesis ledger and screen optional proposals."""

import argparse
import re
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.telemetry.killed_hypothesis_ledger import LIMITS, run


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(4, "Invalid arguments; see --help.\n")


def digest(value: str) -> str:
    if not re.fullmatch("[a-fA-F0-9]{64}", value):
        raise ValueError
    return value.lower()


def main() -> int:
    parser = Parser(
        prog="audit_killed_hypotheses.py",
        description=f"{__doc__} {LIMITS}",
        allow_abbrev=False,
        epilog="Exit 0 valid/clear, 1 refused or zombie blocked, 2 missing input or empty ledger, 4 CLI/IO error. Only verified nonempty ledgers produce the SRPS export.",
    )
    parser.add_argument(
        "ledger", type=Path, help="UTF-8 JSON array or JSONL, up to 256 signed rows"
    )
    parser.add_argument("--ledger-pubkey-hex", type=digest, required=True)
    parser.add_argument("--head-sha256", type=digest, help="Expected last entry digest")
    parser.add_argument("--entry-count", type=int, help="Expected exact length")
    parser.add_argument(
        "--proposals",
        type=Path,
        help="JSON array of hypothesis_id, topic, mechanism_key, claim_sha256 and optional boundary_condition_delta",
    )
    parser.add_argument(
        "--out-dir",
        "--output",
        type=Path,
        required=True,
        help="New directory in an existing caller-controlled parent (Linux)",
    )
    args = parser.parse_args()
    if args.entry_count is not None and args.entry_count < 0:
        parser.error("invalid count")
    try:
        verdict = run(
            args.ledger,
            bytes.fromhex(args.ledger_pubkey_hex),
            args.out_dir,
            proposals=args.proposals,
            head=args.head_sha256,
            count=args.entry_count,
        )
    except (OSError, ValueError):
        print("Unable to read inputs or publish output.", file=sys.stderr)
        return 4
    print(verdict)
    if args.head_sha256 is None:
        print("Without a current head pin, later entries may be missing.")
    return {"VALID": 0, "CLEAR": 0, "REFUSED": 1, "INCOMPLETE": 2}[verdict]


if __name__ == "__main__":
    raise SystemExit(main())
