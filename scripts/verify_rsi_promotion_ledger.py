"""Verify an RSI promotion ledger offline. Read-only, no network.

    uv run python -B scripts/verify_rsi_promotion_ledger.py LEDGER \\
        --ledger-id ID --loop loop1_policy --trusted-head COUNT:DIGEST

Prints one JSON object. A failure gives an entry number and a fixed reason, never ledger
content. What the ledger can and cannot prove is set out in
`src/swarmlab/rsi/promotion_ledger.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rsi.promotion_ledger import (
    LedgerDamaged,
    LedgerHead,
    LedgerUnreadable,
    Loop,
    verify_ledger,
)

EXIT_VERIFIED = 0
EXIT_DAMAGED = 1
EXIT_USAGE = 2
EXIT_UNANCHORED = 3
EXIT_UNREADABLE = 4

EXIT_HELP = f"""exit codes:
  {EXIT_VERIFIED}  verified: the chain holds and extends the trusted head
  {EXIT_DAMAGED}  damaged: malformed, a broken chain or rule, or contradicts the trusted head
  {EXIT_USAGE}  usage: bad arguments, nothing was checked
  {EXIT_UNANCHORED}  unanchored: the chain holds, but no trusted head was given, so a cut tail,
     an older copy or a full rewrite was NOT ruled out
  {EXIT_UNREADABLE}  unreadable: missing, a symlink, not a regular file, an I/O error, or a path that
     contains ".." or ends in "/" or "/."
"""
USAGE_ERROR = "usage error: bad arguments, nothing was checked. Run with --help.\n"

UNANCHORED_NOTE = (
    "No trusted head was given. A cut tail, an older copy put back, or a full rewrite was not "
    "checked. The head shown is the file's own claim, not evidence."
)
VERIFIED_NOTE = (
    "Entries after the trusted head are checked for consistency only. Hashes, rights lanes and "
    "times are the writer's claims."
)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        """Drop ``message``: argparse puts the offending argument, often a path, in it."""
        self.exit(EXIT_USAGE, USAGE_ERROR)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        description="Verify an RSI promotion ledger offline.",
        epilog=EXIT_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Kept as a string: Path would drop a trailing slash before verify_ledger can refuse it.
    parser.add_argument("ledger", help="ledger file (JSON Lines)")
    parser.add_argument("--ledger-id", required=True, help="the ledger ID you expect")
    parser.add_argument(
        "--loop", required=True, choices=[loop.value for loop in Loop], help="the loop you expect"
    )
    parser.add_argument(
        "--trusted-head",
        metavar="COUNT:DIGEST",
        help="last head you recorded somewhere the ledger's writer cannot change; "
        f"without it the best result is exit {EXIT_UNANCHORED}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        head = None if args.trusted_head is None else LedgerHead.parse(args.trusted_head)
        report = verify_ledger(
            args.ledger, ledger_id=args.ledger_id, loop=Loop(args.loop), trusted_head=head
        )
    except ValueError as exc:
        parser.error(str(exc))
    except (LedgerDamaged, LedgerUnreadable) as exc:
        damaged = isinstance(exc, LedgerDamaged)
        status = "damaged" if damaged else "unreadable"
        print(json.dumps({"status": status, "entry": exc.entry, "reason": exc.reason.value}))
        return EXIT_DAMAGED if damaged else EXIT_UNREADABLE

    result: dict[str, object] = {
        "status": "unanchored" if head is None else "verified",
        "entries": len(report.entries),
        "head": str(report.head),
    }
    if head is None:
        result["note"] = UNANCHORED_NOTE
    else:
        result["entries_after_trusted_head"] = len(report.entries) - head.count
        result["note"] = VERIFIED_NOTE
    print(json.dumps(result))
    return EXIT_UNANCHORED if head is None else EXIT_VERIFIED


if __name__ == "__main__":
    raise SystemExit(main())
