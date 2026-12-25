#!/usr/bin/env python3
"""Offline retroactive auditor for SwarmLab ledger patches and anti-vacuity regressions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.contracts.fp2 import FP2_IDS
from swarmlab.sandbox.ledger_patch_audit import (
    EXIT_CLI_IO_ERROR,
    MAX_PATCH_BYTES,
    audit_ledger_patches,
)


class _StrictParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(EXIT_CLI_IO_ERROR, "Invalid arguments. See --help.\n")


def main(argv: list[str] | None = None) -> int:
    parser = _StrictParser(
        prog="audit_ledger_patches.py",
        description=__doc__,
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 CLEAN (zero promoted/passing violations), "
            "1 FLAGGED (promoted/passing violation), "
            "2 INCOMPLETE (empty/truncated/missing problem spec or unsigned receipt when pubkeys pinned), "
            "4 CLI or I/O error."
        ),
    )
    parser.add_argument(
        "ledger_positional",
        nargs="?",
        type=Path,
        help="Path to a SwarmLab ledger JSONL file or directory of ledger JSONLs",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        dest="ledger_flag",
        help="Path to a SwarmLab ledger JSONL file or directory of ledger JSONLs",
    )
    parser.add_argument(
        "--witness-pubkey",
        action="append",
        default=[],
        metavar="PUBKEY_HEX|DAEMON=PUBKEY_HEX",
        help="Repeatable pinned Witness Ed25519 public key (64 hex chars or daemon_id=64 hex chars)",
    )
    parser.add_argument(
        "--fp2-problem",
        choices=sorted(FP2_IDS),
        default=None,
        help="Optional additive FP2 problem policy to enforce alongside each attempt's native problem policy",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="New output directory for atomic audit_report.json and audit_report.md publication",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit the JSON audit report to stdout instead of Markdown",
    )
    parser.add_argument(
        "--max-patch-bytes",
        type=int,
        default=MAX_PATCH_BYTES,
        help=f"Maximum unified diff size in bytes (1..{MAX_PATCH_BYTES})",
    )
    args = parser.parse_args(argv)

    if (args.ledger_positional is None) == (args.ledger_flag is None):
        sys.stderr.write("Invalid arguments: provide exactly one ledger path. See --help.\n")
        return EXIT_CLI_IO_ERROR

    ledger_target: Path = (
        args.ledger_flag if args.ledger_flag is not None else args.ledger_positional
    )
    try:
        report = audit_ledger_patches(
            ledger_target,
            witness_pubkeys=args.witness_pubkey,
            fp2_problem=args.fp2_problem,
            max_patch_bytes=args.max_patch_bytes,
        )
        if args.out is not None:
            report.write(args.out)
        sys.stdout.write(report.to_json() if args.emit_json else report.to_markdown())
        return report.exit_code
    except (OSError, ValueError, RecursionError, OverflowError):
        sys.stderr.write(
            "Audit refused: invalid ledger input, strict JSON error, or output destination failure.\n"
        )
        return EXIT_CLI_IO_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
