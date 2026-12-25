"""Verify signed post-publication SRPS reviews offline.

Exit 0: REPLICATED or ENDORSED; 1: REFUSED; 2: DISPUTED or UNREVIEWED;
4: argument or I/O error. Repeat key options for each trusted Witness or reviewer.
If only writing to stdout fails, exit is 4 but the reports may already be published.
Retry with a new --out-dir.
"""

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.telemetry.peer_review_attestation import NOTES, verify_peer_reviews, write_reports


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(4, "Invalid arguments; see --help.\n")


def key(value: str) -> bytes:
    if not re.fullmatch("[0-9a-fA-F]{64}", value):
        raise ValueError
    return bytes.fromhex(value)


def main() -> int:
    parser = Parser(description=__doc__, epilog=" ".join(NOTES), allow_abbrev=False)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--publisher-pubkey-hex", required=True, type=key)
    parser.add_argument("--witness-pubkey-hex", action="append", default=[], type=key)
    parser.add_argument("--reviewer-pubkey-hex", action="append", default=[], type=key)
    parser.add_argument(
        "--review",
        action="append",
        default=[],
        type=Path,
        help="Repeat for each external review; an unsafe or empty path gives REFUSED",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="New private directory outside the bundle under an existing trusted parent (Linux)",
    )
    args = parser.parse_args()
    # A symlinked bundle still produces a refusal report. Keep that report
    # outside both the caller's path and the publication it points to.
    for bundle, output in (
        (os.path.abspath(args.bundle), os.path.abspath(args.out_dir)),
        (os.path.realpath(args.bundle), os.path.realpath(args.out_dir)),
    ):
        if os.path.commonpath([bundle, output]) == os.path.commonpath([bundle]):
            parser.error("Output inside publication")
    try:
        report = verify_peer_reviews(
            args.bundle,
            args.publisher_pubkey_hex,
            tuple(args.review),
            witness_keys=tuple(args.witness_pubkey_hex),
            reviewer_keys=tuple(args.reviewer_pubkey_hex),
        )
        write_reports(args.out_dir, report)
    except (OSError, ValueError):
        print("Unable to read inputs or publish reports.", file=sys.stderr)
        return 4
    print(report["verdict"])
    return {"REPLICATED": 0, "ENDORSED": 0, "REFUSED": 1, "DISPUTED": 2, "UNREVIEWED": 2}[
        report["verdict"]
    ]


if __name__ == "__main__":
    if sys.stdout is None or sys.stdout.closed:
        raise SystemExit(4)
    try:
        try:
            raise SystemExit(main())
        finally:
            sys.stdout.flush()
    except OSError:
        # Prevent a second failed flush at shutdown from replacing exit 4 with 120.
        if sys.stdout is sys.__stdout__:
            with open(os.devnull, "wb") as sink:
                os.dup2(sink.fileno(), sys.stdout.fileno())
        raise SystemExit(4) from None
