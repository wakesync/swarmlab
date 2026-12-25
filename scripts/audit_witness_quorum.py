#!/usr/bin/env python3
"""Check offline whether signed Witness receipts from independent hosts form a quorum.

    python3 -B scripts/audit_witness_quorum.py --registry trusted/fleet.json \\
        --receipts ledger/receipts --out reports/

--receipts is a directory of *.json receipts or a JSONL file. --registry maps each daemon_id to
pubkey_hex, host_id, rootfs_sha256 and active. Get it from a source you trust, never from the
sender of the receipts. It must not be writable by group or others. No path component may be a
symlink or "..". The rules are in src/swarmlab/cluster/witness_quorum_audit.py.

The audit sees only the receipts it is given. It cannot detect a rejecting receipt that was
left out.

Writes witness-quorum-audit.md and then witness-quorum-audit.json into the existing --out
directory and never replaces a file. If only the Markdown exists, an earlier run failed and that
report does not count. Publication needs a file system with O_TMPFILE and a usable
/proc/self/fd, and fails without them.

Exit codes:
    0  QUORUM_VERIFIED
    1  QUORUM_REFUSED: dissent, a receipt that cannot be trusted, receipts that disagree, or
       another attempt with the same problem and patch that is refused or has no quorum of its
       own. An incomplete attempt therefore refuses a complete one, even if both are honest.
    2  QUORUM_INCOMPLETE: too few distinct hosts, and nothing to refuse
    4  invalid arguments or input, or the report could not be written
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.cluster.witness_quorum_audit import (
    AuditInputError,
    ReportExistsError,
    audit,
    load_bundle,
    load_registry,
    publish,
)

EXIT_CODES = {"QUORUM_VERIFIED": 0, "QUORUM_REFUSED": 1, "QUORUM_INCOMPLETE": 2}
EXIT_ERROR = 4


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # The default message repeats arguments, and its exit code 2 means INCOMPLETE here.
        self.exit(EXIT_ERROR, "Invalid arguments. See --help.\n")


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        prog="audit_witness_quorum",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--registry", type=Path, required=True, help="trusted fleet registry")
    parser.add_argument("--receipts", type=Path, required=True, help="directory or JSONL file")
    parser.add_argument("--out", type=Path, required=True, help="existing report directory")
    parser.add_argument("--min-quorum", type=int, default=2, help="distinct hosts, default 2")
    parser.add_argument(
        "--wall-ratio",
        type=float,
        default=2.0,
        help="flag a larger slowest / fastest host median, default 2; never changes the verdict",
    )
    args = parser.parse_args(argv)
    try:
        report = audit(
            load_bundle(args.receipts),
            load_registry(args.registry),
            min_quorum=args.min_quorum,
            wall_ratio=args.wall_ratio,
        )
    except AuditInputError as exc:
        print(f"No verdict: {exc}.", file=sys.stderr)
        return EXIT_ERROR
    try:
        publish(report, args.out)
    except ReportExistsError:
        print("No report written: one already exists here.", file=sys.stderr)
        return EXIT_ERROR
    except (OSError, ValueError):
        print(
            "Publication failed. Do not use any report file it may have left here.", file=sys.stderr
        )
        return EXIT_ERROR
    summary = {
        "verdict": report.verdict,
        "caveats": report.caveats,
        "groups": len(report.groups),
    }
    print(json.dumps(summary, sort_keys=True))
    return EXIT_CODES[report.verdict]


if __name__ == "__main__":
    raise SystemExit(main())
