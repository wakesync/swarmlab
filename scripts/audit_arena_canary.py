#!/usr/bin/env python3
"""Check offline whether Witness hosts still run an unpatched benchmark at their pinned speed.

    python3 -B scripts/audit_arena_canary.py --registry trusted/canary-fleet.json \\
        --receipts canaries/ --problem-id fp2-proved-fast-cpu \\
        --command-sha256 <sha256 of the verifier command> --out reports/new-audit

--receipts is a directory of *.json receipts or a JSONL file in time order. It must hold only
canaries of the named problem and command: signed runs of the pinned base with an empty patch.
--registry maps each daemon_id to pubkey_hex, host_id, rootfs_sha256, expected_base_sha and
baseline_median_s, with optional active and environment_digest. Get it from a source you trust,
never from the sender of the receipts. It must not be writable by group or others. No path
component may be a symlink or "..". The rules are in src/swarmlab/cluster/arena_canary_audit.py.

The audit sees only the receipts it is given. It cannot detect a slow or failed run that was
left out.

--out must not exist yet, but its parent must. It appears in one step with both
arena-canary-audit.md and arena-canary-audit.json in it, so a reader never sees one without the
other. Nothing is ever replaced. Writing needs Linux with procfs mounted at /proc and a file
system that supports an exclusive rename (RENAME_NOREPLACE). Otherwise no report is written and
the exit code is 4.

Exit codes:
    0  HEALTHY: every active host has enough runs and none shows drift
    1  REFUSED: a receipt cannot be trusted or is not a canary of this benchmark
    2  DEGRADED: a host drifted, is noisy or failed a canary, or INCOMPLETE: too little evidence
    4  invalid arguments or input, or the report could not be written, or it was written in full
       but may not survive a system crash; the message says which
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from fractions import Fraction
from pathlib import Path
from textwrap import wrap
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.cluster.arena_canary_audit import (
    DEFAULT_SPREAD_LIMIT,
    DEFAULT_TOLERANCE,
    SIMULATION_ASSUMPTIONS,
    AuditInputError,
    ReportExistsError,
    ReportNotDurableError,
    Rules,
    audit,
    load_bundle,
    load_registry,
    publish,
    simulated_rates_table,
)

EXIT_CODES = {"HEALTHY": 0, "REFUSED": 1, "DEGRADED": 2, "INCOMPLETE": 2}
EXIT_ERROR = 4


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # The default message repeats arguments, and its exit code 2 has another meaning here.
        self.exit(EXIT_ERROR, "Invalid arguments. See --help.\n")


def _limit(text: str) -> Fraction:
    if not re.fullmatch(r"[0-9]\.?[0-9]{0,6}", text, re.ASCII):
        raise ValueError("not a plain decimal")
    return Fraction(text)


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        prog="audit_arena_canary",
        description="\n".join(
            [__doc__ or "", *wrap(SIMULATION_ASSUMPTIONS, 95), "", *simulated_rates_table()]
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--registry", type=Path, required=True, help="trusted canary registry")
    parser.add_argument("--receipts", type=Path, required=True, help="directory or JSONL file")
    parser.add_argument(
        "--out", type=Path, required=True, help="new report directory; its parent must exist"
    )
    parser.add_argument("--problem-id", required=True, help="problem that the baselines measured")
    parser.add_argument(
        "--command-sha256", required=True, help="command that the baselines measured, as signed"
    )
    parser.add_argument(
        "--identity-patch-sha256",
        action="append",
        default=[],
        help="also accept this patch digest; you vouch that the patch changes nothing",
    )
    parser.add_argument(
        "--tolerance",
        type=_limit,
        default=DEFAULT_TOLERANCE,
        help="allowed relative shift of the median, default 0.10",
    )
    parser.add_argument(
        "--spread-limit",
        type=_limit,
        default=DEFAULT_SPREAD_LIMIT,
        help="allowed interquartile range / median, default 0.15",
    )
    args = parser.parse_args(argv)
    try:
        rules = Rules(
            problem_id=args.problem_id,
            command_sha256=args.command_sha256,
            identity_patches=frozenset(args.identity_patch_sha256),
            tolerance=args.tolerance,
            spread_limit=args.spread_limit,
        )
        report = audit(load_bundle(args.receipts), load_registry(args.registry), rules)
    except AuditInputError as exc:
        print(f"No verdict: {exc}.", file=sys.stderr)
        return EXIT_ERROR
    try:
        publish(report, args.out)
    except ReportExistsError:
        print("No report written: the output path already exists.", file=sys.stderr)
        return EXIT_ERROR
    except ReportNotDurableError:
        print(
            "The complete report was written, but it may not survive a system crash.",
            file=sys.stderr,
        )
        return EXIT_ERROR
    except (OSError, ValueError):
        print("No report written: the output directory could not be created.", file=sys.stderr)
        return EXIT_ERROR
    summary = {
        "verdict": report.verdict,
        "caveats": report.caveats,
        "hosts": {host.host_id: host.verdict for host in report.hosts},
    }
    print(json.dumps(summary, sort_keys=True))
    return EXIT_CODES[report.verdict]


if __name__ == "__main__":
    raise SystemExit(main())
