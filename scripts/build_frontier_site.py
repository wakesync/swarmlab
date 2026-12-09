#!/usr/bin/env python3
"""Build the read-only static frontier explorer from a verified ledger directory.

Exit codes:
    0  success (or, with --verify-only, the bundle verified)
    2  ledger integrity, determinism, publish, or bundle verification error
    3  leak check failure (private path or credential pattern in the output)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from swarmlab.dashboard.static_export import (
    StaticExportError,
    StaticExportLeakError,
    export_static_frontier,
    verify_static_bundle,
)

EXIT_OK = 0
EXIT_INTEGRITY = 2
EXIT_LEAK = 3


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--ledger", type=Path, help="LedgerStore directory (required to build)")
    parser.add_argument("--out", required=True, type=Path, help="output directory (replaced)")
    parser.add_argument("--title", default="SwarmLab Frontier")
    parser.add_argument("--problem", action="append", default=None, help="repeatable filter")
    parser.add_argument("--require-security-acceptance", action="store_true")
    parser.add_argument("--verify", action="store_true", help="re-verify manifest.json")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="only verify an existing bundle at --out; never writes, --ledger not needed",
    )
    parser.add_argument("--json", action="store_true", help="print a JSON summary")
    return parser


def _report(problems: list[str]) -> int:
    for problem in problems:
        print(f"bundle verification: {problem}", file=sys.stderr)
    return EXIT_INTEGRITY if problems else EXIT_OK


def _verify_only(out: Path, as_json: bool) -> int:
    problems = verify_static_bundle(out)
    if as_json:
        print(json.dumps({"bundle_verified": not problems, "problems": problems}, sort_keys=True))
    elif not problems:
        print("bundle verified")
    return _report(problems)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.verify_only:
        return _verify_only(args.out, args.json)
    if args.ledger is None:
        parser.error("--ledger is required unless --verify-only is given")
    try:
        result = export_static_frontier(
            args.ledger,
            args.out,
            title=args.title,
            problem_ids=args.problem,
            require_security_acceptance=args.require_security_acceptance,
        )
    except StaticExportLeakError as exc:
        print(f"leak check failed: {exc}", file=sys.stderr)
        return EXIT_LEAK
    except StaticExportError as exc:
        print(f"export failed: {exc}", file=sys.stderr)
        return EXIT_INTEGRITY

    problems: list[str] = verify_static_bundle(result.output_dir) if args.verify else []
    if problems:
        return _report(problems)

    summary = {
        "attempts": result.attempts,
        "bundle_verified": bool(args.verify),
        "default_trust_tier": result.default_trust_tier,
        "files": {
            path: {"bytes": size, "sha256": digest} for path, digest, size in result.manifest.files
        },
        "manifest_sha256": result.manifest_sha256,
        "problems": list(result.problems),
        "receipts": result.receipts,
    }
    if args.json:
        print(json.dumps(summary, sort_keys=True, indent=2))
    else:
        print(
            f"wrote {len(result.manifest.files) + 1} files for {len(result.problems)} problem(s), "
            f"manifest sha256 {result.manifest_sha256}"
        )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
