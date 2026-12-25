#!/usr/bin/env python3
"""Measure per-backend concurrency in a router events.jsonl and estimate caps from it.

    python3 -B scripts/analyze_pool_concurrency.py --events events.jsonl --out-dir audit

Reads numeric and status metadata only, offline. Writes pool_concurrency_report.json and
pool_concurrency_report.md, plus recommended_pool_limits.json when there is a cap to
recommend. Never overwrites a file with different content.

The whole log is held in memory: 500,000 rows need about 600 MiB.

A few damaged rows can lower or remove a cap, so staying under the 1% limit does not guarantee
one. In synthetic logs of 12,000 successes in simultaneous waves, 5 damaged rows removed it at
width 20 and 1 did at width 100.

Exit codes: 0 done, 1 report written but no cap to recommend, 2 usage, 3 log refused,
4 file error.
"""

from __future__ import annotations

import argparse
import sys
from fractions import Fraction
from pathlib import Path
from typing import NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.telemetry.pool_concurrency_audit import (
    DEFAULT_EDGES,
    Refused,
    Settings,
    audit,
    count_of,
    explain_comparison,
    publish,
    read_log,
)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, "invalid arguments; see --help\n")


def _threshold(text: str) -> Fraction:
    if len(text) > 16 or not text.replace(".", "", 1).isdecimal():
        raise ValueError
    return Fraction(text)


def _edges(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(","))


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add = parser.add_argument
    add("--events", type=Path, required=True, help="router events.jsonl")
    add("--out-dir", type=Path, required=True, help="directory for the new files")
    add(
        "--threshold",
        type=_threshold,
        default=Fraction(1, 20),
        help="highest acceptable error rate, inclusive (default 0.05)",
    )
    add(
        "--min-requests",
        type=int,
        default=100,
        help="confirmed successes needed for a cap (default 100)",
    )
    add("--margin", type=int, default=0, help="slots below the supported level (default 0)")
    add("--min-cap", type=int, default=1, help="lowest cap to recommend (default 1)")
    add(
        "--max-cap",
        type=int,
        default=1024,
        help="highest cap (default 1024 for oss-, always at most 256 for others)",
    )
    add(
        "--bucket-edges",
        type=_edges,
        default=DEFAULT_EDGES,
        help="upper edges, such as 8,16,24,32",
    )
    add("--strict", action="store_true", help="refuse the log on any malformed line")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        settings = Settings(
            threshold=args.threshold,
            min_requests=args.min_requests,
            margin=args.margin,
            min_cap=args.min_cap,
            max_cap=args.max_cap,
            edges=args.bucket_edges,
            strict=args.strict,
        )
    except ValueError as exc:
        print(f"invalid settings: {exc}", file=sys.stderr)
        return 2
    try:
        data = read_log(args.events)
    except (OSError, ValueError):
        print(
            "cannot read the log: missing, special, symlinked, too large or has ..", file=sys.stderr
        )
        return 4
    try:
        report = audit(data, settings)
    except Refused as exc:
        print(f"log refused: {exc}", file=sys.stderr)
        return 3
    try:
        written = publish(args.out_dir, report)
    except (OSError, ValueError):
        print("cannot write: unsafe directory, or a different file is there", file=sys.stderr)
        return 4
    for provider in report["providers"]:
        result = provider["recommendation"]
        print(f"{provider['backend']}: {result['cap'] or 'no cap, ' + result['reason']}")
        if result["cap"]:
            seen = result["deciding_evidence"]
            rate = f"{count_of(seen['rate_errors'], 'error')} in {count_of(seen['rate_requests'], 'request')}"
            support = seen["supporting_successes"]
            words = "success supports" if support == 1 else "successes support"
            print(f"  empirical: {support} confirmed {words} it;")
            print(f"  error rate at their levels: {rate if seen['rate_requests'] else 'n/a'}")
        else:
            have, need = (result[f"confirmed_successes_{k}"] for k in ("below_stop", "needed"))
            print(f"  confirmed successes below any stop: {have}, needed for a cap: {need}")
        if result["no_buffer"]:
            print("  no level over the threshold was seen, so this cap leaves no buffer")
        if stop := result["first_stop"]:
            print(f"  scan stopped at level {stop['level']}: {stop['reason']} ({stop['code']})")
            print(f"  {explain_comparison(stop)}")
            if stop["code"] != "knee":
                print("  not proof of overload; more requests at that level would settle it")
        if rejected := result["rejected_candidate"]:
            print(f"  level {rejected['candidate_level']} has enough confirmed successes, but")
            print(f"  {rejected['reason']} ({rejected['code']})")
            print(f"  tested at level {rejected['tested_level']}: {explain_comparison(rejected)}")
        if lost := result["possibly_lost_failures"]:
            print(
                f"  {count_of(lost, 'lost row')} may hide a failing rate at levels with few requests"
            )
        if result["peak_view_disagrees"]:
            print("  warning: judged by the peak load during each request, the cap is lower")
        count = provider["router_count"]
        if share := count["fraction_different"]:
            gap = count["difference_median"]
            word = "warning" if count["inflight_disagrees"] else "note"
            print(f"  {word}: inflight differs from the rebuilt concurrency in {share:.1%} of")
            print(f"  requests, by {gap} (median): the log is incomplete, latency_ms includes")
            print("  waiting, or it is rounded")
    for row in report["omitted_from_limits"]:
        print(f"{row['backend']}: not in the limits file, {row['reason']}")
    print("wrote " + ", ".join(written))
    return 0 if report["recommended_pool_limits"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
