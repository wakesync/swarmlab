#!/usr/bin/env python3
"""Export a static HTML and JSON report from an RSI state directory.

Exit codes:
    0  report written (check "complete" in the summary: inputs may have been partly unreadable)
    2  bad arguments, unusable state directory, or an output that could not be written
    3  leak check failure (private path or credential pattern in the output), nothing written
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rsi.rsi_report import RsiReportError, RsiReportLeakError, export_rsi_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument(
        "state_dir", type=Path, help="holds incumbent.json, archive.jsonl, status.json"
    )
    parser.add_argument("--html", type=Path, help="HTML output file")
    parser.add_argument("--json", type=Path, help="JSON output file")
    parser.add_argument("--gym-manifest", type=Path, help="manifest.json from build-ablation")
    parser.add_argument("--title", default="SwarmLab RSI report")
    parser.add_argument(
        "--generated-at", help="ISO 8601 time with offset to print; the clock is never read"
    )
    args = parser.parse_args(argv)
    if args.html is None and args.json is None:
        parser.error("give --html, --json or both")
    try:
        report = export_rsi_report(
            args.state_dir,
            html_out=args.html,
            json_out=args.json,
            gym_manifest=args.gym_manifest,
            title=args.title,
            generated_at=args.generated_at,
        )
    except RsiReportLeakError as exc:
        print(exc, file=sys.stderr)
        return 3
    except RsiReportError as exc:
        print(f"export failed: {exc}", file=sys.stderr)
        return 2
    summary = {
        "complete": report.complete,
        "issues": len(report.issues) + report.issues_not_listed,
        "rows_read": report.summary.rows_read if report.summary else None,
        "rows_skipped": report.summary.rows_skipped if report.summary else None,
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
