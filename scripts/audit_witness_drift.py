"""Audit one caller-claimed pack of Witness ledger receipts offline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Never

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from swarmlab.cluster.replay_drift_audit import Limits, audit  # noqa: E402


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise ValueError("invalid arguments")


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        prog="audit_witness_drift",
        allow_abbrev=False,
        description=__doc__,
        epilog="Timing scores need both --relative-spread and --relative-variance set. Exit: 0 stable, 1 drift or signature refusal, 2 invalid input or output, 3 missing evidence.",
    )
    parser.add_argument(
        "--pack-id", required=True, help="Caller claim; task_id is signed problem_id"
    )
    parser.add_argument("--pin", action="append", required=True, metavar="DAEMON=PUBKEY_HEX")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Existing directory for new audit.json and audit.md",
    )
    parser.add_argument(
        "--relative-spread",
        type=float,
        default=0.0,
        help="Max metric_value range / abs(mean), default 0",
    )
    parser.add_argument(
        "--relative-variance",
        type=float,
        default=0.0,
        help="Max metric_value population variance / mean squared, default 0",
    )
    parser.add_argument(
        "--wall-ratio", type=float, default=2.0, help="Max slowest / fastest, default 2"
    )
    parser.add_argument("receipts", nargs="*", type=Path)
    try:
        args = parser.parse_args(argv)
        pins: dict[str, str] = {}
        for pin in args.pin:
            daemon, key = pin.split("=", 1)
            if daemon in pins:
                raise ValueError("duplicate pin")
            pins[daemon] = key
        try:
            report = audit(
                args.receipts,
                pack_id=args.pack_id,
                pins=pins,
                limits=Limits(args.relative_spread, args.relative_variance, args.wall_ratio),
            )
        except FileNotFoundError:
            print("Missing receipt evidence", file=sys.stderr)
            return 3
        report.write(args.output_dir)
        print(f"{report.status} (stability only)")
        return report.exit_code
    except (ValueError, OSError, RecursionError, OverflowError):
        print("Invalid arguments, receipt or report destination", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
