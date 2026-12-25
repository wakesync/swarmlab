"""Bind an offline pilot to a paired trial plan, never run it."""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.rsi.planner_compiler_adapter import NOTICE, compile_plan, publish


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(4, "Invalid arguments. See --help.\n")


def main() -> int:
    parser = _Parser(
        prog="adapt_multiblock_ab.py",
        description=NOTICE + " Without an audit, catalog or pin, card and pilot contradictions "
        "can still refuse a binding. No schedule or pack match is inferred.",
        allow_abbrev=False,
        epilog="Exit codes: 0 BOUND, 1 REFUSED, 2 INCOMPLETE, 4 invalid arguments or I/O error.",
    )
    parser.add_argument("--pilot", type=Path, required=True, help="multiblock-pilot/v1 JSON")
    parser.add_argument("--control-label", required=True, help="Declared pilot control label")
    parser.add_argument("--treatment-label", required=True, help="Declared pilot treatment label")
    parser.add_argument("--card", type=Path, required=True, help="HypothesisCard JSON")
    parser.add_argument("--catalog", type=Path, help="CatalogEntry JSON array")
    parser.add_argument("--catalog-sha256", help="Trusted lowercase SHA-256 of exact catalog bytes")
    parser.add_argument("--audit", type=Path, help="SRPS anti_slop_audit.json array")
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="New directory in trusted existing parent"
    )
    args = parser.parse_args()
    try:
        plan = compile_plan(
            args.pilot,
            card=args.card,
            control_label=args.control_label,
            treatment_label=args.treatment_label,
            catalog=args.catalog,
            catalog_sha256=args.catalog_sha256,
            audit=args.audit,
        )
        publish(args.out_dir, plan)
        print(plan["verdict"])
        return {"BOUND": 0, "REFUSED": 1, "INCOMPLETE": 2}[plan["verdict"]]
    except (OSError, ValueError):
        sys.stderr.write("Unable to read inputs or publish a new plan.\n")
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
