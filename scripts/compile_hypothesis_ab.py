"""Compile an offline paired trial plan, never run it."""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.rsi.hypothesis_ab_compiler import NOTICE, RULE, compile_plan, publish


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(4, "Invalid arguments. See --help.\n")


def main() -> int:
    parser = _Parser(
        prog="compile_hypothesis_ab.py", description=NOTICE, epilog=RULE, allow_abbrev=False
    )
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
            args.card, catalog=args.catalog, catalog_sha256=args.catalog_sha256, audit=args.audit
        )
        publish(args.out_dir, plan)
        print(plan["verdict"])
        return {"COMPILED": 0, "REFUSED": 1, "INCOMPLETE": 2}[plan["verdict"]]
    except (OSError, ValueError):
        sys.stderr.write("Unable to read inputs or publish a new plan.\n")
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
