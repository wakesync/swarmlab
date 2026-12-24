"""HarnessPolicy v1 (PR #224) advisory only; never promotes. Exit 0 clean, 1 review, 2 refused/incomplete."""

import argparse
import sys
from decimal import Decimal
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.harness._secret_guard import detect_in_object
from swarmlab.rsi.policy_diff import audit, load_inventory


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(2, "Invalid arguments; see --help.\n")


def main() -> int:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help="Repeat for all held-out IDs. Task IDs are required here or via --inventory; packs alone are incomplete.",
    )
    parser.add_argument(
        "--inventory",
        type=Path,
        help="JSON file (64 KiB max) with task_ids, packs and digests string arrays; at most 1024 entries including CLI options.",
    )
    parser.add_argument("--pack", action="append", default=[], help="Repeat for held-out packs.")
    parser.add_argument(
        "--digest",
        action="append",
        default=[],
        help="Optional held-out UTF-8 SHA-256 hex; repeatable.",
    )
    parser.add_argument(
        "--relative",
        default="0",
        help="Adverse fraction triggering review, e.g. 0.1 (default: any increase in risk).",
    )
    parser.add_argument(
        "--cap",
        action="append",
        default=[],
        help="Inclusive /max_tokens=number, other limit or combined=number; repeatable, default none.",
    )
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    try:
        caps: dict[str, Decimal] = {}
        for spec in args.cap:
            key, raw = spec.split("=", 1)
            if key in caps:
                raise ValueError("duplicate cap")
            caps[key] = Decimal(raw)
        if args.inventory is not None:
            inventory = load_inventory(args.inventory)
            args.task_id.extend(inventory.get("task_ids", []))
            args.pack.extend(inventory.get("packs", []))
            args.digest.extend(inventory.get("digests", []))
        result = audit(
            args.old,
            args.new,
            detector=detect_in_object,
            task_ids=args.task_id,
            packs=args.pack,
            digests=args.digest,
            relative=Decimal(args.relative),
            caps=caps,
        )
        output = result.render(args.markdown)
    except (ValueError, OSError, ArithmeticError, RecursionError):
        print("Policy audit refused: invalid input or incomplete scan.", file=sys.stderr)
        return 2
    print(output)
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
