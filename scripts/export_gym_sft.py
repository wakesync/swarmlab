"""Validate an ablation and export training-only ChatML shards to a fresh directory."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rlvr.sft_export import export_gym_sft


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seeds", required=True, help="comma-separated non-negative integers")
    parser.add_argument("--reasoning-mode", choices=("think_tags", "field"), default="think_tags")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        seeds = [int(s) for s in args.seeds.split(",")]
        report = export_gym_sft(
            args.ablation_dir, args.out_dir, seeds, args.reasoning_mode, dry_run=args.dry_run
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
