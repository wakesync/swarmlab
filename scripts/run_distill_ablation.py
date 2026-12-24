"""Offline flywheel artifacts. Output must be a new directory."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.rlvr.distill import (
    AblationInputError,
    attest_corpus_witness,
    build_ablation,
    build_triage_dataset,
    enrich_corpus,
    filter_distillation_corpus,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    for name in (
        "attest-witness",
        "enrich-provenance",
        "audit-corpus",
        "build-ablation",
        "build-triage-dataset",
    ):
        cmd = commands.add_parser(name)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("--out", required=True, type=Path)
        if name in ("enrich-provenance", "build-ablation"):
            cmd.add_argument(
                "--events",
                "--attestations",
                required=True,
                type=Path,
                help="Independently trusted router JSONL. build-ablation checks every row against it again",
            )
        if name in ("attest-witness", "build-ablation"):
            cmd.add_argument(
                "--receipts",
                type=Path,
                required=name == "attest-witness",
                help="Trusted Witness JSONL or ledger root",
            )
        if name == "build-ablation":
            cmd.add_argument(
                "--student",
                required=True,
                help="Open-weight student. Supply enriched sft_train, openfrontier, unverified, held_out_repo and held_out_harness JSONL",
            )
            cmd.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        if args.command == "build-ablation":
            report = build_ablation(
                args.source, args.events, args.out, args.student, args.seed, receipts=args.receipts
            )
        elif args.command == "attest-witness":
            report = attest_corpus_witness(args.source, args.receipts, args.out)
        elif args.command == "enrich-provenance":
            report = enrich_corpus(args.source, args.events, args.out)
        elif args.command == "audit-corpus":
            report = filter_distillation_corpus(args.source, args.out)
        else:
            report = build_triage_dataset(args.source, args.out)
    except AblationInputError as exc:
        # One JSON object on stderr, so callers can act on every problem at once.
        print(json.dumps(dict(error=str(exc), problems=exc.problems)), file=sys.stderr)
        raise SystemExit(2) from exc
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
