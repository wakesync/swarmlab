"""Offline SRPS build and verification. No network lookups or harness execution."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.cluster.witness_quorum_audit import Registry, audit, load_registry
from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.contracts.models import VerificationReceipt
from swarmlab.contracts.publication import (
    ERRORS,
    Bundle,
    build_srps_bundle,
    component_digests,
    parse,
    publish_result,
    read_input,
    verify_srps_bundle,
)


def quorum_verdicts(receipts: Sequence[VerificationReceipt], registry: Registry) -> dict[str, str]:
    """The audit verdict of each receipt's attempt. Excluded receipts are never votes."""
    report = audit(receipts, registry)
    verdicts = {
        entry.receipt_sha256: group.verdict for group in report.groups for entry in group.receipts
    }
    return {r.receipt_id: verdicts.get(canonical_sha256(r), "QUORUM_INCOMPLETE") for r in receipts}


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(4, "invalid arguments\n")


def main() -> int:
    p = Parser(prog="srps")
    sub = p.add_subparsers(dest="action", required=True)
    build = sub.add_parser("build")
    build.add_argument("input", type=Path, help="Bundle JSON")
    build.add_argument(
        "--publisher-seed", required=True, type=Path, help="private file containing hex seed"
    )
    build.add_argument("--output-dir", type=Path, required=True)
    digests = sub.add_parser("digests", help="Print the digests that audit checks must name")
    digests.add_argument("input", type=Path, help="Bundle JSON")
    verify = sub.add_parser("verify")
    verify.add_argument("bundle", type=Path)
    verify.add_argument(
        "--witness-registry",
        type=Path,
        help="Daemon registry, as read by audit_witness_quorum.py. Needed to confirm a quorum",
    )
    verify.add_argument("--trusted-publisher-key", action="append", required=True)
    verify.add_argument("--trusted-witness-key", action="append", default=[])
    verify.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    try:
        if args.action == "build":
            bundle = Bundle.model_validate(parse(read_input(args.input)))
            seed = bytes.fromhex(read_input(args.publisher_seed, private=True).decode())
            print(build_srps_bundle(bundle, args.output_dir, seed))
            return 0
        if args.action == "digests":
            bundle = Bundle.model_validate(parse(read_input(args.input)))
            print(json.dumps(component_digests(bundle), sort_keys=True))
            return 0
        registry = load_registry(args.witness_registry) if args.witness_registry else None
        result = verify_srps_bundle(
            args.bundle,
            quorum_audit=(lambda rows: quorum_verdicts(rows, registry)) if registry else None,
            trusted_publisher_keys=args.trusted_publisher_key,
            trusted_witness_keys=args.trusted_witness_key,
        )
        if args.output_dir:
            publish_result(args.output_dir, result)
        print(result.model_dump_json())
        return result.exit_code
    except ERRORS:
        print("unusable input or output", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
