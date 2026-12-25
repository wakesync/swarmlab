"""Offline SRPS build and verification. No network lookups or harness execution."""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.contracts.publication import (
    ERRORS,
    Bundle,
    build_srps_bundle,
    parse,
    publish_result,
    read_input,
    verify_srps_bundle,
)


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
    verify = sub.add_parser("verify")
    verify.add_argument("bundle", type=Path)
    verify.add_argument(
        "--witness-host-registry",
        type=Path,
        help="JSON mapping Witness public key or daemon ID to physical host ID",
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
        registry = (
            parse(read_input(args.witness_host_registry)) if args.witness_host_registry else {}
        )
        if not all(isinstance(v, str) and v.strip() for v in registry.values()):
            return 4
        result = verify_srps_bundle(
            args.bundle,
            witness_host_registry=registry,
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
