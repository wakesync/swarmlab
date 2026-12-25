"""Verify an offline SRPS v0.1 publication against caller-pinned keys."""

import argparse
import re
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.telemetry.research_pub_verifier import verify_publication, write_certificate


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(4, "Invalid arguments; see --help.\n")


def key(value: str) -> bytes:
    if not re.fullmatch("[0-9a-fA-F]{64}", value):
        raise ValueError
    return bytes.fromhex(value)


def main() -> int:
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "bundle",
        type=Path,
        help="Existing publication directory (missing root exits 4 without a certificate)",
    )
    parser.add_argument("--publisher-pubkey-hex", required=True, type=key)
    parser.add_argument(
        "--witness-pubkey-hex",
        action="append",
        default=[],
        type=key,
        help="Repeat for each trusted Witness daemon",
    )
    parser.add_argument("--open-weight-only", action="store_true")
    parser.add_argument(
        "--output", type=Path, required=True, help="New certificate directory (Linux)"
    )
    args = parser.parse_args()
    try:
        result = verify_publication(
            args.bundle,
            args.publisher_pubkey_hex,
            witness_keys=tuple(args.witness_pubkey_hex),
            open_weight_only=args.open_weight_only,
        )
        write_certificate(args.output, result)
    except (OSError, ValueError, AttributeError):
        print("Unable to read publication or publish certificate.", file=sys.stderr)
        return 4
    print(result["verdict"])
    return {"VERIFIED_PUBLICATION": 0, "REFUSED": 1, "INCOMPLETE": 2}[result["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
