"""Check a local Arena patch without submitting it or running candidate code."""

import argparse
import sys
from pathlib import Path
from typing import NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.mcp.contributor_doctor import diagnose_submission
from swarmlab.mcp.models import Limits


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(4, "Invalid arguments. See --help.\n")


def main() -> int:
    parser = Parser(prog="check_arena_join_readiness.py", description=__doc__, allow_abbrev=False)
    parser.add_argument("--patch", required=True, type=Path)
    parser.add_argument("--problem-id", required=True)
    parser.add_argument("--board", type=Path)
    parser.add_argument("--board-pubkey", help="Pinned Ed25519 public key in hex")
    parser.add_argument("--base-sha")
    parser.add_argument(
        "--allowed-path",
        action="append",
        help="Repeat for each allowed path; default: all safe paths",
    )
    parser.add_argument("--frozen-path", action="append", default=[])
    parser.add_argument("--max-patch-bytes", type=int, default=Limits().max_patch_bytes)
    parser.add_argument(
        "--salt-stdin", action="store_true", help="Read the secret MCP nonce from stdin, not argv"
    )
    parser.add_argument("--lease-id")
    parser.add_argument("--contributor-id")
    parser.add_argument("--out", type=Path, help="New report directory (Linux)")
    args = parser.parse_args()
    try:
        salt = (
            sys.stdin.buffer.read(131).decode("ascii").removesuffix("\n").removesuffix("\r")
            if args.salt_stdin
            else None
        )
        report = diagnose_submission(
            args.patch,
            args.problem_id,
            board=args.board,
            board_pubkey=args.board_pubkey,
            base_sha=args.base_sha,
            allowed_paths=args.allowed_path,
            frozen_paths=args.frozen_path,
            max_patch_bytes=args.max_patch_bytes,
            salt=salt,
            lease_id=args.lease_id,
            contributor_id=args.contributor_id,
        )
        if args.out is not None:
            report.write(args.out)
        sys.stdout.write(report.markdown())
        return report.exit_code
    except (OSError, ValueError):
        sys.stderr.write(
            "Invalid input or I/O failure. Use regular files and a new output directory.\n"
        )
        return 4


if __name__ == "__main__":
    sys.exit(main())
