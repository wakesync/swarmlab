"""Build a local SRPS v0.1 corpus from a proxy snapshot."""

import argparse
import sys
from pathlib import Path
from typing import Never

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.adapters.osint.corpus_manifest import NOTICE, build_corpus_manifest, write_corpus


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(4, "Invalid arguments; see --help.\n")


def main() -> int:
    parser = Parser(
        prog="build_corpus_manifest.py", description=__doc__, epilog=NOTICE, allow_abbrev=False
    )
    parser.add_argument(
        "bundle",
        type=Path,
        help="fetch_log.jsonl (ProxyReceipt lines), blobs/<body_sha256> for all receipts, metadata.json with max_stored_text_chars and sources (receipt_id, source_id, source_kind, evidence_tier, study_group_id, optional doi and title per 2xx)",
    )
    parser.add_argument(
        "--head-chain-sha256", help="External log head; omission yields at best INCOMPLETE"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="New directory under a private, caller-owned parent (Linux). Only BUILT exports corpus_manifest.json.",
    )
    args = parser.parse_args()
    try:
        result = build_corpus_manifest(args.bundle, args.head_chain_sha256)
        write_corpus(args.out_dir, result)
    except (ValueError, OSError):
        print("Unable to publish corpus report.", file=sys.stderr)
        return 4
    print(result["verdict"])
    return {"BUILT": 0, "REFUSED": 1, "INCOMPLETE": 2}[result["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
