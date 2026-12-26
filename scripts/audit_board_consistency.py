#!/usr/bin/env python3
"""Audit signed Arena snapshots offline. See --allow for independent public pins."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarmlab.contracts import EvidenceLevel, MetricDirection
from swarmlab.telemetry import board_consistency_audit as auditor
from swarmlab.telemetry.arena_board_verifier import Pin


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(4, "Invalid audit arguments. See --help.\n")


def _key(text: str) -> bytes:
    if not re.fullmatch("[0-9a-f]{64}", text):
        raise ValueError
    return bytes.fromhex(text)


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        prog="audit_board_consistency.py",
        allow_abbrev=False,
        description=auditor.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Exit: 0 consistent, 1 refused, 2 incomplete, 4 usage or I/O error.",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        required=True,
        action="append",
        help="repeat in increasing snapshot time order per pack (max 8)",
    )
    parser.add_argument(
        "--evidence-floor",
        default=EvidenceLevel.VERIFIED_ORACLE.value,
        type=int,
        choices=range(5),
        help="minimum evidence level (default 4 VERIFIED_ORACLE; 2 LIMITED)",
    )
    parser.add_argument("--board-key", required=True, help="pinned Ed25519 public key hex")
    parser.add_argument(
        "--witness-key",
        action="append",
        help="pinned Witness public key hex (repeatable; defaults to board key)",
    )
    parser.add_argument(
        "--allow",
        action="append",
        nargs=5,
        required=True,
        metavar=("PACK", "PROBLEM", "PACK_SHA256", "LOCK_SHA256", "DIRECTION"),
        help=(
            "one pin per pack and problem ID for the whole series; "
            "manifest (else lock) and lock file hashes, minimize/maximize"
        ),
    )
    parser.add_argument(
        "--manifest", type=Path, help="explicit deny lists; absence means incomplete"
    )
    parser.add_argument(
        "--manifest-sha256", help="trusted exact file digest, required with --manifest"
    )
    parser.add_argument(
        "--receipts", type=Path, help="optional array of all distinct Witness receipts"
    )
    parser.add_argument(
        "--out-dir",
        "--out",
        type=Path,
        required=True,
        help="new directory in a trusted existing parent (Linux)",
    )
    args = parser.parse_args(argv)
    try:
        key = _key(args.board_key)
        keys = [_key(k) for k in args.witness_key] if args.witness_key else [key]
        pins = [
            Pin(
                pack_id=p,
                problem_id=t,
                pack_sha256=m,
                lock_sha256=lock,
                direction=MetricDirection(d),
            )
            for p, t, m, lock, d in args.allow
        ]
        if (
            len(args.snapshot) > auditor.MAX_BOARDS
            or len(set([key, *keys])) > 8
            or len(pins) > 4096
            or len({(p.pack_id, p.problem_id) for p in pins}) != len(pins)
            or (args.manifest is None) != (args.manifest_sha256 is None)
        ):
            raise ValueError
        if args.manifest_sha256 is not None:
            _key(args.manifest_sha256)

        def read(path: Path, limit: int = auditor.MAX_BYTES) -> bytes | None:
            try:
                return auditor.read_input(path, limit)
            except (ValueError, OSError):
                return None

        boards = [read(path) for path in args.snapshot]
        manifest = read(args.manifest) if args.manifest else None
        receipts = read(args.receipts, auditor.MAX_RECEIPTS_BYTES) if args.receipts else None
        missing_manifest = args.manifest is not None and manifest is None
        missing_receipts = args.receipts is not None and receipts is None
        report = auditor.audit(
            boards,
            evidence_floor=EvidenceLevel(args.evidence_floor),
            board_key=key,
            witness_keys=keys,
            pins=pins,
            manifest=manifest,
            unreadable_manifest=missing_manifest,
            unreadable_receipts=missing_receipts,
            manifest_sha256=args.manifest_sha256,
            receipts=receipts,
        )
        if (None in boards or missing_manifest or missing_receipts) and report[
            "verdict"
        ] != "REFUSED":
            raise OSError
        auditor.publish(args.out_dir, report)
    except (ValueError, OSError):
        print("Invalid policy or audit file error.", file=sys.stderr)
        return 4
    print(report["verdict"])
    return auditor.EXIT[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
