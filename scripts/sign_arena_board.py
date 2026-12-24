#!/usr/bin/env python3
"""Sign a public Arena board snapshot from Witness receipts, or verify one offline.

scripts/verify_arena_board_export.py reads the same files and publishes the ranked board.

Exit codes:
    0  snapshot signed and written, or fully verified
    1  refused: nothing was written, or the snapshot must not be trusted
    2  bad arguments
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spec_lock import check_all_problem_locks
from swarmlab.mcp.board_signer import (
    MAX_RECEIPTS_BYTES,
    MAX_SNAPSHOT_BYTES,
    PUBLIC_PACKS,
    BoardSignerError,
    PackPins,
    ProblemPin,
    check_signed_snapshot,
    load_pack_pins,
    load_signing_key,
    parse_rows,
    read_text,
    sign_snapshot,
    write_snapshot,
)


def _normal(path: Path) -> Path:
    """Resolve ``..`` lexically. Symlinks are refused where files are opened."""
    normal = os.path.normpath(path.absolute())
    # POSIX lets normpath keep exactly two leading slashes. Linux reads them as one.
    return Path("/" + normal.lstrip("/"))


def _snapshot_time(text: str | None) -> int:
    if text is None:
        return int(time.time())
    if not re.fullmatch(r"-?[0-9]{1,20}", text, re.ASCII):
        raise BoardSignerError("snapshot_time must be a base-10 integer")
    return int(text)


def _problem_pin(text: str) -> ProblemPin:
    problem_id, _, pins = text.partition("=")
    command, _, base = pins.partition(":")
    known = [pack[problem_id] for pack in PUBLIC_PACKS.values() if problem_id in pack]
    if not known:
        raise BoardSignerError("--problem-pin does not name a public problem")
    try:
        return ProblemPin(
            problem_id=problem_id,
            direction=known[0].direction,
            command_sha256=command,
            base_sha=base,
        )
    except ValueError:
        raise BoardSignerError(
            "--problem-pin must look like PROBLEM_ID=COMMAND_SHA256:BASE_SHA"
        ) from None


def _locked_pack(pack_dir: Path) -> PackPins:
    """Pin the pack only when the repository's own lock gate accepts it."""
    pack = _normal(pack_dir)
    pins = load_pack_pins(pack)
    if pack.parent.name != "problems":
        raise BoardSignerError("--pack-dir must be a directory under problems/")
    if check_all_problem_locks(pack.parent.parent):
        raise BoardSignerError("problem locks do not verify; run scripts/spec_lock.py")
    return pins


def _sign(args: argparse.Namespace) -> str:
    out: Path = args.out
    snapshot_time = _snapshot_time(args.snapshot_time)
    for source in (args.signing_key, args.receipts):
        if out.exists() and source.exists() and os.path.samefile(out, source):
            raise BoardSignerError("--out would overwrite an input file")
    if _normal(out).is_relative_to(_normal(args.pack_dir).parent):
        raise BoardSignerError("--out must not be inside the problems directory")
    pins = _locked_pack(args.pack_dir)
    receipts = read_text(args.receipts, "receipts", max_bytes=MAX_RECEIPTS_BYTES)
    key = load_signing_key(args.signing_key)
    snapshot = sign_snapshot(
        parse_rows(receipts, problem_pack=pins.pack_id),
        pins=pins,
        key=key,
        trusted_witness_pubkeys=args.witness_public_key,
        snapshot_time=snapshot_time,
        problem_pins=[_problem_pin(text) for text in args.problem_pin],
    )
    write_snapshot(out, snapshot)
    return (
        f"SIGNED pack_id={pins.pack_id} receipts={len(snapshot.entries)} "
        f"snapshot_time={snapshot.snapshot_time} public_key={key.public_key_hex}"
    )


def _verify(args: argparse.Namespace) -> str:
    snapshot = check_signed_snapshot(
        read_text(args.snapshot, "snapshot", max_bytes=MAX_SNAPSHOT_BYTES),
        public_key_hex=args.public_key,
        trusted_witness_pubkeys=args.witness_public_key,
        expected_pins=None if args.pack_dir is None else load_pack_pins(_normal(args.pack_dir)),
        problem_pins=[_problem_pin(text) for text in args.problem_pin],
    )
    return (
        f"PASS pack_id={snapshot.entries[0].pack_id} receipts={len(snapshot.entries)} "
        f"snapshot_time={snapshot.snapshot_time}"
    )


class _Parser(argparse.ArgumentParser):
    """Subcommands inherit this class."""

    def error(self, message: str) -> NoReturn:
        # argparse quotes input in some messages: a mistyped option could precede a secret.
        super().error("invalid or missing arguments")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(description=(__doc__ or "").partition("\n")[0], allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)

    sign = commands.add_parser("sign-snapshot", allow_abbrev=False, help="sign a board")
    sign.add_argument("--pack-dir", type=Path, required=True, help="problems/<pack>")
    sign.add_argument(
        "--receipts",
        type=Path,
        required=True,
        help="JSON or JSONL rows with a Witness receipt and a contributor",
    )
    sign.add_argument("--signing-key", type=Path, required=True, help="seed file, mode 0600")
    sign.add_argument("--out", type=Path, required=True, help="snapshot file to replace")
    sign.add_argument("--snapshot-time", help="Unix seconds (default: now)")

    verify = commands.add_parser("verify-snapshot", allow_abbrev=False, help="verify offline")
    verify.add_argument("--snapshot", type=Path, required=True)
    verify.add_argument("--public-key", required=True, help="pinned board key, 64 hex characters")
    verify.add_argument("--pack-dir", type=Path, help="also require this exact pack version")

    for command in (sign, verify):
        command.add_argument(
            "--witness-public-key",
            action="append",
            required=True,
            help="pinned Witness key, 64 hex characters (repeatable)",
        )
        command.add_argument(
            "--problem-pin",
            action="append",
            default=[],
            metavar="PROBLEM_ID=COMMAND_SHA256:BASE_SHA",
            help="required for problems whose command and base are not fixed in the registry",
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        print(_sign(args) if args.command == "sign-snapshot" else _verify(args))
    except BoardSignerError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"REFUSED: {exc.strerror or 'file error'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
