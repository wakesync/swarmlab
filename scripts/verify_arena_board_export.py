#!/usr/bin/env python3
"""Verify a signed Arena snapshot offline and publish new public JSON.

Exit codes: 0 success, 2 usage or policy, 3 snapshot refused, 4 file error.
Entry 0 denotes the entire file. Supply trusted Witness keys and public Arena
pins independently of the snapshot. Use an existing trusted output directory.
No production snapshot writer exists yet. Attribution rests on its signer. A mistakenly pinned held-out
problem without markers cannot be detected. A future snapshot passes later
--minimum-time checks until that bound exceeds its timestamp; set --maximum-time.
PACK_SHA256 hashes exact manifest.json bytes when present, otherwise lock.json
bytes. LOCK_SHA256 always hashes lock.json bytes. Do not copy manifest_sha256
from inside a lock file: it is not the file-byte digest.
"""

from __future__ import annotations

import argparse
import os
import secrets
import stat
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import NoReturn

from swarmlab.contracts import EvidenceLevel, MetricDirection
from swarmlab.telemetry.arena_board_verifier import MAX_BYTES, Pin, Refused, verify_board


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(2, "entry 0: invalid arguments\n")


@contextmanager
def _parent(path: Path) -> Generator[int]:
    """Walk without following symlinks, holding the parent through placement."""
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    fd = os.open(path.anchor or ".", flags)
    try:
        for part in path.parent.parts[bool(path.anchor) :]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(path: Path) -> bytes:
    with _parent(path) as parent:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError
            return stream.read(MAX_BYTES + 1)


def _publish(path: Path, data: bytes) -> None:
    with _parent(path) as parent:
        temp = ".arena-" + secrets.token_hex(16)
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fchmod(fd, 0o644)
                os.fsync(fd)
            os.link(temp, path.name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
        except BaseException:
            os.unlink(temp, dir_fd=parent)
            raise
        # Link creation commits the export. A cleanup error cannot undo it.
        try:
            os.unlink(temp, dir_fd=parent)
        except OSError:
            print("entry 0: published; temporary cleanup failed", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new file, never overwritten")
    parser.add_argument(
        "--key",
        action="append",
        required=True,
        help="trusted Ed25519 public key hex (repeatable, max 8)",
    )
    parser.add_argument(
        "--allow",
        action="append",
        nargs=5,
        required=True,
        metavar=("PACK", "PROBLEM", "PACK_SHA256", "LOCK_SHA256", "DIRECTION"),
        help="public pair, pack and lock byte hashes, minimize/maximize (repeatable)",
    )
    parser.add_argument("--evidence-floor", type=int, choices=range(5), required=True)
    parser.add_argument(
        "--minimum-time",
        type=int,
        default=0,
        help="minimum Unix seconds; omit to accept old snapshots",
    )
    parser.add_argument("--maximum-time", type=int, help="inclusive upper bound in Unix seconds")
    args = parser.parse_args(argv)
    try:
        keys = [bytes.fromhex(k) for k in args.key]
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
            len(keys) > 8
            or any(len(k) != 32 for k in keys)
            or args.minimum_time < 0
            or (args.maximum_time is not None and args.maximum_time < args.minimum_time)
            or len(pins) > 4096
            or len({(p.pack_id, p.problem_id) for p in pins}) != len(pins)
        ):
            raise ValueError
    except ValueError:
        print("entry 0: invalid policy", file=sys.stderr)
        return 2
    try:
        data = verify_board(
            _read(args.snapshot),
            trusted_keys=keys,
            pins=pins,
            evidence_floor=EvidenceLevel(args.evidence_floor),
            minimum_time=args.minimum_time,
            maximum_time=args.maximum_time,
        )
        _publish(args.out, data)
    except Refused as exc:
        print(exc, file=sys.stderr)
        return 3
    except (OSError, ValueError):
        print("entry 0: file error", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
