"""Read-only RSI sentinel. Exit 0 HOLD, 5 WARN, 2 usage, 3 ROLLBACK, 4 REFUSED.

Automation must require valid result JSON matching the exit code. Exit 0 alone
is not HOLD: --help or closed standard output can also exit 0 without a result.
"""

import argparse
import json
import os
import stat
from pathlib import Path

from swarmlab.rsi.rollback_guard import Evidence, Result, evaluate

MAX_BYTES = 8 * 1024 * 1024
EXIT = {"HOLD": 0, "WARN": 5, "ROLLBACK": 3, "REFUSED": 4}


def _unique(items: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def _read(path: Path) -> Evidence:
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("symlink")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
            raise ValueError("invalid file")
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("oversized file")
    # Pydantic accepts repeated keys. Check the same UTF-8 document first.
    json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    return Evidence.model_validate_json(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("evidence", type=Path)
    parser.add_argument(
        "--trusted-head", help="independently pinned Plan.head() digest; absent means REFUSED"
    )
    parser.add_argument("--look", type=int, required=True, help="scheduled one-based look")
    parser.add_argument(
        "--previous-windows",
        help="independently retained windows_sha256 from the preceding look; required after look 1",
    )
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    try:
        result = evaluate(
            _read(args.evidence),
            trusted_head=args.trusted_head,
            look=args.look,
            previous_windows=args.previous_windows,
        )
    except (OSError, ValueError, RecursionError, OverflowError):
        result = Result(verdict="REFUSED", anchored=False, reason="Unreadable or invalid evidence.")
    print(result.render(args.markdown), end="")
    return EXIT[result.verdict]


if __name__ == "__main__":
    raise SystemExit(main())
