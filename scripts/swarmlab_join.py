#!/usr/bin/env python3
"""Read-only Phase 3 contributor Arena Join CLI and offline Witness receipt verifier.

Thin wrapper delegating directly to ``swarmlab.mcp.join_cli``.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None) -> int:
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from swarmlab.mcp.join_cli import main as run

    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
