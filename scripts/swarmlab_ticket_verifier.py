#!/usr/bin/python3 -IB
"""Jailed Firecracker verifier for ``swarmlab tickets admit|requeue|run``.

Set ``SWARMLAB_TICKET_VERIFIER`` to the absolute path of this file. It runs as root and needs
KVM, ``firecracker``, ``jailer`` and ``mke2fs``. The code is in
``src/swarmlab/sandbox/ticket_verifier.py``.

The runner starts this file inside the untrusted checkout. ``-I`` keeps that directory, the
user site and ``PYTHON*`` variables out of the import path, so never use ``python -m`` here.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    python = ROOT / ".venv" / "bin" / "python"
    # The system Python lacks the locked dependencies. A virtual environment that the caller
    # chose is kept.
    if sys.prefix == sys.base_prefix and python.is_file():
        script = str(Path(__file__).resolve())
        os.execv(python, [str(python), "-IB", script, *sys.argv[1:]])
    sys.path.insert(0, str(ROOT / "src"))
    from swarmlab.sandbox.ticket_verifier import main as run

    return run()


if __name__ == "__main__":
    raise SystemExit(main())
