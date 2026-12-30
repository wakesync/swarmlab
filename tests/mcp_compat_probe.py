"""Settle one MCP state directory with whichever swarmlab is on PYTHONPATH.

    python tests/mcp_compat_probe.py STATE_DIR NOW

Run by test_mcp_timed_identity.py. Prints one JSON object. It only uses names that exist at f35cf7f.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import swarmlab
from swarmlab.contracts import Attempt, ProblemSpec, VerificationReceipt
from swarmlab.mcp.service import BountyService
from swarmlab.mcp.witness import SAMPLE_BOUNTIES

SPEC = SAMPLE_BOUNTIES[0].model_copy(
    update={"timed": True, "min_replicates": 3, "noise_floor_ratio": 0.02}
)


def offline(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
    raise RuntimeError("offline")


def main() -> None:
    now = float(sys.argv[2])
    service = BountyService(Path(sys.argv[1]), [SPEC], offline, principal=None, clock=lambda: now)
    error = None
    try:
        service.recover()  # What the server does when it starts.
    except Exception as exc:
        error = type(exc).__name__
    best = service.store.current_best()[SPEC.bounty_id]
    service.close()
    print(json.dumps({"source": swarmlab.__file__, "error": error, "best": best}))


if __name__ == "__main__":
    main()
