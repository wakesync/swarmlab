"""Replay the complete RLVR simulation twice. SWARMLAB_RLVR_SEEDS=0,7,13 adds seeds.

Each seed varies the fault order, reward pattern, lost cleanups, close/reap
winner and an extra held operation and contender beyond the mandatory races.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def _replay(seed: int, hash_seed: int, output: Path) -> str:
    case = Path(__file__).with_name("rlvr_dst_case.py")
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-q", str(case)],
            env={
                **os.environ,
                "PYTHONHASHSEED": str(hash_seed),
                "RLVR_DST_SEED": str(seed),
                "RLVR_DST_OUTPUT": str(output),
            },
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"seed={seed} hash_seed={hash_seed} replay exceeded 180 seconds")
    if result.returncode:
        pytest.fail(f"seed={seed} hash_seed={hash_seed}\n{result.stdout}\n{result.stderr}")
    return output.read_text()


@pytest.mark.slow
@pytest.mark.parametrize("seed", [int(s) for s in os.getenv("SWARMLAB_RLVR_SEEDS", "0").split(",")])
def test_rlvr_replay(tmp_path: Path, seed: int) -> None:
    first = _replay(seed, 1, tmp_path / "first")
    second = _replay(seed, 987, tmp_path / "second")
    assert len(first) == 64 and first == second, (seed, first, second)
