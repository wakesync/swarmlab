"""Boundary regressions for the standalone worker and its local supervisor."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import pytest

from swarmlab.science import benchmark_worker as worker
from swarmlab.science import paper_claim_verifier as verifier
from swarmlab.science._science_bounded import run_worker
from swarmlab.science.benchmark_papers import benchmark_papers


@pytest.mark.parametrize(
    "raw", ['{"x":1e999}', '{"x":true}', '{"x":[]}', '{"x":"\\ud800"}', " " * 4097]
)
def test_invalid_claim(raw: str) -> None:
    with pytest.raises(ValueError):
        worker.main(["verify", raw])


@pytest.mark.parametrize("fd", [1, 2])
def test_stream_cap(fd: int, tmp_path: Path) -> None:
    run = run_worker(
        (sys.executable, "-I", "-c", f'import os;os.write({fd},b"a"*1000000)'),
        tmp_path,
        {},
        monotonic() + 5,
        8192,
    )
    assert len(run.stdout) + len(run.stderr) == 8193


def test_expired_budget(tmp_path: Path) -> None:
    with pytest.raises(subprocess.TimeoutExpired):
        run_worker(("missing", "worker"), tmp_path, {}, monotonic() - 1, 8192)


def test_digest_cycle() -> None:
    cycle: list[object] = []
    cycle.append(cycle)
    with pytest.raises(ValueError, match="tree"):
        verifier.digest("cycle", cycle)


def test_worker_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paper = benchmark_papers()[0]
    path = tmp_path / "worker.py"
    monkeypatch.setattr(worker, "__file__", str(path))
    path.write_bytes(b"a\rb\r\n")
    plan = verifier.compile_claim_to_pack_spec(paper, paper.claims[0])
    assert plan.runs[0].command[4] == r"exec('a\nb\n')"
    path.write_bytes(b"x" * (verifier.MAX_WORKER_SOURCE_BYTES + 1))
    with pytest.raises(ValueError):
        verifier.compile_claim_to_pack_spec(paper, paper.claims[0])
    path.unlink()
    path.symlink_to(__file__)
    with pytest.raises(OSError):
        verifier.compile_claim_to_pack_spec(paper, paper.claims[0])
