"""Boundary regressions for the standalone worker and its local supervisor."""

import json
import subprocess
import sys
from pathlib import Path
from time import monotonic
from types import MappingProxyType
from unittest.mock import Mock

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


def test_proxy_cycle() -> None:
    backing: dict[str, object] = {}
    proxy = MappingProxyType(backing)
    backing["cycle"] = proxy
    with pytest.raises(ValueError, match="tree"):
        verifier.digest("cycle", proxy)


def test_surrogate_in_claim() -> None:
    paper = benchmark_papers()[0]
    plan = verifier.compile_claim_to_pack_spec(paper, paper.claims[0])
    claim = json.loads(plan.pack.verify.command[-1])
    claim["doi"] = "10.1234/\ud800"
    with pytest.raises(UnicodeEncodeError):
        worker._loads_strict_json(json.dumps(claim))


@pytest.mark.parametrize("fd,stream", [(1, "stdout"), (2, "stderr")])
@pytest.mark.parametrize("size", [8193, 65536, 1000000])
def test_overflow_receipt(
    fd: int, stream: str, size: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper = benchmark_papers()[0]
    run = run_worker(
        (sys.executable, "-I", "-c", f'import os;os.write({fd},b"a"*{size})'),
        tmp_path,
        {},
        monotonic() + 5,
        verifier.MAX_STDOUT_BYTES,
    )
    # Replay the same captured bytes with both outcomes of the exit/kill race.
    monkeypatch.setattr(verifier, "run_worker", Mock(return_value=run))
    ids: set[str] = set()
    for code in (0, -9):
        run.returncode = code
        receipt = verifier.verify_paper_claim(paper, paper.claims[0])
        assert receipt.error == f"worker {stream} too large"
        assert receipt.runs[0].exit_code == -9
        ids.add(receipt.receipt_id)
    assert len(ids) == 1
