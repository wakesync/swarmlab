"""Recorded quorum stops: durability, authenticity, and use by the code before them."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
import tarfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import ledger_compat_probe as probe
from swarmlab import cli
from swarmlab.contracts import LedgerIntegrityError
from swarmlab.contracts.ledger_db import DB_NAME, audit_key
from swarmlab.contracts.ledger_import import export_ledger, file_view
from swarmlab.harness.live_agent import LostQuorum, NicheReference, guarded_frontier

ROOT = Path(__file__).resolve().parents[1]
# The last main commit before stop records. A rollback goes back to this code.
OLD_SHA = "69dea1f3310c13849c3b83ed4bcd1565eaf58ac5"
LOST = [0.9, 1.1, 1.1, 1.1]
WIN = [0.8] * 5
type Run = Callable[..., dict[str, Any]]


@pytest.fixture(scope="module")
def old(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """Run the probe on the real old source. Needs full git history (CI fetches it)."""
    src = tmp_path_factory.mktemp("old")
    archive = subprocess.run(
        ["git", "archive", OLD_SHA, "src"], cwd=ROOT, check=True, capture_output=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(src, filter="data")

    def run(root: Path, *args: object) -> dict[str, Any]:
        done = subprocess.run(
            [sys.executable, "-B", str(ROOT / "tests/ledger_compat_probe.py"), str(root)]
            + [str(a) for a in args],
            env=dict(os.environ, PYTHONPATH=str(src / "src")),
            check=True,
            capture_output=True,
            text=True,
        )
        out = json.loads(done.stdout)
        assert Path(out.pop("source")).is_relative_to(src)
        return out

    return run


def rows(root: Path, sql: str) -> list[Any]:
    db = sqlite3.connect(root / DB_NAME)
    try:
        return db.execute(sql).fetchall()
    finally:
        db.close()


def schema(root: Path) -> str:
    return rows(root, "SELECT value FROM meta WHERE key='schema'")[0][0]


def execute(root: Path, sql: str, *args: object) -> None:
    db = sqlite3.connect(root / DB_NAME)
    with db:
        db.execute(sql, args)
    db.close()


def stop(root: Path, value: str = "2", scores: list[float] = LOST) -> None:
    assert not probe.publish(root, value, scores, lost=LostQuorum())


def test_old_partial_batches_stay_retryable_in_new_code(tmp_path: Path, old: Run) -> None:
    before = old(tmp_path, "publish", "2", *LOST)
    assert before == {"promoted": False, "best": None, "batches": [4], "seen": []}
    assert probe.read(tmp_path) == {"best": None, "batches": [4], "seen": []}
    # A promotion that old code made after such a batch must survive the upgrade.
    assert old(tmp_path, "publish", "2", *WIN)["promoted"]
    assert probe.read(tmp_path)["best"] == 0.8


def test_new_code_without_stops_leaves_a_ledger_old_code_can_share(
    tmp_path: Path, old: Run
) -> None:
    assert not probe.publish(tmp_path, "2", LOST)
    audit_key(tmp_path)  # The audit key alone must not lock old code out either.
    assert schema(tmp_path) == "1"
    assert old(tmp_path, "read") == probe.read(tmp_path)
    assert old(tmp_path, "publish", "2", *WIN)["promoted"]
    assert probe.read(tmp_path) == {"best": 0.8, "batches": [4, 5], "seen": ["2"]}


def test_first_stop_locks_old_code_out_instead_of_giving_a_redraw(tmp_path: Path, old: Run) -> None:
    probe.publish(tmp_path, "9", [0.95] * 5)
    assert old(tmp_path, "read")["best"] == 0.95
    stop(tmp_path)
    assert schema(tmp_path) == "2"
    after = probe.read(tmp_path)
    assert after == {"best": 0.95, "batches": [5, 4], "seen": ["2", "9"]}
    # An old coordinator still running, and a rollback, both fail closed.
    for args in (["read"], ["publish", "2", *WIN]):
        out = old(tmp_path, *args)
        assert "unsupported ledger schema" in out["error"] and "promoted" not in out
    assert probe.read(tmp_path) == after
    assert not probe.publish(tmp_path, "2", WIN)


def test_export_is_the_only_way_back_and_names_what_it_drops(
    tmp_path: Path, old: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    root, out = tmp_path / "ledger", tmp_path / "out"
    stop(root)
    key = audit_key(root).hex()
    with pytest.raises(ValueError, match="1 stopped quorums"):
        export_ledger(root, out)
    assert not out.exists()
    ((attempt_id,),) = rows(root, "SELECT attempt_id FROM batches")
    args = ["export-ledger", "--ledger", str(root), "--out", str(out), "--drop-stops"]
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["dropped_stops"] == [attempt_id]
    assert not any(key.encode() in p.read_bytes() for p in out.rglob("*") if p.is_file())
    with file_view(root) as view:
        assert (view / "attempts").is_dir()
    # The remaining exposure of a rollback: the stopped patch gets another draw.
    assert old(out, "publish", "2", *WIN)["promoted"]


def test_a_stop_only_judges_under_the_rules_it_was_made_with(tmp_path: Path) -> None:
    stop(tmp_path)

    def seen(**kwargs: Any) -> int:
        policy = replace(probe.POLICY, **kwargs)
        return len(guarded_frontier(tmp_path, probe.PROBLEM, probe.FLOOR, policy)[3])

    assert seen() == 1
    assert seen(quorum=7) == seen(noise_floor_ratio=0.0) == 0


@pytest.mark.parametrize(
    ("scores", "niche"),
    [
        ([0.9, 0.9, 1.1], None),
        (LOST, NicheReference(1.5, "app.py")),
        (LOST, NicheReference(None, "app.py")),
        ([0.9, 1.1, 1.1, 1.1, 1.1], None),
    ],
)
def test_an_unsupported_stop_claim_is_not_recorded(
    tmp_path: Path, scores: list[float], niche: NicheReference | None
) -> None:
    probe.publish(tmp_path, "2", scores, lost=LostQuorum(niche))
    assert schema(tmp_path) == "1"


def test_a_tampered_or_misplaced_stop_is_corruption(tmp_path: Path) -> None:
    for name, sql in {
        "edited": "UPDATE stops SET body=CAST(replace(CAST(body AS TEXT), '0.01', '0.02') AS BLOB)",
        "garbage": "UPDATE stops SET body=x'00'",
        "moved": "UPDATE stops SET seq=2",
    }.items():
        root = tmp_path / name
        stop(root)
        probe.publish(root, "3", LOST)
        assert probe.read(root)["seen"] == ["2"]
        execute(root, sql)
        with pytest.raises(LedgerIntegrityError, match="quorum stop record"):
            probe.read(root)


@pytest.mark.parametrize(
    "target",
    ["full quorum", "judged patch", "other problem", "no batch", "seq zero", "negative seq"],
)
def test_a_stop_moved_where_it_is_not_needed_is_still_corruption(
    tmp_path: Path, target: str
) -> None:
    stop(tmp_path)
    probe.publish(tmp_path, "3", [1.1] * 5)
    probe.publish(tmp_path, "3", LOST)
    if target == "other problem":
        execute(tmp_path, "UPDATE batches SET problem_id='other' WHERE seq=2")
    probe.read(tmp_path)
    seq = {"judged patch": 3, "no batch": 99, "seq zero": 0, "negative seq": -1}.get(target, 2)
    execute(tmp_path, "UPDATE stops SET seq=?", seq)
    # Unnoticed, the move would make the stopped patch retryable.
    with pytest.raises(LedgerIntegrityError, match="quorum stop record"):
        probe.read(tmp_path)
    with pytest.raises(LedgerIntegrityError, match="quorum stop record"):
        probe.publish(tmp_path, "2", WIN)


def test_batch_and_stop_commit_together(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.harness import live_agent

    probe.publish(tmp_path, "9", [0.95] * 5)

    def fail(*_args: object) -> None:
        raise RuntimeError("crash before the stop is stored")

    monkeypatch.setattr(live_agent, "save_stop", fail)
    with pytest.raises(RuntimeError):
        stop(tmp_path)
    assert probe.read(tmp_path)["batches"] == [5] and schema(tmp_path) == "1"
