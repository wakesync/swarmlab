"""Exercise sibling fleet processes against one ledger, without workers."""

import json
import multiprocessing as mp
from dataclasses import replace
from pathlib import Path
from typing import Any

from swarmlab.cluster import fleet_runner as fleet
from swarmlab.contracts import VerificationReceipt, compute_receipt_id
from swarmlab.harness import live_agent as live
from swarmlab.harness.file_lock import snapshot_lock
from swarmlab.telemetry.schema import EventKind
from swarmlab.telemetry.store import TelemetryStore
from test_map_elites_fleet import _make_config, _make_outcome


def _writer(root: Path, barrier: Any, index: int) -> None:
    cfg = replace(_make_config(root), status_path=root / "status.json", run_id=f"run-{index}")
    runner = fleet.FleetRunner(cfg)
    problem = cfg.tasks[0].problem
    hint, reservation = runner._prepare_episode_frontier_hint(problem, 0)
    assert hint and reservation
    outcome = _make_outcome(
        cfg,
        f"child{index}.rs",
        6.0 + index,
        hint.seed_attempt_id,
        replicates=3,
        save_to_ledger=False,
    )
    assert outcome.attempt and outcome.receipt
    barrier.wait(timeout=10)
    with TelemetryStore(root / "telemetry.sqlite") as store:
        store.append("shared", kind=EventKind.RUN_LIFECYCLE, tick=index, ts_ms=1000)
    runner._commit_niche_reservation(reservation)
    barrier.wait(timeout=10)
    extra: list[VerificationReceipt] = []
    for score in (5.9 + index, 6.1 + index):
        draft = outcome.receipt.model_copy(update={"metric_value": score})
        extra.append(draft.model_copy(update={"receipt_id": compute_receipt_id(draft)}))
    live.record_live_attempt(
        root,
        problem,
        outcome.attempt,
        outcome.receipt,
        [],
        "test",
        {},
        additional=extra,
        evidence_floor=cfg.evidence_floor,
    )
    live.guarded_frontier(root, problem, cfg.evidence_floor, live.DEFAULT_POLICY)
    runner._insert_niche(problem, outcome)
    runner.write_status()


def _stall(path: Path, ready: Any) -> None:
    with snapshot_lock(path):
        path.with_suffix(".tmp").write_text("[")
        ready.set()
        mp.Event().wait(30)


def test_sibling_writers(tmp_path: Path) -> None:
    ctx = mp.get_context("fork")
    cfg = _make_config(tmp_path)
    problem = cfg.tasks[0].problem
    runner = fleet.FleetRunner(cfg)
    runner._account(problem, _make_outcome(cfg))
    relay = tmp_path / "relay" / f"{problem.problem_id}.json"
    ready = ctx.Event()
    stalled = ctx.Process(target=_stall, args=(relay, ready))
    stalled.start()
    try:
        assert ready.wait(5)
    finally:
        stalled.kill()
        stalled.join(5)
    count = 8
    barrier = ctx.Barrier(count)
    writers = [ctx.Process(target=_writer, args=(tmp_path, barrier, i)) for i in range(count)]
    try:
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join(15)
            assert writer.exitcode == 0
    finally:
        for writer in writers:
            if writer.is_alive():
                writer.kill()
                writer.join(5)
    batches = json.loads(relay.read_text())
    assert len(batches) == count + 1
    assert len({batch[0] for batch in batches}) == count + 1
    receipts = live.LedgerStore(tmp_path).list_receipts(problem.problem_id)
    owners = {r.receipt_id: r.attempt_id for r in receipts}
    for batch in batches[1:]:
        assert len(batch) == len(set(batch)) == 3
        assert len({owners[rid] for rid in batch}) == 1
    archive = fleet.FleetRunner(cfg)._archive
    assert archive and len(archive.entries) == count + 1
    assert archive.total_selections == archive.entries["a.rs"].offspring_improvements == count
    runs = {json.loads(p.read_text())["run_id"] for p in (tmp_path / "status.json.runs").glob("*")}
    assert runs == {f"run-{i}" for i in range(count)}
    assert json.loads((tmp_path / "status.json").read_text())["run_id"] in runs
    with TelemetryStore(tmp_path / "telemetry.sqlite") as store:
        assert len(list(store.iter_events("shared"))) == count
