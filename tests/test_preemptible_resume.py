"""Offline fault injection: detached coordinator, discarded scratch, retired GPU."""

from __future__ import annotations

import contextlib
import hashlib
import json
import multiprocessing
import os
import shutil
import sqlite3
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cli import main
from swarmlab.cluster import recovery_bundle, resume
from swarmlab.cluster.recovery_bundle import export_checkpoint, recover
from swarmlab.cluster.resume import MAX_PAUSES_PER_ROUND, RoundJournal, RunConfig, Turn
from swarmlab.cluster.workspace_replay import (
    WorkspaceOracle,
    apply_delta,
    materialize,
    workspace_digest,
)
from swarmlab.contracts.hashing import canonical_json_bytes, canonical_sha256
from swarmlab.telemetry.artifacts import canonical_gzip
from swarmlab.telemetry.checkpoint import PRIVATE_MARKER, RecoveryFiles, digest
from swarmlab.telemetry.flusher import flush_bundle, load_and_verify_bundle
from swarmlab.telemetry.schema import EventKind, SwarmEvent, build_event, turn_key, turn_seed


def config() -> RunConfig:
    return RunConfig(
        run_id="chaos",
        run_seed=987,
        agents=tuple(f"agent-{i}" for i in range(8)),
        budget_cap_micro=72,
        gpu_sku="A",
        reproducibility_tier="strict_inference",
        oracle=WorkspaceOracle(path="work/answer", expected_sha256=digest(b"2\n")),
    )


def prepare(
    j: RoundJournal, agent: str, cost: int = 3, scratch: Path | None = None
) -> tuple[Turn, bytes]:
    s = j.summary()
    r = int(s["round_idx"])
    seed = turn_seed(j.config.run_seed, agent, r)
    prompt = digest(f"{agent}:{r}:{s['board_seq_watermark']}:{s['frontier_sha256']}".encode())
    key = turn_key(j.config.run_id, agent, r, 0, prompt, seed)
    tree = j.workspace(agent)
    if scratch:
        materialize(tree, scratch)
        assert (scratch / "work/answer").read_text() == f"{r - 1}\n"
    old = (
        "--- /dev/null\n+++ b/work/answer\n@@ -0,0 +1 @@\n"
        if not tree
        else f"--- a/work/answer\n+++ b/work/answer\n@@ -1 +1 @@\n-{tree['work/answer']}"
    )
    patch = (old + f"+{r}\n").encode()
    updated = apply_delta(tree, patch)
    response = f"completion:{key}"
    t = Turn(
        round_idx=r,
        agent_id=agent,
        prompt_sha256=prompt,
        turn_key=key,
        turn_seed=seed,
        response=response,
        response_sha256=digest(response.encode()),
        gpu_sku=s["gpu_sku"],
        model_id="mock",
        provider="local",
        weights_rev8="abcd1234",
        engine_oci_digest="sha256:" + digest(b"mock"),
        batch_invariant_mode=True,
        finish_reason="stop",
        attempt_no=1,
        preemption_count_at_commit=s["losses"],
        patch_sha256=digest(patch),
        workspace_sha256=workspace_digest(updated),
        board_post_draft=f"{agent}:{r}",
        oracle_verdict=j.config.oracle.verdict(updated),
        cost_micro=cost,
    )
    return t, patch


def finish(j: RoundJournal, agent: str, scratch: Path | None = None) -> Turn:
    j.reserve(j.summary()["round_idx"], agent, 3)
    t, patch = prepare(j, agent, scratch=scratch)
    j.stage(t, patch)
    j.stage(t, patch)
    return t


def drop(j: RoundJournal, bundle: Path) -> None:
    j.pause("old", "connection reset")
    m = export_checkpoint(j, bundle)
    assert not j.replace("wrong", "B", m.manifest_sha256)
    assert j.replace("replacement", "A", m.manifest_sha256)


def forge(bundle: Path, events: Sequence[SwarmEvent], summary_sha256: str) -> None:
    """Point a bundle at another history, with every hash consistent."""
    files = RecoveryFiles(bundle)
    raw = b"".join(canonical_json_bytes(e) + b"\n" for e in events)
    barrier = recovery_bundle._barrier(tuple(events))
    chunk, snapshot = canonical_gzip(raw), canonical_gzip(canonical_json_bytes(barrier))
    files.write(recovery_bundle._chunk(digest(chunk)), chunk)
    files.write(recovery_bundle._snapshot_path(digest(snapshot)), snapshot)
    fields = {
        "format": "swarmlab.private-checkpoint.v1",
        "run_id": events[0].run_id,
        "chunks": [digest(chunk)],
        "event_count": len(events),
        "barrier_seq": barrier.seq,
        "history_sha256": digest(raw),
        "snapshot_sha256": digest(snapshot),
        "summary_sha256": summary_sha256,
    }
    manifest = {**fields, "manifest_sha256": canonical_sha256(fields)}
    files.write(Path("manifest.json"), canonical_json_bytes(manifest))


def crash(root: Path, bundle: Path) -> None:
    j = RoundJournal(root, config())
    for r in range(3):
        for i, agent in enumerate(reversed(j.config.agents)):
            if (r, i) in ((1, 3), (2, 6)):
                j.reserve(r, agent, 3)
                drop(j, bundle)
                if r == 2:
                    export_checkpoint(j, bundle)
                    os._exit(31)  # Real process loss, no close/checkpoint handlers.
            finish(j, agent)
        j.seal()


def dirty_worker(tree: dict[str, str], scratch: Path, pipe: Connection) -> None:
    materialize(tree, scratch)
    (scratch / "work/answer").write_text("partial verification")
    pipe.send("verifying")
    pipe.recv()  # Killed by the supervisor before a turn can be staged.


def scientific(j: RoundJournal) -> tuple[object, ...]:
    return (
        j.summary()["frontier_sha256"],
        j.board_chain(),
        tuple(workspace_digest(j.workspace(a)) for a in j.config.agents),
        tuple(
            (e.agent_id, e.tick, e.payload)
            for e in j.events()
            if e.kind is EventKind.ORACLE_VERDICT
        ),
        tuple(
            (e.tick, e.payload["agent_workspaces"])
            for e in j.events()
            if e.payload.get("phase") == "round_checkpoint"
        ),
    )


def test_cold_resume_round_barriers_and_worker_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, bundle = tmp_path / "coordinator", tmp_path / "bundle"
    baseline = RoundJournal(tmp_path / "baseline", config())
    for _ in range(3):
        for agent in baseline.config.agents:
            finish(baseline, agent)
        baseline.seal()
    expected = scientific(baseline)
    baseline.close()
    proc = multiprocessing.get_context("spawn").Process(target=crash, args=(root, bundle))
    proc.start()
    proc.join(40)
    assert proc.exitcode == 31
    shutil.rmtree(root)
    monkeypatch.chdir(tmp_path)
    flags = ["resume", "--run-id", "chaos", "--bundle", str(bundle / "manifest.json")]
    assert main([*flags, "--dry-run"]) == 0 and not Path(".runs/resume").exists()
    assert main(["verify", "--bundle", str(bundle), "--replay-oracle"]) == 0
    assert main(flags) == 0
    j = RoundJournal(Path(".runs/resume/chaos"))
    s = j.summary()
    assert s["round_idx"] == 2 and s["spent_micro"] == 66
    assert s["pending_agents"] == ("agent-0", "agent-1")
    scratch = tmp_path / "worker"
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=dirty_worker, args=(j.workspace("agent-0"), scratch, child))
    worker.start()
    child.close()
    try:
        assert parent.poll(10) and parent.recv() == "verifying"
    finally:
        worker.kill()
        worker.join(10)
        parent.close()
    assert worker.exitcode is not None and worker.exitcode < 0 and j.summary() == s
    shutil.rmtree(scratch)
    for a in s["pending_agents"]:
        finish(j, a, scratch if a == "agent-0" else None)
    j.seal()
    assert scientific(j) == expected
    assert j.summary()["spent_micro"] == j.config.budget_cap_micro == 72
    spent = [
        e.payload["spent_micro"] for e in j.events() if e.payload.get("phase") == "round_checkpoint"
    ]
    assert spent == [24, 48, 72]
    with pytest.raises(ValueError, match="budget cap"):
        j.reserve(3, "agent-0", 1)
    j.close()
    assert main(["resume", "--run-id", "chaos"]) == 0


def test_tamper_and_sku_downgrade(tmp_path: Path) -> None:
    j = RoundJournal(tmp_path / "live", config())
    t = finish(j, "agent-0")
    j.pause("old", "lost")
    bundle = tmp_path / "bundle"
    m = export_checkpoint(j, bundle)
    assert not j.replace("new", "B", m.manifest_sha256)
    assert j.summary()["paused"]
    assert j.replace("new", "B", m.manifest_sha256, allow_mixed_sku=True)
    assert j.summary()["tier"] == "execution_exact_mixed_sku"
    assert any(e.payload.get("phase") == "sku_transition" for e in j.events())
    j.close()
    blob = bundle / "blobs" / f"{t.patch_sha256}.diff.gz"
    orig = blob.read_bytes()
    blob.write_bytes(orig[:-2])
    with pytest.raises(ValueError):
        recover(bundle)
    blob.write_bytes(orig)
    manifest = bundle / "manifest.json"
    raw = manifest.read_bytes()
    doc = json.loads(raw)
    doc["event_count"] += 1
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        recover(bundle)
    manifest.write_bytes(raw)
    chunk = next((bundle / "chunks").iterdir())
    chunk.write_bytes(chunk.read_bytes() + b"!")
    with pytest.raises(ValueError, match="chunk digest"):
        recover(bundle)


@pytest.mark.parametrize("bad", [True, False, -1, float("nan")])
def test_integer_boundary(bad: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        RunConfig.model_validate({**config().model_dump(), "budget_cap_micro": bad})
    with pytest.raises(ValueError):
        turn_seed(1, "agent", bad)
    j = RoundJournal(tmp_path / "live", config())
    with pytest.raises(ValueError):
        j.reserve(0, "agent-0", bad)
    with pytest.raises(ValueError):
        j.reserve(bad, "agent-0", 1)
    with pytest.raises(ValueError):
        j.seal()
    j.close()


def test_blob_symlink_and_traversal(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    live = tmp_path / "live"
    live.mkdir()
    (live / "blobs").symlink_to(target, target_is_directory=True)
    f = RecoveryFiles(live)
    with pytest.raises(ValueError):
        f.put_patch(b"no")
    with pytest.raises(ValueError):
        f.patch("../secret")
    with pytest.raises(ValueError):
        f.write(Path("../outside"), b"no")
    assert not list(target.iterdir())


def test_private_history_and_public_boundary(tmp_path: Path) -> None:
    public = tmp_path / "public"
    bundle = public / "runs" / "chaos"
    j = RoundJournal(tmp_path / "live", config())
    try:
        first = export_checkpoint(j, bundle)
        finish(j, "agent-0")
        latest = export_checkpoint(j, bundle)
        assert latest.barrier_seq == 1 and latest.event_count == 3
        assert latest.manifest_sha256 != first.manifest_sha256
        older = tmp_path / "older"
        before = recover(
            bundle / "manifests" / (first.manifest_sha256 + ".json"), destination=older
        )
        assert before["spent_micro"] == 0 and before["events_verified"] == 1
        branch = RoundJournal(older)
        try:
            with pytest.raises(ValueError, match="rewind"):
                export_checkpoint(branch, bundle)
            finish(branch, "agent-1")
            with pytest.raises(ValueError, match="fork"):
                export_checkpoint(branch, bundle)
        finally:
            branch.close()
        with pytest.raises(ValueError):
            load_and_verify_bundle(public, "chaos")
        for level in ("full", "summary_only"):
            with pytest.raises(ValueError, match="private checkpoint events"):
                flush_bundle(j.events()[-1:], tmp_path / "out", "chaos", detail_level=level)
        with pytest.raises(ValueError, match="private checkpoint directory"):
            flush_bundle([], public, "chaos", detail_level="full")
        assert recover(bundle)["manifest_sha256"] == latest.manifest_sha256
        snapshot = bundle / "snapshots" / (latest.snapshot_sha256 + ".json.gz")
        snapshot.write_bytes(b"broken")
        destination = tmp_path / "restored"
        with pytest.raises(ValueError, match="snapshot mismatch"):
            recover(bundle, destination=destination)
        assert not destination.exists()
    finally:
        j.close()


def test_export_refuses_an_open_transaction(tmp_path: Path) -> None:
    j = RoundJournal(tmp_path / "live", config())
    bundle = tmp_path / "bundle"
    try:
        with j.transaction():
            j.reserve(0, "agent-0", 3)
            with pytest.raises(ValueError, match="requires a committed journal"):
                export_checkpoint(j, bundle)
        assert not bundle.exists()
        first = export_checkpoint(j, bundle)
        with pytest.raises(RuntimeError, match="rolled back"), j.transaction():
            j.reserve(0, "agent-1", 3)
            with pytest.raises(ValueError, match="requires a committed journal"):
                export_checkpoint(j, bundle)
            raise RuntimeError("rolled back")
        assert recover(bundle)["reserved_micro"] == j.summary()["reserved_micro"] == 3
        assert export_checkpoint(j, bundle) == first
    finally:
        j.close()


@pytest.mark.parametrize("lost", [1, 2, 3])
def test_export_refuses_a_gap_in_the_log(tmp_path: Path, lost: int) -> None:
    """Lost rows: at the start, inside the published prefix, after it."""
    root, bundle = tmp_path / "live", tmp_path / "bundle"
    j = RoundJournal(root, config())
    try:
        j.reserve(0, "agent-0", 1)
        first = export_checkpoint(j, bundle)
        latest = (bundle / "manifest.json").read_bytes()
        j.reserve(0, "agent-1", 1)
        if lost == 3:
            j.reserve(0, "agent-2", 1)
        with contextlib.closing(sqlite3.connect(root / "journal.sqlite3")) as db, db:
            db.execute("DELETE FROM events WHERE seq=?", (lost,))
        if lost > 1:  # Without its first row a journal does not open again.
            j.close()
            j = RoundJournal(root)
        before = sorted(p for p in bundle.rglob("*") if p.is_file())
        for target in (bundle, tmp_path / "new"):
            with pytest.raises(ValueError, match="requires consecutive events"):
                export_checkpoint(j, target)
        assert not list((tmp_path / "new").iterdir())
        assert sorted(p for p in bundle.rglob("*") if p.is_file()) == before
        assert (bundle / "manifest.json").read_bytes() == latest
        assert recover(bundle)["manifest_sha256"] == first.manifest_sha256
    finally:
        j.close()


def test_export_of_an_empty_journal_writes_no_file(tmp_path: Path) -> None:
    root, new, used = tmp_path / "live", tmp_path / "new", tmp_path / "used"
    j = RoundJournal(root, config())
    try:
        export_checkpoint(j, used)
        before = {p: p.read_bytes() for p in used.rglob("*") if p.is_file()}
        with contextlib.closing(sqlite3.connect(root / "journal.sqlite3")) as db, db:
            db.execute("DELETE FROM events")
        with pytest.raises(ValueError, match="requires a journal with events"):
            export_checkpoint(j, new)
        assert not list(new.iterdir())
        with pytest.raises(ValueError, match="would rewind published history"):
            export_checkpoint(j, used)
        assert {p: p.read_bytes() for p in used.rglob("*") if p.is_file()} == before
    finally:
        j.close()
    other = RoundJournal(tmp_path / "other", config())
    try:  # The refused directory stays usable.
        export_checkpoint(other, new)
        assert recover(new)["events_verified"] == 1
    finally:
        other.close()


def test_export_survives_death_at_every_write(tmp_path: Path) -> None:
    j = RoundJournal(tmp_path / "live", config())
    finish(j, "agent-0")
    j.close()

    def export(bundle: Path, stop: int) -> None:
        calls = 0

        def dying(real: Any) -> Any:
            def call(*args: Any, **kwargs: Any) -> Any:
                nonlocal calls
                calls += 1
                if calls == stop:
                    os._exit(31)
                return real(*args, **kwargs)

            return call

        for name in ("fsync", "link", "replace"):
            setattr(os, name, dying(getattr(os, name)))
        export_checkpoint(RoundJournal(tmp_path / "live"), bundle)
        os._exit(0)

    stop, code, leftovers = 0, 31, 0
    while code == 31:
        stop += 1
        bundle = tmp_path / f"bundle-{stop}"
        proc = multiprocessing.get_context("fork").Process(target=export, args=(bundle, stop))
        proc.start()
        proc.join(40)
        code = proc.exitcode
        before = {p.name for p in bundle.iterdir()}
        leftovers += PRIVATE_MARKER not in before
        reopened = RoundJournal(tmp_path / "live")
        try:
            assert export_checkpoint(reopened, bundle).event_count == 3
        finally:
            reopened.close()
        assert before <= {p.name for p in bundle.iterdir()}
        assert recover(bundle)["spent_micro"] == 3
    assert code == 0 and leftovers == 2


def test_only_own_leftovers_are_ignored(tmp_path: Path) -> None:
    j = RoundJournal(tmp_path / "live", config())
    own = ".bundle-" + "0a" * 16

    def directory(name: str) -> Path:
        path = tmp_path / name
        path.mkdir(mode=0o700)
        return path

    try:
        for i, name in enumerate(
            (own + "0", own[:-1], own.upper(), own + "\n", "x" + own, ".bundle-", "manifest.json")
        ):
            foreign = directory(f"foreign-{i}")
            (foreign / own).write_bytes(b"partial")
            (foreign / name).write_bytes(b"")
            with pytest.raises(ValueError, match="refusing to mix"):
                export_checkpoint(j, foreign)
            assert {p.name for p in foreign.iterdir()} == {own, name}
        linked, nested, piped = directory("linked"), directory("nested"), directory("piped")
        (linked / own).symlink_to(tmp_path / "live" / "journal.sqlite3")
        (nested / own).mkdir()
        os.mkfifo(piped / own)
        for path in (linked, nested, piped):
            with pytest.raises(ValueError, match="refusing to mix"):
                export_checkpoint(j, path)
            assert [p.name for p in path.iterdir()] == [own]

        # The public writer uses the same temporary name.
        event = build_event(run_id="chaos", seq=1, tick=0, ts_ms=0, kind="run.lifecycle")
        public = tmp_path / "public"
        run = public / "runs" / "chaos"
        flush_bundle([event], public, "chaos", detail_level="full")
        (run / own).write_bytes(b"partial")
        run.chmod(0o700)
        with pytest.raises(ValueError, match="refusing to mix"):
            export_checkpoint(j, run)
        load_and_verify_bundle(public, "chaos")
        shutil.rmtree(run)
        run.mkdir(mode=0o700)
        (run / own).write_bytes(b"partial")
        export_checkpoint(j, run)
        assert (run / own).read_bytes() == b"partial"
        with pytest.raises(ValueError, match="private checkpoint directory"):
            flush_bundle([event], public, "chaos", detail_level="full")
    finally:
        j.close()


def test_invalid_stage_does_not_spend_or_mutate_state(tmp_path: Path) -> None:
    origin = RoundJournal(tmp_path / "origin", config())
    target = RoundJournal(tmp_path / "target", config())
    try:
        t = finish(origin, "agent-0")
        patch = origin.files.patch(t.patch_sha256)
        target.reserve(0, t.agent_id, 3)
        before = target.events()
        for changes in (
            {"turn_seed": t.turn_seed ^ 1},
            {"turn_key": digest(b"another turn")},
            {"cost_micro": 4},
            {"cost_micro": True},
            {"response": "not the recorded completion"},
            {"gpu_sku": "B"},
            {"oracle_verdict": "pass"},
            {"workspace_sha256": digest(b"different tree")},
        ):
            with pytest.raises(ValueError):
                target.stage(t.model_copy(update=changes), patch)
        with pytest.raises(ValueError):
            target.stage(t, patch + b"extra")
        assert target.events() == before and target.workspace(t.agent_id) == {}
        target.stage(t, patch)
        assert target.summary()["spent_micro"] == 3
        assert target.summary()["board_seq_watermark"] == 0 and target.workspace(t.agent_id) == {}
    finally:
        origin.close()
        target.close()


def test_concurrent_reservations_cannot_overspend(tmp_path: Path) -> None:
    root = tmp_path / "live"
    j = RoundJournal(root, config().model_copy(update={"budget_cap_micro": 3}))

    def reserve(agent: str) -> bool:
        other = RoundJournal(root)
        try:
            other.reserve(0, agent, 2)
            return True
        except ValueError as exc:
            assert "budget cap" in str(exc)
            return False
        finally:
            other.close()

    try:
        with ThreadPoolExecutor(2) as pool:
            assert sorted(pool.map(reserve, j.config.agents[:2])) == [False, True]
        assert j.summary()["reserved_micro"] == 2 and j.summary()["spent_micro"] == 0
    finally:
        j.close()


def test_refusals_keep_their_messages_and_the_log(tmp_path: Path) -> None:
    j = RoundJournal(tmp_path / "live", config())

    def refused(message: str, call: Callable[[], object]) -> None:
        before = j.events(), j.summary()
        with pytest.raises(ValueError, match=message):
            call()
        assert (j.events(), j.summary()) == before

    def pause() -> None:
        j.pause("old", "lost")

    def replace(sku: str = "A") -> bool:
        return j.replace("new", sku, digest(b"m"))

    backend = "turn does not match active reservation or backend"
    slot = "invalid terminal slot or cost"
    try:
        for call in (lambda: j.reserve(1, "agent-0", 1), lambda: j.reserve(0, "stranger", 1)):
            refused("turn not pending", call)
        refused("budget cap exceeded", lambda: j.reserve(0, "agent-0", 73))
        refused("run not paused", replace)
        refused("incomplete or paused round", j.seal)
        j.reserve(0, "agent-0", 3)
        j.reserve(0, "agent-0", 3)
        assert j.summary()["reserved_micro"] == 3
        refused("reservation mismatch", lambda: j.reserve(0, "agent-0", 2))
        refused("budget cap exceeded", lambda: j.reserve(0, "agent-1", 70))
        early, patch = prepare(j, "agent-0")
        pause()
        refused("run already paused", pause)
        refused("turn not pending", lambda: j.reserve(0, "agent-1", 1))
        refused("turn not pending", lambda: j.reserve(0, "agent-0", 3))
        refused(backend, lambda: j.stage(*prepare(j, "agent-0")))
        refused(slot, lambda: j.terminal(0, "agent-0", "refused"))
        assert not replace("B") and j.summary()["paused"]
        assert replace()
        refused(backend, lambda: j.stage(early, patch))
        t, patch = prepare(j, "agent-0")
        refused(backend, lambda: j.stage(t.model_copy(update={"gpu_sku": "B"}), patch))
        refused(backend, lambda: j.stage(*prepare(j, "agent-0", 4)))
        refused(backend, lambda: j.stage(*prepare(j, "agent-1", 0)))
        j.stage(t, patch)
        refused("turn not pending", lambda: j.reserve(0, "agent-0", 3))
        refused(slot, lambda: j.terminal(0, "agent-0", "refused"))
        j.reserve(0, "agent-1", 3)
        refused(slot, lambda: j.terminal(0, "agent-1", "refused", 4))
        refused(slot, lambda: j.terminal(0, "agent-2", "refused", 1))
        refused(slot, lambda: j.terminal(0, "stranger", "refused"))
        j.terminal(0, "agent-1", "refused", 1)
        assert j.summary()["reserved_micro"] == 0 and j.summary()["spent_micro"] == 4
        refused(slot, lambda: j.terminal(0, "agent-1", "agent_failed", 1))
        refused(slot, lambda: j.terminal(0, "agent-1", "refused", 0))
        for agent in j.config.agents[2:]:
            j.terminal(0, agent, "agent_failed")
        pause()
        j.stage(t, patch)
        j.terminal(0, "agent-1", "refused", 1)
        refused("incomplete or paused round", j.seal)
        assert replace()
        j.seal()
        refused(slot, lambda: j.terminal(0, "agent-1", "refused", 1))
        assert j.summary()["board_seq_watermark"] == 1 and j.summary()["losses"] == 2
    finally:
        j.close()


def test_default_tier_takes_another_sku_and_stays_mixed(tmp_path: Path) -> None:
    changes = {"reproducibility_tier": "execution_exact"}
    j = RoundJournal(tmp_path / "live", config().model_copy(update=changes))
    try:
        j.pause("old", "lost")
        assert j.replace("new", "B", digest(b"m"))
        assert [e.payload.get("phase") for e in j.events()][-2:] == [
            "sku_transition",
            "resumed_checkpoint",
        ]
        for agent in j.config.agents:
            j.terminal(0, agent, "refused")
        j.seal()
        live = j.summary()
        assert live["tier"] == "execution_exact_mixed_sku" and live["gpu_sku"] == "B"
        j.close()
        j = RoundJournal(tmp_path / "live")
        assert j.summary() == live
    finally:
        j.close()


def test_turn_of_a_future_round_cannot_use_the_reservation(tmp_path: Path) -> None:
    j = RoundJournal(tmp_path / "live", config())
    try:
        j.reserve(0, "agent-0", 3)
        t, patch = prepare(j, "agent-0")
        seed = turn_seed(j.config.run_seed, "agent-0", 1)
        key = turn_key(j.config.run_id, "agent-0", 1, 0, t.prompt_sha256, seed)
        future = t.model_copy(update={"round_idx": 1, "turn_seed": seed, "turn_key": key})
        before = j.events(), j.summary()
        with pytest.raises(ValueError, match="does not match active reservation"):
            j.stage(future, patch)
        assert (j.events(), j.summary()) == before and j.workspace("agent-0") == {}
        j.stage(t, patch)
        assert j.summary()["spent_micro"] == 3
    finally:
        j.close()


@pytest.mark.parametrize("status", ["refused", "budget_exhausted", "agent_failed"])
def test_repeated_terminal_adds_nothing(tmp_path: Path, status: resume.Terminal) -> None:
    j = RoundJournal(tmp_path / "live", config())
    try:
        j.reserve(0, "agent-0", 3)
        j.terminal(0, "agent-0", status, 2)
        before = j.events(), j.summary()
        j.terminal(0, "agent-0", status, 2)
        assert (j.events(), j.summary()) == before
    finally:
        j.close()


def test_cut_of_only_a_zero_reservation_is_accepted(tmp_path: Path) -> None:
    """A known limit: the summary digest does not show a reservation of zero."""
    j = RoundJournal(tmp_path / "live", config())
    bundle = tmp_path / "bundle"
    try:
        j.reserve(0, "agent-0", 0)
        summary = export_checkpoint(j, bundle).summary_sha256
        assert recover(bundle)["events_verified"] == 2
        forge(bundle, j.events()[:1], summary)
        cut = recover(bundle)
        assert cut["events_verified"] == 1
        assert {name: cut[name] for name in j.summary()} == j.summary()
    finally:
        j.close()


def test_forged_history_with_valid_hashes_is_refused(tmp_path: Path) -> None:
    j = RoundJournal(tmp_path / "live", config().model_copy(update={"agents": ("agent-0",)}))
    bundle = tmp_path / "bundle"
    try:
        finish(j, "agent-0")
        j.pause("old", "lost")
        assert j.replace("new", "B", digest(b"m"), allow_mixed_sku=True)
        j.seal()
        j.reserve(1, "agent-0", 2)
        summary = export_checkpoint(j, bundle).summary_sha256
        events = j.events()
    finally:
        j.close()

    def history(*parts: Sequence[SwarmEvent]) -> list[SwarmEvent]:
        chain = [e for part in parts for e in part]
        skip = {"seq", "schema_version", "event_sha256"}
        return [build_event(seq=i, **e.model_dump(exclude=skip)) for i, e in enumerate(chain, 1)]

    forge(bundle, events, summary)
    assert recover(bundle)["events_verified"] == len(events)
    for i in range(1, len(events)):
        wrong = [history(events[:i]), history(events[: i + 1], events[i:])]
        if i + 1 < len(events):
            wrong += [
                history(events[:i], events[i + 1 :]),
                history(events[:i], events[i + 1 : i + 2], events[i : i + 1], events[i + 2 :]),
            ]
        for forged in wrong:
            forge(bundle, forged, summary)
            with pytest.raises(ValueError):
                recover(bundle)
    forge(bundle, events, digest(b"other"))
    with pytest.raises(ValueError, match="summary mismatch"):
        recover(bundle)


def test_terminal_round_has_no_fabricated_work(tmp_path: Path) -> None:
    j = RoundJournal(tmp_path / "live", config())
    try:
        j.reserve(0, "agent-0", 3)
        j.terminal(0, "agent-0", "refused", 2)
        j.terminal(0, "agent-0", "refused", 2)
        for agent in j.config.agents[1:]:
            j.terminal(0, agent, "budget_exhausted")
        j.seal()
        assert j.summary()["spent_micro"] == 2
        assert not j.board_chain() and not j.workspace("agent-0")
        assert not any(e.kind is EventKind.ORACLE_VERDICT for e in j.events())
        export_checkpoint(j, tmp_path / "checkpoint")
        assert recover(tmp_path / "checkpoint")["pending_agents"] == j.config.agents
    finally:
        j.close()


def test_interrupted_barrier_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    j = RoundJournal(tmp_path / "live", config())
    for agent in j.config.agents:
        finish(j, agent)
    emit = j._emit

    def interrupt(
        tick: int, kind: EventKind, payload: dict[str, Any], agent: str | None = None
    ) -> None:
        emit(tick, kind, payload, agent)
        if kind is EventKind.ORACLE_VERDICT:
            raise RuntimeError("interrupted before checkpoint")

    with monkeypatch.context() as m:
        m.setattr(j, "_emit", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            j.seal()
    assert j.summary()["board_seq_watermark"] == 0 and not j.board_chain()
    j.close()
    reopened = RoundJournal(tmp_path / "live")
    try:
        assert not reopened.board_chain() and reopened.summary()["round_idx"] == 0
        assert not reopened.summary()["pending_agents"]
        reopened.seal()
        assert reopened.summary()["round_idx"] == 1 and len(reopened.board_chain()) == 8
    finally:
        reopened.close()


def test_mixed_sku_retains_strict_profile(tmp_path: Path) -> None:
    origin = RoundJournal(tmp_path / "origin", config())
    j = RoundJournal(tmp_path / "live", config())
    try:
        t = finish(origin, "agent-1")
        patch = origin.files.patch(t.patch_sha256)
        finish(j, "agent-0")
        j.pause("old", "lost")
        assert j.replace("new", "B", digest(b"m"), allow_mixed_sku=True)
        j.reserve(0, t.agent_id, 3)
        t = t.model_copy(update={"gpu_sku": "B", "preemption_count_at_commit": 1})
        for changes in (
            {"model_id": "other"},
            {"provider": "other"},
            {"weights_rev8": "11111111"},
            {"engine_oci_digest": "sha256:" + digest(b"other")},
            {"batch_invariant_mode": False},
        ):
            with pytest.raises(ValueError, match="strict inference profile changed"):
                j.stage(t.model_copy(update=changes), patch)
        j.stage(t, patch)
        assert j.summary()["spent_micro"] == 6
    finally:
        origin.close()
        j.close()


def test_large_round_recovery_is_incremental(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agents = tuple(f"a{i}" for i in range(800))
    j = RoundJournal(tmp_path / "live", config().model_copy(update={"agents": agents}))
    bundle = tmp_path / "bundle"
    try:
        with j.transaction():
            for agent in agents:
                j.reserve(0, agent, 0)
                j.terminal(0, agent, "refused")
            j.seal()
        manifest = export_checkpoint(j, bundle)
    finally:
        j.close()
    assert manifest.event_count == 1602
    # Count validated rows as a deterministic scalability guard alongside wall time.
    rows = RoundJournal._rows
    parsed = 0

    def counted(journal: RoundJournal, clause: str, *args: object) -> tuple[SwarmEvent, ...]:
        nonlocal parsed
        result = rows(journal, clause, *args)
        parsed += len(result)
        return result

    monkeypatch.setattr(RoundJournal, "_rows", counted)
    start = time.monotonic()
    assert recover(bundle)["events_verified"] == manifest.event_count
    assert time.monotonic() - start < 2.0
    assert parsed <= 2 * manifest.event_count


def test_round_preemption_limit_survives_reopen_and_resets_at_barrier(tmp_path: Path) -> None:
    root = tmp_path / "live"
    j = RoundJournal(root, config())
    for _ in range(MAX_PAUSES_PER_ROUND):
        j.pause("old", "lost")
        assert j.replace("new", "A", digest(b"m"))
    j.close()
    j = RoundJournal(root)
    try:
        with pytest.raises(ValueError, match="round preemption limit"):
            j.pause("old", "lost")
        for agent in j.config.agents:
            j.terminal(0, agent, "refused")
        j.seal()
        j.pause("old", "lost")
        assert j.summary()["losses"] == MAX_PAUSES_PER_ROUND + 1
    finally:
        j.close()


def test_external_commit_invalidates_workspace_and_round(tmp_path: Path) -> None:
    root = tmp_path / "live"
    reader = RoundJournal(root, config())
    writer = RoundJournal(root)
    try:
        assert reader.workspace("agent-0") == {}
        finish(writer, "agent-0")
        for agent in writer.config.agents[1:]:
            writer.terminal(0, agent, "refused")
        writer.seal()
        assert reader.summary()["round_idx"] == 1
        tree = reader.workspace("agent-0")
        tree.clear()
        assert reader.workspace("agent-0") == {"work/answer": "0\n"}
    finally:
        writer.close()
        reader.close()


def test_workspace_replay_applies_each_patch_once_even_across_barriers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "bundle"
    j = RoundJournal(tmp_path / "live", config().model_copy(update={"agents": ("agent-0",)}))
    calls = 0

    def counted(base: dict[str, str], raw: bytes) -> dict[str, str]:
        nonlocal calls
        calls += 1
        return apply_delta(base, raw)

    monkeypatch.setattr(resume, "apply_delta", counted)
    try:
        for _ in range(20):
            finish(j, "agent-0")
            j.seal()
        export_checkpoint(j, bundle)
        assert calls == 20
        assert recover(bundle)["round_idx"] == 20
        assert calls == 40
    finally:
        j.close()


def test_git_counts_only_lf_in_hunk_offsets() -> None:
    base = {"work/x": "a\x0cb\u2028c\ntarget\n"}
    patch = b"--- a/work/x\n+++ b/work/x\n@@ -2 +2 @@\n-target\n+patched\n"
    assert apply_delta(base, patch) == {"work/x": "a\x0cb\u2028c\npatched\n"}
    with pytest.raises(ValueError):
        apply_delta(base, patch.replace(b"-2 +2", b"-4 +4"))


def test_restore_syncs_parent_after_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "bundle"
    j = RoundJournal(tmp_path / "live", config())
    try:
        export_checkpoint(j, bundle)
    finally:
        j.close()
    destination = tmp_path / "installed"
    parent = tmp_path.stat()
    synced: list[bool] = []
    fsync = os.fsync

    def observe(fd: int) -> None:
        if os.path.samestat(parent, os.fstat(fd)):
            synced.append(destination.is_dir())
        fsync(fd)

    monkeypatch.setattr(os, "fsync", observe)
    recover(bundle, destination=destination)
    assert True in synced


def test_missing_local_journal_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["resume", "--run-id", "absent"]) == 1
    assert "journal not found" in capsys.readouterr().err


def test_turn_identity_and_v1_compatibility() -> None:
    assert turn_seed(99, "x", 2, 3) == int.from_bytes(
        hashlib.sha256(b"99:x:2:3").digest()[:8], "little"
    )
    event = build_event(
        run_id="run",
        seq=1,
        tick=0,
        ts_ms=0,
        kind="run.lifecycle",
        payload={"phase": "legacy", "any": "value"},
    )
    assert event.payload["any"] == "value"
    with pytest.raises(ValueError):
        build_event(
            run_id="run",
            seq=1,
            tick=0,
            ts_ms=0,
            kind="run.lifecycle",
            payload={"phase": "round_checkpoint", "round_idx": True},
        )
