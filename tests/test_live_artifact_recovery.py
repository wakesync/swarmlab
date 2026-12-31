"""A committed live publication can recover its optional files on identical replay."""

from __future__ import annotations

import errno
import io
import json
import multiprocessing as mp
import os
import socket
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import (
    EvidenceLevel,
    LedgerIntegrityError,
    LedgerStore,
    ProblemSpec,
    ToolStep,
    Verdict,
    compute_receipt_id,
)
from swarmlab.contracts.ledger_db import transaction
from swarmlab.contracts.ledger_import import ensure_ledger
from swarmlab.core.relay import Policy
from swarmlab.harness import live_agent as live
from swarmlab.harness.trajectories import build_trajectory
from swarmlab.rlvr import RLVREnvClient
from test_fleet_dvr_board import _attempt, _problem_stub, _receipt
from test_ledger_transactions import _verified_env, hook_statements
from test_live_agent_and_rlvr import ENV_TOKEN, FakeWorker, _rlvr_server
from test_live_agent_and_rlvr import problem as problem
from test_live_agent_and_rlvr import repo as repo
from test_live_agent_and_rlvr import workers as workers

FORK = mp.get_context("fork")
Publish = partial[live.RecordedAttempt]


def _publisher(root: Path, eligible: bool = True) -> Publish:
    ensure_ledger(root)
    problem = _problem_stub()
    attempt = _attempt(problem, "improve")
    draft = _receipt(problem, attempt.attempt_id, Verdict.PASS).model_copy(
        update={"security_acceptance": eligible, "metric_value": 7.0, "failure_reason": None}
    )
    receipt = draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})
    return partial(
        live.record_live_attempt,
        root,
        problem,
        attempt,
        receipt=receipt,
        steps=[],
        prompt_text="prompt",
        transcript={"a": 1, "b": 2},
        evidence_floor=EvidenceLevel.LIMITED,
        publication_id="p1",
    )


def _clock(patch: pytest.MonkeyPatch, year: int) -> None:
    patch.setattr(
        live,
        "build_trajectory",
        partial(build_trajectory, recorded_at=datetime(year, 1, 1, tzinfo=UTC)),
    )


def _files(root: Path) -> dict[Path, tuple[int, bytes]]:
    return {p: (p.stat().st_ino, p.read_bytes()) for p in root.glob("*/*.json*")}


def _decision(root: Path, eligible: bool = True) -> None:
    with transaction(root) as db:
        [(publication, ids, decision)] = db.execute(
            "SELECT publication_id, receipt_ids, decision FROM batches"
        )
        assert publication == "p1"
        assert json.loads(decision) == {
            "promoted": eligible,
            "reference": 1.0,
            "delta": 6.0 if eligible else 0.0,
            "duplicate": False,
        }
        assert db.execute("SELECT count(*) FROM records").fetchone() == (3,)
    [receipt] = LedgerStore(root).list_receipts()
    assert json.loads(ids) == [receipt.receipt_id]
    best, _, batches, _ = live.guarded_frontier(
        root, _problem_stub(), EvidenceLevel.LIMITED, Policy()
    )
    assert (best is not None) is eligible
    assert batches == [[receipt.receipt_id]]


@pytest.mark.parametrize("eligible", [True, False])
def test_repeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    eligible: bool,
) -> None:
    publish = _publisher(tmp_path, eligible)
    _clock(monkeypatch, 2020)
    first = publish()
    assert first.promoted is eligible and first.marginal_delta == (6 if eligible else 0)
    assert first.trajectory and first.trajectory.recorded_at.year == 2020
    key = first.trajectory.trajectory_id
    assert first.transcript_path
    assert first.transcript_path == tmp_path / "transcripts" / f"{key}.json"
    assert json.loads(first.transcript_path.read_bytes())["schema"] == "swarmlab.live-transcript.v2"
    before = _files(tmp_path)
    for year in (2021, 2022):
        _clock(monkeypatch, year)
        again = publish()
        assert again.transcript_path == first.transcript_path
        assert again == first
        assert again.trajectory == LedgerStore(tmp_path).load_trajectory(key)
        assert _files(tmp_path) == before
        _decision(tmp_path, eligible)
    assert not caplog.records


def _run(*jobs: Callable[[], None]) -> list[int | None]:
    children = [FORK.Process(target=job) for job in jobs]
    for child in children:
        child.start()
    try:
        for child in children:
            child.join(5)
            assert not child.is_alive()
        return [child.exitcode for child in children]
    finally:
        for child in children:
            if child.is_alive():
                child.kill()
            child.join()


def _exit_publisher(*args: object, **kwargs: object) -> None:
    os._exit(73)


def test_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    publish = _publisher(tmp_path)
    _clock(monkeypatch, 2020)

    def crash() -> None:
        monkeypatch.setattr(live, "_atomic_write", _exit_publisher)
        publish()

    assert _run(crash) == [73]
    _decision(tmp_path)
    [trajectory] = LedgerStore(tmp_path).list_trajectories()
    assert not list(tmp_path.glob("transcripts/*.json"))
    for year in (2021, 2022):
        _clock(monkeypatch, year)
        result = publish()
        assert result.transcript_path and result.transcript_path.is_file()
        assert result.trajectory == trajectory
        _decision(tmp_path)
    assert not caplog.records


# Stop on both sides of each actual filesystem operation, not at a simulated
# success return. A process kill may legitimately strand hidden temp names.
_OPERATIONS = ("mkstemp", "fsync", "link", "unlink")
_CUTS = [
    f"{edge}-{kind}-{op}"
    for kind in ("trajectories", "transcripts")
    for op in _OPERATIONS
    for edge in ("before", "after")
]


def _observe_io(patch: pytest.MonkeyPatch, observe: Callable[[str], None]) -> None:
    kind = ""

    def wrap(op: str, original: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            nonlocal kind
            if op == "mkstemp":
                kind = Path(kwargs["dir"]).name
            observe(f"before-{kind}-{op}")
            result = original(*args, **kwargs)
            observe(f"after-{kind}-{op}")
            return result

        return call

    for op in _OPERATIONS:
        module = tempfile if op == "mkstemp" else os
        patch.setattr(module, op, wrap(op, getattr(module, op)))


@pytest.mark.parametrize("cut", ["commit", "build", *_CUTS])
def test_process_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, cut: str
) -> None:
    publish = _publisher(tmp_path)
    _clock(monkeypatch, 2020)

    def crash() -> None:
        inserted = False

        def statement(edge: str, sql: str) -> None:
            nonlocal inserted
            inserted |= sql.startswith("INSERT INTO batches")
            if inserted and edge == "after" and sql == "COMMIT":
                os._exit(73)

        def observe(event: str) -> None:
            if event == cut:
                os._exit(73)

        if cut == "commit":
            hook_statements(monkeypatch, statement)
        elif cut == "build":
            monkeypatch.setattr(live, "build_trajectory", _exit_publisher)
        else:
            _observe_io(monkeypatch, observe)
        publish()

    assert _run(crash) == [73]
    _decision(tmp_path)
    before = _files(tmp_path)
    position = _CUTS.index(cut) if cut in _CUTS else -1
    assert len(before) == sum(
        position >= _CUTS.index(f"after-{kind}-link") for kind in ("trajectories", "transcripts")
    )
    for year in (2021, 2022):
        _clock(monkeypatch, year)
        result = publish()
        assert result.trajectory and result.trajectory.recorded_at.year == (
            2020 if position >= _CUTS.index("after-trajectories-link") else 2021
        )
        assert result.transcript_path and result.transcript_path.is_file()
        assert result.trajectory == LedgerStore(tmp_path).load_trajectory(
            result.trajectory.trajectory_id
        )
        after = _files(tmp_path)
        assert len(after) == 2 and before.items() <= after.items()
        before = after
        _decision(tmp_path)
    assert not caplog.records


def _warned(result: live.RecordedAttempt, caplog: pytest.LogCaptureFixture) -> None:
    assert result.promoted and result.marginal_delta == 6 and result.transcript_path is None
    [warning] = caplog.records
    assert warning.getMessage().startswith("Optional artifacts not written")
    assert warning.exc_info


@pytest.mark.parametrize("kind", ["trajectories", "transcripts"])
@pytest.mark.parametrize("op", ["fsync", "link"])
def test_handled_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    op: str,
) -> None:
    publish = _publisher(tmp_path)
    events: list[str] = []

    def fail(event: str) -> None:
        events.append(event)
        if event == f"before-{kind}-{op}":
            raise OSError("write failed")

    with monkeypatch.context() as patch:
        _observe_io(patch, fail)
        _warned(publish(), caplog)
    assert f"before-{kind}-{op}" in events
    if op == "link":
        assert events.index(f"after-{kind}-fsync") < events.index(f"before-{kind}-link")
    assert not list(tmp_path.glob("*/.tmp-*"))
    before = _files(tmp_path)
    assert len(before) == int(kind == "transcripts")
    assert not list(tmp_path.glob("transcripts/*.json"))
    caplog.clear()
    assert publish().transcript_path
    assert not caplog.records and before.items() <= _files(tmp_path).items()
    _decision(tmp_path)


def test_legacy_time_and_loss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    publish = _publisher(tmp_path)
    store = LedgerStore(tmp_path)
    old = build_trajectory(
        publish.args[2],
        publish.keywords["receipt"],
        [],
        "prompt",
        6.0,
        reference_best=1.0,
        recorded_at=datetime(2019, 1, 1, tzinfo=UTC),
    )
    path = store.save_trajectory(old)
    with pytest.raises(LedgerIntegrityError, match="different payload"):
        store.save_trajectory(
            old.model_copy(update={"recorded_at": datetime(2020, 1, 1, tzinfo=UTC)})
        )
    _clock(monkeypatch, 2021)
    first = publish()
    assert first.trajectory == old and first.transcript_path
    path.unlink()
    restored = publish()
    assert restored.trajectory == old.model_copy(
        update={"recorded_at": datetime(2021, 1, 1, tzinfo=UTC)}
    )
    assert store.load_trajectory(old.trajectory_id) == restored.trajectory
    assert restored.transcript_path == first.transcript_path
    _decision(tmp_path)


@pytest.mark.parametrize(
    "damage", ["truncated", "noncanonical", "wrong-hash", "wrong-name", "candidate"]
)
def test_invalid_trajectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, damage: str
) -> None:
    publish = _publisher(tmp_path)
    first = publish()
    assert first.trajectory and first.transcript_path
    first.transcript_path.unlink()
    path = LedgerStore(tmp_path).trajectory_path(first.trajectory.trajectory_id)
    changed = first.trajectory.model_copy(update={"reward_scalar": 0.0})
    assert changed != first.trajectory
    if damage == "candidate":
        monkeypatch.setattr(live, "build_trajectory", Mock(return_value=changed))
    elif damage == "wrong-hash":
        path.write_bytes(LedgerStore.encode(changed))
    elif damage == "wrong-name":
        other = build_trajectory(publish.args[2], first.receipt, [], "other")
        path.write_bytes(LedgerStore.encode(other))
    elif damage == "noncanonical":
        path.write_bytes(b" " + path.read_bytes())
    else:
        path.write_bytes(b"{")
    before = _files(tmp_path)
    _warned(publish(), caplog)
    assert _files(tmp_path) == before and not first.transcript_path.exists()
    _decision(tmp_path)


def test_publication_binding_and_new_keys(tmp_path: Path) -> None:
    publish = _publisher(tmp_path)
    first = publish()
    assert first.trajectory and first.transcript_path
    before = _files(tmp_path)
    other = _receipt(_problem_stub(), first.receipt.attempt_id, Verdict.FAIL)
    with pytest.raises(LedgerIntegrityError, match="different content"):
        publish(receipt=other)
    with pytest.raises(LedgerIntegrityError, match="different content"):
        _publisher(tmp_path)()
    assert _files(tmp_path) == before
    step = ToolStep(step_index=0, tool_name="test", input_summary="in", output_summary="out")
    keys = {first.trajectory.trajectory_id}
    for result in (
        publish(prompt_text="other"),
        publish(steps=[step]),
        publish(steps=[step.model_copy(update={"reasoning_content": "inspect output"})]),
    ):
        assert result.promoted and result.transcript_path and result.trajectory
        keys.add(result.trajectory.trajectory_id)
    assert len(keys) == 4
    _decision(tmp_path)
    assert not publish(publication_id="p2").promoted
    with transaction(tmp_path) as db:
        assert db.execute("SELECT count(*) FROM batches").fetchone() == (2,)


@pytest.mark.parametrize("damage", ["different-input", "empty", "short", "long", "malformed"])
def test_conflicting_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, damage: str
) -> None:
    publish = _publisher(tmp_path)
    _clock(monkeypatch, 2020)
    first = publish()
    path = first.transcript_path
    assert path
    raw = path.read_bytes()
    assert raw == (json.dumps(json.loads(raw), sort_keys=True, indent=1) + "\n").encode()
    assert json.loads(raw)["transcript"] == {"a": 1, "b": 2}
    original = _files(tmp_path)
    assert publish(transcript={"b": 2, "a": 1}) == first
    assert _files(tmp_path) == original
    if damage != "different-input":
        path.write_bytes(
            {"empty": b"", "short": raw[:-1], "long": raw + b"!", "malformed": b"?" * len(raw)}[
                damage
            ]
        )
    before = _files(tmp_path)
    result = publish(transcript={"a": "different"}) if damage == "different-input" else publish()
    _warned(result, caplog)
    assert f"conflicting transcript: transcripts/{path.name}\n" in caplog.text
    assert result.trajectory == first.trajectory and _files(tmp_path) == before
    _decision(tmp_path)


class _BrokenFile(io.FileIO):
    def read(self, size: int | None = -1, /) -> bytes:
        raise OSError(errno.EIO, os.strerror(errno.EIO))


@pytest.mark.parametrize(
    ("step", "code"),
    [
        ("open", errno.EMFILE),
        ("open", errno.EACCES),
        ("open", errno.EIO),
        ("open", errno.ENOENT),
        ("read", errno.EIO),
    ],
)
def test_unreadable_transcript_is_no_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    step: str,
    code: int,
) -> None:
    publish = _publisher(tmp_path)
    _clock(monkeypatch, 2020)
    first = publish()
    path = first.transcript_path
    assert path
    before = _files(tmp_path)
    real_open, real_fdopen = os.open, os.fdopen
    failed: list[str] = []
    opened: list[int] = []

    def open_file(name: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(name) != path:
            return real_open(name, flags, *args, **kwargs)
        if step == "open":
            failed.append(step)
            if code == errno.ENOENT:
                path.unlink()  # An operator removed it after the link was refused.
            else:
                raise OSError(code, os.strerror(code), str(name))
        opened.append(real_open(name, flags, *args, **kwargs))
        return opened[-1]

    def fdopen(fd: int, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if fd not in opened:
            return real_fdopen(fd, mode, *args, **kwargs)
        failed.append("read")
        return _BrokenFile(fd, mode, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", open_file)
        patch.setattr(os, "fdopen", fdopen)
        _warned(publish(), caplog)
    assert failed == [step] and len(opened) == (step == "read")
    assert os.strerror(code) in caplog.text and path.name in caplog.text
    assert "conflicting transcript" not in caplog.text
    if code != errno.ENOENT:
        last = caplog.text.rstrip().splitlines()[-1]
        assert last.startswith(
            f"OSError: cannot check existing transcript transcripts/{path.name}: "
        )
        assert os.strerror(code) in last
        assert _files(tmp_path) == before
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)
    assert not list(tmp_path.glob("*/.tmp-*"))
    caplog.clear()
    assert publish() == first and not caplog.records
    assert {p: data for p, (_, data) in _files(tmp_path).items()} == {
        p: data for p, (_, data) in before.items()
    }
    _decision(tmp_path)


@pytest.mark.parametrize("kind", ["trajectories", "transcripts"])
@pytest.mark.parametrize(
    "target", ["symlink", "dangling", "directory", "socket", "fifo", "matching-fifo"]
)
def test_nonregular(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
    target: str,
) -> None:
    publish = _publisher(tmp_path)
    _clock(monkeypatch, 2020)
    first = publish()
    assert first.transcript_path and first.trajectory
    path = first.transcript_path
    if kind == "trajectories":
        path.unlink()
        path = LedgerStore(tmp_path).trajectory_path(first.trajectory.trajectory_id)
    data = path.read_bytes()
    path.unlink()

    def check() -> None:
        # A blocking FIFO open must fail the bounded child join, not hang pytest.
        opened: list[int] = []
        real_open = os.open

        def track(name: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            fd = real_open(name, flags, *args, **kwargs)
            if Path(name) == path:
                opened.append(fd)
            return fd

        monkeypatch.setattr(os, "open", track)
        _warned(publish(), caplog)
        if kind == "transcripts":
            assert f"conflicting transcript: transcripts/{path.name}\n" in caplog.text
        if target == "directory" and kind == "transcripts":
            assert opened
            for fd in opened:
                with pytest.raises(OSError):
                    os.fstat(fd)

    with ExitStack() as stack:
        if target in ("symlink", "dangling"):
            other = tmp_path / "other"
            if target == "symlink":
                other.write_bytes(data)
            path.symlink_to(other)
        elif target == "directory":
            path.mkdir()
        elif target == "socket":
            sock = stack.enter_context(socket.socket(socket.AF_UNIX))
            monkeypatch.chdir(path.parent)
            sock.bind(path.name)
        else:
            os.mkfifo(path)
            if target == "matching-fifo":
                keeper = os.open(path, os.O_RDWR | os.O_NONBLOCK)
                stack.callback(os.close, keeper)
                assert os.write(keeper, data) == len(data)
        inode = path.lstat().st_ino
        assert _run(check) == [0]
        assert path.lstat().st_ino == inode
        if kind == "trajectories":
            assert not first.transcript_path.exists()
    _decision(tmp_path)


@pytest.mark.parametrize("mode", ["same", "different", "kill-winner"])
def test_racing_publishers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, mode: str
) -> None:
    publish = _publisher(tmp_path)
    barrier = FORK.Barrier(2, timeout=3)
    real_link = os.link

    def worker(year: int) -> None:
        _clock(monkeypatch, year)

        def link(src: Path, dst: Path) -> None:
            trajectory = dst.parent.name == "trajectories"
            if trajectory or mode != "kill-winner":
                barrier.wait()
            real_link(src, dst)
            if trajectory and mode == "kill-winner":
                os._exit(73)

        monkeypatch.setattr(os, "link", link)
        content = {"year": year if mode == "different" else 2020}
        result = publish(transcript=content)
        assert result.promoted and result.trajectory
        assert result.trajectory == LedgerStore(tmp_path).load_trajectory(
            result.trajectory.trajectory_id
        )
        if result.transcript_path is None:
            _warned(result, caplog)
            assert mode == "different"
            os._exit(74)
        assert not caplog.records
        assert json.loads(result.transcript_path.read_bytes())["transcript"] == content

    codes = _run(partial(worker, 2020), partial(worker, 2021))
    assert codes.count(0) == (2 if mode == "same" else 1)
    [stored] = LedgerStore(tmp_path).list_trajectories()
    assert stored.recorded_at.year in (2020, 2021)
    [path] = (tmp_path / "transcripts").glob("*.json")
    assert path.stem == stored.trajectory_id
    if mode == "kill-winner":
        assert codes[stored.recorded_at.year - 2020] == 73
    if mode == "different":
        assert 74 in codes
        assert json.loads(path.read_bytes())["transcript"] == {"year": 2020 + codes.index(0)}
    _decision(tmp_path)


@pytest.mark.slow
def test_score_cache_does_not_republish(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail(path: Path, data: bytes) -> None:
        raise OSError("transcript unavailable")

    with _rlvr_server(tmp_path, problem, workers, PatchGuardGate()) as server:
        client = RLVREnvClient(server.url, token=ENV_TOKEN)
        env_id = _verified_env(server)
        with monkeypatch.context() as patch:
            patch.setattr(live, "_atomic_write", fail)
            scored = client.score(env_id)
        assert scored["verdict"] == "pass" and "transcript unavailable" in caplog.text
        verifies = sum(len(w.verifies) for w in workers)
        assert verifies and server._get(env_id).pending is None
        assert client.score(env_id) == scored
        assert sum(len(w.verifies) for w in workers) == verifies
        client.close(env_id)
    root = tmp_path / "rlvr-ledger"
    assert len(LedgerStore(root).list_trajectories()) == 1
    assert not list(root.glob("transcripts/*.json"))


def test_publications_can_share_a_trajectory(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    publish = _publisher(tmp_path)
    failed = _receipt(_problem_stub(), publish.args[2].attempt_id, Verdict.FAIL)
    first = publish(receipt=failed)
    assert first.transcript_path and first.trajectory
    first.transcript_path.unlink()
    second = publish(receipt=failed, publication_id="p2", transcript={"second": True})
    assert second.trajectory == first.trajectory and second.transcript_path == first.transcript_path
    assert json.loads(first.transcript_path.read_bytes())["transcript"] == {"second": True}
    assert not caplog.records
    before = _files(tmp_path)
    retry = publish(receipt=failed)
    assert not retry.promoted and retry.transcript_path is None
    assert "conflicting transcript" in caplog.text and _files(tmp_path) == before
