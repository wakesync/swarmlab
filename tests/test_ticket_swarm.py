"""Ticket waves against a disposable bare origin, no live models or KVM."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import Mock

import pytest

from swarmlab.cli import main
from swarmlab.cluster.ticket_agent import TicketAttemptResult, TicketAttemptStatus
from swarmlab.cluster.ticket_batch import current_batches
from swarmlab.cluster.ticket_session import FirecrackerTicketSessionFactory, validate_worker
from swarmlab.cluster.ticket_store import Entry, State
from swarmlab.cluster.ticket_swarm import TicketSwarmCoordinator, admit_tickets
from swarmlab.contracts.work_ticket import ticket_json
from swarmlab.harness.live_agent import RepoSource, sha256_utf8
from swarmlab.sandbox.openswarm import OpenSwarmBackend
from test_ticket_review_batch import (
    OPUS,
    WRITER,
    ContentVerifier,
    FakeClient,
    Lab,
    git,
    passed,
    patch_for,
    reviewer,
)


def factory(lab: Lab) -> FirecrackerTicketSessionFactory:
    return FirecrackerTicketSessionFactory(
        "robot-swarm-5", RepoSource(repo_path=str(lab.repo)), lab.store, token="dummy"
    )


def swarm(lab: Lab) -> TicketSwarmCoordinator:
    return TicketSwarmCoordinator(
        lab.store,
        lab.repo,
        factory(lab),
        OpenSwarmBackend(),
        FakeClient(WRITER),
        [reviewer(FakeClient(OPUS))],
        lab.prs,
        max_agents=2,
        max_checks=1,
        verifier=ContentVerifier(),
    )


def test_wave(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = Lab(tmp_path)
    admit_tickets(lab.store, [lab.ticket(i) for i in (1, 2, 3)], lambda t: passed(t, ""))
    coordinator = swarm(lab)
    barrier = Barrier(2, timeout=5)

    def write(e: Entry) -> TicketAttemptResult:
        n = int(e.ticket.id[1:])
        if n < 3:
            barrier.wait()
        patch = patch_for(n, "1")
        lab.store.advance(e, State.CHECKING, patch=sha256_utf8(patch))
        lab.store.advance(lab.entry(e.ticket.id), State.REVIEW)
        return TicketAttemptResult(
            e.ticket.id,
            e.generation,
            TicketAttemptStatus.REVIEW,
            State.REVIEW,
            "ok",
            patch=patch,
            check_result=passed(e.ticket, patch),
        )

    monkeypatch.setattr(coordinator.agent, "run_attempt", write)
    assert coordinator.step()
    assert lab.entry("T3").state == State.READY
    (batch,) = current_batches(lab.store)
    assert batch.branch in lab.prs.opened
    assert lab.main() == lab.base
    git(lab.remote, "update-ref", "refs/heads/main", batch.head_sha, lab.base)
    lab.store.hold(lab.entry("T3"), "pause")
    assert coordinator.run().merged == 2


def test_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    coordinator = swarm(lab)
    refs = lab.remote_refs()
    deleted = Event()

    def write(e: Entry) -> TicketAttemptResult:
        assert lab.store.intent(e, "vm1", "vm")
        lab.store.bind_remote_session(e, "vm1", "remote")
        lab.store.stop_file.touch()
        assert deleted.wait(5)
        return TicketAttemptResult(
            "T1", e.generation, TicketAttemptStatus.STOPPED, State.READY, "stop"
        )

    def delete(session: str) -> bool:
        assert session == "remote"
        deleted.set()
        return True

    monkeypatch.setattr(coordinator.agent, "run_attempt", write)
    monkeypatch.setattr(
        "swarmlab.harness.live_agent.RemoteWorkerClient.delete_session", Mock(side_effect=delete)
    )
    coordinator.run()
    assert deleted.is_set() and not lab.store.pending_remote_sessions()
    assert not lab.store.charges() and lab.remote_refs() == refs


def test_crash(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    script = """from pathlib import Path
import os,signal,sys
from swarmlab.cluster.ticket_store import TicketStore
s=TicketStore(Path(sys.argv[1]),clock=lambda:1000.)
e=s.claim()
assert e and s.intent(e,"call1","model",cents=11)
os.kill(os.getpid(),signal.SIGKILL)"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(lab.store.path)],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        check=False,
        timeout=15,
    )
    assert proc.returncode == -signal.SIGKILL
    before = lab.store.charges()
    swarm(lab)
    swarm(lab)
    assert len(before) == 1 and lab.store.charges() == before
    assert lab.store.claim()


@pytest.mark.parametrize(
    ("host", "tags"), [("robot-swarm-6", []), ("robot-swarm-5", ["Witness"]), ("alias", [])]
)
def test_witness(host: str, tags: list[str]) -> None:
    with pytest.raises(ValueError, match="Witness"):
        validate_worker(host, tags)


def test_scoped_vm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    entry = lab.store.claim()
    assert entry
    sessions = factory(lab)
    vm = Mock()
    monkeypatch.setattr(sessions.remote, "open", Mock(return_value=vm))
    session = sessions.open(entry, session_key="vm")
    assert not session.execute_tool("write_file", {"path": "src/m2.py"}).ok
    assert not session.execute_tool("bash", {"cmd": "exit 1"}).ok
    vm.execute_tool.assert_not_called()
    lab.store.stop_file.touch()
    with pytest.raises(RuntimeError):
        session.diff()
    vm.close.assert_called_once()


def test_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lab = Lab(tmp_path)
    ticket = lab.ticket(1)
    path = tmp_path / "t.json"
    path.write_text(ticket_json(ticket))
    files = tmp_path / "prs.json"
    files.write_text("[]")
    for name in ("KERNEL", "ROOTFS", "VERIFIER"):
        monkeypatch.setenv("SWARMLAB_TICKET_" + name, "dummy")
    monkeypatch.setattr(
        "swarmlab.cluster.ticket_session.run_base_check", Mock(return_value=passed(ticket, ""))
    )
    common = ["--run-dir", str(tmp_path), "--repo", str(lab.repo), "--worker-host"]
    assert (
        main(
            ["tickets", "admit", str(path), "--open-pr-files", str(files), *common, "robot-swarm-5"]
        )
        == 0
    )
    assert main(["tickets", "run", *common, "robot-swarm-6"]) == 1
    for name in ("TOKEN", "POOL_KEY"):
        monkeypatch.setenv("SWARMLAB_TICKET_" + name, "dummy")
    for role, model in zip(
        ("WRITER", "OPUS", "NEON", "ASTRA"),
        (WRITER, OPUS, "gemini-4-neon", "gpt-6.3-astra"),
        strict=True,
    ):
        monkeypatch.setenv("SWARMLAB_TICKET_" + role, model)
        for suffix in ("_INPUT", "_OUTPUT"):
            monkeypatch.setenv("SWARMLAB_TICKET_" + role + suffix, "1")
    (tmp_path / "STOP").touch()
    assert main(["tickets", "run", *common, "robot-swarm-5"]) == 1
    assert "error:" not in capsys.readouterr().out
    assert main(["tickets", "report", "--run-dir", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["merged"] == 0


def test_check_slots(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    from swarmlab.cluster.ticket_session import CheckedBackend
    from swarmlab.sandbox.protocol import ExecutionOutput, ExecutionRequest

    lab = Lab(tmp_path)
    counter = 0
    peak = 0
    lock = Lock()
    pair = Barrier(2, timeout=5)

    class Backend(OpenSwarmBackend):
        def run(self, request: ExecutionRequest) -> ExecutionOutput:
            nonlocal counter, peak
            with lock:
                counter += 1
                peak = max(peak, counter)
            pair.wait()
            with lock:
                counter -= 1
            return Mock()

    bounded = CheckedBackend(Backend(), lab.store, 2)
    request = ExecutionRequest(tmp_path, ("unused",), 1, {})
    with ThreadPoolExecutor(4) as pool:
        assert len(list(pool.map(bounded.run, [request] * 4))) == 4
    assert peak == 2


def test_admission_hold_and_scope(tmp_path: Path) -> None:
    from dataclasses import replace

    from swarmlab.sandbox.ticket_checker import TicketCheckStatus

    lab = Lab(tmp_path)
    t = lab.ticket(1)
    check = Mock(return_value=replace(passed(t, ""), status=TicketCheckStatus.FLAKY))
    with pytest.raises(ValueError):
        admit_tickets(lab.store, [t], check, open_pr_files=t.owned_files)
    check.assert_not_called()
    admit_tickets(lab.store, [t], check)
    assert lab.entry(t.id).state == State.HELD


def test_real_writer_to_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from swarmlab.harness.live_agent import ChatCompletion, ChatToolCall, LLMUsage, ToolResult
    from test_ticket_agent import FakeChatClient

    lab = Lab(tmp_path)
    t = lab.ticket(1)
    t = replace(t, budget=replace(t.budget, tokens=60000))
    lab.seed(t)
    sessions = factory(lab)
    vm = Mock(session_id="session", closed=False)
    patch = patch_for(1, "1")
    vm.diff.return_value = patch
    vm.execute_tool.side_effect = [
        ToolResult("write_file", True, "ok", 0, 1),
        ToolResult("finish", True, "ok", 0, 1, finished=True),
    ]
    monkeypatch.setattr(sessions.remote, "open", Mock(return_value=vm))
    check = Mock(return_value=passed(t, patch))
    monkeypatch.setattr("swarmlab.cluster.ticket_agent.run_patch_check", check)

    def reply(name: str, args: dict[str, object]) -> ChatCompletion:
        return ChatCompletion(
            None,
            (ChatToolCall(name, name, args, ""),),
            LLMUsage(10, 10, 20, 0.01, "pricing"),
            "tool_calls",
            1,
            "fake-deepseek",
        )

    writer = FakeChatClient(
        [
            reply("write_file", {"path": "src/m1.py", "content": "VALUE = 1\n"}),
            reply("finish", {"summary": "done"}),
        ]
    )
    coordinator = TicketSwarmCoordinator(
        lab.store,
        lab.repo,
        sessions,
        OpenSwarmBackend(),
        writer,
        [reviewer(FakeClient(OPUS))],
        lab.prs,
        verifier=ContentVerifier(),
    )
    coordinator.step()
    assert lab.entry("T1").state == State.BATCHED, lab.entry("T1").feedback
    assert writer.calls == 2
    vm.close.assert_called_once()
    check.assert_called_once()
