"""Ticket waves against a disposable bare origin, no live models or KVM."""

import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event, Timer
from unittest.mock import MagicMock, Mock

import pytest

from swarmlab.cli import main
from swarmlab.cluster.ticket_agent import TicketAttemptResult, TicketAttemptStatus
from swarmlab.cluster.ticket_batch import current_batches
from swarmlab.cluster.ticket_git import GitError
from swarmlab.cluster.ticket_review import FamilyCheckedClient, current_candidate, same_lineage
from swarmlab.cluster.ticket_session import FirecrackerTicketSessionFactory, validate_worker
from swarmlab.cluster.ticket_store import Entry, State, TicketStore
from swarmlab.cluster.ticket_swarm import (
    BASE_CHECK_TRIES,
    GuestGate,
    TicketSwarmCoordinator,
    admit_tickets,
    report_for,
    requeue_ticket,
)
from swarmlab.contracts.models import SandboxKind
from swarmlab.contracts.work_ticket import (
    TicketRisk,
    WorkTicket,
    decode_ticket,
    load_ticket_payloads,
    ticket_json,
)
from swarmlab.harness.live_agent import (
    ChatClient,
    LLMClientError,
    ModelPricing,
    RepoSource,
    SessionInfo,
    ToolResult,
    WorkerError,
    WorkerHealth,
    sha256_utf8,
)
from swarmlab.sandbox.openswarm import (
    OpenSwarmBackend,
    OpenSwarmJailedRunner,
    OpenSwarmRunnerConfig,
)
from swarmlab.sandbox.protocol import ExecutionOutput, ExecutionRequest
from swarmlab.sandbox.ticket_checker import (
    GUEST_PATH,
    TicketCheckRequest,
    TicketCheckResult,
    TicketCheckStatus,
)
from test_ticket_review_batch import (
    ASTRA,
    FAKE_KEY,
    NEON,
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

HOST = "robot-swarm-5"
HEALTH = WorkerHealth(True, HOST, "daemon", 8, 9000, 9000, 0, 8, ())
EXAMPLES = Path(__file__).parent / "fixtures/work_tickets/swarmlab-v1.yaml"


def factory(lab: Lab, health: WorkerHealth = HEALTH) -> FirecrackerTicketSessionFactory:
    sessions = FirecrackerTicketSessionFactory(
        HOST, RepoSource(repo_path=str(lab.repo)), lab.store, token="dummy"
    )
    sessions.worker = Mock(health=Mock(return_value=health))
    return sessions


def swarm(
    lab: Lab, writer: ChatClient | None = None, strong: ChatClient | None = None
) -> TicketSwarmCoordinator:
    return TicketSwarmCoordinator(
        lab.store,
        lab.repo,
        factory(lab),
        OpenSwarmBackend(),
        writer or FakeClient(WRITER),
        [reviewer(FakeClient(model)) for model in (OPUS, NEON, ASTRA)],
        lab.prs,
        strong_writer=strong,
        max_agents=2,
        max_checks=1,
        verifier=ContentVerifier(),
    )


def written(lab: Lab, e: Entry, *served: str) -> TicketAttemptResult:
    """Take a claimed ticket to review, as a successful attempt does."""
    patch = patch_for(int(e.ticket.id[1:]), "1")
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
        served_models=served,
    )


def writer_for(lab: Lab, *served: str) -> Callable[[Entry], TicketAttemptResult]:
    return lambda e: written(lab, e, *served)


def passes(ticket: WorkTicket, patch: str | None = None) -> TicketCheckResult:
    return passed(ticket, patch or "")


def test_wave(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = Lab(tmp_path)
    admit_tickets(lab.store, [lab.ticket(i) for i in (1, 2, 3)], lambda t: passed(t, ""))
    coordinator = swarm(lab)
    barrier = Barrier(2, timeout=5)

    def write(e: Entry) -> TicketAttemptResult:
        if e.ticket.id != "T3":
            barrier.wait()
        return written(lab, e)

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
    vm.execute_tool.return_value = ToolResult("bash", True, f"key {FAKE_KEY} " + "x" * 9000, 0, 1)
    monkeypatch.setattr(sessions.remote, "open", Mock(return_value=vm))
    session = sessions.open(entry, session_key="vm")
    assert not session.execute_tool("write_file", {"path": "src/m2.py"}).ok
    assert not session.execute_tool("bash", {"cmd": "a\0b"}).ok
    vm.execute_tool.assert_not_called()
    for asked, used in ((9999, 120), (True, 120), (None, 120), (5, 5)):
        result = session.execute_tool("bash", {"cmd": "ls", "timeout_s": asked})
        assert vm.execute_tool.call_args.args[1] == {"cmd": "ls", "timeout_s": used}
        assert FAKE_KEY not in result.observation and len(result.observation) <= 8100
    lab.store.stop_file.touch()
    with pytest.raises(RuntimeError):
        session.diff()
    vm.close.assert_called_once()


def cli_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("KERNEL", "ROOTFS", "VERIFIER", "TOKEN", "POOL_KEY"):
        monkeypatch.setenv("SWARMLAB_TICKET_" + name, "dummy")
    for role, model in {
        "WRITER": WRITER,
        "STRONG_WRITER": OPUS,
        "OPUS": OPUS,
        "NEON": NEON,
        "ASTRA": ASTRA,
    }.items():
        monkeypatch.setenv("SWARMLAB_TICKET_" + role, model)
        for suffix in ("_INPUT", "_OUTPUT"):
            monkeypatch.setenv("SWARMLAB_TICKET_" + role + suffix, "1")


def test_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lab = Lab(tmp_path)
    ticket = lab.ticket(1)
    path = tmp_path / "t.json"
    path.write_text(ticket_json(ticket))
    files = tmp_path / "prs.json"
    files.write_text("[]")
    cli_env(monkeypatch)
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
    (tmp_path / "STOP").touch()
    assert main(["tickets", "run", *common, "robot-swarm-5"]) == 1
    assert "error:" not in capsys.readouterr().out
    assert main(["tickets", "report", "--run-dir", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["merged"] == 0


def test_check_slots(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    from swarmlab.cluster.ticket_session import CheckedBackend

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
    lab = Lab(tmp_path)
    t = lab.ticket(1)
    check = Mock(return_value=replace(passed(t, ""), status=TicketCheckStatus.FLAKY))
    with pytest.raises(ValueError):
        admit_tickets(lab.store, [t], check, open_pr_files=t.owned_files)
    check.assert_not_called()
    admit_tickets(lab.store, [t], check)
    assert lab.entry(t.id).state == State.HELD


@pytest.mark.parametrize("repair", [False, True])
def test_real_writer_to_review(
    repair: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from swarmlab.harness.live_agent import ChatCompletion, ChatToolCall, LLMUsage
    from test_ticket_agent import FakeChatClient

    lab = Lab(tmp_path)
    t = lab.ticket(1)
    t = replace(t, budget=replace(t.budget, tokens=60000))
    lab.seed(t)
    sessions = factory(lab)
    vm = Mock(session_id="session", closed=False)
    patch = patch_for(1, "1")
    vm.diff.return_value = patch
    if repair:
        vm.diff.side_effect = [patch.replace("src/m1.py", "pyproject.toml"), patch]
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
            reasoning_content="write the fix" if name == "write_file" else "hf_" + "z" * 24,
        )

    writer = FakeChatClient(
        [
            *([reply("finish", {})] if repair else []),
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
    attempt = coordinator.agent.run_attempt

    def check_trace(entry: Entry) -> TicketAttemptResult:
        result = attempt(entry)
        if repair:
            assert not result.trace[0].ok and "pyproject.toml" in result.trace[0].output_summary
        assert [step.reasoning_content for step in result.trace[-2:]] == [
            "write the fix",
            "[REDACTED]",
        ]
        return result

    monkeypatch.setattr(coordinator.agent, "run_attempt", check_trace)
    coordinator.step()
    assert lab.entry("T1").state == State.BATCHED, lab.entry("T1").feedback
    assert writer.calls == 2 + int(repair)
    charges = lab.store.charges()
    assert len(charges) == writer.calls + 1  # independent reviewer
    assert sum(c.cents for c in charges if c.ticket_id == t.id) == writer.calls + 1
    assert vm.diff.call_count == 1 + int(repair)
    vm.close.assert_called_once()
    check.assert_called_once()


# --- strong writer ----------------------------------------------------------


@pytest.mark.parametrize("strong_model", [OPUS, ASTRA])
def test_sensitive_and_third_attempts_go_to_the_strong_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strong_model: str
) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(2))
    for _ in range(2):
        claimed = lab.store.claim()
        assert claimed and not claimed.strong
        lab.store.retry(claimed, "tests failed")
    lab.seed(lab.ticket(1, TicketRisk.SENSITIVE))
    coordinator = swarm(lab, strong=FakeClient(strong_model))
    assert coordinator.strong_agent
    weak = Mock()
    monkeypatch.setattr(coordinator.agent, "run_attempt", weak)
    monkeypatch.setattr(coordinator.strong_agent, "run_attempt", writer_for(lab, strong_model))
    coordinator.step()
    weak.assert_not_called()
    for ticket in ("T1", "T2"):
        candidate = current_candidate(lab.store, lab.entry(ticket))
        assert candidate and candidate.writer_model == strong_model


def test_strong_tickets_never_fall_back_to_the_weak_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1, TicketRisk.SENSITIVE))
    coordinator = swarm(lab)
    weak = Mock()
    monkeypatch.setattr(coordinator.agent, "run_attempt", weak)
    coordinator.run()
    weak.assert_not_called()
    assert lab.entry("T1").state is State.HELD and "strong" in lab.entry("T1").feedback
    with pytest.raises(ValueError, match="strong"):
        swarm(lab, strong=FakeClient(WRITER))


def test_a_patch_from_another_model_family_is_not_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    coordinator = swarm(lab)
    monkeypatch.setattr(coordinator.agent, "run_attempt", writer_for(lab, WRITER, OPUS))
    coordinator.step()
    entry = lab.entry("T1")
    assert (entry.state, entry.infra, entry.failures) == (State.READY, 1, 0)
    assert not lab.store.records("candidate")


def test_served_model_must_match_the_requested_one() -> None:
    assert same_lineage(OPUS, "anthropic/claude-opus-5-6-20260101")
    for requested, served in ((ASTRA, OPUS), (OPUS, "claude-haiku-5"), (NEON, "mystery")):
        assert not same_lineage(requested, served)

    def reply(client: FamilyCheckedClient, model: str, actual: str | None = None) -> str:
        choice = {"message": {"content": "ok"}, "finish_reason": "stop"}
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        body = json.dumps({"model": model, "choices": [choice], "usage": usage}).encode()
        opener = MagicMock()
        response = opener.open.return_value.__enter__.return_value
        response.headers = {"X-SwarmLab-Served-Model": actual} if actual else {}
        response.read.side_effect = [body, b""]
        response.status = 200
        client._opener = opener
        return client.complete([{"role": "user", "content": "hi"}]).model

    client = FamilyCheckedClient(
        "http://127.0.0.1:1/v1", ASTRA, pricing=ModelPricing(1.0, 1.0), api_key="k"
    )
    assert reply(client, ASTRA) == ASTRA
    assert reply(client, ASTRA, ASTRA) == ASTRA
    with pytest.raises(LLMClientError, match="served"):
        reply(client, ASTRA, OPUS)
    with pytest.raises(LLMClientError, match="served"):
        reply(client, OPUS)
    with pytest.raises(LLMClientError, match="served"):
        reply(client, " ")


# --- admission --------------------------------------------------------------


class ShapeBackend(OpenSwarmBackend):
    """Bugfix proofs name missing tests. Only the tests being sped up catch mutations."""

    def __init__(self, pending: set[str], mutated: dict[str, list[tuple[str, str]]]) -> None:
        super().__init__()
        self.pending = pending
        self.mutated = mutated

    def is_available(self) -> bool:
        return True

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        missing = [arg for arg in request.command if arg in self.pending]
        if missing:
            return output(4, "", f"ERROR: not found: {missing[0]}")
        for node, mutations in self.mutated.items():
            for path, old in mutations if node in request.command else ():
                if old not in (request.workdir / path).read_text():
                    return output(1, "1 failed in 0.01s")
        return output(0, "1 passed in 0.01s")


def output(
    code: int, out: str = "", err: str = "", *, timed_out: bool = False, attested: bool = True
) -> ExecutionOutput:
    kind = SandboxKind.OPENSWARM_FIRECRACKER
    return ExecutionOutput(code, out, err, 0.1, timed_out, kind, attested, None, "e" * 64)


def test_example_ticket_shapes_are_admitted(tmp_path: Path) -> None:
    from swarmlab.cluster.ticket_session import make_ticket_check_runner

    lab = Lab(tmp_path)
    tickets = [decode_ticket(data) for _, data in load_ticket_payloads(EXAMPLES)]
    new_files = {f"T0{n}" for n in range(3, 7)}
    texts: dict[str, list[str]] = {}
    for t in tickets:
        for path in () if t.id in new_files else t.owned_files:
            texts.setdefault(path, [])
        for mutation in t.proof.mutations:
            texts.setdefault(mutation.path, []).append(mutation.old)
    for path, parts in texts.items():
        (lab.repo / path).parent.mkdir(parents=True, exist_ok=True)
        (lab.repo / path).write_text("\n".join(dict.fromkeys(parts)) + "\n")
    git(lab.repo, "add", ".")
    git(lab.repo, "commit", "-qm", "example files")
    git(lab.repo, "push", "-q", "origin", "main")
    tickets = [replace(t, base_sha=lab.main()) for t in tickets]
    pending = {a for t in tickets if t.kind == "bugfix" for a in t.proof.command if "::" in a}
    mutated = {
        t.proof.command[1]: [(m.path, m.old) for m in t.proof.mutations]
        for t in tickets
        if t.kind == "test_speed"
    }
    check = make_ticket_check_runner(lab.repo, ShapeBackend(pending, mutated), lab.store)
    seen: dict[str, TicketCheckStatus] = {}

    def record(ticket: WorkTicket) -> TicketCheckResult:
        result = check(ticket, None)
        seen[ticket.id] = result.status
        return result

    admit_tickets(lab.store, tickets, record)
    held = {e.ticket.id: e.feedback for e in lab.store.entries() if e.state is not State.READY}
    assert not held and len(seen) == 10
    assert seen["T01"] is seen["T03"] is TicketCheckStatus.PROOF_PENDING
    assert seen["T07"] is TicketCheckStatus.MUTATION_SURVIVED
    assert seen["T08"] is TicketCheckStatus.OK


def test_infrastructure_errors_never_hold_a_new_ticket(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    tickets = [lab.ticket(1), lab.ticket(2)]
    broken = replace(passed(tickets[1], ""), status=TicketCheckStatus.INFRA_ERROR, reason="vm died")
    check = Mock(side_effect=[passed(tickets[0], "")] + [broken] * BASE_CHECK_TRIES)
    with pytest.raises(RuntimeError, match="vm died"):
        admit_tickets(lab.store, tickets, check)
    assert not lab.store.entries() and check.call_count == 1 + BASE_CHECK_TRIES
    check = Mock(side_effect=[broken, passed(tickets[0], ""), passed(tickets[1], "")])
    admit_tickets(lab.store, tickets, check)
    assert lab.states() == {"T1": State.READY, "T2": State.READY}


def test_admission_replaces_drafts_that_a_crash_left_behind(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    ticket = lab.ticket(1)
    lab.store.seed([ticket])
    admit_tickets(lab.store, [ticket], passes)
    assert lab.states() == {"T1": State.READY}
    with pytest.raises(ValueError, match="duplicate_id"):
        admit_tickets(lab.store, [ticket], passes)


def test_later_admissions_are_linted_with_the_stored_tickets(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    admit_tickets(lab.store, [lab.ticket(1)], passes)
    check = Mock(side_effect=passes)
    with pytest.raises(ValueError, match="open_pr_overlap"):
        admit_tickets(lab.store, [lab.ticket(2)], check, open_pr_files=["src/m1.py"])
    with pytest.raises(ValueError, match="frozen_path"):
        admit_tickets(lab.store, [lab.ticket(2)], check, frozen=["src/m2.py"])
    check.assert_not_called()
    admit_tickets(lab.store, [lab.ticket(2, depends_on=("T1",))], check)
    assert lab.entry("T2").state is State.READY


def test_requeue_checks_current_main(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    lab.store.hold(lab.entry("T1"), "flaky")
    main_sha = lab.move_main()

    def flaky(ticket: WorkTicket) -> TicketCheckResult:
        return replace(passes(ticket), status=TicketCheckStatus.FLAKY)

    with pytest.raises(ValueError, match="flaky"):
        requeue_ticket(lab.store, lab.entry("T1"), main_sha, flaky)
    assert lab.entry("T1").state is State.HELD
    requeue_ticket(lab.store, lab.entry("T1"), main_sha, passes)
    entry = lab.entry("T1")
    assert (entry.state, entry.ticket.base_sha) == (State.READY, main_sha)
    with pytest.raises(ValueError, match="only held or draft"):
        requeue_ticket(lab.store, entry, main_sha, flaky)


# --- stale base -------------------------------------------------------------


def test_unblocked_ticket_starts_on_the_main_that_unblocked_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1), lab.ticket(2, depends_on=("T1",)))
    coordinator = swarm(lab)
    coordinator.check = passes
    claimed: dict[str, str] = {}

    def write(e: Entry) -> TicketAttemptResult:
        claimed[e.ticket.id] = e.ticket.base_sha
        return written(lab, e)

    monkeypatch.setattr(coordinator.agent, "run_attempt", write)
    coordinator.step()
    (batch,) = current_batches(lab.store)
    git(lab.remote, "update-ref", "refs/heads/main", batch.head_sha, lab.base)
    coordinator.step()
    base_2 = lab.main()
    assert base_2 != lab.base
    assert claimed == {"T1": lab.base, "T2": base_2}


@pytest.mark.parametrize(
    ("status", "state"),
    [
        (TicketCheckStatus.PROOF_NOT_FAILING, State.HELD),
        (TicketCheckStatus.INFRA_ERROR, State.READY),
    ],
)
def test_no_writer_starts_when_the_new_base_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: TicketCheckStatus, state: State
) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    lab.move_main()
    coordinator = swarm(lab)
    write = Mock()
    monkeypatch.setattr(coordinator.agent, "run_attempt", write)

    def refused(ticket: WorkTicket, patch: str | None = None) -> TicketCheckResult:
        return replace(passes(ticket, patch), status=status)

    coordinator.check = refused
    coordinator.run()
    write.assert_not_called()
    assert lab.entry("T1").state is state
    assert bool(coordinator.unfinished()) is (state is State.READY)


# --- guest gate -------------------------------------------------------------


def gate(reply: ExecutionOutput | Exception) -> tuple[GuestGate, Mock]:
    backend = Mock()
    backend.run.side_effect = [reply]
    return GuestGate(backend, 1234), backend


@pytest.mark.parametrize(
    "reply",
    [
        RuntimeError(f"attestation failed {FAKE_KEY}"),
        RuntimeError("STOP"),
        output(124, timed_out=True),
        output(0, attested=False),
        replace(output(1, "[gate:pytest] FAILED (1.0s)"), truncated=True),
        output(1, "[gate:pytest] INFRA_FAIL (600.0s)\n  - timeout"),
        output(1, "[gate:ruff] FAILED (1.0s)\n[gate:pytest] INFRA_FAIL (600.0s)"),
        output(1, "Traceback: said [gate:pytest] FAILED (1.0s)"),
        output(137),
    ],
)
def test_gate_infrastructure_failures_blame_no_ticket(
    tmp_path: Path, reply: ExecutionOutput | Exception
) -> None:
    verdict = gate(reply)[0].verify(tmp_path, "a" * 40, ())
    assert not verdict.ok and verdict.infrastructure and verdict.detail
    assert FAKE_KEY not in verdict.detail


def test_gate_reports_a_real_failure_without_secrets(tmp_path: Path) -> None:
    text = f"[gate:ruff] PASSED (1.0s)\n[gate:pytest] FAILED (9.5s)\ntest_x broke {FAKE_KEY}"
    checker, backend = gate(output(1, text))
    verdict = checker.verify(tmp_path, "a" * 40, ())
    assert not verdict.ok and not verdict.infrastructure
    assert "test_x broke" in verdict.detail and "ruff" not in verdict.detail
    assert FAKE_KEY not in verdict.detail
    (request,) = backend.run.call_args.args
    assert request.timeout_seconds == 1234
    assert request.command[:2] == ("/usr/bin/env", "SWARMLAB_GATE_TIMEOUT_SECONDS=1234")
    assert request.command[-1] == "scripts/gate.py"
    assert gate(output(0))[0].verify(tmp_path, "a" * 40, ()).ok


def test_gate_runs_in_parallel_on_several_cpus(tmp_path: Path) -> None:
    backend = Mock()
    backend.run.return_value = output(0)
    assert GuestGate(backend, 1234, 4).verify(tmp_path, "a" * 40, ()).ok
    (request,) = backend.run.call_args.args
    assert request.command[-3:] == ("scripts/gate.py", "--jobs", "4")
    for cpus in (0, 17):
        with pytest.raises(ValueError, match="gate CPUs"):
            GuestGate(backend, 1234, cpus)


def test_broken_gate_releases_the_batch(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    lab.ready("T1")
    coordinator = swarm(lab)
    coordinator.builder = lab.builder(ContentVerifier())
    coordinator.builder._verifier = gate(RuntimeError(f"UNIQUE_REASON {FAKE_KEY}"))[0]
    coordinator.run()
    assert "UNIQUE_REASON" in caplog.text and FAKE_KEY not in caplog.text
    assert lab.entry("T1").state is State.MERGE_READY
    assert coordinator.unfinished() == ("T1 (merge_ready)",)


def test_stop_ends_a_running_sandbox_command(tmp_path: Path) -> None:
    from swarmlab.sandbox.openswarm import _run_bounded_subprocess

    stop = tmp_path / "STOP"
    Timer(0.2, stop.touch).start()
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="STOP"):
        _run_bounded_subprocess(
            (sys.executable, "-c", "import time; time.sleep(30)"),
            cwd=tmp_path,
            env={},
            timeout_seconds=30,
            max_output_bytes=1000,
            cancel=stop.exists,
        )
    assert time.monotonic() - started < 10


# --- recovery, STOP and cleanup ---------------------------------------------


def test_restart_settles_an_open_push_before_retrying(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    claimed = lab.store.claim()
    assert claimed
    lab.store.advance(claimed, State.CHECKING, patch="a" * 64)
    entry = lab.entry("T1")
    assert lab.store.intent(entry, f"push/{entry.branch}/{lab.base}", "push")
    with pytest.raises(ValueError, match="reconcile push first"):
        lab.store.retry(entry, "check interrupted", infrastructure=True)
    swarm(lab)
    assert lab.entry("T1").state is State.READY
    assert not [p for p in lab.store.pushes() if p.status == "open"]


def test_cleanup_tries_every_vm_and_keeps_unknown_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("swarmlab.cluster.ticket_session._CLEANUP_WAIT_SECONDS", 0)
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    entry = lab.store.claim()
    assert entry
    prefix = f"vm/T1/{entry.generation}"
    keys = {n: f"{prefix}/{n}" for n in ("agent", "busy", "gone", "lost", "check")}
    for name, key in keys.items():
        assert lab.store.intent(entry, key, "vm")
        if name in ("busy", "gone", "lost"):
            lab.store.bind_remote_session(entry, key, name)
    replies: dict[str, list[bool | Exception]] = {
        "busy": [WorkerError("busy", status=409), True],
        "lost": [OSError("down")] * 3,
        "gone": [WorkerError("gone", status=404)],
    }

    def delete(session: str) -> bool:
        reply = replies[session].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(
        "swarmlab.harness.live_agent.RemoteWorkerClient.delete_session", Mock(side_effect=delete)
    )
    sessions = factory(lab)
    pending = lab.store.stop_all().sessions
    assert set(pending) == set(keys.values())
    # The agent VM has no ID: its creation may still be running.
    assert sessions.cleanup(pending) == (keys["agent"], keys["lost"])
    assert {key for key, _ in lab.store.pending_remote_sessions()} == {keys["agent"], keys["lost"]}
    replies["lost"] = [True]
    assert sessions.cleanup(lab.store.recover().sessions, restart=True) == ()
    assert not lab.store.pending_remote_sessions()


def test_stop_while_a_vm_is_being_created(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    coordinator = swarm(lab)

    def write(e: Entry) -> TicketAttemptResult:
        assert lab.store.intent(e, f"vm/T1/{e.generation}/agent", "vm")
        lab.store.stop_file.touch()
        while not lab.store.pending_remote_sessions():
            time.sleep(0.01)
        time.sleep(0.3)
        assert lab.store.pending_remote_sessions(), "cleared while creation was in flight"
        return TicketAttemptResult(
            "T1", e.generation, TicketAttemptStatus.STOPPED, State.READY, "stop"
        )

    monkeypatch.setattr(coordinator.agent, "run_attempt", write)
    coordinator.run()
    assert len(coordinator.uncleaned) == 1


@pytest.mark.parametrize("served", [WRITER, OPUS])
def test_stop_between_check_and_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, served: str
) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    coordinator = swarm(lab)

    def write(e: Entry) -> TicketAttemptResult:
        result = written(lab, e, served)
        lab.store.stop_file.touch()
        return result

    monkeypatch.setattr(coordinator.agent, "run_attempt", write)
    coordinator.run()
    # A paid patch is still journaled after STOP. One from the wrong model never is.
    assert len(lab.store.records("candidate")) == int(served == WRITER)
    assert not lab.store.charges() and not lab.prs.opened
    assert lab.remote_refs().keys() == {"refs/heads/main"}


def test_a_waiting_batch_is_published_once(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    lab.batch(1)
    coordinator = swarm(lab)
    publish = Mock(side_effect=coordinator.publisher.publish_batch)
    coordinator.publisher.publish_batch = publish
    for _ in range(3):
        coordinator.step()
    publish.assert_called_once()
    assert not coordinator.unfinished()


# --- Witness ----------------------------------------------------------------


@pytest.mark.parametrize(
    "health",
    [
        replace(HEALTH, ok=False),
        replace(HEALTH, node="robot-swarm-6"),
        replace(HEALTH, exclusive_verify=True),
        replace(HEALTH, witness_only=True),
        replace(HEALTH, tags=("gpu", "Witness-lane")),
    ],
)
def test_no_session_is_created_on_a_witness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, health: WorkerHealth
) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    entry = lab.store.claim()
    assert entry
    sessions = factory(lab, health)
    create = Mock()
    monkeypatch.setattr(sessions.remote, "open", create)
    with pytest.raises(WorkerError, match="Witness") as refused:
        sessions.open(entry, session_key="vm")
    assert refused.value.status == 403
    create.assert_not_called()


def test_a_session_on_another_node_is_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    entry = lab.store.claim()
    assert entry and lab.store.intent(entry, "vm", "vm")
    client = "swarmlab.harness.live_agent.RemoteWorkerClient."
    info = SessionInfo("s1", "robot-swarm-6", "daemon", 3, 1.0, False)
    delete = Mock(return_value=True)
    monkeypatch.setattr(client + "create_session", Mock(return_value=info))
    monkeypatch.setattr(client + "delete_session", delete)
    with pytest.raises(WorkerError, match="unexpected node"):
        factory(lab).open(entry, session_key="vm")
    delete.assert_called_once_with("s1")


# --- CLI --------------------------------------------------------------------


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Lab, Callable[..., int]]:
    """A lab and a runner for ``tickets`` actions on ``tmp_path / "run"``."""
    lab = Lab(tmp_path)
    cli_env(monkeypatch)
    (tmp_path / "prs.txt").write_text("[]")
    (tmp_path / "t.json").write_text(ticket_json(lab.ticket(1)))

    def check(_repo: Path, request: TicketCheckRequest, _backend: object) -> TicketCheckResult:
        return replace(passes(lab.ticket(1)), base_sha=request.base_sha)

    monkeypatch.setattr("swarmlab.cluster.ticket_session.run_base_check", check)
    run_dir = ["--run-dir", str(tmp_path / "run")]
    common = [*run_dir, "--repo", str(lab.repo), "--worker-host", HOST]

    def call(action: str, *extra: str) -> int:
        inspect = action in ("status", "stop", "report")
        return main(["tickets", action, *(run_dir if inspect else common), *extra])

    return lab, call


def admit_args(tmp_path: Path) -> tuple[str, ...]:
    return (str(tmp_path / "t.json"), "--open-pr-files", str(tmp_path / "prs.txt"))


@pytest.mark.parametrize(
    ("extra", "env"),
    [
        (("--max-agents", "0"), {}),
        (("--max-agents", "9"), {}),
        (("--max-checks", "6"), {}),
        (("--run-usd", "0.001"), {}),
        (("--run-usd", "nan"), {}),
        (("--run-usd", "41"), {}),
        (("--gate-timeout-seconds", "0"), {}),
        (("--gate-timeout-seconds", "3601"), {}),
        (("--gate-cpus", "0"), {}),
        (("--gate-cpus", "17"), {}),
        (("--repository", "nope"), {}),
        (("--writer-base-url", "ftp://x"), {}),
        ((), {"WRITER_INPUT": "0"}),
        ((), {"STRONG_WRITER": WRITER}),
        ((), {"ASTRA": OPUS}),
        ((), {"TOKEN": ""}),
        ((), {"VERIFIER": "'unclosed"}),
    ],
)
def test_cli_refuses_bad_settings_before_binding_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli: tuple[Lab, Callable[..., int]],
    extra: tuple[str, ...],
    env: dict[str, str],
) -> None:
    for name, value in env.items():
        monkeypatch.setenv("SWARMLAB_TICKET_" + name, value)
    assert cli[1]("run", *extra) != 0
    assert not (tmp_path / "run").exists()


def test_cli_admits_against_open_prs_and_stored_tickets(
    tmp_path: Path, cli: tuple[Lab, Callable[..., int]], capsys: pytest.CaptureFixture[str]
) -> None:
    lab, call = cli
    (tmp_path / "prs.txt").write_text("src/m1.py\n")
    assert call("admit", *admit_args(tmp_path)) == 1
    assert "open_pr_overlap" in capsys.readouterr().err
    assert not (tmp_path / "run/ticket-owner.json").exists()
    (tmp_path / "prs.txt").write_text("[]")
    assert call("admit", *admit_args(tmp_path)) == 0
    (tmp_path / "t.json").write_text(ticket_json(lab.ticket(2, depends_on=("T1",))))
    (tmp_path / "prs.txt").write_text("src/m1.py\n")
    assert call("admit", *admit_args(tmp_path)) == 1
    (tmp_path / "prs.txt").write_text("[]")
    assert call("admit", *admit_args(tmp_path), "--frozen-path", "src/m2.py") == 1
    assert call("admit", *admit_args(tmp_path)) == 0


def test_cli_status_requeue_and_stop(
    tmp_path: Path, cli: tuple[Lab, Callable[..., int]], capsys: pytest.CaptureFixture[str]
) -> None:
    _, call = cli
    assert call("status") == 1
    stop_file = str(tmp_path / "elsewhere" / "HALT")
    assert call("admit", *admit_args(tmp_path), "--stop-file", stop_file) == 0
    store = TicketStore(tmp_path / "run/tickets.sqlite")
    store.hold(store.entries()[0], "look at this")
    capsys.readouterr()
    assert call("status") == 0
    assert "T1: held: look at this" in capsys.readouterr().out
    assert call("requeue", "T9", "--stop-file", stop_file) == 1
    assert call("requeue", "T1", "--stop-file", stop_file) == 0
    capsys.readouterr()
    assert call("status", "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["tickets"][0]["state"] == "ready" and not status["stopped"]
    assert call("stop") == 0
    assert Path(stop_file).exists() and not (tmp_path / "run/STOP").exists()
    capsys.readouterr()
    assert call("status") == 0
    assert "stopped: yes" in capsys.readouterr().out


@pytest.mark.parametrize("outage", [False, True])
def test_cli_run_reports_unfinished_tickets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli: tuple[Lab, Callable[..., int]],
    capsys: pytest.CaptureFixture[str],
    outage: bool,
) -> None:
    lab, call = cli
    assert call("admit", *admit_args(tmp_path)) == 0
    lab.store = TicketStore(tmp_path / "run/tickets.sqlite")
    built: list[TicketSwarmCoordinator] = []
    configs: list[OpenSwarmRunnerConfig] = []

    def run(coordinator: TicketSwarmCoordinator) -> object:
        built.append(coordinator)
        coordinator.sessions.worker = Mock(health=Mock(return_value=HEALTH))
        monkeypatch.setattr(coordinator.agent, "run_attempt", writer_for(lab, WRITER))
        coordinator.builder = lab.builder(ContentVerifier())
        coordinator.publisher = lab.publisher = type(lab.publisher)(
            lab.store, lab.repo, lab.prs, lab.main
        )
        while coordinator.step():
            pass
        return report_for(lab.store)

    def complete(client: FamilyCheckedClient, *args: object, **kwargs: object) -> object:
        if outage:
            raise LLMClientError("router down")
        return FakeClient(client.model_info.model_name).complete([])

    original = OpenSwarmJailedRunner.__init__

    def init(
        runner: OpenSwarmJailedRunner,
        config: OpenSwarmRunnerConfig,
        cancel: Callable[[], bool],
    ) -> None:
        original(runner, config, cancel=cancel)
        configs.append(runner.config)

    monkeypatch.setattr(OpenSwarmJailedRunner, "__init__", init)
    monkeypatch.setattr(TicketSwarmCoordinator, "run", run)
    monkeypatch.setattr(FamilyCheckedClient, "complete", complete)
    monkeypatch.setenv("SWARMLAB_TICKET_REVIEWER_BASE_URL", "http://127.0.0.1:7002/v1")
    urls = ("--writer-base-url", "http://127.0.0.1:7001/v1")
    options = ("--jail-dir", "/short", "--gate-cpus", "6")
    code = call("run", *urls, "--verifier-cmd", "python3 'my bridge.py'", *options)
    checks, full_gate = configs
    assert (checks.cpus, checks.memory_mib) == (2, 4096)
    assert (full_gate.cpus, full_gate.memory_mib) == (6, 12288)
    for config in configs:
        assert config.verifier_command == ("python3", "my bridge.py")
        assert config.chroot_base_dir == Path("/short") and config.guest_path == GUEST_PATH
    err = capsys.readouterr().err
    assert code == int(outage), err
    assert ("T1 (review)" in err) is outage
    assert bool(lab.prs.opened) is not outage
    assert built[0].strong_writer == OPUS


def test_cli_prints_backend_errors_without_a_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli: tuple[Lab, Callable[..., int]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, call = cli
    monkeypatch.setattr(
        "swarmlab.cluster.ticket_session.run_base_check",
        Mock(side_effect=GitError(f"no remote {FAKE_KEY}")),
    )
    assert call("admit", *admit_args(tmp_path)) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: no remote") and FAKE_KEY not in err


@pytest.mark.parametrize("action", ["lint", "admit", "requeue", "run", "report", "status", "stop"])
def test_cli_describes_every_ticket_option(action: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["tickets", action, "--help"]) == 0
    text = capsys.readouterr().out
    assert main(["tickets", "--help"]) == 0
    assert re.search(rf"^    {action} +\S", capsys.readouterr().out, re.MULTILINE)
    # An option without help is followed by the next one, not by indented text.
    lines = text.partition("options:")[2].splitlines()
    for line, after in zip(lines, [*lines[1:], ""], strict=True):
        if line.startswith("  -"):
            assert re.search(r"\S {2,}\S", line) or after.startswith("      "), line


def test_module_pytest_target(tmp_path: Path) -> None:
    from swarmlab.cluster.ticket_session import creates_check_target

    lab = Lab(tmp_path)
    ticket = lab.ticket(1)
    assert creates_check_target(lab.repo, replace(ticket, check=("python", "-m", *ticket.check)))


@pytest.mark.parametrize("error", [ConnectionRefusedError("offline"), WorkerError("offline")])
def test_worker_outage_before_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli: tuple[Lab, Callable[..., int]],
    capsys: pytest.CaptureFixture[str],
    error: Exception,
) -> None:
    _, call = cli
    assert call("admit", *admit_args(tmp_path)) == 0
    store = TicketStore(tmp_path / "run/tickets.sqlite")
    before = store.entries()
    health = Mock(side_effect=error)
    monkeypatch.setattr("swarmlab.harness.live_agent.RemoteWorkerClient.health", health)
    assert call("run") == 1
    assert "worker health check failed: offline" in capsys.readouterr().err
    health.assert_called_once()
    assert store.entries() == before and before[0].infra == 0


def test_reviewer_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.cli import _ticket_client

    cli_env(monkeypatch)
    shim = "http://localhost/openai/v1"
    monkeypatch.setenv("SWARMLAB_TICKET_NEON_BASE_URL", shim)
    monkeypatch.setenv("SWARMLAB_TICKET_NEON_API_KEY", "neon-key")
    client = _ticket_client("NEON", None, "REVIEWER", shared_url="http://localhost/v1")
    assert client._url == shim + "/chat/completions" and client._api_key == "neon-key"
    with pytest.raises(ValueError, match="unsafe"):
        _ticket_client("ASTRA", shim, "REVIEWER")


def test_infrastructure_hold_is_unfinished(tmp_path: Path) -> None:
    lab = Lab(tmp_path)
    lab.seed(lab.ticket(1))
    for _ in range(3):
        entry = lab.store.claim()
        assert entry is not None
        lab.store.retry(entry, "worker lost", infrastructure=True)
    assert swarm(lab).unfinished() == ("T1 (held)",)


def test_ticket_exact_edit(tmp_path: Path) -> None:
    from swarmlab.cluster.ticket_agent import LocalWorktreeSession

    lab = Lab(tmp_path)
    session = LocalWorktreeSession(
        lab.repo, lab.ticket(1), "test", allow_unsandboxed_reason="unit test"
    )

    def edit(
        old: str, new: str = "x", path: str = "src/m1.py", all_matches: bool = False
    ) -> ToolResult:
        return session.execute_tool(
            "edit_file", dict(path=path, old_text=old, new_text=new, replace_all=all_matches)
        )

    try:
        frozen = edit("0", path="pyproject.toml")
        assert not frozen.ok and "frozen" in frozen.observation
        assert not edit("0", path="../src/m1.py").ok
        assert not edit("0", path="src/m2.py").ok
        assert not edit("").ok
        missing_old = edit("missing")
        assert not missing_old.ok and "not found" in missing_old.observation
        assert edit("0", "11").ok
        ambiguous = edit("1")
        assert not ambiguous.ok and "2 matches" in ambiguous.observation
        ok_all = edit("1", "2", all_matches=True)
        assert ok_all.ok and "2 match(es)" in ok_all.observation
        assert "+VALUE = 22" in session.diff()
        assert not edit("2", "3\0").ok
        # Symlink target escape refused
        target = session._root / "src/m1.py"  # pyright: ignore[reportPrivateUsage]
        outside = tmp_path / "outside.py"
        outside.write_text("VALUE = 22\n")
        target.unlink()
        target.symlink_to(outside)
        assert not edit("22", "99").ok
    finally:
        session.close()


@pytest.mark.parametrize("max_turns,expected_calls", [(5, 2), (2, 1)])
def test_ticket_frozen_finish_bounce_bounded(
    max_turns: int, expected_calls: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from swarmlab.cluster.ticket_agent import TicketAttemptStatus
    from swarmlab.harness.live_agent import ChatCompletion, ChatToolCall, LLMUsage
    from test_ticket_agent import FakeChatClient

    lab = Lab(tmp_path)
    t = lab.ticket(1)
    t = replace(t, budget=replace(t.budget, turns=max_turns, tokens=60000))
    lab.seed(t)
    sessions = factory(lab)
    vm = Mock(session_id="session", closed=False)
    bad_patch = patch_for(1, "1").replace("src/m1.py", "pyproject.toml")
    vm.diff.return_value = bad_patch
    monkeypatch.setattr(sessions.remote, "open", Mock(return_value=vm))

    def finish_reply() -> ChatCompletion:
        return ChatCompletion(
            None,
            (ChatToolCall("finish", "finish", {"summary": "done"}, ""),),
            LLMUsage(10, 10, 20, 0.01, "pricing"),
            "tool_calls",
            1,
            "fake-model",
        )

    writer = FakeChatClient([finish_reply(), finish_reply(), finish_reply()])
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
    entry = lab.store.claim()
    assert entry is not None
    result = coordinator.agent.run_attempt(entry)
    assert result.status == TicketAttemptStatus.REJECTED
    assert writer.calls == expected_calls
    if expected_calls == 2:
        assert not result.trace[0].ok and "pyproject.toml" in result.trace[0].output_summary
        assert result.trace[1].ok and result.trace[1].tool_name == "finish"
    else:
        assert len(result.trace) == 1 and result.trace[0].ok


@pytest.mark.parametrize(
    ("model", "usd"),
    [
        ("claude-opus-5-6", 0.024),
        ("anthropic-proxy/claude-opus-5-6", 0.024),
        ("pool-claude-opus-5-6", 0.024),
        ("gpt-6.3-astra", 0.048),
        ("gemini-4-neon", 0.014),
        ("tier:frontier", 0.048),
        ("unknown", 0.048),
    ],
)
def test_ticket_equivalent_cost(model: str, usd: float) -> None:
    client = FamilyCheckedClient(
        "http://127.0.0.1:1/v1", model, pricing=ModelPricing(0.1, 0.1), api_key="k"
    )
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 1000,
        "cache_creation_input_tokens": 0,
        "cost": 1e-9,
    }
    assert client._parse_usage(usage).cost_usd == usd
    assert client._parse_usage({**usage, "cost_usd": 0.8}).cost_usd == 0.8


@pytest.mark.parametrize(
    ("fields", "cost", "source"),
    [
        (
            {"prompt_tokens_details": None, "completion_tokens_details": None, "cost_usd": None},
            0.000048,
            "pricing",
        ),
        ({"cost": 5.0, "total_tokens": "bad"}, 5.0, "provider"),
        (
            {"completion_tokens": 1_000_000, "prompt_tokens_details": {"cached_tokens": "oops"}},
            40.000008,
            "pricing",
        ),
        ({"completion_tokens": None}, 0.5, "held"),
        ({"completion_tokens": None, "cost": 5.0}, 5.0, "provider"),
        ({"completion_tokens": None, "output_tokens": 1}, 0.000048, "pricing"),
    ],
)
def test_ticket_partial_usage(fields: dict[str, object], cost: float, source: str) -> None:
    client = FamilyCheckedClient(
        "http://127.0.0.1:1/v1", "gpt-6.3-astra", pricing=ModelPricing(1, 1), api_key="k"
    )
    usage = client._parse_usage({"prompt_tokens": 1, "completion_tokens": 1, **fields}, 0.5)
    assert (usage.cost_usd, usage.cost_source) == (cost, source)


def test_ticket_served_upgrade() -> None:
    client = FamilyCheckedClient(
        "http://127.0.0.1:1/v1", "claude-opus-5-6", pricing=ModelPricing(4, 20), api_key="k"
    )
    completion = client._parse_completion(
        {
            "model": "claude-fable-5-2",
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 1000},
        },
        1,
    )
    assert completion.usage.cost_usd == 0.048


def test_ticket_custom_cache_rate() -> None:
    client = FamilyCheckedClient(
        "http://127.0.0.1:1/v1", "unknown", pricing=ModelPricing(20, 60), api_key="k"
    )
    usage = client._parse_usage({"cache_read_input_tokens": 1_000_000, "output_tokens": 0})
    assert usage.cost_usd == 20.0


def test_ticket_free_route() -> None:
    client = FamilyCheckedClient(
        "http://127.0.0.1:1/v1", ASTRA, pricing=ModelPricing(8, 40), api_key="k", is_free_route=True
    )
    assert client._reservation(b"request", 1) == 0.0
    usage = client._parse_usage({"prompt_tokens": 42, "completion_tokens": "bad", "cost": 5}, 0.5)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.cost_usd, usage.cost_source) == (
        42,
        0,
        0.0,
        "free",
    )


def test_ticket_cache_and_reasoning() -> None:
    client = FamilyCheckedClient(
        "http://127.0.0.1:1/v1", "claude-opus-5-6", pricing=ModelPricing(4, 20), api_key="k"
    )
    native = {
        "input_tokens": 100,
        "cache_creation_input_tokens": 200,
        "cache_read_input_tokens": 300,
        "output_tokens": 400,
    }
    chat = {
        "prompt_tokens": 600,
        "prompt_tokens_details": {"cached_tokens": 300},
        "cache_creation_input_tokens": 200,
        "completion_tokens": 400,
        "completion_tokens_details": {"reasoning_tokens": 200},
    }
    for raw in (native, chat):
        usage = client._parse_usage(raw)
        assert usage.total_tokens == 1000
        assert usage.cost_usd == 0.00946
    for bad in (float("inf"), float("nan"), -1, 10**500):
        for field in ("cost", "prompt_tokens", "completion_tokens"):
            held = client._parse_usage({**chat, field: bad}, 0.5)
            assert held.cost_source == "held" and held.cost_usd == 0.5


@pytest.mark.parametrize(("run_cents", "ticket_usd"), [(10, 4.0), (400, 0.10)])
def test_billed_failure_limits_retry(tmp_path: Path, run_cents: int, ticket_usd: float) -> None:
    lab = Lab(tmp_path)
    lab.store = TicketStore(tmp_path / "limited.sqlite", run_cents=run_cents)
    lab.seed(lab.ticket(1, usd=ticket_usd))
    first = lab.store.claim()
    assert first and lab.store.intent(first, "timeout", "model", cents=6)
    lab.store.retry(first, "ambiguous timeout", infrastructure=True)
    retry = lab.store.claim()
    assert retry and not lab.store.intent(retry, "over", "model", cents=5)
    assert lab.store.intent(retry, "retry", "model", cents=4)
    assert sum(c.cents for c in lab.store.charges()) == 10
