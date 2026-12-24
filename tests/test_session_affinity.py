"""Per-episode ``X-Session-Affinity``: header safety, stability and client compatibility."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster.gateway_lease import TURN_KEY_HEADER, GatewayChatClient, GatewaySlotLease
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.cluster.ticket_agent import TicketAgent
from swarmlab.cluster.ticket_review import FamilyCheckedClient
from swarmlab.cluster.ticket_store import TicketStore
from swarmlab.harness.live_agent import (
    BudgetMeter,
    ChatClient,
    ChatCompletion,
    LiveMicroVMAgent,
    LLMClientError,
    ModelInfo,
    ModelPricing,
    OpenAICompatibleLLMClient,
    RemoteWorkerClient,
    session_affinity_key,
    supports_session_affinity,
)
from swarmlab.sandbox.local import LocalProcessBackend
from test_ticket_agent import (
    BOARD_BASE,
    BOARD_TEST_BASE,
    FakeChatClient,
    _completion,
    _git,
    _local_config,
    _local_factory,
    _make_t01_ticket,
    _prepare_store,
)
from test_two_stage_witness import ScriptedChatClient, StubWorker, _make_problem, _tool_turn

HEADER = "X-Session-Affinity"
MESSAGES: list[dict[str, object]] = [{"role": "user", "content": "hi"}]
READ: tuple[str, dict[str, object]] = ("read_file", {"path": "src/board.py"})
FINISH: tuple[str, dict[str, object]] = ("finish", {"summary": "nothing"})


@dataclass
class RecordingLLM:
    """Loopback chat endpoint that records headers and replays scripted tool calls."""

    script: list[tuple[str, dict[str, object]]] = field(
        default_factory=list[tuple[str, dict[str, object]]]
    )
    seen: list[dict[str, list[str]]] = field(default_factory=list[dict[str, list[str]]])
    url: str = ""

    def affinities(self) -> list[list[str]]:
        return [headers.get(HEADER.lower(), []) for headers in self.seen]


@pytest.fixture
def server() -> Iterator[RecordingLLM]:
    record = RecordingLLM()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            names = {name.lower() for name in self.headers}
            record.seen.append({name: self.headers.get_all(name) or [] for name in names})
            message: dict[str, object] = {"role": "assistant", "content": "ok"}
            if record.script:
                name, args = record.script.pop(0)
                function = {"name": name, "arguments": json.dumps(args)}
                message["tool_calls"] = [{"id": "c1", "type": "function", "function": function}]
            data = json.dumps(
                {
                    "model": "test",
                    "choices": [{"message": message, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    record.url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    yield record
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def _client(
    server: RecordingLLM, headers: Mapping[str, str] | None = None
) -> OpenAICompatibleLLMClient:
    return OpenAICompatibleLLMClient(
        server.url, "test", api_key="unit-key", is_free_route=True, extra_headers=headers
    )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


def test_complete_sends_affinity_for_that_call_only(server: RecordingLLM) -> None:
    client = _client(server)
    client.complete(MESSAGES, session_affinity="  swarmlab:p:s1 ")
    client.complete(MESSAGES)
    assert server.affinities() == [["swarmlab:p:s1"], []]
    assert [h["authorization"] for h in server.seen] == [["Bearer unit-key"]] * 2


@pytest.mark.parametrize("name", [HEADER, "x-session-affinity", "X-SESSION-AFFINITY"])
def test_call_affinity_replaces_configured_header(server: RecordingLLM, name: str) -> None:
    client = _client(server, {name: "static", "X-Trace": "kept"})
    client.complete(MESSAGES, session_affinity="episode")
    client.complete(MESSAGES)
    assert server.affinities() == [["episode"], ["static"]]
    assert [h["x-trace"] for h in server.seen] == [["kept"], ["kept"]]


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "a\r\nX-Api-Key: evil",
        "a\nb",
        "trailing\n",
        "\r\nleading",
        "a\x00b",
        "a\tb",
        "a\x7fb",
        "caf\u00e9",
        "x" * 257,
    ],
)
def test_unsafe_affinity_is_rejected_before_budget_or_network(
    server: RecordingLLM, value: str
) -> None:
    client = OpenAICompatibleLLMClient(server.url, "test", pricing=ModelPricing(1.0, 1.0))
    budget = BudgetMeter(1.0)
    with pytest.raises(ValueError, match="session affinity"):
        client.complete(MESSAGES, budget=budget, session_affinity=value)
    with pytest.raises(ValueError, match="session affinity"):
        _client(server, {HEADER: value})
    assert server.seen == []
    assert budget.reserved_usd == budget.spent_usd == 0.0


def test_length_limit_is_inclusive(server: RecordingLLM) -> None:
    _client(server).complete(MESSAGES, session_affinity="x" * 256)
    assert server.affinities() == [["x" * 256]]


@pytest.mark.parametrize("name", ["Authorization", "x-api-key", "Proxy-Authorization"])
def test_credential_headers_stay_rejected(server: RecordingLLM, name: str) -> None:
    with pytest.raises(ValueError, match="credential headers"):
        _client(server, {name: "leak", HEADER: "ok"})


def test_affinity_key_is_stable_distinct_and_always_header_safe(server: RecordingLLM) -> None:
    assert session_affinity_key("p", "s1") == "swarmlab:p:s1"
    unsafe = ["s\r\nX-Evil: 1", "s\u00e9", "x" * 300, "x" * 301, "\ud800"]
    keys = [session_affinity_key("p", sid) for sid in unsafe]
    assert keys == [session_affinity_key("p", sid) for sid in unsafe]
    assert len(set(keys)) == len(unsafe)
    for key in keys:
        _client(server).complete(MESSAGES, session_affinity=key)
    assert server.affinities() == [[key] for key in keys]


def test_support_requires_a_named_parameter(server: RecordingLLM) -> None:
    class Forwarding(ScriptedChatClient):
        def complete(self, *args: Any, **kwargs: Any) -> Any:
            return super().complete(*args, **kwargs)

    assert supports_session_affinity(_client(server))
    assert supports_session_affinity(FamilyCheckedClient(server.url, "test", is_free_route=True))
    assert not supports_session_affinity(ScriptedChatClient([]))
    assert not supports_session_affinity(Forwarding([]))


# ---------------------------------------------------------------------------
# LiveMicroVMAgent
# ---------------------------------------------------------------------------


def _run_live(tmp_path: Path, llm: ChatClient) -> tuple[str, int]:
    problem = _make_problem()
    worker = StubWorker("work", "d-work", problem.base_sha)
    witness = StubWorker("witness", "d-witness", problem.base_sha)
    sessions: list[str] = []

    def on_event(kind: str, payload: dict[str, object]) -> None:
        if kind == "vm.session" and payload["phase"] == "started":
            sessions.append(str(payload["session_id"]))

    outcome = LiveMicroVMAgent(
        problem=problem,
        llm=llm,
        worker=cast(RemoteWorkerClient, worker),
        witness=cast(RemoteWorkerClient, witness),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        on_event=on_event,
    ).run()
    assert outcome.status == "no_patch", outcome.error
    assert len(sessions) == 1
    return sessions[0], outcome.turns


def test_live_agent_affinity_is_stable_per_episode_and_distinct_across_episodes(
    server: RecordingLLM, tmp_path: Path
) -> None:
    client = _client(server)
    expected: list[list[str]] = []
    for _ in range(2):
        server.script = [("bash", {"cmd": "ls"}), ("bash", {"cmd": "pwd"}), FINISH]
        session_id, turns = _run_live(tmp_path, client)
        assert turns == 3
        expected += [[f"swarmlab:two-stage-test:{session_id}"]] * turns
    assert server.affinities() == expected
    assert expected[0] != expected[3]


def test_live_agent_accepts_client_without_affinity(tmp_path: Path) -> None:
    llm = ScriptedChatClient([_tool_turn("bash", {"cmd": "ls"}), _tool_turn("finish", {})])
    _, turns = _run_live(tmp_path, llm)
    assert turns == llm.calls == 2


def test_gateway_chat_client_forwards_affinity_across_turns_and_retries(
    server: RecordingLLM, tmp_path: Path
) -> None:
    lease = GatewaySlotLease("fleet-a", "run", "ep-1", 1, "slot-tok", None, None, nonce="a" * 32)
    failures = [LLMClientError("timed out", billing="ambiguous")]
    seen: list[tuple[str, str | None]] = []

    class _RetryingAffinityClient:
        def __init__(self, inner: OpenAICompatibleLLMClient, turn_key: str) -> None:
            self._inner = inner
            self._turn_key = turn_key

        @property
        def model_info(self) -> ModelInfo:
            return self._inner.model_info

        def complete(
            self,
            messages: Sequence[Mapping[str, object]],
            *,
            tools: Sequence[Mapping[str, object]] | None = None,
            budget: BudgetMeter | None = None,
            session_affinity: str | None = None,
        ) -> ChatCompletion:
            seen.append((self._turn_key, session_affinity))
            if failures:
                raise failures.pop(0)
            return self._inner.complete(
                messages, tools=tools, budget=budget, session_affinity=session_affinity
            )

    def make_client(_token: str, headers: Mapping[str, str]) -> ChatClient:
        inner = OpenAICompatibleLLMClient(
            base_url=server.url,
            model="test-model",
            api_key="k",
            extra_headers=headers,
            is_free_route=True,
        )
        return _RetryingAffinityClient(inner, headers[TURN_KEY_HEADER])

    gateway_client = GatewayChatClient(
        lease, make_client, retries=1, retry_backoff_s=0.0, sleep=lambda _: None
    )
    assert supports_session_affinity(gateway_client)

    server.script = [("bash", {"cmd": "ls"}), FINISH]
    session_id, turns = _run_live(tmp_path, gateway_client)
    expected = f"swarmlab:two-stage-test:{session_id}"
    assert turns == 2
    # Turn 0 fails once with ambiguous billing and retries with the same turn key and affinity.
    assert seen == [
        (lease.turn_key(0), expected),
        (lease.turn_key(0), expected),
        (lease.turn_key(1), expected),
    ]
    assert server.affinities() == [[expected], [expected]]


def test_gateway_chat_client_falls_back_for_legacy_inner_client() -> None:
    lease = GatewaySlotLease("fleet-a", "run", "ep-2", 1, "slot-tok", None, None, nonce="b" * 32)
    inner = ScriptedChatClient([_tool_turn("finish", {})])
    gateway_client = GatewayChatClient(
        lease, lambda _token, _headers: inner, retries=0, retry_backoff_s=0.0
    )
    gateway_client.complete(MESSAGES, session_affinity="swarmlab:two-stage-test:s-legacy")
    assert inner.calls == 1


# ---------------------------------------------------------------------------
# TicketAgent
# ---------------------------------------------------------------------------


def _ticket_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    for name, text in (("src/board.py", BOARD_BASE), ("tests/test_board.py", BOARD_TEST_BASE)):
        (repo / name).parent.mkdir(parents=True)
        (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def _ticket_agent(tmp_path: Path, store: TicketStore, repo: Path, llm: ChatClient) -> TicketAgent:
    return TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        LocalProcessBackend("unit test of trusted fixture"),
        config=_local_config(tmp_path),
    )


def _distinct(rows: Sequence[Sequence[str]]) -> set[str]:
    assert all(len(row) == 1 for row in rows)
    return {row[0] for row in rows}


def test_ticket_agent_affinity_is_stable_per_attempt_and_distinct_across_attempts(
    server: RecordingLLM, tmp_path: Path
) -> None:
    repo, base_sha = _ticket_repo(tmp_path)
    store, entry = _prepare_store(tmp_path, _make_t01_ticket(base_sha))
    agent = _ticket_agent(tmp_path, store, repo, _client(server))
    server.script = [READ, READ, FINISH]
    assert agent.run_attempt(entry).turns_used == 3

    retried = store.claim()
    assert retried is not None and retried.generation != entry.generation
    server.script = [READ, FINISH]
    assert agent.run_attempt(retried).turns_used == 2

    rows = server.affinities()
    assert len(rows) == 5
    first, second = _distinct(rows[:3]), _distinct(rows[3:])
    assert len(first) == len(second) == 1
    assert first != second
    assert all(value.startswith("swarmlab:ticket:T01:") for value in first | second)


def test_ticket_agent_accepts_client_without_affinity(tmp_path: Path) -> None:
    repo, base_sha = _ticket_repo(tmp_path)
    store, entry = _prepare_store(tmp_path, _make_t01_ticket(base_sha))
    llm = FakeChatClient([_completion(READ), _completion(FINISH)])
    assert _ticket_agent(tmp_path, store, repo, llm).run_attempt(entry).turns_used == 2
    assert llm.calls == 2
