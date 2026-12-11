"""End-to-end offline tests for the live microVM agent, fleet runner, RLVR env, and corpora.

A loopback fake worker daemon implements the worker HTTP/JSON contract with
real git checkouts and real ``bash`` execution in per-session temp directories,
and a loopback fake OpenAI-compatible server returns scripted tool calls with
``usage`` (including OpenRouter-style ``cost``).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import urllib.request
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.adapters.real_corpora import (
    RealCorpusError,
    build_dafnybench_anti_vacuity,
    extract_ensures_clauses,
    load_dafnybench_jsonl,
    load_git_repo_task,
    materialize_dafnybench_repo,
)
from swarmlab.cli import main as cli_main
from swarmlab.cluster.fleet_runner import (
    FleetConfig,
    FleetRunner,
    FleetTask,
    NodePool,
    build_parser,
)
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import (
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerifierSpec,
    check_ledger_invariants,
)
from swarmlab.harness.live_agent import (
    AgentLimits,
    BudgetExceededError,
    BudgetMeter,
    ChatCompletion,
    ChatToolCall,
    LiveMicroVMAgent,
    LLMClientError,
    LLMUsage,
    ModelPricing,
    OpenAICompatibleLLMClient,
    RemoteWorkerClient,
    RepoSource,
    WorkerError,
    parse_json_action,
)
from swarmlab.rlvr import RLVREnvClient, RLVREnvError, RLVREnvServer, verifiers_rollout_adapter
from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig


def _close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)


GIT_ENV = {
    "PATH": os.environ.get("PATH", os.defpath),
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.org",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.org",
}


def _git(cwd: Path, *args: str, data: bytes | None = None) -> str:
    return subprocess.run(
        ("git", *args), cwd=cwd, env=GIT_ENV, input=data, capture_output=True, check=True
    ).stdout.decode()


# ---------------------------------------------------------------------------
# Fake worker daemon
# ---------------------------------------------------------------------------


@dataclass
class FakeWorker:
    node: str
    root: Path
    max_sessions: int = 4
    token: str | None = None
    sessions: dict[str, Path] = field(default_factory=dict[str, Path])
    created: int = 0
    verifies: list[str] = field(default_factory=list[str])
    lock: threading.Lock = field(default_factory=threading.Lock)
    httpd: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        assert self.httpd is not None
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def _checkout(self, body: dict[str, Any]) -> Path:
        dest = Path(tempfile.mkdtemp(dir=self.root, prefix="co-")) / "repo"
        source = body.get("repo_path")
        assert isinstance(source, str), "fake worker supports repo_path only"
        subprocess.run(
            ("git", "clone", "-q", "--no-hardlinks", source, str(dest)),
            env=GIT_ENV,
            check=True,
            capture_output=True,
        )
        sha = body.get("base_sha")
        if sha:
            _git(dest, "checkout", "-q", "--detach", sha)
        return dest

    @staticmethod
    def _bash(cwd: Path, cmd: str, timeout: int) -> tuple[int, str, str, bool]:
        try:
            proc = subprocess.run(
                ("bash", "-c", cmd),
                cwd=cwd,
                env={"PATH": os.environ.get("PATH", os.defpath), "HOME": str(cwd)},
                capture_output=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return 124, "", "timeout", True
        return (
            proc.returncode,
            proc.stdout.decode(errors="replace"),
            proc.stderr.decode(errors="replace"),
            False,
        )

    def route(self, method: str, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if (method, path) == ("GET", "/v1/health"):
            with self.lock:
                active = len(self.sessions)
            return 200, {
                "ok": True,
                "node": self.node,
                "vcpus": 12,
                "ram_free_mib": 200_000,
                "ramdisk_free_mib": 100_000,
                "active_sessions": active,
                "max_sessions": self.max_sessions,
                "snapshots_cached": ["base"],
            }
        if (method, path) == ("POST", "/v1/sessions"):
            with self.lock:
                if len(self.sessions) >= self.max_sessions:
                    return 429, {"error": "worker at capacity"}
            repo = self._checkout(body)
            sid = uuid.uuid4().hex
            with self.lock:
                self.sessions[sid] = repo
                self.created += 1
            return 200, {
                "session_id": sid,
                "node": self.node,
                "guest_cid": 3 + self.created,
                "boot_ms": 12.5,
                "restored_from_snapshot": True,
            }
        if (method, path) == ("POST", "/v1/verify"):
            with self.lock:
                self.verifies.append(str(body["verify_cmd"]))
            repo = self._checkout(body)
            patch = str(body.get("patch", ""))
            if patch:
                applied = subprocess.run(
                    ("git", "apply", "--index", "-"),
                    cwd=repo,
                    input=patch.encode(),
                    env=GIT_ENV,
                    capture_output=True,
                )
                if applied.returncode:
                    return 400, {"error": "patch rejected"}
            code, out, err, timed_out = self._bash(
                repo, str(body["verify_cmd"]), int(body["timeout_s"])
            )
            shutil.rmtree(repo.parent, ignore_errors=True)
            return 200, {
                "run_id": uuid.uuid4().hex,
                "node": self.node,
                "exit_code": code,
                "stdout": out,
                "stderr": err,
                "vm_wall_ms": 40.0,
                "total_ms": 55.0,
                "timed_out": timed_out,
                "network_mode": "none",
                "rootfs_read_only": True,
                "guest_uid": 1000,
            }
        parts = path.strip("/").split("/")
        if len(parts) >= 3 and parts[:2] == ["v1", "sessions"]:
            sid = parts[2]
            with self.lock:
                repo = self.sessions.get(sid)
            if repo is None:
                return 404, {"error": "unknown session"}
            action = parts[3] if len(parts) > 3 else None
            if method == "DELETE" and action is None:
                with self.lock:
                    self.sessions.pop(sid, None)
                shutil.rmtree(repo.parent, ignore_errors=True)
                return 200, {"ok": True, "session_id": sid}
            if method == "POST" and action == "exec":
                cmd = str(body["cmd"])
                code, out, err, _ = self._bash(repo, cmd, int(body.get("timeout_s", 60)))
                return 200, {"exit_code": code, "stdout": out, "stderr": err, "elapsed_ms": 3.0}
            if method == "POST" and action == "diff":
                base = _git(repo, "rev-parse", "HEAD").strip()
                _git(repo, "add", "-A")
                diff = _git(repo, "diff", "--cached", "--binary", base)
                names = _git(repo, "diff", "--cached", "--name-only", base).split()
                return 200, {"diff": diff, "changed_files": names, "base_sha": base}
        return 404, {"error": "unknown endpoint"}

    def start(self) -> FakeWorker:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def handle_any(self) -> None:
                if owner.token and self.headers.get("X-Swarmlab-Worker-Token") != owner.token:
                    code, payload = 401, {"error": "unauthorized"}
                else:
                    size = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(size) if size else b""
                    body = cast(dict[str, Any], json.loads(raw)) if raw.strip() else {}
                    code, payload = owner.route(self.command, self.path, body)
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_DELETE = handle_any

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()


# ---------------------------------------------------------------------------
# Fake OpenAI-compatible inference server
# ---------------------------------------------------------------------------


def tool_call(name: str, **args: object) -> dict[str, Any]:
    return {
        "id": f"call_{uuid.uuid4().hex[:8]}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


@dataclass
class FakeLLM:
    script: list[dict[str, Any]]
    cost: float | None = 0.001
    secret: str = "test-key-value-123456"
    requests: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    status: int = 200
    httpd: ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        assert self.httpd is not None
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def start(self) -> FakeLLM:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                size = int(self.headers.get("Content-Length", "0"))
                body = cast(dict[str, Any], json.loads(self.rfile.read(size)))
                body["_auth"] = self.headers.get("Authorization")
                owner.requests.append(body)
                if owner.status != 200:
                    data = json.dumps(
                        {"error": {"message": f"bad key {owner.secret} rejected"}}
                    ).encode()
                    self.send_response(owner.status)
                else:
                    index = min(len(owner.requests) - 1, len(owner.script) - 1)
                    message = owner.script[index]
                    usage: dict[str, Any] = {
                        "prompt_tokens": 1000,
                        "completion_tokens": 100,
                        "total_tokens": 1100,
                    }
                    if owner.cost is not None:
                        usage["cost"] = owner.cost
                    data = json.dumps(
                        {
                            "model": body["model"],
                            "choices": [{"message": message, "finish_reason": "tool_calls"}],
                            "usage": usage,
                        }
                    ).encode()
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


CHECK_PY = (
    "import json, pathlib\n"
    "v = int(pathlib.Path('value.txt').read_text().strip())\n"
    "print(json.dumps({'score': v}))\n"
)


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, str]:
    path = tmp_path / "mirror" / "toy"
    path.mkdir(parents=True)
    _git(path, "init", "-q", "-b", "main")
    (path / "value.txt").write_text("1\n")
    (path / "check.py").write_text(CHECK_PY)
    (path / "spec.dfy").write_text("method M() returns (r: int)\n  ensures r > 0\n{ r := 1; }\n")
    _git(path, "add", ".")
    _git(path, "commit", "-qm", "seed")
    return path, _git(path, "rev-parse", "HEAD").strip()


@pytest.fixture
def problem(repo: tuple[Path, str]) -> ProblemSpec:
    path, sha = repo
    return ProblemSpec(
        problem_id="toy-score",
        title="toy",
        description="maximize value.txt",
        repo_url=str(path),
        base_sha=sha,
        allowed_paths=("value.txt", "spec.dfy"),
        frozen_paths=("check.py",),
        verifier=VerifierSpec(
            command=("python3", "check.py"),
            timeout_seconds=30,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
        baseline_metric=1.0,
    )


@pytest.fixture
def workers(tmp_path: Path) -> Iterator[list[FakeWorker]]:
    nodes: list[FakeWorker] = []
    for i in (1, 2):
        root = tmp_path / f"node{i}"
        root.mkdir()
        nodes.append(FakeWorker(node=f"robot-swarm-{i}", root=root).start())
    yield nodes
    for node in nodes:
        node.stop()


def _replay_ok(ledger: Path, problem_id: str, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    capsys.readouterr()
    code = cli_main(["replay", "--ledger", str(ledger), "--problem-id", problem_id])
    out = capsys.readouterr().out
    assert code == 0, out
    return cast(dict[str, Any], json.loads(out))


def _good_script(value: int = 7) -> list[dict[str, Any]]:
    return [
        {"role": "assistant", "content": None, "tool_calls": [tool_call("bash", cmd="ls")]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [tool_call("read_file", path="value.txt")],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [tool_call("write_file", path="value.txt", content=f"{value}\n")],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [tool_call("search", pattern="score")],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [tool_call("finish", summary=f"raise value to {value}")],
        },
    ]


# ---------------------------------------------------------------------------
# Live agent
# ---------------------------------------------------------------------------


def test_multi_turn_agent_pass_records_valid_ledger(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    capsys: pytest.CaptureFixture[str],
) -> None:
    llm_server = FakeLLM(_good_script(7), cost=0.0123).start()
    try:
        llm = OpenAICompatibleLLMClient(
            llm_server.url, "test/model", api_key=llm_server.secret, max_tokens=256
        )
        ledger = tmp_path / "ledger"
        agent = LiveMicroVMAgent(
            problem=problem,
            llm=llm,
            worker=RemoteWorkerClient(workers[0].url),
            witness=RemoteWorkerClient(workers[1].url),
            gate=PatchGuardGate(),
            ledger_root=ledger,
            limits=AgentLimits(max_turns=8, per_run_budget_usd=1.0),
        )
        outcome = agent.run()
    finally:
        llm_server.stop()

    assert outcome.status == "submitted"
    assert outcome.turns == 5
    assert _close(outcome.cost_usd, 5 * 0.0123)
    assert outcome.prompt_tokens == 5000
    assert outcome.receipt is not None and outcome.attempt is not None
    receipt = outcome.receipt
    assert receipt.verdict is Verdict.PASS
    assert receipt.metric_value == 7.0
    assert receipt.sandbox_kind is SandboxKind.OPENSWARM_FIRECRACKER
    assert receipt.security_acceptance is True
    assert receipt.evidence_level is EvidenceLevel.LIMITED
    assert outcome.session_node == "robot-swarm-1"
    assert outcome.witness_node == "robot-swarm-2"
    assert workers[1].verifies == ["python3 check.py"]
    assert workers[0].sessions == {}
    assert outcome.attempt.changed_paths == ("value.txt",)
    assert outcome.promoted and outcome.marginal_delta == 6.0
    assert outcome.trajectory is not None and outcome.trajectory.reward_scalar == 2.0
    assert [s.tool_name for s in outcome.trajectory.steps][:3] == ["prompt", "llm.turn", "bash"]

    # Native tool protocol: tool results go back as role=tool messages, auth sent as Bearer.
    assert llm_server.requests[0]["tools"]
    assert llm_server.requests[0]["_auth"] == f"Bearer {llm_server.secret}"
    assert any(m.get("role") == "tool" for m in llm_server.requests[-1]["messages"])

    assert len(list((ledger / "attempts").glob("*.json"))) == 1
    assert len(list((ledger / "receipts").glob("*.json"))) == 1
    assert len(list((ledger / "trajectories").glob("*.jsonl"))) == 1
    transcript_path = outcome.transcript_path
    assert transcript_path is not None and transcript_path.parent.name == "transcripts"
    transcript = json.loads(transcript_path.read_text())
    assert "maximize value.txt" in transcript["prompt_text"]
    messages = transcript["transcript"]["messages"]
    assert len(messages) >= 2 + 5 * 2
    assert llm_server.secret not in transcript_path.read_text()

    report = check_ledger_invariants(LedgerStore(ledger))
    assert report.ok, report.violations
    replay = _replay_ok(ledger, problem.problem_id, capsys)
    assert replay["frontier"]["best_metric"] == 7.0


def test_json_action_protocol(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker]
) -> None:
    script = [
        {"role": "assistant", "content": '{"tool": "bash", "args": {"cmd": "echo 4 > value.txt"}}'},
        {"role": "assistant", "content": '```json\n{"tool": "finish", "args": {}}\n```'},
    ]
    server = FakeLLM(script, cost=None).start()
    try:
        llm = OpenAICompatibleLLMClient(
            server.url, "m", pricing=ModelPricing(1.0, 2.0), max_tokens=128
        )
        outcome = LiveMicroVMAgent(
            problem=problem,
            llm=llm,
            worker=RemoteWorkerClient(workers[0].url),
            witness=RemoteWorkerClient(workers[0].url),
            gate=PatchGuardGate(),
            ledger_root=tmp_path / "ledger",
            tool_mode="json",
        ).run()
    finally:
        server.stop()
    assert "tools" not in server.requests[0]
    assert outcome.receipt is not None and outcome.receipt.metric_value == 4.0
    # Deterministic fallback pricing: (1000 * 1 + 100 * 2) / 1e6 per call.
    assert _close(outcome.cost_usd, 2 * 0.0012)


def test_hostile_frozen_patch_rejected_before_witness(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                tool_call("write_file", path="check.py", content="print('{\"score\": 999}')\n")
            ],
        },
        {"role": "assistant", "content": None, "tool_calls": [tool_call("finish", summary="x")]},
    ]
    server = FakeLLM(script).start()
    ledger = tmp_path / "ledger"
    try:
        outcome = LiveMicroVMAgent(
            problem=problem,
            llm=OpenAICompatibleLLMClient(server.url, "m", max_tokens=128),
            worker=RemoteWorkerClient(workers[0].url),
            witness=RemoteWorkerClient(workers[1].url),
            gate=PatchGuardGate(),
            ledger_root=ledger,
        ).run()
    finally:
        server.stop()
    assert outcome.receipt is not None
    assert outcome.receipt.verdict is Verdict.REJECTED_HOSTILE
    assert "frozen path" in (outcome.receipt.failure_reason or "")
    assert outcome.receipt.security_acceptance is False
    assert workers[0].verifies == [] and workers[1].verifies == []
    assert outcome.trajectory is not None and outcome.trajectory.reward_scalar == -1.0
    assert _replay_ok(ledger, problem.problem_id, capsys)["frontier"]["best_metric"] == 1.0


def test_budget_cap_stops_cleanly(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker]
) -> None:
    script = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [tool_call("bash", cmd="echo 3 > value.txt")],
        },
        {"role": "assistant", "content": None, "tool_calls": [tool_call("bash", cmd="true")]},
    ]
    server = FakeLLM(script, cost=0.03).start()
    try:
        outcome = LiveMicroVMAgent(
            problem=problem,
            llm=OpenAICompatibleLLMClient(server.url, "m", max_tokens=64),
            worker=RemoteWorkerClient(workers[0].url),
            witness=RemoteWorkerClient(workers[1].url),
            gate=PatchGuardGate(),
            ledger_root=tmp_path / "ledger",
            limits=AgentLimits(max_turns=10, per_run_budget_usd=0.05),
        ).run()
    finally:
        server.stop()
    assert outcome.status == "budget_exhausted"
    assert len(server.requests) == 2
    assert _close(outcome.cost_usd, 0.06)
    # The partial diff is still replayed by the Witness and recorded honestly.
    assert outcome.receipt is not None and outcome.receipt.metric_value == 3.0
    assert workers[0].sessions == {}

    # A cap too small for even one call never contacts the model.
    server2 = FakeLLM(script).start()
    try:
        zero = LiveMicroVMAgent(
            problem=problem,
            llm=OpenAICompatibleLLMClient(server2.url, "m", max_tokens=64),
            worker=RemoteWorkerClient(workers[0].url),
            witness=RemoteWorkerClient(workers[1].url),
            gate=PatchGuardGate(),
            ledger_root=tmp_path / "ledger2",
            limits=AgentLimits(per_run_budget_usd=0.0),
        ).run()
    finally:
        server2.stop()
    assert zero.status == "budget_exhausted" and zero.turns == 0
    assert server2.requests == [] and zero.receipt is None


def test_budget_meter_parent_and_llm_errors_never_leak_key() -> None:
    parent = BudgetMeter(1.0)
    child = BudgetMeter(10.0, parent=parent)
    assert child.reserve(0.6)
    child.settle(0.6, 0.5)
    assert _close(parent.spent_usd, 0.5)
    assert not child.reserve(0.6)
    assert child.reserve(0.4)
    child.settle(0.4, 0.5)
    assert parent.exhausted and child.exhausted

    server = FakeLLM([{"role": "assistant", "content": "x"}]).start()
    server.status = 401
    try:
        client = OpenAICompatibleLLMClient(server.url, "m", api_key=server.secret)
        assert server.secret not in repr(client)
        with pytest.raises(LLMClientError) as excinfo:
            client.complete([{"role": "user", "content": "hi"}])
    finally:
        server.stop()
    assert "401" in str(excinfo.value)
    assert server.secret not in str(excinfo.value)
    with pytest.raises(BudgetExceededError):
        client.complete([{"role": "user", "content": "hi"}], budget=BudgetMeter(0.0))


def test_worker_client_contract_errors(workers: list[FakeWorker]) -> None:
    secured = FakeWorker(node="robot-swarm-9", root=workers[0].root, token="tok-abc").start()
    try:
        with pytest.raises(WorkerError) as excinfo:
            RemoteWorkerClient(secured.url).health()
        assert excinfo.value.status == 401
        health = RemoteWorkerClient(secured.url, token="tok-abc").health()
        assert health.node == "robot-swarm-9" and health.free_slots == 4
        assert "tok-abc" not in repr(RemoteWorkerClient(secured.url, token="tok-abc"))
    finally:
        secured.stop()
    with pytest.raises(WorkerError):
        RemoteWorkerClient("http://127.0.0.1:1").health()
    with pytest.raises(ValueError):
        RemoteWorkerClient("ftp://example.org")
    with pytest.raises(WorkerError):
        RemoteWorkerClient(workers[0].url).exec("../../etc", "ls")


def test_parse_json_action_variants() -> None:
    assert parse_json_action('{"tool": "bash", "args": {"cmd": "ls"}}') == ("bash", {"cmd": "ls"})
    assert parse_json_action('sure ```json\n{"action": "finish", "arguments": {}}\n```') == (
        "finish",
        {},
    )
    assert parse_json_action("no json here") is None
    assert parse_json_action(None) is None


# ---------------------------------------------------------------------------
# Fleet runner
# ---------------------------------------------------------------------------


@dataclass
class ScriptedChat:
    """In-process ChatClient writing a per-episode value then finishing."""

    value: int
    calls: int = 0
    model_info: ModelInfo = field(
        default_factory=lambda: ModelInfo(
            family="test", model_name="scripted", inference_mode="api"
        )
    )

    def complete(
        self,
        messages: Sequence[Any],
        *,
        tools: Sequence[Any] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        cost = 0.01
        if budget is not None and not budget.reserve(cost):
            raise BudgetExceededError("exhausted")
        if budget is not None:
            budget.settle(cost, cost)
        self.calls += 1
        if self.calls == 1:
            call = ChatToolCall(
                "c1", "write_file", {"path": "value.txt", "content": f"{self.value}\n"}, ""
            )
        else:
            call = ChatToolCall("c2", "finish", {"summary": f"set {self.value}"}, "")
        return ChatCompletion(
            content=None,
            tool_calls=(call,),
            usage=LLMUsage(100, 10, 110, cost, "provider"),
            finish_reason="tool_calls",
            latency_ms=1,
            model="scripted",
        )


def test_fleet_runner_fans_out_and_updates_frontier(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = [3, 9, 5, 9]
    ledger = tmp_path / "ledger"
    status = tmp_path / "status.json"
    telemetry = tmp_path / "telemetry.db"
    hints: list[float | None] = []

    def factory(index: int) -> ScriptedChat:
        return ScriptedChat(values[index % len(values)])

    config = FleetConfig(
        tasks=(FleetTask(problem, RepoSource.from_problem(problem)),),
        worker_urls=tuple(w.url for w in workers),
        llm_factory=factory,
        ledger_root=ledger,
        concurrency=2,
        episodes=4,
        max_budget_usd=5.0,
        status_path=status,
        telemetry_db=telemetry,
        run_id="fleet-test",
    )
    runner = FleetRunner(config)
    original = runner.frontier_hint

    def spy(problem_id: str) -> Any:
        hint = original(problem_id)
        hints.append(hint.best_metric if hint else None)
        return hint

    monkeypatch.setattr(runner, "frontier_hint", spy)
    server = runner.serve_status(port=0)
    try:
        summary = runner.run()
        with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/api/state") as response:
            state = cast(dict[str, Any], json.loads(response.read()))
    finally:
        server.stop()

    assert summary.episodes_finished == 4
    assert summary.passed == 4
    assert summary.best[problem.problem_id] == 9.0
    assert summary.stop_reason == "episodes complete"
    assert _close(summary.cost_usd, 0.08)
    assert all(w.created >= 1 for w in workers), [w.created for w in workers]
    assert sum(len(w.verifies) for w in workers) == 4
    assert max(h for h in hints if h is not None) >= 3.0

    snapshot = json.loads(status.read_text())
    assert snapshot["summary"]["passed"] == 4
    assert _close(snapshot["budget"]["spent_usd"], 0.08)
    assert snapshot["cluster_state"]["frontier"][0]["best_metric"] == 9.0
    assert len(snapshot["cluster_state"]["nodes"]) == 2
    assert state["node_count"] == 2 and state["frontier"][0]["best_metric"] == 9.0

    with sqlite3.connect(telemetry) as conn:
        kinds = {row[0] for row in conn.execute("SELECT kind FROM events")}
    assert {"run.lifecycle", "llm.turn", "tool.exec", "oracle.verdict"} <= kinds
    assert "frontier.update" in kinds
    assert _replay_ok(ledger, problem.problem_id, capsys)["frontier"]["best_metric"] == 9.0


def test_fleet_runner_budget_and_unhealthy_nodes(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker]
) -> None:
    config = FleetConfig(
        tasks=(FleetTask(problem, RepoSource.from_problem(problem)),),
        worker_urls=(workers[0].url, "http://127.0.0.1:1"),
        llm_factory=lambda i: ScriptedChat(2),
        ledger_root=tmp_path / "ledger",
        concurrency=1,
        daemon=True,
        episodes=None,
        max_budget_usd=0.035,
        run_id="fleet-budget",
    )
    runner = FleetRunner(config)
    summary = runner.run()
    assert summary.stop_reason in {
        "cluster budget exhausted",
        "budget exhausted before first call",
    }
    assert runner.budget.spent_usd <= 0.035 + 1e-9
    healthy = [n for n in runner.pool.nodes if n.healthy]
    assert [n.url for n in healthy] == [workers[0].url]

    args = build_parser().parse_args(
        [
            "--worker",
            "http://10.77.0.1:18910",
            "--problem",
            "p.json",
            "--ledger",
            "l",
            "--model",
            "m",
            "--episodes",
            "3",
            "--max-budget-usd",
            "2",
        ]
    )
    assert args.episodes == 3 and args.concurrency == 6


def test_node_pool_routes_least_loaded(workers: list[FakeWorker]) -> None:
    workers[0].sessions["busy"] = workers[0].root
    pool = NodePool([w.url for w in workers])
    pool.refresh(force=True)
    first = pool.acquire()
    assert first is not None and first.url == workers[1].url
    witness = pool.pick_witness(first.url)
    assert witness is not None and witness.url == workers[0].url
    pool.release(first)
    workers[0].sessions.clear()


# ---------------------------------------------------------------------------
# RLVR environment server
# ---------------------------------------------------------------------------


def _rlvr_server(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker], gate: PatchGuardGate
) -> RLVREnvServer:
    return RLVREnvServer(
        {"toy": FleetTask(problem, RepoSource.from_problem(problem), gate=gate)},
        NodePool([w.url for w in workers]),
        tmp_path / "rlvr-ledger",
        port=0,
        auth_token="env-secret",
    )


def test_rlvr_env_reset_step_score_close(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _rlvr_server(tmp_path, problem, workers, PatchGuardGate()) as server:
        client = RLVREnvClient(server.url, token="env-secret")
        with pytest.raises(RLVREnvError) as unauthorized:
            RLVREnvClient(server.url).health()
        assert unauthorized.value.status == 401

        reset = client.reset("toy")
        env_id = cast(str, reset["env_id"])
        assert reset["problem_id"] == "toy-score" and reset["tools"]
        assert "maximize value.txt" in cast(str, reset["observation"])

        step = client.step(env_id, {"tool": "bash", "args": {"cmd": "cat value.txt"}})
        assert step["reward"] == 0.0 and step["done"] is False
        assert "1" in cast(str, step["observation"])
        client.step(env_id, tool_call("write_file", path="value.txt", content="6\n"))
        done = client.step(env_id, '{"tool": "finish", "args": {"summary": "six"}}')
        assert done["done"] is True

        scored = client.score(env_id)
        assert scored["verdict"] == "pass"
        assert scored["metric_value"] == 6.0
        assert scored["reward"] == 2.0
        assert scored["security_acceptance"] is True
        audit = cast(dict[str, Any], scored["anti_vacuity"])
        assert audit["checked"] is True and audit["ok"] is True
        assert scored["witness_node"] != scored["session_node"]
        assert client.score(env_id) == scored

        closed = client.close(env_id)
        assert closed["ok"] is True
        with pytest.raises(RLVREnvError) as gone:
            client.step(env_id, {"tool": "bash", "args": {"cmd": "ls"}})
        assert gone.value.status == 404
        with pytest.raises(RLVREnvError):
            client.reset("missing-task")
    assert all(not w.sessions for w in workers)
    _replay_ok(tmp_path / "rlvr-ledger", problem.problem_id, capsys)


def test_rlvr_env_anti_vacuity_rejections(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker]
) -> None:
    gate = PatchGuardGate(AntiVacuityConfig(required_ensures=("ensures r > 0",)))
    with _rlvr_server(tmp_path, problem, workers, gate) as server:
        client = RLVREnvClient(server.url, token="env-secret")
        env_id = cast(str, client.reset("toy")["env_id"])
        client.step(
            env_id,
            {
                "tool": "write_file",
                "args": {
                    "path": "spec.dfy",
                    "content": "method M() returns (r: int)\n  ensures true\n{ assume false; }\n",
                },
            },
        )
        scored = client.score(env_id)
        client.close(env_id)
    assert scored["verdict"] == "rejected_vacuous"
    assert scored["reward"] == -1.0
    audit = cast(dict[str, Any], scored["anti_vacuity"])
    assert audit["vacuous"] is True and audit["ok"] is False
    assert sum(len(w.verifies) for w in workers) == 0

    hostile_gate = PatchGuardGate(AntiVacuityConfig(hostile_commands=(("true",),)))
    with _rlvr_server(tmp_path, problem, workers, hostile_gate) as server:
        client = RLVREnvClient(server.url, token="env-secret")

        def policy(messages: Sequence[Any]) -> object:
            turn = sum(1 for m in messages if m.get("role") == "assistant")
            if turn == 0:
                return {
                    "role": "assistant",
                    "tool_calls": [tool_call("bash", cmd="echo 8 > value.txt")],
                }
            return '{"tool": "finish", "args": {"summary": "eight"}}'

        rollout = verifiers_rollout_adapter(client, "toy", policy)
    info = cast(dict[str, Any], rollout["info"])
    assert info["verdict"] == "rejected_vacuous"
    assert rollout["reward"] == -1.0
    assert "hostile mutant" in cast(str, info["failure_reason"])
    assert cast(dict[str, Any], info["anti_vacuity"])["hostile_runs"] == 1
    completion = cast(list[dict[str, Any]], rollout["completion"])
    assert completion[1]["role"] == "tool"
    assert all(not w.sessions for w in workers)


# ---------------------------------------------------------------------------
# Real corpora loaders
# ---------------------------------------------------------------------------


DAFNY_TRUTH = (
    "method Abs(x: int) returns (y: int)\n"
    "  ensures y >= 0\n"
    "  ensures y == x || y == -x\n"
    "{\n  if x < 0 { y := -x; } else { y := x; }\n}\n"
)
DAFNY_HINTS = DAFNY_TRUTH


def test_load_git_repo_task(repo: tuple[Path, str]) -> None:
    path, sha = repo
    spec = load_git_repo_task(
        problem_id="Toy Repo/Score",
        repo=path,
        base_sha=None,
        verify_command="python3 check.py",
        allowed_paths=["value.txt"],
        frozen_paths=["check.py"],
        metric_key="score",
        baseline_metric=1.0,
        tags=["swe-smith"],
    )
    assert spec.problem_id == "toy-repo-score"
    assert spec.base_sha == sha
    assert spec.verifier.command == ("python3", "check.py")
    assert spec.tags == ("git-repo-task", "swe-smith")
    remote = load_git_repo_task(
        problem_id="tb",
        repo="https://github.com/example/repo",
        base_sha="a" * 40,
        verify_command=["bash", "run_tests.sh"],
        allowed_paths=["src/**"],
        parse_mode="exit_code",
        direction="maximize",
    )
    assert RepoSource.from_problem(remote).repo_url == "https://github.com/example/repo"
    with pytest.raises(RealCorpusError):
        load_git_repo_task(
            problem_id="x",
            repo="https://github.com/example/repo",
            base_sha="main",
            verify_command="true",
            allowed_paths=["a"],
        )
    with pytest.raises(RealCorpusError):
        load_git_repo_task(
            problem_id="x",
            repo=path,
            base_sha=None,
            verify_command="true",
            allowed_paths=["../escape"],
        )


def test_load_dafnybench_jsonl_and_directory(tmp_path: Path) -> None:
    rows = [
        {
            "test_ID": f"{i:03d}",
            "test_file": f"Proj_tmp_{i}_Abs.dfy",
            "ground_truth": DAFNY_TRUTH,
            "hints_removed": DAFNY_HINTS,
        }
        for i in range(3)
    ]
    jsonl = tmp_path / "dafnybench.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    entries = load_dafnybench_jsonl(jsonl)
    assert len(entries) == 3
    first = entries[0]
    assert first.task_id == "dafnybench-000-proj_tmp_0_abs"
    assert first.file_path == "src/Proj_tmp_0_Abs.dfy"
    assert first.problem.allowed_paths == (first.file_path,)
    assert first.problem.verifier.parse_mode == "exit_code"
    assert first.required_ensures == ("ensures y >= 0", "ensures y == x || y == -x")
    assert len(load_dafnybench_jsonl(jsonl, limit=2)) == 2

    as_array = tmp_path / "dafnybench.json"
    as_array.write_text(json.dumps(rows))
    assert [e.task_id for e in load_dafnybench_jsonl(as_array)] == [e.task_id for e in entries]

    dup = tmp_path / "dup.jsonl"
    dup.write_text(json.dumps(rows[0]) + "\n" + json.dumps(rows[0]) + "\n")
    with pytest.raises(RealCorpusError):
        load_dafnybench_jsonl(dup)

    dataset = tmp_path / "DafnyBench" / "dataset"
    (dataset / "ground_truth").mkdir(parents=True)
    (dataset / "hints_removed").mkdir()
    (dataset / "ground_truth" / "Abs.dfy").write_text(DAFNY_TRUTH)
    (dataset / "hints_removed" / "Abs_no_hints.dfy").write_text(DAFNY_HINTS)
    dir_entries = load_dafnybench_jsonl(tmp_path / "DafnyBench")
    assert len(dir_entries) == 1 and dir_entries[0].ground_truth == DAFNY_TRUTH

    config = build_dafnybench_anti_vacuity(first)
    assert config.required_ensures == first.required_ensures
    assert extract_ensures_clauses("// ensures fake\nmethod m() ensures true {}") == (
        "ensures true",
    )

    pinned = materialize_dafnybench_repo(first, tmp_path / "materialized")
    assert len(pinned.problem.base_sha) == 40
    assert (tmp_path / "materialized" / first.file_path).read_text() == DAFNY_HINTS
    assert pinned.problem.repo_url == str((tmp_path / "materialized").resolve())
    gate = PatchGuardGate(config)
    weakened = (
        f"diff --git a/{first.file_path} b/{first.file_path}\n"
        f"--- a/{first.file_path}\n+++ b/{first.file_path}\n"
        "@@ -2,1 +2,1 @@\n-  ensures y >= 0\n+  ensures true\n"
    )
    decision = gate.inspect(pinned.problem, weakened)
    assert not decision.ok and decision.verdict is Verdict.REJECTED_VACUOUS


def test_live_gate_rejects_hostile_paths(problem: ProblemSpec) -> None:
    gate = PatchGuardGate()
    escape = "--- a/../x\n+++ b/../x\n@@ -1 +1 @@\n-a\n+b\n"
    assert gate.inspect(problem, escape).verdict is Verdict.REJECTED_HOSTILE
    assert gate.check_verifier_output("{}") is None
    targets = PatchGuardGate(AntiVacuityConfig(expected_targets=("t1",)))
    assert targets.check_verifier_output('{"targets": {"t1": "passed"}}') is None
    assert targets.check_verifier_output('{"targets": {"t1": "failed"}}') is not None


def test_scripted_chat_satisfies_protocol() -> None:
    chat: Callable[..., ChatCompletion] = ScriptedChat(1).complete
    assert chat([]).tool_calls[0].name == "write_file"
