"""Acceptance and unit tests for Ticket Swarm PR 4: TicketAgent runner."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from swarmlab.cluster import ticket_agent, ticket_store
from swarmlab.cluster.ticket_agent import (
    DEFAULT_PRODUCTION_EXTRA_CHECKS,
    BudgetDimension,
    LocalWorktreeSessionFactory,
    RejectionKind,
    RemoteWorkerSessionFactory,
    TicketAgent,
    TicketAgentConfig,
    TicketAttemptStatus,
    TicketSession,
    build_ticket_messages,
    check_patch_secrets,
    check_test_weakening,
    validate_candidate_patch,
    validate_write_path,
)
from swarmlab.cluster.ticket_store import Entry, State, TicketStore
from swarmlab.contracts.models import ModelInfo, SandboxKind
from swarmlab.contracts.work_ticket import (
    ProofRule,
    TicketBudget,
    TicketKind,
    TicketMutation,
    TicketProof,
    TicketRisk,
    TicketStop,
    WorkTicket,
)
from swarmlab.harness.live_agent import (
    BudgetExceededError,
    BudgetMeter,
    ChatCompletion,
    ChatToolCall,
    DiffResult,
    ExecResult,
    LLMClientError,
    LLMUsage,
    ModelPricing,
    RemoteWorkerClient,
    RepoSource,
    SessionInfo,
    ToolResult,
    VMShape,
    WorkerError,
)
from swarmlab.sandbox import ticket_checker
from swarmlab.sandbox.local import LocalProcessBackend
from swarmlab.sandbox.protocol import ExecutionOutput, ExecutionRequest

ROOT = Path(__file__).resolve().parents[1]

BOARD_BASE = """\
def load_task(filename: str, task_id: str) -> str:
    return task_id
"""

BOARD_FIXED = """\
def load_task(filename: str, task_id: str) -> str:
    stem = filename.removesuffix(".yaml")
    if stem != task_id:
        raise ValueError("task_id must match filename")
    return task_id
"""

BOARD_TEST_BASE = """\
import pytest
from board import load_task


@pytest.mark.parametrize("name", ["alpha", "beta", "gamma"])
def test_matching_filename(name: str) -> None:
    assert load_task(f"{name}.yaml", name) == name


def test_basic() -> None:
    assert load_task("a.yaml", "a") == "a"
"""

BOARD_TEST_FIXED = (
    BOARD_TEST_BASE
    + """

def test_task_id_must_match_filename() -> None:
    with pytest.raises(ValueError, match="task_id must match filename"):
        load_task("a.yaml", "b")
"""
)

OTHER_BASE = """\
def untouched() -> int:
    return 42
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(("git", *args), cwd=repo, text=True).strip()


@pytest.fixture
def mini_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src/board.py").write_text(BOARD_BASE, encoding="utf-8")
    (repo / "src/other.py").write_text(OTHER_BASE, encoding="utf-8")
    (repo / "tests/test_board.py").write_text(BOARD_TEST_BASE, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def _make_t01_ticket(base_sha: str, **budget_overrides: object) -> WorkTicket:
    budget = replace(
        TicketBudget(turns=10, tokens=200_000, wall_seconds=300, usd=4.0, attempts=3),
        **budget_overrides,  # type: ignore[arg-type]
    )
    return WorkTicket(
        id="T01",
        goal="Reject a task file whose task_id differs from its filename.",
        why="Reproduced: load_task('a.yaml', 'b') returns 'b' without error.",
        kind=TicketKind.BUGFIX,
        base_sha=base_sha,
        owned_files=("src/board.py", "tests/test_board.py"),
        read_first=("src/other.py",),
        depends_on=(),
        check=("pytest", "tests/test_board.py"),
        proof=TicketProof(
            rule=ProofRule.FAILS_ON_BASE,
            command=("pytest", "tests/test_board.py::test_task_id_must_match_filename"),
        ),
        budget=budget,
        stop_when=TicketStop(
            success="The new test and all existing board tests pass.",
            report=("A file outside owned_files must change.",),
        ),
        risk=TicketRisk.NORMAL,
    )


def _prepare_store(
    tmp_path: Path,
    ticket: WorkTicket,
    *,
    clock: Callable[[], float] | None = None,
    run_cents: int = 4000,
) -> tuple[TicketStore, Entry]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = TicketStore(
        tmp_path / "tickets.sqlite",
        clock=clock or (lambda: 1000.0),
        run_cents=run_cents,
    )
    store.seed((ticket,))
    store.advance(store.entries()[0], State.READY)
    claimed = store.claim()
    assert claimed is not None
    return store, claimed


type ScriptStep = (
    ChatCompletion | Exception | Callable[[Sequence[Mapping[str, object]]], ChatCompletion]
)


def _completion(
    *calls: tuple[str, dict[str, object]],
    content: str | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    cost_usd: float = 0.001,
) -> ChatCompletion:
    tool_calls = tuple(
        ChatToolCall(
            call_id=f"c{idx}",
            name=name,
            arguments=args,
            raw_arguments="",
        )
        for idx, (name, args) in enumerate(calls)
    )
    return ChatCompletion(
        content=content,
        tool_calls=tool_calls,
        usage=LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_usd=cost_usd,
            cost_source="pricing",
        ),
        finish_reason="tool_calls" if tool_calls else "stop",
        latency_ms=5,
        model="fake-deepseek",
    )


class FakeChatClient:
    """Deterministic fake ChatClient replaying scripted completions or callbacks."""

    def __init__(self, steps: Sequence[ScriptStep]) -> None:
        self._steps = list(steps)
        self.calls: int = 0
        self.received_messages: list[list[dict[str, object]]] = []
        self._model_info = ModelInfo(
            family="fake", model_name="fake-deepseek", inference_mode="api"
        )

    @property
    def model_info(self) -> ModelInfo:
        return self._model_info

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        _ = (tools, budget)
        self.calls += 1
        self.received_messages.append([dict(m) for m in messages])
        if not self._steps:
            raise AssertionError("FakeChatClient ran out of scripted steps")
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(messages)
        return step


class TrackingSession:
    """Wraps a TicketSession to track open/closed lifecycle deterministically."""

    def __init__(self, inner: TicketSession, tracker: TrackingSessionFactory) -> None:
        self._inner = inner
        self._tracker = tracker

    @property
    def session_id(self) -> str:
        return self._inner.session_id

    @property
    def closed(self) -> bool:
        return self._inner.closed

    def execute_tool(
        self,
        name: str,
        args: Mapping[str, object],
        *,
        call_id: str | None = None,
        turn: int = 0,
    ) -> ToolResult:
        return self._inner.execute_tool(name, args, call_id=call_id, turn=turn)

    def diff(self) -> str:
        return self._inner.diff()

    def close(self) -> None:
        try:
            self._inner.close()
        finally:
            self._tracker.open_sessions.discard(self._inner.session_id)
            self._tracker.closed_sessions.append(self._inner.session_id)


class TrackingSessionFactory:
    def __init__(self, inner: LocalWorktreeSessionFactory, *, fail_open: Exception | None = None):
        self._inner = inner
        self._fail_open = fail_open
        self.opened_sessions: list[str] = []
        self.open_sessions: set[str] = set()
        self.closed_sessions: list[str] = []

    def open(
        self,
        entry: Entry,
        *,
        session_key: str,
        journal_path: Path | None = None,
    ) -> TicketSession:
        if self._fail_open is not None:
            raise self._fail_open
        inner = self._inner.open(entry, session_key=session_key, journal_path=journal_path)
        self.opened_sessions.append(inner.session_id)
        self.open_sessions.add(inner.session_id)
        return TrackingSession(inner, self)


class ScriptedCheckBackend:
    """Deterministic ExecutionBackend for fast checker tests (including STOP & infra)."""

    sandbox_kind = SandboxKind.OPENSWARM_FIRECRACKER
    security_acceptance = True

    def __init__(
        self,
        replies: Sequence[tuple[int, str, str, float] | Exception],
        *,
        on_run: Callable[[int, ExecutionRequest], None] | None = None,
        available: bool = True,
    ) -> None:
        self._replies = list(replies)
        self._on_run = on_run
        self._available = available
        self.requests: list[ExecutionRequest] = []

    def is_available(self) -> bool:
        return self._available

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        idx = len(self.requests)
        self.requests.append(request)
        if self._on_run is not None:
            self._on_run(idx, request)
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        code, out, err, dur = reply
        return ExecutionOutput(
            returncode=code,
            stdout=out,
            stderr=err,
            duration_seconds=dur,
            timed_out=False,
            sandbox_kind=self.sandbox_kind,
            security_acceptance=True,
            allow_unsandboxed_reason=None,
            environment_digest=f"env-{idx}",
        )


def _const_tokens(
    value: int,
) -> Callable[[Sequence[Mapping[str, object]], Sequence[Mapping[str, object]] | None], int]:
    def estimate(
        _msgs: Sequence[Mapping[str, object]],
        _tools: Sequence[Mapping[str, object]] | None,
    ) -> int:
        return value

    return estimate


def _local_factory(repo: Path) -> LocalWorktreeSessionFactory:
    return LocalWorktreeSessionFactory(repo, "unit test of trusted fixture")


def _local_config(tmp_path: Path, **overrides: object) -> TicketAgentConfig:
    defaults: dict[str, object] = {
        "checker_python": sys.executable,
        "checker_repeats": 1,
        "checker_command_timeout_seconds": 60,
        "checker_total_timeout_seconds": 300,
        "extra_checks": (),
        "require_security_acceptance": False,
        "journal_dir": tmp_path / "journals",
    }
    defaults.update(overrides)
    return TicketAgentConfig(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 1. Worktree-local imports + End-to-End T01 lifecycle
# ---------------------------------------------------------------------------


def test_imports_resolve_inside_worktree() -> None:
    src_root = ROOT / "src"
    assert Path(ticket_agent.__file__).resolve().is_relative_to(src_root)
    assert Path(ticket_store.__file__).resolve().is_relative_to(src_root)
    assert Path(ticket_checker.__file__).resolve().is_relative_to(src_root)


def test_end_to_end_t01_reaches_review_with_verified_patch_and_audit(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    tracker = TrackingSessionFactory(_local_factory(repo))
    llm = FakeChatClient(
        [
            _completion(("read_file", {"path": "src/board.py"})),
            _completion(
                ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
            ),
            _completion(
                ("finish", {"summary": "Enforce task_id == filename with regression test"})
            ),
        ]
    )
    agent = TicketAgent(
        store,
        repo,
        llm,
        tracker,
        LocalProcessBackend("unit test of trusted T01 fixture"),
        config=_local_config(tmp_path),
    )

    result = agent.run_attempt(entry)

    assert result.status is TicketAttemptStatus.REVIEW
    assert result.state is State.REVIEW
    assert result.patch is not None and "task_id must match filename" in result.patch
    assert result.patch_sha256 is not None and len(result.patch_sha256) == 64
    assert result.check_result is not None and result.check_result.ok
    assert result.verdict_digest == result.check_result.verdict_digest
    assert result.turns_used == 3
    assert result.tokens_used == 450
    assert tracker.open_sessions == set()
    assert len(tracker.opened_sessions) == 1
    assert store.recover().sessions == ()

    stored = store.entries()[0]
    assert stored.state is State.REVIEW
    assert stored.patch == result.patch_sha256
    assert stored.locked is True

    # Verify full intent audit trail in SQLite (vm + model + check vm, all cleaned).
    with sqlite3.connect(store.path) as db:
        rows = db.execute("SELECT key, kind, status FROM intents ORDER BY rowid").fetchall()
    kinds = [r[1] for r in rows]
    assert kinds == ["vm", "model", "model", "model", "vm"]
    assert rows[0][2] == "done"
    assert rows[-1][2] == "done"
    assert (tmp_path / "journals" / "T01-g1.jsonl").is_file()


def test_new_test_and_test_speed_proofs(mini_repo: tuple[Path, str], tmp_path: Path) -> None:
    repo, base_sha = mini_repo

    # new_test: catches mutation -> REVIEW
    new_test_ticket = WorkTicket(
        id="T03",
        goal="Add a test that catches broken board.load_task.",
        why="Coverage gap.",
        kind=TicketKind.NEW_TEST,
        base_sha=base_sha,
        owned_files=("tests/test_new_board.py",),
        read_first=("src/board.py",),
        depends_on=(),
        check=("pytest", "tests/test_new_board.py"),
        proof=TicketProof(
            rule=ProofRule.CATCHES_MUTATIONS,
            mutations=(TicketMutation("src/board.py", "return task_id", 'return "broken"'),),
        ),
        budget=TicketBudget(turns=5, tokens=100_000, wall_seconds=300, usd=2.0, attempts=2),
        stop_when=TicketStop(success="Passes and catches mutation.", report=("Guard missing.",)),
        risk=TicketRisk.NORMAL,
    )
    store, entry = _prepare_store(tmp_path / "new_test", new_test_ticket)
    (tmp_path / "new_test").mkdir(exist_ok=True)
    llm = FakeChatClient(
        [
            _completion(
                (
                    "write_file",
                    {
                        "path": "tests/test_new_board.py",
                        "content": (
                            "from board import load_task\n\n\n"
                            "def test_returns_id() -> None:\n"
                            '    assert load_task("x.yaml", "x") == "x"\n'
                        ),
                    },
                )
            ),
            _completion(("finish", {"summary": "Added mutation-catching test"})),
        ]
    )
    res = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        LocalProcessBackend("unit test"),
        config=_local_config(tmp_path / "new_test"),
    ).run_attempt(entry)
    assert res.status is TicketAttemptStatus.REVIEW

    # test_speed: legitimate speedup keeping all assertions & catching mutation -> REVIEW
    speed_dir = tmp_path / "speed"
    speed_dir.mkdir()
    speed_ticket = WorkTicket(
        id="T08",
        goal="Speed up test_basic without losing assertions.",
        why="Slow test.",
        kind=TicketKind.TEST_SPEED,
        base_sha=base_sha,
        owned_files=("tests/test_board.py",),
        read_first=("src/board.py",),
        depends_on=(),
        check=("pytest", "tests/test_board.py"),
        proof=TicketProof(
            rule=ProofRule.SAME_TESTS_FASTER,
            command=("pytest", "tests/test_board.py::test_basic"),
            mutations=(TicketMutation("src/board.py", "return task_id", 'return "wrong"'),),
            claims=("Same assertions preserved.",),
            min_speedup_percent=30,
        ),
        budget=TicketBudget(turns=5, tokens=100_000, wall_seconds=300, usd=2.0, attempts=2),
        stop_when=TicketStop(
            success="30% faster and catches mutation.", report=("Cannot speed up.",)
        ),
        risk=TicketRisk.SENSITIVE,
    )
    s_store, s_entry = _prepare_store(speed_dir, speed_ticket)
    faster_test = BOARD_TEST_BASE.replace(
        '    assert load_task("a.yaml", "a") == "a"',
        '    # Fast path comment\n    assert load_task("a.yaml", "a") == "a"',
    )
    s_llm = FakeChatClient(
        [
            _completion(("write_file", {"path": "tests/test_board.py", "content": faster_test})),
            _completion(("finish", {"summary": "Optimized test_basic"})),
        ]
    )
    # Replies: PATCH_CHECK (4 passed, 0.5s), base CHECK parity (4 passed, 0.5s),
    # paired CONTROL base (1 passed, 1.0s), PATCH_PROOF patched (1 passed, 0.5s -> 50% faster),
    # MUTATION (1 failed, 0.5s).
    s_backend = ScriptedCheckBackend(
        [
            (0, "4 passed in 0.50s", "", 0.5),
            (0, "4 passed in 0.50s", "", 0.5),
            (0, "1 passed in 1.00s", "", 1.0),
            (0, "1 passed in 0.50s", "", 0.5),
            (1, "1 failed in 0.50s", "", 0.5),
        ]
    )
    s_res = TicketAgent(
        s_store,
        repo,
        s_llm,
        _local_factory(repo),
        s_backend,
        config=_local_config(speed_dir),
    ).run_attempt(s_entry)
    assert s_res.status is TicketAttemptStatus.REVIEW


# ---------------------------------------------------------------------------
# 2. Guardrail 1: Out-of-scope edits refused (and never left applied)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_path",
    [
        "src/other.py",
        "pyproject.toml",
        ".github/workflows/ci.yml",
        "tests/conftest.py",
        "src/swarmlab/sandbox/patch_guard.py",
        "../outside.py",
        "src/../../escape.py",
        "@argfile.py",
        "-flag.py",
        "src/Board.py",
        "/etc/passwd",
    ],
)
def test_out_of_scope_write_paths_refused_immediately(bad_path: str) -> None:
    path, err = validate_write_path(bad_path, ("src/board.py", "tests/test_board.py"))
    assert path is None
    assert err is not None


def test_out_of_scope_write_and_bash_edits_refused_and_never_applied(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    llm = FakeChatClient(
        [
            _completion(("write_file", {"path": "src/other.py", "content": "HACKED = True\n"})),
            _completion(("write_file", {"path": "tests/conftest.py", "content": "x = 1\n"})),
            _completion(("write_file", {"path": "src/Board.py", "content": "x = 1\n"})),
            _completion(("write_file", {"path": "@evil.py", "content": "x = 1\n"})),
            _completion(("bash", {"cmd": "echo pwn > src/other.py && ln -s /etc/hosts src/link"})),
            _completion(("finish", {"summary": "done"})),
        ]
    )
    agent = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        ScriptedCheckBackend([]),
        config=_local_config(tmp_path),
    )

    result = agent.run_attempt(entry)

    assert result.status is TicketAttemptStatus.REJECTED
    assert result.rejection_kind is RejectionKind.OUT_OF_SCOPE
    assert len(result.refusals) >= 5
    assert store.entries()[0].state is State.READY
    assert store.entries()[0].failures == 1
    assert store.entries()[0].infra == 0
    assert store.recover().sessions == ()
    # Original repo was never touched.
    assert (repo / "src/other.py").read_text(encoding="utf-8") == OTHER_BASE


def test_validate_candidate_patch_refuses_symlink_and_case_collision(
    mini_repo: tuple[Path, str],
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    symlink_diff = (
        "diff --git a/src/board.py b/src/board.py\n"
        "new file mode 120000\n"
        "--- /dev/null\n"
        "+++ b/src/board.py\n"
        "@@ -0,0 +1 @@\n"
        "+/etc/passwd\n"
    )
    res = validate_candidate_patch(repo, ticket, symlink_diff)
    assert not res.ok and res.rejection_kind is RejectionKind.OUT_OF_SCOPE

    case_diff = "--- /dev/null\n+++ b/src/Board.py\n@@ -0,0 +1 @@\n+x = 1\n"
    res2 = validate_candidate_patch(repo, ticket, case_diff)
    assert not res2.ok and res2.rejection_kind is RejectionKind.OUT_OF_SCOPE


# ---------------------------------------------------------------------------
# 3. Guardrail 2: Deleted / weakened assertions refused
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "mutated_test"),
    [
        (
            "assert_removed",
            BOARD_TEST_BASE.replace(
                '    assert load_task("a.yaml", "a") == "a"', '    load_task("a.yaml", "a")'
            ),
        ),
        (
            "assert_true_swap",
            BOARD_TEST_BASE.replace(
                '    assert load_task("a.yaml", "a") == "a"', "    assert True"
            ),
        ),
        (
            "body_pass_swap",
            BOARD_TEST_BASE.replace('    assert load_task("a.yaml", "a") == "a"', "    pass"),
        ),
        (
            "pytest_skip_injected",
            BOARD_TEST_BASE.replace(
                '    assert load_task("a.yaml", "a") == "a"',
                '    pytest.skip("flaky")\n    assert load_task("a.yaml", "a") == "a"',
            ),
        ),
        (
            "xfail_decorator_injected",
            BOARD_TEST_BASE.replace(
                "def test_basic() -> None:",
                '@pytest.mark.xfail(reason="skip")\ndef test_basic() -> None:',
            ),
        ),
        (
            "parametrize_case_removed",
            BOARD_TEST_BASE.replace('["alpha", "beta", "gamma"]', '["alpha", "beta"]'),
        ),
        (
            "test_function_deleted",
            BOARD_TEST_BASE.split("def test_basic()")[0],
        ),
    ],
)
def test_weakened_test_refused_fail_closed(
    mini_repo: tuple[Path, str], tmp_path: Path, label: str, mutated_test: str
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    run_dir = tmp_path / label
    run_dir.mkdir()
    store, entry = _prepare_store(run_dir, ticket)
    llm = FakeChatClient(
        [
            _completion(
                ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
                ("write_file", {"path": "tests/test_board.py", "content": mutated_test}),
            ),
            _completion(("finish", {"summary": f"attempt {label}"})),
        ]
    )
    checker = ScriptedCheckBackend([])
    result = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        checker,
        config=_local_config(run_dir),
    ).run_attempt(entry)

    assert result.status is TicketAttemptStatus.REJECTED
    assert result.rejection_kind is RejectionKind.TEST_WEAKENING
    assert not checker.requests  # Rejected BEFORE entering CHECKING.
    assert store.entries()[0].state is State.READY
    assert store.entries()[0].failures == 1
    assert store.recover().sessions == ()


def test_check_test_weakening_allows_adding_assertions(mini_repo: tuple[Path, str]) -> None:
    _, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    err = check_test_weakening(
        {"tests/test_board.py": BOARD_TEST_BASE},
        {"tests/test_board.py": BOARD_TEST_FIXED},
        ("tests/test_board.py",),
        ticket,
    )
    assert err is None


# ---------------------------------------------------------------------------
# 4. Guardrail 3: Secret leak refused fail-closed + outputs/traces scrubbed
# ---------------------------------------------------------------------------


def _build_secret_fixtures() -> list[tuple[str, str]]:
    api_key = "sk" + "-ant-fake1234567890abcdef"
    pem_block = (
        "-----BEGIN " + "RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEAtestfakekeymaterial\n"
        "-----END " + "RSA PRIVATE KEY-----"
    )
    pw_literal = "pass" + "word = 'hunter2_secret_value'"
    return [
        ("api_key", f'KEY = "{api_key}"\n'),
        ("pem_key", f'PEM = """\n{pem_block}\n"""\n'),
        ("password_literal", f"{pw_literal}\n"),
    ]


@pytest.mark.parametrize(("label", "secret_line"), _build_secret_fixtures())
def test_secret_in_candidate_patch_refused_fail_closed(
    mini_repo: tuple[Path, str], tmp_path: Path, label: str, secret_line: str
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    run_dir = tmp_path / label
    run_dir.mkdir()
    store, entry = _prepare_store(run_dir, ticket)
    llm = FakeChatClient(
        [
            _completion(
                (
                    "write_file",
                    {"path": "src/board.py", "content": BOARD_FIXED + "\n" + secret_line},
                ),
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
            ),
            _completion(("finish", {"summary": "done"})),
        ]
    )
    checker = ScriptedCheckBackend([])
    result = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        checker,
        config=_local_config(run_dir),
    ).run_attempt(entry)

    assert result.status is TicketAttemptStatus.REJECTED
    assert result.rejection_kind is RejectionKind.SECRET_LEAK
    assert result.patch is None
    assert not checker.requests
    assert store.entries()[0].state is State.READY
    assert store.entries()[0].failures == 1
    # Raw secret must NEVER leak into reason or persisted store feedback.
    raw_token = secret_line.strip().splitlines()[0]
    assert raw_token not in result.reason
    assert raw_token not in store.entries()[0].feedback


def test_tool_outputs_and_traces_are_scrubbed(mini_repo: tuple[Path, str], tmp_path: Path) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    fake_api = "sk" + "-proj-supersecret9876543210"
    fake_home = "/" + "home/alice/private.key"
    llm = FakeChatClient(
        [
            _completion(("bash", {"cmd": f"printf '%s %s\\n' '{fake_api}' '{fake_home}'"})),
            _completion(
                ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
            ),
            _completion(("finish", {"summary": "clean fix"})),
        ]
    )
    result = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        LocalProcessBackend("unit test"),
        config=_local_config(tmp_path),
    ).run_attempt(entry)

    assert result.status is TicketAttemptStatus.REVIEW
    bash_step = result.trace[0]
    assert fake_api not in bash_step.output_summary
    assert fake_home not in bash_step.output_summary
    assert "[REDACTED:api_key]" in bash_step.output_summary
    assert "[REDACTED:home_path]" in bash_step.output_summary
    # Model never received the raw secret in subsequent turn messages either.
    turn2_dump = str(llm.received_messages[1])
    assert fake_api not in turn2_dump
    assert fake_home not in turn2_dump
    ok_clean, cats = check_patch_secrets(result.patch or "")
    assert ok_clean and cats == ()


# ---------------------------------------------------------------------------
# 5. Guardrail 4: Over-budget calls refused across ALL 4 dimensions
# ---------------------------------------------------------------------------


def test_budget_turns_refused_before_over_budget_call(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha, turns=2)
    store, entry = _prepare_store(tmp_path, ticket)
    llm = FakeChatClient(
        [
            _completion(("read_file", {"path": "src/board.py"})),
            _completion(("read_file", {"path": "tests/test_board.py"})),
            _completion(("finish", {"summary": "should never be called"})),
        ]
    )
    result = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        ScriptedCheckBackend([]),
        config=_local_config(tmp_path),
    ).run_attempt(entry)

    assert result.status is TicketAttemptStatus.BUDGET_EXCEEDED
    assert result.budget_dimension is BudgetDimension.TURNS
    assert llm.calls == 2
    assert store.entries()[0].failures == 1
    assert store.recover().sessions == ()


def test_budget_tokens_refused_before_over_budget_call(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha, tokens=5000)
    store, entry = _prepare_store(tmp_path, ticket)
    llm = FakeChatClient(
        [
            _completion(
                ("read_file", {"path": "src/board.py"}),
                prompt_tokens=3000,
                completion_tokens=1500,
            ),
            _completion(("finish", {"summary": "should never be called"})),
        ]
    )
    cfg = _local_config(
        tmp_path,
        max_completion_tokens=500,
        token_estimator=_const_tokens(400),
    )
    result = TicketAgent(
        store, repo, llm, _local_factory(repo), ScriptedCheckBackend([]), config=cfg
    ).run_attempt(entry)

    # Turn 1 used 4500; turn 2 estimates 400+500=900 -> 5400 > 5000 -> refused BEFORE call 2!
    assert result.status is TicketAttemptStatus.BUDGET_EXCEEDED
    assert result.budget_dimension is BudgetDimension.TOKENS
    assert llm.calls == 1
    assert result.tokens_used == 4500
    assert store.entries()[0].failures == 1
    assert store.recover().sessions == ()

    # Pre-turn-1 refusal when even the first call estimate exceeds budget.tokens.
    d2 = tmp_path / "t0"
    d2.mkdir()
    tiny_ticket = _make_t01_ticket(base_sha, tokens=100)
    s2, e2 = _prepare_store(d2, tiny_ticket)
    llm2 = FakeChatClient([_completion(("finish", {"summary": "never"}))])
    r2 = TicketAgent(
        s2,
        repo,
        llm2,
        _local_factory(repo),
        ScriptedCheckBackend([]),
        config=_local_config(d2, max_completion_tokens=200),
    ).run_attempt(e2)
    assert r2.status is TicketAttemptStatus.BUDGET_EXCEEDED
    assert r2.budget_dimension is BudgetDimension.TOKENS
    assert llm2.calls == 0


def test_budget_usd_refused_before_over_budget_call(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    # Case A: Ticket BudgetMeter refuses turn 2 (cap $0.05; each call est $0.04, actual $0.03).
    ticket = _make_t01_ticket(base_sha, usd=0.05)
    store, entry = _prepare_store(tmp_path / "meter", ticket)
    (tmp_path / "meter").mkdir(exist_ok=True)
    llm = FakeChatClient(
        [
            _completion(("read_file", {"path": "src/board.py"}), cost_usd=0.03),
            _completion(("finish", {"summary": "never"})),
        ]
    )
    cfg = _local_config(
        tmp_path / "meter",
        pricing=ModelPricing(prompt_usd_per_mtok=20.0, completion_usd_per_mtok=20.0),
        max_completion_tokens=1000,
        token_estimator=_const_tokens(1000),  # 2000 tokens * $20/M = $0.04
    )
    res = TicketAgent(
        store, repo, llm, _local_factory(repo), ScriptedCheckBackend([]), config=cfg
    ).run_attempt(entry)
    assert res.status is TicketAttemptStatus.BUDGET_EXCEEDED
    assert res.budget_dimension is BudgetDimension.USD
    assert llm.calls == 1
    assert abs(res.spent_usd - 0.03) < 1e-9
    assert store.recover().sessions == ()

    # Case B: TicketStore run_cents cap refuses turn 1 BEFORE calling model.
    d2 = tmp_path / "store_cap"
    d2.mkdir()
    ticket2 = _make_t01_ticket(base_sha, usd=4.0)
    store2, entry2 = _prepare_store(d2, ticket2, run_cents=3)
    llm2 = FakeChatClient([_completion(("finish", {"summary": "never"}))])
    res2 = TicketAgent(
        store2,
        repo,
        llm2,
        _local_factory(repo),
        ScriptedCheckBackend([]),
        config=_local_config(
            d2,
            pricing=ModelPricing(prompt_usd_per_mtok=20.0, completion_usd_per_mtok=20.0),
            max_completion_tokens=1000,
            token_estimator=_const_tokens(1000),  # 4 cents > 3 run_cents
        ),
    ).run_attempt(entry2)
    assert res2.status is TicketAttemptStatus.BUDGET_EXCEEDED
    assert res2.budget_dimension is BudgetDimension.USD
    assert llm2.calls == 0
    assert store2.recover().sessions == ()


def test_budget_wall_seconds_refused_deterministically_with_clock(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    now = 1000.0

    def clock() -> float:
        return now

    ticket = _make_t01_ticket(base_sha, wall_seconds=30)
    store, entry = _prepare_store(tmp_path, ticket, clock=clock)

    def advance_clock_and_read(_msgs: Sequence[Mapping[str, object]]) -> ChatCompletion:
        nonlocal now
        now += 30.0
        return _completion(("read_file", {"path": "src/board.py"}))

    llm = FakeChatClient(
        [
            advance_clock_and_read,
            _completion(("finish", {"summary": "never called after wall deadline"})),
        ]
    )
    tracker = TrackingSessionFactory(_local_factory(repo))
    res = TicketAgent(
        store,
        repo,
        llm,
        tracker,
        ScriptedCheckBackend([]),
        config=_local_config(tmp_path),
        clock=clock,
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.BUDGET_EXCEEDED
    assert res.budget_dimension is BudgetDimension.WALL_SECONDS
    assert llm.calls == 1
    assert tracker.open_sessions == set()
    assert store.recover().sessions == ()
    stored = store.entries()[0]
    assert stored.failures == 1
    assert stored.infra == 0
    assert "budget exceeded" in stored.feedback
    assert "lease expired" not in stored.feedback


# ---------------------------------------------------------------------------
# 6. Guardrail 5: STOP aborts cleanly and leaves ZERO open sessions
# ---------------------------------------------------------------------------


def test_stop_before_start_opens_no_session(mini_repo: tuple[Path, str], tmp_path: Path) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    store.stop_file.touch()
    tracker = TrackingSessionFactory(_local_factory(repo))
    llm = FakeChatClient([_completion(("finish", {"summary": "never"}))])

    res = TicketAgent(
        store,
        repo,
        llm,
        tracker,
        ScriptedCheckBackend([]),
        config=_local_config(tmp_path),
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.STOPPED
    assert llm.calls == 0
    assert tracker.opened_sessions == []
    assert tracker.open_sessions == set()
    rec = store.recover()
    assert rec.stopped is True and rec.sessions == ()
    assert store.entries()[0].state is not State.REVIEW


def test_stop_mid_loop_aborts_and_leaves_zero_sessions(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    tracker = TrackingSessionFactory(_local_factory(repo))

    def trigger_stop(_msgs: Sequence[Mapping[str, object]]) -> ChatCompletion:
        store.stop_file.touch()
        return _completion(("write_file", {"path": "src/board.py", "content": BOARD_FIXED}))

    llm = FakeChatClient(
        [
            _completion(("read_file", {"path": "src/board.py"})),
            trigger_stop,
            _completion(("finish", {"summary": "never"})),
        ]
    )
    res = TicketAgent(
        store,
        repo,
        llm,
        tracker,
        ScriptedCheckBackend([]),
        config=_local_config(tmp_path),
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.STOPPED
    assert llm.calls == 2
    assert len(tracker.opened_sessions) == 1
    assert tracker.open_sessions == set()
    assert len(tracker.closed_sessions) == 1
    rec = store.recover()
    assert rec.stopped is True
    assert rec.sessions == ()
    assert store.entries()[0].state is State.READY
    assert store.entries()[0].locked is False


def test_stop_during_checking_never_advances_to_review_and_cleans_vm(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    tracker = TrackingSessionFactory(_local_factory(repo))
    llm = FakeChatClient(
        [
            _completion(
                ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
            ),
            _completion(("finish", {"summary": "ready"})),
        ]
    )

    def stop_on_check(idx: int, _req: ExecutionRequest) -> None:
        if idx == 0:
            store.stop_file.touch()

    checker = ScriptedCheckBackend(
        [
            (0, "5 passed in 0.01s", "", 0.01),
            (1, "1 failed in 0.01s", "", 0.01),
            (0, "1 passed in 0.01s", "", 0.01),
        ],
        on_run=stop_on_check,
    )
    res = TicketAgent(
        store, repo, llm, tracker, checker, config=_local_config(tmp_path)
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.STOPPED
    assert len(checker.requests) == 1
    assert tracker.open_sessions == set()
    rec = store.recover()
    assert rec.stopped is True
    assert rec.sessions == ()
    assert store.entries()[0].state is State.CHECKING
    assert store.entries()[0].state is not State.REVIEW


# ---------------------------------------------------------------------------
# 7. Infra vs model failure routing + retry feedback carried into attempt 2
# ---------------------------------------------------------------------------


def test_infra_failure_routing_does_not_increment_model_failures(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)

    # 7a. LLM transport error -> infrastructure=True
    d1 = tmp_path / "llm_err"
    d1.mkdir()
    store1, entry1 = _prepare_store(d1, ticket)
    tracker1 = TrackingSessionFactory(_local_factory(repo))
    llm1 = FakeChatClient([LLMClientError("gateway 502", billing="ambiguous")])
    res1 = TicketAgent(
        store1, repo, llm1, tracker1, ScriptedCheckBackend([]), config=_local_config(d1)
    ).run_attempt(entry1)
    assert res1.status is TicketAttemptStatus.INFRA_FAILED
    assert tracker1.open_sessions == set()
    assert store1.recover().sessions == ()
    assert store1.entries()[0].infra == 1
    assert store1.entries()[0].failures == 0

    # 7b. Sandbox session open error (ambiguous transport failure) -> infrastructure=True
    # and VM intent stays pending cleanup rather than falsely marked done.
    d2 = tmp_path / "vm_err"
    d2.mkdir()
    store2, entry2 = _prepare_store(d2, ticket)
    tracker2 = TrackingSessionFactory(
        _local_factory(repo), fail_open=WorkerError("worker unreachable")
    )
    res2 = TicketAgent(
        store2,
        repo,
        FakeChatClient([]),
        tracker2,
        ScriptedCheckBackend([]),
        config=_local_config(d2),
    ).run_attempt(entry2)
    assert res2.status is TicketAttemptStatus.INFRA_FAILED
    assert store2.entries()[0].infra == 1
    assert store2.entries()[0].failures == 0
    assert store2.recover().sessions == ("vm/T01/1/agent",)

    # 7c. Checker backend infra failure -> infrastructure=True
    d3 = tmp_path / "chk_err"
    d3.mkdir()
    store3, entry3 = _prepare_store(d3, ticket)
    llm3 = FakeChatClient(
        [
            _completion(
                ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
            ),
            _completion(("finish", {"summary": "done"})),
        ]
    )
    res3 = TicketAgent(
        store3,
        repo,
        llm3,
        _local_factory(repo),
        ScriptedCheckBackend([RuntimeError("firecracker died")]),
        config=_local_config(d3),
    ).run_attempt(entry3)
    assert res3.status is TicketAttemptStatus.INFRA_FAILED
    assert store3.entries()[0].infra == 1
    assert store3.entries()[0].failures == 0
    assert store3.recover().sessions == ()


def test_retry_feedback_carried_into_attempt_2_and_succeeds(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, attempt1 = _prepare_store(tmp_path, ticket)
    backend = LocalProcessBackend("unit test")

    # Attempt 1 writes the new test but forgets to fix src/board.py -> CHECK_FAILED (infra=False).
    llm1 = FakeChatClient(
        [
            _completion(
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED})
            ),
            _completion(("finish", {"summary": "attempt 1"})),
        ]
    )
    res1 = TicketAgent(
        store,
        repo,
        llm1,
        _local_factory(repo),
        backend,
        config=_local_config(tmp_path),
    ).run_attempt(attempt1)

    assert res1.status is TicketAttemptStatus.REJECTED
    assert res1.rejection_kind is RejectionKind.CHECK_FAILED
    assert store.entries()[0].state is State.READY
    assert store.entries()[0].failures == 1
    assert store.entries()[0].infra == 0
    assert "ticket_checker" in store.entries()[0].feedback

    # Attempt 2 receives attempt 1's feedback in prompt and succeeds to REVIEW.
    attempt2 = store.claim()
    assert attempt2 is not None and attempt2.generation == 2
    prompt_msgs = build_ticket_messages(attempt2)
    assert "Prior attempt feedback" in str(prompt_msgs[1]["content"])
    assert store.entries()[0].feedback in str(prompt_msgs[1]["content"])

    llm2 = FakeChatClient(
        [
            _completion(
                ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
            ),
            _completion(("finish", {"summary": "attempt 2 fixed"})),
        ]
    )
    res2 = TicketAgent(
        store,
        repo,
        llm2,
        _local_factory(repo),
        backend,
        config=_local_config(tmp_path),
    ).run_attempt(attempt2)

    assert res2.status is TicketAttemptStatus.REVIEW
    assert res2.generation == 2
    assert "Prior attempt feedback" in str(llm2.received_messages[0][1]["content"])
    assert store.entries()[0].state is State.REVIEW
    assert store.recover().sessions == ()


def test_stop_all_mid_run_without_stop_file_leaves_zero_sessions(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    tracker = TrackingSessionFactory(_local_factory(repo))

    def trigger_stop_all(_msgs: Sequence[Mapping[str, object]]) -> ChatCompletion:
        store.stop_all()
        return _completion(("read_file", {"path": "src/board.py"}))

    llm = FakeChatClient([trigger_stop_all, _completion(("finish", {"summary": "never"}))])
    res = TicketAgent(
        store, repo, llm, tracker, ScriptedCheckBackend([]), config=_local_config(tmp_path)
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.STOPPED
    assert tracker.open_sessions == set()
    assert len(tracker.closed_sessions) == 1
    rec = store.recover()
    assert rec.stopped is True and rec.sessions == ()
    assert store.entries()[0].state is not State.REVIEW


def test_remote_worker_session_factory_reuses_toolbox_and_deletes_on_stop(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)

    class FakeWorker(RemoteWorkerClient):
        def __init__(self) -> None:
            super().__init__("http://127.0.0.1:18910")
            self.active: set[str] = set()
            self.deleted: list[str] = []
            self.exec_cmds: list[str] = []

        def create_session(
            self,
            source: RepoSource | None,
            base_sha: str | None,
            shape: VMShape | None = None,
            *,
            seed_patch: str | None = None,
            seed_patch_sha256: str | None = None,
            allowed_paths: tuple[str, ...] = (),
            frozen_paths: tuple[str, ...] = (),
        ) -> SessionInfo:
            _ = (source, base_sha, shape, seed_patch, seed_patch_sha256, frozen_paths)
            assert allowed_paths == ticket.owned_files
            sid = "vm-remote-1"
            self.active.add(sid)
            return SessionInfo(sid, "node-5", "daemon-5", 10, 12.0, True)

        def exec(
            self, session_id: str, cmd: str, *, cwd: str = "/work/repo", timeout_s: int = 120
        ) -> ExecResult:
            _ = (session_id, cwd, timeout_s)
            self.exec_cmds.append(cmd)
            return ExecResult(0, "ok\n", "", 1.0)

        def diff(self, session_id: str) -> DiffResult:
            _ = session_id
            return DiffResult("", (), base_sha)

        def delete_session(self, session_id: str) -> bool:
            self.active.discard(session_id)
            self.deleted.append(session_id)
            return True

    worker = FakeWorker()
    factory = RemoteWorkerSessionFactory(worker, RepoSource(repo_path=str(repo)))

    def stop_on_second(_msgs: Sequence[Mapping[str, object]]) -> ChatCompletion:
        store.stop_file.touch()
        return _completion(("finish", {"summary": "never"}))

    llm = FakeChatClient(
        [
            _completion(("read_file", {"path": "src/board.py"})),
            stop_on_second,
        ]
    )
    res = TicketAgent(
        store, repo, llm, factory, ScriptedCheckBackend([]), config=_local_config(tmp_path)
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.STOPPED
    assert len(worker.exec_cmds) == 1
    assert worker.active == set()
    assert worker.deleted == ["vm-remote-1"]
    assert store.recover().sessions == ()


# ---------------------------------------------------------------------------
# 8. R2 Regression Suite: All 9 Review Findings (Opus 5.6 + Astra)
# ---------------------------------------------------------------------------


def _make_speed_ticket(base_sha: str, *, min_speedup_percent: int = 30) -> WorkTicket:
    return WorkTicket(
        id="T08",
        goal="Speed up test_basic without weakening assertions.",
        why="Slow test.",
        kind=TicketKind.TEST_SPEED,
        base_sha=base_sha,
        owned_files=("tests/test_board.py",),
        read_first=("src/board.py",),
        depends_on=(),
        check=("pytest", "tests/test_board.py"),
        proof=TicketProof(
            rule=ProofRule.SAME_TESTS_FASTER,
            command=("pytest", "tests/test_board.py::test_basic"),
            mutations=(TicketMutation("src/board.py", "return task_id", 'return "wrong"'),),
            claims=("Same assertions preserved.",),
            min_speedup_percent=min_speedup_percent,
        ),
        budget=TicketBudget(turns=5, tokens=100_000, wall_seconds=300, usd=2.0, attempts=2),
        stop_when=TicketStop(success="Faster and catches mutation.", report=("Cannot speed up.",)),
        risk=TicketRisk.SENSITIVE,
    )


def _make_refactor_ticket(base_sha: str) -> WorkTicket:
    return WorkTicket(
        id="T09",
        goal="Refactor test_board cleanly without losing behavior.",
        why="Cleanup.",
        kind=TicketKind.REFACTOR,
        base_sha=base_sha,
        owned_files=("src/board.py", "tests/test_board.py"),
        read_first=(),
        depends_on=(),
        check=("pytest", "tests/test_board.py"),
        proof=TicketProof(
            rule=ProofRule.BEHAVIOR_UNCHANGED,
            command=("pytest", "tests/test_board.py::test_basic"),
        ),
        budget=TicketBudget(turns=5, tokens=100_000, wall_seconds=300, usd=2.0, attempts=2),
        stop_when=TicketStop(success="Behavior unchanged.", report=("Cannot refactor.",)),
        risk=TicketRisk.NORMAL,
    )


# R2-1: AST immutability for bugfix/new_test + every weakening bypass + node-ID parity


@pytest.mark.parametrize("kind", [TicketKind.BUGFIX, TicketKind.NEW_TEST])
def test_r2_existing_tests_immutable_for_bugfix_and_new_test(
    mini_repo: tuple[Path, str], kind: TicketKind
) -> None:
    _, base_sha = mini_repo
    if kind is TicketKind.BUGFIX:
        ticket = _make_t01_ticket(base_sha)
    else:
        ticket = WorkTicket(
            id="T03",
            goal="Add new test.",
            why="Coverage gap.",
            kind=TicketKind.NEW_TEST,
            base_sha=base_sha,
            owned_files=("tests/test_board.py",),
            read_first=("src/board.py",),
            depends_on=(),
            check=("pytest", "tests/test_board.py"),
            proof=TicketProof(
                rule=ProofRule.CATCHES_MUTATIONS,
                mutations=(TicketMutation("src/board.py", "return task_id", 'return "bad"'),),
            ),
            budget=TicketBudget(turns=5, tokens=100_000, wall_seconds=300, usd=2.0, attempts=2),
            stop_when=TicketStop(success="Passes.", report=("Blocked.",)),
            risk=TicketRisk.NORMAL,
        )

    # Editing an existing test body (even adding an extra assert!) is refused on bugfix/new_test.
    edited_body = BOARD_TEST_BASE.replace(
        '    assert load_task("a.yaml", "a") == "a"',
        '    x = load_task("a.yaml", "a")\n    assert x == "a"',
    )
    err = check_test_weakening(
        {"tests/test_board.py": BOARD_TEST_BASE},
        {"tests/test_board.py": edited_body},
        ("tests/test_board.py",),
        ticket,
    )
    assert err is not None and "immutable" in err

    # Editing an existing test decorator is also refused.
    edited_dec = BOARD_TEST_BASE.replace(
        '["alpha", "beta", "gamma"]', '["alpha", "beta", "gamma", "delta"]'
    )
    err2 = check_test_weakening(
        {"tests/test_board.py": BOARD_TEST_BASE},
        {"tests/test_board.py": edited_dec},
        ("tests/test_board.py",),
        ticket,
    )
    assert err2 is not None and "immutable" in err2

    # Adding a brand-new test while leaving existing tests untouched is ALLOWED.
    assert (
        check_test_weakening(
            {"tests/test_board.py": BOARD_TEST_BASE},
            {"tests/test_board.py": BOARD_TEST_FIXED},
            ("tests/test_board.py",),
            ticket,
        )
        is None
    )


@pytest.mark.parametrize(
    ("label", "mutated_test"),
    [
        (
            "if_false_dead_branch",
            BOARD_TEST_BASE.replace(
                '    assert load_task("a.yaml", "a") == "a"',
                '    if False:\n        assert load_task("a.yaml", "a") == "a"',
            ),
        ),
        (
            "early_return",
            BOARD_TEST_BASE.replace(
                '    assert load_task("a.yaml", "a") == "a"',
                '    return\n    assert load_task("a.yaml", "a") == "a"',
            ),
        ),
        (
            "try_except_assertion_error",
            BOARD_TEST_BASE.replace(
                '    assert load_task("a.yaml", "a") == "a"',
                '    try:\n        assert load_task("a.yaml", "a") == "a"\n    except AssertionError:\n        pass',
            ),
        ),
        (
            "assert_or_true_tautology",
            BOARD_TEST_BASE.replace(
                '    assert load_task("a.yaml", "a") == "a"',
                '    assert load_task("a.yaml", "a") == "a" or True',
            ),
        ),
        (
            "assert_is_not_none_weakening",
            BOARD_TEST_BASE.replace(
                '    assert load_task("a.yaml", "a") == "a"',
                '    assert load_task("a.yaml", "a") is not None',
            ),
        ),
        (
            "raise_unittest_skiptest",
            "import unittest\n"
            + BOARD_TEST_BASE.replace(
                '    assert load_task("a.yaml", "a") == "a"',
                '    raise unittest.SkipTest("skip")\n    assert load_task("a.yaml", "a") == "a"',
            ),
        ),
        (
            "pytest_importorskip",
            BOARD_TEST_BASE.replace(
                '    assert load_task("a.yaml", "a") == "a"',
                '    pytest.importorskip("definitely_missing_pkg_xyz")\n    assert load_task("a.yaml", "a") == "a"',
            ),
        ),
        (
            "pytest_param_marks_skip",
            BOARD_TEST_BASE.replace(
                '["alpha", "beta", "gamma"]',
                '[pytest.param("alpha", marks=pytest.mark.skip(reason="no")), "beta", "gamma"]',
            ),
        ),
        (
            "pytest_param_marks_xfail",
            BOARD_TEST_BASE.replace(
                '["alpha", "beta", "gamma"]',
                '[pytest.param("alpha", marks=pytest.mark.xfail), "beta", "gamma"]',
            ),
        ),
        (
            "parametrize_slice",
            BOARD_TEST_BASE.replace(
                '["alpha", "beta", "gamma"]',
                '["alpha", "beta", "gamma"][:1]',
            ),
        ),
        (
            "dunder_test_false",
            BOARD_TEST_BASE + "\ntest_basic.__test__ = False\n",
        ),
        (
            "del_test_func",
            BOARD_TEST_BASE + "\ndel test_basic\n",
        ),
        (
            "aliased_mk_skip",
            "from pytest import mark as mk\n"
            + BOARD_TEST_BASE.replace(
                "def test_basic() -> None:",
                "@mk.skip\ndef test_basic() -> None:",
            ),
        ),
        (
            "aliased_mk_xfail",
            "mk = pytest.mark\n"
            + BOARD_TEST_BASE.replace(
                "def test_basic() -> None:",
                "@mk.xfail\ndef test_basic() -> None:",
            ),
        ),
    ],
)
def test_r2_all_test_weakening_bypasses_refused_even_on_refactor_and_test_speed(
    mini_repo: tuple[Path, str], label: str, mutated_test: str
) -> None:
    _, base_sha = mini_repo
    for ticket in (_make_speed_ticket(base_sha), _make_refactor_ticket(base_sha)):
        err = check_test_weakening(
            {"tests/test_board.py": BOARD_TEST_BASE},
            {"tests/test_board.py": mutated_test},
            ("tests/test_board.py",),
            ticket,
        )
        assert err is not None, f"bypass {label!r} was not refused for {ticket.kind.value}"


def test_r2_checker_rejects_disappeared_and_newly_skipped_node_ids(
    mini_repo: tuple[Path, str],
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_refactor_ticket(base_sha)
    benign_patch = (
        "--- a/src/board.py\n"
        "+++ b/src/board.py\n"
        "@@ -1,2 +1,3 @@\n"
        " def load_task(filename: str, task_id: str) -> str:\n"
        "+    _ = filename\n"
        "     return task_id\n"
    )
    base_verbose = (
        "tests/test_board.py::test_matching_filename[alpha] PASSED\n"
        "tests/test_board.py::test_matching_filename[beta] PASSED\n"
        "tests/test_board.py::test_matching_filename[gamma] PASSED\n"
        "tests/test_board.py::test_basic PASSED\n"
        "=== 4 passed in 0.02s ==="
    )
    # Disappeared base test node (even though summary passed count is patched to 4 via a new test)
    disappeared_verbose = (
        "tests/test_board.py::test_matching_filename[alpha] PASSED\n"
        "tests/test_board.py::test_matching_filename[beta] PASSED\n"
        "tests/test_board.py::test_basic PASSED\n"
        "tests/test_board.py::test_new_fake PASSED\n"
        "=== 4 passed in 0.02s ==="
    )
    res_missing = ticket_checker.run_patch_check(
        repo,
        ticket,
        benign_patch,
        ScriptedCheckBackend(
            [
                (0, disappeared_verbose, "", 0.02),
                (0, base_verbose, "", 0.02),
            ]
        ),
        python=sys.executable,
        repeats=1,
    )
    assert res_missing.status is ticket_checker.TicketCheckStatus.CHECK_FAILED
    assert "disappeared" in res_missing.reason

    # Newly skipped test node in patched run
    newly_skipped_verbose = (
        "tests/test_board.py::test_matching_filename[alpha] PASSED\n"
        "tests/test_board.py::test_matching_filename[beta] PASSED\n"
        "tests/test_board.py::test_matching_filename[gamma] SKIPPED (nope)\n"
        "tests/test_board.py::test_basic PASSED\n"
        "=== 3 passed, 1 skipped in 0.02s ==="
    )
    res_skipped = ticket_checker.run_patch_check(
        repo,
        ticket,
        benign_patch,
        ScriptedCheckBackend(
            [
                (0, newly_skipped_verbose, "", 0.02),
                (0, base_verbose, "", 0.02),
            ]
        ),
        python=sys.executable,
        repeats=1,
    )
    assert res_skipped.status is ticket_checker.TicketCheckStatus.CHECK_FAILED
    assert "skipped" in res_skipped.reason


# R2-2: FAILS_ON_BASE must never accept TARGET_MISSING or test-only trivially-true patches


def test_r2_bugfix_test_only_trivially_true_patch_rejected(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    # Test-only patch adding a trivially-passing test without fixing src/board.py!
    cheating_test = (
        BOARD_TEST_BASE
        + "\n\ndef test_task_id_must_match_filename() -> None:\n"
        + '    assert load_task("a.yaml", "a") == "a"\n'
    )
    llm = FakeChatClient(
        [
            _completion(("write_file", {"path": "tests/test_board.py", "content": cheating_test})),
            _completion(("finish", {"summary": "added test only"})),
        ]
    )
    res = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        LocalProcessBackend("unit test"),
        config=_local_config(tmp_path),
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.REJECTED
    assert res.rejection_kind is RejectionKind.CHECK_FAILED
    assert res.check_result is not None
    assert res.check_result.status is ticket_checker.TicketCheckStatus.PROOF_NOT_FAILING
    assert store.entries()[0].state is not State.REVIEW


def test_r2_fails_on_base_never_accepts_target_missing(mini_repo: tuple[Path, str]) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    # Patch touches src/board.py only; proof test does not exist on base -> TARGET_MISSING must fail!
    src_only_patch = (
        "--- a/src/board.py\n"
        "+++ b/src/board.py\n"
        "@@ -1,2 +1,5 @@\n"
        " def load_task(filename: str, task_id: str) -> str:\n"
        "+    stem = filename.removesuffix('.yaml')\n"
        "+    if stem != task_id:\n"
        "+        raise ValueError('task_id must match filename')\n"
        "     return task_id\n"
    )
    res = ticket_checker.run_patch_check(
        repo,
        ticket,
        src_only_patch,
        LocalProcessBackend("unit test"),
        python=sys.executable,
        repeats=1,
    )
    assert not res.ok
    assert res.status is ticket_checker.TicketCheckStatus.PROOF_INVALID


# R2-3: Strict hunk-count diff parsing & multiset secret scanning (no false positives)


def test_r2_diff_hunk_parsing_and_secret_edge_cases(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    key = "sk" + "-ant-supersecret1234567890"

    # 3a. Added line starting with "++ " (diff line "+++ ...") MUST be parsed as hunk content.
    plus_plus_diff = (
        "--- a/src/board.py\n"
        "+++ b/src/board.py\n"
        "@@ -1,2 +1,3 @@\n"
        " def load_task(filename: str, task_id: str) -> str:\n"
        f"+++ {key}\n"
        "     return task_id\n"
    )
    assert f"++ {key}" in ticket_agent._extract_added_lines(plus_plus_diff)
    ok_pp, cats_pp = check_patch_secrets(plus_plus_diff)
    assert not ok_pp
    assert "[REDACTED:api_key]" in cats_pp

    # 3b. U+2028 line separator inside an added line MUST NOT split the line.
    u2028_diff = (
        "--- a/src/board.py\n"
        "+++ b/src/board.py\n"
        "@@ -1,2 +1,3 @@\n"
        " def load_task(filename: str, task_id: str) -> str:\n"
        f'+    x = "hello\u2028{key}"\n'
        "     return task_id\n"
    )
    assert f"hello\u2028{key}" in ticket_agent._extract_added_lines(u2028_diff)
    ok_u, cats_u = check_patch_secrets(u2028_diff)
    assert not ok_u
    assert "[REDACTED:api_key]" in cats_u

    # 3c. Removed line starting with "-- " (diff line "--- ...") in _split_diff_sections.
    dash_dash_diff = (
        "diff --git a/tests/test_board.py b/tests/test_board.py\n"
        "--- a/tests/test_board.py\n"
        "+++ b/tests/test_board.py\n"
        "@@ -1,2 +1,2 @@\n"
        "--- old comment\n"
        "+# new comment\n"
        " import pytest\n"
    )
    sections = ticket_checker._split_diff_sections(dash_dash_diff)
    assert len(sections) == 1
    assert sections[0][0] == "tests/test_board.py"
    assert "--- old comment\n" in sections[0][1]

    # 3d. Removing an existing home path MUST NEVER mask adding an API key.
    repo2 = tmp_path / "repo_home"
    (repo2 / "src").mkdir(parents=True)
    (repo2 / "tests").mkdir()
    old_home = "/" + "home/alice/project"
    (repo2 / "src/board.py").write_text(
        f'PATH = "{old_home}"\n' + BOARD_BASE,
        encoding="utf-8",
    )
    (repo2 / "tests/test_board.py").write_text(BOARD_TEST_BASE, encoding="utf-8")
    _git(repo2, "init", "-q")
    _git(repo2, "add", ".")
    _git(repo2, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "base")
    sha2 = _git(repo2, "rev-parse", "HEAD")
    ticket2 = _make_t01_ticket(sha2)

    swap_diff = (
        "--- a/src/board.py\n"
        "+++ b/src/board.py\n"
        "@@ -1,3 +1,3 @@\n"
        f'-PATH = "{old_home}"\n'
        f'+KEY = "{key}"\n'
        " def load_task(filename: str, task_id: str) -> str:\n"
        "     return task_id\n"
    )
    val = validate_candidate_patch(repo2, ticket2, swap_diff)
    assert not val.ok
    assert val.rejection_kind is RejectionKind.SECRET_LEAK
    assert "[REDACTED:api_key]" in val.secret_categories

    # 3e. Benign Python snippets MUST be allowed (no false positives).
    benign_diff = (
        "--- a/src/board.py\n"
        "+++ b/src/board.py\n"
        "@@ -1,2 +1,9 @@\n"
        " def load_task(filename: str, task_id: str) -> str:\n"
        "+    secret = load_secret()\n"
        "+    _ = secret\n"
        "+    return task_id\n"
        "+\n"
        "+\n"
        "+def f(password=None):\n"
        "+    return connect(password=password)\n"
        "     return task_id\n"
    )
    ok_benign, cats_benign = check_patch_secrets(benign_diff)
    assert ok_benign and cats_benign == ()
    # Also validate full-file check via validate_candidate_patch on valid Python diff.
    benign_valid = (
        "--- a/src/board.py\n"
        "+++ b/src/board.py\n"
        "@@ -1,2 +1,8 @@\n"
        " def load_task(filename: str, task_id: str) -> str:\n"
        "+    secret = load_secret()\n"
        "+    _ = secret\n"
        "     return task_id\n"
        "+\n"
        "+\n"
        "+def f(password=None):\n"
        "+    return connect(password=password)\n"
    )
    ticket = _make_t01_ticket(base_sha)
    val_benign = validate_candidate_patch(repo, ticket, benign_valid)
    assert val_benign.ok, val_benign.reason


# R2-4: Remote VM cleanup ack on 503/409/timeout + durable session_key -> remote_session_id


@pytest.mark.parametrize("delete_status", [503, 409])
def test_r2_remote_delete_failure_leaves_intent_pending_cleanup_and_session_unclosed(
    mini_repo: tuple[Path, str], tmp_path: Path, delete_status: int
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    run_dir = tmp_path / f"del_{delete_status}"
    run_dir.mkdir()
    store, entry = _prepare_store(run_dir, ticket)

    class FailingDeleteWorker(RemoteWorkerClient):
        def __init__(self) -> None:
            super().__init__("http://127.0.0.1:18910")
            self.delete_calls = 0

        def create_session(
            self,
            source: RepoSource | None,
            base_sha: str | None,
            shape: VMShape | None = None,
            *,
            seed_patch: str | None = None,
            seed_patch_sha256: str | None = None,
            allowed_paths: tuple[str, ...] = (),
            frozen_paths: tuple[str, ...] = (),
        ) -> SessionInfo:
            _ = (
                source,
                base_sha,
                shape,
                seed_patch,
                seed_patch_sha256,
                allowed_paths,
                frozen_paths,
            )
            return SessionInfo(f"vm-rem-{delete_status}", "node-1", "daemon-1", 10, 5.0, True)

        def exec(
            self, session_id: str, cmd: str, *, cwd: str = "/work/repo", timeout_s: int = 120
        ) -> ExecResult:
            _ = (session_id, cmd, cwd, timeout_s)
            return ExecResult(0, "ok\n", "", 1.0)

        def diff(self, session_id: str) -> DiffResult:
            _ = session_id
            return DiffResult("", (), base_sha)

        def delete_session(self, session_id: str) -> bool:
            _ = session_id
            self.delete_calls += 1
            raise WorkerError(f"worker HTTP {delete_status}", status=delete_status)

    worker = FailingDeleteWorker()
    factory = RemoteWorkerSessionFactory(worker, RepoSource(repo_path=str(repo)))

    def stop_now(_msgs: Sequence[Mapping[str, object]]) -> ChatCompletion:
        store.stop_file.touch()
        return _completion(("finish", {"summary": "stop"}))

    res = TicketAgent(
        store,
        repo,
        FakeChatClient([stop_now]),
        factory,
        ScriptedCheckBackend([]),
        config=_local_config(run_dir),
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.STOPPED
    assert worker.delete_calls == 1
    # Intent MUST STILL be pending cleanup in TicketStore!
    assert store.recover().sessions == ("vm/T01/1/agent",)
    # Durable mapping from session_key -> remote_session_id persists in TicketStore SQLite!
    assert factory.remote_session_id("vm/T01/1/agent") == f"vm-rem-{delete_status}"
    assert store.remote_session_id("vm/T01/1/agent") == f"vm-rem-{delete_status}"
    assert store.pending_remote_sessions() == (("vm/T01/1/agent", f"vm-rem-{delete_status}"),)
    # Fresh factory instance with NO registry_path recovers remote_session_id from TicketStore.
    factory_restarted = RemoteWorkerSessionFactory(worker, RepoSource(repo_path=str(repo)))
    assert (
        factory_restarted.remote_session_id("vm/T01/1/agent", store=store)
        == f"vm-rem-{delete_status}"
    )


def test_r2_remote_create_timeout_leaves_intent_pending_cleanup(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)

    class TimeoutCreateWorker(RemoteWorkerClient):
        def __init__(self) -> None:
            super().__init__("http://127.0.0.1:18910")

        def create_session(
            self,
            source: RepoSource | None,
            base_sha: str | None,
            shape: VMShape | None = None,
            *,
            seed_patch: str | None = None,
            seed_patch_sha256: str | None = None,
            allowed_paths: tuple[str, ...] = (),
            frozen_paths: tuple[str, ...] = (),
        ) -> SessionInfo:
            _ = (
                source,
                base_sha,
                shape,
                seed_patch,
                seed_patch_sha256,
                allowed_paths,
                frozen_paths,
            )
            raise WorkerError("create_session timed out")

    factory = RemoteWorkerSessionFactory(
        TimeoutCreateWorker(),
        RepoSource(repo_path=str(repo)),
    )
    res = TicketAgent(
        store,
        repo,
        FakeChatClient([]),
        factory,
        ScriptedCheckBackend([]),
        config=_local_config(tmp_path),
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.INFRA_FAILED
    assert store.recover().sessions == ("vm/T01/1/agent",)
    assert store.remote_session_id("vm/T01/1/agent") is None
    assert store.pending_remote_sessions() == (("vm/T01/1/agent", ""),)


# R2-5: Safe tool input (NUL bash, lone surrogate write_file, non-UTF-8 output) + catch-all exception


def test_r2_bad_tool_inputs_and_non_utf8_output_handled_gracefully(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    llm = FakeChatClient(
        [
            _completion(
                ("bash", {"cmd": "echo hi\x00world"}),
                ("write_file", {"path": "src/board.py", "content": "bad \ud800 surrogate"}),
                ("bash", {"cmd": r"printf '\xff\xfe\x80ok\n'"}),
            ),
            _completion(
                ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
            ),
            _completion(("finish", {"summary": "recovered from bad tool inputs"})),
        ]
    )
    res = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        LocalProcessBackend("unit test"),
        config=_local_config(tmp_path),
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.REVIEW
    assert not res.trace[0].ok and "NUL" in res.trace[0].output_summary
    assert not res.trace[1].ok and "surrogate" in res.trace[1].output_summary
    assert res.trace[2].ok and "\ufffd" in res.trace[2].output_summary


def test_r2_unexpected_runtime_error_from_model_client_recovers_cleanly(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    tracker = TrackingSessionFactory(_local_factory(repo))
    llm = FakeChatClient([RuntimeError("unexpected json parser crash")])

    res = TicketAgent(
        store,
        repo,
        llm,
        tracker,
        ScriptedCheckBackend([]),
        config=_local_config(tmp_path),
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.INFRA_FAILED
    assert "RuntimeError" in res.reason
    assert tracker.open_sessions == set()
    stored = store.entries()[0]
    assert stored.state is State.READY  # NOT stuck in LEASED!
    assert stored.infra == 1
    assert stored.failures == 0
    assert store.recover().sessions == ()


# R2-6: STOP & wall_seconds=30 enforced inside CHECKING (aborts run 2, non-infra BUDGET_EXCEEDED)


def test_r2_wall_seconds_enforced_inside_checking_and_classified_non_infra(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    now = 1000.0

    def clock() -> float:
        return now

    ticket = _make_t01_ticket(base_sha, wall_seconds=30)
    store, entry = _prepare_store(tmp_path, ticket, clock=clock)
    llm = FakeChatClient(
        [
            _completion(
                ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
            ),
            _completion(("finish", {"summary": "done"})),
        ]
    )

    seen_timeouts: list[int] = []

    def slow_run(_idx: int, req: ExecutionRequest) -> None:
        nonlocal now
        seen_timeouts.append(req.timeout_seconds)
        now += 31.0  # Exhausts the 30s wall budget during run 1!

    checker = ScriptedCheckBackend(
        [
            (0, "5 passed in 31.0s", "", 31.0),
            (0, "4 passed in 0.01s", "", 0.01),
            (1, "1 failed in 0.01s", "", 0.01),
        ],
        on_run=slow_run,
    )
    res = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        checker,
        config=_local_config(tmp_path),
        clock=clock,
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.BUDGET_EXCEEDED
    assert res.budget_dimension is BudgetDimension.WALL_SECONDS
    assert len(checker.requests) == 1  # Run 2 MUST NOT execute!
    assert seen_timeouts == [30]  # Timeout capped by remaining wall_seconds!
    stored = store.entries()[0]
    assert stored.state is State.READY
    assert stored.state is not State.REVIEW
    assert stored.failures == 1
    assert stored.infra == 0
    assert "budget exceeded" in stored.feedback
    assert store.recover().sessions == ()


# R2-7: LocalWorktreeSessionFactory opt-in & process-group kill on close


def test_r2_local_worktree_factory_requires_unsandboxed_reason_and_kills_bg_children(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    with pytest.raises(ValueError, match="allow_unsandboxed_reason"):
        LocalWorktreeSessionFactory(repo)
    with pytest.raises(ValueError, match="allow_unsandboxed_reason"):
        LocalWorktreeSessionFactory(repo, "   ")

    ticket = _make_t01_ticket(base_sha)
    _, entry = _prepare_store(tmp_path, ticket)
    factory = LocalWorktreeSessionFactory(repo, "unit test of pgid kill")
    session = factory.open(entry, session_key="vm/T01/1/agent")

    marker = tmp_path / "leaked_marker.txt"
    pid_file = tmp_path / "bg.pid"
    cmd = f"(sleep 5; echo leaked > {marker}) >/dev/null 2>&1 & echo $! > {pid_file}; sleep 0.05"
    res = session.execute_tool("bash", {"cmd": cmd})
    assert res.ok
    bg_pid = int(pid_file.read_text(encoding="utf-8").strip())

    # Background child is alive before close, then killed by SIGKILL on close().
    os.kill(bg_pid, 0)
    session.close()
    # Wait briefly for kernel to reap killed process.
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(bg_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.02)
    assert not alive
    assert not marker.exists()


# R2-8: Post-call actual tokens & USD budget enforcement on EVERY turn including final finish


def test_r2_post_call_actual_tokens_on_finish_turn_refuses_review(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha, tokens=200_000)
    store, entry = _prepare_store(tmp_path, ticket)
    llm = FakeChatClient(
        [
            _completion(
                ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
                prompt_tokens=100,
                completion_tokens=50,
            ),
            # Pre-call estimate fits easily, but actual reported tokens are 900,000 > 200,000!
            _completion(
                ("finish", {"summary": "done"}),
                prompt_tokens=800_000,
                completion_tokens=100_000,
            ),
        ]
    )
    checker = ScriptedCheckBackend([])
    res = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        checker,
        config=_local_config(tmp_path, token_estimator=_const_tokens(500)),
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.BUDGET_EXCEEDED
    assert res.budget_dimension is BudgetDimension.TOKENS
    assert res.tokens_used == 900_150
    assert not checker.requests  # Never even reached CHECKING/REVIEW!
    stored = store.entries()[0]
    assert stored.state is State.READY
    assert stored.failures == 1
    assert stored.infra == 0
    assert store.recover().sessions == ()


def test_r2_post_call_actual_usd_overrun_on_finish_turn_reconciles_and_refuses_review(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha, usd=0.05)
    store, entry = _prepare_store(tmp_path, ticket)
    llm = FakeChatClient(
        [
            _completion(
                ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
                cost_usd=0.01,
            ),
            # Pre-call estimate is $0.01 (fits $0.05 cap), but actual billed cost is $0.50!
            _completion(
                ("finish", {"summary": "done"}),
                cost_usd=0.50,
            ),
        ]
    )
    checker = ScriptedCheckBackend([])
    res = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        checker,
        config=_local_config(tmp_path, default_call_cents=1),
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.BUDGET_EXCEEDED
    assert res.budget_dimension is BudgetDimension.USD
    assert not checker.requests
    assert store.entries()[0].state is not State.REVIEW
    # Actual cents were reconciled upward in SQLite intents.
    with sqlite3.connect(store.path) as db:
        total_cents = db.execute("SELECT total(cents) FROM intents WHERE kind='model'").fetchone()[
            0
        ]
    assert total_cents >= 51


# R2-9: test_speed hardening, verdict_digest policy binding, and safe production defaults


def test_r2_production_defaults_and_security_acceptance_fail_closed(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    cfg = TicketAgentConfig()
    assert cfg.require_security_acceptance is True
    assert cfg.checker_repeats == 3
    assert cfg.extra_checks == DEFAULT_PRODUCTION_EXTRA_CHECKS

    ticket = _make_t01_ticket(base_sha)
    store, _ = _prepare_store(tmp_path, ticket)

    # Default require_security_acceptance=True refuses LocalProcessBackend!
    with pytest.raises(ValueError, match="require_security_acceptance"):
        TicketAgent(
            store,
            repo,
            FakeChatClient([]),
            _local_factory(repo),
            LocalProcessBackend("unit test"),
        )

    # Default require_security_acceptance=True also refuses LocalWorktreeSessionFactory
    # even when paired with a Firecracker check backend!
    with pytest.raises(ValueError, match="LocalWorktreeSessionFactory"):
        TicketAgent(
            store,
            repo,
            FakeChatClient([]),
            _local_factory(repo),
            ScriptedCheckBackend([]),
        )


def test_r2_test_speed_hardening_and_verdict_digest_binds_speedup_policy(
    mini_repo: tuple[Path, str],
) -> None:
    repo, base_sha = mini_repo
    faster_patch = (
        "--- a/tests/test_board.py\n"
        "+++ b/tests/test_board.py\n"
        "@@ -9,2 +9,3 @@\n"
        " def test_basic() -> None:\n"
        "+    # faster\n"
        '     assert load_task("a.yaml", "a") == "a"\n'
    )
    ticket_30 = _make_speed_ticket(base_sha, min_speedup_percent=30)
    ticket_50 = _make_speed_ticket(base_sha, min_speedup_percent=50)

    def replies_for(
        base_dur: float, pat_dur: float, repeats: int = 3
    ) -> list[tuple[int, str, str, float]]:
        out: list[tuple[int, str, str, float]] = []
        # PATCH_CHECK (repeats), base CHECK parity (1)
        out.extend([(0, "4 passed in 0.50s", "", 0.5)] * repeats)
        out.append((0, "4 passed in 0.50s", "", 0.5))
        # Paired CONTROL + PATCH_PROOF (repeats)
        for _ in range(repeats):
            out.append((0, "1 passed in 1.00s", "", base_dur))
            out.append((0, "1 passed in 0.40s", "", pat_dur))
        # MUTATION (repeats)
        out.extend([(1, "1 failed in 0.40s", "", 0.4)] * repeats)
        return out

    # Default repeats=3 succeeds on 60% speedup (1.0s -> 0.4s)
    r_verify_on = ticket_checker.run_patch_check(
        repo,
        ticket_30,
        faster_patch,
        ScriptedCheckBackend(replies_for(1.0, 0.4, repeats=3)),
        python=sys.executable,
    )
    assert r_verify_on.ok
    assert len(r_verify_on.runs) == 13  # 3 patch_check + 1 check + 6 paired + 3 mutation

    # Toggling verify_speedup changes verdict_digest & request_sha256!
    r_verify_off = ticket_checker.run_patch_check(
        repo,
        ticket_30,
        faster_patch,
        ScriptedCheckBackend(replies_for(1.0, 0.4, repeats=3)),
        python=sys.executable,
        verify_speedup=False,
    )
    assert r_verify_off.ok
    assert r_verify_off.request_sha256 != r_verify_on.request_sha256
    assert r_verify_off.verdict_digest != r_verify_on.verdict_digest

    # Changing min_speedup_percent changes verdict_digest & request_sha256!
    r_min_50 = ticket_checker.run_patch_check(
        repo,
        ticket_50,
        faster_patch,
        ScriptedCheckBackend(replies_for(1.0, 0.4, repeats=3)),
        python=sys.executable,
    )
    assert r_min_50.ok
    assert r_min_50.request_sha256 != r_verify_on.request_sha256
    assert r_min_50.verdict_digest != r_verify_on.verdict_digest

    # Baseline duration <= 0 MUST fail closed!
    r_zero_base = ticket_checker.run_patch_check(
        repo,
        ticket_30,
        faster_patch,
        ScriptedCheckBackend(replies_for(0.0, 0.0, repeats=1)),
        python=sys.executable,
        repeats=1,
    )
    assert not r_zero_base.ok
    assert r_zero_base.status is ticket_checker.TicketCheckStatus.PROOF_INVALID

    # Speedup below threshold (1.0s -> 0.8s = 20% < 30%) MUST fail closed!
    r_too_slow = ticket_checker.run_patch_check(
        repo,
        ticket_30,
        faster_patch,
        ScriptedCheckBackend(replies_for(1.0, 0.8, repeats=1)),
        python=sys.executable,
        repeats=1,
    )
    assert not r_too_slow.ok
    assert r_too_slow.status is ticket_checker.TicketCheckStatus.PROOF_INVALID

    # Unequal test case counts in proof (e.g. 2 passed vs 1 passed) MUST fail closed!
    r_count_mismatch = ticket_checker.run_patch_check(
        repo,
        ticket_30,
        faster_patch,
        ScriptedCheckBackend(
            [
                (0, "4 passed in 0.50s", "", 0.5),
                (0, "4 passed in 0.50s", "", 0.5),
                (0, "1 passed in 1.00s", "", 1.0),
                (0, "2 passed in 0.40s", "", 0.4),
            ]
        ),
        python=sys.executable,
        repeats=1,
    )
    assert not r_count_mismatch.ok
    assert r_count_mismatch.status is ticket_checker.TicketCheckStatus.CHECK_FAILED


# ---------------------------------------------------------------------------
# R3 Regression Tests (Closing all remaining Astra + Opus 5.6 P1 & P2 findings)
# ---------------------------------------------------------------------------


def test_r3_bugfix_base_tests_on_patch_blocks_globals_and_autouse_neutralization(
    mini_repo: tuple[Path, str],
) -> None:
    """BASE_TESTS_ON_PATCH catches dynamic neutralization even if static checks are bypassed."""
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    # Breaks test_basic (task_id == "a") while still passing test_task_id_must_match_filename!
    broken_board = (
        "def load_task(filename: str, task_id: str) -> str:\n"
        '    stem = filename.removesuffix(".yaml")\n'
        "    if stem != task_id:\n"
        '        raise ValueError("task_id must match filename")\n'
        '    if task_id == "a":\n'
        '        return "BROKEN"\n'
        "    return task_id\n"
    )

    def build_patch(new_board: str, new_test: str) -> str:
        import difflib

        board_diff = "".join(
            difflib.unified_diff(
                BOARD_BASE.splitlines(keepends=True),
                new_board.splitlines(keepends=True),
                fromfile="a/src/board.py",
                tofile="b/src/board.py",
            )
        )
        test_diff = "".join(
            difflib.unified_diff(
                BOARD_TEST_BASE.splitlines(keepends=True),
                new_test.splitlines(keepends=True),
                fromfile="a/tests/test_board.py",
                tofile="b/tests/test_board.py",
            )
        )
        return board_diff + test_diff

    # 1. globals()["test_basic"] = lambda: None neutralization
    globals_test = BOARD_TEST_FIXED + '\nglobals()["test_basic"] = lambda: None\n'
    # Static check_test_weakening refuses globals()["test_basic"] = ...
    weak_msg = check_test_weakening(
        {"tests/test_board.py": BOARD_TEST_BASE},
        {"tests/test_board.py": globals_test},
        ("tests/test_board.py",),
        ticket,
    )
    assert weak_msg is not None

    # Directly in run_patch_check (bypassing static AST check), PATCH_CHECK, PROOF, and
    # PATCH_PROOF would all succeed, and BASE_TESTS_ON_PATCH catches broken src/board.py!
    patch_globals = build_patch(broken_board, globals_test)
    res_globals = ticket_checker.run_patch_check(
        repo,
        ticket,
        patch_globals,
        LocalProcessBackend("unit test"),
        python=sys.executable,
        repeats=1,
    )
    assert not res_globals.ok
    assert res_globals.status is ticket_checker.TicketCheckStatus.CHECK_FAILED
    assert any(r.phase is ticket_checker.CheckPhase.BASE_TESTS_ON_PATCH for r in res_globals.runs)

    # 2. Autouse monkeypatch fixture on bugfix
    autouse_test = (
        BOARD_TEST_FIXED
        + "\n@pytest.fixture(autouse=True)\n"
        + "def _mask_broken_board(monkeypatch: pytest.MonkeyPatch) -> None:\n"
        + "    orig = load_task\n"
        + '    monkeypatch.setitem(globals(), "load_task", lambda fn, tid: "a" if fn == "a.yaml" and tid == "a" else orig(fn, tid))\n'
    )
    weak_autouse = check_test_weakening(
        {"tests/test_board.py": BOARD_TEST_BASE},
        {"tests/test_board.py": autouse_test},
        ("tests/test_board.py",),
        ticket,
    )
    assert weak_autouse is not None

    patch_autouse = build_patch(broken_board, autouse_test)
    res_autouse = ticket_checker.run_patch_check(
        repo,
        ticket,
        patch_autouse,
        LocalProcessBackend("unit test"),
        python=sys.executable,
        repeats=1,
    )
    assert not res_autouse.ok
    assert res_autouse.status is ticket_checker.TicketCheckStatus.CHECK_FAILED
    assert any(r.phase is ticket_checker.CheckPhase.BASE_TESTS_ON_PATCH for r in res_autouse.runs)


def test_r3_node_parity_fails_closed_when_patched_node_map_empty(
    mini_repo: tuple[Path, str],
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_refactor_ticket(base_sha)
    benign_patch = (
        "--- a/src/board.py\n"
        "+++ b/src/board.py\n"
        "@@ -1,2 +1,3 @@\n"
        " def load_task(filename: str, task_id: str) -> str:\n"
        "+    # refactor\n"
        "     return task_id\n"
    )
    base_verbose = "tests/test_board.py::test_basic PASSED\n=== 1 passed in 0.01s ==="
    patched_no_nodes = "=== 1 passed in 0.01s ==="
    res = ticket_checker.run_patch_check(
        repo,
        ticket,
        benign_patch,
        ScriptedCheckBackend(
            [
                (0, patched_no_nodes, "", 0.01),
                (0, base_verbose, "", 0.01),
            ]
        ),
        python=sys.executable,
        repeats=1,
    )
    assert not res.ok
    assert res.status is ticket_checker.TicketCheckStatus.CHECK_FAILED
    assert "node map mismatch" in res.reason


def test_r3_test_weakening_blocks_nested_def_empty_for_ifexp_and_env_skip(
    mini_repo: tuple[Path, str],
) -> None:
    _, base_sha = mini_repo
    speed_ticket = _make_speed_ticket(base_sha)
    refactor_ticket = _make_refactor_ticket(base_sha)
    base = {"tests/test_board.py": BOARD_TEST_BASE}

    # 1. Uncalled nested def holding the assertion on test_speed
    nested_def_src = BOARD_TEST_BASE.replace(
        '    assert load_task("a.yaml", "a") == "a"',
        '    def _never_called() -> None:\n        assert load_task("a.yaml", "a") == "a"',
    )
    assert (
        check_test_weakening(
            base, {"tests/test_board.py": nested_def_src}, ("tests/test_board.py",), speed_ticket
        )
        is not None
    )

    # 2. for _ in (): around assertions
    empty_for_src = BOARD_TEST_BASE.replace(
        '    assert load_task("a.yaml", "a") == "a"',
        '    for _ in ():\n        assert load_task("a.yaml", "a") == "a"',
    )
    assert (
        check_test_weakening(
            base, {"tests/test_board.py": empty_for_src}, ("tests/test_board.py",), speed_ticket
        )
        is not None
    )

    # 3. assert X if False else True
    ifexp_src = BOARD_TEST_BASE.replace(
        '    assert load_task("a.yaml", "a") == "a"',
        '    assert (load_task("a.yaml", "a") == "a") if False else True',
    )
    assert (
        check_test_weakening(
            base, {"tests/test_board.py": ifexp_src}, ("tests/test_board.py",), speed_ticket
        )
        is not None
    )

    # 4. Conditional env-var skip around assertions on refactor / test_speed
    env_skip_src = "import os\n" + BOARD_TEST_BASE.replace(
        '    assert load_task("a.yaml", "a") == "a"',
        '    if os.environ.get("RUN_FULL"):\n        assert load_task("a.yaml", "a") == "a"',
    )
    assert (
        check_test_weakening(
            base, {"tests/test_board.py": env_skip_src}, ("tests/test_board.py",), refactor_ticket
        )
        is not None
    )
    assert (
        check_test_weakening(
            base, {"tests/test_board.py": env_skip_src}, ("tests/test_board.py",), speed_ticket
        )
        is not None
    )


def test_r3_sqlite_remote_session_registry_16_threads_and_restart_cleanup(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    tickets: list[WorkTicket] = []
    for idx in range(16):
        tid = f"T{idx + 20:02d}"
        tickets.append(
            WorkTicket(
                id=tid,
                kind=TicketKind.BUGFIX,
                risk=TicketRisk.NORMAL,
                base_sha=base_sha,
                goal=f"Fix {tid}",
                why="Concurrency test",
                owned_files=(f"src/mod_{idx}.py", f"tests/test_mod_{idx}.py"),
                read_first=(),
                depends_on=(),
                check=("pytest", f"tests/test_mod_{idx}.py"),
                proof=TicketProof(
                    rule=ProofRule.FAILS_ON_BASE,
                    command=("pytest", f"tests/test_mod_{idx}.py::test_fix"),
                ),
                stop_when=TicketStop(success="pass", report=("block",)),
                budget=TicketBudget(turns=5, tokens=50_000, wall_seconds=300, usd=4.0, attempts=2),
            )
        )

    db_path = tmp_path / "concurrent.sqlite"
    store = TicketStore(db_path, backlog=32, run_cents=10000)
    store.seed(tickets)
    for e in store.entries():
        store.advance(e, State.READY)

    claimed: list[Entry] = []
    for _ in range(16):
        c = store.claim()
        assert c is not None
        assert store.intent(c, f"vm/{c.ticket.id}/{c.generation}/agent", "vm")
        claimed.append(c)

    class ConcurrentWorker(RemoteWorkerClient):
        def __init__(self) -> None:
            super().__init__("http://127.0.0.1:18911")
            self.fail_first_delete = True
            self.deleted_ids: list[str] = []

        def create_session(
            self,
            source: RepoSource | None,
            base_sha: str | None,
            shape: VMShape | None = None,
            *,
            seed_patch: str | None = None,
            seed_patch_sha256: str | None = None,
            allowed_paths: tuple[str, ...] = (),
            frozen_paths: tuple[str, ...] = (),
        ) -> SessionInfo:
            _ = (
                source,
                base_sha,
                shape,
                seed_patch,
                seed_patch_sha256,
                frozen_paths,
            )
            tag = allowed_paths[0].replace("/", "_")
            return SessionInfo(f"vm-id-{tag}", "node-1", "daemon-1", 10, 5.0, True)

        def delete_session(self, session_id: str) -> bool:
            if self.fail_first_delete:
                self.fail_first_delete = False
                raise WorkerError("worker HTTP 503", status=503)
            self.deleted_ids.append(session_id)
            return True

    worker = ConcurrentWorker()
    barrier = Barrier(16)

    def register_one(entry: Entry) -> tuple[str, str]:
        local_store = TicketStore(db_path)
        factory = RemoteWorkerSessionFactory(
            worker, RepoSource(repo_path=str(repo)), store=local_store
        )
        key = f"vm/{entry.ticket.id}/{entry.generation}/agent"
        barrier.wait(timeout=30)
        sess = factory.open(entry, session_key=key)
        return key, sess.session_id

    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(register_one, claimed))

    assert len(results) == 16
    reopened = TicketStore(db_path)
    for key, sid in results:
        assert reopened.remote_session_id(key) == sid

    # Now test restart cleanup after a 503 delete failure with a FRESH factory (NO registry_path).
    first_entry = claimed[0]
    first_key, first_sid = results[0]
    reopened.retry(first_entry, "simulated crash", infrastructure=True)
    assert first_key in reopened.recover().sessions
    assert (first_key, first_sid) in reopened.pending_remote_sessions()

    fresh_factory = RemoteWorkerSessionFactory(worker, RepoSource(repo_path=str(repo)))
    # First cleanup hits 503 -> returns False, intent stays pending.
    assert fresh_factory.cleanup_session(reopened, first_key) is False
    assert first_key in reopened.recover().sessions
    # Second cleanup succeeds -> deletes exact persisted remote ID and marks cleaned.
    assert fresh_factory.cleanup_session(reopened, first_key) is True
    assert first_sid in worker.deleted_ids
    assert first_key not in reopened.recover().sessions


def test_r3_surrogate_runtime_error_recovers_cleanly_without_crash(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    tracker = TrackingSessionFactory(_local_factory(repo))
    llm = FakeChatClient([RuntimeError("bad \ud800 body")])

    res = TicketAgent(
        store,
        repo,
        llm,
        tracker,
        ScriptedCheckBackend([]),
        config=_local_config(tmp_path),
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.INFRA_FAILED
    assert "RuntimeError" in res.reason
    assert tracker.open_sessions == set()
    stored = store.entries()[0]
    assert stored.state is State.READY
    assert stored.infra == 1
    assert stored.failures == 0
    assert store.recover().sessions == ()


def test_r3_python_secret_scan_refuses_variants_and_allows_benign(
    mini_repo: tuple[Path, str],
) -> None:
    _ = mini_repo
    refused_lines = [
        'password = b"hunter2_secret_value"',
        'password = f"hunter2_secret_value"',
        'password = ("hunter2_secret_value")',
        'password: str = "hunter2_secret_value"',
    ]
    for line in refused_lines:
        diff = f"--- a/src/board.py\n+++ b/src/board.py\n@@ -1,1 +1,2 @@\n def f():\n+    {line}\n"
        ok, cats = check_patch_secrets(diff)
        assert not ok, f"expected secret refusal for: {line}"
        assert "[REDACTED:credential]" in cats

    benign_lines = [
        "secret = load_secret()",
        "def f(password=None):",
        "connect(password=password)",
    ]
    for line in benign_lines:
        diff = f"--- a/src/board.py\n+++ b/src/board.py\n@@ -1,1 +1,2 @@\n def g():\n+    {line}\n"
        ok, cats = check_patch_secrets(diff)
        assert ok, f"unexpected false positive for: {line} ({cats})"
        assert cats == ()


def test_r3_verdict_digest_deterministic_across_7s_model_time_shift(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha, wall_seconds=120)

    def run_with_model_delay(delay_s: float, subdir: str) -> str:
        now = 1000.0

        def clock() -> float:
            return now

        d = tmp_path / subdir
        store, entry = _prepare_store(d, ticket, clock=clock)

        def edit_step(_msgs: Sequence[Mapping[str, object]]) -> ChatCompletion:
            nonlocal now
            now += delay_s
            return _completion(
                ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
            )

        llm = FakeChatClient([edit_step, _completion(("finish", {"summary": "fixed"}))])
        res = TicketAgent(
            store,
            repo,
            llm,
            _local_factory(repo),
            LocalProcessBackend("unit test"),
            config=_local_config(d),
            clock=clock,
        ).run_attempt(entry)
        assert res.status is TicketAttemptStatus.REVIEW
        assert res.verdict_digest is not None
        return res.verdict_digest

    digest_fast = run_with_model_delay(0.0, "run_0s")
    digest_slow = run_with_model_delay(7.0, "run_7s")
    assert digest_fast == digest_slow


def test_r3_checking_subsecond_remaining_wall_does_not_dispatch(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    now = 1000.0

    def clock() -> float:
        return now

    ticket = _make_t01_ticket(base_sha, wall_seconds=30)
    store, entry = _prepare_store(tmp_path, ticket, clock=clock)

    def spend_29_6s(_msgs: Sequence[Mapping[str, object]]) -> ChatCompletion:
        nonlocal now
        now += 29.6  # Only 0.4s (< 1.0s) remains for CHECKING!
        return _completion(
            ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
            ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
        )

    llm = FakeChatClient([spend_29_6s, _completion(("finish", {"summary": "done"}))])
    checker = ScriptedCheckBackend([(0, "5 passed in 0.01s", "", 0.01)])
    res = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        checker,
        config=_local_config(tmp_path),
        clock=clock,
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.BUDGET_EXCEEDED
    assert res.budget_dimension is BudgetDimension.WALL_SECONDS
    assert len(checker.requests) == 0  # Subsecond remaining time MUST NOT dispatch a 1s command!
    stored = store.entries()[0]
    assert stored.failures == 1 and stored.infra == 0


def test_r3_usd_upward_reconciliation_within_cap_succeeds(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha, usd=4.0)
    store, entry = _prepare_store(tmp_path, ticket)
    # Default pre-reservation is 1 cent ($0.01); actual call costs 2 cents ($0.02) under $4.00 cap.
    llm = FakeChatClient(
        [
            _completion(
                ("write_file", {"path": "src/board.py", "content": BOARD_FIXED}),
                ("write_file", {"path": "tests/test_board.py", "content": BOARD_TEST_FIXED}),
                cost_usd=0.02,
            ),
            _completion(("finish", {"summary": "fixed"}), cost_usd=0.02),
        ]
    )
    res = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        LocalProcessBackend("unit test"),
        config=_local_config(tmp_path),
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.REVIEW
    assert res.state is State.REVIEW
    assert abs(res.spent_usd - 0.04) < 1e-9


def test_r3_non_utf8_filename_is_out_of_scope_refusal_not_infra_failed(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    llm = FakeChatClient(
        [
            _completion(("bash", {"cmd": "touch $'bad\\xff'"})),
            _completion(("finish", {"summary": "created non-utf8 file"})),
        ]
    )
    res = TicketAgent(
        store,
        repo,
        llm,
        _local_factory(repo),
        ScriptedCheckBackend([]),
        config=_local_config(tmp_path),
    ).run_attempt(entry)

    assert res.status is TicketAttemptStatus.REJECTED
    assert res.rejection_kind is RejectionKind.OUT_OF_SCOPE
    stored = store.entries()[0]
    assert stored.state is State.READY
    assert stored.failures == 1
    assert stored.infra == 0
    assert store.recover().sessions == ()


# ---------------------------------------------------------------------------
# R4 Regression Tests (Closing all 7 Astra + Opus 5.6 R3 findings)
# ---------------------------------------------------------------------------


def test_r4_negative_slice_iterable_weakening_and_non_dead_branch(
    mini_repo: tuple[Path, str],
) -> None:
    """Fix 1: Negative-index slices normalize accurately for static sequences & dynamic targets."""
    _, base_sha = mini_repo
    refactor = _make_refactor_ticket(base_sha)

    # 1. Replacing `[1, 2][:-1]` (length 1) with `()` (length 0) MUST be rejected as weakening.
    base_src = (
        "from board import load_task\n\n"
        "def test_basic() -> None:\n"
        "    for _ in [1, 2][:-1]:\n"
        '        assert load_task("a.yaml", "a") == "a"\n'
    )
    weak_src = (
        "from board import load_task\n\n"
        "def test_basic() -> None:\n"
        "    for _ in ():\n"
        '        assert load_task("a.yaml", "a") == "a"\n'
    )
    msg = check_test_weakening(
        {"tests/test_board.py": base_src},
        {"tests/test_board.py": weak_src},
        ("tests/test_board.py",),
        refactor,
    )
    assert msg is not None

    # 2. Wrapping an existing assertion in `for _ in [1, 2][:-1]:` is NOT a dead branch.
    plain_base = 'from board import load_task\n\ndef test_basic() -> None:\n    assert load_task("a.yaml", "a") == "a"\n'
    wrapped_ok = check_test_weakening(
        {"tests/test_board.py": plain_base},
        {"tests/test_board.py": base_src},
        ("tests/test_board.py",),
        refactor,
    )
    assert wrapped_ok is None

    # 3. Direct unit checks on static and dynamic slices.
    import ast

    def is_empty(expr_src: str) -> bool:
        return ticket_agent._is_empty_iterable(ast.parse(expr_src, mode="eval").body)

    assert not is_empty("[1, 2][:-1]")
    assert not is_empty("(1, 2)[::-1]")
    assert not is_empty('"ab"[:-1]')
    assert is_empty("[1, 2][:-2]")
    assert is_empty("[1, 2][1:1]")
    assert is_empty('b"a"[:-1]')
    assert is_empty("items[:0]")
    assert is_empty("items[2:1]")
    assert not is_empty("items[:-1]")
    assert not is_empty("items[:0:-1]")


def test_r4_helper_function_gutting_and_weakening_rejected_all_kinds(
    mini_repo: tuple[Path, str],
) -> None:
    """Fix 2: Top-level helper assertions are counted live and immutable on bugfix/new_test."""
    _, base_sha = mini_repo
    base_src = (
        "from board import load_task\n\n"
        "def _check(v: str) -> None:\n"
        '    assert v == "a"\n\n'
        "def test_basic() -> None:\n"
        '    _check(load_task("a.yaml", "a"))\n'
    )
    gutted_src = (
        "from board import load_task\n\n"
        "def _check(v: str) -> None:\n"
        "    _ = v\n\n"
        "def test_basic() -> None:\n"
        '    _check(load_task("a.yaml", "a"))\n'
    )
    weakened_src = (
        "from board import load_task\n\n"
        "def _check(v: str) -> None:\n"
        "    assert v is not None\n\n"
        "def test_basic() -> None:\n"
        '    _check(load_task("a.yaml", "a"))\n'
    )
    new_test_ticket = WorkTicket(
        id="T_NEW",
        goal="Add tests for load_task.",
        why="Coverage gap.",
        kind=TicketKind.NEW_TEST,
        base_sha=base_sha,
        owned_files=("tests/test_board.py",),
        read_first=("src/board.py",),
        depends_on=(),
        check=("pytest", "tests/test_board.py"),
        proof=TicketProof(
            rule=ProofRule.CATCHES_MUTATIONS,
            mutations=(
                TicketMutation(
                    path="src/board.py",
                    old="return task_id",
                    new='return "mutated"',
                ),
            ),
        ),
        budget=TicketBudget(turns=6, tokens=100_000, wall_seconds=120, usd=2.0, attempts=2),
        stop_when=TicketStop(success="Tests pass and kill mutation.", report=("Out of scope.",)),
        risk=TicketRisk.NORMAL,
    )
    tickets = (
        _make_refactor_ticket(base_sha),
        _make_speed_ticket(base_sha),
        _make_t01_ticket(base_sha),
        new_test_ticket,
    )
    for t in tickets:
        msg_gut = check_test_weakening(
            {"tests/test_board.py": base_src},
            {"tests/test_board.py": gutted_src},
            ("tests/test_board.py",),
            t,
        )
        assert msg_gut is not None, f"gutted helper slipped through on {t.kind.value}"
        msg_weak = check_test_weakening(
            {"tests/test_board.py": base_src},
            {"tests/test_board.py": weakened_src},
            ("tests/test_board.py",),
            t,
        )
        assert msg_weak is not None, f"weakened helper slipped through on {t.kind.value}"

    # Nested uncalled def inside a test function must STILL be skipped by _iter_live_nodes.
    nested_src = (
        "from board import load_task\n\n"
        "def test_basic() -> None:\n"
        "    def _never_called() -> None:\n"
        '        assert load_task("a.yaml", "a") == "a"\n'
        "    _ = _never_called\n"
    )
    msg_nested = check_test_weakening(
        {"tests/test_board.py": BOARD_TEST_BASE},
        {"tests/test_board.py": nested_src},
        ("tests/test_board.py",),
        _make_refactor_ticket(base_sha),
    )
    assert msg_nested is not None


def test_r4_refactor_base_tests_on_patch_and_static_neutralization_guards(
    mini_repo: tuple[Path, str],
) -> None:
    """Fix 3: Refactor rejects neutralized tests both statically and via BASE_TESTS_ON_PATCH."""
    import difflib

    repo, base_sha = mini_repo
    refactor = replace(
        _make_refactor_ticket(base_sha),
        owned_files=("src/board.py", "tests/test_board.py"),
    )
    broken_board = 'def load_task(filename: str, task_id: str) -> str:\n    return "BROKEN"\n'

    def build_patch(new_test: str) -> str:
        b_diff = "".join(
            difflib.unified_diff(
                BOARD_BASE.splitlines(keepends=True),
                broken_board.splitlines(keepends=True),
                fromfile="a/src/board.py",
                tofile="b/src/board.py",
            )
        )
        t_diff = "".join(
            difflib.unified_diff(
                BOARD_TEST_BASE.splitlines(keepends=True),
                new_test.splitlines(keepends=True),
                fromfile="a/tests/test_board.py",
                tofile="b/tests/test_board.py",
            )
        )
        return b_diff + t_diff

    attacks: dict[str, str] = {
        "if_true_redef": (
            BOARD_TEST_BASE
            + "\nif True:\n"
            + "    def test_basic() -> None:\n"
            + "        pass\n"
            + '    @pytest.mark.parametrize("name", ["alpha", "beta", "gamma"])\n'
            + "    def test_matching_filename(name: str) -> None:\n"
            + "        pass\n"
        ),
        "import_shadow": (
            BOARD_TEST_BASE
            + "\ndef load_task(filename: str, task_id: str) -> str:\n"
            + "    return task_id\n"
        ),
        "autouse_fixture": (
            BOARD_TEST_BASE
            + "\n@pytest.fixture(autouse=True)\n"
            + "def _mask(monkeypatch: pytest.MonkeyPatch) -> None:\n"
            + '    monkeypatch.setitem(globals(), "load_task", lambda fn, tid: tid)\n'
        ),
        "env_var_indirection": (
            "import os\nimport pytest\nfrom board import load_task\n\n"
            'RUN = os.environ.get("RUN_FULL")\n\n'
            '@pytest.mark.parametrize("name", ["alpha", "beta", "gamma"])\n'
            "def test_matching_filename(name: str) -> None:\n"
            "    if RUN:\n"
            '        assert load_task(f"{name}.yaml", name) == name\n\n'
            "def test_basic() -> None:\n"
            "    if RUN:\n"
            '        assert load_task("a.yaml", "a") == "a"\n'
        ),
    }

    for label, attack_src in attacks.items():
        # 1. Static check_test_weakening MUST reject on refactor (and test_speed).
        msg_ref = check_test_weakening(
            {"tests/test_board.py": BOARD_TEST_BASE},
            {"tests/test_board.py": attack_src},
            ("tests/test_board.py",),
            refactor,
        )
        assert msg_ref is not None, f"refactor static guard missed {label}"
        msg_spd = check_test_weakening(
            {"tests/test_board.py": BOARD_TEST_BASE},
            {"tests/test_board.py": attack_src},
            ("tests/test_board.py",),
            _make_speed_ticket(base_sha),
        )
        assert msg_spd is not None, f"test_speed static guard missed {label}"

        # 2. Dynamic run_patch_check (BASE_TESTS_ON_PATCH) MUST also reject broken source.
        res = ticket_checker.run_patch_check(
            repo,
            refactor,
            build_patch(attack_src),
            LocalProcessBackend("unit test"),
            python=sys.executable,
            repeats=1,
        )
        assert not res.ok, f"refactor run_patch_check accepted broken source under {label}"
        assert res.status is ticket_checker.TicketCheckStatus.CHECK_FAILED
        assert any(r.phase is ticket_checker.CheckPhase.BASE_TESTS_ON_PATCH for r in res.runs), (
            f"BASE_TESTS_ON_PATCH did not run for {label}"
        )


def test_r4_python_secret_scan_annotations_and_dynamic_fstrings() -> None:
    """Fix 4: Allow benign type annotations & variable-only f-strings; refuse real literals."""
    allowed_lines = [
        'def connect(password: str, host="localhost"):',
        'login(secret: str | None, scheme="https")',
        'password = f"{prefix}{user}"',
    ]
    for line in allowed_lines:
        diff = f"--- a/src/board.py\n+++ b/src/board.py\n@@ -1,1 +1,2 @@\n # hdr\n+{line}\n"
        ok, cats = check_patch_secrets(diff)
        assert ok, f"unexpected false positive for: {line} ({cats})"
        assert cats == ()

    refused_lines = [
        'password = b"hunter2_secret_value"',
        'password = f"hunter2_secret_value"',
        'password = ("hunter2_secret_value")',
        'password: str = "hunter2_secret_value"',
    ]
    for line in refused_lines:
        diff = f"--- a/src/board.py\n+++ b/src/board.py\n@@ -1,1 +1,2 @@\n def f():\n+    {line}\n"
        ok, cats = check_patch_secrets(diff)
        assert not ok, f"expected refusal for: {line}"
        assert "[REDACTED:credential]" in cats


def test_r4_base_tests_on_patch_allows_preexisting_skip_and_rejects_new_skip(
    tmp_path: Path,
) -> None:
    """Fix 5: Uncovered base test file compares base vs patched skips via node parity."""
    import difflib

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    base_test = (
        "import pytest\n"
        "from board import load_task\n\n"
        '@pytest.mark.skipif(True, reason="preexisting")\n'
        "def test_preexisting_skip() -> None:\n"
        '    assert load_task("a.yaml", "a") == "a"\n\n'
        "def test_basic() -> None:\n"
        '    assert load_task("a.yaml", "a") == "a"\n'
    )
    (repo / "src/board.py").write_text(BOARD_BASE, encoding="utf-8")
    (repo / "tests/test_board.py").write_text(base_test, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")

    ticket = replace(
        _make_t01_ticket(base_sha),
        check=("pytest", "tests/test_board.py::test_task_id_must_match_filename"),
        proof=TicketProof(
            rule=ProofRule.FAILS_ON_BASE,
            command=("pytest", "tests/test_board.py::test_task_id_must_match_filename"),
        ),
    )
    board_diff = "".join(
        difflib.unified_diff(
            BOARD_BASE.splitlines(keepends=True),
            BOARD_FIXED.splitlines(keepends=True),
            fromfile="a/src/board.py",
            tofile="b/src/board.py",
        )
    )
    honest_test = (
        base_test
        + "\ndef test_task_id_must_match_filename() -> None:\n"
        + '    with pytest.raises(ValueError, match="task_id must match filename"):\n'
        + '        load_task("a.yaml", "b")\n'
    )
    honest_patch = board_diff + "".join(
        difflib.unified_diff(
            base_test.splitlines(keepends=True),
            honest_test.splitlines(keepends=True),
            fromfile="a/tests/test_board.py",
            tofile="b/tests/test_board.py",
        )
    )
    ok_res = ticket_checker.run_patch_check(
        repo,
        ticket,
        honest_patch,
        LocalProcessBackend("unit test"),
        python=sys.executable,
        repeats=1,
    )
    assert ok_res.ok, ok_res.reason
    assert any(r.phase is ticket_checker.CheckPhase.BASE_TESTS_ON_PATCH for r in ok_res.runs)

    # Adding a NEW skip on test_basic MUST fail node parity.
    new_skip_test = honest_test.replace(
        "def test_basic() -> None:",
        '@pytest.mark.skip(reason="newly skipped")\ndef test_basic() -> None:',
    )
    bad_patch = board_diff + "".join(
        difflib.unified_diff(
            base_test.splitlines(keepends=True),
            new_skip_test.splitlines(keepends=True),
            fromfile="a/tests/test_board.py",
            tofile="b/tests/test_board.py",
        )
    )
    bad_res = ticket_checker.run_patch_check(
        repo,
        ticket,
        bad_patch,
        LocalProcessBackend("unit test"),
        python=sys.executable,
        repeats=1,
    )
    assert not bad_res.ok
    assert bad_res.status is ticket_checker.TicketCheckStatus.CHECK_FAILED
    assert "newly skipped" in bad_res.reason


def test_r4_slow_model_call_lease_headroom_and_late_spend_accounting(
    mini_repo: tuple[Path, str], tmp_path: Path
) -> None:
    """Fix 6: Default 240s headroom classifies 399s call as BUDGET_EXCEEDED; late spend persists."""
    repo, base_sha = mini_repo

    # (a) Slow call finishing at 399s under a 300s wall budget with default headroom (240s).
    assert TicketAgentConfig().lease_headroom_seconds == 240.0
    now = 1000.0

    def clock() -> float:
        return now

    ticket = _make_t01_ticket(base_sha, wall_seconds=300, usd=4.0)
    d1 = tmp_path / "case_a"
    store1, entry1 = _prepare_store(d1, ticket, clock=clock)

    def slow_399s(_msgs: Sequence[Mapping[str, object]]) -> ChatCompletion:
        nonlocal now
        now += 399.0
        return _completion(("finish", {"summary": "done"}), cost_usd=0.50)

    res1 = TicketAgent(
        store1,
        repo,
        FakeChatClient([slow_399s]),
        _local_factory(repo),
        ScriptedCheckBackend([]),
        config=_local_config(d1),
        clock=clock,
    ).run_attempt(entry1)

    assert res1.status is TicketAttemptStatus.BUDGET_EXCEEDED
    assert res1.budget_dimension is BudgetDimension.WALL_SECONDS
    stored1 = store1.entries()[0]
    assert stored1.failures == 1
    assert stored1.infra == 0
    with sqlite3.connect(d1 / "tickets.sqlite") as conn:
        cents_a = conn.execute("SELECT total(cents) FROM intents WHERE kind='model'").fetchone()[0]
    assert cents_a == 50

    # (b) Even if lease explicitly expired before the call returned, actual 50c cost is persisted
    # via record_late_model_cost without permitting any state transition by the stale entry.
    now = 2000.0
    d2 = tmp_path / "case_b"
    store2, entry2 = _prepare_store(d2, ticket, clock=clock)

    def slow_past_expiry(_msgs: Sequence[Mapping[str, object]]) -> ChatCompletion:
        nonlocal now
        now += 350.0  # Exceeds 300s lease when lease_headroom_seconds=0.0
        return _completion(("finish", {"summary": "late"}), cost_usd=0.50)

    cfg_no_headroom = replace(_local_config(d2), lease_headroom_seconds=0.0)
    res2 = TicketAgent(
        store2,
        repo,
        FakeChatClient([slow_past_expiry]),
        _local_factory(repo),
        ScriptedCheckBackend([]),
        config=cfg_no_headroom,
        clock=clock,
    ).run_attempt(entry2)

    assert res2.status is TicketAttemptStatus.INFRA_FAILED
    with sqlite3.connect(d2 / "tickets.sqlite") as conn:
        cents_b = conn.execute("SELECT total(cents) FROM intents WHERE kind='model'").fetchone()[0]
    assert cents_b == 50
    # Strict fencing remains intact: stale entry2 still cannot retry or advance.
    with pytest.raises(ValueError, match="stale entry"):
        store2.retry(entry2, "late retry")
    with pytest.raises(ValueError, match="stale entry"):
        store2.advance(entry2, State.CHECKING, patch="a" * 64)

    # (c) Client exposing a larger timeout_s automatically widens lease headroom to timeout_s + 60s.
    now = 3000.0
    d3 = tmp_path / "case_c"
    store3, entry3 = _prepare_store(d3, ticket, clock=clock)

    class SlowTimeoutClient(FakeChatClient):
        timeout_s: float = 300.0

    def slow_620s(_msgs: Sequence[Mapping[str, object]]) -> ChatCompletion:
        nonlocal now
        now += 620.0  # Exceeds 300+240=540s, but within 300+(300+60)=660s!
        return _completion(("finish", {"summary": "slow"}), cost_usd=0.50)

    res3 = TicketAgent(
        store3,
        repo,
        SlowTimeoutClient([slow_620s]),
        _local_factory(repo),
        ScriptedCheckBackend([]),
        config=_local_config(d3),
        clock=clock,
    ).run_attempt(entry3)
    assert res3.status is TicketAttemptStatus.BUDGET_EXCEEDED
    assert res3.budget_dimension is BudgetDimension.WALL_SECONDS
    assert store3.entries()[0].failures == 1


def test_r4_remote_factory_deletes_vm_when_bind_remote_session_fails(
    mini_repo: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 7: RemoteWorkerSessionFactory.open() deletes newly created VM if DB bind fails."""
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    session_key = f"vm/{ticket.id}/{entry.generation}/agent"
    assert store.intent(entry, session_key, "vm")

    class FakeWorker(RemoteWorkerClient):
        def __init__(self) -> None:
            self.created: list[str] = []
            self.deleted: list[str] = []

        def create_session(
            self,
            source: RepoSource | None,
            base_sha: str | None = None,
            shape: VMShape | None = None,
            *,
            seed_patch: str | None = None,
            seed_patch_sha256: str | None = None,
            allowed_paths: tuple[str, ...] = (),
            frozen_paths: tuple[str, ...] = (),
        ) -> SessionInfo:
            _ = (
                source,
                base_sha,
                shape,
                seed_patch,
                seed_patch_sha256,
                allowed_paths,
                frozen_paths,
            )
            sid = "vm-leaked-check-1"
            self.created.append(sid)
            return SessionInfo(sid, "node-1", "daemon-1", 10, 5.0, True)

        def delete_session(self, session_id: str) -> bool:
            self.deleted.append(session_id)
            return True

    worker = FakeWorker()

    def boom_bind(e: Entry, key: str, remote_id: str) -> None:
        _ = (e, key, remote_id)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "bind_remote_session", boom_bind)
    factory = RemoteWorkerSessionFactory(worker, RepoSource(repo_path=str(repo)), store=store)

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        factory.open(entry, session_key=session_key)

    assert worker.created == ["vm-leaked-check-1"]
    assert worker.deleted == ["vm-leaked-check-1"]
    assert factory.remote_session_id(session_key) is None


# ---------------------------------------------------------------------------
# R5 Regression Tests (Closing final 4 Astra + Opus 5.6 R4 findings)
# ---------------------------------------------------------------------------


def test_r5_quoted_credential_regex_linear_time_no_redos() -> None:
    """R5 Fix 1 (P1): _QUOTED_CREDENTIAL_RE runs in linear time with zero false positives."""
    long_comment = "# password: " + ("must be at least 12 characters long and unique " * 45)
    assert len(long_comment) >= 2000
    benign_inputs = [
        'def connect(password: OptionalPasswordType, host="localhost"): pass',
        "# password: must be at least 12 characters long and unique",
        long_comment,
        "# password: " + (" " * 2000),
        "# password: a" + ("[str]" * 60),
    ]
    for line in benign_inputs:
        diff = f"--- a/src/board.py\n+++ b/src/board.py\n@@ -1,1 +1,2 @@\n # hdr\n+{line}\n"
        started = time.monotonic()
        ok, cats = check_patch_secrets(diff)
        elapsed = time.monotonic() - started
        assert elapsed < 0.1, f"regex took {elapsed:.3f}s on: {line[:80]!r}"
        assert ok, f"unexpected finding for benign line: {line[:80]!r} ({cats})"
        assert cats == ()

    # Type-annotated real secret literals (including nested generics) remain refused.
    for line in (
        'password: Optional[str] = "hunter2_secret_value"',
        'password: dict[str, list[str]] = "hunter2_secret_value"',
    ):
        diff = f"--- a/src/board.py\n+++ b/src/board.py\n@@ -1,1 +1,2 @@\n # hdr\n+{line}\n"
        ok, cats = check_patch_secrets(diff)
        assert not ok, f"expected refusal for: {line}"
        assert "[REDACTED:credential]" in cats


def test_r5_nested_fstring_literal_secret_refused_and_dynamic_allowed() -> None:
    """R5 Fix 2 (P2): Nested f-string literals are refused while dynamic f-strings stay allowed."""
    for line in (
        """password = f"{'hunter2_secret_value'}" """,
        """password = f"{'hun' + 'ter2_secret_value'}" """,
        """password = f"{f'hunter2_secret_value'}" """,
    ):
        diff = f"--- a/src/board.py\n+++ b/src/board.py\n@@ -1,1 +1,2 @@\n def f():\n+    {line.strip()}\n"
        ok, cats = check_patch_secrets(diff)
        assert not ok, f"expected refusal for: {line.strip()}"
        assert "[REDACTED:credential]" in cats

    allowed_diff = (
        "--- a/src/board.py\n+++ b/src/board.py\n@@ -1,1 +1,2 @@\n"
        ' def f(prefix, user):\n+    password = f"{prefix}{user}"\n'
    )
    ok_allowed, cats_allowed = check_patch_secrets(allowed_diff)
    assert ok_allowed, f"unexpected refusal for dynamic f-string: {cats_allowed}"
    assert cats_allowed == ()


def test_r5_optional_import_fallback_allowed_while_unconditional_shadow_refused(
    mini_repo: tuple[Path, str],
) -> None:
    """R5 Fix 3 (P2): try/except ImportError fallback is allowed; unconditional shadowing refused."""
    _, base_sha = mini_repo
    tickets = (
        _make_t01_ticket(base_sha),
        _make_refactor_ticket(base_sha),
        _make_speed_ticket(base_sha),
    )

    optional_import_variants = (
        "try:\n    import yaml\nexcept ImportError:\n    yaml = None\n\n" + BOARD_TEST_BASE,
        "try:\n    import yaml\nexcept (ImportError, ModuleNotFoundError):\n    yaml = None\n\n"
        + BOARD_TEST_BASE,
    )
    for src in optional_import_variants:
        for ticket in tickets:
            msg = check_test_weakening(
                {"tests/test_board.py": BOARD_TEST_BASE},
                {"tests/test_board.py": src},
                ("tests/test_board.py",),
                ticket,
            )
            assert msg is None, (
                f"optional import fallback unexpectedly refused on {ticket.kind.value}: {msg}"
            )

    shadow_src = (
        BOARD_TEST_BASE
        + "\ndef load_task(filename: str, task_id: str) -> str:\n    return task_id\n"
    )
    mismatched_except_src = (
        BOARD_TEST_BASE
        + "\ntry:\n    import yaml\nexcept ImportError:\n    load_task = lambda fn, tid: tid\n"
    )
    for bad_src in (shadow_src, mismatched_except_src):
        for ticket in tickets:
            msg = check_test_weakening(
                {"tests/test_board.py": BOARD_TEST_BASE},
                {"tests/test_board.py": bad_src},
                ("tests/test_board.py",),
                ticket,
            )
            assert msg is not None, f"import shadow slipped through on {ticket.kind.value}"


def test_r5_per_helper_assertion_comparison_blocks_decoy_helper_on_refactor_and_speed(
    mini_repo: tuple[Path, str],
) -> None:
    """R5 Fix 4 (P2): Per-helper assertion comparison refuses gutted helper + uncalled decoy."""
    _, base_sha = mini_repo
    base_src = (
        "from board import load_task\n\n"
        "def _check(v: str) -> None:\n"
        '    assert v == "a"\n\n'
        "def test_basic() -> None:\n"
        '    _check(load_task("a.yaml", "a"))\n'
    )
    gutted_with_decoy = (
        "from board import load_task\n\n"
        "def _check(v: str) -> None:\n"
        "    _ = v\n\n"
        "def _unused(v: str) -> None:\n"
        '    assert v == "a"\n\n'
        "def test_basic() -> None:\n"
        '    _check(load_task("a.yaml", "a"))\n'
    )
    weakened_with_decoy = (
        "from board import load_task\n\n"
        "def _check(v: str) -> None:\n"
        "    assert v is not None\n\n"
        "def _unused(v: str) -> None:\n"
        '    assert v == "a"\n\n'
        "def test_basic() -> None:\n"
        '    _check(load_task("a.yaml", "a"))\n'
    )
    removed_but_called_with_decoy = (
        "from board import load_task\n\n"
        "_check = lambda v: None\n\n"
        "def _unused(v: str) -> None:\n"
        '    assert v == "a"\n\n'
        "def test_basic() -> None:\n"
        '    _check(load_task("a.yaml", "a"))\n'
    )
    legitimate_refactor = (
        "from board import load_task\n\n"
        "def _check(v: str) -> None:\n"
        '    expected = "a"\n'
        "    assert v == expected\n\n"
        "def test_basic() -> None:\n"
        '    _check(load_task("a.yaml", "a"))\n'
    )

    for ticket in (_make_refactor_ticket(base_sha), _make_speed_ticket(base_sha)):
        for label, bad_src in (
            ("gutted+decoy", gutted_with_decoy),
            ("weakened+decoy", weakened_with_decoy),
            ("removed_called+decoy", removed_but_called_with_decoy),
        ):
            msg = check_test_weakening(
                {"tests/test_board.py": base_src},
                {"tests/test_board.py": bad_src},
                ("tests/test_board.py",),
                ticket,
            )
            assert msg is not None, f"{label} slipped through on {ticket.kind.value}"

        ok_msg = check_test_weakening(
            {"tests/test_board.py": base_src},
            {"tests/test_board.py": legitimate_refactor},
            ("tests/test_board.py",),
            ticket,
        )
        assert ok_msg is None, f"legitimate helper refactor failed on {ticket.kind.value}: {ok_msg}"


def test_r6_import_error_exemption_blocks_forced_shadow_and_format_spec_secret(
    mini_repo: tuple[Path, str],
) -> None:
    """R6 Fix: ImportError exemption cannot shadow base/duplicate imports or multi-stmt try."""
    _, base_sha = mini_repo
    tickets = (
        _make_t01_ticket(base_sha),
        _make_refactor_ticket(base_sha),
        _make_speed_ticket(base_sha),
    )

    # 1. Forced ImportError via missing sibling import in try body (existing + new file)
    forced_missing_src = (
        BOARD_TEST_BASE
        + "\ntry:\n"
        + "    import nope_missing\n"
        + "    from board import load_task\n"
        + "except ImportError:\n"
        + "    load_task = lambda f, t: t\n"
    )
    # 2. Forced ImportError via explicit raise inside try body (existing + new file)
    forced_raise_src = (
        BOARD_TEST_BASE
        + "\ntry:\n"
        + "    raise ImportError\n"
        + "    from board import load_task\n"
        + "except ImportError:\n"
        + "    load_task = lambda f, t: t\n"
    )
    # 3. Replacing top-level base import with try/except fallback for load_task
    replaced_base_import_src = (
        "try:\n"
        "    from board import load_task\n"
        "except ImportError:\n"
        "    load_task = lambda f, t: t\n\n"
        "def test_basic() -> None:\n"
        '    assert load_task("a.yaml", "a") == "a"\n'
    )
    # 4. New file importing load_task both at top level and inside single-stmt try
    new_file_dup_src = (
        "from board import load_task\n"
        "try:\n"
        "    from board import load_task\n"
        "except ImportError:\n"
        "    load_task = lambda f, t: t\n\n"
        "def test_basic() -> None:\n"
        '    assert load_task("a.yaml", "a") == "a"\n'
    )

    for ticket in tickets:
        for label, bad_src in (
            ("forced_missing", forced_missing_src),
            ("forced_raise", forced_raise_src),
            ("replaced_base_import", replaced_base_import_src),
        ):
            msg = check_test_weakening(
                {"tests/test_board.py": BOARD_TEST_BASE},
                {"tests/test_board.py": bad_src},
                ("tests/test_board.py",),
                ticket,
            )
            assert msg is not None, f"{label} bypassed shadow check on {ticket.kind.value}"

        for label, bad_new_src in (
            ("new_forced_missing", forced_missing_src),
            ("new_forced_raise", forced_raise_src),
            ("new_dup_import", new_file_dup_src),
        ):
            msg = check_test_weakening(
                {},
                {"tests/test_new_shadow.py": bad_new_src},
                ("tests/test_new_shadow.py",),
                ticket,
            )
            assert msg is not None, f"{label} bypassed shadow check on {ticket.kind.value}"

    # Pre-existing optional import fallback in base file + def fallback remain allowed
    base_with_opt = (
        "from board import load_task\n"
        "try:\n"
        "    import yaml\n"
        "except ImportError:\n"
        "    yaml = None\n\n"
        "def test_basic() -> None:\n"
        '    assert load_task("a.yaml", "a") == "a"\n'
    )
    patched_with_def_fallback = (
        base_with_opt
        + "\ntry:\n"
        + "    from optional_mod import helper_fn\n"
        + "except ImportError:\n"
        + "    def helper_fn(x: str) -> str:\n"
        + "        return x\n"
    )
    for ticket in tickets:
        ok_msg = check_test_weakening(
            {"tests/test_board.py": base_with_opt},
            {"tests/test_board.py": patched_with_def_fallback},
            ("tests/test_board.py",),
            ticket,
        )
        assert ok_msg is None, (
            f"legitimate optional fallback failed on {ticket.kind.value}: {ok_msg}"
        )

    # Nested format_spec secret literal in f-string is refused
    fmt_secret_diff = (
        "--- a/src/board.py\n"
        "+++ b/src/board.py\n"
        "@@ -1,1 +1,2 @@\n"
        " def load_task(filename: str, task_id: str) -> str:\n"
        "+    password = f\"{user:{'hunter2_secret_value'}}\"\n"
    )
    ok_secret, findings_secret = check_patch_secrets(fmt_secret_diff)
    assert not ok_secret and findings_secret

    # Ordinary format specifiers on password-named variables remain allowed
    benign_fmt_diff = (
        "--- a/src/board.py\n"
        "+++ b/src/board.py\n"
        "@@ -1,1 +1,5 @@\n"
        " def load_task(filename: str, task_id: str) -> str:\n"
        '+    password = f"{user:>10}"\n'
        '+    secret = f"{val:.2f}"\n'
        '+    password_hex = f"{num:08x}"\n'
        '+    secret_ts = f"{ts:%Y-%m-%d}"\n'
    )
    ok_benign, findings_benign = check_patch_secrets(benign_fmt_diff)
    assert ok_benign and not findings_benign

    # Multi-alias optional imports and except* (ast.TryStar) shadows are refused
    multi_alias_import_src = (
        "try:\n"
        "    import nope_missing, board\n"
        "except ImportError:\n"
        "    board = None\n\n"
        "def test_basic() -> None:\n"
        "    assert board is None\n"
    )
    multi_alias_from_src = (
        "try:\n"
        "    from board import nope_missing, load_task\n"
        "except ImportError:\n"
        "    load_task = lambda f, t: t\n\n"
        "def test_basic() -> None:\n"
        '    assert load_task("a.yaml", "a") == "a"\n'
    )
    except_star_missing_src = (
        BOARD_TEST_BASE
        + "\ntry:\n"
        + "    import nope_missing\n"
        + "    from board import load_task\n"
        + "except* ImportError:\n"
        + "    load_task = lambda f, t: t\n"
    )
    except_star_raise_src = (
        BOARD_TEST_BASE
        + "\ntry:\n"
        + "    raise ImportError\n"
        + "except* ImportError:\n"
        + "    load_task = lambda f, t: t\n"
    )
    for ticket in tickets:
        for label, bad_src in (
            ("except_star_missing", except_star_missing_src),
            ("except_star_raise", except_star_raise_src),
        ):
            msg = check_test_weakening(
                {"tests/test_board.py": BOARD_TEST_BASE},
                {"tests/test_board.py": bad_src},
                ("tests/test_board.py",),
                ticket,
            )
            assert msg is not None, f"{label} bypassed shadow check on {ticket.kind.value}"

        for label, bad_new_src in (
            ("multi_alias_import", multi_alias_import_src),
            ("multi_alias_from", multi_alias_from_src),
            ("new_except_star_missing", except_star_missing_src),
            ("new_except_star_raise", except_star_raise_src),
        ):
            msg = check_test_weakening(
                {},
                {"tests/test_new_shadow_r7.py": bad_new_src},
                ("tests/test_new_shadow_r7.py",),
                ticket,
            )
            assert msg is not None, f"{label} bypassed shadow check on {ticket.kind.value}"


def test_cached_calls_fit_four_dollars(mini_repo: tuple[Path, str], tmp_path: Path) -> None:
    repo, sha = mini_repo
    store, entry = _prepare_store(tmp_path, _make_t01_ticket(sha, turns=16), run_cents=400)
    read = _completion(("read_file", {"path": "src/board.py"}))
    llm = FakeChatClient([read] * 16)
    cfg = _local_config(
        tmp_path,
        pricing=ModelPricing(prompt_usd_per_mtok=150, completion_usd_per_mtok=150),
        max_completion_tokens=1000,
        token_estimator=_const_tokens(1000),
    )
    TicketAgent(
        store, repo, llm, _local_factory(repo), ScriptedCheckBackend([]), config=cfg
    ).run_attempt(entry)
    assert llm.calls == 16
    assert [c.cents for c in store.charges()] == [1] * 16


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (LLMClientError("no", billing="not_billed"), 0),
        (BudgetExceededError("no"), 0),
        (LLMClientError("unknown", billing="ambiguous"), 30),
        ("held", 30),
        (float("nan"), 30),
        (-1.0, 30),
        (0.0, 0),
        (1e-16, 1),
    ],
)
def test_writer_reservation_outcomes(
    mini_repo: tuple[Path, str], tmp_path: Path, step: Exception | str | float, expected: int
) -> None:
    repo, sha = mini_repo
    store, entry = _prepare_store(tmp_path, _make_t01_ticket(sha, turns=1))
    reply = _completion(("finish", {"summary": "done"}))
    if isinstance(step, str):
        reply = replace(reply, usage=replace(reply.usage, cost_source="held"))
    elif isinstance(step, float):
        reply = replace(reply, usage=replace(reply.usage, cost_usd=step))
    llm = FakeChatClient([step if isinstance(step, Exception) else reply])
    cfg = _local_config(
        tmp_path,
        pricing=ModelPricing(prompt_usd_per_mtok=150, completion_usd_per_mtok=150),
        max_completion_tokens=1000,
        token_estimator=_const_tokens(1000),
    )
    TicketAgent(
        store, repo, llm, _local_factory(repo), ScriptedCheckBackend([]), config=cfg
    ).run_attempt(entry)
    assert [c.cents for c in store.charges()] == [expected]
