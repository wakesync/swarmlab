"""Acceptance and unit tests for Ticket Swarm PR 4: TicketAgent runner."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from swarmlab.cluster import ticket_agent, ticket_store
from swarmlab.cluster.ticket_agent import (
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


def _local_config(tmp_path: Path, **overrides: object) -> TicketAgentConfig:
    return TicketAgentConfig(
        checker_python=sys.executable,
        checker_repeats=1,
        checker_command_timeout_seconds=60,
        checker_total_timeout_seconds=300,
        journal_dir=tmp_path / "journals",
        **overrides,  # type: ignore[arg-type]
    )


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
    tracker = TrackingSessionFactory(LocalWorktreeSessionFactory(repo))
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
        LocalWorktreeSessionFactory(repo),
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
    # Replies: PATCH_CHECK (4 passed, 0.5s), CONTROL base (1 passed, 1.0s),
    # PATCH_PROOF patched (1 passed, 0.5s -> 50% faster), MUTATION (1 failed, 0.5s).
    s_backend = ScriptedCheckBackend(
        [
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
        LocalWorktreeSessionFactory(repo),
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
        LocalWorktreeSessionFactory(repo),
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
        LocalWorktreeSessionFactory(repo),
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
        LocalWorktreeSessionFactory(repo),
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
        LocalWorktreeSessionFactory(repo),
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
        LocalWorktreeSessionFactory(repo),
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
        store, repo, llm, LocalWorktreeSessionFactory(repo), ScriptedCheckBackend([]), config=cfg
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
        LocalWorktreeSessionFactory(repo),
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
        store, repo, llm, LocalWorktreeSessionFactory(repo), ScriptedCheckBackend([]), config=cfg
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
        LocalWorktreeSessionFactory(repo),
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
    tracker = TrackingSessionFactory(LocalWorktreeSessionFactory(repo))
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


# ---------------------------------------------------------------------------
# 6. Guardrail 5: STOP aborts cleanly and leaves ZERO open sessions
# ---------------------------------------------------------------------------


def test_stop_before_start_opens_no_session(mini_repo: tuple[Path, str], tmp_path: Path) -> None:
    repo, base_sha = mini_repo
    ticket = _make_t01_ticket(base_sha)
    store, entry = _prepare_store(tmp_path, ticket)
    store.stop_file.touch()
    tracker = TrackingSessionFactory(LocalWorktreeSessionFactory(repo))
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
    tracker = TrackingSessionFactory(LocalWorktreeSessionFactory(repo))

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
    tracker = TrackingSessionFactory(LocalWorktreeSessionFactory(repo))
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
    tracker1 = TrackingSessionFactory(LocalWorktreeSessionFactory(repo))
    llm1 = FakeChatClient([LLMClientError("gateway 502", billing="ambiguous")])
    res1 = TicketAgent(
        store1, repo, llm1, tracker1, ScriptedCheckBackend([]), config=_local_config(d1)
    ).run_attempt(entry1)
    assert res1.status is TicketAttemptStatus.INFRA_FAILED
    assert tracker1.open_sessions == set()
    assert store1.recover().sessions == ()
    assert store1.entries()[0].infra == 1
    assert store1.entries()[0].failures == 0

    # 7b. Sandbox session open error -> infrastructure=True
    d2 = tmp_path / "vm_err"
    d2.mkdir()
    store2, entry2 = _prepare_store(d2, ticket)
    tracker2 = TrackingSessionFactory(
        LocalWorktreeSessionFactory(repo), fail_open=WorkerError("worker unreachable")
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
    assert store2.recover().sessions == ()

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
        LocalWorktreeSessionFactory(repo),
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
        LocalWorktreeSessionFactory(repo),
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
        LocalWorktreeSessionFactory(repo),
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
    tracker = TrackingSessionFactory(LocalWorktreeSessionFactory(repo))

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
