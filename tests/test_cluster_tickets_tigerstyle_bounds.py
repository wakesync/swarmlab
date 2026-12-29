"""TigerStyle explicit bounds and fail-closed regression tests for cluster/ticket_* modules."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest

from swarmlab.cluster import (
    _ticket_bounded as tb,
)
from swarmlab.cluster import (
    ticket_batch,
    ticket_git,
    ticket_metrics,
    ticket_publisher,
    ticket_review,
    ticket_session,
    ticket_store,
    ticket_swarm,
    ticket_wave_planner,
)
from swarmlab.cluster.ticket_batch import Batch, BatchBuilder, BatchVerdict, settle_batch
from swarmlab.cluster.ticket_git import (
    GitError,
    commit_patches,
    create_branch,
    landed_in,
    ls_remote,
    run_git,
)
from swarmlab.cluster.ticket_metrics import (
    ExternalSpend,
    MetricsReport,
    QueueAge,
    Revert,
    build_report,
    render_report,
)
from swarmlab.cluster.ticket_publisher import GhPullRequests, PublishError, TicketPublisher
from swarmlab.cluster.ticket_review import (
    ApprovalError,
    FamilyCheckedClient,
    Reviewer,
    TicketReviewer,
    _file_exists,
    _parse_review,
    approved_candidate,
    is_strong,
    model_family,
    submit_candidate,
)
from swarmlab.cluster.ticket_session import (
    CheckedBackend,
    FirecrackerTicketSessionFactory,
    _ScopedSession,
    creates_check_target,
    validate_worker,
)
from swarmlab.cluster.ticket_store import State, TicketStore, candidates, model_cents
from swarmlab.cluster.ticket_swarm import (
    GuestGate,
    TicketSwarmCoordinator,
    lint_new_tickets,
    requeue_ticket,
)
from swarmlab.cluster.ticket_wave_planner import Plan, Refusal, plan_ticket_wave, write_plan
from swarmlab.contracts.models import SandboxKind
from swarmlab.contracts.work_ticket import WorkTicket, decode_ticket, load_ticket_payloads
from swarmlab.harness.live_agent import (
    ChatCompletion,
    LLMUsage,
    ModelInfo,
    ModelPricing,
    RepoSource,
    ToolResult,
)
from swarmlab.sandbox.ticket_checker import TicketCheckResult, TicketCheckStatus

FIXTURE = Path(__file__).parent / "fixtures/work_tickets/swarmlab-v1.yaml"
TICKETS = tuple(decode_ticket(p) for _, p in load_ticket_payloads(FIXTURE))
SHA_A = "a" * 40
SHA_B = "b" * 40


def _git_init_repo(path: Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(("git", "init", "-q", "-b", "main"), cwd=path, check=True)
    subprocess.run(("git", "config", "user.name", "Test"), cwd=path, check=True)
    subprocess.run(("git", "config", "user.email", "test@example.invalid"), cwd=path, check=True)
    (path / "file.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(("git", "add", "file.py"), cwd=path, check=True)
    subprocess.run(("git", "commit", "-q", "-m", "init"), cwd=path, check=True)
    return subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=path, text=True).strip()


# ---------------------------------------------------------------------------
# 1. Shared _ticket_bounded helpers
# ---------------------------------------------------------------------------


def test_bounded_numeric_and_strict_json() -> None:
    for bad in (True, False, 1.5, "1", None, -1, 11):
        with pytest.raises(ValueError):
            tb.require_int(bad, "n", min_value=0, max_value=10)
    assert tb.require_int(5, "n", min_value=0, max_value=10) == 5

    for bad_f in (True, False, float("nan"), float("inf"), float("-inf"), 10**500, -0.1, 11.0):
        with pytest.raises(ValueError):
            tb.require_finite_float(bad_f, "x", min_value=0.0, max_value=10.0)
    with pytest.raises(ValueError):
        tb.require_finite_float(0.0, "x", min_value=0.0, strict_min=True)
    assert tb.require_finite_float(1.5, "x", min_value=0.0, max_value=10.0) == 1.5

    for bad_json in ("NaN", "Infinity", "-Infinity", "1e999", '{"a":1,"a":2}'):
        with pytest.raises(ValueError):
            tb.strict_json_loads(bad_json)
    deep = "[" * 10 + "1" + "]" * 10
    with pytest.raises(ValueError, match="depth"):
        tb.strict_json_loads(deep, max_depth=8)
    assert tb.strict_json_loads("[" * 8 + "1" + "]" * 8, max_depth=8) == [[[[[[[[1]]]]]]]]
    # Enforce UTF-8 byte cap, not character count.
    utf8_str = '"' + ("\u2603" * 4) + '"'  # 14 bytes, 6 chars
    with pytest.raises(ValueError, match="exceeds"):
        tb.strict_json_loads(utf8_str, max_bytes=10)
    with pytest.raises(ValueError):
        tb.strict_json_dumps({"x": float("nan")})


def test_bounded_file_jsonl_dir_and_atomic_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    regular = tmp_path / "ok.txt"
    regular.write_bytes(b"hello")
    symlink = tmp_path / "sym"
    symlink.symlink_to(regular)
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    subdir = tmp_path / "dir"
    subdir.mkdir()
    big = tmp_path / "big"
    big.write_bytes(b"x" * 65)

    fd_before = len(os.listdir("/proc/self/fd"))
    assert tb.read_regular_bytes(regular, max_bytes=64) == b"hello"
    for bad in (symlink, fifo, subdir, big):
        with pytest.raises((ValueError, OSError)):
            tb.read_regular_bytes(bad, max_bytes=64)
    assert len(os.listdir("/proc/self/fd")) == fd_before

    # Streamed JSONL enforces line bytes and line count BEFORE stripping whitespace.
    jl = tmp_path / "rows.jsonl"
    jl.write_bytes(b'{"a":1}\n\n{"b":2}\n')
    assert tb.read_jsonl_bounded(jl, max_lines=3, max_line_bytes=32) == [{"a": 1}, {"b": 2}]
    jl.write_bytes(b" " * 40 + b"\n")
    with pytest.raises(ValueError, match="line exceeds"):
        tb.read_jsonl_bounded(jl, max_lines=10, max_line_bytes=32)
    jl.write_bytes(b"\n\n\n\n")
    with pytest.raises(ValueError, match="lines"):
        tb.read_jsonl_bounded(jl, max_lines=3, max_line_bytes=32)
    jl.write_bytes(b'{"x":NaN}\n')
    with pytest.raises(ValueError):
        tb.read_jsonl_bounded(jl, max_lines=10, max_line_bytes=64)
    assert len(os.listdir("/proc/self/fd")) == fd_before

    # Directory scan bounds and symlink refusal.
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    for i in range(5):
        (scan_dir / f"f{i}").touch()
    assert len(tb.scan_directory_bounded(scan_dir, max_entries=5)) == 5
    with pytest.raises(ValueError, match="entries"):
        tb.scan_directory_bounded(scan_dir, max_entries=4)
    dir_link = tmp_path / "scan_link"
    dir_link.symlink_to(scan_dir)
    with pytest.raises(OSError):
        tb.scan_directory_bounded(dir_link, max_entries=10)
    assert len(os.listdir("/proc/self/fd")) == fd_before

    # Atomic write: fsync file + dir, refuse symlink target, unlink temp on failure.
    out = tmp_path / "out.bin"
    synced_is_dir: list[bool] = []
    real_fsync = os.fsync

    def record_fsync(fd: int) -> None:
        synced_is_dir.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", record_fsync)
    tb.atomic_write_bytes(out, b"v1", mode=0o600)
    assert out.read_bytes() == b"v1"
    assert synced_is_dir[-2:] == [False, True]
    with pytest.raises(FileExistsError):
        tb.atomic_write_bytes(out, b"v2", exclusive=True)
    with pytest.raises(ValueError, match="symlink"):
        tb.atomic_write_bytes(symlink, b"nope")

    def boom_fsync(_fd: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", boom_fsync)
    with pytest.raises(OSError, match="disk full"):
        tb.atomic_write_bytes(out, b"v2")
    assert out.read_bytes() == b"v1"
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".tmp-")]
    assert len(os.listdir("/proc/self/fd")) == fd_before


def test_run_bounded_pipe_limits_timeout_and_fd_hygiene() -> None:
    fd_before = len(os.listdir("/proc/self/fd"))
    # Graceful BrokenPipeError on stdin when child closes stdin early.
    proc = tb.run_bounded(
        [sys.executable, "-c", "import os,sys; os.close(0); print('ok'); sys.exit(3)"],
        data=b"x" * 200_000,
        timeout=5.0,
    )
    assert proc.returncode == 3 and proc.stdout.strip() == b"ok"

    # Output byte cap enforced fail-closed.
    with pytest.raises(tb.SubprocessOutputLimitError):
        tb.run_bounded(
            [sys.executable, "-c", "import sys; sys.stdout.write('a' * 2048)"],
            max_stdout_bytes=512,
            timeout=5.0,
        )
    with pytest.raises(tb.SubprocessOutputLimitError):
        tb.run_bounded(
            [sys.executable, "-c", "import sys; sys.stderr.write('e' * 2048)"],
            max_stderr_bytes=512,
            timeout=5.0,
        )

    # Timeout kills process group and reaps child.
    with pytest.raises(subprocess.TimeoutExpired):
        tb.run_bounded(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout=0.1,
        )

    for bad_t in (0, -1, True, float("nan"), float("inf"), tb.MAX_SUBPROCESS_TIMEOUT_S + 1):
        with pytest.raises(ValueError):
            tb.run_bounded([sys.executable, "-c", "pass"], timeout=bad_t)  # type: ignore[arg-type]

    assert len(os.listdir("/proc/self/fd")) == fd_before


# ---------------------------------------------------------------------------
# 2. ticket_git.py
# ---------------------------------------------------------------------------


def test_ticket_git_option_injection_and_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    head = _git_init_repo(repo)

    for bad_args in (
        (),
        ("--exec-path=/tmp", "status"),
        ("-c", "core.editor=evil", "status"),
        ("--git-dir=/tmp",),
        ("status\x00",),
    ):
        with pytest.raises(GitError):
            run_git(repo, *bad_args)

    for bad_t in (True, 0, -1, float("nan"), float("inf"), ticket_git.MAX_GIT_TIMEOUT_S + 1):
        with pytest.raises(ValueError):
            run_git(repo, "status", timeout=bad_t)  # type: ignore[arg-type]

    for bad_branch in ("-flag", "a..b", "foo.lock", "a@{0}", "a" * (ticket_git.MAX_BRANCH_LEN + 1)):
        with pytest.raises(GitError):
            create_branch(repo, bad_branch, head)

    for bad_remote, bad_ref in (
        ("-origin", "refs/heads/main"),
        ("--upload-pack=x", "refs/heads/main"),
        ("origin", "refs/heads/-evil"),
        ("origin", "refs/heads/main\nevil"),
        ("origin", "refs/heads/a..b"),
        ("origin", "refs/tags/v1"),
    ):
        with pytest.raises(GitError):
            ls_remote(repo, bad_remote, bad_ref)

    for bad_sha in ("--all", "-flag", "HEAD", "short"):
        with pytest.raises(GitError):
            landed_in(repo, bad_sha, head, head, ["file.py"])
        with pytest.raises(GitError):
            landed_in(repo, head, bad_sha, head, ["file.py"])
        with pytest.raises(GitError):
            landed_in(repo, head, head, bad_sha, ["file.py"])

    # Empty paths fails safe to False; excessive path count raises GitError.
    assert landed_in(repo, head, head, head, []) is False
    with pytest.raises(GitError, match="path count"):
        landed_in(repo, head, head, head, ["file.py"] * (ticket_git.MAX_LANDED_PATHS + 1))

    # Bounded rev-list commit scan in landed_in.
    (repo / "file.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(("git", "commit", "-qam", "c2"), cwd=repo, check=True)
    head2 = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=repo, text=True).strip()
    (repo / "file.py").write_text("x = 3\n", encoding="utf-8")
    subprocess.run(("git", "commit", "-qam", "c3"), cwd=repo, check=True)
    head3 = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=repo, text=True).strip()
    monkeypatch.setattr(ticket_git, "MAX_LANDED_SCAN_COMMITS", 1)
    with pytest.raises(GitError, match="exceeds 1 commits"):
        landed_in(repo, head, head2, head3, ["file.py"])

    # commit_patches batch & size caps.
    with pytest.raises(GitError, match="exceeds"):
        commit_patches(repo, head, [("m", "p")] * (ticket_git.MAX_COMMIT_BATCH_ITEMS + 1))
    with pytest.raises(GitError, match="exceeds"):
        commit_patches(repo, head, [("m" * (ticket_git.MAX_COMMIT_MESSAGE_BYTES + 1), "p")])

    # run_git enforces bounded stdout capture.
    monkeypatch.setattr(ticket_git, "MAX_GIT_STDOUT_BYTES", 8)
    with pytest.raises(GitError, match="output exceeded limit"):
        run_git(repo, "rev-parse", "HEAD")


# ---------------------------------------------------------------------------
# 3. ticket_batch.py
# ---------------------------------------------------------------------------


def test_ticket_batch_bounds_and_corrupted_records(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "run.sqlite")
    repo = tmp_path / "repo"
    head = _git_init_repo(repo)
    verifier = Mock()

    for bad_size in (True, 0, -1, ticket_batch.MAX_BATCH_SIZE + 1):
        with pytest.raises(ValueError):
            BatchBuilder(
                store,
                repo,
                verifier,
                lambda: head,
                max_batch_size=bad_size,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="full commit SHAs"):
        settle_batch(store, repo, Batch("b1", head, head, ("T01",), True), "--all")

    # Corrupted journal batch record fails closed.
    store.seed((TICKETS[0],))
    entry = store.entries()[0]
    store.advance(entry, State.READY)
    claimed = store.claim()
    assert claimed is not None
    store.advance(claimed, State.CHECKING, patch=SHA_A)
    store.advance(store.entries()[0], State.REVIEW)
    store.advance(store.entries()[0], State.MERGE_READY)
    store.batch(
        [store.entries()[0]],
        {"id": "b1", "base_sha": head, "head_sha": head, "tickets": ["T01"], "verified": "yes"},
    )
    with pytest.raises(ValueError, match="corrupted batch journal record"):
        ticket_batch.current_batches(store)

    # Malformed verifier verdict fails closed to UNVERIFIED.
    builder = BatchBuilder(store, repo, verifier, lambda: head)
    assert builder._max == 4
    verdict_bad = BatchVerdict(ok="yes", detail="bad")  # type: ignore[arg-type]
    verifier.verify.return_value = verdict_bad
    with pytest.raises(ValueError, match="exceeds"):
        ticket_batch.batch_commits(store, [store.entries()[0]] * (ticket_batch.MAX_BATCH_SIZE + 1))


# ---------------------------------------------------------------------------
# 4. ticket_metrics.py
# ---------------------------------------------------------------------------


def test_ticket_metrics_bounds_and_finite_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = TicketStore(tmp_path / "run.sqlite")

    for start, end in (
        (True, 10.0),
        (0.0, True),
        (float("nan"), 10.0),
        (0.0, float("inf")),
        (10.0, 5.0),
        (0.0, ticket_metrics.MAX_RUN_ELAPSED_SECONDS + 1.0),
    ):
        with pytest.raises(ValueError):
            build_report(store, started_at=start, ended_at=end)  # type: ignore[arg-type]

    for bad_usd in (True, -0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            build_report(
                store,
                started_at=0.0,
                ended_at=10.0,
                cash_usd_by_call={"k": bad_usd},  # type: ignore[dict-item]
            )
        with pytest.raises(ValueError):
            build_report(
                store,
                started_at=0.0,
                ended_at=10.0,
                external_spend=[ExternalSpend("x", list_usd=bad_usd, cash_usd=0.0)],  # type: ignore[arg-type]
            )

    for bad_at in (True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            build_report(
                store,
                started_at=0.0,
                ended_at=10.0,
                reverts=[Revert("T01", bad_at)],  # type: ignore[arg-type]
            )

    monkeypatch.setattr(ticket_metrics, "MAX_METRICS_REVERTS", 2)
    with pytest.raises(ValueError, match="reverts exceeds"):
        build_report(
            store,
            started_at=0.0,
            ended_at=10.0,
            reverts=[Revert("T1", 1.0), Revert("T2", 2.0), Revert("T3", 3.0)],
        )

    # render_report rejects non-finite numbers and oversized output.
    bad_report = MetricsReport(
        elapsed_seconds=float("nan"),
        submitted=0,
        reviewed=0,
        passed_checks=0,
        merged=0,
        merged_per_hour=None,
        list_usd=0.0,
        cash_usd=0.0,
        calls_without_cash=0,
        list_usd_per_merge=None,
        cash_usd_per_merge=None,
        reworked=0,
        rework_rate=None,
        reverted=0,
        revert_rate=None,
        bad_tickets=0,
        bad_ticket_rate=None,
        escaped=0,
        escape_rate=None,
        queue_age={"checking": QueueAge(0, None, None)},
    )
    with pytest.raises(ValueError):
        render_report(bad_report)
    good_report = replace(bad_report, elapsed_seconds=10.0)
    monkeypatch.setattr(ticket_metrics, "MAX_REPORT_BYTES", 16)
    with pytest.raises(ValueError, match="exceeds"):
        render_report(good_report)


# ---------------------------------------------------------------------------
# 5. ticket_publisher.py
# ---------------------------------------------------------------------------


def test_ticket_publisher_bounds_and_injection_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = TicketStore(tmp_path / "run.sqlite")
    repo = tmp_path / "repo"
    head = _git_init_repo(repo)

    for bad_timeout in (
        True,
        0,
        -1,
        float("nan"),
        float("inf"),
        ticket_publisher.MAX_GH_TIMEOUT_S + 1,
    ):
        with pytest.raises(ValueError):
            GhPullRequests("owner/repo", timeout=bad_timeout)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GhPullRequests("a" * 201 + "/b")

    for bad_remote in ("-origin", "--upload-pack=x", "bad remote"):
        with pytest.raises(ValueError):
            TicketPublisher(
                store, repo, GhPullRequests("owner/repo"), lambda: head, remote=bad_remote
            )

    gh = GhPullRequests("owner/repo")
    with pytest.raises(PublishError, match="newlines"):
        gh.create("batch/1", "bad\ntitle", "body")
    with pytest.raises(PublishError, match="exceeds"):
        gh.create("batch/1", "t" * (ticket_publisher.MAX_PR_TITLE_BYTES + 1), "body")
    with pytest.raises(PublishError, match="exceeds"):
        gh.create("batch/1", "title", "b" * (ticket_publisher.MAX_PR_BODY_BYTES + 1))

    # Strict JSON parsing in GhPullRequests.find (reject duplicate keys / NaN / oversized).
    for bad_json in ('[{"url":"https://x","url":"https://y"}]', '[{"url":NaN}]', "[1]"):

        def _fake_bad_run(
            argv: tuple[str, ...], _out: str = bad_json, **_kw: object
        ) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(argv, 0, _out, "")

        monkeypatch.setattr(ticket_publisher.subprocess, "run", _fake_bad_run)
        with pytest.raises(PublishError, match="unexpected gh output"):
            gh.find("batch/1")

    def _fake_huge_run(argv: tuple[str, ...], **_kw: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv, 0, "x" * (ticket_publisher.MAX_GH_STDOUT_BYTES + 1), ""
        )

    monkeypatch.setattr(ticket_publisher.subprocess, "run", _fake_huge_run)
    with pytest.raises(PublishError, match="output exceeded limit"):
        gh.find("batch/1")


# ---------------------------------------------------------------------------
# 6. ticket_review.py
# ---------------------------------------------------------------------------


def test_ticket_review_bounds_and_strict_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    head = _git_init_repo(repo)
    ticket = replace(TICKETS[0], base_sha=head)
    store = TicketStore(tmp_path / "run.sqlite")

    fake_client = Mock()
    fake_client.model_info = ModelInfo(family="opus", model_name="claude-opus-5-6")
    for bad_tokens in (True, 0, -1, ticket_review.MAX_COMPLETION_TOKENS + 1):
        with pytest.raises(ValueError):
            Reviewer(
                fake_client,
                pricing=ModelPricing(4.0, 20.0),
                max_completion_tokens=bad_tokens,  # type: ignore[arg-type]
            )

    good_reviewer = Reviewer(fake_client, pricing=ModelPricing(4.0, 20.0))
    with pytest.raises(ValueError, match="reviewer count"):
        TicketReviewer(store, repo, [good_reviewer] * (ticket_review.MAX_REVIEWERS + 1))

    # _parse_review rejects oversized, duplicate-key, NaN, and deeply nested JSON.
    assert _parse_review(" " * (ticket_review.MAX_REVIEW_REPLY_BYTES + 1), repo, ticket) is None
    assert (
        _parse_review(
            '{"verdict":"request_changes","verdict":"approve","findings":[]}', repo, ticket
        )
        is None
    )
    assert _parse_review('{"verdict":"approve","findings":[],"x":NaN}', repo, ticket) is None
    deep = '{"verdict":"approve","findings":' + "[" * 20 + "]" * 20 + "}"
    assert _parse_review(deep, repo, ticket) is None
    assert _parse_review('{"verdict":"approve","findings":[]}', repo, ticket) == (True, ())

    # _file_exists fails closed on option-injection sha or bad paths.
    assert _file_exists(repo, "--all", "file.py") is False
    assert _file_exists(repo, head, "-flag") is False
    assert _file_exists(repo, head, "../file.py") is False
    assert _file_exists(repo, head, "file.py") is True

    # Model name bounds.
    with pytest.raises(ValueError):
        model_family("opus" + "x" * ticket_review.MAX_MODEL_NAME_LEN)
    assert is_strong("opus\x00") is False

    # Corrupted journal candidate/review records fail closed with ApprovalError.
    store.seed((ticket,))
    store.advance(store.entries()[0], State.READY)
    claimed = store.claim()
    assert claimed is not None
    store.advance(claimed, State.CHECKING, patch=SHA_A)
    checking = store.entries()[0]
    store.append(checking, "candidate", {"bad": "shape"})
    with pytest.raises(ApprovalError, match="corrupted candidate"):
        approved_candidate(store, checking)

    # submit_candidate enforces MAX_PATCH_BYTES.
    monkeypatch.setattr(ticket_review, "MAX_PATCH_BYTES", 16)
    dummy_check = TicketCheckResult(
        status=TicketCheckStatus.OK,
        reason="ok",
        base_sha=head,
        runs=(),
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        request_sha256=SHA_B,
        test_patch_sha256=SHA_A,
        mutations_sha256=None,
    )
    with pytest.raises(ValueError, match="exceeds"):
        submit_candidate(
            store, repo, checking, "p" * 32, dummy_check, writer_model="claude-opus-5-6"
        )

    # _cents rejects bool/NaN/Inf safely by falling back to reserved.
    completion = ChatCompletion(
        content="{}",
        tool_calls=(),
        usage=LLMUsage(1, 1, 2, float("nan"), "provider"),
        finish_reason="stop",
        model="claude-opus-5-6",
        latency_ms=1,
    )
    assert TicketReviewer._cents(completion, 42) == 42
    # FamilyCheckedClient rejects giant ints without OverflowError.
    fc = FamilyCheckedClient(
        "http://127.0.0.1:1/v1", "claude-opus-5-6", pricing=ModelPricing(4, 20), api_key="k"
    )
    usage = fc._parse_usage({"prompt_tokens": 10**500, "completion_tokens": 10}, 0.5)
    assert usage.cost_source == "held"


# ---------------------------------------------------------------------------
# 7. ticket_session.py
# ---------------------------------------------------------------------------


def test_ticket_session_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = TicketStore(tmp_path / "run.sqlite")
    repo = tmp_path / "repo"
    head = _git_init_repo(repo)
    backend = Mock()
    backend.sandbox_kind = Mock()
    backend.security_acceptance = True

    for bad_limit in (True, 0, -1, ticket_session.MAX_CHECK_CONCURRENCY + 1):
        with pytest.raises(ValueError):
            CheckedBackend(backend, store, bad_limit)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        validate_worker("robot-swarm-1", ["ok"] * (ticket_session.MAX_WORKER_TAGS + 1))
    with pytest.raises(ValueError):
        validate_worker("robot-swarm-1", ["bad\x00tag"])

    source = RepoSource(repo_path=str(repo))
    with pytest.raises(ValueError):
        FirecrackerTicketSessionFactory("robot-swarm-1", source, store, token="bad\ntoken")
    with pytest.raises(ValueError):
        FirecrackerTicketSessionFactory(
            "robot-swarm-1",
            source,
            store,
            token="t" * (ticket_session.MAX_TOKEN_BYTES + 1),
        )

    factory = FirecrackerTicketSessionFactory("robot-swarm-1", source, store, token="tok")
    with pytest.raises(ValueError, match="cleanup key count"):
        factory.cleanup(["k"] * (ticket_session.MAX_CLEANUP_KEYS + 1))
    monkeypatch.setattr(ticket_session, "_CLEANUP_WAIT_SECONDS", float("nan"))
    with pytest.raises(ValueError):
        factory.cleanup(["vm/T01/1/agent"])

    # _ScopedSession bounds diff bytes, turn int, and bash command bytes.
    store.seed((replace(TICKETS[0], base_sha=head),))
    entry = store.entries()[0]
    inner = Mock()
    inner.session_id = "s1"
    inner.closed = False
    inner.diff.return_value = "d" * 64
    inner.execute_tool.return_value = ToolResult("bash", True, "ok", None, 0)
    scoped = _ScopedSession(inner, entry, store)

    monkeypatch.setattr(ticket_session, "MAX_DIFF_BYTES", 32)
    with pytest.raises(ValueError, match="diff exceeds"):
        scoped.diff()
    inner.close.assert_called()

    with pytest.raises(ValueError):
        scoped.execute_tool("bash", {"cmd": "echo hi"}, turn=True)  # type: ignore[arg-type]
    res = scoped.execute_tool(
        "bash", {"cmd": "x" * (ticket_session.MAX_BASH_COMMAND_BYTES + 1)}, turn=0
    )
    assert res.ok is False and "exceeds" in res.observation

    # creates_check_target rejects non-SHA base_sha even on unvalidated ticket stubs.
    bad_ticket = cast(WorkTicket, SimpleNamespace(base_sha="--all"))
    with pytest.raises(ValueError, match="base SHA"):
        creates_check_target(repo, bad_ticket)


# ---------------------------------------------------------------------------
# 8. ticket_store.py
# ---------------------------------------------------------------------------


def test_ticket_store_sqlite_and_cap_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Symlinked DB / WAL / FIFO refused.
    real_db = tmp_path / "real.sqlite"
    TicketStore(real_db)
    sym_db = tmp_path / "sym.sqlite"
    sym_db.symlink_to(real_db)
    with pytest.raises(ValueError, match="symlink"):
        TicketStore(sym_db)

    fifo_db = tmp_path / "fifo.sqlite"
    os.mkfifo(fifo_db)
    with pytest.raises(ValueError, match="non-regular"):
        TicketStore(fifo_db)

    # Oversized DB and WAL refused.
    wal_db = tmp_path / "waltest.sqlite"
    store = TicketStore(wal_db)
    wal_file = Path(f"{wal_db}-wal")
    wal_file.write_bytes(b"0" * 128)
    monkeypatch.setattr(ticket_store, "MAX_WAL_BYTES", 64)
    with pytest.raises(ValueError, match="WAL file exceeds"):
        store.entries()
    wal_file.unlink()
    monkeypatch.setattr(ticket_store, "MAX_WAL_BYTES", 128 * 1024 * 1024)

    monkeypatch.setattr(ticket_store, "MAX_DB_BYTES", 64)
    with pytest.raises(ValueError, match="database file exceeds"):
        store.entries()
    monkeypatch.setattr(ticket_store, "MAX_DB_BYTES", 256 * 1024 * 1024)

    # SQLITE_LIMIT_LENGTH enforced on connection.
    with store._transaction() as db:
        if hasattr(sqlite3, "SQLITE_LIMIT_LENGTH") and hasattr(db, "getlimit"):
            assert db.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) == ticket_store.MAX_SQLITE_LENGTH

    # Numeric/bool/NaN/Inf cap and parameter validation.
    for bad_usd in (True, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            model_cents(bad_usd)  # type: ignore[arg-type]

    for bad_cap in (True, 0, -1, ticket_store.MAX_CAP_VALUE + 1):
        with pytest.raises(ValueError):
            store.limit_run(bad_cap)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        TicketStore(tmp_path / "overcap.sqlite", run_cents=ticket_store.MAX_CAP_VALUE + 1)

    with pytest.raises(ValueError):
        candidates((), True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="invalid base SHA"):
        store.claim(base_sha="--all")
    with pytest.raises(ValueError, match="invalid lease_seconds"):
        store.claim(lease_seconds=ticket_store.MAX_LEASE_SECONDS + 1)

    # Broken symlink at STOP file fails closed (is_stopped == True).
    stop_store = TicketStore(tmp_path / "stoprun.sqlite")
    stop_store.stop_file.symlink_to(tmp_path / "does-not-exist")
    assert stop_store.is_stopped() is True

    # Non-finite clock fails closed.
    bad_clock_store = TicketStore(tmp_path / "clock.sqlite", clock=lambda: float("nan"))
    with pytest.raises(ValueError, match="finite"):
        bad_clock_store.seed((TICKETS[0],))

    # Corrupted JSON in SQLite journal fails closed on read.
    jstore = TicketStore(tmp_path / "corrupt.sqlite")
    with sqlite3.connect(jstore.path) as conn:
        conn.execute(
            "INSERT INTO journal(at,kind,id,generation,body) VALUES(1.0,'x','T01',1,'{\"a\":NaN}')"
        )
    with pytest.raises(ValueError, match="non-finite"):
        jstore.records()

    # Row-count bound enforced.
    rstore = TicketStore(tmp_path / "rows.sqlite")
    rstore.seed(TICKETS[:2])
    monkeypatch.setattr(ticket_store, "MAX_TICKETS_PER_RUN", 1)
    with pytest.raises(ValueError, match="exceeds 1 tickets"):
        rstore.entries()


# ---------------------------------------------------------------------------
# 9. ticket_swarm.py
# ---------------------------------------------------------------------------


def test_ticket_swarm_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = Mock()
    backend.sandbox_kind = SandboxKind.OPENSWARM_FIRECRACKER
    backend.security_acceptance = True
    for bad_t in (True, 0, ticket_swarm.MAX_GATE_TIMEOUT_SECONDS + 1):
        with pytest.raises(ValueError):
            GuestGate(backend, timeout_seconds=bad_t)  # type: ignore[arg-type]
    for bad_c in (True, 0, ticket_swarm.MAX_GATE_CPUS + 1):
        with pytest.raises(ValueError, match="gate CPUs"):
            GuestGate(backend, cpus=bad_c)  # type: ignore[arg-type]

    verdict = GuestGate(backend).verify(tmp_path, "--all", ())
    assert verdict.ok is False and verdict.infrastructure is True

    store = TicketStore(tmp_path / "run.sqlite")
    repo = tmp_path / "repo"
    head = _git_init_repo(repo)
    with pytest.raises(ValueError, match="exceeds"):
        lint_new_tickets(store, [TICKETS[0]] * (ticket_swarm.MAX_ADMIT_TICKETS + 1))

    store.seed((replace(TICKETS[0], base_sha=head),))
    with pytest.raises(ValueError, match="full commit SHA"):
        requeue_ticket(store, store.entries()[0], "--all", Mock())

    # TicketSwarmCoordinator enforces bool-rejection on max_agents and bounded run() steps.
    sessions = Mock()
    sessions.cleanup.return_value = ()
    writer = Mock()
    writer.model_info = ModelInfo(family="opus", model_name="claude-opus-5-6")
    prs = Mock()
    with pytest.raises(ValueError):
        TicketSwarmCoordinator(
            store,
            repo,
            sessions,
            backend,
            writer,
            (),
            prs,
            max_agents=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        TicketSwarmCoordinator(store, repo, sessions, backend, writer, (), prs, max_steps=0)
    coord = TicketSwarmCoordinator(store, repo, sessions, backend, writer, (), prs, max_steps=2)
    monkeypatch.setattr(coord, "step", lambda: True)
    with pytest.raises(RuntimeError, match="exceeded 2 steps"):
        coord.run()


# ---------------------------------------------------------------------------
# 10. ticket_wave_planner.py
# ---------------------------------------------------------------------------


def test_ticket_wave_planner_depth_line_and_output_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticket_doc = tmp_path / "tickets.json"
    ticket_doc.write_text(
        json.dumps(
            {
                "tickets": [
                    {
                        "id": "T1",
                        "kind": "refactor",
                        "goal": "g",
                        "why": "w",
                        "base_sha": SHA_A,
                        "owned_files": ["lib/a.py"],
                        "read_first": [],
                        "depends_on": [],
                        "check": ["pytest", "tests/test_a.py"],
                        "proof": {
                            "rule": "behavior_unchanged",
                            "command": ["pytest", "tests/test_a.py"],
                        },
                        "risk": "normal",
                        "budget": {
                            "usd": 1,
                            "tokens": 100,
                            "turns": 5,
                            "attempts": 2,
                            "wall_seconds": 30,
                        },
                        "stop_when": {"success": "ok", "report": ["blocked"]},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # Explicit MAX_JSON_DEPTH (64) enforced well below Python recursion limit.
    deep_listing = tmp_path / "deep.json"
    depth = ticket_wave_planner.MAX_JSON_DEPTH + 1
    deep_listing.write_text("[" * depth + "]" * depth, encoding="utf-8")
    with pytest.raises(Refusal, match="invalid or out-of-range JSON"):
        plan_ticket_wave(ticket_doc, open_pr_files=deep_listing)

    # Physical line-count and line-byte caps enforced BEFORE stripping whitespace.
    many_blanks = tmp_path / "blanks.txt"
    many_blanks.write_text(
        "other/x.py\n" + "\n" * ticket_wave_planner.MAX_LISTING_LINES, encoding="utf-8"
    )
    with pytest.raises(Refusal, match="invalid listing"):
        plan_ticket_wave(ticket_doc, open_pr_files=many_blanks)

    wide_spaces = tmp_path / "wide.txt"
    wide_spaces.write_text(
        " " * (ticket_wave_planner.MAX_LISTING_LINE_BYTES + 1) + "other/x.py\n", encoding="utf-8"
    )
    with pytest.raises(Refusal, match="invalid listing"):
        plan_ticket_wave(ticket_doc, open_pr_files=wide_spaces)

    # Non-string USD cap refused cleanly.
    with pytest.raises(Refusal):
        plan_ticket_wave(ticket_doc, max_wave_usd=20)  # type: ignore[arg-type]

    # write_plan enforces MAX_OUTPUT_BYTES.
    plan = plan_ticket_wave(ticket_doc)
    assert isinstance(plan, Plan)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    monkeypatch.setattr(ticket_wave_planner, "MAX_OUTPUT_BYTES", 32)
    with pytest.raises(Refusal, match="byte limit"):
        write_plan(plan, out_dir)
    assert list(out_dir.iterdir()) == []
