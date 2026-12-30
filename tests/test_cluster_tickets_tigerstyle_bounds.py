"""TigerStyle explicit bounds and fail-closed regression tests for cluster/ticket_* modules."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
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
    ReviewApproval,
    Reviewer,
    ReviewStatus,
    TicketReviewer,
    _file_exists,
    _parse_review,
    approved_candidate,
    is_strong,
    model_family,
    recheck,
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
    sha256_utf8,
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

    # Bounded path-filtered rev-list commit scan in landed_in:
    # unrelated commits beyond MAX_LANDED_SCAN_COMMITS do not wedge settlement,
    # and path-touching history beyond the bound returns False cleanly.
    (repo / "file.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(("git", "commit", "-qam", "c2"), cwd=repo, check=True)
    head2 = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=repo, text=True).strip()
    (repo / "other.py").write_text("y = 1\n", encoding="utf-8")
    subprocess.run(("git", "add", "other.py"), cwd=repo, check=True)
    subprocess.run(("git", "commit", "-qm", "other1"), cwd=repo, check=True)
    (repo / "other.py").write_text("y = 2\n", encoding="utf-8")
    subprocess.run(("git", "commit", "-qam", "other2"), cwd=repo, check=True)
    head_after_unrelated = subprocess.check_output(
        ("git", "rev-parse", "HEAD"), cwd=repo, text=True
    ).strip()
    monkeypatch.setattr(ticket_git, "MAX_LANDED_SCAN_COMMITS", 1)
    assert landed_in(repo, head, head2, head_after_unrelated, ["file.py"]) is True

    (repo / "file.py").write_text("x = 3\n", encoding="utf-8")
    subprocess.run(("git", "commit", "-qam", "c3"), cwd=repo, check=True)
    head3 = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=repo, text=True).strip()
    assert landed_in(repo, head, head2, head3, ["file.py"]) is False
    assert landed_in(repo, head, head3, head3, ["file.py"]) is True

    # commit_patches batch & size caps.
    with pytest.raises(GitError, match="exceeds"):
        commit_patches(repo, head, [("m", "p")] * (ticket_git.MAX_COMMIT_BATCH_ITEMS + 1))
    with pytest.raises(GitError, match="exceeds"):
        commit_patches(repo, head, [("m" * (ticket_git.MAX_COMMIT_MESSAGE_BYTES + 1), "p")])

    # run_git enforces bounded stdout capture.
    monkeypatch.setattr(ticket_git, "MAX_GIT_STDOUT_BYTES", 8)
    with pytest.raises(GitError, match="output exceeded limit"):
        run_git(repo, "rev-parse", "HEAD")


def test_ticket_git_landed_in_chunked_paths_boundary(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base = _git_init_repo(repo)
    paths_504 = [f"p/f{i:04d}.py" for i in range(504)]
    (repo / "p").mkdir()
    for rel in paths_504:
        (repo / rel).write_text("v = 1\n", encoding="utf-8")
    subprocess.run(("git", "add", "p"), cwd=repo, check=True)
    subprocess.run(("git", "commit", "-qm", "add-504"), cwd=repo, check=True)
    base_504 = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=repo, text=True).strip()

    (repo / paths_504[-1]).write_text("v = 2\n", encoding="utf-8")
    subprocess.run(("git", "commit", "-qam", "edit-last"), cwd=repo, check=True)
    head_504 = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=repo, text=True).strip()

    (repo / "unrelated.py").write_text("u = 1\n", encoding="utf-8")
    subprocess.run(("git", "add", "unrelated.py"), cwd=repo, check=True)
    subprocess.run(("git", "commit", "-qm", "unrelated"), cwd=repo, check=True)
    main_head = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=repo, text=True).strip()

    # 504 paths exceeds single-argv 512 cap (503 slots after git + ls-tree wrapper) and must succeed via chunking.
    assert landed_in(repo, base_504, head_504, main_head, paths_504) is True
    assert landed_in(repo, base, base_504, main_head, paths_504) is True

    # Exact 1,024 path ceiling succeeds; 1,025 is rejected with GitError.
    paths_1024 = [*paths_504, *(f"missing/m{i:04d}.py" for i in range(1024 - len(paths_504)))]
    assert len(paths_1024) == ticket_git.MAX_LANDED_PATHS
    assert landed_in(repo, base_504, head_504, main_head, paths_1024) is True
    with pytest.raises(GitError, match="path count"):
        landed_in(repo, base_504, head_504, main_head, [*paths_1024, "extra.py"])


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

    # Malformed verifier verdict fails closed to UNVERIFIED on build().
    store2 = TicketStore(tmp_path / "run2.sqlite")
    ticket2 = replace(TICKETS[0], base_sha=head, owned_files=(*TICKETS[0].owned_files, "file.py"))
    patch_text = (
        "diff --git a/file.py b/file.py\n"
        "--- a/file.py\n"
        "+++ b/file.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
    )
    patch_sha = sha256_utf8(patch_text)
    store2.seed((ticket2,))
    store2.advance(store2.entries()[0], State.READY)
    claimed2 = store2.claim()
    assert claimed2 is not None
    store2.advance(claimed2, State.CHECKING, patch=patch_sha)
    checking2 = store2.entries()[0]
    ok_check = TicketCheckResult(
        status=TicketCheckStatus.OK,
        reason="ok",
        base_sha=head,
        runs=(),
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        request_sha256=SHA_B,
        test_patch_sha256=patch_sha,
        mutations_sha256=None,
    )
    candidate = submit_candidate(
        store2, repo, checking2, patch_text, ok_check, writer_model="deepseek-r1"
    )
    store2.advance(store2.entries()[0], State.REVIEW)
    review2 = store2.entries()[0]
    approval = ReviewApproval(
        candidate.ticket_id,
        candidate.base_sha,
        candidate.patch_sha256,
        candidate.verdict_digest,
        "opus",
        "claude-opus-5-6",
        1,
        candidate.generation,
    )
    store2.append(
        review2,
        "review",
        {"verdict": "approve", "approval": asdict(approval), "digest": approval.digest},
    )
    store2.advance(store2.entries()[0], State.MERGE_READY)

    builder = BatchBuilder(store2, repo, verifier, lambda: head)
    assert builder._max == 4
    verifier.verify.return_value = BatchVerdict(ok="yes", detail="bad")  # type: ignore[arg-type]
    built = builder.build()
    assert built.status is ticket_batch.BatchStatus.UNVERIFIED
    assert "malformed verdict" in built.detail
    assert store2.entries()[0].state is State.MERGE_READY

    verifier.verify.return_value = BatchVerdict(
        ok=False,
        infrastructure="no",  # type: ignore[arg-type]
        detail="bad",
    )
    built2 = builder.build()
    assert built2.status is ticket_batch.BatchStatus.UNVERIFIED
    assert "malformed verdict" in built2.detail
    assert store2.entries()[0].state is State.MERGE_READY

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

    # Real run_bounded execution path via a fake `gh` executable in PATH (no subprocess.run patching).
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    fake_gh = bin_dir / "gh"
    fake_gh.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "mode = os.environ.get('FAKE_GH_MODE', 'ok')\n"
        "if mode == 'stderr_fail':\n"
        "    sys.stderr.write('boom error detail\\n')\n"
        "    sys.exit(1)\n"
        "if mode == 'huge':\n"
        "    sys.stdout.write('x' * int(os.environ['FAKE_GH_BYTES']))\n"
        "    sys.exit(0)\n"
        "if mode == 'raw':\n"
        "    sys.stdout.write(os.environ['FAKE_GH_OUT'])\n"
        "    sys.exit(0)\n"
        "if 'create' in sys.argv:\n"
        "    _ = sys.stdin.read()\n"
        "    sys.stdout.write('https://example.com/pr/2\\n')\n"
        "else:\n"
        '    sys.stdout.write(\'[{"url":"https://example.com/pr/1"}]\')\n',
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    monkeypatch.setenv("FAKE_GH_MODE", "ok")
    assert gh.find("batch/1") == "https://example.com/pr/1"
    assert gh.create("batch/1", "title", "body") == "https://example.com/pr/2"

    # Strict JSON parsing in GhPullRequests.find (reject duplicate keys / NaN / wrong shape).
    monkeypatch.setenv("FAKE_GH_MODE", "raw")
    for bad_json in ('[{"url":"https://x","url":"https://y"}]', '[{"url":NaN}]', "[1]"):
        monkeypatch.setenv("FAKE_GH_OUT", bad_json)
        with pytest.raises(PublishError, match="unexpected gh output"):
            gh.find("batch/1")

    # Real run_bounded SubprocessOutputLimitError enforcement on oversized gh stdout.
    monkeypatch.setattr(ticket_publisher, "MAX_GH_STDOUT_BYTES", 128)
    monkeypatch.setenv("FAKE_GH_MODE", "huge")
    monkeypatch.setenv("FAKE_GH_BYTES", "256")
    with pytest.raises(PublishError, match="output limit or encoding"):
        gh.find("batch/1")

    # Non-zero exit code scrubs stderr and raises PublishError.
    monkeypatch.setenv("FAKE_GH_MODE", "stderr_fail")
    with pytest.raises(PublishError, match="boom error detail"):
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
    # Lone surrogate in reviewer reply degrades cleanly to None (never raises UnicodeEncodeError).
    assert (
        _parse_review('{"verdict":"approve","findings":[],"note":"\ud800"}', repo, ticket) is None
    )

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
    surrogate_res = scoped.execute_tool("bash", {"cmd": "echo \ud800"}, turn=0)
    assert surrogate_res.ok is False and "invalid UTF-8" in surrogate_res.observation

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
    for bad_usd in (True, -1.0, float("nan"), float("inf"), ticket_store.MAX_SPEND_USD + 0.01):
        with pytest.raises(ValueError):
            model_cents(bad_usd)  # type: ignore[arg-type]
    assert model_cents(ticket_store.MAX_SPEND_USD) == ticket_store.MAX_CAP_VALUE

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


def test_ticket_swarm_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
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

    # Wave poll limit must exit promptly without blocking on hung worker threads.
    poll_store = TicketStore(tmp_path / "poll.sqlite")
    poll_ticket = replace(TICKETS[0], base_sha=head)
    poll_store.seed((poll_ticket,))
    poll_store.advance(poll_store.entries()[0], State.READY)
    poll_sessions = Mock()
    poll_sessions.cleanup.return_value = ()
    poll_coord = TicketSwarmCoordinator(
        poll_store,
        repo,
        poll_sessions,
        backend,
        writer,
        (),
        prs,
    )
    monkeypatch.setattr(poll_coord, "main", lambda: head)
    release_worker = threading.Event()
    started_worker = threading.Event()

    def _hung_write(_entry: ticket_store.Entry) -> None:
        started_worker.set()
        release_worker.wait(timeout=30.0)

    monkeypatch.setattr(ticket_swarm, "MAX_WAIT_POLLS", 1)
    monkeypatch.setattr(poll_coord, "_write", _hung_write)
    try:
        t0 = time.monotonic()
        with caplog.at_level(logging.ERROR, logger=ticket_swarm.__name__):
            progressed = poll_coord.step()
        elapsed = time.monotonic() - t0
        assert started_worker.is_set()
        assert progressed is False
        assert poll_store.is_stopped() is True
        assert elapsed < 2.0
        assert any("Wave wait poll limit exceeded" in rec.message for rec in caplog.records)
    finally:
        release_worker.set()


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


# ---------------------------------------------------------------------------
# 11. Round 1 regressions: NUL/surrogate feedback, reviewer surrogate, cost cap
# ---------------------------------------------------------------------------


def _stage_patch_to_review(
    store: TicketStore, repo: Path, ticket: WorkTicket, patch_text: str
) -> ticket_store.Entry:
    patch_sha = sha256_utf8(patch_text)
    claimed = store.claim()
    assert claimed is not None
    store.advance(claimed, State.CHECKING, patch=patch_sha)
    checking = next(e for e in store.entries() if e.ticket.id == ticket.id)
    ok_check = TicketCheckResult(
        status=TicketCheckStatus.OK,
        reason="ok",
        base_sha=ticket.base_sha,
        runs=(),
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        request_sha256=SHA_B,
        test_patch_sha256=patch_sha,
        mutations_sha256=None,
    )
    submit_candidate(store, repo, checking, patch_text, ok_check, writer_model="deepseek-r1")
    store.advance(checking, State.REVIEW)
    return next(e for e in store.entries() if e.ticket.id == ticket.id)


def test_nul_and_surrogate_feedback_sanitization_all_paths(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    head = _git_init_repo(repo)
    patch_text = (
        "diff --git a/file.py b/file.py\n"
        "--- a/file.py\n"
        "+++ b/file.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
    )
    ticket = replace(TICKETS[0], base_sha=head, owned_files=(*TICKETS[0].owned_files, "file.py"))

    # Path 1: direct admit(), hold(), and retry() with NUL bytes and lone surrogates.
    direct_store = TicketStore(tmp_path / "direct.sqlite")
    direct_store.admit((ticket,), {ticket.id: "bad\x00admit\ud800reason"})
    admitted = direct_store.entries()[0]
    assert admitted.state is State.HELD
    assert "\x00" not in admitted.feedback
    assert "\\x00" in admitted.feedback and "\\ud800" in admitted.feedback

    direct_store2 = TicketStore(tmp_path / "direct2.sqlite")
    direct_store2.seed((ticket,))
    direct_store2.advance(direct_store2.entries()[0], State.READY)
    claimed = direct_store2.claim()
    assert claimed is not None
    direct_store2.retry(claimed, "retry\x00with\ud800surrogate")
    retried = direct_store2.entries()[0]
    assert retried.state is State.READY
    assert "\x00" not in retried.feedback
    assert "\\x00" in retried.feedback and "\\ud800" in retried.feedback

    direct_store2.hold(retried, "hold\x00with\ud800surrogate")
    held = direct_store2.entries()[0]
    assert held.state is State.HELD
    assert "\x00" not in held.feedback
    assert "\\x00" in held.feedback and "\\ud800" in held.feedback

    # UTF-8 byte cap is preserved after escaping, and strict NUL rejection stays on identifiers.
    with pytest.raises(ValueError, match="exceeds"):
        direct_store2.hold(held, "x" * (ticket_store.MAX_FEEDBACK_BYTES + 1))
    with pytest.raises(ValueError, match="exceeds"):
        direct_store2.hold(held, "\x00" * (ticket_store.MAX_FEEDBACK_BYTES // 4 + 1))
    with pytest.raises(ValueError, match="NUL"):
        direct_store2.cleaned("vm/T01/1/bad\x00key")
    with pytest.raises(ValueError, match="NUL"):
        direct_store2.append(held, "bad\x00kind", {})

    # Path 2: reviewer finding summary with NUL byte, reload store, and run a second review cleanly.
    review_db = tmp_path / "review_nul.sqlite"
    review_store = TicketStore(review_db)
    review_store.seed((ticket,))
    review_store.advance(review_store.entries()[0], State.READY)
    in_review = _stage_patch_to_review(review_store, repo, ticket, patch_text)

    reject_client = Mock()
    reject_client.model_info = ModelInfo(family="opus", model_name="claude-opus-5-6")
    reject_client.complete.return_value = ChatCompletion(
        content=json.dumps(
            {
                "verdict": "request_changes",
                "findings": [{"summary": "found\x00nul bug", "path": "file.py"}],
            }
        ),
        tool_calls=(),
        usage=LLMUsage(10, 10, 20, 0.01, "provider"),
        finish_reason="stop",
        model="claude-opus-5-6",
        latency_ms=1,
    )
    reviewer = Reviewer(reject_client, pricing=ModelPricing(4.0, 20.0))
    outcome1 = TicketReviewer(review_store, repo, [reviewer]).review(in_review)
    assert outcome1.status is ReviewStatus.CHANGES_REQUESTED
    after_r1 = review_store.entries()[0]
    assert after_r1.state is State.READY
    assert "\x00" not in after_r1.feedback and "\\x00" in after_r1.feedback

    # Reload TicketStore from disk and complete a second review cleanly.
    reloaded_store = TicketStore(review_db)
    in_review_2 = _stage_patch_to_review(reloaded_store, repo, ticket, patch_text)
    approve_client = Mock()
    approve_client.model_info = ModelInfo(family="opus", model_name="claude-opus-5-6")
    approve_client.complete.return_value = ChatCompletion(
        content='{"verdict":"approve","findings":[]}',
        tool_calls=(),
        usage=LLMUsage(10, 10, 20, 0.01, "provider"),
        finish_reason="stop",
        model="claude-opus-5-6",
        latency_ms=1,
    )
    outcome2 = TicketReviewer(
        reloaded_store, repo, [Reviewer(approve_client, pricing=ModelPricing(4.0, 20.0))]
    ).review(in_review_2)
    assert outcome2.status is ReviewStatus.APPROVED
    assert reloaded_store.entries()[0].state is State.MERGE_READY

    # Path 3: failing batch gate output containing NUL byte ejects cleanly without crashing.
    verifier = Mock()
    verifier.verify.return_value = BatchVerdict(ok=False, detail="pytest failed\x00with nul")
    built = BatchBuilder(reloaded_store, repo, verifier, lambda: head).build()
    assert built.status is ticket_batch.BatchStatus.EMPTY
    assert built.ejected == (ticket.id,)
    after_gate = reloaded_store.entries()[0]
    assert after_gate.state is State.READY
    assert "\x00" not in after_gate.feedback and "\\x00" in after_gate.feedback

    # Path 4: recheck() reason containing NUL byte retries cleanly without crashing.
    recheck_store = TicketStore(tmp_path / "recheck_nul.sqlite")
    recheck_store.seed((ticket,))
    recheck_store.advance(recheck_store.entries()[0], State.READY)
    claimed_rc = recheck_store.claim()
    assert claimed_rc is not None
    patch_sha = sha256_utf8(patch_text)
    recheck_store.advance(claimed_rc, State.CHECKING, patch=patch_sha)
    checking_rc = recheck_store.entries()[0]
    ok_check = TicketCheckResult(
        status=TicketCheckStatus.OK,
        reason="ok",
        base_sha=head,
        runs=(),
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        request_sha256=SHA_B,
        test_patch_sha256=patch_sha,
        mutations_sha256=None,
    )
    submit_candidate(
        recheck_store, repo, checking_rc, patch_text, ok_check, writer_model="deepseek-r1"
    )
    failing_check = TicketCheckResult(
        status=TicketCheckStatus.CHECK_FAILED,
        reason="test\x00output\ud800failed",
        base_sha=head,
        runs=(),
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        request_sha256=SHA_B,
        test_patch_sha256=patch_sha,
        mutations_sha256=None,
    )
    new_state = recheck(recheck_store, repo, checking_rc, lambda _t, _p: failing_check)
    assert new_state is State.READY
    after_recheck = recheck_store.entries()[0]
    assert "\x00" not in after_recheck.feedback and "\\x00" in after_recheck.feedback


def test_reviewer_lone_surrogate_and_max_cost_cap_boundary(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    head = _git_init_repo(repo)
    patch_text = (
        "diff --git a/file.py b/file.py\n"
        "--- a/file.py\n"
        "+++ b/file.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
    )
    ticket = replace(TICKETS[0], base_sha=head, owned_files=(*TICKETS[0].owned_files, "file.py"))

    # Lone surrogate in reviewer reply JSON returns UNAVAILABLE instead of raising UnicodeEncodeError.
    sur_store = TicketStore(tmp_path / "surrogate_review.sqlite")
    sur_store.seed((ticket,))
    sur_store.advance(sur_store.entries()[0], State.READY)
    sur_entry = _stage_patch_to_review(sur_store, repo, ticket, patch_text)
    sur_client = Mock()
    sur_client.model_info = ModelInfo(family="opus", model_name="claude-opus-5-6")
    sur_client.complete.return_value = ChatCompletion(
        content='{"verdict":"approve","findings":[],"note":"\ud800"}',
        tool_calls=(),
        usage=LLMUsage(10, 10, 20, 0.01, "provider"),
        finish_reason="stop",
        model="claude-opus-5-6",
        latency_ms=1,
    )
    sur_outcome = TicketReviewer(
        sur_store, repo, [Reviewer(sur_client, pricing=ModelPricing(4.0, 20.0))]
    ).review(sur_entry)
    assert sur_outcome.status is ReviewStatus.UNAVAILABLE
    assert sur_store.entries()[0].state is State.REVIEW

    # Aligned MAX_SPEND_USD / MAX_CAP_VALUE: max accepted cost holds cleanly instead of raising twice.
    cap_store = TicketStore(tmp_path / "cap_review.sqlite")
    cap_store.seed((ticket,))
    cap_store.advance(cap_store.entries()[0], State.READY)
    cap_entry = _stage_patch_to_review(cap_store, repo, ticket, patch_text)
    cap_client = Mock()
    cap_client.model_info = ModelInfo(family="opus", model_name="claude-opus-5-6")
    cap_client.complete.return_value = ChatCompletion(
        content='{"verdict":"approve","findings":[]}',
        tool_calls=(),
        usage=LLMUsage(10, 10, 20, ticket_store.MAX_SPEND_USD, "provider"),
        finish_reason="stop",
        model="claude-opus-5-6",
        latency_ms=1,
    )
    cap_outcome = TicketReviewer(
        cap_store, repo, [Reviewer(cap_client, pricing=ModelPricing(4.0, 20.0))]
    ).review(cap_entry)
    assert cap_outcome.status is ReviewStatus.HELD
    assert cap_store.entries()[0].state is State.HELD


def test_landed_in_preserves_global_first_parent_order_across_257_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _git_init_repo(repo)
    paths = [f"p/f{i:04d}.py" for i in range(257)]
    (repo / "p").mkdir()
    for rel in paths:
        (repo / rel).write_text("v = 0\n", encoding="utf-8")
    subprocess.run(("git", "add", "p"), cwd=repo, check=True)
    subprocess.run(("git", "commit", "-qm", "base-257"), cwd=repo, check=True)
    base = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=repo, text=True).strip()

    # Commit 1 (older): touches only path index 256 (quiet second chunk under 256-path batching).
    (repo / paths[256]).write_text("v = 1\n", encoding="utf-8")
    subprocess.run(("git", "commit", "-qam", "older"), cwd=repo, check=True)
    older = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=repo, text=True).strip()

    # Commit 2 (landed): touches path index 0 (busy first chunk).
    (repo / paths[0]).write_text("v = 1\n", encoding="utf-8")
    subprocess.run(("git", "commit", "-qam", "landed"), cwd=repo, check=True)
    landed = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=repo, text=True).strip()

    # Commit 3 (newest): touches path index 0 again.
    (repo / paths[0]).write_text("v = 2\n", encoding="utf-8")
    subprocess.run(("git", "commit", "-qam", "newest"), cwd=repo, check=True)
    newest = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=repo, text=True).strip()

    # With cap=2, global first-parent order is [newest, landed] (not [newest, older]).
    monkeypatch.setattr(ticket_git, "MAX_LANDED_SCAN_COMMITS", 2)
    assert landed_in(repo, base, landed, newest, paths) is True
    assert landed_in(repo, base, older, newest, paths) is False
    assert landed_in(repo, base, newest, newest, paths) is True

    # Literal pathspecs over rev-list --stdin handle spaces, leading dashes, and colon prefixes.
    special_paths = ["a b.py", "-dash.py", ":!magic.py"]
    for name in special_paths:
        (repo / name).write_text("s = 1\n", encoding="utf-8")
    subprocess.run(("git", "add", "--", *special_paths), cwd=repo, check=True)
    subprocess.run(("git", "commit", "-qm", "special-paths"), cwd=repo, check=True)
    special_sha = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=repo, text=True).strip()
    assert landed_in(repo, newest, special_sha, special_sha, special_paths) is True


def test_ticket_store_journal_write_enforces_max_json_depth_transactionally(
    tmp_path: Path,
) -> None:
    store = TicketStore(tmp_path / "depth.sqlite")
    store.seed((TICKETS[0],))
    store.advance(store.entries()[0], State.READY)
    entry = store.claim()
    assert entry is not None

    # 135-byte dict wrapping 64 nested lists (depth 65 > MAX_JSON_DEPTH=64).
    deep_list: Any = 1
    for _ in range(ticket_store.MAX_JSON_DEPTH):
        deep_list = [deep_list]
    deep_body: dict[str, object] = {"a": deep_list}
    assert len(json.dumps(deep_body, separators=(",", ":")).encode("utf-8")) == 135

    with pytest.raises(
        ValueError, match=f"JSON nesting depth exceeds {ticket_store.MAX_JSON_DEPTH}"
    ):
        store.append(entry, "note", deep_body)
    # Rejected before persistence; store remains cleanly readable.
    prior_records = store.records()
    assert all(r.kind != "note" for r in prior_records)

    # Same protection on retry(..., record=...) rolls back the entire transaction cleanly.
    with pytest.raises(
        ValueError, match=f"JSON nesting depth exceeds {ticket_store.MAX_JSON_DEPTH}"
    ):
        store.retry(entry, "retry feedback", record=("note", deep_body))
    assert store.entries()[0].state is State.LEASED
    assert store.records() == prior_records

    # Nested tuples (serialized as JSON arrays by canonical_json) are also rejected.
    deep_tuple: Any = 1
    for _ in range(ticket_store.MAX_JSON_DEPTH):
        deep_tuple = (deep_tuple,)
    with pytest.raises(
        ValueError, match=f"JSON nesting depth exceeds {ticket_store.MAX_JSON_DEPTH}"
    ):
        store.append(entry, "note", {"t": deep_tuple})
    assert store.records() == prior_records

    # Exact MAX_JSON_DEPTH (dict + 63 nested lists = depth 64) succeeds and reads back cleanly.
    max_ok: Any = 1
    for _ in range(ticket_store.MAX_JSON_DEPTH - 1):
        max_ok = [max_ok]
    store.append(entry, "note", {"ok": max_ok})
    notes = store.records("note")
    assert len(notes) == 1
    assert "ok" in notes[0].body

    # ticket_metrics spend constant is explicitly namespaced and distinct from ticket_store.
    assert hasattr(ticket_metrics, "MAX_METRICS_SPEND_USD")
    assert not hasattr(ticket_metrics, "MAX_SPEND_USD")
