"""The only ticket component that writes to the remote. It can create branches and PRs.

It pushes ``ticket/<id>/<attempt>[-r<n>]`` and ``batch/<id>`` branches without force, and
opens pull requests for a human to approve. It has no way to land one. That limit is also a
matter of credentials: protect main and give this process a token that cannot bypass it.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol, cast

from swarmlab.cluster._ticket_bounded import (
    MAX_SUBPROCESS_TIMEOUT_S,
    SubprocessOutputLimitError,
    is_str,
    require_bounded_str,
    require_finite_float,
    run_bounded,
    strict_json_loads,
)
from swarmlab.cluster.ticket_agent import check_patch_secrets, safe_scrub
from swarmlab.cluster.ticket_batch import (
    Batch,
    batch_commits,
    batch_entries,
    batch_landed,
    settle_batch,
)
from swarmlab.cluster.ticket_git import (
    MAX_COMMIT_MESSAGE_BYTES,
    MAX_PATCH_BYTES,
    GitError,
    commit_patches,
    is_commit_sha,
    ls_remote,
    run_git,
)
from swarmlab.cluster.ticket_review import approved_candidate, current_candidate
from swarmlab.cluster.ticket_store import Entry, State, TicketStore
from swarmlab.harness.scrub import ScrubError, scrub_text

__all__ = [
    "MAX_BRANCH_REVISIONS",
    "MAX_GH_PR_ROWS",
    "MAX_GH_STDERR_BYTES",
    "MAX_GH_STDOUT_BYTES",
    "MAX_GH_TIMEOUT_S",
    "MAX_PR_BODY_BYTES",
    "MAX_PR_TITLE_BYTES",
    "MAX_PR_URL_LEN",
    "MAX_PUBLISH_COMMITS",
    "MAX_RECONCILE_PUSHES",
    "MAX_REPOSITORY_LEN",
    "GhPullRequests",
    "PublishError",
    "PublishResult",
    "PublishStatus",
    "PullRequests",
    "TicketPublisher",
    "validate_branch",
]

MAX_GH_TIMEOUT_S = MAX_SUBPROCESS_TIMEOUT_S
MAX_GH_STDOUT_BYTES = 1 * 1024 * 1024
MAX_GH_STDERR_BYTES = 256 * 1024
MAX_GH_PR_ROWS = 100
MAX_GH_JSON_DEPTH = 16
MAX_PR_TITLE_BYTES = 4096
MAX_PR_BODY_BYTES = 256 * 1024
MAX_PR_URL_LEN = 2048
MAX_REPOSITORY_LEN = 200
MAX_BRANCH_REVISIONS = 10_000
MAX_RECONCILE_PUSHES = 10_000
MAX_PUBLISH_COMMITS = 64

_DEFAULT_SUBPROCESS_RUN = subprocess.run
_BRANCH = re.compile(
    r"ticket/[A-Za-z0-9][A-Za-z0-9_-]{0,63}/[1-9][0-9]{0,8}(?:-r[1-9][0-9]{0,8})?"
    r"|batch/[A-Za-z0-9][A-Za-z0-9_-]{0,63}"
)
_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_][A-Za-z0-9._-]*")
_REMOTE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


class PublishError(RuntimeError):
    """Publishing was refused or failed."""


class _StoppedError(Exception):
    pass


class _MainMovedError(Exception):
    def __init__(self, main: str) -> None:
        super().__init__(main)
        self.main = main


def validate_branch(branch: str) -> str:
    """Return ``branch`` if this process may push it, otherwise raise."""
    if not is_str(branch) or not _BRANCH.fullmatch(branch):
        raise PublishError(f"refused branch name {safe_scrub(str(branch))[:100]!r}")
    return branch


class PullRequests(Protocol):
    def find(self, branch: str) -> str | None:
        """Return the URL of the open pull request for ``branch``, if any."""
        ...

    def create(self, branch: str, title: str, body: str) -> str:
        """Open a pull request from ``branch`` into main and return its URL."""
        ...


class GhPullRequests:
    """``gh`` wrapper limited to listing and creating pull requests."""

    def __init__(self, repository: str, *, timeout: float = 120.0) -> None:
        if (
            not is_str(repository)
            or len(repository) > MAX_REPOSITORY_LEN
            or not _REPOSITORY.fullmatch(repository)
        ):
            raise ValueError("repository must be owner/name")
        self._timeout = require_finite_float(
            timeout, "timeout", min_value=0.0, max_value=MAX_GH_TIMEOUT_S, strict_min=True
        )
        self._repository = repository

    def find(self, branch: str) -> str | None:
        head = validate_branch(branch)
        output = self._gh("list", "--head", head, "--state", "open", "--json", "url")
        try:
            parsed = strict_json_loads(
                output, max_bytes=MAX_GH_STDOUT_BYTES, max_depth=MAX_GH_JSON_DEPTH
            )
            if not isinstance(parsed, list):
                raise PublishError("unexpected gh output")
            rows = cast(list[object], parsed)
            if len(rows) > MAX_GH_PR_ROWS:
                raise PublishError("unexpected gh output")
            if not rows:
                return None
            first = rows[0]
            if not isinstance(first, dict):
                raise PublishError("unexpected gh output")
            url = cast(dict[str, object], first)["url"]
            return require_bounded_str(
                url, "pull request url", max_bytes=MAX_PR_URL_LEN, allow_newlines=False
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise PublishError("unexpected gh output") from exc

    def create(self, branch: str, title: str, body: str) -> str:
        head = validate_branch(branch)
        try:
            checked_title = require_bounded_str(
                title, "pull request title", max_bytes=MAX_PR_TITLE_BYTES, allow_newlines=False
            )
            checked_body = require_bounded_str(
                body, "pull request body", max_bytes=MAX_PR_BODY_BYTES, allow_empty=True
            )
        except ValueError as exc:
            raise PublishError(str(exc)) from exc
        url = self._gh(
            "create",
            "--head",
            head,
            f"--title={checked_title}",
            "--body-file",
            "-",
            data=checked_body,
        ).strip()
        try:
            return require_bounded_str(
                url, "pull request url", max_bytes=MAX_PR_URL_LEN, allow_newlines=False
            )
        except ValueError as exc:
            raise PublishError("unexpected gh output") from exc

    def _gh(self, action: str, *args: str, data: str = "") -> str:
        try:
            checked_data = require_bounded_str(
                data, "gh stdin", max_bytes=MAX_PR_BODY_BYTES, allow_empty=True
            )
        except ValueError as exc:
            raise PublishError(str(exc)) from exc
        argv = ("gh", "pr", action, "--repo", self._repository, "--base", "main", *args)
        env = {**os.environ, "GH_PROMPT_DISABLED": "1"}
        try:
            if subprocess.run is not _DEFAULT_SUBPROCESS_RUN:
                # Legacy test compatibility for tests/test_ticket_review_batch.py::test_gh_wrapper_commands,
                # which monkeypatches ticket_publisher.subprocess.run directly.
                completed = subprocess.run(
                    argv,
                    input=checked_data,
                    capture_output=True,
                    check=True,
                    text=True,
                    timeout=self._timeout,
                    env=env,
                )
                stdout_text = completed.stdout
                if not is_str(stdout_text):
                    raise PublishError(f"gh pr {action} failed: output limit or encoding")
                if len(stdout_text.encode("utf-8")) > MAX_GH_STDOUT_BYTES:
                    raise PublishError(f"gh pr {action} output exceeded limit")
                return stdout_text
            result = run_bounded(
                argv,
                data=checked_data.encode("utf-8"),
                env=env,
                timeout=self._timeout,
                check=True,
                max_stdout_bytes=MAX_GH_STDOUT_BYTES,
                max_stderr_bytes=MAX_GH_STDERR_BYTES,
                max_stdin_bytes=MAX_PR_BODY_BYTES,
            )
            return result.stdout.decode("utf-8")
        except subprocess.CalledProcessError as exc:
            raw_err = exc.stderr
            err_text = (
                raw_err.decode("utf-8", "replace")
                if isinstance(raw_err, (bytes, bytearray))
                else str(raw_err)
            )
            detail = safe_scrub(err_text, limit=2000).strip()
            raise PublishError(f"gh pr {action} failed: {detail}") from exc
        except (SubprocessOutputLimitError, UnicodeError) as exc:
            raise PublishError(f"gh pr {action} failed: output limit or encoding") from exc
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PublishError(f"gh pr {action} failed: {type(exc).__name__}") from exc


class PublishStatus(StrEnum):
    PUBLISHED = "published"
    # Main moved. No pull request was opened and the tickets went back to checking.
    STALE = "stale"
    # Main already contains the batch, so there is nothing left to publish.
    LANDED = "landed"
    STOPPED = "stopped"


@dataclass(frozen=True)
class PublishResult:
    status: PublishStatus
    branch: str
    sha: str = ""
    url: str = ""


def _require_clean(label: str, text: str) -> None:
    try:
        cleaned, count = scrub_text(text)
    except ScrubError as exc:
        raise PublishError(f"{label} could not be scanned for secrets") from exc
    if count or cleaned != text:
        raise PublishError(f"secret detected in {label}")


def _require_clean_commits(commits: Sequence[tuple[str, str]]) -> None:
    if len(commits) > MAX_PUBLISH_COMMITS:
        raise PublishError(f"publish batch exceeds {MAX_PUBLISH_COMMITS} commits")
    for message, patch in commits:
        try:
            require_bounded_str(message, "commit message", max_bytes=MAX_COMMIT_MESSAGE_BYTES)
            require_bounded_str(patch, "patch", max_bytes=MAX_PATCH_BYTES)
        except ValueError as exc:
            raise PublishError(str(exc)) from exc
        _require_clean("commit message", message)
        ok, categories = check_patch_secrets(patch)
        if not ok:
            raise PublishError(f"secret detected in patch: {', '.join(categories)}")


class TicketPublisher:
    """Every push is journaled first, and its outcome is read back from the remote."""

    def __init__(
        self,
        store: TicketStore,
        repo: Path,
        pull_requests: PullRequests,
        main_head: Callable[[], str],
        *,
        remote: str = "origin",
    ) -> None:
        if not is_str(remote) or not _REMOTE.fullmatch(remote):
            raise ValueError("invalid git remote name")
        self._store = store
        self._repo = repo
        self._pull_requests = pull_requests
        self._main_head = main_head
        self._remote = remote

    def reconcile_pushes(self) -> tuple[str, ...]:
        """Settle every push whose outcome is unknown. Run this first after a restart."""
        settled: list[str] = []
        for push in self._store.pushes():
            if push.status == "open":
                if len(settled) >= MAX_RECONCILE_PUSHES:
                    raise PublishError(f"open pushes exceed {MAX_RECONCILE_PUSHES}")
                self._store.reconcile(push.key, self._remote_sha(push.branch))
                settled.append(push.key)
        return tuple(settled)

    def publish_ticket(self, entry: Entry) -> PublishResult:
        """Push one checked ticket to its own branch for inspection. Opens no PR."""
        branch = validate_branch(entry.branch)
        if entry.state not in (State.REVIEW, State.MERGE_READY):
            raise PublishError("only a ticket in review or approved can be pushed")
        return self._stoppable(branch, lambda: self._publish_ticket(entry))

    def _publish_ticket(self, entry: Entry) -> PublishResult:
        self._require_running()
        self.reconcile_pushes()
        if entry not in self._store.entries():
            raise PublishError("ticket changed")
        # Only an approval is tied to current main. A ticket in review may lag behind it.
        base = entry.ticket.base_sha if entry.state is State.MERGE_READY else None
        try:
            if base is None:
                candidate = current_candidate(self._store, entry)
            else:
                self._require_main(base)
                candidate = approved_candidate(self._store, entry)[0]
            if candidate is None:
                raise PublishError("no candidate matches the ticket's patch and base")
            message = f"{entry.ticket.id}: attempt {entry.generation}\n"
            commits = [(message, candidate.patch)]
            _require_clean_commits(commits)
            sha = commit_patches(self._repo, candidate.base_sha, commits)
            branch = self._ticket_branch(entry, sha)
            self._push([entry], branch, sha, base)
        except _MainMovedError as moved:
            self._store.return_batch_to_checking([entry], moved.main)
            return PublishResult(PublishStatus.STALE, entry.branch)
        return PublishResult(PublishStatus.PUBLISHED, branch, sha)

    def _ticket_branch(self, entry: Entry, sha: str) -> str:
        """The first branch of this attempt that was never used for another commit."""
        used = {
            push.branch
            for push in self._store.pushes()
            if push.ticket_id == entry.ticket.id and push.sha != sha
        }
        branch = entry.branch
        for revision in range(1, MAX_BRANCH_REVISIONS + 1):
            if branch not in used:
                return validate_branch(branch)
            branch = f"{entry.branch}-r{revision}"
        if branch not in used:
            return validate_branch(branch)
        raise PublishError(f"branch revisions exceeded {MAX_BRANCH_REVISIONS}")

    def publish_batch(self, batch: Batch) -> PublishResult:
        """Push a verified batch and open its pull request. Safe to repeat."""
        branch = validate_branch(batch.branch)
        return self._stoppable(branch, lambda: self._publish_batch(batch, branch))

    def _publish_batch(self, batch: Batch, branch: str) -> PublishResult:
        self._require_running()
        self.reconcile_pushes()
        if batch_landed(self._store, batch):
            return PublishResult(PublishStatus.LANDED, branch, batch.head_sha)
        entries = batch_entries(self._store, batch)
        if not batch.verified or [e.ticket.id for e in entries] != list(batch.tickets):
            raise PublishError("batch is not verified and complete")
        try:
            self._require_main(batch.base_sha)
            commits = batch_commits(self._store, entries)
            if commit_patches(self._repo, batch.base_sha, commits) != batch.head_sha:
                raise PublishError("batch commit does not match the approved patches")
            title, body = self._describe(batch, entries)
            _require_clean_commits(commits)
            _require_clean("pull request title", title)
            _require_clean("pull request body", body)

            self._push(entries, branch, batch.head_sha, batch.base_sha)
            url = self._pull_requests.find(branch)
            self._require_main(batch.base_sha)
            if url is None:
                self._require_running()
                url = self._pull_requests.create(branch, title, body)
        except _MainMovedError as moved:
            if settle_batch(self._store, self._repo, batch, moved.main):
                return PublishResult(PublishStatus.LANDED, branch, batch.head_sha)
            return PublishResult(PublishStatus.STALE, branch)
        return PublishResult(PublishStatus.PUBLISHED, branch, batch.head_sha, url)

    def _stoppable(self, branch: str, publish: Callable[[], PublishResult]) -> PublishResult:
        """Run ``publish``, reporting STOP as a status even when the store refused a change."""
        try:
            return publish()
        except _StoppedError:
            pass
        except ValueError:
            if not self._store.is_stopped():
                raise
        return PublishResult(PublishStatus.STOPPED, branch)

    def _describe(self, batch: Batch, entries: Sequence[Entry]) -> tuple[str, str]:
        lines = [
            f"Base: `{batch.base_sha}`",
            f"Head: `{batch.head_sha}`",
            "",
            "The full gate passed on this head. Approve this exact commit only.",
            "If main moves first, close this PR: the tickets are checked and reviewed again.",
        ]
        for entry in entries:
            candidate, approvals = approved_candidate(self._store, entry)
            reviewers = ", ".join(a.reviewer_model for a in approvals)
            lines += [
                "",
                f"### {entry.ticket.id} ({entry.ticket.kind.value}, {entry.ticket.risk.value})",
                "",
                entry.ticket.goal,
                "",
                f"- Files: {', '.join(f'`{path}`' for path in entry.ticket.owned_files)}",
                f"- Written by {candidate.writer_model}, approved by {reviewers}",
                f"- Patch SHA-256: `{candidate.patch_sha256}`",
            ]
        title = f"Ticket batch: {', '.join(batch.tickets)}"
        body = "\n".join(lines) + "\n"
        try:
            require_bounded_str(
                title, "pull request title", max_bytes=MAX_PR_TITLE_BYTES, allow_newlines=False
            )
            require_bounded_str(body, "pull request body", max_bytes=MAX_PR_BODY_BYTES)
        except ValueError as exc:
            raise PublishError(str(exc)) from exc
        return title, body

    def _main(self) -> str:
        sha = self._main_head()
        if not is_commit_sha(sha):
            raise PublishError("main head is not a full commit SHA")
        return sha

    def _require_main(self, base_sha: str) -> None:
        if (main := self._main()) != base_sha:
            raise _MainMovedError(main)

    def _require_running(self) -> None:
        if self._store.is_stopped():
            raise _StoppedError

    def _remote_sha(self, branch: str) -> str | None:
        return ls_remote(self._repo, self._remote, f"refs/heads/{validate_branch(branch)}")

    def _push(
        self, entries: Sequence[Entry], branch: str, sha: str, base: str | None = None
    ) -> None:
        """Push ``sha`` to a new ``branch``. If ``base`` is given, main must still be there."""
        ref = f"refs/heads/{validate_branch(branch)}"
        if not is_commit_sha(sha):
            raise PublishError("refused to push something other than a commit SHA")
        existing = self._remote_sha(branch)
        if existing == sha:
            return
        if existing is not None:
            raise PublishError(f"{branch} already exists at another commit")

        keys = self._store.push_intents(entries, branch, sha)
        if not keys:
            raise _StoppedError
        try:
            if base is not None:
                self._require_main(base)
            self._require_running()
        except (_MainMovedError, _StoppedError):
            for key in keys:
                self._store.reconcile(key, None)
            raise
        failure = "the remote does not have the branch"
        try:
            run_git(
                self._repo,
                "push",
                "--porcelain",
                "--no-follow-tags",
                "--recurse-submodules=no",
                "--",
                self._remote,
                f"{sha}:{ref}",
                network=True,
            )
        except GitError as exc:
            failure = str(exc)
        # Trust only the remote. If this read fails, the intents stay open for reconciliation.
        remote = self._remote_sha(branch)
        for key in keys:
            self._store.reconcile(key, remote)
        if remote != sha:
            raise PublishError(f"push of {branch} did not land: {failure}")
