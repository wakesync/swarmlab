"""The only ticket component that writes to the remote. It can create branches and PRs.

It pushes ``ticket/<id>/<attempt>`` and ``batch/<id>`` branches without force, and opens
pull requests for a human to approve. It has no way to land one. That limit is also a
matter of credentials: protect main and give this process a token that cannot bypass it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol, cast

from swarmlab.cluster.ticket_agent import check_patch_secrets, safe_scrub
from swarmlab.cluster.ticket_batch import (
    Batch,
    batch_commits,
    batch_entries,
    return_to_checking,
)
from swarmlab.cluster.ticket_git import (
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
    "GhPullRequests",
    "PublishError",
    "PublishResult",
    "PublishStatus",
    "PullRequests",
    "TicketPublisher",
    "validate_branch",
]

_BRANCH = re.compile(
    r"ticket/[A-Za-z0-9][A-Za-z0-9_-]{0,63}/[1-9][0-9]{0,8}|batch/[A-Za-z0-9][A-Za-z0-9_-]{0,63}"
)
_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_][A-Za-z0-9._-]*")


class PublishError(RuntimeError):
    """Publishing was refused or failed."""


class _StoppedError(Exception):
    pass


def validate_branch(branch: str) -> str:
    """Return ``branch`` if this process may push it, otherwise raise."""
    if not _BRANCH.fullmatch(branch):
        raise PublishError(f"refused branch name {safe_scrub(branch)[:100]!r}")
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

    def __init__(self, repository: str) -> None:
        if not _REPOSITORY.fullmatch(repository):
            raise ValueError("repository must be owner/name")
        self._repository = repository

    def find(self, branch: str) -> str | None:
        head = validate_branch(branch)
        output = self._gh("list", "--head", head, "--state", "open", "--json", "url")
        try:
            rows = cast(list[dict[str, str]], json.loads(output))
            return rows[0]["url"] if rows else None
        except (ValueError, KeyError, TypeError) as exc:
            raise PublishError("unexpected gh output") from exc

    def create(self, branch: str, title: str, body: str) -> str:
        head = validate_branch(branch)
        return self._gh(
            "create", "--head", head, f"--title={title}", "--body-file", "-", data=body
        ).strip()

    def _gh(self, action: str, *args: str, data: str = "") -> str:
        argv = ("gh", "pr", action, "--repo", self._repository, "--base", "main", *args)
        try:
            return subprocess.run(
                argv,
                input=data,
                capture_output=True,
                check=True,
                text=True,
                timeout=120,
                env={**os.environ, "GH_PROMPT_DISABLED": "1"},
            ).stdout
        except subprocess.CalledProcessError as exc:
            detail = safe_scrub(str(exc.stderr), limit=2000).strip()
            raise PublishError(f"gh pr {action} failed: {detail}") from exc
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PublishError(f"gh pr {action} failed: {type(exc).__name__}") from exc


class PublishStatus(StrEnum):
    PUBLISHED = "published"
    # Main moved. Nothing was pushed and the tickets went back to checking.
    STALE = "stale"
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
    for message, patch in commits:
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
                self._store.reconcile(push.key, self._remote_sha(push.branch))
                settled.append(push.key)
        return tuple(settled)

    def publish_ticket(self, entry: Entry) -> PublishResult:
        """Push one checked ticket to its own branch for inspection. Opens no PR."""
        branch = validate_branch(entry.branch)
        if entry.state not in (State.REVIEW, State.MERGE_READY):
            raise PublishError("only a ticket in review or approved can be pushed")
        if self._store.is_stopped():
            return PublishResult(PublishStatus.STOPPED, branch)
        self.reconcile_pushes()
        if entry not in self._store.entries():
            raise PublishError("ticket changed")
        if entry.state is State.MERGE_READY and (main := self._main()) != entry.ticket.base_sha:
            return_to_checking(self._store, entry, main)
            return PublishResult(PublishStatus.STALE, branch)
        candidate = (
            approved_candidate(self._store, entry)[0]
            if entry.state is State.MERGE_READY
            else current_candidate(self._store, entry)
        )
        if candidate is None:
            raise PublishError("no candidate matches the ticket's patch and base")
        message = f"{entry.ticket.id}: attempt {entry.generation}\n"
        commits = [(message, candidate.patch)]
        _require_clean_commits(commits)
        sha = commit_patches(self._repo, candidate.base_sha, commits)
        try:
            self._push([entry], branch, sha)
        except _StoppedError:
            return PublishResult(PublishStatus.STOPPED, branch)
        return PublishResult(PublishStatus.PUBLISHED, branch, sha)

    def publish_batch(self, batch: Batch) -> PublishResult:
        """Push a verified batch and open its pull request. Safe to repeat."""
        branch = validate_branch(batch.branch)
        try:
            self._require_running()
            self.reconcile_pushes()
            entries = batch_entries(self._store, batch)
            if not batch.verified or [e.ticket.id for e in entries] != list(batch.tickets):
                raise PublishError("batch is not verified and complete")
            main = self._main()
            if main != batch.base_sha:
                for entry in entries:
                    return_to_checking(self._store, entry, main)
                return PublishResult(PublishStatus.STALE, branch)

            commits = batch_commits(self._store, entries)
            if commit_patches(self._repo, main, commits) != batch.head_sha:
                raise PublishError("batch commit does not match the approved patches")
            title, body = self._describe(batch, entries)
            _require_clean_commits(commits)
            _require_clean("pull request title", title)
            _require_clean("pull request body", body)

            self._push(entries, branch, batch.head_sha)
            url = self._pull_requests.find(branch)
            if url is None:
                self._require_running()
                url = self._pull_requests.create(branch, title, body)
        except _StoppedError:
            return PublishResult(PublishStatus.STOPPED, branch)
        return PublishResult(PublishStatus.PUBLISHED, branch, batch.head_sha, url)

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
        return f"Ticket batch: {', '.join(batch.tickets)}", "\n".join(lines) + "\n"

    def _main(self) -> str:
        sha = self._main_head()
        if not is_commit_sha(sha):
            raise PublishError("main head is not a full commit SHA")
        return sha

    def _require_running(self) -> None:
        if self._store.is_stopped():
            raise _StoppedError

    def _remote_sha(self, branch: str) -> str | None:
        return ls_remote(self._repo, self._remote, f"refs/heads/{validate_branch(branch)}")

    def _push(self, entries: Sequence[Entry], branch: str, sha: str) -> None:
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
        failure = "the remote does not have the branch"
        if self._store.is_stopped():
            for key in keys:
                self._store.reconcile(key, None)
            raise _StoppedError
        try:
            run_git(
                self._repo,
                "push",
                "--porcelain",
                "--no-follow-tags",
                "--recurse-submodules=no",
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
