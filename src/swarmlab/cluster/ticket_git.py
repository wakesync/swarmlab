"""Git plumbing shared by the batch builder and the branch publisher.

Commits are built in a private index, so no working tree or existing ref changes.
They are deterministic: the same base, messages and patches always give the same SHA.
The publisher relies on that to rebuild a batch from approved patches and compare.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from swarmlab.cluster._ticket_bounded import (
    MAX_SUBPROCESS_ARGS,
    MAX_SUBPROCESS_STDERR_BYTES,
    MAX_SUBPROCESS_STDIN_BYTES,
    MAX_SUBPROCESS_STDOUT_BYTES,
    MAX_SUBPROCESS_TIMEOUT_S,
    SubprocessOutputLimitError,
    is_bytes,
    is_str,
    require_bounded_str,
    require_finite_float,
    run_bounded,
)
from swarmlab.cluster.ticket_agent import safe_scrub

__all__ = [
    "MAX_BRANCH_LEN",
    "MAX_COMMIT_BATCH_ITEMS",
    "MAX_COMMIT_MESSAGE_BYTES",
    "MAX_GIT_ARGS",
    "MAX_GIT_STDERR_BYTES",
    "MAX_GIT_STDIN_BYTES",
    "MAX_GIT_STDOUT_BYTES",
    "MAX_GIT_TIMEOUT_S",
    "MAX_LANDED_PATHS",
    "MAX_LANDED_PATH_BATCH",
    "MAX_LANDED_PATH_BYTES",
    "MAX_LANDED_SCAN_COMMITS",
    "MAX_PATCH_BYTES",
    "GitError",
    "commit_patches",
    "create_branch",
    "fetch_main_head",
    "fresh_checkout",
    "is_commit_sha",
    "landed_in",
    "ls_remote",
    "run_git",
]

MAX_GIT_TIMEOUT_S = MAX_SUBPROCESS_TIMEOUT_S
MAX_GIT_STDOUT_BYTES = MAX_SUBPROCESS_STDOUT_BYTES
MAX_GIT_STDERR_BYTES = MAX_SUBPROCESS_STDERR_BYTES
MAX_GIT_STDIN_BYTES = MAX_SUBPROCESS_STDIN_BYTES
MAX_GIT_ARGS = MAX_SUBPROCESS_ARGS - 3
MAX_COMMIT_BATCH_ITEMS = 64
MAX_COMMIT_MESSAGE_BYTES = 64 * 1024
MAX_PATCH_BYTES = 4 * 1024 * 1024
MAX_BRANCH_LEN = 256
MAX_LANDED_PATHS = 1024
MAX_LANDED_PATH_BATCH = 256
MAX_LANDED_PATH_BYTES = 4096
MAX_LANDED_SCAN_COMMITS = 2048

_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_BRANCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*(?:/[A-Za-z0-9][A-Za-z0-9_-]*)*")
_REMOTE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_SUBCOMMAND = re.compile(r"[a-z][a-z0-9-]{0,63}")
_TIMESTAMP = re.compile(r"-?[0-9]{1,12}")
_ALLOWED_LEADING_FLAGS = frozenset({"--literal-pathspecs"})
_IDENTITY = ("SwarmLab Ticket Batch", "ticket-batch@swarmlab.invalid")


class GitError(RuntimeError):
    """A git command failed. ``timed_out`` means its effect on a remote is unknown."""

    def __init__(self, message: str, *, timed_out: bool = False) -> None:
        super().__init__(message)
        self.timed_out = timed_out


def is_commit_sha(value: str) -> bool:
    return is_str(value) and _SHA.fullmatch(value) is not None


def _validate_branch_name(branch: object) -> str:
    if (
        not isinstance(branch, str)
        or not branch
        or len(branch) > MAX_BRANCH_LEN
        or ".." in branch
        or "@{" in branch
        or branch.endswith(".lock")
        or not _BRANCH.fullmatch(branch)
    ):
        raise GitError(f"refused branch name {safe_scrub(str(branch))[:100]!r}")
    return branch


def _validate_remote_name(remote: object) -> str:
    if not isinstance(remote, str) or not _REMOTE.fullmatch(remote):
        raise GitError("invalid remote name")
    return remote


def _validate_git_args(args: tuple[str, ...]) -> str:
    if not args or len(args) > MAX_GIT_ARGS:
        raise GitError(f"git command requires 1..{MAX_GIT_ARGS} arguments")
    for item in args:
        if not is_str(item) or "\x00" in item:
            raise GitError("git arguments must be strings without NUL bytes")
    index = 0
    while index < len(args) and args[index] in _ALLOWED_LEADING_FLAGS:
        index += 1
    if index >= len(args):
        raise GitError("git subcommand is required")
    subcommand = args[index]
    if subcommand.startswith("-") or not _SUBCOMMAND.fullmatch(subcommand):
        raise GitError(f"refused git subcommand {safe_scrub(subcommand)[:64]!r}")
    return subcommand


def run_git(
    repo: Path,
    *args: str,
    data: bytes | None = None,
    env: Mapping[str, str] | None = None,
    network: bool = False,
    timeout: float = 120,
) -> bytes:
    """Run git without hooks. Only ``network`` commands see user config and credentials."""
    subcommand = _validate_git_args(args)
    timeout_s = require_finite_float(
        timeout, "timeout", min_value=0.0, max_value=MAX_GIT_TIMEOUT_S, strict_min=True
    )
    if data is not None:
        if not is_bytes(data):
            raise GitError("git stdin payload must be bytes")
        if len(data) > MAX_GIT_STDIN_BYTES:
            raise GitError(f"git {subcommand} stdin exceeds {MAX_GIT_STDIN_BYTES} bytes")
    if network:
        base = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        base["GIT_TERMINAL_PROMPT"] = "0"
    else:
        base = {
            "PATH": os.defpath,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CEILING_DIRECTORIES": str(repo.resolve().parent),
        }
    base["GIT_NO_REPLACE_OBJECTS"] = "1"
    try:
        return run_bounded(
            ("git", "-c", f"core.hooksPath={os.devnull}", *args),
            cwd=repo,
            data=data,
            timeout=timeout_s,
            check=True,
            env={**base, **(env or {})},
            max_stdout_bytes=MAX_GIT_STDOUT_BYTES,
            max_stderr_bytes=MAX_GIT_STDERR_BYTES,
            max_stdin_bytes=MAX_GIT_STDIN_BYTES,
        ).stdout
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"git {subcommand} timed out", timed_out=True) from exc
    except SubprocessOutputLimitError as exc:
        raise GitError(f"git {subcommand} output exceeded limit") from exc
    except subprocess.CalledProcessError as exc:
        detail = safe_scrub(bytes(exc.stderr or b"").decode("utf-8", "replace"), limit=2000)
        raise GitError(f"git {subcommand} failed: {detail.strip()}") from exc
    except OSError as exc:
        raise GitError(f"git {subcommand} failed: {type(exc).__name__}") from exc


def commit_patches(repo: Path, base_sha: str, items: Sequence[tuple[str, str]]) -> str:
    """Stack one commit per ``(message, patch)`` on ``base_sha`` and return the last SHA."""
    if not is_commit_sha(base_sha) or not items:
        raise GitError("a full base SHA and at least one patch are required")
    if len(items) > MAX_COMMIT_BATCH_ITEMS:
        raise GitError(f"commit batch exceeds {MAX_COMMIT_BATCH_ITEMS} items")
    encoded_items: list[tuple[bytes, bytes]] = []
    for message, patch in items:
        try:
            msg_str = require_bounded_str(
                message, "commit message", max_bytes=MAX_COMMIT_MESSAGE_BYTES
            )
            patch_str = require_bounded_str(patch, "patch", max_bytes=MAX_PATCH_BYTES)
        except ValueError as exc:
            raise GitError(str(exc)) from exc
        encoded_items.append((msg_str.encode("utf-8"), patch_str.encode("utf-8")))
    stamp = run_git(repo, "show", "-s", "--format=%ct", base_sha).decode().strip()
    if not _TIMESTAMP.fullmatch(stamp):
        raise GitError("unexpected base commit timestamp")
    name, email = _IDENTITY
    env = {
        f"GIT_{role}_{field}": value
        for role in ("AUTHOR", "COMMITTER")
        for field, value in (("NAME", name), ("EMAIL", email), ("DATE", f"@{stamp} +0000"))
    }
    with tempfile.TemporaryDirectory(prefix="ticket-index-") as temp:
        env["GIT_INDEX_FILE"] = str(Path(temp) / "index")
        run_git(repo, "read-tree", base_sha, env=env)
        head = base_sha
        for msg_bytes, patch_bytes in encoded_items:
            run_git(
                repo,
                "apply",
                "--cached",
                "--whitespace=nowarn",
                "-",
                data=patch_bytes,
                env=env,
            )
            tree = run_git(repo, "write-tree", env=env).decode().strip()
            if not is_commit_sha(tree):
                raise GitError("unexpected git tree object ID")
            commit = run_git(repo, "commit-tree", tree, "-p", head, data=msg_bytes, env=env)
            head = commit.decode().strip()
            if not is_commit_sha(head):
                raise GitError("unexpected git commit object ID")
    return head


def create_branch(repo: Path, branch: str, sha: str) -> None:
    """Create ``branch`` at ``sha``. An existing branch must already be there."""
    _validate_branch_name(branch)
    if not is_commit_sha(sha):
        raise GitError("a full commit SHA is required")
    ref = f"refs/heads/{branch}"
    found = run_git(repo, "for-each-ref", "--format=%(objectname)", "--", ref).decode().split()
    if found == [sha]:
        return
    if found:
        raise GitError(f"{branch} already exists at another commit")
    run_git(repo, "update-ref", ref, sha, "0" * len(sha))


@contextmanager
def fresh_checkout(repo: Path, sha: str) -> Generator[Path]:
    """Check out ``sha`` in a disposable clone with its own refs and no remote."""
    if not is_commit_sha(sha):
        raise GitError("a full commit SHA is required")
    try:
        resolved = repo.resolve(strict=True)
    except OSError as exc:
        raise GitError("repository path does not exist") from exc
    if not resolved.is_dir():
        raise GitError("repository path is not a directory")
    source = str(resolved)
    if "\x00" in source or source.startswith("-"):
        raise GitError("invalid repository source path")
    with tempfile.TemporaryDirectory(prefix="ticket-batch-") as temp:
        root = Path(temp) / "repo"
        run_git(
            Path(temp),
            "clone",
            "-q",
            "--shared",
            "--no-checkout",
            "--no-tags",
            "--",
            source,
            str(root),
        )
        run_git(root, "remote", "remove", "origin")
        run_git(root, "checkout", "-q", "--detach", sha, "--")
        yield root


def ls_remote(repo: Path, remote: str, ref: str) -> str | None:
    """Return the SHA of one exact remote ref, or ``None`` when it does not exist."""
    _validate_remote_name(remote)
    if not is_str(ref) or not ref.startswith("refs/heads/"):
        raise GitError("invalid remote or ref")
    _validate_branch_name(ref.removeprefix("refs/heads/"))
    output = run_git(repo, "ls-remote", "--", remote, ref, network=True).decode()
    for line in output.splitlines():
        sha, _, name = line.partition("\t")
        if name == ref and is_commit_sha(sha):
            return sha
    return None


def fetch_main_head(repo: Path, remote: str = "origin") -> str:
    """Return the remote ``main`` SHA after making sure its commit is available locally."""
    _validate_remote_name(remote)
    sha = ls_remote(repo, remote, "refs/heads/main")
    if sha is None:
        raise GitError("remote main not found")
    try:
        run_git(repo, "cat-file", "-e", f"{sha}^{{commit}}")
    except GitError:
        run_git(repo, "fetch", "-q", "--no-tags", "--", remote, sha, network=True)
    return sha


def _validate_paths(paths: Sequence[str]) -> tuple[str, ...]:
    if len(paths) > MAX_LANDED_PATHS:
        raise GitError(f"path count exceeds {MAX_LANDED_PATHS}")
    validated: list[str] = []
    for path in paths:
        try:
            checked = require_bounded_str(
                path, "git path", max_bytes=MAX_LANDED_PATH_BYTES, allow_newlines=False
            )
        except ValueError as exc:
            raise GitError(str(exc)) from exc
        validated.append(checked)
    return tuple(validated)


def _path_chunks(paths: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    unique = tuple(dict.fromkeys(paths))
    return tuple(
        unique[i : i + MAX_LANDED_PATH_BATCH] for i in range(0, len(unique), MAX_LANDED_PATH_BATCH)
    )


def _blobs(repo: Path, sha: str, paths: Sequence[str]) -> bytes:
    if not is_commit_sha(sha):
        raise GitError("a full commit SHA is required")
    checked = _validate_paths(paths)
    if not checked:
        raise GitError("at least one path is required")
    records: set[bytes] = set()
    total_bytes = 0
    for chunk in _path_chunks(checked):
        out = run_git(repo, "--literal-pathspecs", "ls-tree", "-r", "-z", sha, "--", *chunk)
        for rec in out.split(b"\0"):
            if not rec or rec in records:
                continue
            total_bytes += len(rec) + 1
            if total_bytes > MAX_GIT_STDOUT_BYTES:
                raise GitError("git ls-tree output exceeded limit")
            records.add(rec)
    return b"\0".join(sorted(records))


def landed_in(
    repo: Path, base_sha: str, head_sha: str, main_sha: str, paths: Sequence[str]
) -> bool:
    """True if some main commit after ``base_sha`` holds ``paths`` exactly as ``head_sha`` does.

    Comparing content rather than ancestry also recognizes squash and rebase merges.
    History lookup filters to commits touching ``paths`` (chunked under the argv cap)
    and inspects at most ``MAX_LANDED_SCAN_COMMITS`` recent matching commits so long
    unrelated history never wedges settlement while keeping git I/O strictly bounded.
    """
    if not (is_commit_sha(base_sha) and is_commit_sha(head_sha) and is_commit_sha(main_sha)):
        raise GitError("full commit SHAs are required")
    checked = _validate_paths(paths)
    if not checked:
        return False
    wanted = _blobs(repo, head_sha, checked)
    if wanted == _blobs(repo, base_sha, checked):
        return False
    per_chunk: list[list[str]] = []
    for chunk in _path_chunks(checked):
        commits_raw = run_git(
            repo,
            "--literal-pathspecs",
            "rev-list",
            "--first-parent",
            "--max-count",
            str(MAX_LANDED_SCAN_COMMITS),
            f"{base_sha}..{main_sha}",
            "--",
            *chunk,
        )
        chunk_commits = commits_raw.decode().split()
        for sha in chunk_commits:
            if not is_commit_sha(sha):
                raise GitError("unexpected commit SHA from rev-list")
        if chunk_commits:
            per_chunk.append(chunk_commits)
    commits: list[str] = []
    seen: set[str] = set()
    for depth in range(MAX_LANDED_SCAN_COMMITS):
        if len(commits) >= MAX_LANDED_SCAN_COMMITS:
            break
        added = False
        for chunk_commits in per_chunk:
            if depth < len(chunk_commits):
                added = True
                sha = chunk_commits[depth]
                if sha not in seen:
                    seen.add(sha)
                    commits.append(sha)
                    if len(commits) >= MAX_LANDED_SCAN_COMMITS:
                        break
        if not added:
            break
    return any(_blobs(repo, sha, checked) == wanted for sha in commits)
