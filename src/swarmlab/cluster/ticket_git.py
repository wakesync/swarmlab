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

from swarmlab.cluster.ticket_agent import safe_scrub

__all__ = [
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

_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_BRANCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*(?:/[A-Za-z0-9][A-Za-z0-9_-]*)*")
_REMOTE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_IDENTITY = ("SwarmLab Ticket Batch", "ticket-batch@swarmlab.invalid")


class GitError(RuntimeError):
    """A git command failed. ``timed_out`` means its effect on a remote is unknown."""

    def __init__(self, message: str, *, timed_out: bool = False) -> None:
        super().__init__(message)
        self.timed_out = timed_out


def is_commit_sha(value: str) -> bool:
    return _SHA.fullmatch(value) is not None


def run_git(
    repo: Path,
    *args: str,
    data: bytes | None = None,
    env: Mapping[str, str] | None = None,
    network: bool = False,
    timeout: float = 120,
) -> bytes:
    """Run git without hooks. Only ``network`` commands see user config and credentials."""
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
        return subprocess.run(
            ("git", "-c", f"core.hooksPath={os.devnull}", *args),
            cwd=repo,
            input=data,
            stdin=subprocess.DEVNULL if data is None else None,
            capture_output=True,
            check=True,
            timeout=timeout,
            env={**base, **(env or {})},
        ).stdout
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"git {args[0]} timed out", timed_out=True) from exc
    except subprocess.CalledProcessError as exc:
        detail = safe_scrub(bytes(exc.stderr or b"").decode("utf-8", "replace"), limit=2000)
        raise GitError(f"git {args[0]} failed: {detail.strip()}") from exc


def commit_patches(repo: Path, base_sha: str, items: Sequence[tuple[str, str]]) -> str:
    """Stack one commit per ``(message, patch)`` on ``base_sha`` and return the last SHA."""
    if not is_commit_sha(base_sha) or not items:
        raise GitError("a full base SHA and at least one patch are required")
    stamp = run_git(repo, "show", "-s", "--format=%ct", base_sha).decode().strip()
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
        for message, patch in items:
            run_git(
                repo,
                "apply",
                "--cached",
                "--whitespace=nowarn",
                "-",
                data=patch.encode("utf-8"),
                env=env,
            )
            tree = run_git(repo, "write-tree", env=env).decode().strip()
            commit = run_git(
                repo, "commit-tree", tree, "-p", head, data=message.encode("utf-8"), env=env
            )
            head = commit.decode().strip()
    return head


def create_branch(repo: Path, branch: str, sha: str) -> None:
    """Create ``branch`` at ``sha``. An existing branch must already be there."""
    if not _BRANCH.fullmatch(branch):
        raise GitError(f"refused branch name {safe_scrub(branch)[:100]!r}")
    if not is_commit_sha(sha):
        raise GitError("a full commit SHA is required")
    ref = f"refs/heads/{branch}"
    found = run_git(repo, "for-each-ref", "--format=%(objectname)", ref).decode().split()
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
    with tempfile.TemporaryDirectory(prefix="ticket-batch-") as temp:
        root = Path(temp) / "repo"
        source = str(repo.resolve())
        run_git(
            Path(temp), "clone", "-q", "--shared", "--no-checkout", "--no-tags", source, str(root)
        )
        run_git(root, "remote", "remove", "origin")
        run_git(root, "checkout", "-q", "--detach", sha, "--")
        yield root


def ls_remote(repo: Path, remote: str, ref: str) -> str | None:
    """Return the SHA of one exact remote ref, or ``None`` when it does not exist."""
    if not _REMOTE.fullmatch(remote) or not ref.startswith("refs/heads/"):
        raise GitError("invalid remote or ref")
    output = run_git(repo, "ls-remote", remote, ref, network=True).decode()
    for line in output.splitlines():
        sha, _, name = line.partition("\t")
        if name == ref and is_commit_sha(sha):
            return sha
    return None


def fetch_main_head(repo: Path, remote: str = "origin") -> str:
    """Return the remote ``main`` SHA after making sure its commit is available locally."""
    sha = ls_remote(repo, remote, "refs/heads/main")
    if sha is None:
        raise GitError("remote main not found")
    try:
        run_git(repo, "cat-file", "-e", f"{sha}^{{commit}}")
    except GitError:
        run_git(repo, "fetch", "-q", "--no-tags", remote, sha, network=True)
    return sha


def _blobs(repo: Path, sha: str, paths: Sequence[str]) -> bytes:
    return run_git(repo, "--literal-pathspecs", "ls-tree", "-r", "-z", sha, "--", *paths)


def landed_in(
    repo: Path, base_sha: str, head_sha: str, main_sha: str, paths: Sequence[str]
) -> bool:
    """True if some main commit after ``base_sha`` holds ``paths`` exactly as ``head_sha`` does.

    Comparing content rather than ancestry also recognizes squash and rebase merges.
    """
    wanted = _blobs(repo, head_sha, paths)
    if wanted == _blobs(repo, base_sha, paths):
        return False
    commits = run_git(repo, "rev-list", "--first-parent", f"{base_sha}..{main_sha}")
    return any(_blobs(repo, sha, paths) == wanted for sha in commits.decode().split())
