"""Offline OSS micro-repos. Run untrusted patches only inside a disposable guest."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PACK = Path(__file__).resolve().parents[3] / "problems/oss-ticket-pack-v1"
TRAIN = ("query", "release", "settings", "backoff", "records", "patcher", "routes", "chunks")
HELD_OUT = ("ledger", "window", "calendar_run", "pointer")


def _git(repo: Path, *args: str, patch: bytes = b"") -> bytes:
    env = {"PATH": os.environ["PATH"], "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "Ticket Pack"
        env[f"GIT_{role}_EMAIL"] = "pack@example.invalid"
        env[f"GIT_{role}_DATE"] = "2025-01-01T00:00:00Z"
    return subprocess.run(
        ["git", *args], cwd=repo, env=env, input=patch, capture_output=True, check=True, timeout=10
    ).stdout


def materialize_ticket(ticket_id: str, repo: Path) -> Path:
    """Create a fresh, pinned worker checkout without grader-only cases."""
    if ticket_id not in TRAIN + HELD_OUT:
        raise ValueError(ticket_id)
    fixture = PACK / ticket_id
    meta = json.loads((fixture / "ticket.json").read_bytes())
    held = ticket_id in HELD_OUT
    if meta["never_train"] is not held or meta["split"] != ("held_out" if held else "train"):
        raise ValueError("split drift")
    repo.mkdir(parents=True)
    _git(repo, "init", "--template=", "--object-format=sha1", "-b", "main")
    for name in ("ticket.json", f"{ticket_id}.py", "public.py", "regression.py"):
        source = fixture / (name if name == "ticket.json" else name + ".txt")
        (repo / name).write_bytes(source.read_bytes())
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", ticket_id)
    pins = json.loads((PACK / "bases.json").read_bytes())
    if _git(repo, "rev-parse", "HEAD").decode().strip() != pins[ticket_id]:
        raise ValueError("base drift")
    return repo


def _suite(repo: Path, name: str, *, regression: bool = False) -> bool:
    # Require completion, not merely exit(0) during import.
    script = f"import runpy; runpy.run_path('{name}.py'); print('completed')"
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-c", script],
        cwd=repo,
        env={"PYTHONHASHSEED": "0"},
        capture_output=True,
        timeout=5,
    )
    if regression:
        return result.returncode == 1 and b"AssertionError" in result.stderr
    return result.returncode == 0 and result.stdout.splitlines()[-1:] == [b"completed"]


def verify_ticket_patch(ticket_id: str, patch_diff: str) -> bool:
    """Grade a unified diff in a fresh repo. This executes code, not a sandbox."""
    try:
        with TemporaryDirectory() as tmp:
            repo = materialize_ticket(ticket_id, Path(tmp) / "repo")
            if not _suite(repo, "public") or not _suite(repo, "regression", regression=True):
                return False
            # Apply only to the index. Export just the allowed regular blob, never
            # candidate paths, links, test files or mode changes.
            _git(repo, "apply", "--cached", "-", patch=patch_diff.encode())
            name = f"{ticket_id}.py"
            if _git(repo, "diff", "--cached", "--name-only", "-z") != name.encode() + b"\0":
                return False
            if not _git(repo, "ls-files", "-s", name).startswith(b"100644 "):
                return False
            source = _git(repo, "show", ":" + name)
            (repo / name).write_bytes(source)
            (repo / "hidden.py").write_bytes((PACK / ticket_id / "hidden.py.txt").read_bytes())
            frozen = {p: p.read_bytes() for p in repo.iterdir() if p.is_file()}
            for suite in ("regression", "public", "hidden"):
                if not _suite(repo, suite) or any(
                    p.is_symlink() or p.read_bytes() != data for p, data in frozen.items()
                ):
                    return False
            return True
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
