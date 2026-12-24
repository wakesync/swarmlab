"""Offline OSS micro-repos. Local subprocess isolation is not a sandbox.

Production requires a Firecracker Witness boundary with a separate candidate UID,
no access to parent memory, pack mounts or credentials, and resource limits.
Only individual call inputs cross that boundary, never expected values."""

import hashlib
import hmac
import json
import os
import secrets
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

PACK = Path(__file__).resolve().parents[3] / "problems/oss-ticket-pack-v1"
TRAIN = ("query", "release", "settings", "backoff", "records", "patcher", "routes", "chunks")
HELD_OUT = ("ledger", "window", "calendar_run", "pointer")


@dataclass(frozen=True)
class TicketResult:
    """One verifier result. It is true only for an accepted submission.

    ``infra_error`` is set when the verifier itself failed. The submission is then
    unmeasured, not wrong.
    """

    passed: bool
    failures: tuple[dict[str, object], ...] = ()
    infra_error: str | None = None

    def __bool__(self) -> bool:
        return self.passed


class _InfraError(RuntimeError):
    """The pinned pack no longer behaves as pinned, so no submission can be judged."""


_FAILURES = (OSError, ValueError, RecursionError, subprocess.SubprocessError, _InfraError)


def _infra(exc: Exception) -> TicketResult:
    return TicketResult(False, infra_error=f"{type(exc).__name__}: {exc}"[:500])


def _git(repo: Path, *args: str, patch: bytes = b"") -> bytes:
    env = {"PATH": os.environ["PATH"], "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "Ticket Pack"
        env[f"GIT_{role}_EMAIL"] = "pack@example.invalid"
        env[f"GIT_{role}_DATE"] = "2025-01-01T00:00:00Z"
    return subprocess.run(
        ["git", *args], cwd=repo, env=env, input=patch, capture_output=True, check=True, timeout=10
    ).stdout


def _check_ticket(ticket_id: str, allow_held_out: bool) -> None:
    if ticket_id in HELD_OUT and allow_held_out is not True:
        raise ValueError("held-out ticket requires allow_held_out=True")
    if ticket_id not in TRAIN + HELD_OUT:
        raise ValueError(ticket_id)


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _load(ticket_id: str) -> dict[str, bytes]:
    lock = PACK / "lock.json"
    ticket_dir = PACK / ticket_id
    if (
        PACK.is_symlink()
        or not PACK.is_dir()
        or ticket_dir.is_symlink()
        or not ticket_dir.is_dir()
        or lock.is_symlink()
        or not lock.is_file()
    ):
        raise ValueError("missing or symlinked pack entry")
    pack_root = PACK.resolve()
    raw_lock: object = json.loads(lock.read_bytes(), object_pairs_hook=_unique_pairs)
    if not isinstance(raw_lock, dict):
        raise ValueError("malformed lock.json")
    raw_hashes = cast(dict[str, object], raw_lock).get("sha256")
    if not isinstance(raw_hashes, dict):
        raise ValueError("malformed lock.json")
    hashes = cast(dict[str, object], raw_hashes)
    files: dict[str, bytes] = {}
    for name in (
        "bases.json",
        "ticket.json",
        f"{ticket_id}.py.txt",
        "public.py.txt",
        "regression.py.txt",
        "cases.json",
    ):
        key = name if name == "bases.json" else f"{ticket_id}/{name}"
        path = PACK / key
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(pack_root):
            raise ValueError("missing or linked fixture")
        data = path.read_bytes()
        expected = hashes.get(key)
        if not isinstance(expected, str) or expected != hashlib.sha256(data).hexdigest():
            raise ValueError("fixture digest mismatch")
        files[name] = data
    return files


def materialize_ticket(ticket_id: str, repo: Path, *, allow_held_out: bool = False) -> Path:
    """Create a pinned worker checkout without grader-only cases."""
    _check_ticket(ticket_id, allow_held_out)
    return _checkout(ticket_id, repo, _load(ticket_id))


def _checkout(ticket_id: str, repo: Path, files: dict[str, bytes]) -> Path:
    meta = json.loads(files["ticket.json"])
    held = ticket_id in HELD_OUT
    if meta["never_train"] is not held or meta["split"] != ("held_out" if held else "train"):
        raise ValueError("split drift")
    repo.mkdir(parents=True)
    _git(repo, "init", "--template=", "--object-format=sha1", "-b", "main")
    for name in ("ticket.json", f"{ticket_id}.py", "public.py", "regression.py"):
        source = files[(name if name == "ticket.json" else name + ".txt")]
        (repo / name).write_bytes(source)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", ticket_id)
    pins = json.loads(files["bases.json"])
    if _git(repo, "rev-parse", "HEAD").decode().strip() != pins[ticket_id]:
        raise ValueError("base drift")
    return repo


_CHILD = Path(__file__).with_name("_ticket_child.py").read_text()


def _matches(repo: Path, ticket: str, case: dict[str, object]) -> bool:
    # One bounded message per invocation. stdout/stderr cannot signal success.
    reader, writer = socket.socketpair()
    with reader, writer, TemporaryDirectory() as empty:
        os.chmod(empty, 0o500)
        source = (repo / f"{ticket}.py").read_text(encoding="utf-8")
        fd = writer.fileno()
        nonce = secrets.token_hex(16)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-c", _CHILD, ticket, str(fd)],
                cwd=empty,
                env={},
                pass_fds=(fd,),
                input=json.dumps([source, case["inputs"], nonce]).encode(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False
        writer.close()
        if proc.returncode != 0:
            return False
        reader.settimeout(1)
        with reader.makefile("rb") as stream:
            payload = stream.read(4097)
        if not payload or len(payload) > 4096:
            return False
        try:
            envelope: object = json.loads(payload)
        except (UnicodeDecodeError, ValueError, RecursionError):
            return False
        if not isinstance(envelope, dict):
            return False
        env_map = cast(dict[str, object], envelope)
        got_nonce = env_map.get("nonce")
        if (
            set(env_map) != {"nonce", "value"}
            or not isinstance(got_nonce, str)
            or not hmac.compare_digest(got_nonce, nonce)
        ):
            return False
        actual: object = env_map["value"]
        if case.get("result_only"):
            if not isinstance(actual, list):
                return False
            pair = cast(list[object], actual)
            if len(pair) != 2:
                return False
            actual = pair[0]
        expected = json.dumps(case["expected"], sort_keys=True, allow_nan=False)
        try:
            return json.dumps(actual, sort_keys=True, allow_nan=False) == expected
        except (ValueError, RecursionError):
            return False


def _require_working_baseline(
    ticket_id: str, files: dict[str, bytes], cases: dict[str, list[dict[str, object]]]
) -> None:
    """Raise unless the pinned base passes its public cases.

    A crashed child looks the same for a broken host and a broken submission. Only
    a baseline that still works puts the blame on the submission.
    """
    with TemporaryDirectory() as tmp:
        repo = Path(tmp)
        (repo / f"{ticket_id}.py").write_bytes(files[f"{ticket_id}.py.txt"])
        if not cases["public"] or not all(_matches(repo, ticket_id, c) for c in cases["public"]):
            raise _InfraError("the pinned baseline fails its public cases")


def verify_visible_cases(
    ticket_id: str, source: str, *, allow_held_out: bool = False
) -> TicketResult:
    """Grade the public and regression cases, which the worker checkout already shows.

    ``failures`` lists the failing cases. Never reports the hidden suite. This
    executes code, not a sandbox.
    """
    _check_ticket(ticket_id, allow_held_out)
    try:
        data = source.encode("utf-8")
    except UnicodeEncodeError:
        return TicketResult(False)
    try:
        files = _load(ticket_id)
        cases = json.loads(files["cases.json"])
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / f"{ticket_id}.py").write_bytes(data)
            failures: tuple[dict[str, object], ...] = tuple(
                {"suite": suite, "inputs": case["inputs"], "expected": case["expected"]}
                for suite in ("public", "regression")
                for case in cases[suite]
                if not _matches(repo, ticket_id, case)
            )
        if failures:
            _require_working_baseline(ticket_id, files, cases)
        return TicketResult(not failures, failures)
    except _FAILURES as exc:
        return _infra(exc)


def verify_ticket_patch(
    ticket_id: str, patch_diff: str, *, allow_held_out: bool = False
) -> TicketResult:
    """Grade a unified diff in a fresh repo. This executes code, not a sandbox."""
    _check_ticket(ticket_id, allow_held_out)
    rejected = TicketResult(False)
    try:
        files = _load(ticket_id)
        cases = json.loads(files["cases.json"])
        with TemporaryDirectory() as tmp:
            repo = _checkout(ticket_id, Path(tmp) / "repo", files)
            _require_working_baseline(ticket_id, files, cases)
            for suite in ("regression", "hidden"):
                if not cases[suite] or all(_matches(repo, ticket_id, c) for c in cases[suite]):
                    raise _InfraError(f"the pinned baseline passes its {suite} cases")
            # Apply only to the index. Export just the allowed regular blob, never
            # candidate paths, links, test files or mode changes.
            try:
                _git(repo, "apply", "--cached", "-", patch=patch_diff.encode())
            except (UnicodeEncodeError, subprocess.CalledProcessError):
                # Raises when git cannot write at all. Otherwise the patch is at fault.
                _git(repo, "hash-object", "-w", "--stdin", patch=b"probe")
                return rejected
            name = f"{ticket_id}.py"
            if _git(repo, "diff", "--cached", "--name-only", "-z") != name.encode() + b"\0":
                return rejected
            if not _git(repo, "ls-files", "-s", name).startswith(b"100644 "):
                return rejected
            source = _git(repo, "show", ":" + name)
            try:
                source.decode("utf-8")
            except UnicodeDecodeError:
                return rejected
            (repo / name).write_bytes(source)
            frozen = {p: p.read_bytes() for p in repo.iterdir() if p.is_file()}
            for suite in ("regression", "public", "hidden"):
                for case in cases[suite]:
                    if not _matches(repo, ticket_id, case):
                        _require_working_baseline(ticket_id, files, cases)
                        return rejected
                    if any(
                        p.is_symlink() or not p.is_file() or p.read_bytes() != data
                        for p, data in frozen.items()
                    ):
                        return rejected
            return TicketResult(True)
    except _FAILURES as exc:
        return _infra(exc)
