"""Stale submission helpers. Git and candidate builds run only in a disposable worker VM."""

import contextlib
import hashlib
import json
import math
import os
import re
import secrets
import shlex
from pathlib import Path

from swarmlab.contracts.worker_limits import MAX_EXEC_CMD_CHARS
from swarmlab.harness._bounded import GUEST_IO, publish

COUNTERS = (
    "stale_patches_saved",
    "stale_rebase_merged",
    "stale_port_attempted",
    "stale_port_succeeded",
    "stale_skipped_dominated",
)


def _archive_root(path: Path) -> Path:
    configured = os.environ.get("TMPDIR")
    if configured and os.path.isabs(configured):
        root = Path(configured)
        if path.is_relative_to(root) and path != root:
            rel = path.relative_to(root)
            if ".." in rel.parts:
                raise OSError("parent traversal below TMPDIR")
            try:
                return root.resolve(strict=True) / rel
            except FileNotFoundError:
                return path
            except RuntimeError as exc:
                raise OSError("symlink loop in TMPDIR") from exc
    return path


def archive(root: Path, base: str, parent: str | None, patch: str) -> str:
    try:
        payload = patch.encode() if len(patch) <= 4 << 20 else b""
    except UnicodeError as exc:
        raise OSError("invalid patch encoding") from exc
    if (
        len(patch) > 4 << 20
        or len(payload) > 4 << 20
        or len(base) > 256
        or (parent and len(parent) > 1024)
    ):
        raise OSError("oversized submission")
    directory = _archive_root(root.absolute() / "submitted-patches")
    flags = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(directory.anchor, flags)
    try:
        for index, part in enumerate(directory.parts[1:], 1):
            if index == len(directory.parts) - 1:
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, 0o700, dir_fd=fd)
                child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o777 != 0o700:
            raise PermissionError("unsafe submission archive")
        digest = hashlib.sha256(payload).hexdigest()
        name = secrets.token_hex(16)
        data = json.dumps(
            dict(base_sha=base, parent_attempt_id=parent, sha256=digest, patch_diff=patch)
        ).encode()
        publish(fd, f"{name}-{digest}.json", data, mode=0o600)
    finally:
        os.close(fd)
    return digest


def median(stdout: str) -> float:
    if len(stdout) > 1048576:
        raise ValueError("oversized bench output")
    values = re.findall(r"^current core \d+ n \d+ median_s (\S+) ", stdout, re.M)
    if len(values) != 1 or not math.isfinite(value := float(values[0])) or value <= 0:
        raise ValueError("invalid local bench")
    return value


# Private index: leave HEAD and the worker's diff base unchanged. Only existing
# tracked text files are supported. Never run guest git commands on the host.
_SCRIPT = (
    GUEST_IO
    + r"""
import json, sys, subprocess, tempfile, os, pathlib

base, seed, submitted, best, edits = json.loads(sys.argv[1])
with tempfile.TemporaryDirectory() as tmp:
    env = dict(os.environ, GIT_INDEX_FILE=tmp + "/index")

    def git(*args, data=None, check=True):
        return bounded_run(
            ["git", *args], env=env, input=data, check=check
        )

    base = git("rev-parse", "--verify", "--end-of-options", base + "^{tree}").stdout.strip()

    def tree(p):
        git("read-tree", base)
        if p:
            git("apply", "--cached", "-", data=p)
        return git("write-tree").stdout.strip()

    source = tree(seed)
    target = tree(submitted)
    parent = tree(best)
    delta = git("diff", "--full-index", source, target).stdout
    if not delta:
        print("DROP")
        sys.exit(0)
    for tree_id in (source, target, parent):
        if git("diff", "--name-only", "--diff-filter=ADRT", base, tree_id).stdout:
            sys.exit(2)
    paths = git("diff", "--name-only", source, target).stdout.splitlines()
    if len(paths) > 128: raise ValueError("too many paths")

    def restore():
        git("read-tree", parent)
        git("checkout-index", "-afu")

    restore()
    if edits is None:
        result = git("apply", "--3way", "-", data=delta, check=False)
        if result.returncode:
            conflicts = git("diff", "--cc").stdout
            if not git("ls-files", "-u").stdout:
                sys.exit(2)
            print(
                json.dumps(
                    dict(
                        delta=delta,
                        conflicts=conflicts,
                        best={p: git("show", parent + ":" + p).stdout for p in paths},
                    )
                )
            )
            sys.exit(0)
    elif edits:
        for edit in edits:
            p = pathlib.Path(edit["path"])
            if not (
                str(p) in paths
                and p.resolve().is_relative_to(pathlib.Path.cwd())
                and not p.is_symlink()
            ): raise ValueError("invalid path")
            text = read_file(p)
            old = edit["old"]
            if not old or text.count(old) != 1: raise ValueError("invalid edit")
            write_file(p, text.replace(old, edit["new"]))
        git("add", "--", *paths)
    if edits != [] and git("write-tree").stdout.strip() == parent:
        print("DROP")
        sys.exit(0)
    print("OK")
"""
)


def command(
    base: str, seed: str | None, submitted: str, best: str, edits: list[object] | None
) -> str:
    if (
        len(base) > 256
        or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./+-]*", base)
        or ".." in base
        or base.endswith(".")
        or any(
            not part or part.startswith(".") or part.endswith(".lock") for part in base.split("/")
        )
    ):
        raise ValueError("invalid base revision")
    if sum(len(s) for s in (base, seed or "", submitted, best)) > MAX_EXEC_CMD_CHARS or (
        edits and len(edits) > 128
    ):
        raise ValueError("stale patch too large")
    cmd = shlex.join(
        [
            "python3",
            "-I",
            "-c",
            _SCRIPT,
            json.dumps([base, seed, submitted, best, edits], allow_nan=False),
        ]
    )
    if len(cmd) > MAX_EXEC_CMD_CHARS:
        raise ValueError("stale patch too large")
    return cmd
