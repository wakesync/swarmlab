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

COUNTERS = (
    "stale_patches_saved",
    "stale_rebase_merged",
    "stale_port_attempted",
    "stale_port_succeeded",
    "stale_skipped_dominated",
)


def archive(root: Path, base: str, parent: str | None, patch: str) -> str:
    directory = root.absolute() / "submitted-patches"
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(directory.anchor, flags)
    try:
        for part in directory.parts[1:]:
            with contextlib.suppress(FileExistsError):
                os.mkdir(part, 0o700, dir_fd=fd)
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o777 != 0o700:
            raise PermissionError("unsafe submission archive")
        digest = hashlib.sha256(patch.encode()).hexdigest()
        name = secrets.token_hex(16)
        with os.fdopen(
            os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=fd),
            "w",
            encoding="utf8",
        ) as f:
            json.dump(
                dict(base_sha=base, parent_attempt_id=parent, sha256=digest, patch_diff=patch), f
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, f"{name}-{digest}.json", src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        os.close(fd)
    return digest


def median(stdout: str) -> float:
    values = re.findall(r"^current core \d+ n \d+ median_s (\S+) ", stdout, re.M)
    if len(values) != 1 or not math.isfinite(value := float(values[0])) or value <= 0:
        raise ValueError("invalid local bench")
    return value


# Private index: leave HEAD and the worker's diff base unchanged. Only existing
# tracked text files are supported. Never run guest git commands on the host.
_SCRIPT = r"""
import json, sys, subprocess, tempfile, os, pathlib

base, seed, submitted, best, edits = json.loads(sys.argv[1])
with tempfile.TemporaryDirectory() as tmp:
    env = dict(os.environ, GIT_INDEX_FILE=tmp + "/index")

    def git(*args, data=None, check=True):
        return subprocess.run(
            ["git", *args], env=env, input=data, text=True, capture_output=True, check=check
        )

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
            assert (
                str(p) in paths
                and p.resolve().is_relative_to(pathlib.Path.cwd())
                and not p.is_symlink()
            )
            text = p.read_text()
            old = edit["old"]
            assert old and text.count(old) == 1
            p.write_text(text.replace(old, edit["new"]))
        git("add", "--", *paths)
    if edits != [] and git("write-tree").stdout.strip() == parent:
        print("DROP")
        sys.exit(0)
    print("OK")
"""


def command(
    base: str, seed: str | None, submitted: str, best: str, edits: list[object] | None
) -> str:
    cmd = shlex.join(
        ["python3", "-I", "-c", _SCRIPT, json.dumps([base, seed, submitted, best, edits])]
    )
    if len(cmd) > MAX_EXEC_CMD_CHARS:
        raise ValueError("stale patch too large")
    return cmd
