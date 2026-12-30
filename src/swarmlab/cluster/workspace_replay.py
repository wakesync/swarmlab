"""Exact, non-executing text workspace replay for the checkpoint oracle.

This oracle checks a pinned file digest. It neither executes bundle-supplied
commands nor produces a Witness receipt. Paths are relative to the mutable
``work/`` subtree; the oracle definition is outside that subtree.
"""

from __future__ import annotations

import os
import re
import shutil
from contextlib import suppress
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.sandbox.patch_guard import inspect_unified_diff
from swarmlab.telemetry.checkpoint import PATCH_BYTES, RecoveryFiles, digest
from swarmlab.telemetry.limits import MAX_PATH_DEPTH, directory_fd
from swarmlab.telemetry.schema import Digest

PATH_RE = re.compile(r"work/(?:[a-zA-Z0-9_+-][a-zA-Z0-9_.+-]*/)*[a-zA-Z0-9_+-][a-zA-Z0-9_.+-]*")
MAX_WORKSPACE = 8 << 20
MAX_WORKSPACE_FILES = 4096
MAX_WORKSPACE_PATH_CHARS = 4095
MAX_WORKSPACE_NAME_CHARS = 255
# The no-follow writer refuses deeper paths, so such a tree could never be materialized.
MAX_WORKSPACE_DEPTH = MAX_PATH_DEPTH
MAX_DELTA_BYTES = PATCH_BYTES


class WorkspaceOracle(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    kind: Literal["file_sha256_v1"] = "file_sha256_v1"
    path: str
    expected_sha256: Digest
    base_files: dict[str, str] = Field(default_factory=dict[str, str])

    @model_validator(mode="after")
    def _validate_tree(self) -> WorkspaceOracle:
        if not _valid_path(self.path):
            raise ValueError("invalid oracle path")
        _check_tree(self.base_files)
        return self

    def verdict(self, tree: dict[str, str]) -> Literal["pass", "fail"]:
        text = tree.get(self.path)
        return (
            "pass" if text is not None and digest(text.encode()) == self.expected_sha256 else "fail"
        )


def _valid_path(path: str) -> bool:
    # Lengths first, so the pattern and the parent walk only see short input.
    return (
        len(path) <= MAX_WORKSPACE_PATH_CHARS
        and path.count("/") < MAX_WORKSPACE_DEPTH
        and PATH_RE.fullmatch(path) is not None
        and all(len(part) <= MAX_WORKSPACE_NAME_CHARS for part in path.split("/"))
    )


def _check_tree(tree: dict[str, str]) -> None:
    if len(tree) > MAX_WORKSPACE_FILES:
        raise ValueError("workspace size limit exceeded")
    total = 0
    for path, text in tree.items():
        if not _valid_path(path) or any(str(parent) in tree for parent in Path(path).parents):
            raise ValueError("invalid workspace tree")
        total += len(text.encode())
        if total > MAX_WORKSPACE:
            raise ValueError("workspace size limit exceeded")


def workspace_digest(tree: dict[str, str]) -> str:
    _check_tree(tree)
    return canonical_sha256(tree)


def materialize(tree: dict[str, str], scratch: Path) -> None:
    """Write only into a new isolated scratch directory. A failure removes it again."""
    _check_tree(tree)
    files = RecoveryFiles(scratch)
    root_depth = len(files.relative.parts)
    if any(root_depth + path.count("/") + 1 > MAX_PATH_DEPTH for path in tree):
        raise ValueError("workspace path is too deep below the scratch directory")
    name = files.relative.name
    with directory_fd(files.anchor, files.relative.parent) as parent:
        os.mkdir(name, mode=0o700, dir_fd=parent)
        created = os.stat(name, dir_fd=parent, follow_symlinks=False)
        try:
            for path, content in tree.items():
                files.write(Path(path), content.encode())
        except BaseException:
            with suppress(OSError):
                found = os.stat(name, dir_fd=parent, follow_symlinks=False)
                # Only the directory made above. With dir_fd, rmtree never follows a symlink.
                if (found.st_dev, found.st_ino) == (created.st_dev, created.st_ino):
                    shutil.rmtree(name, dir_fd=parent)
            raise


def apply_delta(base: dict[str, str], raw: bytes) -> dict[str, str]:
    """Apply the guarded LF-terminated unified-text subset, with no offset/fuzz."""
    if len(raw) > MAX_DELTA_BYTES:
        raise ValueError("workspace patch size limit exceeded")
    _check_tree(base)
    if not raw:
        return base.copy()
    patch = raw.decode("utf-8")
    guard = inspect_unified_diff(patch, ("work/",), ())
    if (
        not guard.ok
        or not patch.endswith("\n")
        or any(not PATH_RE.fullmatch(p) for p in guard.touched_paths)
    ):
        raise ValueError("unsafe or unsupported workspace patch")
    tree = base.copy()
    lines = patch[:-1].split("\n")
    i = 0
    while i < len(lines):
        if lines[i].startswith("diff --git "):
            while not lines[i].startswith("--- "):
                i += 1  # Metadata and header bounds already checked by patch_guard.
        old, new = lines[i][4:], lines[i + 1][4:]
        i += 2
        path = new[2:] if old == "/dev/null" else old[2:]
        if (old == "/dev/null") == (path in tree):
            raise ValueError("patch base file mismatch")
        # Unified diff offsets count LF only, including for non-ASCII text.
        parts = tree.get(path, "").split("\n")
        original = [line + "\n" for line in parts[:-1]]
        if parts[-1]:
            original.append(parts[-1])
        out: list[str] = []
        cursor = 0
        while i < len(lines) and lines[i].startswith("@@ "):
            h = re.fullmatch(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?", lines[i])
            if not h:
                raise ValueError("invalid patch hunk")
            i += 1
            left, right = int(h[2] or 1), int(h[4] or 1)
            start = int(h[1]) - int(left > 0)
            if not cursor <= start <= len(original):
                raise ValueError("invalid hunk base offset")
            out.extend(original[cursor:start])
            cursor = start
            if int(h[3]) - int(right > 0) != len(out):
                raise ValueError("invalid hunk output offset")
            while left or right:
                tag, text = lines[i][0], lines[i][1:] + "\n"
                i += 1
                if i < len(lines) and lines[i] == r"\ No newline at end of file":
                    text = text[:-1]
                    i += 1
                if tag != "+":
                    if cursor >= len(original) or original[cursor] != text:
                        raise ValueError("hunk context mismatch")
                    cursor += 1
                    left -= 1
                if tag != "-":
                    out.append(text)
                    right -= 1
        out.extend(original[cursor:])
        if new == "/dev/null":
            if out:
                raise ValueError("partial file deletion")
            del tree[path]
        else:
            tree[path] = "".join(out)
    _check_tree(tree)
    return tree
