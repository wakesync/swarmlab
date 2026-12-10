"""Exact, non-executing text workspace replay for the checkpoint oracle.

This oracle checks a pinned file digest. It neither executes bundle-supplied
commands nor produces a Witness receipt. Paths are relative to the mutable
``work/`` subtree; the oracle definition is outside that subtree.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.sandbox.patch_guard import inspect_unified_diff
from swarmlab.telemetry.checkpoint import RecoveryFiles, digest
from swarmlab.telemetry.limits import directory_fd
from swarmlab.telemetry.schema import Digest

PATH_RE = re.compile(r"work/(?:[a-zA-Z0-9_+-][a-zA-Z0-9_.+-]*/)*[a-zA-Z0-9_+-][a-zA-Z0-9_.+-]*")
MAX_WORKSPACE = 8 << 20


class WorkspaceOracle(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    kind: Literal["file_sha256_v1"] = "file_sha256_v1"
    path: str
    expected_sha256: Digest
    base_files: dict[str, str] = Field(default_factory=dict[str, str])

    @model_validator(mode="after")
    def _validate_tree(self) -> WorkspaceOracle:
        if not PATH_RE.fullmatch(self.path):
            raise ValueError("invalid oracle path")
        workspace_digest(self.base_files)
        return self

    def verdict(self, tree: dict[str, str]) -> Literal["pass", "fail"]:
        text = tree.get(self.path)
        return (
            "pass" if text is not None and digest(text.encode()) == self.expected_sha256 else "fail"
        )


def workspace_digest(tree: dict[str, str]) -> str:
    if len(tree) > 4096 or sum(len(s.encode()) for s in tree.values()) > MAX_WORKSPACE:
        raise ValueError("workspace size limit exceeded")
    for path in tree:
        if (
            len(path) >= 4096
            or not PATH_RE.fullmatch(path)
            or any(len(part) > 255 for part in Path(path).parts)
            or any(str(parent) in tree for parent in Path(path).parents)
        ):
            raise ValueError("invalid workspace tree")
    return canonical_sha256(tree)


def materialize(tree: dict[str, str], scratch: Path) -> None:
    """Write only into a new isolated scratch directory."""
    workspace_digest(tree)
    files = RecoveryFiles(scratch)
    with directory_fd(files.anchor, files.relative.parent) as parent:
        os.mkdir(files.relative.name, mode=0o700, dir_fd=parent)
    for path, content in tree.items():
        files.write(Path(path), content.encode())


def apply_delta(base: dict[str, str], raw: bytes) -> dict[str, str]:
    """Apply the guarded LF-terminated unified-text subset, with no offset/fuzz."""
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
    workspace_digest(tree)
    return tree
