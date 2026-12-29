"""Commitment hashing and the static screen that runs before the Witness queue."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from swarmlab.contracts import ProblemSpec
from swarmlab.contracts.secret_guard import detect_credential
from swarmlab.mcp.models import McpError
from swarmlab.sandbox.patch_guard import inspect_unified_diff

MAX_PATCH_BYTES = 2 << 20


@dataclass(frozen=True)
class ScreenResult:
    """``reason`` is always a fixed phrase, never text from the patch."""

    ok: bool
    reason: str | None = None


def canonical_patch(patch_diff: str) -> str:
    """CRLF becomes LF and the text ends in a newline. Nothing else changes."""
    if len(patch_diff) > MAX_PATCH_BYTES:
        raise McpError("invalid_patch", "oversized patch")
    text = patch_diff.replace("\r\n", "\n")
    if not text.endswith("\n"):
        text += "\n"
    try:
        if len(text.encode()) > MAX_PATCH_BYTES:
            raise McpError("invalid_patch", "oversized patch")
    except UnicodeEncodeError as exc:
        raise McpError("invalid_patch", "patch_diff is not valid Unicode text") from exc
    return text


def patch_sha256(patch_diff: str) -> str:
    return hashlib.sha256(canonical_patch(patch_diff).encode("utf-8")).hexdigest()


def commit_hash(patch_diff: str, nonce: str, lease_id: str, contributor_id: str) -> str:
    """``sha256(canonical_patch_bytes|nonce|lease_id|contributor_id)`` as lowercase hex."""
    if any(len(value) > 4096 for value in (nonce, lease_id, contributor_id)):
        raise McpError("invalid_patch", "oversized commitment metadata")
    suffix = f"|{nonce}|{lease_id}|{contributor_id}"
    try:
        metadata = suffix.encode()
    except UnicodeError as exc:
        raise McpError("invalid_patch", "invalid commitment metadata") from exc
    return hashlib.sha256(canonical_patch(patch_diff).encode() + metadata).hexdigest()


def screen_patch(patch: str, problem: ProblemSpec, max_bytes: int) -> ScreenResult:
    """Fail-closed static checks on a canonical patch. Runs no submitted code."""
    if type(max_bytes) is not int or not len(patch) <= max_bytes <= MAX_PATCH_BYTES:
        return ScreenResult(False, "oversized patch")
    try:
        size = len(patch.encode())
    except UnicodeError:
        return ScreenResult(False, "invalid Unicode patch")
    if size > max_bytes:
        return ScreenResult(False, "oversized patch")
    if "\0" in patch or any(
        line.startswith(("GIT binary patch", "Binary files ")) for line in patch.split("\n")
    ):
        return ScreenResult(False, "binary patch")
    guard = inspect_unified_diff(
        patch,
        problem.allowed_paths,
        problem.frozen_paths,
        max_bytes=max_bytes,
        verifier_targets=tuple(
            os.path.normpath(arg.split("=", 1)[-1]) for arg in problem.verifier.command
        ),
    )
    if not guard.ok:
        return ScreenResult(False, f"patch guard: {guard.reason}")
    # Also scan the added text without its "+" column, which can hide a match.
    added = "\n".join(line[1:] for line in patch.split("\n") if line.startswith("+"))
    if detect_credential(patch) or detect_credential(added):
        return ScreenResult(False, "possible credential in patch")
    return ScreenResult(True)
