"""Immutable harness policy: the agent-loop settings the outer RSI loop may change.

A :class:`HarnessPolicy` never contains task text, credentials or verifier
settings. Files are read and written fail-closed: symlinks, FIFOs, oversized
files, duplicate JSON keys and non-finite constants are refused, and every
replacement first makes the previous bytes durable in ``<name>.bak``. A failed
replacement puts back both the file and its ``.bak``.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Final, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from swarmlab.contracts._bounded import (
    MAX_FILE_BYTES,
    open_nofollow,
    regular_stream,
    sync_directory,
)
from swarmlab.contracts.hashing import canonical_sha256

__all__ = [
    "DEFAULT_HARNESS_POLICY",
    "MAX_POLICY_BYTES",
    "HarnessPolicy",
    "fsync_dir",
    "harness_policy_guidance",
    "load_harness_policy",
    "loads_strict_json",
    "read_regular_file",
    "refuse_symlinks",
    "restore_files",
    "save_harness_policy_atomic",
    "snapshot_files",
    "write_file_atomic",
]

MAX_POLICY_BYTES: Final[int] = 64 * 1024
_MAX_WRITE_BYTES: Final[int] = 64 * 1024 * 1024

type PlanningMode = Literal["none", "structured_hypothesis", "profile_first", "plan_then_edit"]
type FeedbackStyle = Literal[
    "raw", "diagnostic_diff", "bottleneck_guided", "counterexample_focused"
]
type ReasoningEffort = Literal["none", "low", "medium", "high"]


class HarnessPolicy(BaseModel):
    """One complete, content-addressed configuration of the agent loop."""

    # Strict, so ``True`` is not a turn count and ``"no"`` is not a flag.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True, strict=True)

    schema_version: Literal["swarmlab.harness-policy.v1"] = "swarmlab.harness-policy.v1"
    system_strategy: str = Field(default="", max_length=2000)
    planning_mode: PlanningMode = "none"
    feedback_style: FeedbackStyle = "raw"
    continue_after_pass: bool = False
    refinement_turns: int = Field(default=0, ge=0, le=6)
    self_critique_before_submit: bool = False
    reasoning_effort: ReasoningEffort = "none"
    temperature: float = Field(default=0.2, ge=0.0, le=1.2)
    retry_temperature_bump: float = Field(default=0.0, ge=0.0, le=0.5)
    max_turns: int = Field(default=6, ge=1, le=64)
    stall_patience: int = Field(default=3, ge=1, le=16)
    tool_output_bytes: int = Field(default=8000, ge=1024, le=65536)
    turn0_brief_enabled: bool = True
    turn0_max_chars: int = Field(default=2400, ge=256, le=12000)
    escalate_model_on_stall: bool = False
    escalation_turn: int = Field(default=3, ge=1, le=32)
    max_tokens: int = Field(default=4096, ge=512, le=16384)

    @field_validator("system_strategy")
    @classmethod
    def _printable_strategy(cls, value: str) -> str:
        for char in value:
            code = ord(char)
            if (code < 0x20 and char not in "\n\t") or code == 0x7F or 0xD800 <= code <= 0xDFFF:
                raise ValueError("system_strategy contains a forbidden control character")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.continue_after_pass and self.refinement_turns > 0:
            raise ValueError("refinement_turns requires continue_after_pass")
        if self.escalate_model_on_stall and self.escalation_turn > self.max_turns:
            raise ValueError("escalation_turn must not exceed max_turns")
        return self

    @property
    def policy_id(self) -> str:
        return "hp-" + canonical_sha256(self.model_dump(mode="json"))[:16]


DEFAULT_HARNESS_POLICY: Final[HarnessPolicy] = HarnessPolicy()

_PLANNING_GUIDANCE: Final[dict[PlanningMode, str]] = {
    "none": "",
    "structured_hypothesis": (
        "Before each change, state one falsifiable hypothesis about the root cause, the "
        "evidence for it, and the result that would refute it."
    ),
    "profile_first": (
        "Before changing code, find the dominant cost or the failing path from the evidence "
        "you have. Change only what that evidence points to."
    ),
    "plan_then_edit": (
        "Write a plan of at most five steps first, then carry it out. Revise the plan when a "
        "result contradicts it."
    ),
}
_CRITIQUE_GUIDANCE: Final[str] = (
    "Before you submit, review your own change once: check edge cases, unchanged behavior "
    "and the allowed scope. Fix any problem you find first."
)


def harness_policy_guidance(policy: HarnessPolicy) -> str:
    """Prompt text for the policy's prompt levers. Empty when none of them is set."""
    parts = [_PLANNING_GUIDANCE[policy.planning_mode]]
    if policy.system_strategy.strip():
        parts.append("Strategy:\n" + policy.system_strategy.strip())
    if policy.self_critique_before_submit:
        parts.append(_CRITIQUE_GUIDANCE)
    body = "\n".join(part for part in parts if part)
    if not body:
        return ""
    return "Working method (it never overrides the rules above):\n" + body


def _reject_constant(token: str) -> object:
    raise ValueError(f"non-finite JSON constant rejected: {token!r}")


def _finite_float(token: str) -> float:
    # ``1e999`` is valid JSON syntax but parses to infinity.
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("JSON number overflows the finite float range")
    return value


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key rejected: {key!r}")
        out[key] = value
    return out


def loads_strict_json(raw: str, *, finite: bool = False) -> object:
    """Parse JSON, refusing duplicate keys, NaN/Infinity, deep nesting and huge text.

    ``finite`` also refuses numbers such as ``1e999`` that overflow to infinity. It is
    off by default because some callers classify those numbers themselves.
    """
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"JSON text exceeds {MAX_FILE_BYTES} characters")
    try:
        return json.loads(
            raw,
            parse_constant=_reject_constant,
            parse_float=_finite_float if finite else None,
            object_pairs_hook=_unique_pairs,
        )
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeded") from exc


def refuse_symlinks(path: Path) -> None:
    """Raise if ``path`` or any of its parents is a symlink."""
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise ValueError(f"refusing symlink path component: {part}")


def read_regular_file(path: Path, *, max_bytes: int) -> bytes:
    """Read a bounded regular file. Raises ``FileNotFoundError`` only when it is absent."""
    refuse_symlinks(path)
    try:
        fd = open_nofollow(path)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"unable to open file {path}: {exc.strerror}") from exc
    with regular_stream(fd, path, max_bytes) as (stream, _):
        # An append-only file may grow after fstat, so the limit applies to the read too.
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"file exceeds {max_bytes} bytes: {path}")
    return data


def fsync_dir(directory: Path) -> None:
    """Make renames, creations and removals in ``directory`` durable."""
    sync_directory(directory)


def write_file_atomic(path: Path, data: bytes, *, mode: int | None = None) -> None:
    """Replace ``path`` atomically (preserving existing permissions) and fsync both the file and its directory."""
    if path.name in ("", ".", ".."):
        raise ValueError("invalid policy path")
    if len(data) > _MAX_WRITE_BYTES:
        raise ValueError(f"output exceeds {_MAX_WRITE_BYTES} bytes: {path}")
    refuse_symlinks(path)
    try:
        existing = path.lstat()
    except FileNotFoundError:
        existing = None
    if existing is not None and not stat.S_ISREG(existing.st_mode):
        raise ValueError(f"path is not a regular file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(16)}.tmp")
    fd = os.open(
        tmp,
        os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
        0o644 if existing is None and mode is None else 0o600,
    )
    try:
        try:
            with os.fdopen(fd, "wb", closefd=False) as handle:
                handle.write(data)
            if mode is not None:
                os.fchmod(fd, mode)
            elif existing is not None:
                os.fchmod(fd, existing.st_mode & 0o777)
            os.fsync(fd)
        finally:
            os.close(fd)
        refuse_symlinks(path)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    fsync_dir(path.parent)


def snapshot_files(paths: Iterable[Path]) -> dict[Path, bytes | None]:
    """Read the exact bytes of each policy file. ``None`` means that it is absent."""
    out: dict[Path, bytes | None] = {}
    for path in paths:
        try:
            out[path] = read_regular_file(path, max_bytes=MAX_POLICY_BYTES)
        except FileNotFoundError:
            out[path] = None
    return out


def restore_files(snapshot: Mapping[Path, bytes | None]) -> None:
    """Put every file back to its snapshot bytes, or remove it when it was absent.

    Tries every file before it raises the first error, so one bad path cannot
    keep the others from being restored.
    """
    failure: Exception | None = None
    for path, data in snapshot.items():
        try:
            if snapshot_files([path])[path] == data:
                continue
            if data is None:
                path.unlink()
                fsync_dir(path.parent)
            else:
                write_file_atomic(path, data)
        except (OSError, ValueError) as exc:
            failure = failure or exc
    if failure is not None:
        raise failure


def load_harness_policy(path: Path | str) -> HarnessPolicy:
    """Load and strictly validate one policy file."""
    file_path = Path(path)
    try:
        raw = read_regular_file(file_path, max_bytes=MAX_POLICY_BYTES)
    except FileNotFoundError as exc:
        raise ValueError(f"harness policy does not exist: {file_path}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"harness policy is not valid UTF-8: {file_path}") from exc
    parsed = loads_strict_json(text, finite=True)
    if not isinstance(parsed, dict):
        raise ValueError(f"harness policy must be a JSON object: {file_path}")
    return HarnessPolicy.model_validate(cast(dict[str, object], parsed), strict=True)


def save_harness_policy_atomic(path: Path | str, policy: HarnessPolicy) -> Path | None:
    """Write ``policy`` atomically. Returns the ``.bak`` path when it replaced a file.

    The previous bytes are durable in ``<name>.bak`` before the replacement
    starts. Saving identical bytes is a no-op, so it never overwrites the
    rollback snapshot with the current policy. On any failure, also after the
    replacement itself, both files get their previous bytes back.
    """
    file_path = Path(path)
    data = (json.dumps(policy.model_dump(mode="json"), indent=2, sort_keys=True) + "\n").encode()
    backup = file_path.with_name(file_path.name + ".bak")
    before = snapshot_files([file_path, backup])
    previous = before[file_path]
    if previous == data:
        return None
    try:
        if previous is not None:
            write_file_atomic(backup, previous, mode=file_path.lstat().st_mode & 0o777)
        write_file_atomic(file_path, data)
    except BaseException as exc:
        try:
            restore_files(before)
        except (OSError, ValueError) as failed:
            exc.add_note(f"restoring the previous policy also failed: {failed}")
        raise
    return None if previous is None else backup
