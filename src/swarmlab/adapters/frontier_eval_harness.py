"""Layer 2 unified evaluation harness for Phase 2 external frontier packs.

Unifies lock verification, fail-closed split isolation, matched-budget multi-arm
evaluation, anytime progress tracking, and deterministic scorecard aggregation
across the four Phase 2 frontier benchmark packs:

- ``yukon-commit-golf`` (minimize prover cycles * proof bytes)
- ``yukon-consensus-fast`` (minimize simulated consensus latency in ns)
- ``yukon-proximity-prize`` (maximize lower-bound bits / minimize upper-bound bits)
- ``algo-opt-pack-v1`` (maximize ABBA median speedup; strict train vs held_out split)

Offline-first and deterministic by design: tests and local dry runs inject
pluggable solver and verifier callbacks with zero network or VM side effects,
while live orchestrators plug in Witness-backed verifiers.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import math
import os
import re
import secrets
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from swarmlab.adapters import (
    algo_opt_pack,
    yukon_commit_golf,
    yukon_consensus_fast,
    yukon_proximity_prize,
)
from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.contracts.models import MetricDirection

__all__ = [
    "FORBIDDEN_NEVER_TRAIN_KEYS",
    "FRONTIER_PACK_IDS",
    "HARNESS_SCHEMA_VERSION",
    "IDENTIFIER_PATTERN",
    "MANIFEST_KIND",
    "MAX_JSON_DEPTH",
    "MAX_JSON_FILE_BYTES",
    "MAX_JSON_INT",
    "MAX_PACK_FILE_BYTES",
    "MIN_JSON_INT",
    "RUN_KIND",
    "SCORECARD_KIND",
    "AnytimePoint",
    "ArmAggregateMetrics",
    "ArmSpec",
    "AttemptContext",
    "BudgetConfigurationError",
    "BudgetSpec",
    "CandidateProposal",
    "ComparisonScorecard",
    "EvalSplit",
    "FrontierEvalError",
    "FrontierEvalRun",
    "FrontierPackRegistry",
    "PackTarget",
    "PackTrackInfo",
    "PackVerificationError",
    "PairwiseArmComparison",
    "SolverCallback",
    "SplitIsolationError",
    "SplitScorecard",
    "StopReason",
    "TargetArmResult",
    "VerificationOutcome",
    "VerifiedPackRecord",
    "VerifierCallback",
    "assert_no_never_train_payloads",
    "atomic_write_json",
    "atomic_write_text",
    "evaluate_frontier_arms",
    "export_train_records",
    "is_strict_improvement",
    "load_eval_runs",
    "log_improvement",
    "parse_strict_json",
    "parse_strict_json_object",
    "read_regular_file_nofollow",
    "refuse_symlinks_in_path",
    "render_scorecard_markdown",
    "run_verified_frontier_eval",
    "sanitize_display_text",
    "summarize_frontier_runs",
    "verify_frontier_pack",
    "verify_frontier_packs",
]

FRONTIER_PACK_IDS: tuple[str, ...] = (
    yukon_commit_golf.PACK_ID,
    yukon_consensus_fast.PACK_ID,
    yukon_proximity_prize.PACK_ID,
    algo_opt_pack.PACK_ID,
)

HARNESS_SCHEMA_VERSION: Literal[1] = 1
MANIFEST_KIND: Literal["swarmlab.frontier_pack_registry.v1"] = "swarmlab.frontier_pack_registry.v1"
RUN_KIND: Literal["swarmlab.frontier_eval_run.v1"] = "swarmlab.frontier_eval_run.v1"
SCORECARD_KIND: Literal["swarmlab.frontier_eval_scorecard.v1"] = (
    "swarmlab.frontier_eval_scorecard.v1"
)

IDENTIFIER_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$"
_IDENTIFIER_RE = re.compile(IDENTIFIER_PATTERN)
_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")

MAX_JSON_FILE_BYTES = 16 * 1024 * 1024
MAX_PACK_FILE_BYTES = 2 * 1024 * 1024
MAX_JSON_DEPTH = 64
MAX_JSON_INT = (1 << 63) - 1
MIN_JSON_INT = -(1 << 63)
_BUDGET_EPS = 1e-12
_TIE_EPS = 1e-12
_REPLAY_REL_TOL = 1e-9
_REPLAY_ABS_TOL = 1e-12

FORBIDDEN_NEVER_TRAIN_KEYS: frozenset[str] = frozenset(
    {
        "payload",
        "candidate_payload",
        "candidate_source",
        "patch_diff",
        "patch",
        "diff",
        "source",
        "prompt",
        "completion",
        "response",
        "trajectory",
        "messages",
        "stdout",
        "stderr",
        "raw_output",
    }
)

EvalSplit = Literal["eval", "train", "held_out"]
StopReason = Literal["max_attempts", "max_cost_usd", "max_wall_seconds", "solver_stopped"]


class FrontierEvalError(ValueError):
    """Base fail-closed error for the Phase 2 frontier evaluation harness."""


class PackVerificationError(FrontierEvalError):
    """Raised when a frontier pack fails lock, digest, or symlink verification."""


class SplitIsolationError(FrontierEvalError):
    """Raised when a train vs held_out split boundary or never_train rule is violated."""


class BudgetConfigurationError(FrontierEvalError):
    """Raised when matched-budget or target-parity invariants are violated."""


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)


# ---------------------------------------------------------------------------
# Fail-closed filesystem and strict JSON primitives
# ---------------------------------------------------------------------------


def refuse_symlinks_in_path(path: Path) -> None:
    """Raise ``PackVerificationError`` if ``path`` or any ancestor is a symlink."""
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise PackVerificationError(f"refusing symlink path component: {part}")


def read_regular_file_nofollow(
    path: Path,
    *,
    max_bytes: int = MAX_JSON_FILE_BYTES,
    label: str = "file",
) -> bytes:
    """Read a regular file without following symlinks and enforcing a byte cap."""
    if max_bytes <= 0:
        raise FrontierEvalError("max_bytes must be positive")
    refuse_symlinks_in_path(path)
    refuse_symlinks_in_path(path.absolute())
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise PackVerificationError(f"unable to open {label} {path}: {exc}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise PackVerificationError(f"{label} is not a regular file: {path}")
        if info.st_size > max_bytes:
            raise PackVerificationError(f"{label} exceeds {max_bytes} bytes: {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65_536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise PackVerificationError(f"{label} exceeds {max_bytes} bytes: {path}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def sanitize_display_text(text: str) -> str:
    """Strip ANSI escape sequences and neutralize control characters for safe CLI/Markdown output."""
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    out: list[str] = []
    for ch in cleaned:
        code = ord(ch)
        if code < 0x20 or 0x7F <= code <= 0x9F:
            out.append(f"\\x{code:02x}")
        else:
            out.append(ch)
    return "".join(out)


def _md_code(text: str) -> str:
    """Render sanitized inline code text that cannot break Markdown spans or table cells."""
    safe = sanitize_display_text(text).replace("`", "'").replace("|", "/")
    return f"`{safe}`"


def _validate_identifier(value: str, *, label: str) -> str:
    if type(value) is not str or not _IDENTIFIER_RE.fullmatch(value):
        safe = sanitize_display_text(repr(value))
        raise FrontierEvalError(f"invalid {label} {safe}: must match {IDENTIFIER_PATTERN}")
    return value


def _canonicalize_track_or_task(pack_id: str, track_or_task: str) -> str:
    if pack_id == algo_opt_pack.PACK_ID:
        try:
            canonical = algo_opt_pack.canonical_task_id(track_or_task)
        except ValueError as exc:
            safe = sanitize_display_text(repr(track_or_task))
            raise PackVerificationError(f"invalid algo-opt-pack-v1 task_id {safe}: {exc}") from exc
        if not _IDENTIFIER_RE.fullmatch(canonical):
            safe = sanitize_display_text(repr(canonical))
            raise PackVerificationError(f"invalid canonical algo-opt-pack-v1 task_id {safe}")
        return canonical
    return track_or_task


def _canonical_budget_key(pack_id: str, track_or_task: str) -> str:
    canonical = _canonicalize_track_or_task(pack_id, track_or_task)
    if pack_id == algo_opt_pack.PACK_ID:
        return canonical
    return f"{pack_id}:{canonical}"


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key rejected")
    return result


def _reject_json_constant(token: str) -> NoReturn:
    raise ValueError(f"non-finite JSON constant rejected: {token}")


def _parse_strict_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float overflow rejected: {token}")
    return val


def _parse_strict_int(token: str) -> int:
    if len(token) > 25:
        raise ValueError("JSON integer exceeds 64-bit bounds")
    val = int(token)
    if val < MIN_JSON_INT or val > MAX_JSON_INT:
        raise ValueError(f"JSON integer out of 64-bit bounds: {token}")
    return val


def _check_json_depth_iterative(obj: object, *, max_depth: int = MAX_JSON_DEPTH) -> None:
    stack: list[tuple[object, int]] = [(obj, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, dict):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds {max_depth}")
            for val in cast(dict[object, object], current).values():
                if isinstance(val, (dict, list)):
                    stack.append((cast(object, val), next_depth))
        elif isinstance(current, list):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds {max_depth}")
            for item in cast(list[object], current):
                if isinstance(item, (dict, list)):
                    stack.append((cast(object, item), next_depth))


def parse_strict_json(raw: bytes | str, *, label: str = "JSON") -> object:
    """Parse UTF-8 JSON rejecting duplicate keys, NaN/Inf, float overflow, huge ints, and deep nesting."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FrontierEvalError(f"{label}: invalid UTF-8") from exc
    else:
        text = raw
    try:
        parsed = cast(
            object,
            json.loads(
                text,
                object_pairs_hook=_no_duplicate_keys,
                parse_constant=_reject_json_constant,
                parse_float=_parse_strict_float,
                parse_int=_parse_strict_int,
            ),
        )
        _check_json_depth_iterative(parsed, max_depth=MAX_JSON_DEPTH)
        return parsed
    except (ValueError, RecursionError, OverflowError) as exc:
        raise FrontierEvalError(f"{label}: malformed strict JSON: {exc}") from exc


def parse_strict_json_object(raw: bytes | str, *, label: str = "JSON") -> dict[str, object]:
    """Parse UTF-8 JSON and require a top-level JSON object."""
    parsed = parse_strict_json(raw, label=label)
    if not isinstance(parsed, dict):
        raise FrontierEvalError(f"{label}: expected JSON object")
    return cast(dict[str, object], parsed)


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        dir_fd = os.open(directory, flags)
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write_text(path: Path, content: str, *, mode: int = 0o644) -> None:
    """Atomically write UTF-8 text via ``O_NOFOLLOW | O_EXCL`` temp file + fsync + replace."""
    target = path.absolute()
    refuse_symlinks_in_path(target)
    refuse_symlinks_in_path(target.parent)
    if target.exists() and target.is_dir():
        raise FrontierEvalError(f"refusing to overwrite directory: {target}")

    # Create parent directories safely without traversing symlinks.
    missing_parents: list[Path] = []
    cursor = target.parent
    while not cursor.exists():
        missing_parents.append(cursor)
        parent = cursor.parent
        if parent == cursor:
            break
        cursor = parent
    refuse_symlinks_in_path(cursor)
    for part in reversed(missing_parents):
        part.mkdir(mode=0o755, exist_ok=True)
        refuse_symlinks_in_path(part)

    encoded = content.encode("utf-8")
    tmp_path = target.parent / f".{target.name}.{secrets.token_hex(8)}.tmp"
    refuse_symlinks_in_path(tmp_path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, mode)
    replaced = False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        if target.is_symlink():
            raise PackVerificationError(f"refusing symlink destination: {target}")
        os.replace(tmp_path, target)
        replaced = True
        _fsync_directory(target.parent)
    finally:
        if not replaced:
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def atomic_write_json(path: Path, payload: object, *, mode: int = 0o644) -> None:
    """Serialize strict JSON (no NaN/Inf, sorted keys) and atomically write to disk."""
    try:
        rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    except (TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise FrontierEvalError(f"cannot serialize strict JSON for {path}: {exc}") from exc
    atomic_write_text(path, rendered, mode=mode)


# ---------------------------------------------------------------------------
# Additive log-improvement scoring (exact parity with swarmlab.mcp.receipts)
# ---------------------------------------------------------------------------


def _require_positive_finite(value: float, *, label: str) -> float:
    if isinstance(value, bool):
        raise FrontierEvalError(f"{label} must be a positive finite number")
    as_float = float(value)
    if not math.isfinite(as_float) or as_float <= 0.0:
        raise FrontierEvalError(f"{label} must be finite and > 0")
    return as_float


def log_improvement(direction: MetricDirection, old_best: float, new_best: float) -> float:
    """Compute additive ``log(old/new)`` for minimize or ``log(new/old)`` for maximize.

    Matches ``swarmlab.mcp.receipts.log_improvement``: floored at 0.0, requiring
    strictly positive finite metrics. Splitting one improvement into multiple
    verified steps sums to the same total log improvement as a single step.
    """
    old_val = _require_positive_finite(old_best, label="old_best")
    new_val = _require_positive_finite(new_best, label="new_best")
    gain = math.log(new_val) - math.log(old_val)
    return max(0.0, -gain if direction is MetricDirection.MINIMIZE else gain)


def is_strict_improvement(
    direction: MetricDirection,
    current_best: float,
    candidate: float,
) -> bool:
    """Return True iff ``candidate`` strictly improves upon ``current_best``."""
    best_val = _require_positive_finite(current_best, label="current_best")
    cand_val = _require_positive_finite(candidate, label="candidate")
    if direction is MetricDirection.MINIMIZE:
        return cand_val < best_val
    return cand_val > best_val


# ---------------------------------------------------------------------------
# Multi-pack registry and fail-closed lock verification
# ---------------------------------------------------------------------------


class PackTrackInfo(_StrictFrozenModel):
    """Verified metadata for one track or task inside a frontier pack."""

    pack_id: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    track_or_task: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    direction: MetricDirection
    metric_key: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    baseline_metric: float | None = None
    split: EvalSplit = "eval"
    never_train: bool = False
    domain: str | None = None

    @model_validator(mode="after")
    def _check_invariants(self) -> PackTrackInfo:
        if self.baseline_metric is not None and (
            not math.isfinite(self.baseline_metric) or self.baseline_metric <= 0.0
        ):
            raise ValueError("baseline_metric must be finite and > 0 when present")
        if self.split == "held_out" and not self.never_train:
            raise ValueError("held_out tracks must set never_train=True")
        if self.split == "train" and self.never_train:
            raise ValueError("train tracks must set never_train=False")
        return self


class VerifiedPackRecord(_StrictFrozenModel):
    """Fail-closed lock and manifest verification summary for one frontier pack."""

    pack_id: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    verified: Literal[True] = True
    pack_dir_rel: str = Field(min_length=1)
    lock_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    wrapper_or_bench_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pinned_base_sha: str | None = None
    default_track: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    directions: dict[str, MetricDirection]
    splits: tuple[EvalSplit, ...]
    task_counts: dict[str, int]
    tracks: tuple[PackTrackInfo, ...]


class PackTarget(_StrictFrozenModel):
    """One verified evaluation unit (pack + track/task + direction + split)."""

    pack_id: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    track_or_task: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    direction: MetricDirection
    metric_key: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    baseline_metric: float | None = None
    split: EvalSplit = "eval"
    never_train: bool = False

    @model_validator(mode="after")
    def _check_target_invariants(self) -> PackTarget:
        if self.pack_id not in FRONTIER_PACK_IDS:
            raise ValueError(f"unknown frontier pack_id: {self.pack_id}")
        if self.pack_id == algo_opt_pack.PACK_ID:
            canonical = algo_opt_pack.canonical_task_id(self.track_or_task)
            if not _IDENTIFIER_RE.fullmatch(canonical):
                raise ValueError("canonical algo-opt-pack-v1 task_id invalid")
            if canonical != self.track_or_task:
                object.__setattr__(self, "track_or_task", canonical)
        if self.baseline_metric is not None and (
            not math.isfinite(self.baseline_metric) or self.baseline_metric <= 0.0
        ):
            raise ValueError("baseline_metric must be finite and > 0 when provided")
        if self.split == "held_out" and not self.never_train:
            raise ValueError("held_out target must have never_train=True")
        if self.split == "train" and self.never_train:
            raise ValueError("train target must have never_train=False")
        if self.pack_id == algo_opt_pack.PACK_ID and self.split not in ("train", "held_out"):
            raise ValueError("algo-opt-pack-v1 target must declare train or held_out split")
        if self.pack_id != algo_opt_pack.PACK_ID and self.split != "eval":
            raise ValueError(f"{self.pack_id} target must use split='eval'")
        return self


def _compute_registry_sha256(
    pack_ids: Sequence[str],
    verified_packs: Mapping[str, VerifiedPackRecord],
) -> str:
    return canonical_sha256(
        [
            "swarmlab:frontier-pack-registry:v1",
            list(pack_ids),
            {
                pid: {
                    "lock_sha256": verified_packs[pid].lock_sha256,
                    "manifest_sha256": verified_packs[pid].manifest_sha256,
                    "wrapper_or_bench_sha256": verified_packs[pid].wrapper_or_bench_sha256,
                }
                for pid in sorted(pack_ids)
            },
        ]
    )


class FrontierPackRegistry(_StrictFrozenModel):
    """Verified multi-pack registry pinning SHA-256 digests of all frontier packs."""

    kind: Literal["swarmlab.frontier_pack_registry.v1"] = MANIFEST_KIND
    schema_version: Literal[1] = HARNESS_SCHEMA_VERSION
    pack_ids: tuple[str, ...]
    packs: dict[str, VerifiedPackRecord]
    registry_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def get_pack(self, pack_id: str) -> VerifiedPackRecord:
        record = self.packs.get(pack_id)
        if record is None:
            raise PackVerificationError(f"pack not verified in registry: {pack_id}")
        return record

    def subset_registry_sha256(self, pack_ids: Sequence[str]) -> str:
        """Compute deterministic registry SHA-256 for an ordered subset of verified packs."""
        selected = tuple(pack_ids)
        if not selected or len(set(selected)) != len(selected):
            raise PackVerificationError("subset pack_ids must be non-empty and unique")
        for pid in selected:
            self.get_pack(pid)
        return _compute_registry_sha256(selected, self.packs)

    def matches_registry_sha256(
        self,
        digest: str,
        required_pack_ids: Sequence[str],
    ) -> bool:
        """Return True iff ``digest`` matches this registry or a verified subset covering ``required_pack_ids``."""
        req_set = set(required_pack_ids)
        if not req_set or not req_set.issubset(self.packs.keys()):
            return False
        if digest == self.registry_sha256:
            return True
        ordered_req = tuple(pid for pid in self.pack_ids if pid in req_set)
        if digest == _compute_registry_sha256(ordered_req, self.packs):
            return True
        all_pids = self.pack_ids
        for size in range(len(req_set), len(all_pids) + 1):
            for perm in itertools.permutations(all_pids, size):
                if req_set.issubset(perm) and digest == _compute_registry_sha256(perm, self.packs):
                    return True
        return False

    def algo_opt_split_map(self) -> dict[str, tuple[EvalSplit, bool]]:
        """Map bare and canonical algo-opt-pack-v1 task IDs to ``(split, never_train)``."""
        record = self.packs.get(algo_opt_pack.PACK_ID)
        if record is None:
            return {}
        mapping: dict[str, tuple[EvalSplit, bool]] = {}
        for info in record.tracks:
            bare = algo_opt_pack.parse_task_id(info.track_or_task)
            canonical = algo_opt_pack.canonical_task_id(bare)
            pair = (info.split, info.never_train)
            mapping[bare] = pair
            mapping[canonical] = pair
        return mapping

    def held_out_task_ids(self) -> frozenset[str]:
        """Return bare and canonical IDs of all verified held_out tasks."""
        return frozenset(
            key
            for key, (split, never_train) in self.algo_opt_split_map().items()
            if split == "held_out" or never_train
        )

    def build_targets(
        self,
        *,
        pack_ids: Sequence[str] | None = None,
        tracks: Mapping[str, Sequence[str]] | None = None,
        algo_opt_split: Literal["train", "held_out"] = "train",
        allow_held_out: bool = False,
        include_all_tracks: bool = False,
    ) -> tuple[PackTarget, ...]:
        """Build verified ``PackTarget`` tuples with strict split firewall checks."""
        if type(allow_held_out) is not bool:
            raise SplitIsolationError("allow_held_out must be bool")
        if algo_opt_split not in ("train", "held_out"):
            raise SplitIsolationError(f"invalid algo_opt_split: {algo_opt_split}")
        if algo_opt_split == "held_out" and not allow_held_out:
            raise SplitIsolationError("algo-opt-pack-v1 held_out tasks require allow_held_out=True")

        selected_packs = tuple(pack_ids) if pack_ids is not None else self.pack_ids
        if not selected_packs:
            raise FrontierEvalError("at least one pack must be selected")
        if len(set(selected_packs)) != len(selected_packs):
            raise FrontierEvalError("duplicate pack_ids requested")

        built: list[PackTarget] = []
        for pid in selected_packs:
            record = self.get_pack(pid)
            by_name = {info.track_or_task: info for info in record.tracks}
            explicit = tracks.get(pid) if tracks is not None else None
            if explicit is not None:
                if not explicit:
                    raise FrontierEvalError(f"empty track list for pack {pid}")
                chosen_infos: list[PackTrackInfo] = []
                seen_in_pack: set[str] = set()
                for raw_name in explicit:
                    key = _canonicalize_track_or_task(pid, raw_name)
                    if key in seen_in_pack:
                        raise FrontierEvalError(f"duplicate track/task {key!r} for {pid}")
                    seen_in_pack.add(key)
                    info = by_name.get(key)
                    if info is None:
                        raise PackVerificationError(f"unknown track/task {raw_name!r} for {pid}")
                    if info.split == "held_out" and not allow_held_out:
                        raise SplitIsolationError(
                            f"held_out task {info.track_or_task} requires allow_held_out=True"
                        )
                    chosen_infos.append(info)
            elif pid == algo_opt_pack.PACK_ID:
                chosen_infos = [info for info in record.tracks if info.split == algo_opt_split]
            elif include_all_tracks:
                chosen_infos = list(record.tracks)
            else:
                chosen_infos = [by_name[record.default_track]]

            for info in chosen_infos:
                built.append(
                    PackTarget(
                        pack_id=info.pack_id,
                        track_or_task=info.track_or_task,
                        direction=info.direction,
                        metric_key=info.metric_key,
                        baseline_metric=info.baseline_metric,
                        split=info.split,
                        never_train=info.never_train,
                    )
                )
        return tuple(built)

    def to_manifest_dict(self) -> dict[str, object]:
        """Serialize deterministic pinned digest manifest."""
        return self.model_dump(mode="json")


def _audit_pack_tree_fail_closed(pack_dir: Path, problems_dir: Path) -> None:
    """Refuse symlinks, hidden dotfiles, path escapes, and special files in a pack tree."""
    refuse_symlinks_in_path(problems_dir)
    refuse_symlinks_in_path(problems_dir.absolute())
    refuse_symlinks_in_path(pack_dir)
    refuse_symlinks_in_path(pack_dir.absolute())
    if not pack_dir.is_dir():
        raise PackVerificationError(f"pack directory missing or not a directory: {pack_dir}")
    resolved_problems = problems_dir.resolve()
    resolved_pack = pack_dir.resolve()
    if not resolved_pack.is_relative_to(resolved_problems):
        raise PackVerificationError(f"pack directory escapes problems/ root: {pack_dir}")
    for entry in sorted(pack_dir.rglob("*")):
        rel = entry.relative_to(pack_dir).as_posix()
        if entry.is_symlink():
            raise PackVerificationError(f"symlink rejected in pack {pack_dir.name}: {rel}")
        if entry.name.startswith("."):
            raise PackVerificationError(f"hidden entry rejected in pack {pack_dir.name}: {rel}")
        resolved_entry = entry.resolve()
        if not resolved_entry.is_relative_to(resolved_pack):
            raise PackVerificationError(f"entry escapes pack directory {pack_dir.name}: {rel}")
        st = entry.lstat()
        if not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
            raise PackVerificationError(f"special file rejected in pack {pack_dir.name}: {rel}")


def _verify_algo_opt_manifest_and_splits(
    manifest_obj: Mapping[str, object],
) -> tuple[tuple[PackTrackInfo, ...], dict[str, int]]:
    if manifest_obj.get("pack_id") != algo_opt_pack.PACK_ID:
        raise PackVerificationError("algo-opt-pack-v1 manifest pack_id mismatch")
    bench_sha = manifest_obj.get("bench_sha256")
    if not isinstance(bench_sha, str) or len(bench_sha) != 64:
        raise PackVerificationError("algo-opt-pack-v1 manifest invalid bench_sha256")
    raw_tasks = manifest_obj.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise PackVerificationError("algo-opt-pack-v1 manifest missing tasks list")

    tracks: list[PackTrackInfo] = []
    train_ids: set[str] = set()
    held_out_ids: set[str] = set()
    seen_families: set[str] = set()

    for idx, raw_row in enumerate(cast(list[object], raw_tasks)):
        if not isinstance(raw_row, dict):
            raise PackVerificationError(f"algo-opt-pack-v1 task row {idx} is not an object")
        row = cast(dict[str, object], raw_row)
        task_id_raw = row.get("task_id")
        canonical_raw = row.get("canonical_id")
        family_raw = row.get("problem_family")
        split_raw = row.get("split")
        never_train_raw = row.get("never_train")
        domain_raw = row.get("domain")
        if not isinstance(task_id_raw, str):
            raise PackVerificationError(f"algo-opt-pack-v1 row {idx} invalid task_id")
        bare = algo_opt_pack.parse_task_id(task_id_raw)
        expected_canonical = algo_opt_pack.canonical_task_id(bare)
        if canonical_raw != expected_canonical:
            raise PackVerificationError(f"algo-opt-pack-v1 canonical_id drift for {bare}")
        if split_raw not in ("train", "held_out"):
            raise SplitIsolationError(f"algo-opt-pack-v1 unknown split {split_raw!r} for {bare}")
        split: Literal["train", "held_out"] = split_raw
        if type(never_train_raw) is not bool or never_train_raw is not (split == "held_out"):
            raise SplitIsolationError(
                f"algo-opt-pack-v1 never_train mismatch for {bare}: split={split}"
            )
        expected_family = f"{algo_opt_pack.PACK_ID}:{split}:{bare}"
        if family_raw != expected_family:
            raise SplitIsolationError(f"algo-opt-pack-v1 problem_family drift for {bare}")
        if expected_family in seen_families:
            raise SplitIsolationError(f"duplicate algo-opt-pack-v1 problem_family: {bare}")
        seen_families.add(expected_family)

        if split == "train":
            if bare in train_ids or bare in held_out_ids:
                raise SplitIsolationError(f"overlapping algo-opt-pack-v1 task_id: {bare}")
            train_ids.add(bare)
        else:
            if bare in held_out_ids or bare in train_ids:
                raise SplitIsolationError(f"overlapping algo-opt-pack-v1 task_id: {bare}")
            held_out_ids.add(bare)

        domain_val = domain_raw if isinstance(domain_raw, str) else None
        tracks.append(
            PackTrackInfo(
                pack_id=algo_opt_pack.PACK_ID,
                track_or_task=expected_canonical,
                direction=MetricDirection.MAXIMIZE,
                metric_key="speedup",
                baseline_metric=1.0,
                split=split,
                never_train=never_train_raw,
                domain=domain_val,
            )
        )

    if train_ids & held_out_ids:
        raise SplitIsolationError("algo-opt-pack-v1 train and held_out task sets overlap")
    if len(train_ids) != 16 or len(held_out_ids) != 16:
        raise SplitIsolationError(
            f"algo-opt-pack-v1 expected 16 train and 16 held_out tasks, "
            f"got {len(train_ids)} train and {len(held_out_ids)} held_out"
        )
    return tuple(tracks), {"train": len(train_ids), "held_out": len(held_out_ids)}


def verify_frontier_pack(pack_id: str, root: Path) -> VerifiedPackRecord:
    """Fail-closed verification of one Phase 2 frontier pack under ``root/problems/``."""
    if pack_id not in FRONTIER_PACK_IDS:
        raise PackVerificationError(f"unknown frontier pack_id: {pack_id}")

    refuse_symlinks_in_path(root)
    refuse_symlinks_in_path(root.absolute())
    problems_dir = root / "problems"
    if problems_dir.is_symlink() or not problems_dir.is_dir():
        raise PackVerificationError(f"missing or symlinked problems/ directory: {problems_dir}")

    pack_dir = problems_dir / pack_id
    _audit_pack_tree_fail_closed(pack_dir, problems_dir)

    lock_path = pack_dir / "lock.json"
    manifest_path = pack_dir / "manifest.json"
    lock_raw = read_regular_file_nofollow(
        lock_path,
        max_bytes=MAX_PACK_FILE_BYTES,
        label=f"{pack_id}/lock.json",
    )
    manifest_raw = read_regular_file_nofollow(
        manifest_path,
        max_bytes=MAX_PACK_FILE_BYTES,
        label=f"{pack_id}/manifest.json",
    )
    parse_strict_json_object(lock_raw, label=f"{pack_id}/lock.json")
    manifest_obj = parse_strict_json_object(manifest_raw, label=f"{pack_id}/manifest.json")

    lock_sha256 = hashlib.sha256(lock_raw).hexdigest()
    manifest_sha256 = hashlib.sha256(manifest_raw).hexdigest()

    if pack_id == yukon_commit_golf.PACK_ID:
        try:
            yukon_commit_golf.verify_yukon_commit_golf_pack(pack_dir, lock_path)
        except (ValueError, OSError) as exc:
            raise PackVerificationError(f"{pack_id}: {exc}") from exc
        expected_lock = yukon_commit_golf.build_yukon_commit_golf_lock()
        expected_lock_sha = hashlib.sha256(
            yukon_commit_golf.render_yukon_commit_golf_lock(expected_lock).encode("utf-8")
        ).hexdigest()
        if lock_sha256 != expected_lock_sha:
            raise PackVerificationError(f"{pack_id}: lock.json digest drift")
        if manifest_sha256 != expected_lock.file_sha256["manifest.json"]:
            raise PackVerificationError(f"{pack_id}: manifest.json digest drift")

        tracks = tuple(
            PackTrackInfo(
                pack_id=pack_id,
                track_or_task=track.track_name,
                direction=yukon_commit_golf.build_yukon_commit_golf_problem(
                    track.track_name
                ).verifier.direction,
                metric_key=yukon_commit_golf.METRIC_KEY,
                baseline_metric=yukon_commit_golf.build_yukon_commit_golf_problem(
                    track.track_name
                ).baseline_metric,
                split="eval",
                never_train=False,
                domain="cryptography",
            )
            for track in yukon_commit_golf.list_tracks()
        )
        return VerifiedPackRecord(
            pack_id=pack_id,
            pack_dir_rel=f"problems/{pack_id}",
            lock_sha256=lock_sha256,
            manifest_sha256=manifest_sha256,
            wrapper_or_bench_sha256=yukon_commit_golf.PINNED_WRAPPER_SHA256,
            pinned_base_sha=yukon_commit_golf.PINNED_BASE_SHA,
            default_track=yukon_commit_golf.DEFAULT_TRACK,
            directions={t.track_or_task: t.direction for t in tracks},
            splits=("eval",),
            task_counts={"eval": len(tracks)},
            tracks=tracks,
        )

    if pack_id == yukon_consensus_fast.PACK_ID:
        try:
            yukon_consensus_fast.verify_yukon_consensus_fast_pack(pack_dir, lock_path)
        except (ValueError, OSError) as exc:
            raise PackVerificationError(f"{pack_id}: {exc}") from exc
        expected_lock_sha = hashlib.sha256(
            yukon_consensus_fast.render_yukon_consensus_fast_lock().encode("utf-8")
        ).hexdigest()
        if lock_sha256 != expected_lock_sha:
            raise PackVerificationError(f"{pack_id}: lock.json digest drift")
        if manifest_sha256 != yukon_consensus_fast.FILE_SHA256["manifest.json"]:
            raise PackVerificationError(f"{pack_id}: manifest.json digest drift")

        spec = yukon_consensus_fast.build_yukon_consensus_fast_problem()
        track_info = PackTrackInfo(
            pack_id=pack_id,
            track_or_task="full",
            direction=spec.verifier.direction,
            metric_key=spec.verifier.metric_key,
            baseline_metric=spec.baseline_metric,
            split="eval",
            never_train=False,
            domain="distributed_systems",
        )
        return VerifiedPackRecord(
            pack_id=pack_id,
            pack_dir_rel=f"problems/{pack_id}",
            lock_sha256=lock_sha256,
            manifest_sha256=manifest_sha256,
            wrapper_or_bench_sha256=yukon_consensus_fast.FILE_SHA256["verify_wrapper.py"],
            pinned_base_sha=yukon_consensus_fast.PINNED_BASE_SHA,
            default_track="full",
            directions={"full": spec.verifier.direction},
            splits=("eval",),
            task_counts={"eval": 1},
            tracks=(track_info,),
        )

    if pack_id == yukon_proximity_prize.PACK_ID:
        try:
            yukon_proximity_prize.verify_yukon_proximity_prize_pack(pack_dir, lock_path)
        except (ValueError, OSError) as exc:
            raise PackVerificationError(f"{pack_id}: {exc}") from exc
        expected_lock_sha = hashlib.sha256(
            yukon_proximity_prize.render_yukon_proximity_prize_lock()
        ).hexdigest()
        expected_manifest_sha = hashlib.sha256(
            yukon_proximity_prize.render_yukon_proximity_prize_manifest()
        ).hexdigest()
        if lock_sha256 != expected_lock_sha:
            raise PackVerificationError(f"{pack_id}: lock.json digest drift")
        if manifest_sha256 != expected_manifest_sha:
            raise PackVerificationError(f"{pack_id}: manifest.json digest drift")

        tracks = tuple(
            PackTrackInfo(
                pack_id=pack_id,
                track_or_task=track.name,
                direction=track.direction,
                metric_key="score",
                baseline_metric=yukon_proximity_prize.build_yukon_proximity_prize_problem(
                    track.name
                ).baseline_metric,
                split="eval",
                never_train=False,
                domain="coding_theory",
            )
            for track in yukon_proximity_prize.list_tracks()
        )
        return VerifiedPackRecord(
            pack_id=pack_id,
            pack_dir_rel=f"problems/{pack_id}",
            lock_sha256=lock_sha256,
            manifest_sha256=manifest_sha256,
            wrapper_or_bench_sha256=yukon_proximity_prize.PINNED_WRAPPER_SHA256,
            pinned_base_sha=yukon_proximity_prize.PINNED_BASE_SHA,
            default_track=yukon_proximity_prize.DEFAULT_TRACK,
            directions={t.track_or_task: t.direction for t in tracks},
            splits=("eval",),
            task_counts={"eval": len(tracks)},
            tracks=tracks,
        )

    # algo-opt-pack-v1
    try:
        algo_opt_pack.verify_pack_lock(pack_dir, lock_path)
    except (ValueError, OSError) as exc:
        raise PackVerificationError(f"{pack_id}: {exc}") from exc
    if lock_sha256 != algo_opt_pack.LOCK_SHA256:
        raise PackVerificationError(f"{pack_id}: lock.json digest drift")
    if manifest_sha256 != algo_opt_pack.MANIFEST_SHA256:
        raise PackVerificationError(f"{pack_id}: manifest.json digest drift")

    tracks, split_counts = _verify_algo_opt_manifest_and_splits(manifest_obj)
    bench_sha = cast(str, manifest_obj["bench_sha256"])
    return VerifiedPackRecord(
        pack_id=pack_id,
        pack_dir_rel=f"problems/{pack_id}",
        lock_sha256=lock_sha256,
        manifest_sha256=manifest_sha256,
        wrapper_or_bench_sha256=bench_sha,
        pinned_base_sha=None,
        default_track=tracks[0].track_or_task,
        directions={t.track_or_task: t.direction for t in tracks},
        splits=("train", "held_out"),
        task_counts=split_counts,
        tracks=tracks,
    )


def verify_frontier_packs(
    root: Path,
    *,
    pack_ids: Sequence[str] | None = None,
    spec_lock_checker: Callable[[Path], Sequence[str]] | None = None,
) -> FrontierPackRegistry:
    """Discover and verify all Phase 2 frontier packs fail-closed before evaluation."""
    refuse_symlinks_in_path(root)
    refuse_symlinks_in_path(root.absolute())
    problems_dir = root / "problems"
    refuse_symlinks_in_path(problems_dir)
    if not problems_dir.is_dir():
        raise PackVerificationError(f"missing required problems/ directory under {root}")

    if spec_lock_checker is not None:
        violations = list(spec_lock_checker(root))
        if violations:
            joined = "; ".join(violations[:5])
            raise PackVerificationError(f"spec_lock verification failed: {joined}")

    selected = tuple(pack_ids) if pack_ids is not None else FRONTIER_PACK_IDS
    if not selected:
        raise PackVerificationError("pack_ids cannot be empty")
    if len(set(selected)) != len(selected):
        raise PackVerificationError("duplicate pack_ids in verification request")
    for pid in selected:
        if pid not in FRONTIER_PACK_IDS:
            raise PackVerificationError(f"unregistered frontier pack_id: {pid}")

    verified_packs: dict[str, VerifiedPackRecord] = {}
    for pid in selected:
        verified_packs[pid] = verify_frontier_pack(pid, root)

    registry_sha256 = _compute_registry_sha256(selected, verified_packs)
    return FrontierPackRegistry(
        pack_ids=selected,
        packs=verified_packs,
        registry_sha256=registry_sha256,
    )


# ---------------------------------------------------------------------------
# Matched-budget multi-arm evaluation & anytime progress tracking
# ---------------------------------------------------------------------------


class BudgetSpec(_StrictFrozenModel):
    """Per-target matched evaluation budget caps enforced fail-closed."""

    max_attempts: int = Field(ge=1)
    max_cost_usd: float = Field(gt=0.0)
    max_wall_seconds: float = Field(gt=0.0)


class ArmSpec(_StrictFrozenModel):
    """Identifier and metadata for one evaluated solver arm (e.g., arm X vs arm Y)."""

    arm_id: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    label: str = Field(min_length=1)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class CandidateProposal(_StrictFrozenModel):
    """One solver proposal returned by a pluggable solver callback."""

    candidate_id: str = Field(min_length=1)
    payload: str = ""
    cost_usd: float = Field(default=0.0, ge=0.0)
    wall_seconds: float = Field(default=0.0, ge=0.0)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class VerificationOutcome(_StrictFrozenModel):
    """Result returned by a pluggable verifier (offline stub or Witness-backed)."""

    verified: bool
    metric_value: float | None = None
    verifier_cost_usd: float = Field(default=0.0, ge=0.0)
    verifier_wall_seconds: float = Field(default=0.0, ge=0.0)
    receipt_id: str | None = None
    failure_reason: str | None = None
    evidence_level: str = Field(default="offline_callback", min_length=1)

    @model_validator(mode="after")
    def _validate_outcome(self) -> VerificationOutcome:
        if self.verified:
            if self.metric_value is None or not math.isfinite(self.metric_value):
                raise ValueError("verified outcome requires finite metric_value")
            if self.metric_value <= 0.0:
                raise ValueError("verified outcome requires metric_value > 0")
        elif self.metric_value is not None and not math.isfinite(self.metric_value):
            raise ValueError("metric_value must be finite when provided")
        return self


@dataclass(frozen=True)
class AttemptContext:
    """Read-only context passed into pluggable solver and verifier callbacks."""

    arm: ArmSpec
    target: PackTarget
    attempt_index: int
    remaining_attempts: int
    remaining_cost_usd: float
    remaining_wall_seconds: float
    current_best_metric: float | None
    baseline_metric: float | None
    registry_sha256: str


SolverCallback = Callable[[AttemptContext], CandidateProposal | None]
VerifierCallback = Callable[[AttemptContext, CandidateProposal], VerificationOutcome]


class AnytimePoint(_StrictFrozenModel):
    """Single point on an arm's anytime best-verified-score trajectory."""

    attempt_index: int = Field(ge=1)
    candidate_id: str = Field(min_length=1)
    verified: bool
    metric_value: float | None = None
    attempt_cost_usd: float = Field(ge=0.0)
    attempt_wall_seconds: float = Field(ge=0.0)
    cumulative_cost_usd: float = Field(ge=0.0)
    cumulative_wall_seconds: float = Field(ge=0.0)
    best_verified_metric: float | None = None
    is_improvement: bool = False
    incremental_log_improvement: float = Field(default=0.0, ge=0.0)
    cumulative_log_improvement: float = Field(default=0.0, ge=0.0)
    receipt_id: str | None = None
    failure_reason: str | None = None
    evidence_level: str = Field(default="offline_callback", min_length=1)

    @model_validator(mode="after")
    def _validate_point(self) -> AnytimePoint:
        if self.verified:
            if (
                self.metric_value is None
                or not math.isfinite(self.metric_value)
                or self.metric_value <= 0.0
            ):
                raise ValueError("verified AnytimePoint requires finite metric_value > 0")
        elif self.metric_value is not None and not math.isfinite(self.metric_value):
            raise ValueError("AnytimePoint metric_value must be finite when provided")
        if self.best_verified_metric is not None and (
            not math.isfinite(self.best_verified_metric) or self.best_verified_metric <= 0.0
        ):
            raise ValueError("AnytimePoint best_verified_metric must be finite and > 0")
        return self


class TargetArmResult(_StrictFrozenModel):
    """Evaluation summary and anytime trajectory for one ``(arm, target)`` pair."""

    arm_id: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    pack_id: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    track_or_task: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    direction: MetricDirection
    metric_key: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    split: EvalSplit
    never_train: bool
    budget: BudgetSpec
    baseline_metric: float | None = None
    effective_baseline: float | None = None
    best_verified_metric: float | None = None
    attempts_executed: int = Field(ge=0)
    attempts_rejected_budget: int = Field(default=0, ge=0)
    verified_attempts: int = Field(ge=0)
    improvement_count: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    total_wall_seconds: float = Field(ge=0.0)
    rejected_cost_usd: float = Field(default=0.0, ge=0.0)
    rejected_wall_seconds: float = Field(default=0.0, ge=0.0)
    cumulative_log_improvement: float = Field(ge=0.0)
    cost_per_verified_improvement: float | None = None
    cost_per_unit_log_improvement: float | None = None
    calls_to_first_improvement: int | None = None
    time_to_first_improvement_seconds: float | None = None
    cost_to_first_improvement_usd: float | None = None
    stop_reason: StopReason
    anytime_trajectory: tuple[AnytimePoint, ...] = Field(default_factory=tuple)

    @model_validator(mode="after")
    def _validate_split_flags(self) -> TargetArmResult:
        if self.pack_id not in FRONTIER_PACK_IDS:
            raise ValueError(f"unknown frontier pack_id: {self.pack_id}")
        if self.pack_id == algo_opt_pack.PACK_ID:
            canonical = algo_opt_pack.canonical_task_id(self.track_or_task)
            if not _IDENTIFIER_RE.fullmatch(canonical):
                raise ValueError("canonical algo-opt-pack-v1 task_id invalid")
            if canonical != self.track_or_task:
                object.__setattr__(self, "track_or_task", canonical)
        if self.baseline_metric is not None and (
            not math.isfinite(self.baseline_metric) or self.baseline_metric <= 0.0
        ):
            raise ValueError("baseline_metric must be finite and > 0 when provided")
        if self.effective_baseline is not None and (
            not math.isfinite(self.effective_baseline) or self.effective_baseline <= 0.0
        ):
            raise ValueError("effective_baseline must be finite and > 0 when provided")
        if self.best_verified_metric is not None and (
            not math.isfinite(self.best_verified_metric) or self.best_verified_metric <= 0.0
        ):
            raise ValueError("best_verified_metric must be finite and > 0 when provided")
        if self.split == "held_out" and not self.never_train:
            raise ValueError("held_out result must set never_train=True")
        if self.split == "train" and self.never_train:
            raise ValueError("train result must set never_train=False")
        if self.pack_id == algo_opt_pack.PACK_ID and self.split not in ("train", "held_out"):
            raise ValueError("algo-opt-pack-v1 result must declare train or held_out split")
        if self.pack_id != algo_opt_pack.PACK_ID and self.split != "eval":
            raise ValueError(f"{self.pack_id} result must declare split='eval'")
        return self


class FrontierEvalRun(_StrictFrozenModel):
    """Complete deterministic multi-arm evaluation run log."""

    kind: Literal["swarmlab.frontier_eval_run.v1"] = RUN_KIND
    schema_version: Literal[1] = HARNESS_SCHEMA_VERSION
    run_id: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    registry_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    arms: tuple[ArmSpec, ...]
    targets: tuple[PackTarget, ...]
    budgets: dict[str, BudgetSpec]
    results: tuple[TargetArmResult, ...]


def _resolve_target_budget(
    target: PackTarget,
    budgets: BudgetSpec | Mapping[str, BudgetSpec],
) -> BudgetSpec:
    if isinstance(budgets, BudgetSpec):
        return budgets
    canonical_track = _canonicalize_track_or_task(target.pack_id, target.track_or_task)
    if target.pack_id == algo_opt_pack.PACK_ID:
        bare = algo_opt_pack.parse_task_id(canonical_track)
        double_prefixed = f"{target.pack_id}:{canonical_track}"
        matched: list[BudgetSpec] = []
        for candidate_key in (canonical_track, double_prefixed, bare):
            if candidate_key in budgets:
                matched.append(budgets[candidate_key])
        if matched:
            first = matched[0]
            if any(b != first for b in matched[1:]):
                raise BudgetConfigurationError(f"conflicting alias budgets for {canonical_track}")
            return first
        if target.pack_id in budgets:
            return budgets[target.pack_id]
        raise BudgetConfigurationError(
            f"missing matched budget for pack={target.pack_id} target={canonical_track}"
        )

    qualified = f"{target.pack_id}:{canonical_track}"
    if qualified in budgets:
        return budgets[qualified]
    if target.pack_id in budgets:
        return budgets[target.pack_id]
    raise BudgetConfigurationError(
        f"missing matched budget for pack={target.pack_id} target={canonical_track}"
    )


def _validate_target_against_registry(
    target: PackTarget,
    registry: FrontierPackRegistry,
    *,
    allow_held_out: bool,
) -> None:
    record = registry.get_pack(target.pack_id)
    by_name = {info.track_or_task: info for info in record.tracks}
    lookup = _canonicalize_track_or_task(target.pack_id, target.track_or_task)
    info = by_name.get(lookup)
    if info is None:
        raise PackVerificationError(
            f"target {target.track_or_task!r} not found in verified pack {target.pack_id}"
        )
    if target.direction is not info.direction:
        raise PackVerificationError(
            f"direction mismatch for {target.pack_id}:{info.track_or_task}: "
            f"got {target.direction.value}, expected {info.direction.value}"
        )
    if target.metric_key != info.metric_key:
        raise PackVerificationError(
            f"metric_key mismatch for {target.pack_id}:{info.track_or_task}: "
            f"got {target.metric_key!r}, expected {info.metric_key!r}"
        )
    if target.baseline_metric != info.baseline_metric:
        raise PackVerificationError(
            f"baseline_metric mismatch for {target.pack_id}:{info.track_or_task}: "
            f"got {target.baseline_metric!r}, expected {info.baseline_metric!r}"
        )
    if target.split != info.split or target.never_train is not info.never_train:
        raise SplitIsolationError(
            f"split/never_train mismatch for {target.pack_id}:{info.track_or_task}: "
            f"got ({target.split}, {target.never_train}), expected ({info.split}, {info.never_train})"
        )
    if (info.split == "held_out" or info.never_train) and not allow_held_out:
        raise SplitIsolationError(
            f"held_out target {info.track_or_task} requires allow_held_out=True"
        )


def _evaluate_single_arm_target(
    *,
    arm: ArmSpec,
    target: PackTarget,
    budget: BudgetSpec,
    registry_sha256: str,
    solver: SolverCallback,
    verifier: VerifierCallback,
) -> TargetArmResult:
    effective_baseline: float | None = target.baseline_metric
    current_best: float | None = target.baseline_metric
    best_verified_metric: float | None = None

    total_cost = 0.0
    total_wall = 0.0
    rejected_cost = 0.0
    rejected_wall = 0.0
    attempts_executed = 0
    attempts_rejected_budget = 0
    verified_attempts = 0
    improvement_count = 0
    cumulative_log = 0.0
    calls_to_first: int | None = None
    time_to_first: float | None = None
    cost_to_first: float | None = None
    trajectory: list[AnytimePoint] = []
    stop_reason: StopReason = "max_attempts"

    for attempt_idx in range(1, budget.max_attempts + 1):
        if total_cost >= budget.max_cost_usd - _BUDGET_EPS:
            stop_reason = "max_cost_usd"
            break
        if total_wall >= budget.max_wall_seconds - _BUDGET_EPS:
            stop_reason = "max_wall_seconds"
            break

        ctx = AttemptContext(
            arm=arm,
            target=target,
            attempt_index=attempt_idx,
            remaining_attempts=budget.max_attempts - attempts_executed,
            remaining_cost_usd=max(0.0, budget.max_cost_usd - total_cost),
            remaining_wall_seconds=max(0.0, budget.max_wall_seconds - total_wall),
            current_best_metric=current_best,
            baseline_metric=effective_baseline,
            registry_sha256=registry_sha256,
        )
        proposal = solver(ctx)
        if proposal is None:
            stop_reason = "solver_stopped"
            break

        # Reject proposals that already exceed remaining budget before invoking verifier,
        # while still recording actual rejected spend so it cannot flatter efficiency metrics.
        if total_cost + proposal.cost_usd > budget.max_cost_usd + _BUDGET_EPS:
            attempts_rejected_budget += 1
            rejected_cost += proposal.cost_usd
            rejected_wall += proposal.wall_seconds
            stop_reason = "max_cost_usd"
            break
        if total_wall + proposal.wall_seconds > budget.max_wall_seconds + _BUDGET_EPS:
            attempts_rejected_budget += 1
            rejected_cost += proposal.cost_usd
            rejected_wall += proposal.wall_seconds
            stop_reason = "max_wall_seconds"
            break

        outcome = verifier(ctx, proposal)
        attempt_cost = proposal.cost_usd + outcome.verifier_cost_usd
        attempt_wall = proposal.wall_seconds + outcome.verifier_wall_seconds

        # Enforce hard matched-budget caps fail-closed: over-budget outcomes never advance frontier,
        # but their spend and wall time are recorded separately and counted in efficiency ratios.
        if total_cost + attempt_cost > budget.max_cost_usd + _BUDGET_EPS:
            attempts_rejected_budget += 1
            rejected_cost += attempt_cost
            rejected_wall += attempt_wall
            stop_reason = "max_cost_usd"
            break
        if total_wall + attempt_wall > budget.max_wall_seconds + _BUDGET_EPS:
            attempts_rejected_budget += 1
            rejected_cost += attempt_cost
            rejected_wall += attempt_wall
            stop_reason = "max_wall_seconds"
            break

        attempts_executed += 1
        total_cost += attempt_cost
        total_wall += attempt_wall

        is_improved = False
        inc_log = 0.0
        if outcome.verified and outcome.metric_value is not None:
            verified_attempts += 1
            val = outcome.metric_value
            if best_verified_metric is None or is_strict_improvement(
                target.direction, best_verified_metric, val
            ):
                best_verified_metric = val
            if current_best is None:
                # Packs with baseline_metric=None (e.g. yukon-consensus-fast) anchor on
                # the first verified score so subsequent improvements earn additive credit.
                effective_baseline = val
                current_best = val
            elif is_strict_improvement(target.direction, current_best, val):
                inc_log = log_improvement(target.direction, current_best, val)
                current_best = val
                is_improved = True
                improvement_count += 1
                cumulative_log += inc_log
                if calls_to_first is None:
                    calls_to_first = attempts_executed
                    time_to_first = total_wall
                    cost_to_first = total_cost

        trajectory.append(
            AnytimePoint(
                attempt_index=attempts_executed,
                candidate_id=proposal.candidate_id,
                verified=outcome.verified,
                metric_value=outcome.metric_value,
                attempt_cost_usd=attempt_cost,
                attempt_wall_seconds=attempt_wall,
                cumulative_cost_usd=total_cost,
                cumulative_wall_seconds=total_wall,
                best_verified_metric=best_verified_metric,
                is_improvement=is_improved,
                incremental_log_improvement=inc_log,
                cumulative_log_improvement=cumulative_log,
                receipt_id=outcome.receipt_id,
                failure_reason=outcome.failure_reason,
                evidence_level=outcome.evidence_level,
            )
        )

        if attempts_executed >= budget.max_attempts:
            stop_reason = "max_attempts"
            break
        if total_cost >= budget.max_cost_usd - _BUDGET_EPS:
            stop_reason = "max_cost_usd"
            break
        if total_wall >= budget.max_wall_seconds - _BUDGET_EPS:
            stop_reason = "max_wall_seconds"
            break

    actual_total_cost = total_cost + rejected_cost
    cost_per_imp = (actual_total_cost / improvement_count) if improvement_count > 0 else None
    cost_per_log = (actual_total_cost / cumulative_log) if cumulative_log > 0.0 else None

    return TargetArmResult(
        arm_id=arm.arm_id,
        pack_id=target.pack_id,
        track_or_task=target.track_or_task,
        direction=target.direction,
        metric_key=target.metric_key,
        split=target.split,
        never_train=target.never_train,
        budget=budget,
        baseline_metric=target.baseline_metric,
        effective_baseline=effective_baseline,
        best_verified_metric=best_verified_metric,
        attempts_executed=attempts_executed,
        attempts_rejected_budget=attempts_rejected_budget,
        verified_attempts=verified_attempts,
        improvement_count=improvement_count,
        total_cost_usd=total_cost,
        total_wall_seconds=total_wall,
        rejected_cost_usd=rejected_cost,
        rejected_wall_seconds=rejected_wall,
        cumulative_log_improvement=cumulative_log,
        cost_per_verified_improvement=cost_per_imp,
        cost_per_unit_log_improvement=cost_per_log,
        calls_to_first_improvement=calls_to_first,
        time_to_first_improvement_seconds=time_to_first,
        cost_to_first_improvement_usd=cost_to_first,
        stop_reason=stop_reason,
        anytime_trajectory=tuple(trajectory),
    )


def evaluate_frontier_arms(
    *,
    registry: FrontierPackRegistry,
    arms: Sequence[ArmSpec],
    targets: Sequence[PackTarget],
    budgets: BudgetSpec | Mapping[str, BudgetSpec],
    solver: SolverCallback,
    verifier: VerifierCallback,
    run_id: str = "frontier-eval-v1",
    allow_held_out: bool = False,
) -> FrontierEvalRun:
    """Evaluate one or more arms under identical verified budgets across frontier packs."""
    _validate_identifier(run_id, label="run_id")
    if type(allow_held_out) is not bool:
        raise SplitIsolationError("allow_held_out must be bool")
    if not arms:
        raise FrontierEvalError("at least one arm is required")
    arm_ids = [arm.arm_id for arm in arms]
    if len(set(arm_ids)) != len(arm_ids):
        raise FrontierEvalError("duplicate arm_id values are not allowed")
    if not targets:
        raise FrontierEvalError("at least one PackTarget is required")

    canonical_targets: list[PackTarget] = []
    seen_targets: set[tuple[str, str]] = set()
    resolved_budgets: dict[str, BudgetSpec] = {}
    for target in targets:
        canonical_track = _canonicalize_track_or_task(target.pack_id, target.track_or_task)
        canonical_target = (
            target
            if target.track_or_task == canonical_track
            else target.model_copy(update={"track_or_task": canonical_track})
        )
        key = (canonical_target.pack_id, canonical_target.track_or_task)
        if key in seen_targets:
            raise FrontierEvalError(
                f"duplicate target: {canonical_target.pack_id}:{canonical_target.track_or_task}"
            )
        seen_targets.add(key)
        _validate_target_against_registry(canonical_target, registry, allow_held_out=allow_held_out)
        budget = _resolve_target_budget(canonical_target, budgets)
        resolved_budgets[
            _canonical_budget_key(canonical_target.pack_id, canonical_target.track_or_task)
        ] = budget
        canonical_targets.append(canonical_target)

    results: list[TargetArmResult] = []
    for target in canonical_targets:
        target_budget = resolved_budgets[
            _canonical_budget_key(target.pack_id, target.track_or_task)
        ]
        for arm in arms:
            results.append(
                _evaluate_single_arm_target(
                    arm=arm,
                    target=target,
                    budget=target_budget,
                    registry_sha256=registry.registry_sha256,
                    solver=solver,
                    verifier=verifier,
                )
            )

    return FrontierEvalRun(
        run_id=run_id,
        registry_sha256=registry.registry_sha256,
        arms=tuple(arms),
        targets=tuple(canonical_targets),
        budgets=resolved_budgets,
        results=tuple(results),
    )


def run_verified_frontier_eval(
    root: Path,
    *,
    arms: Sequence[ArmSpec],
    budgets: BudgetSpec | Mapping[str, BudgetSpec],
    solver: SolverCallback,
    verifier: VerifierCallback,
    pack_ids: Sequence[str] | None = None,
    tracks: Mapping[str, Sequence[str]] | None = None,
    algo_opt_split: Literal["train", "held_out"] = "train",
    allow_held_out: bool = False,
    include_all_tracks: bool = False,
    run_id: str = "frontier-eval-v1",
    spec_lock_checker: Callable[[Path], Sequence[str]] | None = None,
) -> tuple[FrontierPackRegistry, FrontierEvalRun]:
    """Verify frontier packs fail-closed, then execute matched-budget multi-arm eval."""
    registry = verify_frontier_packs(
        root,
        pack_ids=pack_ids,
        spec_lock_checker=spec_lock_checker,
    )
    targets = registry.build_targets(
        pack_ids=pack_ids,
        tracks=tracks,
        algo_opt_split=algo_opt_split,
        allow_held_out=allow_held_out,
        include_all_tracks=include_all_tracks,
    )
    eval_run = evaluate_frontier_arms(
        registry=registry,
        arms=arms,
        targets=targets,
        budgets=budgets,
        solver=solver,
        verifier=verifier,
        run_id=run_id,
        allow_held_out=allow_held_out,
    )
    return registry, eval_run


# ---------------------------------------------------------------------------
# Split firewall helpers & run log loading
# ---------------------------------------------------------------------------


def _expand_held_out_ids(raw_ids: frozenset[str]) -> frozenset[str]:
    expanded: set[str] = set()
    for item in raw_ids:
        expanded.add(item)
        with contextlib.suppress(ValueError):
            bare = algo_opt_pack.parse_task_id(item)
            expanded.add(bare)
            expanded.add(algo_opt_pack.canonical_task_id(bare))
    return frozenset(expanded)


def assert_no_never_train_payloads(
    obj: object,
    *,
    held_out_task_ids: frozenset[str] = frozenset(),
    in_never_train_scope: bool = False,
) -> None:
    """Fail closed if any ``never_train`` / ``held_out`` object carries raw payload fields."""
    normalized_held_out = _expand_held_out_ids(held_out_task_ids)
    stack: list[tuple[object, bool, int]] = [(obj, in_never_train_scope, 0)]
    while stack:
        current, scoped_in, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            raise FrontierEvalError(f"object nesting depth exceeds {MAX_JSON_DEPTH}")
        if isinstance(current, Mapping):
            mapping = cast(Mapping[str, object], current)
            split_val = mapping.get("split")
            never_train_val = mapping.get("never_train")
            track_val = mapping.get("track_or_task") or mapping.get("task_id")
            is_held_out_task = False
            if isinstance(track_val, str):
                is_held_out_task = track_val in normalized_held_out
                if not is_held_out_task:
                    with contextlib.suppress(ValueError):
                        bare = algo_opt_pack.parse_task_id(track_val)
                        is_held_out_task = (
                            bare in normalized_held_out
                            or algo_opt_pack.canonical_task_id(bare) in normalized_held_out
                        )
            if is_held_out_task and (split_val == "train" or never_train_val is False):
                raise SplitIsolationError(
                    f"held_out task {sanitize_display_text(repr(track_val))} "
                    "mislabeled as train or never_train=False"
                )
            scoped = (
                scoped_in or split_val == "held_out" or never_train_val is True or is_held_out_task
            )
            if scoped:
                leaked = sorted(k for k in mapping if k in FORBIDDEN_NEVER_TRAIN_KEYS)
                if leaked:
                    raise SplitIsolationError(
                        f"forbidden never_train payload field(s) present: {', '.join(leaked)}"
                    )
            for value in mapping.values():
                if isinstance(value, (Mapping, list, tuple)):
                    stack.append((cast(object, value), scoped, depth + 1))
        elif isinstance(current, (list, tuple)):
            for item in cast(Sequence[object], current):
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((cast(object, item), scoped_in, depth + 1))


def export_train_records(
    runs: FrontierEvalRun | Sequence[FrontierEvalRun],
    *,
    registry: FrontierPackRegistry | None = None,
    held_out_task_ids: frozenset[str] | None = None,
) -> tuple[TargetArmResult, ...]:
    """Return strictly ``train`` (``never_train=False``) results with zero held_out leakage.

    Fail-closed: requires an authoritative ``registry`` (containing ``algo-opt-pack-v1``)
    or a non-empty ``held_out_task_ids`` set whenever ``algo-opt-pack-v1`` or ``train``
    records are present, preventing relabeled held-out tasks from exporting as train.
    """
    run_list = (runs,) if isinstance(runs, FrontierEvalRun) else tuple(runs)
    split_map = registry.algo_opt_split_map() if registry is not None else {}
    effective_held_out_set: set[str] = set()
    if registry is not None:
        effective_held_out_set.update(registry.held_out_task_ids())
    if held_out_task_ids is not None:
        effective_held_out_set.update(_expand_held_out_ids(held_out_task_ids))
    effective_held_out = frozenset(effective_held_out_set)

    exported: list[TargetArmResult] = []
    for run in run_list:
        for res in run.results:
            if (res.pack_id == algo_opt_pack.PACK_ID or res.split == "train") and (
                not effective_held_out
            ):
                raise SplitIsolationError(
                    "export_train_records requires an authoritative registry or non-empty "
                    "held_out_task_ids for algo-opt-pack-v1 / train records"
                )
            canonical_track = _canonicalize_track_or_task(res.pack_id, res.track_or_task)
            if res.pack_id == algo_opt_pack.PACK_ID and split_map:
                expected = split_map.get(canonical_track)
                if expected is None:
                    raise SplitIsolationError(
                        f"unknown algo-opt-pack-v1 result in train export: {canonical_track}"
                    )
                if (res.split, res.never_train) != expected:
                    raise SplitIsolationError(
                        f"algo-opt-pack-v1 task {canonical_track} split/never_train tampered "
                        f"in train export: got ({res.split}, {res.never_train}), expected {expected}"
                    )

            is_known_held_out = canonical_track in effective_held_out
            if res.pack_id == algo_opt_pack.PACK_ID:
                bare = algo_opt_pack.parse_task_id(canonical_track)
                is_known_held_out = is_known_held_out or bare in effective_held_out
            if is_known_held_out:
                if res.split == "train" or not res.never_train:
                    raise SplitIsolationError(
                        f"held_out task {canonical_track} mislabeled in train export"
                    )
                continue
            if res.split == "train":
                if res.never_train:
                    raise SplitIsolationError(
                        f"train result {canonical_track} unexpectedly flagged never_train=True"
                    )
                exported.append(res)
    return tuple(exported)


def _float_close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=_REPLAY_REL_TOL, abs_tol=_REPLAY_ABS_TOL)


def _opt_float_close(a: float | None, b: float | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return _float_close(a, b)


def _verify_result_integrity(res: TargetArmResult) -> None:
    """Replay trajectory fail-closed, verifying every aggregate and budget cap."""
    label = f"arm={res.arm_id} target={res.pack_id}:{res.track_or_task}"
    if res.attempts_executed != len(res.anytime_trajectory):
        raise FrontierEvalError(
            f"{label}: attempts_executed ({res.attempts_executed}) != "
            f"trajectory length ({len(res.anytime_trajectory)})"
        )
    if res.attempts_executed > res.budget.max_attempts:
        raise BudgetConfigurationError(
            f"{label}: attempts_executed ({res.attempts_executed}) exceeds "
            f"max_attempts ({res.budget.max_attempts})"
        )
    if res.attempts_rejected_budget not in (0, 1):
        raise BudgetConfigurationError(
            f"{label}: attempts_rejected_budget ({res.attempts_rejected_budget}) must be 0 or 1"
        )
    if res.attempts_rejected_budget == 0 and (
        res.rejected_cost_usd > _BUDGET_EPS or res.rejected_wall_seconds > _BUDGET_EPS
    ):
        raise FrontierEvalError(
            f"{label}: non-zero rejected spend/wall with attempts_rejected_budget=0"
        )
    if res.attempts_rejected_budget == 1 and res.stop_reason not in (
        "max_cost_usd",
        "max_wall_seconds",
    ):
        raise FrontierEvalError(
            f"{label}: attempts_rejected_budget={res.attempts_rejected_budget} "
            f"requires budget stop_reason, got {res.stop_reason!r}"
        )

    effective_baseline: float | None = res.baseline_metric
    current_best: float | None = res.baseline_metric
    best_verified: float | None = None
    cum_cost = 0.0
    cum_wall = 0.0
    verified_attempts = 0
    improvement_count = 0
    cum_log = 0.0
    calls_to_first: int | None = None
    time_to_first: float | None = None
    cost_to_first: float | None = None

    for idx, pt in enumerate(res.anytime_trajectory, start=1):
        if pt.attempt_index != idx:
            raise FrontierEvalError(
                f"{label}: trajectory attempt_index drift at position {idx}: got {pt.attempt_index}"
            )
        if cum_cost >= res.budget.max_cost_usd - _BUDGET_EPS:
            raise BudgetConfigurationError(
                f"{label}: trajectory attempt {idx} occurs after max_cost_usd "
                f"({res.budget.max_cost_usd}) was already exhausted ({cum_cost})"
            )
        if cum_wall >= res.budget.max_wall_seconds - _BUDGET_EPS:
            raise BudgetConfigurationError(
                f"{label}: trajectory attempt {idx} occurs after max_wall_seconds "
                f"({res.budget.max_wall_seconds}) was already exhausted ({cum_wall})"
            )
        cum_cost += pt.attempt_cost_usd
        cum_wall += pt.attempt_wall_seconds
        if cum_cost > res.budget.max_cost_usd + _BUDGET_EPS:
            raise BudgetConfigurationError(
                f"{label}: cumulative cost ({cum_cost}) exceeds max_cost_usd "
                f"({res.budget.max_cost_usd}) at attempt {idx}"
            )
        if cum_wall > res.budget.max_wall_seconds + _BUDGET_EPS:
            raise BudgetConfigurationError(
                f"{label}: cumulative wall ({cum_wall}) exceeds max_wall_seconds "
                f"({res.budget.max_wall_seconds}) at attempt {idx}"
            )
        if not _float_close(pt.cumulative_cost_usd, cum_cost):
            raise FrontierEvalError(
                f"{label}: trajectory cumulative_cost_usd mismatch at attempt {idx}"
            )
        if not _float_close(pt.cumulative_wall_seconds, cum_wall):
            raise FrontierEvalError(
                f"{label}: trajectory cumulative_wall_seconds mismatch at attempt {idx}"
            )

        is_improved = False
        inc_log = 0.0
        if pt.verified:
            if (
                pt.metric_value is None
                or not math.isfinite(pt.metric_value)
                or pt.metric_value <= 0.0
            ):
                raise FrontierEvalError(
                    f"{label}: verified attempt {idx} missing positive finite metric_value"
                )
            verified_attempts += 1
            val = pt.metric_value
            if best_verified is None or is_strict_improvement(res.direction, best_verified, val):
                best_verified = val
            if current_best is None:
                effective_baseline = val
                current_best = val
            elif is_strict_improvement(res.direction, current_best, val):
                inc_log = log_improvement(res.direction, current_best, val)
                current_best = val
                is_improved = True
                improvement_count += 1
                cum_log += inc_log
                if calls_to_first is None:
                    calls_to_first = idx
                    time_to_first = cum_wall
                    cost_to_first = cum_cost

        if not _opt_float_close(pt.best_verified_metric, best_verified):
            raise FrontierEvalError(
                f"{label}: trajectory best_verified_metric mismatch at attempt {idx}"
            )
        if pt.is_improvement is not is_improved:
            raise FrontierEvalError(f"{label}: trajectory is_improvement mismatch at attempt {idx}")
        if not _float_close(pt.incremental_log_improvement, inc_log):
            raise FrontierEvalError(
                f"{label}: trajectory incremental_log_improvement mismatch at attempt {idx}"
            )
        if not _float_close(pt.cumulative_log_improvement, cum_log):
            raise FrontierEvalError(
                f"{label}: trajectory cumulative_log_improvement mismatch at attempt {idx}"
            )

    if res.total_cost_usd > res.budget.max_cost_usd + _BUDGET_EPS:
        raise BudgetConfigurationError(
            f"{label}: total_cost_usd ({res.total_cost_usd}) exceeds "
            f"max_cost_usd ({res.budget.max_cost_usd})"
        )
    if res.total_wall_seconds > res.budget.max_wall_seconds + _BUDGET_EPS:
        raise BudgetConfigurationError(
            f"{label}: total_wall_seconds ({res.total_wall_seconds}) exceeds "
            f"max_wall_seconds ({res.budget.max_wall_seconds})"
        )
    if res.verified_attempts != verified_attempts:
        raise FrontierEvalError(
            f"{label}: verified_attempts ({res.verified_attempts}) != replayed ({verified_attempts})"
        )
    if res.improvement_count != improvement_count:
        raise FrontierEvalError(
            f"{label}: improvement_count ({res.improvement_count}) != replayed ({improvement_count})"
        )
    if not _opt_float_close(res.effective_baseline, effective_baseline):
        raise FrontierEvalError(
            f"{label}: effective_baseline ({res.effective_baseline}) != replayed ({effective_baseline})"
        )
    if not _opt_float_close(res.best_verified_metric, best_verified):
        raise FrontierEvalError(
            f"{label}: best_verified_metric ({res.best_verified_metric}) != replayed ({best_verified})"
        )
    if not _float_close(res.cumulative_log_improvement, cum_log):
        raise FrontierEvalError(
            f"{label}: cumulative_log_improvement ({res.cumulative_log_improvement}) != replayed ({cum_log})"
        )
    if not _float_close(res.total_cost_usd, cum_cost):
        raise FrontierEvalError(
            f"{label}: total_cost_usd ({res.total_cost_usd}) != replayed ({cum_cost})"
        )
    if not _float_close(res.total_wall_seconds, cum_wall):
        raise FrontierEvalError(
            f"{label}: total_wall_seconds ({res.total_wall_seconds}) != replayed ({cum_wall})"
        )
    if res.calls_to_first_improvement != calls_to_first:
        raise FrontierEvalError(
            f"{label}: calls_to_first_improvement ({res.calls_to_first_improvement}) != "
            f"replayed ({calls_to_first})"
        )
    if not _opt_float_close(res.time_to_first_improvement_seconds, time_to_first):
        raise FrontierEvalError(
            f"{label}: time_to_first_improvement_seconds ({res.time_to_first_improvement_seconds}) "
            f"!= replayed ({time_to_first})"
        )
    if not _opt_float_close(res.cost_to_first_improvement_usd, cost_to_first):
        raise FrontierEvalError(
            f"{label}: cost_to_first_improvement_usd ({res.cost_to_first_improvement_usd}) "
            f"!= replayed ({cost_to_first})"
        )

    actual_total_cost = cum_cost + res.rejected_cost_usd
    expected_cost_per_imp = (
        (actual_total_cost / improvement_count) if improvement_count > 0 else None
    )
    expected_cost_per_log = (actual_total_cost / cum_log) if cum_log > 0.0 else None
    if not _opt_float_close(res.cost_per_verified_improvement, expected_cost_per_imp):
        raise FrontierEvalError(
            f"{label}: cost_per_verified_improvement ({res.cost_per_verified_improvement}) "
            f"!= replayed ({expected_cost_per_imp})"
        )
    if not _opt_float_close(res.cost_per_unit_log_improvement, expected_cost_per_log):
        raise FrontierEvalError(
            f"{label}: cost_per_unit_log_improvement ({res.cost_per_unit_log_improvement}) "
            f"!= replayed ({expected_cost_per_log})"
        )

    attempts_exhausted = res.attempts_executed == res.budget.max_attempts
    cost_exhausted = cum_cost >= res.budget.max_cost_usd - _BUDGET_EPS
    wall_exhausted = cum_wall >= res.budget.max_wall_seconds - _BUDGET_EPS

    if res.attempts_rejected_budget == 1:
        if attempts_exhausted or cost_exhausted or wall_exhausted:
            raise BudgetConfigurationError(
                f"{label}: attempts_rejected_budget=1 is inconsistent with already-exhausted "
                f"budget (attempts={res.attempts_executed}/{res.budget.max_attempts}, "
                f"cost={cum_cost}/{res.budget.max_cost_usd}, "
                f"wall={cum_wall}/{res.budget.max_wall_seconds})"
            )
        if res.stop_reason == "max_cost_usd":
            if (
                res.rejected_cost_usd <= 0.0
                or cum_cost + res.rejected_cost_usd <= res.budget.max_cost_usd + _BUDGET_EPS
            ):
                raise BudgetConfigurationError(
                    f"{label}: attempts_rejected_budget=1 with stop_reason='max_cost_usd' "
                    f"requires rejected_cost_usd > 0 and total_cost_usd + rejected_cost_usd > "
                    f"max_cost_usd ({res.budget.max_cost_usd}), got "
                    f"{cum_cost} + {res.rejected_cost_usd}"
                )
        else:
            if cum_cost + res.rejected_cost_usd > res.budget.max_cost_usd + _BUDGET_EPS:
                raise FrontierEvalError(
                    f"{label}: stop_reason='max_wall_seconds' inconsistent with rejected "
                    f"attempt exceeding max_cost_usd ({cum_cost} + {res.rejected_cost_usd} > "
                    f"{res.budget.max_cost_usd})"
                )
            if (
                res.rejected_wall_seconds <= 0.0
                or cum_wall + res.rejected_wall_seconds <= res.budget.max_wall_seconds + _BUDGET_EPS
            ):
                raise BudgetConfigurationError(
                    f"{label}: attempts_rejected_budget=1 with stop_reason='max_wall_seconds' "
                    f"requires rejected_wall_seconds > 0 and "
                    f"total_wall_seconds + rejected_wall_seconds > "
                    f"max_wall_seconds ({res.budget.max_wall_seconds}), got "
                    f"{cum_wall} + {res.rejected_wall_seconds}"
                )
    else:
        if attempts_exhausted:
            expected_stop_reason: StopReason = "max_attempts"
        elif cost_exhausted:
            expected_stop_reason = "max_cost_usd"
        elif wall_exhausted:
            expected_stop_reason = "max_wall_seconds"
        else:
            expected_stop_reason = "solver_stopped"
        if res.stop_reason != expected_stop_reason:
            raise FrontierEvalError(
                f"{label}: stop_reason={res.stop_reason!r} inconsistent with "
                f"replayed terminal state (expected {expected_stop_reason!r})"
            )


def _normalize_run_budget_key(raw_key: str) -> str:
    prefix = f"{algo_opt_pack.PACK_ID}:"
    if raw_key.startswith(prefix):
        rest = raw_key[len(prefix) :]
        if rest.startswith(prefix):
            return algo_opt_pack.canonical_task_id(rest)
        return algo_opt_pack.canonical_task_id(raw_key)
    return raw_key


def _validate_run_integrity(
    run: FrontierEvalRun,
    *,
    registry: FrontierPackRegistry | None,
    held_out_task_ids: frozenset[str] = frozenset(),
) -> None:
    """Validate declared metadata, registry digest, all packs' targets, budgets, and replayed trajectories."""
    _validate_identifier(run.run_id, label="run_id")
    if not run.arms:
        raise FrontierEvalError(f"run {run.run_id}: declared arms cannot be empty")
    if not run.targets:
        raise FrontierEvalError(f"run {run.run_id}: declared targets cannot be empty")
    if not run.budgets:
        raise BudgetConfigurationError(f"run {run.run_id}: declared budgets cannot be empty")
    if not run.results:
        raise FrontierEvalError(f"run {run.run_id}: results cannot be empty")

    declared_arm_ids = [arm.arm_id for arm in run.arms]
    if len(set(declared_arm_ids)) != len(declared_arm_ids):
        raise FrontierEvalError(f"run {run.run_id}: duplicate declared arm_id")
    declared_arm_set = set(declared_arm_ids)

    declared_targets: dict[tuple[str, str], PackTarget] = {}
    expected_budget_keys: set[str] = set()
    run_pack_ids: set[str] = set()
    for target in run.targets:
        canonical_track = _canonicalize_track_or_task(target.pack_id, target.track_or_task)
        tkey = (target.pack_id, canonical_track)
        if tkey in declared_targets:
            raise FrontierEvalError(
                f"run {run.run_id}: duplicate declared target {target.pack_id}:{canonical_track}"
            )
        declared_targets[tkey] = target
        expected_budget_keys.add(_canonical_budget_key(target.pack_id, canonical_track))
        run_pack_ids.add(target.pack_id)

    normalized_budgets: dict[str, BudgetSpec] = {}
    for raw_bkey, bspec in run.budgets.items():
        try:
            norm_bkey = _normalize_run_budget_key(raw_bkey)
        except ValueError as exc:
            raise BudgetConfigurationError(
                f"run {run.run_id}: invalid budget key {raw_bkey!r}: {exc}"
            ) from exc
        if norm_bkey in normalized_budgets and normalized_budgets[norm_bkey] != bspec:
            raise BudgetConfigurationError(
                f"run {run.run_id}: conflicting duplicate budget alias for {norm_bkey!r}"
            )
        normalized_budgets[norm_bkey] = bspec

    if set(normalized_budgets.keys()) != expected_budget_keys:
        raise BudgetConfigurationError(
            f"run {run.run_id}: declared budgets keys do not match declared targets"
        )

    seen_result_pairs: set[tuple[str, str, str]] = set()
    for res in run.results:
        if res.arm_id not in declared_arm_set:
            raise FrontierEvalError(
                f"run {run.run_id}: result references undeclared arm_id {res.arm_id!r}"
            )
        canonical_track = _canonicalize_track_or_task(res.pack_id, res.track_or_task)
        tkey = (res.pack_id, canonical_track)
        declared_target = declared_targets.get(tkey)
        if declared_target is None:
            raise FrontierEvalError(
                f"run {run.run_id}: result references undeclared target "
                f"{res.pack_id}:{canonical_track}"
            )
        pair_key = (res.arm_id, res.pack_id, canonical_track)
        if pair_key in seen_result_pairs:
            raise FrontierEvalError(
                f"run {run.run_id}: duplicate result for arm={res.arm_id} "
                f"target={res.pack_id}:{canonical_track}"
            )
        seen_result_pairs.add(pair_key)
        run_pack_ids.add(res.pack_id)

        if res.direction is not declared_target.direction:
            raise PackVerificationError(
                f"run {run.run_id}: result direction mismatch on {res.pack_id}:{canonical_track}"
            )
        if res.metric_key != declared_target.metric_key:
            raise PackVerificationError(
                f"run {run.run_id}: result metric_key mismatch on {res.pack_id}:{canonical_track}"
            )
        if res.baseline_metric != declared_target.baseline_metric:
            raise PackVerificationError(
                f"run {run.run_id}: result baseline_metric mismatch on "
                f"{res.pack_id}:{canonical_track}"
            )
        if res.split != declared_target.split or res.never_train is not declared_target.never_train:
            raise SplitIsolationError(
                f"run {run.run_id}: result split/never_train mismatch on "
                f"{res.pack_id}:{canonical_track}"
            )
        bkey = _canonical_budget_key(res.pack_id, canonical_track)
        if res.budget != normalized_budgets[bkey]:
            raise BudgetConfigurationError(
                f"run {run.run_id}: result budget mismatch with declared budget on {bkey}"
            )
        _verify_result_integrity(res)

    expected_pairs = {
        (arm_id, pack_id, track)
        for arm_id in declared_arm_set
        for (pack_id, track) in declared_targets
    }
    if seen_result_pairs != expected_pairs:
        raise FrontierEvalError(
            f"run {run.run_id}: results do not match declared arms x targets matrix"
        )

    if registry is not None:
        if not registry.matches_registry_sha256(run.registry_sha256, sorted(run_pack_ids)):
            raise PackVerificationError(
                f"run {run.run_id}: registry_sha256 {run.registry_sha256} does not match "
                "authoritative pack registry"
            )
        for target in run.targets:
            _validate_target_against_registry(target, registry, allow_held_out=True)
    elif algo_opt_pack.PACK_ID in run_pack_ids:
        expanded_held_out = _expand_held_out_ids(held_out_task_ids)
        if not expanded_held_out:
            raise SplitIsolationError(
                f"run {run.run_id}: algo-opt-pack-v1 validation requires an authoritative "
                "registry or non-empty held_out_task_ids"
            )
        for target in run.targets:
            if target.pack_id == algo_opt_pack.PACK_ID:
                canonical_track = _canonicalize_track_or_task(target.pack_id, target.track_or_task)
                bare = algo_opt_pack.parse_task_id(canonical_track)
                if (canonical_track in expanded_held_out or bare in expanded_held_out) and (
                    target.split == "train" or not target.never_train
                ):
                    raise SplitIsolationError(
                        f"run {run.run_id}: held_out task {canonical_track} mislabeled as train"
                    )


def _validate_run_object(
    obj: Mapping[str, object],
    *,
    label: str,
    registry: FrontierPackRegistry | None,
    held_out_task_ids: frozenset[str],
) -> FrontierEvalRun:
    assert_no_never_train_payloads(obj, held_out_task_ids=held_out_task_ids)
    try:
        raw_json = json.dumps(obj, allow_nan=False)
        run = FrontierEvalRun.model_validate_json(raw_json)
    except (ValidationError, TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise FrontierEvalError(f"{label}: invalid FrontierEvalRun: {exc}") from exc
    _validate_run_integrity(run, registry=registry, held_out_task_ids=held_out_task_ids)
    return run


def _parse_run_file(
    path: Path,
    *,
    registry: FrontierPackRegistry | None,
    held_out_task_ids: frozenset[str],
) -> list[FrontierEvalRun]:
    raw = read_regular_file_nofollow(path, max_bytes=MAX_JSON_FILE_BYTES, label=str(path))
    parsed_runs: list[FrontierEvalRun] = []

    if path.suffix.lower() == ".jsonl":
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FrontierEvalError(f"{path}: invalid UTF-8") from exc
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = parse_strict_json_object(stripped, label=f"{path}:{lineno}")
            parsed_runs.append(
                _validate_run_object(
                    obj,
                    label=f"{path}:{lineno}",
                    registry=registry,
                    held_out_task_ids=held_out_task_ids,
                )
            )
        if not parsed_runs:
            raise FrontierEvalError(f"{path}: empty JSONL run file")
        return parsed_runs

    parsed = parse_strict_json(raw, label=str(path))
    if isinstance(parsed, dict):
        return [
            _validate_run_object(
                cast(dict[str, object], parsed),
                label=str(path),
                registry=registry,
                held_out_task_ids=held_out_task_ids,
            )
        ]
    if isinstance(parsed, list):
        items = cast(list[object], parsed)
        if not items:
            raise FrontierEvalError(f"{path}: empty JSON run list")
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise FrontierEvalError(f"{path}[{idx}]: expected FrontierEvalRun object")
            parsed_runs.append(
                _validate_run_object(
                    cast(dict[str, object], item),
                    label=f"{path}[{idx}]",
                    registry=registry,
                    held_out_task_ids=held_out_task_ids,
                )
            )
        return parsed_runs
    raise FrontierEvalError(f"{path}: expected JSON object or list of FrontierEvalRun")


def load_eval_runs(
    path: Path,
    *,
    registry: FrontierPackRegistry | None = None,
    held_out_task_ids: frozenset[str] | None = None,
) -> tuple[FrontierEvalRun, ...]:
    """Load one or more ``FrontierEvalRun`` logs from a file or directory fail-closed."""
    refuse_symlinks_in_path(path)
    refuse_symlinks_in_path(path.absolute())
    held_out_set: set[str] = set()
    if registry is not None:
        held_out_set.update(registry.held_out_task_ids())
    if held_out_task_ids is not None:
        held_out_set.update(_expand_held_out_ids(held_out_task_ids))
    held_out_ids = frozenset(held_out_set)

    if path.is_dir():
        files: list[Path] = []
        for entry in sorted(path.iterdir(), key=lambda p: p.name):
            if entry.is_symlink():
                raise PackVerificationError(f"symlink rejected in runs directory: {entry}")
            if entry.name.startswith("."):
                continue
            if entry.is_file() and entry.suffix.lower() in (".json", ".jsonl"):
                files.append(entry)
        if not files:
            raise FrontierEvalError(f"no .json or .jsonl run files found in {path}")
        loaded: list[FrontierEvalRun] = []
        for file_path in files:
            loaded.extend(
                _parse_run_file(
                    file_path,
                    registry=registry,
                    held_out_task_ids=held_out_ids,
                )
            )
        return tuple(loaded)

    return tuple(
        _parse_run_file(
            path,
            registry=registry,
            held_out_task_ids=held_out_ids,
        )
    )


# ---------------------------------------------------------------------------
# Multi-arm scorecard aggregation and deterministic Markdown rendering
# ---------------------------------------------------------------------------


class ArmAggregateMetrics(_StrictFrozenModel):
    """Aggregate frontier metrics for one arm over a set of targets in one split."""

    arm_id: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    targets_evaluated: int = Field(ge=0)
    targets_improved: int = Field(ge=0)
    total_attempts: int = Field(ge=0)
    verified_attempts: int = Field(ge=0)
    total_improvements: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    total_wall_seconds: float = Field(ge=0.0)
    rejected_cost_usd: float = Field(default=0.0, ge=0.0)
    rejected_wall_seconds: float = Field(default=0.0, ge=0.0)
    total_log_improvement: float = Field(ge=0.0)
    mean_log_improvement: float = Field(ge=0.0)
    cost_per_verified_improvement: float | None = None
    cost_per_unit_log_improvement: float | None = None
    mean_calls_to_first_improvement: float | None = None
    mean_time_to_first_improvement_seconds: float | None = None


class PairwiseArmComparison(_StrictFrozenModel):
    """Head-to-head comparison between arm A and arm B on shared matched-budget targets."""

    arm_a: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    arm_b: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)
    shared_targets: int = Field(ge=0)
    arm_a_wins: int = Field(ge=0)
    arm_b_wins: int = Field(ge=0)
    ties: int = Field(ge=0)
    delta_total_log_improvement: float
    delta_total_cost_usd: float
    delta_mean_calls_to_first_improvement: float | None = None
    winner: str = Field(min_length=1, pattern=IDENTIFIER_PATTERN)


class SplitScorecard(_StrictFrozenModel):
    """Scorecard strictly scoped to a single split (eval, train, or held_out)."""

    split: EvalSplit
    never_train: bool
    pack_ids: tuple[str, ...]
    arms: tuple[str, ...]
    arm_summaries: dict[str, ArmAggregateMetrics]
    per_pack: dict[str, dict[str, ArmAggregateMetrics]]
    pairwise_comparisons: tuple[PairwiseArmComparison, ...]

    @model_validator(mode="after")
    def _validate_identifiers(self) -> SplitScorecard:
        for pid in self.pack_ids:
            _validate_identifier(pid, label="pack_id")
        for aid in self.arms:
            _validate_identifier(aid, label="arm_id")
        return self


class ComparisonScorecard(_StrictFrozenModel):
    """Deterministic multi-arm scorecard partitioned strictly by split."""

    kind: Literal["swarmlab.frontier_eval_scorecard.v1"] = SCORECARD_KIND
    schema_version: Literal[1] = HARNESS_SCHEMA_VERSION
    registry_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_ids: tuple[str, ...]
    pack_ids: tuple[str, ...]
    arms: tuple[str, ...]
    by_split: dict[EvalSplit, SplitScorecard]
    scorecard_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _validate_identifiers(self) -> ComparisonScorecard:
        for rid in self.run_ids:
            _validate_identifier(rid, label="run_id")
        for pid in self.pack_ids:
            _validate_identifier(pid, label="pack_id")
        for aid in self.arms:
            _validate_identifier(aid, label="arm_id")
        return self


def _aggregate_arm_results(
    arm_id: str,
    items: Sequence[TargetArmResult],
    *,
    comparable_log_by_key: Mapping[tuple[str, str, str], float] | None = None,
) -> ArmAggregateMetrics:
    targets_evaluated = len(items)
    targets_improved = sum(1 for r in items if r.improvement_count > 0)
    total_attempts = sum(r.attempts_executed for r in items)
    verified_attempts = sum(r.verified_attempts for r in items)
    total_improvements = sum(r.improvement_count for r in items)
    total_cost = sum(r.total_cost_usd for r in items)
    total_wall = sum(r.total_wall_seconds for r in items)
    rejected_cost = sum(r.rejected_cost_usd for r in items)
    rejected_wall = sum(r.rejected_wall_seconds for r in items)
    if comparable_log_by_key is not None:
        total_log = sum(
            comparable_log_by_key[(r.arm_id, r.pack_id, r.track_or_task)] for r in items
        )
    else:
        total_log = sum(r.cumulative_log_improvement for r in items)
    mean_log = (total_log / targets_evaluated) if targets_evaluated > 0 else 0.0

    actual_total_cost = total_cost + rejected_cost
    cost_per_imp = (actual_total_cost / total_improvements) if total_improvements > 0 else None
    cost_per_log = (actual_total_cost / total_log) if total_log > 0.0 else None

    first_calls = [
        r.calls_to_first_improvement for r in items if r.calls_to_first_improvement is not None
    ]
    first_times = [
        r.time_to_first_improvement_seconds
        for r in items
        if r.time_to_first_improvement_seconds is not None
    ]
    mean_calls = (sum(first_calls) / len(first_calls)) if first_calls else None
    mean_time = (sum(first_times) / len(first_times)) if first_times else None

    return ArmAggregateMetrics(
        arm_id=arm_id,
        targets_evaluated=targets_evaluated,
        targets_improved=targets_improved,
        total_attempts=total_attempts,
        verified_attempts=verified_attempts,
        total_improvements=total_improvements,
        total_cost_usd=total_cost,
        total_wall_seconds=total_wall,
        rejected_cost_usd=rejected_cost,
        rejected_wall_seconds=rejected_wall,
        total_log_improvement=total_log,
        mean_log_improvement=mean_log,
        cost_per_verified_improvement=cost_per_imp,
        cost_per_unit_log_improvement=cost_per_log,
        mean_calls_to_first_improvement=mean_calls,
        mean_time_to_first_improvement_seconds=mean_time,
    )


def summarize_frontier_runs(
    runs: Sequence[FrontierEvalRun],
    *,
    registry: FrontierPackRegistry | None = None,
    require_matched_budget: bool = True,
    require_matched_targets: bool = True,
    require_same_registry: bool = True,
) -> ComparisonScorecard:
    """Aggregate one or more ``FrontierEvalRun`` objects into a split-segregated scorecard."""
    if not runs:
        raise FrontierEvalError("cannot summarize empty runs sequence")

    registries = {run.registry_sha256 for run in runs}
    if require_same_registry and len(registries) != 1:
        raise PackVerificationError(f"mismatched registry_sha256 across runs: {sorted(registries)}")
    registry_sha256 = runs[0].registry_sha256

    seen_keys: set[tuple[str, str, str, EvalSplit]] = set()
    budget_by_target: dict[tuple[str, str, EvalSplit], BudgetSpec] = {}
    meta_by_target: dict[tuple[str, str, EvalSplit], tuple[MetricDirection, str, float | None]] = {}
    results_by_split: dict[EvalSplit, list[TargetArmResult]] = {}
    all_arm_targets: dict[str, set[tuple[str, str, EvalSplit]]] = {}

    for run in runs:
        _validate_run_integrity(run, registry=registry)
        for arm in run.arms:
            all_arm_targets.setdefault(arm.arm_id, set())
        for res in run.results:
            if res.split == "held_out" and not res.never_train:
                raise SplitIsolationError(
                    f"held_out result {res.track_or_task} missing never_train"
                )
            if res.split == "train" and res.never_train:
                raise SplitIsolationError(f"train result {res.track_or_task} flagged never_train")
            canonical_track = _canonicalize_track_or_task(res.pack_id, res.track_or_task)
            canonical_res = (
                res
                if res.track_or_task == canonical_track
                else res.model_copy(update={"track_or_task": canonical_track})
            )
            dedup_key = (
                canonical_res.arm_id,
                canonical_res.pack_id,
                canonical_res.track_or_task,
                canonical_res.split,
            )
            if dedup_key in seen_keys:
                raise FrontierEvalError(
                    f"duplicate result for arm={canonical_res.arm_id} "
                    f"target={canonical_res.pack_id}:{canonical_res.track_or_task}"
                )
            seen_keys.add(dedup_key)

            target_key = (
                canonical_res.pack_id,
                canonical_res.track_or_task,
                canonical_res.split,
            )
            prior_meta = meta_by_target.get(target_key)
            current_meta = (
                canonical_res.direction,
                canonical_res.metric_key,
                canonical_res.baseline_metric,
            )
            if prior_meta is None:
                meta_by_target[target_key] = current_meta
            elif prior_meta != current_meta:
                raise PackVerificationError(
                    f"inconsistent target metadata across runs for "
                    f"{canonical_res.pack_id}:{canonical_res.track_or_task}: "
                    f"{prior_meta} != {current_meta}"
                )

            prior_budget = budget_by_target.get(target_key)
            if prior_budget is None:
                budget_by_target[target_key] = canonical_res.budget
            elif require_matched_budget and prior_budget != canonical_res.budget:
                raise BudgetConfigurationError(
                    f"unmatched budget on {canonical_res.pack_id}:{canonical_res.track_or_task}: "
                    f"{prior_budget} != {canonical_res.budget}"
                )

            all_arm_targets.setdefault(canonical_res.arm_id, set()).add(target_key)
            results_by_split.setdefault(canonical_res.split, []).append(canonical_res)

    if not results_by_split:
        raise FrontierEvalError("runs contain no evaluation results")

    # Compare target sets across ALL arms BEFORE partitioning by split so arms missing
    # an entire split are caught fail-closed under strict matched-target evaluation.
    if require_matched_targets and len(all_arm_targets) > 1:
        sorted_all_arms = sorted(all_arm_targets)
        reference_arm = sorted_all_arms[0]
        expected_targets = all_arm_targets[reference_arm]
        for other_arm in sorted_all_arms[1:]:
            if all_arm_targets[other_arm] != expected_targets:
                raise BudgetConfigurationError(
                    f"unmatched target sets across splits between "
                    f"{reference_arm!r} and {other_arm!r}"
                )

    all_pack_ids: set[str] = set()
    all_arms: set[str] = set()
    split_order: tuple[EvalSplit, ...] = ("eval", "train", "held_out")
    by_split: dict[EvalSplit, SplitScorecard] = {}

    for split in split_order:
        split_results = results_by_split.get(split)
        if not split_results:
            continue

        split_arms = tuple(sorted({r.arm_id for r in split_results}))
        split_packs = tuple(sorted({r.pack_id for r in split_results}))
        all_arms.update(split_arms)
        all_pack_ids.update(split_packs)

        by_arm: dict[str, list[TargetArmResult]] = {arm: [] for arm in split_arms}
        by_arm_target: dict[str, dict[tuple[str, str], TargetArmResult]] = {
            arm: {} for arm in split_arms
        }
        by_target: dict[tuple[str, str], list[TargetArmResult]] = {}
        for res in split_results:
            tkey = (res.pack_id, res.track_or_task)
            by_arm[res.arm_id].append(res)
            by_arm_target[res.arm_id][tkey] = res
            by_target.setdefault(tkey, []).append(res)

        # Compute common-anchor comparable log improvement for targets with baseline_metric=None
        # so an arm with a worse first verified score can never outrank a strictly better best score.
        comparable_log_by_key: dict[tuple[str, str, str], float] = {}
        for tkey, t_results in by_target.items():
            sample = t_results[0]
            if sample.baseline_metric is None:
                anchor_candidates: list[float] = []
                for tr in t_results:
                    if tr.effective_baseline is not None:
                        anchor_candidates.append(tr.effective_baseline)
                    if tr.best_verified_metric is not None:
                        anchor_candidates.append(tr.best_verified_metric)
                common_anchor: float | None = None
                if anchor_candidates:
                    common_anchor = (
                        max(anchor_candidates)
                        if sample.direction is MetricDirection.MINIMIZE
                        else min(anchor_candidates)
                    )
                for tr in t_results:
                    if common_anchor is not None and tr.best_verified_metric is not None:
                        comparable_log_by_key[(tr.arm_id, tkey[0], tkey[1])] = log_improvement(
                            tr.direction, common_anchor, tr.best_verified_metric
                        )
                    else:
                        comparable_log_by_key[(tr.arm_id, tkey[0], tkey[1])] = 0.0
            else:
                for tr in t_results:
                    comparable_log_by_key[(tr.arm_id, tkey[0], tkey[1])] = (
                        tr.cumulative_log_improvement
                    )

        arm_summaries = {
            arm: _aggregate_arm_results(
                arm,
                by_arm[arm],
                comparable_log_by_key=comparable_log_by_key,
            )
            for arm in split_arms
        }
        per_pack: dict[str, dict[str, ArmAggregateMetrics]] = {}
        for pid in split_packs:
            per_pack[pid] = {
                arm: _aggregate_arm_results(
                    arm,
                    [r for r in by_arm[arm] if r.pack_id == pid],
                    comparable_log_by_key=comparable_log_by_key,
                )
                for arm in split_arms
                if any(r.pack_id == pid for r in by_arm[arm])
            }

        pairwise: list[PairwiseArmComparison] = []
        for idx_a, arm_a in enumerate(split_arms):
            for arm_b in split_arms[idx_a + 1 :]:
                shared = sorted(set(by_arm_target[arm_a]) & set(by_arm_target[arm_b]))
                a_wins = 0
                b_wins = 0
                ties = 0
                delta_log = 0.0
                for tkey in shared:
                    res_a = by_arm_target[arm_a][tkey]
                    res_b = by_arm_target[arm_b][tkey]
                    if res_a.baseline_metric is None:
                        best_a = res_a.best_verified_metric
                        best_b = res_b.best_verified_metric
                        if best_a is not None and best_b is not None:
                            pair_delta = (
                                (math.log(best_b) - math.log(best_a))
                                if res_a.direction is MetricDirection.MINIMIZE
                                else (math.log(best_a) - math.log(best_b))
                            )
                            delta_log += pair_delta
                            if pair_delta > _TIE_EPS:
                                a_wins += 1
                            elif pair_delta < -_TIE_EPS:
                                b_wins += 1
                            else:
                                ties += 1
                        elif best_a is not None:
                            a_wins += 1
                            delta_log += comparable_log_by_key[(arm_a, tkey[0], tkey[1])]
                        elif best_b is not None:
                            b_wins += 1
                            delta_log -= comparable_log_by_key[(arm_b, tkey[0], tkey[1])]
                        else:
                            ties += 1
                    else:
                        pair_delta = (
                            res_a.cumulative_log_improvement - res_b.cumulative_log_improvement
                        )
                        delta_log += pair_delta
                        if pair_delta > _TIE_EPS:
                            a_wins += 1
                        elif pair_delta < -_TIE_EPS:
                            b_wins += 1
                        else:
                            ties += 1

                shared_a = [by_arm_target[arm_a][tkey] for tkey in shared]
                shared_b = [by_arm_target[arm_b][tkey] for tkey in shared]
                delta_cost = sum(r.total_cost_usd + r.rejected_cost_usd for r in shared_a) - sum(
                    r.total_cost_usd + r.rejected_cost_usd for r in shared_b
                )
                calls_a = [
                    r.calls_to_first_improvement
                    for r in shared_a
                    if r.calls_to_first_improvement is not None
                ]
                calls_b = [
                    r.calls_to_first_improvement
                    for r in shared_b
                    if r.calls_to_first_improvement is not None
                ]
                if calls_a and calls_b:
                    delta_calls: float | None = (sum(calls_a) / len(calls_a)) - (
                        sum(calls_b) / len(calls_b)
                    )
                else:
                    delta_calls = None

                if delta_log > _TIE_EPS:
                    winner = arm_a
                elif delta_log < -_TIE_EPS:
                    winner = arm_b
                elif a_wins > b_wins:
                    winner = arm_a
                elif b_wins > a_wins:
                    winner = arm_b
                else:
                    winner = "tie"
                pairwise.append(
                    PairwiseArmComparison(
                        arm_a=arm_a,
                        arm_b=arm_b,
                        shared_targets=len(shared),
                        arm_a_wins=a_wins,
                        arm_b_wins=b_wins,
                        ties=ties,
                        delta_total_log_improvement=delta_log,
                        delta_total_cost_usd=delta_cost,
                        delta_mean_calls_to_first_improvement=delta_calls,
                        winner=winner,
                    )
                )

        by_split[split] = SplitScorecard(
            split=split,
            never_train=(split == "held_out"),
            pack_ids=split_packs,
            arms=split_arms,
            arm_summaries=arm_summaries,
            per_pack=per_pack,
            pairwise_comparisons=tuple(pairwise),
        )

    run_ids = tuple(sorted(run.run_id for run in runs))
    sorted_packs = tuple(sorted(all_pack_ids))
    sorted_arms = tuple(sorted(all_arms))
    digest_payload = {
        "kind": SCORECARD_KIND,
        "schema_version": HARNESS_SCHEMA_VERSION,
        "registry_sha256": registry_sha256,
        "run_ids": list(run_ids),
        "pack_ids": list(sorted_packs),
        "arms": list(sorted_arms),
        "by_split": {k: v.model_dump(mode="json") for k, v in by_split.items()},
    }
    scorecard_sha256 = canonical_sha256(["swarmlab:frontier-eval-scorecard:v1", digest_payload])

    return ComparisonScorecard(
        registry_sha256=registry_sha256,
        run_ids=run_ids,
        pack_ids=sorted_packs,
        arms=sorted_arms,
        by_split=by_split,
        scorecard_sha256=scorecard_sha256,
    )


def _fmt_opt_float(val: float | None, precision: int = 4) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{precision}f}"


def render_scorecard_markdown(scorecard: ComparisonScorecard) -> str:
    """Render a deterministic Markdown comparison scorecard with strict split headings."""
    lines: list[str] = [
        "# Phase 2 External Frontier Evaluation Scorecard",
        "",
        f"- **Registry SHA-256:** {_md_code(scorecard.registry_sha256)}",
        f"- **Scorecard SHA-256:** {_md_code(scorecard.scorecard_sha256)}",
        f"- **Runs:** {', '.join(_md_code(rid) for rid in scorecard.run_ids)}",
        f"- **Packs:** {', '.join(_md_code(pid) for pid in scorecard.pack_ids)}",
        f"- **Arms:** {', '.join(_md_code(aid) for aid in scorecard.arms)}",
        "",
    ]

    for split_name in ("eval", "train", "held_out"):
        section = scorecard.by_split.get(split_name)
        if section is None:
            continue
        title = f"## Split: {_md_code(section.split)}"
        if section.never_train:
            title += " (NEVER_TRAIN - Evaluation Only)"
        lines.append(title)
        lines.append("")
        if section.never_train:
            lines.append(
                "> Held-out evaluation results are strictly isolated from train summaries "
                "and never export candidate payloads."
            )
            lines.append("")

        lines.extend(
            [
                "| Arm | Targets | Improved | Attempts | Verified | Total Log Imp | Mean Log Imp | Cost USD | Rej Cost USD | Cost/Imp | Mean Calls to 1st Imp |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for arm_id in section.arms:
            m = section.arm_summaries[arm_id]
            lines.append(
                f"| {_md_code(arm_id)} | {m.targets_evaluated} | {m.targets_improved} | "
                f"{m.total_attempts} | {m.verified_attempts} | "
                f"{m.total_log_improvement:.6f} | {m.mean_log_improvement:.6f} | "
                f"${m.total_cost_usd:.4f} | ${m.rejected_cost_usd:.4f} | "
                f"{_fmt_opt_float(m.cost_per_verified_improvement, 4)} | "
                f"{_fmt_opt_float(m.mean_calls_to_first_improvement, 2)} |"
            )
        lines.append("")

        lines.append("### Per-Pack Breakdown")
        lines.append("")
        lines.extend(
            [
                "| Pack | Arm | Targets | Improved | Total Log Imp | Cost USD | Rej Cost USD | Mean Calls to 1st Imp |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pid in section.pack_ids:
            pack_arms = section.per_pack.get(pid, {})
            for arm_id in sorted(pack_arms):
                m = pack_arms[arm_id]
                lines.append(
                    f"| {_md_code(pid)} | {_md_code(arm_id)} | {m.targets_evaluated} | "
                    f"{m.targets_improved} | {m.total_log_improvement:.6f} | "
                    f"${m.total_cost_usd:.4f} | ${m.rejected_cost_usd:.4f} | "
                    f"{_fmt_opt_float(m.mean_calls_to_first_improvement, 2)} |"
                )
        lines.append("")

        if section.pairwise_comparisons:
            lines.append("### Pairwise Arm Comparisons")
            lines.append("")
            lines.extend(
                [
                    "| Arm A | Arm B | Shared | A Wins | B Wins | Ties | Delta Log Imp (A-B) | Delta Cost USD | Winner |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for cmp_row in section.pairwise_comparisons:
                lines.append(
                    f"| {_md_code(cmp_row.arm_a)} | {_md_code(cmp_row.arm_b)} | "
                    f"{cmp_row.shared_targets} | "
                    f"{cmp_row.arm_a_wins} | {cmp_row.arm_b_wins} | {cmp_row.ties} | "
                    f"{cmp_row.delta_total_log_improvement:+.6f} | "
                    f"{cmp_row.delta_total_cost_usd:+.4f} | {_md_code(cmp_row.winner)} |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"
