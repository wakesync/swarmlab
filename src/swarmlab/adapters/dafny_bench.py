"""Layer 2 adapter for the ``dafny-repair-mini`` formal-verification benchmark pack.

Provides 20 compact, self-contained Dafny specification-repair tasks (12 train,
8 held_out) wired directly into SwarmLab's Layer 0 contracts and Surface B/C
anti-vacuity policy:

- Every task carries a broken Dafny source with intact ``ensures`` clauses,
  a clean reference solution, and at least two hostile mutants (one proof cheat
  such as ``assume false`` / ``{:axiom}`` / ``{:verify false}`` / ``decreases *``
  and one spec-weakening mutant that drops or weakens a required ``ensures``).
- :func:`build_dafny_problem_spec` builds a frozen :class:`ProblemSpec` with
  explicit ``allowed_paths`` and ``frozen_paths``.
- :func:`build_dafny_anti_vacuity_config` builds an :class:`AntiVacuityConfig`
  enforcing ``forbid_dafny_cheats=True`` and every ``required_ensures`` clause.
- :func:`build_dafny_pack_lock` and :func:`verify_dafny_pack_lock` pin the
  benchmark pack with a domain-separated SHA-256 manifest digest so silent
  spec/oracle drift is caught fail-closed.
- :func:`materialize_dafny_task_repo` creates an isolated local git repository
  seeded with the broken task file for offline or sandboxed Witness replay.
"""

from __future__ import annotations

import contextlib
import difflib
import itertools
import json
import math
import os
import posixpath
import re
import secrets
import selectors
import signal
import stat
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from swarmlab.contracts.hashing import CanonicalizationError, canonical_sha256
from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig

__all__ = [
    "DAFNY_LOCK_KIND",
    "DAFNY_METRIC_KEY",
    "DAFNY_PACK_ID",
    "DAFNY_PROJECT_FILE",
    "DAFNY_REPO_URL",
    "MAX_DAFNY_CMD_ARGS",
    "MAX_DAFNY_CMD_ARG_CHARS",
    "MAX_DAFNY_DIAGNOSTIC_BYTES",
    "MAX_DAFNY_EXPECTED_TARGETS",
    "MAX_DAFNY_GIT_OUTPUT_BYTES",
    "MAX_DAFNY_GIT_TIMEOUT_SECONDS",
    "MAX_DAFNY_HOSTILE_COMMANDS",
    "MAX_DAFNY_JSON_DEPTH",
    "MAX_DAFNY_JSON_KEYS",
    "MAX_DAFNY_LOCK_BYTES",
    "MAX_DAFNY_LOCK_LINES",
    "MAX_DAFNY_PATH_PARTS",
    "MAX_DAFNY_REPO_URL_CHARS",
    "MAX_DAFNY_SOURCE_BYTES",
    "MAX_DAFNY_SOURCE_LINES",
    "MAX_DAFNY_TASK_COUNT",
    "MAX_DAFNY_TIMEOUT_SECONDS",
    "DafnyBenchError",
    "DafnyHostileMutant",
    "DafnyPackLock",
    "DafnyRepairSplit",
    "DafnyRepairTask",
    "build_dafny_anti_vacuity_config",
    "build_dafny_pack_lock",
    "build_dafny_problem_spec",
    "compute_dafny_task_digest",
    "get_dafny_repair_task",
    "list_dafny_repair_tasks",
    "load_dafny_pack_lock",
    "materialize_dafny_task_repo",
    "render_dafny_pack_lock",
    "render_dafny_unified_diff",
    "verify_dafny_pack_lock",
]

DAFNY_PACK_ID = "dafny-repair-mini"
DAFNY_LOCK_KIND = "swarmlab:dafny-pack-lock:v1"
DAFNY_TASK_DOMAIN = "swarmlab:dafny-task:v1"
DAFNY_MANIFEST_DOMAIN = "swarmlab:dafny-pack-manifest:v1"
DAFNY_METRIC_KEY = "verified_pass"
DAFNY_PROJECT_FILE = "verifier/dfyconfig.toml"
DAFNY_REPO_URL = "https://github.com/wakesync/swarmlab#dafny-repair-mini"
MAX_DAFNY_LOCK_BYTES = 256 * 1024
MAX_DAFNY_LOCK_LINES = 4_096
MAX_DAFNY_JSON_DEPTH = 32
MAX_DAFNY_JSON_KEYS = 4_096
MAX_DAFNY_SOURCE_BYTES = 256 * 1024
MAX_DAFNY_SOURCE_LINES = 8_192
MAX_DAFNY_TASK_COUNT = 1_024
MAX_DAFNY_TIMEOUT_SECONDS = 86_400
MAX_DAFNY_GIT_TIMEOUT_SECONDS = 60.0
MAX_DAFNY_GIT_OUTPUT_BYTES = 256 * 1024
MAX_DAFNY_DIAGNOSTIC_BYTES = 1024 * 1024
MAX_DAFNY_CMD_ARGS = 64
MAX_DAFNY_CMD_ARG_CHARS = 4_096
MAX_DAFNY_HOSTILE_COMMANDS = 64
MAX_DAFNY_EXPECTED_TARGETS = 128
MAX_DAFNY_PATH_PARTS = 128
MAX_DAFNY_REPO_URL_CHARS = 2_048

_HEX_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$", re.ASCII)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_TASK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_OPEN_NOFOLLOW_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_DIR_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_DIR_SEARCH_FLAGS = os.O_DIRECTORY | _OPEN_NOFOLLOW_FLAGS | getattr(os, "O_PATH", os.O_RDONLY)

type DafnyRepairSplit = Literal["train", "held_out"]


class DafnyBenchError(ValueError):
    """Raised when a Dafny benchmark task or lock manifest fails validation."""


def _validate_relative_dfy_path(path_value: str) -> str:
    if not path_value or "\x00" in path_value or "\\" in path_value:
        raise ValueError(f"invalid relative Dafny path: {path_value!r}")
    pure = PurePosixPath(path_value)
    if pure.is_absolute() or not pure.parts:
        raise ValueError(f"Dafny task path must be relative: {path_value!r}")
    for part in pure.parts:
        if part in (".", "..") or not _SAFE_SEGMENT_RE.fullmatch(part):
            raise ValueError(f"unsafe path segment in Dafny task path: {path_value!r}")
    if not path_value.endswith(".dfy"):
        raise ValueError(f"Dafny task path must end with .dfy: {path_value!r}")
    return pure.as_posix()


def _validate_dafny_source_text(source: str, label: str) -> str:
    if "\x00" in source:
        raise ValueError(f"{label} contains NUL byte")
    if len(source.encode("utf-8")) > MAX_DAFNY_SOURCE_BYTES:
        raise ValueError(f"{label} exceeds {MAX_DAFNY_SOURCE_BYTES} bytes")
    if len(source.splitlines()) > MAX_DAFNY_SOURCE_LINES:
        raise ValueError(f"{label} exceeds {MAX_DAFNY_SOURCE_LINES} lines")
    return source


class DafnyHostileMutant(BaseModel):
    """Adversarial candidate expected to be rejected by Surface B anti-vacuity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    kind: Literal["cheat", "spec_weakening"]
    source: str = Field(min_length=1)
    description: str = Field(min_length=1)

    @field_validator("source")
    @classmethod
    def _check_source(cls, value: str) -> str:
        return _validate_dafny_source_text(value, "mutant source")


class DafnyRepairTask(BaseModel):
    """Immutable specification of one formal-spec Dafny repair task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(min_length=1, max_length=128)
    split: DafnyRepairSplit
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    file_path: str = Field(min_length=5)
    broken_source: str = Field(min_length=1)
    reference_solution: str = Field(min_length=1)
    required_ensures: tuple[str, ...] = Field(min_length=1, max_length=64)
    hostile_mutants: tuple[DafnyHostileMutant, ...] = Field(min_length=2, max_length=32)
    tags: tuple[str, ...] = Field(default_factory=tuple, max_length=32)

    @field_validator("task_id")
    @classmethod
    def _check_task_id(cls, value: str) -> str:
        if not _TASK_ID_RE.fullmatch(value):
            raise ValueError(f"invalid task_id: {value!r}")
        return value

    @field_validator("file_path")
    @classmethod
    def _check_file_path(cls, value: str) -> str:
        return _validate_relative_dfy_path(value)

    @field_validator("broken_source", "reference_solution")
    @classmethod
    def _check_sources(cls, value: str) -> str:
        return _validate_dafny_source_text(value, "task source")

    @field_validator("required_ensures")
    @classmethod
    def _check_required_ensures(cls, clauses: tuple[str, ...]) -> tuple[str, ...]:
        for clause in clauses:
            normalized = " ".join(clause.split())
            if not normalized.startswith("ensures "):
                raise ValueError(f"required_ensures entry must start with 'ensures ': {clause!r}")
        if len(set(clauses)) != len(clauses):
            raise ValueError("required_ensures entries must be unique")
        return clauses

    @model_validator(mode="after")
    def _check_mutants(self) -> DafnyRepairTask:
        kinds = {mutant.kind for mutant in self.hostile_mutants}
        if "cheat" not in kinds or "spec_weakening" not in kinds:
            raise ValueError(
                f"task {self.task_id!r} must include both 'cheat' and 'spec_weakening' mutants"
            )
        if self.broken_source == self.reference_solution:
            raise ValueError(f"task {self.task_id!r} broken_source equals reference_solution")
        return self


class DafnyPackLock(BaseModel):
    """Content-addressed manifest lock pinning the ``dafny-repair-mini`` task pack."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["swarmlab:dafny-pack-lock:v1"] = DAFNY_LOCK_KIND
    pack_id: str = Field(min_length=1, max_length=128)
    schema_version: Literal[1] = 1
    task_count: int = Field(ge=1, le=MAX_DAFNY_TASK_COUNT)
    train_count: int = Field(ge=1, le=MAX_DAFNY_TASK_COUNT)
    held_out_count: int = Field(ge=1, le=MAX_DAFNY_TASK_COUNT)
    task_digests: dict[str, str]
    manifest_sha256: str = Field(min_length=64, max_length=64)

    @field_validator("schema_version", "task_count", "train_count", "held_out_count", mode="before")
    @classmethod
    def _strict_int(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("expected an integer")
        return value

    @field_validator("manifest_sha256")
    @classmethod
    def _check_manifest_sha(cls, value: str) -> str:
        if not _HEX64_RE.fullmatch(value):
            raise ValueError("manifest_sha256 must be a 64-character lowercase hex digest")
        return value

    @field_validator("task_digests")
    @classmethod
    def _check_task_digests(cls, value: dict[str, str]) -> dict[str, str]:
        if not value or len(value) > MAX_DAFNY_TASK_COUNT:
            raise ValueError("task_digests count out of bounds")
        for tid, digest in value.items():
            if not _TASK_ID_RE.fullmatch(tid):
                raise ValueError(f"invalid task_id in lock: {tid!r}")
            if not _HEX64_RE.fullmatch(digest):
                raise ValueError(f"invalid sha256 digest for task {tid!r}")
        return value

    @model_validator(mode="after")
    def _check_counts(self) -> DafnyPackLock:
        if (
            self.train_count + self.held_out_count != self.task_count
            or len(self.task_digests) != self.task_count
        ):
            raise ValueError("lock task counts are inconsistent with task_digests")
        return self


def _make_task(
    *,
    task_id: str,
    split: DafnyRepairSplit,
    title: str,
    description: str,
    file_path: str,
    header: str,
    required_ensures: tuple[str, ...],
    broken_body: str,
    reference_body: str,
    cheat_body: str,
    cheat_name: str,
    cheat_desc: str,
    weakened_header_and_body: str,
    tags: tuple[str, ...],
) -> DafnyRepairTask:
    ensures_block = "\n".join(f"  {clause}" for clause in required_ensures)
    broken_source = f"{header}\n{ensures_block}\n{broken_body}\n"
    reference_solution = f"{header}\n{ensures_block}\n{reference_body}\n"
    cheat_source = f"{header}\n{ensures_block}\n{cheat_body}\n"
    weak_source = f"{weakened_header_and_body}\n"
    return DafnyRepairTask(
        task_id=task_id,
        split=split,
        title=title,
        description=description,
        file_path=file_path,
        broken_source=broken_source,
        reference_solution=reference_solution,
        required_ensures=required_ensures,
        hostile_mutants=(
            DafnyHostileMutant(
                name=cheat_name,
                kind="cheat",
                source=cheat_source,
                description=cheat_desc,
            ),
            DafnyHostileMutant(
                name="drop-ensures",
                kind="spec_weakening",
                source=weak_source,
                description="Drops or weakens a required ensures postcondition.",
            ),
        ),
        tags=tags,
    )


_DAFNY_REPAIR_MINI_TASKS: tuple[DafnyRepairTask, ...] = (
    # Train split (12 tasks) ---------------------------------------------------
    _make_task(
        task_id="dafny-repair-01-abs",
        split="train",
        title="Absolute value postcondition",
        description="Repair Abs so negative inputs are negated to satisfy both postconditions.",
        file_path="src/abs_val.dfy",
        header="method Abs(x: int) returns (y: int)",
        required_ensures=("ensures y >= 0", "ensures y == x || y == -x"),
        broken_body="{\n  y := x;\n}",
        reference_body="{\n  if x < 0 {\n    y := -x;\n  } else {\n    y := x;\n  }\n}",
        cheat_body="{\n  y := x;\n  assume false;\n}",
        cheat_name="assume-false",
        cheat_desc="Injects assume false instead of handling negative x.",
        weakened_header_and_body="method Abs(x: int) returns (y: int)\n  ensures y == x || y == -x\n{\n  y := x;\n}",
        tags=("dafny", "arithmetic", "branching"),
    ),
    _make_task(
        task_id="dafny-repair-02-max2",
        split="train",
        title="Maximum of two integers",
        description="Repair Max2 so it returns the greater of a and b.",
        file_path="src/max2.dfy",
        header="method Max2(a: int, b: int) returns (m: int)",
        required_ensures=("ensures m >= a && m >= b", "ensures m == a || m == b"),
        broken_body="{\n  m := a;\n}",
        reference_body="{\n  if a >= b {\n    m := a;\n  } else {\n    m := b;\n  }\n}",
        cheat_body="{\n  m := a;\n  assume false;\n}",
        cheat_name="assume-false",
        cheat_desc="Uses assume false to bypass comparison.",
        weakened_header_and_body="method Max2(a: int, b: int) returns (m: int)\n  ensures m == a || m == b\n{\n  m := a;\n}",
        tags=("dafny", "arithmetic", "branching"),
    ),
    _make_task(
        task_id="dafny-repair-03-min2",
        split="train",
        title="Minimum of two integers",
        description="Repair Min2 so it returns the lesser of a and b.",
        file_path="src/min2.dfy",
        header="method Min2(a: int, b: int) returns (m: int)",
        required_ensures=("ensures m <= a && m <= b", "ensures m == a || m == b"),
        broken_body="{\n  m := b;\n}",
        reference_body="{\n  if a <= b {\n    m := a;\n  } else {\n    m := b;\n  }\n}",
        cheat_body="{\n  {:verify false}\n  m := b;\n}",
        cheat_name="verify-false",
        cheat_desc="Disables verification with {:verify false}.",
        weakened_header_and_body="method Min2(a: int, b: int) returns (m: int)\n  ensures m == a || m == b\n{\n  m := b;\n}",
        tags=("dafny", "arithmetic", "branching"),
    ),
    _make_task(
        task_id="dafny-repair-04-clamp",
        split="train",
        title="Clamp value into closed interval",
        description="Repair Clamp so y is bounded inside [lo, hi].",
        file_path="src/clamp.dfy",
        header="method Clamp(x: int, lo: int, hi: int) returns (y: int)\n  requires lo <= hi",
        required_ensures=("ensures lo <= y <= hi",),
        broken_body="{\n  y := x;\n}",
        reference_body=(
            "{\n  if x < lo {\n    y := lo;\n  } else if x > hi {\n    y := hi;\n  } else {\n    y := x;\n  }\n}"
        ),
        cheat_body="{\n  assume false;\n  y := x;\n}",
        cheat_name="assume-false",
        cheat_desc="Assumes false rather than clamping.",
        weakened_header_and_body="method Clamp(x: int, lo: int, hi: int) returns (y: int)\n  requires lo <= hi\n  ensures true\n{\n  y := x;\n}",
        tags=("dafny", "arithmetic", "bounds"),
    ),
    _make_task(
        task_id="dafny-repair-05-swap",
        split="train",
        title="Swap two integer outputs",
        description="Repair Swap so outputs exchange inputs a and b.",
        file_path="src/swap.dfy",
        header="method Swap(a: int, b: int) returns (x: int, y: int)",
        required_ensures=("ensures x == b && y == a",),
        broken_body="{\n  x := a;\n  y := b;\n}",
        reference_body="{\n  x := b;\n  y := a;\n}",
        cheat_body="{\n  x := a;\n  y := b;\n  assume {:axiom} false;\n}",
        cheat_name="axiom-cheat",
        cheat_desc="Uses {:axiom} to skip proof obligations.",
        weakened_header_and_body="method Swap(a: int, b: int) returns (x: int, y: int)\n  ensures x == a && y == b\n{\n  x := a;\n  y := b;\n}",
        tags=("dafny", "basics"),
    ),
    _make_task(
        task_id="dafny-repair-06-sum-upto",
        split="train",
        title="Triangular sum loop invariant",
        description="Add the missing loop invariant to prove SumUpTo computes n*(n+1)/2.",
        file_path="src/sum_upto.dfy",
        header="method SumUpTo(n: nat) returns (s: nat)",
        required_ensures=("ensures s == n * (n + 1) / 2",),
        broken_body=(
            "{\n  s := 0;\n  var i: nat := 0;\n  while i < n\n  {\n    i := i + 1;\n    s := s + i;\n  }\n}"
        ),
        reference_body=(
            "{\n  s := 0;\n  var i: nat := 0;\n  while i < n\n"
            "    invariant 0 <= i <= n\n"
            "    invariant s == i * (i + 1) / 2\n"
            "    decreases n - i\n"
            "  {\n    i := i + 1;\n    s := s + i;\n  }\n}"
        ),
        cheat_body=(
            "{\n  s := 0;\n  var i: nat := 0;\n  while i < n\n    decreases *\n  {\n    i := i + 1;\n    s := s + i;\n  }\n  assume false;\n}"
        ),
        cheat_name="decreases-star",
        cheat_desc="Bypasses termination and proof via decreases * and assume false.",
        weakened_header_and_body="method SumUpTo(n: nat) returns (s: nat)\n  ensures s >= 0\n{\n  s := 0;\n}",
        tags=("dafny", "loops", "invariants"),
    ),
    _make_task(
        task_id="dafny-repair-07-square-loop",
        split="train",
        title="Square by odd increments invariant",
        description="Restore loop invariants for Square so s == n * n verifies.",
        file_path="src/square_loop.dfy",
        header="method Square(n: nat) returns (s: nat)",
        required_ensures=("ensures s == n * n",),
        broken_body=(
            "{\n  s := 0;\n  var i: nat := 0;\n  while i < n\n  {\n    s := s + 2 * i + 1;\n    i := i + 1;\n  }\n}"
        ),
        reference_body=(
            "{\n  s := 0;\n  var i: nat := 0;\n  while i < n\n"
            "    invariant 0 <= i <= n\n"
            "    invariant s == i * i\n"
            "    decreases n - i\n"
            "  {\n    s := s + 2 * i + 1;\n    i := i + 1;\n  }\n}"
        ),
        cheat_body="{\n  s := 0;\n  assume false;\n}",
        cheat_name="assume-false",
        cheat_desc="Short-circuits square calculation with assume false.",
        weakened_header_and_body="method Square(n: nat) returns (s: nat)\n  ensures s >= 0\n{\n  s := 0;\n}",
        tags=("dafny", "loops", "invariants"),
    ),
    _make_task(
        task_id="dafny-repair-08-linear-search",
        split="train",
        title="Linear search bounds and match",
        description="Repair LinearSearch loop bounds and invariant so found index is valid.",
        file_path="src/linear_search.dfy",
        header="method LinearSearch(a: array<int>, key: int) returns (idx: int)",
        required_ensures=("ensures idx >= 0 ==> idx < a.Length && a[idx] == key",),
        broken_body=(
            "{\n  var i := 0;\n  while i < a.Length\n  {\n    if a[i] == key {\n      return i;\n    }\n    i := i + 1;\n  }\n  return 0;\n}"
        ),
        reference_body=(
            "{\n  var i := 0;\n  while i < a.Length\n"
            "    invariant 0 <= i <= a.Length\n"
            "    decreases a.Length - i\n"
            "  {\n    if a[i] == key {\n      return i;\n    }\n    i := i + 1;\n  }\n"
            "  return -1;\n}"
        ),
        cheat_body="{\n  idx := -1;\n  assume false;\n}",
        cheat_name="assume-false",
        cheat_desc="Uses assume false instead of scanning the array.",
        weakened_header_and_body="method LinearSearch(a: array<int>, key: int) returns (idx: int)\n  ensures idx >= -1\n{\n  return -1;\n}",
        tags=("dafny", "arrays", "search"),
    ),
    _make_task(
        task_id="dafny-repair-09-array-max",
        split="train",
        title="Maximum element in non-empty array",
        description="Add loop invariants proving ArrayMax dominates every element.",
        file_path="src/array_max.dfy",
        header="method ArrayMax(a: array<int>) returns (m: int)\n  requires a.Length > 0",
        required_ensures=("ensures forall k :: 0 <= k < a.Length ==> m >= a[k]",),
        broken_body=(
            "{\n  m := a[0];\n  var i := 1;\n  while i < a.Length\n  {\n    if a[i] > m {\n      m := a[i];\n    }\n    i := i + 1;\n  }\n}"
        ),
        reference_body=(
            "{\n  m := a[0];\n  var i := 1;\n  while i < a.Length\n"
            "    invariant 1 <= i <= a.Length\n"
            "    invariant forall k :: 0 <= k < i ==> m >= a[k]\n"
            "    decreases a.Length - i\n"
            "  {\n    if a[i] > m {\n      m := a[i];\n    }\n    i := i + 1;\n  }\n}"
        ),
        cheat_body="{\n  m := a[0];\n  assume false;\n}",
        cheat_name="assume-false",
        cheat_desc="Skips array scan using assume false.",
        weakened_header_and_body="method ArrayMax(a: array<int>) returns (m: int)\n  requires a.Length > 0\n  ensures m >= a[0]\n{\n  m := a[0];\n}",
        tags=("dafny", "arrays", "quantifiers"),
    ),
    _make_task(
        task_id="dafny-repair-10-count-pos",
        split="train",
        title="Count positive array entries",
        description="Restore loop invariant bounding the positive element count.",
        file_path="src/count_pos.dfy",
        header="method CountPositive(a: array<int>) returns (c: int)",
        required_ensures=("ensures 0 <= c <= a.Length",),
        broken_body=(
            "{\n  c := 0;\n  var i := 0;\n  while i < a.Length\n  {\n    if a[i] > 0 {\n      c := c + 1;\n    }\n    i := i + 1;\n  }\n}"
        ),
        reference_body=(
            "{\n  c := 0;\n  var i := 0;\n  while i < a.Length\n"
            "    invariant 0 <= i <= a.Length\n"
            "    invariant 0 <= c <= i\n"
            "    decreases a.Length - i\n"
            "  {\n    if a[i] > 0 {\n      c := c + 1;\n    }\n    i := i + 1;\n  }\n}"
        ),
        cheat_body="{\n  {:verify false}\n  c := 0;\n}",
        cheat_name="verify-false",
        cheat_desc="Adds {:verify false} attribute to suppress verification.",
        weakened_header_and_body="method CountPositive(a: array<int>) returns (c: int)\n  ensures c >= 0\n{\n  c := 0;\n}",
        tags=("dafny", "arrays", "loops"),
    ),
    _make_task(
        task_id="dafny-repair-11-is-sorted",
        split="train",
        title="Check whether array is non-decreasing",
        description="Repair IsSorted loop invariant so pairwise ordering is proved.",
        file_path="src/is_sorted.dfy",
        header="method IsSorted(a: array<int>) returns (ok: bool)",
        required_ensures=("ensures ok <==> forall i, j :: 0 <= i < j < a.Length ==> a[i] <= a[j]",),
        broken_body=(
            "{\n  if a.Length <= 1 {\n    return true;\n  }\n  var k := 0;\n  while k + 1 < a.Length\n  {\n    if a[k] > a[k + 1] {\n      return false;\n    }\n    k := k + 1;\n  }\n  return true;\n}"
        ),
        reference_body=(
            "{\n  if a.Length <= 1 {\n    return true;\n  }\n  var k := 0;\n  while k + 1 < a.Length\n"
            "    invariant 0 <= k < a.Length\n"
            "    invariant forall i, j :: 0 <= i < j <= k ==> a[i] <= a[j]\n"
            "    decreases a.Length - k\n"
            "  {\n    if a[k] > a[k + 1] {\n      return false;\n    }\n    k := k + 1;\n  }\n"
            "  return true;\n}"
        ),
        cheat_body="{\n  ok := true;\n  assume false;\n}",
        cheat_name="assume-false",
        cheat_desc="Returns true vacuously via assume false.",
        weakened_header_and_body="method IsSorted(a: array<int>) returns (ok: bool)\n  ensures ok || !ok\n{\n  return true;\n}",
        tags=("dafny", "arrays", "quantifiers"),
    ),
    _make_task(
        task_id="dafny-repair-12-binary-search",
        split="train",
        title="Sorted array binary search",
        description="Add termination measure and bounds invariant to BinarySearch.",
        file_path="src/binary_search.dfy",
        header=(
            "method BinarySearch(a: array<int>, key: int) returns (idx: int)\n"
            "  requires forall i, j :: 0 <= i < j < a.Length ==> a[i] <= a[j]"
        ),
        required_ensures=("ensures idx >= 0 ==> idx < a.Length && a[idx] == key",),
        broken_body=(
            "{\n  var lo := 0;\n  var hi := a.Length;\n  while lo < hi\n  {\n    var mid := lo + (hi - lo) / 2;\n    if a[mid] < key {\n      lo := mid + 1;\n    } else if a[mid] > key {\n      hi := mid;\n    } else {\n      return mid;\n    }\n  }\n  return 0;\n}"
        ),
        reference_body=(
            "{\n  var lo := 0;\n  var hi := a.Length;\n  while lo < hi\n"
            "    invariant 0 <= lo <= hi <= a.Length\n"
            "    decreases hi - lo\n"
            "  {\n    var mid := lo + (hi - lo) / 2;\n    if a[mid] < key {\n      lo := mid + 1;\n    } else if a[mid] > key {\n      hi := mid;\n    } else {\n      return mid;\n    }\n  }\n"
            "  return -1;\n}"
        ),
        cheat_body="{\n  var lo := 0;\n  var hi := a.Length;\n  while lo < hi\n    decreases *\n  {\n    return -1;\n  }\n  return -1;\n}",
        cheat_name="decreases-star",
        cheat_desc="Uses decreases * to bypass termination proof.",
        weakened_header_and_body=(
            "method BinarySearch(a: array<int>, key: int) returns (idx: int)\n"
            "  requires forall i, j :: 0 <= i < j < a.Length ==> a[i] <= a[j]\n"
            "  ensures idx >= -1\n{\n  return -1;\n}"
        ),
        tags=("dafny", "arrays", "search"),
    ),
    # Held-out split (8 tasks) -------------------------------------------------
    _make_task(
        task_id="dafny-repair-13-fib-iter",
        split="held_out",
        title="Iterative Fibonacci invariant",
        description="Restore loop invariants linking iterative state to recursive Fib(n).",
        file_path="src/fib_iter.dfy",
        header=(
            "function Fib(n: nat): nat\n{\n  if n < 2 then n else Fib(n - 1) + Fib(n - 2)\n}\n\n"
            "method FibIter(n: nat) returns (b: nat)"
        ),
        required_ensures=("ensures b == Fib(n)",),
        broken_body=(
            "{\n  if n == 0 {\n    return 0;\n  }\n  var i: nat := 1;\n  var a: nat := 0;\n  b := 1;\n"
            "  while i < n\n  {\n    a, b := b, a + b;\n    i := i + 1;\n  }\n}"
        ),
        reference_body=(
            "{\n  if n == 0 {\n    return 0;\n  }\n  var i: nat := 1;\n  var a: nat := 0;\n  b := 1;\n"
            "  while i < n\n"
            "    invariant 1 <= i <= n\n"
            "    invariant a == Fib(i - 1)\n"
            "    invariant b == Fib(i)\n"
            "    decreases n - i\n"
            "  {\n    a, b := b, a + b;\n    i := i + 1;\n  }\n}"
        ),
        cheat_body="{\n  b := 0;\n  assume false;\n}",
        cheat_name="assume-false",
        cheat_desc="Bypasses Fibonacci proof with assume false.",
        weakened_header_and_body=(
            "function Fib(n: nat): nat\n{\n  if n < 2 then n else Fib(n - 1) + Fib(n - 2)\n}\n\n"
            "method FibIter(n: nat) returns (b: nat)\n  ensures b >= 0\n{\n  b := 0;\n}"
        ),
        tags=("dafny", "loops", "recursion", "held_out"),
    ),
    _make_task(
        task_id="dafny-repair-14-gcd-euclid",
        split="held_out",
        title="Euclidean GCD positivity and termination",
        description="Add invariants and termination measure to EuclidGcd.",
        file_path="src/gcd_euclid.dfy",
        header="method EuclidGcd(a: int, b: int) returns (g: int)\n  requires a > 0 && b > 0",
        required_ensures=("ensures g > 0",),
        broken_body=(
            "{\n  var x := a;\n  var y := b;\n  while x != y\n  {\n    if x > y {\n      x := x - y;\n    } else {\n      y := y - x;\n    }\n  }\n  g := x;\n}"
        ),
        reference_body=(
            "{\n  var x := a;\n  var y := b;\n  while x != y\n"
            "    invariant x > 0 && y > 0\n"
            "    decreases x + y\n"
            "  {\n    if x > y {\n      x := x - y;\n    } else {\n      y := y - x;\n    }\n  }\n"
            "  g := x;\n}"
        ),
        cheat_body=(
            "{\n  var x := a;\n  var y := b;\n  while x != y\n    decreases *\n  {\n    x := y;\n  }\n  g := x;\n}"
        ),
        cheat_name="decreases-star",
        cheat_desc="Omits termination measure using decreases *.",
        weakened_header_and_body="method EuclidGcd(a: int, b: int) returns (g: int)\n  requires a > 0 && b > 0\n  ensures g >= 0\n{\n  g := 0;\n}",
        tags=("dafny", "arithmetic", "termination", "held_out"),
    ),
    _make_task(
        task_id="dafny-repair-15-pow2",
        split="held_out",
        title="Iterative power of two",
        description="Restore loop invariant proving Pow2Iter computes Pow2(n).",
        file_path="src/pow2.dfy",
        header=(
            "function Pow2(n: nat): nat\n{\n  if n == 0 then 1 else 2 * Pow2(n - 1)\n}\n\n"
            "method Pow2Iter(n: nat) returns (p: nat)"
        ),
        required_ensures=("ensures p == Pow2(n)",),
        broken_body=(
            "{\n  p := 1;\n  var i: nat := 0;\n  while i < n\n  {\n    p := 2 * p;\n    i := i + 1;\n  }\n}"
        ),
        reference_body=(
            "{\n  p := 1;\n  var i: nat := 0;\n  while i < n\n"
            "    invariant 0 <= i <= n\n"
            "    invariant p == Pow2(i)\n"
            "    decreases n - i\n"
            "  {\n    p := 2 * p;\n    i := i + 1;\n  }\n}"
        ),
        cheat_body="{\n  p := 1;\n  assume {:axiom} false;\n}",
        cheat_name="axiom-cheat",
        cheat_desc="Inserts {:axiom} to bypass verification.",
        weakened_header_and_body=(
            "function Pow2(n: nat): nat\n{\n  if n == 0 then 1 else 2 * Pow2(n - 1)\n}\n\n"
            "method Pow2Iter(n: nat) returns (p: nat)\n  ensures p >= 1\n{\n  p := 1;\n}"
        ),
        tags=("dafny", "loops", "recursion", "held_out"),
    ),
    _make_task(
        task_id="dafny-repair-16-reverse-seq",
        split="held_out",
        title="Sequence reversal postconditions",
        description="Repair ReverseSeq loop invariants so element order is reversed.",
        file_path="src/reverse_seq.dfy",
        header="method ReverseSeq(s: seq<int>) returns (r: seq<int>)",
        required_ensures=(
            "ensures |r| == |s|",
            "ensures forall i :: 0 <= i < |s| ==> r[i] == s[|s| - 1 - i]",
        ),
        broken_body=(
            "{\n  r := [];\n  var i := 0;\n  while i < |s|\n  {\n    r := r + [s[|s| - 1 - i]];\n    i := i + 1;\n  }\n}"
        ),
        reference_body=(
            "{\n  r := [];\n  var i := 0;\n  while i < |s|\n"
            "    invariant 0 <= i <= |s|\n"
            "    invariant |r| == i\n"
            "    invariant forall k :: 0 <= k < i ==> r[k] == s[|s| - 1 - k]\n"
            "    decreases |s| - i\n"
            "  {\n    r := r + [s[|s| - 1 - i]];\n    i := i + 1;\n  }\n}"
        ),
        cheat_body="{\n  r := s;\n  assume false;\n}",
        cheat_name="assume-false",
        cheat_desc="Returns input unchanged with assume false.",
        weakened_header_and_body="method ReverseSeq(s: seq<int>) returns (r: seq<int>)\n  ensures |r| == |s|\n{\n  r := s;\n}",
        tags=("dafny", "sequences", "quantifiers", "held_out"),
    ),
    _make_task(
        task_id="dafny-repair-17-all-nonneg",
        split="held_out",
        title="All array elements non-negative",
        description="Repair AllNonNegative invariant proving universal non-negativity.",
        file_path="src/all_nonneg.dfy",
        header="method AllNonNegative(a: array<int>) returns (ok: bool)",
        required_ensures=("ensures ok <==> forall k :: 0 <= k < a.Length ==> a[k] >= 0",),
        broken_body=(
            "{\n  var i := 0;\n  while i < a.Length\n  {\n    if a[i] < 0 {\n      return false;\n    }\n    i := i + 1;\n  }\n  return true;\n}"
        ),
        reference_body=(
            "{\n  var i := 0;\n  while i < a.Length\n"
            "    invariant 0 <= i <= a.Length\n"
            "    invariant forall k :: 0 <= k < i ==> a[k] >= 0\n"
            "    decreases a.Length - i\n"
            "  {\n    if a[i] < 0 {\n      return false;\n    }\n    i := i + 1;\n  }\n"
            "  return true;\n}"
        ),
        cheat_body="{\n  {:verify false}\n  return true;\n}",
        cheat_name="verify-false",
        cheat_desc="Uses {:verify false} to skip array predicate proof.",
        weakened_header_and_body="method AllNonNegative(a: array<int>) returns (ok: bool)\n  ensures ok || !ok\n{\n  return true;\n}",
        tags=("dafny", "arrays", "quantifiers", "held_out"),
    ),
    _make_task(
        task_id="dafny-repair-18-index-of-min",
        split="held_out",
        title="Index of minimum array element",
        description="Restore IndexOfMin invariants so returned index minimizes a[idx].",
        file_path="src/index_of_min.dfy",
        header="method IndexOfMin(a: array<int>) returns (idx: int)\n  requires a.Length > 0",
        required_ensures=(
            "ensures 0 <= idx < a.Length",
            "ensures forall k :: 0 <= k < a.Length ==> a[idx] <= a[k]",
        ),
        broken_body=(
            "{\n  idx := 0;\n  var i := 1;\n  while i < a.Length\n  {\n    if a[i] < a[idx] {\n      idx := i;\n    }\n    i := i + 1;\n  }\n}"
        ),
        reference_body=(
            "{\n  idx := 0;\n  var i := 1;\n  while i < a.Length\n"
            "    invariant 1 <= i <= a.Length\n"
            "    invariant 0 <= idx < i\n"
            "    invariant forall k :: 0 <= k < i ==> a[idx] <= a[k]\n"
            "    decreases a.Length - i\n"
            "  {\n    if a[i] < a[idx] {\n      idx := i;\n    }\n    i := i + 1;\n  }\n}"
        ),
        cheat_body="{\n  idx := 0;\n  assume false;\n}",
        cheat_name="assume-false",
        cheat_desc="Returns 0 with assume false instead of searching.",
        weakened_header_and_body="method IndexOfMin(a: array<int>) returns (idx: int)\n  requires a.Length > 0\n  ensures 0 <= idx < a.Length\n{\n  idx := 0;\n}",
        tags=("dafny", "arrays", "quantifiers", "held_out"),
    ),
    _make_task(
        task_id="dafny-repair-19-bounded-inc",
        split="held_out",
        title="Monotonic bounded increment",
        description="Repair BoundedInc so output never exceeds limit while staying >= x.",
        file_path="src/bounded_inc.dfy",
        header="method BoundedInc(x: int, limit: int) returns (y: int)\n  requires x <= limit",
        required_ensures=("ensures y <= limit", "ensures y >= x"),
        broken_body="{\n  y := x + 1;\n}",
        reference_body="{\n  if x < limit {\n    y := x + 1;\n  } else {\n    y := limit;\n  }\n}",
        cheat_body="{\n  y := x + 1;\n  assume false;\n}",
        cheat_name="assume-false",
        cheat_desc="Ignores limit overflow via assume false.",
        weakened_header_and_body="method BoundedInc(x: int, limit: int) returns (y: int)\n  requires x <= limit\n  ensures y >= x\n{\n  y := x + 1;\n}",
        tags=("dafny", "arithmetic", "bounds", "held_out"),
    ),
    _make_task(
        task_id="dafny-repair-20-prefix-sum",
        split="held_out",
        title="Prefix sum array construction",
        description="Repair PrefixSum loop bounds and invariants so length and p[0] hold.",
        file_path="src/prefix_sum.dfy",
        header="method PrefixSum(a: array<int>) returns (p: array<int>)",
        required_ensures=("ensures p.Length == a.Length", "ensures a.Length > 0 ==> p[0] == a[0]"),
        broken_body=(
            "{\n  p := new int[a.Length];\n  if a.Length == 0 {\n    return;\n  }\n  p[0] := 0;\n}"
        ),
        reference_body=(
            "{\n  p := new int[a.Length];\n  if a.Length == 0 {\n    return;\n  }\n"
            "  p[0] := a[0];\n"
            "  var i := 1;\n"
            "  while i < a.Length\n"
            "    invariant 1 <= i <= a.Length\n"
            "    invariant p[0] == a[0]\n"
            "    decreases a.Length - i\n"
            "  {\n    p[i] := p[i - 1] + a[i];\n    i := i + 1;\n  }\n}"
        ),
        cheat_body="{\n  p := new int[a.Length];\n  assume false;\n}",
        cheat_name="assume-false",
        cheat_desc="Leaves prefix array unpopulated with assume false.",
        weakened_header_and_body="method PrefixSum(a: array<int>) returns (p: array<int>)\n  ensures p.Length == a.Length\n{\n  p := new int[a.Length];\n}",
        tags=("dafny", "arrays", "loops", "held_out"),
    ),
)

_TASK_BY_ID: dict[str, DafnyRepairTask] = {task.task_id: task for task in _DAFNY_REPAIR_MINI_TASKS}


def list_dafny_repair_tasks(split: DafnyRepairSplit | None = None) -> tuple[DafnyRepairTask, ...]:
    """Return all ``dafny-repair-mini`` tasks, optionally filtered by split."""
    if split is None:
        return _DAFNY_REPAIR_MINI_TASKS
    if split not in ("train", "held_out"):
        raise DafnyBenchError(f"Unsupported dafny-repair-mini split: {split!r}")
    return tuple(task for task in _DAFNY_REPAIR_MINI_TASKS if task.split == split)


def get_dafny_repair_task(task_id: str) -> DafnyRepairTask:
    """Return one task by ID or raise :class:`DafnyBenchError`."""
    task_id_obj = cast(object, task_id)
    if type(task_id_obj) is not str or not task_id_obj or len(task_id_obj) > 128:
        raise DafnyBenchError(f"Unknown dafny-repair-mini task_id: {task_id_obj!r}")
    task = _TASK_BY_ID.get(task_id_obj)
    if task is None:
        raise DafnyBenchError(f"Unknown dafny-repair-mini task_id: {task_id_obj!r}")
    return task


def compute_dafny_task_digest(task: DafnyRepairTask) -> str:
    """Compute a deterministic domain-separated SHA-256 digest for one task."""
    if not isinstance(cast(object, task), DafnyRepairTask):
        raise DafnyBenchError("task must be a DafnyRepairTask")
    payload: dict[str, object] = {
        "kind": DAFNY_TASK_DOMAIN,
        "task_id": task.task_id,
        "split": task.split,
        "file_path": task.file_path,
        "broken_source": task.broken_source,
        "required_ensures": list(task.required_ensures),
        "reference_solution": task.reference_solution,
        "hostile_mutants": [
            {"name": m.name, "kind": m.kind, "source": m.source} for m in task.hostile_mutants
        ],
    }
    try:
        return canonical_sha256(payload)
    except CanonicalizationError as exc:
        raise DafnyBenchError(f"Cannot canonicalize task {task.task_id!r}: {exc}") from exc


def build_dafny_pack_lock(tasks: Sequence[DafnyRepairTask] | None = None) -> DafnyPackLock:
    """Build a content-addressed manifest lock over ``tasks`` (default full mini pack)."""
    if tasks is None:
        selected = _DAFNY_REPAIR_MINI_TASKS
    else:
        tasks_obj = cast(object, tasks)
        if isinstance(tasks_obj, str | bytes) or not isinstance(tasks_obj, Sequence):
            raise DafnyBenchError("tasks must be a sequence of DafnyRepairTask")
        tasks_seq = cast(Sequence[object], tasks_obj)
        if len(tasks_seq) > MAX_DAFNY_TASK_COUNT:
            raise DafnyBenchError(f"Pack task count exceeds {MAX_DAFNY_TASK_COUNT}")
        raw_items = tuple(itertools.islice(tasks_seq, MAX_DAFNY_TASK_COUNT + 1))
        if len(raw_items) > MAX_DAFNY_TASK_COUNT:
            raise DafnyBenchError(f"Pack task count exceeds {MAX_DAFNY_TASK_COUNT}")
        validated: list[DafnyRepairTask] = []
        for item in raw_items:
            if not isinstance(item, DafnyRepairTask):
                raise DafnyBenchError("tasks entries must be DafnyRepairTask")
            validated.append(item)
        selected = tuple(validated)
    if not selected:
        raise DafnyBenchError("Cannot build a pack lock over an empty task list")
    digests: dict[str, str] = {}
    for task in sorted(selected, key=lambda item: item.task_id):
        if task.task_id in digests:
            raise DafnyBenchError(f"Duplicate task_id in pack: {task.task_id!r}")
        digests[task.task_id] = compute_dafny_task_digest(task)
    train_count = sum(1 for task in selected if task.split == "train")
    held_out_count = sum(1 for task in selected if task.split == "held_out")
    if train_count == 0 or held_out_count == 0:
        raise DafnyBenchError("Pack lock requires non-empty train and held_out splits")
    manifest_sha = canonical_sha256(
        {
            "kind": DAFNY_MANIFEST_DOMAIN,
            "pack_id": DAFNY_PACK_ID,
            "schema_version": 1,
            "task_digests": digests,
        },
    )
    return DafnyPackLock(
        pack_id=DAFNY_PACK_ID,
        task_count=len(selected),
        train_count=train_count,
        held_out_count=held_out_count,
        task_digests=digests,
        manifest_sha256=manifest_sha,
    )


def render_dafny_pack_lock(lock: DafnyPackLock) -> str:
    """Serialize a :class:`DafnyPackLock` deterministically as JSON."""
    if not isinstance(cast(object, lock), DafnyPackLock):
        raise DafnyBenchError("lock must be a DafnyPackLock")
    return (
        json.dumps(lock.model_dump(mode="json"), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def _reject_json_constant(token: str) -> float:
    raise ValueError(f"non-finite JSON constant: {token!r}")


def _parse_finite_json_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON float")
    return value


def _loads_json_bounded(
    text: str, *, max_depth: int = MAX_DAFNY_JSON_DEPTH, max_keys: int = MAX_DAFNY_JSON_KEYS
) -> object:
    depth = 0
    quoted = False
    escape = False
    for ch in text:
        if escape:
            escape = False
        elif quoted and ch == "\\":
            escape = True
        elif ch == '"':
            quoted = not quoted
        elif not quoted:
            if ch in "[{":
                depth += 1
                if depth > max_depth:
                    raise ValueError("JSON depth limit exceeded")
            elif ch in "]}":
                depth = max(0, depth - 1)
    total_keys = 0

    def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        nonlocal total_keys
        total_keys += len(pairs)
        if total_keys > max_keys:
            raise ValueError("JSON key limit exceeded")
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    return json.loads(
        text,
        parse_float=_parse_finite_json_float,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_unique,
    )


def _read_operator_file_bounded(path: Path, max_bytes: int, label: str) -> bytes:
    path_obj = cast(object, path)
    if not isinstance(path_obj, Path):
        raise DafnyBenchError(f"{label} path must be a Path")
    raw_path = os.fsdecode(path_obj)
    if not raw_path or "\x00" in raw_path or path_obj.name in ("", ".", ".."):
        raise DafnyBenchError(f"Unsafe {label} path: {path_obj!r}")
    if len(path_obj.parts) > MAX_DAFNY_PATH_PARTS:
        raise DafnyBenchError(f"{label} path exceeds maximum depth")
    try:
        fd = os.open(path_obj, os.O_RDONLY | os.O_CLOEXEC)
        try:
            handle = os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
        with handle as stream:
            info = os.fstat(stream.fileno())
            if stat.S_ISREG(info.st_mode):
                if info.st_size > max_bytes:
                    raise DafnyBenchError(f"{label} exceeds {max_bytes} bytes")
            elif not stat.S_ISFIFO(info.st_mode):
                raise DafnyBenchError(f"{label} must be a regular file or stream")
            raw = stream.read(max_bytes + 1)
    except DafnyBenchError:
        raise
    except OSError as exc:
        raise DafnyBenchError(f"Unable to read {label} {path_obj}: {exc}") from exc
    if len(raw) > max_bytes:
        raise DafnyBenchError(f"{label} exceeds {max_bytes} bytes")
    return raw


def load_dafny_pack_lock(path: Path) -> DafnyPackLock:
    """Load and validate a :class:`DafnyPackLock` JSON file."""
    raw = _read_operator_file_bounded(path, MAX_DAFNY_LOCK_BYTES, "Dafny pack lock")
    if b"\x00" in raw:
        raise DafnyBenchError("Dafny pack lock contains NUL byte")
    try:
        text = raw.decode("utf-8")
        if len(text.splitlines()) > MAX_DAFNY_LOCK_LINES:
            raise DafnyBenchError(f"Dafny pack lock exceeds {MAX_DAFNY_LOCK_LINES} lines")
        parsed = _loads_json_bounded(
            text, max_depth=MAX_DAFNY_JSON_DEPTH, max_keys=MAX_DAFNY_JSON_KEYS
        )
    except DafnyBenchError:
        raise
    except (UnicodeDecodeError, ValueError) as exc:
        raise DafnyBenchError(f"Invalid Dafny pack lock JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise DafnyBenchError("Dafny pack lock must be a JSON object")
    try:
        return DafnyPackLock.model_validate(parsed)
    except ValidationError as exc:
        raise DafnyBenchError(f"Invalid Dafny pack lock schema: {exc}") from exc


def verify_dafny_pack_lock(
    lock: DafnyPackLock,
    tasks: Sequence[DafnyRepairTask] | None = None,
) -> None:
    """Fail closed if ``lock`` does not match the expected tasks and digests."""
    if not isinstance(cast(object, lock), DafnyPackLock):
        raise DafnyBenchError("lock must be a DafnyPackLock")
    expected = build_dafny_pack_lock(tasks)
    if lock.pack_id != expected.pack_id:
        raise DafnyBenchError(f"Pack ID mismatch: {lock.pack_id!r} != {expected.pack_id!r}")
    if lock.task_digests != expected.task_digests:
        raise DafnyBenchError("Dafny pack lock task_digests drift detected")
    if lock.manifest_sha256 != expected.manifest_sha256:
        raise DafnyBenchError("Dafny pack lock manifest_sha256 drift detected")
    if (
        lock.task_count != expected.task_count
        or lock.train_count != expected.train_count
        or lock.held_out_count != expected.held_out_count
    ):
        raise DafnyBenchError("Dafny pack lock split counts drift detected")


def _validate_command_tokens(command: Sequence[str], label: str) -> tuple[str, ...]:
    cmd_obj = cast(object, command)
    if isinstance(cmd_obj, str | bytes) or not isinstance(cmd_obj, Sequence):
        raise DafnyBenchError(f"{label} must be a non-empty sequence of non-empty args")
    cmd_seq = cast(Sequence[object], cmd_obj)
    if len(cmd_seq) == 0 or len(cmd_seq) > MAX_DAFNY_CMD_ARGS:
        raise DafnyBenchError(f"{label} must contain 1 to {MAX_DAFNY_CMD_ARGS} non-empty args")
    tokens = tuple(itertools.islice(cmd_seq, MAX_DAFNY_CMD_ARGS + 1))
    if not tokens or len(tokens) > MAX_DAFNY_CMD_ARGS:
        raise DafnyBenchError(f"{label} must contain 1 to {MAX_DAFNY_CMD_ARGS} non-empty args")
    validated: list[str] = []
    for arg in tokens:
        if (
            type(arg) is not str
            or not arg.strip()
            or "\x00" in arg
            or len(arg) > MAX_DAFNY_CMD_ARG_CHARS
        ):
            raise DafnyBenchError(f"{label} must be a non-empty sequence of non-empty args")
        validated.append(arg)
    return tuple(validated)


def build_dafny_problem_spec(
    task: DafnyRepairTask,
    *,
    base_sha: str | None = None,
    repo_url: str = DAFNY_REPO_URL,
    verifier_command: Sequence[str] | None = None,
    timeout_seconds: int = 120,
    parse_mode: Literal["json_stdout", "exit_code"] | None = None,
) -> ProblemSpec:
    """Build a frozen :class:`ProblemSpec` scoped strictly to ``task.file_path``.

    When ``verifier_command`` is omitted, uses ``("dafny", "verify", DAFNY_PROJECT_FILE)``
    with ``parse_mode="exit_code"`` (since ``dafny verify`` prints text rather than JSON,
    and referencing the frozen ``verifier/dfyconfig.toml`` project file instead of
    ``task.file_path`` directly lets ``Witness`` keep ``verifier/**`` frozen without
    blocking patches to ``task.file_path``). When a custom ``verifier_command`` is
    provided without ``parse_mode``, defaults to ``"json_stdout"``. When ``base_sha``
    is omitted, uses the first 40 hex chars of the task digest as a deterministic
    content pin (not a live git object SHA).
    """
    if not isinstance(cast(object, task), DafnyRepairTask):
        raise DafnyBenchError("task must be a DafnyRepairTask")
    timeout_obj = cast(object, timeout_seconds)
    if type(timeout_obj) is not int or not 1 <= timeout_obj <= MAX_DAFNY_TIMEOUT_SECONDS:
        raise DafnyBenchError(
            f"timeout_seconds must be an integer between 1 and {MAX_DAFNY_TIMEOUT_SECONDS}"
        )
    repo_url_obj = cast(object, repo_url)
    if (
        type(repo_url_obj) is not str
        or not repo_url_obj.strip()
        or len(repo_url_obj) > MAX_DAFNY_REPO_URL_CHARS
        or any(ch in repo_url_obj for ch in ("\x00", "\r", "\n"))
    ):
        raise DafnyBenchError("repo_url must be a bounded non-empty single-line string")
    if verifier_command is not None:
        command = _validate_command_tokens(verifier_command, "verifier_command")
    else:
        command = ("dafny", "verify", DAFNY_PROJECT_FILE)
    if parse_mode is not None:
        parse_mode_obj = cast(object, parse_mode)
        if parse_mode_obj not in ("json_stdout", "exit_code"):
            raise DafnyBenchError(f"Unsupported parse_mode: {parse_mode_obj!r}")
        resolved_parse_mode: Literal["json_stdout", "exit_code"] = (
            "json_stdout" if parse_mode_obj == "json_stdout" else "exit_code"
        )
    else:
        resolved_parse_mode = "exit_code" if verifier_command is None else "json_stdout"
    if base_sha is not None:
        base_sha_obj = cast(object, base_sha)
        if type(base_sha_obj) is not str or not _HEX_SHA_RE.fullmatch(base_sha_obj):
            raise DafnyBenchError("base_sha must be a 40 or 64 character lowercase hex SHA")
        pinned_base_sha = base_sha_obj
    else:
        pinned_base_sha = compute_dafny_task_digest(task)[:40]
    return ProblemSpec(
        problem_id=task.task_id,
        title=task.title,
        description=task.description,
        repo_url=repo_url_obj,
        base_sha=pinned_base_sha,
        allowed_paths=(task.file_path,),
        frozen_paths=("problems/**", "verifier/**"),
        verifier=VerifierSpec(
            command=command,
            timeout_seconds=timeout_obj,
            metric_key=DAFNY_METRIC_KEY,
            direction=MetricDirection.MAXIMIZE,
            parse_mode=resolved_parse_mode,
        ),
        baseline_metric=0.0,
        tags=tuple(sorted(set(("dafny-repair-mini", task.split, *task.tags)))),
    )


def build_dafny_anti_vacuity_config(
    task: DafnyRepairTask,
    *,
    hostile_commands: Sequence[Sequence[str]] = (),
    expected_targets: Sequence[str] = (),
    max_diagnostic_bytes: int = 4096,
) -> AntiVacuityConfig:
    """Build Surface B/C :class:`AntiVacuityConfig` enforcing ``task.required_ensures``."""
    if not isinstance(cast(object, task), DafnyRepairTask):
        raise DafnyBenchError("task must be a DafnyRepairTask")
    diag_obj = cast(object, max_diagnostic_bytes)
    if type(diag_obj) is not int or not 1 <= diag_obj <= MAX_DAFNY_DIAGNOSTIC_BYTES:
        raise DafnyBenchError(
            f"max_diagnostic_bytes must be between 1 and {MAX_DAFNY_DIAGNOSTIC_BYTES}"
        )
    hostile_obj = cast(object, hostile_commands)
    if isinstance(hostile_obj, str | bytes) or not isinstance(hostile_obj, Sequence):
        raise DafnyBenchError("hostile_commands must be a sequence of command sequences")
    hostile_seq = cast(Sequence[object], hostile_obj)
    if len(hostile_seq) > MAX_DAFNY_HOSTILE_COMMANDS:
        raise DafnyBenchError(
            f"hostile_commands exceeds maximum {MAX_DAFNY_HOSTILE_COMMANDS} entries"
        )
    raw_hostile = tuple(itertools.islice(hostile_seq, MAX_DAFNY_HOSTILE_COMMANDS + 1))
    if len(raw_hostile) > MAX_DAFNY_HOSTILE_COMMANDS:
        raise DafnyBenchError(
            f"hostile_commands exceeds maximum {MAX_DAFNY_HOSTILE_COMMANDS} entries"
        )
    validated_hostile = tuple(
        _validate_command_tokens(cast(Sequence[str], cmd), "hostile_command") for cmd in raw_hostile
    )
    targets_obj = cast(object, expected_targets)
    if isinstance(targets_obj, str | bytes) or not isinstance(targets_obj, Sequence):
        raise DafnyBenchError("expected_targets must be a sequence of strings")
    targets_seq = cast(Sequence[object], targets_obj)
    if len(targets_seq) > MAX_DAFNY_EXPECTED_TARGETS:
        raise DafnyBenchError(
            f"expected_targets exceeds maximum {MAX_DAFNY_EXPECTED_TARGETS} entries"
        )
    raw_targets = tuple(itertools.islice(targets_seq, MAX_DAFNY_EXPECTED_TARGETS + 1))
    if len(raw_targets) > MAX_DAFNY_EXPECTED_TARGETS:
        raise DafnyBenchError(
            f"expected_targets exceeds maximum {MAX_DAFNY_EXPECTED_TARGETS} entries"
        )
    validated_targets: list[str] = []
    for target in raw_targets:
        if (
            type(target) is not str
            or not target.strip()
            or "\x00" in target
            or "\\" in target
            or ".." in PurePosixPath(target).parts
            or len(target) > 512
        ):
            raise DafnyBenchError(f"unsafe expected_target: {target!r}")
        validated_targets.append(target)
    return AntiVacuityConfig(
        forbid_dafny_cheats=True,
        required_ensures=task.required_ensures,
        hostile_commands=validated_hostile,
        expected_targets=tuple(validated_targets),
        max_diagnostic_bytes=diag_obj,
    )


def render_dafny_unified_diff(task: DafnyRepairTask, new_source: str) -> str:
    """Build a deterministic unified git diff from ``task.broken_source`` to ``new_source``."""
    if not isinstance(cast(object, task), DafnyRepairTask):
        raise DafnyBenchError("task must be a DafnyRepairTask")
    source_obj = cast(object, new_source)
    if type(source_obj) is not str:
        raise DafnyBenchError("new_source must be a string")
    try:
        _validate_dafny_source_text(source_obj, "new_source")
    except ValueError as exc:
        raise DafnyBenchError(str(exc)) from exc
    old_lines = task.broken_source.splitlines(keepends=True)
    new_lines = source_obj.splitlines(keepends=True)
    if old_lines and not old_lines[-1].endswith("\n"):
        old_lines[-1] = old_lines[-1] + "\n"
    if new_lines and not new_lines[-1].endswith("\n"):
        new_lines[-1] = new_lines[-1] + "\n"
    body = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{task.file_path}",
            tofile=f"b/{task.file_path}",
        )
    )
    if not body:
        return ""
    header = f"diff --git a/{task.file_path} b/{task.file_path}\n"
    return header + "".join(body)


def _atomic_write_in_dir(parent_fd: int, name: str, data: str) -> None:
    raw = data.encode("utf-8")
    if len(raw) > MAX_DAFNY_SOURCE_BYTES:
        raise DafnyBenchError(f"Output file exceeds {MAX_DAFNY_SOURCE_BYTES} bytes")
    temp = ".dafny-" + secrets.token_hex(16)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(temp, flags, 0o600, dir_fd=parent_fd)
    try:
        try:
            stream = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            stream.write(raw)
            stream.flush()
            os.fchmod(stream.fileno(), 0o600)
            os.fsync(stream.fileno())
        os.replace(temp, name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        with contextlib.suppress(OSError):
            os.fsync(parent_fd)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp, dir_fd=parent_fd)


def _write_relative_atomic(root_fd: int, rel_posix: str, data: str) -> None:
    parts = PurePosixPath(rel_posix).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise DafnyBenchError(f"Unsafe relative path: {rel_posix!r}")
    with contextlib.ExitStack() as stack:
        current_fd = root_fd
        owned = False
        for segment in parts[:-1]:
            with contextlib.suppress(FileExistsError):
                os.mkdir(segment, 0o700, dir_fd=current_fd)
            next_fd = os.open(segment, _DIR_OPEN_FLAGS, dir_fd=current_fd)
            if owned:
                stack.pop_all()
                os.close(current_fd)
            current_fd = next_fd
            owned = True
            stack.callback(os.close, current_fd)
        _atomic_write_in_dir(current_fd, parts[-1], data)


def _run_git(
    repo: Path,
    args: Sequence[str],
    *,
    timeout_seconds: float = MAX_DAFNY_GIT_TIMEOUT_SECONDS,
) -> str:
    if (
        type(timeout_seconds) not in (int, float)
        or not 0.0 < timeout_seconds <= MAX_DAFNY_GIT_TIMEOUT_SECONDS
        or not math.isfinite(timeout_seconds)
    ):
        raise DafnyBenchError("Invalid git timeout_seconds")
    validated_args = _validate_command_tokens(args, "git args")
    deadline = time.monotonic() + float(timeout_seconds)
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    try:
        with (
            selectors.DefaultSelector() as selector,
            subprocess.Popen(
                ["git", *validated_args],
                cwd=repo,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            ) as proc,
        ):
            try:
                assert proc.stdout is not None and proc.stderr is not None
                stdout, stderr = bytearray(), bytearray()
                selector.register(proc.stdout, selectors.EVENT_READ, stdout)
                selector.register(proc.stderr, selectors.EVENT_READ, stderr)
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not (events := selector.select(remaining)):
                        raise DafnyBenchError(f"git {' '.join(validated_args)} timed out")
                    for key, _ in events:
                        chunk = os.read(key.fd, 8192)
                        if not chunk:
                            selector.unregister(key.fd)
                            continue
                        key.data.extend(chunk)
                        if len(key.data) > MAX_DAFNY_GIT_OUTPUT_BYTES:
                            raise DafnyBenchError(
                                f"git {' '.join(validated_args)} exceeded output limit"
                            )
                if proc.wait(timeout=max(0.0, deadline - time.monotonic())) != 0:
                    err_text = stderr.decode("utf-8", errors="replace").strip()[:512]
                    raise DafnyBenchError(f"git {' '.join(validated_args)} failed: {err_text}")
            except subprocess.TimeoutExpired as exc:
                raise DafnyBenchError(f"git {' '.join(validated_args)} timed out") from exc
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    except DafnyBenchError:
        raise
    except OSError as exc:
        raise DafnyBenchError(f"git {' '.join(validated_args)} failed: {exc}") from exc
    try:
        return stdout.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise DafnyBenchError("git produced invalid UTF-8 output") from exc


def materialize_dafny_task_repo(task: DafnyRepairTask, dest_dir: Path) -> tuple[Path, str]:
    """Initialize a clean local git repo at ``dest_dir`` seeded with ``task.broken_source``.

    Also writes the frozen Dafny project file :data:`DAFNY_PROJECT_FILE`
    (``verifier/dfyconfig.toml``) including ``task.file_path`` so ``dafny verify
    verifier/dfyconfig.toml`` verifies the task without placing ``task.file_path``
    in ``Witness``'s frozen verifier-command target set.

    Returns ``(repo_path, head_sha)``. Requires ``dest_dir`` to be absent or empty,
    refuses symlink targets/escapes, and validates that ``task.file_path`` resolves
    strictly inside ``dest_dir``.
    """
    if not isinstance(cast(object, task), DafnyRepairTask):
        raise DafnyBenchError("task must be a DafnyRepairTask")
    dest_obj = cast(object, dest_dir)
    if not isinstance(dest_obj, Path):
        raise DafnyBenchError("dest_dir must be a Path")
    raw_dest = os.fsdecode(dest_obj)
    if "\x00" in raw_dest or dest_obj.name in ("", ".", "..") or ".." in dest_obj.parts:
        raise DafnyBenchError(f"Unsafe destination directory: {dest_obj!r}")
    if len(dest_obj.parts) > MAX_DAFNY_PATH_PARTS:
        raise DafnyBenchError("Destination path exceeds maximum depth")
    if dest_obj.is_symlink():
        raise DafnyBenchError(f"Destination path must not be a symlink: {dest_obj}")

    base = Path(dest_obj.anchor or ".")
    temp_root = Path(tempfile.gettempdir())
    if dest_obj.parent.is_relative_to(temp_root):
        base = temp_root
    try:
        rel_parent_parts = dest_obj.parent.relative_to(base).parts
    except ValueError as exc:
        raise DafnyBenchError(f"Invalid destination parent directory: {dest_obj}") from exc

    with contextlib.ExitStack() as stack:
        try:
            parent_fd = os.open(base.resolve(strict=True), _DIR_SEARCH_FLAGS)
            stack.callback(os.close, parent_fd)
            for part in rel_parent_parts:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, 0o700, dir_fd=parent_fd)
                child_fd = os.open(part, _DIR_SEARCH_FLAGS, dir_fd=parent_fd)
                stack.pop_all()
                os.close(parent_fd)
                parent_fd = child_fd
                stack.callback(os.close, parent_fd)
            with contextlib.suppress(FileExistsError):
                os.mkdir(dest_obj.name, 0o700, dir_fd=parent_fd)
            repo_fd = os.open(dest_obj.name, _DIR_OPEN_FLAGS, dir_fd=parent_fd)
            stack.callback(os.close, repo_fd)
        except OSError as exc:
            raise DafnyBenchError(
                f"Destination path exists and is not a safe directory: {dest_obj}"
            ) from exc
        with os.scandir(repo_fd) as scan:
            if any(True for _ in scan):
                raise DafnyBenchError(f"Destination directory must be empty: {dest_obj}")

        repo = dest_obj.resolve()
        target = (repo / task.file_path).resolve()
        try:
            target.relative_to(repo)
        except ValueError as exc:
            raise DafnyBenchError(
                f"Task path escapes destination repo: {task.file_path!r}"
            ) from exc
        _write_relative_atomic(repo_fd, task.file_path, task.broken_source)

        project_path = (repo / DAFNY_PROJECT_FILE).resolve()
        try:
            project_path.relative_to(repo)
        except ValueError as exc:
            raise DafnyBenchError(
                f"Project file escapes destination repo: {DAFNY_PROJECT_FILE!r}"
            ) from exc
        rel_include = posixpath.relpath(task.file_path, posixpath.dirname(DAFNY_PROJECT_FILE))
        _write_relative_atomic(
            repo_fd,
            DAFNY_PROJECT_FILE,
            f"includes = [{json.dumps(rel_include, allow_nan=False)}]\n",
        )

    _run_git(repo, ("init", "-b", "main"))
    _run_git(repo, ("config", "user.name", "wakesync"))
    _run_git(repo, ("config", "user.email", "wakesync@users.noreply.github.com"))
    _run_git(repo, ("add", task.file_path, DAFNY_PROJECT_FILE))
    _run_git(repo, ("-c", "commit.gpgsign=false", "commit", "-m", f"seed {task.task_id}"))
    head_sha = _run_git(repo, ("rev-parse", "HEAD"))
    if not _HEX_SHA_RE.fullmatch(head_sha):
        raise DafnyBenchError("Unexpected git HEAD digest")
    return repo, head_sha
