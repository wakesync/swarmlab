"""Paired corpus measurement. Supply absolute, immutable command paths."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from statistics import median
from typing import Literal, cast

from swarmlab.sandbox._oracle import NonReproduction, Output, ddmin, execute, validate_budget

from ._eval_bounded import (
    remaining_seconds,
    require_clean_text,
    require_finite_number,
    require_strict_int,
)

MAX_REPLICATES = 1_000
MAX_CASES = 100_000
MAX_STDIN_BYTES = 64 * 1024 * 1024
MAX_CORPUS_STDIN_BYTES = 256 * 1024 * 1024
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
MAX_TIMEOUT_S = 3600.0
MAX_SHRINK_EVALS = 10_000
MAX_SHRINK_CHUNKS = 4096
MAX_CASE_ID_CHARS = 256
MAX_ARGS = 256
MAX_ARG_BYTES = 65_536
MAX_COMMAND_BYTES = 131_072
MIN_EXIT_CODE = -255
MAX_EXIT_CODE = 255
MAX_SPREAD_LIMIT = 1_000_000.0
MAX_PREVIEW_CHARS = 512


def _validate_count(name: str, value: object, maximum: int) -> None:
    require_strict_int(name, value, 1, maximum)


def _validate_seconds(name: str, value: object) -> None:
    require_finite_number(name, value, low=0.0, high=MAX_TIMEOUT_S, exclusive_low=True)


def _validate_argv(name: str, argv: object, *, allow_empty: bool = False) -> int:
    if not isinstance(argv, tuple):
        raise ValueError(f"invalid {name}")
    items = cast(tuple[object, ...], argv)
    if not items:
        if allow_empty:
            return 0
        raise ValueError("empty command")
    if len(items) > MAX_ARGS:
        raise ValueError(f"oversize {name}")
    total_bytes = 0
    for index, arg in enumerate(items):
        cleaned = require_clean_text(
            name,
            arg,
            min_chars=1 if (not allow_empty and index == 0) else 0,
            max_bytes=MAX_ARG_BYTES,
            allow_nul=False,
        )
        total_bytes += len(cleaned.encode("utf-8")) + 1
        if total_bytes > MAX_COMMAND_BYTES:
            raise ValueError(f"oversize {name}")
    return total_bytes


def _sanitize_preview(text: str) -> str:
    cleaned = text.replace("\0", "\\x00")
    try:
        cleaned.encode("utf-8")
    except UnicodeEncodeError:
        cleaned = cleaned.encode("utf-8", errors="replace").decode("utf-8")
    return cleaned[:MAX_PREVIEW_CHARS]


@dataclass(frozen=True)
class DifferentialCase:
    case_id: str
    stdin_bytes: bytes = b""
    args: tuple[str, ...] = ()
    expected_exit_code: int | None = None

    def __post_init__(self) -> None:
        require_clean_text(
            "case id",
            self.case_id,
            min_chars=1,
            max_chars=MAX_CASE_ID_CHARS,
            max_bytes=MAX_CASE_ID_CHARS * 4,
            allow_nul=False,
        )
        if type(self.stdin_bytes) is not bytes:
            raise ValueError("invalid case input")
        if len(self.stdin_bytes) > MAX_STDIN_BYTES:
            raise ValueError("oversize case input")
        _validate_argv("case args", self.args, allow_empty=True)
        if self.expected_exit_code is not None:
            require_strict_int(
                "expected exit code", self.expected_exit_code, MIN_EXIT_CODE, MAX_EXIT_CODE
            )


@dataclass(frozen=True)
class DifferentialResult:
    passed: bool
    case_id: str | None = None
    mismatch: str | None = None
    preview: str = ""
    minimal_case: DifferentialCase | None = None
    reference_ms: float | None = None
    candidate_ms: float | None = None
    speedup: float | None = None
    peak_delta_kib: int | None = None
    noisy: bool = False
    shrink_reproduced: bool | None = None


def _preview(a: bytes, b: bytes) -> str:
    index = next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )
    return f"byte {index}: {a[index : index + 48]!r} != {b[index : index + 48]!r}"


def _bounded_chunks(data: bytes) -> list[bytes]:
    lines = data.splitlines(keepends=True)
    if len(lines) <= 1:
        width = max(1, (len(data) + MAX_SHRINK_CHUNKS - 1) // MAX_SHRINK_CHUNKS)
        return [data[i : i + width] for i in range(0, len(data), width)]
    if len(lines) <= MAX_SHRINK_CHUNKS:
        return lines
    group_size = (len(lines) + MAX_SHRINK_CHUNKS - 1) // MAX_SHRINK_CHUNKS
    return [b"".join(lines[i : i + group_size]) for i in range(0, len(lines), group_size)]


class _ShrinkBudgetExhausted(Exception):
    """Internal signal to stop shrinking once wall-clock budget expires after initial replay."""


@dataclass(frozen=True)
class DifferentialOracle:
    reference: tuple[str, ...]
    candidate: tuple[str, ...]
    timeout: float = 5
    output_limit: int = 1 << 20
    replicates: int = 1
    stderr_policy: Literal["exact", "ignore"] = "exact"
    invariant: Callable[[DifferentialCase, Output, Output], str | None] | None = None
    spread_limit: float = 0.2

    max_shrink_evals: int = 64
    max_shrink_wall_s: float | None = None

    def __post_init__(self) -> None:
        _validate_argv("reference command", self.reference)
        _validate_argv("candidate command", self.candidate)
        if self.stderr_policy not in ("exact", "ignore"):
            raise ValueError("invalid stderr policy")
        if self.invariant is not None and not callable(self.invariant):
            raise ValueError("invalid invariant")
        require_finite_number("spread limit", self.spread_limit, low=0.0, high=MAX_SPREAD_LIMIT)
        _validate_seconds("timeout", self.timeout)
        _validate_count("output limit", self.output_limit, MAX_OUTPUT_BYTES)
        _validate_count("replicates", self.replicates, MAX_REPLICATES)
        _validate_count("shrink budget", self.max_shrink_evals, MAX_SHRINK_EVALS)
        if self.max_shrink_wall_s is not None:
            _validate_seconds("shrink budget", self.max_shrink_wall_s)
        validate_budget(self.max_shrink_evals, self.max_shrink_wall_s)

    def _pair(
        self, case: DifferentialCase, reverse: bool = False, *, deadline: float | None = None
    ) -> tuple[Output, Output]:
        def run(cmd: tuple[str, ...]) -> Output:
            full_cmd = cmd + case.args
            _validate_argv("command", full_cmd)
            effective_timeout = remaining_seconds(deadline, cap=self.timeout)
            clamped = deadline is not None and effective_timeout < self.timeout
            output = execute(full_cmd, case.stdin_bytes, effective_timeout, self.output_limit)
            if clamped and output.failure == "timeout":
                raise TimeoutError("deadline exceeded")
            return output

        if reverse:
            b = run(self.candidate)
            return run(self.reference), b
        return run(self.reference), run(self.candidate)

    def _check(self, case: DifferentialCase, a: Output, b: Output) -> tuple[str, str] | None:
        if not isinstance(cast(object, a), Output) or not isinstance(cast(object, b), Output):
            raise ValueError("invalid oracle output")
        if a.failure or b.failure:
            kind = b.failure
            if a.failure:
                kind = "reference_timeout" if a.failure == "timeout" else "reference_error"
            assert kind is not None
            return kind, _sanitize_preview(f"reference={a.failure}, candidate={b.failure}")
        if len(a.stdout) > self.output_limit or len(a.stderr) > self.output_limit:
            return "reference_error", "reference output exceeded limit"
        if len(b.stdout) > self.output_limit or len(b.stderr) > self.output_limit:
            return "output_limit", "candidate output exceeded limit"
        if a.returncode != b.returncode or case.expected_exit_code not in (None, a.returncode):
            return (
                "exit_code",
                f"reference={a.returncode}, candidate={b.returncode}, expected={case.expected_exit_code}",
            )
        if a.stdout != b.stdout:
            return "stdout", _preview(a.stdout, b.stdout)
        if self.stderr_policy == "exact" and a.stderr != b.stderr:
            return "stderr", _preview(a.stderr, b.stderr)
        if self.invariant:
            reason = self.invariant(case, a, b)
            if reason is not None:
                if type(reason) is not str:
                    raise ValueError("invalid invariant reason")
                return "invariant", _sanitize_preview(reason)
        return None

    @staticmethod
    def _signature(a: Output, b: Output, diff: tuple[str, str]) -> tuple[object, ...]:
        return (
            diff[0],
            a.returncode,
            b.returncode,
            a.failure,
            b.failure,
            diff[1] if diff[0] == "invariant" else None,
        )

    def shrink_case(
        self,
        case: DifferentialCase,
        *,
        target: tuple[object, ...] | None = None,
        deadline: float | None = None,
    ) -> DifferentialCase:
        """Count the full-input replay against the same budget as reductions."""
        if not isinstance(cast(object, case), DifferentialCase):
            raise ValueError("invalid case")
        if len(case.stdin_bytes) > MAX_STDIN_BYTES:
            raise ValueError("oversize case input")
        lines = _bounded_chunks(case.stdin_bytes)
        shrink_wall_s = self.max_shrink_wall_s
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("deadline exceeded")
            shrink_wall_s = rem if shrink_wall_s is None else min(shrink_wall_s, rem)
        shrink_deadline = time.monotonic() + shrink_wall_s if shrink_wall_s is not None else None

        best_parts: tuple[bytes, ...] | None = None

        def fails(parts: tuple[bytes, ...]) -> bool:
            nonlocal target, best_parts
            if shrink_deadline is not None and time.monotonic() >= shrink_deadline:
                if best_parts is None:
                    raise TimeoutError("deadline exceeded")
                raise _ShrinkBudgetExhausted
            trial = replace(case, stdin_bytes=b"".join(parts))
            try:
                a, b = self._pair(trial, deadline=shrink_deadline)
            except TimeoutError:
                if best_parts is None:
                    raise
                raise _ShrinkBudgetExhausted from None
            diff = self._check(trial, a, b)
            if not diff:
                return False
            signature = self._signature(a, b, diff)
            if target is None:
                target = signature
            if signature != target:
                return False
            best_parts = parts
            return True

        try:
            parts = ddmin(lines, fails, max_evals=self.max_shrink_evals, max_wall_s=shrink_wall_s)
        except _ShrinkBudgetExhausted:
            assert best_parts is not None
            parts = best_parts
        return replace(case, stdin_bytes=b"".join(parts))

    def run(
        self,
        cases: Sequence[DifferentialCase],
        *,
        shrink: bool = False,
        max_wall_s: float | None = None,
    ) -> DifferentialResult:
        """Report median whole-corpus latency and peak RSS across paired runs."""
        if type(shrink) is not bool:
            raise ValueError("invalid shrink flag")
        if max_wall_s is not None:
            _validate_seconds("run budget", max_wall_s)
        if (
            isinstance(cases, str | bytes | bytearray)
            or not 1 <= len(cases) <= MAX_CASES
            or self.stderr_policy not in ("exact", "ignore")
        ):
            raise ValueError("invalid corpus or stderr policy")
        total_stdin = 0
        validated_cases: list[DifferentialCase] = []
        for case in cases:
            if not isinstance(cast(object, case), DifferentialCase):
                raise ValueError("invalid corpus case")
            if len(case.stdin_bytes) > MAX_STDIN_BYTES:
                raise ValueError("oversize case input")
            total_stdin += len(case.stdin_bytes)
            if total_stdin > MAX_CORPUS_STDIN_BYTES:
                raise ValueError("oversize corpus input")
            validated_cases.append(case)
        deadline = time.monotonic() + max_wall_s if max_wall_s is not None else None
        refs: list[int] = []
        cands: list[int] = []
        ref_peak = cand_peak = 0
        for index in range(self.replicates):
            ref_total = cand_total = 0
            for case in validated_cases:
                try:
                    a, b = self._pair(case, bool(index % 2), deadline=deadline)
                except TimeoutError:
                    return DifferentialResult(
                        False,
                        case.case_id,
                        "deadline_exceeded",
                        "aggregate run deadline exceeded",
                    )
                diff = self._check(case, a, b)
                if diff:
                    minimal = None
                    reproduced = None
                    if shrink and not (a.failure or b.failure):
                        try:
                            minimal = self.shrink_case(
                                case, target=self._signature(a, b, diff), deadline=deadline
                            )
                            reproduced = True
                        except NonReproduction:
                            reproduced = False
                        except TimeoutError:
                            minimal = None
                            reproduced = None
                    return DifferentialResult(
                        False, case.case_id, *diff, minimal, shrink_reproduced=reproduced
                    )
                if (
                    type(a.wall_ns) is not int
                    or type(b.wall_ns) is not int
                    or a.wall_ns < 0
                    or b.wall_ns < 0
                    or type(a.peak_kib) is not int
                    or type(b.peak_kib) is not int
                    or a.peak_kib < 0
                    or b.peak_kib < 0
                ):
                    raise ValueError("invalid oracle telemetry")
                ref_total += a.wall_ns
                cand_total += b.wall_ns
                ref_peak = max(ref_peak, a.peak_kib)
                cand_peak = max(cand_peak, b.peak_kib)
            refs.append(ref_total)
            cands.append(cand_total)
        ref, cand = median(refs), median(cands)
        speedup = ref / cand if cand else None
        if speedup is not None and not math.isfinite(speedup):
            raise ValueError("non-finite speedup")
        noisy = any((max(xs) - min(xs)) > self.spread_limit * median(xs) for xs in (refs, cands))
        return DifferentialResult(
            True,
            reference_ms=ref / 1e6,
            candidate_ms=cand / 1e6,
            speedup=speedup,
            peak_delta_kib=cand_peak - ref_peak,
            noisy=noisy,
        )
