"""Paired corpus measurement. Supply absolute, immutable command paths."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from statistics import median
from typing import Literal, cast

from swarmlab.sandbox._oracle import NonReproduction, Output, ddmin, execute, validate_budget

MAX_REPLICATES = 1_000
MAX_CASES = 100_000
MAX_STDIN_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
MAX_TIMEOUT_S = 3600.0
MAX_SHRINK_EVALS = 10_000


def _validate_count(name: str, value: object, maximum: int) -> None:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"invalid {name}")


def _validate_seconds(name: str, value: object) -> None:
    # The range check also refuses NaN and infinity.
    if type(value) not in (int, float) or not 0 < cast(float, value) <= MAX_TIMEOUT_S:
        raise ValueError(f"invalid {name}")


@dataclass(frozen=True)
class DifferentialCase:
    case_id: str
    stdin_bytes: bytes = b""
    args: tuple[str, ...] = ()
    expected_exit_code: int | None = None

    def __post_init__(self) -> None:
        if len(self.stdin_bytes) > MAX_STDIN_BYTES:
            raise ValueError("oversize case input")
        if self.expected_exit_code is not None and type(self.expected_exit_code) is not int:
            raise ValueError("invalid expected exit code")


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
        if not self.reference or not self.candidate:
            raise ValueError("empty command")
        if (
            type(self.spread_limit) not in (int, float)
            or not isfinite(self.spread_limit)
            or self.spread_limit < 0
        ):
            raise ValueError("invalid spread limit")
        _validate_seconds("timeout", self.timeout)
        _validate_count("output limit", self.output_limit, MAX_OUTPUT_BYTES)
        _validate_count("replicates", self.replicates, MAX_REPLICATES)
        _validate_count("shrink budget", self.max_shrink_evals, MAX_SHRINK_EVALS)
        if self.max_shrink_wall_s is not None:
            _validate_seconds("shrink budget", self.max_shrink_wall_s)
        validate_budget(self.max_shrink_evals, self.max_shrink_wall_s)

    def _pair(self, case: DifferentialCase, reverse: bool = False) -> tuple[Output, Output]:
        def run(cmd: tuple[str, ...]) -> Output:
            return execute(cmd + case.args, case.stdin_bytes, self.timeout, self.output_limit)

        if reverse:
            b = run(self.candidate)
            return run(self.reference), b
        return run(self.reference), run(self.candidate)

    def _check(self, case: DifferentialCase, a: Output, b: Output) -> tuple[str, str] | None:
        if a.failure or b.failure:
            kind = b.failure
            if a.failure:
                kind = "reference_timeout" if a.failure == "timeout" else "reference_error"
            assert kind is not None
            return kind, f"reference={a.failure}, candidate={b.failure}"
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
                return "invariant", reason[:512]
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
        self, case: DifferentialCase, *, target: tuple[object, ...] | None = None
    ) -> DifferentialCase:
        """Count the full-input replay against the same budget as reductions."""
        lines = case.stdin_bytes.splitlines(keepends=True)
        if len(lines) <= 1:
            width = max(1, (len(case.stdin_bytes) + 4095) // 4096)
            lines = [
                case.stdin_bytes[i : i + width] for i in range(0, len(case.stdin_bytes), width)
            ]

        def fails(parts: tuple[bytes, ...]) -> bool:
            nonlocal target
            trial = replace(case, stdin_bytes=b"".join(parts))
            a, b = self._pair(trial)
            diff = self._check(trial, a, b)
            if not diff:
                return False
            signature = self._signature(a, b, diff)
            if target is None:
                target = signature
            return signature == target

        parts = ddmin(
            lines, fails, max_evals=self.max_shrink_evals, max_wall_s=self.max_shrink_wall_s
        )
        return replace(case, stdin_bytes=b"".join(parts))

    def run(self, cases: Sequence[DifferentialCase], *, shrink: bool = False) -> DifferentialResult:
        """Report median whole-corpus latency and peak RSS across paired runs."""
        if not 1 <= len(cases) <= MAX_CASES or self.stderr_policy not in ("exact", "ignore"):
            raise ValueError("invalid corpus or stderr policy")
        refs: list[int] = []
        cands: list[int] = []
        ref_peak = cand_peak = 0
        for index in range(self.replicates):
            ref_total = cand_total = 0
            for case in cases:
                a, b = self._pair(case, bool(index % 2))
                diff = self._check(case, a, b)
                if diff:
                    minimal = None
                    reproduced = None
                    if shrink and not (a.failure or b.failure):
                        try:
                            minimal = self.shrink_case(case, target=self._signature(a, b, diff))
                            reproduced = True
                        except NonReproduction:
                            reproduced = False
                    return DifferentialResult(
                        False, case.case_id, *diff, minimal, shrink_reproduced=reproduced
                    )
                ref_total += a.wall_ns
                cand_total += b.wall_ns
                ref_peak = max(ref_peak, a.peak_kib)
                cand_peak = max(cand_peak, b.peak_kib)
            refs.append(ref_total)
            cands.append(cand_total)
        ref, cand = median(refs), median(cands)
        noisy = any((max(xs) - min(xs)) > self.spread_limit * median(xs) for xs in (refs, cands))
        return DifferentialResult(
            True,
            reference_ms=ref / 1e6,
            candidate_ms=cand / 1e6,
            speedup=ref / cand if cand else None,
            peak_delta_kib=cand_peak - ref_peak,
            noisy=noisy,
        )
