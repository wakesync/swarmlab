"""Paired corpus measurement. Supply absolute, immutable command paths."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from statistics import median
from typing import Literal

from swarmlab.sandbox._oracle import Output, ddmin, execute


@dataclass(frozen=True)
class DifferentialCase:
    case_id: str
    stdin_bytes: bytes = b""
    args: tuple[str, ...] = ()
    expected_exit_code: int | None = None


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

    def _pair(self, case: DifferentialCase) -> tuple[Output, Output]:
        def run(cmd: tuple[str, ...]) -> Output:
            return execute(cmd + case.args, case.stdin_bytes, self.timeout, self.output_limit)

        return run(self.reference), run(self.candidate)

    def _check(self, case: DifferentialCase, a: Output, b: Output) -> tuple[str, str] | None:
        if a.failure or b.failure:
            return (
                a.failure or b.failure or "timeout",
                f"reference={a.failure}, candidate={b.failure}",
            )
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

    def shrink_case(self, case: DifferentialCase) -> DifferentialCase:
        """Replay both commands; retain failure kind, exit codes and invariant signature."""

        def signature(data: bytes) -> tuple[object, ...] | None:
            trial = replace(case, stdin_bytes=data)
            a, b = self._pair(trial)
            diff = self._check(trial, a, b)
            if not diff:
                return None
            return (
                diff[0],
                a.returncode,
                b.returncode,
                a.failure,
                b.failure,
                diff[1] if diff[0] == "invariant" else None,
            )

        target = signature(case.stdin_bytes)
        if not target:
            raise ValueError("case does not diverge")
        lines = case.stdin_bytes.splitlines(keepends=True)
        if len(lines) > 1:
            data = b"".join(ddmin(lines, lambda parts: signature(b"".join(parts)) == target))
        else:
            data = bytes(ddmin(case.stdin_bytes, lambda parts: signature(bytes(parts)) == target))
        return replace(case, stdin_bytes=data)

    def run(self, cases: Sequence[DifferentialCase], *, shrink: bool = False) -> DifferentialResult:
        """Report median whole-corpus latency and peak RSS across paired runs."""
        if not cases or self.replicates < 1 or self.stderr_policy not in ("exact", "ignore"):
            raise ValueError("invalid corpus, replicates or stderr policy")
        refs: list[int] = []
        cands: list[int] = []
        ref_peak = cand_peak = 0
        for _ in range(self.replicates):
            ref_total = cand_total = 0
            for case in cases:
                a, b = self._pair(case)
                diff = self._check(case, a, b)
                if diff:
                    minimal = (
                        self.shrink_case(case) if shrink and not (a.failure or b.failure) else None
                    )
                    return DifferentialResult(False, case.case_id, *diff, minimal)
                ref_total += a.wall_ns
                cand_total += b.wall_ns
                ref_peak = max(ref_peak, a.peak_kib)
                cand_peak = max(cand_peak, b.peak_kib)
            refs.append(ref_total)
            cands.append(cand_total)
        ref, cand = median(refs), median(cands)
        noisy = any((max(xs) - min(xs)) / median(xs) > self.spread_limit for xs in (refs, cands))
        return DifferentialResult(
            True,
            reference_ms=ref / 1e6,
            candidate_ms=cand / 1e6,
            speedup=ref / cand,
            peak_delta_kib=cand_peak - ref_peak,
            noisy=noisy,
        )
