"""Witness interface and the data-only Witness used by the sample bounties.

``WitnessBackend`` has the shape of ``harness.loop.VerifierFn``, so a jailed
SwarmLab Witness can be plugged in without changing the server.

``DataOnlyWitness`` never runs submitted code. Its bounties ask for a list of
integers in a text file, and trusted code here checks the list. It has no sandbox,
so its receipts say ``local_process`` with ``security_acceptance=False``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from swarmlab.contracts import (
    Attempt,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    canonical_sha256,
    compute_attempt_id,
    compute_receipt_id,
    max_evidence_level,
    sha256_text,
)
from swarmlab.mcp.models import BountySpec, Limits
from swarmlab.mcp.prescreen import canonical_patch, screen_patch
from swarmlab.sandbox.patch_guard import parse_hunk_header

UNSANDBOXED_REASON = "data-only checker: submitted integers are parsed, no submitted code runs"
_MAX_INTEGERS = 1000


class WitnessBackend(Protocol):
    def __call__(self, problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt: ...


class CandidateError(ValueError):
    """The candidate is invalid. The message is a fixed phrase."""


def parse_integers(text: str) -> list[int]:
    tokens = text.split()
    if len(tokens) > _MAX_INTEGERS or not all(re.fullmatch(r"[0-9]{1,6}", t) for t in tokens):
        raise CandidateError("solution must be a short list of plain decimal integers")
    return [int(token) for token in tokens]


def check_golomb_ruler_10(marks: list[int]) -> float:
    """Length of a 10-mark ruler whose pairwise distances are all different."""
    if len(marks) != 10 or marks[0] != 0 or marks != sorted(set(marks)):
        raise CandidateError("need 10 strictly increasing marks starting at 0")
    distances = [b - a for a, b in itertools.combinations(marks, 2)]
    if len(distances) != len(set(distances)):
        raise CandidateError("two pairs of marks have the same distance")
    return float(marks[-1])


def check_sidon_set_64(values: list[int]) -> float:
    """Size of a subset of 1..64 whose pairwise sums are all different."""
    if not values or values != sorted(set(values)) or values[0] < 1 or values[-1] > 64:
        raise CandidateError("need strictly increasing integers in 1..64")
    sums = [a + b for a, b in itertools.combinations_with_replacement(values, 2)]
    if len(sums) != len(set(sums)):
        raise CandidateError("two pairs of values have the same sum")
    return float(len(values))


Checker = Callable[[list[int]], float]


def apply_patch_to_text(base: str, patch: str) -> str:
    """Apply a guard-approved patch of one existing file, with no fuzz and no offsets."""
    lines = patch.removesuffix("\n").split("\n")
    old = [line for line in lines if line.startswith("--- ")]
    if old != [line.replace("+++ b/", "--- a/") for line in lines if line.startswith("+++ ")]:
        raise CandidateError("patch must edit one existing file in place")
    source = base.removesuffix("\n").split("\n")
    result: list[str] = []
    position = 0
    index = next((i for i, line in enumerate(lines) if line.startswith("@@ ")), len(lines))
    while index < len(lines):
        try:
            old, left, new, right = parse_hunk_header(lines[index])
        except ValueError as exc:
            raise CandidateError("invalid hunk header") from exc
        index += 1
        start = old - (1 if left else 0)
        if start < position or start > len(source):
            raise CandidateError("hunk does not match the base file")
        result += source[position:start]
        position = start
        if new - (1 if right else 0) != len(result):
            raise CandidateError("hunk does not match the base file")
        while left or right:
            tag, body = lines[index][0], lines[index][1:]
            index += 1
            if tag in " -":
                if position >= len(source) or source[position] != body:
                    raise CandidateError("hunk does not match the base file")
                position += 1
                left -= 1
            if tag in " +":
                result.append(body)
                right -= 1
            if index < len(lines) and lines[index].startswith("\\"):
                index += 1
    return "\n".join(result + source[position:]) + "\n"


class DataOnlyWitness:
    """Checks integer-list solutions in process. For demos and offline tests."""

    def __init__(self, bounties: Sequence[BountySpec], checkers: Mapping[str, Checker]) -> None:
        self._bounties = {b.bounty_id: b for b in bounties}
        self._checkers = dict(checkers)

    def __call__(self, problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        started = time.monotonic()
        bounty = self._bounties[problem.problem_id]
        metric: float | None = None
        failure: str | None = None
        guard = screen_patch(attempt.patch_diff, problem, Limits().max_patch_bytes)
        if (
            problem not in (bounty.problem, bounty.verification_problem)
            or attempt.base_sha != problem.base_sha
            or attempt.problem_id != problem.problem_id
            or compute_attempt_id(attempt) != attempt.attempt_id
        ):
            verdict, failure = Verdict.ERROR, "attempt does not match the pinned bounty"
        elif not guard.ok:
            verdict, failure = Verdict.REJECTED_HOSTILE, guard.reason
        else:
            (text,) = bounty.base_files.values()
            try:
                candidate = apply_patch_to_text(text, attempt.patch_diff)
                metric = self._checkers[problem.problem_id](parse_integers(candidate))
                verdict = Verdict.PASS
            except CandidateError as exc:
                verdict, failure = Verdict.FAIL, str(exc)
        draft = VerificationReceipt(
            receipt_id="0" * 64,
            attempt_id=attempt.attempt_id,
            problem_id=problem.problem_id,
            verdict=verdict,
            metric_value=metric,
            metrics={} if metric is None else {problem.verifier.metric_key: metric},
            evidence_level=max_evidence_level(verdict, SandboxKind.LOCAL_PROCESS, False),
            sandbox_kind=SandboxKind.LOCAL_PROCESS,
            security_acceptance=False,
            allow_unsandboxed_reason=UNSANDBOXED_REASON,
            stdout_sha256=sha256_text(""),
            stderr_sha256=sha256_text(""),
            duration_seconds=time.monotonic() - started,
            environment_digest=sha256_text("swarmlab:mcp:data-only-witness:v1"),
            replayed_from_base_sha=problem.base_sha,
            verified_at=datetime.now(UTC),
            failure_reason=failure,
        )
        return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


def _bounty(
    bounty_id: str,
    title: str,
    description: str,
    path: str,
    base: str,
    baseline: float,
    metric_key: str,
    direction: MetricDirection,
) -> BountySpec:
    files = {path: base}
    return BountySpec(
        executes_code=False,
        problem=ProblemSpec(
            problem_id=bounty_id,
            title=title,
            description=description,
            repo_url="builtin:swarmlab.mcp.witness",
            base_sha=canonical_sha256(files),
            allowed_paths=(path,),
            frozen_paths=("verifier", "bounty.json"),
            verifier=VerifierSpec(
                timeout_seconds=1800,
                command=("python", "-m", "swarmlab.mcp.witness", "--bounty", bounty_id),
                metric_key=metric_key,
                direction=direction,
            ),
            baseline_metric=baseline,
            tags=("mcp-sample", "data-only"),
        ),
        domain="combinatorics",
        base_files=files,
        local_check_cmd=f"python -m swarmlab.mcp.witness --bounty {bounty_id} --patch my.diff",
    )


SAMPLE_BOUNTIES: tuple[BountySpec, ...] = (
    _bounty(
        "golomb-ruler-10",
        "Shorter 10-mark Golomb ruler",
        "Edit the marks so that all pairwise distances differ and the last mark is smaller.",
        "solutions/golomb_ruler_10.txt",
        "0 1 3 7 12 20 30 44 65 80\n",
        80.0,
        "ruler_length",
        MetricDirection.MINIMIZE,
    ),
    _bounty(
        "sidon-set-64",
        "Larger Sidon set in 1..64",
        "Edit the values so that all pairwise sums differ and there are more of them.",
        "solutions/sidon_set_64.txt",
        "1 2 4 8 13 21 31 45\n",
        8.0,
        "set_size",
        MetricDirection.MAXIMIZE,
    ),
)
SAMPLE_CHECKERS: dict[str, Checker] = {
    "golomb-ruler-10": check_golomb_ruler_10,
    "sidon-set-64": check_sidon_set_64,
}


def sample_witness() -> DataOnlyWitness:
    return DataOnlyWitness(SAMPLE_BOUNTIES, SAMPLE_CHECKERS)


def main(argv: Sequence[str] | None = None) -> int:
    """Check a patch locally, before claiming anything on the server."""
    parser = argparse.ArgumentParser(prog="python -m swarmlab.mcp.witness")
    parser.add_argument("--bounty", required=True, choices=sorted(SAMPLE_CHECKERS))
    parser.add_argument("--patch", required=True, type=Path)
    args = parser.parse_args(argv)
    bounty = next(b for b in SAMPLE_BOUNTIES if b.bounty_id == args.bounty)
    with args.patch.open(encoding="utf-8") as handle:
        patch = handle.read(Limits().max_patch_bytes + 1)  # The screen refuses this length.
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=bounty.bounty_id,
        base_sha=bounty.problem.base_sha,
        contributor_id="local-check",
        model=ModelInfo(family="unknown", model_name="unknown"),
        hypothesis="local check",
        patch_diff=canonical_patch(patch),
        created_at=datetime.now(UTC),
    )
    attempt = draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})
    receipt = sample_witness()(bounty.problem, attempt)
    summary = {
        "verdict": receipt.verdict.value,
        "metric": receipt.metric_value,
        "failure_reason": receipt.failure_reason,
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0 if receipt.verdict is Verdict.PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
