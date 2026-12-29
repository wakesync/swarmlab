"""Deterministic preference projection of already scrubbed trajectory rows."""

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Final, cast

from swarmlab.contracts._bounded import require_len
from swarmlab.contracts._telemetry_text import has_credential_marker
from swarmlab.contracts.models import MetricDirection, TrajectoryRecord, Verdict

MAX_PREFERENCE_RECORDS: Final[int] = 50_000
# Pairs grow with the square of a group, so they are counted before any is built.
MAX_PREFERENCE_PAIRS: Final[int] = 1_000_000
MAX_PREFERENCE_CHARS: Final[int] = 512 * 1024 * 1024


def preference_lines(
    prepared: Sequence[TrajectoryRecord], direction: MetricDirection | Mapping[str, MetricDirection]
) -> list[str]:
    require_len("trajectories", prepared, MAX_PREFERENCE_RECORDS)
    considered = 0
    grouped: dict[tuple[str, str, str], list[TrajectoryRecord]] = defaultdict(list)
    for rec in prepared:
        grouped[(rec.problem_id, rec.base_sha, rec.prompt_sha256)].append(rec)
    pairs: list[tuple[tuple[str, str, str, int, float, str, str], str]] = []
    total = 0
    for (problem_id, base_sha, group_prompt_sha256), group in sorted(grouped.items()):
        problem_direction = _resolve_direction(direction, problem_id)
        ordered = sorted(group, key=lambda rec: rec.trajectory_id)
        passes: list[tuple[TrajectoryRecord, float]] = []
        for rec in ordered:
            metric = _finite_pass_metric(rec)
            if metric is not None:
                passes.append((rec, metric))
        non_passes = [rec for rec in ordered if rec.verdict is not Verdict.PASS]
        considered += len(passes) * len(non_passes) + len(passes) * (len(passes) - 1) // 2
        if considered > MAX_PREFERENCE_PAIRS:
            raise ValueError(f"preference pairs exceed {MAX_PREFERENCE_PAIRS}")
        candidates: list[tuple[TrajectoryRecord, TrajectoryRecord, str, float | None]] = []
        for winner, w_metric in passes:
            for loser in non_passes:
                candidates.append((winner, loser, "pass_over_non_pass", None))
            for other, o_metric in passes:
                if _metric_beats(w_metric, o_metric, problem_direction):
                    margin = round(abs(w_metric - o_metric), 12)
                    if not math.isfinite(margin):
                        raise ValueError("metric margin overflowed; metrics are out of range")
                    candidates.append((winner, other, "metric", margin))
        for winner, loser, kind, margin in candidates:
            if winner.patch_diff == loser.patch_diff:
                continue
            pair_payload: dict[str, object] = {
                "prompt_sha256": group_prompt_sha256,
                "chosen_patch": winner.patch_diff,
                "rejected_patch": loser.patch_diff,
                "preference_kind": kind,
                "direction": problem_direction.value,
                "metric_margin": margin,
                "chosen_verdict": winner.verdict.value,
                "rejected_verdict": loser.verdict.value,
                "chosen_metric": winner.metric_value,
                "rejected_metric": loser.metric_value,
                "problem_id": problem_id,
                "base_sha": base_sha,
                "chosen_trajectory_id": winner.trajectory_id,
                "rejected_trajectory_id": loser.trajectory_id,
            }
            for side, record in (("chosen", winner), ("rejected", loser)):
                turns = [
                    {"step_index": step.step_index, "reasoning_content": step.reasoning_content}
                    for step in record.steps
                    if step.tool_name == "llm.turn"
                    and step.reasoning_content
                    and not has_credential_marker(step.reasoning_content)
                ]
                if turns:
                    pair_payload[f"{side}_reasoning"] = turns
            # Charged before the pair is kept, so the limit also bounds memory.
            line = json.dumps(pair_payload, sort_keys=True, allow_nan=False)
            total += len(line)
            if total > MAX_PREFERENCE_CHARS:
                raise ValueError(f"preference output exceeds {MAX_PREFERENCE_CHARS} characters")
            sort_key = (
                problem_id,
                base_sha,
                group_prompt_sha256,
                0 if kind == "pass_over_non_pass" else 1,
                -(margin if margin is not None else 0.0),
                winner.trajectory_id,
                loser.trajectory_id,
            )
            pairs.append((sort_key, line))
    pairs.sort(key=lambda item: item[0])
    return [line for _, line in pairs]


def _resolve_direction(
    direction: MetricDirection | Mapping[str, MetricDirection],
    problem_id: str,
) -> MetricDirection:
    if isinstance(direction, MetricDirection):
        return direction
    resolved = cast(object, direction.get(problem_id))
    if resolved is None:
        raise ValueError(f"No metric direction supplied for problem {problem_id!r}")
    # A plain string would otherwise rank as MINIMIZE.
    if not isinstance(resolved, MetricDirection):
        raise ValueError(f"Invalid metric direction for problem {problem_id!r}")
    return resolved


def _finite_pass_metric(record: TrajectoryRecord) -> float | None:
    """Return the metric of a PASS with a finite metric, else None."""
    if record.verdict is not Verdict.PASS:
        return None
    value = record.metric_value
    if value is None or not math.isfinite(value):
        return None
    return value


def _metric_beats(candidate: float, other: float, direction: MetricDirection) -> bool:
    if direction is MetricDirection.MAXIMIZE:
        return candidate > other
    return candidate < other
