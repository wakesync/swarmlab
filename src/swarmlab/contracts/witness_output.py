"""How a Witness reads verifier output, shared by the signing daemon and the coordinator."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

from .fp2 import FP2_IDS, fp2_extract_timing_samples, fp2_invalid_output
from .models import WitnessOutcome


@dataclass(frozen=True)
class WitnessObservation:
    """The claims about one replay that a Witness is willing to sign."""

    outcome: WitnessOutcome
    metric_value: float | None = None
    metrics: dict[str, float] = field(default_factory=dict[str, float])
    timing_samples_s: tuple[float, ...] | None = None
    warmup_samples_s: tuple[float, ...] | None = None


def parse_stdout_metrics(stdout: str) -> dict[str, float]:
    """Finite numeric fields of the single JSON object in ``stdout``, else ``ValueError``."""

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    obj: object = json.loads(stdout, object_pairs_hook=unique)
    if not isinstance(obj, dict):
        raise ValueError("expected metrics object")
    metrics: dict[str, float] = {}
    for key, value in cast(dict[str, object], obj).items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        try:
            number = float(value)
        except OverflowError:
            continue
        if math.isfinite(number):
            key.encode("utf-8")  # A lone surrogate can be neither signed nor stored.
            metrics[key] = number
    return metrics


def observe_verifier_output(
    stdout: str,
    *,
    exit_code: int,
    timed_out: bool,
    command: Sequence[str] | str,
    problem_id: str | None,
    metric_key: str | None,
    parse_mode: Literal["json_stdout", "exit_code"] | None,
    hostile: bool = False,
) -> WitnessObservation:
    """Judge one replay. Only a clean exit with valid output is ever a ``pass``.

    For a hostile mutant only the exit status counts. Exit 0 is always ``pass`` there,
    even with unusable output, so an accepted mutant can never be signed as rejected.
    """
    if timed_out:
        return WitnessObservation("timeout")
    if hostile:
        return WitnessObservation("pass" if exit_code == 0 else "fail")
    if exit_code != 0:
        return WitnessObservation("fail", 0.0 if parse_mode == "exit_code" else None)
    timing: tuple[float, ...] | None = None
    warmup: tuple[float, ...] | None = None
    if problem_id in FP2_IDS:
        if fp2_invalid_output(problem_id, stdout, command=command):
            return WitnessObservation("fail")
        timing, warmup = fp2_extract_timing_samples(stdout)
    if parse_mode == "exit_code":
        metrics = {} if metric_key is None else {metric_key: 1.0}
        return WitnessObservation("pass", 1.0, metrics, timing, warmup)
    if metric_key is None:
        return WitnessObservation("pass", None, {}, timing, warmup)
    try:
        metrics = parse_stdout_metrics(stdout)
    except (ValueError, RecursionError):
        return WitnessObservation("fail")
    if metric_key not in metrics:
        return WitnessObservation("fail")
    return WitnessObservation("pass", metrics[metric_key], metrics, timing, warmup)
