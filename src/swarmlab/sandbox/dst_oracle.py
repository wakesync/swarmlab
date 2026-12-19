"""Regression-first deterministic simulation sweeps. Replay callbacks are trusted."""

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial

from ._oracle import NonReproduction, Output, ddmin, execute, validate_budget


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")


def fuzz_seeds(
    base_seed: int, epoch: str, count: int, *, exclude: tuple[int, ...] = ()
) -> tuple[int, ...]:
    _validate_seed(base_seed)
    if type(epoch) is not str:
        raise ValueError("epoch must be a string")
    seen: set[int] = set()
    for seed in exclude:
        _validate_seed(seed)
        seen.add(seed)
    if type(count) is not int or not 0 <= count <= 2**64 - len(seen):
        raise ValueError("invalid seed count")
    result: list[int] = []
    i = 0
    while len(result) < count:
        seed = int.from_bytes(
            hashlib.sha256(f"{base_seed}:{epoch}:{i}".encode()).digest()[:8], "big"
        )
        i += 1
        if seed not in seen:
            seen.add(seed)
            result.append(seed)
    return tuple(result)


def delta_debug_events[T](
    events: Sequence[T], replay: Callable[[tuple[T, ...]], bool]
) -> tuple[T, ...]:
    """Replay must return true only for the original failure signature."""
    return ddmin(events, replay)


def shrink_trace(trace: str, limit: int = 15) -> tuple[str, ...]:
    """Keep the last diagnostic and tail. This is an excerpt, not a replay proof."""
    if limit < 1:
        raise ValueError("positive trace limit required")
    lines = [line.rstrip() for line in trace.splitlines() if line.strip()]
    tail = lines[-limit:]
    for index in reversed(range(len(lines))):
        line = lines[index]
        if re.search(r"error|fail|panic|assert|invariant|fatal|exception", line, re.I):
            if index < len(lines) - limit:
                tail[0] = line
            break
    return tuple(line[:512] for line in tail)


@dataclass(frozen=True)
class DstReceipt:
    """trace_sha256 hashes the bounded excerpt joined with LF, encoded as UTF-8."""

    passed: bool
    regression_seeds: tuple[int, ...]
    fuzz_seeds: tuple[int, ...]
    seeds_run: tuple[int, ...]
    first_failure_seed: int | None
    failure_kind: str | None
    minimal_trace: tuple[str, ...]
    minimal_events: tuple[str, ...] | None
    trace_sha256: str
    repro_command: tuple[str, ...]
    wall_ms: float
    shrink_reproduced: bool | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class DstSeedSweep:
    """Use a literal {seed} argument, otherwise append --seed N.

    When replay is supplied, stdout is one event per line. The callback
    receives the failing seed and must check for the same failure.
    """

    command: tuple[str, ...]
    regression_seeds: tuple[int, ...]
    base_seed: int = 0
    epoch: str = "0"
    count: int = 0
    timeout: float = 5
    output_limit: int = 1 << 20
    invariant: Callable[[int, Output], str | None] | None = None
    replay: Callable[[int, tuple[str, ...]], bool] | None = None

    max_shrink_evals: int = 64
    max_shrink_wall_s: float | None = None

    def __post_init__(self) -> None:
        validate_budget(self.max_shrink_evals, self.max_shrink_wall_s)
        _validate_seed(self.base_seed)
        if type(self.epoch) is not str:
            raise ValueError("epoch must be a string")
        regression_seeds = tuple(self.regression_seeds)
        for seed in regression_seeds:
            _validate_seed(seed)
        object.__setattr__(self, "regression_seeds", tuple(dict.fromkeys(regression_seeds)))

    def run(self) -> DstReceipt:
        start = time.perf_counter_ns()
        fuzz = fuzz_seeds(self.base_seed, self.epoch, self.count, exclude=self.regression_seeds)
        seeds = self.regression_seeds + fuzz
        if not seeds:
            raise ValueError("empty seed sweep")
        ran: list[int] = []
        trace: tuple[str, ...] = ()
        events = None
        reproduced = None
        repro: tuple[str, ...] = ()
        kind = None
        for seed in seeds:
            argv = tuple(str(seed) if x == "{seed}" else x for x in self.command)
            if "{seed}" not in self.command:
                argv += ("--seed", str(seed))
            ran.append(seed)
            out = execute(argv, b"", self.timeout, self.output_limit)
            kind = out.failure or ("exit_code" if out.returncode else None)
            reason = None
            if not kind and self.invariant:
                reason = self.invariant(seed, out)
                if reason is not None:
                    kind = "invariant"
            if kind:
                repro = argv
                stdout = out.stdout.decode(errors="replace")
                combined = out.combined.decode(errors="replace")
                trace = shrink_trace(f"{combined}\n{reason or ''}") or (kind,)
                if self.replay and not out.failure:
                    try:
                        events = ddmin(
                            stdout.splitlines(),
                            partial(self.replay, seed),
                            max_evals=self.max_shrink_evals,
                            max_wall_s=self.max_shrink_wall_s,
                        )
                        reproduced = True
                    except NonReproduction:
                        reproduced = False
                break
        digest = hashlib.sha256("\n".join(trace).encode()).hexdigest()
        return DstReceipt(
            not kind,
            self.regression_seeds,
            fuzz,
            tuple(ran),
            ran[-1] if kind else None,
            kind,
            trace,
            events,
            digest,
            repro,
            (time.perf_counter_ns() - start) / 1e6,
            reproduced,
        )
