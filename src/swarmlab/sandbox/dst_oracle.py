"""Regression-first deterministic simulation sweeps. Replay callbacks are trusted."""

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial

from ._oracle import Output, ddmin, execute


def fuzz_seeds(base_seed: int, epoch: int, count: int) -> tuple[int, ...]:
    if count < 0:
        raise ValueError("negative seed count")
    return tuple(
        int.from_bytes(hashlib.sha256(f"{base_seed}:{epoch}:{i}".encode()).digest()[:8], "big")
        for i in range(count)
    )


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
    for line in reversed(lines):
        if re.search(r"error|fail|panic|assert|invariant|fatal|exception", line, re.I):
            if line not in tail:
                tail[0] = line
            break
    return tuple(line[:512] for line in tail)


@dataclass(frozen=True)
class DstReceipt:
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
    epoch: int = 0
    count: int = 0
    timeout: float = 5
    output_limit: int = 1 << 20
    invariant: Callable[[int, Output], str | None] | None = None
    replay: Callable[[int, tuple[str, ...]], bool] | None = None

    def run(self) -> DstReceipt:
        start = time.perf_counter_ns()
        fuzz = fuzz_seeds(self.base_seed, self.epoch, self.count)
        seeds = self.regression_seeds + fuzz
        if not seeds:
            raise ValueError("empty seed sweep")
        ran: list[int] = []
        trace: tuple[str, ...] = ()
        events = None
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
                stderr = out.stderr.decode(errors="replace")
                trace = shrink_trace(f"{stdout}\n{stderr}\n{reason or ''}") or (kind,)
                if self.replay and not out.failure:
                    events = delta_debug_events(stdout.splitlines(), partial(self.replay, seed))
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
        )
