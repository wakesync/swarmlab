"""Unsigned synthetic turn-taking pack. Supply task and step source inside an isolated
Witness guest only. The in-process AST screen is not a sandbox; the caller must
isolate the interpreter and impose guest CPU, memory and wall limits. No existing
shard writer or real speech is used. Results do not transfer to real speech.
The public generator's firewall prevents accidental use only. The interface prevents
look-ahead by construction: no submission can trigger causality_violation.
Prefix probes are a runner self-check on outputs and state at tested points,
not a proof. Fresh challenges discourage exact lookup, not general overfitting;
replay seeds are not blind. The solution is public: control(family, delay_ms=20)
reaches zero quality loss on this synthetic generator. No spend read.
"""

from __future__ import annotations

import ast
import hashlib
import json
import operator
import os
import random
import re
import secrets
import stat
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from pathlib import Path
from typing import Literal

from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.sandbox.patch_guard import (
    OVERSIZED_PATCH,
    PatchGuardResult,
    inspect_unified_diff,
)

PACK_ID = "asr-turn-taking-pack-v1"
PACK_DIR = Path(__file__).resolve().parents[3] / "problems" / PACK_ID
DEFAULT_REPO_URL = "https://github.com/wakesync/swarmlab"
DEFAULT_TASK_ID = "train_joint_turn_policy_0"
DEFAULT_REPLAY_SEEDS: tuple[int, int] = (111, 222)
DEFAULT_METRIC_KEY = "turn_taking_loss"
DEFAULT_TIMEOUT_SECONDS = 120
MAX_PACK_FILE_BYTES = 256 * 1024
MAX_PATCH_BYTES = 1024 * 1024
MAX_PATCH_PATHS = 64
MAX_PATH_CHARS = 4094
MAX_REPO_URL_CHARS = 4096
MAX_TIMEOUT_SECONDS = 86400

FAMILIES: tuple[str, ...] = (
    "streaming_vad",
    "eot_endpointing",
    "bargein_backchannel",
    "joint_turn_policy",
)
FAMILY_TARGET_FILENAMES: dict[str, str] = {
    "streaming_vad": "target_streaming_vad.py",
    "eot_endpointing": "target_eot_endpointing.py",
    "bargein_backchannel": "target_bargein_backchannel.py",
    "joint_turn_policy": "target.py",
}


def target_filename_for_family(family: str) -> str:
    """Return the pack-local editable baseline target filename for a task family."""
    filename = FAMILY_TARGET_FILENAMES.get(family)
    if filename is None:
        raise ValueError(f"unknown family: {family}")
    return filename


def target_path_for_family(family: str) -> str:
    """Return the repository-relative editable target path for a task family."""
    return f"problems/{PACK_ID}/{target_filename_for_family(family)}"


def problem_id_for_task(task: Task) -> str:
    """Return the ledger identity of one task.

    Ledgers, frontiers and signed receipts are keyed by ``problem_id``. Tasks differ in
    editable file, verifier command and baseline, so they must never share one.
    """
    return f"{PACK_ID}.{task.task_id}"


def frozen_paths_for_family(family: str) -> tuple[str, ...]:
    """Return frozen paths for a task family, keeping all sibling family targets frozen."""
    target_filename_for_family(family)
    sibling_targets = tuple(target_path_for_family(other) for other in FAMILIES if other != family)
    return (
        "problems/asr-turn-taking-pack-v1/bench.py",
        "problems/asr-turn-taking-pack-v1/manifest.json",
        "problems/asr-turn-taking-pack-v1/lock.json",
        "problems/asr-turn-taking-pack-v1/README.md",
        *sibling_targets,
        "src/**",
        "scripts/**",
        "tests/**",
        "docs/**",
        "specs/**",
    )


ALLOWED_PATHS: tuple[str, ...] = (target_path_for_family("joint_turn_policy"),)
PATCH_PATHS: tuple[str, ...] = ALLOWED_PATHS
FROZEN_PATHS: tuple[str, ...] = frozen_paths_for_family("joint_turn_policy")
FILE_SHA256: dict[str, str] = {
    "README.md": "2c3a4c024e53d933c4a8623aed02fe81f6ac98e82985c00efa5a3a8d12308f37",
    "bench.py": "8a894595a4762d6eda0c3d59fd0b5d427a245e42ad8691083a13754d6644f76f",
    "manifest.json": "386f851eef91d4685d5dc7f1070c967d395909e6f16f9e01c0561c5371a2949a",
    "target.py": "2e434055f6b25e394436122535de8a6bde889649b634e488b599be86c919ea7b",
    "target_bargein_backchannel.py": "9d485e4ac466901e5b7eb5c117a6c17b56ce2ce868c9fb477177118617958cd1",
    "target_eot_endpointing.py": "d6f04c7a888322c1c86437edf8767415f19693fa57d8978e5796b7a672350c3d",
    "target_streaming_vad.py": "7ce8886f7d6a03829d46613d7e6f91bdd1e4e253109a5430ead80214ae2a4f4c",
}
_NICHE_LATENCY_LABELS: tuple[str, str, str] = ("fast", "mid", "slow")
_NICHE_FIR_LABELS: tuple[str, str, str] = ("zero", "low", "edge")
MAX_CANDIDATE_BYTES = 2048
FRAME_MS = 20
MAX_OPS = 128
# One fixed-size frame: energy, pitch proxy, spectral flux, running silence (ms).
type Frame = tuple[int, int, int, int]
# Speech, endpoint pulse, overlap (0 none, 1 takeover, 2 acknowledgment).
type Action = tuple[bool, bool, int]
type Split = Literal["train", "held_out"]
type Seeds = tuple[int, int]

type State = tuple[int, int, int, int]


def control(family: str, *, delay_ms: int = 60) -> str:
    """Remember the last two voiced pitches across silence. The cautious
    baseline waits 100 ms and fuses both acoustic channels.
    References wait 60 ms; an aggressive 20 ms policy can do better still.
    """
    if family not in FAMILIES:
        raise ValueError("unknown family")
    if type(delay_ms) is not int or not 1 <= delay_ms <= 65535:
        raise ValueError("delay_ms must be an int in [1, 65535]")
    tonal = family in ("streaming_vad", "joint_turn_policy")
    voiced = "frame[0] > 40" if tonal else "frame[1] > 40"
    speech = voiced
    if delay_ms == 100:
        speech = (
            "frame[0] + frame[0] + frame[0] + frame[1] > 183"
            if tonal
            else "frame[1] + frame[1] + frame[0] > 130"
        )
    end = f"(state[1] - state[0] > 12) if frame[3] == {delay_ms} else False"
    if delay_ms == 20:
        end = f"False if {voiced} else ({end})"
    event = (
        "(1 if frame[0] > 65 else 2) if frame[2] > 40 else 0"
        if family in ("bargein_backchannel", "joint_turn_policy")
        else "1 if frame[2] > 70 else (2 if frame[2] > 40 else 0)"
    )
    return f"""def step(frame, state):
    return ({speech},
            {end},
            {event},
            (frame[1] if {voiced} else state[0], state[0] if {voiced} else state[1], 0, 0))
"""


BASELINES = {f: control(f, delay_ms=100) for f in FAMILIES}
REFERENCES = {f: control(f) for f in FAMILIES}


@dataclass(frozen=True)
class Task:
    task_id: str
    family: str
    split: Split
    speakers: tuple[int, int]
    variant: int

    @property
    def canonical_id(self) -> str:
        return f"{PACK_ID}:{self.task_id}"

    @property
    def never_train(self) -> bool:
        return self.split == "held_out"


def _plain_string(value: object) -> bool:
    return type(value) is str


def load_tasks(split: Split | None = "train", *, allow_held_out: bool = False) -> tuple[Task, ...]:
    if type(allow_held_out) is not bool:
        raise ValueError("allow_held_out must be bool")
    if split is not None and (not _plain_string(split) or split not in ("train", "held_out")):
        raise ValueError("unknown split")
    if split != "train" and not allow_held_out:
        raise ValueError("held out requires opt-in")
    tasks: list[Task] = []
    for part in ("train", "held_out"):
        if split is not None and split != part:
            continue
        for i, family in enumerate(FAMILIES):
            for v in range(3):
                speaker = (24 if part == "held_out" else 0) + i * 6 + v * 2
                tasks.append(Task(f"{part}_{family}_{v}", family, part, (speaker, speaker + 1), v))
    return tuple(tasks)


def load_task(task_id: str, *, allow_held_out: bool = False) -> Task:
    if type(allow_held_out) is not bool or type(task_id) is not str:
        raise ValueError("invalid task selection")
    for task in load_tasks(None if allow_held_out else "train", allow_held_out=allow_held_out):
        if task_id in (task.task_id, task.canonical_id):
            return task
    raise ValueError("unknown or held out task")


@dataclass(frozen=True)
class Episode:
    frames: tuple[Frame, ...]
    labels: tuple[Action, ...]
    # Half-open windows: start, first silence after completed speech, stop.
    windows: tuple[tuple[int, int, int], ...]


def _seed(value: int) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("invalid seed")
    return value


def generate_episode(
    task_id: str, seed: int = 0, *, allow_held_out: bool = False, ood: bool = False
) -> Episode:
    """Pauses within each unperturbed turn have identical observations.

    Each turn has one to three hesitations before its terminal pause. Only
    the terminal pause follows a pitch fall between the last two voiced frames.
    Each turn has its own pitch register. Each final pair also has a random
    offset, so comparing the last pitch to a much earlier one is unreliable.
    Run lengths have the same law before both kinds of pause, and the event
    may occur in any run. A memoryless policy that fires at a real end must
    therefore interrupt the same turn earlier.
    Running silence is a crude detector, also firing on some speech frames.
    Tonal interference masks pitch in VAD/joint pauses; broadband interference
    masks energy otherwise. In barge/joint, event flux overlaps and relative
    intensity distinguishes a takeover from an acknowledgment. OOD shifts
    pitch and speaking durations with overlapping ranges, and moves pause
    interference outside its public range.
    """
    task = load_task(task_id, allow_held_out=allow_held_out)
    rng = random.Random(f"{task.canonical_id}/{_seed(seed)}")
    # Independent intonation for earlier speech: the final pair is not
    # necessarily the highest pitch in the run. Keep pause draws separate.
    intonation = random.Random(f"{task.canonical_id}/{seed}/intonation")
    tonal = task.family in ("streaming_vad", "joint_turn_policy")
    ambiguous = task.family in ("bargein_backchannel", "joint_turn_policy")
    frames: list[Frame] = []
    labels: list[Action] = []
    windows: list[tuple[int, int, int]] = []
    speaker = 0
    register = 0

    def voice(overlap: int = 0, *, offset: int | None = None) -> None:
        pitch = (
            85
            + task.speakers[speaker]
            + rng.randrange(10)
            + (35 if ood else 0)
            + register
            + (intonation.randrange(60) if offset is None else offset)
        )
        energy = rng.randint(50, 85) - task.variant * 4
        flux = (10, 80, 50)[overlap] + rng.randrange(10)
        if ambiguous and overlap:
            flux = rng.randint(55, 85)
            energy = rng.randint(75, 85) if overlap == 1 else rng.randint(45, 55)
        frames.append((energy, pitch, flux, rng.choice((0, 0, 20))))
        labels.append((True, False, overlap))

    events = [0, 1, 2] * 8
    rng.shuffle(events)
    # Stratify independently of events so every episode challenges counters.
    counts = [1, 2, 3] * 8
    rng.shuffle(counts)
    for event, hesitations in zip(events, counts, strict=True):
        start = len(frames)
        register = rng.randrange(60)
        pause: list[Frame] = []
        for i in range(rng.randint(5, 8)):
            energy = rng.randint(4, 14) + (20 if ood else 0) if tonal else rng.randint(55, 75)
            pitch = rng.randint(65, 80) if tonal else rng.randrange(12) + (15 if ood else 0)
            pause.append((energy, pitch, rng.randint(10, 19), (i + 1) * FRAME_MS))
        event_at = rng.randrange(hesitations + 1)
        for run in range(hesitations + 1):
            terminal = run == hesitations
            overlap = event if run == event_at else 0
            voice(overlap)
            if overlap == 1:
                speaker = 1 - speaker
            for _ in range(rng.randint(1, 4) + task.variant + (3 if ood else 0)):
                voice()
            # Split the cue across both frames. Even after jitter, ordinary
            # differences are at most 11 and terminal drops are at least 14.
            level = rng.randrange(60)
            voice(offset=level + (12 if terminal else 0))
            voice(offset=level - (13 if terminal else 0))
            frames.extend(pause)
            labels.extend((False, terminal and i == 0, 0) for i in range(len(pause)))
        windows.append((start, len(frames) - len(pause), len(frames)))
        speaker = 1 - speaker
    return Episode(tuple(frames), tuple(labels), tuple(windows))


def perturb(episode: Episode, seed: int) -> Episode:
    """Jitter within acoustic margins, never change silence duration or timing."""
    rng = random.Random(_seed(seed))
    frames = tuple(
        (a + rng.choice((-1, 1)), max(0, b + rng.randint(-1, 1)), c + rng.randint(-1, 1), d)
        for a, b, c, d in episode.frames
    )
    return Episode(frames, episode.labels, episode.windows)


# No exec, eval or callable supplied by the submitter. Lower only scalar nodes
# to trusted operators. No path to a caller frame, generator, globals or labels.
type Scalar = Callable[[tuple[int, ...]], int]
type Binary = Callable[[int, int], int]
_OPS: dict[type[ast.AST], Binary] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _lower(node: ast.expr) -> Scalar:
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, int) and 0 <= value <= 65535:
            return lambda _: value
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in ("frame", "state")
        and isinstance(node.slice, ast.Constant)
    ):
        index = node.slice.value
        if type(index) is int and 0 <= index < 4:
            index += 4 * (node.value.id == "state")
            return lambda frame: frame[index]
    if isinstance(node, ast.IfExp):
        test, yes, no = _lower(node.test), _lower(node.body), _lower(node.orelse)
        return lambda frame: yes(frame) if test(frame) else no(frame)
    if isinstance(node, ast.BinOp):
        op = _OPS[type(node.op)]
        left, right = _lower(node.left), _lower(node.right)
        return lambda frame: op(left(frame), right(frame))
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        cmp = _OPS[type(node.ops[0])]
        lhs, rhs = _lower(node.left), _lower(node.comparators[0])
        return lambda frame: cmp(lhs(frame), rhs(frame))
    raise ValueError("unsupported expression")


@dataclass(frozen=True)
class Policy:
    expressions: tuple[Scalar, ...]
    ops: int

    def step(self, frame: Frame, state: State) -> tuple[Action, State]:
        a, b, c, d, e, f, g = self.expressions
        inputs = frame + state
        speech, end, event = a(inputs), b(inputs), c(inputs)
        updated = (d(inputs), e(inputs), f(inputs), g(inputs))
        if any(type(x) is not int or not 0 <= x <= 65535 for x in updated):
            raise ValueError("invalid state")
        if (
            type(speech) is not bool
            or type(end) is not bool
            or type(event) is not int
            or not 0 <= event <= 2
        ):
            raise ValueError("invalid action")
        return (speech, end, event), updated


def screen(source: str) -> Policy:
    """One step(frame, state) returning speech, end, event and four state integers.

    At most 128 AST nodes including contexts/operators per invocation, even
    counting both branches. Addition/subtraction alone cannot grow a scalar
    beyond 128 * 65535 on generated input. No dynamic containers or recursion.
    """
    if (
        type(source) is not str
        or len(source) > MAX_CANDIDATE_BYTES
        or not re.fullmatch(r"[a-zA-Z0-9_ \t\r\n+\-<>=!,:()\[\]]+", source)
    ):
        raise ValueError("invalid source")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(fn := tree.body[0], ast.FunctionDef):
        raise ValueError("expected function")
    if (
        fn.name != "step"
        or fn.decorator_list
        or fn.type_params
        or fn.returns
        or fn.args.posonlyargs
        or fn.args.vararg
        or fn.args.kwarg
        or fn.args.kwonlyargs
        or fn.args.defaults
        or [a.arg for a in fn.args.args] != ["frame", "state"]
        or any(a.annotation for a in fn.args.args)
        or len(fn.body) != 1
        or not isinstance(ret := fn.body[0], ast.Return)
        or not isinstance(ret.value, ast.Tuple)
        or len(ret.value.elts) != 4
        or not isinstance(updated := ret.value.elts[3], ast.Tuple)
        or len(updated.elts) != 4
    ):
        raise ValueError("invalid signature")
    ops = sum(1 for _ in ast.walk(ret))
    if ops > MAX_OPS:
        raise ValueError("operation limit")
    return Policy(tuple(_lower(x) for x in (*ret.value.elts[:3], *updated.elts)), ops)


type Trace = tuple[tuple[Action, State], ...]
type Runner = Callable[[tuple[Frame, ...]], Trace]


class InvalidStep(ValueError):
    """A step left its output bounds. Keeps the trace completed before it."""

    def __init__(self, reason: str, trace: Trace) -> None:
        super().__init__(reason)
        self.trace = trace


def _run(policy: Policy, frames: tuple[Frame, ...]) -> Trace:
    # Immutable expression plan, fresh policy for every replay. Only primitive
    # current-frame and state values cross the boundary, never the iterator.
    step = Policy(policy.expressions, policy.ops).step
    state: State = (0, 0, 0, 0)
    trace: list[tuple[Action, State]] = []
    for frame in frames:
        try:
            action, state = step(frame, state)
        except ValueError as exc:
            raise InvalidStep(str(exc), tuple(trace)) from exc
        trace.append((action, state))
    return tuple(trace)


def prefix_invariant(run: Runner, frames: tuple[Frame, ...], original: Trace) -> bool:
    """Compare mutations directly with the trace used for scoring.

    Artificial suffixes leave the generator's domain, so a causal policy may
    leave its output bounds there. Only the unchanged prefix must be complete
    and identical. Bounds on real frames are enforced by the scored run.
    """
    n = len(frames)
    if len(original) != n or n < 6:
        return False
    for cut in (0, n // 3, n // 2, n - 3, n - 2):
        prefix = frames[: cut + 1]
        a, b, c, d = frames[cut + 1]
        for tail in (
            ((a + 1, b, c, d), *frames[cut + 2 :]),
            ((0, 0, 0, 20),) * (n - cut - 1),
            ((90, 150, 85, 0),) * (n - cut - 1),
        ):
            try:
                changed = run(prefix + tail)
                if len(changed) != n:
                    return False
            except InvalidStep as exc:
                changed = exc.trace
            if changed[: cut + 1] != original[: cut + 1]:
                return False
    return True


@dataclass(frozen=True)
class Metrics:
    p50_eot_latency_ms: int
    p95_eot_latency_ms: int
    false_interruption_rate: Fraction
    missed_turn_rate: Fraction
    vad_error: Fraction
    overlap_error: Fraction
    rtfx: Fraction
    turn_taking_loss: Fraction

    @property
    def quality_loss(self) -> Fraction:
        """Exclude operation cost from behavioral improvement."""
        return self.turn_taking_loss - Fraction(1, 10) / self.rtfx

    @property
    def niche(self) -> tuple[int, int]:
        return niche(self.p95_eot_latency_ms, self.false_interruption_rate)

    @property
    def feasible(self) -> bool:
        return (
            self.false_interruption_rate <= Fraction(8, 100)
            and self.missed_turn_rate <= Fraction(5, 100)
            and self.vad_error <= Fraction(1, 10)
            and self.overlap_error <= Fraction(1, 10)
        )


def niche(latency: int, interruptions: Fraction) -> tuple[int, int]:
    return (
        int(latency > 40) + int(latency > 80),
        int(interruptions > 0) + int(interruptions > Fraction(1, 25)),
    )


def score(
    task: Task, episodes: tuple[Episode, ...], traces: tuple[tuple[Action, ...], ...], ops: int
) -> Metrics:
    """Pool turns, using nearest rank ceil(q*N), no interpolation.

    One interruption per window with any premature or repeated pulse, divided
    by turns. First pulse at/after true end wins; an early pulse never matches.
    No such pulse by next turn (or episode end) = miss / turns and 200 ms
    latency, worse than the latest valid pulse (140 ms). An incomplete window
    without a true end or an empty denominator is invalid, never a free zero.
    VAD error is mismatches / frames. Overlap error is one minus macro F1 of
    barge and backchannel pulses, each F1 = 2 TP / (predicted + actual).
    rtfx is 128 frame credits / static operation count, not measured throughput.
    Loss sums lag (mean of the two quantiles / 200 ms plus both turn rates),
    VAD error, overlap error and 0.1 / rtfx. Specialist tasks double the
    corresponding error term (lag for endpointing). All three cohorts and
    pooled metrics require FIR <= 8%, misses <= 5%, both other errors <= 10%.
    At 24 turns this allows one interruption and one miss; pooled over 72
    the individual rate limits allow five and three respectively, but each
    cohort must still pass.
    """
    latencies: list[int] = []
    false = missed = 0
    rows: list[tuple[Action, Action]] = []
    for episode, trace in zip(episodes, traces, strict=True):
        if len(trace) != len(episode.frames):
            raise ValueError("length mismatch")
        rows.extend(zip(episode.labels, trace, strict=True))
        for start, end, stop in episode.windows:
            if not 0 <= start < end < stop <= len(trace) or not episode.labels[end][1]:
                raise ValueError("missing boundary")
            pulses = [i for i in range(start, stop) if trace[i][1]]
            false += int(len(pulses) > 1 or any(i < end for i in pulses))
            first = next((i for i in pulses if i >= end), None)
            missed += int(first is None)
            latencies.append(200 if first is None else FRAME_MS * (first - end))
    latencies.sort()
    n = len(latencies)
    if not n or not rows or not 1 <= ops <= MAX_OPS:
        raise ValueError("invalid sample")
    p50 = latencies[(50 * n - 1) // 100]
    p95 = latencies[(95 * n - 1) // 100]
    fir, mtr = Fraction(false, n), Fraction(missed, n)
    vad = Fraction(sum(a[0] != b[0] for a, b in rows), len(rows))

    def f1(event: int) -> Fraction:
        actual = sum(a[2] == event for a, _ in rows)
        predicted = sum(b[2] == event for _, b in rows)
        if not actual:
            raise ValueError("missing event class")
        return Fraction(2 * sum(a[2] == b[2] == event for a, b in rows), actual + predicted)

    overlap = 1 - (f1(1) + f1(2)) / 2
    lag = Fraction(p50 + p95, 400) + fir + mtr
    loss = (
        lag
        + vad
        + overlap
        + {
            "streaming_vad": vad,
            "eot_endpointing": lag,
            "bargein_backchannel": overlap,
            "joint_turn_policy": Fraction(0),
        }[task.family]
        + Fraction(ops, 10 * MAX_OPS)
    )
    return Metrics(p50, p95, fir, mtr, vad, overlap, Fraction(MAX_OPS, ops), loss)


@dataclass(frozen=True)
class Result:
    seeds: Seeds
    verdict: Literal["pass", "fail"] = "fail"
    improved: bool = False
    error: str = ""
    metrics: Metrics | None = None
    baseline: Metrics | None = None
    elapsed_ns: int | None = None
    frame_count: int = 0
    cohorts: tuple[Metrics, ...] = ()


def verify_candidate(
    task_id: str, source: str, *, allow_held_out: bool = False, replay_seeds: Seeds | None = None
) -> Result:
    """Invalid configuration raises; invalid candidates fail. Guest use only.

    Each of public, jittered public and fresh OOD must pass independently.
    Improvement means strictly lower pooled quality loss than the same-seed baseline.
    Timing covers the three scored traces only and never decides anything.
    """
    task = load_task(task_id, allow_held_out=allow_held_out)
    seeds = (secrets.randbits(63), secrets.randbits(63)) if replay_seeds is None else replay_seeds
    if type(seeds) is not tuple or len(seeds) != 2 or _seed(seeds[0]) == _seed(seeds[1]):
        raise ValueError("invalid replay seeds")
    try:
        policy = screen(source)
    except (ValueError, KeyError, SyntaxError, RecursionError, Warning, OverflowError, MemoryError):
        return Result(seeds, error="invalid_source")
    public = generate_episode(task_id, allow_held_out=allow_held_out)
    episodes = (
        public,
        perturb(public, seeds[0]),
        generate_episode(task_id, seeds[1], ood=True, allow_held_out=allow_held_out),
    )
    try:
        start = time.perf_counter_ns()
        traces = tuple(_run(policy, e.frames) for e in episodes)
        elapsed = time.perf_counter_ns() - start
        for episode, original in zip(episodes, traces, strict=True):
            if not prefix_invariant(lambda frames: _run(policy, frames), episode.frames, original):
                return Result(seeds, error="causality_violation")
    except ValueError:
        return Result(seeds, error="invalid_action")
    base = screen(BASELINES[task.family])
    baseline = score(
        task, episodes, tuple(tuple(a for a, _ in _run(base, e.frames)) for e in episodes), base.ops
    )
    actions = tuple(tuple(a for a, _ in trace) for trace in traces)
    metrics = score(task, episodes, actions, policy.ops)
    cohorts = tuple(
        score(task, (e,), (t,), policy.ops) for e, t in zip(episodes, actions, strict=True)
    )
    feasible = metrics.feasible and all(m.feasible for m in cohorts)
    return Result(
        seeds,
        "pass" if feasible else "fail",
        feasible and metrics.quality_loss < baseline.quality_loss,
        "" if feasible else "quality_gate",
        metrics,
        baseline,
        elapsed,
        sum(map(len, traces)),
        cohorts,
    )


class AsrTurnTakingPackError(ValueError):
    """The checked-in pack differs from its code-pinned lock."""


def read_pack_file(path: Path, max_bytes: int = MAX_PACK_FILE_BYTES) -> bytes:
    """Read one bounded regular file. Refuse a final symlink and never block on a FIFO."""
    if type(max_bytes) is not int or not 0 <= max_bytes <= MAX_PACK_FILE_BYTES:
        raise AsrTurnTakingPackError("invalid file size limit")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise AsrTurnTakingPackError(f"not a regular file: {path.name}")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(max_bytes + 1)
        finally:
            os.close(fd)
    except OSError as exc:
        raise AsrTurnTakingPackError(f"cannot read {path.name}") from exc
    if len(data) > max_bytes:
        raise AsrTurnTakingPackError(f"{path.name} exceeds {max_bytes} bytes")
    return data


def directory_names(directory: Path, limit: int) -> set[str]:
    """Return at most ``limit + 1`` names, so an excess entry breaks exact comparison."""
    try:
        with os.scandir(directory) as entries:
            return {entry.name for entry in islice(entries, limit + 1)}
    except OSError as exc:
        raise AsrTurnTakingPackError(f"cannot list {directory.name}") from exc


def validate_replay_seeds(seeds: Seeds) -> Seeds:
    """Validate a deterministic (jitter, ood) pair of distinct 63-bit seeds."""
    if type(seeds) is not tuple or len(seeds) != 2 or _seed(seeds[0]) == _seed(seeds[1]):
        raise ValueError("invalid replay seeds")
    return seeds


def format_niche_descriptor(coords: tuple[int, int]) -> str:
    """Render a stable MAP-Elites niche label from ``(latency_bin, fir_bin)``."""
    lat_bin, fir_bin = coords
    if not (0 <= lat_bin <= 2 and 0 <= fir_bin <= 2):
        raise ValueError("niche coordinates out of range")
    return f"latency_{_NICHE_LATENCY_LABELS[lat_bin]}__fir_{_NICHE_FIR_LABELS[fir_bin]}"


def format_rejected_json(
    task: Task,
    *,
    error: str,
    reason: str = "",
    candidate_sha256: str = "",
    seeds: Seeds | None = None,
) -> dict[str, object]:
    """Build a fail-closed single-line FleetRunner rejection payload."""
    payload: dict[str, object] = {
        "candidate_sha256": candidate_sha256,
        "canonical_task_id": task.canonical_id,
        "causality_checked": False,
        "causality_passed": False,
        "error": error,
        "family": task.family,
        "frame_count": 0,
        "improved": False,
        "never_train": task.never_train,
        "ok": False,
        "seeds": list(seeds) if seeds is not None else [],
        "task_id": task.task_id,
        "verdict": "fail",
    }
    if reason:
        payload["reason"] = reason
    return payload


def _exact_metrics_dict(row: Metrics) -> dict[str, object]:
    return {
        "false_interruption_rate": str(row.false_interruption_rate),
        "missed_turn_rate": str(row.missed_turn_rate),
        "niche": list(row.niche),
        "overlap_error": str(row.overlap_error),
        "p50_eot_latency_ms": row.p50_eot_latency_ms,
        "p95_eot_latency_ms": row.p95_eot_latency_ms,
        "quality_loss": str(row.quality_loss),
        "rtfx": str(row.rtfx),
        "turn_taking_loss": str(row.turn_taking_loss),
        "vad_error": str(row.vad_error),
    }


def format_fleet_stdout(task: Task, source: str, result: Result) -> dict[str, object]:
    """Build a FleetRunner ``json_stdout`` payload with Pareto metrics and niche descriptor."""
    digest = hashlib.sha256(source.encode("ascii")).hexdigest()
    causality_checked = result.error in ("", "causality_violation", "quality_gate")
    causality_passed = result.error in ("", "quality_gate")
    payload: dict[str, object] = {
        "candidate_sha256": digest,
        "canonical_task_id": task.canonical_id,
        "causality_checked": causality_checked,
        "causality_passed": causality_passed,
        "error": result.error,
        "family": task.family,
        "frame_count": result.frame_count,
        "improved": result.improved,
        "never_train": task.never_train,
        "ok": result.verdict == "pass",
        "seeds": [result.seeds[0], result.seeds[1]],
        "task_id": task.task_id,
        "verdict": result.verdict,
    }
    if result.verdict == "pass" and result.metrics is not None and result.baseline is not None:
        m = result.metrics
        b = result.baseline
        lat_bin, fir_bin = m.niche
        payload.update(
            {
                "baseline_quality_loss": float(b.quality_loss),
                "baseline_turn_taking_loss": float(b.turn_taking_loss),
                "exact_metrics": _exact_metrics_dict(m),
                "false_interruption_rate": float(m.false_interruption_rate),
                "missed_turn_rate": float(m.missed_turn_rate),
                "niche": format_niche_descriptor(m.niche),
                "niche_coords": [lat_bin, fir_bin],
                "niche_fir_bin": fir_bin,
                "niche_latency_bin": lat_bin,
                "overlap_error": float(m.overlap_error),
                "p50_eot_latency_ms": m.p50_eot_latency_ms,
                "p95_eot_latency_ms": m.p95_eot_latency_ms,
                "quality_loss": float(m.quality_loss),
                "rtfx": float(m.rtfx),
                "turn_taking_loss": float(m.turn_taking_loss),
                "vad_error": float(m.vad_error),
            }
        )
    elif result.metrics is not None:
        payload["failed_metrics"] = _exact_metrics_dict(result.metrics)
    return payload


def baseline_metric_for_task(
    task_id: str = DEFAULT_TASK_ID,
    *,
    replay_seeds: Seeds = DEFAULT_REPLAY_SEEDS,
    allow_held_out: bool = False,
) -> float:
    """Measure the deterministic baseline ``turn_taking_loss`` for one task and seed pair."""
    task = load_task(task_id, allow_held_out=allow_held_out)
    validated_seeds = validate_replay_seeds(replay_seeds)
    result = verify_candidate(
        task.task_id,
        BASELINES[task.family],
        allow_held_out=allow_held_out,
        replay_seeds=validated_seeds,
    )
    if result.verdict != "pass" or result.metrics is None:
        raise ValueError(f"baseline failed verification for {task.task_id}: {result.error}")
    return float(result.metrics.turn_taking_loss)


def _check_problem_inputs(
    base_sha: str,
    repo_url: str,
    patch_paths: Sequence[str] | None,
    timeout_seconds: int,
    include_baseline_metric: bool,
) -> None:
    """Refuse malformed spec inputs before measuring a baseline or relying on coercion."""
    if type(base_sha) is not str or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", base_sha):
        raise ValueError("base_sha must be a full lowercase hex commit SHA")
    if (
        type(repo_url) is not str
        or not 1 <= len(repo_url) <= MAX_REPO_URL_CHARS
        or "\0" in repo_url
        or any("\ud800" <= char <= "\udfff" for char in repo_url)
    ):
        raise ValueError("invalid repo_url")
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= MAX_TIMEOUT_SECONDS:
        raise ValueError(f"timeout_seconds must be an int in [1, {MAX_TIMEOUT_SECONDS}]")
    if type(include_baseline_metric) is not bool:
        raise ValueError("include_baseline_metric must be bool")
    if patch_paths is None:
        return
    # A bare string is a Sequence[str] too and would become one path per character.
    if type(patch_paths) not in (tuple, list):
        raise ValueError("patch_paths must be a tuple or list")
    if not 1 <= len(patch_paths) <= MAX_PATCH_PATHS:
        raise ValueError(f"patch_paths must be non-empty with at most {MAX_PATCH_PATHS} entries")
    if any(
        type(path) is not str or not 1 <= len(path) <= MAX_PATH_CHARS or not path.isprintable()
        for path in patch_paths
    ):
        raise ValueError("invalid patch_paths entry")


def build_asr_turn_taking_problem(
    *,
    task_id: str = DEFAULT_TASK_ID,
    base_sha: str = "0" * 40,
    repo_url: str = DEFAULT_REPO_URL,
    replay_seeds: Seeds = DEFAULT_REPLAY_SEEDS,
    patch_paths: Sequence[str] | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    include_baseline_metric: bool = True,
) -> ProblemSpec:
    """Build a FleetRunner-compatible ``ProblemSpec`` for ``asr-turn-taking-pack-v1``.

    Held-out tasks are rejected fail-closed so training specs can never target
    the sealed evaluation split.
    """
    _check_problem_inputs(base_sha, repo_url, patch_paths, timeout_seconds, include_baseline_metric)
    task = load_task(task_id, allow_held_out=False)
    validated_seeds = validate_replay_seeds(replay_seeds)
    task_target = target_path_for_family(task.family)
    allowed = (task_target,) if patch_paths is None else tuple(patch_paths)
    frozen = frozen_paths_for_family(task.family)
    baseline = (
        baseline_metric_for_task(task.task_id, replay_seeds=validated_seeds)
        if include_baseline_metric
        else None
    )
    return ProblemSpec(
        problem_id=problem_id_for_task(task),
        title=f"Guardian Angel streaming turn-taking ({task.task_id})",
        description=(
            f"Minimize turn_taking_loss of a causal streaming step(frame, state) policy in "
            f"{task_target} across public, jitter, and OOD cohorts while satisfying hard "
            "quality gates (FIR <= 8%, MTR <= 5%, VAD error <= 10%, overlap error <= 10%), "
            "AST/size bounds, and strict prefix-invariance causality."
        ),
        repo_url=repo_url,
        base_sha=base_sha,
        allowed_paths=allowed,
        frozen_paths=frozen,
        verifier=VerifierSpec(
            command=(
                "python3",
                "-B",
                "problems/asr-turn-taking-pack-v1/bench.py",
                "--task",
                task.task_id,
                "--replay-seeds",
                str(validated_seeds[0]),
                str(validated_seeds[1]),
            ),
            timeout_seconds=timeout_seconds,
            metric_key=DEFAULT_METRIC_KEY,
            direction=MetricDirection.MINIMIZE,
            parse_mode="json_stdout",
        ),
        baseline_metric=baseline,
        tags=(
            PACK_ID,
            "asr-turn-taking",
            task.family,
            f"task:{task.task_id}",
            "causal-prefix-invariant",
            "cpu_firecracker",
        ),
    )


def validate_candidate_patch(
    patch_diff: str, *, problem: ProblemSpec | None = None
) -> PatchGuardResult:
    """Check that a candidate diff touches only the editable streaming policy."""
    if type(patch_diff) is not str:
        return PatchGuardResult(False, (), "patch must be a string")
    # Characters never outnumber UTF-8 bytes, so this refuses before encoding a copy.
    if len(patch_diff) > MAX_PATCH_BYTES:
        return PatchGuardResult(False, (), OVERSIZED_PATCH)
    if problem is not None and type(problem) is not ProblemSpec:
        return PatchGuardResult(False, (), "invalid problem")
    spec = build_asr_turn_taking_problem() if problem is None else problem
    return inspect_unified_diff(
        patch_diff, spec.allowed_paths, spec.frozen_paths, max_bytes=MAX_PATCH_BYTES
    )


def render_asr_turn_taking_lock() -> str:
    """Render the canonical ``problems/asr-turn-taking-pack-v1/lock.json`` text."""
    spec = build_asr_turn_taking_problem().model_dump(mode="json")
    train_specs = [
        build_asr_turn_taking_problem(
            task_id=task.task_id,
            include_baseline_metric=False,
        ).model_dump(mode="json")
        for task in load_tasks("train")
    ]
    lock = {
        "file_sha256": FILE_SHA256,
        "kind": "swarmlab.asr_turn_taking_lock.v1",
        "pack_id": PACK_ID,
        "pack_version": 1,
        "spec_sha256": canonical_sha256(["swarmlab:asr-turn-taking-spec:v1", spec]),
        "train_specs_sha256": canonical_sha256(
            ["swarmlab:asr-turn-taking-train-specs:v1", train_specs]
        ),
    }
    return json.dumps(lock, indent=2, sort_keys=True) + "\n"


def verify_asr_turn_taking_pack(pack_dir: Path, lock_path: Path) -> None:
    """Verify fail-closed that ``problems/asr-turn-taking-pack-v1`` matches its lock."""
    lock = render_asr_turn_taking_lock().encode("utf-8")
    expected = {**FILE_SHA256, "lock.json": hashlib.sha256(lock).hexdigest()}
    if pack_dir.is_symlink() or not pack_dir.is_dir() or lock_path != pack_dir / "lock.json":
        raise AsrTurnTakingPackError("pack is not a real directory with its own lock.json")
    if directory_names(pack_dir, len(expected)) != set(expected):
        raise AsrTurnTakingPackError(f"{PACK_ID} must contain exactly {sorted(expected)}")
    for name, digest in expected.items():
        if hashlib.sha256(read_pack_file(pack_dir / name)).hexdigest() != digest:
            raise AsrTurnTakingPackError(f"{name} differs from its pinned digest")
