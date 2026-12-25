"""Synthetic policy controls, hostile submissions and verifier fault injection."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest

from swarmlab.adapters import asr_turn_taking_pack as pack

TASK = "train_streaming_vad_0"
SEEDS = (12, 34)
REFERENCE = pack.REFERENCES["streaming_vad"]
BASELINE = pack.BASELINES["streaming_vad"]
CLI = Path(__file__).resolve().parents[1] / "scripts" / "verify_asr_turn_taking.py"


def test_split_and_firewall() -> None:
    train = pack.load_tasks()
    held = pack.load_tasks("held_out", allow_held_out=True)
    assert train + held == pack.load_tasks(None, allow_held_out=True)
    assert len({t.canonical_id for t in train + held}) == 24
    assert len({s for t in train + held for s in t.speakers}) == 48
    for group in (train, held):
        assert Counter(t.family for t in group) == dict.fromkeys(pack.FAMILIES, 3)
        assert all(t.never_train == (group is held) for t in group)
    for wrong in (False, 1, "true", None, [1]):
        flag = cast(bool, wrong)
        for split in ("held_out", None):
            with pytest.raises(ValueError):
                pack.load_tasks(split, allow_held_out=flag)
        for name in (held[0].task_id, held[0].canonical_id):
            with pytest.raises(ValueError):
                pack.generate_episode(name, allow_held_out=flag)
            with pytest.raises(ValueError):
                pack.verify_candidate(name, REFERENCE, allow_held_out=flag)
    with pytest.raises(ValueError):
        pack.load_task(TASK, allow_held_out=cast(bool, 1))
    with pytest.raises(ValueError):
        pack.load_task("other:" + TASK, allow_held_out=True)
    with pytest.raises(ValueError):
        pack.load_tasks(cast(pack.Split, "invalid"))


@pytest.mark.parametrize("task", pack.load_tasks(None, allow_held_out=True))
def test_controls(task: pack.Task) -> None:
    def check(source: str) -> pack.Result:
        return pack.verify_candidate(
            task.canonical_id, source, allow_held_out=task.never_train, replay_seeds=SEEDS
        )

    source = pack.REFERENCES[task.family]
    base = check(pack.BASELINES[task.family])
    ref = check(source)
    compact = source.replace("== 60", "== 100")
    short = check(compact)
    episode = pack.generate_episode(task.task_id, allow_held_out=task.never_train)
    assert pack._run(pack.screen(compact), episode.frames) == pack._run(
        pack.screen(pack.BASELINES[task.family]), episode.frames
    )
    aggressive = check(pack.control(task.family, delay_ms=20))
    assert short.verdict == aggressive.verdict == "pass"
    assert short.metrics and base.metrics and ref.metrics and aggressive.metrics
    assert short.metrics.quality_loss == base.metrics.quality_loss and not short.improved
    assert short.metrics.turn_taking_loss < base.metrics.turn_taking_loss
    gap = Fraction(2 if task.family == "eot_endpointing" else 1, 5)
    assert aggressive.improved and ref.metrics.quality_loss - aggressive.metrics.quality_loss == gap
    assert base.metrics.quality_loss - ref.metrics.quality_loss == gap
    assert base.verdict == ref.verdict == "pass"
    assert not base.improved and ref.improved
    assert base.metrics == base.baseline == ref.baseline
    assert base.metrics and ref.metrics
    assert base.metrics.p50_eot_latency_ms == base.metrics.p95_eot_latency_ms == 80
    assert ref.metrics.p50_eot_latency_ms == ref.metrics.p95_eot_latency_ms == 40
    assert ref.metrics.rtfx > base.metrics.rtfx
    assert base.metrics.turn_taking_loss - ref.metrics.turn_taking_loss > Fraction(1, 5)
    assert check(source.replace("frame[2] > 40", "False")).error == "quality_gate"
    assert check(source.replace("frame[3] == 60", "True")).error == "quality_gate"


def test_stateless_thresholds_and_cross_family_transfer() -> None:
    # Exact paired pauses: even a perfect stateless classifier on all other
    # outputs cannot both pulse at a true end and avoid a premature pulse.
    for task in pack.load_tasks(None, allow_held_out=True):
        for seed in range(12):
            episode = pack.generate_episode(
                task.task_id, seed, allow_held_out=task.never_train, ood=bool(seed % 2)
            )
            for start, end, stop in episode.windows:
                first = episode.labels.index((False, False, 0), start, end)
                assert episode.frames[first : first + stop - end] == episode.frames[end:stop]
            for threshold in range(20, 161, 20):
                trace = tuple(
                    (speech, frame[3] == threshold, event)
                    for frame, (speech, _, event) in zip(
                        episode.frames, episode.labels, strict=True
                    )
                )
                assert not pack.score(task, (episode,), (trace,), 1).feasible
    for family, source in pack.REFERENCES.items():
        # Cross the event-disambiguation boundary within each noise regime.
        other = pack.FAMILIES[3 - pack.FAMILIES.index(family)]
        assert (
            pack.verify_candidate(f"train_{other}_0", source, replay_seeds=SEEDS).verdict == "fail"
        )


def test_run_lengths_event_placement_and_shuffled_counts() -> None:
    # Read emitted labels, not the random draws. Check both support endpoints
    # for ordinary and terminal runs, and every eligible event position.
    for task in pack.load_tasks(None, allow_held_out=True):
        orders: set[tuple[int, ...]] = set()
        positions: set[tuple[int, int]] = set()
        lengths: dict[bool, set[int]] = {False: set(), True: set()}
        for seed in range(12):
            episode = pack.generate_episode(
                task.task_id, seed, allow_held_out=task.never_train, ood=bool(seed % 2)
            )
            order: list[int] = []
            for start, end, stop in episode.windows:
                run = start
                pauses = 0
                event_at = None
                for i in range(start, stop):
                    if episode.labels[i][2]:
                        event_at = pauses
                    if not episode.labels[i][0] and episode.frames[i][3] == 20:
                        lengths[i == end].add(i - run - task.variant - 3 * (seed % 2))
                        pauses += 1
                        run = i + stop - end
                if event_at is not None:
                    positions.add((pauses, event_at))
                order.append(pauses)
            assert Counter(order) == {2: 8, 3: 8, 4: 8}
            orders.add(tuple(order))
        assert len(orders) == 12
        assert positions == {(n, i) for n in range(2, 5) for i in range(n)}
        assert lengths[True] == lengths[False] == {4, 5, 6, 7}


@pytest.mark.parametrize("feature", ["last", "third_minus_last", "peak_minus_last"])
def test_best_last_pitch_limit_fails_per_task_and_cohort(feature: str) -> None:
    # Even an oracle choosing a different cutoff in every episode needs at
    # least 23/24 terminal hits. The tightest lower/upper half-lines meeting
    # that constraint must already cause interruptions in at least two turns.
    for task in pack.load_tasks(None, allow_held_out=True):
        public = pack.generate_episode(task.task_id, allow_held_out=task.never_train)
        fresh = pack.generate_episode(
            task.task_id, SEEDS[1], ood=True, allow_held_out=task.never_train
        )
        for episode in (public, pack.perturb(public, SEEDS[0]), fresh):
            ends: list[int] = []
            hesitations: list[list[int]] = []
            for start, end, stop in episode.windows:
                run = start
                hesitations.append([])
                for i in range(start, end + 1):
                    if episode.labels[i][0] or episode.frames[i][3] != 20:
                        continue
                    last = episode.frames[i - 1][1]
                    value = last
                    if feature == "third_minus_last":
                        value = episode.frames[i - 3][1] - last
                    elif feature == "peak_minus_last":
                        value = max(f[1] for f in episode.frames[run:i]) - last
                    assert (episode.frames[i - 2][1] - last > 12) == (i == end)
                    (ends if i == end else hesitations[-1]).append(value)
                    run = i + stop - end
            ends.sort()
            assert len(ends) == 24
            assert sum(min(pitches) <= ends[-2] for pitches in hesitations) >= 2
            assert sum(max(pitches) >= ends[1] for pitches in hesitations) >= 2


@pytest.mark.parametrize("family", pack.FAMILIES)
def test_noise_selected_absolute_pitch_policy(family: str) -> None:
    task = pack.load_task(f"train_{family}_0")
    low = 80 + task.speakers[0]
    noise = "frame[0] > 19" if family in ("streaming_vad", "joint_turn_policy") else "frame[1] > 13"
    policy = pack.REFERENCES[family].replace(
        "state[1] - state[0] > 12", f"state[0] < ({low + 35} if {noise} else {low})"
    )
    result = pack.verify_candidate(task.task_id, policy, replay_seeds=SEEDS)
    assert result.error == "quality_gate" and not result.improved
    assert len(result.cohorts) == 3 and all(not m.feasible for m in result.cohorts)


@pytest.mark.parametrize("family", pack.FAMILIES)
def test_pause_parity_cannot_replace_pitch_memory(family: str) -> None:
    # Flip once per pause, on its third frame. Use correct auxiliary
    # classifiers so only the endpoint rule can cause a rejection.
    channel = 0 if family in ("streaming_vad", "joint_turn_policy") else 1
    event = (
        "(1 if frame[0] > 65 else 2) if frame[2] > 40 else 0"
        if family in ("bargein_backchannel", "joint_turn_policy")
        else "1 if frame[2] > 70 else (2 if frame[2] > 40 else 0)"
    )
    parity = f"""def step(frame, state):
    return (frame[{channel}] > 40, state[0] == 1 if frame[3] == 60 else False,
            {event}, (1 - state[0] if frame[3] == 60 else state[0], 0, 0, 0))
"""
    result = pack.verify_candidate(f"train_{family}_0", parity, replay_seeds=SEEDS)
    assert result.error == "quality_gate" and not result.improved
    for m in result.cohorts:
        assert m.vad_error == m.overlap_error == 0
        assert m.false_interruption_rate > Fraction(8, 100)


def test_parser_stack_overflow_fails_closed(tmp_path: Path) -> None:
    source = (
        "def step(frame,state): return (" + "(0," * 198 + "1" + ")" * 198 + ",True,0,(0,0,0,0))"
    )
    result = pack.verify_candidate(TASK, source, replay_seeds=SEEDS)
    assert result.error == "invalid_source" and result.verdict == "fail"
    candidate = tmp_path / "nested.py"
    candidate.write_text(source)
    candidate.chmod(0o644)
    output = tmp_path / "out"
    child = cli("--task", TASK, "--candidate", str(candidate), "--out-dir", str(output))
    assert child.returncode == 1 and not child.stderr and not child.stdout
    report = json.loads((output / "report.json").read_bytes())
    assert report["error"] == "invalid_source" and report["verdict"] == "fail"


def test_seeds_and_replay() -> None:
    with patch.object(pack.secrets, "randbits", side_effect=[1, 2, 3, 4]):
        a, b = (pack.verify_candidate(TASK, REFERENCE) for _ in range(2))
    assert a.seeds == (1, 2) and b.seeds == (3, 4)
    with patch.object(pack.time, "perf_counter_ns", side_effect=[0, 10**20]):
        replay = pack.verify_candidate(TASK, REFERENCE, replay_seeds=a.seeds)
    assert replace(a, elapsed_ns=10**20) == replay
    for bad in ((1,), (True, 3), (1, 1), (1, -1), (0, 2**63), [1, 2]):
        with pytest.raises(ValueError):
            pack.verify_candidate(TASK, REFERENCE, replay_seeds=cast(pack.Seeds, bad))


def test_label_preserving_jitter_and_ood_defeat_lookup() -> None:
    public = pack.generate_episode(TASK)
    jitter = pack.perturb(public, SEEDS[0])
    fresh = pack.generate_episode(TASK, SEEDS[1], ood=True)
    assert public == pack.generate_episode(TASK)
    assert jitter == pack.perturb(public, SEEDS[0])
    assert jitter.labels == public.labels and jitter.windows == public.windows
    for x, y in zip(jitter.frames, public.frames, strict=True):
        assert x != y and x[3] == y[3] and max(abs(i - j) for i, j in zip(x, y, strict=True)) == 1
    assert fresh.windows != public.windows and fresh.labels != public.labels
    # Two compact exception tables over holes in the public barge flux band.
    # Both almost pass: pooling would conceal the failure in one cohort.
    keys = {f[2] for f, a in zip(public.frames, public.labels, strict=True) if a[2] == 1}
    assert keys.isdisjoint({81, 82, 90})
    generate = pack.generate_episode
    for key, other, failed in ((90, 82, 1), (81, 82, 2)):
        memo = REFERENCE.replace(
            "1 if frame[2]",
            f"2 if frame[2] == {key} else 2 if frame[2] == {other} else 1 if frame[2]",
        )
        result = pack.verify_candidate(TASK, memo, replay_seeds=SEEDS)
        assert result.metrics and result.baseline and result.metrics.feasible
        assert result.metrics.quality_loss < result.baseline.quality_loss
        assert [i for i, m in enumerate(result.cohorts) if not m.feasible] == [failed]
        assert result.error == "quality_gate" and not result.improved
        remove = (
            patch.object(pack, "perturb", return_value=public)
            if failed == 1
            else patch.object(pack, "generate_episode", return_value=public)
        )
        with remove:
            assert pack.verify_candidate(TASK, memo, replay_seeds=SEEDS).verdict == "pass"
    with patch.object(pack, "generate_episode", wraps=generate) as observed:
        pack.verify_candidate(TASK, REFERENCE, replay_seeds=SEEDS)
    observed.assert_any_call(TASK, 34, ood=True, allow_held_out=False)


@pytest.mark.parametrize(
    "source",
    [
        "frame[4]",
        "state[4]",
        "state[True]",
        "frame",
        "next(frames)",
        "step.__globals__",
        "(x for x in frame)",
        "g.gi_frame.f_back",
        "globals()",
        "open(0)",
        "step(frame,state)",
        "[0]*65535",
        "65536",
        "2**999",
        "0 if True else hidden",
        "1+" * 500 + "0",
        "(" * 500 + "0" + ")" * 500,
    ],
)
def test_reject_unsafe(source: str) -> None:
    invalid = f"def step(frame, state): return ({source},False,0,(0,0,0,0))"
    assert pack.verify_candidate(TASK, invalid, replay_seeds=SEEDS).error == "invalid_source"


def test_size_and_action_bounds() -> None:
    assert pack.screen(REFERENCE.ljust(pack.MAX_CANDIDATE_BYTES))
    for source in (
        "def step(frame,state):\n while True: pass",
        "import os\n" + REFERENCE,
        REFERENCE.replace("state):", "state=[]):"),
        REFERENCE.ljust(pack.MAX_CANDIDATE_BYTES + 1),
    ):
        assert pack.verify_candidate(TASK, source, replay_seeds=SEEDS).error == "invalid_source"
    for output in ("1,False,0", "True,0,1", "True,True,True", "False,False,3"):
        assert (
            pack.verify_candidate(
                TASK, f"def step(frame,state): return ({output},(0,0,0,0))", replay_seeds=SEEDS
            ).error
            == "invalid_action"
        )
    for state in ("True,0,0,0", "0,0,0 - 1,0", "0,0,0,65535 + 1", "0,0,0,state[3]+65535"):
        assert (
            pack.verify_candidate(
                TASK, f"def step(frame,state): return (True,False,0,({state}))", replay_seeds=SEEDS
            ).error
            == "invalid_action"
        )
    for state in ("0,0,0", "0,0,0,0,0"):
        assert (
            pack.verify_candidate(
                TASK, f"def step(frame,state): return (True,False,0,({state}))", replay_seeds=SEEDS
            ).error
            == "invalid_source"
        )
    policy = pack.screen(
        "def step(frame,state): return (True,False,0,(65535,state[0],state[1],state[2]))"
    )
    frames = pack.generate_episode(TASK).frames[:5]
    for _ in range(2):
        trace = pack._run(policy, frames)
        assert trace[0][1] == (65535, 0, 0, 0) and trace[-1][1] == (65535,) * 4


@pytest.mark.parametrize("cohort", [0, 1, 2])
@pytest.mark.parametrize("state_only", [False, True])
def test_runner_lookahead_fault_at_last_possible_cut(cohort: int, state_only: bool) -> None:
    good = pack._run
    public = pack.generate_episode(TASK)
    target = (public, pack.perturb(public, 12), pack.generate_episode(TASK, 34, ood=True))[cohort]

    def cheat(policy: pack.Policy, frames: tuple[pack.Frame, ...]) -> pack.Trace:
        trace = good(policy, frames)
        if frames[0] != target.frames[0]:
            return trace
        action, state = trace[-2]
        future = frames[-1][0]
        leak: tuple[pack.Action, pack.State] = (
            (action, (future, 0, 0, 0)) if state_only else ((bool(future % 2), False, 0), state)
        )
        return (*trace[:-2], leak, trace[-1])

    with patch.object(pack, "_run", cheat):
        result = pack.verify_candidate(TASK, REFERENCE, replay_seeds=SEEDS)
    assert (
        result.error == "causality_violation" and result.verdict == "fail" and not result.improved
    )


@pytest.mark.parametrize("task", pack.load_tasks(None, allow_held_out=True))
@pytest.mark.parametrize(
    "unused",
    [
        "frame[0] - 1",
        # Generated events are never adjacent; a repeated artificial one overflows.
        "0 if frame[2] < 40 else state[2] + 32768",
    ],
)
def test_causal_unused_state_passes_prefix_probes(task: pack.Task, unused: str) -> None:
    def check(source: str) -> pack.Result:
        return pack.verify_candidate(
            task.task_id, source, allow_held_out=task.never_train, replay_seeds=(1, 2)
        )

    reference = pack.REFERENCES[task.family]
    source = reference.replace(", 0, 0))", f", {unused}, 0))")
    assert source != reference
    result = check(source)
    assert (result.verdict, result.error) == ("pass", "") and result.improved
    clean = check(reference)
    assert result.metrics and clean.metrics
    assert result.metrics.quality_loss == clean.metrics.quality_loss


def test_invalid_suffix_never_hides_a_changed_prefix() -> None:
    frames = pack.generate_episode(TASK).frames
    policy = pack.screen(REFERENCE)
    original = pack._run(policy, frames)

    def failing(*, short: bool = False, leak: bool = False) -> pack.Runner:
        def run(changed: tuple[pack.Frame, ...]) -> pack.Trace:
            size = next(i for i, (x, y) in enumerate(zip(frames, changed, strict=True)) if x != y)
            trace = pack._run(policy, changed)[: size - int(short)]
            if leak:
                trace = (*trace[:-1], (trace[-1][0], (changed[size][0], 0, 0, 0)))
            raise pack.InvalidStep("invalid state", trace)

        return run

    assert pack.prefix_invariant(failing(), frames, original)
    assert not pack.prefix_invariant(failing(short=True), frames, original)
    assert not pack.prefix_invariant(failing(leak=True), frames, original)


def test_latency_early_duplicate_and_missed() -> None:
    episode = pack.generate_episode(TASK)
    task = pack.load_task(TASK)

    def score(delays: list[int | None], extra: int | None = None) -> pack.Metrics:
        pulses = {
            end + d for (_, end, _), d in zip(episode.windows, delays, strict=True) if d is not None
        }
        if extra is not None:
            pulses.add(episode.windows[0][1] + extra)
        trace = tuple((a, i in pulses, c) for i, (a, _, c) in enumerate(episode.labels))
        return pack.score(task, (episode,), (trace,), 1)

    control = score([0] * 12 + [1] * 11 + [None])
    assert control.p50_eot_latency_ms == 0 and control.p95_eot_latency_ms == 20
    assert control.missed_turn_rate == Fraction(1, 24) and control.feasible
    assert score([0] * 22 + [None] * 2).p95_eot_latency_ms == 200
    for extra in (-1, 1):
        duplicate = score([0] * 24, extra)
        assert (
            duplicate.false_interruption_rate == Fraction(1, 24) and not duplicate.missed_turn_rate
        )
    early = score([-1] * 24)
    assert early.missed_turn_rate == early.false_interruption_rate == 1
    assert early.p50_eot_latency_ms == early.p95_eot_latency_ms == 200
    assert not early.feasible
    with pytest.raises(ValueError):
        pack.score(task, (), (), 1)
    with pytest.raises(ValueError):
        pack.score(task, (replace(episode, windows=((0, 2, 2),)),), (episode.labels,), 1)


def test_exact_limits_and_niches() -> None:
    edge = pack.Metrics(
        0,
        0,
        Fraction(8, 100),
        Fraction(5, 100),
        Fraction(1, 10),
        Fraction(1, 10),
        Fraction(1),
        Fraction(0),
    )
    assert edge.feasible
    for field in ("false_interruption_rate", "missed_turn_rate", "vad_error", "overlap_error"):
        assert not replace(edge, **{field: getattr(edge, field) + Fraction(1, 10**20)}).feasible
    assert {pack.niche(t, Fraction(i, 100)) for t in (40, 80, 100) for i in (0, 4, 8)} == {
        (x, y) for x in range(3) for y in range(3)
    }
    assert pack.niche(41, Fraction(1, 100)) == (1, 1)
    assert pack.niche(81, Fraction(41, 1000)) == (2, 2)


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd="/",
        env={"PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


def test_cli_replay_and_publication(tmp_path: Path) -> None:
    help_result = cli("--help")
    assert help_result.returncode == 0 and "not a sandbox" in help_result.stdout
    assert "staging directory" in help_result.stdout and "runner self-check" in help_result.stdout
    source = tmp_path / "step.py"
    source.write_text(REFERENCE)
    source.chmod(0o644)
    args = ("--candidate", str(source), "--task", TASK, "--replay-seeds", "12", "34", "--out-dir")
    target = tmp_path / "report"
    first = cli(*args, str(target))
    assert first.returncode == 0 and "measured_ns=" in first.stderr
    assert target.stat().st_mode & 0o777 == 0o700
    raw = (target / "report.json").read_bytes()
    report = json.loads(raw)
    assert (
        report["improved"]
        and report["seeds"] == list(SEEDS)
        and report["metrics"]["rtfx"] == "128/99"
    )
    assert "not a sandbox" in report["notice"] and "elapsed_ns" not in report
    assert "no submission can trigger" in report["notice"]
    assert report["metrics"]["quality_loss"] == "1/5"
    assert cli(*args, str(target)).returncode == 4
    assert (target / "report.json").read_bytes() == raw
    second = tmp_path / "second"
    assert cli(*args, str(second)).returncode == 0
    assert (second / "report.json").read_bytes() == raw
    source.write_text("import os")
    source.chmod(0o644)
    assert cli(*args, str(tmp_path / "bad")).returncode == 1
    assert cli("--bad\x1b[2J").stderr == "invalid arguments\n"


def test_file_refusals(tmp_path: Path) -> None:
    path = tmp_path / "source"
    path.write_text(BASELINE)
    path.chmod(0o644)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    link = tmp_path / "link"
    link.symlink_to(path)
    parent = tmp_path / "alias"
    parent.symlink_to(tmp_path)
    out = tmp_path / "out"

    def fails(source: Path, dest: Path) -> None:
        result = cli("--task", TASK, "--candidate", str(source), "--out-dir", str(dest))
        assert result.returncode == 4 and result.stderr == "verification unavailable\n"
        assert not out.exists()

    for invalid in (
        fifo,
        link,
        tmp_path,
        parent / "source",
        tmp_path / ".." / tmp_path.name / "source",
        Path("/dev/null"),
    ):
        fails(invalid, out)
    for invalid in (parent / "out", tmp_path / ".." / tmp_path.name / "out", link, tmp_path):
        fails(path, invalid)
    path.write_text("a" * (pack.MAX_CANDIDATE_BYTES + 1))
    path.chmod(0o644)
    fails(path, out)


def test_operation_budget_and_syntax() -> None:
    def source(zeros: int, reads: int) -> str:
        return REFERENCE.replace("frame[0]", "frame[0]" + " + 0" * zeros + " + frame[0]" * reads, 1)

    assert pack.screen(source(5, 2)).ops == pack.MAX_OPS
    with pytest.raises(ValueError, match="operation limit"):
        pack.screen(source(3, 3))
    assert pack.verify_candidate(TASK, source(3, 3), replay_seeds=SEEDS).error == "invalid_source"


def test_cuts_and_mutations() -> None:
    frames = pack.generate_episode(TASK).frames
    original = pack._run(pack.screen(REFERENCE), frames)
    cuts: Counter[int] = Counter()

    def inspect(changed: tuple[pack.Frame, ...]) -> pack.Trace:
        cuts[
            next(i for i, (x, y) in enumerate(zip(frames, changed, strict=True)) if x != y) - 1
        ] += 1
        return original

    assert pack.prefix_invariant(inspect, frames, original)
    n = len(frames)
    assert cuts == dict.fromkeys((0, n // 3, n // 2, n - 3, n - 2), 3)


def test_hand_calculated_loss_and_false_positive_f1() -> None:
    # One premature-only endpoint, one on-time, one speech error and
    # one extra acknowledgment. Lag = 1/2 + 1/2 + 200/400 = 3/2.
    labels: tuple[pack.Action, ...] = (
        (True, False, 1),
        (False, True, 0),
        (False, False, 0),
        (True, False, 2),
        (False, True, 0),
        (False, False, 0),
    )
    episode = pack.Episode(((0, 0, 0, 0),) * 6, labels, ((0, 1, 3), (3, 4, 6)))
    trace: tuple[pack.Action, ...] = ((True, True, 1), (True, False, 2), *labels[2:])
    expected = {
        "streaming_vad": Fraction(2),
        "eot_endpointing": Fraction(10, 3),
        "bargein_backchannel": Fraction(2),
        "joint_turn_policy": Fraction(11, 6),
    }
    for family, loss in expected.items():
        m = pack.score(pack.load_task(f"train_{family}_0"), (episode,), (trace,), 64)
        assert m.false_interruption_rate == m.missed_turn_rate == Fraction(1, 2)
        assert m.vad_error == m.overlap_error == Fraction(1, 6)
        assert (
            m.rtfx == 2 and m.quality_loss == loss and m.turn_taking_loss == loss + Fraction(1, 20)
        )


def test_pooled_gate_independently_required() -> None:
    score = pack.score

    def fault(
        task: pack.Task,
        episodes: tuple[pack.Episode, ...],
        traces: tuple[tuple[pack.Action, ...], ...],
        ops: int,
    ) -> pack.Metrics:
        m = score(task, episodes, traces, ops)
        return replace(m, missed_turn_rate=Fraction(1, 10)) if len(episodes) > 1 else m

    with patch.object(pack, "score", fault):
        result = pack.verify_candidate(TASK, REFERENCE, replay_seeds=SEEDS)
    assert all(m.feasible for m in result.cohorts) and result.error == "quality_gate"


def test_publish_secret_scan_and_parent_sync(tmp_path: Path) -> None:
    publish = runpy.run_path(str(CLI))["publish"]
    with pytest.raises(ValueError):
        publish(tmp_path / "refused", {"note": "Bearer " + "x" * 20})
    assert not list(tmp_path.iterdir())
    synced: list[int] = []
    sync = os.fsync

    def observe(fd: int) -> None:
        synced.append(os.fstat(fd).st_ino)
        sync(fd)

    target = tmp_path / "report"
    with patch.object(os, "fsync", observe):
        publish(target, {"note": "okay"})
    assert synced == [
        (target / "report.json").stat().st_ino,
        target.stat().st_ino,
        tmp_path.stat().st_ino,
    ]


def test_cli_checks_firewall_before_reading_source(tmp_path: Path) -> None:
    main = runpy.run_path(str(CLI))["main"]
    argv = [
        "verify",
        "--task",
        "held_out_streaming_vad_0",
        "--candidate",
        str(tmp_path / "missing"),
        "--out-dir",
        str(tmp_path / "new"),
    ]
    with patch.object(sys, "argv", argv), patch.object(os, "open", side_effect=AssertionError):
        assert main() == 4
