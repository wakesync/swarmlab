"""Replay only the external inputs from live Quint traces, never the archive."""

import json
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import pytest

from swarmlab.core.itf import Record, load_itf_trace, replay_itf_trace
from swarmlab.core.map_elites import (
    Direction,
    NicheArchive,
    NicheConfig,
    NicheEntry,
    describe_unified_diff,
)

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/map_elites_archive.qnt"
FAULTS = [
    ("binStep", "inv_bin"),
    ("overflowStep", "inv_capacity"),
    ("forgetStep", "inv_history"),
    ("reuseStep", "inv_duplicate"),
    ("baselineStep", "inv_baseline"),
    ("weakStep", "inv_dominance"),
    ("victimStep", "inv_victim"),
    ("tieStep", "inv_champion"),
    ("creditStep", "inv_counters"),
    ("excludeStep", "inv_parents"),
    ("reserveStep", "inv_parents"),
]


def simulate(path: Path, seed: int, *options: str) -> int:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint, "Quint is required for archive conformance"
    return subprocess.run(
        [
            quint,
            "run",
            str(SPEC),
            "--backend=rust",
            "--n-threads=1",
            f"--seed={seed}",
            "--max-steps=40",
            "--verbosity=0",
            f"--out-itf={path}",
            *options,
        ],
        timeout=90,
        check=False,
    ).returncode


@dataclass(frozen=True)
class Event:
    op: str = "init"
    id: int = 0
    lines: int = 0
    q: int = 0
    born: int = 0
    flag: bool = False


@dataclass(frozen=True)
class Reply:
    reason: str = ""
    accepted: bool = False
    victim: int = 0
    top: bool = False
    parents: tuple[int, ...] = ()


@dataclass(frozen=True)
class Frame:
    archive: NicheArchive
    before: NicheArchive
    event: Event = Event()
    reply: Reply = Reply()


def project_archive(archive: NicheArchive) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for key, a in archive.entries.items():
        d = a.descriptor
        assert key == a.niche_key == d.niche_key == f"x|{d.size_bucket}"
        assert d.touched_paths == d.primary_paths == ("x",) and d.primary_path == "x"
        assert d.scope_bucket == "single_file" and a.parent_attempt_id is None
        assert a.metric.is_integer()
        rows.append(
            dict(
                id=int(a.attempt_id),
                lines=d.churn_lines,
                cell=d.size_bucket,
                q=int(a.metric if archive.direction == "maximize" else -a.metric),
                born=a.step_added,
                pulls=a.selections,
                wins=a.offspring_improvements,
            )
        )
    return {"rows": {"#set": rows}, "seen": {"#set": list(map(int, archive.seen_attempt_ids))}}


class Machine:
    def __init__(self, text: str, direction: Direction):
        self.direction: Direction = direction
        # Only the event is an input. replay_itf_trace checks its types and every
        # output (including before, reply and the entire post-state) independently.
        self.events = iter(row["event"] for row in load_itf_trace(text)[1:])

    def initial(self) -> Frame:
        a = NicheArchive(
            direction=self.direction,
            baseline_metric=0,
            config=NicheConfig(
                axis="path_size",
                max_niches=3,
                min_delta=1,
                noise_floor_ratio=0.25,
                exploration_c=16,
            ),
        )
        return Frame(a, a)

    def actions(self, state: Frame) -> Iterable[Event]:
        values = dict(cast(Record, next(self.events)).fields)

        def scalar[T](key: str, kind: type[T]) -> T:
            tag, value = cast(tuple[type[object], object], values[key])
            assert tag is kind
            return cast(T, value)

        e = Event(
            scalar("op", str),
            scalar("id", int),
            scalar("lines", int),
            scalar("q", int),
            scalar("born", int),
            scalar("flag", bool),
        )
        assert e.id in range(10) and e.born in (0, 1)
        if e.op == "sample":
            assert e.q in range(5) and not e.lines
        elif e.op == "insert":
            assert (
                e.id and e.lines in (15, 16, 60, 61, 200, 201) and e.q in (-4, 0, 1, 4, 8, 10, 12)
            )
        else:
            assert e.op in ("child", "pull") and e.id and not (e.lines or e.q or e.born)
            if e.op == "pull":
                target = state.archive.get_by_attempt_id(str(e.id))
                assert not e.flag and (target is None or not target.selections)
        yield e

    def step(self, state: Frame, action: Event) -> Frame:
        a, e = state.archive, action
        aid = str(e.id)
        if e.op == "insert":
            diff = f"--- a/x\n+++ b/x\n@@ -0,0 +1,{e.lines} @@\n" + "+line\n" * e.lines
            d = describe_unified_diff(diff, axis=a.config.axis)
            entry = NicheEntry(
                aid,
                d.niche_key,
                e.q if a.direction == "maximize" else -e.q,
                None,
                d,
                step_added=e.born,
            )
            post, r = a.insert(entry, allow_worse_than_baseline=e.flag)
            assert r.niche_key == d.niche_key
            return Frame(
                post,
                a,
                e,
                Reply(r.reason, r.accepted, int(r.replaced_attempt_id or 0), r.is_global_best),
            )
        if e.op == "pull":
            return Frame(a.record_selection(aid), a, e)
        if e.op == "child":
            return Frame(a.record_offspring_outcome(aid, improved=e.flag), a, e)
        parents = a.select_parents(
            e.q,
            seed_step=e.born,
            exclude_attempt_ids=frozenset({aid}) if e.id else frozenset(),
            reserve_global_best=e.flag,
        )
        assert all(a.get_by_attempt_id(p.attempt_id) == p for p in parents)
        return Frame(a, a, e, Reply(parents=tuple(int(p.attempt_id) for p in parents)))

    def project(self, state: Frame) -> dict[str, object]:
        best = state.archive.global_best()
        return {
            "s": project_archive(state.archive),
            "before": project_archive(state.before),
            "champion": int(best.attempt_id) if best else 0,
            "event": asdict(state.event),
            "reply": {**asdict(state.reply), "parents": list(state.reply.parents)},
        }


@pytest.mark.parametrize("seed", [35, 101, 2027])
def test_live(tmp_path: Path, seed: int) -> None:
    assert simulate(tmp_path / "trace_{seq}.json", seed, "--max-samples=35", "--n-traces=35") == 0
    paths = list(tmp_path.glob("trace_*.json"))
    assert len(paths) == 35
    for direction in ("minimize", "maximize"):
        frames: list[Frame] = []
        for path in paths:
            text = path.read_text()
            assert len(load_itf_trace(text)) == 41
            replay_itf_trace(Machine(text, direction), text, visit=frames.append)
        assert {f.reply.reason for f in frames} == {
            "",
            "duplicate_attempt",
            "new_niche",
            "archive_full",
            "below_improvement_threshold",
            "worse_than_baseline",
            "replaced_incumbent",
            "evicted_worst_niche",
        }
        assert any(len(f.reply.parents) == 3 for f in frames)
        assert all(
            any(f.event.op == op and f.archive != f.before for f in frames)
            for op in ("pull", "child")
        )


@pytest.mark.parametrize(("step", "target"), FAULTS)
def test_counterexample(tmp_path: Path, step: str, target: str) -> None:
    path = tmp_path / "bad.json"
    assert simulate(path, 35, "--max-samples=2000", f"--step={step}", f"--invariant={target}") == 1
    text = path.read_text()
    assert json.loads(text)["#meta"]["status"] == "violation"
    last = len(load_itf_trace(text)) - 1
    assert last > 0
    with pytest.raises(ValueError, match=rf"^step {last}: "):
        replay_itf_trace(Machine(text, "maximize"), text)
