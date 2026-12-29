"""Seeded fault campaigns for the coordinator stores, the signed board and ``FleetRunner``.

The simulations and their oracles are in ``dst_board_sim.py`` and ``dst_fleet_sim.py``. A failure
names its campaign and seed; ``python -B tests/<module> CAMPAIGN SEED`` repeats it.
``SWARMLAB_DST_SCALE=20`` runs twenty times as many seeds.

``FAULTS`` breaks a copy of the production code, one guard at a time. Each has to be found, by
the property it belongs to, or the campaigns prove nothing.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

import dst_board_sim
import dst_fleet_sim

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
SCALE = int(os.environ.get("SWARMLAB_DST_SCALE", "1"))
MODULES = {
    **dict.fromkeys(dst_board_sim.CAMPAIGNS, "dst_board_sim.py"),
    **dict.fromkeys(dst_fleet_sim.CAMPAIGNS, "dst_fleet_sim.py"),
}
CAMPAIGNS = dst_board_sim.CAMPAIGNS | dst_fleet_sim.CAMPAIGNS

# Campaign, number of seeds, and what must have happened at least once in them.
PLANS: dict[str, tuple[int, tuple[str, ...]]] = {
    "store": (
        12,
        (
            *("killed_before_commit", "killed_after_commit", "torn_commit", "takeover"),
            *("late_owner", "race_post", "race_slot", "expired_in_flight", "tampered"),
            *("resent_ok", "resent_refused", "refused_lease", "refused_dedupe"),
            *("refused_budget", "refused_chain"),
        ),
    ),
    "server": (2, ("http_200", "http_401", "http_403", "node_expired", "server_restart")),
    "fleet": (
        6,
        (
            *("takeover", "fenced", "deferred", "published", "model_ok", "model_lost"),
            *("model_refused", "model_garbage", "model_unpriced", "model_overrun"),
        ),
    ),
    "crash": (4, ("killed", "recovered_results")),
    "meter": (20, ("settle", "hold", "release", "invalid", "refused")),
}


def run_seeds(name: str, seeds: range, tmp_path: Path) -> Counter[str]:
    total: Counter[str] = Counter()
    for seed in seeds:
        root = tmp_path / f"{name}-{seed}"
        root.mkdir()
        try:
            _, counts = CAMPAIGNS[name](seed, root)
        except BaseException as exc:
            exc.add_note(f"repeat: python -B tests/{MODULES[name]} {name} {seed}")
            raise
        total += counts
        shutil.rmtree(root)
    return total


@pytest.mark.parametrize("name", PLANS)
def test_campaign(name: str, tmp_path: Path) -> None:
    seeds, required = PLANS[name]
    counts = run_seeds(name, range(seeds * SCALE), tmp_path)
    assert not [event for event in required if not counts[event]], counts


@pytest.mark.parametrize("seed", range(len(dst_board_sim.SWEEP)), ids=dst_board_sim.SWEEP)
def test_kill_at_every_statement(seed: int, tmp_path: Path) -> None:
    counts = run_seeds("sweep", range(seed, seed + 1), tmp_path)
    assert counts["killed_before_commit"] and counts["killed_after_commit"]
    assert counts["torn_commit"] == (0 if dst_board_sim.SWEEP[seed] == "open" else 2)


def simulate(
    name: str, first: int, last: int, *, source: Path = ROOT / "src", hash_seed: int = 0
) -> subprocess.CompletedProcess[str]:
    """Run seeds in a fresh interpreter, against ``source`` instead of the imported package."""
    paths = os.pathsep.join((str(source), str(ROOT / "tests")))
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "tests" / MODULES[name]), name, str(first), str(last)],
        env={**os.environ, "PYTHONPATH": paths, "PYTHONHASHSEED": str(hash_seed)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def digests(result: subprocess.CompletedProcess[str]) -> list[str]:
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    return [json.loads(line)["digest"] for line in result.stdout.splitlines()]


def replays(name: str, first: int, last: int, source: Path = ROOT / "src") -> list[list[str]]:
    """The digests of two interpreters with different hash seeds, side by side."""
    with ThreadPoolExecutor(2) as pool:
        runs = [
            pool.submit(simulate, name, first, last, source=source, hash_seed=h) for h in (1, 999)
        ]
        return [digests(run.result()) for run in runs]


@pytest.mark.parametrize(
    ("name", "first", "last"),
    [("store", 0, 2), ("server", 0, 0), ("fleet", 0, 1), ("crash", 1, 1), ("meter", 0, 3)],
)
def test_same_seed_same_trace_in_another_process(name: str, first: int, last: int) -> None:
    one, two = replays(name, first, last)
    assert one == two and len(set(one)) == last - first + 1


@dataclass(frozen=True)
class Fault:
    prop: str
    campaign: str
    seed: int  # The first seed that finds it.
    path: str
    old: str
    new: str


CORE = "core/cluster_coordinator.py"
BOARD = "cluster/board.py"
AGENT = "harness/live_agent.py"
FLEET = "cluster/fleet_runner.py"
FLEET_BOARD = "cluster/fleet_board.py"
COORD = "cluster/coordinator.py"
FAULTS: dict[str, Fault] = {
    "post without a transaction": Fault(
        "crash",
        "store",
        4,
        BOARD,
        """\
        with self._write_tx():
            identity, admitted = self._admit(slot_token, norm_digest, None)
""",
        """\
        with contextlib.nullcontext():
            identity, admitted = self._admit(slot_token, norm_digest, None)
""",
    ),
    "ledger batch repeated": Fault(
        "crash",
        "fleet",
        0,
        AGENT,
        """\
            seq = append_batch(
                db,
                publication,
""",
        """\
            append_batch(
                db, publication + "-again", problem.problem_id, attempt.attempt_id, receipt_ids
            )
            seq = append_batch(
                db,
                publication,
""",
    ),
    "dead end never posted": Fault(
        "crash",
        "crash",
        0,
        FLEET,
        "                    failure = board.post_failure(episode, attempt, receipt)\n",
        "                    failure = None\n",
    ),
    "restart does not fence": Fault(
        "lease",
        "store",
        0,
        CORE,
        "    return held.state == ACTIVE and owns(owner, held.who.run)\n",
        "    return False\n",
    ),
    "lease judged before the lock": Fault(
        "lease",
        "store",
        6,
        BOARD,
        """\
        with self._write_tx():
            identity, admitted = self._admit(slot_token, norm_digest, None)
""",
        """\
        early = self._clock()
        with self._write_tx():
            clock, self._clock = self._clock, lambda: early
            try:
                identity, admitted = self._admit(slot_token, norm_digest, None)
            finally:
                self._clock = clock
""",
    ),
    "node token for any node": Fault(
        "lease",
        "server",
        0,
        COORD,
        "        if bound_node_id is not None and payload.node.node_id != bound_node_id:\n",
        "        if False:\n",
    ),
    "duplicate check dropped": Fault(
        "dedupe",
        "store",
        0,
        CORE,
        "    return window > 0 and any(\n",
        "    return False and any(\n",
    ),
    "duplicate check outside the lock": Fault(
        "dedupe",
        "store",
        0,
        BOARD,
        """\
        with self._write_tx():
            identity, admitted = self._admit(slot_token, norm_digest, None)
""",
        """\
        known = self._load_board
        identity = self.resolve_slot(slot_token)
        early = known(identity.agent_id if identity else "", norm_digest)
        with self._write_tx():
            vars(self)["_load_board"] = lambda *_: core.Board(
                early.run, self.checkpoint().post_count, early.posts
            )
            try:
                identity, admitted = self._admit(slot_token, norm_digest, None)
            finally:
                vars(self)["_load_board"] = known
""",
    ),
    "finding posted twice": Fault(
        "dedupe",
        "fleet",
        0,
        FLEET_BOARD,
        """\
                episode.token, body, channel=FINDINGS_CHANNEL, tags=("finding",)
            )
""",
        """\
                episode.token, body, channel=FINDINGS_CHANNEL, tags=("finding",)
            )
            self._board.post_message(
                episode.token, body + ".", channel=FINDINGS_CHANNEL, tags=("finding",)
            )
""",
    ),
    "new placement forgets spend": Fault(
        "budget",
        "store",
        0,
        CORE,
        "    spent = old.spent if old is not None else 0\n",
        "    spent = 0\n",
    ),
    "open reservations ignored": Fault(
        "budget",
        "meter",
        1,
        AGENT,
        "self._spent + self._reserved + amount_usd > self._cap",
        "self._spent + amount_usd > self._cap",
    ),
    "admission outside the lock": Fault(
        "budget",
        "meter",
        0,
        AGENT,
        """\
            )
            if admitted:
                self._reserved += amount_usd
""",
        """\
            )
        if admitted:
            with self._lock:
                self._reserved += amount_usd
""",
    ),
    "lost reply is free": Fault(
        "budget",
        "fleet",
        1,
        AGENT,
        """\
                else:
                    budget.hold(reserved)
            raise
""",
        """\
                else:
                    budget.release(reserved)
            raise
""",
    ),
    "post commits in two steps": Fault(
        "chain",
        "sweep",
        4,
        BOARD,
        """\
        self._conn.execute(
            "UPDATE board_meta SET post_count=?""",
        """\
        self._conn.execute("COMMIT")
        self._conn.execute("BEGIN IMMEDIATE")
        self._conn.execute(
            "UPDATE board_meta SET post_count=?""",
    ),
    "link not signed": Fault(
        "chain",
        "store",
        0,
        BOARD,
        """\
        "prev_post_sha256": prev_post_sha256,
        "seq": seq,
""",
        '        "seq": seq,\n',
    ),
    "verifier ignores the checkpoint head": Fault(
        "chain",
        "store",
        0,
        BOARD,
        "    return digest == checkpoint.head_sha256\n",
        "    return True\n",
    ),
    "verifier ignores the links": Fault(
        "chain",
        "store",
        0,
        BOARD,
        "        if post.run_id != checkpoint.run_id or post.prev_post_sha256 != digest:\n",
        "        if post.run_id != checkpoint.run_id:\n",
    ),
    "foreign receipt accepted": Fault(
        "chain",
        "store",
        9,
        CORE,
        "    return evidence.attempt == evidence.receipt and",
        "    return",
    ),
    "tags in hash order": Fault(
        "replay",
        "store",
        0,
        BOARD,
        "        return channel, tuple(cleaned)\n",
        "        return channel, tuple(set(cleaned))\n",
    ),
}


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    copy = tmp_path_factory.mktemp("broken") / "src"
    shutil.copytree(ROOT / "src", copy, ignore=shutil.ignore_patterns("__pycache__"))
    return copy


@contextmanager
def broken(source: Path, fault: Fault) -> Generator[None]:
    """Apply one fault to the copy, never to the repository, and take it back."""
    target = source / "swarmlab" / fault.path
    text = target.read_text(encoding="utf-8")
    assert text.count(fault.old) == 1, f"{fault.path} changed, update this fault"
    target.write_text(text.replace(fault.old, fault.new), encoding="utf-8")
    try:
        yield
    finally:
        target.write_text(text, encoding="utf-8")


@pytest.mark.parametrize("name", FAULTS)
def test_broken_production_code_is_found(name: str, source: Path) -> None:
    fault = FAULTS[name]
    with broken(source, fault):
        if fault.prop == "replay":
            one, two = replays(fault.campaign, fault.seed, fault.seed, source)
            assert one != two
            return
        result = simulate(fault.campaign, fault.seed, fault.seed, source=source)
    assert result.returncode == 1, result.stdout[-2000:] + result.stderr[-2000:]
    report = result.stdout.splitlines()[-1]
    assert report.startswith(f"VIOLATION campaign={fault.campaign} seed={fault.seed} "), report
    assert f"property={fault.prop}:" in report, report
