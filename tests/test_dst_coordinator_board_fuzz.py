"""Seeded fault campaigns for the coordinator stores, the signed board and ``FleetRunner``.

The simulations and their oracles are in ``dst_board_sim.py`` and ``dst_fleet_sim.py``. A failure
names its campaign and seed; ``python -B tests/<module> CAMPAIGN SEED`` repeats it.
``SWARMLAB_DST_SCALE=20`` runs twenty times as many seeds.

``FAULTS`` breaks a copy of the production code, one guard at a time. Each has to be found, by
the property it belongs to, or the campaigns prove nothing.
"""

from __future__ import annotations

import inspect
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import dst_board_sim
import dst_fleet_sim
from swarmlab.cluster.board import BoardStore
from swarmlab.cluster.coordinator import CoordinatorStateStore

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
SCALE = int(os.environ.get("SWARMLAB_DST_SCALE", "1"))
MODULES = {
    **dict.fromkeys(dst_board_sim.CAMPAIGNS, "dst_board_sim.py"),
    **dict.fromkeys(dst_fleet_sim.CAMPAIGNS, "dst_fleet_sim.py"),
}
CAMPAIGNS = dst_board_sim.CAMPAIGNS | dst_fleet_sim.CAMPAIGNS

# Campaign, number of seeds, and how often something must have happened in them at least.
# "killed" counts only processes that really ended by SIGKILL.
PLANS: dict[str, tuple[int, tuple[str, ...], dict[str, int]]] = {
    "store": (
        12,
        (
            *("killed_before_commit", "killed_after_commit", "torn_commit", "takeover"),
            *("late_owner", "race_post", "race_slot", "expired_in_flight", "tampered"),
            *("resent_ok", "resent_refused", "refused_lease", "refused_dedupe"),
            *("refused_budget", "refused_chain"),
        ),
        {"killed": 15},
    ),
    "server": (2, ("http_200", "http_401", "http_403", "node_expired", "server_restart"), {}),
    "fleet": (
        6,
        (
            *(
                "takeover",
                "fenced",
                "finished_late",
                "deferred",
                "published",
                "model_ok",
                "model_lost",
            ),
            *("model_refused", "model_garbage", "model_unpriced", "model_overrun"),
        ),
        {},
    ),
    "crash": (5, (), {"killed": 5, "recovered_results": 2}),
    "meter": (10, ("settle", "hold", "release", "invalid", "refused"), {}),
}


# Shared by all child interpreters, because compiling took most of their time.
BYTECODE = tempfile.TemporaryDirectory(prefix="dst-pyc-")
MTIMES = itertools.count(1)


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
        finally:
            leaked = [process for process in dst_board_sim.STARTED if process.is_alive()]
            dst_board_sim.STARTED.clear()
        assert not leaked, f"{name} {seed} left {leaked}"
        total += counts
        shutil.rmtree(root)
    return total


def test_a_process_of_somebody_else_survives(tmp_path: Path) -> None:
    release = dst_board_sim.FORK.Event()
    other = dst_board_sim.FORK.Process(target=release.wait, daemon=True)
    other.start()
    try:
        for name in ("store", "owner", "fleet", "crash", "meter"):
            run_seeds(name, range(1), tmp_path)
            assert other.is_alive(), f"{name} ended a process that is not its own"
    finally:
        if other.is_alive():  # Waking a killed waiter would block forever.
            release.set()
        other.join(dst_board_sim.WAIT_S)
    assert other.exitcode == 0


@pytest.mark.parametrize("seed", range(len(dst_board_sim.OWNER_ONLY)), ids=dst_board_sim.OWNER_ONLY)
def test_only_the_current_owner_writes(seed: int, tmp_path: Path) -> None:
    """The replaced owner takes part once ``ONE_RUNNER_PER_RUN`` is set, see P2-BUG-03."""
    kind = dst_board_sim.OWNER_ONLY[seed]
    counts = run_seeds("owner", range(seed, seed + 1), tmp_path)
    assert counts[f"{kind}_ok"] == 1
    assert counts[f"{kind}_refused"] == int(dst_board_sim.ONE_RUNNER_PER_RUN)


def test_every_write_of_the_stores_is_judged() -> None:
    """A new write, for example a lease renewal, must be added to ``OWNER_ONLY`` or named here."""
    judged = {
        "place": "register_placements",
        "acquire": "acquire_lease",
        "spend": "record_shard_spend",
        "bind": "register_slot",
        "finding": "post_message",
        "note": "post_receipt_note",
        "milestone": "post_milestone",
        "coordinator_note": "post_coordinator_note",
    }
    others = {"_init_schema", "_init_schema_and_bind_key", "release_lease", "_revoke"}
    writes = {
        name
        for store in (CoordinatorStateStore, BoardStore)
        for name, method in vars(store).items()
        if inspect.isfunction(method) and "self._write_tx(" in inspect.getsource(method)
    }
    assert writes == others | set(judged.values())
    assert set(judged) == set(dst_board_sim.OWNER_ONLY)


@pytest.mark.parametrize("seed", range(len(dst_board_sim.SWEEP)), ids=dst_board_sim.SWEEP)
def test_kill_at_every_statement(seed: int, tmp_path: Path) -> None:
    counts = run_seeds("sweep", range(seed, seed + 1), tmp_path)
    assert counts["killed_before_commit"] and counts["killed_after_commit"]
    assert counts["killed"] >= 5
    assert counts["torn_commit"] == (0 if dst_board_sim.SWEEP[seed] == "open" else 2)


def simulate(
    name: str, first: int, last: int, *, source: Path = ROOT / "src", hash_seed: int = 0
) -> subprocess.CompletedProcess[str]:
    """Run seeds in a fresh interpreter, against ``source`` instead of the imported package."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    env["PYTHONPATH"] = os.pathsep.join((str(source), str(ROOT / "tests")))
    env["PYTHONHASHSEED"] = str(hash_seed)
    env["PYTHONPYCACHEPREFIX"] = str(BYTECODE.name)  # Never in the repository.
    return subprocess.run(
        [sys.executable, str(ROOT / "tests" / MODULES[name]), name, str(first), str(last)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def reports(result: subprocess.CompletedProcess[str]) -> list[dict[str, Any]]:
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    return [json.loads(line) for line in result.stdout.splitlines()]


def replays(
    name: str, first: int, last: int, source: Path = ROOT / "src"
) -> list[list[dict[str, Any]]]:
    """The reports of two interpreters with different hash seeds, side by side."""
    with ThreadPoolExecutor(2) as pool:
        runs = [
            pool.submit(simulate, name, first, last, source=source, hash_seed=h) for h in (1, 999)
        ]
        return [reports(run.result()) for run in runs]


# The first seeds of a campaign run in two other interpreters, which must agree on every trace.
REPLAYED = {"store": 3, "server": 1, "fleet": 2, "crash": 2, "meter": 4}


@pytest.mark.parametrize("name", PLANS)
def test_campaign(name: str, tmp_path: Path) -> None:
    seeds, once, minimum = PLANS[name]
    again = REPLAYED[name]
    one, two = replays(name, 0, again - 1)
    assert one == two  # Seeds, digests and counts.
    assert len({run["digest"] for run in one}) == again
    counts = run_seeds(name, range(again, seeds * SCALE), tmp_path)
    for run in one:
        counts.update(run["counts"])
    minimum = dict.fromkeys(once, 1) | minimum
    assert not {event: n for event, n in minimum.items() if counts[event] < n}, counts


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
    "reopen keeps tokens": Fault(
        "lease",
        "store",
        0,
        CORE,
        "            return Decision(OK, _revoke(s, event))\n",
        "            return Decision(OK, s)\n",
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
    "completion tokens are free": Fault(
        "budget",
        "fleet",
        0,
        AGENT,
        "            + completion_tokens * self.completion_usd_per_mtok\n",
        "            + 0 * self.completion_usd_per_mtok\n",
    ),
    "shard cap ignored": Fault(
        "budget",
        "store",
        0,
        CORE,
        "    return delta >= 0 and spent + delta <= cap\n",
        "    return delta >= 0\n",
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

    def write(content: str) -> None:
        target.write_text(content, encoding="utf-8")
        # Bytecode is matched by size and whole seconds, so give every version its own time.
        os.utime(target, (stamp := next(MTIMES), stamp))

    write(text.replace(fault.old, fault.new))
    try:
        yield
    finally:
        write(text)


@pytest.mark.parametrize("name", FAULTS)
def test_broken_production_code_is_found(name: str, source: Path) -> None:
    fault = FAULTS[name]
    with broken(source, fault):
        if fault.prop == "replay":
            one, two = replays(fault.campaign, fault.seed, fault.seed, source)
            assert one[0]["digest"] != two[0]["digest"]
            return
        result = simulate(fault.campaign, fault.seed, fault.seed, source=source)
    assert result.returncode == 1, result.stdout[-2000:] + result.stderr[-2000:]
    report = result.stdout.splitlines()[-1]
    assert report.startswith(f"VIOLATION campaign={fault.campaign} seed={fault.seed} "), report
    assert f"property={fault.prop}:" in report, report
