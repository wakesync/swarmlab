"""Quint relation parity, trace replay through the real SQLite stores, and guard mutants."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster import (
    BoardStore,
    CoordinatorStateStore,
    ShardPlacement,
    keypair_from_seed,
    verify_chain,
)
from swarmlab.cluster.fleet_board import BoardEpisode, FleetBoard, FleetBoardConfig
from swarmlab.contracts import Verdict
from swarmlab.contracts.board import (
    BoardAuthError,
    BoardError,
    BoardValidationError,
    RunnerReplacedError,
)
from swarmlab.core import cluster_coordinator as core
from swarmlab.core.itf import replay_itf_trace
from swarmlab.harness.live_agent import sanitize_untrusted_hint
from test_fleet_dvr_board import _attempt, _problem_stub, _receipt

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/cluster_coordinator_lifecycle.qnt"
KEY = keypair_from_seed(bytes(range(32)))
Fields = dict[str, Any]
WRITES = ("finding", "dead_end", "mismatch")


def simulate(*args: str, spec: Path = SPEC) -> int:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    assert quint
    return subprocess.run(
        [
            quint,
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--max-steps=40",
            "--verbosity=0",
            *args,
        ],
        timeout=90,
        check=False,
    ).returncode


def fields(world: core.World) -> Fields:
    return cast(Fields, core.Lifecycle().project(world)["s"])


def load(path: Path) -> list[Fields]:
    def number(d: Fields) -> Any:
        return int(d["#bigint"]) if "#bigint" in d else d

    return cast(list[Fields], json.loads(path.read_text(), object_hook=number)["states"])


def invariants(z: Fields) -> dict[str, bool]:
    """Transcribed from the spec over plain projected data, without reducer helpers."""
    leases, tokens, posts, last = z["leases"], z["tokens"], z["posts"], z["last"]
    active = [x for x in leases if x["state"] == "active"]
    wrote = z["outcome"] == "ok" and last["op"] in WRITES
    token = tokens[last["id"] - 1] if wrote else None
    lease = leases[token["lease"] - 1] if token else None
    pairs = [
        (p, q)
        for i, p in enumerate(posts)
        for q in posts[i + 1 :]
        if (p["rid"], p["author"]) == (q["rid"], q["author"])
    ]
    return {
        "inv_unique_live_lease_per_slot": all(z[x["rid"]]["start"] == 0 for x in active)
        and not any(
            x["exclusive"] or y["exclusive"] or x["rid"] == y["rid"]
            for i, x in enumerate(active)
            for y in active[i + 1 :]
        ),
        "inv_stale_write_rejected": token is None
        or lease is None
        or (
            not token["revoked"]
            and lease["state"] == "active"
            and lease["since"] <= z["now"] < lease["until"]
            and lease["rid"] == token["rid"]
            and last["op"] != "mismatch"
        ),
        "inv_no_duplicate_finding_in_window": all(
            (p["digest"] != q["digest"] or q["at"] - p["at"] > 1)
            and (p["author"] == "coordinator" or q["at"] - p["at"] >= 1)
            for p, q in pairs
        ),
        "inv_chain_and_budget_monotone": len(posts) == z["before"] + int(wrote)
        and all(
            [p["position"] for p in posts if p["rid"] == r] == list(range(1, z[r]["count"] + 1))
            and z[r]["spent"] == z[r]["charged"]
            and 0 <= z[r]["spent"] <= z[r]["cap"]
            for r in core.RUNS
        ),
        "inv_restart_fences_prior_generation": all(
            (x["state"] != "active" or x["epoch"] == z[x["rid"]]["epoch"])
            and (x["state"] != "retired" or x["moved"] or x["epoch"] < z[x["rid"]]["epoch"])
            for x in leases
        )
        and all(t["revoked"] or t["epoch"] == z[t["rid"]]["reopened"] for t in tokens)
        and (
            z["outcome"] != "ok"
            or last["who"] not in core.RUNS
            or last["op"] in {"restart", "reopen", "takeover", "mismatch"}
            or last["key"] == "exclusive"
            or last["held"] == z[last["who"]]["runner"]
        ),
    }


# ---------------------------------------------------------------------------
# Model parity
# ---------------------------------------------------------------------------


def test_relation_parity(tmp_path: Path) -> None:
    """At every sampled source, Quint and Python agree on every event, both ways."""
    oracle = tmp_path / SPEC.name
    oracle.write_text(
        SPEC.read_text().rsplit("}", 1)[0]
        + """
  var edges: Set[{ event: Event, post: State }]
  action exportInit = all { init, edges' = Set() }
  action exportStep = all { step, edges' = relation(s) }
}
"""
    )
    out = f"--out-itf={tmp_path}/edges_{{seq}}.json"
    flags = ("--init=exportInit", "--step=exportStep", "--max-samples=40", "--n-traces=40")
    assert simulate(*flags, out, spec=oracle) == 0
    machine = core.Lifecycle()
    outcomes: set[tuple[str, str]] = set()
    paths = list(tmp_path.glob("edges_*.json"))
    assert len(paths) == 40
    for path in paths:
        world = machine.initial()
        for source, target in pairwise(load(path)):
            assert fields(world) == source["s"]
            expected = {core.Action(**e["event"]): e["post"] for e in target["edges"]["#set"]}
            assert len(expected) == len(target["edges"]["#set"])
            actual = {a: machine.step(world, a) for a in machine.actions(world)}
            assert {a: fields(w) for a, w in actual.items()} == expected
            assert all(all(invariants(fields(w)).values()) for w in actual.values())
            outcomes |= {(a.op, w.outcome) for a, w in actual.items()}
            world = actual[core.Action(**target["s"]["last"])]
    refusals = {
        ("place", "replaced"),
        ("release", "replaced"),
        ("revoke", "replaced"),
        ("finding", "replaced"),
        ("acquire", "no_shard"),
        ("acquire", "out_of_range"),
        ("acquire", "conflict"),
        ("place", "cap_below_spend"),
        ("spend", "over_budget"),
        ("release", "noop"),
        ("bind", "no_lease"),
        ("bind", "agent_bound"),
        ("revoke", "noop"),
        ("finding", "stale"),
        ("finding", "rate_limited"),
        ("finding", "duplicate"),
        ("dead_end", "stale"),
        ("dead_end", "duplicate"),
        ("mismatch", "receipt_mismatch"),
    }
    accepted = {op for op, outcome in outcomes if outcome == "ok"}
    assert refusals <= outcomes
    assert accepted == {op for op, _ in outcomes} - {"mismatch"}


def test_every_short_schedule_keeps_the_invariants() -> None:
    """Exhaustive over all event sequences up to four steps, default bounds."""
    machine = core.Lifecycle()
    frontier = {machine.initial()}
    seen = set(frontier)
    for _ in range(4):
        frontier = {machine.step(w, a) for w in frontier for a in machine.actions(w)} - seen
        seen |= frontier
        for world in frontier:
            checks = invariants(fields(world))
            assert all(checks.values()), (world, checks)
    assert len(seen) > 1000


# ---------------------------------------------------------------------------
# The same schedules against CoordinatorStateStore and BoardStore
# ---------------------------------------------------------------------------


class Stores:
    """Real stores on one database: run-scoped owners, the unscoped owner and two boards.

    With ``fleet`` every board write goes through ``FleetBoard``. Digest ``x`` is then a
    dead end and ``y`` a frontier milestone, so both receipt paths follow the schedule.
    """

    def __init__(self, path: Path, *, fleet: bool = False) -> None:
        self.path = path
        self.now = 0
        self.digests: dict[str, str] = {}
        problem = _problem_stub()
        self.attempts = {key: _attempt(problem, key) for key in ("x", "y", "other")}
        self.receipts = {
            key: _receipt(problem, a.attempt_id, Verdict.PASS if key == "y" else Verdict.FAIL)
            for key, a in self.attempts.items()
        }
        self.coords = {owner: self._coord(owner) for owner in ("a", "b", "*")}
        self.fleets = {run: self._fleet(run) for run in core.RUNS} if fleet else {}
        self.previous_coords: dict[str, CoordinatorStateStore] = {}
        self.previous_boards: dict[str, BoardStore] = {}
        self.boards = {run: self._board(run) for run in core.RUNS}
        self.tokens: list[str] = []
        self.leases = 0

    def clock(self) -> float:
        return float(self.now)

    def _coord(self, owner: str, epoch: int | None = None) -> CoordinatorStateStore:
        run = None if owner == "*" else owner
        return CoordinatorStateStore(self.path, run_id=run, clock=self.clock, epoch=epoch)

    def _board(self, run: str) -> BoardStore:
        return BoardStore(
            self.path,
            run_id=run,
            keypair=KEY,
            clock=self.clock,
            min_post_interval_seconds=1,
            duplicate_window_seconds=1,
        )

    def _fleet(self, run: str) -> FleetBoard:
        """The real adapter; its own stores are swapped for the ones on the model clock."""
        config = FleetBoardConfig(self.path, KEY, cohort_id="c", board_scope="shared")
        fleet = FleetBoard(config, run, sanitize_untrusted_hint, epoch=self.coords[run].epoch)
        fleet.close()
        return fleet

    def _fleet_write(self, action: core.Action, board: BoardStore) -> bool:
        who, key, token = action.who, action.key, self.tokens[action.id - 1]
        fleet = self.fleets[who]
        fleet._board = board
        episode = BoardEpisode("", who, who, "n", "c", token, "n")
        attempt = self.attempts[key]
        if action.op == "finding":
            post = fleet.post_finding(episode, attempt)
        elif action.op == "mismatch":
            post = fleet.post_failure(episode, attempt, self.receipts["other"])
        elif key == "x":
            post = fleet.post_failure(episode, attempt, self.receipts[key])
        else:
            post = fleet.post_frontier_improvement(episode, attempt, self.receipts[key])
        if post is None:
            return False
        assert self.digests.setdefault(post.body, key) == key
        return True

    def close(self) -> None:
        for store in (
            *self.boards.values(),
            *self.coords.values(),
            *self.previous_coords.values(),
            *self.previous_boards.values(),
        ):
            store.close()

    def apply(self, action: core.Action) -> bool:
        """Run one model event through the public store API; False when refused."""
        try:
            return self._apply(action)
        except (ValueError, KeyError, BoardError, sqlite3.IntegrityError):
            return False

    def _apply(self, action: core.Action) -> bool:
        who = action.who
        coords = (
            self.previous_coords
            if action.held == 1 and who in self.previous_coords
            else self.coords
        )
        boards = (
            self.previous_boards
            if action.op != "mismatch" and action.held == 1 and who in self.previous_boards
            else self.boards
        )
        match action.op:
            case "takeover":
                self.previous_coords[who] = self.coords[who]
                self.previous_boards[who] = self.boards[who]
                self.coords[who] = self._coord(who)
                self.boards[who] = self._board(who)
            case "tick":
                self.now += 1
            case "place":
                shard = ShardPlacement(
                    run_id=who,
                    node_id="n",
                    cohort_id="c",
                    slot_start=action.id,
                    slot_count=1,
                    estimated_ram_gib=1.0,
                    budget_cap_micros=action.n,
                    cgroup_cpu_weight=100,
                    cgroup_cpu_quota_pct=100,
                )
                coords[who].register_placements([shard])
            case "acquire":
                owner = "*" if action.key == "exclusive" else who
                (self.coords if owner == "*" else coords)[owner].acquire_lease(
                    lease_id=str(self.leases + 1),
                    run_id=who,
                    node_id="n",
                    slot_index=0,
                    cohort_id="c",
                    agent_id=who,
                    vm_id=who,
                    expires_at=datetime.fromtimestamp(self.now + core.TTL, UTC),
                )
                self.leases += 1
            case "release":
                return coords[who].release_lease(str(action.id))
            case "spend":
                coords[who].record_shard_spend(who, "n", "c", 0.000001)
            case "restart":
                epoch = self.coords[who].epoch
                self.coords[who].close()
                self.coords[who] = self._coord(who, epoch)
            case "reopen":
                self.boards[who].close()
                self.boards[who] = self._board(who)
            case "bind":
                token = boards[who].register_slot(
                    lease_id=str(action.id),
                    agent_id=who,
                    vm_id=who,
                    cohort_id="c",
                    node_id="n",
                    board_scope="shared",
                    role="researcher",
                )
                self.tokens.append(token)
            case "revoke":
                return boards[who].revoke_slot(self.tokens[action.id - 1])
            case "finding" | "dead_end" | "mismatch" if self.fleets:
                return self._fleet_write(action, boards[who])
            case "finding":
                boards[who].post_message(self.tokens[action.id - 1], action.key)
            case "dead_end" | "mismatch":
                receipt = "t1" if action.op == "dead_end" else "t2"
                boards[who].post_receipt_note(
                    self.tokens[action.id - 1],
                    action.key,
                    evidence=core.Evidence("failure", ("t1", "p"), (receipt, "p"), "fail"),
                    channel="dead-ends",
                    tags=("failure",),
                )
            case _:
                raise AssertionError(action.op)
        return True

    def rows(self) -> Fields:
        with sqlite3.connect(self.path) as conn:
            conn.row_factory = sqlite3.Row
            runners = dict(conn.execute("SELECT run_id, epoch FROM runner_epochs"))
            shards = {
                str(r["run_id"]): (r["slot_start"], r["budget_cap_micros"], r["spent_micros"])
                for r in conn.execute("SELECT * FROM shards")
            }
            leases = [
                (r["run_id"], bool(r["exclusive"]), r["state"], r["acquired_at"], r["expires_at"])
                for r in conn.execute(
                    "SELECT * FROM slot_leases ORDER BY CAST(lease_id AS INTEGER)"
                )
            ]
            tokens = [
                (r["run_id"], int(r["lease_id"]), bool(r["revoked"]))
                for r in conn.execute("SELECT * FROM slots ORDER BY rowid")
            ]
            posts = [
                (
                    r["run_id"],
                    r["agent_id"],
                    self.digests.get(r["body"], r["body"]),
                    r["event_ts"],
                )
                for r in conn.execute("SELECT * FROM posts ORDER BY seq")
            ]
            counts = {
                str(r["run_id"]): r["post_count"] for r in conn.execute("SELECT * FROM board_meta")
            }
        conn.close()
        return dict(
            runners=runners, shards=shards, leases=leases, tokens=tokens, posts=posts, counts=counts
        )


def expected_rows(z: Fields) -> Fields:
    runs = {r: z[r] for r in core.RUNS}
    return dict(
        runners={r: x["runner"] for r, x in runs.items()},
        shards={r: (x["start"], x["cap"], x["spent"]) for r, x in runs.items() if x["start"] >= 0},
        leases=[
            (x["rid"], x["exclusive"], x["state"], x["since"], x["until"]) for x in z["leases"]
        ],
        tokens=[(t["rid"], t["lease"], t["revoked"]) for t in z["tokens"]],
        posts=[(p["rid"], p["author"], p["digest"], p["at"]) for p in z["posts"]],
        counts={r: x["count"] for r, x in runs.items()},
    )


def drive(path: Path, worlds: list[core.World], *, fleet: bool = False) -> int:
    """Return how many leading worlds the stores reproduce, decision and rows alike."""
    stores = Stores(path, fleet=fleet)
    try:
        for i, world in enumerate(worlds):
            accepted = i == 0 or stores.apply(world.last)
            if accepted != (world.outcome == "ok") or stores.rows() != expected_rows(fields(world)):
                return i
        for run, board in stores.boards.items():
            with sqlite3.connect(path) as conn:
                tail = conn.execute("SELECT max(seq) FROM posts").fetchone()[0] or 0
            conn.close()
            assert board.checkpoint().post_count == worlds[-1].state.board(run).count <= tail
        return len(worlds)
    finally:
        stores.close()


def test_traces_replay_through_the_reducer_and_the_stores(tmp_path: Path) -> None:
    out = f"--out-itf={tmp_path}/trace_{{seq}}.json"
    assert simulate("--max-samples=100", "--n-traces=100", out) == 0
    paths = sorted(tmp_path.glob("trace_*.json"))
    assert len(paths) == 100
    seen: set[tuple[str, str]] = set()
    for i, path in enumerate(paths):
        worlds: list[core.World] = []
        replay_itf_trace(core.Lifecycle(), path.read_text(), visit=worlds.append)
        assert len(worlds) == 41
        assert drive(tmp_path / f"{i}.sqlite3", worlds) == 41, path
        assert drive(tmp_path / f"{i}-fleet.sqlite3", worlds, fleet=True) == 41, path
        seen |= {(w.last.op, w.outcome) for w in worlds}
    assert {
        ("acquire", "ok"),
        ("acquire", "conflict"),
        ("takeover", "ok"),
        ("place", "replaced"),
        ("restart", "ok"),
        ("reopen", "ok"),
        ("finding", "ok"),
        ("finding", "stale"),
        ("dead_end", "ok"),
        ("mismatch", "receipt_mismatch"),
        ("spend", "over_budget"),
        ("place", "cap_below_spend"),
    } <= seen


def script(*steps: tuple[core.Action, str]) -> list[core.World]:
    machine = core.Lifecycle()
    worlds = [machine.initial()]
    for action, outcome in steps:
        assert action in set(machine.actions(worlds[-1])), action
        worlds.append(machine.step(worlds[-1], action))
        assert worlds[-1].outcome == outcome, action
        assert all(invariants(fields(worlds[-1])).values())
    return worlds


A = core.Action
TICK = (A("tick"), "ok")
PLACE_A = (A("place", "a", 0, n=1), "ok")
PLACE_B = (A("place", "b", 0, n=1), "ok")
LEASE_A = (A("acquire", "a", key="scoped"), "ok")
LEASE_B = (A("acquire", "b", key="scoped"), "ok")


def bind(run: str, lease: int) -> tuple[core.Action, str]:
    return A("bind", run, lease), "ok"


def post(token: int, digest: str, outcome: str, op: str = "finding", run: str = "a") -> Any:
    return A(op, run, token, digest), outcome


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param(
            [
                *(PLACE_A, LEASE_A, bind("a", 1), post(1, "x", "ok"), TICK, TICK),
                *((A("acquire", "a", key="scoped"), "conflict"), TICK, post(1, "y", "stale")),
                *(LEASE_A, bind("a", 2), post(1, "y", "stale"), post(2, "y", "ok")),
            ],
            id="reconnect-after-expiry",
        ),
        pytest.param(
            [
                *(PLACE_A, LEASE_A, bind("a", 1), post(1, "x", "ok"), post(1, "y", "rate_limited")),
                *(TICK, post(1, "x", "duplicate"), post(1, "x", "ok", "dead_end")),
                *(post(1, "x", "duplicate", "dead_end"), TICK, post(1, "x", "ok")),
            ],
            id="duplicate-then-window-elapsed",
        ),
        pytest.param(
            [
                *(PLACE_A, PLACE_B, LEASE_A, LEASE_B, bind("a", 1), bind("b", 2)),
                *((A("restart", "a"), "ok"), post(1, "x", "stale"), post(2, "x", "ok", run="b")),
                *((A("restart", "b"), "ok"), post(2, "y", "stale", run="b")),
            ],
            id="scoped-restart-keeps-peer",
        ),
        pytest.param(
            [
                *(PLACE_A, PLACE_B, LEASE_A, LEASE_B, bind("a", 1), bind("b", 2)),
                *((A("restart", "*"), "ok"), post(1, "x", "stale"), post(2, "x", "stale", run="b")),
            ],
            id="unscoped-restart-retires-all",
        ),
        pytest.param(
            [
                *(PLACE_A, PLACE_B, (A("acquire", "a", key="exclusive"), "ok")),
                *((A("acquire", "b", key="scoped"), "conflict"), TICK, TICK, TICK, LEASE_B),
                (A("acquire", "a", key="exclusive"), "conflict"),
            ],
            id="exclusive-blocks-peer-until-expiry",
        ),
        pytest.param(
            [
                *(PLACE_A, LEASE_A, bind("a", 1), (A("place", "a", 1, n=1), "ok")),
                *(post(1, "x", "stale"), PLACE_A, LEASE_A, post(1, "x", "stale"), bind("a", 2)),
                *(post(2, "x", "receipt_mismatch", "mismatch"), (A("reopen", "a"), "ok")),
                post(2, "x", "stale"),
            ],
            id="displacement-mismatch-and-reopen",
        ),
        pytest.param(
            [
                *(
                    (A("place", "a", 0, n=2), "ok"),
                    (A("spend", "a"), "ok"),
                    (A("spend", "a"), "ok"),
                ),
                *((A("spend", "a"), "over_budget"), (A("place", "a", 0, n=1), "cap_below_spend")),
                ((A("place", "a", 1, n=2)), "ok"),
            ],
            id="budget",
        ),
    ],
)
def test_named_schedules(tmp_path: Path, steps: list[tuple[core.Action, str]]) -> None:
    worlds = script(*steps)
    assert drive(tmp_path / "named.sqlite3", worlds) == len(worlds)
    assert drive(tmp_path / "fleet.sqlite3", worlds, fleet=True) == len(worlds)


# ---------------------------------------------------------------------------
# Negative controls
# ---------------------------------------------------------------------------

Guard = Callable[..., bool]


def steal(real: Guard) -> Guard:
    def fn(held: core.Lease, wanted: core.Lease) -> bool:
        return held.who.run != wanted.who.run and real(held, wanted)

    return fn


def ignore_peer(real: Guard) -> Guard:
    def fn(held: core.Lease, wanted: core.Lease) -> bool:
        return held.who.run == wanted.who.run and real(held, wanted)

    return fn


def never(real: Guard) -> Guard:
    def fn(*_args: Any) -> bool:
        return False

    return fn


def always(real: Guard) -> Guard:
    def fn(*_args: Any) -> bool:
        return True

    return fn


def ignore_revocation(real: Guard) -> Guard:
    def fn(token: core.Token | None, lease: core.Lease | None, run: str, now: float) -> bool:
        fixed = replace(token, revoked=False) if token is not None else None
        return real(fixed, lease, run, now)

    return fn


def ignore_retirement(real: Guard) -> Guard:
    def fn(token: core.Token | None, lease: core.Lease | None, run: str, now: float) -> bool:
        fixed = replace(lease, state="active") if lease is not None else None
        return real(token, fixed, run, now)

    return fn


def ignore_expiry(real: Guard) -> Guard:
    def fn(token: core.Token | None, lease: core.Lease | None, run: str, now: float) -> bool:
        fixed = replace(lease, expires=float("inf")) if lease is not None else None
        return real(token, fixed, run, now)

    return fn


def allow_overspend(real: Guard) -> Guard:
    def fn(cap: int, spent: int, delta: int = 0) -> bool:
        return delta > 0 or real(cap, spent, delta)

    return fn


def allow_low_cap(real: Guard) -> Guard:
    def fn(cap: int, spent: int, delta: int = 0) -> bool:
        return delta == 0 or real(cap, spent, delta)

    return fn


def fence_everyone(real: Guard) -> Guard:
    def fn(held: core.Lease, owner: str | None) -> bool:
        return real(held, None)

    return fn


def keep_tokens(real: Guard) -> Guard:
    def fn(event: core.Reopen | core.Revoke, token: core.Token) -> bool:
        return not isinstance(event, core.Reopen) and real(event, token)

    return fn


UNIQUE = "inv_unique_live_lease_per_slot"
STALE = "inv_stale_write_rejected"
DUPLICATE = "inv_no_duplicate_finding_in_window"
CHAIN = "inv_chain_and_budget_monotone"
RESTART = "inv_restart_fences_prior_generation"


def counterexample(tmp_path: Path, fault: str, target: str) -> str:
    """A Quint trace of the faulty step that breaks ``target`` and that the real core refuses."""
    path = tmp_path / "fault.json"
    flags = ("--max-samples=2000", f"--step={fault}Step", f"--invariant={target}")
    assert simulate(*flags, f"--out-itf={path}") == 1
    text = path.read_text()
    good: list[core.World] = []
    with pytest.raises(ValueError, match="step "):
        replay_itf_trace(core.Lifecycle(), text, visit=good.append)
    # The first edge the reducer refuses is the last one: earlier steps are all legal.
    assert len(good) == len(load(path)) - 1
    checks = invariants(load(path)[-1]["s"])
    assert not checks.pop(target)
    assert all(checks.values()), checks
    return text


@pytest.mark.parametrize(
    ("fault", "target", "guard", "mutate", "sql_backstop"),
    [
        ("steal", UNIQUE, "conflicts", steal, True),
        ("peer", UNIQUE, "conflicts", ignore_peer, False),
        ("displace", UNIQUE, "displaced", never, False),
        ("revoked", STALE, "authorizes", ignore_revocation, False),
        ("retired", STALE, "authorizes", ignore_retirement, False),
        ("expired", STALE, "authorizes", ignore_expiry, False),
        ("receipt", STALE, "evidence_matches", always, False),
        ("duplicate", DUPLICATE, "duplicate", never, False),
        ("burst", DUPLICATE, "rate_limited", never, False),
        ("overspend", CHAIN, "affordable", allow_overspend, True),
        ("cap", CHAIN, "affordable", allow_low_cap, True),
        ("unchecked", RESTART, "current_runner", always, False),
        ("cleanup", RESTART, "current_runner", always, False),
        ("survive", RESTART, "fenced", never, False),
        ("wide", RESTART, "fenced", fence_everyone, False),
        ("keepTokens", RESTART, "revokes", keep_tokens, False),
    ],
)
def test_dropped_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    target: str,
    guard: str,
    mutate: Callable[[Guard], Guard],
    sql_backstop: bool,
) -> None:
    """Dropping one core guard turns the Quint counterexample into real store behavior."""
    text = counterexample(tmp_path, fault, target)
    monkeypatch.setattr(core, guard, mutate(getattr(core, guard)))
    worlds: list[core.World] = []
    replay_itf_trace(core.Lifecycle(), text, visit=worlds.append)
    assert not invariants(fields(worlds[-1]))[target]
    # The stores follow the mutated core into the bad state, so they hold no second copy
    # of the guard. Only a unique index and the spend CHECK stop the last step themselves.
    for fleet in (False, True):
        reproduced = drive(tmp_path / f"fault-{fleet}.sqlite3", worlds, fleet=fleet)
        assert reproduced == len(worlds) - int(sql_backstop)


@pytest.mark.parametrize("fault", ["forget", "fork", "leak"])
def test_faulty_update(tmp_path: Path, fault: str) -> None:
    counterexample(tmp_path, fault, CHAIN)


def test_previous_handles_are_fenced_even_with_successor_credentials(tmp_path: Path) -> None:
    worlds = script(
        PLACE_A,
        PLACE_B,
        LEASE_A,
        bind("a", 1),
        (A("takeover", "a"), "ok"),
        (A("place", "a", n=2), "replaced"),
        (A("spend", "a"), "replaced"),
        (LEASE_A[0], "replaced"),
        (replace(LEASE_A[0], held=2), "ok"),
        (A("release", "a", 2), "replaced"),
        (A("bind", "a", 2), "replaced"),
        (A("bind", "a", 2, held=2), "ok"),
        (A("revoke", "a", 2), "replaced"),
        post(2, "x", "replaced"),
        post(2, "x", "replaced", "dead_end"),
        (A("finding", "a", 2, "x", held=2), "ok"),
        (A("dead_end", "a", 2, "x", held=2), "ok"),
        (A("spend", "b"), "ok"),
        (A("release", "*", 2), "ok"),
        (A("acquire", "a", key="exclusive"), "ok"),
    )
    for fleet in (False, True):
        assert drive(tmp_path / f"previous-{fleet}.sqlite3", worlds, fleet=fleet) == len(worlds)
    stores = Stores(tmp_path / "errors.sqlite3")
    try:
        for world in worlds[1:]:
            if world.outcome == "ok":
                assert stores._apply(world.last)
            elif world.last.op in ("release", "revoke"):
                assert not stores._apply(world.last)
            else:
                with pytest.raises(RunnerReplacedError):
                    stores._apply(world.last)
    finally:
        stores.close()


def test_board_chain_verifies_after_refusals(tmp_path: Path) -> None:
    stores = Stores(tmp_path / "chain.sqlite3")
    try:
        for action, outcome in (PLACE_A, LEASE_A, bind("a", 1)):
            assert stores.apply(action) == (outcome == "ok")
        board = stores.boards["a"]
        assert stores.apply(A("finding", "a", 1, "x"))
        head = board.checkpoint()
        for op in ("finding", "mismatch"):
            assert not stores.apply(A(op, "a", 1, "x"))
            assert board.checkpoint() == head
        assert stores.apply(A("dead_end", "a", 1, "x"))
        assert board.checkpoint().post_count == head.post_count + 1
        posts = board.read_posts(stores.tokens[0], since_seq=0)
        assert verify_chain(posts, KEY.public_key_hex, board.checkpoint())
    finally:
        stores.close()


GOOD = core.Evidence("failure", ("t1", "p"), ("t1", "p"), "fail")


@pytest.mark.parametrize(
    "evidence",
    [
        None,
        ("failure", ("t1", "p"), ("t1", "p"), "fail"),
        replace(GOOD, attempt=cast(Any, None), receipt=cast(Any, None)),
        replace(GOOD, attempt=("", "p"), receipt=("", "p")),
        replace(GOOD, attempt=cast(Any, ("t1",)), receipt=cast(Any, ("t1",))),
        replace(GOOD, verdict=cast(Any, None)),
        replace(GOOD, kind=cast(Any, [])),
        replace(GOOD, kind="bogus"),
        replace(GOOD, verdict="bogus"),
    ],
)
def test_receipt_note_without_evidence_never_reaches_the_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, evidence: Any
) -> None:
    stores = Stores(tmp_path / "evidence.sqlite3")
    try:
        for action in (PLACE_A[0], LEASE_A[0], bind("a", 1)[0], A("finding", "a", 1, "x")):
            assert stores.apply(action)
        board = stores.boards["a"]
        rows, head = stores.rows(), board.checkpoint()

        def no_transaction(**_kwargs: Any) -> Any:
            raise AssertionError("opened a transaction")

        with monkeypatch.context() as patch:
            patch.setattr(board, "_write_tx", no_transaction)
            for _ in range(2):
                with pytest.raises(BoardError, match="receipt evidence"):
                    board.post_receipt_note(
                        stores.tokens[0],
                        "same dead end",
                        evidence=evidence,
                        channel="dead-ends",
                        tags=("failure",),
                    )
                assert stores.rows() == rows and board.checkpoint() == head
        assert stores.apply(A("dead_end", "a", 1, "x"))
        assert board.checkpoint().post_count == head.post_count + 1
    finally:
        stores.close()


def test_reopen_revokes_without_scanning_the_token_tuple(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The write lock is held during a reopen, so persisting must not search per token."""
    stores = Stores(tmp_path / "reopen.sqlite3")
    try:
        for action in (PLACE_A[0], LEASE_A[0], bind("a", 1)[0]):
            assert stores.apply(action)

        def scan(*_args: Any) -> Any:
            raise AssertionError("linear token search")

        with monkeypatch.context() as patch:
            patch.setattr(core.State, "token", scan)
            assert stores.apply(A("reopen", "a"))
        assert stores.rows()["tokens"] == [("a", 1, True)]
    finally:
        stores.close()


def test_fleet_board_production_wiring_matches_core(tmp_path: Path) -> None:
    """FleetBoard with its own stores: every verdict, both kinds, foreign and stale receipts."""
    problem = _problem_stub()
    foreign = problem.model_copy(update={"problem_id": "another-problem"})
    path, now = tmp_path / "fleet.sqlite3", [time.time()]
    config = FleetBoardConfig(path, KEY, cohort_id="c", board_scope="shared")
    fleet = FleetBoard(config, "a", sanitize_untrusted_hint)
    fleet.store._clock = fleet._coord._clock = lambda: now[0]
    limits = core.Limits(0, 300)
    member = core.member("a")
    lease = core.Lease("l1", member, 0, now[0], now[0] + config.lease_ttl_s)
    state = core.State(now[0])
    for event in (
        core.Place("a", core.Shard("a", "n", "c", 0, config.max_slots_per_node, 0)),
        core.Acquire("a", lease),
        core.Bind("t", "l1", member),
    ):
        decision = core.transition(state, event)
        assert decision.accepted
        state = decision.state
    signed = {
        "failure": (Verdict.FAIL, Verdict.REJECTED_HOSTILE, Verdict.REJECTED_VACUOUS),
        "frontier": (Verdict.PASS,),
    }
    accepted = [(kind, verdict) for kind, allowed in signed.items() for verdict in allowed]
    receipts: dict[tuple[str, Verdict], Any] = {}
    stored: list[tuple[str, str, float]] = []
    try:
        episode = fleet.open_episode(
            lease_id="l1", agent_id="a", vm_id="a", node_id="n", slot_index=0
        )
        mine, other = _attempt(problem, "mine"), _attempt(problem, "other")

        def check(kind: str, verdict: Verdict, receipt: Any, want: str) -> None:
            nonlocal state
            evidence = core.Evidence(
                kind,
                (mine.attempt_id, problem.problem_id),
                (receipt.attempt_id, receipt.problem_id),
                verdict.value,
            )
            event = core.Projection("a", "t", f"{kind}:{verdict.value}", evidence, limits)
            decision = core.transition(replace(state, now=now[0]), event)
            assert decision.outcome == want, (kind, verdict)
            write = fleet.post_failure if kind == "failure" else fleet.post_frontier_improvement
            before = fleet.store.checkpoint()
            if want in ("stale", "duplicate"):
                error = BoardAuthError if want == "stale" else BoardValidationError
                with pytest.raises(error):
                    write(episode, mine, receipt)
            else:
                post = write(episode, mine, receipt)
                assert (post is not None) == decision.accepted
                if post is not None:
                    stored.append((core.COORDINATOR, post.body, now[0]))
            state = decision.state
            after = fleet.store.checkpoint()
            assert after.post_count == state.board("a").count
            assert (after == before) == (not decision.accepted)
            conn = sqlite3.connect(path)
            rows = conn.execute("SELECT agent_id, body, event_ts FROM posts ORDER BY seq")
            assert rows.fetchall() == stored
            conn.close()

        for kind in signed:
            for verdict in Verdict:
                for source, attempt_id in (
                    (problem, other.attempt_id),
                    (foreign, mine.attempt_id),
                    (problem, mine.attempt_id),
                ):
                    # A metric on every verdict, so only the evidence rule can refuse.
                    receipt = _receipt(source, attempt_id, verdict).model_copy(
                        update={"metric_value": 2.0}
                    )
                    own = source is problem and attempt_id == mine.attempt_id
                    good = own and (kind, verdict) in accepted
                    check(kind, verdict, receipt, "ok" if good else "receipt_mismatch")
                    receipts[kind, verdict] = receipt
        for kind, verdict in accepted:
            check(kind, verdict, receipts[kind, verdict], "duplicate")
        now[0] += limits.window + 1
        for kind, verdict in accepted:
            check(kind, verdict, receipts[kind, verdict], "ok")
        posts = fleet.store.read_posts(episode.token, since_seq=0)
        assert verify_chain(posts, KEY.public_key_hex, fleet.store.checkpoint())
        now[0] += limits.window + 1
        fleet.close_episode(episode)
        for event in (core.Revoke("a", token_id="t"), core.Release("a", "l1")):
            state = core.transition(state, event).state
        for kind, verdict in accepted:
            check(kind, verdict, receipts[kind, verdict], "stale")
    finally:
        fleet.close()
