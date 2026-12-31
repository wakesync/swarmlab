"""Seeded simulation of the coordinator stores and the signed board on real SQLite files.

Owners are real processes with the real ``CoordinatorStateStore`` and ``BoardStore``. The
schedule kills them with SIGKILL at a chosen SQL statement, cuts the last commit out of the
WAL, pauses them right before they take the write lock, and lets a replaced owner come back.
Only the clock, the ids and the signing key are supplied, through public parameters.

The oracle shares no code with production. ``Model`` says what each request must do, ``audit``
reads the rows with plain SQL, and the hash chain and the Ed25519 signatures are recomputed here.

Not covered: power loss (the stores use WAL with ``synchronous=NORMAL``), a clock that runs
backwards, and the unscoped coordinator store.

A replaced owner may no longer place, acquire, bind, spend or post. Test each operation
in isolation (owner), inside schedules (store), and alongside model calls (dst_fleet_sim).

    python -B tests/dst_board_sim.py store|sweep|owner|concurrent|server FIRST_SEED [LAST_SEED]
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import signal
import sqlite3
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any

from swarmlab.cluster.board import BoardCheckpoint, BoardError, BoardStore, verify_chain
from swarmlab.cluster.config import (
    ClusterRosterConfig,
    NodeConfig,
    NodeHeartbeatPayload,
    NodeTelemetry,
)
from swarmlab.cluster.coordinator import (
    ClusterCoordinatorServer,
    CoordinatorStateStore,
    ShardPlacement,
)
from swarmlab.contracts.ed25519 import keypair_from_seed
from swarmlab.core.cluster_coordinator import Evidence

FORK = mp.get_context("fork")
KEY = keypair_from_seed(bytes(range(32)))
FOREIGN_KEY = keypair_from_seed(bytes(range(32, 64)))
WAIT_S = 60.0
RUNS = ("run-a", "run-b")
NODE, COHORT, SLOTS = "n", "c", 3
GENESIS = "0" * 64
SPECTATOR = "spectator-token"
ONE_RUNNER_PER_RUN = True
# What a replaced owner may not do. ``spend`` names no open call, so it is always a new charge.
# There is no renewal yet. Releasing a lease and revoking a token only take rights away and are
# part of the cleanup of a replaced runner, so they are not judged.
OWNER_ONLY = (
    *("place", "acquire", "bind", "spend"),
    *("finding", "note", "milestone", "coordinator_note"),
)

type Op = dict[str, Any]
type Row = dict[str, Any]


class Violation(AssertionError):
    """A broken property. ``prop`` is one of crash, lease, dedupe, budget, chain, replay."""

    def __init__(self, prop: str, detail: str) -> None:
        super().__init__(f"property={prop}: {detail}")
        self.prop, self.detail = prop, detail


def require(ok: bool, prop: str, detail: object) -> None:
    if not ok:
        raise Violation(prop, str(detail))


def trace_digest(trace: list[Any]) -> str:
    return hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Oracle, part 1: signatures (RFC 8032) and the hash chain, from raw rows
# ---------------------------------------------------------------------------

_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, -1, _P) % _P
type _Point = tuple[int, int, int, int]


def _add(a: _Point, b: _Point) -> _Point:
    p, q = (a[1] - a[0]) * (b[1] - b[0]) % _P, (a[1] + a[0]) * (b[1] + b[0]) % _P
    r, s = 2 * a[3] * b[3] * _D % _P, 2 * a[2] * b[2] % _P
    e, f, g, h = q - p, s - r, s + r, q + p
    return e * f % _P, g * h % _P, f * g % _P, e * h % _P


def _times(n: int, point: _Point) -> _Point:
    total: _Point = (0, 1, 1, 0)
    while n:
        if n & 1:
            total = _add(total, point)
        point, n = _add(point, point), n >> 1
    return total


def _point(raw: bytes) -> _Point | None:
    y = int.from_bytes(raw, "little")
    sign, y = y >> 255, y & (1 << 255) - 1
    x2 = (y * y - 1) * pow(_D * y * y + 1, -1, _P) % _P
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P:
        x = x * pow(2, (_P - 1) // 4, _P) % _P
    if y >= _P or (x * x - x2) % _P or (x == 0 and sign):
        return None
    x = _P - x if x & 1 != sign else x
    return x, y, 1, x * y % _P


_BASE = _point((4 * pow(5, -1, _P) % _P).to_bytes(32, "little"))


@cache
def signature_ok(public: bytes, message: bytes, signature: bytes) -> bool:
    if len(public) != 32 or len(signature) != 64:
        return False
    a, r, s = _point(public), _point(signature[:32]), int.from_bytes(signature[32:], "little")
    if _BASE is None or a is None or r is None or s >= _L:
        return False
    k = int.from_bytes(hashlib.sha512(signature[:32] + public + message).digest(), "little") % _L
    left, right = _times(s, _BASE), _add(r, _times(k, a))
    return all((left[i] * right[2] - right[i] * left[2]) % _P == 0 for i in (0, 1))


def query(path: Path, sql: str, **options: Any) -> list[Row]:
    """Rows as committed, read without any production code."""
    with closing(sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True, **options)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(sql)]


def _canonical(value: Row) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


_SIGNED = (
    *("seq", "prev_post_sha256", "run_id", "created_at", "agent_id", "vm_id"),
    *("cohort_id", "node_id", "role", "board_scope", "channel", "body"),
)


def signed_fields(row: Row) -> Row:
    signed = {name: row[name] for name in _SIGNED}
    return signed | {"tags": json.loads(row["tags_json"]), "pinned": bool(row["pinned"])}


def signed_message(row: Row) -> bytes:
    return _canonical({"domain": "swarmlab:board-post:v2", **signed_fields(row)})


def chain_head(posts: list[Row], run: str, public_hex: str) -> str:
    """Recompute one run's chain from its rows and return the head. Raises on any break."""
    head = GENESIS
    last = 0
    for row in posts:
        signed = signed_fields(row)
        where = f"run {run} post {row['seq']}"
        require(row["run_id"] == run and row["seq"] > last, "chain", f"{where}: order")
        require(row["prev_post_sha256"] == head, "chain", f"{where}: broken link")
        require(row["pubkey_hex"] == public_hex, "chain", f"{where}: foreign key")
        signature = bytes.fromhex(row["sig_hex"])
        good = signature_ok(bytes.fromhex(public_hex), signed_message(row), signature)
        require(good, "chain", f"{where}: bad signature")
        envelope = {"sig_hex": row["sig_hex"], "pubkey_hex": public_hex, **signed}
        head, last = hashlib.sha256(_canonical(envelope)).hexdigest(), row["seq"]
    return head


def audit_chains(path: Path, public_hex: str) -> dict[str, tuple[int, str]]:
    """Check every run's chain against its stored head. Returns ``run -> (count, head)``."""
    posts = query(path, "SELECT * FROM posts ORDER BY seq")
    heads: dict[str, tuple[int, str]] = {}
    for meta in query(path, "SELECT * FROM board_meta ORDER BY run_id"):
        run = meta["run_id"]
        mine = [row for row in posts if row["run_id"] == run]
        head = chain_head(mine, run, public_hex)
        stored = (meta["post_count"], meta["head_sha256"])
        require(stored == (len(mine), head), "chain", f"run {run}: stored head does not match")
        heads[run] = len(mine), head
    require(sum(n for n, _ in heads.values()) == len(posts), "chain", "posts without a run")
    return heads


def one_live_owner(path: Path, now: float) -> None:
    owners = Counter(
        (r["run_id"], r["node_id"], r["slot_index"])
        for r in query(path, "SELECT * FROM slot_leases WHERE state = 'active'")
        if r["acquired_at"] <= now < r["expires_at"]
    )
    require(all(n == 1 for n in owners.values()), "lease", f"two live owners: {owners}")


# ---------------------------------------------------------------------------
# Oracle, part 2: what every request must do
# ---------------------------------------------------------------------------


@dataclass
class Lease:
    name: str
    run: str
    slot: int
    agent: str
    until: int
    over: bool = False

    def live(self, now: int) -> bool:
        return not self.over and now < self.until


@dataclass
class Token:
    raw: str
    lease: Lease
    over: bool = False

    def valid(self, now: int) -> bool:
        return not self.over and self.lease.live(now)


@dataclass
class Post:
    run: str
    author: str
    body: str
    at: int
    pinned: bool = False

    @property
    def words(self) -> list[str]:
        return self.body.lower().split()


@dataclass
class Shard:
    start: int
    count: int
    cap: int
    spent: int = 0


@dataclass
class Verdict:
    """``refusal`` names the property that forbids the request, or is empty if it must succeed.

    ``effects`` holds one entry for each transaction, in commit order.
    """

    refusal: str = ""
    effects: list[Callable[[], None]] = field(default_factory=list[Callable[[], None]])


class Model:
    def __init__(self, interval: int, window: int) -> None:
        self.interval, self.window, self.now = interval, window, 1_000
        self.leases: dict[str, Lease] = {}
        self.tokens: dict[str, Token] = {}
        self.posts: list[Post] = []
        self.shards: dict[str, Shard] = {}
        self.current: dict[str, str] = {}

    def live(self, run: str) -> list[Lease]:
        return [x for x in self.leases.values() if x.run == run and x.live(self.now)]

    def valid(self, run: str) -> list[Token]:
        return [t for t in self.tokens.values() if t.lease.run == run and t.valid(self.now)]

    def repeated(self, run: str, author: str, body: str) -> bool:
        words = body.lower().split()
        return any(
            (p.run, p.author, p.pinned, p.words) == (run, author, False, words)
            and self.now - p.at <= self.window
            for p in self.posts
        )

    def judge(self, run: str, op: Op, owner: str) -> Verdict:
        shard = self.shards.get(run)
        if ONE_RUNNER_PER_RUN and op["do"] in OWNER_ONLY and self.current[run] != owner:
            return Verdict("lease")
        match op["do"]:
            case "open":

                def fence() -> None:
                    self.current[run] = owner
                    for lease in self.live(run):
                        lease.over = True

                def revoke() -> None:
                    for token in self.tokens.values():
                        token.over |= token.lease.run == run

                return Verdict(effects=[fence, revoke])
            case "place":
                spent = shard.spent if shard else 0
                if op["cap"] < spent:
                    return Verdict("budget")

                def place() -> None:
                    self.shards[run] = Shard(op["start"], op["count"], op["cap"], spent)
                    for lease in self.live(run):
                        lease.over = not 0 <= lease.slot - op["start"] < op["count"]

                return Verdict(effects=[place])
            case "acquire":
                inside = shard is not None and 0 <= op["slot"] - shard.start < shard.count
                held = any(x.slot == op["slot"] for x in self.live(run))
                if not inside or held or op["lease"] in self.leases:
                    return Verdict("lease")
                lease = Lease(op["lease"], run, op["slot"], op["agent"], op["until"])
                return Verdict(effects=[lambda: self.leases.update({lease.name: lease})])
            case "bind":
                lease = self.leases.get(op["lease"])
                bound = any(t.lease.agent == op["agent"] for t in self.valid(run))
                if lease is None or not lease.live(self.now) or bound:
                    return Verdict("lease")

                def bind() -> None:
                    # The dead tokens of this agent are cleared away.
                    for old in self.tokens.values():
                        old.over |= (old.lease.run, old.lease.agent) == (run, lease.agent)
                    self.tokens[op["token"]] = Token(op["token"], lease)

                return Verdict(effects=[bind])
            case "release":
                lease = self.leases[op["lease"]]
                return Verdict(effects=[lambda: setattr(lease, "over", True)])
            case "revoke":
                token = self.tokens[op["token"]]
                return Verdict(effects=[lambda: setattr(token, "over", True)])
            case "spend":
                if shard is None or shard.spent + op["micros"] > shard.cap:
                    return Verdict("budget")
                spent = shard.spent + op["micros"]
                return Verdict(effects=[lambda: setattr(shard, "spent", spent)])
            case "milestone" | "coordinator_note":
                pinned = op["do"] == "milestone"
                return self._posted(Post(run, "coordinator", op["body"], self.now, pinned))
            case "read":
                return Verdict("" if self.tokens[op["token"]].valid(self.now) else "lease")
            case "finding" | "note":
                token = self.tokens[op["token"]]
                if not token.valid(self.now):
                    return Verdict("lease")
                if op.get("foreign_receipt"):
                    return Verdict("chain")
                author = token.lease.agent if op["do"] == "finding" else "coordinator"
                if self.repeated(run, author, op["body"]):
                    return Verdict("dedupe")
                own = [p for p in self.posts if (p.run, p.author, p.pinned) == (run, author, False)]
                if op["do"] == "finding" and own and self.now - own[-1].at < self.interval:
                    return Verdict("dedupe")
                return self._posted(Post(run, author, op["body"], self.now))
            case other:
                raise ValueError(other)

    def _posted(self, post: Post) -> Verdict:
        return Verdict(effects=[lambda: self.posts.append(post)])


# ---------------------------------------------------------------------------
# An owner process with the real stores
# ---------------------------------------------------------------------------


@dataclass
class Plan:
    """What happens to the current request in this process."""

    kill_at: int = 0  # Statement number, 0 for never, COMMIT for the first commit.
    edge: str = "before"
    pause: bool = False
    statements: int = 0
    commits: int = 0


COMMIT = -1


class Hooks:
    plan = Plan()
    commits = 0  # Of this process, on any database.
    now = 0.0
    pipe: Any = None


class HookedConnection(sqlite3.Connection):
    """The real connection. It only reports statement boundaries to the plan."""

    def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
        plan = Hooks.plan
        plan.statements += 1
        mine = COMMIT if plan.kill_at == COMMIT and sql == "COMMIT" else plan.statements
        if plan.pause and sql == "BEGIN IMMEDIATE":
            plan.pause = False
            Hooks.pipe.send(("paused", 0, None))
            Hooks.now = receive(Hooks.pipe)
        if (mine, "before") == (plan.kill_at, plan.edge):
            die()
        cursor = super().execute(sql, parameters)
        plan.commits += sql == "COMMIT"
        Hooks.commits += sql == "COMMIT"
        if (mine, "after") == (plan.kill_at, plan.edge):
            die()
        return cursor


def hook_connections() -> None:
    """In this process only: every new SQLite connection reports to the plan."""
    real = sqlite3.connect

    def connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        return real(*args, **{"factory": HookedConnection, **kwargs})

    sqlite3.__dict__["connect"] = connect


def die() -> None:
    Hooks.pipe.send(("killed", Hooks.plan.commits, Hooks.commits))
    os.kill(os.getpid(), signal.SIGKILL)


def receive(pipe: Any) -> Any:
    if not pipe.poll(WAIT_S):
        raise TimeoutError("peer process is silent")
    return pipe.recv()


def _utc(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, UTC)


class Stores:
    def __init__(self, path: Path, run: str, interval: int, window: int) -> None:
        self.run = run
        self.coord = CoordinatorStateStore(path, run_id=run, clock=lambda: Hooks.now)
        self.board = BoardStore(
            path,
            run_id=run,
            keypair=KEY,
            min_post_interval_seconds=interval,
            duplicate_window_seconds=window,
            clock=lambda: Hooks.now,
            utc_now=lambda: _utc(Hooks.now),
        )

    def perform(self, op: Op) -> Any:
        run, coord, board = self.run, self.coord, self.board
        match op["do"]:
            case "place":
                shard = ShardPlacement(
                    run_id=run,
                    node_id=NODE,
                    cohort_id=COHORT,
                    slot_start=op["start"],
                    slot_count=op["count"],
                    estimated_ram_gib=1.0,
                    budget_cap_micros=op["cap"],
                    cgroup_cpu_weight=100,
                    cgroup_cpu_quota_pct=100,
                )
                coord.register_placements([shard])
            case "acquire":
                coord.acquire_lease(
                    lease_id=op["lease"],
                    run_id=run,
                    node_id=NODE,
                    slot_index=op["slot"],
                    cohort_id=COHORT,
                    agent_id=op["agent"],
                    vm_id=op["agent"],
                    expires_at=_utc(op["until"]),
                )
            case "bind":
                board.register_slot(
                    lease_id=op["lease"],
                    agent_id=op["agent"],
                    vm_id=op["agent"],
                    cohort_id=COHORT,
                    node_id=NODE,
                    board_scope="shared",
                    role="researcher",
                    slot_token=op["token"],
                )
            case "release":
                coord.release_lease(op["lease"])
            case "revoke":
                board.revoke_slot(op["token"])
            case "spend":
                coord.record_shard_spend(run, NODE, COHORT, op["micros"] / 1_000_000)
            case "finding":
                return board.post_message(op["token"], op["body"], tags=op["tags"]).seq
            case "note":
                attempt = ("attempt-1", "problem")
                receipt = ("attempt-2" if op["foreign_receipt"] else "attempt-1", "problem")
                return board.post_receipt_note(
                    op["token"],
                    op["body"],
                    evidence=Evidence("failure", attempt, receipt, "fail"),
                    channel="dead-ends",
                    tags=op["tags"],
                ).seq
            case "milestone":
                return board.post_milestone(op["body"]).seq
            case "coordinator_note":
                return board.post_coordinator_note(op["body"], channel="dead-ends", tags=()).seq
            case "read":
                posts = board.read_posts(op["token"], since_seq=0, limit=100)
                return [[p.agent_id, p.body] for p in posts]
            case other:
                raise ValueError(other)
        return None


def _owner_main(pipe: Any, path: Path, run: str, interval: int, window: int) -> None:
    hook_connections()
    Hooks.pipe = pipe
    stores: Stores | None = None
    while True:
        op, Hooks.now, Hooks.plan = receive(pipe)
        if op["do"] == "exit":
            if stores is not None:
                stores.board.close()
                stores.coord.close()
            return
        try:
            result = None
            if stores is None:
                stores = Stores(path, run, interval, window)
            else:
                result = stores.perform(op)
        except (ValueError, KeyError) as exc:
            pipe.send(("refused", Hooks.plan.commits, type(exc).__name__))
        except sqlite3.IntegrityError as exc:
            # A constraint had to stop what the code should have refused.
            pipe.send(("constraint", Hooks.plan.commits, str(exc)))
        else:
            pipe.send(("ok", Hooks.plan.commits, result))


class Owner:
    """One generation of a run's coordinator, in its own process."""

    def __init__(self, path: Path, run: str, name: str, interval: int, window: int) -> None:
        self.name = name
        self.pipe, child = FORK.Pipe()
        args = (child, path, run, interval, window)
        self.process = start(_owner_main, args)
        child.close()

    def send(self, op: Op, now: float, plan: Plan) -> None:
        self.pipe.send((op, now, plan))

    def reply(self) -> tuple[str, int, Any]:
        status, commits, value = receive(self.pipe)
        if status == "killed":
            self.process.join(WAIT_S)
            assert self.process.exitcode == -signal.SIGKILL
            self.pipe.close()
        return status, commits, value

    def close(self) -> None:
        if self.process.is_alive():
            self.pipe.send(({"do": "exit"}, 0.0, Plan()))
            self.process.join(WAIT_S)
        assert self.process.exitcode in (0, -signal.SIGKILL), self.process.exitcode
        self.pipe.close()


STARTED: list[Any] = []


def start(target: Callable[..., None], args: tuple[Any, ...]) -> Any:
    """Every process of a simulation starts here, so that a leak can be found."""
    process = FORK.Process(target=target, args=args, daemon=True)
    process.start()
    STARTED.append(process)
    return process


def stop(process: Any) -> None:
    """End one process that a simulation started, and no other."""
    if process.is_alive():
        process.kill()
    process.join(WAIT_S)
    assert process.exitcode is not None, "a process cannot be stopped"


# ---------------------------------------------------------------------------
# The schedule
# ---------------------------------------------------------------------------

WEIGHTS = {
    "tick": 12,
    "place": 4,
    "acquire": 14,
    "bind": 14,
    "finding": 26,
    "note": 10,
    "milestone": 3,
    "release": 4,
    "revoke": 3,
    "spend": 6,
    "read": 6,
    "takeover": 5,
    "expire_in_flight": 4,
    "race": 8,
}


class StoreSim:
    def __init__(self, seed: int, root: Path) -> None:
        self.rng = random.Random(f"store:{seed}")
        self.path = root / "board.sqlite3"
        self.interval = self.rng.choice((0, 0, 2))
        self.window = self.rng.choice((10, 30))
        self.model = Model(self.interval, self.window)
        self.owner: dict[str, Owner | None] = dict.fromkeys(RUNS)
        self.late: dict[str, Owner | None] = dict.fromkeys(RUNS)
        self.started: list[Owner] = []
        self.names = 0
        self.trace: list[Any] = []
        self.counts: Counter[str] = Counter()
        self.resend: dict[str, Op] = {}

    def name(self, kind: str) -> str:
        self.names += 1
        return f"{kind}-{self.names}"

    # -- one request ------------------------------------------------------

    def deliver(
        self,
        run: str,
        owner: Owner,
        op: Op,
        plan: Plan | None = None,
        *,
        tear: float | None = None,
        meanwhile: Callable[[], None] | None = None,
    ) -> str:
        """Send one request, let the plan act on it, and compare the result with the model."""
        plan = plan or Plan()
        size = self._wal_size()
        owner.send(op, self.model.now, plan)
        reply = owner.reply()
        if reply[0] == "paused":
            assert meanwhile is not None
            meanwhile()
            owner.pipe.send(float(self.model.now))
            reply = owner.reply()
            self.counts["paused"] += 1
        verdict = self.model.judge(run, op, owner.name)
        status, commits, value = reply
        effects = verdict.effects
        if status == "killed":
            effects = effects[:commits]
            if commits and len(verdict.effects) == 1 and self._tear(size, tear):
                effects = []
                status = "torn"
            self.counts["killed"] += 1  # Owner.reply has checked the exit signal.
            self.counts[f"killed_{'after' if commits else 'before'}_commit"] += 1
            for owners in (self.owner, self.late):
                owners[run] = None if owners[run] is owner else owners[run]
            if op["do"] in ("finding", "note"):
                self.resend[run] = op  # The client saw no answer and will ask again.
        else:
            want = "refused" if verdict.refusal else "ok"
            prop = verdict.refusal or "lease"
            require(status == want, prop, f"{owner.name} {op}: {status} {value}, expected {want}")
            self.counts[f"{op['do']}_{status}"] += 1
            if verdict.refusal:
                self.counts[f"refused_{verdict.refusal}"] += 1
        if not verdict.refusal:
            for effect in effects:
                effect()
        if op["do"] == "read" and status == "ok":
            seen = [[p.author, p.body] for p in self.model.posts if p.run == run]
            require(value == seen, "crash", f"a reader sees {value}, expected {seen}")
        heads = self.audit("crash" if status in ("killed", "torn") else "")
        self.trace.append([self.model.now, owner.name, op, status, commits, value, heads])
        return status

    def _wal_size(self) -> int:
        wal = Path(f"{self.path}-wal")
        return wal.stat().st_size if wal.exists() else 0

    def _tear(self, before: int, where: float | None) -> bool:
        """Cut inside the last commit, as if the process had died while it wrote the WAL."""
        after = self._wal_size()
        alone = all(o is None or not o.process.is_alive() for o in self._owners())
        if where is None or not alone or after <= before:
            return False
        os.truncate(f"{self.path}-wal", before + int((after - before) * where))
        self.counts["torn_commit"] += 1
        return True

    def _owners(self) -> list[Owner | None]:
        return [*self.owner.values(), *self.late.values()]

    def audit(self, blame: str) -> dict[str, tuple[int, str]]:
        """Compare the committed rows with the model and check the direct properties."""
        if not self.path.exists() or not query(
            self.path, "SELECT 1 FROM sqlite_master WHERE name = 'board_meta'"
        ):
            require(not self.model.leases, "crash", "the schema is gone")
            return {}
        now = self.model.now
        rows = query(self.path, "SELECT * FROM posts ORDER BY seq")
        found = [(r["run_id"], r["agent_id"], r["body"], bool(r["pinned"])) for r in rows]
        wanted = [(p.run, p.author, p.body, p.pinned) for p in self.model.posts]
        for i, later in enumerate(rows):
            for row in rows[:i]:
                same = all(row[k] == later[k] and not row["pinned"] for k in ("run_id", "agent_id"))
                again = same and row["body"].lower().split() == later["body"].lower().split()
                near = later["event_ts"] - row["event_ts"] <= self.window and not later["pinned"]
                require(not (again and near), "dedupe", f"stored twice: {later['body']!r}")
        require(found == wanted, blame or "crash", f"posts {found}, expected {wanted}")
        one_live_owner(self.path, now)
        leases = query(self.path, "SELECT * FROM slot_leases")
        live = {
            r["lease_id"]
            for r in leases
            if r["state"] == "active" and r["acquired_at"] <= now < r["expires_at"]
        }
        expected = {x.name for x in self.model.leases.values() if x.live(now)}
        require(live == expected, blame or "lease", f"live {live ^ expected} differ")
        # Also those whose lease is over: revoking them is a fence of its own.
        kept = {
            r["token_sha256"] for r in query(self.path, "SELECT * FROM slots WHERE revoked = 0")
        }
        tokens = {
            hashlib.sha256(t.raw.encode()).hexdigest()
            for t in self.model.tokens.values()
            if not t.over
        }
        require(kept == tokens, blame or "lease", "unrevoked slot tokens differ")
        spent = {
            r["run_id"]: (r["spent_micros"], r["budget_cap_micros"])
            for r in query(self.path, "SELECT * FROM shards")
        }
        books = {run: (s.spent, s.cap) for run, s in self.model.shards.items()}
        require(spent == books, blame or "budget", f"spent {spent}, expected {books}")
        require(all(s <= cap for s, cap in spent.values()), "budget", f"over the cap: {spent}")
        return audit_chains(self.path, KEY.public_key_hex)

    # -- the schedule -----------------------------------------------------

    def open(self, run: str, plan: Plan | None = None) -> str:
        """Start a new generation. A living predecessor stays around as the late owner."""
        previous = self.owner[run]
        if previous is not None:
            if (oldest := self.late[run]) is not None:
                oldest.close()
            self.late[run] = previous
            self.counts["takeover"] += 1
        fresh = Owner(self.path, run, self.name(run), self.interval, self.window)
        self.owner[run] = fresh
        self.started.append(fresh)
        return self.deliver(run, fresh, {"do": "open"}, plan)

    def seat(self, run: str, agent: str, slot: int, ttl: int = 20) -> str:
        """Lease ``slot`` for ``agent`` and bind a token. Returns the token."""
        lease, token = self.name("lease"), self.name("token")
        owner = self.owner[run]
        assert owner is not None
        until = self.model.now + ttl
        take: Op = {"do": "acquire", "lease": lease, "slot": slot, "agent": agent, "until": until}
        self.deliver(run, owner, take)
        self.deliver(run, owner, {"do": "bind", "lease": lease, "agent": agent, "token": token})
        return token

    def place(self, run: str) -> Op:
        start = self.rng.choice((0, 0, 0, 1))
        cap = self.rng.randint(0, 40)
        return {"do": "place", "start": start, "count": SLOTS - start, "cap": cap}

    def ask_again(self, run: str) -> None:
        """The client of a killed owner repeats its request under a new lease."""
        op = self.resend.pop(run)
        agent = self.model.tokens[op["token"]].lease.agent
        self.model.now += self.interval
        owner = self.owner[run]
        assert owner is not None
        self.deliver(run, owner, {"do": "place", "start": 0, "count": SLOTS, "cap": 1_000})
        token = self.seat(run, agent, 0)
        status = self.deliver(run, owner, op | {"token": token})
        self.counts[f"resent_{status}"] += 1

    def step(self) -> None:
        rng, model = self.rng, self.model
        run = rng.choice(RUNS)
        owner = self.owner[run]
        if owner is None:
            plan = Plan(rng.randint(1, 36), rng.choice(("before", "after")))
            if self.open(run, plan if rng.random() < 0.15 else None) == "ok" and run in self.resend:
                self.ask_again(run)
            return
        kind = rng.choices(list(WEIGHTS), list(WEIGHTS.values()))[0]
        late = self.late[run]
        if run not in model.shards:
            kind = "place"
        if kind == "takeover":
            self.open(run)
            return
        if kind == "tick":
            model.now += rng.choice((1, 1, 3, 9, 25))
            self.audit("")
            return
        if kind == "race":
            if late is not None:
                self.race(run, owner, late)
            return
        if kind == "expire_in_flight":
            self.expire_in_flight(run, owner)
            return
        op = self.request(run, kind)
        if op is None:
            return
        shared = ("read", *OWNER_ONLY) if ONE_RUNNER_PER_RUN else ("finding", "note", "read")
        misrouted = late is not None and kind in shared and rng.random() < 0.4
        target = late if misrouted and late is not None else owner
        self.counts["late_owner"] += misrouted
        plan = Plan()
        if rng.random() < 0.12:
            at = rng.choice((COMMIT, rng.randint(1, 14)))
            plan = Plan(at, rng.choice(("before", "after", "after")))
        self.deliver(run, target, op, plan, tear=rng.choice((None, rng.random())))

    def request(self, run: str, kind: str) -> Op | None:
        rng, model = self.rng, self.model
        agent = f"agent-{rng.randrange(SLOTS)}"
        leases = [x for x in model.leases.values() if x.run == run]
        tokens = [t for t in model.tokens.values() if t.lease.run == run]
        tokens = model.valid(run) if model.valid(run) and rng.random() < 0.7 else tokens
        tags = rng.sample(("finding", "alpha", "beta", "gamma"), rng.randint(1, 4))
        idea = f"idea {rng.randrange(4)}"
        body = rng.choice((idea, idea, f"  {idea.upper()}", idea.replace(" ", " \n ")))
        match kind:
            case "place":
                return self.place(run)
            case "acquire":
                until = model.now + rng.choice((2, 5, 12, 40))
                slot, lease = rng.randrange(SLOTS + 1), self.name("lease")
                op: Op = {"do": kind, "lease": lease, "slot": slot, "agent": agent, "until": until}
                return op
            case "bind" if leases:
                lease = rng.choice(model.live(run) or leases)
                return {
                    "do": kind,
                    "lease": lease.name,
                    "agent": lease.agent,
                    "token": self.name("token"),
                }
            case "release" if leases:
                return {"do": kind, "lease": rng.choice(leases).name}
            case "revoke" | "read" if tokens:
                return {"do": kind, "token": rng.choice(tokens).raw}
            case "finding" if tokens:
                return {"do": kind, "token": rng.choice(tokens).raw, "body": body, "tags": tags}
            case "note" if tokens:
                foreign = rng.random() < 0.2
                token = rng.choice(tokens).raw
                op = {"do": kind, "token": token, "body": f"dead end: {body}", "tags": tags}
                return op | {"foreign_receipt": foreign}
            case "milestone":
                return {"do": kind, "body": f"milestone {rng.randrange(3)}"}
            case "spend":
                return {"do": kind, "micros": rng.randint(0, 15)}
            case _:
                return None

    def race(self, run: str, owner: Owner, late: Owner) -> None:
        """The late owner is about to write. The current owner gets there first."""
        plan = Plan(pause=True)
        free = [s for s in range(SLOTS) if all(x.slot != s for x in self.model.live(run))]
        tokens = self.model.valid(run)
        if tokens and self.rng.random() < 0.6:
            token = self.rng.choice(tokens)
            self.model.now += self.interval
            body = f"race {self.rng.randrange(3)}"
            post: Op = {"do": "finding", "token": token.raw, "body": body, "tags": ["finding"]}
            first = post
            self.counts["race_post"] += 1
        elif free and self.model.shards[run].start <= free[-1]:
            slot, until = free[-1], self.model.now + 5
            post, first = (
                {"do": "acquire", "lease": self.name("lease"), "slot": slot, "agent": a}
                | {"until": until}
                for a in ("agent-late", "agent-now")
            )
            self.counts["race_slot"] += 1
        else:
            return
        self.deliver(run, late, post, plan, meanwhile=lambda: void(self.deliver(run, owner, first)))

    def expire_in_flight(self, run: str, owner: Owner) -> None:
        """The lease runs out while the request waits for the write lock."""
        tokens = self.model.valid(run)
        if not tokens:
            return
        token = self.rng.choice(tokens)

        def expire() -> None:
            self.model.now = token.lease.until + self.rng.randrange(2)

        op: Op = {"do": "finding", "token": token.raw, "body": self.name("late"), "tags": ["late"]}
        self.deliver(run, owner, op, Plan(pause=True), meanwhile=expire)
        self.counts["expired_in_flight"] += 1

    def close(self) -> None:
        for owner in self._owners():
            if owner is not None:
                owner.close()

    def stop(self) -> None:
        for owner in self.started:
            stop(owner.process)

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self.step()
        self.close()
        heads = self.audit("crash")
        for run in RUNS:
            if heads.get(run, (0, ""))[0] >= 3:
                self.tamper(run, heads[run])

    # -- tampering --------------------------------------------------------

    def tamper(self, run: str, trusted: tuple[int, str]) -> None:
        """Every edit of a signed field, every removal and every reordering is noticed."""
        seqs = [
            r["seq"]
            for r in query(self.path, "SELECT * FROM posts ORDER BY seq")
            if r["run_id"] == run
        ]
        one, two = sorted(self.rng.sample(seqs[:-1], 2))
        last = seqs[-1]
        edit = "UPDATE posts SET {} WHERE seq = {}"
        prior = f"(SELECT prev_post_sha256 FROM posts WHERE seq = {last})"
        edits = {
            "nothing": [],
            "body": [edit.format("body = body || '.'", one)],
            "author": [edit.format("agent_id = agent_id || '0'", one)],
            "time": [edit.format("created_at = '2020-01-01T00:00:00Z'", two)],
            "pinned": [edit.format("pinned = 1 - pinned", two)],
            "tags": [edit.format("tags_json = '[\"forged\"]'", one)],
            "link": [edit.format(f"prev_post_sha256 = '{'1' * 64}'", two)],
            "key": [edit.format(f"pubkey_hex = '{FOREIGN_KEY.public_key_hex}'", last)],
            "remove": [f"DELETE FROM posts WHERE seq = {one}"],
            "cut the end": [f"DELETE FROM posts WHERE seq = {last}"],
            "cut the end and the head": [
                f"UPDATE board_meta SET post_count = post_count - 1, head_sha256 = {prior} "
                f"WHERE run_id = '{run}'",
                f"DELETE FROM posts WHERE seq = {last}",
            ],
            "swap": [
                edit.format("seq = -1", one),
                edit.format(f"seq = {one}", two),
                edit.format(f"seq = {two}", -1),
            ],
        }
        # Whoever has the key can sign another history. Only the links and the head show it.
        edits["rewrite the end"] = edits["cut the end and the head"]
        row = next(r for r in query(self.path, "SELECT * FROM posts") if r["seq"] == one)
        row["body"] = "forged"
        signature = KEY.sign(signed_message(row)).hex()
        edits["forge the middle"] = [edit.format(f"body = 'forged', sig_hex = '{signature}'", one)]
        for kind, statements in edits.items():
            copy = self.path.with_name("tampered.sqlite3")
            shutil.copyfile(self.path, copy)
            with closing(sqlite3.connect(copy)) as db, db:
                for sql in statements:
                    assert db.execute(sql).rowcount == 1, (kind, sql)
            if kind == "rewrite the end":
                with BoardStore(copy, run_id=run, keypair=KEY) as board:
                    board.post_milestone("another end")
            accepted = self._production_accepts(copy, run, trusted)
            require(accepted == (kind == "nothing"), "chain", f"{run}: {kind!r} -> {accepted}")
            # The oracle has to notice the same edits, or its own check is empty.
            try:
                noticed = audit_chains(copy, KEY.public_key_hex)[run] != trusted
            except Violation:
                noticed = True
            assert noticed == (kind != "nothing"), kind
            for extra in ("", "-wal", "-shm"):
                Path(f"{copy}{extra}").unlink(missing_ok=True)
            self.counts["tampered"] += kind != "nothing"

    @staticmethod
    def _production_accepts(path: Path, run: str, trusted: tuple[int, str]) -> bool:
        checkpoint = BoardCheckpoint(run_id=run, post_count=trusted[0], head_sha256=trusted[1])
        try:
            with BoardStore(path, run_id=run, keypair=KEY, spectator_token=SPECTATOR) as board:
                posts = board.read_posts(SPECTATOR, since_seq=0, limit=100)
        except BoardError:
            return False
        return verify_chain(posts, KEY.public_key_hex, checkpoint)


def void(_value: object) -> None:
    """Drop a result where a callback must return None."""


def store_campaign(seed: int, root: Path, steps: int = 70) -> tuple[list[Any], Counter[str]]:
    sim = StoreSim(seed, root)
    try:
        sim.run(steps)
    except BaseException as exc:
        exc.add_note(f"step={len(sim.trace)} trace_digest={trace_digest(sim.trace)}")
        raise
    finally:
        sim.stop()
    return sim.trace, sim.counts


# ---------------------------------------------------------------------------
# A kill at every statement of every request
# ---------------------------------------------------------------------------

SWEEP = (
    *("open", "place", "acquire", "bind", "finding"),
    *("note", "milestone", "spend", "release", "revoke"),
)


def sweep_campaign(seed: int, root: Path) -> tuple[list[Any], Counter[str]]:
    """Request number ``seed`` of SWEEP, killed before each statement and after the commit.

    Then again with that last commit missing from the WAL, wholly and in part.
    """
    kind = SWEEP[seed]
    counts: Counter[str] = Counter()
    trace: list[Any] = []
    at, edge = 1, "before"
    cuts: list[float | None] = [None] if kind == "open" else [None, 0.0, 0.7]
    while cuts:
        cut = cuts[0] if edge == "after" else None
        folder = root / f"{kind}-{at}-{edge}-{cut}"
        folder.mkdir()
        sim = StoreSim(seed, folder)
        sim.interval = sim.model.interval = 0
        run = RUNS[0]
        try:
            sim.open(run)
            owner = sim.owner[run]
            assert owner is not None
            sim.deliver(run, owner, {"do": "place", "start": 0, "count": SLOTS, "cap": 100})
            token = sim.seat(run, "agent-0", 0)
            lease = sim.name("lease")
            until = sim.model.now + 20
            take: Op = {"do": "acquire", "slot": 1, "agent": "agent-1", "until": until}
            sim.deliver(run, owner, take | {"lease": lease})
            post: Op = {"token": token, "body": "idea", "tags": ["finding"]}
            sim.deliver(run, owner, post | {"do": "finding", "body": "first"})
            plan = Plan(at, edge)
            ops: dict[str, Op] = {
                "place": {"start": 1, "count": 1, "cap": 50},
                "acquire": take | {"slot": 2, "lease": sim.name("lease")},
                "bind": {"lease": lease, "agent": "agent-1", "token": sim.name("token")},
                "finding": post,
                "note": post | {"foreign_receipt": False},
                "milestone": {"body": "milestone"},
                "spend": {"micros": 7},
                "release": {"lease": lease},
                "revoke": {"token": token},
            }
            if kind == "open":
                status = sim.open(run, plan)
            else:
                status = sim.deliver(run, owner, ops[kind] | {"do": kind}, plan, tear=cut)
            sim.open(run)
            if run in sim.resend:
                sim.ask_again(run)
            counts += sim.counts
            trace += sim.trace
            sim.close()
        except BaseException as exc:
            exc.add_note(f"request={kind} statement={at} edge={edge} cut={cut}")
            raise
        finally:
            sim.stop()
        if edge == "after":
            assert status == ("killed" if cut is None else "torn"), status
            cuts.pop(0)
        elif status == "ok":
            at, edge = at - 1, "after"  # The last statement is the commit.
        else:
            at += 1
    return trace, counts


def concurrent_campaign(seed: int, root: Path) -> tuple[list[Any], Counter[str]]:
    """Two clients of the *same* generation: an old handle would fail the epoch check first."""
    run = RUNS[0]
    sim = StoreSim(seed, root)
    sim.interval = sim.model.interval = 0
    try:
        sim.open(run)
        owner = sim.owner[run]
        assert owner is not None
        sim.deliver(run, owner, {"do": "place", "start": 0, "count": SLOTS, "cap": 100})
        with BoardStore(
            sim.path,
            run_id=run,
            keypair=KEY,
            clock=lambda: sim.model.now,
            min_post_interval_seconds=0,
            duplicate_window_seconds=sim.window,
            utc_now=lambda: _utc(sim.model.now),
        ) as peer:
            token = sim.seat(run, "agent-0", 0)
            body = f"same {seed}"
            post: Op = {"do": "finding", "token": token, "body": body, "tags": ["finding"]}

            def first() -> None:
                decision = sim.model.judge(run, post, owner.name)
                assert not decision.refusal
                assert peer.post_message(token, body, tags=["finding"]).seq == 1
                for effect in decision.effects:
                    effect()

            sim.deliver(run, owner, post, Plan(pause=True), meanwhile=first)
        sim.close()
    finally:
        sim.stop()
    return sim.trace, sim.counts


def owner_campaign(seed: int, root: Path) -> tuple[list[Any], Counter[str]]:
    """Request number ``seed`` of OWNER_ONLY, from the replaced owner and then the current one.

    It is the same request, so only its sender can be the reason for a refusal.
    """
    kind, run = OWNER_ONLY[seed], RUNS[0]
    sim = StoreSim(seed, root)
    sim.interval = sim.model.interval = 0
    try:
        sim.open(run)
        sim.open(run)
        owner, late = sim.owner[run], sim.late[run]
        assert owner is not None and late is not None
        place: Op = {"do": "place", "start": 0, "count": SLOTS, "cap": 100}
        sim.deliver(run, owner, place)
        post: Op = {"token": sim.seat(run, "agent-0", 0), "body": "idea", "tags": ["finding"]}
        until = sim.model.now + 20
        take: Op = {"do": "acquire", "lease": "free", "slot": 1, "agent": "agent-1", "until": until}
        sim.deliver(run, owner, take)
        ops: dict[str, Op] = {
            "place": place | {"cap": 200},
            "acquire": take | {"lease": "next", "slot": 2, "agent": "agent-2"},
            "bind": {"lease": "free", "agent": "agent-1", "token": "next"},
            "spend": {"micros": 7},
            "finding": post,
            "note": post | {"foreign_receipt": False},
            "milestone": {"body": "milestone"},
            "coordinator_note": {"body": "screen only"},
        }
        op = ops[kind] | {"do": kind}
        sim.counts.clear()
        if ONE_RUNNER_PER_RUN:
            sim.deliver(run, late, op)
        sim.deliver(run, owner, op)
        sim.close()
    finally:
        sim.stop()
    return sim.trace, sim.counts


# ---------------------------------------------------------------------------
# ClusterCoordinatorServer over loopback HTTP, and its state on a virtual clock
# ---------------------------------------------------------------------------


def _beat(node: str, vms: int) -> NodeHeartbeatPayload:
    return NodeHeartbeatPayload(node=NodeTelemetry(node_id=node, active_microvms=vms))


def server_campaign(seed: int, root: Path) -> tuple[list[Any], Counter[str]]:
    """Repeated, reordered and forged node reports. Its state is in memory by design.

    Reports carry no sequence number, so the last one received counts. Frontier updates are
    left out: production does not say what a late one means.
    """
    rng = random.Random(f"server:{seed}")
    counts: Counter[str] = Counter()
    trace: list[Any] = []
    names = [f"node-{i}" for i in range(4)]
    timeout = 30
    roster = ClusterRosterConfig(
        coordinator_bind_port=0,
        heartbeat_timeout_seconds=timeout,
        nodes=tuple(NodeConfig(node_id=n, host="localhost") for n in names),
    )
    secrets = {n: f"secret-of-{n}" for n in names}

    def server() -> ClusterCoordinatorServer:
        return ClusterCoordinatorServer(roster, auth_token="operator", node_tokens=secrets)

    def post(url: str, token: str, beat: NodeHeartbeatPayload) -> int:
        request = urllib.request.Request(
            f"{url}/api/heartbeat",
            data=beat.model_dump_json().encode(),
            headers={"X-Cluster-Token": token, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=WAIT_S) as response:
                return int(response.status)
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code

    for _generation in range(2):  # The second server starts empty and learns from new reports.
        vms: dict[str, int] = {}
        with server() as live:
            queue = [(n, rng.randrange(9)) for n in names for _ in range(3)]
            queue += rng.sample(queue, 4)
            rng.shuffle(queue)
            for node, load in queue:
                caller = rng.choice([node, node, node, *names, "operator", "nobody"])
                token = secrets.get(caller, caller)
                status = post(live.url, token, _beat(node, load))
                want = {node: 200, "nobody": 401}.get(caller, 403)
                require(status == want, "lease", f"{caller} reports as {node}: HTTP {status}")
                if status == 200:
                    vms[node] = load
                counts[f"http_{status}"] += 1
                with urllib.request.urlopen(f"{live.url}/api/state", timeout=WAIT_S) as reply:
                    state = json.loads(reply.read())
                total = state["total_active_microvms"]
                require(total == sum(vms.values()), "dedupe", f"{total} VMs, expected {vms}")
                require(state["online_nodes"] == len(vms), "lease", "wrong nodes online")
                trace.append([node, caller, load, status, total])
        counts["server_restart"] += 1

    store = server().store
    now = datetime(2026, 1, 1, tzinfo=UTC)
    seen: dict[str, datetime] = {}
    for _ in range(40):
        now += timedelta(seconds=rng.choice((0, 1, 7, timeout, timeout + 1)))
        if rng.random() < 0.6:
            node = rng.choice(names)
            store.record_heartbeat(_beat(node, 1), received_at=now)
            seen[node] = now
        fresh = [n for n in names if n in seen and (now - seen[n]).total_seconds() <= timeout]
        online = [n.node_id for n in store.snapshot(now=now).nodes if n.status == "online"]
        require(online == fresh, "lease", f"online {online}, expected {fresh}")
        counts["node_expired"] += len(seen) - len(fresh)
        trace.append([now.isoformat(), online])
    return trace, counts


# ---------------------------------------------------------------------------
# Command line, also used for replay from a printed seed
# ---------------------------------------------------------------------------

type Campaign = Callable[[int, Path], tuple[list[Any], Counter[str]]]
CAMPAIGNS: dict[str, Campaign] = {
    "store": store_campaign,
    "concurrent": concurrent_campaign,
    "sweep": sweep_campaign,
    "owner": owner_campaign,
    "server": server_campaign,
}


def main(argv: list[str], campaigns: dict[str, Campaign]) -> int:
    name, first = argv[0], int(argv[1])
    last = int(argv[2]) if len(argv) > 2 else first
    for seed in range(first, last + 1):
        with tempfile.TemporaryDirectory(prefix="dst-") as root:
            try:
                trace, counts = campaigns[name](seed, Path(root))
            except Exception as exc:
                notes = " ".join(getattr(exc, "__notes__", []))
                kind = "VIOLATION" if isinstance(exc, Violation) else f"ERROR {type(exc).__name__}"
                print(f"{kind} campaign={name} seed={seed} {notes} {exc}")
                if not isinstance(exc, Violation):
                    raise
                return 1
        print(json.dumps({"seed": seed, "digest": trace_digest(trace), "counts": counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], CAMPAIGNS))
