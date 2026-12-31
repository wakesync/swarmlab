"""Slot lease, slot token and signed board admission as one pure reducer.

The SQLite stores load the rows an operation can touch into a ``State``, call
``transition`` inside their write transaction and persist the difference. A
refused event always returns the input state object unchanged. ``Lifecycle`` runs
the same reducer on the finite domain of ``cluster_coordinator_lifecycle.qnt``.

That finite domain has one matching and one mismatched synthetic failure receipt. The
frontier kind, the full verdict table and problem identity in ``evidence_matches`` are
covered by runtime tests, not by the Quint model. Attempt, winner and frontier-promotion
lifecycles are not decided here.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

from swarmlab.core.itf import Snapshot

ACTIVE = "active"
COORDINATOR = "coordinator"
OK = "ok"

# Verdicts for which the coordinator may sign a receipt-backed post.
EVIDENCE_VERDICTS = {
    "failure": frozenset({"fail", "rejected_hostile", "rejected_vacuous"}),
    "frontier": frozenset({"pass"}),
}


@dataclass(frozen=True)
class Identity:
    run: str
    node: str
    cohort: str
    agent: str
    vm: str


@dataclass(frozen=True)
class Shard:
    run: str
    node: str
    cohort: str
    start: int
    count: int
    cap: int
    spent: int = 0

    @property
    def key(self) -> tuple[str, str, str]:
        return self.run, self.node, self.cohort

    def contains(self, slot: int) -> bool:
        return self.start <= slot < self.start + self.count


@dataclass(frozen=True)
class Lease:
    lease_id: str
    who: Identity
    slot: int
    acquired: float
    expires: float
    exclusive: bool = False
    state: str = ACTIVE

    def live(self, now: float) -> bool:
        return self.state == ACTIVE and self.acquired <= now < self.expires

    @property
    def shard(self) -> tuple[str, str, str]:
        return self.who.run, self.who.node, self.who.cohort


@dataclass(frozen=True)
class Token:
    token_id: str
    lease_id: str
    run: str
    agent: str
    revoked: bool = False


@dataclass(frozen=True)
class Post:
    author: str
    digest: str
    at: float


@dataclass(frozen=True)
class Board:
    """One run's chain. ``posts`` is oldest first and may omit rows that cannot matter."""

    run: str
    count: int = 0
    posts: tuple[Post, ...] = ()


@dataclass(frozen=True)
class State:
    now: float
    shards: tuple[Shard, ...] = ()
    leases: tuple[Lease, ...] = ()
    tokens: tuple[Token, ...] = ()
    boards: tuple[Board, ...] = ()

    def lease(self, lease_id: str) -> Lease | None:
        return next((x for x in self.leases if x.lease_id == lease_id), None)

    def token(self, token_id: str) -> Token | None:
        return next((x for x in self.tokens if x.token_id == token_id), None)

    def shard(self, key: tuple[str, str, str]) -> Shard | None:
        return next((x for x in self.shards if x.key == key), None)

    def board(self, run: str) -> Board:
        return next((x for x in self.boards if x.run == run), Board(run))


@dataclass(frozen=True)
class Evidence:
    """Attempt and receipt identities as ``(attempt_id, problem_id)`` plus the verdict."""

    kind: str
    attempt: tuple[str, str]
    receipt: tuple[str, str]
    verdict: str


@dataclass(frozen=True)
class Limits:
    interval: float
    window: float


# Events. ``owner`` is the run a store is scoped to, or None for the unscoped owner.
@dataclass(frozen=True)
class Place:
    owner: str | None
    shard: Shard


@dataclass(frozen=True)
class Acquire:
    owner: str | None
    lease: Lease


@dataclass(frozen=True)
class Release:
    owner: str | None
    lease_id: str
    state: str = "released"


@dataclass(frozen=True)
class Spend:
    owner: str | None
    key: tuple[str, str, str]
    delta: int


@dataclass(frozen=True)
class Restart:
    """A coordinator store opens the database and fences what it owned before."""

    owner: str | None


@dataclass(frozen=True)
class Reopen:
    """A board store opens the database and revokes every token of its run."""

    run: str


@dataclass(frozen=True)
class Bind:
    token_id: str
    lease_id: str
    who: Identity


@dataclass(frozen=True)
class Revoke:
    run: str
    token_id: str | None = None
    agent: str | None = None


@dataclass(frozen=True)
class Finding:
    """Agent post: needs a live token, then the interval and duplicate checks."""

    run: str
    token_id: str
    digest: str
    limits: Limits


@dataclass(frozen=True)
class Projection:
    """Coordinator post about a receipt: needs matching evidence and a live token."""

    run: str
    token_id: str
    digest: str
    evidence: Evidence
    limits: Limits


@dataclass(frozen=True)
class Note:
    """Trusted coordinator post with no token. It only extends the chain."""

    run: str
    digest: str


type Event = (
    Place
    | Acquire
    | Release
    | Spend
    | Restart
    | Reopen
    | Bind
    | Revoke
    | Finding
    | Projection
    | Note
)


@dataclass(frozen=True)
class Decision:
    outcome: str
    state: State

    @property
    def accepted(self) -> bool:
        return self.outcome == OK


def owns(owner: str | None, run: str) -> bool:
    return owner is None or owner == run


def current_runner(stored: int | None, held: int | None) -> bool:
    """Only the exact epoch writes. A run without an epoch has no managed runner."""
    return stored == held


def reclaimable(held: Lease, wanted: Lease, now: float) -> bool:
    """A scoped owner may expire its own rows and exclusive rows, never a scoped peer's."""
    return (
        held.state == ACTIVE
        and held.expires <= now
        and (wanted.exclusive or held.exclusive or held.who.run == wanted.who.run)
    )


def conflicts(held: Lease, wanted: Lease) -> bool:
    return held.state == ACTIVE and (
        wanted.exclusive or held.exclusive or held.who.run == wanted.who.run
    )


def displaced(held: Lease, shard: Shard) -> bool:
    return held.state == ACTIVE and held.shard == shard.key and not shard.contains(held.slot)


def fenced(held: Lease, owner: str | None) -> bool:
    return held.state == ACTIVE and owns(owner, held.who.run)


def authorizes(token: Token | None, lease: Lease | None, run: str, now: float) -> bool:
    """The only rule under which a slot token may read or write."""
    return (
        token is not None
        and lease is not None
        and not token.revoked
        and token.run == run
        and token.lease_id == lease.lease_id
        and lease.live(now)
    )


def revokes(event: Reopen | Revoke, token: Token) -> bool:
    return token.run == event.run and (
        isinstance(event, Reopen) or token.token_id == event.token_id or token.agent == event.agent
    )


def affordable(cap: int, spent: int, delta: int = 0) -> bool:
    return delta >= 0 and spent + delta <= cap


def evidence_matches(evidence: Evidence) -> bool:
    return evidence.attempt == evidence.receipt and evidence.verdict in EVIDENCE_VERDICTS.get(
        evidence.kind, frozenset()
    )


def rate_limited(board: Board, author: str, now: float, interval: float) -> bool:
    own = [p for p in board.posts if p.author == author]
    return interval > 0 and bool(own) and now - own[-1].at < interval


def duplicate(board: Board, author: str, digest: str, now: float, window: float) -> bool:
    return window > 0 and any(
        p.author == author and p.digest == digest and p.at >= now - window for p in board.posts
    )


def append(s: State, run: str, author: str, digest: str) -> State:
    board = s.board(run)
    grown = replace(board, count=board.count + 1, posts=(*board.posts, Post(author, digest, s.now)))
    return replace(s, boards=(*(b for b in s.boards if b.run != run), grown))


def _acquire(s: State, owner: str | None, lease: Lease) -> Decision:
    if not owns(owner, lease.who.run) or lease.exclusive != (owner is None):
        return Decision("foreign_run", s)
    if lease.expires <= max(lease.acquired, s.now):
        return Decision("bad_expiry", s)
    shard = s.shard(lease.shard)
    if shard is None:
        return Decision("no_shard", s)
    if not shard.contains(lease.slot):
        return Decision("out_of_range", s)
    if s.lease(lease.lease_id) is not None:
        # Tokens name leases by id, so reusing an id would revive old tokens.
        return Decision("conflict", s)

    def here(x: Lease) -> bool:
        return (x.who.node, x.slot) == (lease.who.node, lease.slot)

    swept = tuple(
        replace(x, state="expired") if here(x) and reclaimable(x, lease, s.now) else x
        for x in s.leases
    )
    if any(here(x) and conflicts(x, lease) for x in swept):
        return Decision("conflict", s)
    return Decision(OK, replace(s, leases=(*swept, lease)))


def _place(s: State, owner: str | None, wanted: Shard) -> Decision:
    if not owns(owner, wanted.run):
        return Decision("foreign_run", s)
    old = s.shard(wanted.key)
    spent = old.spent if old is not None else 0
    if not affordable(wanted.cap, spent):
        return Decision("cap_below_spend", s)
    shard = replace(wanted, spent=spent)
    return Decision(
        OK,
        replace(
            s,
            shards=(*(x for x in s.shards if x.key != shard.key), shard),
            leases=tuple(
                replace(x, state="retired") if displaced(x, shard) else x for x in s.leases
            ),
        ),
    )


def _spend(s: State, event: Spend) -> Decision:
    if not owns(event.owner, event.key[0]):
        return Decision("foreign_run", s)
    shard = s.shard(event.key)
    if shard is None:
        return Decision("no_shard", s)
    if not affordable(shard.cap, shard.spent, event.delta):
        return Decision("over_budget", s)
    charged = replace(shard, spent=shard.spent + event.delta)
    return Decision(OK, replace(s, shards=tuple(charged if x is shard else x for x in s.shards)))


def _bind(s: State, event: Bind) -> Decision:
    lease = s.lease(event.lease_id)
    if lease is None or lease.who != event.who or not lease.live(s.now):
        return Decision("no_lease", s)
    if s.token(event.token_id) is not None:
        return Decision("token_reused", s)
    run, agent = event.who.run, event.who.agent

    def bound(t: Token) -> bool:
        return (t.run, t.agent, t.revoked) == (run, agent, False)

    def dead(t: Token) -> bool:
        held = s.lease(t.lease_id)
        return held is None or not held.live(s.now)

    swept = tuple(replace(t, revoked=True) if bound(t) and dead(t) else t for t in s.tokens)
    if any(bound(t) for t in swept):
        return Decision("agent_bound", s)
    token = Token(event.token_id, lease.lease_id, run, agent)
    return Decision(OK, replace(s, tokens=(*swept, token)))


def _revoke(s: State, event: Reopen | Revoke) -> State:
    return replace(
        s, tokens=tuple(replace(t, revoked=True) if revokes(event, t) else t for t in s.tokens)
    )


def _write(s: State, event: Finding | Projection) -> Decision:
    if isinstance(event, Projection) and not evidence_matches(event.evidence):
        return Decision("receipt_mismatch", s)
    token = s.token(event.token_id)
    lease = s.lease(token.lease_id) if token is not None else None
    if token is None or not authorizes(token, lease, event.run, s.now):
        return Decision("stale", s)
    author = token.agent if isinstance(event, Finding) else COORDINATOR
    board = s.board(event.run)
    if isinstance(event, Finding) and rate_limited(board, author, s.now, event.limits.interval):
        return Decision("rate_limited", s)
    if duplicate(board, author, event.digest, s.now, event.limits.window):
        return Decision("duplicate", s)
    return Decision(OK, append(s, event.run, author, event.digest))


def transition(s: State, event: Event) -> Decision:
    match event:
        case Place():
            return _place(s, event.owner, event.shard)
        case Acquire():
            return _acquire(s, event.owner, event.lease)
        case Release():
            held = s.lease(event.lease_id)
            if held is None or held.state != ACTIVE or event.state == ACTIVE:
                return Decision("noop", s)
            if not owns(event.owner, held.who.run):
                return Decision("noop", s)
            ended = replace(held, state=event.state)
            return Decision(
                OK, replace(s, leases=tuple(ended if x is held else x for x in s.leases))
            )
        case Spend():
            return _spend(s, event)
        case Restart():
            return Decision(
                OK,
                replace(
                    s,
                    leases=tuple(
                        replace(x, state="retired") if fenced(x, event.owner) else x
                        for x in s.leases
                    ),
                ),
            )
        case Reopen():
            return Decision(OK, _revoke(s, event))
        case Bind():
            return _bind(s, event)
        case Revoke():
            after = _revoke(s, event)
            return Decision("noop", s) if after == s else Decision(OK, after)
        case Finding() | Projection():
            return _write(s, event)
        case Note():
            return Decision(OK, append(s, event.run, COORDINATOR, event.digest))


# ---------------------------------------------------------------------------
# Finite instance: one physical slot, two runs, scoped and unscoped owners.
# ---------------------------------------------------------------------------

RUNS = ("a", "b")
TTL = 3
LIMITS = Limits(interval=1, window=1)


@dataclass(frozen=True)
class Action:
    """Quint event label. ``who`` is a run, or ``*`` for the unscoped owner."""

    op: str
    who: str = ""
    id: int = 0
    key: str = ""
    n: int = 0
    held: int = 1

    def scoped_write(self) -> bool:
        return (
            self.who in RUNS
            and self.key != "exclusive"
            and self.op not in ("restart", "reopen", "takeover", "mismatch")
        )


@dataclass(frozen=True)
class Bounds:
    now: int = 5
    leases: int = 3
    tokens: int = 3
    posts: int = 3
    restarts: int = 1
    cap: int = 2


@dataclass(frozen=True)
class World:
    """Reducer state plus history variables that the invariants compare against."""

    state: State = State(0)
    runners: tuple[int, int] = (1, 1)
    epochs: tuple[int, int] = (0, 0)
    reopened: tuple[int, int] = (0, 0)
    charged: tuple[int, int] = (0, 0)
    lease_epochs: tuple[int, ...] = ()
    moved: frozenset[str] = frozenset()
    token_epochs: tuple[int, ...] = ()
    authors: tuple[tuple[str, int], ...] = ()
    last: Action = Action("init")
    outcome: str = OK
    before: int = 0


def member(run: str) -> Identity:
    """One stable agent per run, so a reconnect keeps its identity."""
    return Identity(run, "n", "c", run, run)


def bump(pair: tuple[int, int], who: str) -> tuple[int, int]:
    return pair[0] + int(who in ("a", "*")), pair[1] + int(who in ("b", "*"))


def event_for(state: State, action: Action) -> Event:
    who, owner = action.who, None if action.who == "*" else action.who
    match action.op:
        case "place":
            return Place(who, Shard(who, "n", "c", action.id, 1, action.n))
        case "acquire":
            exclusive = action.key == "exclusive"
            new_id = str(len(state.leases) + 1)
            lease = Lease(new_id, member(who), 0, state.now, state.now + TTL, exclusive)
            return Acquire(None if exclusive else who, lease)
        case "release":
            return Release(owner, str(action.id))
        case "spend":
            return Spend(who, (who, "n", "c"), 1)
        case "restart":
            return Restart(owner)
        case "reopen":
            return Reopen(who)
        case "bind":
            return Bind(str(len(state.tokens) + 1), str(action.id), member(who))
        case "revoke":
            return Revoke(who, token_id=str(action.id))
        case "finding":
            return Finding(who, str(action.id), action.key, LIMITS)
        case "dead_end" | "mismatch":
            receipt = "t1" if action.op == "dead_end" else "t2"
            evidence = Evidence("failure", ("t1", "p"), (receipt, "p"), "fail")
            return Projection(who, str(action.id), action.key, evidence, LIMITS)
        case _:
            raise ValueError(action.op)


class Lifecycle:
    def __init__(self, bounds: Bounds | None = None) -> None:
        self.bounds = bounds or Bounds()

    def initial(self) -> World:
        return World()

    def actions(self, state: World) -> Iterable[Action]:
        for action in self._actions(state):
            yield action
            if action.scoped_write() and state.runners[RUNS.index(action.who)] == 2:
                yield replace(action, held=2)

    def _actions(self, state: World) -> Iterable[Action]:
        s, top = state.state, self.bounds
        if s.now < top.now:
            yield Action("tick")
        for i, run in enumerate(RUNS):
            for start in (0, 1):
                for cap in range(1, top.cap + 1):
                    yield Action("place", run, start, n=cap)
            yield Action("spend", run)
            if len(s.leases) < top.leases:
                yield Action("acquire", run, key="scoped")
                yield Action("acquire", run, key="exclusive")
            if state.runners[i] == 1:
                yield Action("takeover", run)
            if state.reopened[i] < top.restarts:
                yield Action("reopen", run)
            if state.epochs[i] < top.restarts:
                yield Action("restart", run)
        if max(state.epochs) < top.restarts:
            yield Action("restart", "*")
        for i, lease in enumerate(s.leases, 1):
            for owner in ("a", "b", "*"):
                yield Action("release", owner, i)
            if len(s.tokens) < top.tokens:
                yield Action("bind", lease.who.run, i)
        for i, token in enumerate(s.tokens, 1):
            yield Action("revoke", token.run, i)
            if len(state.authors) < top.posts:
                for digest in ("x", "y"):
                    yield Action("finding", token.run, i, digest)
                    yield Action("dead_end", token.run, i, digest)
                yield Action("mismatch", token.run, i, "x")

    def step(self, state: World, action: Action) -> World:
        s = state.state
        seen = replace(state, last=action, outcome=OK, before=len(state.authors))
        if action.op == "tick":
            return replace(seen, state=replace(s, now=s.now + 1))
        if action.op == "takeover":
            # A fresh pair opens together. A normal restart/reopen joins the current epoch.
            restarted = self.step(state, Action("restart", action.who))
            opened = self.step(restarted, Action("reopen", action.who))
            return replace(opened, last=action, runners=bump(state.runners, action.who))
        if action.scoped_write():
            stored = state.runners[RUNS.index(action.who)]
            if not current_runner(stored, action.held):
                return replace(seen, outcome="replaced")
        decision = transition(s, event_for(s, action))
        after = decision.state
        if not decision.accepted:
            return replace(seen, state=after, outcome=decision.outcome)
        world = replace(seen, state=after)
        match action.op:
            case "place":
                gone = {
                    x.lease_id
                    for x, y in zip(s.leases, after.leases, strict=True)
                    if x.state != y.state
                }
                return replace(world, moved=state.moved | gone)
            case "acquire":
                epoch = state.epochs[RUNS.index(action.who)]
                return replace(world, lease_epochs=(*state.lease_epochs, epoch))
            case "bind":
                epoch = state.reopened[RUNS.index(action.who)]
                return replace(world, token_epochs=(*state.token_epochs, epoch))
            case "spend":
                return replace(world, charged=bump(state.charged, action.who))
            case "restart":
                return replace(world, epochs=bump(state.epochs, action.who))
            case "reopen":
                return replace(world, reopened=bump(state.reopened, action.who))
            case "finding" | "dead_end" | "mismatch":
                position = after.board(action.who).count
                return replace(world, authors=(*state.authors, (action.who, position)))
            case _:
                return world

    def project(self, state: World) -> Snapshot:
        s = state.state

        def run(i: int, name: str) -> dict[str, object]:
            shard = s.shard((name, "n", "c"))
            return {
                "start": shard.start if shard else -1,
                "cap": shard.cap if shard else 0,
                "spent": shard.spent if shard else 0,
                "charged": state.charged[i],
                "count": s.board(name).count,
                "runner": state.runners[i],
                "epoch": state.epochs[i],
                "reopened": state.reopened[i],
            }

        posts: list[dict[str, object]] = []
        for name, position in state.authors:
            post = s.board(name).posts[position - 1]
            posts.append(
                {
                    "rid": name,
                    "author": post.author,
                    "digest": post.digest,
                    "at": post.at,
                    "position": position,
                }
            )
        return {
            "s": {
                "now": s.now,
                "a": run(0, "a"),
                "b": run(1, "b"),
                "leases": [
                    {
                        "rid": x.who.run,
                        "exclusive": x.exclusive,
                        "state": x.state,
                        "since": x.acquired,
                        "until": x.expires,
                        "epoch": epoch,
                        "moved": x.lease_id in state.moved,
                    }
                    for x, epoch in zip(s.leases, state.lease_epochs, strict=True)
                ],
                "tokens": [
                    {
                        "rid": t.run,
                        "lease": int(t.lease_id),
                        "revoked": t.revoked,
                        "epoch": epoch,
                    }
                    for t, epoch in zip(s.tokens, state.token_epochs, strict=True)
                ],
                "posts": posts,
                "last": {
                    "op": state.last.op,
                    "who": state.last.who,
                    "id": state.last.id,
                    "key": state.last.key,
                    "n": state.last.n,
                    "held": state.last.held,
                },
                "outcome": state.outcome,
                "before": state.before,
            }
        }
