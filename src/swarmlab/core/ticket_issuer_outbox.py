"""Ticket issue, redemption, evidence delivery and supervised launch as pure decisions.

Production calls the Python guards directly, but SQLite predicates, constraints and
ordered updates mirror other decisions (see docs/FORMAL_COVERAGE.md).
``Lifecycle`` composes the same functions into a finite protocol for comparison with
``specs/quint/ticket_issuer_outbox_lifecycle.qnt``. No I/O, clock or signature here.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import cast

from swarmlab.core.itf import Snapshot

type Position = tuple[int, str]  # lsn, chain
type Head = tuple[int, str, int]  # lsn, chain, epoch

STOPPED_PINS = ("retired", "quarantined_fork")
CLOSED_HOLDS = ("released", "settled")
EXECUTING = ("committed", "running", "closing")
TERMINAL_REPLIES = ("decided", "settled_with_conflict", "released_with_conflict")
NEVER_STARTED = "never_started"
AMBIGUOUS = "ambiguous_maybe_ran"


# Issuer ledger.


def exclusive_identity(expected: str | None, other: str | None) -> str | None:
    """An agent cannot also authenticate as a node on the same request."""
    return None if other else expected


def grant_step(state: str | None, published: bool, same_terms: bool) -> str:
    """Answer one idempotent grant request from the row its key already owns, if any."""
    if state is None:
        return "reserve"
    if not same_terms:
        return "changed"
    if published:
        return "replay"
    return "sign" if state == "open" else "refuse"


def publishable(state: str, published: bool, now: int, exp: int) -> bool:
    """One signature is published, and only while its hold is open and unexpired."""
    return state == "open" and not published and now < exp


def reclaimable(state: str, published: bool, now: int, exp: int) -> bool:
    """A published ticket is never reclaimed on expiry alone: a worker may hold it."""
    return state == "open" and not published and now >= exp


def query_due(state: str, published: bool, evidenced: bool, now: int, exp: int, retry: int) -> bool:
    """Ask the worker about a published grant that expired without evidence."""
    return state == "open" and published and not evidenced and now >= exp and now >= retry


def continuity(
    status: str,
    hw: Head | None,
    known: Head | None,
    anchor: Position | None,
    recorded: Head | None,
    head: Head,
) -> str:
    """Compare a worker's journal claim with the issuer's history of that journal.

    ``known`` and ``recorded`` are the history rows at the head and anchor positions.
    """
    if status in STOPPED_PINS:
        return "stopped"
    fork = known is not None and known != head
    if hw is None:
        fork = anchor is not None
    elif anchor is not None:
        fork = (
            fork
            or recorded is None
            or recorded[1] != anchor[1]
            or anchor[0] > hw[0]
            or head[0] < anchor[0]
            or head[2] < recorded[2]
        )
    if fork:
        return "fork"
    if hw is not None and (anchor is None or anchor[0] < hw[0]):
        return "stale"
    return "same" if head == hw else "advance"


@dataclass(frozen=True)
class Submission:
    """One verified evidence object compared with what the ledger holds for its ticket."""

    kind: str  # commit, receipt or nonredemption
    state: str
    pin: str
    evidenced: bool = False  # commit or nonredemption evidence is stored
    same_evidence: bool = False  # this object is that evidence
    decided_by: bool = False  # this object closed the ticket
    same_exec: bool = True  # a receipt names the stored execution
    exec_taken: bool = False  # another ticket already used this execution
    measured: bool = True


def judge(x: Submission) -> tuple[str, str]:
    """Return ``(outcome, reason)``. Only ``conflict`` carries a reason."""
    receipt = x.kind == "receipt"
    closed = x.state in CLOSED_HOLDS
    if closed and (x.decided_by or x.same_evidence):
        return "replay", ""
    if x.pin in STOPPED_PINS:
        return "stopped", ""
    if closed or (x.evidenced and not receipt and not x.same_evidence):
        return "conflict", "contradictory_evidence"
    if receipt and x.evidenced and not x.same_exec:
        return "conflict", "wrong_exec"
    if x.kind == "commit" and not x.evidenced and x.exec_taken:
        return "conflict", "contradictory_evidence"
    if x.state == "conflict_held":
        return "held", ""
    if x.pin != "active":
        return "conflict", "pin_quarantined"
    if receipt and not x.evidenced:
        return "conflict", "missing_commit"
    if receipt:
        return ("settle", "") if x.measured else ("conflict", "invalid_measurement")
    if x.evidenced:
        return "duplicate", ""
    return ("store" if x.kind == "commit" else "release"), ""


def quarantines(reason: str, pin: str) -> bool:
    """Contradictions indict the worker. A missing commit can be mere reordering."""
    return pin == "active" and reason in ("contradictory_evidence", "wrong_exec")


def moves_to_conflict(state: str, reason: str) -> bool:
    return state == "open" and reason != "missing_commit"


# Ticket verification.


def in_window(start: int, exp: int, now: int, early: int = 0) -> bool:
    return start - early <= now < exp


def key_accepts(
    status: str, purpose: str, start: int, cutoff: int, until: int, issued: int, now: int
) -> bool:
    """A verify-only key still checks grants issued before its cutoff."""
    return (
        purpose == "ticket"
        and status in ("active", "verify-only")
        and start <= issued < cutoff
        and now < until
    )


# Worker journal.


def writable(guard: str, current: bool, fenced: bool, opened: bool) -> bool:
    """T takes over, I installs the fence, R reconciles, O opens and N is normal work."""
    if not current or guard not in ("T", "I", "R", "O", "N"):
        return False
    return guard == "T" or (fenced == (guard != "I") and opened == (guard == "N"))


def may_append(head: Position, checkpoint: Position) -> bool:
    """Never stack a transaction on one the supervisor has not acknowledged."""
    return head == checkpoint


def may_hold(admitted: bool, tombstoned: bool) -> bool:
    """The first presentation of a nonce wins. A nonredemption tombstone is final."""
    return not admitted and not tombstoned


def advance(state: str | None, op: str, owned: bool = True) -> str | None:
    """Return the next admission state, or None when the row or its owner is wrong."""
    if not owned:
        return None
    match op, state:
        case "commit", "held":
            return "committed"
        case "release", "held":
            return "released"
        case "run", "committed":
            return "running"
        case "close", "committed" | "running" | "closing":
            return "closing"
        case ("finalize", "closing") | ("finish", "committed"):
            return "finalized"
        case "settle", "finalized":
            return "settled"
        case _:
            return None


def adoptable(states: Collection[str]) -> bool:
    """A bare journal cannot adopt an execution: it has no supervisor inventory."""
    return not any(state in EXECUTING for state in states)


def resume(
    head: Position, checkpoint: Position, linked: bool, event: str, epoch: int, floor: int
) -> str:
    """Decide what a restarted worker owes the supervisor before it takes over.

    Only one local transaction can be ahead, and it must extend the checkpointed chain.
    """
    if head == checkpoint:
        return "clean"
    if head[0] != checkpoint[0] + 1 or not linked:
        return "retire"
    if event == "takeover":
        return "fence" if epoch == floor + 1 else "refuse"
    return "checkpoint" if epoch == floor else "refuse"


def may_dispatch(state: str, authorized: bool) -> bool:
    """CREATE needs a committed row whose evidence the issuer stored for this attempt."""
    return state == "committed" and authorized


def missing_child_fate(marked: bool, dispatched: bool) -> str:
    """Classify an execution the supervisor has no record of.

    CREATE follows a durable dispatch marker, so its absence proves that nothing ran,
    whether the row is still committed or already closing. ``marked`` is false for
    journals written before the marker existed.
    """
    return NEVER_STARTED if marked and not dispatched else AMBIGUOUS


# Evidence outbox.


def plan_batch[K](queue: Sequence[tuple[K, bool]], limit: int) -> tuple[K, ...]:
    """Take commit evidence first, then the rest, each in queue order."""
    return tuple(k for k, _ in sorted(queue, key=lambda row: not row[1])[:limit])


def requeue[K](queue: Sequence[K], offered: Sequence[K]) -> tuple[K, ...]:
    """After a complete reply, offered rows that are still pending go to the tail."""
    return (*(k for k in queue if k not in offered), *(k for k in offered if k in queue))


def anchor_step(hw: Head, local_chain: str | None, epoch: int) -> str:
    """Adopt the issuer's high-water mark only if this journal contains it."""
    return "diverged" if local_chain != hw[1] or hw[2] > epoch else "adopt"


def reply_step(kind: str, status: str, retired: bool) -> str:
    """Only stored commit evidence on a live pin can authorize a launch."""
    if status in ("stored", "duplicate") and kind == "commit" and not retired:
        return "authorize"
    if status in TERMINAL_REPLIES:
        return "decide"
    return "wait" if status == "stored" else "alert"


def decision_step(status: str, path: str, matches: bool, retired: bool) -> str:
    """Park a row only when a verified terminal decision names another object."""
    if matches:
        return "ack"
    return "park" if status != "decided" and path != "conflict_held" and not retired else "alert"


def decision_fits(kind: str, path: str, state: str | None) -> bool:
    """A decision retires a row only if it agrees with the local admission."""
    if kind == "commit":
        return path == "settled" and state in ("finalized", "settled")
    if kind == "receipt":
        return path == "settled" and state == "finalized"
    return kind == "nonredemption" and path == "released" and state in (None, "released")


# Supervisor.


def supervise(
    op: str,
    ready: bool,
    same_boot: bool,
    epoch: int,
    fence: int,
    anchor: Position,
    checkpoint: Position,
    head: Position,
) -> str:
    """Fence old writers first, then require the caller to extend the checkpoint."""
    if not ready or not same_boot:
        return "refuse"
    if (epoch <= fence) if op == "FENCE" else (epoch != fence):
        return "refuse"
    if anchor[0] < checkpoint[0]:
        return "stale"
    if anchor != checkpoint or (head != checkpoint and head[0] <= checkpoint[0]):
        return "refuse"
    return "apply"


def may_create(recorded: bool, active: bool, commit_lsn: int, head_lsn: int) -> bool:
    """One execution per ticket and one child at a time, after a checkpointed commit."""
    return not recorded and not active and 0 < commit_lsn <= head_lsn


def may_spawn(now: int, kill: int) -> bool:
    return now < kill


def restart_fate(state: str) -> tuple[str, str] | None:
    """An intent never reached spawn. An armed or running child may have run."""
    if state == "intent_recorded":
        return "failed", NEVER_STARTED
    return ("gone", AMBIGUOUS) if state in ("spawn_armed", "running") else None


def needs_teardown(state: str, same_host_boot: bool, identified: bool) -> bool:
    return state == "running" and same_host_boot and identified


def child_fate(timed_out: bool, overrun_ms: int, code: int) -> str:
    if timed_out or overrun_ms > 0:
        return "timeout"
    return "ok" if code == 0 else "job_error"


# Finite protocol. ``Job`` follows one ticket through issuer, worker and supervisor.
# ``Link`` follows one worker journal through checkpoints, evidence batches and a restore.

type Journal = tuple[int, ...]  # Row IDs in commit order. The content stands for its chain.
type Event = tuple[str, int]
CLIENTS = (1, 2)
MAX_EPOCH = 3
MAX_ROWS = 3
RESTORED = 10  # Added to the ID of a row written after a restore.


@dataclass(frozen=True)
class Job:
    expired: bool = False
    grant: str = "none"
    signers: frozenset[int] = frozenset()
    wire: int = 0
    given: frozenset[int] = frozenset()
    pin: str = "active"
    evidence: str = "none"
    settles: int = 0
    mode: str = "open"  # open, down, recover or retired
    late: bool = False  # the worker clock has passed expiry
    epoch: int = 1
    adm: str = "none"
    owner: int = 0  # epoch that admitted or reconciled the live row
    tomb: bool = False
    commitRow: str = "none"
    endRow: str = "none"  # receipt, or nonredemption when tomb is set
    go: bool = False
    dispatched: int = 0  # epoch of the CREATE request, which may arrive late or twice
    report: str = "none"
    fence: int = 1
    child: str = "none"
    alive: bool = False
    launches: int = 0


@dataclass(frozen=True)
class Link:
    local: Journal = ()
    checkpoint: Journal = ()
    history: frozenset[Journal] = frozenset()
    hw: Journal = ()
    anchor: Journal = ()
    queue: tuple[int, ...] = ()
    stored: frozenset[int] = frozenset()
    acked: frozenset[int] = frozenset()
    retry: tuple[int, ...] = ()  # batch whose reply was lost
    reordered: bool = False
    restored: bool = False
    retired: bool = False
    forked: bool = False
    conflictSeen: bool = False


def _reclaim(j: Job) -> Job:
    stale = reclaimable(j.grant, j.wire != 0, int(j.expired), 1)
    return replace(j, grant="cancelled") if stale else j


def _issue(j: Job, op: str, client: int) -> Job:
    if op == "drop":
        return replace(j, signers=j.signers - {client})
    j = _reclaim(j)
    if op == "request" and j.pin == "active":
        match grant_step(None if j.grant == "none" else j.grant, j.wire != 0, True):
            case "reserve":
                return replace(j, grant="open", signers=j.signers | {client})
            case "sign":
                return replace(j, signers=j.signers | {client})
            case "replay":
                return replace(j, given=j.given | {j.wire})
            case _:
                return j
    if op == "publish" and client in j.signers:
        j = replace(j, signers=j.signers - {client})
        if j.pin != "active":
            return j
        if publishable(j.grant, j.wire != 0, int(j.expired), 1):
            j = replace(j, wire=client)
        return replace(j, given=j.given | {j.wire}) if j.wire else j
    return j


def _judged(j: Job, kind: str, foreign: bool = False) -> tuple[Job, str]:
    """Commit one object at the issuer. Its reply can still be lost."""
    mine = "release" if kind == "nonredemption" else "commit"
    outcome, reason = judge(
        Submission(
            kind=kind,
            state=j.grant,
            pin=j.pin,
            evidenced=j.evidence != "none",
            same_evidence=kind != "receipt" and j.evidence == mine,
            decided_by=kind == "receipt" and not foreign and j.grant == "settled",
            same_exec=not foreign,
            measured=j.report != AMBIGUOUS,
        )
    )
    if outcome == "conflict":
        if quarantines(reason, j.pin):
            j = replace(j, pin="quarantined_conflict")
        if moves_to_conflict(j.grant, reason):
            j = replace(j, grant="conflict_held")
    elif outcome == "store":
        j = replace(j, evidence="commit")
    elif outcome == "settle":
        j = replace(j, grant="settled", settles=j.settles + 1)
    elif outcome == "release":
        j = replace(j, evidence="release", grant="released", settles=j.settles + 1)
    return j, outcome


_STATUS = {
    "store": "stored",
    "duplicate": "duplicate",
    "replay": "decided",
    "settle": "decided",
    "release": "decided",
    "stopped": "fork_quarantined",
}


def _send(j: Job, commit: bool, lost: bool) -> Job:
    if j.mode != "open" or (j.commitRow if commit else j.endRow) != "pending":
        return j
    kind = "commit" if commit else "nonredemption" if j.tomb else "receipt"
    if j.tomb and j.adm == "none" and not j.expired:
        return j  # The issuer's clock has not reached expiry: invalid, so it stays queued.
    j, outcome = _judged(j, kind)
    if lost:
        return j
    if outcome == "stopped":
        return replace(j, mode="retired", go=False)
    step = reply_step(kind, _STATUS.get(outcome, "conflict_held"), False)
    if step == "authorize":
        return replace(j, commitRow="acked", go=j.adm == "committed")
    if step != "decide" or not decision_fits(kind, j.grant, None if j.adm == "none" else j.adm):
        return j
    if commit:
        return replace(j, commitRow="acked")
    return replace(j, endRow="acked", adm=advance(j.adm, "settle") or j.adm)


def _fate(j: Job) -> str | None:
    """What the worker can report, or None while the execution can still change."""
    if j.child == "none":
        if j.dispatched and j.mode != "recover":
            return None
        return missing_child_fate(True, j.dispatched > 0)
    return {"failed": NEVER_STARTED, "exited": "ran", "gone": AMBIGUOUS}.get(j.child)


def _work(j: Job, op: str) -> Job:
    owned = j.owner == j.epoch
    normal = j.mode == "open"
    if op == "hold" and normal and j.given and not j.late and may_hold(j.adm != "none", j.tomb):
        return replace(j, adm="held", owner=j.epoch)
    if op == "commit" and normal and not j.late and advance(j.adm, "commit", owned):
        return replace(j, adm="committed", commitRow="pending")
    if op == "release" and j.mode in ("open", "recover") and advance(j.adm, "release", owned):
        return replace(j, adm="released", tomb=True, endRow="pending")
    if op == "poll" and normal and j.late and may_hold(j.adm != "none", j.tomb):
        due = query_due(j.grant, j.wire != 0, j.evidence != "none", int(j.expired), 1, 0)
        return replace(j, tomb=True, endRow="pending") if due else j
    if op == "dispatch" and normal and not j.dispatched and may_dispatch(j.adm, j.go):
        return replace(j, dispatched=j.epoch, go=False)
    if op == "run" and normal and j.child == "running" and advance(j.adm, "run", owned):
        return replace(j, adm="running")
    if op in ("close", "finalize") and j.mode in ("open", "recover"):
        fate, after = _fate(j), advance(j.adm, op, owned)
        if fate is None or after is None:
            return j
        if op == "close":
            return replace(j, adm=after, go=False)
        return replace(j, adm=after, report=fate, endRow="pending")
    return j


def _recover(j: Job, op: str) -> Job:
    if op == "crash" and j.mode in ("open", "recover"):
        return replace(j, mode="down", go=False)
    # CREATE holds the supervisor lock through spawn, so a fence never lands inside it.
    if op == "restart" and j.mode == "down" and j.epoch < MAX_EPOCH:
        if j.child in ("intent_recorded", "spawn_armed"):
            return j
        j = replace(j, epoch=j.epoch + 1, fence=j.epoch + 1)
        if j.pin != "active":
            return replace(j, mode="retired" if j.pin in STOPPED_PINS else "down")
        if j.child == "running":
            j = replace(j, child="exited", alive=False)
        live = j.adm == "held" or j.adm in EXECUTING
        return replace(j, mode="recover", owner=j.epoch if live else j.owner)
    if op == "open" and j.mode == "recover" and j.adm != "held" and adoptable((j.adm,)):
        return replace(j, mode="open")
    return j


def _supervise(j: Job, op: str) -> Job:
    if op == "create" and j.dispatched:
        at = (1, "cp")
        if supervise("CREATE", True, True, j.dispatched, j.fence, at, at, at) != "apply":
            return j
        busy = j.child in ("intent_recorded", "spawn_armed", "running")
        if may_create(j.child != "none", busy, 1, 1):
            return replace(j, child="intent_recorded")
    if op == "arm" and j.child == "intent_recorded":
        return replace(j, child="spawn_armed")
    if op == "miss" and j.child == "intent_recorded" and not may_spawn(1, 1):
        return replace(j, child="failed")
    if op == "spawn" and j.child == "spawn_armed" and not j.alive:
        return replace(j, alive=True, launches=j.launches + 1)
    if op == "record" and j.child == "spawn_armed" and j.alive:
        return replace(j, child="running")
    if op == "exit" and j.child == "running":
        return replace(j, child="exited", alive=False)
    if op == "supervisor":
        # A new supervisor boot refuses every old call, so the worker must reconcile. The
        # parent-death signal covers an armed child that no row identifies yet.
        ended = restart_fate(j.child)
        dead = j.child == "spawn_armed" or needs_teardown(j.child, True, True)
        return replace(
            j,
            mode=j.mode if j.mode == "retired" else "down",
            go=False,
            alive=j.alive and not dead,
            child={NEVER_STARTED: "failed", AMBIGUOUS: "gone"}[ended[1]] if ended else j.child,
        )
    return j


def job_step(j: Job, event: Event) -> Job:
    """Disabled and refused events return an equal state."""
    op, arg = event
    match op:
        case "request" | "publish" | "drop" | "sweep":
            return _issue(j, op, arg)
        case "expire":
            return replace(j, expired=j.expired or j.grant != "none")
        case "retire":
            return replace(j, pin="retired") if j.wire and j.pin == "active" else j
        case "foreign":
            return _judged(j, "receipt", foreign=True)[0] if j.wire else j
        case "clock":
            # A worker clock can also step back.
            return replace(j, late=not j.late) if j.wire else j
        case "send":
            return _send(j, commit=arg < 2, lost=arg % 2 == 1)
        case "crash" | "restart" | "open":
            return _recover(j, op)
        case "create" | "arm" | "miss" | "spawn" | "record" | "exit" | "supervisor":
            return _supervise(j, op)
        case _:
            return _work(j, op)


JOB_EVENTS: tuple[Event, ...] = (
    *((op, c) for op in ("request", "publish", "drop") for c in CLIENTS),
    *(("send", n) for n in range(4)),
    *(
        (op, 0)
        for op in (
            *("sweep", "expire", "retire", "foreign", "clock"),
            *("hold", "commit", "release", "poll", "dispatch", "run", "close", "finalize"),
            *("crash", "restart", "open"),
            *("create", "arm", "miss", "spawn", "record", "exit", "supervisor"),
        )
    ),
)


def _position(journal: Journal) -> Position:
    return len(journal), ",".join(map(str, journal))


def _head(journal: Journal) -> Head:
    return (*_position(journal), 1)


def _exchange(x: Link, op: str) -> Link:
    if x.retired or x.local != x.checkpoint or not x.local:
        return x
    batch = plan_batch([(row, True) for row in x.queue], 1)
    reordered = x.reordered or bool(x.retry and batch != x.retry)
    x = replace(x, reordered=reordered, retry=batch)
    known = next((h for h in x.history if len(h) == len(x.local)), None)
    recorded = next((h for h in x.history if len(h) == len(x.anchor)), None)
    conflict = known is not None and known != x.local
    if conflict:
        x = replace(x, conflictSeen=True)
    verdict = continuity(
        "quarantined_fork" if x.forked else "active",
        _head(x.hw) if x.hw else None,
        None if known is None else _head(known),
        _position(x.anchor) if x.anchor else None,
        None if recorded is None else _head(recorded),
        _head(x.local),
    )
    if verdict in ("stopped", "fork"):
        return replace(x, forked=True, retired=op != "lost")
    applied = verdict in ("same", "advance")
    if applied:
        x = replace(x, history=x.history | {x.local}, hw=x.local)
        if op != "held":
            x = replace(x, stored=x.stored | frozenset(batch))
    if op == "lost":
        return x
    local = _position(x.local[: len(x.hw)])[1] if len(x.hw) <= len(x.local) else None
    if anchor_step(_head(x.hw), local, 1) != "adopt":
        return replace(x, retired=True)
    x = replace(x, anchor=x.hw)
    if not applied:
        return x
    acked = frozenset[int]() if op == "held" else frozenset(batch)
    kept = tuple(row for row in x.queue if row not in acked)
    return replace(x, acked=x.acked | acked, queue=requeue(kept, batch), retry=())


def link_step(x: Link, event: Event) -> Link:
    op, arg = event
    if op in ("reply", "lost", "held"):
        return _exchange(x, op)
    if op == "append" and not x.retired and len(x.local) < MAX_ROWS:
        if not may_append(_position(x.local), _position(x.checkpoint)):
            return x
        row = len(x.local) + 1 + (RESTORED if x.restored else 0)
        return replace(x, local=(*x.local, row), queue=(*x.queue, row))
    if op == "resume" and not x.retired:
        linked = x.local[:-1] == x.checkpoint
        step = resume(_position(x.local), _position(x.checkpoint), linked, "commit", 1, 1)
        if step == "checkpoint":
            return replace(x, checkpoint=x.local)
        # A new process has no anchor until the issuer answers.
        return replace(x, retired=step == "retire", anchor=())
    if op in ("restore", "restore_both") and not x.restored and arg < len(x.local):
        # An old copy comes back, for the journal alone or with the supervisor's state.
        local = x.local[:arg]
        return replace(
            x,
            local=local,
            checkpoint=local if op == "restore_both" else x.checkpoint,
            anchor=(),
            queue=local,
            acked=frozenset(),
            retry=(),
            restored=True,
        )
    return x


LINK_EVENTS: tuple[Event, ...] = (
    *((op, 0) for op in ("append", "resume", "reply", "lost", "held")),
    *((op, n) for op in ("restore", "restore_both") for n in range(MAX_ROWS)),
)


@dataclass(frozen=True)
class Protocol:
    job: Job = Job()
    link: Link = Link()


class Lifecycle:
    """Interleave the two lanes. They share decisions but no state."""

    def initial(self) -> Protocol:
        return Protocol()

    def actions(self, state: Protocol) -> Iterable[tuple[str, Event]]:
        yield from (("job", e) for e in JOB_EVENTS)
        yield from (("link", e) for e in LINK_EVENTS)

    def step(self, state: Protocol, action: tuple[str, Event]) -> Protocol:
        lane, event = action
        if lane == "job":
            return replace(state, job=job_step(state.job, event))
        return replace(state, link=link_step(state.link, event))

    def project(self, state: Protocol) -> Snapshot:
        job = {k: _itf(v) for k, v in asdict(state.job).items()}
        link = {k: _itf(v) for k, v in asdict(state.link).items()}
        return {"s": {"job": job, "link": link}}


def _itf(value: object) -> object:
    if isinstance(value, frozenset):
        return {"#set": [_itf(v) for v in cast(frozenset[object], value)]}
    if isinstance(value, tuple):
        return [_itf(v) for v in cast(tuple[object, ...], value)]
    return value


def invariants(s: Protocol) -> dict[str, bool]:
    """The same named properties as the Quint module."""
    x = s.link
    return {
        **job_invariants(s.job),
        "inv_one_unacknowledged_write": x.restored or len(x.local) <= len(x.checkpoint) + 1,
        "inv_issuer_history_linear": all(h == x.hw[: len(h)] for h in x.history)
        and (not x.conflictSeen or x.forked),
        "inv_anchor_in_journal": x.anchor == x.local[: len(x.anchor)],
        "inv_acked_rows_stored": x.acked <= x.stored,
        "inv_retry_same_batch": not x.reordered,
    }


def job_invariants(j: Job) -> dict[str, bool]:
    closed = j.grant in CLOSED_HOLDS
    return {
        "inv_one_ticket_per_nonce": j.given <= {j.wire},
        "inv_published_never_reclaimed": j.grant != "cancelled" or not j.wire,
        "inv_nonce_redeemed_or_refused": not j.tomb or j.adm in ("none", "released"),
        "inv_launch_after_stored_commit": not j.launches or j.evidence == "commit",
        "inv_at_most_one_launch": j.launches <= 1,
        "inv_no_child_after_finalize": not j.alive or j.adm in EXECUTING,
        "inv_zero_report_is_true": j.report != NEVER_STARTED or not j.launches,
        "inv_undispatched_not_ambiguous": j.report != AMBIGUOUS or j.dispatched > 0,
        "inv_open_after_reconcile": j.mode != "open"
        or j.adm not in EXECUTING
        or (j.owner == j.epoch == j.fence and j.dispatched in (0, j.epoch)),
        "inv_settled_by_own_receipt": j.grant != "settled"
        or (j.evidence == "commit" and j.report in (NEVER_STARTED, "ran")),
        "inv_single_settlement": j.settles == int(closed),
        "inv_ack_has_issuer_record": (j.commitRow != "acked" or j.evidence == "commit")
        and (j.endRow != "acked" or closed),
        "inv_no_orphan_child": not j.alive or j.child in ("spawn_armed", "running"),
    }
