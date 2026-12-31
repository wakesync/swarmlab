"""Pure inference gateway decisions and bounded server schedules for ITF replay."""

from dataclasses import asdict, dataclass, replace

from swarmlab.core.itf import Snapshot


def permit(active: int, limit: int, stopping: bool) -> bool:
    return not stopping and active < limit


def fence(stamp: tuple[int, int], current: tuple[int, int]) -> int:
    if stamp[0] != current[0]:
        return 401
    return 409 if stamp[1] != current[1] else 0


def reserve(
    available: int, remaining: float, prompt: int, cap: int | None, default: int
) -> tuple[int, str | None]:
    if remaining <= 0:
        return 0, "attempt_deadline_exceeded"
    want = prompt + cap if cap is not None else min(available, max(prompt, default))
    if prompt > available or want > available:
        return 0, "token_budget_exceeded"
    return want, None


def charge(prompt: int, reported: int | None, reply_bytes: int) -> int:
    return reported if reported is not None else max(1, prompt + (reply_bytes + 3) // 4)


def settle(
    used: int, held: int, epoch: int, owner: int | None, amount: int, actual: int
) -> tuple[int, int]:
    if owner is not None and epoch != owner:
        return used, held
    return used + max(0, actual), max(0, held - max(0, amount))


def claim(matches: bool, tombstone: bool, hit: bool, busy: bool) -> int:
    """Zero creates a claim; 200 serves a retained reply without a lease."""
    if not matches:
        return 409
    if tombstone:
        return 410
    if hit:
        return 200
    return 425 if busy else 0


def finish(current: bool, candidate: bool, complete: bool, fits: bool) -> str:
    if not current:
        return "backend_preempted"
    if not candidate:
        return "pass"
    if not complete:
        return "incomplete_completion"
    return "publish" if fits else "completion_exceeds_cache_limit"


def retire(generation: int, ready: bool) -> int:
    """Lowest generation a later registration may use. Only ready generations were leased."""
    return generation + int(ready)


@dataclass(frozen=True)
class Server:
    lane: str = "start"
    phase: str = "idle"
    active: int = 0
    stopped: bool = False
    revision: str = "same"
    generation: int = 0
    lease: int = 0
    member: bool = True
    lapsed: bool = False
    held: int = 0
    rival: int = 0
    used: int = 0
    receipts: int = 0
    calls: int = 0
    cache: str = "empty"
    reply: str = ""
    status: int = 0


class Lifecycle:
    """Finite schedule slices. One distinguished handler plus a competing operation.

    Host changes occur at the indicated boundaries, not at arbitrary program points.
    A second turn in retry starts after cleanup, with the same identity and payload.
    """

    def initial(self) -> Server:
        return Server()

    def project(self, state: Server) -> Snapshot:
        return {"s": asdict(state)}

    def actions(self, state: Server) -> tuple[str, ...]:
        s = state
        if s.lane == "start":
            return ("listener", "auth", "budget", "reset", "backend", "retry", "stop")
        if s.lane == "listener":
            return ("accept", "stop", "release", "spawnFail")
        if s.phase == "auth":
            return ("claim", "unauthorized")
        if s.phase == "claimed":
            return ("lease", "unavailable")
        if s.phase == "leased":
            return (
                ("reserve", "reset", "bind", "rotate", "expire")
                if s.lane == "auth"
                else ("reserve",)
            )
        if s.phase == "held":
            if s.lane == "budget":
                return ("send", "duplicate", "conflict", "rival", "small")
            if s.lane == "backend":
                return ("send", "preempt", "ready", "retire", "readd")
            return ("send",)
        if s.phase == "sent":
            return {
                "reset": ("ok", "reset", "fresh"),
                "backend": ("ok", "preempt", "ready", "retire", "readd"),
                "retry": ("ok", "lost", "large", "partial", "throw") if s.calls == 1 else ("ok",),
                "stop": ("ok", "stop"),
                "budget": ("ok", "over"),
            }.get(s.lane, ("ok",))
        if s.phase == "charged":
            if s.lane == "backend":
                return ("finish", "preempt", "ready", "retire", "readd")
            return ("finish",)
        if s.phase == "finished":
            return ("cleanup", "duplicate") if s.lane == "retry" else ("cleanup",)
        if s.phase == "deliver":
            return ("deliver", "disconnect") if s.lane == "retry" else ("deliver",)
        if s.phase == "closed" and s.lane in ("retry", "backend", "budget") and s.calls == 1:
            if s.lane == "budget" and s.used > 3:
                return ("retry", "other")
            if s.lane == "backend":
                return ("retry", "retire")
            return ("retry", "evict", "forget") if s.lane == "retry" else ("retry",)
        return ("releaseRival",) if s.rival else ("idle",)

    def step(self, state: Server, action: str) -> Server:
        s, e = state, action
        if s.lane == "start":
            return Server(e, "idle" if e == "listener" else "auth", int(e != "listener"))
        if e == "stop":
            return replace(s, stopped=True, status=s.active if s.lane == "listener" else s.status)
        if e == "accept" and permit(s.active, 1, s.stopped):
            return replace(s, active=s.active + 1)
        if e in ("release", "spawnFail") and s.active:
            return replace(s, active=s.active - 1, status=0)
        if e == "releaseRival":
            used, held = settle(s.used, s.held, 0, 0, s.rival, 1)
            return replace(s, rival=0, held=held, used=used, receipts=s.receipts + 1)
        if e == "unauthorized":
            return replace(s, phase="done", active=0, status=401)
        if e == "claim":
            return replace(s, phase="claimed")
        if e == "unavailable":
            return replace(s, phase="done", active=0, status=503)
        if e == "lease":
            return replace(s, phase="leased", lease=s.generation, lapsed=False)
        if e in ("reset", "rotate", "bind") and s.revision == "same":
            return replace(s, revision=e, held=0, used=0)
        if e == "fresh" and s.revision == "reset" and not s.rival:
            return replace(s, held=1, rival=1)
        if e in ("reserve", "expire", "other"):
            status = fence((0, 0), (int(s.revision == "rotate"), int(s.revision != "same")))
            amount, error = reserve(
                3 - s.used - s.held, int(e != "expire"), 1, None if s.lane == "retry" else 1, 2
            )
            if status or error:
                return replace(
                    s,
                    phase="done",
                    active=0,
                    status=status or (429 if error == "token_budget_exceeded" else 504),
                )
            return replace(s, phase="held", held=s.held + amount)
        if e in ("duplicate", "conflict", "retry"):
            code = claim(e != "conflict", s.cache == "tomb", s.cache == "hit", e != "retry")
            if not code and s.generation == 1:
                return replace(s, phase="done", status=503)
            if not code:
                return replace(
                    s,
                    phase="leased",
                    active=1,
                    lease=s.generation,
                    lapsed=False,
                    reply="",
                    status=0,
                )
            return replace(s, status=code, phase="done" if e == "retry" else s.phase)
        if e in ("rival", "small") and not s.rival:
            amount, error = reserve(3 - s.used - s.held, 1, 1, 1 if e == "rival" else None, 2)
            return replace(s, held=s.held + amount, rival=amount, status=429 if error else 0)
        if e == "preempt" and s.generation == 0:
            return replace(s, generation=1, lapsed=True)
        if e == "ready" and s.generation == 1 and s.member:
            return replace(s, generation=2)
        if e == "retire" and s.member and s.generation < 2:
            floor = retire(s.generation, s.generation == 0)
            return replace(s, generation=floor, member=False, lapsed=True)
        if e == "readd" and not s.member:
            return replace(s, member=True)
        if e == "send" and s.lease == s.generation:
            return replace(s, phase="sent", calls=s.calls + 1)
        if e in ("send", "ok", "lost", "over", "large", "partial", "throw"):
            reported = 4 if e == "over" else 1 if e in ("ok", "partial", "large") else None
            cost = charge(1, reported, 4 if e == "lost" else 0)
            stale = s.revision == "reset"
            used, held = settle(
                s.used, s.held, int(stale), 0, s.held - s.rival if not stale else 2, cost
            )
            receipt = 4 if e == "over" else 2 if e == "lost" else 1
            return replace(
                s,
                phase="charged",
                used=used,
                held=held,
                reply=e,
                receipts=s.receipts + (0 if stale else receipt),
            )
        if e == "finish":
            result = finish(
                s.lease == s.generation,
                s.reply not in ("throw", "lost"),
                s.reply != "partial",
                s.reply != "large",
            )
            cache = (
                "hit"
                if result == "publish"
                else "tomb"
                if result == "completion_exceeds_cache_limit"
                else "empty"
            )
            return replace(s, phase="finished", cache=cache)
        if e == "cleanup":
            return replace(s, phase="deliver")
        if e in ("deliver", "disconnect"):
            return replace(
                s,
                phase="closed",
                active=0,
                status=0
                if e == "disconnect" or s.reply == "throw"
                else 200
                if s.cache == "hit"
                else 503
                if s.generation != s.lease
                else 502,
            )
        if e == "evict" and s.cache == "hit":
            return replace(s, cache="tomb")
        if e == "forget" and s.cache == "tomb":
            return replace(s, cache="empty")
        return s
